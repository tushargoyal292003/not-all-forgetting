import numpy as np
import pytest
import torch
from torch import nn
from torch.ao.quantization.observer import MinMaxObserver, PerChannelMinMaxObserver
from torch.nn.utils.fusion import fuse_conv_bn_eval

from ctail.compress.graph import conv_bn_pairs, weighted_layers
from ctail.compress.prune import (
    MaskEnforcer, channel_l1_masks, global_magnitude_masks, prune_channels, prune_global, weight_sparsity,
)
from ctail.compress.quant import (
    asymmetric_qparams, calibration_indices, fake_quant_weight, fake_quantize, first_and_last, fold_batchnorm,
    qrange, quantize_w8a8, quantize_weights,
)
from ctail.compress.svd import late_layers, svd_truncate, truncated_rank
from ctail.models import ResNet18CIFAR


@pytest.fixture(scope="module")
def net():
    """ResNet-18 with non-trivial BN statistics, in eval mode."""
    torch.manual_seed(0)
    model = ResNet18CIFAR(num_classes=10)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.running_mean.uniform_(-0.2, 0.2)
            m.running_var.uniform_(0.5, 2.0)
            m.weight.data.uniform_(0.5, 1.5)
            m.bias.data.uniform_(-0.2, 0.2)
    return model.eval()


@pytest.fixture(scope="module")
def images():
    return torch.randn(16, 3, 32, 32, generator=torch.Generator().manual_seed(1))


# ------------------------------------------------------------------ graph + BN folding

def test_conv_bn_pairs_cover_resnet(net):
    convs = [n for n, m in weighted_layers(net) if isinstance(m, nn.Conv2d)]
    assert len(convs) == 20  # stem + 16 block convs + 3 projection shortcuts
    assert {c for c, _ in conv_bn_pairs(net)} == set(convs)


def test_fold_batchnorm_matches_torch_and_preserves_output(net, images):
    import copy

    folded = fold_batchnorm(copy.deepcopy(net))
    assert not any(isinstance(m, nn.BatchNorm2d) for m in folded.modules())
    with torch.no_grad():
        assert torch.allclose(folded(images), net(images), atol=1e-4)
    ref = fuse_conv_bn_eval(copy.deepcopy(net.conv1), copy.deepcopy(net.bn1))
    assert torch.allclose(folded.conv1.weight, ref.weight, atol=1e-6)
    assert torch.allclose(folded.conv1.bias, ref.bias, atol=1e-6)


# ------------------------------------------------------------------ quantizers vs torch.ao

@pytest.mark.parametrize("bits", [8, 6, 4, 3])
def test_weight_quantizer_matches_torch_ao(bits):
    w = torch.randn(32, 16, 3, 3, generator=torch.Generator().manual_seed(bits))
    qmin, qmax = qrange(bits, signed=True)
    obs = PerChannelMinMaxObserver(ch_axis=0, dtype=torch.qint8, qscheme=torch.per_channel_symmetric,
                                   quant_min=qmin, quant_max=qmax)
    obs(w)
    scale, zp = obs.calculate_qparams()
    ref = torch.fake_quantize_per_channel_affine(w, scale, zp.to(torch.int32), 0, qmin, qmax)
    ours = fake_quant_weight(w, bits)
    assert torch.equal(ours, ref)
    assert len(torch.unique(ours[0])) <= 2 ** bits  # per-channel grid has at most 2^b levels


@pytest.mark.parametrize("bits", [8, 4])
def test_activation_quantizer_matches_torch_ao(bits):
    x = torch.randn(4, 8, 5, 5, generator=torch.Generator().manual_seed(0)) * 3 + 0.5
    qmin, qmax = qrange(bits, signed=False)
    obs = MinMaxObserver(dtype=torch.quint8, qscheme=torch.per_tensor_affine, quant_min=qmin, quant_max=qmax)
    obs(x)
    scale, zp = obs.calculate_qparams()
    ref = torch.fake_quantize_per_tensor_affine(x, float(scale), int(zp), qmin, qmax)
    s, z = asymmetric_qparams(x.min().item(), x.max().item(), bits)
    assert np.isclose(s, float(scale), rtol=0, atol=0) and z == int(zp)
    ours = fake_quantize(x, torch.tensor(s), torch.tensor(float(z)), qmin, qmax)
    assert torch.equal(ours, ref)


def test_weight_only_ptq_degrades_gracefully(net, images):
    with torch.no_grad():
        ref = net(images)
        errs = {b: (quantize_weights(net, b)(images) - ref).abs().mean().item() for b in (8, 4, 3)}
    assert errs[8] < errs[4] < errs[3]
    q8 = quantize_weights(net, 8)
    first, last = first_and_last(q8)
    w = q8.get_submodule(first).weight
    # Not idempotent by design (torch's symmetric scale is amax/127.5 with q ≤ 127), so check the grid instead.
    assert all(len(torch.unique(w[c])) <= 256 for c in range(w.shape[0]))
    skipped = quantize_weights(net, 3, skip=(last,))
    assert torch.equal(skipped.get_submodule(last).weight, net.get_submodule(last).weight)


def test_w8a8_calibration_modes(net, images):
    calib = [images[:8], images[8:]]
    q_mm, qp_mm = quantize_w8a8(net, calib, method="minmax")
    q_pc, qp_pc = quantize_w8a8(net, calib, method="percentile", percentile=99.0, seed=0)
    assert set(qp_mm) == {n for n, _ in weighted_layers(q_mm)}
    # percentile clipping shrinks the range → smaller scale on every layer
    assert all(qp_pc[n][0] <= qp_mm[n][0] + 1e-12 for n in qp_mm)
    with torch.no_grad():
        ref, out = net(images), q_mm(images)
    assert (out.argmax(1) == ref.argmax(1)).float().mean() >= 0.75
    _, qp_pc2 = quantize_w8a8(net, calib, method="percentile", percentile=99.0, seed=0)
    assert qp_pc2 == qp_pc  # calibration is seeded
    with pytest.raises(ValueError):
        quantize_w8a8(net, calib, method="kl")


def test_calibration_indices_seeded():
    a, b, c = calibration_indices(45_000, 512, 0), calibration_indices(45_000, 512, 0), calibration_indices(45_000, 512, 1)
    assert len(a) == 512 and len(np.unique(a)) == 512 and np.array_equal(a, b) and not np.array_equal(a, c)


# ------------------------------------------------------------------ pruning

@pytest.mark.parametrize("sparsity", [0.5, 0.7, 0.9, 0.95])
def test_global_pruning_hits_exact_sparsity(net, sparsity):
    pruned, masks = prune_global(net, sparsity)
    total = sum(m.weight.numel() for _, m in weighted_layers(net))
    assert weight_sparsity(pruned) == round(sparsity * total) / total
    kept = torch.cat([w.abs().flatten() for (n, w) in pruned.named_parameters() if n in masks and True])
    removed = torch.cat([p.detach().abs().flatten()[~masks[n].flatten()] for n, p in net.named_parameters() if n in masks])
    assert removed.max() <= kept[kept > 0].min()  # the smallest magnitudes went first


def test_channel_pruning_zeroes_whole_channels(net, images):
    pruned, masks = prune_channels(net, 0.5)
    conv = pruned.layer2[0].conv1
    zero_out = (conv.weight.flatten(1).abs().sum(1) == 0)
    assert zero_out.sum().item() == round(0.5 * conv.out_channels)
    feats = {}
    pruned.layer2[0].bn1.register_forward_hook(lambda m, i, o: feats.setdefault("bn1", o))
    with torch.no_grad():
        pruned(images)
    assert torch.all(feats["bn1"][:, zero_out] == 0)  # BN γ, β masked too
    assert pruned.conv1.weight.abs().sum() > 0  # stem kept
    assert set(channel_l1_masks(net, 0.25)) == set(masks)


def test_mask_enforcer_survives_finetuning(net, images):
    import copy

    model = copy.deepcopy(net).train()
    masks = global_magnitude_masks(model, 0.9)
    enforce = MaskEnforcer(model, masks)
    enforce()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(2):
        opt.zero_grad()
        nn.functional.cross_entropy(model(images), torch.zeros(len(images), dtype=torch.long)).backward()
        opt.step()
        enforce()
    params = dict(model.named_parameters())
    assert all(torch.all(params[n][~m] == 0) for n, m in masks.items())


# ------------------------------------------------------------------ SVD truncation

def test_svd_full_rank_reconstructs(net, images):
    full = svd_truncate(net, 1.0)
    for (_, a), (_, b) in zip(weighted_layers(full), weighted_layers(net)):
        assert torch.allclose(a.weight, b.weight, atol=1e-5)
    with torch.no_grad():
        assert torch.allclose(full(images), net(images), atol=1e-4)


def test_svd_truncation_rank(net):
    half = svd_truncate(net, 0.5)
    conv = half.layer3[0].conv2  # 256 × (256·9)
    r = truncated_rank(conv.weight.shape, 0.5)
    assert r == 128
    assert torch.linalg.matrix_rank(conv.weight.reshape(256, -1).double(), atol=1e-4) == r
    assert torch.equal(half.conv1.weight, net.conv1.weight) and torch.equal(half.fc.weight, net.fc.weight)
    late = late_layers(net, 3)
    only_late = svd_truncate(net, 0.25, layers=late)
    untouched = [n for n, _ in weighted_layers(net) if n not in late]
    assert all(torch.equal(only_late.get_submodule(n).weight, net.get_submodule(n).weight) for n in untouched)


def test_results_labels_are_unique_per_setting():
    from omegaconf import OmegaConf

    from ctail.compress.apply import results_label

    def label(**kw):
        base = {"name": "ptq_w8a8", "level": 8, "calib_method": "minmax", "calib_size": 512, "calib_seed": 0,
                "percentile": 99.99, "skip_first_last": False, "layers": "all", "finetune_epochs": 0}
        return results_label(OmegaConf.create({**base, **kw}))

    assert label() == "ptq_w8a8"  # default settings keep the family name the figures key on
    assert label(calib_method="percentile", calib_size=32) == "ptq_w8a8:percentile:n32"
    assert label(skip_first_last=True) == "ptq_w8a8:keepfl"
    assert label(name="svd", layers="late3") == "svd:late3"
    assert label(name="prune_global", finetune_epochs=1) == "prune_global+ft1"


def test_shrink_perturb_scales_parameters_and_keeps_buffers():
    import torch
    from torch import nn

    from ctail.compress.prune import shrink_perturb

    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(3, 8, 3), nn.BatchNorm2d(8), nn.ReLU(), nn.Flatten(), nn.Linear(8 * 6 * 6, 10))
    model[1].running_mean.fill_(0.5)
    fresh = nn.Sequential(nn.Conv2d(3, 8, 3), nn.BatchNorm2d(8), nn.ReLU(), nn.Flatten(), nn.Linear(8 * 6 * 6, 10))
    same = shrink_perturb(model, fresh, 1.0, 0.0)
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), same.state_dict().values()))
    sp = shrink_perturb(model, fresh, 0.4, 0.01)
    for (name, p), q, f in zip(model.named_parameters(), sp.parameters(), fresh.parameters()):
        torch.testing.assert_close(q, 0.4 * p + 0.01 * f)  # every parameter, biases and BatchNorm affine included
    assert torch.equal(sp[1].running_mean, model[1].running_mean)  # buffers untouched
    assert sp is not model and torch.equal(model[0].weight, same[0].weight)  # the input model is not modified


def test_random_masks_match_magnitude_count_and_matched_noise_norms():
    import torch
    from torch import nn

    from ctail.compress.graph import weighted_layers
    from ctail.compress.prune import global_magnitude_masks, matched_noise, random_masks

    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(3, 8, 3), nn.ReLU(), nn.Flatten(), nn.Linear(8 * 6 * 6, 10))
    mag = global_magnitude_masks(model, 0.7)
    rnd = random_masks(model, 0.7, seed=1)
    assert sum(int((~m).sum()) for m in rnd.values()) == sum(int((~m).sum()) for m in mag.values())
    assert any(not torch.equal(rnd[k], mag[k]) for k in mag)
    assert torch.equal(random_masks(model, 0.7, seed=1)["0.weight"], rnd["0.weight"])
    noisy = matched_noise(model, 0.7, seed=2)
    for n, m in weighted_layers(model):
        removed = torch.linalg.vector_norm(m.weight[~mag[f"{n}.weight"]])
        added = torch.linalg.vector_norm(noisy.get_submodule(n).weight - m.weight)
        torch.testing.assert_close(added, removed, rtol=1e-4, atol=1e-6)
    louder = matched_noise(model, 0.7, seed=2, scale=4.0)
    for n, m in weighted_layers(model):
        torch.testing.assert_close(louder.get_submodule(n).weight - m.weight,
                                   4 * (noisy.get_submodule(n).weight - m.weight), rtol=1e-4, atol=1e-6)
