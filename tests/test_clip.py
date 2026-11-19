"""CLIP wrapper and ImageNetV2 split logic, on a randomly initialized CLIP (no download)."""

import numpy as np
import pytest
import torch

from ctail.compress.quant import fake_quant_weight
from ctail.data.imagenetv2 import PER_CLASS, make_splits

pytest.importorskip("open_clip")
from ctail.models.clip import image_features, load_clip, quantizable_weights, quantize_visual, weight_bytes, zero_shot_head  # noqa: E402


@pytest.fixture(scope="module")
def clip():
    torch.manual_seed(0)
    return load_clip("cpu", pretrained=None)


def test_every_matmul_weight_is_quantized_per_output_channel(clip):
    model, _, _ = clip
    names = [n for n, _, _ in quantizable_weights(model.visual)]
    assert "conv1.weight" in names and "proj" in names
    # every attention weight matrix is covered, whatever module layout this open_clip version uses
    attn = {n for n, w in model.visual.named_parameters() if ".attn." in n and w.dim() >= 2}
    assert attn and attn <= set(names)
    assert "positional_embedding" not in names
    q = quantize_visual(model.visual, 4)
    qw = dict((n, w) for n, w, _ in quantizable_weights(q))
    for name, w, transposed in quantizable_weights(model.visual):
        expected = fake_quant_weight(w.T, 4).T if transposed else fake_quant_weight(w, 4)
        assert torch.equal(qw[name], expected), name
        levels = (qw[name].T if transposed else qw[name]).flatten(1)[0].unique()
        assert len(levels) <= 16, name
    assert torch.equal(q.ln_pre.weight, model.visual.ln_pre.weight)  # LayerNorms untouched
    assert not torch.equal(q.proj, model.visual.proj)  # the copy changed, the original did not
    assert weight_bytes(model.visual, 4) < weight_bytes(model.visual, None) / 6


def test_zero_shot_logits_match_clip(clip):
    model, _, tokenizer = clip
    W, b = zero_shot_head(model, tokenizer, ["cat", "dog", "car"], ["a photo of a {}.", "a {}."])
    assert W.shape == (3, 512) and np.all(b == 0)
    np.testing.assert_allclose(np.linalg.norm(W, axis=1), model.logit_scale.exp().item(), rtol=1e-5)
    x = torch.randn(2, 3, 224, 224)
    h = image_features(model.visual, x)
    torch.testing.assert_close(h.norm(dim=-1), torch.ones(2))
    high = image_features(quantize_visual(model.visual, 16), x)
    torch.testing.assert_close(high, h, atol=1e-3, rtol=1e-3)  # 16 bits is near-lossless


def test_imagenetv2_splits_are_stratified_and_disjoint():
    labels = np.repeat(np.arange(1000), 10)
    s = make_splits(labels, seed=0)
    assert {k: len(v) for k, v in s.items()} == {k: 1000 * n for k, n in PER_CLASS.items()}
    allidx = np.concatenate(list(s.values()))
    assert len(np.unique(allidx)) == 10000
    for name, n in PER_CLASS.items():
        assert np.all(np.bincount(labels[s[name]], minlength=1000) == n)
    assert all(np.array_equal(s[k], make_splits(labels, seed=0)[k]) for k in s)
