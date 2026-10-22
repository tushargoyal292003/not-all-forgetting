import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy.special import softmax

from ctail.compress.subspace import band_features, project_features, subspace_noise
from ctail.scores.el2n import el2n
from ctail.scores.fine import fine_alignment
from ctail.scores.forgetting import forgetting_events, forgetting_score
from ctail.scores.gradnorm import last_layer_grad_norm, per_example_grad_norm
from ctail.scores.margin import (
    entropy, fit_margin_shrinkage, label_margin, logit_margin, msp, shrinkage_flip_probability,
)
from ctail.scores.srs import counterfactual_tail_flip, fit_basis, head_dim, margin_decomposition
from ctail.scores.vim import ViM, tail_residual_norm
from ctail.scores.vog import vog


@pytest.fixture(scope="module")
def toy():
    """Anisotropic features (a few high-variance directions, a long low-variance tail) + a linear head."""
    g = np.random.default_rng(0)
    n, d, c = 2000, 32, 10
    scales = np.concatenate([np.full(4, 10.0), np.full(d - 4, 0.3)])
    rot, _ = np.linalg.qr(g.standard_normal((d, d)))
    feats = (g.standard_normal((n, d)) * scales) @ rot.T + 2.0
    W, b = g.standard_normal((c, d)), g.standard_normal(c)
    return feats, W, b


# ------------------------------------------------------------------ SRS

def test_srs_decomposition_sums_to_margin(toy):
    """the project brief test: m_0 + m_H + m_T = m within 1e-4."""
    feats, W, b = toy
    basis = fit_basis(feats, tau=0.95)
    parts = margin_decomposition(feats, W, b, basis)
    assert np.allclose(parts.m0 + parts.mH + parts.mT, parts.m, atol=1e-4)
    logits = feats @ W.T + b
    assert np.allclose(parts.m, logit_margin(logits), atol=1e-8)
    assert np.all(parts.m >= 0)
    for tau in (0.90, 0.99):  # also for the ablated cuts and a non-top-2 pair
        p = margin_decomposition(feats, W, b, basis.with_tau(tau), pred=np.zeros(len(feats), int),
                                 runner_up=np.ones(len(feats), int))
        assert np.allclose(p.m0 + p.mH + p.mT, p.m, atol=1e-4)


def test_head_dim_matches_explained_variance(toy):
    feats, _, _ = toy
    basis = fit_basis(feats, tau=0.95)
    assert basis.k == 4  # 4 directions carry ~99% of the variance here
    assert basis.explained[basis.k - 1] >= 0.95 and (basis.k == 1 or basis.explained[basis.k - 2] < 0.95)
    assert head_dim(np.array([5.0, 3.0, 2.0]), 0.5) == 1
    assert head_dim(np.array([5.0, 3.0, 2.0]), 0.8) == 2
    assert head_dim(np.array([5.0, 3.0, 2.0]), 1.0) == 3


def test_srs_zero_for_head_only_features(toy):
    feats, W, b = toy
    basis = fit_basis(feats, tau=0.95)
    head_only = project_features(feats, basis, keep="head")
    parts = margin_decomposition(head_only, W, b, basis)
    assert np.allclose(parts.mT, 0.0, atol=1e-8)
    assert not counterfactual_tail_flip(head_only, W, b, basis).any()


def test_counterfactual_flags_tail_reliant_examples(toy):
    feats, W, b = toy
    basis = fit_basis(feats, tau=0.95)
    flag = counterfactual_tail_flip(feats, W, b, basis)
    parts = margin_decomposition(feats, W, b, basis)
    # Removing P_T flips the argmax only if the tail term was large relative to the margin.
    assert flag.any()
    assert np.median(parts.srs[flag]) > np.median(parts.srs[~flag])


def test_subspace_interventions(toy):
    feats, _, _ = toy
    basis = fit_basis(feats, tau=0.95)
    head, tail = project_features(feats, basis, "head"), project_features(feats, basis, "tail")
    assert np.allclose(head + tail - basis.mean, feats, atol=1e-8)
    assert np.allclose(band_features(feats, basis, 0, feats.shape[1]), feats, atol=1e-8)
    g = np.random.default_rng(1)
    for which, other in (("head", basis.tail), ("tail", basis.head)):
        noisy = subspace_noise(feats, basis, which, 2.0, g)
        delta = noisy - feats
        assert np.allclose(np.linalg.norm(delta, axis=1), 2.0)
        assert np.allclose(delta @ other, 0.0, atol=1e-8)  # noise stays in its subspace


# ------------------------------------------------------------------ output-space baselines

def test_margin_msp_entropy():
    z = np.array([[3.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    assert np.allclose(logit_margin(z), [2.0, 0.0])
    assert np.isclose(msp(z)[1], 1 / 3) and np.isclose(entropy(z)[1], np.log(3))
    assert np.allclose(label_margin(z, np.array([1, 0])), [-2.0, 0.0])


def test_margin_shrinkage_recovers_line():
    g = np.random.default_rng(0)
    n, c = 20_000, 5
    dense = g.standard_normal((n, c)) * 3
    order = np.argsort(-dense, axis=1)
    i1, i2 = order[:, 0], order[:, 1]
    m = dense[np.arange(n), i1] - dense[np.arange(n), i2]
    comp = dense.copy()
    comp[np.arange(n), i1] = dense[np.arange(n), i2] + 0.6 * m - 0.2 + 0.5 * g.standard_normal(n)
    fit = fit_margin_shrinkage(dense, comp)
    assert abs(fit.slope - 0.6) < 0.02 and abs(fit.offset + 0.2) < 0.03 and abs(fit.spread - 0.5) < 0.02
    p = shrinkage_flip_probability(dense, fit)
    assert np.all(np.diff(p[np.argsort(m)]) <= 1e-12)  # monotone decreasing in the margin


def test_el2n():
    z = np.array([[10.0, 0.0], [0.0, 10.0]])
    s = el2n(z, np.array([0, 0]))
    assert s[0] < 1e-3 and np.isclose(s[1], np.sqrt(2), atol=1e-3)
    assert np.allclose(el2n(np.stack([z, z]), np.array([0, 0])), s)


def test_forgetting_events():
    correct = np.array([[1, 0, 0], [0, 0, 1], [1, 0, 1], [0, 0, 1]], dtype=bool)  # (T=4, N=3)
    counts, never = forgetting_events(correct)
    assert counts.tolist() == [2, 0, 0] and never.tolist() == [False, True, False]
    assert forgetting_score(correct).tolist() == [2.0, 3.0, 0.0]


def test_last_layer_grad_norm_matches_autograd():
    g = torch.Generator().manual_seed(0)
    h = torch.randn(7, 5, generator=g, dtype=torch.float64)
    lin = torch.nn.Linear(5, 4).double()
    y = torch.tensor([0, 1, 2, 3, 0, 1, 2])
    expected = []
    for i in range(7):
        lin.zero_grad()
        F.cross_entropy(lin(h[i : i + 1]), y[i : i + 1]).backward()
        expected.append(torch.sqrt(lin.weight.grad.pow(2).sum() + lin.bias.grad.pow(2).sum()).item())
    logits = lin(h).detach().numpy()
    assert np.allclose(last_layer_grad_norm(logits, h.numpy(), y.numpy()), expected, atol=1e-10)
    full = per_example_grad_norm(lin.float(), h.float(), y)  # a lone linear layer: same quantity
    assert np.allclose(full, expected, atol=1e-4)


# ------------------------------------------------------------------ spectral baselines

def test_tail_residual_and_vim(toy):
    feats, W, b = toy
    basis = fit_basis(feats, tau=0.95)
    assert np.allclose(tail_residual_norm(project_features(feats, basis, "head"), basis), 0.0, atol=1e-8)
    vim = ViM(W, b, dim=4).fit(feats)
    assert np.allclose(feats @ W.T + b, (feats - vim.origin) @ W.T, atol=1e-6)  # bias-free after the offset
    train_logits = feats @ W.T + b
    assert np.isclose((vim.alpha * vim.residual(feats)).mean(), train_logits.max(axis=1).mean())
    far = feats + 50.0 * basis.tail[:, 0]  # push along a low-variance direction → more atypical
    assert np.mean(vim.score(far) > vim.score(feats)) > 0.95


def test_fine_flags_mislabeled():
    g = np.random.default_rng(0)
    c, per, d = 4, 200, 16
    centers = np.eye(d)[:c] * 8.0
    y_clean = np.repeat(np.arange(c), per)
    feats = centers[y_clean] + g.standard_normal((c * per, d))
    y_obs = y_clean.copy()
    noisy = g.choice(len(y_obs), 80, replace=False)
    y_obs[noisy] = (y_obs[noisy] + 1) % c
    f = fine_alignment(feats, y_obs, c)
    assert np.median(f[noisy]) < 0.1 * np.median(np.delete(f, noisy))


def test_vog_shapes_and_normalization():
    torch.manual_seed(0)
    nets = [torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 4 * 4, 3)) for _ in range(3)]
    x = torch.randn(12, 3, 4, 4)
    y = torch.arange(12) % 3
    s = vog(nets, x, y)
    assert s.shape == (12,)
    for k in range(3):
        assert abs(s[y.numpy() == k].mean()) < 1e-9
    raw = vog(nets, x, y, class_normalize=False)
    assert np.all(raw >= 0)
    with pytest.raises(ValueError):
        vog(nets[:1], x, y)
    # identical checkpoints → zero variance
    assert np.allclose(vog([nets[0], nets[0]], x, y, class_normalize=False), 0.0)


def test_softmax_sanity():  # guards the scipy import used across modules
    assert np.allclose(softmax(np.zeros((2, 3)), axis=1), 1 / 3)
