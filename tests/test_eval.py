import numpy as np
import pytest

from ctail.eval.bootstrap import bootstrap_ci, paired_test
from ctail.eval.calibration import adaptive_ece, ece
from ctail.eval.deferral import (
    aurc, certified_margin_threshold, deferral_curve, deferral_summary, oracle_risk,
)
from ctail.eval.flip_prediction import auroc_auprc, auroc_within_bins, partial_spearman, risk_scores
from ctail.eval.flips import (
    TEST_TYPES, classify_test_flips, exact_rate_test, flip_counts, h1_summary, permutation_test, train_flips,
)
from ctail.eval.metrics import group_accuracy, macro_accuracy, task_metrics, worst_group_accuracy
from ctail.eval.spectral import band_accuracy, rank_energy, rank_sqnr
from ctail.scores.srs import fit_basis


@pytest.fixture(scope="module")
def preds():
    g = np.random.default_rng(0)
    n, c = 5000, 100
    y = g.integers(0, c, n)
    dense = np.where(g.random(n) < 0.7, y, g.integers(0, c, n))
    comp = np.where(g.random(n) < 0.9, dense, g.integers(0, c, n))
    return y, dense, comp


# ------------------------------------------------------------------ flip taxonomy

def test_flip_taxonomy_sums_to_n(preds):
    """the project brief test: flip taxonomy counts sum to N."""
    y, dense, comp = preds
    counts = flip_counts(y, dense, comp)
    assert sum(counts.values()) == len(y)
    assert set(counts) == set(TEST_TYPES)


def test_flip_taxonomy_cases():
    y = np.array([0, 0, 0, 0, 0])
    d = np.array([0, 0, 1, 1, 1])
    c = np.array([0, 2, 0, 2, 1])
    assert [TEST_TYPES[k] for k in classify_test_flips(y, d, c)] == list(TEST_TYPES)


def test_train_flips_definitions():
    y_clean = np.array([0, 0, 0, 0, 1, 1])
    y_obs = np.array([1, 1, 1, 0, 1, 1])
    dense = np.array([1, 1, 2, 0, 1, 1])   # ex0, ex1 memorized; ex2 noisy but not memorized
    comp = np.array([0, 3, 2, 2, 1, 0])
    f = train_flips(y_obs, y_clean, dense, comp)
    assert f.memorized.tolist() == [True, True, False, False, False, False]
    assert f.unmemorized.tolist() == [True, False, False, False, False, False]
    assert f.clean_correct.tolist() == [False, False, False, True, True, True]
    assert f.clean_damage.tolist() == [False, False, False, True, False, True]
    assert f.unmemorization_rate == 0.5 and np.isclose(f.clean_damage_rate, 2 / 3)
    assert f.to_true_share == 0.5


def test_h1_tests_detect_unmemorization():
    g = np.random.default_rng(0)
    n, c = 20_000, 100
    y_clean = g.integers(0, c, n)
    y_obs = np.where(g.random(n) < 0.4, (y_clean + g.integers(1, c, n)) % c, y_clean)
    dense = y_obs.copy()                                     # fully memorized
    noisy = y_obs != y_clean
    comp = dense.copy()
    revert = noisy & (g.random(n) < 0.3)                     # 30% of memorized go back to y*
    comp[revert] = y_clean[revert]
    damage = ~noisy & (g.random(n) < 0.03)                   # 3% clean damage
    comp[damage] = (y_clean[damage] + 1) % c
    s = h1_summary(train_flips(y_obs, y_clean, dense, comp), num_classes=c)
    assert abs(s["unmemorization_rate"] - 0.3) < 0.02 and abs(s["clean_damage_rate"] - 0.03) < 0.01
    assert s["p_perm"] < 1e-6 and s["p_to_true"] < 1e-6


def test_exact_test_matches_permutation():
    g = np.random.default_rng(1)
    a, b = g.random(60) < 0.5, g.random(80) < 0.35
    assert abs(exact_rate_test(a, b) - permutation_test(a, b, 20_000, seed=2)) < 0.02


# ------------------------------------------------------------------ metrics, calibration, uncertainty

def test_task_metrics():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 1, 1, 1, 0, 0])
    assert np.isclose(macro_accuracy(y, p, 3), (0.5 + 1 + 0) / 3)
    m = task_metrics(np.arange(100), np.arange(100), 100)
    assert m["top1"] == 1.0 and m["acc_tail"] == 1.0
    ga = group_accuracy(np.arange(100), np.where(np.arange(100) >= 66, -1, np.arange(100)), 100)
    assert ga["acc_head"] == 1.0 and ga["acc_tail"] == 0.0
    assert worst_group_accuracy(y, p, np.array([0, 0, 1, 1, 2, 2])) == 0.0


def test_ece_perfect_and_overconfident():
    labels = np.zeros(1000, dtype=int)
    confident_right = np.tile([20.0, 0.0], (1000, 1))
    assert ece(confident_right, labels) < 1e-6
    wrong = np.tile([0.0, 20.0], (1000, 1))
    assert ece(wrong, labels) > 0.99 and adaptive_ece(wrong, labels) > 0.99


def test_bootstrap_and_paired():
    x = np.random.default_rng(0).normal(1.0, 1.0, 2000)
    point, lo, hi = bootstrap_ci(np.mean, x, n_resamples=500)
    assert lo < point < hi and lo < 1.0 < hi
    out = paired_test(np.array([70.0, 71.0, 70.5]), np.array([69.0, 70.2, 69.4]))
    assert out["mean_diff"] < 0 and 0 <= out["p_ttest"] <= 1


# ------------------------------------------------------------------ flip prediction

def test_auroc_orientation_and_within_bins():
    g = np.random.default_rng(0)
    n = 4000
    margin = g.exponential(1.0, n)
    extra = g.standard_normal(n)
    flip = g.random(n) < 1 / (1 + np.exp(3 * margin - 2 * extra))  # depends on margin AND extra
    risk = risk_scores({"margin": margin, "srs": extra})
    auc_margin, _ = auroc_auprc(risk["margin"], flip)
    auc_extra, _ = auroc_auprc(risk["srs"], flip)
    assert auc_margin > 0.7 and auc_extra > 0.6
    within = auroc_within_bins(risk["srs"], flip, margin)
    assert within["weighted_mean"] > 0.6                     # signal beyond margin
    within_m = auroc_within_bins(risk["margin"], flip, margin)
    assert within_m["weighted_mean"] < auc_margin            # margin loses most power inside its own bins
    rho, p = partial_spearman(extra, flip.astype(float), margin)
    assert rho > 0.1 and p < 1e-6
    rho0, _ = partial_spearman(g.standard_normal(n), flip.astype(float), margin)
    assert abs(rho0) < 0.06
    empty = auroc_within_bins(np.array([]), np.array([], dtype=bool), np.array([]))  # e.g. no memorized examples
    assert np.isnan(empty["weighted_mean"]) and empty["n_bins_used"] == 0


# ------------------------------------------------------------------ deferral

def test_deferral_curve_endpoints_and_oracle(preds):
    y, dense, comp = preds
    f, acc = deferral_curve(np.zeros(len(y)), dense, comp, y)
    assert np.isclose(acc[0], np.mean(comp == y)) and np.isclose(acc[-1], np.mean(dense == y))
    fo, acco = deferral_curve(oracle_risk(dense, comp, y), dense, comp, y)
    assert acco.max() >= max(acc[0], acc[-1])
    assert aurc(fo, acco) <= aurc(*deferral_curve(np.random.default_rng(0).random(len(y)), dense, comp, y))
    s = deferral_summary(oracle_risk(dense, comp, y), dense, comp, y)
    assert {"aurc", "acc_at_5pct", "acc_at_10pct"} <= set(s)


def test_certified_margin_threshold():
    dense = np.zeros((10, 3))
    comp = dense.copy()
    comp[3, 1] = 0.25
    assert np.isclose(certified_margin_threshold(dense, comp), 0.5)


# ------------------------------------------------------------------ spectral diagnostics

def test_rank_energy_sqnr_band_accuracy():
    g = np.random.default_rng(0)
    feats = g.standard_normal((3000, 8)) * np.array([5, 4, 3, 2, 1, 0.5, 0.2, 0.1])
    basis = fit_basis(feats)
    energy = rank_energy(feats, basis)
    assert np.allclose(energy, basis.eigvals * (len(feats) - 1) / len(feats), rtol=1e-6)
    noisy = feats + 0.05 * g.standard_normal(feats.shape)
    sqnr = rank_sqnr(feats, noisy, basis)
    assert sqnr[0] > sqnr[-1]  # equal noise hurts low-variance ranks most
    W, b = np.eye(8)[:2] * 3, np.zeros(2)
    y = (feats @ W.T).argmax(1)
    acc = band_accuracy(feats, W, b, basis, y, [(0, 8), (6, 8)])
    assert acc["band_0_8"] == 1.0 and acc["band_6_8"] < 0.9
