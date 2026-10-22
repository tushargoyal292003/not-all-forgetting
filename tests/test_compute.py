import numpy as np
import pytest

from ctail.eval.flip_prediction import ORIENTATION
from ctail.scores.compute import dense_scores, load_scores, save_scores


@pytest.fixture
def fake_dump(tmp_path):
    """A dense-run dump directory with the files `ctail.train` writes, filled with synthetic data."""
    g = np.random.default_rng(0)
    c, d = 5, 16
    W, b = g.standard_normal((c, d)).astype(np.float32), g.standard_normal(c).astype(np.float32)
    scales = np.concatenate([np.full(3, 5.0), np.full(d - 3, 0.3)])
    sizes = {"train": 400, "val": 100, "test": 120}
    for split, n in sizes.items():
        feats = (g.standard_normal((n, d)) * scales + 1.0).astype(np.float16)
        np.save(tmp_path / f"{split}_features.npy", feats)
        np.save(tmp_path / f"{split}_logits.npy", (feats.astype(np.float32) @ W.T + b).astype(np.float16))
    np.savez(tmp_path / "head.npz", weight=W, bias=b)
    y_tr, y_va = g.integers(0, c, 400), g.integers(0, c, 100)
    np.savez(tmp_path / "labels.npz", train_y_obs=y_tr, train_y_clean=y_tr, val_y_obs=y_va, val_y_clean=y_va)
    np.save(tmp_path / "train_logits_ep10.npy", g.standard_normal((400, c)).astype(np.float16))
    np.save(tmp_path / "train_correct_history.npy", g.random((6, 400)) < 0.5)
    return tmp_path, sizes


def test_dense_scores_cover_every_baseline(fake_dump, tmp_path):
    dump, sizes = fake_dump
    scores = dense_scores(dump, tau=0.95)
    for split, n in sizes.items():
        s = scores[split]
        assert all(len(v) == n for v in s.values())
        expected = {k for k in ORIENTATION if k not in ("shrinkage", "vog")} - ({"el2n", "forgetting"} if split != "train" else set())
        assert expected <= set(s)
        assert np.all(s["margin"] >= 0) and np.all((s["head_disagrees"] == 0) | (s["head_disagrees"] == 1))
    assert int(scores["_basis"]["k"]) == 3
    path = tmp_path / "scores.npz"
    save_scores(scores, path)
    back = load_scores(path)
    assert np.array_equal(back["val"]["srs"], scores["val"]["srs"])


def test_head_vote_matches_counterfactual_on_eval_splits(fake_dump):
    dump, _ = fake_dump
    s = dense_scores(dump)["val"]
    # On val/test the pseudo-label is ŷ, so "head disagrees" is exactly the counterfactual tail flag.
    assert np.array_equal(s["head_disagrees"], s["counterfactual"])
