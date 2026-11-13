import importlib.util

import numpy as np

from ctail.utils.paths import REPO_ROOT

spec = importlib.util.spec_from_file_location("error_gallery", REPO_ROOT / "scripts" / "error_gallery.py")
eg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eg)


def test_select_flip_types(tmp_path):
    #           memorized+fixed  memorized+kept  clean damage  clean kept  not memorized
    y = np.array([0, 1, 2, 3, 4])
    y_obs = np.array([5, 6, 2, 3, 7])
    dense = np.array([5, 6, 2, 3, 4])
    comp = np.array([0, 6, 9, 3, 4])
    run = tmp_path / "run"
    (run / "dense").mkdir(parents=True)
    (run / "tag").mkdir()
    np.savez(run / "dense" / "labels.npz", train_y_obs=y_obs, train_y_clean=y)
    np.save(run / "dense" / "train_logits.npy", np.eye(10)[dense])
    np.save(run / "tag" / "train_logits.npy", np.eye(10)[comp])
    np.save(run / "dense" / "train_pool_idx.npy", np.arange(100, 105))
    assert eg.select(run, "tag", "unmem")["pool_idx"].tolist() == [100]
    assert eg.select(run, "tag", "still_mem")["pool_idx"].tolist() == [101]
    assert eg.select(run, "tag", "clean_damage")["pool_idx"].tolist() == [102]
