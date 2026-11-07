import importlib.util

import numpy as np
import pandas as pd

from ctail.utils.paths import REPO_ROOT

spec = importlib.util.spec_from_file_location("go_no_go", REPO_ROOT / "scripts" / "go_no_go.py")
gng = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gng)


def _rows(run, seed, comp, level, split, metric, value):
    return {"run_id": run, "seed": seed, "compression": comp, "level": level, "split": split, "metric": metric, "value": value}


def test_criterion1_needs_accuracy_and_separated_cis():
    rows = []
    for s in (0, 1):
        run = f"ir1_c100n__resnet18_cifar__s{s}"
        rows.append(_rows(run, s, "none", np.nan, "val", "top1_clean", 0.55))
        for comp, top1, um, dmg in (("good", 0.545, 0.18, 0.05), ("lossy", 0.50, 0.30, 0.05), ("overlap", 0.55, 0.051, 0.05)):
            rows += [_rows(run, s, comp, 1.0, "val", "top1_clean", top1),
                     _rows(run, s, comp, 1.0, "train", "unmemorization_rate", um),
                     _rows(run, s, comp, 1.0, "train", "clean_damage_rate", dmg),
                     _rows(run, s, comp, 1.0, "train", "n_memorized", 18000),
                     _rows(run, s, comp, 1.0, "train", "n_clean_correct", 27000)]
    c1 = gng.criterion1(pd.DataFrame(rows)).set_index("compression")
    assert c1.loc["good", "passes"].all()
    assert not c1.loc["lossy", "passes"].any()      # 5 points worse than dense
    assert not c1.loc["overlap", "passes"].any()    # CIs overlap
    assert np.allclose(c1.loc["good", "d_top1"], -0.005)


def test_criterion2_counts_harmful_flips_by_group(tmp_path):
    y = np.repeat(np.arange(100), 2)                       # 2 val examples per class
    dense = np.eye(100)[y]                                 # dense always right
    comp_pred = y.copy()
    comp_pred[y >= 66] = 0                                 # compressed breaks every tail example
    run = tmp_path / "ir100_clean__resnet18_cifar__s0"
    (run / "dense").mkdir(parents=True)
    (run / "tagA").mkdir()
    np.save(run / "dense" / "val_logits.npy", dense)
    np.savez(run / "dense" / "labels.npz", val_y_clean=y)
    np.save(run / "tagA" / "val_logits.npy", np.eye(100)[comp_pred])
    c2 = gng.criterion2(tmp_path).iloc[0]
    assert c2.harm_tail == 68 and c2.harm_head == 0 and c2.rate_tail == 1.0
    assert np.isclose(c2.d_top1, -68 / 200)
