import importlib.util

import numpy as np

from ctail.utils.paths import REPO_ROOT

spec = importlib.util.spec_from_file_location("e6_deferral", REPO_ROOT / "scripts" / "e6_deferral.py")
e6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e6)


def _toy(n=400, k=5, seed=0):
    rng = np.random.default_rng(seed)
    dense = rng.normal(size=(n, k)) * 3
    comp = dense + rng.normal(scale=1.0, size=(n, k))
    y = np.where(rng.random(n) < 0.8, dense.argmax(1), rng.integers(0, k, n))
    return dense, comp, y


def test_model_rows_oracle_bounds_and_certificate():
    dense, comp, y = _toy()
    margin = np.sort(dense, 1)[:, -1] - np.sort(dense, 1)[:, -2]
    risk = {"margin": -margin, "random": np.random.default_rng(1).random(len(y))}
    rows = dict(e6.model_rows(risk, dense, comp, y, dense, comp))  # calibrate on the same inputs
    assert rows["acc_at:0:margin"] == rows["base:comp_acc"]
    assert rows["acc_at:50:oracle"] >= max(rows["acc_at:50:margin"], rows["acc_at:50:random"])
    assert rows["aurc:oracle"] <= min(rows["aurc:margin"], rows["aurc:random"], rows["aurc:comp_msp"])
    # with ε̂ the max perturbation on these very inputs, every changed prediction must be deferred
    assert rows["cert100:change_recall"] == 1.0 and rows["cert100:harmful_recall"] == 1.0
    assert rows["cert99:frac_deferred"] <= rows["cert100:frac_deferred"]


def test_e6_table_and_figure_from_written_rows(tmp_path):
    import sys

    from ctail.utils.results import append_results

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import make_figures
    import make_tables

    rows = []
    for seed in (0, 1):
        dense, comp, y = _toy(seed=seed)
        margin = np.sort(dense, 1)[:, -1] - np.sort(dense, 1)[:, -2]
        risk = {"margin": -margin, "msp": -margin, "entropy": -margin, "srs_abs": margin,
                "random": np.random.default_rng(seed).random(len(y))}
        base = {"run_id": f"ir1_c100n__resnet18_cifar__s{seed}", "dataset": "cifar100", "condition": "ir1_c100n",
                "model": "resnet18_cifar", "seed": seed, "compression": "ptq_w_3", "level": "3", "calib_seed": "",
                "split": "val"}
        rows += [{**base, "metric": m, "value": v} for m, v in e6.model_rows(risk, dense, comp, y, dense, comp)]
    append_results(rows, tmp_path / "e6_deferral.csv.gz")
    tables = make_tables.main(["e6", "--results", str(tmp_path)])
    figs = make_figures.main(["deferral", "--results", str(tmp_path), "--panels", "ir1_c100n:ptq_w_3"])
    assert [p.name for p in tables] == ["e6.md", "e6.tex"] and len(figs) == 3
    md = (tmp_path / "tables" / "e6.md").read_text()
    assert "| Oracle | both + labels |" in md and "PTQ weight-only" in md
    assert make_figures.tag_label("prune_global_0.9_ft1") == "Magnitude pruning 90%, 1 ep FT"
