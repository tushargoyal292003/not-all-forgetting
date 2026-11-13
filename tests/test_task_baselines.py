import importlib.util

import numpy as np

from ctail.utils.paths import REPO_ROOT
from ctail.utils.results import RESULTS_COLUMNS

spec = importlib.util.spec_from_file_location("task_baselines", REPO_ROOT / "scripts" / "task_baselines.py")
tb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tb)


def test_majority_and_linear_probe_on_separable_data():
    g = np.random.default_rng(0)
    centers = g.normal(0, 5, (4, 8))
    y_tr, y_va = g.integers(0, 4, 400), g.integers(0, 4, 200)
    x_tr, x_va = centers[y_tr] + g.normal(size=(400, 8)), centers[y_va] + g.normal(size=(200, 8))
    pred, c, converged = tb.fit_linear(x_tr, y_tr, x_va, y_va)
    assert np.mean(pred == y_va) > 0.95 and c in tb.C_GRID and converged
    assert (tb.majority(np.array([2, 2, 1]), 5) == 2).all()


def test_rows_follow_results_schema():
    y = np.repeat(np.arange(100), 2)
    rows = tb.rows_for("ir1_c100n__majority", "ir1_c100n", "majority", 0, np.zeros_like(y), y, y, {})
    assert {r["metric"] for r in rows} >= {"top1_clean", "acc_tail_clean", "acc_observed"}
    assert set(rows[0]) | {"git_commit", "timestamp"} == set(RESULTS_COLUMNS)
    assert np.isclose(next(r["value"] for r in rows if r["metric"] == "top1_clean"), 0.01)
