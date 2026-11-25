"""make_figures.py and make_tables.py on small synthetic results CSVs written by the real results writer."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ctail.utils.results import append_results

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_figures  # noqa: E402
import make_tables  # noqa: E402

SEEDS = (0, 1)
GRID = [f"ir{ir}_{noise}" for ir in (1, 10, 100) for noise in ("clean", "sym20", "sym40")]
CONDITIONS = GRID + ["ir1_c100n"]
# (compression, level, calib_seed, strength): strength scales the synthetic effect
COMPRESSED = [("ptq_w", "8", "", 1), ("ptq_w", "4", "", 2), ("ptq_w8a8", "8", "0", 1), ("ptq_w8a8", "8", "1", 1),
              ("prune_global", "0.5", "", 1), ("prune_global", "0.9", "", 3), ("prune_global+ft1", "0.9", "", 2),
              ("svd", "0.5", "", 2)]


def base(cond, seed, compression="none", level="", calib_seed=""):
    return {"run_id": f"{cond}__resnet18_cifar__s{seed}", "dataset": "cifar100", "condition": cond,
            "model": "resnet18_cifar", "seed": seed, "compression": compression, "level": level,
            "calib_seed": calib_seed}


def dense_tail(seed):
    return 0.40 + 0.02 * seed


def metrics_rows(dense=True):
    rows = []
    for cond in CONDITIONS:
        noisy = not cond.endswith("clean")
        for seed in SEEDS:
            if dense:
                rows.append({**base(cond, seed), "split": "val", "metric": "acc_tail_clean", "value": dense_tail(seed)})
            for comp, level, calib, k in COMPRESSED:
                b = base(cond, seed, comp, level, calib)
                rows += [{**b, "split": "val", "metric": "acc_tail_clean",
                          "value": dense_tail(seed) - 0.01 * k - 0.005 * seed},
                         {**b, "split": "train", "metric": "unmemorization_rate",
                          "value": 0.1 * k + 0.01 * seed if noisy else float("nan")},
                         {**b, "split": "train", "metric": "clean_damage_rate", "value": 0.02 * k}]
    return rows


def e3_rows():
    rows = []
    for cond in ("ir100_clean", "ir1_c100n"):
        noisy = cond.endswith("c100n")
        for seed in SEEDS:
            arms = [("truncate_tail", "", 1, 0.5), ("truncate_head", "", 1, 1.0)]
            arms += [(f"noise_{sub}", str(s), 2, s * w) for s in (0.1, 0.5, 1.0) for sub, w in (("tail", 0.3), ("head", 0.1))]
            for name, level, draws, effect in arms:
                for d in range(draws):
                    b = base(cond, seed, f"{name}#{d}", level)
                    rows += [{**b, "split": "train", "metric": "churn", "value": effect},
                             {**b, "split": "train", "metric": "unmemorization_rate",
                              "value": effect / 2 if noisy else float("nan")},
                             {**b, "split": "train", "metric": "clean_damage_rate", "value": effect / 5},
                             {**b, "split": "val", "metric": "rate_harmful_clean", "value": effect / 4}]
            rows.append({**base(cond, seed, "basis", "0.95"), "split": "train", "metric": "head_dim_k", "value": 40 + seed})
    return rows


def e4_rows():
    rows = []
    for cond in ("ir100_clean", "ir1_c100n"):
        for seed in SEEDS:
            for tag, level in (("ptq_w_4", "4"), ("prune_global_0.9_ft0", "0.9")):
                b = base(cond, seed, tag, level)
                for split, target in (("val", "harmful"), ("val", "beneficial"), ("train", "unmem")):
                    undefined = target == "unmem" and cond.endswith("clean")
                    for score, auc in (("srs", 0.80), ("margin", 0.70), ("random", 0.50)) + (
                            (("el2n", 0.60),) if split == "train" else ()):
                        v = float("nan") if undefined else auc + 0.01 * seed
                        rows += [{**b, "split": split, "metric": f"{target}:auroc:{score}", "value": v},
                                 {**b, "split": split, "metric": f"{target}:auroc_in_margin_deciles:{score}",
                                  "value": v - 0.1},
                                 {**b, "split": split, "metric": f"{target}:auprc:{score}", "value": v / 4}]
                    rows.append({**b, "split": split, "metric": f"{target}:base_rate:-", "value": 0.05})
    return rows


@pytest.fixture
def results(tmp_path):
    append_results(metrics_rows(), tmp_path / "metrics.csv")
    append_results(e3_rows(), tmp_path / "e3_subspace.csv")
    append_results(e4_rows(), tmp_path / "e4_flip_prediction.csv.gz")
    return tmp_path


def test_every_output_is_created(results):
    written = make_figures.main(["all", "--results", str(results)])
    written += make_tables.main(["e4", "--results", str(results)])
    expected = [results / "figures" / f"{fig}{ext}" for fig in ("fig1", "fig2", "fig3")
                for ext in (".pdf", ".png", "_data.csv")]
    expected += [results / "tables" / f"{name}{ext}" for name in ("e4", "e4_compact", "e4_ir100_clean", "e4_ir1_c100n")
                 for ext in (".md", ".tex")]
    assert sorted(written) == sorted(expected)
    for path in expected:
        assert path.stat().st_size > 0, path
    assert (results / "figures" / "fig1.pdf").read_bytes().startswith(b"%PDF")


def test_missing_inputs_print_todo(tmp_path, capsys):
    assert make_figures.main(["all", "--results", str(tmp_path)]) == []
    assert make_tables.main(["all", "--results", str(tmp_path)]) == []
    out = capsys.readouterr().out
    for name in ("fig1", "fig2", "fig3", "e4"):
        assert f"TODO(result): {name}:" in out
    assert not (tmp_path / "figures").exists() and not (tmp_path / "tables").exists()


def test_fig1_pairs_tail_change_with_the_same_seeds_dense_run(results):
    make_figures.main(["fig1", "--results", str(results)])
    data = pd.read_csv(results / "figures" / "fig1_data.csv", dtype={"level": str})
    row = data[(data.condition == "ir1_c100n") & (data.compression == "ptq_w") & (data.level == "4")
               & (data.quantity == "delta_acc_tail_clean")].iloc[0]
    deltas = [-100 * (0.01 * 2 + 0.005 * s) for s in SEEDS]  # pts
    assert row["mean"] == pytest.approx(np.mean(deltas))
    assert row["std"] == pytest.approx(np.std(deltas, ddof=1))
    assert row["n"] == len(SEEDS)
    # strength axis runs mildest → strongest: 8 bits before 4 bits, 50% sparsity before 90%
    pos = data.drop_duplicates(["compression", "level"]).set_index(["compression", "level"]).position
    assert pos["ptq_w", "8"] == 1 and pos["ptq_w", "4"] == 2
    assert pos["prune_global", "0.5"] == 1 and pos["prune_global", "0.9"] == 2
    # W8A8 calibration seeds are averaged within a seed, so each seed counts once
    w8a8 = data[(data.compression == "ptq_w8a8") & (data.quantity == "clean_damage_rate")]
    assert set(w8a8.n) == {len(SEEDS)}
    # clean LT has no memorized examples: un-memorization is NaN there, not zero
    clean = data[(data.condition == "ir100_clean") & (data.quantity == "unmemorization_rate")]
    assert clean["mean"].isna().all() and (clean.n == 0).all()


def test_missing_dense_rows_leave_a_todo_but_still_draw_h1(tmp_path, capsys):
    append_results(metrics_rows(dense=False), tmp_path / "metrics.csv")
    written = make_figures.main(["fig1", "--results", str(tmp_path)])
    assert tmp_path / "figures" / "fig1.pdf" in written
    assert "TODO(result): fig1: no dense (compression=none) val acc_tail_clean rows for ir1_c100n" in capsys.readouterr().out
    data = pd.read_csv(tmp_path / "figures" / "fig1_data.csv")
    assert "delta_acc_tail_clean" not in set(data.quantity)


def test_fig2_grid_cells(results):
    make_figures.main(["fig2", "--results", str(results), "--compression", "prune_global", "--level", "0.90"])
    data = pd.read_csv(results / "figures" / "fig2_data.csv")
    assert set(data.condition) == set(GRID)  # ir1_c100n is off the grid
    unmem = data[(data.condition == "ir10_sym40") & (data.quantity == "unmemorization_rate")].iloc[0]
    assert unmem["mean"] == pytest.approx(100 * np.mean([0.3 + 0.01 * s for s in SEEDS]))


def test_fig3_averages_draws_then_seeds(results):
    make_figures.main(["fig3", "--results", str(results)])
    data = pd.read_csv(results / "figures" / "fig3_data.csv", dtype={"level": str}, keep_default_na=False)
    data["mean"] = pd.to_numeric(data["mean"], errors="coerce")  # undefined rates are written as ""
    churn = data[(data.condition == "ir1_c100n") & (data.metric == "churn")].set_index(["intervention", "level"])
    assert churn.loc[("noise_tail", "0.5"), "mean"] == pytest.approx(100 * 0.5 * 0.3)
    assert churn.loc[("truncate_head", ""), "mean"] == pytest.approx(100.0)
    assert set(data.intervention) == {"truncate_tail", "truncate_head", "noise_tail", "noise_head"}


def test_e4_table_values_and_bold(results):
    make_tables.main(["e4", "--results", str(results)])
    md = (results / "tables" / "e4.md").read_text()
    srs = next(line for line in md.splitlines() if line.startswith("| SRS (signed)"))
    expected = np.std([0.80, 0.81] * 4, ddof=1)
    assert f"**0.805 ± {expected:.3f}**" in srs  # best on harmful AUROC, over 2 conditions × 2 seeds × 2 models
    el2n = next(line for line in md.splitlines() if line.startswith("| EL2N"))
    assert el2n.split(" | ")[1] == make_tables.NA_CELL  # train-only score: no val harmful AUROC
    assert "8 compressed models from 4 dense runs" in md
    clean = (results / "tables" / "e4_ir100_clean.tex").read_text()
    assert r"\toprule" in clean and r"$0.805 \pm" in clean
    # no positives on clean data: the un-memorization columns are n/a, not TODO
    srs_clean = next(line for line in clean.splitlines() if line.startswith("SRS (signed)"))
    assert srs_clean.count(make_tables.NA_CELL) == 2 and "TODO" not in srs_clean


def test_reruns_keep_the_latest_row(tmp_path, capsys):
    row = {**base("ir1_c100n", 0, "ptq_w", "4"), "split": "train", "metric": "clean_damage_rate"}
    append_results([{**row, "value": 0.1}, {**row, "value": 0.2}], tmp_path / "metrics.csv")
    df = make_figures.read_results(tmp_path / "metrics.csv")
    assert len(df) == 1 and df.value.iloc[0] == pytest.approx(0.2)
    assert "1 keys have rows with different values" in capsys.readouterr().out


def mech_rows():
    rows = []
    settings = [("dense", "0", 0.0), ("magnitude", "0.9", 0.2), ("random", "0.5", 0.2), ("noise", "0.9", 0.0),
                ("noise4", "0.9", 0.1)]
    for seed in SEEDS:
        for arm, level, effect in settings:
            for budget, eps in ((1, (0, 0.125, 0.25, 0.5, 1)), (5, (1, 2, 3, 4, 5))):
                if arm == "noise4" and budget == 5:
                    continue
                b = base("ir1_c100n", seed, f"mech_{arm}_b{budget}", level)
                for ep in eps:
                    vals = {"unmemorization_rate": effect / (1 + ep), "clean_damage_rate": effect / (2 + ep),
                            "top1_clean": 0.50 + 0.01 * seed + (0 if ep == 0 else effect / 10)}
                    if ep == 0:
                        vals.update(churn=min(1.0, 4 * effect), bn_churn=3 * effect, bn_still_memorized_rate=1 - 3 * effect)
                    rows += [{**b, "split": "val" if m == "top1_clean" else "train", "metric": f"{m}@{ep:g}", "value": v}
                             for m, v in vals.items()]
                rows.append({**b, "split": "train", "metric": "wall_clock_s", "value": 1.0})
    return rows


def test_mechanism_figure_and_table(tmp_path):
    append_results(mech_rows(), tmp_path / "mechanism.csv.gz")
    written = make_figures.main(["mechanism", "--results", str(tmp_path)])
    written += make_tables.main(["mechanism", "--results", str(tmp_path)])
    assert sorted(p.name for p in written) == ["mechanism.md", "mechanism.pdf", "mechanism.png", "mechanism_data.csv"]
    data = pd.read_csv(tmp_path / "figures" / "mechanism_data.csv")
    scatter = data[data.panel == "unmem_after_1ep_vs_bn_churn_step0"].set_index("setting")
    assert scatter.loc["noise ×4 (90% norm)", "x_mean"] == pytest.approx(30.0)  # bn_churn, not raw churn
    assert scatter.loc["magnitude 90%", "mean"] == pytest.approx(10.0)  # un-mem after 1 epoch = 0.2 / 2
    table = (tmp_path / "tables" / "mechanism.md").read_text()
    row = next(line for line in table.splitlines() if line.startswith("| magnitude 90% |"))
    cells = [c.strip() for c in row.strip("|").split("|")]
    # changed 60%, kept 40%; after 1 epoch un-mem 10%, damage 6.7%, val +2 pts (paired with the seed's dense val);
    # after 5 epochs un-mem 0.2 / 6 = 3.3%
    assert cells[1:7] == ["60.0 ± 0.0", "40.0 ± 0.0", "10.0 ± 0.0", "6.7 ± 0.0", "+2.0 ± 0.0", "3.3 ± 0.0"]
    assert next(line for line in table.splitlines() if line.startswith("| noise ×4")).endswith("| — | — | — |")


def test_early_stop_table(tmp_path):
    append_results(mech_rows(), tmp_path / "mechanism.csv.gz")
    es = []
    for seed in SEEDS:
        def row(comp, level, split, metric, value):
            return {**base("ir1_c100n", seed, comp, level), "split": split, "metric": metric, "value": value}
        es += [row("early_stop", 40 + seed, "train", "unmemorization_rate", 0.30),
               row("early_stop", 40 + seed, "train", "clean_damage_rate", 0.05),
               row("early_stop", 40 + seed, "val", "top1_clean", 0.55 + 0.01 * seed),
               row("dense", 200, "val", "top1_clean", 0.50 + 0.01 * seed),
               row("dense_rerun", 200, "val", "top1_clean", 0.49 + 0.01 * seed),  # a different model (agreement < 1)
               row("dense_rerun", 200, "val", "agreement_with_dense", 0.999 - 0.001 * seed)]
        es += [row("early_stop_curve", ep, "val", "top1_clean", v + 0.01 * seed)
               for ep, v in ((1, 0.30), (2, 0.57), (3, 0.49))]
    append_results(es, tmp_path / "early_stop.csv.gz")
    assert make_tables.main(["all", "--results", str(tmp_path)]) and not (tmp_path / "tables" / "early_stop.md").exists()
    try:
        written = make_tables.main(["early_stop", "--results", str(tmp_path), "--scope", "paper"])
    finally:
        make_figures.set_scope("course")
    assert [p.name for p in written] == ["early_stop.md"]
    lines = (tmp_path / "tables" / "paper" / "early_stop.md").read_text().splitlines()
    stopped = next(line for line in lines if "| Early-stopped |" in line)
    assert "epoch 40–41 of 200" in stopped and "| 30.0 ± 0.0 | 5.0 ± 0.0 | 55.5 ± 0.7 | +6.0 ± 0.0 |" in stopped
    assert sum("| Dense, memorized (" in line for line in lines) == 2  # original and retrained both listed
    oracle = next(line for line in lines if "| Oracle epoch" in line)
    assert "| epoch 2 of 200 |" in oracle and oracle.endswith("| — | — | 57.5 ± 0.7 | +8.0 ± 0.0 |")
    mag = next(line for line in lines if line.startswith("| | Magnitude 90% + fine-tune |"))
    assert mag.endswith("| 10.0 ± 0.0 | 6.7 ± 0.0 | 52.5 ± 0.7 | +2.0 ± 0.0 |")  # the controls at 1 epoch
    assert next(line for line in lines if "Random 70%" in line).endswith("| — | — | — | — |")  # not in the fixture
    assert lines[-1].startswith("Val predictions of the retrained runs that match the original dense models: "
                                "CIFAR-100N 99.8%–99.9%.")


def test_course_scope_drops_paper_runs(tmp_path):
    rows = mech_rows()
    paper = [{**r, "run_id": r["run_id"].replace("__s0", "__s3"), "seed": 3} for r in rows if r["seed"] == 0]
    paper += [{**r, "run_id": r["run_id"].replace("ir1_c100n", "c10n_worst"), "condition": "c10n_worst",
               "dataset": "cifar10"} for r in rows]
    vit = [{**r, "run_id": r["run_id"].replace("resnet18_cifar", "vit_small"), "model": "vit_small"} for r in rows]
    probe = [{**r, "run_id": r["run_id"].replace("resnet18_cifar", "vit_small"), "model": "linear_probe"} for r in rows[:5]]
    append_results(rows + paper + vit + probe, tmp_path / "mechanism.csv.gz")
    try:
        course = make_figures.read_results(tmp_path / "mechanism.csv.gz")
        assert set(course.seed) == set(SEEDS) and set(course.dataset) == {"cifar100"}
        assert set(course.model) == {"resnet18_cifar"}  # the ViT is paper-only, by model and by run id
        written = make_figures.main(["mechanism", "--results", str(tmp_path)])
        assert sorted(p.name for p in written) == ["mechanism.pdf", "mechanism.png", "mechanism_data.csv"]
        written = make_figures.main(["mechanism", "--results", str(tmp_path), "--scope", "paper"])
        assert {p.parent.name for p in written} == {"paper"}
        assert {p.stem for p in written} == {"mechanism", "mechanism_c10n_worst", "mechanism_data", "mechanism_c10n_worst_data"}
        assert set(make_figures.read_results(tmp_path / "mechanism.csv.gz").seed) == set(SEEDS) | {3}
        written = make_figures.main(["mechanism", "--results", str(tmp_path), "--scope", "paper", "--model", "vit_small"])
        assert {p.parent.name for p in written} == {"vit_small"} and {p.stem for p in written} == {"mechanism", "mechanism_data"}
        written = make_tables.main(["mechanism", "--results", str(tmp_path), "--scope", "paper", "--model", "vit_small"])
        assert written and all(p.stem == "mechanism_vit_small" for p in written)
    finally:
        make_figures.set_scope("course")  # module state: leave the default for the other tests


def test_shrink_perturb_rows_join_only_the_paper_scope(tmp_path):
    append_results(mech_rows(), tmp_path / "mechanism.csv.gz")
    sp = [{**r, "compression": r["compression"].replace("mech_magnitude", "mech_shrink"), "level": "0.6"}
          for r in mech_rows() if r["compression"].startswith("mech_magnitude")]
    append_results(sp, tmp_path / "mechanism_sp.csv.gz")
    course = make_tables.main(["mechanism", "--results", str(tmp_path)])
    assert "shrink" not in course[0].read_text()  # course outputs never see the arm
    try:
        paper = make_figures.main(["mechanism", "--results", str(tmp_path), "--scope", "paper"])
        paper += make_tables.main(["mechanism", "--results", str(tmp_path), "--scope", "paper"])
    finally:
        make_figures.set_scope("course")
    table = next(p for p in paper if p.suffix == ".md").read_text()
    assert "| shrink & perturb λ=0.6 |" in table and "shrink factor λ" in table
    data = pd.read_csv(next(p for p in paper if p.name == "mechanism_data.csv"))
    assert "shrink & perturb λ=0.6" in set(data.setting)


def test_mechanism_test_table(tmp_path):
    append_results(mech_rows(), tmp_path / "mechanism.csv.gz")
    rows = []
    for seed in SEEDS:
        for arm, level, budget, val, test in (("dense", "0", 1, 0.50, 0.48), ("magnitude", "0.9", 1, 0.52, 0.51)):
            b = base("ir1_c100n", seed, f"mech_{arm}_b{budget}", level)
            ep = 0 if arm == "dense" else budget
            rows += [{**b, "split": "val", "metric": f"top1_clean@{ep}", "value": val + 0.01 * seed},
                     {**b, "split": "test", "metric": f"top1_clean@{ep}", "value": test + 0.01 * seed},
                     {**b, "split": "test", "metric": f"rate_harmful_clean@{ep}", "value": 0.02},
                     {**b, "split": "test", "metric": f"rate_beneficial_clean@{ep}", "value": 0.05}]
    append_results(rows, tmp_path / "mechanism_test.csv.gz")
    assert make_tables.main(["all", "--results", str(tmp_path)]) and not (tmp_path / "tables" / "mechanism_test.md").exists()
    try:
        written = make_tables.main(["mechanism_test", "--results", str(tmp_path), "--scope", "paper"])
    finally:
        make_figures.set_scope("course")
    lines = written[0].read_text().splitlines()
    assert any("Dense, memorized (test top-1 48.5 ± 0.7%)" in line for line in lines)
    mag = next(line for line in lines if "Magnitude 90% + 1 epoch |" in line)
    assert mag.endswith("| +2.0 ± 0.0 | +3.0 ± 0.0 | 2.0 ± 0.0 | 5.0 ± 0.0 |")
    assert not any("Random 70%" in line for line in lines)  # not in the fixture: no row
    # the fixture's original controls have magnitude 90% val top-1 0.50 + 0.01 seed + 0.02 after 1 epoch
    assert lines[-1] == ("The reruns reproduce the val top-1 of the original controls (results/mechanism.csv.gz, "
                         "results/mechanism_sp.csv.gz) to within 0.00 points.")


def test_mechanism_select_picks_by_noisy_val_and_reports_clean_and_test(tmp_path):
    rows, step0 = [], []
    for seed in SEEDS:
        d = base("ir1_c100n", seed, "mech_dense_b1", "0")
        rows += [{**d, "split": "val", "metric": "top1_clean@0", "value": 0.50},
                 {**d, "split": "test", "metric": "top1_clean@0", "value": 0.48}]
        step0.append({**base("ir1_c100n", seed, "mech_dense_b0", "0"), "split": "val", "metric": "acc_observed@0",
                      "value": 0.40})
        # (level, budget, noisy val, clean val, test): seed 0 prefers λ=0.2 + 5 epochs; seed 1's best noisy val is below
        # the dense model's, so the dense model is kept even though λ=0.4 has the better clean val
        cands = ((0.2, 5, 0.45 - 0.1 * seed, 0.56, 0.55), (0.4, 1, 0.43 - 0.1 * seed, 0.60, 0.58))
        for level, budget, obs, val, test in cands:
            b = base("ir1_c100n", seed, f"mech_shrink_b{budget}", str(level))
            rows += [{**b, "split": "val", "metric": f"acc_observed@{budget}", "value": obs},
                     {**b, "split": "val", "metric": f"top1_clean@{budget}", "value": val},
                     {**b, "split": "test", "metric": f"top1_clean@{budget}", "value": test},
                     {**b, "split": "train", "metric": f"unmemorization_rate@{budget}", "value": 0.3},
                     {**b, "split": "train", "metric": f"clean_damage_rate@{budget}", "value": 0.1}]
    append_results(rows, tmp_path / "mechanism_test.csv.gz")
    append_results(step0, tmp_path / "mechanism_step0.csv.gz")
    try:
        written = make_tables.main(["mechanism_select", "--results", str(tmp_path), "--scope", "paper"])
    finally:
        make_figures.set_scope("course")
    lines = written[0].read_text().splitlines()
    assert any(line.endswith("| 0 | λ=0.2, 5 epochs | +5.0 | +6.0 | +7.0 | 30.0 | 10.0 |") for line in lines)
    assert any(line.endswith("| 1 | dense model | +0.0 | +0.0 | +0.0 | — | — |") for line in lines)
    assert lines[-1].startswith("| | mean | | +2.5 ± 3.5 | +3.0 ± 4.2 | +3.5 ± 4.9 |")
