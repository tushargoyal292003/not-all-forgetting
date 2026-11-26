"""Course/paper tables from the results CSVs only (rule 2: every number comes from results/).

    python scripts/make_tables.py e4|e6|srs_layer|ptq_ablations|mechanism|all

e4  Flip prediction (E4) from results/e4_flip_prediction.csv.gz: AUROC per dense-only score for harmful and
    beneficial val flips (clean labels) and train un-memorization, overall and within margin deciles.
    Mean ± std (ddof=1) over seeds and compressed models (W8A8 calibration seeds count as models); the
    best mean per column is bold. Writes results/tables/e4.{md,tex}, plus e4_<condition>.{md,tex} for
    each condition when several are present.
e6  Deferral (E6) from results/e6_deferral.csv.gz: system val accuracy (clean labels) when each risk score
    sends the top 5% / 10% of inputs to the dense model, as the gain over the compressed model alone, the
    share of compressed models where the score beats random deferral, and the share of the oracle's gain.
    Only compressed models at least 1 point below dense count (deferral cannot help otherwise); W8A8
    calibration seeds are averaged first. Mean ± std (ddof=1) over dense runs of each run's average over
    its models. Also the gain at 10% per condition, and the certified-margin rule's deferred fraction and
    change recall per compression family. Writes results/tables/e6.{md,tex}.
srs_layer      Ablation: SRS from linear probes on layer2/layer3 vs. the penultimate layer, in E4's format, one
               table per condition, from results/ablation_srs_layer.csv.gz.
ptq_ablations  Ablations from results/metrics.csv: weight-only PTQ with the first and last layer in float
               (ptq_w:keepfl) vs. all layers, and W8A8 calibration-set size 32/256/512/2048.
mechanism      H5 controls from results/mechanism.csv.gz (CIFAR-100N): per perturbation, the share of train
               predictions it changes and of memorized labels it leaves in place before any fine-tuning
               (BatchNorm statistics re-estimated on augmented train images), then un-memorization, clean
               damage and val top-1 (clean labels) vs. the dense model after fine-tuning with a cosine
               schedule over 1 and over 5 epochs. Mean ± std (ddof=1) over seeds. The paper scope adds the
               Shrink & Perturb arm (results/mechanism_sp.csv.gz).
early_stop     Paper: early-stopped dense models vs. the disrupt + fine-tune settings (results/early_stop.csv.gz).
mechanism_test Paper: test-split check of those settings (results/mechanism_test.csv.gz, mechanism_controls.py --test).
mechanism_split  Paper: Shrink & Perturb split into its two routes (conv weights only, which BatchNorm makes
               scale-invariant, vs. BN affine + head only), with the step-0 label pull and the conv weights'
               effective-learning-rate factor (results/mechanism_sp_split.csv.gz, mechanism_step0.csv.gz).
mechanism_step0  Paper: Spearman correlation across perturbation settings between each step-0 disruption measure
               and un-memorization after the 1-epoch fine-tune (results/mechanism_step0.csv.gz).
mechanism_select Paper: per run, the Shrink & Perturb setting (or the dense model) with the best val accuracy on
               the noisy labels, i.e. selection without clean labels, and its clean val and test gains
               (results/mechanism_test.csv.gz, mechanism_step0.csv.gz).
--scope course (default) uses training seeds 0-2 on the CIFAR-100 family and CLIP only; --scope paper uses every
run and writes under <out>/paper/ (see make_figures.py).
Missing inputs print TODO(result) and write nothing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import (SCOPES, condition_label, condition_order, norm_level, parse_condition, read_mechanism,  # noqa: E402
                          read_results, set_scope, todo)

from ctail.utils.paths import RESULTS_DIR  # noqa: E402

# (split, target, header); every target is reported as AUROC and as AUROC within margin deciles.
def e4_targets(split: str = "val") -> tuple[tuple[str, str, str], ...]:
    """Held-out flip targets on `split` (val or test), plus train un-memorization."""
    return ((split, "harmful", "Harmful"), (split, "beneficial", "Beneficial"), ("train", "unmem", "Un-mem."))


E4_TARGETS = e4_targets("val")
SPLIT_NOTE = {"val": "val flips (clean labels; analysis only)", "test": "test flips (final evaluation)"}
E4_STATS = (("auroc", "AUROC"), ("auroc_in_margin_deciles", "AUROC within margin deciles"))
# score name in e4_flip_prediction.csv.gz → (Markdown, LaTeX); rows follow this order.
SCORES = {
    "srs": ("SRS (signed)", "SRS (signed)"),
    "srs_abs": (r"\|SRS\|", r"$|\mathrm{SRS}|$"),
    "counterfactual": ("Counterfactual tail flip", "Counterfactual tail flip"),
    "head_disagrees": ("Head disagrees", "Head disagrees"),
    "srs_x_head": ("SRS × head vote", r"SRS $\times$ head vote"),
    "margin": ("Margin", "Margin"),
    "msp": ("MSP", "MSP"),
    "entropy": ("Entropy", "Entropy"),
    "shrinkage": ("Margin shrinkage (Wu et al.)", "Margin shrinkage (Wu et al.)"),
    "el2n": ("EL2N", "EL2N"),
    "forgetting": ("Forgetting events", "Forgetting events"),
    "gradnorm": ("Gradient norm", "Gradient norm"),
    "vog": ("VoG", "VoG"),
    "tail_residual": ("ViM tail residual", "ViM tail residual"),
    "vim": ("ViM", "ViM"),
    "fine": ("FINE", "FINE"),
    "random": ("Random", "Random"),
    "srs@layer2": ("SRS, layer2 probe", r"SRS, \texttt{layer2} probe"),
    "srs_abs@layer2": (r"\|SRS\|, layer2 probe", r"$|\mathrm{SRS}|$, \texttt{layer2} probe"),
    "srs@layer3": ("SRS, layer3 probe", r"SRS, \texttt{layer3} probe"),
    "srs_abs@layer3": (r"\|SRS\|, layer3 probe", r"$|\mathrm{SRS}|$, \texttt{layer3} probe"),
    "srs@penultimate": ("SRS, penultimate", "SRS, penultimate"),
    "srs_abs@penultimate": (r"\|SRS\|, penultimate", r"$|\mathrm{SRS}|$, penultimate"),
}
# E6 risk score → (Markdown, LaTeX, source); rows follow this order.
E6_SCORES = {
    "margin": ("Margin", "Margin", "dense"),
    "msp": ("MSP", "MSP", "dense"),
    "entropy": ("Entropy", "Entropy", "dense"),
    "srs_abs": (r"\|SRS\|", r"$|\mathrm{SRS}|$", "dense"),
    "comp_margin": ("Margin", "Margin", "compressed"),
    "comp_msp": ("MSP", "MSP", "compressed"),
    "random": ("Random", "Random", "—"),
    "oracle": ("Oracle", "Oracle", "both + labels"),
}
E6_MIN_GAP = 0.01  # dense minus compressed val accuracy (clean labels)
E6_FAMILIES = (("ptq_w8a8", "PTQ W8A8"), ("ptq_w", "PTQ weight-only"), ("prune_global", "Magnitude pruning (± FT)"),
               ("prune_channel", "Channel pruning (± FT)"), ("svd", "Weight SVD"))
DEFAULT_MODEL = "resnet18_cifar"
FT_OPTIMIZER = {"resnet18_cifar": "SGD, lr 0.01", "vit_small": "AdamW, lr 1e-4"}  # configs/train/*.yaml finetune
NO_BATCHNORM = {"vit_small"}  # LayerNorm only: the bn_ metrics equal the plain ones
E4_COMPACT = ("srs", "srs_abs", "margin", "msp", "entropy", "el2n", "fine", "tail_residual", "random")
TODO_CELL = "TODO(result)"


def stem(name: str, model: str, split: str = "val") -> str:
    """Output file stem: e4, e4_<model> for any model but the default, and a _test suffix for the test split
    (so no two settings overwrite each other)."""
    out = name if model == DEFAULT_MODEL else f"{name}_{model}"
    return out if split == "val" else f"{out}_{split}"
NA_CELL = "—"


def e4_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Mean ± std per (split, target, stat, score) over compressed models; NaN AUROCs (one class only) dropped."""
    parts = df.metric.str.split(":", n=2, expand=True)
    df = df.assign(target=parts[0], stat=parts[1], score=parts[2])
    df = df[df.stat.isin([s for s, _ in E4_STATS])]
    return df.groupby(["split", "target", "stat", "score"], as_index=False)["value"].agg(
        mean="mean", std="std", n="count")


NOISE_FREE = {"inv2_zeroshot"}  # conditions outside the CIFAR grid whose training labels are clean


def noise_free(cond: str) -> bool:
    parsed = parse_condition(cond)
    return cond in NOISE_FREE or (parsed is not None and parsed[1] == "clean")


def e4_cells(stats: pd.DataFrame, clean_only: bool = False, targets=E4_TARGETS) -> tuple[list[str], dict]:
    """Rows (scores) and {(score, column): (mean, std) | TODO | n/a}, column = (split, target, stat).

    With `clean_only` (every condition noise-free), un-memorization is undefined, not missing."""
    columns = [(split, target, stat) for stat, _ in E4_STATS for split, target, _ in targets]
    present = set(stats.score)
    scores = [s for s in SCORES if s in present] + sorted(present - set(SCORES))
    by_key = {(r.split, r.target, r.stat, r.score): (r.mean, r.std) for r in stats.itertuples()}
    cells = {}
    for col in columns:
        has_column = any(k[:3] == col for k in by_key) or (clean_only and col[1] == "unmem")
        for score in scores:
            mean, std = by_key.get((*col, score), (np.nan, np.nan))
            cells[score, col] = (mean, std) if np.isfinite(mean) else (NA_CELL if has_column else TODO_CELL)
    return scores, cells


def fmt(cell, bold: bool, latex: bool) -> str:
    if isinstance(cell, str):
        return cell
    mean, std = cell
    text = f"{mean:.3f}" + (f" ± {std:.3f}" if np.isfinite(std) else "")
    if latex:
        text = "$" + text.replace("±", r"\pm") + "$"
        return rf"{{\boldmath{text}}}" if bold else text  # \textbf does not bold math
    return f"**{text}**" if bold else text


def render_e4(stats: pd.DataFrame, source: str, scope: str, n_models: int, n_runs: int,
              clean_only: bool = False, name: str = "e4",
              title: str = "E4 flip prediction from the dense model", split: str = "val") -> tuple[str, str]:
    targets = e4_targets(split)
    scores, cells = e4_cells(stats, clean_only, targets)
    columns = [(sp, target, stat) for stat, _ in E4_STATS for sp, target, _ in targets]
    best = {}
    for col in columns:
        means = {s: cells[s, col][0] for s in scores if not isinstance(cells[s, col], str)}
        best[col] = max(means, key=means.get) if means else None
    caption = (f"{title} ({scope}). AUROC for harmful and beneficial {SPLIT_NOTE[split]} "
               f"and train un-memorization, overall and within margin deciles. "
               f"Mean ± std over {n_models} compressed models from {n_runs} dense runs; best mean per column in "
               f"bold; {NA_CELL} = not defined for this split or no positives.")
    header = "<!-- generated by scripts/make_tables.py {} from {}; do not edit -->".format(name, source)
    md = [header, "", f"**{caption}**", "",
          "| Score | " + " | ".join(f"{sh}: {th}" for _, sh in E4_STATS for _, _, th in targets) + " |",
          "| --- |" + " --- |" * len(columns)]
    for s in scores:
        md.append(f"| {SCORES.get(s, (s, s))[0]} | "
                  + " | ".join(fmt(cells[s, c], best[c] == s, latex=False) for c in columns) + " |")
    n = len(targets)
    tex = [f"% generated by scripts/make_tables.py {name} from {source}; do not edit",
           f"% {caption}",
           r"\begin{tabular}{l" + "c" * len(columns) + "}", r"\toprule",
           " & " + " & ".join(rf"\multicolumn{{{n}}}{{c}}{{{sh}}}" for _, sh in E4_STATS) + r" \\",
           "".join(rf"\cmidrule(lr){{{2 + i * n}-{1 + (i + 1) * n}}}" for i in range(len(E4_STATS))),
           "Score & " + " & ".join(th for _ in E4_STATS for _, _, th in targets) + r" \\", r"\midrule"]
    for s in scores:
        tex.append(SCORES.get(s, (s, s.replace("_", r"\_")))[1] + " & "
                   + " & ".join(fmt(cells[s, c], best[c] == s, latex=True) for c in columns) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(md) + "\n", "\n".join(tex) + "\n"


def e4(df: pd.DataFrame | None, out: Path, model: str, split: str = "val") -> list[Path]:
    if df is None:
        todo("e4", "results/e4_flip_prediction.csv.gz not found (run scripts/e4_flip_prediction.py)")
        return []
    df = df[df.model == model]
    if df.empty:
        todo("e4", f"no rows for {model} in results/e4_flip_prediction.csv.gz")
        return []
    out.mkdir(parents=True, exist_ok=True)
    conditions = sorted(set(df.condition), key=condition_order)
    if split != "val" and not (df.split == split).any():
        todo("e4", f"no {split} rows (run scripts/e4_flip_prediction.py --split {split})")
        return []
    jobs = [(stem("e4", model, split), df, "all conditions: " + ", ".join(conditions)),
            (stem("e4_compact", model, split), df[df.metric.str.split(":").str[2].isin(E4_COMPACT)],
             "all conditions; main-text subset of scores")]
    if len(conditions) > 1:
        jobs += [(f"{stem('e4', model, split)}_{c}", df[df.condition == c], condition_label(c)) for c in conditions]
    written = []
    for name, part, scope in jobs:
        n_models = part.groupby(["run_id", "compression", "level", "calib_seed"]).ngroups
        md, tex = render_e4(e4_stats(part), "results/e4_flip_prediction.csv.gz", scope, n_models, part.run_id.nunique(),
                            clean_only=all(noise_free(c) for c in set(part.condition)), split=split)
        for suffix, text in ((".md", md), (".tex", tex)):
            path = out / f"{name}{suffix}"
            path.write_text(text)
            print(f"wrote {path}")
            written.append(path)
    return written


def e6_models(df: pd.DataFrame) -> pd.DataFrame:
    """One row per compressed model (W8A8 calibration seeds averaged), metrics as columns."""
    df = df.assign(model_tag=df.compression.str.replace(r"_c\d+$", "", regex=True))
    return df.pivot_table(index=["condition", "run_id", "model_tag"], columns="metric", values="value").reset_index()


def e6_summary(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """(every model, models ≥ E6_MIN_GAP below dense, per-run means of those, scores present) for one split's rows.

    Per model: gain<p>:<score> (pts over the compressed model alone at p% deferred), beats<score> (1 if it beats
    random at 10%) and share:<score> (fraction of the oracle's gain at 10%)."""
    w = e6_models(df)
    scores = [s for s in E6_SCORES if f"acc_at_10pct:{s}" in w]
    for s in scores:
        for p in (5, 10):
            w[f"gain{p}:{s}"] = 100 * (w[f"acc_at_{p}pct:{s}"] - w["base:comp_acc"])
        w[f"beats{s}"] = (w[f"acc_at_10pct:{s}"] > w["acc_at_10pct:random"]).astype(float)
    for s in scores:
        w[f"share:{s}"] = w[f"gain10:{s}"] / w["gain10:oracle"]
    sel = w[w["base:dense_acc"] - w["base:comp_acc"] >= E6_MIN_GAP]
    return w, sel, sel.groupby(["condition", "run_id"]).mean(numeric_only=True), scores


def mean_std(x: pd.Series) -> tuple[float, float]:
    return float(x.mean()), float(x.std()) if len(x) > 1 else float("nan")


def e6_cell(mean: float, std: float, latex: bool, digits: int = 2) -> str:
    text = f"{mean:.{digits}f}" + (f" ± {std:.{digits}f}" if np.isfinite(std) else "")
    return "$" + text.replace("±", r"\pm") + "$" if latex else text


def e6(df: pd.DataFrame | None, out: Path, model: str, split: str = "val") -> list[Path]:
    src = "results/e6_deferral.csv.gz"
    if df is None:
        todo("e6", f"{src} not found (run scripts/e6_deferral.py)")
        return []
    df = df[(df.model == model) & (df.split == split)]
    if df.empty:
        todo("e6", f"no {split} rows for {model} in {src}")
        return []
    w, sel, per_run, scores = e6_summary(df)
    conditions = sorted(set(sel.condition), key=condition_order)
    cols = (("gain5", "Gain at 5% (pts)", 2, 1), ("gain10", "Gain at 10% (pts)", 2, 1),
            ("beats", "Beats random at 10% (% of models)", 0, 100), ("share", "Share of oracle gain at 10% (%)", 0, 100))
    where = "clean val labels (analysis only)" if split == "val" else "the test split (final evaluation)"
    caption = (f"E6 deferral: the top 5% or 10% of {split} inputs by each risk score go to the dense model, the rest to "
               f"the compressed one; system accuracy on {where}. {len(sel)} of {len(w)} "
               f"compressed models are at least {100 * E6_MIN_GAP:.0f} point below dense and count. Mean ± std over "
               f"{per_run.shape[0]} dense runs ({len(conditions)} conditions × seeds) of each run's average over its models.")
    md = [f"<!-- generated by scripts/make_tables.py e6 from {src}; do not edit -->", "", f"**{caption}**", "",
          "| Score | Computed from | " + " | ".join(h for _, h, _, _ in cols) + " |", "| --- | --- |" + " --- |" * len(cols)]
    tex = [f"% generated by scripts/make_tables.py e6 from {src}; do not edit", f"% {caption}",
           r"\begin{tabular}{ll" + "c" * len(cols) + "}", r"\toprule",
           "Score & From & " + " & ".join(h.replace("%", r"\%") for _, h, _, _ in cols) + r" \\", r"\midrule"]
    for s in scores:
        name_md, name_tex, source = E6_SCORES[s]
        vals = []
        for key, _, digits, scale in cols:
            col = f"{key}:{s}" if key != "beats" else f"beats{s}"
            if s == "random" and key in ("beats",):
                vals.append(None)
                continue
            m, sd = mean_std(per_run[col] * scale)
            vals.append((m, sd, digits))
        md.append(f"| {name_md} | {source} | " + " | ".join(NA_CELL if v is None else e6_cell(*v[:2], False, v[2]) for v in vals) + " |")
        tex.append(f"{name_tex} & {source.replace('—', '--')} & " + " & ".join("--" if v is None else e6_cell(*v[:2], True, v[2]) for v in vals) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    # gain at 10% per condition
    by_cond = per_run.groupby(level="condition")
    md += ["", "**Gain at 10% deferral over the compressed model alone (pts), per condition; mean ± std over seeds.**", "",
           "| Condition | " + " | ".join(f"{E6_SCORES[s][0]} ({E6_SCORES[s][2]})" for s in scores) + " |",
           "| --- |" + " --- |" * len(scores)]
    for c in conditions:
        g = by_cond.get_group(c)
        md.append(f"| {condition_label(c)} | " + " | ".join(e6_cell(*mean_std(g[f"gain10:{s}"]), False) for s in scores) + " |")
    # certified-margin rule, every compressed model (the rule needs no gap)
    md += ["", "**Certified-margin rule (Zhou et al.): defer when the dense margin is below 2ε̂, ε̂ the q-quantile of "
           f"‖z̃ − z‖∞ on train. Share of {split} inputs deferred and of {split} prediction changes caught (%), mean ± std over "
           "compressed models.**", "",
           "| Family | Models | Deferred, q = 1 | Changes caught, q = 1 | Deferred, q = 0.99 | Changes caught, q = 0.99 |",
           "| --- | --- | --- | --- | --- | --- |"]
    fam = w.model_tag.map(lambda t: next((label for prefix, label in E6_FAMILIES if t.startswith(prefix + "_")), t))
    for _, label in E6_FAMILIES:
        g = w[fam == label]
        if g.empty:
            continue
        cells = [e6_cell(*mean_std(100 * g[f"{q}:{k}"].dropna()), False, 1)
                 for q in ("cert100", "cert99") for k in ("frac_deferred", "change_recall")]
        md.append(f"| {label} | {len(g)} | " + " | ".join(cells) + " |")
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for suffix, text in ((".md", "\n".join(md) + "\n"), (".tex", "\n".join(tex) + "\n")):
        path = out / f"{stem('e6', model, split)}{suffix}"
        path.write_text(text)
        print(f"wrote {path}")
        written.append(path)
    return written


def write(out: Path, name: str, md: str, tex: str | None = None) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for suffix, text in ((".md", md), (".tex", tex)):
        if text is not None:
            path = out / f"{name}{suffix}"
            path.write_text(text)
            print(f"wrote {path}")
            written.append(path)
    return written


def srs_layer(df: pd.DataFrame | None, out: Path, model: str) -> list[Path]:
    src = "results/ablation_srs_layer.csv.gz"
    if df is None:
        todo("srs_layer", f"{src} not found (run scripts/ablation_srs_layer.py)")
        return []
    df = df[(df.model == model) & ~df.metric.str.startswith("probe:")]
    written = []
    for c in sorted(set(df.condition), key=condition_order):
        part = df[df.condition == c]
        n_models = part.groupby(["run_id", "compression", "level", "calib_seed"]).ngroups
        md, tex = render_e4(e4_stats(part), src, condition_label(c), n_models, part.run_id.nunique(),
                            clean_only=noise_free(c), name="srs_layer",
                            title="Ablation: SRS from linear probes on earlier layers vs. the penultimate layer")
        written += write(out, f"{stem('ablation_srs_layer', model)}_{c}", md, tex)
    return written


ABLATION_METRICS = (("val", "top1_clean", "Δ top-1 (pts)", True), ("val", "acc_tail_clean", "Δ tail acc. (pts)", True),
                    ("val", "rate_harmful_clean", "Harmful flips (%)", False),
                    ("train", "unmemorization_rate", "Un-mem. rate (%)", False), ("train", "churn", "Train churn (%)", False))


def ablation_metrics(split: str):
    """ABLATION_METRICS with held-out names for `split` (test rows carry no _clean suffix: test labels are clean)."""
    if split == "val":
        return ABLATION_METRICS
    return tuple((split if sp == "val" else sp, m.replace("_clean", "") if sp == "val" else m, h, d)
                 for sp, m, h, d in ABLATION_METRICS)


def ptq_ablations(df: pd.DataFrame | None, out: Path, model: str, split: str = "val") -> list[Path]:
    """Keep first/last layer in float (ptq_w:keepfl vs ptq_w) and W8A8 calibration-set size (n32/n256/512/n2048)."""
    from make_figures import compressed, delta_vs_dense, over_seeds

    if df is None:
        todo("ptq_ablations", "results/metrics.csv not found")
        return []
    df = df[df.model == model]
    has = set(df.compression)
    if not ({"ptq_w:keepfl"} & has or any(c.startswith("ptq_w8a8:n") for c in has)):
        todo("ptq_ablations", "no ptq_w:keepfl or ptq_w8a8:n<size> rows in results/metrics.csv")
        return []
    groups = [("Weight-only PTQ, 4 bits", [("ptq_w", "4", "all layers"), ("ptq_w:keepfl", "4", "first/last in float")]),
              ("Weight-only PTQ, 3 bits", [("ptq_w", "3", "all layers"), ("ptq_w:keepfl", "3", "first/last in float")]),
              ("W8A8, min-max calibration", [("ptq_w8a8:n32", "8", "32 images"), ("ptq_w8a8:n256", "8", "256 images"),
                                             ("ptq_w8a8", "8", "512 images (default)"), ("ptq_w8a8:n2048", "8", "2048 images")])]
    metrics = ablation_metrics(split)
    values = {}
    for sp, metric, _, is_delta in metrics:
        d = delta_vs_dense(df, sp, metric) if is_delta else compressed(df, sp, metric)
        st = over_seeds(d, ["condition", "compression", "level"])
        for r in st.itertuples():
            values[(r.condition, r.compression, r.level, metric)] = (100 * r.mean, 100 * r.std)
    conditions = sorted({k[0] for k in values if (k[1] == "ptq_w:keepfl" or k[1].startswith("ptq_w8a8:n"))}, key=condition_order)
    md = ["<!-- generated by scripts/make_tables.py ptq_ablations from results/metrics.csv; do not edit -->", "",
          "**PTQ ablations: keeping the first and last layer in float, and the W8A8 calibration-set size. Mean ± std over "
          f"seeds (W8A8 calibration seeds averaged first); {'val metrics on clean labels (analysis only)' if split == 'val' else 'test metrics (final evaluation)'}; — = undefined "
          "(no memorized labels on clean data).**", ""]
    for c in conditions:
        md += [f"*{condition_label(c)}*", "", "| Setting | Variant | " + " | ".join(h for _, _, h, _ in metrics) + " |",
               "| --- | --- |" + " --- |" * len(metrics)]
        for gname, variants in groups:
            for comp, level, vname in variants:
                cells = []
                for _, metric, _, _ in metrics:
                    v = values.get((c, comp, norm_level(level), metric))
                    if v is None or not np.isfinite(v[0]):
                        cells.append(NA_CELL if metric == "unmemorization_rate" and noise_free(c) else TODO_CELL)
                    else:
                        cells.append(f"{v[0]:+.2f} ± {v[1]:.2f}" if metric.startswith(("top1", "acc_tail")) else f"{v[0]:.2f} ± {v[1]:.2f}")
                md.append(f"| {gname} | {vname} | " + " | ".join(cells) + " |")
        md.append("")
    return write(out, stem("ptq_ablations", model, split), "\n".join(md))


def mechanism(df: pd.DataFrame | None, out: Path, model: str = DEFAULT_MODEL) -> list[Path]:
    from make_figures import mech_frame, mech_setting

    src = "results/mechanism.csv.gz"
    if df is None:
        todo("mechanism", f"{src} not found (run scripts/mechanism_controls.py)")
        return []
    df = df[df.model == model]
    if df.empty:
        todo("mechanism", f"no mechanism-control rows for model {model}")
        return []
    full = mech_frame(df)
    written = []
    for cond in sorted(set(full.condition), key=condition_order):
        written += mechanism_one(full[full.condition == cond], cond, out, src, model)
    return written


def mechanism_one(d: pd.DataFrame, cond: str, out: Path, src: str, model: str = DEFAULT_MODEL) -> list[Path]:
    from make_figures import mech_name, mech_setting

    dense_val = d[(d.arm == "dense") & (d.budget == 1) & (d.name == "top1_clean") & (d.ep == 0)].set_index("seed")["value"]
    pre = "bn_" if (d.name == "bn_churn").any() else ""
    bn_note = pre and model not in NO_BATCHNORM

    def cell(arm, scale, level, budget, name, ep, delta=False, signed=False):
        v = d[(d.arm == arm) & (d.scale == scale) & (d.level == level) & (d.budget == budget) & (d.name == name)
              & (d.ep == ep)].set_index("seed")["value"]
        if delta:
            v = v - dense_val.reindex(v.index)
        v = 100 * v.dropna()
        if v.empty:
            return "—"
        sd = v.std(ddof=1) if len(v) > 1 else float("nan")
        return f"{v.mean():+.1f} ± {sd:.1f}" if signed else f"{v.mean():.1f} ± {sd:.1f}"

    settings = d[["arm", "scale", "level"]].drop_duplicates()
    arm_rank = {"dense": 0, "magnitude": 1, "random": 2, "noise": 3, "shrink": 4}
    settings = settings.assign(r=settings.arm.map(arm_rank), lv=settings.level.astype(float)).sort_values(["r", "scale", "lv"])
    head = ["Perturbation", "Changed (%)", "Mem. kept (%)"]
    head += [f"{h}, {b} ep" for b in (1, 5) for h in ("Un-mem. (%)", "Clean dmg. (%)", "Δ val top-1 (pts)")]
    md = [f"<!-- generated by scripts/make_tables.py mechanism from {src}; do not edit -->", "",
          f"**H5 mechanism controls, {condition_label(cond)}: disrupt the memorized dense model, then fine-tune on the noisy "
          f"labels ({FT_OPTIMIZER.get(model, 'fine-tune optimizer of the run')}, cosine over 1 or 5 epochs). *Changed* and *Mem. kept*: share of train predictions "
          "the perturbation changes, and of memorized wrong labels still predicted, before any fine-tuning"
          + (" (BatchNorm statistics re-estimated on augmented train images, no gradient steps)" if bn_note else "")
          + ". Un-memorization and clean damage on train; val top-1 on clean labels (analysis only) minus the dense "
          "model's. Pruning sparsity, or for weight noise the sparsity whose removed norm the noise matches (× scale)"
          + ("; for Shrink & Perturb the shrink factor λ, with noise 0.01 × a freshly initialized network"
             if (d.arm == "shrink").any() else "")
          + f". Mean ± std over {d.seed.nunique()} seeds; — = not run.**", "",
          "| " + " | ".join(head) + " |", "| --- |" + " ---: |" * (len(head) - 1)]
    for r in settings.itertuples():
        cells = [cell(r.arm, r.scale, r.level, 1, f"{pre}churn", 0), cell(r.arm, r.scale, r.level, 1, f"{pre}still_memorized_rate", 0)]
        for b in (1, 5):
            cells += [cell(r.arm, r.scale, r.level, b, "unmemorization_rate", b),
                      cell(r.arm, r.scale, r.level, b, "clean_damage_rate", b),
                      cell(r.arm, r.scale, r.level, b, "top1_clean", b, delta=True, signed=True)]
        md.append(f"| {mech_setting(r.arm, r.level, r.scale)} | " + " | ".join(cells) + " |")
    return write(out, mech_name(cond) + ("" if model == DEFAULT_MODEL else f"_{model}"), "\n".join(md) + "\n")


def early_stop(es: pd.DataFrame | None, mech: pd.DataFrame | None, out: Path, model: str = DEFAULT_MODEL) -> list[Path]:
    """Early-stopped dense model vs. the mechanism controls' disrupt-and-fine-tune models, per condition (paper)."""
    from make_figures import mech_frame, mech_setting

    src = "results/early_stop.csv.gz and results/mechanism.csv.gz"
    if es is None or mech is None:
        todo("early_stop", f"{src} not found (run scripts/early_stop.py and scripts/mechanism_controls.py)")
        return []
    es, mech = es[es.model == model], mech_frame(mech[mech.model == model])
    if es.empty:
        todo("early_stop", f"no early-stopping rows for model {model}")
        return []

    def fmt(v: pd.Series, signed: bool = False) -> str:
        v = 100 * v.dropna()
        if v.empty:
            return "—"
        sd = f"{v.std(ddof=1):.1f}" if len(v) > 1 else "n/a"
        return f"{v.mean():+.1f} ± {sd}" if signed else f"{v.mean():.1f} ± {sd}"

    def span(ep: pd.Series) -> str:
        return f"epoch {ep.min()}" if ep.min() == ep.max() else f"epoch {ep.min()}–{ep.max()}"

    head = ["Condition", "Model", "Training", "Un-mem. (%)", "Clean dmg. (%)", "Val top-1 (%)", "Δ vs. dense (pts)"]
    md = [f"<!-- generated by scripts/make_tables.py early_stop from {src}; do not edit -->", "",
          "**Early stopping vs. disrupting the memorized model and fine-tuning. Early-stopped: the dense run retrained "
          "with val accuracy on the noisy labels checked every epoch, keeping the best epoch (selection never sees clean "
          "labels); the oracle row instead picks the epoch with the best clean-label val accuracy (analysis only, "
          "not a usable method). Disrupt + fine-tune: the H5 controls on the original dense model (SGD, lr 0.01, cosine "
          "over the stated epochs). Un-memorization and clean damage against the fully trained model each one starts "
          "from or ends in (train predictions); val top-1 on clean labels (analysis only); Δ against that same fully "
          "trained model. Mean ± std over seeds.**", "",
          "| " + " | ".join(head) + " |", "| --- | --- |" + " ---: |" * (len(head) - 2)]
    agree = []
    for cond in sorted(set(es.condition), key=condition_order):
        e = es[es.condition == cond]
        seeds = sorted(e.seed.unique())

        def es_val(comp, split, metric):
            return e[(e.compression == comp) & (e.split == split) & (e.metric == metric)].set_index("seed")["value"]

        dense_val, rerun_val = es_val("dense", "val", "top1_clean"), es_val("dense_rerun", "val", "top1_clean")
        same = es_val("dense_rerun", "val", "agreement_with_dense").min() == 1.0  # the rerun is the original model
        best = es_val("early_stop", "val", "top1_clean")
        epochs = e[(e.compression == "early_stop") & (e.metric == "top1_clean")]["level"].astype(float).astype(int)
        final = int(float(e[e.compression == "dense"]["level"].iloc[0]))
        curve = e[(e.compression == "early_stop_curve") & (e.split == "val") & (e.metric == "top1_clean")]
        oracle = curve.groupby("seed")["value"].max()
        oracle_ep = curve.loc[curve.groupby("seed")["value"].idxmax(), "level"].astype(float).astype(int)
        label = f"{condition_label(cond)} ({len(seeds)} seeds)"
        if same:
            md.append(f"| {label} | Dense, memorized | {final} epochs | 0 | 0 | {fmt(dense_val)} | |")
        else:
            md.append(f"| {label} | Dense, memorized (original; the controls start here) | {final} epochs | 0 | 0 | "
                      f"{fmt(dense_val)} | |")
            md.append(f"| | Dense, memorized (retrained; early stopping comes from this run) | {final} epochs | 0 | 0 | "
                      f"{fmt(rerun_val)} | |")
        md.append(f"| | Early-stopped | {span(epochs)} of {final} | "
                  f"{fmt(es_val('early_stop', 'train', 'unmemorization_rate'))} | "
                  f"{fmt(es_val('early_stop', 'train', 'clean_damage_rate'))} | {fmt(best)} | "
                  f"{fmt(best - rerun_val.reindex(best.index), signed=True)} |")
        md.append(f"| | Oracle epoch (clean val; analysis only) | {span(oracle_ep)} of {final} | "
                  f"— | — | {fmt(oracle)} | {fmt(oracle - rerun_val.reindex(oracle.index), signed=True)} |")
        m = mech[(mech.condition == cond) & mech.seed.isin(seeds)]
        m_dense = m[(m.arm == "dense") & (m.budget == 1) & (m.name == "top1_clean") & (m.ep == 0)].set_index("seed")["value"]
        for arm, level, budget in (("magnitude", 0.9, 1), ("random", 0.5, 1), ("random", 0.7, 5)):
            sel = m[(m.arm == arm) & (m.scale == 1) & (m.level.astype(float) == level) & (m.budget == budget) & (m.ep == budget)]

            def get(name, sel=sel):
                return sel[sel.name == name].set_index("seed")["value"]

            top = get("top1_clean")
            md.append(f"| | {mech_setting(arm, str(level)).capitalize()} + fine-tune | +{budget} epoch{'s' * (budget > 1)} | "
                      f"{fmt(get('unmemorization_rate'))} | {fmt(get('clean_damage_rate'))} | {fmt(top)} | "
                      f"{fmt(top - m_dense.reindex(top.index), signed=True)} |")
        a = es_val("dense_rerun", "val", "agreement_with_dense")
        agree.append(f"{condition_label(cond)} {100 * a.min():.1f}%" + (f"–{100 * a.max():.1f}%" if a.max() > a.min() else ""))
    md += ["", "Val predictions of the retrained runs that match the original dense models: " + "; ".join(agree) + ". "
           "Below 100% the retrained run is a different model (a different CUDA/cuDNN stack on Kaggle), so the "
           "original and retrained dense models are both listed. Oracle-epoch values come from per-epoch float32 "
           "logits, the other rows from float16 dumps (they can differ by a few examples)."]
    return write(out, "early_stop" + ("" if model == DEFAULT_MODEL else f"_{model}"), "\n".join(md) + "\n")


MECH_TEST_SETTINGS = (("magnitude", "0.9", 1), ("random", "0.5", 1), ("random", "0.7", 5),
                      ("shrink", "0.2", 1), ("shrink", "0.2", 5), ("shrink", "0.4", 1))


def mechanism_test(te: pd.DataFrame | None, mech: pd.DataFrame | None, out: Path, model: str = DEFAULT_MODEL) -> list[Path]:
    """Test-split check of the disrupt + fine-tune settings singled out on val (paper; scripts/mechanism_controls.py --test)."""
    from make_figures import mech_frame, mech_setting

    src = "results/mechanism_test.csv.gz, results/mechanism.csv.gz and results/mechanism_sp.csv.gz"
    if te is None or mech is None:
        todo("mechanism_test", f"{src} not found (run scripts/mechanism_controls.py --test)")
        return []
    te, mech = mech_frame(te[te.model == model]), mech_frame(mech[mech.model == model])
    if te.empty:
        todo("mechanism_test", f"no test-check rows for model {model}")
        return []

    def fmt(v: pd.Series, signed: bool = False) -> str:
        v = 100 * v.dropna()
        if v.empty:
            return "—"
        sd = f"{v.std(ddof=1):.1f}" if len(v) > 1 else "n/a"
        return f"{v.mean():+.1f} ± {sd}" if signed else f"{v.mean():.1f} ± {sd}"

    def get(d, arm, level, budget, split, name, ep):
        return d[(d.arm == arm) & (d.scale == 1) & (d.level.astype(float) == float(level)) & (d.budget == budget)
                 & (d.split == split) & (d.name == name) & (d.ep == ep)].set_index("seed")["value"]

    head = ["Condition", "Setting", "Δ val top-1 (pts)", "Δ test top-1 (pts)", "Test harmful (%)", "Test beneficial (%)"]
    md = [f"<!-- generated by scripts/make_tables.py mechanism_test from {src}; do not edit -->", "",
          "**Test-split check of the disrupt + fine-tune settings in the early-stopping table and the best Shrink & "
          "Perturb settings, all singled out on val with clean labels. Each is rerun from the dense checkpoint with the same seeds and scored once on test "
          "with clean labels; nothing is tuned on it. Δ against the dense model on the same split; harmful / beneficial: "
          "test examples the dense model gets right and the fine-tuned model gets wrong, and the reverse. Mean ± std over "
          "seeds.**", "", "| " + " | ".join(head) + " |", "| --- | --- |" + " ---: |" * (len(head) - 2)]
    gaps = []
    for cond in sorted(set(te.condition), key=condition_order):
        d, m = te[te.condition == cond], mech[mech.condition == cond]
        dense = {split: get(d, "dense", 0, 1, split, "top1_clean", 0) for split in ("val", "test")}
        md.append(f"| {condition_label(cond)} ({d.seed.nunique()} seeds) | Dense, memorized (test top-1 "
                  f"{fmt(dense['test'])}%) | | | | |")
        for arm, level, budget in MECH_TEST_SETTINGS:
            v = {split: get(d, arm, level, budget, split, "top1_clean", budget) for split in ("val", "test")}
            if v["test"].empty:
                continue
            md.append(f"| | {mech_setting(arm, level).capitalize()} + {budget} epoch{'s' * (budget > 1)} | "
                      f"{fmt(v['val'] - dense['val'].reindex(v['val'].index), signed=True)} | "
                      f"{fmt(v['test'] - dense['test'].reindex(v['test'].index), signed=True)} | "
                      f"{fmt(get(d, arm, level, budget, 'test', 'rate_harmful_clean', budget))} | "
                      f"{fmt(get(d, arm, level, budget, 'test', 'rate_beneficial_clean', budget))} |")
            orig = get(m, arm, level, budget, "val", "top1_clean", budget)
            both = v["val"].index.intersection(orig.index)
            gaps += list((v["val"][both] - orig[both]).abs())
    if gaps:
        md += ["", f"The reruns reproduce the val top-1 of the original controls (results/mechanism.csv.gz, "
               f"results/mechanism_sp.csv.gz) to within "
               f"{100 * max(gaps):.2f} points."]
    return write(out, "mechanism_test" + ("" if model == DEFAULT_MODEL else f"_{model}"), "\n".join(md) + "\n")


SPLIT_ARMS = (("shrink", "full Shrink & Perturb"), ("shrinkconv", "conv weights only"),
              ("shrinkaffine", "BN affine + head only"))


def _pm(v: pd.Series, signed: bool = False, scale: float = 100.0, digits: int = 1) -> str:
    v = scale * v.dropna()
    if v.empty:
        return "—"
    sd = f"{v.std(ddof=1):.{digits}f}" if len(v) > 1 else "n/a"
    return f"{v.mean():+.{digits}f} ± {sd}" if signed else f"{v.mean():.{digits}f} ± {sd}"


def _step0_frame(s0: pd.DataFrame, model: str) -> pd.DataFrame:
    from make_figures import mech_frame

    return mech_frame(s0[s0.model == model])


def mechanism_split(mech: pd.DataFrame | None, split: pd.DataFrame | None, s0: pd.DataFrame | None, out: Path,
                    model: str = DEFAULT_MODEL) -> list[Path]:
    """Shrink & Perturb split into conv weights only vs. BN affine + head only, per condition (paper)."""
    from make_figures import mech_frame

    src = "results/mechanism_sp_split.csv.gz, mechanism_sp.csv.gz, mechanism_step0.csv.gz and mechanism.csv.gz"
    if mech is None or split is None or s0 is None:
        todo("mechanism_split", f"{src} not found (run scripts/mechanism_controls.py --arms shrinkconv,shrinkaffine "
             "and --step0)")
        return []
    d = mech_frame(pd.concat([mech[mech.model == model], split[split.model == model]], ignore_index=True))
    z = _step0_frame(s0, model)
    if d[d.arm == "shrinkconv"].empty:
        todo("mechanism_split", f"no split-arm rows for model {model}")
        return []

    def get(f, arm, level, budget, split_, name, ep):
        return f[(f.arm == arm) & (f.level.astype(float) == level) & (f.budget == budget) & (f.split == split_)
                 & (f.name == name) & (f.ep == ep)].set_index("seed")["value"]

    head = ["Condition", "λ", "Shrunk parameters", "Conv eff. LR ×", "Mem. loss, step 0", "Mem. p(obs.), step 0"]
    head += [f"{h}, {b} ep" for b in (1, 5) for h in ("Un-mem. (%)", "Clean dmg. (%)", "Δ val top-1 (pts)")]
    md = [f"<!-- generated by scripts/make_tables.py mechanism_split from {src}; do not edit -->", "",
          "**Shrink & Perturb (θ ← λθ + 0.01·θ_fresh) applied to all parameters, to the conv weights only, or to "
          "everything else only (BatchNorm γ/β and the linear head). Every conv feeds a BatchNorm, so shrinking the conv "
          "weights leaves the training-mode function unchanged and multiplies their effective learning rate by "
          "‖w‖²_dense / ‖w‖²_perturbed (*Conv eff. LR ×*); shrinking the affine parameters and the head flattens the "
          "logits. *Mem. loss* / *p(obs.)*: cross-entropy on, and probability of, the memorized wrong label just after "
          "the perturbation, before any gradient step (BatchNorm statistics re-estimated on augmented train images; the "
          "dense model: see mechanism_step0). Then un-memorization and clean damage on train and val top-1 on clean "
          "labels (analysis only) minus the dense model's, after fine-tuning on the noisy labels (SGD, lr 0.01, cosine "
          "over 1 or 5 epochs). Mean ± std over seeds.**", "",
          "| " + " | ".join(head) + " |", "| --- | ---: | --- |" + " ---: |" * (len(head) - 3)]
    for cond in sorted(set(d[d.arm == "shrinkconv"].condition), key=condition_order):
        dc, zc = d[d.condition == cond], z[z.condition == cond]
        dense_val = get(dc, "dense", 0.0, 1, "val", "top1_clean", 0)
        first = True
        for level in sorted(set(dc[dc.arm == "shrinkconv"].level.astype(float))):
            for arm, label in SPLIT_ARMS:
                cells = [_pm(get(zc, arm, level, 0, "train", "sinv_lr_factor", 0), scale=1.0),
                         _pm(get(zc, arm, level, 0, "train", "bn_mem_loss_observed", 0), scale=1.0, digits=2),
                         _pm(get(zc, arm, level, 0, "train", "bn_mem_p_observed", 0), scale=1.0, digits=2)]
                for b in (1, 5):
                    top = get(dc, arm, level, b, "val", "top1_clean", b)
                    cells += [_pm(get(dc, arm, level, b, "train", "unmemorization_rate", b)),
                              _pm(get(dc, arm, level, b, "train", "clean_damage_rate", b)),
                              _pm(top - dense_val.reindex(top.index), signed=True)]
                seeds = dc[dc.arm == "shrinkconv"].seed.nunique()
                md.append(f"| {f'{condition_label(cond)} ({seeds} seeds)' if first else ''} | {level:g} | {label} | "
                          + " | ".join(cells) + " |")
                first = False
    return write(out, "mechanism_split" + ("" if model == DEFAULT_MODEL else f"_{model}"), "\n".join(md) + "\n")


STEP0_MEASURES = (("bn_churn", "Predictions changed"), ("bn_mem_loss_observed", "Memorized-label loss"),
                  ("bn_mem_p_observed", "Memorized-label probability"),
                  ("bn_mem_grad_norm", "Memorized logit-gradient norm"), ("sinv_lr_factor", "Conv eff. LR factor"))


def mechanism_step0(mech: pd.DataFrame | None, split: pd.DataFrame | None, s0: pd.DataFrame | None, out: Path,
                    model: str = DEFAULT_MODEL, max_damage: float = 0.5) -> list[Path]:
    """Which step-0 disruption measure tracks un-memorization after the 1-epoch fine-tune (paper)."""
    from scipy.stats import spearmanr

    from make_figures import mech_frame

    src = "results/mechanism_step0.csv.gz, mechanism.csv.gz, mechanism_sp.csv.gz and mechanism_sp_split.csv.gz"
    if mech is None or s0 is None:
        todo("mechanism_step0", f"{src} not found (run scripts/mechanism_controls.py --step0)")
        return []
    parts = [mech[mech.model == model]] + ([split[split.model == model]] if split is not None else [])
    d = mech_frame(pd.concat(parts, ignore_index=True))
    z = _step0_frame(s0, model)
    if z.empty:
        todo("mechanism_step0", f"no step-0 rows for model {model}")
        return []
    key = ["condition", "arm", "scale", "level"]
    d1 = d[(d.budget == 1) & (d.ep == 1) & (d.split == "train") & (d.arm != "dense")]
    y = d1[d1.name == "unmemorization_rate"].groupby(key)["value"].mean().rename("unmem")
    dmg = d1[d1.name == "clean_damage_rate"].groupby(key)["value"].mean().rename("damage")
    z0 = z[(z.split == "train") & (z.ep == 0) & z.name.isin([m for m, _ in STEP0_MEASURES])]
    x = z0.groupby(key + ["name"])["value"].mean().unstack("name")
    j = x.join(y, how="inner").join(dmg)
    head = ["Condition", "Settings"] + [label for _, label in STEP0_MEASURES]
    md = [f"<!-- generated by scripts/make_tables.py mechanism_step0 from {src}; do not edit -->", "",
          "**Which disruption measure, taken just after the perturbation and before any gradient step, tracks "
          "un-memorization after the 1-epoch fine-tune? Spearman ρ across perturbation settings (every arm and level "
          "of the H5 controls, Shrink & Perturb and its two split arms; seed means), first over all settings, then "
          f"without the settings whose clean damage exceeds {max_damage:.0%} (there the clean signal is lost as well, so "
          "un-memorization falls again). Measures on train (BatchNorm statistics, where the model has them, re-estimated "
          "on augmented train images): "
          "share of predictions changed; cross-entropy on, probability of, and logit-gradient norm "
          "‖softmax − onehot‖ for the memorized wrong labels; the conv weights' effective-learning-rate factor "
          "‖w‖²_dense / ‖w‖²_perturbed (BatchNorm makes them scale-invariant). The probability is expected to "
          "correlate negatively.**", "", "| " + " | ".join(head) + " |", "| --- | --- |" + " ---: |" * len(STEP0_MEASURES)]
    for cond in sorted(set(j.index.get_level_values("condition")), key=condition_order):
        g = j.xs(cond, level="condition")
        for label, h in (("all", g), (f"clean damage ≤ {max_damage:.0%}", g[g.damage <= max_damage])):
            cells = [f"{spearmanr(h[m], h.unmem).statistic:+.2f}" if m in h and len(h) > 2 and h[m].notna().all()
                     else "—" for m, _ in STEP0_MEASURES]
            md.append(f"| {condition_label(cond) if label == 'all' else ''} | {label} (n = {len(h)}) | "
                      + " | ".join(cells) + " |")
    if model in NO_BATCHNORM:
        md += ["", "This model has no BatchNorm: nothing is re-estimated, and there are no scale-invariant conv weights "
               "(— in the last column)."]
    return write(out, "mechanism_step0" + ("" if model == DEFAULT_MODEL else f"_{model}"), "\n".join(md) + "\n")


def mechanism_select(te: pd.DataFrame | None, s0: pd.DataFrame | None, out: Path, model: str = DEFAULT_MODEL) -> list[Path]:
    """Per run, pick the Shrink & Perturb setting by val accuracy on the noisy labels; report clean val and test (paper)."""
    from make_figures import mech_frame

    src = "results/mechanism_test.csv.gz and results/mechanism_step0.csv.gz"
    if te is None or s0 is None:
        todo("mechanism_select", f"{src} not found (run scripts/mechanism_controls.py --test and --step0)")
        return []
    te, s0 = te[te.model == model], s0[s0.model == model]
    if te.empty or s0.empty:
        todo("mechanism_select", f"no test-check or step-0 rows for model {model}")
        return []
    t, z = mech_frame(te), _step0_frame(s0, model)
    t = t[t.arm.isin(["shrink", "dense"])]
    if t[(t.arm == "shrink") & (t.name == "acc_observed")].empty:
        todo("mechanism_select", f"no Shrink & Perturb test rows with noisy-val accuracy for model {model}")
        return []

    def one(f, split, name, ep):
        return f[(f.split == split) & (f.name == name) & (f.ep == ep)].set_index("seed")["value"]

    head = ["Condition", "Seed", "Selected", "Δ val, noisy labels (pts)", "Δ val, clean labels (pts)",
            "Δ test top-1 (pts)", "Un-mem. (%)", "Clean dmg. (%)"]
    md = [f"<!-- generated by scripts/make_tables.py mechanism_select from {src}; do not edit -->", "",
          "**Selecting a Shrink & Perturb setting without clean labels. Candidates per dense run: the dense model "
          "itself and λ ∈ {0.2, 0.4, 0.6, 0.8} × a 1- or 5-epoch fine-tune on the noisy labels; the one with the best "
          "val accuracy on the noisy (observed) labels is kept. Its val top-1 on clean labels (analysis only) and its "
          "test top-1 (scored once, nothing tuned on it) are then reported against the dense model, with "
          "un-memorization and clean damage on train. The pruning and weight-noise controls are not candidates (their "
          "runs predate the noisy-val metric).**", "", "| " + " | ".join(head) + " |",
          "| --- | ---: | --- |" + " ---: |" * (len(head) - 3)]
    for cond in sorted(set(t.condition), key=condition_order):
        tc, zc = t[t.condition == cond], z[z.condition == cond]
        dense_obs = one(zc[zc.arm == "dense"], "val", "acc_observed", 0)
        dense = {s: one(tc[tc.arm == "dense"], s, "top1_clean", 0) for s in ("val", "test")}
        picks = []
        for seed in sorted(set(tc[tc.arm == "shrink"].seed)):
            best = ("dense", 0.0, 0, dense_obs.get(seed, np.nan))
            for (level, budget), g in tc[(tc.arm == "shrink") & (tc.seed == seed)].groupby(["level", "budget"]):
                v = one(g, "val", "acc_observed", budget).get(seed, np.nan)
                if v > best[3]:
                    best = ("shrink", float(level), int(budget), v)
            arm, level, budget, obs = best
            if arm == "dense":
                row = dict(sel="dense model", obs=0.0, val=0.0, test=0.0, um=np.nan, cd=np.nan)
            else:
                g = tc[(tc.arm == "shrink") & (tc.seed == seed) & (tc.level.astype(float) == level) & (tc.budget == budget)]
                row = dict(sel=f"λ={level:g}, {budget} epoch{'s' * (budget > 1)}",
                           obs=obs - dense_obs[seed],
                           val=one(g, "val", "top1_clean", budget)[seed] - dense["val"][seed],
                           test=one(g, "test", "top1_clean", budget)[seed] - dense["test"][seed],
                           um=one(g, "train", "unmemorization_rate", budget)[seed],
                           cd=one(g, "train", "clean_damage_rate", budget)[seed])
            picks.append(row)
            md.append(f"| {condition_label(cond) if len(picks) == 1 else ''} | {seed} | {row['sel']} | "
                      f"{100 * row['obs']:+.1f} | {100 * row['val']:+.1f} | {100 * row['test']:+.1f} | "
                      + " | ".join("—" if np.isnan(row[k]) else f"{100 * row[k]:.1f}" for k in ("um", "cd")) + " |")
        p = pd.DataFrame(picks)
        md.append(f"| | mean | | {_pm(p.obs, signed=True)} | {_pm(p.val, signed=True)} | {_pm(p.test, signed=True)} | "
                  f"{_pm(p.um)} | {_pm(p.cd)} |")
    return write(out, "mechanism_select" + ("" if model == DEFAULT_MODEL else f"_{model}"), "\n".join(md) + "\n")


def main(argv: list[str] | None = None) -> list[Path]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("table", choices=["e4", "e6", "srs_layer", "ptq_ablations", "mechanism", "early_stop",
                                      "mechanism_test", "mechanism_split", "mechanism_step0", "mechanism_select", "all"])
    ap.add_argument("--results", type=Path, default=RESULTS_DIR, help="directory holding the results CSVs")
    ap.add_argument("--out", type=Path, default=None, help="default: <results>/tables")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--split", choices=["val", "test"], default="val",
                    help="e4/e6: held-out split (test only after scripts/final_eval.py --final)")
    ap.add_argument("--scope", choices=sorted(SCOPES), default="course",
                    help="course: seeds 0-2, CIFAR-100 family and CLIP; paper: every run (default out: <results>/tables/paper)")
    args = ap.parse_args(argv)
    set_scope(args.scope)
    out = args.out or args.results / "tables" / ("paper" if args.scope == "paper" else "")
    written = []
    if args.table in ("e4", "all"):
        written += e4(read_results(args.results / "e4_flip_prediction.csv.gz"), out, args.model, args.split)
    if args.table in ("e6", "all"):
        written += e6(read_results(args.results / "e6_deferral.csv.gz"), out, args.model, args.split)
    if args.table in ("srs_layer", "all"):
        written += srs_layer(read_results(args.results / "ablation_srs_layer.csv.gz"), out, args.model)
    if args.table in ("ptq_ablations", "all"):
        written += ptq_ablations(read_results(args.results / "metrics.csv"), out, args.model, args.split)
    if args.table in ("mechanism", "all"):
        written += mechanism(read_mechanism(args.results), out, args.model)
    if args.table == "early_stop":  # paper only, so not part of `all` (course outputs stay byte-identical)
        written += early_stop(read_results(args.results / "early_stop.csv.gz"),
                              read_results(args.results / "mechanism.csv.gz"), out, args.model)
    if args.table == "mechanism_test":  # paper only, like early_stop: not part of `all`
        written += mechanism_test(read_results(args.results / "mechanism_test.csv.gz"),
                                  read_mechanism(args.results), out, args.model)
    if args.table == "mechanism_split":  # paper only
        written += mechanism_split(read_mechanism(args.results), read_results(args.results / "mechanism_sp_split.csv.gz"),
                                   read_results(args.results / "mechanism_step0.csv.gz"), out, args.model)
    if args.table == "mechanism_step0":  # paper only
        written += mechanism_step0(read_mechanism(args.results), read_results(args.results / "mechanism_sp_split.csv.gz"),
                                   read_results(args.results / "mechanism_step0.csv.gz"), out, args.model)
    if args.table == "mechanism_select":  # paper only
        written += mechanism_select(read_results(args.results / "mechanism_test.csv.gz"),
                                    read_results(args.results / "mechanism_step0.csv.gz"), out, args.model)
    return written


if __name__ == "__main__":
    main()
