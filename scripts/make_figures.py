"""Course/paper figures from the results CSVs only (rule 2: every plotted number comes from results/).

    python scripts/make_figures.py fig1|fig2|fig3|deferral|e5|mechanism|all
    python scripts/make_figures.py fig2 --compression prune_global --level 0.9

fig1  E1: tail-accuracy change vs. dense, and un-memorization vs. clean-damage rate, against compression
      strength. One column per regime (CIFAR-100-LT ρ=100 clean; CIFAR-100N), one line per family.
      results/metrics.csv rows: val acc_tail_clean (compressed and dense), train unmemorization_rate
      and clean_damage_rate.
fig2  E2: noise × imbalance heatmaps of net tail-accuracy change and un-memorization rate at one
      compression setting (--compression, --level). Same rows as fig1. --relative shows the tail change as a
      share of the dense tail accuracy (absolute points understate damage where dense tail accuracy is low).
fig3  E3: churn, un-memorization and clean-damage rates on train per feature-subspace intervention
      (tail vs. head noise at matched norm, plus truncation). results/e3_subspace.csv.

deferral  E6: system val accuracy (clean labels) vs. share of inputs deferred to the dense model, one panel per
      (condition, compressed model) in --panels; dense-only scores, the compressed model's own MSP, random and
      the oracle. results/e6_deferral.csv.gz.

e5    E5 (CLIP ViT-B/32 zero-shot, ImageNetV2 val): per-rank feature energy of each quantized model relative
      to dense, per-rank SQNR, and top-1 from one rank band of the dense feature basis (Bouguerra et al.'s
      protocol). results/e5_spectral.csv.gz; one run (zero-shot has no training seed).

mechanism  H5 controls (scripts/mechanism_controls.py, CIFAR-100N): un-memorization and clean-damage rates on
      train along the post-perturbation fine-tune (cosine over 1 epoch, solid; over 5 epochs, dashed) for the
      dense model, magnitude and random pruning and matched-norm weight noise; and un-memorization after the
      1-epoch fine-tune against how many train predictions the perturbation changes before any fine-tuning
      (BatchNorm statistics re-estimated). results/mechanism.csv.gz.

Scope (Nov 19): by default (--scope course) every output uses the course runs only, training seeds 0-2 on the
CIFAR-100 family plus the CLIP run, so the course report's figures do not move when paper runs land.
--scope paper uses every run (seeds 3-4, CIFAR-10/CIFAR-10N) and writes under <out>/paper/.

Every number is mean ± std (ddof=1) over training seeds. W8A8 calibration seeds and E3 noise draws are
averaged within a seed first; tail-accuracy changes are paired with the same seed's dense run.
Writes <fig>.pdf, <fig>.png and <fig>_data.csv (the plotted values: the figure's table view) to
results/figures/. Missing inputs print TODO(result) and write nothing.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm, to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from ctail.utils.paths import RESULTS_DIR  # noqa: E402

# Reference palette from the dataviz skill, validated in light mode on white: worst adjacent CVD ΔE 9.1,
# normal-vision ΔE 19.6. Slots 3-5 sit below 3:1 on white, so each figure also writes its values to
# <fig>_data.csv (the relief rule's table view).
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
SURFACE = "#ffffff"
INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#898781", "grid": "#e1e0d9", "axis": "#c3c2b7"}
SEQUENTIAL = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")  # blue 100→700
DIVERGING = ("#e34948", "#f0efec", "#2a78d6")  # red (hurts) ← gray midpoint → blue (helps)
DASHED = (0, (3, 2))  # short dashes, so a legend key shows several

STYLE = {
    "font.family": "DejaVu Sans",  # bundled with matplotlib: identical output on the laptop, Kaggle and Colab
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "text.color": INK["primary"], "axes.titlecolor": INK["primary"], "axes.labelcolor": INK["secondary"],
    "xtick.color": INK["axis"], "ytick.color": INK["axis"],
    "xtick.labelcolor": INK["secondary"], "ytick.labelcolor": INK["secondary"],
    "axes.edgecolor": INK["axis"], "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
    "grid.color": INK["grid"], "grid.linewidth": 0.6, "grid.linestyle": "-",
    "lines.linewidth": 1.5, "lines.markersize": 5,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "lines.dash_capstyle": "round",
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "pdf.fonttype": 42, "ps.fonttype": 42,  # TrueType, not Type 3: conference PDF checks reject Type 3
}

# Fixed family → color slot: a family keeps its color in every figure, whatever else is present.
# (legend label, level unit); FAMILIES order is the slot order.
FAMILIES = {
    "ptq_w": ("PTQ weight-only", "bits"),
    "ptq_w8a8": ("PTQ W8A8", "bits"),
    "prune_global": ("Magnitude pruning", "sparsity"),
    "prune_global+ft1": ("Magnitude pruning + 1 ep FT", "sparsity"),
    "prune_global+ft5": ("Magnitude pruning + 5 ep FT", "sparsity"),
    "prune_channel": ("Channel pruning", "channels"),
    "prune_channel+ft5": ("Channel pruning + 5 ep FT", "channels"),
    "svd": ("Weight SVD", "rank"),
}
STRONGER_AT_HIGHER_LEVEL = {"bits": False, "sparsity": True, "channels": True, "rank": False}
E1_REGIMES = ("ir100_clean", "ir1_c100n")
GRID_IMBALANCE = (1, 10, 100)
GRID_NOISE = ("clean", "sym20", "sym40")
SUBSPACES = {"tail": ("Tail subspace $P_T$", SERIES[0]), "head": ("Head subspace $P_H$", SERIES[1])}
E3_METRICS = {"churn": "Churn", "unmemorization_rate": "Un-memorization rate",
              "clean_damage_rate": "Clean-damage rate"}

KEY = ["run_id", "compression", "level", "calib_seed", "split", "metric"]
# tail-accuracy row per split: val has noisy labels, so its clean-label metric carries a suffix; test is clean
TAIL_METRIC = {"val": "acc_tail_clean", "test": "acc_tail"}
SPLIT_TEXT = {"val": "val, clean labels", "test": "test"}
_CONDITION = re.compile(r"^ir(\d+)_(clean|sym(\d+)|c100n)$")


# ------------------------------------------------------------------ reading results

# Which runs an output may use. None = every run. The small ViT (second architecture, Nov 19) is paper-only.
SCOPES = {"course": {"seeds": {0, 1, 2}, "datasets": {"cifar100", "imagenetv2"}, "exclude_models": {"vit_small"}},
          "paper": None}
_SCOPE = ["course"]


def set_scope(name: str) -> None:
    if name not in SCOPES:
        raise ValueError(f"scope must be one of {sorted(SCOPES)}, got {name!r}")
    _SCOPE[0] = name


def in_scope(df: pd.DataFrame) -> pd.DataFrame:
    rule = SCOPES[_SCOPE[0]]
    if rule is None:
        return df
    keep = df["seed"].isin(rule["seeds"])
    if "dataset" in df:
        keep &= df["dataset"].isin(rule["datasets"])
    if "model" in df:
        keep &= ~df["model"].isin(rule["exclude_models"])
    if "run_id" in df:  # rows whose model column names something else, e.g. a linear probe on a ViT's features
        keep &= ~df["run_id"].astype(str).str.split("__").str[1].isin(rule["exclude_models"])
    return df[keep]


def todo(name: str, reason: str) -> None:
    print(f"TODO(result): {name}: {reason}")


def norm_level(level: str) -> str:
    """'8' and '8.0', '0.50' and '0.5' name the same setting."""
    try:
        return f"{float(level):g}"
    except ValueError:
        return level


def read_results(path: Path) -> pd.DataFrame | None:
    """An append-only results CSV with reruns collapsed (the last row per key wins); None if missing."""
    if not path.exists():
        return None
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["seed"] = pd.to_numeric(df["seed"]).astype(int)
    df["level"] = df["level"].map(norm_level)
    df["calib_seed"] = df["calib_seed"].map(norm_level)  # early Kaggle rows wrote "1.0", later ones "1"
    df = in_scope(df)
    dup = df[df.duplicated(KEY, keep=False)]
    conflicts = int((dup.groupby(KEY)["value"].nunique() > 1).sum()) if len(dup) else 0
    if conflicts:
        print(f"warning: {path.name}: {conflicts} keys have rows with different values; keeping the latest "
              "(the compression/level columns do not encode every setting, e.g. W8A8 calib_method)")
    return df.drop_duplicates(KEY, keep="last").reset_index(drop=True)


def parse_condition(cond: str) -> tuple[int, str] | None:
    """'ir100_sym20' → (100, 'sym20')."""
    m = _CONDITION.match(cond)
    return (int(m[1]), m[2]) if m else None


OTHER_CONDITIONS = {"inv2_zeroshot": "ImageNetV2, CLIP ViT-B/32 zero-shot", "c10_clean": "CIFAR-10, clean",
                    "c10n_aggre": "CIFAR-10N, aggregate labels", "c10n_random1": "CIFAR-10N, random-1 labels",
                    "c10n_worst": "CIFAR-10N, worst labels"}


def condition_label(cond: str) -> str:
    parsed = parse_condition(cond)
    if parsed is None:
        return OTHER_CONDITIONS.get(cond, cond)
    ir, noise = parsed
    base = "CIFAR-100" if ir == 1 else f"CIFAR-100-LT (ρ={ir})"
    if noise == "c100n":
        return "CIFAR-100N" if ir == 1 else f"{base}, CIFAR-100N labels"
    return f"{base}, clean" if noise == "clean" else f"{base}, {noise[3:]}% sym. noise"


def condition_order(cond: str) -> tuple:
    parsed = parse_condition(cond)
    if parsed is None:
        return (9, 0, cond)
    ir, noise = parsed
    return ({"clean": 0, "c100n": 3}.get(noise, 1), int(noise[3:]) if noise.startswith("sym") else 0, ir, cond)


def compressed(df: pd.DataFrame, split: str, metric: str) -> pd.DataFrame:
    """One value per (condition, seed, compression, level); W8A8 calibration seeds are averaged."""
    sel = df[(df.compression != "none") & (df.split == split) & (df.metric == metric)]
    return sel.groupby(["condition", "seed", "compression", "level"], as_index=False)["value"].mean()


def delta_vs_dense(df: pd.DataFrame, split: str, metric: str, relative: bool = False) -> pd.DataFrame:
    """Compressed minus dense, paired by (condition, seed); with `relative`, divided by dense."""
    dense = df[(df.compression == "none") & (df.split == split) & (df.metric == metric)]
    dense = dense.groupby(["condition", "seed"], as_index=False)["value"].mean().rename(columns={"value": "dense"})
    out = compressed(df, split, metric).merge(dense, on=["condition", "seed"], how="inner")
    change = out["value"] - out["dense"]
    return out.assign(value=change / out["dense"] if relative else change).drop(columns="dense")


def over_seeds(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Mean, std (ddof=1) and count over seeds; NaN values (e.g. no memorized examples) are dropped."""
    return df.groupby(by, as_index=False)["value"].agg(mean="mean", std="std", n="count")


def missing_dense(df: pd.DataFrame, conditions, split: str, metric: str) -> list[str]:
    has_comp = set(df[(df.compression != "none") & (df.split == split) & (df.metric == metric)].condition)
    has_dense = set(df[(df.compression == "none") & (df.split == split) & (df.metric == metric)].condition)
    return [c for c in conditions if c in has_comp and c not in has_dense]


# ------------------------------------------------------------------ drawing helpers

def level_text(family: str, levels: list[str]) -> str:
    unit = FAMILIES[family][1]
    if unit == "bits":
        return "/".join(levels) + " bits"
    if unit == "rank":
        return "rank ×" + "/".join(levels)
    pct = "/".join(f"{100 * float(lv):g}" for lv in levels)
    return f"{pct}% sparsity" if unit == "sparsity" else f"{pct}% of channels"


def strength_order(family: str, levels) -> list[str]:
    """Levels from mildest to strongest compression."""
    return sorted(set(levels), key=float, reverse=not STRONGER_AT_HIGHER_LEVEL[FAMILIES[family][1]])


def placeholder(ax, text: str = "TODO(result)") -> None:
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color=INK["muted"], fontsize=7.5)


def corner_note(ax, text: str) -> None:
    ax.text(0.03, 0.95, text, transform=ax.transAxes, ha="left", va="top", color=INK["muted"], fontsize=6.5)


def series(ax, x, stats: pd.DataFrame, color: str, *, dashed: bool = False, marker: str = "o",
           line: bool = True) -> None:
    """Mean line with ± std error bars; hollow markers for the dashed (second) measure."""
    ax.errorbar(x, stats["mean"], yerr=stats["std"].fillna(0.0), color=color, ls=(DASHED if dashed else "-") if line
                else "none", marker=marker, mfc=SURFACE if dashed else color, mec=color if dashed else SURFACE,
                mew=1.0, elinewidth=0.8, capsize=0, zorder=3)


def text_on(fill) -> str:
    """White or ink, whichever contrasts more with the fill (WCAG relative luminance; crossover at 0.179)."""
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in fill[:3]]
    return SURFACE if 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] < 0.179 else INK["primary"]


def save(fig, out: Path, name: str, data: pd.DataFrame) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.pdf", out / f"{name}.png", out / f"{name}_data.csv"]
    fig.savefig(paths[0], bbox_inches="tight", metadata={"CreationDate": None})  # reproducible bytes
    fig.savefig(paths[1], bbox_inches="tight", dpi=200)
    plt.close(fig)
    data.to_csv(paths[2], index=False)
    for p in paths:
        print(f"wrote {p}")
    return paths


# ------------------------------------------------------------------ Fig. 1 (E1)

TOP1_METRIC = {"val": "top1_clean", "test": "top1"}
FIG1_TOP = {"tail": ("Δ tail accuracy vs. dense (pts)", TAIL_METRIC), "top1": ("Δ top-1 vs. dense (pts)", TOP1_METRIC)}


def fig1(df: pd.DataFrame | None, out: Path, model: str, split: str = "val", conditions: tuple[str, ...] = E1_REGIMES,
         top: str = "tail", name: str = "fig1") -> list[Path]:
    """E1 by default; `conditions` and `top` ("tail" or "top1", e.g. for balanced CIFAR-10N) give other versions."""
    top_label, top_metric = FIG1_TOP[top]
    if df is None:
        todo("fig1", "results/metrics.csv not found")
        return []
    df = df[df.model == model]
    for cond in missing_dense(df, conditions, split, top_metric[split]):
        todo("fig1", f"no dense (compression=none) {split} {top_metric[split]} rows for {cond}")
    data = pd.concat([delta_vs_dense(df, split, top_metric[split]).assign(quantity="delta_acc_tail_clean"),
                      compressed(df, "train", "unmemorization_rate").assign(quantity="unmemorization_rate"),
                      compressed(df, "train", "clean_damage_rate").assign(quantity="clean_damage_rate")])
    data = data[data.condition.isin(conditions)]
    unknown = sorted(set(data.compression) - set(FAMILIES))
    if unknown:
        print(f"fig1: skipping families without a color slot: {unknown}")
    data = data[data.compression.isin(FAMILIES)]
    if data.empty:
        todo("fig1", f"no E1 rows for {model} in {'/'.join(conditions)}")
        return []
    stats = over_seeds(data, ["condition", "compression", "level", "quantity"])
    stats[["mean", "std"]] *= 100  # percentage points / percent
    for cond in conditions:
        if cond not in set(stats.condition):
            todo("fig1", f"no E1 rows for {cond}")
    families = [f for f in FAMILIES if f in set(stats.compression)]
    order = {f: strength_order(f, stats.loc[stats.compression == f, "level"]) for f in families}
    stats["position"] = [order[f].index(lv) + 1 for f, lv in zip(stats.compression, stats.level)]
    stats["family"] = stats.compression.map(lambda f: FAMILIES[f][0])
    dodge = {f: 0.05 * (i - (len(families) - 1) / 2) for i, f in enumerate(families)}

    with plt.rc_context(STYLE):
        ncol = len(conditions)
        fig, axes = plt.subplots(2, ncol, figsize=(6.75 if ncol <= 2 else 1.75 * ncol + 0.5, 4.6), sharex=True,
                                 sharey="row", layout="constrained", squeeze=False)
        for j, cond in enumerate(conditions):
            top, bottom = axes[0, j], axes[1, j]
            top.set_title(condition_label(cond) if ncol <= 2 else condition_label(cond).replace(", ", ",\n"))
            top.axhline(0, color=INK["secondary"], lw=0.8, zorder=2)
            s = stats[stats.condition == cond]
            for f in families:
                color = SERIES[list(FAMILIES).index(f)]
                for ax, quantity, dashed in ((top, "delta_acc_tail_clean", False),
                                             (bottom, "unmemorization_rate", False),
                                             (bottom, "clean_damage_rate", True)):
                    q = s[(s.compression == f) & (s.quantity == quantity)].sort_values("position")
                    if len(q):
                        series(ax, q.position + dodge[f], q, color, dashed=dashed)
            if not (s.quantity == "delta_acc_tail_clean").any():
                placeholder(top)
            unmem = s[s.quantity == "unmemorization_rate"]["mean"]
            if not (s.quantity == "clean_damage_rate").any():
                placeholder(bottom)
            elif not np.isfinite(unmem).any():
                corner_note(bottom, "no noisy labels: un-memorization undefined" if ncol <= 2
                            else "no noisy labels:\nun-memorization undefined")
        axes[0, 0].set_ylabel(f"{top_label}\n{SPLIT_TEXT[split]}")
        axes[1, 0].set_ylabel("Rate on train (%)")
        n_steps = int(stats.position.max())
        for ax in axes[1]:
            ax.set_xticks(range(1, n_steps + 1))
            ax.set_xlim(0.6, n_steps + 0.4)
            ax.set_xlabel("Compression strength (mild → strong)" if ncol <= 2 else "Strength (mild → strong)")
        for row, quantity in ((0, "delta_acc_tail_clean"), (1, "clean_damage_rate")):
            if not (stats.quantity == quantity).any():  # a whole row of TODO panels: no meaningless ticks
                axes[row, 0].set_yticks([])
        handles = [Line2D([], [], color=SERIES[list(FAMILIES).index(f)], marker="o",
                          label=f"{FAMILIES[f][0]} ({level_text(f, order[f])})") for f in families]
        handles += [Line2D([], [], color=INK["secondary"], marker="o", mec=SURFACE, label="Un-memorization rate"),
                    Line2D([], [], color=INK["secondary"], ls=DASHED, marker="o", mfc=SURFACE,
                           label="Clean-damage rate")]
        fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, handlelength=3.5)
        return save(fig, out, name, stats)


# ------------------------------------------------------------------ Fig. 2 (E2)

def heatmap(ax, cells: dict, cmap, norm, fmt, undefined: set):
    """3×3 imbalance × noise grid; cells maps condition → (mean, std). Missing cells say TODO(result).
    Returns the mesh for a colorbar, or None when no cell has a value."""
    grid = np.full((len(GRID_IMBALANCE), len(GRID_NOISE)), np.nan)
    for i, ir in enumerate(GRID_IMBALANCE):
        for j, noise in enumerate(GRID_NOISE):
            grid[i, j] = cells.get(f"ir{ir}_{noise}", (np.nan, np.nan))[0]
    mesh = ax.pcolormesh(np.ma.masked_invalid(grid), cmap=cmap, norm=norm, edgecolors=SURFACE, linewidth=2)
    for i, ir in enumerate(GRID_IMBALANCE):
        for j, noise in enumerate(GRID_NOISE):
            cond = f"ir{ir}_{noise}"
            mean, std = cells.get(cond, (np.nan, np.nan))
            if np.isfinite(mean):
                text = fmt(mean).replace("-", "−") + (f"\n± {std:.1f}" if np.isfinite(std) else "")
                color = text_on(cmap(norm(mean)))
            else:
                text = "n/a\n(no noise)" if noise in undefined else "TODO(result)"
                color = INK["muted"]
            ax.text(j + 0.5, i + 0.5, text, ha="center", va="center", color=color, fontsize=7)
    ax.set_xticks(np.arange(len(GRID_NOISE)) + 0.5, ["clean" if n == "clean" else f"{n[3:]}%" for n in GRID_NOISE])
    ax.set_yticks(np.arange(len(GRID_IMBALANCE)) + 0.5, [str(ir) for ir in GRID_IMBALANCE])
    ax.invert_yaxis()
    ax.set_xlabel("Symmetric label noise")
    ax.set_ylabel("Imbalance ratio ρ")
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return mesh if np.isfinite(grid).any() else None


def fig2(df: pd.DataFrame | None, out: Path, model: str, compression: str, level: str,
         relative: bool = False, split: str = "val") -> list[Path]:
    """With `relative`, the left panel is the change as a share of the dense model's tail accuracy,
    which is low on noisy, imbalanced cells (a floor effect hides damage in absolute points)."""
    if df is None:
        todo("fig2", "results/metrics.csv not found")
        return []
    level = norm_level(level)
    df = df[df.model == model]
    grid = [f"ir{ir}_{n}" for ir in GRID_IMBALANCE for n in GRID_NOISE]
    for cond in missing_dense(df, grid, split, TAIL_METRIC[split]):
        todo("fig2", f"no dense (compression=none) {split} {TAIL_METRIC[split]} rows for {cond}")
    delta_q = "rel_delta_acc_tail_clean" if relative else "delta_acc_tail_clean"
    data = pd.concat([delta_vs_dense(df, split, TAIL_METRIC[split], relative).assign(quantity=delta_q),
                      compressed(df, "train", "unmemorization_rate").assign(quantity="unmemorization_rate")])
    data = data[(data.compression == compression) & (data.level == level)]
    if "ir1_c100n" in set(data.condition):
        print("fig2: ir1_c100n is off the synthetic noise × imbalance grid; not drawn")
    data = data[data.condition.isin(grid)]
    if data.empty:
        todo("fig2", f"no {compression} level {level} rows for {model} on the noise × imbalance grid")
        return []
    stats = over_seeds(data, ["condition", "quantity"])
    stats[["mean", "std"]] *= 100
    stats.insert(0, "compression", compression)
    stats.insert(1, "level", level)
    for cond in sorted(set(grid) - set(stats.condition), key=condition_order):
        todo("fig2", f"no {compression} level {level} rows for {cond}")
    cells = {q: {r.condition: (r.mean, r.std) for r in stats[stats.quantity == q].itertuples()}
             for q in (delta_q, "unmemorization_rate")}

    with plt.rc_context(STYLE):
        fig, (left, right) = plt.subplots(1, 2, figsize=(6.75, 2.8), layout="constrained")
        delta = [m for m, _ in cells[delta_q].values() if np.isfinite(m)]
        bound = max([abs(m) for m in delta] + [1e-9])
        mesh = heatmap(left, cells[delta_q], LinearSegmentedColormap.from_list("div", DIVERGING),
                       TwoSlopeNorm(vcenter=0.0, vmin=-bound, vmax=bound),
                       (lambda m: f"{m:+.0f}") if relative else (lambda m: f"{m:+.1f}"), set())
        left.set_title("Tail-accuracy change, % of dense" if relative else "Net tail-accuracy change vs. dense (pts)")
        if mesh is not None:
            fig.colorbar(mesh, ax=left, shrink=0.85).outline.set_visible(False)
        unmem = [m for m, _ in cells["unmemorization_rate"].values() if np.isfinite(m)]
        mesh = heatmap(right, cells["unmemorization_rate"], LinearSegmentedColormap.from_list("seq", SEQUENTIAL),
                       Normalize(vmin=0.0, vmax=max(unmem + [1e-9])), lambda m: f"{m:.1f}", {"clean"})
        right.set_title("Un-memorization rate on train (%)")
        if mesh is not None:
            fig.colorbar(mesh, ax=right, shrink=0.85).outline.set_visible(False)
        name = FAMILIES[compression][0] if compression in FAMILIES else compression
        unit = level_text(compression, [level]) if compression in FAMILIES else f"level {level}"
        fig.suptitle(f"{name}, {unit}; tail accuracy on {SPLIT_TEXT[split]}", fontsize=8.5)
        return save(fig, out, "fig2", stats)


# ------------------------------------------------------------------ Fig. 3 (E3)

def fig3(e3: pd.DataFrame | None, out: Path, model: str, conditions: tuple[str, ...] | None = E1_REGIMES) -> list[Path]:
    """`conditions` = None draws every condition present (one row each; appendix size)."""
    if e3 is None:
        todo("fig3", "results/e3_subspace.csv not found")
        return []
    e3 = e3[e3.model == model]
    if conditions is not None:
        e3 = e3[e3.condition.isin(conditions)]
    e3 = e3.assign(intervention=e3.compression.str.split("#").str[0])
    sel = e3[e3.intervention.str.match(r"^(truncate|noise)_(tail|head)$") & (e3.split == "train")
             & e3.metric.isin(E3_METRICS)]
    if sel.empty:
        todo("fig3", f"no intervention rows for {model} in results/e3_subspace.csv")
        return []
    per_seed = sel.groupby(["condition", "seed", "intervention", "level", "metric"], as_index=False)["value"].mean()
    stats = over_seeds(per_seed, ["condition", "intervention", "level", "metric"])
    stats[["mean", "std"]] *= 100
    k = over_seeds(e3[(e3.compression == "basis") & (e3.metric == "head_dim_k")], ["condition"])
    k = {r.condition: (r.mean, r.std) for r in k.itertuples()}
    conditions = sorted(set(stats.condition), key=condition_order)
    scales = sorted({float(lv) for lv in stats.loc[stats.intervention.str.startswith("noise"), "level"]})
    remove_x = len(scales) + 0.3

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(conditions), len(E3_METRICS), figsize=(6.75, 1.75 * len(conditions) + 0.8),
                                 squeeze=False, layout="constrained")
        for i, cond in enumerate(conditions):
            s = stats[stats.condition == cond]
            for j, metric in enumerate(E3_METRICS):
                ax = axes[i, j]
                m = s[s.metric == metric]
                for sub, (_, color) in SUBSPACES.items():
                    noise = m[m.intervention == f"noise_{sub}"].assign(x=lambda d: d.level.astype(float))
                    noise = noise.sort_values("x")
                    if len(noise):
                        series(ax, [scales.index(x) for x in noise.x], noise, color)
                    trunc = m[m.intervention == f"truncate_{sub}"]
                    if len(trunc):
                        series(ax, [remove_x] * len(trunc), trunc, color, marker="D", line=False)
                if not np.isfinite(m["mean"]).any():
                    undefined = metric == "unmemorization_rate" and len(m)
                    placeholder(ax, "no noisy labels:\nun-memorization undefined" if undefined else "TODO(result)")
                    ax.set_yticks([])
                ax.axvline(len(scales) - 0.35, color=INK["grid"], lw=0.8, zorder=1)
                ax.set_xticks(list(range(len(scales))) + [remove_x], [f"{x:g}" for x in scales] + ["remove"])
                ax.set_xlim(-0.4, remove_x + 0.4)
                if i == 0:
                    ax.set_title(f"{E3_METRICS[metric]} (%)")
                if i == len(conditions) - 1:
                    ax.set_xlabel("Noise scale s  |  removal")
            kk = k.get(cond)
            k_text = "" if kk is None else f"\nk = {kk[0]:.0f}" + (f" ± {kk[1]:.0f}" if np.isfinite(kk[1]) else "")
            axes[i, 0].set_ylabel(condition_label(cond) + k_text)
        handles = [Line2D([], [], color=c, marker="o", mec=SURFACE, label=lbl) for lbl, c in SUBSPACES.values()]
        handles += [Line2D([], [], color=INK["secondary"], marker="o", mec=SURFACE,
                           label="Gaussian noise in the subspace, ‖ε‖ = s‖h − μ‖ (matched norm)"),
                    Line2D([], [], color=INK["secondary"], ls="none", marker="D", mec=SURFACE,
                           label="Subspace removed (truncation)")]
        fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
        return save(fig, out, "fig3", stats)


# ------------------------------------------------------------------ deferral (E6)

DEFERRAL_PANELS = ("ir1_c100n:ptq_w_3", "ir1_c100n:svd_0.5", "ir100_clean:prune_global_0.9_ft1")
# score → (legend label, color, dashed); the oracle runs off the top of most panels and is noted in the corner
DEFERRAL_LINES = {
    "margin": ("Dense margin", SERIES[0], False), "msp": ("Dense MSP", SERIES[1], False),
    "srs_abs": ("Dense |SRS|", SERIES[6], False), "comp_msp": ("Compressed model's MSP", SERIES[2], False),
    "random": ("Random", INK["secondary"], True), "oracle": ("Oracle", INK["primary"], True),
}


def tag_label(tag: str) -> str:
    """Readable name for a compressed-model tag, e.g. prune_global_0.9_ft1 → 'Magnitude pruning 90%, 1 ep FT'."""
    if m := re.fullmatch(r"ptq_w_(\d+)", tag):
        return f"PTQ weight-only, {m[1]} bits"
    if m := re.fullmatch(r"ptq_w8a8_8_(\w+?)_n\d+", tag):
        return f"PTQ W8A8 ({m[1]} calibration)"
    if m := re.fullmatch(r"prune_(global|channel)_([\d.]+)_ft(\d+)", tag):
        what = "Magnitude pruning" if m[1] == "global" else "Channel pruning"
        return f"{what} {float(m[2]):.0%}" + (f", {m[3]} ep FT" if m[3] != "0" else "")
    if m := re.fullmatch(r"svd_([\d.]+)", tag):
        return f"Weight SVD, rank fraction {m[1]}"
    return tag


def deferral(e6: pd.DataFrame | None, out: Path, model: str, panels: tuple[str, ...] = DEFERRAL_PANELS,
             split: str = "val") -> list[Path]:
    if e6 is None:
        todo("deferral", "results/e6_deferral.csv.gz not found (run scripts/e6_deferral.py)")
        return []
    e6 = e6[(e6.model == model) & (e6.split == split) & e6.metric.str.startswith(("acc_at:", "base:"))]
    curve = e6[e6.metric.str.startswith("acc_at:")]
    parts = curve.metric.str.split(":", expand=True)
    curve = curve.assign(pct=pd.to_numeric(parts[1]), score=parts[2])
    rows, stats = [], []
    for panel in panels:
        cond, tag = panel.split(":", 1)
        c = curve[(curve.condition == cond) & (curve.compression.str.replace(r"_c\d+$", "", regex=True) == tag)]
        if c.empty:
            todo("deferral", f"no rows for {panel}")
            continue
        c = c.groupby(["seed", "score", "pct"], as_index=False)["value"].mean()  # W8A8 calibration seeds
        st = over_seeds(c, ["score", "pct"]).assign(panel=panel)
        st[["mean", "std"]] *= 100
        base = e6[(e6.condition == cond) & (e6.compression.str.replace(r"_c\d+$", "", regex=True) == tag)
                  & e6.metric.isin(["base:dense_acc", "base:comp_acc"])]
        rows.append((panel, cond, tag, st, base.groupby("metric")["value"].mean() * 100))
        stats.append(st)
    if not rows:
        return []
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(rows), figsize=(2.3 * len(rows) + 0.4, 2.6), layout="constrained", squeeze=False)
        for ax, (panel, cond, tag, st, base) in zip(axes[0], rows):
            for score, (label, color, dashed) in DEFERRAL_LINES.items():
                line = st[st.score == score].sort_values("pct")
                if not line.empty:
                    ax.plot(line.pct, line["mean"], color=color, ls=DASHED if dashed else "-", lw=1.3, label=label)
            ax.axhline(base["base:dense_acc"], color=INK["muted"], lw=0.8, ls=":", zorder=1)
            ax.text(50, base["base:dense_acc"], "dense", ha="right", va="bottom", color=INK["muted"], fontsize=6.5)
            shown = st[(st.score != "oracle") & (st.pct <= 50)]["mean"]
            lo, hi = min(shown.min(), base["base:comp_acc"]), max(shown.max(), base["base:dense_acc"])
            ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.25 * (hi - lo))
            ax.set_xlim(0, 50)
            oracle10 = st[(st.score == "oracle") & (st.pct == 10)]["mean"]
            if not oracle10.empty:
                ax.text(0.97, 0.04, f"oracle at 10%: {oracle10.iloc[0]:.1f}", transform=ax.transAxes, ha="right",
                        va="bottom", color=INK["muted"], fontsize=6.5)
            ax.set_title(f"{condition_label(cond)}\n{tag_label(tag)}", fontsize=7.5)
            ax.set_xlabel("Inputs deferred to dense (%)")
        axes[0, 0].set_ylabel(f"System {split} accuracy (%)")
        handles = [Line2D([], [], color=c, ls=DASHED if d else "-", label=lbl) for lbl, c, d in DEFERRAL_LINES.values()]
        fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
        return save(fig, out, "deferral", pd.concat(stats))


# ------------------------------------------------------------------ E5 (CLIP)

E5_RANK_BINS = ((1, 8), (9, 16), (17, 32), (33, 64), (65, 128), (129, 256), (257, 512))  # 1-based, inclusive
E5_BANDS = ("0_16", "16_64", "64_128", "128_256", "256_512")


def e5(sp: pd.DataFrame | None, out: Path) -> list[Path]:
    if sp is None:
        todo("e5", "results/e5_spectral.csv.gz not found (run scripts/e5_clip.py)")
        return []
    sp = sp[sp.split == "val"]
    parts = sp.metric.str.split(":", n=1, expand=True)
    sp = sp.assign(kind=parts[0], key=parts[1], bits=sp.level.where(sp.compression != "none", "dense"))
    models = ["dense"] + sorted({b for b in sp.bits if b != "dense"}, key=float, reverse=True)
    colors = {"dense": INK["primary"], **{b: SERIES[i] for i, b in enumerate(models[1:])}}
    label = {"dense": "Dense", **{b: f"{b}-bit weights" for b in models[1:]}}

    def per_bin(kind: str, bits: str, reduce) -> list[float]:
        d = sp[(sp.kind == kind) & (sp.bits == bits)]
        v = d.set_index(d.key.astype(int))["value"].sort_index()
        return [reduce(v.loc[lo - 1:hi - 1]) for lo, hi in E5_RANK_BINS]

    energy_dense = per_bin("energy", "dense", lambda x: x.to_numpy())
    rows = []
    with plt.rc_context(STYLE):
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(6.75, 2.5), layout="constrained")
        x = np.arange(len(E5_RANK_BINS))
        ticks = [f"{lo}–{hi}" for lo, hi in E5_RANK_BINS]
        for b in models[1:]:
            ratio = [float(np.exp(np.mean(np.log(q / d)))) for q, d in zip(per_bin("energy", b, lambda v: v.to_numpy()), energy_dense)]
            sqnr = per_bin("sqnr", b, lambda v: float(v.mean()))
            ax1.plot(x, ratio, color=colors[b], marker="o", ms=3)
            ax2.plot(x, sqnr, color=colors[b], marker="o", ms=3)
            rows += [{"panel": "energy_ratio", "model": b, "ranks": t, "value": r} for t, r in zip(ticks, ratio)]
            rows += [{"panel": "sqnr_db", "model": b, "ranks": t, "value": q} for t, q in zip(ticks, sqnr)]
        ax1.axhline(1.0, color=INK["muted"], lw=0.8, ls=":")
        ax1.set_yscale("log", base=2)
        ax1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        for ax, title in ((ax1, "Energy vs. dense (ratio)"), (ax2, "SQNR per direction (dB)")):
            ax.set_xticks(x, ticks, rotation=45, ha="right")
            ax.set_xlabel("Rank of dense eigen-direction")
            ax.set_title(title)
        for b in models:
            d = sp[(sp.kind == "band_acc") & (sp.bits == b)].set_index("key")["value"]
            acc = [100 * float(d.get(k, np.nan)) for k in E5_BANDS]
            ax3.plot(range(len(E5_BANDS)), acc, color=colors[b], marker="o", ms=3, ls=DASHED if b == "dense" else "-")
            rows += [{"panel": "band_top1", "model": b, "ranks": k, "value": a} for k, a in zip(E5_BANDS, acc)]
        ax3.set_xticks(range(len(E5_BANDS)), [k.replace("_", "–") for k in E5_BANDS], rotation=45, ha="right")
        ax3.set_xlabel("Eigen-directions kept (rank band)")
        ax3.set_title("Top-1 from one band (%)")
        handles = [Line2D([], [], color=colors[b], marker="o", ms=3, ls=DASHED if b == "dense" else "-", label=label[b])
                   for b in models]
        fig.legend(handles=handles, loc="outside lower center", ncol=len(models), frameon=False)
        fig.suptitle("CLIP ViT-B/32 zero-shot, ImageNetV2 val: weight-only PTQ of the image tower", fontsize=8.5)
        return save(fig, out, "e5", pd.DataFrame(rows))


# ------------------------------------------------------------------ H5 mechanism controls

MECH_ARMS = {"dense": ("Dense, fine-tuned only", INK["primary"], "D"), "magnitude": ("Magnitude pruning", SERIES[2], "o"),
             "random": ("Random pruning", SERIES[6], "s"), "noise": ("Weight noise", SERIES[3], "^"),
             "shrink": ("Shrink & perturb", SERIES[0], "v")}  # paper scope only (results/mechanism_sp.csv.gz)
# settings drawn along the fine-tune: (arm, sparsity); random pruning's two sparsities share a color, not a marker
MECH_TRAJECTORIES = (("dense", "0"), ("magnitude", "0.9"), ("random", "0.5"), ("random", "0.7"), ("noise", "0.9"))
MECH_RANDOM_MARKER = {"0.5": "s", "0.7": "P"}


def mech_frame(mech: pd.DataFrame) -> pd.DataFrame:
    """Rows of results/mechanism.csv.gz with arm, noise scale, budget, metric name and epochs split out."""
    mech = mech[mech.metric != "wall_clock_s"]
    name_ep = mech.metric.str.rsplit("@", n=1, expand=True)
    m = mech.compression.str.extract(r"^mech_(?P<arm>[a-z]+)(?P<scale>\d*)_b(?P<budget>\d+)$")
    # scale is 1 for every arm but noiseK (a NaN key would make groupby drop the row)
    return mech.assign(arm=m.arm, scale=pd.to_numeric(m.scale.replace("", "1")),
                       budget=pd.to_numeric(m.budget), name=name_ep[0], ep=pd.to_numeric(name_ep[1]))


def read_mechanism(results: Path) -> pd.DataFrame | None:
    """results/mechanism.csv.gz; in the paper scope also the Shrink & Perturb arm (results/mechanism_sp.csv.gz)."""
    mech = read_results(results / "mechanism.csv.gz")
    if _SCOPE[0] == "paper" and (results / "mechanism_sp.csv.gz").exists():
        sp = read_results(results / "mechanism_sp.csv.gz")
        mech = sp if mech is None else pd.concat([mech, sp], ignore_index=True)
    return mech


def mech_setting(arm: str, level: str, scale: float = 1.0) -> str:
    if arm == "dense":
        return "dense FT"
    if arm == "shrink":
        return f"shrink & perturb λ={float(level):g}"
    what = f"{float(level):.0%}"
    return f"noise ×{scale:g} ({what} norm)" if arm == "noise" else f"{arm} {what}"


def mech_name(cond: str) -> str:
    """Output name: CIFAR-100N (the main setting) is plain `mechanism`, other conditions get a suffix."""
    return "mechanism" if cond == "ir1_c100n" else f"mechanism_{cond}"


def mechanism(mech: pd.DataFrame | None, out: Path, model: str = "resnet18_cifar") -> list[Path]:
    """One figure per condition in results/mechanism.csv.gz, for one architecture."""
    if mech is None:
        todo("mechanism", "results/mechanism.csv.gz not found (run scripts/mechanism_controls.py)")
        return []
    mech = mech[mech.model == model]
    if mech.empty:
        todo("mechanism", f"no mechanism-control rows for model {model}")
        return []
    d = mech_frame(mech)
    st = over_seeds(d, ["condition", "arm", "scale", "level", "budget", "name", "ep"])
    st[["mean", "std"]] *= 100
    written = []
    for cond in sorted(set(st.condition), key=condition_order):
        written += mechanism_one(st[st.condition == cond], cond, out, has_bn=model not in NO_BATCHNORM)
    return written


NO_BATCHNORM = {"vit_small"}  # LayerNorm only: nothing to re-estimate, the bn_ metrics equal the plain ones


def mechanism_one(st: pd.DataFrame, cond: str, out: Path, has_bn: bool = True) -> list[Path]:
    disruption = "bn_churn" if (st.name == "bn_churn").any() else "churn"
    rows = []
    with plt.rc_context(STYLE):
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(6.75, 2.6), layout="constrained")
        for arm, level in MECH_TRAJECTORIES:
            _, color, marker = MECH_ARMS[arm]
            marker = MECH_RANDOM_MARKER.get(level, marker) if arm == "random" else marker
            for budget, dashed in ((1, False), (5, True)):
                for ax, name in ((ax1, "unmemorization_rate"), (ax2, "clean_damage_rate")):
                    q = st[(st.arm == arm) & (st.level == level) & (st.budget == budget) & (st.name == name)
                           & (st.scale == 1) & (st.ep > 0)].sort_values("ep")
                    if q.empty:
                        continue
                    ax.errorbar(q.ep, q["mean"], yerr=q["std"].fillna(0), color=color, marker=marker,
                                ms=4.5 if marker == "P" else 3.5,
                                ls=DASHED if dashed else "-", mfc=SURFACE if dashed else color,
                                mec=color if dashed else SURFACE, mew=0.9, elinewidth=0.7, capsize=0, zorder=3)
                    rows += [{"panel": name, "setting": mech_setting(arm, level), "budget_epochs": budget,
                              "epochs": r.ep, "mean": r.mean, "std": r.std} for r in q.itertuples()]
        for ax, title in ((ax1, "(a) Un-memorization rate (%)"), (ax2, "(b) Clean-damage rate (%)")):
            ax.set_xscale("log", base=2)
            ax.set_xticks([0.125, 0.25, 0.5, 1, 2, 3, 5], ["⅛", "¼", "½", "1", "2", "3", "5"])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xlabel("Epochs fine-tuned on noisy labels")
            ax.set_title(title)
            ax.set_ylim(bottom=-1.5)
        # (c) un-memorization after the 1-epoch fine-tune vs. step-0 disruption, every setting
        x = st[(st.budget == 1) & (st.name == disruption) & (st.ep == 0)]
        y = st[(st.budget == 1) & (st.name == "unmemorization_rate") & (st.ep == 1)]
        xy = x.merge(y, on=["arm", "scale", "level"], suffixes=("_x", "_y"))
        has_shrink, shrink_labels = (xy.arm == "shrink").any(), []
        for r in xy.itertuples():
            _, color, marker = MECH_ARMS[r.arm]
            ax3.errorbar(r.mean_x, r.mean_y, xerr=r.std_x if np.isfinite(r.std_x) else 0,
                         yerr=r.std_y if np.isfinite(r.std_y) else 0, color=color, marker=marker, ms=4, ls="none",
                         mec=SURFACE, mew=0.6, elinewidth=0.7, capsize=0, zorder=3)
            rows.append({"panel": f"unmem_after_1ep_vs_{disruption}_step0", "setting": mech_setting(r.arm, r.level, r.scale),
                         "budget_epochs": 1, "epochs": 1.0, "x_mean": r.mean_x, "x_std": r.std_x,
                         "mean": r.mean_y, "std": r.std_y})
            if r.arm == "shrink":  # sits at x ≈ 0 (it barely changes predictions): labelled by height, below
                if r.mean_y > 10:
                    shrink_labels.append((r.mean_x, r.mean_y, f"λ{float(r.level):g}"))
            elif 5 < r.mean_x and (r.mean_x < 90 or r.mean_y > 10):  # label the informative points, not the clusters
                left = r.arm == "random" or r.mean_x > 90  # random pruning sits just left of magnitude 90%
                text = f"×{r.scale:g}" if r.arm == "noise" else f"{float(r.level):.0%}"
                ax3.annotate(text, (r.mean_x, r.mean_y),
                             xytext=(-5 if left else 5, 0), textcoords="offset points", ha="right" if left else "left",
                             va="center", fontsize=6.5, color=INK["secondary"])
        note = ["BatchNorm statistics\nre-estimated first"] if disruption == "bn_churn" and has_bn else []
        # what happens past the point where the clean signal is gone too: name it with the data
        dmg = st[(st.budget == 1) & (st.name == "clean_damage_rate") & (st.ep == 1)].merge(
            x[["arm", "scale", "level", "mean"]], on=["arm", "scale", "level"], suffixes=("", "_x"))
        wiped = dmg[dmg.mean_x > 90]
        if len(wiped) and not has_shrink:  # with Shrink & Perturb the corner is taken; the numbers stay in the CSV
            note.append(f"> 90% changed: clean damage\n{wiped['mean'].min():.0f}–{wiped['mean'].max():.0f}% after 1 epoch")
        if len(wiped):
            rows += [{"panel": "clean_damage_after_1ep_when_over_90pct_changed", "setting": mech_setting(r.arm, r.level, r.scale),
                      "budget_epochs": 1, "epochs": 1.0, "x_mean": r.mean_x, "mean": r.mean, "std": r.std}
                     for r in wiped.itertuples()]
        ax3.set_xlim(-3, 103)
        ax3.set_ylim(bottom=-1.5)
        if has_shrink:  # its points reach the top-left corner: keep them below the note, labels spaced apart
            lines = sum(t.count("\n") + 1 for t in note)
            ax3.set_ylim(-1.5, (xy.mean_y.max() + 1.5) / (1 - 0.1 - 0.12 * lines) - 1.5)
            lo, hi = ax3.get_ylim()
            last = np.inf
            for x0, y0, text in sorted(shrink_labels, key=lambda t: -t[1]):
                last = min(y0, last - 0.08 * (hi - lo))
                ax3.annotate(text, (x0, y0), xytext=(x0 + 4, last), textcoords="data", ha="left", va="center",
                             fontsize=6.5, color=INK["secondary"])
        ax3.set_xlabel("Train predictions changed by the\nperturbation, before fine-tuning (%)")
        if note:
            corner_note(ax3, "\n".join(note))
        ax3.set_title("(c) Un-memorization after 1 epoch (%)")
        handles = [Line2D([], [], color=c, marker=m, ls="none", mec=SURFACE, label=lbl)
                   for arm, (lbl, c, m) in MECH_ARMS.items() if (st.arm == arm).any()]
        handles += [Line2D([], [], color=INK["secondary"], marker="o", mec=SURFACE, label="Cosine over 1 epoch"),
                    Line2D([], [], color=INK["secondary"], ls=DASHED, marker="o", mfc=SURFACE, label="Cosine over 5 epochs")]
        fig.legend(handles=handles, loc="outside lower center", ncol=6, frameon=False, handlelength=2.5, columnspacing=1.2)
        fig.suptitle(f"{condition_label(cond)}: disrupting the memorized solution, then fine-tuning on the noisy labels\n"
                     "(a, b: random pruning ■ 50%, ✚ 70%; magnitude pruning and noise at 90%. c: every setting, labelled by "
                     f"sparsity or noise scale{' or shrink factor λ' if (st.arm == 'shrink').any() else ''})", fontsize=8)
        return save(fig, out, mech_name(cond), pd.DataFrame(rows))


# ------------------------------------------------------------------ CLI

def main(argv: list[str] | None = None) -> list[Path]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("figure", choices=["fig1", "fig2", "fig3", "deferral", "e5", "mechanism", "all"])
    ap.add_argument("--results", type=Path, default=RESULTS_DIR, help="directory holding the results CSVs")
    ap.add_argument("--out", type=Path, default=None, help="default: <results>/figures")
    ap.add_argument("--model", default="resnet18_cifar")
    ap.add_argument("--compression", default="ptq_w", help="fig2: compression family")
    ap.add_argument("--level", default="4", help="fig2: compression level")
    ap.add_argument("--relative", action="store_true", help="fig2: tail change as a share of dense tail accuracy")
    ap.add_argument("--panels", default=",".join(DEFERRAL_PANELS), help="deferral: condition:tag,...")
    ap.add_argument("--conditions", default="e1",
                    help="fig3: 'e1' (the two E1 regimes) or 'all'; fig1: 'e1' or a comma-separated list of conditions")
    ap.add_argument("--top", choices=sorted(FIG1_TOP), default="tail",
                    help="fig1: top row shows the tail-accuracy change (default) or the top-1 change (balanced data)")
    ap.add_argument("--split", choices=["val", "test"], default="val",
                    help="fig1/fig2/deferral: evaluation split (test only after scripts/final_eval.py)")
    ap.add_argument("--scope", choices=sorted(SCOPES), default="course",
                    help="course: seeds 0-2, CIFAR-100 family and CLIP; paper: every run (default out: <results>/figures/paper)")
    args = ap.parse_args(argv)
    set_scope(args.scope)
    out = args.out or args.results / "figures" / ("paper" if args.scope == "paper" else "")
    if args.out is None and args.model != "resnet18_cifar":
        out = out / args.model  # e.g. figures/paper/vit_small/: same file names as the ResNet's, never overwriting them
    which = ["fig1", "fig2", "fig3", "deferral", "e5", "mechanism"] if args.figure == "all" else [args.figure]
    metrics = read_results(args.results / "metrics.csv") if {"fig1", "fig2"} & set(which) else None
    written = []
    if "fig1" in which:
        conds = E1_REGIMES if args.conditions in ("e1", "all") else tuple(args.conditions.split(","))
        written += fig1(metrics, out, args.model, args.split, conds, args.top)
    if "fig2" in which:
        written += fig2(metrics, out, args.model, args.compression, args.level, args.relative, args.split)
    if "fig3" in which:
        written += fig3(read_results(args.results / "e3_subspace.csv"), out, args.model,
                        None if args.conditions == "all" else E1_REGIMES)
    if "deferral" in which:
        written += deferral(read_results(args.results / "e6_deferral.csv.gz"), out, args.model,
                            tuple(args.panels.split(",")), args.split)
    if "e5" in which:
        written += e5(read_results(args.results / "e5_spectral.csv.gz"), out)
    if "mechanism" in which:
        written += mechanism(read_mechanism(args.results), out, args.model)
    return written


if __name__ == "__main__":
    main()
