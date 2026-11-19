#!/bin/bash
# Regenerate every course figure, table and report number from results/ (course scope: training seeds 0-2 on the
# CIFAR-100 family plus the CLIP run). After the paper runs landed (Nov 19) these outputs must stay byte-identical:
#   bash scripts/course_outputs.sh && git status --short results/figures results/tables results/go_no_go
set -euo pipefail
cd "$(dirname "$0")/.."
F="uv run python scripts/make_figures.py"; T="uv run python scripts/make_tables.py"
$F fig1
$F fig2 --compression prune_global+ft1 --level 0.9 --out results/figures/fig2_prune90ft1
$F fig2 --compression ptq_w --level 4
$F fig2 --compression prune_global+ft1 --level 0.9 --relative --out results/figures/fig2_prune90ft1_rel
$F fig3
$F fig3 --conditions all --out results/figures/appendix
$F deferral
$F e5
$F mechanism
$F fig1 --split test --out results/figures/test
$F deferral --split test --out results/figures/test
$F fig2 --split test --compression prune_global+ft1 --level 0.9 --out results/figures/test/fig2_prune90ft1
$F fig2 --split test --compression ptq_w --level 4 --out results/figures/test
$F fig2 --split test --compression prune_global+ft1 --level 0.9 --relative --out results/figures/test/fig2_prune90ft1_rel
$T all
$T all --split test
$T e4 --model clip_vit_b32
$T e4 --model clip_vit_b32 --split test
$T e6 --model clip_vit_b32
uv run python scripts/report_numbers.py
uv run python scripts/go_no_go.py
