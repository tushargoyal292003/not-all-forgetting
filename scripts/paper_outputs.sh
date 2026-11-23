#!/bin/bash
# Paper figures and tables (scope paper: every run, i.e. seeds 0-4 where trained, plus CIFAR-10/CIFAR-10N), written
# under results/figures/paper/ and results/tables/paper/. Course outputs are untouched (scripts/course_outputs.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
F="uv run python scripts/make_figures.py --scope paper"; T="uv run python scripts/make_tables.py --scope paper"
P=results/figures/paper
C10=c10_clean,c10n_aggre,c10n_random1,c10n_worst
for split in val test; do
  sub=$([ "$split" = test ] && echo /test || echo "")
  $F fig1 --split $split --out $P$sub
  $F fig1 --split $split --conditions $C10 --top top1 --out $P$sub/cifar10n
  $F fig2 --split $split --compression prune_global+ft1 --level 0.9 --out $P$sub/fig2_prune90ft1
  $F fig2 --split $split --compression ptq_w --level 4 --out $P$sub
  $F fig2 --split $split --compression prune_global+ft1 --level 0.9 --relative --out $P$sub/fig2_prune90ft1_rel
  $F deferral --split $split --out $P$sub
  $T all --split $split
done
$F fig3 --out $P
$F fig3 --conditions all --out $P/appendix
$F mechanism --out $P
$T mechanism
[ -f results/early_stop.csv.gz ] && $T early_stop || echo "TODO(result): early_stop (scripts/early_stop.py after Kaggle session H)"
[ -f results/mechanism_test.csv.gz ] && $T mechanism_test || echo "TODO(result): mechanism_test (scripts/mechanism_controls.py --test)"
