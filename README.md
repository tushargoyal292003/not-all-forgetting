# Not All Forgetting Is Harmful

*A spectral account of when compression helps and hurts the tail.* CS 6375 (UT Dallas, Fall 2026) final project by Tushar Goyal, to be extended into a paper.

Compression "forgets" two different populations:
- rare-but-correct examples, which are harmful to lose
- memorized wrong labels, which are beneficial to lose

This repo measures both. It also tests whether a per-example **Spectral Reliance Score (SRS)**, computed from the dense model alone, predicts which examples flip and in which direction.

## Install

The local setup uses [uv](https://docs.astral.sh/uv/) and Python 3.11 (arm64 on Apple Silicon):

```bash
uv sync
uv run pytest -q
```

pip users can install from `requirements.txt`, which is generated with `uv export` and pins exact versions:

```bash
pip install -r requirements.txt && pip install -e . --no-deps
```

On Kaggle and Colab, the notebook keeps the preinstalled torch and installs only the extras. Every run logs the torch and CUDA versions it actually used.

## Get the data

```bash
uv run python scripts/make_splits.py
```

This downloads two files and writes the committed split files under `splits/`:
- CIFAR-100, through torchvision, into `data/`
- the CIFAR-100N human labels (`CIFAR-100_human.pt` from [UCSC-REAL/cifar-10-100n](https://github.com/UCSC-REAL/cifar-10-100n)), checked against a pinned sha256

If the split files already exist, the script only checks them against `splits/manifest.json` and never overwrites them. Then run:

```bash
uv run python scripts/data_stats.py
```

This writes the dataset statistics to `results/data_stats/`.

E5 (CLIP) also needs ImageNetV2 matched-frequency (10k images, 1.26 GB) and the OpenAI CLIP ViT-B/32 weights (605 MB, fetched by open_clip from Hugging Face on first use):

```bash
mkdir -p data/imagenetv2
curl -L -o data/imagenetv2/imagenetv2-matched-frequency.tar.gz https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz
tar xzf data/imagenetv2/imagenetv2-matched-frequency.tar.gz -C data/imagenetv2
uv run python scripts/make_splits.py --imagenetv2
```

The last command checks the unpacked file list against `splits/manifest.json` (the archive's sha256 is recorded there too) and verifies the committed fit/val/test split.

For the paper, CIFAR-10 and the CIFAR-10N human labels (`CIFAR-10_human.pt`, from the same pinned CIFAR-N commit, sha256-checked):

```bash
uv run python scripts/make_splits.py --cifar10
```

Conditions: `data=cifar10n data.noise.label_set=aggre|random1|worst` (about 9 / 17 / 40% wrong on our split) and clean `data=cifar10`, with run ids `c10n_<label set>__…` and `c10_clean__…`.

## Splits and conditions

| Condition | Train | Val | Test |
| --- | --- | --- | --- |
| CIFAR-100 (clean) | 45k, 450/class | 5k, 50/class | official 10k |
| CIFAR-100-LT, imbalance ratio 10 / 100 | exponential subset of the 45k | same 5k (balanced) | official 10k |
| Symmetric noise 20% / 40% | 45k, noisy labels | 5k, noisy labels | official 10k (clean) |
| CIFAR-100N | 45k, human `noisy_fine` labels | 5k, human labels | official 10k (clean) |
| ImageNetV2 (E5, CLIP zero-shot) | no training; a 4k "fit" split (4/class) for the feature basis and calibration | 3k, 3/class | 3k, 3/class |

Validation labels inherit the training noise, so tuning never sees clean labels. The test set is read only at final evaluation, and the loaders enforce this.

## Train, compress, score

```bash
uv run python -m ctail.train data=cifar100n seed=0
```

That trains one dense model (ResNet-18 by default; all settings are Hydra overrides of `configs/`). It resumes from `results/checkpoints/<run_id>/last.pt` if a session dies, so rerunning the same command continues the run.

```bash
uv run python -m ctail.compress_run -m data=cifar100n seed=0 compress=ptq_w compress.level=8,6,4,3
```

This compresses the finished dense run (`ptq_w`, `ptq_w8a8`, `prune_global`, `prune_channel`, `svd`; see `configs/compress/`). It then dumps logits and appends the H1 and flip metrics to `results/metrics.csv`.

To queue several runs across all visible GPUs (one worker per GPU, e.g. Kaggle's T4 ×2), training each and then running every compression sweep:

```bash
uv run python scripts/run_queue.py --runs data=cifar100n,seed=0 data=cifar100n,seed=1
```

```bash
uv run python scripts/e4_flip_prediction.py
```

This scores every compressed model's flips with SRS and the baselines, reading only the saved dumps.

Logits, features and checkpoints are written under `results/logits/` and `results/checkpoints/`. They are gitignored and synced separately. On Kaggle or Colab, set `CTAIL_RESULTS_DIR` (and `CTAIL_DATA_DIR`) to persistent storage; `notebooks/kaggle_runner.ipynb` does this.

Run the tests before any experiment:

```bash
uv run pytest -q
```

For the fast subset only (a few seconds; skips the CPU training smoke tests):

```bash
uv run pytest -q -m "not slow"
```

## Reproduce

Every table and figure has one script that reads from `results/`.

`bash scripts/course_outputs.sh` regenerates every course figure, table and report number (training seeds 0–2 on the CIFAR-100 family plus CLIP; the default `--scope course`). `bash scripts/paper_outputs.sh` regenerates the paper versions from every run (seeds 0–4 where trained, CIFAR-10/CIFAR-10N) under `results/figures/paper/` and `results/tables/paper/`.

| Output | Script | Status |
| --- | --- | --- |
| Dataset statistics | `scripts/data_stats.py` | done (`results/data_stats/`) |
| Go/no-go check (val split, clean labels) | `scripts/go_no_go.py` | done (`results/go_no_go/`) |
| Task baselines (majority, pixel linear model, linear probe) | `scripts/task_baselines.py` | done (`results/baselines.csv`) |
| Fig. 1 (E1) | `scripts/make_figures.py fig1` | done |
| Fig. 2 (E2) | `scripts/make_figures.py fig2 --compression prune_global+ft1 --level 0.9 --out results/figures/fig2_prune90ft1`; `scripts/make_figures.py fig2 --compression ptq_w --level 4`; relative view: add `--relative --out results/figures/fig2_prune90ft1_rel` to the first | done (3×3 grid, 3 seeds) |
| Fig. 3 (E3) | `scripts/e3_subspace.py`, then `scripts/make_figures.py fig3` (the two E1 regimes); all ten conditions: add `--conditions all --out results/figures/appendix` | done |
| E4 flip-prediction table | `scripts/e4_flip_prediction.py`, then `scripts/make_tables.py e4` | done |
| E5 CLIP regime (Bouguerra protocol, flips, E4 scores) | `scripts/e5_clip.py`, then `scripts/e4_flip_prediction.py --run inv2_zeroshot__clip_vit_b32__s0`, `scripts/make_figures.py e5` and `scripts/make_tables.py e4 --model clip_vit_b32`; deferral: `scripts/e6_deferral.py --run inv2_zeroshot__clip_vit_b32__s0`, `scripts/make_tables.py e6 --model clip_vit_b32` | done (one run, example-bootstrap CIs) |
| Ablation: SRS at earlier layers (layer2/layer3 probes) | `scripts/ablation_srs_layer.py` (needs the dense checkpoints, see below), then `scripts/make_tables.py srs_layer` | done (CIFAR-100N, CIFAR-100-LT ρ=100; 3 seeds) |
| Ablations: first/last layer in float; W8A8 calibration-set size | `python -m ctail.compress_run -m data=cifar100n,cifar100_lt seed=0,1,2 compress=ptq_w compress.level=4,3 compress.skip_first_last=true` and `... compress=ptq_w8a8 compress.calib_size=32,256,2048 compress.calib_seed=0,1,2`, then `scripts/make_tables.py ptq_ablations` | done (same runs) |
| Final evaluation on test (run once, Nov 18) | `scripts/final_eval.py --final` (records the opening in `results/final_eval/opened.json`), then `scripts/e4_flip_prediction.py --split test`, `scripts/e6_deferral.py --split test`, `scripts/make_tables.py all --split test` (plus `e4 --model clip_vit_b32 --split test`), and `scripts/make_figures.py fig1 --split test --out results/figures/test` (same for `deferral` and the three `fig2` commands, with `--out results/figures/test/...`) | done |
| Which wrong labels get fixed: cross- vs. same-superclass | `scripts/unmem_superclass.py` (`results/unmem_superclass.csv`) | done |
| Ablation: SRS threshold τ = 0.90 / 0.99 | `scripts/e4_flip_prediction.py --run <E1 run> --tau 0.9 --out results/ablation_tau/e4_tau0.9.csv.gz` (same for 0.99, the six CIFAR-100N and CIFAR-100-LT ρ=100 runs) | done |
| Task baselines on test | `scripts/task_baselines.py --split test` (after the final evaluation) | done |
| Every number cited in the report | `scripts/report_numbers.py` writes `results/tables/report_numbers.tex` (LaTeX macros, each with its source) and `.md` | done |
| E6 deferral table and curves | `scripts/e6_deferral.py` (after E4, which caches the scores), then `scripts/make_tables.py e6` and `scripts/make_figures.py deferral` | done (val split, clean labels) |
| Paper runs: seeds 3–4, CIFAR-10N and CIFAR-10 (Kaggle sessions F and G) | `scripts/kaggle_push.sh F` / `G`, merged into `results/`; then `scripts/final_eval.py --final` (scores only runs not yet scored), `scripts/e4_flip_prediction.py --split test`, `scripts/e6_deferral.py` (and `--split test`), `scripts/deferral_bins.py`, `scripts/unmem_superclass.py`, and `bash scripts/paper_outputs.sh` | done |
| Error-analysis galleries | `scripts/error_gallery.py --run <run_id> --tag <compressed model> --kind unmem` | done for E1 examples |
| E6b: why dense-only deferral loses to random (per-confidence-bin p, φ, ρ, g; fitted dense-only rule) | `scripts/deferral_bins.py` (after the final evaluation; `results/deferral_bins.csv.gz`); derivation in `docs/deferral_theory.md` | done (paper) |
| H5 mechanism controls (dense fine-tune, magnitude vs. random pruning, matched-norm weight noise, BatchNorm re-estimation, fine-tune trajectory) | `scripts/mechanism_controls.py --run ir1_c100n__resnet18_cifar__s{0,1,2}` (needs the dense checkpoints; about an hour per seed on the M4 Pro), plus `--budgets 1 --arms magnitude --sparsities 0.8,0.85` and `--budgets 1 --arms noise2,noise4,noise8,noise16 --sparsities 0.9`; then `scripts/make_figures.py mechanism` and `scripts/make_tables.py mechanism` | done (paper; CIFAR-100N and CIFAR-10N worst on seeds 0–2, `ir1_sym40` on seeds 3–4; one figure and table per condition) |
| Early-stopping baseline for the H5 controls (paper): the dense runs retrained with val accuracy on the noisy labels checked every epoch, best epoch kept | Kaggle session H (`+train.eval_val_every=1`, `run_queue.py --results-dir`), then `scripts/early_stop.py <output>/results_early_stop` (`results/early_stop.csv.gz`) and `scripts/make_tables.py early_stop --scope paper` | done (Nov 22; `results/tables/paper/early_stop.md`) |
| H5 Shrink & Perturb arm (Ash & Adams 2020: every parameter becomes λθ + 0.01·θ_fresh, then the same fine-tune; paper) | `scripts/mechanism_controls.py --arms shrink --sparsities 0.2,0.4,0.6,0.8 --budgets 1,5 --run <run>` (`results/mechanism_sp.csv.gz`, kept out of the course figure); `make_figures.py mechanism --scope paper` and `make_tables.py mechanism --scope paper` add it | done (Nov 23; `results/tables/paper/mechanism*.md`, `results/figures/paper/mechanism*.png`) |
| Test check of the disrupt + fine-tune settings in the early-stopping table (paper; chosen on val, scored once on test) | `scripts/mechanism_controls.py --test` with `--arms dense,magnitude --sparsities 0.9 --budgets 1`, `--arms random --sparsities 0.5 --budgets 1` and `--arms random --sparsities 0.7 --budgets 5` (`results/mechanism_test.csv.gz`), then `scripts/make_tables.py mechanism_test --scope paper` | done (Nov 22; `results/tables/paper/mechanism_test.md`) |
| H5 Shrink & Perturb follow-ups (paper): the split arms `shrinkconv` (only the BatchNorm-scale-invariant conv weights: same function, effective learning rate ×1/λ²) and `shrinkaffine` (only BatchNorm affine and the head: flattened softmax), the test check of λ = 0.2 / 0.4, and `--step0` (loss, confidence and logit gradient on the memorized labels right after each perturbation, every arm); every scoring point now also logs val accuracy on the noisy labels | `scripts/mechanism_controls.py --arms shrinkconv,shrinkaffine --sparsities 0.2,0.4 --budgets 1,5` (`results/mechanism_sp_split.csv.gz`); `--test --arms shrink` (`results/mechanism_test.csv.gz`); `--step0 --arms <arms> --sparsities <levels>` (`results/mechanism_step0.csv.gz`); then `scripts/make_tables.py --scope paper` with `mechanism_split`, `mechanism_step0`, `mechanism_select` (noisy-val selection among the Shrink & Perturb settings) and `mechanism_test` | done (Nov 25; `results/tables/paper/mechanism_{split,step0,select,test}.md`) |
| Second architecture: small ViT (ViT-Lite-6/4 from scratch, AdamW; paper only) | `python -m ctail.train model=vit_small train=vit_adamw data=cifar100n seed=0`; compression sweeps as for the ResNet with `model=vit_small train=vit_adamw` added (structured pruning removes MLP hidden units); mechanism controls take `--run ir1_c100n__vit_small__s0`; outputs with `--scope paper --model vit_small` (figures go to `results/figures/paper/vit_small/`, tables get a `_vit_small` suffix). Course outputs exclude it. Kaggle session I trains CIFAR-100N, CIFAR-10N worst and CIFAR-100-LT ρ=100, seeds 0–2, with the full sweep; merged into `results/` and scored with `scripts/final_eval.py --final`, then `e3_subspace.py`, `e4_flip_prediction.py` (and `--split test`), `e6_deferral.py` (and `--split test`), `deferral_bins.py` and `unmem_superclass.py` with `--run <run>` for the nine runs, and `bash scripts/paper_outputs.sh` (its ViT block) | done (Nov 24; `results/figures/paper/vit_small/`, `results/tables/paper/*_vit_small*.md`); H5 controls on its checkpoints done (Nov 25; `results/tables/paper/mechanism*_vit_small.md`, `results/figures/paper/vit_small/mechanism*.png`) |

The ablations reload dense models from `results/checkpoints/<run_id>/last.pt` (gitignored, about 100 MB each), downloaded from the Kaggle outputs that trained them. They load with `weights_only=True` (`ctail.utils.checkpoint`). On the M4 Pro (MPS), the reloaded models reproduce the saved T4 predictions (0 of 45,000 train and 1 of 5,000 val predictions differ, a near-tie).

Kaggle runs: `scripts/kaggle_push.sh <session letter>` ships git HEAD as a private dataset and pushes `notebooks/kaggle_runner.ipynb` with that session's runs (sessions are listed in the notebook). Results are downloaded with the Kaggle CLI and merged into `results/`.

`make_figures.py` writes PDF, PNG and a `<fig>_data.csv` of the plotted values to `results/figures/`. `make_tables.py` writes Markdown and LaTeX to `results/tables/`. Both read only the results CSVs and print `TODO(result)` for anything missing.

## Seeds

Training seeds are 0, 1 and 2 (course scope) and 0–4 (paper). The split seed and the noise seed are both fixed at 0. Calibration seeds are 0–2.

## References

Every dataset, codebase and paper used is cited in `REFERENCES.bib`.
