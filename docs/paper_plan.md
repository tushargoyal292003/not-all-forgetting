# Paper plan (drafted Nov 18, 2026)

Target: ICML 2027, full paper January 22, 2027 AoE (abstract about January 14; dates from an ICML policy
page and aggregators, official call not yet confirmed). Fallback: NeurIPS 2027 (May). arXiv after the course.
Course deliverables (final report, slides, Dec 2) come first.

## Thesis

Compression's forgetting splits into two populations: memorized wrong labels (good to lose) and rare correct
examples (bad to lose). Which one dominates depends on noise against rarity. *Which* wrong labels are fixed is
decided by label quality (blatant, cross-superclass, high-EL2N mislabels), and the uncompressed model cannot
tell which way a prediction will move. So dense-only damage predictors and deferral rules hit a ceiling.

## What the course results already give the paper

- Per-example decomposition against clean labels, 870 compressed models, 10 conditions, 3 seeds (E1, E2).
- Regime map: helps the tail only at balanced 40% noise; imbalance dominates (Fig. 2, relative view).
- Negative results: SRS adds nothing beyond margin at any τ, at layer2/layer3, or in CLIP. Tail-subspace
  ablations are causally inert (E3).
- Dense-only deferral is worse than random; the compressed model's own confidence is better (E6).
- Label quality predicts fixes (EL2N partial correlation 0.29 in the main setting; cross-superclass 20.5% vs 13.9%).
- Weight-SVD truncation un-memorizes selectively without fine-tuning (LASER-consistent).

## Gaps a reviewer will hit, and what closes them

| Pri | Gap | Experiment | Compute |
| --- | --- | --- | --- |
| P0 (done: CIFAR-100N Nov 18, CIFAR-10N worst Nov 19, 40% sym. noise Nov 20 on seeds 3–4; early-stopping comparison Nov 22, `results/tables/paper/early_stop.md`) | *Why* does pruning + a short fine-tune un-memorize? (the spectral mechanism failed) | **Mechanism controls** on the existing checkpoints: (a) dense model fine-tuned with the same 1-epoch schedule, no pruning; (b) random instead of magnitude pruning at matched sparsity; (c) Gaussian weight noise of matched norm + fine-tune; (d) fine-tune trajectory, un-memorization and clean damage at fractions of an epoch up to 10 epochs. Prediction from early learning (Arpit 2017; Liu 2020 ELR) and second-split forgetting (Maini 2022): any large enough disruption + short fine-tune un-memorizes, peaking early, then re-memorizes | laptop MPS, hours |
| P0 | "It's a CIFAR-100 artefact" | **CIFAR-10N** (aggregate / random1 / worst human labels): same pipeline, clean labels known | Kaggle, about 1 day |
| P0 | Spread and rigor | 5 seeds for the E1 conditions and the Fig. 2 corners | Kaggle, about 2 days |
| P0 (added Nov 19) | "One architecture" | Second architecture: small ViT from scratch (patch 4, depth 6, width 256), no BatchNorm, so it also tests H5 without the BatchNorm re-estimation. E1 regimes (CIFAR-100N, CIFAR-100-LT ρ=100) plus CIFAR-10N worst, 3 seeds, full compression sweep (structured pruning = MLP hidden units by L1 norm, in place of conv channels), E4/E6, and the H5 controls on its checkpoints. Fallback if it is too slow on a T4 or does not memorize the noisy labels by Dec 6: DeiT-Tiny fine-tuned (ImageNet-pretrained, so a different regime too) | Kaggle; paid GPU if needed |
| P1 (added Nov 19, from the H5 novelty check; Shrink & Perturb arm done Nov 23; step-0 measurement = the *Mem. kept* column of the mechanism tables) | "Forget-and-relearn already showed this" (Zhou 2022; Zaidi 2023, `docs/lit_review.md` (e)) | Frame H5 as the per-example, quantitative test of their account for compression. Add a Shrink & Perturb arm (Ash & Adams 2020) to the dose–response plot, and report step-0 un-memorization (Zhou et al.'s measurement) next to the post-fine-tune numbers | laptop MPS, hours |
| P1 | Practical regime | ImageNet-pretrained ResNet-50 fine-tuned on CIFAR-100N, then compressed: does it memorize, and does compression un-memorize? | Kaggle |
| P1 | Deferral result is only empirical | A short proposition: under calibration, low-confidence regions are enriched in beneficial flips, with a condition for "worse than random"; check it against E6 | writing |
| P2 | Rare correct examples as *groups* | Waterbirds worst-group accuracy (already `paper-only`) | Kaggle |
| P2 | Direction baseline | Second-split forgetting time (Maini 2022) as a predictor of which labels are fixed | Kaggle |
| P2 | Web-scale real noise | Clothing1M or CNWL (Red Mini-ImageNet) | heavy; paid GPU |

Writing: ICML template, 8 pages; re-run the novelty crawl (Hooker and Bouguerra citers, plus "pruning
noisy labels per-example" and early-learning + compression); related work grows by early learning,
second-split forgetting, forget-and-relearn and re-initialization under label noise (H5 novelty check done Nov 19,
`docs/lit_review.md` (e): no direct overlap; Zhou 2022 and Zaidi 2023 are the closest), and noisy-label detection.

## Timeline (9 weeks; revised Nov 19)

| Weeks | Work |
| --- | --- |
| Nov 18–19 | Done ahead of plan: H5 controls on CIFAR-100N; CIFAR-10N and 5-seed runs (Kaggle F, G), scored on test and merged; paper-scope outputs |
| Nov 19–Dec 2 | Course report and slides come first. In the background: H5 controls on CIFAR-10N; H5 novelty check; **small-ViT implementation** (model, compression support for a BatchNorm-free model, tests) and a laptop smoke run that checks it reaches near-100% train accuracy on the CIFAR-100N labels |
| Dec 3–9 (started Nov 22: Kaggle session I) | ViT timing on a Kaggle T4, then the ViT E1 runs (CIFAR-100N, CIFAR-100-LT ρ=100, CIFAR-10N worst; 3 seeds; full sweep). Decide the DeiT-Tiny fallback by Dec 6 |
| Dec 10–16 (ViT analyses done Nov 24; H5 controls on the ViT running on the laptop since Nov 25) | ViT analyses (E4, E6, final test scoring) and H5 controls on the ViT checkpoints; mechanism analysis across both architectures; deferral proposition write-up |
| Dec 17–Jan 6 | Remaining P1 runs; first full paper draft |
| Jan 7–14 | Novelty re-crawl; abstract submission |
| Jan 15–22 | Polish, appendix, code release prep; submit |

## Decisions (Tushar, Nov 18)

1. Venue: **ICML 2027, focused scope**; NeurIPS 2027 fallback.
2. **H5 added**: early-learning re-entry, with the mechanism controls (P0).
3. Added dataset: **CIFAR-10N** only. Pretrained fine-tune regime, Waterbirds and Clothing1M/CNWL stay out for now.
5. **Nov 19: second architecture added to the timeline** (Tushar): the brief's small ViT from scratch, DeiT-Tiny fine-tune as the fallback.
4. Compute: **paid GPU allowed** for paper runs; Tushar arranges access.

## Questions that were asked (the project brief rule 7)

1. Venue: ICML (Jan 22) with this scope, or NeurIPS (May) with a broader one.
2. Adding a mechanism hypothesis (early-learning re-entry) in place of the spectral one.
3. Which datasets/architectures to add (CIFAR-10N, second architecture, pretrained fine-tune, Waterbirds, Clothing1M/CNWL).
4. Compute: Kaggle only, or the paid Colab / 48 GB GPU allowed for `paper-only` runs.
