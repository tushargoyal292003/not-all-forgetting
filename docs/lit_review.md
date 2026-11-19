# Literature review: week-1 novelty check

Project: *Not All Forgetting Is Harmful: A Spectral Account of When Compression Helps and Hurts the Tail*
Compiled: 2026-10-20 to 2026-10-21.

**Method.**
- Crawled the Semantic Scholar Graph API (`/paper/arXiv:<id>/citations`) for both seed papers. Results on 2026-10-20: 240 citing records for Hooker et al. 2019 (237 by S2's own count) and 3 for Bouguerra et al. 2026.
- Triaged every record by title and abstract (26 records had no abstract, so title only). I did a first pass with keywords (compression × {noise, memorization, tail, per-example, spectral, flip, bias}), then read the abstracts of everything flagged.
- Ran about 20 targeted web searches (standard and extended modes) on the checklist topics.
- Checked metadata against arXiv, Semantic Scholar, OpenReview, the ACL Anthology and conference pages.

**Reading depth.** Most entries are judged from the abstract only. I read the full text, via the arXiv HTML, of Bouguerra et al. 2026 and Dam et al. 2023 only. "Abstract-level" in the table means the claim has not yet been checked against the full paper.

**Coverage gaps.**
- Google Scholar citations were not crawled, and Semantic Scholar's citation graph is incomplete for 2026 preprints.
- Venues that don't index on arXiv are under-represented.
- Re-run the Bouguerra crawl before submitting the paper: it had only 3 citers on 2026-10-20.

---

## (a) Checklist

- [x] **Crawl papers citing Hooker 2019 and Bouguerra 2026 (Semantic Scholar).** Done 2026-10-20. 240 + 3 records triaged. The relevant ones are rows A1–D3 of the table.
- [x] **Search for work showing pruning, sparsity or quantization reduces noisy-label memorization.** Done 2026-10-20. Found: yes, at the aggregate level (rows A1–A6). Nothing per example.
- [x] **Search for per-sample spectral or subspace sensitivity scores for compression.** Done 2026-10-20. I found no per-sample spectral score aimed at compression. The closest are per-sample margin predictors of flips (B5–B7) and per-sample spectral scores built for other tasks: OOD detection, noisy-label detection and backdoor detection (C6–C8).
- [x] **Record any overlap in `docs/lit_review.md`, with how our claim differs.** Done 2026-10-21 (this file).
- [x] *(Extra)* **Verify the the project brief related-work rows.** Done 2026-10-20. All 13 are verified; see section (c) for two corrections.

Follow-ups:
- [x] **Read the full text of A1, A2, B4 and B5.** Done 2026-10-21 (ar5iv/arXiv HTML). Findings:
  - **A1, Jin et al.** IMP with learning-rate rewinding (retraining). Label noise is 5–60% random labels on CIFAR-10/100, ImageNet and MNIST. Fig. 4 reports *average training loss on the noisy vs. original subsets*, and pruning widens the gap (VGG-16: dense 0.03–0.13 vs. pruned 1.38–2.97). There is no per-example count and no flip to the true class. Their benefit needs both weight removal and retraining (Sec. 5). That makes it the closest prior result to H1, but at subset level and only with retraining.
  - **A2, Tallec et al.** QAT with STE, W4A4 on CIFAR-10 (ResNet-20), first and last layer at W8A8. Test accuracy only, no memorization metric. Quantization wins below about 30–40% noise; dropout and pruning win above that.
  - **B4, Iofinova et al.** The dense-only criterion is output **uncertainty**: a sigmoid output in [0.1, 0.9] counts as uncertain, ranked by closeness to 0.5, on binary CelebA attributes (Sec. 2.3, 4.2, App. H). Overriding the 5% most uncertain examples cuts bias amplification by 23%. For our multiclass setting this reduces to MSP/margin, already H2 baselines, so it needs no separate implementation.
  - **B5, Wu et al.** Per-item flip probability P(flip | m) = Φ(−(c·m + b)·sign(m)/σ), with c, b, σ fitted per condition. Validated only on aggregate flip rates (median error 1.0 point over 1,082 conditions). No per-example AUROC and no harm/benefit split. Implemented as `ctail.scores.margin.shrinkage_flip_probability`, fitted on val.
- [x] **Resolve the UNVERIFIED items.** Done 2026-10-21:
  - Cui et al.: CVPR 2019, doi 10.1109/CVPR.2019.00949.
  - Tropeano et al.: Findings of NAACL 2025 (2025.findings-naacl.364).
  - Wu et al.'s third author is Adriano Koshiyama.
  - Metadata Archaeology: ICLR 2023 (oral).
  - A4 is **still unverified**: only the Papers with Code listing exists, so do not cite it.
- [ ] Re-run both citation crawls (and a Google Scholar pass) before the arXiv post.

**REFERENCES.bib keys.** Four entries already existed and kept their keys: `hooker2019forget`, `bouguerra2026lessprecise`, `wei2022cifarn` and `cao2019ldam` (the BibTeX block below calls them `hooker2019compressed`, `bouguerra2026less`, `wei2022learning` and `cao2019learning`). All other entries were added under the keys used below, along with `cui2019classbalanced`. `bouguerra2026lessprecise` was corrected from its UNVERIFIED stub.

---

## (b) Closest overlapping papers

Overlap levels:
- **none:** cite as background only.
- **partial:** shares an ingredient or claim, so we must cite it and differentiate.
- **direct:** already makes our claim.

Nothing reached **direct**. The rows are grouped by which hypothesis they threaten.

### A. Compression × label noise (threatens H1 and H3)

| # | Citation | Link | What they show | Overlap | How our claim differs |
|---|---|---|---|---|---|
| A1 | Jin, Carbin, Roy, Frankle, Dziugaite. *Pruning's Effect on Generalization Through the Lens of Training and Regularization.* NeurIPS 2022 | [arXiv 2210.13738](https://arxiv.org/abs/2210.13738) | Pruning with retraining acts partly as a regularizer: at some sparsities it shrinks the test-accuracy drop caused by random label noise. Ablations tie this to the weight-removal step (abstract and search summary). | **partial (high)** | They measure test accuracy averaged over the dataset, after retraining. We measure per-example un-memorization on the *training* set against clean labels, set it beside clean-damage in the same model, and also cover post-hoc PTQ/SVD with 0 retraining epochs. Their result is the prior evidence for H1's "beneficial" side, so we cannot claim that side as new. |
| A2 | Tallec, Yvinec, Dapogny, Bailly. *Fighting Over-Fitting with Quantization for Learning Deep Neural Networks on Noisy Labels.* ICIP 2023 | [arXiv 2303.11803](https://arxiv.org/abs/2303.11803) | Quantization-aware training regularizes against label noise (synthetic noise on CIFAR-10; real noise on BP4D facial action units) and beats other regularizers and compression methods. | **partial (high)** | Their compression happens during training (QAT) and they report aggregate test metrics. Ours is post-hoc PTQ on a model that has already memorized, with per-example flips and both directions at once. |
| A3 | He, Xie, Zhu, Qin. *Sparse Double Descent: Where Network Pruning Aggravates Overfitting.* ICML 2022 | [arXiv 2206.08684](https://arxiv.org/abs/2206.08684) | Under 20–80% symmetric label noise, test accuracy is non-monotonic in sparsity. It first gets worse (overfitting), then better (overfitting relieved), then worse again (useful information forgotten). | **partial** | This is aggregate prior evidence for a sign change along the *compression* axis. Our H3 is a sign change along the *noise × imbalance* axes, and we explain it per example. Cite it in E2. |
| A4 | *Can network pruning benefit deep learning under label noise?* Authors and venue **UNVERIFIED** | [Papers with Code](https://cs.paperswithcode.com/paper/can-network-pruning-benefit-deep-learning) | Under label noise, medium sparsity hurts and high sparsity helps (noisy MNIST/CIFAR-10/CIFAR-100). Attributes robustness to distance from initialization (search snippet only). | **partial** | Aggregate, as in A3. Find the authors and venue before citing. |
| A5 | Mohammadshahi, Nikoulina, Berard, Brun, Henderson, Besacier. *What Do Compressed Multilingual Machine Translation Models Forget?* Findings of EMNLP 2022 | [ACL 2022.findings-emnlp.317](https://aclanthology.org/2022.findings-emnlp.317/) | Compression hurts under-represented languages. It also states that "the removal of noisy memorization with compression leads to a significant improvement" for some medium-resource languages. | **partial (high)** | The closest prior statement that compression both hurts the tail and removes noisy memorization in one setup. It works at the language level in NMT, with no ground-truth label noise, no per-example accounting, no mechanism and no predictor. Cite it as the anecdote our work makes precise. |
| A6 | Chen, Hu, Shen, Ai, Suykens. *Compressing Features for Learning With Noisy Labels.* IEEE TNNLS 2022 | [arXiv 2206.13140](https://arxiv.org/abs/2206.13140) | Feature compression during training (Dropout, Nested Dropout) reduces overfitting to corrupted labels. | **partial** | Close in spirit to E3's feature-subspace truncation, but it is a training-time regularizer and not post-hoc or per-example. |
| A7 | Zhang, Qu, Li, Zhang, Pang, Mauw. *Bits for Privacy: Evaluating Post-Training Quantization via Membership Inference.* TrustCom 2025 | [arXiv 2512.15335](https://arxiv.org/abs/2512.15335) | Low-bit PTQ (4/2/1.58-bit) on CIFAR-10/100 cuts membership-inference vulnerability by up to 10×, at a utility cost. | **partial (low)** | Evidence that PTQ removes memorization, measured as privacy leakage rather than label noise. Useful for the discussion section. |
| A8 | Zhou, Vani, Larochelle, Courville. *Fortuitous Forgetting in Connectionist Networks.* ICLR 2022 | [arXiv 2202.00155](https://arxiv.org/abs/2202.00155) | Argues that forgetting (as in iterative pruning and reinitialization) can selectively remove undesirable information during training. | **partial (framing; high for H5)** | Overlaps with our "beneficial forgetting" wording, not H1's claim. Cite it so the title framing isn't read as unaware of this paper. *Nov 19:* its Sec. 3.1 shows weight perturbations forget mislabeled examples first, the step-0 half of H5; see section (e). |

### B. Compression × long tail, per-example flips and predictors (threatens H1's harmful side, H2 and H4)

| # | Citation | Link | What they show | Overlap | How our claim differs |
|---|---|---|---|---|---|
| B1 | Hooker, Courville, Clark, Dauphin, Frome. *What Do Compressed Deep Neural Networks Forget?* arXiv 2019 (v3 2021) | [arXiv 1911.05248](https://arxiv.org/abs/1911.05248) | Pruning-identified exemplars (PIEs) over-index on atypical or noisy images, including incorrectly labelled ones (seed paper). | **partial** | They notice that PIEs include mislabelled images but count every PIE as harm. We split PIEs by direction (harmful vs. beneficial) and use clean labels as ground truth. |
| B2 | Hooker, Moorosi, Clark, Bengio, Denton. *Characterising Bias in Compressed Models.* arXiv 2020 | [arXiv 2010.03058](https://arxiv.org/abs/2010.03058) | Compression-identified exemplars (CIEs) show that compression amplifies bias. Proposes CIEs as a human-in-the-loop auditing tool. | **partial** | Their CIEs are found by comparing the dense and compressed models after the fact. We predict flips from the dense model alone, before compressing. |
| B3 | Dam, Joseph, Bhaskara, Gopalakrishnan, Muralidharan, Garland. *Understanding the Effect of the Long Tail on Neural Network Compression.* arXiv 2023 | [arXiv 2306.06238](https://arxiv.org/abs/2306.06238) | CIEs on CIFAR-10/ResNet-56 have higher Feldman–Zhang memorization/influence (t-tests). They name both flip directions, CIE-U (dense right, compressed wrong) and CIE-C (dense wrong, compressed right), but do not report them separately (full text read). | **partial (high)** | The only paper that names both directions. It has no label noise, no per-direction results, no mechanism and no predictor. Cite it and state plainly that we *measure* CIE-C on noisy training data with ground truth. |
| B4 | Iofinova, Peste, Alistarh. *Bias in Pruned Vision Models: In-Depth Analysis and Countermeasures.* CVPR 2023 | [arXiv 2304.12622](https://arxiv.org/abs/2304.12622) | Proposes criteria "based only on the uncompressed model" that identify the samples most susceptible to biased predictions after pruning. Links the extra bias to higher output uncertainty. The full text gives the criterion: sigmoid output in [0.1, 0.9], ranked by closeness to 0.5. | **partial (high)** | The prior per-example predictor of compression damage that uses the dense model only. It is uncertainty-based and undirected, and it covers pruning only. Implement it as an H2 baseline. SRS must add direction (harm vs. benefit) and a spectral mechanism. |
| B5 | Wu, Dhiman, Koshiyama. *Which Decisions Low-Bit Quantization Breaks, and How to Predict Them.* arXiv 2026 (cites Bouguerra) | [arXiv 2608.06564](https://arxiv.org/abs/2608.06564) | In 16 LLMs at 4/3/2 bits, the post-quantization margin is roughly linear in the dense margin (m' ≈ c·m + b, with c < 1 shrinking as precision falls). The fit predicts per-decision flip rates. | **partial (high)** | Margin-based flip prediction for LLM decisions. It predicts *whether* a decision flips, not whether the flip helps or hurts, and has no spectral component. It confirms margin is the baseline to beat. The AUROC-within-margin-deciles analysis is essential. |
| B6 | Zhou, Zirilli, Solombrino, Dessì, Rodolà. *The Undetected Damage of Quantization on Retrieval and How to Fix It.* arXiv 2026 | [arXiv 2609.24322](https://arxiv.org/abs/2609.24322) | Top-1 provably survives quantization when the top-2 score gap exceeds twice the largest rounding error. The gap is a per-input, label-free trust signal and guides where to spend extra bits. | **partial (high, for H4)** | A margin-based, per-input deferral and precision-allocation rule, already published (focused on retrieval, with classification discussed). Our H4 must beat it and should include its certified margin threshold as a deferral baseline. |
| B7 | Xiao, Cao. *When Does Low-Bit Quantization Preserve the Decisions of Vector Search?* arXiv 2026 | [arXiv 2609.09854](https://arxiv.org/abs/2609.09854) | A standardized margin predicts quantization flips in vector search. | **partial (low)** | Retrieval only. More evidence that margin is the strong baseline. |
| B8 | Dutta, Krishnan, Kwatra, Ramjee. *Accuracy is Not All You Need.* NeurIPS 2024 | [arXiv 2407.09141](https://arxiv.org/abs/2407.09141) | Compressed LLMs flip many answers even at equal accuracy. | **partial** | Already in the project brief. They measure flips but don't split them by direction or use ground-truth noise. |
| B9 | Holste et al. *How Does Pruning Impact Long-Tailed Multi-label Medical Image Classifiers?* MICCAI 2023 | [arXiv 2308.09180](https://arxiv.org/abs/2308.09180) | In a reader study, radiologists judged chest X-ray PIEs to have more label noise, lower image quality and higher diagnostic difficulty. | **partial** | Qualitative evidence that PIEs mix noise with rarity, which motivates our split. It has no ground truth and no direction. |
| B10 | Good, Lin, Sieg, Ferguson, Yu, Zhe, Wieczorek, Serra. *Recall Distortion in Neural Network Pruning and the Undecayed Pruning Algorithm.* NeurIPS 2022 | [arXiv 2206.02976](https://arxiv.org/abs/2206.02976) | Pruning intensifies recall gaps between classes at high pruning ratios but *de-intensifies* them at low ratios (moderate pruning has a "corrective effect"). | **partial** | A class-level sign change with pruning ratio. Relevant to H3 framing. |
| B11 | Tropeano, Maistro, Ruotsalo, Lioma. *As easy as PIE: understanding when pruning causes language models to disagree.* NAACL 2025 | [arXiv 2503.21714](https://arxiv.org/abs/2503.21714) | In NLP, PIEs hurt regardless of class frequency and contain high-influence examples. | **none / low** | Background. |
| B12 | Tran, Fioretto, Kim, Naidu. *Pruning has a disparate impact on model accuracy.* NeurIPS 2022 | [arXiv 2205.13574](https://arxiv.org/abs/2205.13574) | Ties pruning's disparate impact to gradient norms and Hessian curvature at the group level. | **partial** | Already in the project brief (gradient-norm baseline). |

### C. Spectral or subspace mechanism and per-sample spectral scores (threatens H2 and E3)

| # | Citation | Link | What they show | Overlap | How our claim differs |
|---|---|---|---|---|---|
| C1 | Bouguerra, Montoya Vasquez, Gomez-Villa, Mraidha, Arnez. *Less Precise Can Be More Reliable.* ICML 2026 (main track) | [arXiv 2509.21173](https://arxiv.org/abs/2509.21173) · [OpenReview](https://openreview.net/forum?id=Wvd80GPJ9F) | Covers 10 CLIP-family VLMs at W8A8/W6A8/W4A8. The spectral analysis is an SVD of **penultimate visual features** (on the ImageNet val set). Components above rank about 64 count as "high-rank"; they measure signal-to-quantization-noise ratio (SQNR) per rank and accuracy reconstructed from rank bands. Their "noise robustness" means **image corruptions** (CIFAR-10-C), not label noise. **No per-example analysis**, and no long-tail or mislabeled-data analysis (full text read). | **partial (mechanism source)** | Their mechanism is aggregate. SRS turns their head/tail split of the penultimate features into a signed, per-example decomposition of the dense margin. E5 should reuse their rank-band protocol so the two are directly comparable. |
| C2 | Sharma, Ash, Misra. *The Truth is in There: Improving Reasoning in Language Models with Layer-Selective Rank Reduction (LASER).* ICLR 2024 | [arXiv 2312.13558](https://arxiv.org/abs/2312.13558) | Post-hoc SVD truncation of selected LLM weight matrices *improves* QA accuracy. The largest gains are on information that is *less common* in the training data. | **partial (high, and a tension)** | Here weight-SVD compression *helps* rare facts, which runs against Hooker. Our account should explain it: LASER's gains are plausibly removal of noisy higher-order components. Address this in E2/E3 and Related Work, and add SVD truncation to the H3 regime map. |
| C3 | Merullo, Vatsavaya, Bushnaq, Lewis. *From Memorization to Reasoning in the Spectrum of Loss Curvature.* arXiv 2025 | [arXiv 2510.24256](https://arxiv.org/abs/2510.24256) | Memorized points have sharper curvature individually. Editing out the **low-curvature** weight components (from a K-FAC decomposition) suppresses memorized recitation in LMs and ViTs while keeping perplexity low. | **partial (high, mechanism)** | The closest mechanistic precedent: memorization lives in weight directions that are low-curvature in aggregate. It works in weight space, uses an editing method rather than standard compression, studies verbatim text memorization rather than label noise, and predicts nothing per example. |
| C4 | Si, Cui, Yang, Yang, Shen. *Why Can Accurate Models Be Learned from Inaccurate Annotations?* arXiv 2025 | [arXiv 2505.16159](https://arxiv.org/abs/2505.16159) | On CIFAR-100 with rising label-flip rates, the smallest singular values of the final-layer weights collapse while the principal subspace stays stable (search summary). | **partial** | Supports "noise lives outside the principal subspace," in weight space and at the aggregate level. No compression and no per-example score. |
| C5 | Maini, Mozer, Sedghi, Lipton, Kolter, Zhang. *Can Neural Network Memorization Be Localized?* ICML 2023 | [arXiv 2307.09542](https://arxiv.org/abs/2307.09542) | Memorization of atypical or mislabeled examples sits in a few neurons spread across layers. Dropping the neurons tied to them (via example-tied dropout) cuts accuracy on memorized examples from 100% to 3%. | **partial** | A neuron-level intervention that un-memorizes. Our E3 intervention is subspace-level, uses standard compression, and predicts which examples flip. |
| C6 | Wang, Li, Feng, Zhang. *ViM: Out-Of-Distribution with Virtual-logit Matching.* CVPR 2022 | [arXiv 2203.10807](https://arxiv.org/abs/2203.10807) | An OOD score from the norm of a feature's residual against the principal subspace of training features. | **partial (high, score form)** | ViM's residual equals ‖P_T(h−μ)‖, the same tail subspace SRS uses. SRS differs by projecting onto the margin direction (w_ŷ−w_c), being signed and margin-normalized, and targeting compression flips. **Add the ViM residual as an H2 baseline**, because a reviewer will ask. |
| C7 | Kim, Ko, Cho, Choi, Yun. *FINE Samples for Learning with Noisy Labels.* NeurIPS 2021 | [arXiv 2102.11628](https://arxiv.org/abs/2102.11628) | A per-sample noisy-label detector: how well a feature aligns with the principal eigenvector of its class's feature Gram matrix (clean samples align, noisy ones don't). | **partial (high, score form)** | A per-sample spectral score that already flags mislabeled examples. **Add FINE alignment as a baseline for predicting beneficial flips.** SRS's claim is that one signed score predicts both directions *under compression*. |
| C8 | Tran, Li, Madry. *Spectral Signatures in Backdoor Attacks.* NeurIPS 2018 | [arXiv 1811.00636](https://arxiv.org/abs/1811.00636) | Poisoned examples stand out along the top singular direction of the class's feature covariance. | **none / low** | Background for "per-sample spectral scores". |
| C9 | Maini, Garg, Lipton, Kolter. *Characterizing Datapoints via Second-Split Forgetting.* NeurIPS 2022 | [arXiv 2210.15031](https://arxiv.org/abs/2210.15031) | Second-split forgetting time (SSFT) separates **mislabeled** examples (forgotten fast) from **rare** ones (forgotten slowly), a split that first-split metrics such as forgetting events and EL2N miss. | **partial (high, taxonomy)** | Prior work does separate mislabeled from rare examples, but by training dynamics, not compression. Cite it as related. SSFT is a natural (`paper-only`, since it needs extra fine-tuning) baseline for flip *direction*. |
| C10 | Li, Soltanolkotabi, Oymak. *Gradient Descent with Early Stopping is Provably Robust to Label Noise for Overparameterized Neural Networks.* AISTATS 2020 | [arXiv 1903.11680](https://arxiv.org/abs/1903.11680) | Gradient descent fits clean labels first; fitting noisy labels requires the weights to move far from initialization (abstract-level). | **none (theory)** | Background on why memorized noise sits in "late, far" directions. |
| C11 | Bartlett, Long, Lugosi, Tsigler. *Benign overfitting in linear regression.* PNAS 2020 | [arXiv 1906.11300](https://arxiv.org/abs/1906.11300) | Characterizes benign overfitting through two effective ranks of the data covariance. Requires that "the number of directions in parameter space that are unimportant for prediction must significantly exceed the sample size". | **none (theory)** | Theory behind "noise is absorbed by many low-variance directions," which is what SRS operationalizes. |
| C12 | Agarwal, D'Souza, Hooker. *Estimating Example Difficulty using Variance of Gradients.* CVPR 2022 | [arXiv 2008.11600](https://arxiv.org/abs/2008.11600) | Variance of gradients (VoG) is a per-example difficulty score. High-VoG examples over-index on corrupted or memorized examples. | **partial (baseline)** | A cheap per-example baseline from the same group as Hooker. Add it alongside EL2N and forgetting events. |

### D. Deferral and spectral-aware PTQ (threatens H4)

| # | Citation | Link | What they show | Overlap | How our claim differs |
|---|---|---|---|---|---|
| D1 | Kouris, Venieris, Bouganis. *CascadeCNN: Pushing the Performance Limits of Quantisation in Convolutional Neural Networks.* FPL 2018 | [arXiv 1807.05053](https://arxiv.org/abs/1807.05053) | A low-precision CNN plus a confidence estimator; low-confidence inputs are recomputed at high precision. | **partial** | Confidence-based deferral from a quantized model to a high-precision one is old. H4's novelty must be that the score is *computed once from the dense model, before compression*, and that it beats MSP, margin and B6's certified margin. |
| D2 | Li, Lin, Zhang, Cai, Li, Guo, Xie, Meng, Zhu, Han. *SVDQuant: Absorbing Outliers by Low-Rank Components for 4-Bit Diffusion Models.* ICLR 2025 | [arXiv 2411.05007](https://arxiv.org/abs/2411.05007) | Keeps a low-rank weight branch from the SVD in 16-bit and quantizes the residual to 4-bit. | **partial (stretch goal)** | Keeping principal components at high precision already exists, in weight space, to handle outliers. Our stretch goal would protect the *feature* directions that tail examples depend on. Cite it if the stretch goal is pursued. |
| D3 | Wu, Li, Semenova, Zhong. *The Asymmetric Harms of LLM Compression.* arXiv 2026 | [arXiv 2608.19670](https://arxiv.org/abs/2608.19670) | Across 11 compression methods, LLMs lose "tail" knowledge disproportionately and stay confidently wrong about it. | **none / low** | A Hooker-style result in LLMs. Background. |

**Other relevant hits (background, not threats):**
- Harutyunyan et al., ICML 2020, label-noise information stored in the weights ([2002.07933](https://arxiv.org/abs/2002.07933)).
- Nguyen et al., ICLR 2023, *Memorization-Dilation*: memorizing noisy labels widens within-class feature spread at the penultimate layer ([OpenReview listing via ICLR 2023 poster 11323](https://iclr.cc/virtual/2023/poster/11323)).
- Siddiqui et al., *Metadata Archaeology*, ICLR 2023 (oral), which separates mislabeled from atypical subsets by training dynamics ([2209.10015](https://arxiv.org/abs/2209.10015)).
- Jia et al., NeurIPS 2023, sparsity simplifies unlearning ([2304.04934](https://arxiv.org/abs/2304.04934)).
- Kolf et al. 2026, *PreFIQs*: embedding drift under pruning used as a per-image quality score ([2605.13396](https://arxiv.org/abs/2605.13396)).
- Diffenderfer et al., NeurIPS 2021, compression can improve OOD robustness ([2106.09129](https://arxiv.org/abs/2106.09129)).

---

## (c) Verified citations

### Status of the the project brief related-work rows (checked 2026-10-20)

| the project brief row | Status | Verified as |
|---|---|---|
| Hooker et al. 2019–2021 | ✅ | arXiv 1911.05248 (v1 Nov 2019, v3 Sep 2021). **No peer-reviewed venue found**; cite as arXiv. Secondary sources give an earlier title, *Selective Brain Damage: Measuring the Disparate Impact of Model Pruning* (UNVERIFIED). |
| Bouguerra et al. ICML 2026 | ✅ with corrections | ICML 2026 **main track** (OpenReview `Wvd80GPJ9F`, venue "ICML 2026 regular"). The the project brief link `icml.cc/virtual/2026/79866` points to the **LatinX in AI affinity-workshop poster**, so use the OpenReview link for the main-track paper. The second author is "Daniel Alfonso Montoya Vasquez" on OpenReview and "Daniel Montoya" on arXiv. |
| Bellam & Kim 2025 | ✅ | arXiv 2509.07222. No venue found; cite as arXiv. |
| Dutta et al. 2024 | ✅ | NeurIPS 2024 (arXiv 2407.09141). |
| Zandonati et al., FIT | ✅ | ICLR 2023 poster. Full author list: Zandonati, Pol, Pierini, Sirkin, Kopetz. |
| Tran et al. NeurIPS 2022 | ✅ | *Pruning has a disparate impact on model accuracy*, NeurIPS 2022 (arXiv 2205.13574). |
| Feldman 2020 | ✅ | STOC 2020, doi 10.1145/3357713.3384290 (arXiv 1906.05271, 2019). |
| Feldman & Zhang 2020 | ✅ | NeurIPS 2020 (vol. 33). |
| Paul et al. 2021 (EL2N) | ✅ | NeurIPS 2021 (vol. 34). |
| Toneva et al. 2019 | ✅ | ICLR 2019. |
| Wei et al. ICLR 2022 (CIFAR-N) | ✅ | ICLR 2022. *Note:* the CIFAR-N repo README does not state the CIFAR-100N noise rate. The repo's label file is `data/CIFAR-100_human.pt`; the realized rate on our splits is now measured by `scripts/data_stats.py` (`results/data_stats/conditions.csv`, row `ir1_c100n`), and the project brief points there. |
| Sagawa et al. 2020 | ✅ | ICLR 2020 (arXiv 1911.08731, Nov 2019). This paper also introduced Waterbirds. |
| Cao et al. 2019 | ✅ | NeurIPS 2019 (LDAM). *Suggestion:* the exponential long-tailed CIFAR protocol is also commonly credited to Cui et al., *Class-Balanced Loss Based on Effective Number of Samples* ([arXiv 1901.05555](https://arxiv.org/abs/1901.05555); CVPR 2019, doi 10.1109/CVPR.2019.00949, verified 2026-10-21). Cite both; added to REFERENCES.bib as `cui2019classbalanced`. |
| Gandikota & Bau, WACV 2026 | ✅ | WACV 2026 poster (arXiv 2503.10637). |

### BibTeX

Ready to paste into `REFERENCES.bib`. I have not edited that file. Keys are `firstauthorYEARkeyword`. Page numbers are left out on purpose, since none were verified; add them when the camera-ready versions are checked.

```bibtex
% ---------- Already in the project brief (verified 2026-10-20) ----------
@misc{hooker2019compressed,
  title         = {What Do Compressed Deep Neural Networks Forget?},
  author        = {Hooker, Sara and Courville, Aaron and Clark, Gregory and Dauphin, Yann and Frome, Andrea},
  year          = {2019},
  eprint        = {1911.05248},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  note          = {v3, September 2021},
  url           = {https://arxiv.org/abs/1911.05248}
}

@inproceedings{bouguerra2026less,
  title     = {Less Precise Can Be More Reliable: A Systematic Evaluation of Quantization's Impact on {VLMs} Beyond Accuracy},
  author    = {Bouguerra, Aymen and Montoya Vasquez, Daniel Alfonso and Gomez-Villa, Alexandra and Mraidha, Chokri and Arnez, Fabio},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2026},
  eprint    = {2509.21173},
  archivePrefix = {arXiv},
  url       = {https://openreview.net/forum?id=Wvd80GPJ9F}
}

@misc{bellam2025explaining,
  title         = {Explaining How Quantization Disparately Skews a Model},
  author        = {Bellam, Abhimanyu and Kim, Jung-Eun},
  year          = {2025},
  eprint        = {2509.07222},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2509.07222}
}

@inproceedings{dutta2024accuracy,
  title     = {Accuracy is Not All You Need},
  author    = {Dutta, Abhinav and Krishnan, Sanjeev and Kwatra, Nipun and Ramjee, Ramachandran},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {37},
  year      = {2024},
  url       = {https://arxiv.org/abs/2407.09141}
}

@inproceedings{zandonati2023fit,
  title     = {{FIT}: A Metric for Model Sensitivity},
  author    = {Zandonati, Ben and Pol, Adrian Alan and Pierini, Maurizio and Sirkin, Olya and Kopetz, Tal},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023},
  url       = {https://arxiv.org/abs/2210.08502}
}

@inproceedings{tran2022pruning,
  title     = {Pruning has a Disparate Impact on Model Accuracy},
  author    = {Tran, Cuong and Fioretto, Ferdinando and Kim, Jung-Eun and Naidu, Rakshit},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {35},
  year      = {2022},
  url       = {https://arxiv.org/abs/2205.13574}
}

@inproceedings{feldman2020does,
  title     = {Does Learning Require Memorization? A Short Tale about a Long Tail},
  author    = {Feldman, Vitaly},
  booktitle = {Proceedings of the 52nd Annual ACM SIGACT Symposium on Theory of Computing (STOC)},
  year      = {2020},
  doi       = {10.1145/3357713.3384290},
  url       = {https://arxiv.org/abs/1906.05271}
}

@inproceedings{feldman2020neural,
  title     = {What Neural Networks Memorize and Why: Discovering the Long Tail via Influence Estimation},
  author    = {Feldman, Vitaly and Zhang, Chiyuan},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {33},
  year      = {2020},
  url       = {https://arxiv.org/abs/2008.03703}
}

@inproceedings{paul2021deep,
  title     = {Deep Learning on a Data Diet: Finding Important Examples Early in Training},
  author    = {Paul, Mansheej and Ganguli, Surya and Dziugaite, Gintare Karolina},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {34},
  year      = {2021},
  url       = {https://arxiv.org/abs/2107.07075}
}

@inproceedings{toneva2019empirical,
  title     = {An Empirical Study of Example Forgetting during Deep Neural Network Learning},
  author    = {Toneva, Mariya and Sordoni, Alessandro and Tachet des Combes, Remi and Trischler, Adam and Bengio, Yoshua and Gordon, Geoffrey J.},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2019},
  url       = {https://arxiv.org/abs/1812.05159}
}

@inproceedings{wei2022learning,
  title     = {Learning with Noisy Labels Revisited: A Study Using Real-World Human Annotations},
  author    = {Wei, Jiaheng and Zhu, Zhaowei and Cheng, Hao and Liu, Tongliang and Niu, Gang and Liu, Yang},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2022},
  url       = {https://arxiv.org/abs/2110.12088}
}

@inproceedings{sagawa2020distributionally,
  title     = {Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization},
  author    = {Sagawa, Shiori and Koh, Pang Wei and Hashimoto, Tatsunori B. and Liang, Percy},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2020},
  url       = {https://arxiv.org/abs/1911.08731}
}

@inproceedings{cao2019learning,
  title     = {Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss},
  author    = {Cao, Kaidi and Wei, Colin and Gaidon, Adrien and Arechiga, Nikos and Ma, Tengyu},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {32},
  year      = {2019},
  url       = {https://arxiv.org/abs/1906.07413}
}

@inproceedings{gandikota2026distilling,
  title     = {Distilling Diversity and Control in Diffusion Models},
  author    = {Gandikota, Rohit and Bau, David},
  booktitle = {IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2503.10637}
}

% ---------- New: closest overlaps found in the novelty check ----------
@inproceedings{jin2022pruning,
  title     = {Pruning's Effect on Generalization Through the Lens of Training and Regularization},
  author    = {Jin, Tian and Carbin, Michael and Roy, Daniel M. and Frankle, Jonathan and Dziugaite, Gintare Karolina},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {35},
  year      = {2022},
  url       = {https://arxiv.org/abs/2210.13738}
}

@inproceedings{tallec2023fighting,
  title     = {Fighting Over-Fitting with Quantization for Learning Deep Neural Networks on Noisy Labels},
  author    = {Tallec, Gauthier and Yvinec, Edouard and Dapogny, Arnaud and Bailly, K{\'e}vin},
  booktitle = {IEEE International Conference on Image Processing (ICIP)},
  year      = {2023},
  doi       = {10.1109/ICIP49359.2023.10222687},
  url       = {https://arxiv.org/abs/2303.11803}
}

@inproceedings{he2022sparse,
  title     = {Sparse Double Descent: Where Network Pruning Aggravates Overfitting},
  author    = {He, Zhengqi and Xie, Zeke and Zhu, Quanzhi and Qin, Zengchang},
  booktitle = {International Conference on Machine Learning (ICML)},
  series    = {PMLR},
  volume    = {162},
  year      = {2022},
  url       = {https://arxiv.org/abs/2206.08684}
}

@inproceedings{mohammadshahi2022compressed,
  title     = {What Do Compressed Multilingual Machine Translation Models Forget?},
  author    = {Mohammadshahi, Alireza and Nikoulina, Vassilina and Berard, Alexandre and Brun, Caroline and Henderson, James and Besacier, Laurent},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2022},
  year      = {2022},
  doi       = {10.18653/v1/2022.findings-emnlp.317},
  url       = {https://aclanthology.org/2022.findings-emnlp.317/}
}

@article{chen2022compressing,
  title   = {Compressing Features for Learning With Noisy Labels},
  author  = {Chen, Yingyi and Hu, Shell Xu and Shen, Xi and Ai, Chunrong and Suykens, Johan A. K.},
  journal = {IEEE Transactions on Neural Networks and Learning Systems},
  year    = {2022},
  doi     = {10.1109/TNNLS.2022.3186930},
  url     = {https://arxiv.org/abs/2206.13140}
}

@inproceedings{zhang2025bits,
  title     = {Bits for Privacy: Evaluating Post-Training Quantization via Membership Inference},
  author    = {Zhang, Chenxiang and Qu, Tongxi and Li, Zhong and Zhang, Tian and Pang, Jun and Mauw, Sjouke},
  booktitle = {IEEE International Conference on Trust, Security and Privacy in Computing and Communications (TrustCom)},
  year      = {2025},
  doi       = {10.1109/Trustcom66490.2025.00099},
  url       = {https://arxiv.org/abs/2512.15335}
}

@inproceedings{zhou2022fortuitous,
  title     = {Fortuitous Forgetting in Connectionist Networks},
  author    = {Zhou, Hattie and Vani, Ankit and Larochelle, Hugo and Courville, Aaron},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2022},
  url       = {https://arxiv.org/abs/2202.00155}
}

@misc{hooker2020characterising,
  title         = {Characterising Bias in Compressed Models},
  author        = {Hooker, Sara and Moorosi, Nyalleng and Clark, Gregory and Bengio, Samy and Denton, Emily},
  year          = {2020},
  eprint        = {2010.03058},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2010.03058}
}

@misc{dam2023understanding,
  title         = {Understanding the Effect of the Long Tail on Neural Network Compression},
  author        = {Dam, Harvey and Joseph, Vinu and Bhaskara, Aditya and Gopalakrishnan, Ganesh and Muralidharan, Saurav and Garland, Michael},
  year          = {2023},
  eprint        = {2306.06238},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2306.06238}
}

@inproceedings{iofinova2023bias,
  title     = {Bias in Pruned Vision Models: In-Depth Analysis and Countermeasures},
  author    = {Iofinova, Eugenia and Peste, Alexandra and Alistarh, Dan},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2023},
  doi       = {10.1109/CVPR52729.2023.02334},
  url       = {https://arxiv.org/abs/2304.12622}
}

@misc{wu2026which,
  title         = {Which Decisions Low-Bit Quantization Breaks, and How to Predict Them},
  author        = {Wu, Zekun and Dhiman, Swati and Koshiyama, Adriano},
  year          = {2026},
  eprint        = {2608.06564},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2608.06564}
}

@misc{zhou2026undetected,
  title         = {The Undetected Damage of Quantization on Retrieval and How to Fix It},
  author        = {Zhou, Luca and Zirilli, Alessandro and Solombrino, Daniele and Dess{\`i}, Roberto and Rodol{\`a}, Emanuele},
  year          = {2026},
  eprint        = {2609.24322},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2609.24322}
}

@misc{xiao2026when,
  title         = {When Does Low-Bit Quantization Preserve the Decisions of Vector Search?},
  author        = {Xiao, Wen-Xuan and Cao, Xu},
  year          = {2026},
  eprint        = {2609.09854},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2609.09854}
}

@inproceedings{holste2023pruning,
  title     = {How Does Pruning Impact Long-Tailed Multi-label Medical Image Classifiers?},
  author    = {Holste, Gregory and Jiang, Ziyu and Jaiswal, Ajay and Hanna, Maria and Minkowitz, Shlomo and Legasto, Alan C. and Escalon, Joanna G. and Steinberger, Sharon and Bittman, Mark and Shen, Thomas C. and Ding, Ying and Summers, Ronald M. and Shih, George and Peng, Yifan and Wang, Zhangyang},
  booktitle = {Medical Image Computing and Computer Assisted Intervention (MICCAI)},
  year      = {2023},
  doi       = {10.1007/978-3-031-43904-9_64},
  url       = {https://arxiv.org/abs/2308.09180}
}

@inproceedings{good2022recall,
  title     = {Recall Distortion in Neural Network Pruning and the Undecayed Pruning Algorithm},
  author    = {Good, Aidan and Lin, Jiaqi and Sieg, Hannah and Ferguson, Mikey and Yu, Xin and Zhe, Shandian and Wieczorek, Jerzy and Serra, Thiago},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {35},
  year      = {2022},
  url       = {https://arxiv.org/abs/2206.02976}
}

@inproceedings{tropeano2025pie,
  title     = {As easy as {PIE}: understanding when pruning causes language models to disagree},
  author    = {Tropeano, Pietro and Maistro, Maria and Ruotsalo, Tuukka and Lioma, Christina},
  booktitle = {Findings of the Association for Computational Linguistics: NAACL 2025},
  year      = {2025},
  url       = {https://arxiv.org/abs/2503.21714}
}

@inproceedings{sharma2024truth,
  title     = {The Truth is in There: Improving Reasoning in Language Models with Layer-Selective Rank Reduction},
  author    = {Sharma, Pratyusha and Ash, Jordan T. and Misra, Dipendra},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024},
  url       = {https://arxiv.org/abs/2312.13558}
}

@misc{merullo2025memorization,
  title         = {From Memorization to Reasoning in the Spectrum of Loss Curvature},
  author        = {Merullo, Jack and Vatsavaya, Srihita and Bushnaq, Lucius and Lewis, Owen},
  year          = {2025},
  eprint        = {2510.24256},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2510.24256}
}

@misc{si2025accurate,
  title         = {Why Can Accurate Models Be Learned from Inaccurate Annotations?},
  author        = {Si, Chong-Jie and Cui, Yidan and Yang, Fuchao and Yang, Xiao-Kang and Shen, Wei},
  year          = {2025},
  eprint        = {2505.16159},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2505.16159}
}

@inproceedings{maini2023localized,
  title     = {Can Neural Network Memorization Be Localized?},
  author    = {Maini, Pratyush and Mozer, Michael C. and Sedghi, Hanie and Lipton, Zachary C. and Kolter, J. Zico and Zhang, Chiyuan},
  booktitle = {International Conference on Machine Learning (ICML)},
  series    = {PMLR},
  volume    = {202},
  year      = {2023},
  url       = {https://arxiv.org/abs/2307.09542}
}

@inproceedings{maini2022characterizing,
  title     = {Characterizing Datapoints via Second-Split Forgetting},
  author    = {Maini, Pratyush and Garg, Saurabh and Lipton, Zachary C. and Kolter, J. Zico},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {35},
  year      = {2022},
  url       = {https://arxiv.org/abs/2210.15031}
}

@inproceedings{wang2022vim,
  title     = {{ViM}: Out-Of-Distribution with Virtual-logit Matching},
  author    = {Wang, Haoqi and Li, Zhizhong and Feng, Litong and Zhang, Wayne},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2022},
  doi       = {10.1109/CVPR52688.2022.00487},
  url       = {https://arxiv.org/abs/2203.10807}
}

@inproceedings{kim2021fine,
  title     = {{FINE} Samples for Learning with Noisy Labels},
  author    = {Kim, Taehyeon and Ko, Jongwoo and Cho, Sangwook and Choi, Jinhwan and Yun, Se-Young},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {34},
  year      = {2021},
  url       = {https://arxiv.org/abs/2102.11628}
}

@inproceedings{tran2018spectral,
  title     = {Spectral Signatures in Backdoor Attacks},
  author    = {Tran, Brandon and Li, Jerry and Madry, Aleksander},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {31},
  year      = {2018},
  url       = {https://arxiv.org/abs/1811.00636}
}

@inproceedings{li2020gradient,
  title     = {Gradient Descent with Early Stopping is Provably Robust to Label Noise for Overparameterized Neural Networks},
  author    = {Li, Mingchen and Soltanolkotabi, Mahdi and Oymak, Samet},
  booktitle = {International Conference on Artificial Intelligence and Statistics (AISTATS)},
  series    = {PMLR},
  volume    = {108},
  year      = {2020},
  url       = {https://arxiv.org/abs/1903.11680}
}

@article{bartlett2020benign,
  title   = {Benign Overfitting in Linear Regression},
  author  = {Bartlett, Peter L. and Long, Philip M. and Lugosi, G{\'a}bor and Tsigler, Alexander},
  journal = {Proceedings of the National Academy of Sciences},
  year    = {2020},
  doi     = {10.1073/pnas.1907378117},
  url     = {https://arxiv.org/abs/1906.11300}
}

@inproceedings{agarwal2022estimating,
  title     = {Estimating Example Difficulty using Variance of Gradients},
  author    = {Agarwal, Chirag and D'souza, Daniel and Hooker, Sara},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2022},
  doi       = {10.1109/CVPR52688.2022.01012},
  url       = {https://arxiv.org/abs/2008.11600}
}

@inproceedings{kouris2018cascadecnn,
  title     = {{CascadeCNN}: Pushing the Performance Limits of Quantisation in Convolutional Neural Networks},
  author    = {Kouris, Alexandros and Venieris, Stylianos I. and Bouganis, Christos-Savvas},
  booktitle = {International Conference on Field Programmable Logic and Applications (FPL)},
  year      = {2018},
  doi       = {10.1109/FPL.2018.00034},
  url       = {https://arxiv.org/abs/1807.05053}
}

@inproceedings{li2025svdquant,
  title     = {{SVDQuant}: Absorbing Outliers by Low-Rank Components for 4-Bit Diffusion Models},
  author    = {Li, Muyang and Lin, Yujun and Zhang, Zhekai and Cai, Tianle and Li, Xiuyu and Guo, Junxian and Xie, Enze and Meng, Chenlin and Zhu, Jun-Yan and Han, Song},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025},
  url       = {https://arxiv.org/abs/2411.05007}
}

@misc{wu2026asymmetric,
  title         = {The Asymmetric Harms of {LLM} Compression},
  author        = {Wu, Yuan and Li, Mairui and Semenova, Lesia and Zhong, Chudi},
  year          = {2026},
  eprint        = {2608.19670},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2608.19670}
}
```

Notes on the BibTeX:
- `wu2026which` and `tropeano2025pie` were confirmed on 2026-10-21 (full author names from arXiv; Findings track from the ACL Anthology, 2025.findings-naacl.364).
- Paper A4 (*Can network pruning benefit…*) has no entry because its metadata is unverified.

---

## (d) Verdict and recommendation

**Does prior work already split compression effects into harmful (rare/correct) and beneficial (mislabeled) forgetting?**
No, not as we define it. Every ingredient exists separately:

- **Compression can help under label noise, on average.** Shown for pruning with retraining (A1, A3, A4), quantization-aware training (A2) and feature compression (A6). One NMT paper says in a single sentence that compression removes "noisy memorization" while hurting under-represented languages (A5).
- **Compression hurts the long tail and memorized examples.** Shown in B1–B3, B9 and D3, and B1 and B9 notice that PIEs *contain* mislabeled images.
- **Both flip directions have been named.** Dam et al. (B3) name both but report no separate results and use no label noise.
- **Mislabeled vs. rare is separable by training dynamics.** Shown by SSFT (C9), with no compression involved.

No paper we found measures, in the same compressed model and against ground-truth clean labels, both:
- the per-example un-memorization rate (memorized wrong label → true class), and
- the clean-damage rate (rare-but-correct → wrong),

or traces both to one mechanism.

**Does prior work predict compression flips per example from a spectral score?**
No. The closest work falls into three groups:
- **Margin and uncertainty predictors from the dense model:** B4 (Iofinova, uncompressed-model criteria), B5 (margin shrinkage, LLMs), B6 (certified margin gap, with per-input trust and bit allocation). These predict *whether* an example flips, not in which direction.
- **Aggregate spectral accounts:** C1 (Bouguerra, penultimate-feature SVD), C2 (LASER), C3 (low-curvature weight components carry memorization).
- **Per-sample spectral scores built for other tasks:** C6 (ViM residual, which is essentially ‖P_T(h−μ)‖), C7 (FINE eigenvector alignment for noisy labels).

SRS, a signed decomposition of the dense margin into head and tail parts that predicts flip direction, does not appear in any of them.

**Verdict: the core claim is novel, but the wording must change before Nov 5.** The novelty is the **per-example decomposition plus a single spectral predictor of flip direction**, not the existence of beneficial forgetting.

### Top 3 overlap risks

1. **Compression is already known to regularize against label noise.** See Jin et al. 2022, Tallec et al. 2023, He et al. 2022 and Mohammadshahi et al. 2022. If H1 is pitched as "compression can help noisy data," a reviewer will say it's known.
2. **Dense-model flip predictors already exist and are recent.** Iofinova et al. 2023 identify susceptible samples from the uncompressed model. Wu et al. (Aug 2026) and Zhou et al. (Sep 2026) show the margin predicts quantization flips, and Zhou et al. use it for per-input trust and deferral. That makes "SRS beats margin" (H2) and the deferral curve (H4) *the* load-bearing results. It also means SRS must be compared with the ViM residual (C6) and FINE (C7), since SRS reuses ViM's tail-subspace quantity.
3. **The spectral mechanism is already stated at the aggregate level, and LASER points the other way.** Bouguerra et al. 2026 (penultimate high-rank damping) and Merullo et al. 2025 (memorization in low-curvature components) make the mechanism look like a refinement unless E3's causal interventions are clean. LASER (Sharma et al. 2024) shows SVD truncation *improving* accuracy on rare facts, which contradicts the Hooker side. Reconciling it is an opportunity (it fits "beneficial forgetting"), but ignoring it would be an obvious gap.

### Recommended adjustments for the Nov 5 initial report

These change claim wording, baselines and citations only. Per the project brief rule 7, **Tushar decides** whether any of them touch the research question or hypotheses.

1. **Reword H1's contribution.** Not "compression can be beneficial under label noise." Instead: "Prior work shows compression regularizes against label noise in aggregate [Jin 2022; Tallec 2023] and hurts the long tail [Hooker 2019]. We give the first per-example accounting that decomposes compression-induced flips on the same model into un-memorization of wrong labels vs. damage to rare-but-correct examples, measured against clean labels." Keep "to our knowledge."
2. **Narrow contribution 1 ("one mechanism that reconciles two conflicting results").** Say we reconcile Hooker vs. Bouguerra **and LASER**, and cite Mohammadshahi et al. as the anecdotal precedent. Framing E2/H3 as a regime map remains novel.
3. **Add baselines to E4 (H2) and E6 (H4).** All are cheap and computed from saved logits and features, so they fit the course tier:
   - ViM residual norm (C6)
   - FINE principal-eigenvector alignment (C7)
   - VoG (C12, needs checkpoints)
   - Iofinova et al.'s dense-model criterion (B4, after reading the full text)
   - for deferral, Zhou et al.'s certified-margin threshold (B6)

   Make SSFT (C9) a `paper-only` direction baseline. Report AUROC *separately* for harmful and beneficial flips: direction is the axis none of the prior predictors cover.
4. **Make E1/E3 directly comparable to the closest prior results.** Include a "prune + fine-tune" arm (already planned: 0/1/5 epochs) so the result can be stated against Jin et al. Reuse Bouguerra's rank-band protocol (penultimate SVD, accuracy reconstructed from head vs. tail bands) in E5. Add a LASER-style SVD-truncation arm to the E2 regime map.
5. **Fix citations in the project brief and REFERENCES.bib.** Use the OpenReview main-track link for Bouguerra. Cite Hooker 2019 as arXiv (no peer-reviewed venue found). Measure the CIFAR-100N noise rate from the label file instead of quoting "about 40%." *(Done 2026-10-21: the project brief, REFERENCES.bib and the related-work table are updated.)*
6. **Avoid two phrases.** Don't say "first to show compression removes memorized noise," or "first per-example predictor of compression damage" (Iofinova 2023 and Wu 2026 predate us). Say instead: "first *direction-aware*, spectral per-example predictor."

### Implementation status (2026-10-21)

Tushar approved all six recommendations on 2026-10-21.

| # | Recommendation | Status |
|---|---|---|
| 1 | Reword H1 | Done. the project brief H1 now carries the framing paragraph. |
| 2 | Narrow contribution 1 | Done. the project brief contributions now cite Hooker, Bouguerra, LASER and Mohammadshahi. |
| 3 | Add baselines | Implemented and unit-tested: `scores/vim.py` (ViM plus same-subspace tail residual), `scores/fine.py`, `scores/vog.py`, `scores/margin.py` (margin shrinkage), `eval/deferral.py` (certified-margin threshold, oracle). Iofinova's criterion reduces to MSP/margin for multiclass. SSFT stays `paper-only`. |
| 4 | Comparable protocols | E1 notes the Jin-comparable fine-tune arms. The E2 SVD arm (LASER test) and the E5 rank-band protocol (`eval/spectral.py`) are in the project brief. |
| 5 | Citation fixes | Done: the project brief links, REFERENCES.bib, CIFAR-100N rate pointer. |
| 6 | Claims to avoid | Done. New "Claims to avoid" paragraph in the project brief. |

New open problems surfaced while implementing are now in the project brief's open questions:
- what H2's "direction" means without labels
- LASER vs. Hooker
- CIFAR-100N as a natural noise × imbalance point
- quantified tail contamination under symmetric noise on CIFAR-100-LT

## (e) H5 novelty check (2026-11-19)

**Claim under test (H5).** Pruning followed by a short fine-tune on the noisy labels un-memorizes because it
re-enters the early-learning phase. Un-memorization after one epoch rises with the share of train predictions
the perturbation changes, at about the same rate for magnitude pruning, random pruning and Gaussian weight
noise; equal weight norm is not equal disruption; un-memorization peaks within the first fraction of an
epoch and fades as fine-tuning continues (the project brief, H5).

Searched (Nov 19): forget-and-relearn, re-initialization and Shrink & Perturb under label noise, perturbation
followed by retraining on noisy labels, random vs. magnitude perturbation of memorized examples, noisy-label
unlearning, early stopping by layer. Full text read through ar5iv for E1 and E2; the others from abstracts and
venue pages.

| # | Citation | Link | What they show | Overlap | How H5 differs |
|---|---|---|---|---|---|
| E1 | Zhou, Vani, Larochelle, Courville. *Fortuitous Forgetting in Connectionist Networks.* ICLR 2022 (row A8) | [arXiv 2202.00155](https://arxiv.org/abs/2202.00155) | Forget-and-relearn unifies iterative training methods (Knowledge Evolution, IMP, iterated learning). Sec. 3.1 and App. A1.2: on small subsets of MNIST (MLP) and CIFAR-10 (Conv4, ResNet-18) with 10% random labels, a random reset (KE-style, 50%) and a magnitude mask with rewinding (IMP-style) both lower train accuracy on the mislabeled group far more than on the true-labeled group, measured right after the perturbation, even though both groups were at 100%. | **partial (high)**, the closest | Their result is the step-0 half of H5 (our "memorized labels kept" column). They do not fine-tune on the noisy labels after the perturbation or follow un-memorization and clean damage through relearning (no peak, no re-memorization); do not compare perturbations at matched disruption or matched weight norm; use synthetic noise on 10% subsets; and do not connect it to compression. A8's "framing only" undersold this. |
| E2 | Zaidi, Berariu, Kim, Bornschein, Clopath, Teh, Pascanu. *When Does Re-initialization Work?* PMLR 187 (ICBINB workshop at NeurIPS 2022), 2023 | [PMLR](https://proceedings.mlr.press/v187/zaidi23a.html), [arXiv 2206.10011](https://arxiv.org/abs/2206.10011) | Over 15,000 models: Shrink & Perturb, layer-wise re-initialization and fixed-budget BAN. Little gain on clean data once regularization is tuned, but under 20/40% symmetric noise (CIFAR-10/100, Tiny ImageNet) re-initialization clearly beats tuned standard training (over 15 points on Tiny ImageNet at 40% with distillation). They *conjecture* that resets keep the network from confidently memorizing mislabeled examples. | **partial (high)**, aggregate | They state H5's mechanism as an untested hypothesis: no clean/mislabeled split, no per-example metric. H5 tests it per example, for compression, on a model that has already memorized. |
| E3 | Ash, Adams. *On Warm-Starting Neural Network Training.* NeurIPS 2020 | [arXiv 1910.08475](https://arxiv.org/abs/1910.08475) | Introduces Shrink & Perturb to fix the generalization gap of warm-started training. No label noise. | **none** | Source of the Shrink & Perturb operation, a natural extra perturbation arm. |
| E4 | Maini et al. *Can Neural Network Memorization Be Localized?* ICML 2023 (row C5) | [arXiv 2307.09542](https://arxiv.org/abs/2307.09542) | Memorization of mislabeled examples sits in a few neurons; dropping the ones tied to them un-memorizes with little clean damage. | **partial (contrast)** | Targeted removal, chosen per example. H5 finds that for *untargeted* removal, which weights go matters only through how much the function changes. Not a contradiction, but it should be stated. |
| E5 | Bai, Yang, Han, Yang, Li, Mao, Niu, Liu. *Understanding and Improving Early Stopping for Learning with Noisy Labels* (PES). NeurIPS 2021 | [arXiv 2106.15853](https://arxiv.org/abs/2106.15853) | Later layers are more sensitive to label noise. PES trains early layers, then re-initializes later layers and trains them for fewer epochs. | **partial (method)** | Re-initialize + short retraining used deliberately as a training method. H5 explains why compression has this effect after the fact. |
| E6 | Xia, Liu, Han, Gong, Wang, Ge, Chang. *Robust Early-Learning: Hindering the Memorization of Noisy Labels.* ICLR 2021 | [mlanthology](https://mlanthology.org/iclr/2021/xia2021iclr-robust) | Splits parameters into "critical" ones that fit clean labels and "non-critical" ones that fit noise; updates them differently during training. | **partial (low)** | Implies that *which* parameters are removed matters. H5's random-vs-magnitude control speaks to this for post-hoc removal. |
| E7 | Santana, Cordeiro. *Forget or Fine-tune? A Comparative Study of Machine Unlearning Strategies for Noisy Label Correction.* SIBGRAPI 2026 | [arXiv 2608.30046](https://arxiv.org/abs/2608.30046) | Compares machine-unlearning methods (NegGrad, fine-tuning, random labeling, SalUn, MUNBa) for noisy-label correction once the noisy samples are identified. | **none** | Needs the noisy samples to be identified first; no perturbation or compression. |

Background already cited: Arpit et al. 2017 (clean patterns are learned before noise), Liu et al. 2020 (ELR),
Maini et al. 2022 (second-split forgetting, row C9), Jin et al. 2022 (row A1).

**Verdict.** No paper makes H5's quantitative claim, but its qualitative core is not new: Zhou et al. (2022)
show that weight perturbations forget mislabeled examples disproportionately, and Zaidi et al. (2023)
conjecture that this is why re-initialization helps under label noise. To our knowledge, these parts are new:

1. the dose–response: un-memorization after a fixed short fine-tune is set by the share of predictions the
   perturbation changes, at about the same rate for magnitude pruning, random pruning and weight noise, and
   matched weight norm does not give matched disruption;
2. the trajectory within the fine-tune on a model that has already memorized: un-memorization peaks early and
   re-memorization follows, which is what ties it to early learning rather than to the perturbation alone;
3. per-example accounting against clean labels, with clean damage beside un-memorization, on real human noise
   (CIFAR-100N, CIFAR-10N);
4. using it to explain compression's beneficial forgetting (Jin et al.'s aggregate effect) rather than
   re-initialization as a training method.

**Recommended framing (claim wording only; the hypothesis is unchanged).** "Zhou et al. (2022) show that
weight perturbations forget mislabeled examples first, and Zaidi et al. (2023) conjecture that this is why
re-initialization helps under label noise. We test this account for compression, per example: ..."
Claims to avoid: "first to show that perturbing weights un-memorizes mislabeled examples" (Zhou 2022);
"first to explain re-initialization's benefit under label noise by memorization" (Zaidi 2023 conjecture it).

**Cheap additions this suggests** (laptop, existing checkpoints): a Shrink & Perturb arm (E3) on the
dose–response plot; and reporting the step-0 un-memorization (Zhou et al.'s measurement) next to the
post-fine-tune numbers, so the added value of the relearning phase is explicit.

BibTeX for E1–E6 and the background papers is in `REFERENCES.bib` (`zhou2022fortuitous`, `zaidi2023reinit`,
`ash2020warm`, `maini2023localized`, `bai2021pes`, `xia2021robust`, `arpit2017closer`, `liu2020early`).
