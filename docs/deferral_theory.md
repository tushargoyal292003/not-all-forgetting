# Why dense-only deferral loses to random (paper, P1; drafted Nov 18)

**Setting.** Labels y. Dense prediction d(x), compressed prediction c(x). A deferral rule sends a set D of
inputs (a fraction q of all N) to the dense model and keeps c on the rest. System accuracy gains over the
compressed model alone by

    G(D) = (|H ∩ D| − |B ∩ D|) / N,   H = {d = y, c ≠ y} (harmful flips),  B = {d ≠ y, c = y} (beneficial flips).

Random deferral gains q·(h − b) in expectation, with h = |H|/N, b = |B|/N (the dense − compressed accuracy gap).

**Per-input view.** For a score s computed from the dense model, write
- p(s) = P(d = y | s), the dense model's accuracy at score s (its confidence, if calibrated);
- φ_c(s) = P(c ≠ d | d = y, s) and φ_w(s) = P(c ≠ d | d ≠ y, s), the flip rates of correct and of wrong dense
  predictions (wrong predictions are less stable, so φ_w > φ_c in practice);
- ρ(s) = P(c = y | c ≠ d, d ≠ y, s), the chance that a flip of a wrong prediction lands on the true label.

A flip of a correct prediction is always harmful, so exactly

    P(H | s) = p(s) φ_c(s),   P(B | s) = (1 − p(s)) φ_w(s) ρ(s),
    g(s) := E[1_H − 1_B | s] = p(s) φ_c(s) − (1 − p(s)) φ_w(s) ρ(s).

**Proposition.** Deferring an input with score s helps in expectation iff g(s) > 0, i.e. iff

    p(s) / (1 − p(s)) > ρ(s) · φ_w(s) / φ_c(s).

Risk scores computed from the dense model (low margin, low MSP, high entropy) rank inputs by how likely they
are to flip, which is largest where p is smallest. There the left side is small and the right side is large
(wrong predictions flip readily and sometimes land on the true class), so the most flip-prone inputs carry the
least, possibly negative, expected gain; at the other end, confident inputs rarely flip, so their gain is small
too. The expected gain is therefore an inverted U in confidence, and a rule that defers the least confident
inputs first starts from its wrong end. A rule beats random at fraction q iff the mean of g over its top-q set
exceeds the mean of g overall.

**Observed (Nov 18, test, 159 compressed models costing 1–5 points; `scripts/deferral_bins.py`).** g by dense
confidence decile: −0.4, 1.4, 2.6, 3.6, 3.9, 3.7, 3.3, 2.5, 1.4, 0.7 (%). Dense margin gains −0.11 points at 10%
deferral against +0.22 for random; the fitted rule +0.47 (beats random in 92% of models); the compressed
model's own margin +0.77. For catastrophic models (cost > 20 points) g rises monotonically with confidence and
the fitted rule beats the compressed model's margin in 91% of models; nobody deploys those, so they go to an
appendix.

**Corollaries to test (E6b).**
1. Binned by dense confidence, g is negative in the lowest-confidence bins and positive in a middle band.
2. The best rule that still uses only the dense model's outputs ranks inputs by an estimate of g(s), fitted on
   val with the compressed model's flips there, not by φ(s). It should beat random, but stay below the
   compressed model's own confidence (which sees c directly) and far below the oracle.
3. Measure ρ per confidence bin: the threshold ρ/(1 + ρ) is where deferral turns from harmful to helpful.

Nothing here needs the clean training labels: p, φ and ρ are estimated on a labelled held-out split.
