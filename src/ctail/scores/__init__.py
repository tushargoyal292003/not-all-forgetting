"""Per-example scores computed from the dense model: SRS and the H2 baselines.

Orientation convention for flip prediction (E4): each score's docstring says which end is
"at risk". `ctail.eval.flip_prediction.risk_scores` maps all of them to "higher = more likely
to flip" before AUROC is computed.
"""

from ctail.scores.el2n import el2n
from ctail.scores.fine import class_principal_directions, fine_alignment
from ctail.scores.forgetting import forgetting_events, forgetting_score
from ctail.scores.gradnorm import last_layer_grad_norm
from ctail.scores.margin import (
    entropy, fit_margin_shrinkage, label_margin, logit_margin, msp, shrinkage_flip_probability,
)
from ctail.scores.srs import (
    MarginParts, SpectralBasis, counterfactual_tail_flip, fit_basis, margin_decomposition,
    spectral_reliance,
)
from ctail.scores.vim import ViM, tail_residual_norm

__all__ = [
    "MarginParts", "SpectralBasis", "ViM", "class_principal_directions", "counterfactual_tail_flip",
    "el2n", "entropy", "fine_alignment", "fit_basis", "fit_margin_shrinkage", "forgetting_events",
    "forgetting_score", "label_margin", "last_layer_grad_norm", "logit_margin", "margin_decomposition",
    "msp", "shrinkage_flip_probability", "spectral_reliance", "tail_residual_norm",
]
