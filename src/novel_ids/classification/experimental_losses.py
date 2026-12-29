"""Experimental classification losses kept separate from the approved Stage 11 baseline.

This module is intended for controlled Task 6 comparisons only. It does not
change Stage11Classifier or the production class-weighted cross-entropy path.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ClassWeightedFocalLoss(nn.Module):
    """Class-weighted focal loss with CE-compatible normalization.

    With gamma=0, this returns the same value as
    torch.nn.functional.cross_entropy(..., weight=class_weights).
    This makes the focal-vs-weighted-CE comparison easier to interpret.
    """

    # Step 1 — Validate the experimental focal-loss configuration.
    def __init__(
        self,
        gamma: float = 2.0,
        class_weights: torch.Tensor | None = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if not isinstance(gamma, (int, float)) or not torch.isfinite(torch.tensor(float(gamma))):
            raise ValueError("gamma must be a finite non-negative number")
        if gamma < 0:
            raise ValueError("gamma must be non-negative")
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError("reduction must be 'none', 'mean', or 'sum'")
        self.gamma = float(gamma)
        self.reduction = reduction
        if class_weights is not None:
            weights = torch.as_tensor(class_weights, dtype=torch.float32)
            if weights.ndim != 1 or weights.numel() == 0:
                raise ValueError("class_weights must be a non-empty 1D tensor")
            if not torch.isfinite(weights).all() or torch.any(weights <= 0):
                raise ValueError("class_weights must be finite and strictly positive")
            self.register_buffer("class_weights", weights.detach().clone())
        else:
            self.register_buffer("class_weights", None)

    # Step 2 — Compute per-row focal loss from stable log probabilities.
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[1] == 0:
            raise ValueError("logits must have shape [batch, classes] with non-empty dimensions")
        if targets.shape != (logits.shape[0],):
            raise ValueError("targets must have shape [batch]")
        if not torch.isfinite(logits).all():
            raise ValueError("logits must contain only finite values")
        targets = targets.to(device=logits.device, dtype=torch.long)
        if torch.any(targets < 0) or torch.any(targets >= logits.shape[1]):
            raise ValueError("targets contain a class index outside logits")
        if self.class_weights is not None and self.class_weights.numel() != logits.shape[1]:
            raise ValueError("class_weights length must equal the number of classes")

        log_probs = F.log_softmax(logits, dim=1)
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        per_row = -((1.0 - pt).clamp_min(0.0) ** self.gamma) * log_pt

        if self.class_weights is not None:
            alpha_t = self.class_weights.to(device=logits.device, dtype=logits.dtype)[targets]
            per_row = per_row * alpha_t
        else:
            alpha_t = torch.ones_like(per_row)

        # Step 3 — Reduce consistently with weighted cross-entropy.
        if self.reduction == "none":
            return per_row
        if self.reduction == "sum":
            return per_row.sum()
        denominator = alpha_t.sum().clamp_min(torch.finfo(per_row.dtype).eps)
        return per_row.sum() / denominator
