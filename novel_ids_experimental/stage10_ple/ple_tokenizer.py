"""Experimental Stage-10 piecewise-linear numeric tokenization.

This module is isolated from the protected src/novel_ids implementation.
Quantile edges must be fitted only from source-training numeric rows.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from novel_ids.transformer.stage10 import Stage10Transformer


@torch.no_grad()
def compute_stage5_numeric_contribution(
    stage5,
    numeric_values: torch.Tensor,
    available: torch.Tensor,
    missing: torch.Tensor,
    numeric_token_mask: torch.Tensor,
    feature_identities: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reproduce only the frozen Stage-5 numeric term for exact B replacement."""
    if numeric_values.ndim != 2:
        raise ValueError("numeric_values must have shape [B,F].")
    batch, features = numeric_values.shape
    if available.shape != (batch, features) or missing.shape != (batch, features):
        raise ValueError("availability and missing masks must match numeric_values.")
    if numeric_token_mask.shape != (features,):
        raise ValueError("numeric_token_mask must have shape [F].")
    if feature_identities.shape != (features, 128):
        raise ValueError("feature_identities must have shape [F,128].")
    observed = numeric_token_mask.bool().unsqueeze(0) & available.bool() & ~missing.bool()
    if not torch.isfinite(numeric_values[observed]).all():
        raise ValueError("Observed numeric values must be finite.")
    safe_values = torch.where(observed, numeric_values.float(), torch.zeros_like(numeric_values.float()))
    numeric_input = torch.cat(
        [feature_identities.float().unsqueeze(0).expand(batch, -1, -1), safe_values.unsqueeze(-1)],
        dim=-1,
    )
    contribution = stage5.numeric_projection(numeric_input)
    contribution = torch.where(observed.unsqueeze(-1), contribution, torch.zeros_like(contribution))
    return contribution, observed


class PiecewiseLinearFeatureEncoder(nn.Module):
    """Per-feature quantile PLE followed by shared projection and identity FiLM."""

    def __init__(self, num_features: int = 78, max_bins: int = 16, hidden_dim: int = 128):
        super().__init__()
        if num_features < 1 or max_bins != 16 or hidden_dim != 128:
            raise ValueError("PLE contract requires features>=1, max_bins=16 and hidden_dim=128.")
        self.num_features = int(num_features)
        self.max_bins = int(max_bins)
        self.hidden_dim = int(hidden_dim)
        self.register_buffer("edges", torch.zeros(num_features, max_bins + 1, dtype=torch.float32))
        self.register_buffer("active_bins", torch.zeros(num_features, dtype=torch.long))
        self.register_buffer("fitted", torch.tensor(False))
        self.projection = nn.Linear(max_bins, hidden_dim, bias=False)
        self.film = nn.Linear(hidden_dim, hidden_dim * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    @torch.no_grad()
    def fit(self, training_values, observed_mask) -> "PiecewiseLinearFeatureEncoder":
        """Fit up to 16 quantile intervals per feature from training rows only."""
        values = np.asarray(training_values, dtype=np.float64)
        mask = np.asarray(observed_mask, dtype=bool)
        if values.ndim != 2 or values.shape[1] != self.num_features or mask.shape != values.shape:
            raise ValueError("training_values and observed_mask must both have shape [N,F].")
        if values.shape[0] < 1:
            raise ValueError("At least one training row is required.")
        fitted_edges = np.zeros((self.num_features, self.max_bins + 1), dtype=np.float32)
        fitted_bins = np.zeros(self.num_features, dtype=np.int64)
        for feature in range(self.num_features):
            valid = values[mask[:, feature], feature]
            valid = valid[np.isfinite(valid)]
            if valid.size == 0:
                continue
            unique = np.unique(valid)
            if unique.size < 2:
                fitted_edges[feature, :] = float(unique[0])
                fitted_bins[feature] = 0
                continue
            bins = min(self.max_bins, int(unique.size - 1))
            quantiles = np.linspace(0.0, 1.0, bins + 1)
            boundaries = np.unique(np.quantile(valid, quantiles, method="linear"))
            if boundaries.size < 2:
                continue
            count = min(self.max_bins, boundaries.size - 1)
            fitted_edges[feature, :count + 1] = boundaries[:count + 1].astype(np.float32)
            fitted_edges[feature, count + 1:] = float(boundaries[count])
            fitted_bins[feature] = count
        self.edges.copy_(torch.as_tensor(fitted_edges, device=self.edges.device))
        self.active_bins.copy_(torch.as_tensor(fitted_bins, device=self.active_bins.device))
        self.fitted.fill_(True)
        return self

    def encode(self, values: torch.Tensor, observed_mask: torch.Tensor) -> torch.Tensor:
        """Return [B,F,16] clipped coordinates with inactive/missing bins zeroed."""
        if not bool(self.fitted.item()):
            raise RuntimeError("Fit PLE quantile edges on training rows before encoding.")
        if values.ndim != 2 or values.shape[1] != self.num_features:
            raise ValueError(f"values must have shape [B,{self.num_features}].")
        if observed_mask.shape != values.shape:
            raise ValueError("observed_mask must match values.")
        observed = observed_mask.bool()
        if not torch.isfinite(values[observed]).all():
            raise ValueError("Observed numeric values must be finite.")
        x = values.float().unsqueeze(-1)
        left = self.edges[:, :-1].unsqueeze(0)
        right = self.edges[:, 1:].unsqueeze(0)
        width = (right - left).clamp_min(torch.finfo(torch.float32).eps)
        coordinates = ((x - left) / width).clamp(0.0, 1.0)
        active = (
            torch.arange(self.max_bins, device=values.device).unsqueeze(0)
            < self.active_bins.to(values.device).unsqueeze(1)
        ).unsqueeze(0)
        valid = observed.unsqueeze(-1) & active
        return torch.where(valid, coordinates, torch.zeros_like(coordinates))

    def forward(
        self,
        values: torch.Tensor,
        observed_mask: torch.Tensor,
        feature_identities: torch.Tensor,
    ) -> torch.Tensor:
        if feature_identities.shape != (self.num_features, self.hidden_dim):
            raise ValueError(
                f"feature_identities must have shape [{self.num_features},{self.hidden_dim}]."
            )
        encoded = self.encode(values, observed_mask)
        projected = self.projection(encoded)
        gamma, beta = self.film(feature_identities.float()).chunk(2, dim=-1)
        modulated = projected * (1.0 + gamma.unsqueeze(0)) + beta.unsqueeze(0)
        return modulated.masked_fill(~observed_mask.bool().unsqueeze(-1), 0.0)


class Stage10PLETransformer(nn.Module):
    """Stage 10 wrapper implementing A (baseline), B (replace), or C (add)."""

    def __init__(
        self,
        variant: str,
        num_features: int = 78,
        transformer: Stage10Transformer | None = None,
        initialize_ple: bool = True,
    ):
        super().__init__()
        if variant not in {"A", "B", "C"}:
            raise ValueError("variant must be A, B, or C.")
        self.variant = variant
        self.num_features = int(num_features)
        self.transformer = transformer if transformer is not None else Stage10Transformer()
        self.ple = None
        if variant != "A" and initialize_ple:
            self.initialize_ple()

    def initialize_ple(self) -> None:
        if self.variant == "A":
            raise ValueError("Baseline variant A does not use a PLE module.")
        if self.ple is not None:
            raise RuntimeError("PLE module is already initialized.")
        self.ple = PiecewiseLinearFeatureEncoder(num_features=self.num_features)

    def forward(
        self,
        tokens: torch.Tensor,
        z_u: torch.Tensor,
        m_avail: torch.Tensor,
        *,
        numeric_values: torch.Tensor | None = None,
        observed_numeric: torch.Tensor | None = None,
        feature_identities: torch.Tensor | None = None,
        numeric_contribution: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if self.variant == "A":
            return self.transformer(tokens, z_u, m_avail)
        required = {
            "numeric_values": numeric_values,
            "observed_numeric": observed_numeric,
            "feature_identities": feature_identities,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise ValueError(f"PLE variant requires inputs: {', '.join(missing)}.")
        if self.variant == "B" and numeric_contribution is None:
            raise ValueError("Variant B requires numeric_contribution (the exact Stage-5 numeric term).")
        delta = self.ple(numeric_values, observed_numeric, feature_identities)
        if self.variant == "B":
            if numeric_contribution.shape != tokens.shape:
                raise ValueError("numeric_contribution must match token shape.")
            tokens = tokens - numeric_contribution.detach() + delta
        else:
            tokens = tokens + delta
        return self.transformer(tokens, z_u, m_avail)
