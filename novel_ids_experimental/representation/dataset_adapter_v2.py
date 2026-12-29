"""Experimental Stage 5B dataset adapters.

This module is isolated from src/novel_ids. It provides independently
parameterized per-dataset adapters and a residual adapter for the combined
configuration. It does not alter the accepted Stage 5 implementation.
"""
from __future__ import annotations

import torch
from torch import nn


SUPPORTED_ADAPTER_MODES = (
    "shared_only",
    "shared_context",
    "dataset_specific",
    "combined",
)


class DatasetSpecificAdapter(nn.Module):
    """Context-conditioned adapter with parameters owned by one dataset."""

    def __init__(
        self,
        context_dim: int,
        input_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim + context_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim),
            nn.LayerNorm(input_dim),
        )

    def forward(self, shared: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        if shared.ndim != 2 or context.ndim != 2:
            raise ValueError("shared and context must be rank-2 batch matrices.")
        if shared.shape[0] != context.shape[0]:
            raise ValueError("shared and context batch sizes differ.")
        return self.network(torch.cat((shared, context), dim=-1))


class DatasetAdapterBank(nn.Module):
    """A separate adapter parameter set for each source dataset."""

    def __init__(
        self,
        dataset_names: tuple[str, ...],
        context_dim: int,
        input_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if len(dataset_names) < 2 or len(set(dataset_names)) != len(dataset_names):
            raise ValueError("At least two unique dataset names are required.")
        self.dataset_names = tuple(dataset_names)
        self.adapters = nn.ModuleDict({
            name: DatasetSpecificAdapter(
                context_dim=context_dim,
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                dropout=dropout,
            )
            for name in self.dataset_names
        })

    def forward(
        self,
        dataset: str | None,
        shared: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        if dataset not in self.adapters:
            raise ValueError(
                f"No dataset-specific adapter registered for {dataset!r}; "
                f"known datasets: {self.dataset_names}."
            )
        return self.adapters[dataset](shared, context)
