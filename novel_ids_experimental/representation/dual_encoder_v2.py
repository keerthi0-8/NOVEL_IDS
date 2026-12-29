"""Stage 5 experimental encoder wrapper; accepted src implementation is untouched."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from novel_ids.representation.dual_encoder import DualEncoder
from novel_ids_experimental.representation.dataset_adapter_v2 import (
    DatasetAdapterBank,
    SUPPORTED_ADAPTER_MODES,
)


class ExperimentalDualEncoder(nn.Module):
    """Wrap the audited Stage 5A encoder with a selectable 5B adapter strategy.

    Modes:
      shared_only: Z_d := Z_s; no dataset adapter parameters.
      shared_context: preserve the current shared-context adapter exactly.
      dataset_specific: replace shared-context Z_d with a separate adapter
                        for each source dataset.
      combined: shared-context Z_d plus a small, learned dataset-specific
                residual from a separate adapter for each source dataset.
    """

    def __init__(
        self,
        feature_identity_vectors: Any,
        adapter_mode: str,
        dataset_names: tuple[str, ...] = ("nsl_kdd", "unsw_nb15"),
        dropout: float = 0.1,
        **encoder_kwargs: Any,
    ) -> None:
        super().__init__()
        if adapter_mode not in SUPPORTED_ADAPTER_MODES:
            raise ValueError(
                f"adapter_mode must be one of {SUPPORTED_ADAPTER_MODES}; "
                f"received {adapter_mode!r}."
            )
        self.adapter_mode = adapter_mode
        self.dataset_names = tuple(dataset_names)
        self.base = DualEncoder(
            feature_identity_vectors=feature_identity_vectors,
            dropout=dropout,
            **encoder_kwargs,
        )
        # Avoid retaining an unused trainable shared-context branch in
        # ablations that replace or remove it.
        for parameter in self.base.shared_context_adapter.parameters():
            parameter.requires_grad_(adapter_mode in {"shared_context", "combined"})

        context_dim = 128 + len(self.base.group_names) + 1
        if adapter_mode in {"dataset_specific", "combined"}:
            self.dataset_adapters = DatasetAdapterBank(
                dataset_names=self.dataset_names,
                context_dim=context_dim,
                input_dim=128,
                hidden_dim=128,
                dropout=dropout,
            )
        else:
            self.dataset_adapters = None
        if adapter_mode == "combined":
            self.residual_scale = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))
        else:
            self.register_parameter("residual_scale", None)

    @property
    def feature_identities(self) -> torch.Tensor:
        return self.base.feature_identities

    def forward(self, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        output = self.base(*args, **kwargs)
        mode = self.adapter_mode
        if mode == "shared_only":
            output["Z_d"] = output["Z_s"]
        elif mode == "shared_context":
            # Base Z_d is the original shared-context adapter output.
            pass
        else:
            dataset = kwargs.get("dataset")
            if dataset is None and len(args) >= 7:
                dataset = args[6]
            if self.dataset_adapters is None:
                raise RuntimeError("Dataset adapter bank was not initialized.")
            delta = self.dataset_adapters(
                dataset=dataset,
                shared=output["Z_s"],
                context=output["feature_context"],
            )
            if mode == "dataset_specific":
                output["Z_d"] = delta
            elif mode == "combined":
                output["Z_d"] = output["Z_d"] + self.residual_scale * delta
            else:
                raise AssertionError(f"Unhandled adapter mode: {mode}")
        output["adapter_mode"] = mode
        return output
