"""Small CPU-only synthetic smoke test for all Stage 5B adapter modes.

Does not load datasets, access test partitions, train, or update an optimizer.
"""
from __future__ import annotations

import gc
import json

import numpy as np
import torch

from novel_ids_experimental.representation.dataset_adapter_v2 import SUPPORTED_ADAPTER_MODES
from novel_ids_experimental.representation.dual_encoder_v2 import ExperimentalDualEncoder


def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(20261213)
    rng = np.random.default_rng(20261213)
    identities = rng.normal(size=(78, 128)).astype(np.float32)
    numeric = torch.as_tensor(rng.normal(size=(4, 78)).astype(np.float32))
    categorical = torch.zeros((4, 78), dtype=torch.long)
    available = torch.ones((4, 78), dtype=torch.float32)
    missing = torch.zeros_like(available)
    numeric_mask = torch.ones(78, dtype=torch.bool)
    categorical_mask = torch.zeros(78, dtype=torch.bool)
    reports = []

    for mode in SUPPORTED_ADAPTER_MODES:
        model = ExperimentalDualEncoder(
            feature_identity_vectors=identities,
            adapter_mode=mode,
            dataset_names=("nsl_kdd", "unsw_nb15"),
            dropout=0.0,
            value_masking_enabled=False,
            feature_set_dropout_rate=0.0,
        )
        model.train()
        output = model(
            numeric_values=numeric,
            categorical_values=categorical,
            M_avail=available,
            M_miss=missing,
            numeric_token_mask=numeric_mask,
            categorical_token_mask=categorical_mask,
            dataset="nsl_kdd",
        )
        z_s, z_d = output["Z_s"], output["Z_d"]
        assert z_s.shape == (4, 128), (mode, z_s.shape)
        assert z_d.shape == (4, 128), (mode, z_d.shape)
        assert torch.isfinite(z_s).all() and torch.isfinite(z_d).all()
        if mode == "shared_only":
            assert torch.equal(z_s, z_d), "shared_only must use Z_s as Z_d"
        loss = z_s.square().mean() + z_d.square().mean()
        loss.backward()

        adapter_gradient_counts = {}
        if model.dataset_adapters is not None:
            active = list(model.dataset_adapters.adapters["nsl_kdd"].parameters())
            assert active and all(
                p.grad is not None and torch.isfinite(p.grad).all().item()
                for p in active
            ), (mode, "NSL-KDD adapter gradients missing or non-finite")
            adapter_gradient_counts["nsl_kdd"] = len(active)

            # Exercise the second independently parameterized dataset branch.
            model.zero_grad(set_to_none=True)
            output_unsw = model(
                numeric_values=numeric,
                categorical_values=categorical,
                M_avail=available,
                M_miss=missing,
                numeric_token_mask=numeric_mask,
                categorical_token_mask=categorical_mask,
                dataset="unsw_nb15",
            )
            (output_unsw["Z_s"].square().mean() + output_unsw["Z_d"].square().mean()).backward()
            active_unsw = list(model.dataset_adapters.adapters["unsw_nb15"].parameters())
            assert active_unsw and all(
                p.grad is not None and torch.isfinite(p.grad).all().item()
                for p in active_unsw
            ), (mode, "UNSW-NB15 adapter gradients missing or non-finite")
            adapter_gradient_counts["unsw_nb15"] = len(active_unsw)

        if mode == "shared_context":
            assert any(
                p.grad is not None
                for p in model.base.shared_context_adapter.parameters()
            )
        if mode in {"shared_only", "dataset_specific"}:
            assert all(
                not p.requires_grad
                for p in model.base.shared_context_adapter.parameters()
            )
        if mode == "combined":
            assert model.residual_scale.grad is not None
            assert torch.isfinite(model.residual_scale.grad)
        reports.append({
            "mode": mode,
            "z_s_shape": list(z_s.shape),
            "z_d_shape": list(z_d.shape),
            "finite": True,
            "backward": True,
            "adapter_parameters_with_finite_gradients": adapter_gradient_counts,
        })
        del model, output, z_s, z_d, loss
        gc.collect()

    print(json.dumps({"status": "PASS", "runs": reports}, indent=2))


if __name__ == "__main__":
    main()
