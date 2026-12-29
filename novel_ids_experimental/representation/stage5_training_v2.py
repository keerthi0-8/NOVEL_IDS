"""Train/validation-only Stage 5B adapter experiments.

The trainer reuses the audited Stage 5 optimization and loss code while
loading physically separated train/validation inputs and labels only.
No combined artifact containing test partitions is opened.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from novel_ids.representation.classification_head import (
    ClassificationHead,
    compute_class_weights,
)
from novel_ids.representation.reconstruction_decoder import ReconstructionDecoder
from novel_ids.representation.dual_encoder import (
    CATEGORICAL_CONFIG,
    IDENTITY_DIM,
    OUTPUT_DIM,
    TOKEN_COUNT,
)
from novel_ids.residual.stage6_data import (
    load_stage6_input_artifact,
    load_stage6_label_artifact,
)
from novel_ids.representation.stage5_training import Stage5Config, Stage5Trainer
from novel_ids_experimental.representation.dataset_adapter_v2 import SUPPORTED_ADAPTER_MODES
from novel_ids_experimental.representation.dual_encoder_v2 import ExperimentalDualEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAINVAL_DIR = PROJECT_ROOT / "data" / "interim" / "stage6_trainval_only"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class Stage5ExperimentConfig(Stage5Config):
    """Stage 5 config plus the experimental adapter selection."""

    adapter_mode: str = "shared_only"
    trainval_artifact_dir: Path = TRAINVAL_DIR


class Stage5ExperimentTrainer(Stage5Trainer):
    """Stage5Trainer using only train/validation artifacts and adapter v2."""

    config: Stage5ExperimentConfig

    def __init__(self, config: Stage5ExperimentConfig):
        if config.adapter_mode not in SUPPORTED_ADAPTER_MODES:
            raise ValueError(f"Unsupported adapter mode: {config.adapter_mode}")
        super().__init__(config)

    def load_artifacts(self, config_path: str = "config/datasets.yaml") -> None:
        """Load only the audited, physically isolated train/validation arrays."""
        manifest_path = self.config.trainval_artifact_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("allowed_splits") != ["train", "validation"]:
            raise ValueError("Train/validation artifact manifest has an unexpected split policy.")
        if manifest.get("test_partitions_loaded") is not False:
            raise ValueError("Train/validation artifact manifest does not certify test isolation.")

        for dataset_name in self.config.dataset_names:
            input_path = self.config.trainval_artifact_dir / f"{dataset_name}_inputs.joblib"
            label_path = self.config.trainval_artifact_dir / f"{dataset_name}_labels.joblib"
            dataset_manifest = manifest.get("datasets", {}).get(dataset_name)
            if not dataset_manifest:
                raise ValueError(f"{dataset_name}: missing artifact provenance in manifest.")
            for artifact_path, hash_key in (
                (input_path, "input_sha256"),
                (label_path, "label_sha256"),
            ):
                digest = sha256_file(artifact_path)
                expected = str(dataset_manifest.get(hash_key, "")).lower()
                if not expected or digest.lower() != expected:
                    raise RuntimeError(
                        f"{dataset_name}: {artifact_path.name} SHA-256 does not match manifest."
                    )
            inputs = load_stage6_input_artifact(input_path, dataset_name)
            labels_artifact = load_stage6_label_artifact(label_path, dataset_name)

            train = inputs["train"]
            validation = inputs["validation"]
            train_labels = np.asarray(labels_artifact["train"]["labels"]).astype(str)
            val_labels = np.asarray(labels_artifact["validation"]["labels"]).astype(str)
            if len(train_labels) != len(train["numeric_values"]):
                raise ValueError(f"{dataset_name}: train input/label row count mismatch.")
            if len(val_labels) != len(validation["numeric_values"]):
                raise ValueError(f"{dataset_name}: validation input/label row count mismatch.")

            unique_labels = sorted(set(train_labels.tolist()))
            label_to_index = {label: i for i, label in enumerate(unique_labels)}
            train_label_ids = np.asarray([label_to_index[x] for x in train_labels], dtype=np.int64)
            unknown_validation = sorted(set(val_labels.tolist()) - set(label_to_index))
            if unknown_validation:
                raise ValueError(
                    f"{dataset_name}: validation labels absent from train: {unknown_validation}"
                )
            val_label_ids = np.asarray([label_to_index[x] for x in val_labels], dtype=np.int64)

            numeric_mask = np.asarray(train["numeric_token_mask"], dtype=bool)
            categorical_mask = np.asarray(train["categorical_token_mask"], dtype=bool)
            if numeric_mask.shape != (TOKEN_COUNT,) or categorical_mask.shape != (TOKEN_COUNT,):
                raise ValueError(f"{dataset_name}: token-type masks must have shape ({TOKEN_COUNT},).")
            if np.any(numeric_mask & categorical_mask):
                raise ValueError(f"{dataset_name}: numeric and categorical masks overlap.")

            numeric_positions = np.flatnonzero(numeric_mask).astype(int).tolist()
            categorical_positions = np.flatnonzero(categorical_mask).astype(int).tolist()
            cat_config = CATEGORICAL_CONFIG[dataset_name]
            cat_position_to_vocab = {
                int(position): int(size)
                for position, size in zip(cat_config["positions"], cat_config["vocab_sizes"])
            }
            available_positions = np.flatnonzero(
                np.any(np.asarray(train["M_avail"], dtype=np.float32) > 0.5, axis=0)
            ).tolist()
            dataset_specific_positions = [
                int(position) for position in available_positions if int(position) not in set(range(5))
            ]

            self.datasets[dataset_name] = {
                "train_numeric": np.asarray(train["numeric_values"], dtype=np.float32),
                "train_categorical": np.asarray(train["categorical_values"], dtype=np.int64),
                "train_M_avail": np.asarray(train["M_avail"], dtype=np.float32),
                "train_M_miss": np.asarray(train["M_miss"], dtype=np.float32),
                "train_labels": train_label_ids,
                "val_numeric": np.asarray(validation["numeric_values"], dtype=np.float32),
                "val_categorical": np.asarray(validation["categorical_values"], dtype=np.int64),
                "val_M_avail": np.asarray(validation["M_avail"], dtype=np.float32),
                "val_M_miss": np.asarray(validation["M_miss"], dtype=np.float32),
                "val_labels": val_label_ids,
                "numeric_mask": numeric_mask,
                "categorical_mask": categorical_mask,
                "numeric_positions": numeric_positions,
                "categorical_positions": categorical_positions,
                "cat_position_to_vocab": cat_position_to_vocab,
                "dataset_specific_positions": dataset_specific_positions,
                "label_to_index": label_to_index,
                "index_to_label": {i: label for label, i in label_to_index.items()},
                "num_classes": len(unique_labels),
                "train_size": len(train_label_ids),
                "val_size": len(val_label_ids),
            }
            print(
                f"[TRAINVAL ONLY] {dataset_name}: train={len(train_label_ids):,}, "
                f"validation={len(val_label_ids):,}, classes={len(unique_labels)}",
                flush=True,
            )

    def build_models(self, identity_vectors_path: str | None = None) -> None:
        """Build the selected adapter variant with the unchanged Stage 5 heads/losses."""
        if identity_vectors_path is None:
            identity_vectors_path = str(
                PROJECT_ROOT / "data" / "processed" / "unified_representation"
                / "feature_identity_vectors.npy"
            )
        identity_vectors = np.load(identity_vectors_path, allow_pickle=False)
        self.dual_encoder = ExperimentalDualEncoder(
            feature_identity_vectors=identity_vectors,
            adapter_mode=self.config.adapter_mode,
            dataset_names=self.config.dataset_names,
            dropout=self.config.dropout,
            value_masking_rate=self.config.value_masking_rate,
            feature_set_dropout_rate=self.config.feature_set_dropout_rate,
            feature_set_dropout_all_probability=self.config.feature_set_dropout_all_probability,
        ).to(self.device)

        # Pair the downstream heads/decoders across adapter modes. The shared
        # base encoder is initialized first from the common run seed; adapter
        # parameter count must not shift classifier/decoder initializations.
        torch.manual_seed(self.config.seed + 10_001)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.seed + 10_001)

        for dataset_name in self.config.dataset_names:
            ds = self.datasets[dataset_name]
            head = ClassificationHead(
                input_dim=OUTPUT_DIM,
                num_classes=ds["num_classes"],
            ).to(self.device)
            self.classification_heads[dataset_name] = head
            train_labels = [
                ds["index_to_label"][i] for i in ds["train_labels"].tolist()
            ]
            weights = compute_class_weights(train_labels, ds["num_classes"])
            self.class_weights[dataset_name] = weights.to(self.device)
            head.class_weights = self.class_weights[dataset_name]
            decoder = ReconstructionDecoder(
                z_dim=OUTPUT_DIM,
                identity_dim=IDENTITY_DIM,
                hidden_dim=self.config.decoder_hidden_dim,
                numeric_features=ds["numeric_positions"],
                categorical_features=ds["cat_position_to_vocab"],
            ).to(self.device)
            self.reconstruction_decoders[dataset_name] = decoder

        all_params = list(self.dual_encoder.parameters())
        for head in self.classification_heads.values():
            all_params.extend(head.parameters())
        for decoder in self.reconstruction_decoders.values():
            all_params.extend(decoder.parameters())
        self.optimizer = AdamW(
            all_params,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        effective_warmup = (
            self.config.warmup_steps
            if self.config.max_steps >= 5000
            else max(1, int(math.ceil(self.config.max_steps * 0.10)))
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, self.config.max_steps - effective_warmup),
        )
        self.warmup_steps = self.config.warmup_steps
        self.max_steps = self.config.max_steps

        # Start stochastic training augmentations from the same RNG state for
        # each paired seed, independent of adapter parameter count.
        torch.manual_seed(self.config.seed + 20_003)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.seed + 20_003)

    def _assert_resource_floor(self) -> None:
        """Enforce the laptop's RAM, GPU and disk safety limits during training."""
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("Could not query available physical memory.")
        free_ram_gib = status.ullAvailPhys / (1024 ** 3)
        if free_ram_gib < 2.0:
            raise RuntimeError(
                f"HARD STOP: free RAM fell below 2 GiB ({free_ram_gib:.2f} GiB)."
            )
        free_disk_gib = shutil.disk_usage(self.config.runs_dir).free / (1024 ** 3)
        if free_disk_gib < 10.0:
            raise RuntimeError(
                f"HARD STOP: free disk fell below 10 GiB ({free_disk_gib:.2f} GiB)."
            )
        if self.device.type == "cuda":
            allocated_gib = torch.cuda.memory_allocated(self.device) / (1024 ** 3)
            if allocated_gib >= 6.0:
                raise RuntimeError(
                    f"HARD STOP: GPU allocation reached 6 GiB ({allocated_gib:.2f} GiB)."
                )

    def train_step(self) -> dict[str, float]:
        # Check every 25 updates, before entering the next expensive batch.
        if self.global_step % 25 == 0:
            self._assert_resource_floor()
        return super().train_step()

    @torch.no_grad()
    def evaluate_validation_detailed(self) -> dict[str, Any]:
        """Return validation-only accuracy, macro/weighted metrics and per-class scores."""
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support

        self.dual_encoder.eval()
        for head in self.classification_heads.values():
            head.eval()
        report: dict[str, Any] = {
            "adapter_mode": self.config.adapter_mode,
            "seed": int(self.config.seed),
            "selection_partition": "validation",
            "test_partitions_accessed": False,
            "datasets": {},
        }
        for dataset_name in self.config.dataset_names:
            ds = self.datasets[dataset_name]
            predictions_all: list[np.ndarray] = []
            labels_all: list[np.ndarray] = []
            batch_size = 512
            for start in range(0, ds["val_size"], batch_size):
                end = min(start + batch_size, ds["val_size"])
                indices = np.arange(start, end)
                numeric = torch.as_tensor(ds["val_numeric"][indices], device=self.device, dtype=torch.float32)
                categorical = torch.as_tensor(ds["val_categorical"][indices], device=self.device, dtype=torch.long)
                available = torch.as_tensor(ds["val_M_avail"][indices], device=self.device, dtype=torch.float32)
                missing = torch.as_tensor(ds["val_M_miss"][indices], device=self.device, dtype=torch.float32)
                labels = torch.as_tensor(ds["val_labels"][indices], device=self.device, dtype=torch.long)
                hidden_masks, _ = self._make_reconstruction_mask(
                    dataset_name, indices, available, missing, categorical, validation=True
                )
                model_missing = missing.clone()
                for position, hidden in hidden_masks.items():
                    model_missing[:, position] = torch.maximum(
                        model_missing[:, position], hidden.to(model_missing.dtype)
                    )
                numeric_mask = torch.as_tensor(ds["numeric_mask"], device=self.device, dtype=torch.bool)
                categorical_mask = torch.as_tensor(ds["categorical_mask"], device=self.device, dtype=torch.bool)
                output = self.dual_encoder(
                    numeric_values=numeric,
                    categorical_values=categorical,
                    M_avail=available,
                    M_miss=model_missing,
                    numeric_token_mask=numeric_mask,
                    categorical_token_mask=categorical_mask,
                    dataset=dataset_name,
                    feature_descriptors=None,
                )
                logits = self.classification_heads[dataset_name](output["Z_s"])
                predictions_all.append(logits.argmax(dim=-1).cpu().numpy())
                labels_all.append(labels.cpu().numpy())

            y_true = np.concatenate(labels_all)
            y_pred = np.concatenate(predictions_all)
            supported = np.unique(y_true)
            precision, recall, f1, support = precision_recall_fscore_support(
                y_true, y_pred, labels=supported, zero_division=0
            )
            weighted = precision_recall_fscore_support(
                y_true, y_pred, labels=supported, average="weighted", zero_division=0
            )
            per_class = {}
            for index, p, r, score, count in zip(supported, precision, recall, f1, support):
                label_name = ds["index_to_label"][int(index)]
                per_class[str(label_name)] = {
                    "precision": float(p),
                    "recall": float(r),
                    "f1": float(score),
                    "support": int(count),
                }
            report["datasets"][dataset_name] = {
                "samples": int(y_true.size),
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "macro_precision": float(np.mean(precision)),
                "macro_recall": float(np.mean(recall)),
                "macro_f1": float(np.mean(f1)),
                "weighted_precision": float(weighted[0]),
                "weighted_recall": float(weighted[1]),
                "weighted_f1": float(weighted[2]),
                "per_class": per_class,
            }
        report["mean_dataset_macro_f1"] = float(np.mean([
            report["datasets"][name]["macro_f1"] for name in self.config.dataset_names
        ]))
        return report



def train_stage5_experiment(
    config: Stage5ExperimentConfig,
    identity_vectors_path: str | None = None,
) -> Stage5ExperimentTrainer:
    """Build a train/validation-only trainer; does not start training."""
    trainer = Stage5ExperimentTrainer(config)
    trainer.load_artifacts()
    trainer.build_models(identity_vectors_path=identity_vectors_path)
    return trainer
