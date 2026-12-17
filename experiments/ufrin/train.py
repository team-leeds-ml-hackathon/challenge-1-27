"""Train U-FRIN on external AFM maps and save a transferable checkpoint.

Phase 1a uses only external height maps. Official target images are used for
self-supervised evaluation after training, never for this training loop. The
GLI-style split and early stopping are also external, so the reported target
score is not used to choose the checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from trustfill.data import DATA_DIR
from trustfill.interface import MASK_KINDS, Sample
from trustfill.scoring import git_commit

from .data import (
    DEFAULT_EXTERNAL_DIR,
    MASK_INDEX,
    TARGET_DATASETS,
    VAL_ANCHOR_PARENTS,
    ExternalRecord,
    ExternalSplit,
    build_external_groups,
    collect_mask_templates,
    load_external_records,
    load_target_self_supervised_samples,
    make_external_eval_samples,
    pick_mask,
    read_external_height,
    robust_normalise,
    split_external_records,
)
from .losses import masked_beta_nll
from .model import UFRIN, UFRINConfig


@dataclass(frozen=True)
class TrainingSettings:
    epochs: int = 120
    batch_size: int = 8
    learning_rate: float = 3.0e-4
    weight_decay: float = 1.0e-4
    beta: float = 0.5
    l1_weight: float = 0.1
    grad_clip: float = 1.0
    patience: int = 20
    seed: int = 0
    limit_train: int | None = None

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative")
        if self.beta < 0.0:
            raise ValueError("beta must be non-negative")
        if self.l1_weight < 0.0:
            raise ValueError("l1_weight must be non-negative")
        if self.grad_clip < 0.0:
            raise ValueError("grad_clip must be non-negative")
        if self.patience < 0:
            raise ValueError("patience must be non-negative")
        if self.limit_train is not None and self.limit_train <= 0:
            raise ValueError("limit_train must be positive when provided")


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is None or str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available on this machine")
    return resolved


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _random_image_flip(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    result = np.array(image, dtype=np.float64, copy=True)
    if rng.random() < 0.5:
        result = np.fliplr(result)
    if rng.random() < 0.5:
        result = np.flipud(result)
    return np.ascontiguousarray(result)


def _training_example(
    image: np.ndarray,
    templates: Mapping[str, Sequence[np.ndarray]],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    kind = MASK_KINDS[int(rng.integers(len(MASK_KINDS)))]
    mask = pick_mask(templates, kind, rng, augment=True)
    flipped = _random_image_flip(image, rng)
    if flipped.shape != mask.shape:
        raise ValueError(f"image {flipped.shape} and mask {mask.shape} differ")

    normalised, _centre, _scale = robust_normalise(flipped, mask)
    if not np.isfinite(normalised[mask]).all():
        raise ValueError("a training target is not finite at a missing pixel")
    observed = np.where(mask, 0.0, normalised)
    return (
        observed.astype(np.float32),
        normalised.astype(np.float32),
        mask,
        MASK_INDEX[kind],
    )


def _prepare_validation_arrays(
    samples: Sequence[Sample],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, int]]:
    prepared = []
    for sample in samples:
        if sample.truth is None:
            raise ValueError(f"{sample.info.image_id}: validation sample has no truth")
        mask = np.asarray(sample.mask, dtype=bool)
        image = np.asarray(sample.masked_image, dtype=np.float64)
        if image.shape != mask.shape or sample.truth.shape != mask.shape:
            raise ValueError(f"{sample.info.image_id}: image, truth and mask shapes differ")
        normalised, centre, scale = robust_normalise(image, mask)
        target = (np.asarray(sample.truth, dtype=np.float64) - centre) / scale
        if not np.isfinite(target[mask]).all():
            raise ValueError(f"{sample.info.image_id}: validation target is not finite in the mask")
        observed = np.where(mask, 0.0, normalised)
        prepared.append(
            (
                observed.astype(np.float32),
                target.astype(np.float32),
                mask,
                MASK_INDEX[sample.info.mask_kind],
            )
        )
    return prepared


def _batch(
    examples: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, int]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    observed = torch.from_numpy(np.stack([item[0] for item in examples])).float().to(device)
    target = torch.from_numpy(np.stack([item[1] for item in examples])).float().to(device)
    mask = torch.from_numpy(np.stack([item[2] for item in examples])).bool().to(device)
    kind = torch.tensor([item[3] for item in examples], dtype=torch.long, device=device)
    return observed, target, mask, kind


def _validation_loss(
    model: UFRIN,
    examples: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, int]],
    *,
    device: torch.device,
    batch_size: int,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            observed, target, mask, kind = _batch(batch, device)
            mean, logvar = model(observed, mask, kind=kind)
            loss = masked_beta_nll(mean, logvar, target, mask, beta=0.0, l1_weight=0.0)
            total += float(loss.detach().cpu()) * len(batch)
            count += len(batch)
    if count == 0:
        raise ValueError("No validation examples were provided.")
    return total / count


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_history(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    columns = ("epoch", "train_loss", "val_loss", "learning_rate", "seconds")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row[column] for column in columns})


def _split_payload(split: ExternalSplit) -> dict[str, Any]:
    def record_payload(record: ExternalRecord) -> dict[str, str]:
        return {
            "id": record.id,
            "parent_id": record.parent_id,
            "dataset": record.dataset,
            "role": record.role,
            "group": split.groups[record.parent_id],
        }

    return {
        "val_groups": list(split.val_groups),
        "val_anchors": list(VAL_ANCHOR_PARENTS),
        "train": [record_payload(record) for record in split.train],
        "val": [record_payload(record) for record in split.val],
    }


def train_external(
    train_records: Sequence[ExternalRecord],
    val_samples: Sequence[Sample],
    mask_templates: Mapping[str, Sequence[np.ndarray]],
    model_config: UFRINConfig,
    settings: TrainingSettings,
    out_dir: str | Path,
    *,
    split_info: Mapping[str, Any] | None = None,
    device: str | torch.device | None = "auto",
) -> dict[str, Any]:
    """Train one U-FRIN model and save checkpoints, history, and metadata."""

    if not train_records:
        raise ValueError("At least one training record is required")
    if not val_samples:
        raise ValueError("At least one validation sample is required")

    resolved_device = _resolve_device(device)
    _seed_everything(settings.seed)

    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    ordered_records = sorted(train_records, key=lambda record: record.id)
    if settings.limit_train is not None:
        ordered_records = ordered_records[: settings.limit_train]
    if not ordered_records:
        raise ValueError("No training records remain after limit_train")

    images: dict[str, np.ndarray] = {}
    for record in ordered_records:
        image = read_external_height(record)
        images[record.id] = image
    validation_arrays = _prepare_validation_arrays(val_samples)

    model = UFRIN(model_config).to(resolved_device)
    n_parameters = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=settings.epochs, eta_min=1.0e-5
    )

    run_config = {
        "model_config": model_config.to_dict(),
        "training": asdict(settings),
        "seed": settings.seed,
        "device": str(resolved_device),
        "n_train_records": len(ordered_records),
        "train_record_ids": [record.id for record in ordered_records],
        "n_val_samples": len(val_samples),
        "split": dict(split_info) if split_info is not None else {},
        "git_commit": git_commit(),
    }
    _write_json(output / "run_config.json", run_config)
    if split_info is not None:
        _write_json(output / "split.json", dict(split_info))

    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(1, settings.epochs + 1):
        started = perf_counter()
        model.train()
        rng = np.random.default_rng(settings.seed + epoch)
        order = rng.permutation(len(ordered_records))
        train_total = 0.0
        train_count = 0
        pending: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []

        def step(batch: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, int]]) -> float:
            nonlocal train_total, train_count
            observed, target, mask, kind = _batch(batch, resolved_device)
            mean, logvar = model(observed, mask, kind=kind)
            loss = masked_beta_nll(
                mean,
                logvar,
                target,
                mask,
                beta=settings.beta,
                l1_weight=settings.l1_weight,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if settings.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings.grad_clip)
            optimizer.step()
            value = float(loss.detach().cpu())
            train_total += value * len(batch)
            train_count += len(batch)
            return value

        for index in order:
            record = ordered_records[int(index)]
            pending.append(_training_example(images[record.id], mask_templates, rng))
            if len(pending) == settings.batch_size:
                step(pending)
                pending = []
        if pending:
            step(pending)

        train_loss = train_total / max(train_count, 1)
        val_loss = _validation_loss(
            model,
            validation_arrays,
            device=resolved_device,
            batch_size=settings.batch_size,
        )
        learning_rate = optimizer.param_groups[0]["lr"]
        cycle_seconds = perf_counter() - started

        if not np.isfinite(val_loss):
            raise RuntimeError(f"Validation loss became non-finite at epoch {epoch}")
        if val_loss < best_val_loss - 1.0e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "model_config": model_config.to_dict(),
                },
                output / "best.pt",
            )
        else:
            stale_epochs += 1
        torch.save(
            {
                "model": model.state_dict(),
                "epoch": epoch,
                "val_loss": val_loss,
                "model_config": model_config.to_dict(),
            },
            output / "last.pt",
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rate": learning_rate,
                "seconds": cycle_seconds,
            }
        )
        _write_history(output / "history.csv", history)
        print(
            f"epoch {epoch:03d}/{settings.epochs}: "
            f"train {train_loss:.5f}  val {val_loss:.5f}  "
            f"lr {learning_rate:.2e}  {cycle_seconds:.1f}s"
        )
        scheduler.step()

        if settings.patience > 0 and stale_epochs >= settings.patience:
            print(f"early stopping at epoch {epoch} (best epoch {best_epoch})")
            break

    summary = {
        "best_val_loss": float(best_val_loss),
        "best_epoch": int(best_epoch),
        "n_parameters": int(n_parameters),
        "device": str(resolved_device),
        "n_train_records": len(ordered_records),
        "n_val_samples": len(val_samples),
        "best_checkpoint": str(output / "best.pt"),
        "last_checkpoint": str(output / "last.pt"),
        "history": history,
    }
    _write_json(output / "summary.json", {key: value for key, value in summary.items() if key != "history"})
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train U-FRIN on external AFM maps.")
    parser.add_argument("--external-dir", type=Path, default=DEFAULT_EXTERNAL_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("results") / "ufrin" / "run")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--l1-weight", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--ffc-ratio", type=float, default=0.5)
    parser.add_argument("--no-ffc", action="store_true")
    parser.add_argument("--no-prefill", action="store_true")
    parser.add_argument("--no-kind", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--skip-target-eval",
        action="store_true",
        help="Only train and validate on external data; do not load target data.",
    )
    parser.add_argument("--target-seed", type=int, default=0)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    records = load_external_records(args.external_dir)
    groups = build_external_groups(records)
    split = split_external_records(records, groups)
    print(
        f"external records: {len(records)}  train: {len(split.train)}  "
        f"val base: {len(split.val)}  val groups: {len(split.val_groups)}"
    )
    templates = collect_mask_templates(args.data_dir, TARGET_DATASETS)
    val_samples = make_external_eval_samples(split.val, templates)

    model_config = UFRINConfig(
        base_channels=args.base_channels,
        ffc_ratio=args.ffc_ratio,
        use_ffc=not args.no_ffc,
        use_prefill=not args.no_prefill,
        use_kind=not args.no_kind,
    )
    settings = TrainingSettings(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        beta=args.beta,
        l1_weight=args.l1_weight,
        grad_clip=args.grad_clip,
        patience=args.patience,
        seed=args.seed,
        limit_train=args.limit_train,
    )
    result = train_external(
        split.train,
        val_samples,
        templates,
        model_config,
        settings,
        args.out_dir,
        split_info=_split_payload(split),
        device=args.device,
    )
    print(
        f"best val loss {result['best_val_loss']:.5f}, "
        f"best epoch {result['best_epoch']}, "
        f"{result['n_parameters']:,} parameters"
    )

    if args.skip_target_eval:
        print("Target self-supervised evaluation skipped.")
        return

    from .evaluate import evaluate_external_validation, evaluate_target_self_supervised

    external_metrics = evaluate_external_validation(
        args.out_dir,
        val_samples,
        device=args.device,
        out_dir=args.out_dir,
    )
    print(f"external validation metrics: {external_metrics['metrics_csv']}")

    target_samples = load_target_self_supervised_samples(
        args.data_dir, TARGET_DATASETS, seed=args.target_seed
    )
    metrics = evaluate_target_self_supervised(
        args.out_dir,
        target_samples,
        device=args.device,
        out_dir=args.out_dir,
    )
    print(f"target self-supervised metrics: {metrics['metrics_csv']}")


if __name__ == "__main__":
    main()
