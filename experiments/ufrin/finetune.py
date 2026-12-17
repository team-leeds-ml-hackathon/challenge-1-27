"""U-FRIN Hard-mask FT: fine-tune on hard cutoff/lake masks.

This is a deliberately narrow experiment. It starts from the existing
external-only best checkpoint, reinitialises AdamW, lowers the learning rate,
changes only the training mask distribution and the checkpoint-selection
criterion. Architecture, loss weights, data, and the original best model are
unchanged.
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

from trustfill.calibration.calibrate import predict_samples
from trustfill.data import DATA_DIR
from trustfill.interface import MASK_KINDS, Sample
from trustfill.local_scoring import score_rows, summarise
from trustfill.scoring import git_commit

from .data import (
    DEFAULT_EXTERNAL_DIR,
    MASK_INDEX,
    TARGET_DATASETS,
    VAL_ANCHOR_PARENTS,
    build_external_groups,
    collect_mask_templates,
    load_external_records,
    load_target_self_supervised_samples,
    make_external_eval_samples,
    read_external_height,
    robust_normalise,
    split_external_records,
)
from .hard_masks import DEFAULT_FINETUNE_PROBABILITIES, HardMaskSampler
from .losses import masked_beta_nll
from .model import UFRIN, UFRINConfig
from .predict import UFRINPredictor
from .train import _batch, _random_image_flip, _resolve_device, _seed_everything

# A small trade-off between the real cutoff geometry and the original wider
# exploratory cutoff plan is recorded in hard_masks.py. The evaluation masks
# remain the fixed official-template external validation masks.


@dataclass(frozen=True)
class FineTuneSettings:
    epochs: int = 20
    batch_size: int = 8
    learning_rate: float = 3.0e-5
    min_learning_rate: float = 3.0e-6
    weight_decay: float = 1.0e-4
    beta: float = 0.5
    l1_weight: float = 0.1
    grad_clip: float = 1.0
    seed: int = 0
    eval_every: int = 2

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.min_learning_rate < 0.0:
            raise ValueError("min_learning_rate must be non-negative")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative")
        if self.beta < 0.0:
            raise ValueError("beta must be non-negative")
        if self.l1_weight < 0.0:
            raise ValueError("l1_weight must be non-negative")
        if self.grad_clip < 0.0:
            raise ValueError("grad_clip must be non-negative")
        if self.eval_every <= 0:
            raise ValueError("eval_every must be positive")


def _validation_metrics(
    model: UFRIN,
    model_config: UFRINConfig,
    samples: Sequence[Sample],
    *,
    device: torch.device,
) -> dict[str, float]:
    """External fixed-mask metrics used to select candidates.

    The predictor is intentionally uncalibrated: selection is on reconstruction
    NRMSE and should not depend on the target-domain calibration.
    """

    predictor = UFRINPredictor(model, model_config, device=device)
    predictions = predict_samples(predictor, list(samples), method_name="ufrin_hardmask_ft")
    rows = score_rows(list(samples), predictions)
    table = summarise(rows)
    overall = table.loc["overall"]
    cutoff = table.loc["cutoff"]
    lakes = table.loc["lakes"]
    other_four = table.drop(index=["overall", "cutoff", "lakes"])["nrmse"].mean()
    hard_j = 0.5 * float(cutoff["nrmse"]) + 0.5 * float(lakes["nrmse"])
    return {
        "hard_j": hard_j,
        "cutoff_nrmse": float(cutoff["nrmse"]),
        "lakes_nrmse": float(lakes["nrmse"]),
        "other_four_nrmse": float(other_four),
        "overall_nrmse": float(overall["nrmse"]),
        "overall_crps": float(overall["crps"]),
        "coverage_90": float(overall["coverage_90"]),
        "calib_error": float(overall["calib_error"]),
        "unc_err_corr": float(overall["unc_err_corr"]),
    }


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _training_example(
    image: np.ndarray,
    mask: np.ndarray,
    kind: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    flipped = _random_image_flip(image, rng)
    if flipped.shape != mask.shape:
        raise ValueError(f"image {flipped.shape} and mask {mask.shape} differ")
    normalised, _centre, _scale = robust_normalise(flipped, mask)
    if not np.isfinite(normalised[mask]).all():
        raise ValueError("a training target is not finite at a missing pixel")
    observed = np.where(mask, 0.0, normalised)
    return observed.astype(np.float32), normalised.astype(np.float32), mask, MASK_INDEX[kind]


def fine_tune_external(
    base_run_dir: str | Path,
    train_records: Sequence[Any],
    val_samples: Sequence[Sample],
    mask_sampler: HardMaskSampler,
    model_config: UFRINConfig,
    settings: FineTuneSettings,
    out_dir: str | Path,
    *,
    split_info: Mapping[str, Any] | None = None,
    device: str | torch.device | None = "auto",
) -> dict[str, Any]:
    """Fine-tune from the base run's best checkpoint and select on hard NRMSE."""

    if not train_records:
        raise ValueError("At least one training record is required")
    if not val_samples:
        raise ValueError("At least one validation sample is required")
    base_run = Path(base_run_dir)
    base_config_path = base_run / "run_config.json"
    base_checkpoint_path = base_run / "best.pt"
    if not base_config_path.is_file() or not base_checkpoint_path.is_file():
        raise FileNotFoundError(f"Base run needs run_config.json and best.pt: {base_run}")

    output = Path(out_dir)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite fine-tune output: {output}")
    output.mkdir(parents=True)
    candidate_dir = output / "candidates"
    candidate_dir.mkdir()

    resolved_device = _resolve_device(device)
    _seed_everything(settings.seed)
    loaded = torch.load(base_checkpoint_path, map_location=resolved_device, weights_only=True)
    state = loaded["model"] if isinstance(loaded, dict) and "model" in loaded else loaded
    model = UFRIN(model_config)
    model.load_state_dict(state)
    model.to(resolved_device)
    n_parameters = sum(parameter.numel() for parameter in model.parameters())

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=settings.epochs,
        eta_min=settings.min_learning_rate,
    )

    images: dict[str, np.ndarray] = {}
    for record in train_records:
        images[record.id] = read_external_height(record)

    run_config = {
        "model_config": model_config.to_dict(),
        "training": asdict(settings),
        "init_run": str(base_run),
        "init_checkpoint": str(base_checkpoint_path),
        "mask_probabilities": dict(mask_sampler._probabilities),
        "cutoff_mode": mask_sampler.cutoff_mode,
        "deep_lake_fraction": mask_sampler.deep_lake_fraction,
        "selection_metric": "0.5 * cutoff_nrmse + 0.5 * lakes_nrmse",
        "seed": settings.seed,
        "device": str(resolved_device),
        "n_train_records": len(train_records),
        "n_val_samples": len(val_samples),
        "split": dict(split_info) if split_info is not None else {},
        "git_commit": git_commit(),
    }
    _write_json(output / "run_config.json", run_config)
    if split_info is not None:
        _write_json(output / "split.json", dict(split_info))

    candidate_rows: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    best_hard = float("inf")
    best_epoch = 0

    def save_candidate(epoch: int, metrics: Mapping[str, float]) -> None:
        nonlocal best_hard, best_epoch
        path = candidate_dir / f"epoch_{epoch:03d}.pt"
        torch.save(
            {
                "model": model.state_dict(),
                "epoch": epoch,
                "hard_j": metrics["hard_j"],
                "model_config": model_config.to_dict(),
            },
            path,
        )
        candidate_rows.append({"epoch": epoch, **dict(metrics)})
        _write_csv(output / "candidate_metrics.csv", candidate_rows)
        if metrics["hard_j"] < best_hard:
            best_hard = float(metrics["hard_j"])
            best_epoch = epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "hard_j": metrics["hard_j"],
                    "model_config": model_config.to_dict(),
                },
                output / "best.pt",
            )

    metrics_zero = _validation_metrics(
        model, model_config, val_samples, device=resolved_device
    )
    save_candidate(0, metrics_zero)
    print(
        f"epoch 000: hard_j {metrics_zero['hard_j']:.5f} "
        f"cutoff {metrics_zero['cutoff_nrmse']:.5f} "
        f"lakes {metrics_zero['lakes_nrmse']:.5f} "
        f"overall {metrics_zero['overall_nrmse']:.5f}",
        flush=True,
    )
    model.train()

    for epoch in range(1, settings.epochs + 1):
        started = perf_counter()
        model.train()
        rng = np.random.default_rng(settings.seed + 10_000 + epoch)
        order = rng.permutation(len(train_records))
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
            record = train_records[int(index)]
            kind, mask = mask_sampler.sample(rng)
            pending.append(_training_example(images[record.id], mask, kind, rng))
            if len(pending) == settings.batch_size:
                step(pending)
                pending = []
        if pending:
            step(pending)
        train_loss = train_total / max(train_count, 1)
        history.append({"epoch": epoch, "train_loss": train_loss, "seconds": perf_counter() - started})
        _write_csv(output / "history.csv", history)
        torch.save(
            {
                "model": model.state_dict(),
                "epoch": epoch,
                "model_config": model_config.to_dict(),
            },
            output / "last.pt",
        )

        if epoch % settings.eval_every == 0:
            metrics = _validation_metrics(
                model, model_config, val_samples, device=resolved_device
            )
            save_candidate(epoch, metrics)
            print(
                f"epoch {epoch:03d}/{settings.epochs}: "
                f"train {train_loss:.5f} hard_j {metrics['hard_j']:.5f} "
                f"cutoff {metrics['cutoff_nrmse']:.5f} "
                f"lakes {metrics['lakes_nrmse']:.5f} "
                f"overall {metrics['overall_nrmse']:.5f} "
                f"crps {metrics['overall_crps']:.5f}",
                flush=True,
            )
        else:
            print(
                f"epoch {epoch:03d}/{settings.epochs}: train {train_loss:.5f} "
                f"lr {optimizer.param_groups[0]['lr']:.2e}",
                flush=True,
            )
        scheduler.step()

    if not (candidate_dir / f"epoch_{best_epoch:03d}.pt").is_file():
        raise RuntimeError(f"Best candidate epoch {best_epoch} was not saved")
    # best.pt was written whenever the best J_hard changed; copy the final
    # selected state again so a reader can rely on the current file.
    selected = torch.load(
        candidate_dir / f"epoch_{best_epoch:03d}.pt",
        map_location=resolved_device,
        weights_only=True,
    )
    torch.save(selected, output / "best.pt")
    summary = {
        "best_epoch": best_epoch,
        "best_hard_j": float(best_hard),
        "n_parameters": int(n_parameters),
        "device": str(resolved_device),
        "n_train_records": len(train_records),
        "n_val_samples": len(val_samples),
        "init_run": str(base_run),
    }
    _write_json(output / "summary.json", summary)
    return {
        **summary,
        "final_epoch": settings.epochs,
        "candidate_metrics": candidate_rows,
        "history": history,
        "out_dir": str(output),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="U-FRIN Hard-mask fine-tuning.")
    parser.add_argument("--base-run", type=Path, default=Path("results") / "ufrin" / "cpu_seed0")
    parser.add_argument("--external-dir", type=Path, default=DEFAULT_EXTERNAL_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("results") / "ufrin" / "hardmask_ft_seed0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3.0e-5)
    parser.add_argument("--min-learning-rate", type=float, default=3.0e-6)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--l1-weight", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=0, help="Reserved; fine-tune runs the configured epochs.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--cutoff-mode", choices=("actual", "planned"), default="actual")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--skip-target-eval", action="store_true")
    parser.add_argument("--target-seed", type=int, default=0)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.patience:
        print("NOTE: patience is ignored; Hard-mask FT runs the configured epochs.")

    records = load_external_records(args.external_dir)
    groups = build_external_groups(records)
    split = split_external_records(records, groups)
    templates = collect_mask_templates(args.data_dir, TARGET_DATASETS)
    val_samples = make_external_eval_samples(split.val, templates)
    sampler = HardMaskSampler(
        templates,
        DEFAULT_FINETUNE_PROBABILITIES,
        cutoff_mode=args.cutoff_mode,
    )

    base_config = json.loads((args.base_run / "run_config.json").read_text(encoding="utf-8"))
    model_config = UFRINConfig.from_dict(dict(base_config["model_config"]))
    settings = FineTuneSettings(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        min_learning_rate=args.min_learning_rate,
        weight_decay=args.weight_decay,
        beta=args.beta,
        l1_weight=args.l1_weight,
        grad_clip=args.grad_clip,
        seed=args.seed,
        eval_every=args.eval_every,
    )
    split_info = {
        "val_groups": list(split.val_groups),
        "val_anchors": list(VAL_ANCHOR_PARENTS),
        "train": [
            {
                "id": record.id,
                "parent_id": record.parent_id,
                "dataset": record.dataset,
                "role": record.role,
                "group": split.groups[record.parent_id],
            }
            for record in split.train
        ],
        "val": [
            {
                "id": record.id,
                "parent_id": record.parent_id,
                "dataset": record.dataset,
                "role": record.role,
                "group": split.groups[record.parent_id],
            }
            for record in split.val
        ],
    }
    print(
        f"external records {len(records)} train {len(split.train)} "
        f"val base {len(split.val)}; cutoff mode {args.cutoff_mode}; "
        f"mask probabilities {DEFAULT_FINETUNE_PROBABILITIES}",
        flush=True,
    )
    result = fine_tune_external(
        args.base_run,
        split.train,
        val_samples,
        sampler,
        model_config,
        settings,
        args.out_dir,
        split_info=split_info,
        device=args.device,
    )
    print(
        f"best epoch {result['best_epoch']} hard_j {result['best_hard_j']:.5f}; "
        f"candidates saved in {args.out_dir}",
        flush=True,
    )

    if args.skip_target_eval:
        print("Target self-supervised evaluation skipped.")
        return
    from .evaluate import evaluate_target_self_supervised

    target_samples = load_target_self_supervised_samples(
        args.data_dir, TARGET_DATASETS, seed=args.target_seed
    )
    metrics = evaluate_target_self_supervised(
        args.out_dir,
        target_samples,
        device=args.device,
        out_dir=args.out_dir,
    )
    print(f"target self-supervised metrics: {metrics['metrics_csv']}", flush=True)


if __name__ == "__main__":
    main()
