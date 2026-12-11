"""Shared optimization engine; experiment files only assemble components."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import torch
from tqdm import tqdm

from .checkpointing import load_checkpoint, save_checkpoint
from .schedules import WarmupCosineScheduler


def default_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Trainer:
    def __init__(
        self,
        *,
        model,
        objective,
        train_loader,
        val_loader,
        config,
        device=None,
        output_dir=None,
        resume_from=None,
        epoch_logger=None,
        projection_logger=None,
    ):
        self.model = model
        self.objective = objective
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.epoch_logger = epoch_logger
        self.projection_logger = projection_logger
        self.device = torch.device(device) if device is not None else default_device()
        self.model.to(self.device)
        self.objective.to(self.device)

        train_config = config.train
        trainable_parameters = [
            parameter for parameter in self.model.parameters() if parameter.requires_grad
        ]
        self.optimizer = torch.optim.AdamW(
            trainable_parameters,
            lr=float(train_config.lr),
            weight_decay=float(train_config.weight_decay),
            betas=(0.9, 0.95),
        )
        global_batch_size = int(train_config.batch_size)
        target_batch_size = int(train_config.get("target_global_batch_size", global_batch_size))
        self.accumulation_steps = max(1, math.ceil(target_batch_size / global_batch_size))
        batches_per_epoch = len(train_loader)
        if train_config.get("max_steps") is not None:
            batches_per_epoch = min(batches_per_epoch, int(train_config.max_steps))
        updates_per_epoch = math.ceil(batches_per_epoch / self.accumulation_steps)
        total_updates = int(train_config.num_epochs) * updates_per_epoch
        warmup_updates = int(train_config.get("lr_scheduler_warmup_epochs", 0)) * updates_per_epoch
        self.scheduler = WarmupCosineScheduler(
            self.optimizer,
            total_steps=total_updates,
            warmup_steps=warmup_updates,
            max_lr=float(train_config.lr),
            min_lr=float(train_config.get("min_lr", 0.0)),
        )
        self.output_dir = Path(output_dir or config.out_path)
        self.global_step = 0
        self.start_epoch = 0
        self.best_val_loss = float("inf")
        if resume_from is not None:
            checkpoint = load_checkpoint(
                resume_from,
                self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                map_location=self.device,
            )
            self.start_epoch = int(checkpoint["epoch"])
            self.global_step = int(checkpoint["global_step"])
            saved_best = checkpoint.get("best_val_loss")
            if saved_best is not None:
                self.best_val_loss = float(saved_best)
            print(
                f"resumed {resume_from} at epoch {self.start_epoch}, "
                f"global step {self.global_step}"
            )

    @staticmethod
    def _checkpoint_validation_loss(path: Path) -> float:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        value = checkpoint.get("validation_loss")
        if value is None:
            # Checkpoints written before ranked retention stored the validation
            # loss of their best epoch under this key.
            value = checkpoint.get("best_val_loss")
        return float(value) if value is not None else float("inf")

    def _ranked_checkpoints(self, run_dir: Path) -> list[tuple[float, Path]]:
        ranked_paths = sorted(
            run_dir.glob("best_[0-9]*.pt"),
            key=lambda path: int(path.stem.removeprefix("best_")),
        )
        if not ranked_paths:
            legacy_best = run_dir / "best.pt"
            if legacy_best.is_file():
                ranked_paths = [legacy_best]
        return [
            (self._checkpoint_validation_loss(path), path)
            for path in ranked_paths
        ]

    def _save_ranked_checkpoint(
        self,
        *,
        run_dir: Path,
        epoch: int,
        val_loss: float,
        keep: int,
    ) -> int | None:
        entries = self._ranked_checkpoints(run_dir)
        if len(entries) >= keep and val_loss >= max(loss for loss, _ in entries):
            return None

        candidate = run_dir / f".best_epoch_{epoch}.candidate.pt"
        best_after_save = min([val_loss, *(loss for loss, _ in entries)])
        save_checkpoint(
            candidate,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            epoch=epoch,
            global_step=self.global_step,
            config=self.config,
            best_val_loss=best_after_save,
            validation_loss=val_loss,
        )
        entries.append((val_loss, candidate))
        entries.sort(key=lambda item: item[0])
        kept = entries[:keep]
        dropped = entries[keep:]

        staged = []
        for index, (loss, path) in enumerate(kept, start=1):
            temporary = run_dir / f".best_rank_{index}.staging.pt"
            path.replace(temporary)
            staged.append((loss, temporary))
        for _, path in dropped:
            if path.exists() or path.is_symlink():
                path.unlink()

        for index, (_, temporary) in enumerate(staged, start=1):
            temporary.replace(run_dir / f"best_{index}.pt")

        # Keep the historical path working without storing a ninth copy.
        best_alias = run_dir / "best.pt"
        if best_alias.exists() or best_alias.is_symlink():
            best_alias.unlink()
        best_alias.symlink_to("best_1.pt")

        self.best_val_loss = kept[0][0]
        return next(
            index
            for index, (loss, _) in enumerate(kept, start=1)
            if loss == val_loss
        )

    def _move_batch(self, batch):
        return {
            key: value.to(self.device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }

    def _forward_loss(self, batch):
        outputs = self.model(batch["context"], batch["target"])
        if getattr(self.objective, "requires_context_embedding", False):
            losses = self.objective(
                outputs["prediction"],
                outputs["target_embedding"],
                context_embedding=outputs["context_embedding"],
            )
        else:
            losses = self.objective(outputs["prediction"], outputs["target_embedding"])
        return outputs, losses

    def train_epoch(self, epoch: int):
        self.model.train()
        self.objective.train()
        totals = defaultdict(float)
        batches_processed = 0
        max_steps = self.config.train.get("max_steps")
        self.optimizer.zero_grad(set_to_none=True)
        progress = tqdm(self.train_loader, desc=f"train {epoch + 1}", leave=False)
        for batch_index, batch in enumerate(progress):
            batch = self._move_batch(batch)
            _, losses = self._forward_loss(batch)
            if self.projection_logger is not None and self.projection_logger.wants_batch(
                batch_index
            ):
                projections = getattr(self.objective, "last_target_projections", None)
                if projections is None:
                    raise RuntimeError("Objective did not expose target SVReg projections")
                self.projection_logger.log_batch(
                    batch_index=batch_index,
                    sample_ids=batch["id"],
                    projections=projections,
                )
            (losses["loss"] / self.accumulation_steps).backward()

            batches_processed += 1
            reached_limit = max_steps is not None and batches_processed >= int(max_steps)
            final_batch = batch_index + 1 == len(self.train_loader) or reached_limit
            should_update = (batch_index + 1) % self.accumulation_steps == 0 or final_batch
            if should_update:
                self.optimizer.step()
                update_target_encoder = getattr(
                    self.model, "update_target_encoder", None
                )
                if update_target_encoder is not None:
                    update_target_encoder()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                self.global_step += 1

            for name, value in losses.items():
                totals[name] += float(value.detach().cpu())
            progress.set_postfix(loss=f"{float(losses['loss'].detach()):.4f}")
            if reached_limit:
                break
        if self.projection_logger is not None:
            self.projection_logger.end_epoch(epoch + 1)
        return {name: value / batches_processed for name, value in totals.items()}

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        self.objective.eval()
        totals = defaultdict(float)
        batches_processed = 0
        max_steps = self.config.train.get("max_val_steps")
        for batch in self.val_loader:
            batch = self._move_batch(batch)
            _, losses = self._forward_loss(batch)
            batches_processed += 1
            for name, value in losses.items():
                totals[name] += float(value.detach().cpu())
            if max_steps is not None and batches_processed >= int(max_steps):
                break
        return {name: value / batches_processed for name, value in totals.items()}

    def fit(self):
        history = []
        epochs = int(self.config.train.num_epochs)
        save_every = int(self.config.train.get("save_every", 1))
        save_best_only = bool(self.config.train.get("save_best_only", True))
        num_best_checkpoints = int(self.config.train.get("num_best_checkpoints", 1))
        if num_best_checkpoints < 1:
            raise ValueError("train.num_best_checkpoints must be at least 1")
        checkpoint_epochs = {
            int(value) for value in self.config.train.get("checkpoint_epochs", [])
        }
        if any(value < 1 for value in checkpoint_epochs):
            raise ValueError("train.checkpoint_epochs must contain positive integers")
        run_name = str(self.config.train.get("run_name", "baseline"))
        run_dir = self.output_dir / run_name
        for epoch in range(self.start_epoch, epochs):
            train_metrics = self.train_epoch(epoch)
            val_metrics = self.validate()
            row = {
                "epoch": epoch + 1,
                "lr": self.scheduler.get_last_lr()[0],
                **{f"train/{key}": value for key, value in train_metrics.items()},
                **{f"val/{key}": value for key, value in val_metrics.items()},
            }
            for split, metrics in (("train", train_metrics), ("val", val_metrics)):
                original = metrics.get("original_below_floor_count")
                guided = metrics.get("guided_below_floor_count")
                if original is not None and guided is not None:
                    row[f"{split}/below_floor_improvement_pct"] = (
                        100.0 * (guided - original) / max(original, 1e-12)
                    )
            history.append(row)
            if self.epoch_logger is not None:
                self.epoch_logger(row)
            summary = (
                f"epoch {epoch + 1}/{epochs} "
                f"train={train_metrics['loss']:.5f} val={val_metrics['loss']:.5f}"
            )
            for name in (
                "prediction_loss",
                "svreg_loss",
                "slow_loss",
                "quantile_loss",
                "variance_loss",
                "covariance_loss",
            ):
                if name in train_metrics and name in val_metrics:
                    label = name.removesuffix("_loss")
                    summary += (
                        f" {label}(train/val)="
                        f"{train_metrics[name]:.5f}/{val_metrics[name]:.5f}"
                    )
            if (
                "original_below_floor_count" in train_metrics
                and "guided_below_floor_count" in train_metrics
            ):
                train_original = train_metrics["original_below_floor_count"]
                train_guided = train_metrics["guided_below_floor_count"]
                val_original = val_metrics["original_below_floor_count"]
                val_guided = val_metrics["guided_below_floor_count"]
                summary += (
                    " below1(train original/guided/improvement)="
                    f"{train_original:.1f}/{train_guided:.1f}/"
                    f"{row['train/below_floor_improvement_pct']:.1f}%"
                    " below1(val original/guided/improvement)="
                    f"{val_original:.1f}/{val_guided:.1f}/"
                    f"{row['val/below_floor_improvement_pct']:.1f}%"
                )
            if (
                "original_total_loss" in train_metrics
                and "guided_total_loss" in train_metrics
            ):
                summary += (
                    " counterfactual-svreg(train original/guided)="
                    f"{train_metrics['original_svreg_loss']:.5f}/"
                    f"{train_metrics['svreg_loss']:.5f}"
                    " counterfactual-svreg(val original/guided)="
                    f"{val_metrics['original_svreg_loss']:.5f}/"
                    f"{val_metrics['svreg_loss']:.5f}"
                    " counterfactual-total(train original/guided)="
                    f"{train_metrics['original_total_loss']:.5f}/"
                    f"{train_metrics['guided_total_loss']:.5f}"
                    " counterfactual-total(val original/guided)="
                    f"{val_metrics['original_total_loss']:.5f}/"
                    f"{val_metrics['guided_total_loss']:.5f}"
                )
            print(summary)
            val_loss = float(val_metrics["loss"])
            epoch_number = epoch + 1
            if save_best_only and num_best_checkpoints > 1:
                rank = self._save_ranked_checkpoint(
                    run_dir=run_dir,
                    epoch=epoch_number,
                    val_loss=val_loss,
                    keep=num_best_checkpoints,
                )
                if rank is not None:
                    print(
                        f"saved top-{num_best_checkpoints} checkpoint at epoch "
                        f"{epoch_number} as best_{rank}.pt with val={val_loss:.5f}; "
                        f"best={self.best_val_loss:.5f}"
                    )
            elif save_best_only and val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                save_checkpoint(
                    run_dir / "best.pt",
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    epoch=epoch_number,
                    global_step=self.global_step,
                    config=self.config,
                    best_val_loss=self.best_val_loss,
                    validation_loss=val_loss,
                )
                print(
                    f"saved best checkpoint at epoch {epoch_number} "
                    f"with val={self.best_val_loss:.5f}"
                )

            configured_periodic_save = not save_best_only and (
                epoch_number % save_every == 0 or epoch_number == epochs
            )
            ten_epoch_safety_save = epoch_number > 0 and epoch_number % 10 == 0
            requested_milestone_save = epoch_number in checkpoint_epochs
            if configured_periodic_save or ten_epoch_safety_save or requested_milestone_save:
                save_checkpoint(
                    run_dir / f"epoch-{epoch_number:04d}.pt",
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    epoch=epoch_number,
                    global_step=self.global_step,
                    config=self.config,
                    best_val_loss=self.best_val_loss,
                    validation_loss=val_loss,
                )
                if ten_epoch_safety_save:
                    print(f"saved safety checkpoint at epoch {epoch_number}")
                elif requested_milestone_save:
                    print(f"saved requested checkpoint at epoch {epoch_number}")
        return history
