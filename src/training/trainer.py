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
    ):
        self.model = model
        self.objective = objective
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = torch.device(device) if device is not None else default_device()
        self.model.to(self.device)
        self.objective.to(self.device)

        train_config = config.train
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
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
        totals = defaultdict(float)
        batches_processed = 0
        max_steps = self.config.train.get("max_steps")
        self.optimizer.zero_grad(set_to_none=True)
        progress = tqdm(self.train_loader, desc=f"train {epoch + 1}", leave=False)
        for batch_index, batch in enumerate(progress):
            batch = self._move_batch(batch)
            _, losses = self._forward_loss(batch)
            (losses["loss"] / self.accumulation_steps).backward()

            batches_processed += 1
            reached_limit = max_steps is not None and batches_processed >= int(max_steps)
            final_batch = batch_index + 1 == len(self.train_loader) or reached_limit
            should_update = (batch_index + 1) % self.accumulation_steps == 0 or final_batch
            if should_update:
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                self.global_step += 1

            for name, value in losses.items():
                totals[name] += float(value.detach().cpu())
            progress.set_postfix(loss=f"{float(losses['loss'].detach()):.4f}")
            if reached_limit:
                break
        return {name: value / batches_processed for name, value in totals.items()}

    @torch.no_grad()
    def validate(self):
        self.model.eval()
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
        run_name = str(self.config.train.get("run_name", "baseline"))
        for epoch in range(self.start_epoch, epochs):
            train_metrics = self.train_epoch(epoch)
            val_metrics = self.validate()
            row = {
                "epoch": epoch + 1,
                "lr": self.scheduler.get_last_lr()[0],
                **{f"train/{key}": value for key, value in train_metrics.items()},
                **{f"val/{key}": value for key, value in val_metrics.items()},
            }
            history.append(row)
            summary = (
                f"epoch {epoch + 1}/{epochs} "
                f"train={train_metrics['loss']:.5f} val={val_metrics['loss']:.5f}"
            )
            for name in (
                "prediction_loss",
                "svreg_loss",
                "slow_loss",
                "variance_loss",
                "covariance_loss",
            ):
                if name in train_metrics and name in val_metrics:
                    label = name.removesuffix("_loss")
                    summary += (
                        f" {label}(train/val)="
                        f"{train_metrics[name]:.5f}/{val_metrics[name]:.5f}"
                    )
            print(summary)
            val_loss = float(val_metrics["loss"])
            if save_best_only and val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                save_checkpoint(
                    self.output_dir / run_name / "best.pt",
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    epoch=epoch + 1,
                    global_step=self.global_step,
                    config=self.config,
                    best_val_loss=self.best_val_loss,
                )
                print(
                    f"saved best checkpoint at epoch {epoch + 1} "
                    f"with val={self.best_val_loss:.5f}"
                )
            elif not save_best_only and (
                (epoch + 1) % save_every == 0 or epoch + 1 == epochs
            ):
                save_checkpoint(
                    self.output_dir / run_name / f"epoch-{epoch + 1:04d}.pt",
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    epoch=epoch + 1,
                    global_step=self.global_step,
                    config=self.config,
                )
        return history
