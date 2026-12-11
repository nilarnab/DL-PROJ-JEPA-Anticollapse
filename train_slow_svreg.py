"""Train active-matter JEPA with a gated predictor and Slow SVReg."""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

from omegaconf import OmegaConf

from src.config import load_config
from src.data import build_split_dataloaders
from src.losses import SlowSVRegLoss
from src.models import build_slow_svreg_jepa
from src.training import ProjectionJSONLogger, Trainer
from train_baseline import seed_everything


EXPERIMENT_DEFAULTS = (
    "model.predictor=gated_residual",
    "train.regularizer=slow_svreg",
    "train.svreg_sample_mode=pooled",
    "train.svreg_num_chunks=1",
    "train.slow_fraction=0.125",
    "train.slow_coeff=0.025",
    "train.gate_init=0.1",
    "train.run_name=slow-svreg",
    "train.wandb_enabled=true",
    "train.wandb_project=jepa-anticollapse",
    "train.projection_log_batches=32",
    "train.num_best_checkpoints=8",
    "train.results_suffix=slow-svreg",
)


def build_objective(config) -> SlowSVRegLoss:
    return SlowSVRegLoss(
        sim_coeff=float(config.train.sim_coeff),
        svreg_coeff=float(config.train.svreg_coeff),
        num_slices=int(config.train.get("num_slices", 1024)),
        num_chunks=int(config.train.svreg_num_chunks),
        sample_mode=str(config.train.svreg_sample_mode),
        slow_coeff=float(config.train.slow_coeff),
        slow_fraction=float(config.train.slow_fraction),
    )


def initialize_wandb(config, model):
    """Create a lightweight epoch-level W&B logger for this experiment."""
    if not bool(config.train.get("wandb_enabled", True)):
        return None, None
    try:
        import wandb
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "W&B logging is enabled but wandb is not installed. "
            "Run: python -m pip install -r requirements.txt"
        ) from error

    run_id = os.environ.get("WANDB_RUN_ID")
    run = wandb.init(
        project=str(config.train.get("wandb_project", "jepa-anticollapse")),
        name=str(config.train.get("run_name", "slow-svreg")),
        id=run_id,
        resume="allow" if run_id else None,
        config=OmegaConf.to_container(config, resolve=True),
    )
    metric_names = (
        "loss",
        "prediction_loss",
        "svreg_loss",
        "original_svreg_loss",
        "guided_total_loss",
        "original_total_loss",
        "slow_loss",
        "original_below_floor_count",
        "guided_below_floor_count",
        "below_floor_improvement_pct",
        "quantile_loss",
        "prediction_quantile_loss",
        "target_quantile_loss",
        "original_quantile_loss",
    )

    def log_epoch(row):
        metrics = {
            "epoch": int(row["epoch"]),
            "learning_rate": float(row["lr"]),
            "predictor/gate_mean": float(model.predictor.gate.detach().mean().cpu()),
        }
        for split in ("train", "val"):
            for name in metric_names:
                key = f"{split}/{name}"
                if key in row:
                    metrics[key] = float(row[key])
        # Let W&B keep a monotonic internal step so Slurm requeues can safely
        # resume an older best checkpoint without producing out-of-order steps.
        run.log(metrics)

    return run, log_epoch


def projection_job_id() -> str:
    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    if slurm_job_id:
        return slurm_job_id
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"local-{timestamp}-{os.getpid()}"


def main(
    experiment_defaults=EXPERIMENT_DEFAULTS,
    *,
    objective_builder=build_objective,
    regularizer_name: str = "slow_svreg",
    model_builder=build_slow_svreg_jepa,
):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("train_activematter_fall26.yaml"))
    parser.add_argument("--data", type=Path, default=None, help="Path to the active_matter folder")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None, help="Resume a training checkpoint")
    parser.add_argument("--device", default=None, help="cuda, mps, or cpu")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "overrides",
        nargs="*",
        help="OmegaConf dot-list overrides, e.g. train.num_epochs=1",
    )
    args = parser.parse_args()

    config = load_config(args.config, (*experiment_defaults, *args.overrides))
    seed_everything(int(config.train.seed))
    if args.data is None:
        well_root = os.environ.get("THE_WELL_DATA_DIR")
        if not well_root:
            parser.error("Pass --data or set THE_WELL_DATA_DIR")
        data_dir = Path(well_root) / "active_matter"
    else:
        data_dir = args.data

    workers = int(config.train.num_workers) if args.workers is None else args.workers
    loaders = build_split_dataloaders(
        data_dir,
        config,
        splits=("train", "val"),
        training=True,
        num_workers=workers,
    )
    model = model_builder(config)
    objective = objective_builder(config)
    print(f"regularizer: {regularizer_name}")
    included_fields = config.dataset.get("included_fields")
    if included_fields is None:
        print(f"input fields: all ({config.dataset.num_chans} channels)")
    else:
        print(
            f"input fields: {list(included_fields)} "
            f"({config.dataset.num_chans} channels)"
        )
    print(f"SVReg sampling: {objective.sample_mode}, chunks={objective.num_chunks}")
    print(
        f"slow channels: {max(1, int(model.encoder.output_dim * objective.slow_fraction))}, "
        f"slow coefficient={objective.slow_coeff:g}"
    )
    print(f"encoder parameters: {sum(p.numel() for p in model.encoder.parameters()):,}")
    print(f"predictor parameters: {sum(p.numel() for p in model.predictor.parameters()):,}")
    if hasattr(model, "target_encoder"):
        print(
            "target encoder: EMA "
            f"(decay={model.ema_decay:g}, frozen parameters="
            f"{sum(p.numel() for p in model.target_encoder.parameters()):,})"
        )
        print("embedding export encoder: EMA target")
    wandb_run, epoch_logger = initialize_wandb(config, model)
    job_id = projection_job_id()
    results_suffix = str(config.train.get("results_suffix", "slow-svreg"))
    projection_log_batches = int(config.train.get("projection_log_batches", 0))
    if projection_log_batches > 0:
        projection_logger = ProjectionJSONLogger(
            Path("results") / f"{job_id}-{results_suffix}" / "projections.json",
            job_id=job_id,
            num_directions=objective.num_slices,
            max_batches_per_epoch=projection_log_batches,
            print_epoch_statistics=bool(
                config.train.get("projection_log_statistics", False)
            ),
        )
        print(f"projection diagnostics: {projection_logger.path}")
    else:
        projection_logger = None
        print("projection diagnostics: disabled")

    trainer = Trainer(
        model=model,
        objective=objective,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        config=config,
        device=args.device,
        output_dir=args.output,
        resume_from=args.resume,
        epoch_logger=epoch_logger,
        projection_logger=projection_logger,
    )
    try:
        trainer.fit()
        if wandb_run is not None:
            wandb_run.summary["best_val_loss"] = trainer.best_val_loss
    finally:
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
