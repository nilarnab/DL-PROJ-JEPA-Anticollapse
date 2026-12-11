"""Train Slow SVReg with bank-guided random direction sampling."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from src.config import load_config
from src.data import build_split_dataloaders
from src.losses import GuidedSlowSVRegLoss
from src.models import build_slow_svreg_jepa
from src.training import ProjectionJSONLogger, Trainer
from train_baseline import seed_everything
from train_slow_svreg import EXPERIMENT_DEFAULTS, initialize_wandb, projection_job_id


GUIDED_DEFAULTS = (
    *EXPERIMENT_DEFAULTS,
    "train.regularizer=guided_slow_svreg",
    "train.svreg_candidate_multiplier=8",
    "train.svreg_bank_size=256",
    "train.run_name=slow-svreg-guided-sample",
    "train.results_suffix=slow-svreg-guided-sample",
)


def build_objective(config) -> GuidedSlowSVRegLoss:
    return GuidedSlowSVRegLoss(
        sim_coeff=float(config.train.sim_coeff),
        svreg_coeff=float(config.train.svreg_coeff),
        num_slices=int(config.train.get("num_slices", 1024)),
        num_chunks=int(config.train.svreg_num_chunks),
        sample_mode=str(config.train.svreg_sample_mode),
        candidate_multiplier=int(config.train.svreg_candidate_multiplier),
        bank_size=int(config.train.svreg_bank_size),
        slow_coeff=float(config.train.slow_coeff),
        slow_fraction=float(config.train.slow_fraction),
    )


def main(
    experiment_defaults=GUIDED_DEFAULTS,
    *,
    objective_builder=build_objective,
    regularizer_name: str = "guided_slow_svreg",
    model_builder=build_slow_svreg_jepa,
):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("train_activematter_fall26.yaml"))
    parser.add_argument("--data", type=Path, default=None, help="Path to the active_matter folder")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None, help="Resume a training checkpoint")
    parser.add_argument("--device", default=None, help="cuda, mps, or cpu")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("overrides", nargs="*", help="OmegaConf dot-list overrides")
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
    print(f"SVReg sampling: {objective.sample_mode}, chunks={objective.num_chunks}")
    print(
        f"guided sampling: {objective.num_slices * objective.candidate_multiplier} "
        f"candidates -> {objective.num_slices} directions, bank={objective.bank_size}"
    )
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
    results_suffix = str(
        config.train.get("results_suffix", "slow-svreg-guided-sample")
    )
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
