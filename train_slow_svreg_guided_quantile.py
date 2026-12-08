"""Train guided Slow SVReg with sliced quantile-shape regularization."""

from src.losses import GuidedQuantileSlowSVRegLoss
from train_slow_svreg_guided_sample import GUIDED_DEFAULTS, main


GUIDED_QUANTILE_DEFAULTS = (
    *GUIDED_DEFAULTS,
    "train.regularizer=guided_slow_svreg_quantile",
    "train.quantile_coeff=1.0",
    "train.projection_log_batches=32",
    "train.projection_log_statistics=true",
    "train.run_name=guided-slow-svreg-quantile",
    "train.results_suffix=guided-slow-svreg-quantile",
)


def build_objective(config) -> GuidedQuantileSlowSVRegLoss:
    return GuidedQuantileSlowSVRegLoss(
        sim_coeff=float(config.train.sim_coeff),
        svreg_coeff=float(config.train.svreg_coeff),
        num_slices=int(config.train.get("num_slices", 1024)),
        num_chunks=int(config.train.svreg_num_chunks),
        sample_mode=str(config.train.svreg_sample_mode),
        candidate_multiplier=int(config.train.svreg_candidate_multiplier),
        bank_size=int(config.train.svreg_bank_size),
        slow_coeff=float(config.train.slow_coeff),
        slow_fraction=float(config.train.slow_fraction),
        quantile_coeff=float(config.train.quantile_coeff),
    )


if __name__ == "__main__":
    main(
        GUIDED_QUANTILE_DEFAULTS,
        objective_builder=build_objective,
        regularizer_name="guided_slow_svreg_quantile",
    )
