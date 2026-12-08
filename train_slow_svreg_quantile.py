"""Train ordinary Slow SVReg with sliced quantile-shape regularization."""

from src.losses import QuantileSlowSVRegLoss
from train_slow_svreg import EXPERIMENT_DEFAULTS, main


QUANTILE_DEFAULTS = (
    *EXPERIMENT_DEFAULTS,
    "train.regularizer=slow_svreg_quantile",
    "train.quantile_coeff=1.0",
    "train.projection_log_statistics=true",
    "train.run_name=slow-svreg-quantile",
    "train.results_suffix=slow-svreg-quantile",
)


def build_objective(config) -> QuantileSlowSVRegLoss:
    return QuantileSlowSVRegLoss(
        sim_coeff=float(config.train.sim_coeff),
        svreg_coeff=float(config.train.svreg_coeff),
        num_slices=int(config.train.get("num_slices", 1024)),
        num_chunks=int(config.train.svreg_num_chunks),
        sample_mode=str(config.train.svreg_sample_mode),
        slow_coeff=float(config.train.slow_coeff),
        slow_fraction=float(config.train.slow_fraction),
        quantile_coeff=float(config.train.quantile_coeff),
    )


if __name__ == "__main__":
    main(
        QUANTILE_DEFAULTS,
        objective_builder=build_objective,
        regularizer_name="slow_svreg_quantile",
    )
