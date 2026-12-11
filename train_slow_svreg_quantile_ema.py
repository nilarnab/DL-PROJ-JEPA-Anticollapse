"""Train quantile Slow SVReg with a frozen EMA target encoder."""

from src.models import build_ema_slow_svreg_jepa
from train_slow_svreg import main
from train_slow_svreg_quantile import QUANTILE_DEFAULTS, build_objective


QUANTILE_EMA_DEFAULTS = (
    *QUANTILE_DEFAULTS,
    "model.target_encoder=ema",
    "train.ema_decay=0.996",
    "train.run_name=slow-svreg-quantile-ema",
    "train.results_suffix=slow-svreg-quantile-ema",
)


if __name__ == "__main__":
    main(
        QUANTILE_EMA_DEFAULTS,
        objective_builder=build_objective,
        regularizer_name="slow_svreg_quantile_ema",
        model_builder=build_ema_slow_svreg_jepa,
    )
