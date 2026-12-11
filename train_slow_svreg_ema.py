"""Train Slow SVReg with a frozen EMA target encoder."""

from src.models import build_ema_slow_svreg_jepa
from train_slow_svreg import EXPERIMENT_DEFAULTS, main


EMA_EXPERIMENT_DEFAULTS = (
    *EXPERIMENT_DEFAULTS,
    "model.target_encoder=ema",
    "train.ema_decay=0.996",
    "train.run_name=slow-svreg-ema",
    "train.results_suffix=slow-svreg-ema",
)


if __name__ == "__main__":
    main(
        EMA_EXPERIMENT_DEFAULTS,
        regularizer_name="slow_svreg_ema",
        model_builder=build_ema_slow_svreg_jepa,
    )
