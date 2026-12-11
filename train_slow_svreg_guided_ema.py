"""Train guided Slow SVReg with a frozen EMA target encoder."""

from src.models import build_ema_slow_svreg_jepa
from train_slow_svreg_guided_sample import GUIDED_DEFAULTS, main


GUIDED_EMA_DEFAULTS = (
    *GUIDED_DEFAULTS,
    "model.target_encoder=ema",
    "train.ema_decay=0.996",
    "train.run_name=guided-slow-svreg-ema",
    "train.results_suffix=guided-slow-svreg-ema",
)


if __name__ == "__main__":
    main(
        GUIDED_EMA_DEFAULTS,
        regularizer_name="guided_slow_svreg_ema",
        model_builder=build_ema_slow_svreg_jepa,
    )
