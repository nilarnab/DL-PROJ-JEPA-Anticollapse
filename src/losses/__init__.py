from .guided_slow_svreg import GuidedSlowSVRegLoss
from .guided_quantile_slow_svreg import GuidedQuantileSlowSVRegLoss
from .guided_svreg import GuidedSVRegLoss
from .prediction import PredictionLoss
from .quantile_slow_svreg import QuantileSlowSVRegLoss
from .slow_svreg import SlowSVRegLoss
from .svreg import SVRegLoss
from .vicreg import VICRegLoss

__all__ = [
    "GuidedSlowSVRegLoss",
    "GuidedQuantileSlowSVRegLoss",
    "GuidedSVRegLoss",
    "PredictionLoss",
    "QuantileSlowSVRegLoss",
    "SlowSVRegLoss",
    "SVRegLoss",
    "VICRegLoss",
]
