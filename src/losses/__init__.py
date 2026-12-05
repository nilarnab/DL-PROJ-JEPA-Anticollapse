from .guided_slow_svreg import GuidedSlowSVRegLoss
from .guided_svreg import GuidedSVRegLoss
from .prediction import PredictionLoss
from .slow_svreg import SlowSVRegLoss
from .svreg import SVRegLoss
from .vicreg import VICRegLoss

__all__ = [
    "GuidedSlowSVRegLoss",
    "GuidedSVRegLoss",
    "PredictionLoss",
    "SlowSVRegLoss",
    "SVRegLoss",
    "VICRegLoss",
]
