"""M4 public facade for strip tension parameter accumulation and recipe isolation."""

from .contracts import (
    StaleAccumulatorRevisionError,
    TensionGradientAccum,
    TensionLoopConfig,
    TensionLoopError,
    TensionParameterState,
)
from .service import TensionAccumLoopService, clip_gradient_vector

__all__ = [
    "StaleAccumulatorRevisionError",
    "TensionAccumLoopService",
    "TensionGradientAccum",
    "TensionLoopConfig",
    "TensionLoopError",
    "TensionParameterState",
    "clip_gradient_vector",
]
