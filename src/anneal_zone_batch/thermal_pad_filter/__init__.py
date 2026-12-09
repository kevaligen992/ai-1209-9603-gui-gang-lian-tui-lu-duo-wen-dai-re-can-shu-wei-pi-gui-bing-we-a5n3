"""M2 public facade for dummy-strip zero masking and thermal conditioning."""

from .contracts import (
    DEFAULT_ZONE_ANCHOR_C,
    DEFAULT_ZONE_SPAN_C,
    ConditionedSample,
    ThermalConditioningError,
    ThermalScalePolicy,
    ZoneConditionSummary,
)
from .service import ThermalPadFilterService, compute_scaled_l2_norm

__all__ = [
    "ConditionedSample",
    "DEFAULT_ZONE_ANCHOR_C",
    "DEFAULT_ZONE_SPAN_C",
    "ThermalConditioningError",
    "ThermalPadFilterService",
    "ThermalScalePolicy",
    "ZoneConditionSummary",
    "compute_scaled_l2_norm",
]
