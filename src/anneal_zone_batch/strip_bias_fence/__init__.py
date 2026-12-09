"""M5 public facade for thermocouple spike isolation, drift gate, and recipe fence."""

from .contracts import (
    BiasFenceError,
    BiasFencePolicy,
    CoilBaselineAnchor,
    CrossCoilDriftExceededError,
    DriftGateDecision,
    SpikeIsolationReport,
    StaleRecipeFenceError,
)
from .service import StripBiasFenceService

__all__ = [
    "BiasFenceError",
    "BiasFencePolicy",
    "CoilBaselineAnchor",
    "CrossCoilDriftExceededError",
    "DriftGateDecision",
    "SpikeIsolationReport",
    "StaleRecipeFenceError",
    "StripBiasFenceService",
]
