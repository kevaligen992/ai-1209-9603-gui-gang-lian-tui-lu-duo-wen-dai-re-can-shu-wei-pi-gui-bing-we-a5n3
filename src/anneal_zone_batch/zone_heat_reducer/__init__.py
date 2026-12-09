"""M3 public facade for deterministic cross-zone heat-flux reduction."""

from .contracts import (
    ShardReductionEnvelope,
    ZoneAccumulatorState,
    ZoneFeatureStats,
    ZoneReductionError,
)
from .service import (
    ZoneHeatReducerService,
    finalize_zone_stats,
    merge_zone_states,
    subtract_zone_state,
)

__all__ = [
    "ShardReductionEnvelope",
    "ZoneAccumulatorState",
    "ZoneFeatureStats",
    "ZoneHeatReducerService",
    "ZoneReductionError",
    "finalize_zone_stats",
    "merge_zone_states",
    "subtract_zone_state",
]
