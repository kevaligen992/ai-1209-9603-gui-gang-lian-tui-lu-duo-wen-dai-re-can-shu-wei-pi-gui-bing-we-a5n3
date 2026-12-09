"""M3 public facade for deterministic cross-zone heat-flux reduction."""

from .contracts import (
    ShardReductionEnvelope,
    ZoneAccumulatorState,
    ZoneFeatureStats,
    ZoneReductionError,
)
from .service import (
    ZoneHeatReducerService,
    deserialize_envelope,
    finalize_zone_stats,
    merge_zone_states,
    serialize_envelope,
    subtract_zone_state,
)

__all__ = [
    "ShardReductionEnvelope",
    "ZoneAccumulatorState",
    "ZoneFeatureStats",
    "ZoneHeatReducerService",
    "ZoneReductionError",
    "deserialize_envelope",
    "finalize_zone_stats",
    "merge_zone_states",
    "serialize_envelope",
    "subtract_zone_state",
]
