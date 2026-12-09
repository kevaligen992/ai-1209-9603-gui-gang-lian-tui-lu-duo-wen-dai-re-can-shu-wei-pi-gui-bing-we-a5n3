"""Public contracts for cross-zone deterministic heat-flux and stress reduction."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, Tuple

from anneal_zone_batch.furnace_strip_feed.contracts import VALID_ZONES


class ZoneReductionError(ValueError):
    """Raised when shard reduction or retraction encounters an invalid state."""


@dataclass(frozen=True)
class ZoneAccumulatorState:
    """Order-invariant fixed-memory accumulator state for one furnace zone."""

    zone_code: str
    active_count: int = 0
    masked_count: int = 0
    weight_sum: Decimal = Decimal(0)
    anchor_temp_c: Decimal = Decimal(0)
    temp_m1: Decimal = Decimal(0)
    temp_m2: Decimal = Decimal(0)
    flux_sum: Decimal = Decimal(0)
    flux_sq_sum: Decimal = Decimal(0)
    tension_sum: Decimal = Decimal(0)
    stress_sum: Decimal = Decimal(0)
    has_anchor: bool = False

    @property
    def is_empty(self) -> bool:
        return self.active_count == 0 or self.weight_sum <= Decimal(0)


@dataclass(frozen=True)
class ZoneFeatureStats:
    """Finalized steady-state thermal and tension statistics for one zone."""

    zone_code: str
    active_count: int
    masked_count: int
    total_weight: float
    mean_temp_c: float
    temp_variance_c2: float
    mean_flux_kw_m2: float
    flux_rms_kw_m2: float
    mean_tension_mpa: float
    mean_residual_stress_mpa: float
    degenerate: bool


@dataclass(frozen=True)
class ShardReductionEnvelope:
    """Associative reduction envelope across all furnace zones for one or more shards."""

    shard_ids: Tuple[str, ...]
    recipe_rev: int
    zone_states: Dict[str, ZoneAccumulatorState]
    zone_stats: Dict[str, ZoneFeatureStats] = field(default_factory=dict)
    total_active: int = 0
    total_masked: int = 0
    reduction_digest: str = ""

    @classmethod
    def empty(cls, recipe_rev: int = 1) -> "ShardReductionEnvelope":
        states = {z: ZoneAccumulatorState(zone_code=z) for z in VALID_ZONES}
        return cls(
            shard_ids=(),
            recipe_rev=recipe_rev,
            zone_states=states,
            zone_stats={},
            total_active=0,
            total_masked=0,
            reduction_digest="",
        )
