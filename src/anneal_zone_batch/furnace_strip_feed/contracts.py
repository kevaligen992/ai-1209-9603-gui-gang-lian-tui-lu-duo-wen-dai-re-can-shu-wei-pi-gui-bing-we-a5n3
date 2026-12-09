"""Public data contracts for silicon steel furnace strip telemetry intake."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Tuple


class ZoneSegment(str, Enum):
    """Continuous annealing furnace thermal zones."""

    HEATING = "heating"
    SOAKING = "soaking"
    SLOW_COOL = "slow_cool"


VALID_ZONES: Tuple[str, ...] = tuple(zone.value for zone in ZoneSegment)
ZONE_ORDER_INDEX = {
    ZoneSegment.HEATING.value: 0,
    ZoneSegment.SOAKING.value: 1,
    ZoneSegment.SLOW_COOL.value: 2,
}

DEFAULT_DUMMY_SENTINEL = -9999.0


class StripFeedError(ValueError):
    """Raised when telemetry payload violates furnace intake schema rules."""


class FutureWindowLeakError(StripFeedError):
    """Raised when strict mode encounters post-cutoff future telemetry."""


@dataclass(frozen=True)
class CanonicalCoord:
    """Deterministic strip coordinate key for canonical ordering."""

    coil_id: str
    pass_seq: int
    zone_code: str
    meter_pos_mm: int

    def sort_key(self) -> Tuple[str, int, int, str, int]:
        zone_rank = ZONE_ORDER_INDEX.get(self.zone_code, 99)
        return (self.coil_id, self.pass_seq, zone_rank, self.zone_code, self.meter_pos_mm)


@dataclass(frozen=True)
class StripTelemetrySample:
    """Single longitudinal sensor reading along a silicon steel strip coil."""

    coil_id: str
    pass_seq: int
    zone_code: str
    meter_pos_mm: int
    sample_epoch_ms: int
    strip_temp_c: float
    heat_flux_kw_m2: float
    strip_tension_mpa: float
    residual_stress_mpa: float
    sample_weight: float = 1.0
    is_dummy_gap: bool = False
    recipe_rev: int = 1
    sensor_tag: str = "tc-primary"

    def coord(self) -> CanonicalCoord:
        return CanonicalCoord(
            coil_id=self.coil_id,
            pass_seq=self.pass_seq,
            zone_code=self.zone_code,
            meter_pos_mm=self.meter_pos_mm,
        )


@dataclass(frozen=True)
class IntakePolicy:
    """Window cutoff and weld-gap detection thresholds for strip intake."""

    cutoff_epoch_ms: int | None = None
    max_pass_seq: int | None = None
    dummy_sentinel_c: float = DEFAULT_DUMMY_SENTINEL
    strict_future_guard: bool = False
    micro_batch_size: int = 8
    deduplicate_coords: bool = True


@dataclass(frozen=True)
class MicroBatchSlice:
    """Bounded micro-batch slice produced from canonicalized strip telemetry."""

    slice_index: int
    shard_id: str
    recipe_rev: int
    samples: Tuple[StripTelemetrySample, ...]
    active_count: int
    dummy_gap_count: int
    rejected_future_count: int = 0
    slice_digest: str = ""


@dataclass(frozen=True)
class IntakeBatchReport:
    """Summary of an intake pass across one or more micro-batch slices."""

    coil_ids: Tuple[str, ...]
    slices: Tuple[MicroBatchSlice, ...]
    total_admitted: int
    total_dummy_gaps: int
    rejected_future_count: int
    duplicate_coords_dropped: int = 0
    quarantined_reasons: Tuple[str, ...] = field(default_factory=tuple)
