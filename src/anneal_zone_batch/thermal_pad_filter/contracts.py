"""Public contracts for thermal padding masking and numerical conditioning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from anneal_zone_batch.furnace_strip_feed.contracts import CanonicalCoord, ZoneSegment


DEFAULT_ZONE_ANCHOR_C: Dict[str, float] = {
    ZoneSegment.HEATING.value: 820.0,
    ZoneSegment.SOAKING.value: 850.0,
    ZoneSegment.SLOW_COOL.value: 610.0,
}

DEFAULT_ZONE_SPAN_C: Dict[str, float] = {
    ZoneSegment.HEATING.value: 120.0,
    ZoneSegment.SOAKING.value: 60.0,
    ZoneSegment.SLOW_COOL.value: 95.0,
}


class ThermalConditioningError(ValueError):
    """Raised when thermal scaling policy parameters are invalid."""


@dataclass(frozen=True)
class ThermalScalePolicy:
    """Zone normalization anchors, spans, and degenerate-bucket safeguards."""

    zone_anchors_c: Dict[str, float]
    zone_spans_c: Dict[str, float]
    min_active_weight: float = 1e-12
    min_variance_floor: float = 1e-18
    extreme_scale_threshold: float = 1e140

    @classmethod
    def default(cls) -> "ThermalScalePolicy":
        return cls(
            zone_anchors_c=dict(DEFAULT_ZONE_ANCHOR_C),
            zone_spans_c=dict(DEFAULT_ZONE_SPAN_C),
        )


@dataclass(frozen=True)
class ConditionedSample:
    """Zero-masked and offset-centralized strip sample ready for reduction."""

    coord: CanonicalCoord
    zone_code: str
    recipe_rev: int
    mask_flag: int
    effective_weight: float
    centered_temp_c: float
    normalized_temp: float
    heat_flux_kw_m2: float
    strip_tension_mpa: float
    residual_stress_mpa: float
    raw_temp_c: float
    anchor_used_c: float


@dataclass(frozen=True)
class ZoneConditionSummary:
    """Per-zone conditioning telemetry and stability diagnostics."""

    zone_code: str
    active_count: int
    masked_count: int
    active_weight: float
    anchor_c: float
    scaled_temp_std: float
    flux_l2_norm: float
    degenerate_bucket: bool
    overflow_guarded: bool
