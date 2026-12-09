"""Public contracts for thermocouple spike isolation, drift gating, and recipe fence."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

from anneal_zone_batch.furnace_strip_feed.contracts import CanonicalCoord, StripTelemetrySample


class BiasFenceError(ValueError):
    """Base error raised by strip bias and drift fencing checks."""


class StaleRecipeFenceError(BiasFenceError):
    """Raised when telemetry or commits arrive under a stale or rolled-back recipe revision."""


class CrossCoilDriftExceededError(BiasFenceError):
    """Raised in strict mode when cross-coil drift breaches thermal safety bounds."""


@dataclass(frozen=True)
class BiasFencePolicy:
    """Thresholds for thermocouple MAD spike isolation and cross-coil drift fencing."""

    spike_z_limit: float = 4.5
    min_mad_temp_c: float = 2.5
    min_mad_flux: float = 1.5
    cross_coil_drift_limit_c: float = 18.0
    stress_drift_limit_mpa: float = 15.0
    strict_drift_reject: bool = False


@dataclass(frozen=True)
class SpikeIsolationReport:
    """Result of per-zone thermocouple spike screening on raw strip telemetry."""

    cleaned_samples: Tuple[StripTelemetrySample, ...]
    isolated_samples: Tuple[StripTelemetrySample, ...]
    isolated_coords: Tuple[CanonicalCoord, ...]
    zone_medians_c: Dict[str, float]
    zone_mad_c: Dict[str, float]


@dataclass(frozen=True)
class CoilBaselineAnchor:
    """Steady-state thermal and stress baseline for cross-coil drift comparisons."""

    coil_id: str
    recipe_rev: int
    zone_mean_temp_c: Dict[str, float]
    zone_mean_stress_mpa: Dict[str, float]


@dataclass(frozen=True)
class DriftGateDecision:
    """Outcome of cross-coil drift and stale-recipe verification."""

    admitted: bool
    recipe_rev: int
    max_temp_drift_c: float
    max_stress_drift_mpa: float
    param_step_delta: float
    reasons: Tuple[str, ...] = field(default_factory=tuple)
