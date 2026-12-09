"""Public contracts for multi-mode numerical parity auditing and scaling probes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


class ParityCheckError(AssertionError):
    """Raised when strict numerical parity verification fails."""


@dataclass(frozen=True)
class ParityModeDelta:
    """Measured discrepancy between a test execution mode and full-batch reference."""

    mode_name: str
    max_abs_diff: float
    max_rel_diff: float
    digest_matched: bool
    param_vector_diff: float
    passed: bool


@dataclass(frozen=True)
class ParityAuditReport:
    """Aggregate report across single-item, micro-batch, shuffled, and padded parity runs."""

    passed: bool
    reference_digest: str
    total_active: int
    total_masked: int
    max_abs_diff: float
    max_rel_diff: float
    mode_results: Tuple[ParityModeDelta, ...]
    mismatch_details: Tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class BenchSamplePoint:
    """Single throughput and memory measurement for O(N) scaling verification."""

    item_count: int
    elapsed_ms: float
    items_per_sec: float
    peak_memory_kb: float
    active_count: int


@dataclass(frozen=True)
class ScalingBenchReport:
    """Multi-scale runtime and memory profile across increasing strip telemetry sizes."""

    points: Tuple[BenchSamplePoint, ...]
    elapsed_ratio_last_to_first: float
    size_ratio_last_to_first: float
    linear_scaling_ok: bool
    peak_memory_kb: float


@dataclass(frozen=True)
class ScaleBudgetReport:
    """Fourfold-point budget verdict: scaled run must stay within time/memory factor caps."""

    base_items: int
    scaled_items: int
    scale: float
    base_elapsed_ms: float
    scaled_elapsed_ms: float
    time_ratio: float
    time_limit_factor: float
    base_peak_memory_kb: float
    scaled_peak_memory_kb: float
    memory_ratio: float
    memory_limit_factor: float
    within_time_budget: bool
    within_memory_budget: bool
    within_budget: bool
