"""M7 public facade for numerical parity auditing and O(N) scaling verification."""

from .contracts import (
    BenchSamplePoint,
    ParityAuditReport,
    ParityCheckError,
    ParityModeDelta,
    ScaleBudgetReport,
    ScalingBenchReport,
)
from .service import AnnealParityCheckService, generate_coil_telemetry

__all__ = [
    "AnnealParityCheckService",
    "BenchSamplePoint",
    "ParityAuditReport",
    "ParityCheckError",
    "ParityModeDelta",
    "ScaleBudgetReport",
    "ScalingBenchReport",
    "generate_coil_telemetry",
]
