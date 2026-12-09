"""M1 public facade for silicon steel furnace strip intake and micro-batch slicing."""

from .contracts import (
    DEFAULT_DUMMY_SENTINEL,
    VALID_ZONES,
    ZONE_ORDER_INDEX,
    CanonicalCoord,
    FutureWindowLeakError,
    IntakeBatchReport,
    IntakePolicy,
    MicroBatchSlice,
    StripFeedError,
    StripTelemetrySample,
    ZoneSegment,
)
from .service import FurnaceStripFeedService, classify_dummy_gap, parse_telemetry_record

__all__ = [
    "CanonicalCoord",
    "DEFAULT_DUMMY_SENTINEL",
    "FurnaceStripFeedService",
    "FutureWindowLeakError",
    "IntakeBatchReport",
    "IntakePolicy",
    "MicroBatchSlice",
    "StripFeedError",
    "StripTelemetrySample",
    "VALID_ZONES",
    "ZONE_ORDER_INDEX",
    "ZoneSegment",
    "classify_dummy_gap",
    "parse_telemetry_record",
]
