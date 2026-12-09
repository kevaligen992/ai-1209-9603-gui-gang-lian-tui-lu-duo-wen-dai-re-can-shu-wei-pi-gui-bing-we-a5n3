"""Telemetry intake, future-window gating, dummy-gap marking, and micro-batch slicing."""

from __future__ import annotations

import hashlib
import math
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from .contracts import (
    DEFAULT_DUMMY_SENTINEL,
    VALID_ZONES,
    FutureWindowLeakError,
    IntakeBatchReport,
    IntakePolicy,
    MicroBatchSlice,
    StripFeedError,
    StripTelemetrySample,
)


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def parse_telemetry_record(raw: Mapping[str, object]) -> StripTelemetrySample:
    """Validate and coerce a raw mapping into a typed StripTelemetrySample."""
    coil_id = str(raw.get("coil_id", "")).strip()
    if not coil_id:
        raise StripFeedError("coil_id must be a non-empty string")
    zone_code = str(raw.get("zone_code", "")).strip()
    if zone_code not in VALID_ZONES:
        raise StripFeedError(f"unsupported furnace zone_code: {zone_code!r}")

    pass_seq = int(raw.get("pass_seq", 0))
    meter_pos_mm = int(raw.get("meter_pos_mm", 0))
    sample_epoch_ms = int(raw.get("sample_epoch_ms", 0))
    recipe_rev = int(raw.get("recipe_rev", 1))
    if pass_seq < 0 or meter_pos_mm < 0 or sample_epoch_ms < 0 or recipe_rev < 1:
        raise StripFeedError("pass_seq, meter_pos_mm, sample_epoch_ms must be >= 0 and recipe_rev >= 1")

    strip_temp_c = float(raw.get("strip_temp_c", DEFAULT_DUMMY_SENTINEL))
    heat_flux_kw_m2 = float(raw.get("heat_flux_kw_m2", 0.0))
    strip_tension_mpa = float(raw.get("strip_tension_mpa", 0.0))
    residual_stress_mpa = float(raw.get("residual_stress_mpa", 0.0))
    sample_weight = float(raw.get("sample_weight", 1.0))
    if sample_weight < 0.0 or not math.isfinite(sample_weight):
        sample_weight = 0.0

    is_dummy_gap = bool(raw.get("is_dummy_gap", False))
    sensor_tag = str(raw.get("sensor_tag", "tc-primary")).strip() or "tc-primary"
    return StripTelemetrySample(
        coil_id=coil_id,
        pass_seq=pass_seq,
        zone_code=zone_code,
        meter_pos_mm=meter_pos_mm,
        sample_epoch_ms=sample_epoch_ms,
        strip_temp_c=strip_temp_c,
        heat_flux_kw_m2=heat_flux_kw_m2,
        strip_tension_mpa=strip_tension_mpa,
        residual_stress_mpa=residual_stress_mpa,
        sample_weight=sample_weight,
        is_dummy_gap=is_dummy_gap,
        recipe_rev=recipe_rev,
        sensor_tag=sensor_tag,
    )


def classify_dummy_gap(
    sample: StripTelemetrySample,
    dummy_sentinel_c: float = DEFAULT_DUMMY_SENTINEL,
) -> StripTelemetrySample:
    """Mark weld-gap sentinels, non-finite readings, or zero-weight slots as dummy gaps."""
    has_non_finite = not (
        _is_finite_number(sample.strip_temp_c)
        and _is_finite_number(sample.heat_flux_kw_m2)
        and _is_finite_number(sample.strip_tension_mpa)
        and _is_finite_number(sample.residual_stress_mpa)
    )
    is_sentinel = _is_finite_number(sample.strip_temp_c) and sample.strip_temp_c <= dummy_sentinel_c + 1e-6
    is_zero_weight = not _is_finite_number(sample.sample_weight) or sample.sample_weight <= 0.0
    marked_dummy = sample.is_dummy_gap or has_non_finite or is_sentinel or is_zero_weight
    if not marked_dummy:
        return sample
    return StripTelemetrySample(
        coil_id=sample.coil_id,
        pass_seq=sample.pass_seq,
        zone_code=sample.zone_code,
        meter_pos_mm=sample.meter_pos_mm,
        sample_epoch_ms=sample.sample_epoch_ms,
        strip_temp_c=0.0 if has_non_finite else sample.strip_temp_c,
        heat_flux_kw_m2=0.0 if has_non_finite else sample.heat_flux_kw_m2,
        strip_tension_mpa=0.0 if has_non_finite else sample.strip_tension_mpa,
        residual_stress_mpa=0.0 if has_non_finite else sample.residual_stress_mpa,
        sample_weight=0.0,
        is_dummy_gap=True,
        recipe_rev=sample.recipe_rev,
        sensor_tag=sample.sensor_tag,
    )


def _compute_slice_digest(samples: Sequence[StripTelemetrySample]) -> str:
    hasher = hashlib.sha256()
    for item in samples:
        line = (
            f"{item.coil_id}|{item.pass_seq}|{item.zone_code}|{item.meter_pos_mm}|"
            f"{item.sample_epoch_ms}|{item.is_dummy_gap}|{item.recipe_rev}|"
            f"{item.strip_temp_c:.12g}|{item.heat_flux_kw_m2:.12g}|"
            f"{item.strip_tension_mpa:.12g}|{item.residual_stress_mpa:.12g}|{item.sample_weight:.12g}\n"
        )
        hasher.update(line.encode("utf-8"))
    return hasher.hexdigest()[:16]


class FurnaceStripFeedService:
    """Canonical intake coordinator for continuous annealing zone telemetry."""

    def __init__(self, default_policy: IntakePolicy | None = None) -> None:
        self._policy = default_policy or IntakePolicy()

    @property
    def policy(self) -> IntakePolicy:
        return self._policy

    def ingest_and_slice(
        self,
        records: Iterable[StripTelemetrySample | Mapping[str, object]],
        policy: IntakePolicy | None = None,
        shard_prefix: str = "cal-shard",
    ) -> IntakeBatchReport:
        """Normalize raw records, enforce future-window cutoff, sort canonically, and slice."""
        active_policy = policy or self._policy
        if active_policy.micro_batch_size < 1:
            raise StripFeedError("micro_batch_size must be >= 1")

        admitted: List[StripTelemetrySample] = []
        rejected_future = 0
        reasons: List[str] = []

        for raw in records:
            sample = raw if isinstance(raw, StripTelemetrySample) else parse_telemetry_record(raw)
            if active_policy.cutoff_epoch_ms is not None and sample.sample_epoch_ms > active_policy.cutoff_epoch_ms:
                rejected_future += 1
                if active_policy.strict_future_guard:
                    raise FutureWindowLeakError(
                        f"sample {sample.coil_id}@{sample.meter_pos_mm}ms={sample.sample_epoch_ms} "
                        f"exceeds cutoff {active_policy.cutoff_epoch_ms}"
                    )
                reasons.append(f"future_epoch:{sample.coil_id}:{sample.meter_pos_mm}")
                continue
            if active_policy.max_pass_seq is not None and sample.pass_seq > active_policy.max_pass_seq:
                rejected_future += 1
                if active_policy.strict_future_guard:
                    raise FutureWindowLeakError(
                        f"sample pass_seq={sample.pass_seq} exceeds max_pass_seq={active_policy.max_pass_seq}"
                    )
                reasons.append(f"future_pass:{sample.coil_id}:{sample.pass_seq}")
                continue
            admitted.append(classify_dummy_gap(sample, active_policy.dummy_sentinel_c))

        admitted.sort(key=lambda s: (s.coord().sort_key(), s.sample_epoch_ms, s.recipe_rev))

        dropped_dups = 0
        if active_policy.deduplicate_coords and admitted:
            by_coord: Dict[Tuple[str, int, str, int], StripTelemetrySample] = {}
            for item in admitted:
                key = (item.coil_id, item.pass_seq, item.zone_code, item.meter_pos_mm)
                if key in by_coord:
                    dropped_dups += 1
                by_coord[key] = item
            admitted = sorted(by_coord.values(), key=lambda s: s.coord().sort_key())

        slices: List[MicroBatchSlice] = []
        step = active_policy.micro_batch_size
        total_dummy = 0
        for idx, start in enumerate(range(0, len(admitted), step)):
            chunk = tuple(admitted[start : start + step])
            dummy_cnt = sum(1 for item in chunk if item.is_dummy_gap)
            active_cnt = len(chunk) - dummy_cnt
            total_dummy += dummy_cnt
            recipe_rev = max((item.recipe_rev for item in chunk), default=1)
            slices.append(
                MicroBatchSlice(
                    slice_index=idx,
                    shard_id=f"{shard_prefix}-{idx:04d}",
                    recipe_rev=recipe_rev,
                    samples=chunk,
                    active_count=active_cnt,
                    dummy_gap_count=dummy_cnt,
                    rejected_future_count=rejected_future if idx == 0 else 0,
                    slice_digest=_compute_slice_digest(chunk),
                )
            )

        coil_ids = tuple(sorted({item.coil_id for item in admitted}))
        return IntakeBatchReport(
            coil_ids=coil_ids,
            slices=tuple(slices),
            total_admitted=len(admitted),
            total_dummy_gaps=total_dummy,
            rejected_future_count=rejected_future,
            duplicate_coords_dropped=dropped_dups,
            quarantined_reasons=tuple(reasons[:16]),
        )

    def append_dummy_weld_padding(
        self,
        samples: Sequence[StripTelemetrySample],
        pad_count: int,
        coil_id: str = "DUMMY-WELD",
    ) -> Tuple[StripTelemetrySample, ...]:
        """Inject explicit weld-gap dummy strip slots to test zero-contribution alignment."""
        if pad_count < 0:
            raise StripFeedError("pad_count must be >= 0")
        base_seq = max((item.pass_seq for item in samples), default=0)
        base_epoch = min((item.sample_epoch_ms for item in samples), default=1000)
        recipe_rev = max((item.recipe_rev for item in samples), default=1)
        padded = list(samples)
        for idx in range(pad_count):
            zone = VALID_ZONES[idx % len(VALID_ZONES)]
            padded.append(
                StripTelemetrySample(
                    coil_id=coil_id,
                    pass_seq=base_seq,
                    zone_code=zone,
                    meter_pos_mm=900000 + idx * 50,
                    sample_epoch_ms=base_epoch,
                    strip_temp_c=1e9 + idx * 12345.0,
                    heat_flux_kw_m2=1e8,
                    strip_tension_mpa=-5e7,
                    residual_stress_mpa=9e6,
                    sample_weight=0.0,
                    is_dummy_gap=True,
                    recipe_rev=recipe_rev,
                    sensor_tag="weld-gap-pad",
                )
            )
        return tuple(padded)
