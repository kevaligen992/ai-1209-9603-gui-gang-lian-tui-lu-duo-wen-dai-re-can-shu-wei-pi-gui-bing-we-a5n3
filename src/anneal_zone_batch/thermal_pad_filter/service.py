"""Dummy-strip zero masking, shifted centralization, and extreme-scale thermal conditioning."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Dict, Iterable, List, Sequence, Tuple

from anneal_zone_batch.furnace_strip_feed.contracts import StripTelemetrySample, VALID_ZONES

from .contracts import (
    ConditionedSample,
    ThermalConditioningError,
    ThermalScalePolicy,
    ZoneConditionSummary,
)


def compute_scaled_l2_norm(values: Sequence[float]) -> Tuple[float, bool]:
    """Compute vector L2 norm without intermediate squaring overflow or underflow."""
    finite_vals = [abs(float(v)) for v in values if math.isfinite(float(v)) and float(v) != 0.0]
    if not finite_vals:
        return 0.0, False
    peak = max(finite_vals)
    guarded = peak >= 1e140 or peak <= 1e-140
    scaled_sq = 0.0
    for val in finite_vals:
        ratio = val / peak
        scaled_sq += ratio * ratio
    return peak * math.sqrt(scaled_sq), guarded


def _decimal_weighted_anchor(items: Sequence[StripTelemetrySample]) -> float:
    """Compute shifted weighted centroid in high precision to avoid large-offset cancellation."""
    active = [item for item in items if not item.is_dummy_gap and item.sample_weight > 0.0]
    if not active:
        return 0.0
    base = Decimal(str(active[0].strip_temp_c))
    with localcontext() as ctx:
        ctx.prec = 50
        w_sum = Decimal(0)
        delta_sum = Decimal(0)
        for item in active:
            w = Decimal(str(item.sample_weight))
            t = Decimal(str(item.strip_temp_c))
            w_sum += w
            delta_sum += w * (t - base)
        if w_sum <= Decimal(0):
            return 0.0
        centroid = base + (delta_sum / w_sum)
        return float(centroid)


def _scaled_weighted_std(
    deltas: Sequence[float],
    weights: Sequence[float],
    total_weight: float,
    min_weight: float,
) -> Tuple[float, bool, bool]:
    if total_weight <= min_weight or not deltas:
        return 0.0, True, False
    abs_deltas = [abs(d) for d in deltas if d != 0.0]
    if not abs_deltas:
        return 0.0, True, False
    peak = max(abs_deltas)
    guarded = peak >= 1e140 or peak <= 1e-140
    weighted_sq = 0.0
    for delta, weight in zip(deltas, weights):
        ratio = delta / peak
        weighted_sq += weight * (ratio * ratio)
    variance_scaled = weighted_sq / total_weight
    if variance_scaled <= 0.0 or not math.isfinite(variance_scaled):
        return 0.0, True, guarded
    return peak * math.sqrt(variance_scaled), False, guarded


class ThermalPadFilterService:
    """Applies strict zero-masking and shifted normalization across furnace zones."""

    def __init__(self, policy: ThermalScalePolicy | None = None) -> None:
        self._policy = policy or ThermalScalePolicy.default()
        for zone in VALID_ZONES:
            span = self._policy.zone_spans_c.get(zone, 1.0)
            if span <= 0.0 or not math.isfinite(span):
                raise ThermalConditioningError(f"zone span for {zone} must be finite and > 0")

    @property
    def policy(self) -> ThermalScalePolicy:
        return self._policy

    def condition_sample(
        self,
        sample: StripTelemetrySample,
        dynamic_anchors: Dict[str, float] | None = None,
    ) -> ConditionedSample:
        """Convert one telemetry sample into a zero-masked ConditionedSample."""
        is_masked = (
            sample.is_dummy_gap
            or sample.sample_weight <= 0.0
            or not math.isfinite(sample.sample_weight)
            or not math.isfinite(sample.strip_temp_c)
            or not math.isfinite(sample.heat_flux_kw_m2)
            or not math.isfinite(sample.strip_tension_mpa)
            or not math.isfinite(sample.residual_stress_mpa)
        )
        coord = sample.coord()
        if is_masked:
            return ConditionedSample(
                coord=coord,
                zone_code=sample.zone_code,
                recipe_rev=sample.recipe_rev,
                mask_flag=0,
                effective_weight=0.0,
                centered_temp_c=0.0,
                normalized_temp=0.0,
                heat_flux_kw_m2=0.0,
                strip_tension_mpa=0.0,
                residual_stress_mpa=0.0,
                raw_temp_c=0.0,
                anchor_used_c=0.0,
            )

        anchors = dynamic_anchors or self._policy.zone_anchors_c
        anchor_c = float(anchors.get(sample.zone_code, 0.0))
        span_c = float(self._policy.zone_spans_c.get(sample.zone_code, 1.0))
        if span_c <= self._policy.min_variance_floor:
            span_c = 1.0

        with localcontext() as ctx:
            ctx.prec = 50
            centered_dec = Decimal(str(sample.strip_temp_c)) - Decimal(str(anchor_c))
            centered_temp = float(centered_dec)
            norm_temp = float(centered_dec / Decimal(str(span_c)))

        return ConditionedSample(
            coord=coord,
            zone_code=sample.zone_code,
            recipe_rev=sample.recipe_rev,
            mask_flag=1,
            effective_weight=float(sample.sample_weight),
            centered_temp_c=centered_temp,
            normalized_temp=norm_temp,
            heat_flux_kw_m2=float(sample.heat_flux_kw_m2),
            strip_tension_mpa=float(sample.strip_tension_mpa),
            residual_stress_mpa=float(sample.residual_stress_mpa),
            raw_temp_c=float(sample.strip_temp_c),
            anchor_used_c=anchor_c,
        )

    def condition_batch(
        self,
        samples: Iterable[StripTelemetrySample],
        use_batch_centroid_anchor: bool = False,
    ) -> Tuple[Tuple[ConditionedSample, ...], Dict[str, ZoneConditionSummary]]:
        """Condition a collection of strip telemetry samples with per-zone stability stats."""
        sample_list = list(samples)
        by_zone_raw: Dict[str, List[StripTelemetrySample]] = {z: [] for z in VALID_ZONES}
        for sample in sample_list:
            by_zone_raw.setdefault(sample.zone_code, []).append(sample)

        anchors = dict(self._policy.zone_anchors_c)
        if use_batch_centroid_anchor:
            for zone, z_items in by_zone_raw.items():
                active_items = [s for s in z_items if not s.is_dummy_gap and s.sample_weight > 0.0]
                if active_items:
                    anchors[zone] = _decimal_weighted_anchor(active_items)

        conditioned: List[ConditionedSample] = []
        for sample in sample_list:
            conditioned.append(self.condition_sample(sample, dynamic_anchors=anchors))

        summaries: Dict[str, ZoneConditionSummary] = {}
        for zone in VALID_ZONES:
            z_cond = [c for c in conditioned if c.zone_code == zone]
            active_items = [c for c in z_cond if c.mask_flag == 1]
            masked_cnt = len(z_cond) - len(active_items)
            w_sum = sum(c.effective_weight for c in active_items)
            deltas = [c.centered_temp_c for c in active_items]
            weights = [c.effective_weight for c in active_items]
            std_val, degenerate, var_guarded = _scaled_weighted_std(
                deltas,
                weights,
                w_sum,
                self._policy.min_active_weight,
            )
            flux_vals = [c.heat_flux_kw_m2 for c in active_items]
            flux_norm, flux_guarded = compute_scaled_l2_norm(flux_vals)
            summaries[zone] = ZoneConditionSummary(
                zone_code=zone,
                active_count=len(active_items),
                masked_count=masked_cnt,
                active_weight=w_sum,
                anchor_c=float(anchors.get(zone, 0.0)),
                scaled_temp_std=std_val,
                flux_l2_norm=flux_norm,
                degenerate_bucket=degenerate or len(active_items) == 0,
                overflow_guarded=var_guarded or flux_guarded,
            )

        return tuple(conditioned), summaries
