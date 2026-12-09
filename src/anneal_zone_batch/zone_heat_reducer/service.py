"""Deterministic cross-zone heat-flux reduction, associative shard merge, and retraction."""

from __future__ import annotations

import hashlib
import math
from decimal import Decimal, localcontext
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from anneal_zone_batch.furnace_strip_feed.contracts import VALID_ZONES
from anneal_zone_batch.thermal_pad_filter.contracts import ConditionedSample

from .contracts import (
    ShardReductionEnvelope,
    ZoneAccumulatorState,
    ZoneFeatureStats,
    ZoneReductionError,
)

_PREC = 60
_MIN_WEIGHT = Decimal("1e-18")
ENVELOPE_CODEC_FORMAT = "anneal-envelope/v1"


def serialize_envelope(envelope: ShardReductionEnvelope) -> Dict[str, Any]:
    """Serialize a reduction envelope (including Decimal moments) for WAL persistence."""
    zones_payload: Dict[str, Any] = {}
    stats_payload: Dict[str, Any] = {}
    for zone in VALID_ZONES:
        state = envelope.zone_states.get(zone)
        if state is None:
            continue
        zones_payload[zone] = {
            "active_count": state.active_count,
            "masked_count": state.masked_count,
            "weight_sum": str(state.weight_sum),
            "anchor_temp_c": str(state.anchor_temp_c),
            "temp_m1": str(state.temp_m1),
            "temp_m2": str(state.temp_m2),
            "flux_sum": str(state.flux_sum),
            "flux_sq_sum": str(state.flux_sq_sum),
            "tension_sum": str(state.tension_sum),
            "stress_sum": str(state.stress_sum),
            "has_anchor": state.has_anchor,
        }
        stat = envelope.zone_stats.get(zone)
        if stat is not None:
            stats_payload[zone] = {
                "zone_code": stat.zone_code,
                "active_count": stat.active_count,
                "masked_count": stat.masked_count,
                "total_weight": stat.total_weight,
                "mean_temp_c": stat.mean_temp_c,
                "temp_variance_c2": stat.temp_variance_c2,
                "mean_flux_kw_m2": stat.mean_flux_kw_m2,
                "flux_rms_kw_m2": stat.flux_rms_kw_m2,
                "mean_tension_mpa": stat.mean_tension_mpa,
                "mean_residual_stress_mpa": stat.mean_residual_stress_mpa,
                "degenerate": stat.degenerate,
            }
    return {
        "format": ENVELOPE_CODEC_FORMAT,
        "shard_ids": list(envelope.shard_ids),
        "recipe_rev": envelope.recipe_rev,
        "total_active": envelope.total_active,
        "total_masked": envelope.total_masked,
        "reduction_digest": envelope.reduction_digest,
        "zone_states": zones_payload,
        "zone_stats": stats_payload,
    }


def deserialize_envelope(payload: Mapping[str, Any]) -> ShardReductionEnvelope:
    """Rebuild a reduction envelope persisted by :func:`serialize_envelope`."""
    states: Dict[str, ZoneAccumulatorState] = {}
    for zone, raw in (payload.get("zone_states") or {}).items():
        states[zone] = ZoneAccumulatorState(
            zone_code=str(zone),
            active_count=int(raw.get("active_count", 0)),
            masked_count=int(raw.get("masked_count", 0)),
            weight_sum=Decimal(str(raw.get("weight_sum", "0"))),
            anchor_temp_c=Decimal(str(raw.get("anchor_temp_c", "0"))),
            temp_m1=Decimal(str(raw.get("temp_m1", "0"))),
            temp_m2=Decimal(str(raw.get("temp_m2", "0"))),
            flux_sum=Decimal(str(raw.get("flux_sum", "0"))),
            flux_sq_sum=Decimal(str(raw.get("flux_sq_sum", "0"))),
            tension_sum=Decimal(str(raw.get("tension_sum", "0"))),
            stress_sum=Decimal(str(raw.get("stress_sum", "0"))),
            has_anchor=bool(raw.get("has_anchor", False)),
        )
    stats: Dict[str, ZoneFeatureStats] = {}
    for zone, raw in (payload.get("zone_stats") or {}).items():
        stats[zone] = ZoneFeatureStats(
            zone_code=str(zone),
            active_count=int(raw.get("active_count", 0)),
            masked_count=int(raw.get("masked_count", 0)),
            total_weight=float(raw.get("total_weight", 0.0)),
            mean_temp_c=float(raw.get("mean_temp_c", 0.0)),
            temp_variance_c2=float(raw.get("temp_variance_c2", 0.0)),
            mean_flux_kw_m2=float(raw.get("mean_flux_kw_m2", 0.0)),
            flux_rms_kw_m2=float(raw.get("flux_rms_kw_m2", 0.0)),
            mean_tension_mpa=float(raw.get("mean_tension_mpa", 0.0)),
            mean_residual_stress_mpa=float(raw.get("mean_residual_stress_mpa", 0.0)),
            degenerate=bool(raw.get("degenerate", True)),
        )
    return ShardReductionEnvelope(
        shard_ids=tuple(payload.get("shard_ids") or ()),
        recipe_rev=int(payload.get("recipe_rev", 1)),
        zone_states=states,
        zone_stats=stats,
        total_active=int(payload.get("total_active", 0)),
        total_masked=int(payload.get("total_masked", 0)),
        reduction_digest=str(payload.get("reduction_digest", "")),
    )


def _shift_moments(state: ZoneAccumulatorState, target_anchor: Decimal) -> Tuple[Decimal, Decimal]:
    if not state.has_anchor or state.weight_sum <= Decimal(0):
        return Decimal(0), Decimal(0)
    if state.anchor_temp_c == target_anchor:
        return state.temp_m1, state.temp_m2
    with localcontext() as ctx:
        ctx.prec = _PREC
        shift = state.anchor_temp_c - target_anchor
        shifted_m1 = state.temp_m1 + state.weight_sum * shift
        shifted_m2 = state.temp_m2 + Decimal(2) * shift * state.temp_m1 + state.weight_sum * shift * shift
        return shifted_m1, shifted_m2


def _add_masked_count(state: ZoneAccumulatorState, extra_masked: int) -> ZoneAccumulatorState:
    return ZoneAccumulatorState(
        zone_code=state.zone_code,
        active_count=state.active_count,
        masked_count=state.masked_count + extra_masked,
        weight_sum=state.weight_sum,
        anchor_temp_c=state.anchor_temp_c,
        temp_m1=state.temp_m1,
        temp_m2=state.temp_m2,
        flux_sum=state.flux_sum,
        flux_sq_sum=state.flux_sq_sum,
        tension_sum=state.tension_sum,
        stress_sum=state.stress_sum,
        has_anchor=state.has_anchor,
    )


def merge_zone_states(left: ZoneAccumulatorState, right: ZoneAccumulatorState) -> ZoneAccumulatorState:
    """Associatively and commutatively combine two zone accumulator states."""
    if left.zone_code != right.zone_code:
        raise ZoneReductionError(f"cannot merge different zones: {left.zone_code} vs {right.zone_code}")
    if left.is_empty and right.is_empty:
        return ZoneAccumulatorState(
            zone_code=left.zone_code,
            active_count=0,
            masked_count=left.masked_count + right.masked_count,
        )
    if left.is_empty:
        return _add_masked_count(right, left.masked_count)
    if right.is_empty:
        return _add_masked_count(left, right.masked_count)

    target_anchor = min(left.anchor_temp_c, right.anchor_temp_c)
    with localcontext() as ctx:
        ctx.prec = _PREC
        lm1, lm2 = _shift_moments(left, target_anchor)
        rm1, rm2 = _shift_moments(right, target_anchor)
        return ZoneAccumulatorState(
            zone_code=left.zone_code,
            active_count=left.active_count + right.active_count,
            masked_count=left.masked_count + right.masked_count,
            weight_sum=left.weight_sum + right.weight_sum,
            anchor_temp_c=target_anchor,
            temp_m1=lm1 + rm1,
            temp_m2=lm2 + rm2,
            flux_sum=left.flux_sum + right.flux_sum,
            flux_sq_sum=left.flux_sq_sum + right.flux_sq_sum,
            tension_sum=left.tension_sum + right.tension_sum,
            stress_sum=left.stress_sum + right.stress_sum,
            has_anchor=True,
        )


def subtract_zone_state(total: ZoneAccumulatorState, delta: ZoneAccumulatorState) -> ZoneAccumulatorState:
    """Retract a previously merged shard state from a zone accumulator."""
    if total.zone_code != delta.zone_code:
        raise ZoneReductionError(f"zone mismatch on retraction: {total.zone_code} vs {delta.zone_code}")
    if delta.is_empty:
        return _add_masked_count(total, -min(total.masked_count, delta.masked_count))
    if total.active_count < delta.active_count or total.weight_sum + _MIN_WEIGHT < delta.weight_sum:
        raise ZoneReductionError("cannot retract shard exceeding current accumulated weight or count")

    rem_count = total.active_count - delta.active_count
    rem_masked = max(0, total.masked_count - delta.masked_count)
    with localcontext() as ctx:
        ctx.prec = _PREC
        rem_weight = total.weight_sum - delta.weight_sum
        if rem_count <= 0 or rem_weight <= _MIN_WEIGHT:
            return ZoneAccumulatorState(zone_code=total.zone_code, active_count=0, masked_count=rem_masked)
        dm1, dm2 = _shift_moments(delta, total.anchor_temp_c)
        return ZoneAccumulatorState(
            zone_code=total.zone_code,
            active_count=rem_count,
            masked_count=rem_masked,
            weight_sum=rem_weight,
            anchor_temp_c=total.anchor_temp_c,
            temp_m1=total.temp_m1 - dm1,
            temp_m2=max(Decimal(0), total.temp_m2 - dm2),
            flux_sum=total.flux_sum - delta.flux_sum,
            flux_sq_sum=max(Decimal(0), total.flux_sq_sum - delta.flux_sq_sum),
            tension_sum=total.tension_sum - delta.tension_sum,
            stress_sum=total.stress_sum - delta.stress_sum,
            has_anchor=True,
        )


def finalize_zone_stats(state: ZoneAccumulatorState) -> ZoneFeatureStats:
    """Project high-precision accumulator state into safe float statistics."""
    if state.is_empty or state.weight_sum <= _MIN_WEIGHT:
        return ZoneFeatureStats(
            zone_code=state.zone_code, active_count=0, masked_count=state.masked_count,
            total_weight=0.0, mean_temp_c=0.0, temp_variance_c2=0.0, mean_flux_kw_m2=0.0,
            flux_rms_kw_m2=0.0, mean_tension_mpa=0.0, mean_residual_stress_mpa=0.0, degenerate=True,
        )
    with localcontext() as ctx:
        ctx.prec = _PREC
        w = state.weight_sum
        rel_mean = state.temp_m1 / w
        mean_temp_dec = state.anchor_temp_c + rel_mean
        var_dec = max(Decimal(0), (state.temp_m2 / w) - (rel_mean * rel_mean))
        flux_ms_dec = max(Decimal(0), state.flux_sq_sum / w)

        def _f(val: Decimal) -> float:
            out = float(val)
            return out if math.isfinite(out) else 0.0

        return ZoneFeatureStats(
            zone_code=state.zone_code,
            active_count=state.active_count,
            masked_count=state.masked_count,
            total_weight=_f(w),
            mean_temp_c=_f(mean_temp_dec),
            temp_variance_c2=_f(var_dec),
            mean_flux_kw_m2=_f(state.flux_sum / w),
            flux_rms_kw_m2=_f(flux_ms_dec.sqrt()),
            mean_tension_mpa=_f(state.tension_sum / w),
            mean_residual_stress_mpa=_f(state.stress_sum / w),
            degenerate=False,
        )


def _envelope_digest(stats_map: Dict[str, ZoneFeatureStats]) -> str:
    hasher = hashlib.sha256()
    for zone in VALID_ZONES:
        st = stats_map[zone]
        line = (
            f"{zone}|{st.active_count}|{st.total_weight:.12g}|"
            f"{st.mean_temp_c:.12g}|{st.temp_variance_c2:.12g}|"
            f"{st.mean_flux_kw_m2:.12g}|{st.flux_rms_kw_m2:.12g}|"
            f"{st.mean_tension_mpa:.12g}|{st.mean_residual_stress_mpa:.12g}\n"
        )
        hasher.update(line.encode("utf-8"))
    return hasher.hexdigest()[:16]


class ZoneHeatReducerService:
    """Stateless reducer that guarantees permutation and batch-size invariance."""

    def reduce_samples(
        self,
        samples: Iterable[ConditionedSample],
        shard_id: str = "shard-0000",
        recipe_rev: int = 1,
    ) -> ShardReductionEnvelope:
        """Canonically sort conditioned samples and accumulate exact per-zone moments."""
        sorted_items = sorted(samples, key=lambda c: c.coord.sort_key())
        by_zone: Dict[str, List[ConditionedSample]] = {z: [] for z in VALID_ZONES}
        for item in sorted_items:
            by_zone.setdefault(item.zone_code, []).append(item)

        zone_states: Dict[str, ZoneAccumulatorState] = {}
        zone_stats: Dict[str, ZoneFeatureStats] = {}
        total_active = 0
        total_masked = 0

        for zone in VALID_ZONES:
            items = by_zone.get(zone, [])
            active = [item for item in items if item.mask_flag == 1 and item.effective_weight > 0.0]
            masked_cnt = len(items) - len(active)
            total_active += len(active)
            total_masked += masked_cnt

            if not active:
                state = ZoneAccumulatorState(zone_code=zone, active_count=0, masked_count=masked_cnt)
            else:
                with localcontext() as ctx:
                    ctx.prec = _PREC
                    anchor = min(Decimal(str(item.raw_temp_c)) for item in active)
                    w_sum = m1 = m2 = f_sum = f2_sum = t_sum = s_sum = Decimal(0)
                    for item in active:
                        w = Decimal(str(item.effective_weight))
                        dt = Decimal(str(item.raw_temp_c)) - anchor
                        flux = Decimal(str(item.heat_flux_kw_m2))
                        w_sum += w
                        m1 += w * dt
                        m2 += w * dt * dt
                        f_sum += w * flux
                        f2_sum += w * flux * flux
                        t_sum += w * Decimal(str(item.strip_tension_mpa))
                        s_sum += w * Decimal(str(item.residual_stress_mpa))
                    state = ZoneAccumulatorState(
                        zone_code=zone, active_count=len(active), masked_count=masked_cnt,
                        weight_sum=w_sum, anchor_temp_c=anchor, temp_m1=m1, temp_m2=m2,
                        flux_sum=f_sum, flux_sq_sum=f2_sum, tension_sum=t_sum, stress_sum=s_sum, has_anchor=True,
                    )
            zone_states[zone] = state
            zone_stats[zone] = finalize_zone_stats(state)

        return ShardReductionEnvelope(
            shard_ids=(shard_id,),
            recipe_rev=recipe_rev,
            zone_states=zone_states,
            zone_stats=zone_stats,
            total_active=total_active,
            total_masked=total_masked,
            reduction_digest=_envelope_digest(zone_stats),
        )

    def merge_envelopes(self, envelopes: Sequence[ShardReductionEnvelope]) -> ShardReductionEnvelope:
        """Merge multiple shard reduction envelopes in any order into an equivalent summary."""
        if not envelopes:
            return ShardReductionEnvelope.empty()
        merged_states: Dict[str, ZoneAccumulatorState] = {z: ZoneAccumulatorState(zone_code=z) for z in VALID_ZONES}
        shard_ids: List[str] = []
        max_recipe_rev = 1
        for env in envelopes:
            max_recipe_rev = max(max_recipe_rev, env.recipe_rev)
            shard_ids.extend(env.shard_ids)
            for zone in VALID_ZONES:
                if zone in env.zone_states:
                    merged_states[zone] = merge_zone_states(merged_states[zone], env.zone_states[zone])

        stats = {z: finalize_zone_stats(merged_states[z]) for z in VALID_ZONES}
        return ShardReductionEnvelope(
            shard_ids=tuple(sorted(set(shard_ids))),
            recipe_rev=max_recipe_rev,
            zone_states=merged_states,
            zone_stats=stats,
            total_active=sum(st.active_count for st in merged_states.values()),
            total_masked=sum(st.masked_count for st in merged_states.values()),
            reduction_digest=_envelope_digest(stats),
        )

    def retract_envelope(
        self,
        base: ShardReductionEnvelope,
        retracted: ShardReductionEnvelope,
    ) -> ShardReductionEnvelope:
        """Retract a previously merged shard envelope and recompute steady-state stats."""
        next_states = {
            zone: subtract_zone_state(
                base.zone_states.get(zone, ZoneAccumulatorState(zone_code=zone)),
                retracted.zone_states.get(zone, ZoneAccumulatorState(zone_code=zone)),
            )
            for zone in VALID_ZONES
        }
        stats = {z: finalize_zone_stats(next_states[z]) for z in VALID_ZONES}
        remaining_shards = tuple(s for s in base.shard_ids if s not in set(retracted.shard_ids))
        return ShardReductionEnvelope(
            shard_ids=remaining_shards,
            recipe_rev=base.recipe_rev,
            zone_states=next_states,
            zone_stats=stats,
            total_active=sum(st.active_count for st in next_states.values()),
            total_masked=sum(st.masked_count for st in next_states.values()),
            reduction_digest=_envelope_digest(stats),
        )
