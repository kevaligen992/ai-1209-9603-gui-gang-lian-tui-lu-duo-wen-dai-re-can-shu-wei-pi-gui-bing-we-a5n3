"""Thermocouple spike isolation, cross-coil drift fencing, and stale recipe blocking."""

from __future__ import annotations

import math
from statistics import median
from typing import Dict, Iterable, List, Sequence, Tuple

from anneal_zone_batch.furnace_strip_feed.contracts import CanonicalCoord, StripTelemetrySample, VALID_ZONES
from anneal_zone_batch.tension_accum_loop.contracts import TensionParameterState
from anneal_zone_batch.zone_heat_reducer.contracts import ShardReductionEnvelope

from .contracts import (
    BiasFenceError,
    BiasFencePolicy,
    CoilBaselineAnchor,
    CrossCoilDriftExceededError,
    DriftGateDecision,
    SpikeIsolationReport,
    StaleRecipeFenceError,
)


def _robust_median_and_mad(values: Sequence[float], floor: float) -> Tuple[float, float]:
    if not values:
        return 0.0, floor
    med = float(median(values))
    abs_devs = [abs(float(v) - med) for v in values]
    raw_mad = float(median(abs_devs))
    scaled_mad = 1.4826 * raw_mad
    return med, max(scaled_mad, floor)


class StripBiasFenceService:
    """Enforces thermocouple spike screening, drift thresholds, and recipe version fences."""

    def __init__(self, policy: BiasFencePolicy | None = None, active_recipe_rev: int = 1) -> None:
        self._policy = policy or BiasFencePolicy()
        if self._policy.spike_z_limit <= 0.0:
            raise BiasFenceError("spike_z_limit must be > 0")
        self._active_recipe_rev = active_recipe_rev
        self._retired_revs: set[int] = set()
        self._rolled_back_revs: set[int] = set()
        self._baselines: Dict[int, CoilBaselineAnchor] = {}

    @property
    def policy(self) -> BiasFencePolicy:
        return self._policy

    @property
    def active_recipe_rev(self) -> int:
        return self._active_recipe_rev

    @property
    def retired_revs(self) -> Tuple[int, ...]:
        return tuple(sorted(self._retired_revs))

    @property
    def rolled_back_revs(self) -> Tuple[int, ...]:
        return tuple(sorted(self._rolled_back_revs))

    def mark_rolled_back(self, recipe_rev: int) -> None:
        """Record a revision as permanently rolled back (e.g. after WAL restart recovery)."""
        rev = int(recipe_rev)
        self._rolled_back_revs.add(rev)
        self._retired_revs.add(rev)

    def activate_recipe_rev(self, recipe_rev: int) -> None:
        if recipe_rev < 1:
            raise BiasFenceError("recipe_rev must be >= 1")
        if recipe_rev in self._rolled_back_revs:
            raise StaleRecipeFenceError(f"recipe_rev={recipe_rev} is rolled back and cannot be re-activated")
        if recipe_rev in self._retired_revs and recipe_rev != self._active_recipe_rev:
            raise StaleRecipeFenceError(f"recipe_rev={recipe_rev} is retired and cannot be re-activated directly")
        if recipe_rev > self._active_recipe_rev:
            for prev in range(self._active_recipe_rev, recipe_rev):
                self._retired_revs.add(prev)
        self._active_recipe_rev = recipe_rev

    def assert_active_recipe(self, recipe_rev: int) -> None:
        if recipe_rev in self._retired_revs or recipe_rev != self._active_recipe_rev:
            raise StaleRecipeFenceError(
                f"stale or mismatched recipe_rev={recipe_rev}; active_recipe_rev={self._active_recipe_rev}"
            )

    def assert_coil_recipe(
        self,
        recipe_rev: int,
        pinned_entry_rev: int | None = None,
    ) -> None:
        """Admit a revision for the global active line or for a coil pinned at furnace entry.

        A superseded entry revision remains usable for in-furnace coil supplementary reports;
        a revision that was explicitly rolled back is never admissible.
        """
        rev = int(recipe_rev)
        if rev == self._active_recipe_rev and rev not in self._rolled_back_revs:
            return
        if (
            pinned_entry_rev is not None
            and rev == int(pinned_entry_rev)
            and rev not in self._rolled_back_revs
        ):
            return
        raise StaleRecipeFenceError(
            f"stale or mismatched recipe_rev={rev}; active_recipe_rev={self._active_recipe_rev}"
            f"; pinned_entry_rev={pinned_entry_rev}"
        )

    def rollback_fence(self, target_recipe_rev: int) -> Tuple[int, Tuple[int, ...]]:
        """Block any revision newer than target_recipe_rev and purge stale baseline anchors."""
        if target_recipe_rev < 1:
            raise BiasFenceError("target_recipe_rev must be >= 1")
        invalidated = sorted(rev for rev in list(self._baselines.keys()) if rev > target_recipe_rev)
        for rev in invalidated:
            del self._baselines[rev]
        retired_now = list(invalidated)
        for rev in range(target_recipe_rev + 1, max(self._active_recipe_rev, target_recipe_rev) + 1):
            self._retired_revs.add(rev)
            self._rolled_back_revs.add(rev)
            if rev not in retired_now:
                retired_now.append(rev)
        self._retired_revs.discard(target_recipe_rev)
        self._rolled_back_revs.discard(target_recipe_rev)
        self._active_recipe_rev = target_recipe_rev
        return target_recipe_rev, tuple(sorted(set(retired_now)))

    def isolate_thermocouple_spikes(
        self,
        samples: Iterable[StripTelemetrySample],
        check_recipe_rev: bool = True,
        pinned_entry_rev: int | None = None,
    ) -> SpikeIsolationReport:
        """Screen active readings per zone using robust median/MAD and quarantine spike glitches."""
        sample_list = list(samples)
        if check_recipe_rev:
            for item in sample_list:
                if not item.is_dummy_gap:
                    self.assert_coil_recipe(item.recipe_rev, pinned_entry_rev)

        by_zone_temps: Dict[str, List[float]] = {z: [] for z in VALID_ZONES}
        by_zone_flux: Dict[str, List[float]] = {z: [] for z in VALID_ZONES}
        for item in sample_list:
            if not item.is_dummy_gap and item.sample_weight > 0.0:
                if math.isfinite(item.strip_temp_c):
                    by_zone_temps.setdefault(item.zone_code, []).append(item.strip_temp_c)
                if math.isfinite(item.heat_flux_kw_m2):
                    by_zone_flux.setdefault(item.zone_code, []).append(item.heat_flux_kw_m2)

        zone_meds: Dict[str, float] = {}
        zone_mads: Dict[str, float] = {}
        flux_meds: Dict[str, float] = {}
        flux_mads: Dict[str, float] = {}
        for zone in VALID_ZONES:
            t_med, t_mad = _robust_median_and_mad(by_zone_temps.get(zone, ()), self._policy.min_mad_temp_c)
            f_med, f_mad = _robust_median_and_mad(by_zone_flux.get(zone, ()), self._policy.min_mad_flux)
            zone_meds[zone] = t_med
            zone_mads[zone] = t_mad
            flux_meds[zone] = f_med
            flux_mads[zone] = f_mad

        cleaned: List[StripTelemetrySample] = []
        isolated: List[StripTelemetrySample] = []
        iso_coords: List[CanonicalCoord] = []

        for item in sample_list:
            if item.is_dummy_gap or item.sample_weight <= 0.0:
                cleaned.append(item)
                continue
            t_vals = by_zone_temps.get(item.zone_code, ())
            if len(t_vals) < 3:
                cleaned.append(item)
                continue
            z_temp = abs(item.strip_temp_c - zone_meds[item.zone_code]) / zone_mads[item.zone_code]
            z_flux = abs(item.heat_flux_kw_m2 - flux_meds[item.zone_code]) / flux_mads[item.zone_code]
            if z_temp > self._policy.spike_z_limit or z_flux > self._policy.spike_z_limit:
                isolated.append(item)
                iso_coords.append(item.coord())
            else:
                cleaned.append(item)

        return SpikeIsolationReport(
            cleaned_samples=tuple(cleaned),
            isolated_samples=tuple(isolated),
            isolated_coords=tuple(iso_coords),
            zone_medians_c=zone_meds,
            zone_mad_c=zone_mads,
        )

    def register_baseline(self, coil_id: str, envelope: ShardReductionEnvelope) -> CoilBaselineAnchor:
        """Record steady-state coil thermal/stress anchor for the active recipe revision."""
        self.assert_active_recipe(envelope.recipe_rev)
        temps = {
            z: st.mean_temp_c
            for z, st in envelope.zone_stats.items()
            if not st.degenerate
        }
        stresses = {
            z: st.mean_residual_stress_mpa
            for z, st in envelope.zone_stats.items()
            if not st.degenerate
        }
        anchor = CoilBaselineAnchor(
            coil_id=coil_id,
            recipe_rev=envelope.recipe_rev,
            zone_mean_temp_c=temps,
            zone_mean_stress_mpa=stresses,
        )
        self._baselines[envelope.recipe_rev] = anchor
        return anchor

    def evaluate_drift(
        self,
        envelope: ShardReductionEnvelope,
        prev_param_state: TensionParameterState | None = None,
        next_param_state: TensionParameterState | None = None,
        pinned_entry_rev: int | None = None,
    ) -> DriftGateDecision:
        """Validate recipe currency and cross-coil temperature/stress drift against baseline."""
        self.assert_coil_recipe(envelope.recipe_rev, pinned_entry_rev)
        baseline = self._baselines.get(envelope.recipe_rev)

        max_temp_drift = 0.0
        max_stress_drift = 0.0
        reasons: List[str] = []

        if baseline is not None:
            for zone, st in envelope.zone_stats.items():
                if st.degenerate:
                    continue
                if zone in baseline.zone_mean_temp_c:
                    t_drift = abs(st.mean_temp_c - baseline.zone_mean_temp_c[zone])
                    max_temp_drift = max(max_temp_drift, t_drift)
                if zone in baseline.zone_mean_stress_mpa:
                    s_drift = abs(st.mean_residual_stress_mpa - baseline.zone_mean_stress_mpa[zone])
                    max_stress_drift = max(max_stress_drift, s_drift)

        if max_temp_drift > self._policy.cross_coil_drift_limit_c:
            reasons.append(
                f"temp_drift={max_temp_drift:.3f}C > {self._policy.cross_coil_drift_limit_c:.3f}C"
            )
        if max_stress_drift > self._policy.stress_drift_limit_mpa:
            reasons.append(
                f"stress_drift={max_stress_drift:.3f}MPa > {self._policy.stress_drift_limit_mpa:.3f}MPa"
            )

        param_delta = 0.0
        if prev_param_state is not None and next_param_state is not None:
            v0 = prev_param_state.as_vector()
            v1 = next_param_state.as_vector()
            param_delta = math.sqrt(sum((b - a) ** 2 for a, b in zip(v0, v1)))

        admitted = len(reasons) == 0
        if not admitted and self._policy.strict_drift_reject:
            raise CrossCoilDriftExceededError("; ".join(reasons))

        return DriftGateDecision(
            admitted=admitted,
            recipe_rev=envelope.recipe_rev,
            max_temp_drift_c=max_temp_drift,
            max_stress_drift_mpa=max_stress_drift,
            param_step_delta=param_delta,
            reasons=tuple(reasons),
        )
