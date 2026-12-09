"""Unit tests for M5 strip_bias_fence spike isolation, drift gating, and recipe fence."""

import unittest

from anneal_zone_batch.furnace_strip_feed import StripTelemetrySample
from anneal_zone_batch.strip_bias_fence import (
    BiasFencePolicy,
    CrossCoilDriftExceededError,
    StaleRecipeFenceError,
    StripBiasFenceService,
)
from anneal_zone_batch.thermal_pad_filter import ThermalPadFilterService
from anneal_zone_batch.zone_heat_reducer import ZoneHeatReducerService


class TestStripBiasFence(unittest.TestCase):
    def setUp(self) -> None:
        self.fence = StripBiasFenceService(BiasFencePolicy(), active_recipe_rev=1)
        self.pad = ThermalPadFilterService()
        self.reducer = ZoneHeatReducerService()

    def _sample(self, pos: int, temp_c: float, flux: float = 45.0, recipe_rev: int = 1, is_dummy: bool = False) -> StripTelemetrySample:
        return StripTelemetrySample(
            coil_id="SC2611-005",
            pass_seq=0,
            zone_code="heating",
            meter_pos_mm=pos,
            sample_epoch_ms=1000 + pos,
            strip_temp_c=temp_c,
            heat_flux_kw_m2=flux,
            strip_tension_mpa=28.0,
            residual_stress_mpa=1.0,
            sample_weight=0.0 if is_dummy else 1.0,
            is_dummy_gap=is_dummy,
            recipe_rev=recipe_rev,
        )

    def test_thermocouple_spike_isolated_via_mad_fence(self) -> None:
        samples = [
            self._sample(100, 820.0),
            self._sample(200, 821.0),
            self._sample(300, 819.5),
            self._sample(400, 1450.0, flux=210.0),
            self._sample(500, 820.5),
        ]
        report = self.fence.isolate_thermocouple_spikes(samples)
        self.assertEqual(len(report.isolated_samples), 1)
        self.assertEqual(report.isolated_coords[0].meter_pos_mm, 400)
        self.assertEqual(len(report.cleaned_samples), 4)

    def test_dummy_gap_not_treated_as_thermocouple_spike(self) -> None:
        samples = [
            self._sample(100, 820.0),
            self._sample(200, 821.0),
            self._sample(300, 820.5),
            self._sample(400, -9999.0, is_dummy=True),
        ]
        report = self.fence.isolate_thermocouple_spikes(samples)
        self.assertEqual(len(report.isolated_samples), 0)
        self.assertEqual(len(report.cleaned_samples), 4)

    def test_cross_coil_drift_gate_flags_excess_temperature_shift(self) -> None:
        base_samples = [self._sample(i * 100, 820.0) for i in range(1, 5)]
        c_base, _ = self.pad.condition_batch(base_samples)
        env_base = self.reducer.reduce_samples(c_base)
        self.fence.register_baseline("SC2611-BASE", env_base)

        hot_samples = [self._sample(i * 100, 860.0) for i in range(1, 5)]
        c_hot, _ = self.pad.condition_batch(hot_samples)
        env_hot = self.reducer.reduce_samples(c_hot)
        decision = self.fence.evaluate_drift(env_hot)
        self.assertFalse(decision.admitted)
        self.assertGreater(decision.max_temp_drift_c, 18.0)

    def test_strict_drift_mode_raises_exception(self) -> None:
        strict_fence = StripBiasFenceService(BiasFencePolicy(strict_drift_reject=True), active_recipe_rev=1)
        base_samples = [self._sample(i * 100, 820.0) for i in range(1, 4)]
        c_base, _ = self.pad.condition_batch(base_samples)
        strict_fence.register_baseline("SC2611-BASE", self.reducer.reduce_samples(c_base))

        drifted = [self._sample(i * 100, 855.0) for i in range(1, 4)]
        c_drifted, _ = self.pad.condition_batch(drifted)
        with self.assertRaises(CrossCoilDriftExceededError):
            strict_fence.evaluate_drift(self.reducer.reduce_samples(c_drifted))

    def test_stale_recipe_rev_blocked_after_promotion(self) -> None:
        self.fence.activate_recipe_rev(2)
        stale_samples = [self._sample(100, 820.0, recipe_rev=1)]
        with self.assertRaises(StaleRecipeFenceError):
            self.fence.isolate_thermocouple_spikes(stale_samples, check_recipe_rev=True)

    def test_rollback_fence_retires_newer_revisions_and_clears_baseline(self) -> None:
        self.fence.activate_recipe_rev(2)
        s2 = [self._sample(i * 100, 835.0, recipe_rev=2) for i in range(1, 4)]
        c2, _ = self.pad.condition_batch(s2)
        self.fence.register_baseline("SC2611-V2", self.reducer.reduce_samples(c2, recipe_rev=2))

        active_rev, retired = self.fence.rollback_fence(1)
        self.assertEqual(active_rev, 1)
        self.assertIn(2, retired)
        with self.assertRaises(StaleRecipeFenceError):
            self.fence.assert_active_recipe(2)
