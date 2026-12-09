"""Unit tests for M2 thermal_pad_filter masking and extreme-scale conditioning."""

import math
import unittest

from anneal_zone_batch.furnace_strip_feed import StripTelemetrySample
from anneal_zone_batch.thermal_pad_filter import (
    ThermalConditioningError,
    ThermalPadFilterService,
    ThermalScalePolicy,
    compute_scaled_l2_norm,
)


class TestThermalPadFilter(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = ThermalPadFilterService()

    def _sample(
        self,
        pos: int,
        temp_c: float,
        flux: float = 40.0,
        weight: float = 1.0,
        is_dummy: bool = False,
        zone: str = "heating",
    ) -> StripTelemetrySample:
        return StripTelemetrySample(
            coil_id="SC2611-002",
            pass_seq=0,
            zone_code=zone,
            meter_pos_mm=pos,
            sample_epoch_ms=1000 + pos,
            strip_temp_c=temp_c,
            heat_flux_kw_m2=flux,
            strip_tension_mpa=25.0,
            residual_stress_mpa=1.0,
            sample_weight=weight,
            is_dummy_gap=is_dummy,
        )

    def test_invalid_zone_span_rejected(self) -> None:
        bad_policy = ThermalScalePolicy(
            zone_anchors_c={"heating": 820.0, "soaking": 850.0, "slow_cool": 610.0},
            zone_spans_c={"heating": 0.0, "soaking": 60.0, "slow_cool": 95.0},
        )
        with self.assertRaises(ThermalConditioningError):
            ThermalPadFilterService(bad_policy)

    def test_dummy_gap_zero_masking_ignores_huge_placeholder_values(self) -> None:
        samples = [
            self._sample(100, 820.0, flux=40.0, weight=1.0, is_dummy=False),
            self._sample(200, 1e12, flux=-1e9, weight=5.0, is_dummy=True),
            self._sample(300, 824.0, flux=44.0, weight=1.0, is_dummy=False),
        ]
        conditioned, summaries = self.svc.condition_batch(samples)
        self.assertEqual(conditioned[1].mask_flag, 0)
        self.assertEqual(conditioned[1].effective_weight, 0.0)
        self.assertEqual(conditioned[1].centered_temp_c, 0.0)
        self.assertEqual(conditioned[1].heat_flux_kw_m2, 0.0)
        self.assertEqual(summaries["heating"].active_count, 2)
        self.assertEqual(summaries["heating"].masked_count, 1)
        self.assertAlmostEqual(summaries["heating"].active_weight, 2.0, places=12)

    def test_large_offset_cancellation_precision_at_1e9(self) -> None:
        offset = 1e9
        samples = [
            self._sample(100, offset + 1.0, weight=1.0),
            self._sample(200, offset + 3.0, weight=1.0),
            self._sample(300, offset + 5.0, weight=1.0),
        ]
        _, summaries = self.svc.condition_batch(samples, use_batch_centroid_anchor=True)
        expected_std = math.sqrt(((-2.0) ** 2 + 0.0 + 2.0 ** 2) / 3.0)
        self.assertAlmostEqual(summaries["heating"].scaled_temp_std, expected_std, places=10)

    def test_extreme_scale_overflow_and_underflow_norm_protection(self) -> None:
        big_norm, big_guarded = compute_scaled_l2_norm([3e155, 4e155])
        self.assertTrue(big_guarded)
        self.assertTrue(math.isfinite(big_norm))
        self.assertAlmostEqual(big_norm / 1e155, 5.0, places=12)

        tiny_norm, tiny_guarded = compute_scaled_l2_norm([3e-160, 4e-160])
        self.assertTrue(tiny_guarded)
        self.assertGreater(tiny_norm, 0.0)
        self.assertAlmostEqual(tiny_norm / 1e-160, 5.0, places=12)

    def test_degenerate_zero_variance_and_empty_bucket_guard(self) -> None:
        identical = [
            self._sample(100, 825.0, zone="soaking"),
            self._sample(200, 825.0, zone="soaking"),
        ]
        _, summaries = self.svc.condition_batch(identical, use_batch_centroid_anchor=True)
        self.assertEqual(summaries["soaking"].scaled_temp_std, 0.0)
        self.assertTrue(summaries["soaking"].degenerate_bucket)
        self.assertTrue(summaries["slow_cool"].degenerate_bucket)
        self.assertEqual(summaries["slow_cool"].active_count, 0)

    def test_non_finite_readings_forced_to_masked_zero(self) -> None:
        bad = self._sample(100, 820.0, flux=float("inf"), weight=1.0)
        cond = self.svc.condition_sample(bad)
        self.assertEqual(cond.mask_flag, 0)
        self.assertEqual(cond.effective_weight, 0.0)
        self.assertEqual(cond.heat_flux_kw_m2, 0.0)
