"""Unit tests for M4 tension_accum_loop accumulation, clipping, and rollback."""

import math
import unittest

from anneal_zone_batch.furnace_strip_feed import StripTelemetrySample
from anneal_zone_batch.tension_accum_loop import (
    StaleAccumulatorRevisionError,
    TensionAccumLoopService,
    TensionLoopConfig,
    TensionLoopError,
    clip_gradient_vector,
)
from anneal_zone_batch.thermal_pad_filter import ThermalPadFilterService
from anneal_zone_batch.zone_heat_reducer import ZoneHeatReducerService


class TestTensionAccumLoop(unittest.TestCase):
    def setUp(self) -> None:
        self.pad = ThermalPadFilterService()
        self.reducer = ZoneHeatReducerService()
        self.loop = TensionAccumLoopService(TensionLoopConfig(), active_recipe_rev=1)

    def _make_samples(self, count: int = 9, recipe_rev: int = 1, flux_scale: float = 1.0) -> list[StripTelemetrySample]:
        zones = ("heating", "soaking", "slow_cool")
        return [
            StripTelemetrySample(
                coil_id="SC2611-004",
                pass_seq=0,
                zone_code=zones[i % 3],
                meter_pos_mm=(i + 1) * 100,
                sample_epoch_ms=1000 + i * 10,
                strip_temp_c=830.0 + i,
                heat_flux_kw_m2=40.0 * flux_scale + i,
                strip_tension_mpa=25.0 + 0.3 * i,
                residual_stress_mpa=2.0 + 0.2 * i,
                sample_weight=1.0,
                recipe_rev=recipe_rev,
            )
            for i in range(count)
        ]

    def test_clip_gradient_vector_prevents_overflow(self) -> None:
        clipped, norm, was_clipped = clip_gradient_vector((3e160, 4e160, 0.0, 0.0), max_norm=2.5)
        self.assertTrue(was_clipped)
        self.assertTrue(all(math.isfinite(x) for x in clipped))
        out_norm = math.sqrt(sum(x * x for x in clipped))
        self.assertAlmostEqual(out_norm, 2.5, places=10)
        self.assertTrue(math.isinf(norm) or norm > 2.5)

    def test_micro_batch_step_matches_full_batch_step(self) -> None:
        samples = self._make_samples(9)
        cond, _ = self.pad.condition_batch(samples)
        full_env = self.reducer.reduce_samples(cond, shard_id="full")

        loop_full = TensionAccumLoopService(TensionLoopConfig(), active_recipe_rev=1)
        state_full = loop_full.step_envelopes([full_env])

        micro_envs = [
            self.reducer.reduce_samples(cond[i : i + 3], shard_id=f"m-{i}")
            for i in range(0, len(cond), 3)
        ]
        loop_micro = TensionAccumLoopService(TensionLoopConfig(), active_recipe_rev=1)
        state_micro = loop_micro.step_envelopes(micro_envs)

        for a, b in zip(state_full.as_vector(), state_micro.as_vector()):
            self.assertAlmostEqual(a, b, places=12)

    def test_degenerate_empty_envelope_performs_noop(self) -> None:
        cond, _ = self.pad.condition_batch([])
        empty_env = self.reducer.reduce_samples(cond, shard_id="empty")
        before = self.loop.get_state(1)
        after = self.loop.step_envelopes([empty_env])
        self.assertEqual(before, after)

    def test_extreme_flux_triggers_gradient_clipping(self) -> None:
        huge = self._make_samples(6, flux_scale=1e6)
        cond, _ = self.pad.condition_batch(huge)
        env = self.reducer.reduce_samples(cond, shard_id="huge")
        updated = self.loop.step_envelopes([env])
        self.assertEqual(updated.clipped_steps, 1)
        self.assertTrue(all(math.isfinite(x) for x in updated.as_vector()))

    def test_rollback_isolates_and_retires_newer_revisions(self) -> None:
        s1 = self._make_samples(6, recipe_rev=1)
        c1, _ = self.pad.condition_batch(s1)
        self.loop.step_envelopes([self.reducer.reduce_samples(c1, recipe_rev=1)])

        s2 = self._make_samples(6, recipe_rev=2)
        c2, _ = self.pad.condition_batch(s2)
        self.loop.step_envelopes([self.reducer.reduce_samples(c2, recipe_rev=2)])

        target_rev, purged = self.loop.rollback_to_recipe(1)
        self.assertEqual(target_rev, 1)
        self.assertEqual(purged, (2,))
        with self.assertRaises(StaleAccumulatorRevisionError):
            self.loop.get_state(2)

    def test_invalid_config_raises_tension_loop_error(self) -> None:
        with self.assertRaises(TensionLoopError):
            TensionAccumLoopService(TensionLoopConfig(learning_rate=0.0))
        with self.assertRaises(TensionLoopError):
            TensionAccumLoopService(TensionLoopConfig(thermal_decay_rate=1.5))
