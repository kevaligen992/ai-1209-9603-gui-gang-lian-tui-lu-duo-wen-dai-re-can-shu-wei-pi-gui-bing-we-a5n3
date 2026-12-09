"""Unit tests for M3 zone_heat_reducer permutation invariance and retraction."""

import random
import unittest

from anneal_zone_batch.furnace_strip_feed import StripTelemetrySample
from anneal_zone_batch.thermal_pad_filter import ThermalPadFilterService
from anneal_zone_batch.zone_heat_reducer import ZoneHeatReducerService, ZoneReductionError


class TestZoneHeatReducer(unittest.TestCase):
    def setUp(self) -> None:
        self.pad = ThermalPadFilterService()
        self.reducer = ZoneHeatReducerService()

    def _build_samples(self, count: int = 18, offset_c: float = 0.0) -> list[StripTelemetrySample]:
        zones = ("heating", "soaking", "slow_cool")
        rng = random.Random(313)
        items = []
        for idx in range(count):
            zone = zones[idx % 3]
            items.append(
                StripTelemetrySample(
                    coil_id="SC2611-003",
                    pass_seq=idx // 6,
                    zone_code=zone,
                    meter_pos_mm=(idx + 1) * 100,
                    sample_epoch_ms=2000 + idx * 50,
                    strip_temp_c=offset_c + 800.0 + (idx % 5) * 2.5 + rng.uniform(-0.3, 0.3),
                    heat_flux_kw_m2=20.0 + idx * 0.7,
                    strip_tension_mpa=24.0 + (idx % 3) * 0.5,
                    residual_stress_mpa=1.5 - (idx % 4) * 0.4,
                    sample_weight=0.5 + (idx % 3) * 0.4,
                    is_dummy_gap=(idx % 7 == 0),
                    recipe_rev=1,
                )
            )
        return items

    def test_permutation_invariance_across_shuffles(self) -> None:
        raw = self._build_samples(18)
        cond_a, _ = self.pad.condition_batch(raw)
        env_a = self.reducer.reduce_samples(cond_a, shard_id="full")

        shuffled = list(raw)
        random.Random(99).shuffle(shuffled)
        cond_b, _ = self.pad.condition_batch(shuffled)
        env_b = self.reducer.reduce_samples(cond_b, shard_id="shuffled")

        self.assertEqual(env_a.reduction_digest, env_b.reduction_digest)
        for zone in ("heating", "soaking", "slow_cool"):
            self.assertAlmostEqual(
                env_a.zone_stats[zone].temp_variance_c2,
                env_b.zone_stats[zone].temp_variance_c2,
                places=12,
            )

    def test_multi_shard_merge_matches_full_batch(self) -> None:
        raw = self._build_samples(18)
        cond, _ = self.pad.condition_batch(raw)
        full_env = self.reducer.reduce_samples(cond, shard_id="full")

        shard1 = self.reducer.reduce_samples(cond[:5], shard_id="s1")
        shard2 = self.reducer.reduce_samples(cond[5:11], shard_id="s2")
        shard3 = self.reducer.reduce_samples(cond[11:], shard_id="s3")

        merged_fwd = self.reducer.merge_envelopes([shard1, shard2, shard3])
        merged_rev = self.reducer.merge_envelopes([shard3, shard1, shard2])

        self.assertEqual(full_env.reduction_digest, merged_fwd.reduction_digest)
        self.assertEqual(full_env.reduction_digest, merged_rev.reduction_digest)
        self.assertAlmostEqual(
            full_env.zone_stats["heating"].mean_flux_kw_m2,
            merged_rev.zone_stats["heating"].mean_flux_kw_m2,
            places=12,
        )

    def test_retract_envelope_recovers_exact_remaining_stats(self) -> None:
        raw = self._build_samples(15)
        cond, _ = self.pad.condition_batch(raw)
        part_keep = cond[:9]
        part_drop = cond[9:]

        env_keep = self.reducer.reduce_samples(part_keep, shard_id="keep")
        env_drop = self.reducer.reduce_samples(part_drop, shard_id="drop")
        merged = self.reducer.merge_envelopes([env_keep, env_drop])
        retracted = self.reducer.retract_envelope(merged, env_drop)

        self.assertEqual(retracted.reduction_digest, env_keep.reduction_digest)
        for zone in ("heating", "soaking", "slow_cool"):
            self.assertAlmostEqual(
                retracted.zone_stats[zone].mean_temp_c,
                env_keep.zone_stats[zone].mean_temp_c,
                places=12,
            )
            self.assertAlmostEqual(
                retracted.zone_stats[zone].temp_variance_c2,
                env_keep.zone_stats[zone].temp_variance_c2,
                places=12,
            )

    def test_large_offset_variance_stability_in_reducer(self) -> None:
        raw = self._build_samples(12, offset_c=1e9)
        cond, _ = self.pad.condition_batch(raw)
        full_env = self.reducer.reduce_samples(cond, shard_id="full")
        s1 = self.reducer.reduce_samples(cond[:4], shard_id="s1")
        s2 = self.reducer.reduce_samples(cond[4:], shard_id="s2")
        merged = self.reducer.merge_envelopes([s2, s1])
        self.assertEqual(full_env.reduction_digest, merged.reduction_digest)
        self.assertGreater(merged.zone_stats["heating"].temp_variance_c2, 0.0)

    def test_dummy_slots_contribute_zero_to_reduction(self) -> None:
        raw = self._build_samples(12)
        active_only = [s for s in raw if not s.is_dummy_gap]
        c_all, _ = self.pad.condition_batch(raw)
        c_act, _ = self.pad.condition_batch(active_only)
        e_all = self.reducer.reduce_samples(c_all)
        e_act = self.reducer.reduce_samples(c_act)
        self.assertEqual(e_all.reduction_digest, e_act.reduction_digest)
        self.assertEqual(e_all.total_active, e_act.total_active)
        self.assertGreater(e_all.total_masked, 0)

    def test_retract_exceeding_accumulated_weight_raises(self) -> None:
        raw = self._build_samples(6)
        cond, _ = self.pad.condition_batch(raw)
        small_env = self.reducer.reduce_samples(cond[:2], shard_id="small")
        big_env = self.reducer.reduce_samples(cond, shard_id="big")
        with self.assertRaises(ZoneReductionError):
            self.reducer.retract_envelope(small_env, big_env)
