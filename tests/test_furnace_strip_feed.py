"""Unit tests for M1 furnace_strip_feed telemetry intake and slicing."""

import unittest

from anneal_zone_batch.furnace_strip_feed import (
    FurnaceStripFeedService,
    FutureWindowLeakError,
    IntakePolicy,
    StripFeedError,
    StripTelemetrySample,
    classify_dummy_gap,
    parse_telemetry_record,
)


class TestFurnaceStripFeed(unittest.TestCase):
    def setUp(self) -> None:
        self.feed = FurnaceStripFeedService()

    def _raw(self, meter_pos_mm: int, zone: str = "heating", epoch_ms: int = 1000, pass_seq: int = 0) -> dict:
        return {
            "coil_id": "SC2611-001",
            "pass_seq": pass_seq,
            "zone_code": zone,
            "meter_pos_mm": meter_pos_mm,
            "sample_epoch_ms": epoch_ms,
            "strip_temp_c": 821.5,
            "heat_flux_kw_m2": 45.2,
            "strip_tension_mpa": 27.8,
            "residual_stress_mpa": 1.4,
            "sample_weight": 1.0,
            "recipe_rev": 1,
        }

    def test_parse_rejects_invalid_zone_and_negative_coords(self) -> None:
        bad_zone = self._raw(100, zone="quenching")
        with self.assertRaises(StripFeedError):
            parse_telemetry_record(bad_zone)
        bad_pos = self._raw(-10)
        with self.assertRaises(StripFeedError):
            parse_telemetry_record(bad_pos)

    def test_classify_dummy_gap_marks_sentinel_and_non_finite(self) -> None:
        sentinel_sample = parse_telemetry_record({**self._raw(200), "strip_temp_c": -9999.0})
        marked = classify_dummy_gap(sentinel_sample)
        self.assertTrue(marked.is_dummy_gap)
        self.assertEqual(marked.sample_weight, 0.0)

        nan_sample = StripTelemetrySample(
            coil_id="SC2611-001",
            pass_seq=0,
            zone_code="soaking",
            meter_pos_mm=300,
            sample_epoch_ms=1000,
            strip_temp_c=float("nan"),
            heat_flux_kw_m2=12.0,
            strip_tension_mpa=19.0,
            residual_stress_mpa=0.5,
            sample_weight=1.0,
        )
        marked_nan = classify_dummy_gap(nan_sample)
        self.assertTrue(marked_nan.is_dummy_gap)
        self.assertEqual(marked_nan.strip_temp_c, 0.0)
        self.assertEqual(marked_nan.sample_weight, 0.0)

    def test_canonical_sort_order_invariant_to_arrival_shuffle(self) -> None:
        records = [
            self._raw(500, zone="slow_cool"),
            self._raw(100, zone="soaking"),
            self._raw(250, zone="heating"),
            self._raw(100, zone="heating"),
        ]
        rep_a = self.feed.ingest_and_slice(records, policy=IntakePolicy(micro_batch_size=2))
        rep_b = self.feed.ingest_and_slice(list(reversed(records)), policy=IntakePolicy(micro_batch_size=2))
        coords_a = [s.coord().sort_key() for sl in rep_a.slices for s in sl.samples]
        coords_b = [s.coord().sort_key() for sl in rep_b.slices for s in sl.samples]
        self.assertEqual(coords_a, coords_b)
        self.assertEqual(rep_a.slices[0].slice_digest, rep_b.slices[0].slice_digest)

    def test_future_window_cutoff_filters_and_strict_mode_raises(self) -> None:
        records = [
            self._raw(100, epoch_ms=1000, pass_seq=0),
            self._raw(200, epoch_ms=1500, pass_seq=0),
            self._raw(300, epoch_ms=2500, pass_seq=0),
            self._raw(400, epoch_ms=1200, pass_seq=3),
        ]
        rep = self.feed.ingest_and_slice(
            records,
            policy=IntakePolicy(cutoff_epoch_ms=1500, max_pass_seq=1, strict_future_guard=False),
        )
        self.assertEqual(rep.total_admitted, 2)
        self.assertEqual(rep.rejected_future_count, 2)
        with self.assertRaises(FutureWindowLeakError):
            self.feed.ingest_and_slice(
                records,
                policy=IntakePolicy(cutoff_epoch_ms=1500, strict_future_guard=True),
            )

    def test_duplicate_coordinate_deduplication_and_micro_slicing(self) -> None:
        records = [
            self._raw(100, epoch_ms=1000),
            {**self._raw(100, epoch_ms=1050), "strip_temp_c": 823.0},
            self._raw(200, epoch_ms=1100),
            self._raw(300, epoch_ms=1200),
        ]
        rep = self.feed.ingest_and_slice(records, policy=IntakePolicy(micro_batch_size=2, deduplicate_coords=True))
        self.assertEqual(rep.total_admitted, 3)
        self.assertEqual(rep.duplicate_coords_dropped, 1)
        self.assertEqual(len(rep.slices), 2)
        self.assertEqual(rep.slices[0].samples[0].strip_temp_c, 823.0)

    def test_append_dummy_weld_padding_marks_zero_weight(self) -> None:
        base = [parse_telemetry_record(self._raw(100))]
        padded = self.feed.append_dummy_weld_padding(base, pad_count=3)
        self.assertEqual(len(padded), 4)
        self.assertEqual(sum(1 for item in padded if item.is_dummy_gap), 3)
        self.assertTrue(all(item.sample_weight == 0.0 for item in padded if item.is_dummy_gap))
