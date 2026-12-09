"""Unit tests for M7 anneal_parity_check numerical parity and O(N) scaling probe."""

import unittest

from anneal_zone_batch.anneal_parity_check import (
    AnnealParityCheckService,
    generate_coil_telemetry,
)


class TestAnnealParityCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.parity = AnnealParityCheckService()

    def test_multi_mode_parity_passes_single_micro_shuffled_and_padded(self) -> None:
        samples = generate_coil_telemetry(num_items=36, seed=42, recipe_rev=1, dummy_ratio=0.15)
        report = self.parity.verify_multi_mode_parity(samples, micro_batch_sizes=(1, 3, 8))
        self.assertTrue(report.passed, msg=f"mismatches: {report.mismatch_details}")
        self.assertLess(report.max_abs_diff, 1e-11)
        self.assertEqual(len(report.mode_results), 5)

    def test_parity_preserves_precision_under_1e9_temperature_offset(self) -> None:
        samples = generate_coil_telemetry(num_items=24, seed=77, recipe_rev=1, temp_offset_c=1e9)
        report = self.parity.verify_multi_mode_parity(samples, micro_batch_sizes=(1, 4))
        self.assertTrue(report.passed, msg=f"offset mismatches: {report.mismatch_details}")
        self.assertTrue(all(m.digest_matched for m in report.mode_results))

    def test_padded_dummy_strips_do_not_shift_active_counts_or_stats(self) -> None:
        clean = generate_coil_telemetry(num_items=18, seed=19, dummy_ratio=0.0)
        report = self.parity.verify_multi_mode_parity(clean, micro_batch_sizes=(1, 6))
        padded_mode = next(m for m in report.mode_results if m.mode_name.startswith("dummy_padded"))
        self.assertTrue(padded_mode.passed)
        self.assertTrue(padded_mode.digest_matched)
        self.assertLess(padded_mode.param_vector_diff, 1e-12)

    def test_all_dummy_batch_handles_empty_active_buckets_safely(self) -> None:
        all_dummy = generate_coil_telemetry(num_items=12, seed=5, dummy_ratio=1.0)
        report = self.parity.verify_multi_mode_parity(all_dummy, micro_batch_sizes=(1, 4))
        self.assertTrue(report.passed)
        self.assertEqual(report.total_active, 0)
        self.assertGreaterEqual(report.total_masked, 12)

    def test_scaling_bench_confirms_linear_complexity_and_bounded_memory(self) -> None:
        bench = self.parity.run_scaling_bench(sizes=(60, 180, 360))
        self.assertTrue(bench.linear_scaling_ok)
        self.assertEqual(len(bench.points), 3)
        self.assertGreater(bench.points[-1].items_per_sec, 100.0)
        self.assertLess(bench.peak_memory_kb, 4096.0)

    def test_generator_deterministic_across_repeated_calls(self) -> None:
        a = generate_coil_telemetry(num_items=15, seed=123)
        b = generate_coil_telemetry(num_items=15, seed=123)
        self.assertEqual(a, b)
