"""Single/micro/full/shuffled/padded numerical parity checker and O(N) scaling probe."""

from __future__ import annotations

import gc
import math
import random
import time
import tracemalloc
from typing import Iterable, List, Sequence, Tuple

from anneal_zone_batch.furnace_strip_feed.contracts import IntakePolicy, StripTelemetrySample, VALID_ZONES
from anneal_zone_batch.furnace_strip_feed.service import FurnaceStripFeedService
from anneal_zone_batch.strip_bias_fence.service import StripBiasFenceService
from anneal_zone_batch.tension_accum_loop.contracts import TensionLoopConfig, TensionParameterState
from anneal_zone_batch.tension_accum_loop.service import TensionAccumLoopService
from anneal_zone_batch.thermal_pad_filter.service import ThermalPadFilterService
from anneal_zone_batch.zone_heat_reducer.contracts import ShardReductionEnvelope
from anneal_zone_batch.zone_heat_reducer.service import ZoneHeatReducerService

from .contracts import (
    BenchSamplePoint,
    ParityAuditReport,
    ParityModeDelta,
    ScaleBudgetReport,
    ScalingBenchReport,
)


def generate_coil_telemetry(
    num_items: int,
    seed: int = 42,
    recipe_rev: int = 1,
    dummy_ratio: float = 0.12,
    temp_offset_c: float = 0.0,
) -> Tuple[StripTelemetrySample, ...]:
    """Generate deterministic silicon steel multi-zone coil telemetry with dummy weld gaps."""
    rng = random.Random(seed)
    base_temps = {"heating": 818.0, "soaking": 851.0, "slow_cool": 612.0}
    base_flux = {"heating": 46.5, "soaking": 14.2, "slow_cool": -28.4}
    base_tension = {"heating": 28.2, "soaking": 19.4, "slow_cool": 24.1}
    samples: List[StripTelemetrySample] = []

    for idx in range(num_items):
        zone = VALID_ZONES[idx % len(VALID_ZONES)]
        coil_idx = idx // 18
        coil_id = f"SC2611-{coil_idx:03d}"
        is_gap = rng.random() < dummy_ratio
        if is_gap:
            samples.append(
                StripTelemetrySample(
                    coil_id=coil_id,
                    pass_seq=idx // 6,
                    zone_code=zone,
                    meter_pos_mm=(idx + 1) * 250,
                    sample_epoch_ms=1_700_000_000_000 + idx * 100,
                    strip_temp_c=-9999.0 if idx % 2 == 0 else 1e7,
                    heat_flux_kw_m2=99999.0,
                    strip_tension_mpa=-5000.0,
                    residual_stress_mpa=8888.0,
                    sample_weight=0.0 if idx % 3 != 0 else 1.5,
                    is_dummy_gap=True,
                    recipe_rev=recipe_rev,
                    sensor_tag="weld-gap",
                )
            )
        else:
            samples.append(
                StripTelemetrySample(
                    coil_id=coil_id,
                    pass_seq=idx // 6,
                    zone_code=zone,
                    meter_pos_mm=(idx + 1) * 250,
                    sample_epoch_ms=1_700_000_000_000 + idx * 100,
                    strip_temp_c=temp_offset_c + base_temps[zone] + rng.uniform(-6.5, 6.5),
                    heat_flux_kw_m2=base_flux[zone] + rng.uniform(-2.2, 2.2),
                    strip_tension_mpa=base_tension[zone] + rng.uniform(-1.1, 1.1),
                    residual_stress_mpa=rng.uniform(-4.0, 4.5),
                    sample_weight=rng.uniform(0.6, 1.8),
                    is_dummy_gap=False,
                    recipe_rev=recipe_rev,
                    sensor_tag="tc-primary",
                )
            )
    return tuple(samples)


def _compare_envelopes_and_params(
    ref_env: ShardReductionEnvelope,
    cand_env: ShardReductionEnvelope,
    ref_param: TensionParameterState,
    cand_param: TensionParameterState,
    mode_name: str,
    abs_tol: float,
    rel_tol: float,
) -> Tuple[ParityModeDelta, List[str]]:
    max_abs = 0.0
    max_rel = 0.0
    mismatches: List[str] = []

    for zone in VALID_ZONES:
        r_st = ref_env.zone_stats[zone]
        c_st = cand_env.zone_stats[zone]
        if r_st.active_count != c_st.active_count:
            mismatches.append(f"{mode_name}:{zone} active_count {c_st.active_count} != {r_st.active_count}")
        pairs = (
            ("total_weight", r_st.total_weight, c_st.total_weight),
            ("mean_temp_c", r_st.mean_temp_c, c_st.mean_temp_c),
            ("temp_variance_c2", r_st.temp_variance_c2, c_st.temp_variance_c2),
            ("mean_flux_kw_m2", r_st.mean_flux_kw_m2, c_st.mean_flux_kw_m2),
            ("flux_rms_kw_m2", r_st.flux_rms_kw_m2, c_st.flux_rms_kw_m2),
            ("mean_tension_mpa", r_st.mean_tension_mpa, c_st.mean_tension_mpa),
            ("mean_residual_stress_mpa", r_st.mean_residual_stress_mpa, c_st.mean_residual_stress_mpa),
        )
        for field_name, ref_v, cand_v in pairs:
            diff = abs(cand_v - ref_v)
            denom = max(abs(ref_v), abs(cand_v), 1e-18)
            rel = diff / denom
            max_abs = max(max_abs, diff)
            max_rel = max(max_rel, rel)
            if diff > abs_tol and rel > rel_tol:
                mismatches.append(
                    f"{mode_name}:{zone}.{field_name} diff={diff:.3e} rel={rel:.3e}"
                )

    v_ref = ref_param.as_vector()
    v_cand = cand_param.as_vector()
    p_diff = max((abs(a - b) for a, b in zip(v_ref, v_cand)), default=0.0)
    if p_diff > abs_tol:
        mismatches.append(f"{mode_name}:param_vector diff={p_diff:.3e}")

    digest_ok = ref_env.reduction_digest == cand_env.reduction_digest
    passed = len(mismatches) == 0 and digest_ok
    return (
        ParityModeDelta(
            mode_name=mode_name,
            max_abs_diff=max_abs,
            max_rel_diff=max_rel,
            digest_matched=digest_ok,
            param_vector_diff=p_diff,
            passed=passed,
        ),
        mismatches,
    )


class AnnealParityCheckService:
    """Verifies equivalence across batch sizes, orderings, padding, and scaling bounds."""

    def __init__(
        self,
        feed: FurnaceStripFeedService | None = None,
        pad_filter: ThermalPadFilterService | None = None,
        reducer: ZoneHeatReducerService | None = None,
    ) -> None:
        self._feed = feed or FurnaceStripFeedService()
        self._pad_filter = pad_filter or ThermalPadFilterService()
        self._reducer = reducer or ZoneHeatReducerService()

    def _run_pipeline(
        self,
        samples: Iterable[StripTelemetrySample],
        batch_size: int,
        recipe_rev: int = 1,
    ) -> Tuple[ShardReductionEnvelope, TensionParameterState]:
        policy = IntakePolicy(micro_batch_size=batch_size, deduplicate_coords=True)
        intake = self._feed.ingest_and_slice(samples, policy=policy)
        fence = StripBiasFenceService(active_recipe_rev=recipe_rev)
        envelopes: List[ShardReductionEnvelope] = []
        for sl in intake.slices:
            screened = fence.isolate_thermocouple_spikes(sl.samples, check_recipe_rev=False)
            conditioned, _ = self._pad_filter.condition_batch(screened.cleaned_samples)
            env = self._reducer.reduce_samples(conditioned, shard_id=sl.shard_id, recipe_rev=recipe_rev)
            envelopes.append(env)

        merged_env = self._reducer.merge_envelopes(envelopes)
        tension_loop = TensionAccumLoopService(config=TensionLoopConfig(), active_recipe_rev=recipe_rev)
        final_param = tension_loop.step_envelopes(envelopes)
        return merged_env, final_param

    def verify_multi_mode_parity(
        self,
        samples: Sequence[StripTelemetrySample],
        micro_batch_sizes: Sequence[int] = (1, 3, 8),
        abs_tol: float = 1e-11,
        rel_tol: float = 1e-10,
        seed: int = 17,
    ) -> ParityAuditReport:
        """Compare full-batch against single-item, micro-batches, shuffled, and padded streams."""
        sample_list = list(samples)
        recipe_rev = max((s.recipe_rev for s in sample_list), default=1)
        full_size = max(1, len(sample_list))
        ref_env, ref_param = self._run_pipeline(sample_list, batch_size=full_size, recipe_rev=recipe_rev)

        mode_results: List[ParityModeDelta] = []
        all_mismatches: List[str] = []

        for b_size in micro_batch_sizes:
            cand_env, cand_param = self._run_pipeline(sample_list, batch_size=b_size, recipe_rev=recipe_rev)
            delta, errs = _compare_envelopes_and_params(
                ref_env, cand_env, ref_param, cand_param, f"micro_batch_{b_size}", abs_tol, rel_tol
            )
            mode_results.append(delta)
            all_mismatches.extend(errs)

        rng = random.Random(seed)
        shuffled = list(sample_list)
        rng.shuffle(shuffled)
        shuf_env, shuf_param = self._run_pipeline(shuffled, batch_size=3, recipe_rev=recipe_rev)
        shuf_delta, shuf_errs = _compare_envelopes_and_params(
            ref_env, shuf_env, ref_param, shuf_param, "shuffled_micro_3", abs_tol, rel_tol
        )
        mode_results.append(shuf_delta)
        all_mismatches.extend(shuf_errs)

        padded = self._feed.append_dummy_weld_padding(sample_list, pad_count=max(4, len(sample_list) // 3))
        pad_env, pad_param = self._run_pipeline(padded, batch_size=4, recipe_rev=recipe_rev)
        pad_delta, pad_errs = _compare_envelopes_and_params(
            ref_env, pad_env, ref_param, pad_param, "dummy_padded_micro_4", abs_tol, rel_tol
        )
        mode_results.append(pad_delta)
        all_mismatches.extend(pad_errs)

        max_abs = max((m.max_abs_diff for m in mode_results), default=0.0)
        max_rel = max((m.max_rel_diff for m in mode_results), default=0.0)
        passed = all(m.passed for m in mode_results) and len(all_mismatches) == 0

        return ParityAuditReport(
            passed=passed,
            reference_digest=ref_env.reduction_digest,
            total_active=ref_env.total_active,
            total_masked=ref_env.total_masked,
            max_abs_diff=max_abs,
            max_rel_diff=max_rel,
            mode_results=tuple(mode_results),
            mismatch_details=tuple(all_mismatches),
        )

    def run_scaling_bench(self, sizes: Sequence[int] = (100, 400, 1200)) -> ScalingBenchReport:
        """Measure O(N) runtime scaling and peak memory across increasing telemetry counts."""
        points: List[BenchSamplePoint] = []
        max_peak_kb = 0.0

        for n in sizes:
            data = generate_coil_telemetry(n, seed=101 + n, recipe_rev=1)
            tracemalloc.start()
            t0 = time.perf_counter()
            env, _ = self._run_pipeline(data, batch_size=16, recipe_rev=1)
            elapsed_s = max(time.perf_counter() - t0, 1e-6)
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            peak_kb = peak_bytes / 1024.0
            max_peak_kb = max(max_peak_kb, peak_kb)
            points.append(
                BenchSamplePoint(
                    item_count=n,
                    elapsed_ms=round(elapsed_s * 1000.0, 3),
                    items_per_sec=round(n / elapsed_s, 1),
                    peak_memory_kb=round(peak_kb, 2),
                    active_count=env.total_active,
                )
            )

        first, last = points[0], points[-1]
        size_ratio = last.item_count / max(first.item_count, 1)
        time_ratio = last.elapsed_ms / max(first.elapsed_ms, 0.05)
        linear_ok = math.isfinite(time_ratio) and time_ratio <= size_ratio * 3.5 + 2.0

        return ScalingBenchReport(
            points=tuple(points),
            elapsed_ratio_last_to_first=round(time_ratio, 3),
            size_ratio_last_to_first=round(size_ratio, 3),
            linear_scaling_ok=linear_ok,
            peak_memory_kb=round(max_peak_kb, 2),
        )

    def compare_envelopes(
        self,
        ref_env: ShardReductionEnvelope,
        cand_env: ShardReductionEnvelope,
        abs_tol: float = 1e-11,
        rel_tol: float = 1e-10,
        mode_name: str = "candidate",
    ) -> dict:
        """Compare two reduction envelopes field-by-field and return a verdict dictionary."""
        max_abs = 0.0
        max_rel = 0.0
        mismatches: List[str] = []
        for zone in VALID_ZONES:
            r_st = ref_env.zone_stats[zone]
            c_st = cand_env.zone_stats[zone]
            if r_st.active_count != c_st.active_count:
                mismatches.append(
                    f"{mode_name}:{zone} active_count {c_st.active_count} != {r_st.active_count}"
                )
            pairs = (
                ("total_weight", r_st.total_weight, c_st.total_weight),
                ("mean_temp_c", r_st.mean_temp_c, c_st.mean_temp_c),
                ("temp_variance_c2", r_st.temp_variance_c2, c_st.temp_variance_c2),
                ("mean_flux_kw_m2", r_st.mean_flux_kw_m2, c_st.mean_flux_kw_m2),
                ("flux_rms_kw_m2", r_st.flux_rms_kw_m2, c_st.flux_rms_kw_m2),
                ("mean_tension_mpa", r_st.mean_tension_mpa, c_st.mean_tension_mpa),
                ("mean_residual_stress_mpa", r_st.mean_residual_stress_mpa, c_st.mean_residual_stress_mpa),
            )
            for field_name, ref_v, cand_v in pairs:
                diff = abs(cand_v - ref_v)
                denom = max(abs(ref_v), abs(cand_v), 1e-18)
                rel = diff / denom
                max_abs = max(max_abs, diff)
                max_rel = max(max_rel, rel)
                if diff > abs_tol and rel > rel_tol:
                    mismatches.append(
                        f"{mode_name}:{zone}.{field_name} diff={diff:.3e} rel={rel:.3e}"
                    )
        digest_matched = ref_env.reduction_digest == cand_env.reduction_digest
        return {
            "mode": mode_name,
            "max_abs_diff": max_abs,
            "max_rel_diff": max_rel,
            "digest_matched": digest_matched,
            "passed": not mismatches and digest_matched,
            "mismatches": mismatches,
        }

    def _reduce_shard_batch(
        self,
        batch: Sequence[StripTelemetrySample | dict],
        shard_prefix: str,
        micro_batch_size: int = 8,
        recipe_rev: int = 1,
    ) -> ShardReductionEnvelope:
        """Reduce one out-of-order coil batch through intake/fence/condition/reducer."""
        policy = IntakePolicy(micro_batch_size=micro_batch_size)
        intake = self._feed.ingest_and_slice(batch, policy=policy, shard_prefix=shard_prefix)
        fence = StripBiasFenceService(active_recipe_rev=recipe_rev)
        envelopes: List[ShardReductionEnvelope] = []
        for sl in intake.slices:
            screened = fence.isolate_thermocouple_spikes(sl.samples, check_recipe_rev=False)
            conditioned, _ = self._pad_filter.condition_batch(screened.cleaned_samples)
            envelopes.append(
                self._reducer.reduce_samples(conditioned, shard_id=sl.shard_id, recipe_rev=sl.recipe_rev)
            )
        return self._reducer.merge_envelopes(envelopes)

    @staticmethod
    def _record_recipe_rev(record: StripTelemetrySample | dict, default: int = 1) -> int:
        if isinstance(record, dict):
            return int(record.get("recipe_rev", default))
        return int(getattr(record, "recipe_rev", default))

    def verify_shard_batches_parity(
        self,
        shard_batches: Sequence[Sequence[StripTelemetrySample | dict]],
        full_records: Sequence[StripTelemetrySample | dict] | None = None,
        micro_batch_size: int = 8,
        abs_tol: float = 1e-11,
        rel_tol: float = 1e-10,
        seed: int = 17,
    ) -> dict:
        """Verify out-of-order coil batches merge to the same steady-state as one full-coil trial."""
        batches = [list(batch) for batch in shard_batches]
        all_records = list(full_records) if full_records is not None else [
            record for batch in batches for record in batch
        ]
        recipe_rev = max(
            (self._record_recipe_rev(record, 1) for record in all_records),
            default=1,
        )
        ref_env, _ref_param = self._run_pipeline(
            all_records, batch_size=max(1, len(all_records)), recipe_rev=recipe_rev
        )

        def merge_order(order: Sequence[int], label: str) -> ShardReductionEnvelope:
            batch_envs = [
                self._reduce_shard_batch(
                    batches[bi], shard_prefix=f"coil-batch-{label}-{bi}",
                    micro_batch_size=micro_batch_size, recipe_rev=recipe_rev,
                )
                for bi in order
            ]
            return self._reducer.merge_envelopes(batch_envs)

        ordered_env = merge_order(range(len(batches)), "ordered")
        rng = random.Random(seed)
        shuffled_order = list(range(len(batches)))
        rng.shuffle(shuffled_order)
        shuffled_env = merge_order(shuffled_order, "shuffled")

        ordered_cmp = self.compare_envelopes(ref_env, ordered_env, abs_tol, rel_tol, "batched_arrival")
        shuffled_cmp = self.compare_envelopes(ref_env, shuffled_env, abs_tol, rel_tol, "batched_shuffled")
        passed = bool(ordered_cmp["passed"] and shuffled_cmp["passed"])
        return {
            "passed": passed,
            "batch_count": len(batches),
            "shuffle_order": list(shuffled_order),
            "reference_digest": ref_env.reduction_digest,
            "ordered_digest": ordered_env.reduction_digest,
            "shuffled_digest": shuffled_env.reduction_digest,
            "ordered": ordered_cmp,
            "shuffled": shuffled_cmp,
            "max_abs_diff": max(ordered_cmp["max_abs_diff"], shuffled_cmp["max_abs_diff"]),
            "max_rel_diff": max(ordered_cmp["max_rel_diff"], shuffled_cmp["max_rel_diff"]),
            "mismatch_details": tuple(
                ordered_cmp["mismatches"] + shuffled_cmp["mismatches"]
            ),
        }

    def run_scale_budget(
        self,
        base_items: int = 200,
        scale: float = 4.0,
        time_limit_factor: float = 8.0,
        memory_limit_factor: float = 4.0,
        micro_batch_size: int = 16,
    ) -> ScaleBudgetReport:
        """Measure the 1x vs ``scale``-fold points budget against time/memory ratio caps."""
        base_n = max(1, int(base_items))
        scaled_n = max(base_n + 1, int(round(base_n * scale)))

        def _measure(n: int, seed_offset: int) -> Tuple[float, float, int]:
            data = generate_coil_telemetry(n, seed=2611 + seed_offset + n, recipe_rev=1)
            # Same-size untraced warm-up settles lazy allocator/GC state so the measured
            # window reports steady-state peak memory rather than first-run warm-up noise.
            self._run_pipeline(data, batch_size=micro_batch_size, recipe_rev=1)
            gc.collect()
            tracemalloc.start()
            t0 = time.perf_counter()
            env, _ = self._run_pipeline(data, batch_size=micro_batch_size, recipe_rev=1)
            elapsed_ms = max((time.perf_counter() - t0) * 1000.0, 1e-6)
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            gc.collect()
            return elapsed_ms, peak_bytes / 1024.0, env.total_active

        base_ms, base_kb, base_active = _measure(base_n, 0)
        scaled_ms, scaled_kb, scaled_active = _measure(scaled_n, 1000)
        time_ratio = scaled_ms / max(base_ms, 1e-6)
        memory_ratio = scaled_kb / max(base_kb, 1e-6)
        within_time = math.isfinite(time_ratio) and time_ratio <= float(time_limit_factor)
        within_memory = math.isfinite(memory_ratio) and memory_ratio <= float(memory_limit_factor)
        return ScaleBudgetReport(
            base_items=base_n,
            scaled_items=scaled_n,
            scale=float(scale),
            base_elapsed_ms=round(base_ms, 3),
            scaled_elapsed_ms=round(scaled_ms, 3),
            time_ratio=round(time_ratio, 3),
            time_limit_factor=float(time_limit_factor),
            base_peak_memory_kb=round(base_kb, 2),
            scaled_peak_memory_kb=round(scaled_kb, 2),
            memory_ratio=round(memory_ratio, 3),
            memory_limit_factor=float(memory_limit_factor),
            within_time_budget=within_time,
            within_memory_budget=within_memory,
            within_budget=within_time and within_memory,
        )
