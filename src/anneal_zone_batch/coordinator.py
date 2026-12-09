"""End-to-end pipeline coordinator wiring M1-M7 and cross-module recipe rollbacks."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from anneal_zone_batch.anneal_parity_check.service import (
    AnnealParityCheckService,
    generate_coil_telemetry,
)
from anneal_zone_batch.coil_snapshot_wal.contracts import OptimisticLockConflict
from anneal_zone_batch.coil_snapshot_wal.service import CoilSnapshotWalStore
from anneal_zone_batch.furnace_strip_feed.contracts import IntakePolicy, StripTelemetrySample, VALID_ZONES
from anneal_zone_batch.furnace_strip_feed.service import FurnaceStripFeedService
from anneal_zone_batch.strip_bias_fence.contracts import BiasFencePolicy, StaleRecipeFenceError
from anneal_zone_batch.strip_bias_fence.service import StripBiasFenceService
from anneal_zone_batch.tension_accum_loop.contracts import TensionLoopConfig, TensionParameterState
from anneal_zone_batch.tension_accum_loop.service import TensionAccumLoopService
from anneal_zone_batch.thermal_pad_filter.contracts import ThermalScalePolicy
from anneal_zone_batch.thermal_pad_filter.service import ThermalPadFilterService
from anneal_zone_batch.zone_heat_reducer.contracts import ShardReductionEnvelope
from anneal_zone_batch.zone_heat_reducer.service import ZoneHeatReducerService


def load_default_settings(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load default furnace parameters from config/defaults.json when available."""
    candidate = Path(config_path) if config_path else Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    if candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))
    return {
        "default_micro_batch_size": 8,
        "dummy_gap_sentinel": -9999.0,
        "min_active_weight": 1e-12,
        "max_gradient_norm": 2.5,
        "thermal_decay_rate": 0.94,
        "step_learning_rate": 0.04,
        "spike_z_limit": 4.5,
        "cross_coil_drift_limit": 18.0,
        "parity_abs_tol": 1e-11,
        "parity_rel_tol": 1e-10,
        "default_recipe_rev": 1,
    }


def _envelope_to_dict(envelope: ShardReductionEnvelope) -> Dict[str, Any]:
    zones: Dict[str, Any] = {}
    for zone in VALID_ZONES:
        st = envelope.zone_stats.get(zone)
        if st is not None:
            zones[zone] = asdict(st)
    return {
        "shard_ids": list(envelope.shard_ids),
        "recipe_rev": envelope.recipe_rev,
        "total_active": envelope.total_active,
        "total_masked": envelope.total_masked,
        "reduction_digest": envelope.reduction_digest,
        "zones": zones,
    }


class AnnealBatchCoordinator:
    """Unified runtime orchestrator for annealing telemetry reduction, commits, and rollbacks."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        config_path: str | Path | None = None,
    ) -> None:
        self.settings = load_default_settings(config_path)
        self.wal_store = CoilSnapshotWalStore(db_path=db_path)
        active_recipe = self.wal_store.get_active_recipe()
        active_rev = active_recipe.recipe_rev

        self.feed = FurnaceStripFeedService(
            IntakePolicy(
                dummy_sentinel_c=float(self.settings.get("dummy_gap_sentinel", -9999.0)),
                micro_batch_size=int(self.settings.get("default_micro_batch_size", 8)),
            )
        )
        self.pad_filter = ThermalPadFilterService(ThermalScalePolicy.default())
        self.reducer = ZoneHeatReducerService()
        self.tension_loop = TensionAccumLoopService(
            config=TensionLoopConfig(
                learning_rate=float(self.settings.get("step_learning_rate", 0.04)),
                thermal_decay_rate=float(self.settings.get("thermal_decay_rate", 0.94)),
                max_gradient_norm=float(self.settings.get("max_gradient_norm", 2.5)),
            ),
            active_recipe_rev=active_rev,
        )
        self.bias_fence = StripBiasFenceService(
            policy=BiasFencePolicy(
                spike_z_limit=float(self.settings.get("spike_z_limit", 4.5)),
                cross_coil_drift_limit_c=float(self.settings.get("cross_coil_drift_limit", 18.0)),
            ),
            active_recipe_rev=active_rev,
        )
        self.parity = AnnealParityCheckService(self.feed, self.pad_filter, self.reducer)

    def close(self) -> None:
        self.wal_store.close()

    def status_summary(self) -> Dict[str, Any]:
        active = self.wal_store.get_active_recipe()
        param_state = self.tension_loop.get_state(active.recipe_rev)
        return {
            "status": "ok",
            "wal_journal_mode": self.wal_store.journal_mode,
            "active_recipe_rev": active.recipe_rev,
            "retired_revs": list(self.bias_fence.retired_revs),
            "param_step_count": param_state.step_count,
        }

    def reduce_records(
        self,
        records: Iterable[StripTelemetrySample | Mapping[str, object]],
        micro_batch_size: int | None = None,
        cutoff_epoch_ms: int | None = None,
        use_spike_fence: bool = True,
        check_recipe_rev: bool = False,
    ) -> Dict[str, Any]:
        """Ingest, mask, reduce, and summarize telemetry records into steady-state zone stats."""
        batch_sz = micro_batch_size or int(self.settings.get("default_micro_batch_size", 8))
        policy = IntakePolicy(
            cutoff_epoch_ms=cutoff_epoch_ms,
            dummy_sentinel_c=float(self.settings.get("dummy_gap_sentinel", -9999.0)),
            micro_batch_size=batch_sz,
        )
        intake = self.feed.ingest_and_slice(records, policy=policy)
        envelopes: List[ShardReductionEnvelope] = []
        isolated_total = 0
        for sl in intake.slices:
            samples_for_slice = sl.samples
            if use_spike_fence:
                spike_rep = self.bias_fence.isolate_thermocouple_spikes(
                    sl.samples, check_recipe_rev=check_recipe_rev
                )
                samples_for_slice = spike_rep.cleaned_samples
                isolated_total += len(spike_rep.isolated_samples)
            conditioned, _ = self.pad_filter.condition_batch(samples_for_slice)
            envelopes.append(
                self.reducer.reduce_samples(conditioned, shard_id=sl.shard_id, recipe_rev=sl.recipe_rev)
            )
        merged = self.reducer.merge_envelopes(envelopes)
        result = _envelope_to_dict(merged)
        result["slice_count"] = len(intake.slices)
        result["rejected_future_count"] = intake.rejected_future_count
        result["isolated_spike_count"] = isolated_total
        return result

    def commit_coil_batch(
        self,
        coil_id: str,
        shard_id: str,
        idempotency_key: str,
        expected_lock_rev: int,
        records: Iterable[StripTelemetrySample | Mapping[str, object]],
        cutoff_epoch_ms: int | None = None,
    ) -> Dict[str, Any]:
        """Process a coil shard through fence + reducer + accumulator and commit atomically to WAL."""
        policy = IntakePolicy(
            cutoff_epoch_ms=cutoff_epoch_ms,
            dummy_sentinel_c=float(self.settings.get("dummy_gap_sentinel", -9999.0)),
            micro_batch_size=int(self.settings.get("default_micro_batch_size", 8)),
        )
        intake = self.feed.ingest_and_slice(records, policy=policy, shard_prefix=shard_id)
        if not intake.slices:
            raise ValueError("no admitted telemetry slices to commit")

        envelopes: List[ShardReductionEnvelope] = []
        isolated_count = 0
        for sl in intake.slices:
            self.bias_fence.assert_active_recipe(sl.recipe_rev)
            spike_rep = self.bias_fence.isolate_thermocouple_spikes(sl.samples, check_recipe_rev=True)
            isolated_count += len(spike_rep.isolated_samples)
            conditioned, _ = self.pad_filter.condition_batch(spike_rep.cleaned_samples)
            envelopes.append(
                self.reducer.reduce_samples(conditioned, shard_id=sl.shard_id, recipe_rev=sl.recipe_rev)
            )

        merged = self.reducer.merge_envelopes(envelopes)
        prev_param = self.tension_loop.get_state(merged.recipe_rev)
        next_param = self.tension_loop.step_envelopes(envelopes)
        drift = self.bias_fence.evaluate_drift(merged, prev_param_state=prev_param, next_param_state=next_param)
        if not drift.admitted:
            self.tension_loop.set_state(prev_param)
            return {
                "committed": False,
                "coil_id": coil_id,
                "shard_id": shard_id,
                "drift_rejected": True,
                "reasons": list(drift.reasons),
            }

        receipt = self.wal_store.commit_coil_shard(
            coil_id=coil_id,
            shard_id=shard_id,
            idempotency_key=idempotency_key,
            expected_lock_rev=expected_lock_rev,
            param_state=next_param,
            reduction_digest=merged.reduction_digest,
        )
        if receipt.deduplicated:
            self.tension_loop.set_state(prev_param)
        return {
            "committed": True,
            "coil_id": receipt.coil_id,
            "shard_id": receipt.shard_id,
            "idempotency_key": receipt.idempotency_key,
            "recipe_rev": receipt.recipe_rev,
            "lock_rev": receipt.lock_rev,
            "deduplicated": receipt.deduplicated,
            "isolated_spike_count": isolated_count,
            "reduction_digest": merged.reduction_digest,
            "param_vector": list(next_param.as_vector()),
        }

    def retract_coil_shard(self, coil_id: str, shard_id: str, expected_lock_rev: int) -> Dict[str, Any]:
        """Retract a committed shard from WAL and synchronize tension accumulator state."""
        receipt = self.wal_store.retract_coil_shard(coil_id, shard_id, expected_lock_rev)
        self.tension_loop.set_state(receipt.restored_state)
        return {
            "retracted": True,
            "coil_id": receipt.coil_id,
            "shard_id": receipt.shard_id,
            "retracted_keys": list(receipt.retracted_keys),
            "new_lock_rev": receipt.new_lock_rev,
            "restored_param_vector": list(receipt.restored_state.as_vector()),
        }

    def activate_recipe(
        self,
        recipe_rev: int,
        heating_target_c: float = 820.0,
        soaking_target_c: float = 850.0,
        slow_cool_target_c: float = 610.0,
        nominal_tension_mpa: float = 24.0,
    ) -> Dict[str, Any]:
        """Promote a new furnace annealing recipe revision across WAL, fence, and accumulator."""
        rec = self.wal_store.register_recipe(
            recipe_rev=recipe_rev,
            heating_target_c=heating_target_c,
            soaking_target_c=soaking_target_c,
            slow_cool_target_c=slow_cool_target_c,
            nominal_tension_mpa=nominal_tension_mpa,
        )
        self.bias_fence.activate_recipe_rev(recipe_rev)
        self.tension_loop.get_state(recipe_rev)
        return asdict(rec)

    def rollback_recipe(self, target_recipe_rev: int) -> Dict[str, Any]:
        """Roll back recipe revision across WAL store, bias fence, and tension accumulator."""
        wal_receipt = self.wal_store.rollback_recipe(target_recipe_rev)
        fence_rev, retired = self.bias_fence.rollback_fence(target_recipe_rev)
        loop_rev, purged = self.tension_loop.rollback_to_recipe(target_recipe_rev)
        return {
            "target_recipe_rev": target_recipe_rev,
            "wal_rolled_back_revs": list(wal_receipt.rolled_back_revs),
            "retracted_commits": wal_receipt.retracted_commits,
            "affected_coils": list(wal_receipt.affected_coils),
            "fence_active_rev": fence_rev,
            "fence_retired_revs": list(retired),
            "loop_active_rev": loop_rev,
            "loop_purged_revs": list(purged),
        }

    def run_parity_check(self, num_items: int = 36) -> Dict[str, Any]:
        """Execute single/micro/full/shuffled/padded numerical parity verification."""
        samples = generate_coil_telemetry(num_items=num_items, seed=42, recipe_rev=1)
        rep = self.parity.verify_multi_mode_parity(
            samples,
            abs_tol=float(self.settings.get("parity_abs_tol", 1e-11)),
            rel_tol=float(self.settings.get("parity_rel_tol", 1e-10)),
        )
        return {
            "passed": rep.passed,
            "reference_digest": rep.reference_digest,
            "total_active": rep.total_active,
            "total_masked": rep.total_masked,
            "max_abs_diff": rep.max_abs_diff,
            "max_rel_diff": rep.max_rel_diff,
            "modes": [asdict(m) for m in rep.mode_results],
            "mismatch_details": list(rep.mismatch_details),
        }

    def run_fault_replay(self) -> Dict[str, Any]:
        """Replay deterministic edge/fault scenarios and verify recovery invariants."""
        checks: Dict[str, bool] = {}

        # 1. Parity across modes + large offset 1e9 cancellation guard
        offset_samples = generate_coil_telemetry(24, seed=7, recipe_rev=1, temp_offset_c=1e9)
        offset_parity = self.parity.verify_multi_mode_parity(offset_samples, micro_batch_sizes=(1, 4))
        checks["large_offset_parity"] = offset_parity.passed

        # 2. Optimistic lock conflict + idempotency + late-shard retraction
        coil_data = generate_coil_telemetry(12, seed=11, recipe_rev=1, dummy_ratio=0.0)
        c1 = self.commit_coil_batch("COIL-REPLAY-1", "sh-a", "idem-1", 0, coil_data)
        c1_dup = self.commit_coil_batch("COIL-REPLAY-1", "sh-a", "idem-1", 0, coil_data)
        checks["idempotency_dedup"] = bool(c1_dup["deduplicated"] and c1_dup["lock_rev"] == c1["lock_rev"])

        conflict_caught = False
        try:
            self.commit_coil_batch("COIL-REPLAY-1", "sh-b", "idem-2", 0, coil_data)
        except OptimisticLockConflict:
            conflict_caught = True
        checks["optimistic_lock_conflict"] = conflict_caught

        ret = self.retract_coil_shard("COIL-REPLAY-1", "sh-a", expected_lock_rev=1)
        checks["late_shard_retraction"] = ret["new_lock_rev"] == 2

        # 3. Cross-module recipe promotion + rollback + stale rejection
        self.activate_recipe(2, heating_target_c=830.0)
        coil_v2 = generate_coil_telemetry(9, seed=19, recipe_rev=2, dummy_ratio=0.0)
        self.commit_coil_batch("COIL-REPLAY-2", "sh-v2", "idem-v2", 0, coil_v2)
        rb = self.rollback_recipe(1)
        stale_blocked = False
        try:
            self.commit_coil_batch("COIL-REPLAY-2", "sh-v2-late", "idem-v2-late", 2, coil_v2)
        except StaleRecipeFenceError:
            stale_blocked = True
        checks["cross_module_rollback_and_stale_block"] = (
            rb["target_recipe_rev"] == 1 and 2 in rb["loop_purged_revs"] and stale_blocked
        )

        # 4. Future-window leakage rejection
        future_res = self.reduce_records(
            coil_data,
            cutoff_epoch_ms=1_700_000_000_500,
        )
        checks["future_window_guard"] = future_res["rejected_future_count"] > 0

        return {
            "all_passed": all(checks.values()),
            "checks": checks,
        }
