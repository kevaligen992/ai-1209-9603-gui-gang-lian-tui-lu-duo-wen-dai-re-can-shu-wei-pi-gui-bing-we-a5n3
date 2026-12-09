"""End-to-end pipeline coordinator wiring M1-M7 and cross-module recipe rollbacks."""

from __future__ import annotations

import json
import threading
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from anneal_zone_batch.anneal_parity_check.service import (
    AnnealParityCheckService,
    generate_coil_telemetry,
)
from anneal_zone_batch.coil_snapshot_wal.contracts import OptimisticLockConflict
from anneal_zone_batch.coil_snapshot_wal.service import (
    CoilSnapshotWalStore,
    deserialize_tension_state,
)
from anneal_zone_batch.furnace_strip_feed.contracts import IntakePolicy, StripTelemetrySample, VALID_ZONES
from anneal_zone_batch.furnace_strip_feed.service import FurnaceStripFeedService
from anneal_zone_batch.recipe_adjudication import (
    RecipeActivationAdjudicator,
    RecipeReadinessError,
)
from anneal_zone_batch.strip_bias_fence.contracts import BiasFencePolicy, StaleRecipeFenceError
from anneal_zone_batch.strip_bias_fence.service import StripBiasFenceService
from anneal_zone_batch.tension_accum_loop.contracts import TensionLoopConfig, TensionParameterState
from anneal_zone_batch.tension_accum_loop.service import TensionAccumLoopService
from anneal_zone_batch.thermal_pad_filter.contracts import ThermalScalePolicy
from anneal_zone_batch.thermal_pad_filter.service import ThermalPadFilterService
from anneal_zone_batch.zone_heat_reducer.contracts import ShardReductionEnvelope
from anneal_zone_batch.zone_heat_reducer.service import (
    ZoneHeatReducerService,
    deserialize_envelope,
    serialize_envelope,
)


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
        "recipe_activation_min_points": 1,
        "scale_budget_base_items": 200,
        "scale_budget_factor": 4,
        "scale_time_limit_factor": 8,
        "scale_memory_limit_factor": 4,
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
        # Serializes compound coordinator operations (adjudicate -> activate -> commit of
        # in-furnace supplementary reports) so concurrent version switches cannot race the
        # coil entry-recipe routing. The WAL store has its own lock + BEGIN IMMEDIATE.
        self._op_lock = threading.RLock()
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
        self.adjudicator = RecipeActivationAdjudicator(
            feed=self.feed,
            pad_filter=self.pad_filter,
            min_valid_points_per_zone=int(self.settings.get("recipe_activation_min_points", 1)),
        )
        self._restore_runtime_from_wal()

    def close(self) -> None:
        self.wal_store.close()

    def _restore_runtime_from_wal(self) -> None:
        """Rebuild fence revision state and per-revision tension ledger tails after restart."""
        try:
            recipes = self.wal_store.list_recipe_records()
        except Exception:  # pragma: no cover - defensive for stores initialized before schema
            return
        for rec in recipes:
            if rec.status == "ROLLED_BACK":
                self.bias_fence.mark_rolled_back(rec.recipe_rev)
                self.tension_loop.mark_revision_retired(rec.recipe_rev)
        for rev, state in self.wal_store.latest_committed_param_by_rev().items():
            self.tension_loop.restore_persisted_state(state)

    def status_summary(self) -> Dict[str, Any]:
        active = self.wal_store.get_active_recipe()
        param_state = self.tension_loop.get_state(active.recipe_rev)
        entries = self.wal_store.list_coil_entries()
        return {
            "status": "ok",
            "wal_journal_mode": self.wal_store.journal_mode,
            "active_recipe_rev": active.recipe_rev,
            "retired_revs": list(self.bias_fence.retired_revs),
            "rolled_back_revs": list(self.bias_fence.rolled_back_revs),
            "coil_entry_count": len(entries),
            "param_step_count": param_state.step_count,
            "param_vector": list(param_state.as_vector()),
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
        coil_entry_rev: int | None = None,
    ) -> Dict[str, Any]:
        """Process a coil shard through fence + reducer + accumulator and commit atomically to WAL.

        Recipe routing implements coil-level version affinity:
        - payload revision == globally active revision -> normal active path;
        - payload revision equals the coil's furnace-entry binding (or an explicit
          ``coil_entry_rev``) and that revision is not rolled back -> pinned in-furnace
          supplementary-report path, isolated under the entry recipe;
        - anything else -> the legacy stale-recipe rejection.
        """
        with self._op_lock:
            return self._commit_coil_batch_locked(
                coil_id=coil_id,
                shard_id=shard_id,
                idempotency_key=idempotency_key,
                expected_lock_rev=expected_lock_rev,
                records=records,
                cutoff_epoch_ms=cutoff_epoch_ms,
                explicit_entry_rev=coil_entry_rev,
            )

    def _commit_coil_batch_locked(
        self,
        coil_id: str,
        shard_id: str,
        idempotency_key: str,
        expected_lock_rev: int,
        records: Iterable[StripTelemetrySample | Mapping[str, object]],
        cutoff_epoch_ms: int | None = None,
        explicit_entry_rev: int | None = None,
    ) -> Dict[str, Any]:
        policy = IntakePolicy(
            cutoff_epoch_ms=cutoff_epoch_ms,
            dummy_sentinel_c=float(self.settings.get("dummy_gap_sentinel", -9999.0)),
            micro_batch_size=int(self.settings.get("default_micro_batch_size", 8)),
        )
        intake = self.feed.ingest_and_slice(records, policy=policy, shard_prefix=shard_id)
        if not intake.slices:
            raise ValueError("no admitted telemetry slices to commit")

        active_rev = self.wal_store.get_active_recipe().recipe_rev
        entry = self.wal_store.get_coil_entry(coil_id)
        sample_revs = [item.recipe_rev for sl in intake.slices for item in sl.samples]
        payload_rev = max(sample_revs, default=active_rev)

        if explicit_entry_rev is not None and int(explicit_entry_rev) >= 1:
            pinned_rev: int | None = int(explicit_entry_rev)
        elif entry is not None:
            pinned_rev = entry.entry_recipe_rev
        else:
            pinned_rev = None

        route = "active"
        fence_pinned_rev: int | None = None
        if payload_rev != active_rev:
            recipe_status = self.wal_store.get_recipe_status(payload_rev)
            if (
                pinned_rev is not None
                and pinned_rev == payload_rev
                and recipe_status not in (None, "ROLLED_BACK")
            ):
                route = "pinned_entry"
                fence_pinned_rev = payload_rev
            else:
                route = "stale"

        envelopes: List[ShardReductionEnvelope] = []
        isolated_count = 0
        for sl in intake.slices:
            self.bias_fence.assert_coil_recipe(sl.recipe_rev, fence_pinned_rev)
            spike_rep = self.bias_fence.isolate_thermocouple_spikes(
                sl.samples, check_recipe_rev=True, pinned_entry_rev=fence_pinned_rev
            )
            isolated_count += len(spike_rep.isolated_samples)
            conditioned, _ = self.pad_filter.condition_batch(spike_rep.cleaned_samples)
            envelopes.append(
                self.reducer.reduce_samples(conditioned, shard_id=sl.shard_id, recipe_rev=sl.recipe_rev)
            )

        merged = self.reducer.merge_envelopes(envelopes)
        prev_param = self.tension_loop.get_state(merged.recipe_rev)
        next_param = self.tension_loop.step_envelopes(envelopes)
        drift = self.bias_fence.evaluate_drift(
            merged,
            prev_param_state=prev_param,
            next_param_state=next_param,
            pinned_entry_rev=fence_pinned_rev,
        )
        if not drift.admitted:
            self.tension_loop.set_state(prev_param)
            return {
                "committed": False,
                "coil_id": coil_id,
                "shard_id": shard_id,
                "drift_rejected": True,
                "route": route,
                "recipe_rev": merged.recipe_rev,
                "reasons": list(drift.reasons),
            }

        if entry is None:
            bind_rev = payload_rev if route == "active" else (pinned_rev or payload_rev)
            self.wal_store.register_coil_entry(
                coil_id, bind_rev, entry_shard_id=shard_id, coil_status="IN_FURNACE"
            )
            effective_entry_rev = bind_rev
        else:
            effective_entry_rev = entry.entry_recipe_rev

        envelope_payload = json.dumps(serialize_envelope(merged), sort_keys=True)
        admission_payload = json.dumps(
            {
                "committed": True,
                "drift_admitted": True,
                "recipe_rev": merged.recipe_rev,
                "route": route,
                "pinned_entry_rev": fence_pinned_rev,
                "entry_recipe_rev": effective_entry_rev,
                "isolated_spike_count": isolated_count,
                "reduction_digest": merged.reduction_digest,
                "param_vector": list(next_param.as_vector()),
                "reasons": list(drift.reasons),
            },
            sort_keys=True,
        )
        try:
            receipt = self.wal_store.commit_coil_shard(
                coil_id=coil_id,
                shard_id=shard_id,
                idempotency_key=idempotency_key,
                expected_lock_rev=expected_lock_rev,
                param_state=next_param,
                reduction_digest=merged.reduction_digest,
                envelope_json=envelope_payload,
                admission_json=admission_payload,
                coil_entry_rev=fence_pinned_rev or 0,
            )
        except Exception:
            # A failed persistence/locking attempt must not leave the accumulator advanced.
            self.tension_loop.set_state(prev_param)
            raise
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
            "route": route,
            "pinned": route == "pinned_entry",
            "coil_entry_recipe_rev": effective_entry_rev,
        }

    def retract_coil_shard(self, coil_id: str, shard_id: str, expected_lock_rev: int) -> Dict[str, Any]:
        """Retract a committed shard from WAL and synchronize tension accumulator state."""
        with self._op_lock:
            receipt = self.wal_store.retract_coil_shard(coil_id, shard_id, expected_lock_rev)
            self.tension_loop.set_state(receipt.restored_state)
            remaining_digest = self._cumulative_coil_digest(coil_id)
            return {
                "retracted": True,
                "coil_id": receipt.coil_id,
                "shard_id": receipt.shard_id,
                "retracted_keys": list(receipt.retracted_keys),
                "new_lock_rev": receipt.new_lock_rev,
                "restored_param_vector": list(receipt.restored_state.as_vector()),
                "remaining_cumulative_digest": remaining_digest,
            }

    def register_coil_entry(
        self,
        coil_id: str,
        recipe_rev: int | None = None,
        shard_id: str = "",
        coil_status: str = "IN_FURNACE",
    ) -> Dict[str, Any]:
        """Explicitly bind a coil to the recipe revision captured at furnace entry."""
        with self._op_lock:
            if recipe_rev is None:
                recipe_rev = self.wal_store.get_active_recipe().recipe_rev
            record = self.wal_store.register_coil_entry(
                coil_id=coil_id,
                entry_recipe_rev=int(recipe_rev),
                entry_shard_id=shard_id,
                coil_status=coil_status,
            )
            return asdict(record)

    def get_coil_entry(self, coil_id: str) -> Dict[str, Any] | None:
        record = self.wal_store.get_coil_entry(coil_id)
        return None if record is None else asdict(record)

    def list_coil_ledger(self) -> Dict[str, Any]:
        """Return every coil entry together with its current WAL snapshot."""
        with self._op_lock:
            active_rev = self.wal_store.get_active_recipe().recipe_rev
            coils: List[Dict[str, Any]] = []
            for entry in self.wal_store.list_coil_entries():
                snap = self.wal_store.get_coil_snapshot(entry.coil_id)
                coils.append(
                    {
                        "entry": asdict(entry),
                        "snapshot": None
                        if snap is None
                        else {
                            "recipe_rev": snap.recipe_rev,
                            "lock_rev": snap.lock_rev,
                            "reduction_digest": snap.reduction_digest,
                            "param_vector": list(snap.param_state.as_vector()),
                            "step_count": snap.param_state.step_count,
                            "updated_at_ms": snap.updated_at_ms,
                        },
                    }
                )
            return {"active_recipe_rev": active_rev, "coil_count": len(coils), "coils": coils}

    def adjudicate_recipe_activation(
        self,
        recipe_rev: int,
        trial_records: Iterable[StripTelemetrySample | Mapping[str, object]],
        coil_roster: Sequence[Mapping[str, Any] | str] | None = None,
        min_valid_points_per_zone: int | None = None,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """Assess trial zone coverage and rule which coils may switch to the target revision."""
        with self._op_lock:
            active_rev = self.wal_store.get_active_recipe().recipe_rev
            known_entries = self.wal_store.list_coil_entries()
            min_points = min_valid_points_per_zone
            if min_points is None:
                min_points = int(self.settings.get("recipe_activation_min_points", 1))
            decision = self.adjudicator.adjudicate(
                recipe_rev=int(recipe_rev),
                trial_records=trial_records,
                coil_roster=coil_roster or (),
                known_entries=known_entries,
                active_recipe_rev=active_rev,
                min_valid_points_per_zone=int(min_points),
            )
            report = decision.to_dict()
            if persist:
                self.wal_store.save_adjudication(int(recipe_rev), decision.activation_allowed, report)
            return report

    def activate_recipe(
        self,
        recipe_rev: int,
        heating_target_c: float = 820.0,
        soaking_target_c: float = 850.0,
        slow_cool_target_c: float = 610.0,
        nominal_tension_mpa: float = 24.0,
        trial_records: Iterable[StripTelemetrySample | Mapping[str, object]] | None = None,
        coil_roster: Sequence[Mapping[str, Any] | str] | None = None,
        min_valid_points_per_zone: int | None = None,
        enforce_trial_coverage: bool = True,
    ) -> Dict[str, Any]:
        """Promote a new furnace annealing recipe revision across WAL, fence, and accumulator.

        When ``trial_records`` are supplied, the activation readiness adjudication runs first;
        incomplete zone coverage raises :class:`RecipeReadinessError` before any state changes
        unless ``enforce_trial_coverage=False``.
        """
        with self._op_lock:
            adjudication_report: Dict[str, Any] | None = None
            if trial_records is not None:
                active_rev = self.wal_store.get_active_recipe().recipe_rev
                known_entries = self.wal_store.list_coil_entries()
                min_points = min_valid_points_per_zone
                if min_points is None:
                    min_points = int(self.settings.get("recipe_activation_min_points", 1))
                decision = self.adjudicator.adjudicate(
                    recipe_rev=int(recipe_rev),
                    trial_records=trial_records,
                    coil_roster=coil_roster or (),
                    known_entries=known_entries,
                    active_recipe_rev=active_rev,
                    min_valid_points_per_zone=int(min_points),
                )
                adjudication_report = decision.to_dict()
                self.wal_store.save_adjudication(
                    int(recipe_rev), decision.activation_allowed, adjudication_report
                )
                if enforce_trial_coverage and not decision.activation_allowed:
                    raise RecipeReadinessError(
                        f"recipe_rev={recipe_rev} activation blocked: missing or under-covered "
                        f"zones {adjudication_report['missing_zones']}",
                        decision=adjudication_report,
                    )

            rec = self.wal_store.register_recipe(
                recipe_rev=recipe_rev,
                heating_target_c=heating_target_c,
                soaking_target_c=soaking_target_c,
                slow_cool_target_c=slow_cool_target_c,
                nominal_tension_mpa=nominal_tension_mpa,
            )
            self.bias_fence.activate_recipe_rev(recipe_rev)
            self.tension_loop.get_state(recipe_rev)
            result = asdict(rec)
            if adjudication_report is not None:
                result["adjudication"] = adjudication_report
            return result

    def rollback_recipe(self, target_recipe_rev: int) -> Dict[str, Any]:
        """Roll back recipe revision across WAL store, bias fence, and tension accumulator."""
        with self._op_lock:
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

    def _cumulative_coil_envelope(self, coil_id: str) -> ShardReductionEnvelope:
        """Merge all active (COMMITTED) persisted shard envelopes of one coil."""
        rows = self.wal_store.list_journal_shards(coil_id=coil_id)
        envelopes = [
            deserialize_envelope(json.loads(row.envelope_json))
            for row in rows
            if row.status == "COMMITTED" and row.envelope_json
        ]
        if not envelopes:
            return ShardReductionEnvelope.empty()
        return self.reducer.merge_envelopes(envelopes)

    def _cumulative_coil_digest(self, coil_id: str) -> str:
        return self._cumulative_coil_envelope(coil_id).reduction_digest

    def reconcile_coil_ledger(
        self,
        coil_id: str,
        records: Iterable[StripTelemetrySample | Mapping[str, object]] | None = None,
        micro_batch_size: int | None = None,
    ) -> Dict[str, Any]:
        """Reconcile the persisted tension ledger against replayed shard steady-state checks.

        Replays every COMMITTED journal shard envelope (in append order, merged associatively),
        compares the coil snapshot vector with the latest journal parameter state, and — when
        the full coil trial records are supplied — verifies the cumulative batched check equals
        the whole-coil trial computation.
        """
        with self._op_lock:
            snap = self.wal_store.get_coil_snapshot(coil_id)
            entry = self.wal_store.get_coil_entry(coil_id)
            rows = self.wal_store.list_journal_shards(coil_id=coil_id)
            committed = [row for row in rows if row.status == "COMMITTED"]

            envelopes_by_rev: Dict[int, List[ShardReductionEnvelope]] = {}
            for row in committed:
                if row.envelope_json:
                    envelopes_by_rev.setdefault(row.recipe_rev, []).append(
                        deserialize_envelope(json.loads(row.envelope_json))
                    )
            cumulative_by_rev = {
                rev: self.reducer.merge_envelopes(envs) for rev, envs in envelopes_by_rev.items()
            }

            if entry is not None:
                primary_rev = entry.entry_recipe_rev
            elif snap is not None:
                primary_rev = snap.recipe_rev
            elif committed:
                primary_rev = committed[-1].recipe_rev
            else:
                primary_rev = self.wal_store.get_active_recipe().recipe_rev
            cumulative = cumulative_by_rev.get(primary_rev) or ShardReductionEnvelope.empty(primary_rev)

            latest_row = committed[-1] if committed else None
            journal_state = (
                deserialize_tension_state(latest_row.param_json) if latest_row is not None else None
            )
            param_matches_journal = bool(
                snap is not None
                and journal_state is not None
                and snap.param_state.as_vector() == journal_state.as_vector()
                and snap.param_state.step_count == journal_state.step_count
            )

            admission_history = [
                json.loads(row.admission_json)
                for row in committed
                if row.admission_json
            ]

            report: Dict[str, Any] = {
                "coil_id": coil_id,
                "found": snap is not None or entry is not None or bool(committed),
                "entry_recipe_rev": entry.entry_recipe_rev if entry is not None else None,
                "coil_status": entry.coil_status if entry is not None else None,
                "current_lock_rev": snap.lock_rev if snap is not None else None,
                "snapshot_recipe_rev": snap.recipe_rev if snap is not None else None,
                "snapshot_param_vector": list(snap.param_state.as_vector()) if snap is not None else None,
                "journal_param_vector": list(journal_state.as_vector()) if journal_state is not None else None,
                "param_matches_journal": param_matches_journal,
                "shard_count": len(committed),
                "retracted_shard_count": len(rows) - len(committed),
                "cumulative_recipe_rev": primary_rev,
                "cumulative_digest": cumulative.reduction_digest,
                "cumulative_total_active": cumulative.total_active,
                "cumulative_total_masked": cumulative.total_masked,
                "zones": _envelope_to_dict(cumulative)["zones"],
                "cumulative_digest_by_rev": {
                    str(rev): env.reduction_digest for rev, env in cumulative_by_rev.items()
                },
                "admission_history": admission_history,
                "trial": None,
                "trial_matches_cumulative": None,
                "reconciled": param_matches_journal,
            }

            if records is not None:
                record_list = list(records)
                batch_sz = micro_batch_size or max(1, len(record_list))
                recipe_rev = max(
                    (
                        int(getattr(item, "recipe_rev", 1))
                        if not isinstance(item, Mapping)
                        else int(item.get("recipe_rev", 1))
                        for item in record_list
                    ),
                    default=primary_rev,
                )
                trial_env, trial_param = self.parity._run_pipeline(
                    record_list, batch_size=batch_sz, recipe_rev=recipe_rev
                )
                cmp_report = self.parity.compare_envelopes(
                    trial_env, cumulative,
                    abs_tol=float(self.settings.get("parity_abs_tol", 1e-11)),
                    rel_tol=float(self.settings.get("parity_rel_tol", 1e-10)),
                    mode_name=f"coil:{coil_id}:full_trial",
                )
                param_diff = max(
                    (abs(a - b) for a, b in zip(trial_param.as_vector(),
                                                (report["snapshot_param_vector"] or [0, 0, 0, 0]))),
                    default=0.0,
                )
                report["trial"] = {
                    "reference_digest": trial_env.reduction_digest,
                    "max_abs_diff": cmp_report["max_abs_diff"],
                    "max_rel_diff": cmp_report["max_rel_diff"],
                    "digest_matched": cmp_report["digest_matched"],
                    "mismatches": cmp_report["mismatches"],
                    "trial_param_vector": list(trial_param.as_vector()),
                    "ledger_param_diff": param_diff,
                }
                report["trial_matches_cumulative"] = bool(cmp_report["passed"])
                report["reconciled"] = bool(param_matches_journal and cmp_report["passed"])

            return report

    def verify_coil_shuffled_parity(
        self,
        coil_id: str,
        shard_batches: Sequence[Sequence[StripTelemetrySample | Mapping[str, object]]],
        full_records: Sequence[StripTelemetrySample | Mapping[str, object]] | None = None,
        micro_batch_size: int | None = None,
        seed: int = 17,
    ) -> Dict[str, Any]:
        """Verify same-coil out-of-order batches match one whole-coil trial computation."""
        with self._op_lock:
            return self.parity.verify_shard_batches_parity(
                shard_batches=shard_batches,
                full_records=full_records,
                micro_batch_size=micro_batch_size or int(self.settings.get("default_micro_batch_size", 8)),
                abs_tol=float(self.settings.get("parity_abs_tol", 1e-11)),
                rel_tol=float(self.settings.get("parity_rel_tol", 1e-10)),
                seed=seed,
            )

    def run_scale_budget(
        self,
        base_items: int | None = None,
        scale: float | None = None,
        time_limit_factor: float | None = None,
        memory_limit_factor: float | None = None,
    ) -> Dict[str, Any]:
        """Run the fourfold-point time/memory budget probe (time cap 8x, memory cap 4x)."""
        report = self.parity.run_scale_budget(
            base_items=int(base_items if base_items is not None else self.settings.get("scale_budget_base_items", 200)),
            scale=float(scale if scale is not None else self.settings.get("scale_budget_factor", 4)),
            time_limit_factor=float(
                time_limit_factor
                if time_limit_factor is not None
                else self.settings.get("scale_time_limit_factor", 8)
            ),
            memory_limit_factor=float(
                memory_limit_factor
                if memory_limit_factor is not None
                else self.settings.get("scale_memory_limit_factor", 4)
            ),
        )
        return asdict(report)

    def run_version_lifecycle_replay(self) -> Dict[str, Any]:
        """Deterministic end-to-end replay of the recipe-switch lifecycle narrative.

        Uses its own temporary file DB and real coordinator restarts so the pinning, coverage
        adjudication, concurrency, shuffled-parity, rollback/restart reproducibility, and scale
        budget invariants are all exercised exactly as the field scenario describes.
        """
        import dataclasses

        checks: Dict[str, bool] = {}
        diagnostics: Dict[str, str] = {}
        evidence: Dict[str, Any] = {}

        def _check(name: str, fn) -> None:
            try:
                detail = fn()
                checks[name] = True
                if detail is not None:
                    evidence[name] = detail
            except Exception as exc:  # noqa: BLE001 - replay must report every invariant
                checks[name] = False
                diagnostics[name] = f"{type(exc).__name__}: {exc}"

        def _dicts(samples: Sequence[StripTelemetrySample]) -> List[Dict[str, Any]]:
            keys = (
                "coil_id", "pass_seq", "zone_code", "meter_pos_mm", "sample_epoch_ms",
                "strip_temp_c", "heat_flux_kw_m2", "strip_tension_mpa",
                "residual_stress_mpa", "sample_weight", "is_dummy_gap", "recipe_rev",
            )
            return [{key: getattr(sample, key) for key in keys} for sample in samples]

        with tempfile.TemporaryDirectory(prefix="anneal-lifecycle-") as tmp:
            db_path = Path(tmp) / "lifecycle.sqlite3"
            coord = AnnealBatchCoordinator(db_path=str(db_path))
            try:
                # --- 1. Old in-furnace coil enters under recipe rev 1 ---
                old_entry = generate_coil_telemetry(12, seed=11, recipe_rev=1, dummy_ratio=0.0)
                r_entry = coord.commit_coil_batch(
                    "SC-OLD", "entry-shard", "lc-old-entry", 0, _dicts(old_entry)
                )
                assert r_entry["committed"] and r_entry["lock_rev"] == 1 and r_entry["recipe_rev"] == 1

                conc_entries = {}
                for i in range(4):
                    data = generate_coil_telemetry(6, seed=100 + i, recipe_rev=1, dummy_ratio=0.0)
                    res = coord.commit_coil_batch(
                        f"SC-CONC-{i}", "entry-shard", f"lc-conc-entry-{i}", 0, _dicts(data)
                    )
                    conc_entries[i] = res["lock_rev"]

                # --- 2. Trial with a missing temperature zone blocks activation & waiting coils ---
                bad_trial = [
                    sample for sample in generate_coil_telemetry(18, seed=61, recipe_rev=2)
                    if sample.zone_code != "slow_cool"
                ]
                roster = [
                    {"coil_id": "SC-NEXT", "furnace_status": "WAITING"},
                    "SC-OLD",
                ]
                bad_decision = coord.adjudicate_recipe_activation(
                    2, bad_trial, coil_roster=roster
                )
                assert not bad_decision["activation_allowed"]
                assert "slow_cool" in bad_decision["missing_zones"]
                old_ruling = next(d for d in bad_decision["coil_decisions"] if d["coil_id"] == "SC-OLD")
                next_ruling = next(d for d in bad_decision["coil_decisions"] if d["coil_id"] == "SC-NEXT")
                assert old_ruling["decision"] == "PIN_ENTRY_RECIPE" and old_ruling["effective_recipe_rev"] == 1
                assert next_ruling["decision"] == "BLOCKED_COVERAGE"
                blocked_gate = False
                try:
                    coord.activate_recipe(
                        2, heating_target_c=830.0, trial_records=bad_trial, coil_roster=roster
                    )
                except RecipeReadinessError:
                    blocked_gate = True
                assert blocked_gate
                assert coord.wal_store.get_active_recipe().recipe_rev == 1

                _check(
                    "coverage_gate_blocks_incomplete_trial",
                    lambda: {"missing_zones": bad_decision["missing_zones"],
                              "sc_old": old_ruling["decision"], "sc_next": next_ruling["decision"]},
                )

                # --- 3. Complete trial adjudicates switch; activate rev 2 ---
                good_trial = generate_coil_telemetry(24, seed=55, recipe_rev=2, dummy_ratio=0.0)
                good_decision = coord.adjudicate_recipe_activation(
                    2, good_trial, coil_roster=roster
                )
                assert good_decision["activation_allowed"]
                assert "SC-NEXT" in good_decision["switchable_coils"]
                assert "SC-OLD" in good_decision["pinned_coils"]
                activated = coord.activate_recipe(
                    2, heating_target_c=830.0, trial_records=good_trial, coil_roster=roster
                )
                assert activated["recipe_rev"] == 2 and activated["adjudication"]["activation_allowed"]

                # --- 4. Late supplementary report for the in-furnace old coil stays on rev 1 ---
                # Shift longitudinal coordinates so the late batch is a disjoint shard of the
                # same coil (no cross-batch coordinate collision in the full-coil trial).
                old_late = [
                    dataclasses.replace(sample, meter_pos_mm=sample.meter_pos_mm + 500_000)
                    for sample in generate_coil_telemetry(12, seed=22, recipe_rev=1, dummy_ratio=0.0)
                ]
                r_late = coord.commit_coil_batch(
                    "SC-OLD", "late-supp", "lc-old-late", r_entry["lock_rev"], _dicts(old_late)
                )
                assert r_late["committed"] and r_late["recipe_rev"] == 1
                assert r_late["route"] == "pinned_entry" and r_late["pinned"] is True
                assert r_late["lock_rev"] == 2
                old_late_vector = list(r_late["param_vector"])
                old_all_records = list(old_entry) + old_late

                # The waiting next coil enters under the new recipe.
                next_records = generate_coil_telemetry(9, seed=71, recipe_rev=2, dummy_ratio=0.0)
                r_next = coord.commit_coil_batch(
                    "SC-NEXT", "next-entry", "lc-next-entry", 0, _dicts(next_records)
                )
                assert r_next["committed"] and r_next["recipe_rev"] == 2 and r_next["route"] == "active"

                _check(
                    "pinned_old_coil_late_report_accepted",
                    lambda: {"lock_rev": r_late["lock_rev"], "vector": old_late_vector,
                             "route": r_late["route"]},
                )
                _check(
                    "complete_trial_adjudicates_coil_switch",
                    lambda: {"switchable": good_decision["switchable_coils"],
                             "pinned": good_decision["pinned_coils"],
                             "next_recipe_rev": r_next["recipe_rev"]},
                )

                # --- 5. Concurrent version switch + in-furnace pinned supplementary reports ---
                import threading as _threading

                barrier = _threading.Barrier(5)
                conc_results: Dict[int, Any] = {}
                conc_errors: List[str] = []

                def _conc_late(i: int) -> None:
                    barrier.wait(timeout=5)
                    try:
                        data = generate_coil_telemetry(6, seed=200 + i, recipe_rev=1, dummy_ratio=0.0)
                        res = coord.commit_coil_batch(
                            f"SC-CONC-{i}", "late-supp", f"lc-conc-late-{i}",
                            conc_entries[i], _dicts(data),
                        )
                        conc_results[i] = res
                    except Exception as exc:  # noqa: BLE001
                        conc_errors.append(f"conc-{i}: {type(exc).__name__}: {exc}")

                def _conc_switch() -> None:
                    barrier.wait(timeout=5)
                    try:
                        coord.activate_recipe(3, heating_target_c=840.0)
                    except Exception as exc:  # noqa: BLE001
                        conc_errors.append(f"switch: {type(exc).__name__}: {exc}")

                threads = [_threading.Thread(target=_conc_late, args=(i,)) for i in range(4)]
                switch_thread = _threading.Thread(target=_conc_switch)
                for thread in threads + [switch_thread]:
                    thread.start()
                for thread in threads + [switch_thread]:
                    thread.join(timeout=15)
                assert not conc_errors, conc_errors
                assert len(conc_results) == 4
                assert all(
                    res["committed"] and res["recipe_rev"] == 1 and res["route"] == "pinned_entry"
                    for res in conc_results.values()
                )
                assert coord.wal_store.get_active_recipe().recipe_rev == 3
                _check(
                    "concurrent_switch_preserves_entry_recipe",
                    lambda: {"threads": 4, "active_rev": 3,
                             "late_revs": sorted({r["recipe_rev"] for r in conc_results.values()})},
                )

                # --- 6. Same-coil shuffled batches equal the full-coil trial ---
                single = [
                    dataclasses.replace(sample, coil_id="SC-PAR")
                    for sample in generate_coil_telemetry(36, seed=88, recipe_rev=1, dummy_ratio=0.0)
                ]
                batches = [list(single[i * 9:(i + 1) * 9]) for i in range(4)]
                # SC-PAR is an in-furnace coil bound to rev 1 at entry; its later shards are
                # out-of-order supplementary batches that must stay pinned to the entry recipe.
                coord.register_coil_entry("SC-PAR", recipe_rev=1, shard_id="par-entry")
                shuffled_order = [2, 0, 3, 1]
                lock_rev = 0
                for bi in shuffled_order:
                    res = coord.commit_coil_batch(
                        "SC-PAR", f"par-shard-{bi}", f"lc-par-{bi}", lock_rev, _dicts(batches[bi])
                    )
                    assert res["committed"], res
                    assert res["route"] == "pinned_entry", res
                    lock_rev = res["lock_rev"]
                parity_report = coord.verify_coil_shuffled_parity(
                    "SC-PAR", shard_batches=batches, full_records=single
                )
                assert parity_report["passed"], parity_report["mismatch_details"]
                recon_par = coord.reconcile_coil_ledger("SC-PAR", records=single)
                assert recon_par["reconciled"], {
                    "param_matches": recon_par["param_matches_journal"],
                    "trial": recon_par["trial"],
                }
                par_digest_before = recon_par["cumulative_digest"]
                assert recon_par["trial_matches_cumulative"] is True
                _check(
                    "shuffled_batch_matches_full_trial",
                    lambda: {"reference_digest": parity_report["reference_digest"],
                             "ordered_digest": parity_report["ordered_digest"],
                             "shuffled_digest": parity_report["shuffled_digest"],
                             "cumulative_digest": par_digest_before},
                )

                # --- 7. Roll back to rev 1, then restart twice: conclusions + ledger reproduce ---
                rb = coord.rollback_recipe(1)
                assert rb["target_recipe_rev"] == 1 and 2 in rb["wal_rolled_back_revs"] and 3 in rb["wal_rolled_back_revs"]
                old_recon_before_close = coord.reconcile_coil_ledger("SC-OLD", records=old_all_records)
                assert old_recon_before_close["reconciled"]
                assert old_recon_before_close["snapshot_param_vector"] == old_late_vector
                coord.close()

                coord_b = AnnealBatchCoordinator(db_path=str(db_path))
                try:
                    assert coord_b.status_summary()["active_recipe_rev"] == 1
                    recon_b = coord_b.reconcile_coil_ledger("SC-OLD", records=old_all_records)
                    assert recon_b["reconciled"], recon_b
                    assert recon_b["snapshot_param_vector"] == old_late_vector
                    assert recon_b["trial_matches_cumulative"] is True
                    admission_keys = [
                        row.idempotency_key for row in coord_b.wal_store.list_journal_shards(coil_id="SC-OLD")
                    ]
                    assert "lc-old-late" in admission_keys and "lc-old-entry" in admission_keys
                    assert all(
                        bool(h.get("committed")) for h in recon_b["admission_history"]
                    )
                    recon_par_b = coord_b.reconcile_coil_ledger("SC-PAR", records=single)
                    assert recon_par_b["cumulative_digest"] == par_digest_before
                    assert recon_par_b["reconciled"]
                finally:
                    coord_b.close()

                coord_c = AnnealBatchCoordinator(db_path=str(db_path))
                try:
                    recon_c = coord_c.reconcile_coil_ledger("SC-OLD", records=old_all_records)
                    assert recon_c["snapshot_param_vector"] == old_late_vector
                    assert recon_c["cumulative_digest"] == recon_b["cumulative_digest"]
                    assert coord_c.status_summary()["active_recipe_rev"] == 1
                finally:
                    coord_c.close()

                _check(
                    "rollback_restart_ledger_reproducible",
                    lambda: {"old_late_vector": old_late_vector,
                             "sc_par_digest": par_digest_before,
                             "admission_keys": ["lc-old-entry", "lc-old-late"]},
                )

                # --- 8. Fourfold-point time/memory budget ---
                budget = coord.run_scale_budget(base_items=200, scale=4)
                assert budget["within_budget"], budget
                _check(
                    "fourfold_scale_budget_within_limits",
                    lambda: {
                        "time_ratio": budget["time_ratio"],
                        "time_limit_factor": budget["time_limit_factor"],
                        "memory_ratio": budget["memory_ratio"],
                        "memory_limit_factor": budget["memory_limit_factor"],
                        "within_budget": budget["within_budget"],
                    },
                )
            finally:
                try:
                    coord.close()
                except Exception:  # noqa: BLE001
                    pass

        return {
            "all_passed": all(checks.values()) and len(checks) >= 7,
            "checks": checks,
            "diagnostics": diagnostics,
            "evidence": evidence,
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

        # 5. Recipe-switch lifecycle: entry pinning, coverage adjudication, concurrency,
        #    shuffled-batch parity, rollback/restart reproducibility, and the 4x budget.
        try:
            lifecycle = self.run_version_lifecycle_replay()
            for key, ok in lifecycle["checks"].items():
                checks[f"lifecycle_{key}"] = bool(ok)
            if not lifecycle["all_passed"]:
                checks["lifecycle_replay_all"] = False
                self._last_lifecycle_diagnostics = lifecycle.get("diagnostics", {})
            else:
                checks["lifecycle_replay_all"] = True
        except Exception as exc:  # noqa: BLE001 - replay diagnostics must surface as a check
            checks["lifecycle_replay_all"] = False
            self._last_lifecycle_error = f"{type(exc).__name__}: {exc}"

        return {
            "all_passed": all(checks.values()),
            "checks": checks,
        }

    # Descriptive aliases for the ledger-replay / ruling surface.
    replay_coil_ledger = reconcile_coil_ledger
    verify_coil_ledger = reconcile_coil_ledger
    get_coil_ledger = reconcile_coil_ledger
    reconcile = reconcile_coil_ledger
    reconcile_ledger = reconcile_coil_ledger
    bind_coil_recipe = register_coil_entry
    admit_coil_entry = register_coil_entry
    enter_coil = register_coil_entry
    register_coil = register_coil_entry
    evaluate_recipe_readiness = adjudicate_recipe_activation
    assess_activation_readiness = adjudicate_recipe_activation
    check_recipe_readiness = adjudicate_recipe_activation
    adjudicate_version_switch = adjudicate_recipe_activation
    plan_recipe_switch = adjudicate_recipe_activation
    check_coil_batch_parity = verify_coil_shuffled_parity
    coil_trial_parity = verify_coil_shuffled_parity
    verify_coil_parity = verify_coil_shuffled_parity
    run_scale_check = run_scale_budget
    run_version_switch_replay = run_version_lifecycle_replay
    run_switch_lifecycle_replay = run_version_lifecycle_replay
    run_lifecycle_replay = run_version_lifecycle_replay
