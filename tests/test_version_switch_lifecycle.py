"""Tests for the recipe version-switch lifecycle (solo-2611 narrative).

Covers:
- in-furnace old-coil supplementary reports pinned to the entry-time recipe after switch;
- trial zone coverage adjudication deciding which coils may switch (and the activation gate);
- same-coil out-of-order batched checks equal to the full-coil trial;
- rollback + restart reproducing release conclusions and ledger values;
- concurrent version switch with pinned in-furnace reports;
- fourfold-point time/memory budget and the version-replay CLI.
"""

from __future__ import annotations

import dataclasses
import io
import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from anneal_zone_batch.anneal_parity_check.service import generate_coil_telemetry
from anneal_zone_batch.cli import main as cli_main
from anneal_zone_batch.coordinator import AnnealBatchCoordinator
from anneal_zone_batch.http_api import AnnealHttpRouter
from anneal_zone_batch.recipe_adjudication import RecipeReadinessError
from anneal_zone_batch.strip_bias_fence.contracts import StaleRecipeFenceError


def _dicts(samples) -> list[dict]:
    keys = (
        "coil_id", "pass_seq", "zone_code", "meter_pos_mm", "sample_epoch_ms",
        "strip_temp_c", "heat_flux_kw_m2", "strip_tension_mpa",
        "residual_stress_mpa", "sample_weight", "is_dummy_gap", "recipe_rev",
    )
    return [{key: getattr(sample, key) for key in keys} for sample in samples]


def _single_coil(n: int, seed: int, coil_id: str = "SC-TEST", recipe_rev: int = 1):
    return [
        dataclasses.replace(sample, coil_id=coil_id)
        for sample in generate_coil_telemetry(n, seed=seed, recipe_rev=recipe_rev, dummy_ratio=0.0)
    ]


class TestRecipeSwitchLifecycle(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="cal-version-test-")
        self.db_path = Path(self._tmp.name) / "anneal_version.sqlite3"
        self.coord = AnnealBatchCoordinator(db_path=str(self.db_path))

    def tearDown(self) -> None:
        try:
            self.coord.close()
        finally:
            self._tmp.cleanup()

    def _reopen(self) -> AnnealBatchCoordinator:
        self.coord.close()
        self.coord = AnnealBatchCoordinator(db_path=str(self.db_path))
        return self.coord

    # ------------------------------------------------------------------
    # 1. Pinning: old in-furnace coil late report keeps entry recipe
    # ------------------------------------------------------------------
    def test_old_coil_late_report_pinned_after_new_recipe_activation(self) -> None:
        entry = _single_coil(12, seed=11, coil_id="SC-OLD")
        r1 = self.coord.commit_coil_batch(
            "SC-OLD", "entry", "k-old-entry", 0, _dicts(entry)
        )
        self.assertEqual(r1["committed"], True)
        self.assertEqual((r1["recipe_rev"], r1["lock_rev"]), (1, 1))
        self.assertEqual(r1["coil_entry_recipe_rev"], 1)

        self.coord.activate_recipe(2, heating_target_c=830.0)
        self.assertEqual(self.coord.status_summary()["active_recipe_rev"], 2)

        late = [
            dataclasses.replace(s, meter_pos_mm=s.meter_pos_mm + 500_000)
            for s in _single_coil(12, seed=22, coil_id="SC-OLD")
        ]
        r2 = self.coord.commit_coil_batch(
            "SC-OLD", "late-supp", "k-old-late", r1["lock_rev"], _dicts(late)
        )
        self.assertTrue(r2["committed"], r2)
        self.assertEqual(r2["recipe_rev"], 1)
        self.assertTrue(r2["pinned"])
        self.assertEqual(r2["route"], "pinned_entry")
        self.assertEqual(r2["lock_rev"], 2)
        self.assertEqual(r2["coil_entry_recipe_rev"], 1)

        # A brand-new coil carrying the superseded revision is still rejected: pinning is
        # bound to the coil's furnace-entry identity, not a free pass for stale payloads.
        with self.assertRaises(StaleRecipeFenceError):
            self.coord.commit_coil_batch(
                "SC-UNBOUND", "late", "k-unbound", 0, _dicts(_single_coil(6, seed=3, coil_id="SC-UNBOUND"))
            )

        ledger = self.coord.list_coil_ledger()
        ids = {c["entry"]["coil_id"]: c["entry"]["entry_recipe_rev"] for c in ledger["coils"]}
        self.assertEqual(ids["SC-OLD"], 1)

    # ------------------------------------------------------------------
    # 2. Coverage adjudication decides which coils may switch
    # ------------------------------------------------------------------
    def test_coverage_gate_blocks_when_zone_has_no_valid_points(self) -> None:
        # Trial covers only heating/soaking; slow_cool has zero valid measurements.
        bad_trial = [
            s for s in generate_coil_telemetry(18, seed=61, recipe_rev=2)
            if s.zone_code != "slow_cool"
        ]
        roster = [
            {"coil_id": "SC-NEXT", "furnace_status": "WAITING"},
            {"coil_id": "SC-OLD", "furnace_status": "IN_FURNACE", "entry_recipe_rev": 1},
        ]
        decision = self.coord.adjudicate_recipe_activation(2, bad_trial, coil_roster=roster)
        self.assertFalse(decision["activation_allowed"])
        self.assertIn("slow_cool", decision["missing_zones"])
        rulings = {d["coil_id"]: d for d in decision["coil_decisions"]}
        self.assertEqual(rulings["SC-OLD"]["decision"], "PIN_ENTRY_RECIPE")
        self.assertEqual(rulings["SC-OLD"]["effective_recipe_rev"], 1)
        self.assertEqual(rulings["SC-NEXT"]["decision"], "BLOCKED_COVERAGE")
        self.assertIn("SC-NEXT", decision["blocked_coils"])

        with self.assertRaises(RecipeReadinessError):
            self.coord.activate_recipe(2, trial_records=bad_trial, coil_roster=roster)
        self.assertEqual(self.coord.wal_store.get_active_recipe().recipe_rev, 1)
        persisted = self.coord.wal_store.get_adjudication(2)
        self.assertIsNotNone(persisted)
        self.assertFalse(persisted["activation_allowed"])

    def test_complete_trial_adjudicates_waiting_coil_switch(self) -> None:
        good_trial = generate_coil_telemetry(24, seed=55, recipe_rev=2, dummy_ratio=0.0)
        roster = [
            {"coil_id": "SC-NEXT", "furnace_status": "WAITING"},
            "SC-OLD",
        ]
        self.coord.register_coil_entry("SC-OLD", recipe_rev=1)
        decision = self.coord.adjudicate_recipe_activation(2, good_trial, coil_roster=roster)
        self.assertTrue(decision["activation_allowed"], decision["reasons"])
        self.assertEqual(set(decision["missing_zones"]), set())
        self.assertIn("SC-NEXT", decision["switchable_coils"])
        self.assertIn("SC-OLD", decision["pinned_coils"])
        for zone, cov in decision["coverage"].items():
            self.assertGreaterEqual(cov["valid_points"], 1, zone)

        activated = self.coord.activate_recipe(
            2, heating_target_c=830.0, trial_records=good_trial, coil_roster=roster
        )
        self.assertEqual(activated["recipe_rev"], 2)
        self.assertTrue(activated["adjudication"]["activation_allowed"])

        next_records = _single_coil(9, seed=71, coil_id="SC-NEXT", recipe_rev=2)
        r_next = self.coord.commit_coil_batch(
            "SC-NEXT", "entry", "k-next", 0, _dicts(next_records)
        )
        self.assertTrue(r_next["committed"])
        self.assertEqual(r_next["recipe_rev"], 2)
        self.assertEqual(r_next["route"], "active")

    # ------------------------------------------------------------------
    # 3. Same-coil shuffled batches == full-coil trial + ledger reconcile
    # ------------------------------------------------------------------
    def test_shuffled_batches_match_full_trial_and_reconcile(self) -> None:
        single = _single_coil(36, seed=88, coil_id="SC-PAR")
        batches = [single[i * 9:(i + 1) * 9] for i in range(4)]
        # The switch to rev 2 has happened; SC-PAR is an in-furnace coil bound to rev 1, so
        # its out-of-order supplementary batches must route through the pinned-entry path.
        self.coord.activate_recipe(2, heating_target_c=832.0)
        self.coord.register_coil_entry("SC-PAR", recipe_rev=1, shard_id="par-entry")

        order = [2, 0, 3, 1]  # out-of-order arrival
        lock_rev = 0
        for bi in order:
            res = self.coord.commit_coil_batch(
                "SC-PAR", f"shard-{bi}", f"k-par-{bi}", lock_rev, _dicts(batches[bi])
            )
            self.assertTrue(res["committed"], res)
            self.assertEqual(res["route"], "pinned_entry", res)
            lock_rev = res["lock_rev"]
        self.assertEqual(lock_rev, 4)

        parity = self.coord.verify_coil_shuffled_parity(
            "SC-PAR", shard_batches=batches, full_records=single
        )
        self.assertTrue(parity["passed"], parity["mismatch_details"])
        self.assertEqual(parity["reference_digest"], parity["ordered_digest"])
        self.assertEqual(parity["reference_digest"], parity["shuffled_digest"])

        recon = self.coord.reconcile_coil_ledger("SC-PAR", records=single)
        self.assertTrue(recon["reconciled"], recon)
        self.assertTrue(recon["param_matches_journal"])
        self.assertTrue(recon["trial_matches_cumulative"])
        self.assertEqual(recon["cumulative_digest"], parity["reference_digest"])
        self.assertEqual(recon["shard_count"], 4)

        # HTTP surface for the same parity/reconcile operations.
        router = AnnealHttpRouter(self.coord)
        code, http_parity = router.dispatch(
            "POST", "/api/v1/coils/parity",
            {"coil_id": "SC-PAR", "shard_batches": [_dicts(b) for b in batches],
             "full_records": _dicts(single)},
        )
        self.assertEqual(code, 200)
        self.assertTrue(http_parity["passed"])
        code, http_recon = router.dispatch(
            "POST", "/api/v1/coils/reconcile",
            {"coil_id": "SC-PAR", "records": _dicts(single)},
        )
        self.assertEqual(code, 200)
        self.assertTrue(http_recon["reconciled"])

    # ------------------------------------------------------------------
    # 4. Rollback + restart reproduces release conclusion and ledger values
    # ------------------------------------------------------------------
    def test_rollback_and_restart_reproduces_ledger(self) -> None:
        entry = _single_coil(12, seed=11, coil_id="SC-OLD2")
        r_entry = self.coord.commit_coil_batch("SC-OLD2", "entry", "k2-entry", 0, _dicts(entry))
        self.coord.activate_recipe(2, heating_target_c=830.0)
        late = [
            dataclasses.replace(s, meter_pos_mm=s.meter_pos_mm + 500_000)
            for s in _single_coil(12, seed=22, coil_id="SC-OLD2")
        ]
        r_late = self.coord.commit_coil_batch(
            "SC-OLD2", "late", "k2-late", r_entry["lock_rev"], _dicts(late)
        )
        self.assertTrue(r_late["committed"])
        captured_vector = list(r_late["param_vector"])
        all_records = list(entry) + late

        recon_before = self.coord.reconcile_coil_ledger("SC-OLD2", records=all_records)
        self.assertTrue(recon_before["reconciled"])
        captured_digest = recon_before["cumulative_digest"]

        rb = self.coord.rollback_recipe(1)
        self.assertEqual(rb["target_recipe_rev"], 1)
        self.assertIn(2, rb["wal_rolled_back_revs"])
        self.assertIn(2, rb["loop_purged_revs"])
        self.assertIn(2, rb["fence_retired_revs"])

        # First restart.
        coord_b = self._reopen()
        self.assertEqual(coord_b.status_summary()["active_recipe_rev"], 1)
        recon_b = coord_b.reconcile_coil_ledger("SC-OLD2", records=all_records)
        self.assertTrue(recon_b["reconciled"], recon_b)
        self.assertEqual(recon_b["snapshot_param_vector"], captured_vector)
        self.assertEqual(recon_b["cumulative_digest"], captured_digest)
        self.assertTrue(recon_b["trial_matches_cumulative"])
        keys = [row.idempotency_key for row in coord_b.wal_store.list_journal_shards(coil_id="SC-OLD2")]
        self.assertIn("k2-entry", keys)
        self.assertIn("k2-late", keys)
        self.assertTrue(all(h["committed"] for h in recon_b["admission_history"]))

        # Second restart is stable.
        coord_c = self._reopen()
        recon_c = coord_c.reconcile_coil_ledger("SC-OLD2", records=all_records)
        self.assertEqual(recon_c["snapshot_param_vector"], captured_vector)
        self.assertEqual(recon_c["cumulative_digest"], captured_digest)
        self.assertEqual(coord_c.status_summary()["active_recipe_rev"], 1)

        # After rollback+restart the rolled-back revision stays blocked.
        with self.assertRaises(StaleRecipeFenceError):
            coord_c.commit_coil_batch(
                "SC-OLD2", "stale-v2", "k2-stale-v2",
                recon_c["current_lock_rev"], _dicts(_single_coil(6, seed=9, coil_id="SC-OLD2", recipe_rev=2)),
            )

    # ------------------------------------------------------------------
    # 5. Concurrent switch while pinned in-furnace reports arrive
    # ------------------------------------------------------------------
    def test_concurrent_switch_keeps_pinned_entry_recipe(self) -> None:
        entry_locks = {}
        for i in range(4):
            data = _single_coil(6, seed=100 + i, coil_id=f"SC-CONC-{i}")
            res = self.coord.commit_coil_batch(
                f"SC-CONC-{i}", "entry", f"k-conc-entry-{i}", 0, _dicts(data)
            )
            self.assertTrue(res["committed"])
            entry_locks[i] = res["lock_rev"]

        barrier = threading.Barrier(5)
        results: dict[int, dict] = {}
        errors: list[str] = []

        def late(i: int) -> None:
            barrier.wait(timeout=5)
            try:
                data = _single_coil(6, seed=200 + i, coil_id=f"SC-CONC-{i}")
                results[i] = self.coord.commit_coil_batch(
                    f"SC-CONC-{i}", "late", f"k-conc-late-{i}", entry_locks[i], _dicts(data)
                )
            except Exception as exc:  # pragma: no cover - failure path reported below
                errors.append(f"{i}: {type(exc).__name__}: {exc}")

        def switch() -> None:
            barrier.wait(timeout=5)
            try:
                self.coord.activate_recipe(3, heating_target_c=840.0)
            except Exception as exc:  # pragma: no cover
                errors.append(f"switch: {type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=late, args=(i,)) for i in range(4)]
        sw = threading.Thread(target=switch)
        for t in threads + [sw]:
            t.start()
        for t in threads + [sw]:
            t.join(timeout=20)
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 4)
        for res in results.values():
            self.assertTrue(res["committed"], res)
            self.assertEqual(res["recipe_rev"], 1)
            self.assertTrue(res["pinned"])
        self.assertEqual(self.coord.wal_store.get_active_recipe().recipe_rev, 3)

    def test_http_router_concurrent_pinned_commits(self) -> None:
        router = AnnealHttpRouter(self.coord)
        for i in range(3):
            code, out = router.dispatch(
                "POST", "/api/v1/coils/enter",
                {"coil_id": f"SC-HTTP-C{i}", "recipe_rev": 1},
            )
            self.assertEqual(code, 200, out)
        self.coord.activate_recipe(2)
        outcomes: list[tuple[int, dict]] = []
        lock = threading.Lock()

        def post(i: int) -> None:
            records = _dicts(_single_coil(6, seed=300 + i, coil_id=f"SC-HTTP-C{i}"))
            code, out = router.dispatch(
                "POST", "/api/v1/coils/commit",
                {"coil_id": f"SC-HTTP-C{i}", "shard_id": "late",
                 "idempotency_key": f"http-conc-{i}", "expected_lock_rev": 0,
                 "records": records},
            )
            with lock:
                outcomes.append((code, out))

        threads = [threading.Thread(target=post, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)
        self.assertEqual(len(outcomes), 3)
        for code, out in outcomes:
            self.assertEqual(code, 200, out)
            self.assertEqual(out["recipe_rev"], 1)
            self.assertEqual(out["route"], "pinned_entry")

    def test_http_router_adjudication_gate_and_aliases(self) -> None:
        router = AnnealHttpRouter(self.coord)
        bad_trial = [
            d for d in _dicts(generate_coil_telemetry(18, seed=61, recipe_rev=2))
            if d["zone_code"] != "slow_cool"
        ]
        code, decision = router.dispatch(
            "POST", "/api/v1/recipes/adjudicate",
            {"recipe_rev": 2, "trial_records": bad_trial,
             "coil_roster": [{"coil_id": "SC-NEXT", "furnace_status": "WAITING"}, "SC-OLD"]},
        )
        self.assertEqual(code, 200)
        self.assertFalse(decision["activation_allowed"])
        self.assertIn("slow_cool", decision["missing_zones"])

        # The activate alias runs the same gate and reports the domain rejection as 400.
        code, blocked = router.dispatch(
            "POST", "/api/v1/recipes/switch",
            {"recipe_rev": 2, "trial_records": bad_trial},
        )
        self.assertEqual(code, 400)
        self.assertEqual(blocked["error"], "bad_request")
        self.assertEqual(self.coord.wal_store.get_active_recipe().recipe_rev, 1)

        # An explicit empty trial array is a valid adjudication input (all zones missing).
        code, empty_decision = router.dispatch(
            "POST", "/api/v1/recipes/readiness", {"recipe_rev": 3, "trial_records": []}
        )
        self.assertEqual(code, 200)
        self.assertFalse(empty_decision["activation_allowed"])
        self.assertEqual(set(empty_decision["missing_zones"]), set(["heating", "soaking", "slow_cool"]))

    # ------------------------------------------------------------------
    # 6. Fourfold-point budget + CLI replay
    # ------------------------------------------------------------------
    def test_fourfold_scale_budget_within_time_and_memory_caps(self) -> None:
        budget = self.coord.run_scale_budget(base_items=200, scale=4)
        self.assertTrue(budget["within_time_budget"], budget)
        self.assertTrue(budget["within_memory_budget"], budget)
        self.assertTrue(budget["within_budget"], budget)
        self.assertLessEqual(budget["time_ratio"], budget["time_limit_factor"])
        self.assertLessEqual(budget["memory_ratio"], budget["memory_limit_factor"])
        self.assertEqual(budget["scaled_items"], 800)

    def test_version_replay_cli_reports_all_invariants(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["version-replay"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "version-replay")
        self.assertTrue(payload["all_passed"], payload.get("diagnostics"))
        for name, ok in payload["checks"].items():
            self.assertTrue(ok, f"lifecycle check failed: {name}")

    def test_scale_budget_cli_returns_zero_within_caps(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["scale-budget", "--items", "120", "--scale", "4"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "scale-budget")
        self.assertTrue(payload["within_budget"], payload)


class TestLifecycleReplayMethod(unittest.TestCase):
    def test_standalone_replay_on_memory_coordinator(self) -> None:
        coord = AnnealBatchCoordinator(db_path=":memory:")
        try:
            report = coord.run_version_lifecycle_replay()
            self.assertTrue(report["all_passed"], report.get("diagnostics"))
            self.assertEqual(set(report["checks"]), {
                "coverage_gate_blocks_incomplete_trial",
                "pinned_old_coil_late_report_accepted",
                "complete_trial_adjudicates_coil_switch",
                "concurrent_switch_preserves_entry_recipe",
                "shuffled_batch_matches_full_trial",
                "rollback_restart_ledger_reproducible",
                "fourfold_scale_budget_within_limits",
            })
        finally:
            coord.close()


if __name__ == "__main__":
    unittest.main()
