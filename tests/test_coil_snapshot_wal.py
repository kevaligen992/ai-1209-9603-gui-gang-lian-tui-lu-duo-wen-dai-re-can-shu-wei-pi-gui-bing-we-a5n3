"""Unit tests for M6 coil_snapshot_wal SQLite WAL persistence, locking, and rollback."""

import tempfile
import unittest
from pathlib import Path

from anneal_zone_batch.coil_snapshot_wal import (
    CoilSnapshotWalStore,
    OptimisticLockConflict,
    RecipeNotFoundError,
)
from anneal_zone_batch.strip_bias_fence import StaleRecipeFenceError
from anneal_zone_batch.tension_accum_loop import TensionParameterState


class TestCoilSnapshotWal(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "anneal_test.sqlite3"
        self.store = CoilSnapshotWalStore(db_path=self.db_path)

    def tearDown(self) -> None:
        self.store.close()
        self.tmp_dir.cleanup()

    def test_file_backed_store_enables_wal_mode(self) -> None:
        self.assertEqual(self.store.journal_mode, "wal")
        active = self.store.get_active_recipe()
        self.assertEqual(active.recipe_rev, 1)

    def test_optimistic_lock_conflict_blocks_stale_writer(self) -> None:
        st = TensionParameterState(recipe_rev=1, heating_gain=1.05, step_count=1)
        receipt = self.store.commit_coil_shard("SC-01", "sh-1", "key-1", 0, st, "dig-1")
        self.assertEqual(receipt.lock_rev, 1)

        with self.assertRaises(OptimisticLockConflict):
            self.store.commit_coil_shard("SC-01", "sh-2", "key-2", 0, st, "dig-2")

    def test_idempotency_key_deduplicates_duplicate_commit(self) -> None:
        st1 = TensionParameterState(recipe_rev=1, heating_gain=1.08, step_count=1)
        r1 = self.store.commit_coil_shard("SC-02", "sh-1", "idem-dup", 0, st1, "dig-a")
        r2 = self.store.commit_coil_shard("SC-02", "sh-1", "idem-dup", 0, st1, "dig-a")
        self.assertFalse(r1.deduplicated)
        self.assertTrue(r2.deduplicated)
        self.assertEqual(r1.lock_rev, r2.lock_rev)
        snap = self.store.get_coil_snapshot("SC-02")
        self.assertIsNotNone(snap)
        self.assertEqual(snap.lock_rev, 1)

    def test_late_shard_retraction_restores_prior_snapshot_state(self) -> None:
        st1 = TensionParameterState(recipe_rev=1, heating_gain=1.04, step_count=1)
        st2 = TensionParameterState(recipe_rev=1, heating_gain=1.29, step_count=2)
        self.store.commit_coil_shard("SC-03", "sh-1", "k-1", 0, st1, "d-1")
        self.store.commit_coil_shard("SC-03", "sh-2", "k-2", 1, st2, "d-2")

        ret = self.store.retract_coil_shard("SC-03", "sh-2", expected_lock_rev=2)
        self.assertEqual(ret.new_lock_rev, 3)
        self.assertAlmostEqual(ret.restored_state.heating_gain, 1.04, places=12)
        snap = self.store.get_coil_snapshot("SC-03")
        self.assertIsNotNone(snap)
        self.assertAlmostEqual(snap.param_state.heating_gain, 1.04, places=12)

    def test_stale_recipe_commit_rejected_against_active_recipe(self) -> None:
        self.store.register_recipe(2, heating_target_c=835.0)
        stale_state = TensionParameterState(recipe_rev=1, heating_gain=1.02, step_count=1)
        with self.assertRaises(StaleRecipeFenceError):
            self.store.commit_coil_shard("SC-04", "sh-1", "k-stale", 0, stale_state, "d-stale")

    def test_rollback_recipe_retracts_newer_commits_and_unknown_rev_raises(self) -> None:
        s1 = TensionParameterState(recipe_rev=1, heating_gain=1.03, step_count=1)
        self.store.commit_coil_shard("SC-05", "sh-v1", "k-v1", 0, s1, "d-v1")
        self.store.register_recipe(2, heating_target_c=840.0)
        s2 = TensionParameterState(recipe_rev=2, heating_gain=1.55, step_count=2)
        self.store.commit_coil_shard("SC-05", "sh-v2", "k-v2", 1, s2, "d-v2")

        rb = self.store.rollback_recipe(1)
        self.assertEqual(rb.rolled_back_revs, (2,))
        self.assertEqual(rb.retracted_commits, 1)
        self.assertIn("SC-05", rb.affected_coils)
        snap = self.store.get_coil_snapshot("SC-05")
        self.assertIsNotNone(snap)
        self.assertEqual(snap.recipe_rev, 1)
        self.assertAlmostEqual(snap.param_state.heating_gain, 1.03, places=12)

        with self.assertRaises(RecipeNotFoundError):
            self.store.rollback_recipe(99)
