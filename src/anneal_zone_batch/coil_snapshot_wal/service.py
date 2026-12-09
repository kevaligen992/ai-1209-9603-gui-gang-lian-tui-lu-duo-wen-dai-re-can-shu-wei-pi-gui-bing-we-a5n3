"""SQLite WAL snapshot store with BEGIN IMMEDIATE locking, idempotency, and rollback."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from anneal_zone_batch.strip_bias_fence.contracts import StaleRecipeFenceError
from anneal_zone_batch.tension_accum_loop.contracts import TensionParameterState

from .contracts import (
    AnnealRecipeRecord,
    CoilEntryRecord,
    CoilSnapshotRecord,
    JournalShardEntry,
    OptimisticLockConflict,
    RecipeNotFoundError,
    RecipeRollbackReceipt,
    WalCommitReceipt,
    WalRetractReceipt,
    WalStoreError,
)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _serialize_state(state: TensionParameterState) -> str:
    payload = {
        "recipe_rev": state.recipe_rev,
        "heating_gain": state.heating_gain,
        "soaking_trim": state.soaking_trim,
        "slow_cool_tension": state.slow_cool_tension,
        "residual_stress_bias": state.residual_stress_bias,
        "step_count": state.step_count,
        "last_grad_norm": state.last_grad_norm,
        "clipped_steps": state.clipped_steps,
    }
    return json.dumps(payload, sort_keys=True)


def _deserialize_state(payload: str) -> TensionParameterState:
    raw = json.loads(payload)
    return TensionParameterState(
        recipe_rev=int(raw["recipe_rev"]),
        heating_gain=float(raw["heating_gain"]),
        soaking_trim=float(raw["soaking_trim"]),
        slow_cool_tension=float(raw["slow_cool_tension"]),
        residual_stress_bias=float(raw["residual_stress_bias"]),
        step_count=int(raw["step_count"]),
        last_grad_norm=float(raw.get("last_grad_norm", 0.0)),
        clipped_steps=int(raw.get("clipped_steps", 0)),
    )


# Public alias for ledger replay layers.
deserialize_tension_state = _deserialize_state


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS anneal_recipes (
    recipe_rev INTEGER PRIMARY KEY,
    heating_target_c REAL NOT NULL,
    soaking_target_c REAL NOT NULL,
    slow_cool_target_c REAL NOT NULL,
    nominal_tension_mpa REAL NOT NULL,
    status TEXT NOT NULL,
    created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS coil_accum_snapshots (
    coil_id TEXT PRIMARY KEY,
    recipe_rev INTEGER NOT NULL,
    lock_rev INTEGER NOT NULL,
    heating_gain REAL NOT NULL,
    soaking_trim REAL NOT NULL,
    slow_cool_tension REAL NOT NULL,
    residual_stress_bias REAL NOT NULL,
    step_count INTEGER NOT NULL,
    reduction_digest TEXT NOT NULL,
    updated_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS commit_journal (
    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
    idempotency_key TEXT NOT NULL UNIQUE,
    coil_id TEXT NOT NULL,
    shard_id TEXT NOT NULL,
    recipe_rev INTEGER NOT NULL,
    lock_rev_after INTEGER NOT NULL,
    status TEXT NOT NULL,
    param_json TEXT NOT NULL,
    reduction_digest TEXT NOT NULL,
    created_at_ms INTEGER NOT NULL,
    envelope_json TEXT NOT NULL DEFAULT '',
    admission_json TEXT NOT NULL DEFAULT '',
    coil_entry_rev INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS coil_entry_registry (
    coil_id TEXT PRIMARY KEY,
    entry_recipe_rev INTEGER NOT NULL,
    entry_shard_id TEXT NOT NULL DEFAULT '',
    coil_status TEXT NOT NULL DEFAULT 'IN_FURNACE',
    created_at_ms INTEGER NOT NULL,
    updated_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS recipe_adjudications (
    recipe_rev INTEGER PRIMARY KEY,
    activation_allowed INTEGER NOT NULL,
    report_json TEXT NOT NULL,
    created_at_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_commit_journal_coil_seq
    ON commit_journal(coil_id, seq_id);
CREATE INDEX IF NOT EXISTS idx_commit_journal_rev_seq
    ON commit_journal(recipe_rev, seq_id);
"""

_JOURNAL_MIGRATION_COLUMNS = (
    ("envelope_json", "TEXT NOT NULL DEFAULT ''"),
    ("admission_json", "TEXT NOT NULL DEFAULT ''"),
    ("coil_entry_rev", "INTEGER NOT NULL DEFAULT 0"),
)


class CoilSnapshotWalStore:
    """Thread-safe SQLite WAL repository for annealing recipes and coil snapshots."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._init_schema()

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> str:
        with self._lock:
            cur = self._conn.cursor()
            mode_row = cur.execute("PRAGMA journal_mode=WAL").fetchone()
            mode = str(mode_row[0]).lower() if mode_row else "unknown"
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute("PRAGMA busy_timeout=5000")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.executescript(_SCHEMA_SQL)
            self._migrate_journal_columns_unlocked(cur)
            if cur.execute("SELECT COUNT(*) FROM anneal_recipes").fetchone()[0] == 0:
                cur.execute(
                    "INSERT INTO anneal_recipes VALUES (1, 820.0, 850.0, 610.0, 24.0, 'ACTIVE', ?)",
                    (_now_ms(),),
                )
            return mode

    def _migrate_journal_columns_unlocked(self, cur: sqlite3.Cursor) -> None:
        """Add columns introduced by the coil-affinity/ledger-replay layer to older DB files."""
        existing = {str(row["name"]) for row in cur.execute("PRAGMA table_info(commit_journal)").fetchall()}
        for column, declaration in _JOURNAL_MIGRATION_COLUMNS:
            if column not in existing:
                cur.execute(f"ALTER TABLE commit_journal ADD COLUMN {column} {declaration}")

    def _active_rev_unlocked(self) -> int:
        row = self._conn.execute(
            "SELECT recipe_rev FROM anneal_recipes WHERE status = 'ACTIVE' ORDER BY recipe_rev DESC LIMIT 1"
        ).fetchone()
        return int(row["recipe_rev"]) if row else 1

    def _upsert_snapshot_unlocked(
        self, coil_id: str, lock_rev: int, state: TensionParameterState, digest: str, now_ms: int
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO coil_accum_snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(coil_id) DO UPDATE SET
                recipe_rev=excluded.recipe_rev, lock_rev=excluded.lock_rev,
                heating_gain=excluded.heating_gain, soaking_trim=excluded.soaking_trim,
                slow_cool_tension=excluded.slow_cool_tension,
                residual_stress_bias=excluded.residual_stress_bias,
                step_count=excluded.step_count, reduction_digest=excluded.reduction_digest,
                updated_at_ms=excluded.updated_at_ms
            """,
            (
                coil_id, state.recipe_rev, lock_rev, state.heating_gain, state.soaking_trim,
                state.slow_cool_tension, state.residual_stress_bias, state.step_count, digest, now_ms,
            ),
        )

    def _restore_from_journal_unlocked(self, coil_id: str, max_recipe_rev: int) -> tuple[TensionParameterState, str]:
        row = self._conn.execute(
            "SELECT param_json, reduction_digest FROM commit_journal "
            "WHERE coil_id = ? AND status = 'COMMITTED' AND recipe_rev <= ? ORDER BY seq_id DESC LIMIT 1",
            (coil_id, max_recipe_rev),
        ).fetchone()
        if row is not None:
            return _deserialize_state(str(row["param_json"])), str(row["reduction_digest"])
        return TensionParameterState(recipe_rev=max_recipe_rev), ""

    def get_active_recipe(self) -> AnnealRecipeRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM anneal_recipes WHERE status = 'ACTIVE' ORDER BY recipe_rev DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise WalStoreError("no ACTIVE annealing recipe found")
            return AnnealRecipeRecord(
                recipe_rev=int(row["recipe_rev"]),
                heating_target_c=float(row["heating_target_c"]),
                soaking_target_c=float(row["soaking_target_c"]),
                slow_cool_target_c=float(row["slow_cool_target_c"]),
                nominal_tension_mpa=float(row["nominal_tension_mpa"]),
                status=str(row["status"]),
                created_at_ms=int(row["created_at_ms"]),
            )

    def register_recipe(
        self,
        recipe_rev: int,
        heating_target_c: float = 820.0,
        soaking_target_c: float = 850.0,
        slow_cool_target_c: float = 610.0,
        nominal_tension_mpa: float = 24.0,
    ) -> AnnealRecipeRecord:
        if recipe_rev < 1:
            raise WalStoreError("recipe_rev must be >= 1")
        now = _now_ms()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "UPDATE anneal_recipes SET status = 'SUPERSEDED' WHERE status = 'ACTIVE' AND recipe_rev < ?",
                    (recipe_rev,),
                )
                self._conn.execute(
                    "INSERT INTO anneal_recipes VALUES (?, ?, ?, ?, ?, 'ACTIVE', ?) "
                    "ON CONFLICT(recipe_rev) DO UPDATE SET heating_target_c=excluded.heating_target_c, "
                    "soaking_target_c=excluded.soaking_target_c, slow_cool_target_c=excluded.slow_cool_target_c, "
                    "nominal_tension_mpa=excluded.nominal_tension_mpa, status='ACTIVE'",
                    (recipe_rev, heating_target_c, soaking_target_c, slow_cool_target_c, nominal_tension_mpa, now),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return self.get_active_recipe()

    def get_coil_snapshot(self, coil_id: str) -> Optional[CoilSnapshotRecord]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM coil_accum_snapshots WHERE coil_id = ?", (coil_id,)).fetchone()
            if row is None:
                return None
            state = TensionParameterState(
                recipe_rev=int(row["recipe_rev"]),
                heating_gain=float(row["heating_gain"]),
                soaking_trim=float(row["soaking_trim"]),
                slow_cool_tension=float(row["slow_cool_tension"]),
                residual_stress_bias=float(row["residual_stress_bias"]),
                step_count=int(row["step_count"]),
            )
            return CoilSnapshotRecord(
                coil_id=str(row["coil_id"]),
                recipe_rev=int(row["recipe_rev"]),
                lock_rev=int(row["lock_rev"]),
                param_state=state,
                reduction_digest=str(row["reduction_digest"]),
                updated_at_ms=int(row["updated_at_ms"]),
            )

    def commit_coil_shard(
        self,
        coil_id: str,
        shard_id: str,
        idempotency_key: str,
        expected_lock_rev: int,
        param_state: TensionParameterState,
        reduction_digest: str,
        envelope_json: str = "",
        admission_json: str = "",
        coil_entry_rev: int = 0,
    ) -> WalCommitReceipt:
        """Persist coil state atomically under BEGIN IMMEDIATE, idempotency, and optimistic locking.

        When ``coil_entry_rev`` equals ``param_state.recipe_rev`` and the coil is bound to that
        entry revision (a superseded but not rolled-back recipe), the write is admitted as a
        pinned in-furnace-coil supplementary report even while a newer recipe is globally active.
        """
        if not idempotency_key.strip():
            raise WalStoreError("idempotency_key must be non-empty")
        now = _now_ms()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM commit_journal WHERE idempotency_key = ?", (idempotency_key,)
                ).fetchone()
                if existing is not None:
                    self._conn.execute("COMMIT")
                    return WalCommitReceipt(
                        coil_id=str(existing["coil_id"]),
                        shard_id=str(existing["shard_id"]),
                        idempotency_key=idempotency_key,
                        recipe_rev=int(existing["recipe_rev"]),
                        lock_rev=int(existing["lock_rev_after"]),
                        deduplicated=True,
                        status=str(existing["status"]),
                    )

                active_rev = self._active_rev_unlocked()
                pinned_rev = int(coil_entry_rev or 0)
                pinned_admitted = False
                if param_state.recipe_rev != active_rev:
                    if pinned_rev and pinned_rev == param_state.recipe_rev:
                        entry_row = self._conn.execute(
                            "SELECT entry_recipe_rev FROM coil_entry_registry WHERE coil_id = ?",
                            (coil_id,),
                        ).fetchone()
                        recipe_row = self._conn.execute(
                            "SELECT status FROM anneal_recipes WHERE recipe_rev = ?",
                            (pinned_rev,),
                        ).fetchone()
                        if (
                            entry_row is not None
                            and int(entry_row["entry_recipe_rev"]) == pinned_rev
                            and recipe_row is not None
                            and str(recipe_row["status"]) != "ROLLED_BACK"
                        ):
                            pinned_admitted = True
                    if not pinned_admitted:
                        raise StaleRecipeFenceError(
                            f"WAL commit rejected: recipe_rev={param_state.recipe_rev} != "
                            f"active_rev={active_rev}"
                            + (f" (pinned_entry_rev={pinned_rev})" if pinned_rev else "")
                        )

                snap = self._conn.execute(
                    "SELECT lock_rev FROM coil_accum_snapshots WHERE coil_id = ?", (coil_id,)
                ).fetchone()
                current_lock = int(snap["lock_rev"]) if snap is not None else 0
                if expected_lock_rev != current_lock:
                    raise OptimisticLockConflict(
                        f"coil={coil_id} expected_lock_rev={expected_lock_rev} != current={current_lock}"
                    )

                next_lock = current_lock + 1
                self._upsert_snapshot_unlocked(coil_id, next_lock, param_state, reduction_digest, now)
                self._conn.execute(
                    "INSERT INTO commit_journal (idempotency_key, coil_id, shard_id, recipe_rev, "
                    "lock_rev_after, status, param_json, reduction_digest, created_at_ms, "
                    "envelope_json, admission_json, coil_entry_rev) "
                    "VALUES (?, ?, ?, ?, ?, 'COMMITTED', ?, ?, ?, ?, ?, ?)",
                    (
                        idempotency_key, coil_id, shard_id, param_state.recipe_rev,
                        next_lock, _serialize_state(param_state), reduction_digest, now,
                        envelope_json or "", admission_json or "",
                        pinned_rev if pinned_admitted else 0,
                    ),
                )
                self._conn.execute("COMMIT")
                return WalCommitReceipt(
                    coil_id=coil_id, shard_id=shard_id, idempotency_key=idempotency_key,
                    recipe_rev=param_state.recipe_rev, lock_rev=next_lock,
                    deduplicated=False, status="COMMITTED",
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def retract_coil_shard(self, coil_id: str, shard_id: str, expected_lock_rev: int) -> WalRetractReceipt:
        """Retract a late/corrupted shard commit and restore coil snapshot from remaining history."""
        now = _now_ms()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                snap = self._conn.execute(
                    "SELECT lock_rev FROM coil_accum_snapshots WHERE coil_id = ?", (coil_id,)
                ).fetchone()
                if snap is None:
                    raise WalStoreError(f"cannot retract unknown coil_id={coil_id}")
                current_lock = int(snap["lock_rev"])
                if expected_lock_rev != current_lock:
                    raise OptimisticLockConflict(
                        f"retract conflict for {coil_id}: expected={expected_lock_rev}, current={current_lock}"
                    )

                rows = self._conn.execute(
                    "SELECT idempotency_key FROM commit_journal "
                    "WHERE coil_id = ? AND shard_id = ? AND status = 'COMMITTED'",
                    (coil_id, shard_id),
                ).fetchall()
                retracted_keys = tuple(str(r["idempotency_key"]) for r in rows)
                if not retracted_keys:
                    raise WalStoreError(f"no COMMITTED journal rows found for {coil_id}/{shard_id}")

                self._conn.execute(
                    "UPDATE commit_journal SET status = 'RETRACTED' "
                    "WHERE coil_id = ? AND shard_id = ? AND status = 'COMMITTED'",
                    (coil_id, shard_id),
                )
                restored, digest = self._restore_from_journal_unlocked(coil_id, self._active_rev_unlocked())
                next_lock = current_lock + 1
                self._upsert_snapshot_unlocked(coil_id, next_lock, restored, digest, now)
                self._conn.execute("COMMIT")
                return WalRetractReceipt(
                    coil_id=coil_id, shard_id=shard_id, retracted_keys=retracted_keys,
                    new_lock_rev=next_lock, restored_state=restored,
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_recipe(self, target_recipe_rev: int) -> RecipeRollbackReceipt:
        """Roll back active recipe revision and isolate invalidated snapshots/commits."""
        now = _now_ms()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if self._conn.execute(
                    "SELECT 1 FROM anneal_recipes WHERE recipe_rev = ?", (target_recipe_rev,)
                ).fetchone() is None:
                    raise RecipeNotFoundError(f"target_recipe_rev={target_recipe_rev} does not exist")

                newer = self._conn.execute(
                    "SELECT recipe_rev FROM anneal_recipes WHERE recipe_rev > ? ORDER BY recipe_rev ASC",
                    (target_recipe_rev,),
                ).fetchall()
                rolled_back_revs = tuple(int(r["recipe_rev"]) for r in newer)

                self._conn.execute("UPDATE anneal_recipes SET status = 'ROLLED_BACK' WHERE recipe_rev > ?", (target_recipe_rev,))
                self._conn.execute("UPDATE anneal_recipes SET status = 'ACTIVE' WHERE recipe_rev = ?", (target_recipe_rev,))
                cur = self._conn.execute(
                    "UPDATE commit_journal SET status = 'RETRACTED' WHERE recipe_rev > ? AND status = 'COMMITTED'",
                    (target_recipe_rev,),
                )
                retracted_count = int(cur.rowcount or 0)

                stale_snaps = self._conn.execute(
                    "SELECT coil_id, lock_rev FROM coil_accum_snapshots WHERE recipe_rev > ?", (target_recipe_rev,)
                ).fetchall()
                affected_coils: List[str] = []
                for snap in stale_snaps:
                    cid = str(snap["coil_id"])
                    affected_coils.append(cid)
                    restored, digest = self._restore_from_journal_unlocked(cid, target_recipe_rev)
                    self._upsert_snapshot_unlocked(cid, int(snap["lock_rev"]) + 1, restored, digest, now)

                self._conn.execute("COMMIT")
                return RecipeRollbackReceipt(
                    target_recipe_rev=target_recipe_rev,
                    rolled_back_revs=rolled_back_revs,
                    retracted_commits=retracted_count,
                    affected_coils=tuple(sorted(affected_coils)),
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------------
    # Coil entry affinity, activation adjudications, and ledger replay
    # ------------------------------------------------------------------

    def register_coil_entry(
        self,
        coil_id: str,
        entry_recipe_rev: int,
        entry_shard_id: str = "",
        coil_status: str = "IN_FURNACE",
    ) -> CoilEntryRecord:
        """Bind a coil to the recipe revision active when it entered the furnace.

        The entry revision is immutable on first registration; repeated calls are idempotent and
        may only refresh the operational status / entry shard label.
        """
        if not coil_id.strip():
            raise WalStoreError("coil_id must be non-empty")
        if int(entry_recipe_rev) < 1:
            raise WalStoreError("entry_recipe_rev must be >= 1")
        now = _now_ms()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO coil_entry_registry
                    (coil_id, entry_recipe_rev, entry_shard_id, coil_status,
                     created_at_ms, updated_at_ms)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(coil_id) DO UPDATE SET
                    coil_status = excluded.coil_status,
                    entry_shard_id = CASE
                        WHEN excluded.entry_shard_id = '' THEN coil_entry_registry.entry_shard_id
                        ELSE excluded.entry_shard_id
                    END,
                    updated_at_ms = excluded.updated_at_ms
                """,
                (coil_id, int(entry_recipe_rev), entry_shard_id, coil_status, now, now),
            )
            record = self.get_coil_entry(coil_id)
        if record is None:  # pragma: no cover - defensive
            raise WalStoreError(f"failed to register coil entry for {coil_id}")
        return record

    def update_coil_status(self, coil_id: str, coil_status: str) -> Optional[CoilEntryRecord]:
        """Update a coil's furnace lifecycle status (e.g. RELEASED after exit)."""
        now = _now_ms()
        with self._lock:
            self._conn.execute(
                "UPDATE coil_entry_registry SET coil_status = ?, updated_at_ms = ? WHERE coil_id = ?",
                (coil_status, now, coil_id),
            )
        return self.get_coil_entry(coil_id)

    def get_coil_entry(self, coil_id: str) -> Optional[CoilEntryRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM coil_entry_registry WHERE coil_id = ?", (coil_id,)
            ).fetchone()
        if row is None:
            return None
        return CoilEntryRecord(
            coil_id=str(row["coil_id"]),
            entry_recipe_rev=int(row["entry_recipe_rev"]),
            entry_shard_id=str(row["entry_shard_id"] or ""),
            coil_status=str(row["coil_status"]),
            created_at_ms=int(row["created_at_ms"]),
            updated_at_ms=int(row["updated_at_ms"]),
        )

    def list_coil_entries(self, coil_status: Optional[str] = None) -> Tuple[CoilEntryRecord, ...]:
        with self._lock:
            if coil_status is None:
                rows = self._conn.execute(
                    "SELECT * FROM coil_entry_registry ORDER BY created_at_ms, coil_id"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM coil_entry_registry WHERE coil_status = ? "
                    "ORDER BY created_at_ms, coil_id",
                    (coil_status,),
                ).fetchall()
        return tuple(
            CoilEntryRecord(
                coil_id=str(r["coil_id"]),
                entry_recipe_rev=int(r["entry_recipe_rev"]),
                entry_shard_id=str(r["entry_shard_id"] or ""),
                coil_status=str(r["coil_status"]),
                created_at_ms=int(r["created_at_ms"]),
                updated_at_ms=int(r["updated_at_ms"]),
            )
            for r in rows
        )

    def list_recipe_records(self) -> Tuple[AnnealRecipeRecord, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM anneal_recipes ORDER BY recipe_rev ASC"
            ).fetchall()
        return tuple(
            AnnealRecipeRecord(
                recipe_rev=int(r["recipe_rev"]),
                heating_target_c=float(r["heating_target_c"]),
                soaking_target_c=float(r["soaking_target_c"]),
                slow_cool_target_c=float(r["slow_cool_target_c"]),
                nominal_tension_mpa=float(r["nominal_tension_mpa"]),
                status=str(r["status"]),
                created_at_ms=int(r["created_at_ms"]),
            )
            for r in rows
        )

    def get_recipe_status(self, recipe_rev: int) -> Optional[str]:
        with self._lock:
            row = self._conn.execute(
                "SELECT status FROM anneal_recipes WHERE recipe_rev = ?", (int(recipe_rev),)
            ).fetchone()
        return str(row["status"]) if row is not None else None

    def save_adjudication(self, recipe_rev: int, activation_allowed: bool, report: Mapping[str, Any]) -> None:
        """Persist a recipe activation adjudication report so the ruling survives restart."""
        now = _now_ms()
        payload = json.dumps(report, ensure_ascii=False, sort_keys=True)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO recipe_adjudications (recipe_rev, activation_allowed, report_json, created_at_ms)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(recipe_rev) DO UPDATE SET
                    activation_allowed = excluded.activation_allowed,
                    report_json = excluded.report_json,
                    created_at_ms = excluded.created_at_ms
                """,
                (int(recipe_rev), 1 if activation_allowed else 0, payload, now),
            )

    def get_adjudication(self, recipe_rev: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT report_json, activation_allowed FROM recipe_adjudications WHERE recipe_rev = ?",
                (int(recipe_rev),),
            ).fetchone()
        if row is None:
            return None
        report = json.loads(str(row["report_json"]))
        report.setdefault("activation_allowed", bool(int(row["activation_allowed"])))
        return report

    def list_journal_shards(self, coil_id: Optional[str] = None) -> Tuple[JournalShardEntry, ...]:
        """Return journal rows in append order, optionally filtered to one coil."""
        with self._lock:
            if coil_id is None:
                rows = self._conn.execute(
                    "SELECT * FROM commit_journal ORDER BY seq_id ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM commit_journal WHERE coil_id = ? ORDER BY seq_id ASC",
                    (coil_id,),
                ).fetchall()
        return tuple(
            JournalShardEntry(
                seq_id=int(r["seq_id"]),
                idempotency_key=str(r["idempotency_key"]),
                coil_id=str(r["coil_id"]),
                shard_id=str(r["shard_id"]),
                recipe_rev=int(r["recipe_rev"]),
                lock_rev_after=int(r["lock_rev_after"]),
                status=str(r["status"]),
                param_json=str(r["param_json"]),
                reduction_digest=str(r["reduction_digest"]),
                envelope_json=str(r["envelope_json"] or ""),
                admission_json=str(r["admission_json"] or ""),
                coil_entry_rev=int(r["coil_entry_rev"] or 0),
                created_at_ms=int(r["created_at_ms"]),
            )
            for r in rows
        )

    def latest_committed_param_by_rev(self) -> Dict[int, TensionParameterState]:
        """Rebuild the per-revision tension ledger tail from the newest COMMITTED journal row."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT j.recipe_rev AS recipe_rev, j.param_json AS param_json
                FROM commit_journal j
                JOIN (
                    SELECT recipe_rev, MAX(seq_id) AS max_seq
                    FROM commit_journal
                    WHERE status = 'COMMITTED'
                    GROUP BY recipe_rev
                ) latest ON j.seq_id = latest.max_seq
                """
            ).fetchall()
        return {int(r["recipe_rev"]): _deserialize_state(str(r["param_json"])) for r in rows}
