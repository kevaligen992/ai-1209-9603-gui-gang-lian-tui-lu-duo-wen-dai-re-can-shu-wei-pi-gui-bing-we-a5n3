"""Public contracts for SQLite WAL coil snapshot storage and optimistic locking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from anneal_zone_batch.tension_accum_loop.contracts import TensionParameterState


class WalStoreError(RuntimeError):
    """Base error for SQLite WAL annealing snapshot operations."""


class OptimisticLockConflict(WalStoreError):
    """Raised when expected_lock_rev does not match current persisted lock_rev."""


class RecipeNotFoundError(WalStoreError):
    """Raised when a target annealing recipe revision does not exist."""


@dataclass(frozen=True)
class AnnealRecipeRecord:
    """Versioned continuous annealing furnace thermal & tension recipe."""

    recipe_rev: int
    heating_target_c: float
    soaking_target_c: float
    slow_cool_target_c: float
    nominal_tension_mpa: float
    status: str
    created_at_ms: int


@dataclass(frozen=True)
class CoilSnapshotRecord:
    """Persisted steady-state coil parameter snapshot with optimistic lock revision."""

    coil_id: str
    recipe_rev: int
    lock_rev: int
    param_state: TensionParameterState
    reduction_digest: str
    updated_at_ms: int


@dataclass(frozen=True)
class WalCommitReceipt:
    """Receipt returned after an atomic or deduplicated WAL shard commit."""

    coil_id: str
    shard_id: str
    idempotency_key: str
    recipe_rev: int
    lock_rev: int
    deduplicated: bool
    status: str


@dataclass(frozen=True)
class WalRetractReceipt:
    """Receipt returned after retracting a committed shard and rebuilding snapshot."""

    coil_id: str
    shard_id: str
    retracted_keys: Tuple[str, ...]
    new_lock_rev: int
    restored_state: TensionParameterState


@dataclass(frozen=True)
class RecipeRollbackReceipt:
    """Receipt describing cross-coil WAL state isolation during recipe rollback."""

    target_recipe_rev: int
    rolled_back_revs: Tuple[int, ...]
    retracted_commits: int
    affected_coils: Tuple[str, ...]


@dataclass(frozen=True)
class CoilEntryRecord:
    """Immutable coil-to-entry-recipe binding established when a coil enters the line."""

    coil_id: str
    entry_recipe_rev: int
    entry_shard_id: str
    coil_status: str
    created_at_ms: int
    updated_at_ms: int


@dataclass(frozen=True)
class JournalShardEntry:
    """One append-only commit journal row exposed for ledger replay and reconciliation."""

    seq_id: int
    idempotency_key: str
    coil_id: str
    shard_id: str
    recipe_rev: int
    lock_rev_after: int
    status: str
    param_json: str
    reduction_digest: str
    envelope_json: str = ""
    admission_json: str = ""
    coil_entry_rev: int = 0
    created_at_ms: int = 0
