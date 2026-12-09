"""M6 public facade for SQLite WAL annealing snapshot persistence."""

from .contracts import (
    AnnealRecipeRecord,
    CoilSnapshotRecord,
    OptimisticLockConflict,
    RecipeNotFoundError,
    RecipeRollbackReceipt,
    WalCommitReceipt,
    WalRetractReceipt,
    WalStoreError,
)
from .service import CoilSnapshotWalStore

__all__ = [
    "AnnealRecipeRecord",
    "CoilSnapshotRecord",
    "CoilSnapshotWalStore",
    "OptimisticLockConflict",
    "RecipeNotFoundError",
    "RecipeRollbackReceipt",
    "WalCommitReceipt",
    "WalRetractReceipt",
    "WalStoreError",
]
