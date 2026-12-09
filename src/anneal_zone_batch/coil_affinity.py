"""Compatibility facade for coil entry-recipe affinity records."""

from .coil_snapshot_wal.contracts import CoilEntryRecord, JournalShardEntry
from .coil_snapshot_wal.service import CoilSnapshotWalStore

__all__ = ["CoilEntryRecord", "CoilSnapshotWalStore", "JournalShardEntry"]
