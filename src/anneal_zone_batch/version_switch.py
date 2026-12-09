"""Module-level entry point for the recipe-switch lifecycle replay.

The canonical implementation is ``AnnealBatchCoordinator.run_version_lifecycle_replay``;
this module offers a convenient function for scripts and tests that prefer a
db-path-first entry point.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from .coordinator import AnnealBatchCoordinator


def run_version_lifecycle_replay(db_path: str | Path = ":memory:") -> Dict[str, Any]:
    """Open a coordinator on ``db_path`` and run the full switch/rollback/restart replay."""
    coord = AnnealBatchCoordinator(db_path=db_path)
    try:
        return coord.run_version_lifecycle_replay()
    finally:
        coord.close()
