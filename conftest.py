"""Pytest bootstrap: make the stdlib-only ``src/`` layout importable without PYTHONPATH.

The documented workflow still uses ``PYTHONPATH=src`` (and the Makefile sets it); this
conftest only removes the need to export it for plain ``pytest`` invocation.
"""

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
