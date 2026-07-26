"""Compatibility entrypoint for the current unified model.

The implementation lives in ``models.unified_model``.  This module keeps old
``from unified_model import ...`` scripts working when run from conformationgen.
"""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.unified_model import *  # noqa: F401,F403,E402

