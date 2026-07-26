"""Backward-compatible alias for the unified conformer fine-tuning wrapper.

The EMolGNet-specific fine-tuner duplicated almost all of ``conf_gen_model`` and
drifted from the current unified backbone.  Import the unified implementation
instead so old entrypoints keep working without maintaining two training paths.
"""

from __future__ import annotations

from conf_gen_model import *  # noqa: F401,F403

