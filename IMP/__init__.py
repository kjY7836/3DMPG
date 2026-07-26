"""IMP equilibrium molecular-pair generation package.

The package is intentionally self-contained under :mod:`IMP`.  It reuses the
project's pretrained ``EMolGNet`` as a read-only dependency, while all IMP data
handling, geometry, model heads, losses, and training code live here.
"""

from .data import IMPGroupedDataset, collate_imp_samples
from .modeling import IMPModelConfig, IMPPoseModel

__all__ = [
    "IMPGroupedDataset",
    "collate_imp_samples",
    "IMPModelConfig",
    "IMPPoseModel",
]
