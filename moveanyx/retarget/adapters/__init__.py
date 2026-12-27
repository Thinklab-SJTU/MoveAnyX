"""Raw motion to canonical SMPL-X, independent of the target robot."""
from .amass import AMASSAdapter
from .base import AdaptedMotion, MotionSourceAdapter, PreparedMotionSource
from .bedlam2 import BEDLAM2Adapter
from .hiphi import HiPHIAdapter
from .mixamo import MixamoAdapter
from .prepare import BUILTIN_ADAPTERS, prepare_motion_source
from .smplx import SMPLXAdapter

__all__ = [
    "AdaptedMotion", "MotionSourceAdapter", "PreparedMotionSource",
    "SMPLXAdapter", "AMASSAdapter", "BEDLAM2Adapter", "HiPHIAdapter",
    "MixamoAdapter", "BUILTIN_ADAPTERS", "prepare_motion_source",
]
