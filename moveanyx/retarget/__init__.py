"""Motion retargeting backends for MoveAnyX.

Only the lightweight contracts are imported eagerly.  Optional backends expose
their heavy dependencies behind constructors in their own modules.
"""

from .base import (
    ContactInterval,
    MotionSource,
    ObjectTrack,
    RetargetBackend,
    RetargetBackendUnavailable,
    RetargetRequest,
    RetargetResult,
    RetargetStage,
    RetargetStatus,
    retarget_motion,
)
from .refinement.backend import MoveAnyXBackend
from .hoi_retarget import HoiRetargetBackend, HoiRetargetConfig
from .hoi_nav import (
    HoiNavRetargetJob,
    prepare_and_retarget_hoi_nav,
    prepare_hiphi_hoi_nav_job,
    retarget_hiphi_hoi_nav,
    retarget_hoi_nav,
)
from .source import SMPLX_HOI_FORMAT, convert_smplx_npz_to_hoi_source, write_smplx_hoi_source
from moveanyx.retarget.hiphi.hiphi_pipeline import (
    HiphiRetargetConfig, HiphiRetargetExecutor, HiphiRetargetResult,
    retarget_hiphi_action,
)
from .adapters import AdaptedMotion, MotionSourceAdapter, PreparedMotionSource, prepare_motion_source

__all__ = [
    "ContactInterval",
    "MotionSource",
    "ObjectTrack",
    "RetargetBackend",
    "RetargetBackendUnavailable",
    "RetargetRequest",
    "RetargetResult",
    "RetargetStage",
    "RetargetStatus",
    "retarget_motion",
    "MoveAnyXBackend",
    "HoiRetargetBackend",
    "HoiRetargetConfig",
    "HoiNavRetargetJob",
    "retarget_hoi_nav",
    "prepare_and_retarget_hoi_nav",
    "prepare_hiphi_hoi_nav_job",
    "retarget_hiphi_hoi_nav",
    "SMPLX_HOI_FORMAT",
    "convert_smplx_npz_to_hoi_source",
    "write_smplx_hoi_source",
    "HiphiRetargetConfig",
    "HiphiRetargetExecutor",
    "HiphiRetargetResult",
    "retarget_hiphi_action",
    "AdaptedMotion",
    "MotionSourceAdapter",
    "PreparedMotionSource",
    "prepare_motion_source",
]
