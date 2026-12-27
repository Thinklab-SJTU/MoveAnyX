"""Files that already contain SMPL-X parameters."""
from pathlib import Path

from ..base import MotionSource
from .base import AdaptedMotion, MotionSourceAdapter


class SMPLXAdapter(MotionSourceAdapter):
    """Prepared NPZ. Preserve the caller's root coordinates exactly."""

    format = "smplx-npz"

    def adapt(self, source: MotionSource, work_dir: Path) -> AdaptedMotion:
        return AdaptedMotion(source.path)

    @staticmethod
    def rotate_root(parameters, rotation):
        from scipy.spatial.transform import Rotation

        root = Rotation.from_rotvec(parameters["root_orient"])
        parameters["root_orient"] = (rotation * root).as_rotvec().astype("float32")
        parameters["trans"] = rotation.apply(parameters["trans"]).astype("float32")
