from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .math3d import enforce_quaternion_continuity, normalize_quaternions


SMPLX_JOINTS = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "jaw", "left_eye_smplhf", "right_eye_smplhf", "left_index1", "left_index2",
    "left_index3", "left_middle1", "left_middle2", "left_middle3", "left_pinky1",
    "left_pinky2", "left_pinky3", "left_ring1", "left_ring2", "left_ring3",
    "left_thumb1", "left_thumb2", "left_thumb3", "right_index1", "right_index2",
    "right_index3", "right_middle1", "right_middle2", "right_middle3",
    "right_pinky1", "right_pinky2", "right_pinky3", "right_ring1", "right_ring2",
    "right_ring3", "right_thumb1", "right_thumb2", "right_thumb3",
)

COORDINATE_SYSTEM = "RH_Z_UP_X_PLUS_LEFT_Y_PLUS_BACKWARD_METERS"
LEGACY_COORDINATE_SYSTEMS = {"RH_Z_UP_X_RIGHT_Y_FORWARD_METERS"}


@dataclass(frozen=True)
class SMPLXMotion:
    """Canonical SMPL-X motion: local wxyz rotations and pelvis trajectory.

    Pelvis translation is metres in a right-handed Z-up world frame: at the
    canonical Mixamo heading, +X points to character-left, +Y backward, and
    +Z up (so forward displacement is -Y). Joint rotations remain in the
    SMPL-X local bind basis; pelvis rotation carries its conversion to world.
    The pelvis is the hierarchy root, so its rotation is global.
    """

    rotations: np.ndarray
    translation: np.ndarray
    fps: float
    gender: str = "neutral"
    betas: np.ndarray | None = None

    def __post_init__(self) -> None:
        rotations = np.asarray(self.rotations, dtype=np.float64)
        translation = np.asarray(self.translation, dtype=np.float64)
        if rotations.ndim != 3 or rotations.shape[1:] != (len(SMPLX_JOINTS), 4):
            raise ValueError(f"rotations must be (frames, {len(SMPLX_JOINTS)}, 4)")
        if translation.shape != (rotations.shape[0], 3):
            raise ValueError("translation must be (frames, 3)")
        if not np.isfinite(rotations).all() or not np.isfinite(translation).all():
            raise ValueError("SMPL-X motion contains NaN or infinity")
        if self.fps <= 0:
            raise ValueError("fps must be positive")
        object.__setattr__(self, "rotations", enforce_quaternion_continuity(
            normalize_quaternions(rotations)))
        object.__setattr__(self, "translation", translation)
        betas = np.zeros(16, dtype=np.float64) if self.betas is None else np.asarray(self.betas, dtype=np.float64)
        object.__setattr__(self, "betas", betas.reshape(-1))

    @property
    def frames(self) -> int:
        return self.rotations.shape[0]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            format=np.asarray("smplx-motion-v1"),
            joint_names=np.asarray(SMPLX_JOINTS),
            coordinate_system=np.asarray(COORDINATE_SYSTEM),
            quaternion_order=np.asarray("wxyz"),
            rotations=self.rotations.astype(np.float32),
            translation=self.translation.astype(np.float32),
            fps=np.asarray(self.fps, dtype=np.float32),
            gender=np.asarray(self.gender),
            betas=self.betas.astype(np.float32),
        )

    @staticmethod
    def load(path: str | Path) -> "SMPLXMotion":
        with np.load(path, allow_pickle=False) as data:
            if str(data["format"]) != "smplx-motion-v1":
                raise ValueError("not an smplx-motion-v1 file")
            if tuple(str(x) for x in data["joint_names"]) != SMPLX_JOINTS:
                raise ValueError("SMPL-X joint order does not match the contract")
            coordinate_system = str(data["coordinate_system"])
            if (coordinate_system != COORDINATE_SYSTEM
                    and coordinate_system not in LEGACY_COORDINATE_SYSTEMS):
                raise ValueError("unsupported SMPL-X coordinate system")
            if str(data["quaternion_order"]) != "wxyz":
                raise ValueError("unsupported quaternion order")
            return SMPLXMotion(
                data["rotations"].astype(np.float64),
                data["translation"].astype(np.float64), float(data["fps"]),
                str(data["gender"]), data["betas"].astype(np.float64),
            )
