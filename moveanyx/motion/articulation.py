"""Articulation qpos clips and root motion sampling."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, sin
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..quaternions import inverse_wxyz, multiply_wxyz, normalize_wxyz, slerp_wxyz


def articulation_joint_indices(
    source_names: tuple[str, ...],
    articulation_names: tuple[str, ...],
    aliases: Mapping[str, str] | None = None,
) -> np.ndarray:
    """Map clip joint order into an articulation without changing the clip.

    Retarget caches retain the source robot's canonical DoF names.  A USD may
    spell a joint differently (for example T1 ``Waist`` versus ``Waist_1``),
    so aliases are applied at this backend boundary instead of leaking USD
    naming into :class:`Humanoid` or rewriting motion data.
    """
    aliases = {str(key): str(value) for key, value in (aliases or {}).items()}
    resolved = tuple(aliases.get(name, name) for name in source_names)
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"joint aliases collapse distinct clip DoFs: {resolved}")
    lookup = {name: index for index, name in enumerate(articulation_names)}
    missing = [source for source, target in zip(source_names, resolved) if target not in lookup]
    if missing:
        raise ValueError(
            "articulation is missing retargeted clip DoFs: " + ", ".join(missing)
        )
    return np.asarray([lookup[name] for name in resolved], dtype=np.int64)


def _quaternion_yaw(value: np.ndarray) -> float:
    w, x, y, z = normalize_wxyz(value)
    return float(atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _yaw_quaternion(yaw_radians: float) -> np.ndarray:
    return np.asarray(
        (cos(yaw_radians * 0.5), 0.0, 0.0, sin(yaw_radians * 0.5)),
        dtype=np.float64,
    )


def _rotate_xy(value: np.ndarray, yaw_radians: float) -> np.ndarray:
    c, s = cos(yaw_radians), sin(yaw_radians)
    return np.asarray((c * value[0] - s * value[1], s * value[0] + c * value[1]))


def root_motion_velocity(
    previous_translation: np.ndarray,
    previous_orientation: np.ndarray,
    current_translation: np.ndarray,
    current_orientation: np.ndarray,
    delta_seconds: float,
    *,
    anchor_yaw_radians: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Convert successive clip-local root poses to a world XY twist.

    The translation stored in ``RootMotionPose`` is relative to the clip's
    first heading.  Physical controllers need a velocity reference, never a
    per-frame root teleport, so this helper differentiates consecutive poses
    and rotates that local delta into world space.
    """
    if not np.isfinite(delta_seconds) or delta_seconds <= 0.0:
        raise ValueError("root-motion delta_seconds must be finite and positive")
    previous = np.asarray(previous_translation, dtype=np.float64).reshape(3)
    current = np.asarray(current_translation, dtype=np.float64).reshape(3)
    previous_yaw = _quaternion_yaw(np.asarray(previous_orientation, dtype=np.float64))
    current_yaw = _quaternion_yaw(np.asarray(current_orientation, dtype=np.float64))
    if not np.isfinite(previous).all() or not np.isfinite(current).all():
        raise ValueError("root-motion translations must be finite")
    local_delta = current[:2] - previous[:2]
    world_velocity = _rotate_xy(local_delta, float(anchor_yaw_radians)) / float(delta_seconds)
    yaw_delta = atan2(sin(current_yaw - previous_yaw), cos(current_yaw - previous_yaw))
    return np.asarray((world_velocity[0], world_velocity[1], 0.0)), yaw_delta / float(delta_seconds)


@dataclass(frozen=True)
class RootMotionPose:
    """Clip-local root transform with horizontal translation in start-heading space."""

    translation: np.ndarray
    orientation: np.ndarray


def _repeat_planar_cycle(
    translation_xy: np.ndarray, yaw_radians: float, count: int,
) -> tuple[np.ndarray, float]:
    """Compose a planar cycle an integer number of times, including backwards."""
    if count == 0:
        return np.zeros(2, dtype=np.float64), 0.0
    step_xy = np.asarray(translation_xy, dtype=np.float64)
    step_yaw = float(yaw_radians)
    if count < 0:
        step_xy = -_rotate_xy(step_xy, -step_yaw)
        step_yaw = -step_yaw
        count = -count
    result_xy = np.zeros(2, dtype=np.float64)
    result_yaw = 0.0
    for _ in range(count):
        result_xy += _rotate_xy(step_xy, result_yaw)
        result_yaw += step_yaw
    return result_xy, result_yaw


@dataclass(frozen=True)
class ArticulationClip:
    """Floating-root articulation motion with a named joint for every column."""
    path: Path
    qpos: np.ndarray
    fps: float
    dof_names: tuple[str, ...]

    @property
    def frames(self) -> int:
        return int(self.qpos.shape[0])

    @property
    def duration_seconds(self) -> float:
        return float((self.frames - 1) / self.fps)

    @classmethod
    def load(
        cls, path: str | Path, *, joint_order: Sequence[str] = (),
    ) -> "ArticulationClip":
        """Read an NPZ using its DoF names or an explicit order from its format adapter."""
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        with np.load(resolved, allow_pickle=False) as archive:
            if "fps" not in archive:
                raise ValueError(f"Articulation clip needs an fps array: {resolved}")
            fps = float(np.asarray(archive["fps"]).reshape(-1)[0])
            if "qpos" in archive:
                qpos = np.asarray(archive["qpos"], dtype=np.float64)
            elif all(
                name in archive
                for name in ("root_pos", "root_rot_xyzw", "dof_pos")
            ):
                root_pos = np.asarray(archive["root_pos"], dtype=np.float64)
                root_xyzw = np.asarray(
                    archive["root_rot_xyzw"], dtype=np.float64,
                )
                dof_pos = np.asarray(archive["dof_pos"], dtype=np.float64)
                if (
                    root_pos.ndim != 2 or root_pos.shape[1] != 3
                    or root_xyzw.shape != (root_pos.shape[0], 4)
                    or dof_pos.ndim != 2
                    or dof_pos.shape[0] != root_pos.shape[0]
                ):
                    raise ValueError(
                        f"Split articulation clip arrays have incompatible shapes: {resolved}"
                    )
                root_wxyz = root_xyzw[:, (3, 0, 1, 2)]
                qpos = np.concatenate((root_pos, root_wxyz, dof_pos), axis=1)
            else:
                raise ValueError(
                    "Articulation clip needs qpos or root_pos/root_rot_xyzw/dof_pos: "
                    f"{resolved}"
                )
            if "dof_names" in archive:
                names = tuple(
                    str(item) for item in np.asarray(archive["dof_names"]).tolist()
                )
            elif joint_order:
                names = tuple(joint_order)
            else:
                raise ValueError(f"Articulation clip requires explicit DoF names (dof_names): {resolved}")
        if (
            qpos.ndim != 2 or qpos.shape[0] < 2
            or qpos.shape[1] != 7 + len(names)
        ):
            raise ValueError(
                "Articulation qpos must have shape (frames>=2, 7 + dof_names), "
                f"got {qpos.shape} with {len(names)} names"
            )
        if not np.isfinite(qpos).all() or not np.isfinite(fps) or fps <= 0.0:
            raise ValueError(f"Articulation clip contains invalid qpos or fps: {resolved}")
        if not names or any(not name.strip() for name in names) or len(set(names)) != len(names):
            raise ValueError(f"Articulation clip has duplicate or empty DoF names: {resolved}")
        norms = np.linalg.norm(qpos[:, 3:7], axis=1)
        if np.max(np.abs(norms - 1.0)) > 1e-3:
            raise ValueError(f"Articulation clip root quaternions are not normalized: {resolved}")
        qpos = qpos.copy()
        qpos[:, 3:7] /= norms[:, None]
        return cls(resolved, qpos, fps, names)

    def sample(self, seconds: float) -> np.ndarray:
        time = float(np.clip(seconds, 0.0, self.duration_seconds))
        frame = time * self.fps
        lower = min(int(np.floor(frame)), self.frames - 1)
        upper = min(lower + 1, self.frames - 1)
        alpha = float(frame - lower)
        if lower == upper or alpha <= 1e-12:
            return self.qpos[lower].copy()
        value = (1.0 - alpha) * self.qpos[lower] + alpha * self.qpos[upper]
        value[3:7] = slerp_wxyz(self.qpos[lower, 3:7], self.qpos[upper, 3:7], alpha)
        return value

    def _root_pose_from_clip_start(self, seconds: float) -> RootMotionPose:
        """Return authored root motion in a stable character-local basis.

        The floating root is in source-world coordinates. A clip facing -Y
        advances along -Y in its source frame. Subtracting XYZ alone would
        keep that direction at a new spawn heading. Horizontal translation is
        expressed relative to the first-frame heading; vertical translation
        stays in world Z so initial pelvis pitch/roll cannot create height drift.
        """
        sample = self.sample(seconds)
        first = self.qpos[0]
        delta = sample[:3] - first[:3]
        initial_yaw = _quaternion_yaw(first[3:7])
        translation = np.asarray(
            (*_rotate_xy(delta[:2], -initial_yaw), float(delta[2])),
            dtype=np.float64,
        )
        orientation = multiply_wxyz(inverse_wxyz(first[3:7]), sample[3:7])
        return RootMotionPose(translation, orientation)

    def navigation_root_pose(
        self, seconds: float, position_m: Sequence[float], *,
        yaw_radians: float, ground_height_m: float,
    ) -> RootMotionPose:
        """Retain the authored height and lean while the route owns XY/yaw."""
        sample = self.sample(seconds)
        position = np.asarray(position_m, dtype=np.float64).copy()
        position[2] = ground_height_m + sample[2]
        heading = yaw_radians - _quaternion_yaw(sample[3:7])
        orientation = multiply_wxyz(_yaw_quaternion(heading), sample[3:7])
        return RootMotionPose(position, orientation)

    def playback_root_orientation(
        self, seconds: float, *, anchor_yaw_radians: float,
        start_seconds: float = 0.0, cycle_index: int = 0,
    ) -> np.ndarray:
        """Place authored root tilt in a world-heading frame.

        Yaw is locomotion and accumulates; pitch/roll belong to this frame's
        pose. Carrying the previous clip's full tilt into the next clip would
        compound ordinary torso lean into an upside-down body.
        """
        sample = self.sample(seconds)
        start_yaw = _quaternion_yaw(self.sample(start_seconds)[3:7])
        cycle_yaw = (
            _quaternion_yaw(self.qpos[-1, 3:7])
            - _quaternion_yaw(self.qpos[0, 3:7])
        )
        heading = anchor_yaw_radians - start_yaw + cycle_index * cycle_yaw
        return multiply_wxyz(_yaw_quaternion(heading), sample[3:7])

    def root_motion_pose(
        self, seconds: float, *, cycle_index: int = 0,
        start_seconds: float = 0.0,
    ) -> RootMotionPose:
        """Return continuous motion relative to this schedule item's start.

        ``cycle_index`` unwraps a loop instead of jumping back to the clip
        origin.  Horizontal displacement and yaw accumulate across cycles;
        vertical displacement intentionally does not accumulate because a
        locomotion cycle's small start/end pelvis-height mismatch is not a
        staircase.  Starting at the end with negative play rate therefore
        begins at identity and moves backwards without an initial teleport.
        """
        current = self._root_pose_from_clip_start(seconds)
        start = self._root_pose_from_clip_start(start_seconds)
        cycle = self._root_pose_from_clip_start(self.duration_seconds)
        cycle_yaw = _quaternion_yaw(cycle.orientation)
        repeated_xy, repeated_yaw = _repeat_planar_cycle(
            cycle.translation[:2], cycle_yaw, int(cycle_index),
        )
        absolute_xy = repeated_xy + _rotate_xy(current.translation[:2], repeated_yaw)
        absolute_orientation = multiply_wxyz(
            _yaw_quaternion(repeated_yaw), current.orientation,
        )

        start_yaw = _quaternion_yaw(start.orientation)
        relative_xy = _rotate_xy(absolute_xy - start.translation[:2], -start_yaw)
        relative_z = float(current.translation[2] - start.translation[2])
        relative_orientation = multiply_wxyz(
            inverse_wxyz(start.orientation), absolute_orientation,
        )
        return RootMotionPose(
            np.asarray((*relative_xy, relative_z), dtype=np.float64),
            relative_orientation,
        )
