"""Unit and basis conversions at the MoveAnyX/Isaac boundary."""

from __future__ import annotations

from math import asin, atan2, copysign, cos, degrees, radians, sin
from typing import Mapping, Sequence

import numpy as np

from ...quaternions import inverse_wxyz, multiply_wxyz, normalize_wxyz, rotate_vector_wxyz, slerp_wxyz


CM_PER_METER = 100.0


def vector_cm_to_m(value: Mapping[str, float] | Sequence[float]) -> list[float]:
    """Convert public XYZ centimetres to Isaac XYZ metres without changing basis."""
    if isinstance(value, Mapping):
        xyz = [float(value.get(axis, value.get(axis.lower(), 0.0))) for axis in "XYZ"]
    else:
        xyz = [float(component) for component in value]
    if len(xyz) != 3 or not np.isfinite(xyz).all():
        raise ValueError("position must contain three finite components")
    return (np.asarray(xyz, dtype=np.float64) / CM_PER_METER).tolist()


def vector_m_to_cm(value: Sequence[float]) -> dict[str, float]:
    xyz = np.asarray(value, dtype=np.float64)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError("position must contain three finite components")
    xyz *= CM_PER_METER
    return {axis: float(component) for axis, component in zip("XYZ", xyz)}


def unreal_rotator_to_wxyz(value: Mapping[str, float]) -> list[float]:
    """Convert public Pitch/Yaw/Roll degrees to a normalized WXYZ quaternion."""
    roll = radians(float(value.get("Roll", value.get("roll", 0.0))))
    pitch = radians(float(value.get("Pitch", value.get("pitch", 0.0))))
    yaw = radians(float(value.get("Yaw", value.get("yaw", 0.0))))
    cr, sr = cos(roll * 0.5), sin(roll * 0.5)
    cp, sp = cos(pitch * 0.5), sin(pitch * 0.5)
    cy, sy = cos(yaw * 0.5), sin(yaw * 0.5)
    quat = np.asarray(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ], dtype=np.float64,
    )
    quat /= np.linalg.norm(quat)
    return quat.tolist()


def unreal_camera_rotator_to_wxyz(value: Mapping[str, float]) -> list[float]:
    """Convert a public UE camera rotator to Isaac's world camera basis.

    UE's positive pitch/roll conventions are opposite to the right-handed
    quaternion convention used by Isaac's ``camera_axes='world'`` API. Yaw
    keeps the same sign because both public frames use +X forward and +Z up.
    """
    return unreal_rotator_to_wxyz({
        "Pitch": -float(value.get("Pitch", value.get("pitch", 0.0))),
        "Yaw": float(value.get("Yaw", value.get("yaw", 0.0))),
        "Roll": -float(value.get("Roll", value.get("roll", 0.0))),
    })


def wxyz_to_unreal_rotator(value: Sequence[float]) -> dict[str, float]:
    quat = normalize_wxyz(value)
    w, x, y, z = quat
    roll = atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = 2.0 * (w * y - z * x)
    pitch = copysign(np.pi / 2.0, sinp) if abs(sinp) >= 1.0 else asin(sinp)
    yaw = atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return {"Pitch": degrees(pitch), "Yaw": degrees(yaw), "Roll": degrees(roll)}


def ue_replay_xyzw_pose_to_isaac(value: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Undo ``hiphi_replay.ue_points/ue_rotation`` for one XYZ+XYZW pose."""
    pose = np.asarray(value, dtype=np.float64)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("replay pose must contain seven finite components")
    reflection = np.diag((1.0, -1.0, 1.0))
    position = (pose[:3] / CM_PER_METER) @ reflection
    # Build the reflected UE rotation, then undo B R B. The quaternion stored
    # in replay files is XYZW while Isaac uses WXYZ.
    w, x, y, z = normalize_wxyz(pose[[6, 3, 4, 5]])
    ue_matrix = np.asarray((
        (1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)),
        (2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)),
        (2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)),
    ))
    matrix = reflection @ ue_matrix @ reflection
    trace = float(np.trace(matrix))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        quaternion = np.asarray((
            0.25 * s,
            (matrix[2, 1] - matrix[1, 2]) / s,
            (matrix[0, 2] - matrix[2, 0]) / s,
            (matrix[1, 0] - matrix[0, 1]) / s,
        ))
    else:
        index = int(np.argmax(np.diag(matrix)))
        if index == 0:
            s = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            quaternion = np.asarray(((matrix[2, 1] - matrix[1, 2]) / s, 0.25*s,
                                     (matrix[0, 1] + matrix[1, 0]) / s,
                                     (matrix[0, 2] + matrix[2, 0]) / s))
        elif index == 1:
            s = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            quaternion = np.asarray(((matrix[0, 2] - matrix[2, 0]) / s,
                                     (matrix[0, 1] + matrix[1, 0]) / s, 0.25*s,
                                     (matrix[1, 2] + matrix[2, 1]) / s))
        else:
            s = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            quaternion = np.asarray(((matrix[1, 0] - matrix[0, 1]) / s,
                                     (matrix[0, 2] + matrix[2, 0]) / s,
                                     (matrix[1, 2] + matrix[2, 1]) / s, 0.25*s))
    return position, normalize_wxyz(quaternion)
