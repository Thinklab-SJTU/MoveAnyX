from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def normalize_quaternions(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError("zero quaternion")
    return q / norm


def wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    return np.asarray(q)[..., [1, 2, 3, 0]]


def xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    return np.asarray(q)[..., [3, 0, 1, 2]]


def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack((aw*bw-ax*bx-ay*by-az*bz,
                     aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx,
                     aw*bz+ax*by-ay*bx+az*bw), axis=-1)


def qinv(q: np.ndarray) -> np.ndarray:
    out = np.array(q, dtype=float, copy=True)
    out[..., 1:] *= -1
    return out / np.sum(np.asarray(q) ** 2, axis=-1, keepdims=True)


def qrotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = np.concatenate((np.zeros(np.asarray(v).shape[:-1] + (1,)), v), axis=-1)
    return qmul(qmul(q, qv), qinv(q))[..., 1:]


def quat_from_rotvec(v: np.ndarray) -> np.ndarray:
    return xyzw_to_wxyz(Rotation.from_rotvec(np.asarray(v).reshape(-1, 3)).as_quat()).reshape(np.asarray(v).shape[:-1] + (4,))


def rotvec_from_quat(q: np.ndarray) -> np.ndarray:
    shape = np.asarray(q).shape[:-1]
    return Rotation.from_quat(wxyz_to_xyzw(normalize_quaternions(q)).reshape(-1, 4)).as_rotvec().reshape(shape + (3,))


def continuous_rotvec_from_quat(q: np.ndarray) -> np.ndarray:
    """Convert a time series to axis angles without per-frame sign folding.

    q and -q describe the same rotation, but canonical axis-angle conversion
    can alternate between them around pi. AMASS consumers interpolate the
    resulting vectors, so preserve the continuous quaternion hemisphere first.
    """
    continuous = enforce_quaternion_continuity(q)
    vector = continuous[..., 1:]
    vector_norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(vector_norm, continuous[..., :1])
    scale = np.divide(angle, vector_norm, out=np.full_like(angle, 2.0),
                      where=vector_norm > 1e-12)
    return vector * scale


def enforce_quaternion_continuity(q: np.ndarray) -> np.ndarray:
    out = normalize_quaternions(q).copy()
    for frame in range(1, len(out)):
        flip = np.sum(out[frame - 1] * out[frame], axis=-1) < 0
        out[frame, flip] *= -1
    return out


def forward_kinematics(skeleton, rotations: np.ndarray, root_translation: np.ndarray):
    rotations = normalize_quaternions(rotations)
    frames, joints = rotations.shape[:2]
    pos = np.zeros((frames, joints, 3), dtype=float)
    grot = np.zeros((frames, joints, 4), dtype=float)
    for j, parent in enumerate(skeleton.parents):
        local_rot = qmul(skeleton.rest_rotations[j], rotations[:, j])
        if parent < 0:
            grot[:, j] = local_rot
            pos[:, j] = skeleton.rest_offsets[j] + root_translation
        else:
            grot[:, j] = qmul(grot[:, parent], local_rot)
            pos[:, j] = pos[:, parent] + qrotate(grot[:, parent], skeleton.rest_offsets[j])
    return pos, normalize_quaternions(grot)


def resample_motion(motion, target_fps: float):
    from .model import Motion
    if abs(motion.fps - target_fps) < 1e-9:
        return motion
    duration = (motion.frames - 1) / motion.fps if motion.frames > 1 else 0.0
    count = max(1, int(round(duration * target_fps)) + 1)
    old_t = np.arange(motion.frames) / motion.fps
    new_t = np.arange(count) / target_fps
    new_t[-1] = duration
    rotations = np.empty((count, len(motion.skeleton.names), 4), dtype=float)
    continuous = enforce_quaternion_continuity(motion.rotations)
    for j in range(rotations.shape[1]):
        r = Rotation.from_quat(wxyz_to_xyzw(continuous[:, j]))
        rotations[:, j] = xyzw_to_wxyz(Slerp(old_t, r)(new_t).as_quat()) if motion.frames > 1 else continuous[0, j]
    root = np.column_stack([np.interp(new_t, old_t, motion.root_translation[:, axis]) for axis in range(3)])
    return Motion(motion.skeleton, rotations, root, target_fps)
