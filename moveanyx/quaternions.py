"""Quaternion math shared by motion readers and backends."""

from __future__ import annotations

from math import sin
from typing import Sequence

import numpy as np


def normalize_wxyz(value: Sequence[float]) -> np.ndarray:
    quat = np.asarray(value, dtype=np.float64)
    if quat.shape != (4,) or not np.isfinite(quat).all():
        raise ValueError("quaternion must contain four finite WXYZ components")
    norm = float(np.linalg.norm(quat))
    if norm <= 1e-12:
        raise ValueError("quaternion cannot be zero")
    return quat / norm


def slerp_wxyz(a: Sequence[float], b: Sequence[float], alpha: float) -> np.ndarray:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("blend alpha must be in [0, 1]")
    qa, qb = normalize_wxyz(a), normalize_wxyz(b)
    dot = float(np.dot(qa, qb))
    if dot < 0.0:
        qb, dot = -qb, -dot
    if dot > 0.9995:
        return normalize_wxyz(qa + alpha * (qb - qa))
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    return (sin((1.0 - alpha) * theta) * qa + sin(alpha * theta) * qb) / sin(theta)


def multiply_wxyz(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    aw, ax, ay, az = normalize_wxyz(a)
    bw, bx, by, bz = normalize_wxyz(b)
    return normalize_wxyz((
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ))


def inverse_wxyz(value: Sequence[float]) -> np.ndarray:
    w, x, y, z = normalize_wxyz(value)
    return np.asarray((w, -x, -y, -z), dtype=np.float64)


def rotate_vector_wxyz(quaternion: Sequence[float], value: Sequence[float]) -> np.ndarray:
    w, x, y, z = normalize_wxyz(quaternion)
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (3,):
        raise ValueError("vector must contain three components")
    qvec = np.asarray((x, y, z))
    return vector + 2.0 * np.cross(qvec, np.cross(qvec, vector) + w * vector)
