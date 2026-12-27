"""Ground-supported cuboid detection and calibrated contact fitting."""

import numpy as np
from scipy.spatial.transform import Rotation

from .box_posture import refine_box_posture


def tables(z):
    axes = dict(zip(z["frame_keys"], z["frames"], strict=True))
    parts = {}
    for key in z:
        if "@" in key:
            region, bone = key.split("@")
            parts.setdefault(region, {})[bone] = z[key]
    joints = list(zip(z["index"], z["axis"], z["limit"], z["driver"], strict=True))
    return joints, axes, parts


def box_supported(source):
    v = source["object_vertices"]
    f = source["object_faces"]
    if v.shape != (8, 3) or f.shape != (12, 3):
        return False
    lo, hi = v.min(0), v.max(0)
    if not np.all(hi > lo) or np.minimum(abs(v - lo), abs(v - hi)).max() > 0.0005:
        return False
    if len(np.unique(v > (lo + hi) * 0.5, axis=0)) != 8:
        return False
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    if not np.all(np.unique(edges, return_counts=True, axis=0)[1] == 2):
        return False
    up = Rotation.from_quat(source["object_quat_xyzw"]).as_matrix()[:, 2]
    bottom = source["object_pos"][:, 2] + (up @ v.T).min(axis=1)
    return bool(np.max(abs(bottom)) <= 0.03)


def apply(z, source, flags, multiplier, body):
    def skip(reason):
        return z, dict(mode="identity", reason=reason)

    if not box_supported(source):
        return skip("unsupported_geometry_or_motion")
    if "qpos" not in z:
        return skip("no_articulated_drivers")
    if not flags.any():
        return skip("no_grasp")
    names = tuple(z["names"])
    joints, axes, regions = tables(body)
    if len(joints) != z["qpos"].shape[1] - 7:
        raise ValueError("driver count mismatch")
    # The solver calls the final ankle frame "ankle_roll". Select it by
    # hierarchy instead of assuming the order of the two ankle hinges.
    aliases = dict(zip(names, names))
    for side in ("left", "right"):
        (distal,) = regions[side + "_foot"]
        anchor = next(k for k in names if k.lower() == side + "_ankle_roll_link")
        aliases[distal], aliases[anchor] = anchor, distal

    def rename(mapping):
        return {aliases[k]: v for k, v in mapping.items() if k in aliases}

    z1 = dict(z, names=np.array([aliases[k] for k in names]))
    model = joints, rename(axes), {k: rename(part) for k, part in regions.items()}
    v = source["object_vertices"] * float(multiplier) * [100.0, -100.0, 100.0]
    result, details = refine_box_posture(
        z1, source, model, v.min(0) * 0.01, v.max(0) * 0.01, contact_flags=flags
    )
    result["names"] = z["names"]
    for key in z:
        if key not in ("world", "qpos"):
            np.testing.assert_array_equal(z[key], result[key])
    return result, dict(mode="box_support", **details)
