"""Build calibrated UE world transforms from fitted motion, without an editor.

The skin binding supplies the bone hierarchy, rest scales and offsets. Use
the same local rotations as the animation importer, including the signs of
the first articulated frame. All returned transforms are xyz cm, xyzw, scale.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .._skeleton_io.math3d import qmul, quat_from_rotvec, wxyz_to_xyzw, xyzw_to_wxyz

__all__ = ["human_tracks", "joint_tracks"]


def _binding(path, count):
    """Recover local bind transforms from the calibrated skin's world frame."""
    bones = json.loads(Path(path).read_bytes())["skin_bones"]
    names = [b["name"] for b in bones]
    parents = np.array([b["parent"] for b in bones], dtype=int)
    if (
        not names
        or len(set(names)) != len(names)
        or parents[0] != -1
        or np.any(parents[1:] < 0)
        or np.any(parents >= np.arange(len(names)))
    ):
        raise ValueError("Expected a root-first skin binding with unique bone names")
    rest = np.array(
        [b["position_cm"] + b["rotation_xyzw"] + b["scale"] for b in bones], dtype=float
    )
    if (
        rest.shape != (len(bones), 10)
        or not np.isfinite(rest).all()
        or np.any(rest[:, 7:] == 0)
    ):
        raise ValueError("Invalid skin binding transform")
    parent = rest[parents[1:]]
    inverse = Rotation.from_quat(parent[:, 3:7]).inv()
    local = rest.copy()
    local[0, :3] = 0.0
    local[1:, :3] = inverse.apply(rest[1:, :3] - parent[:, :3]) / parent[:, 7:]
    local[1:, 3:7] = (inverse * Rotation.from_quat(rest[1:, 3:7])).as_quat()
    local[1:, 7:] /= parent[:, 7:]
    return names, parents, np.broadcast_to(local, (count, *local.shape)).copy()


def _world(names, parents, local):
    for i, parent in enumerate(parents[1:], start=1):
        base = local[:, parent]
        child = local[:, i]
        rotation = Rotation.from_quat(base[:, 3:7])
        child[:, :3] = base[:, :3] + rotation.apply(child[:, :3] * base[:, 7:])
        child[:, 3:7] = (rotation * Rotation.from_quat(child[:, 3:7])).as_quat()
        child[:, 7:] *= base[:, 7:]
    return dict(names=np.asarray(names), parents=parents, world=local)


def human_tracks(fit: Path, binding: Path, template: Path, offset: np.ndarray):
    """Bind the current SMPL-X fit, anchoring its first measured pelvis at offset (cm)."""
    from .._skeleton_io.contract import SMPLXMotion
    from .._skeleton_io.model import load_internal
    from .._skeleton_io.targets import _as_internal

    with np.load(Path(fit) / "smplx_fitted.npz", allow_pickle=False) as data:
        n = len(data["root_orient"])
        pose = np.concatenate(
            (
                data["root_orient"],
                data["pose_body"],
                np.zeros((n, 9), dtype=np.float32),
                data["left_hand_pose"],
                data["right_hand_pose"],
            ),
            axis=1,
        )
        motion = SMPLXMotion(
            quat_from_rotvec(pose.reshape(n, 55, 3)),
            data["trans"],
            float(data["mocap_frame_rate"]),
            str(data["gender"]),
            data["betas"],
        )
    with np.load(Path(fit) / "fit_errors.npz", allow_pickle=False) as fit_errors:
        positions = fit_errors["fitted_positions"]
        if len(positions) != n or not n or not np.isfinite(positions[0, 0]).all():
            raise ValueError("Fitted pelvis and SMPL-X tracks must share a clock")
        pelvis = positions[0, 0] * [100.0, -100.0, 100.0] + offset

    # _as_internal resolves the template's pelvis parent, just as in UE export.
    bind_pose, _ = load_internal(template)
    tracks = _as_internal(motion, bind_pose)
    names, parents, local = _binding(binding, n)
    indices = [names.index(name) for name in tracks.skeleton.names]
    local[:, indices, 3:7] = wxyz_to_xyzw(tracks.rotations) * [-1, 1, -1, 1]
    root = names.index("root") if tracks.skeleton.names[0] == "pelvis" else indices[0]
    if root != indices[0]:
        local[:, root, 3:7] = [0, 0, 0, 1]
    translation = tracks.root_translation * 100.0
    local[:, root, :3] = translation[:, [0, 2, 1]] * [1, -1, -1] * 0.01
    result = _world(names, parents, local)
    world = result["world"]
    world[:, :, :3] += pelvis - world[0, names.index("pelvis"), :3]
    return result


def _unit(q):
    # A batched four-component dot keeps the scalar exporter's norm precision.
    lengths = np.sqrt(q[..., None, :] @ q[..., :, None])[..., 0]
    if np.any(lengths < 1e-12):
        raise ValueError("Zero quaternion in articulation or reference pose")
    return q / lengths


def _inverse(q):
    return _unit(q) * [1, -1, -1, -1]


def _reflect(q):
    """Y reflection of wxyz with the exporter's trace/major-axis sign choice.

    Recover the dominant quaternion component from the rotation matrix before
    normalizing. Using a different matrix conversion can invert a bone's whole
    track even when its orientation is geometrically identical.
    """
    w, x, y, z = np.moveaxis(_unit(q) * [1, -1, 1, -1], -1, 0)
    a = 1 - 2 * (y * y + z * z)
    b = 1 - 2 * (x * x + z * z)
    c = 1 - 2 * (x * x + y * y)
    xy, yx = 2 * (x * y - w * z), 2 * (x * y + w * z)
    xz, zx = 2 * (x * z + w * y), 2 * (x * z - w * y)
    yz, zy = 2 * (y * z - w * x), 2 * (y * z + w * x)
    trace = a + b + c
    axis = np.argmax(np.stack((a, b, c), axis=-1), axis=-1) + 1
    axis = np.where(trace > 0, 0, axis)
    result = np.empty_like(q, dtype=float)
    for col, (square, row) in enumerate(
        (
            (1 + trace, (None, zy - yz, xz - zx, yx - xy)),
            (1 + a - b - c, (zy - yz, None, xy + yx, xz + zx)),
            (1 + b - a - c, (xz - zx, xy + yx, None, yz + zy)),
            (1 + c - a - b, (yx - xy, xz + zx, yz + zy, None)),
        )
    ):
        mask = axis == col
        size = np.sqrt(square[mask]) * 2.0
        for i, term in enumerate(row):
            result[..., i][mask] = size * 0.25 if term is None else term[mask] / size
    return _unit(result)


def joint_tracks(
    qpos: np.ndarray,
    names: list,
    binding: Path,
    xml: Path,
    reference: Path,
    offset: np.ndarray,
):
    """Bind a floating-root MuJoCo trajectory with named scalar joint columns.

    The root in qpos is xyz metres followed by wxyz. The reference contains
    per-body local xyzw rotations. Non-skinned helper bodies still participate
    in FK. The component origin is placed at the requested offset in cm.
    """
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(xml))
    order = [
        model.joint(i).name for i in range(model.njnt) if model.jnt_qposadr[i] >= 7
    ]
    qpos = np.asarray(qpos, dtype=float)
    names = list(names)
    if (
        model.nq != len(order) + 7
        or len(names) != len(order)
        or len(set(names)) != len(names)
        or set(names) != set(order)
        or qpos.ndim != 2
        or not len(qpos)
        or qpos.shape[1] != model.nq
        or not np.isfinite(qpos).all()
    ):
        raise ValueError("Named trajectory does not match floating-root MuJoCo model")
    qpos = qpos[:, [*range(7), *(7 + names.index(name) for name in order)]]
    body_names = [model.body(i).name for i in range(1, model.nbody)]
    body_parents = model.body_parentid[1:]
    rotations = json.loads(Path(reference).read_bytes())
    bind = np.empty((model.nbody, 4))
    bind[0] = [1, 0, 0, 0]
    for i, name in enumerate(body_names, 1):
        reference_q = _unit(xyzw_to_wxyz(np.asarray(rotations[name], dtype=float)))
        bind[i] = _unit(qmul(bind[model.body_parentid[i]], reference_q))

    state = mujoco.MjData(model)
    state.qpos[:] = 0
    state.qpos[3] = 1
    mujoco.mj_forward(model, state)
    alignment = _unit(qmul(_inverse(_reflect(state.xquat)), bind))
    orientations = np.empty((len(qpos), model.nbody, 4))
    for frame, pose in enumerate(qpos):
        state.qpos[:] = pose
        mujoco.mj_forward(model, state)
        orientations[frame] = state.xquat
    aligned = _unit(qmul(_reflect(orientations), alignment))
    tracks = _unit(qmul(_inverse(aligned[:, body_parents]), aligned[:, 1:]))
    signs = np.where(np.sum(tracks[1:] * tracks[:-1], axis=-1) < 0, -1, 1)
    tracks[1:] *= np.cumprod(signs, axis=0)[..., None]

    bones, parents, local = _binding(binding, len(qpos))
    indices = {name: i for i, name in enumerate(bones)}
    for i, name in enumerate(body_names):
        if name in indices:
            local[:, indices[name], 3:7] = wxyz_to_xyzw(tracks[:, i])
    root = indices[body_names[0]]
    local[:, root, :3] = (qpos[:, :3] * [100.0, -100.0, 100.0]) * 0.01
    local[:, 0, :3] += offset
    return _world(bones, parents, local)
