"""Fit swing/support flexion to the source, retaining foot orientation and stride."""
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

SIDES = ("left", "right")
JOINTS = ("hip", "knee", "ankle")


def flexion(points):
    upper, lower = np.diff(points, axis=0)
    return np.arctan2(np.linalg.norm(np.cross(upper, lower), axis=-1),
                      (upper * lower).sum(axis=-1))


def foot_points(model, rig, side):
    ankle = model.body(rig["catalog"][side]["ankle"]).id
    samples = [(model.geom_pos[g], model.geom_size[g, 0]) for g in range(model.ngeom)
               if model.geom_bodyid[g] == ankle and model.geom_type[g] == mj.mjtGeom.mjGEOM_SPHERE]
    if not samples:
        samples = [(np.asarray(s["offset"]), float(s["radius"]))
                   for s in rig.get("sole_samples", {}).get(side, [])]
    if not samples:
        raise ValueError(f"Missing sole samples for {side}")
    return samples


def leg_chain(model, rig, side):
    catalog = rig["catalog"]
    ids = [model.body(catalog[side][role]).id for role in JOINTS]
    root, bone = model.body(catalog['pelvis']).id, ids[-1]
    joints = []
    while bone != root:
        if not bone:
            raise ValueError("Leg does not descend from pelvis")
        joints.extend(np.where(model.jnt_bodyid == bone)[0])
        bone = model.body_parentid[bone]
    if not joints or not np.all(model.jnt_type[joints] == mj.mjtJoint.mjJNT_HINGE):
        raise ValueError("Expected articulated hinge legs")
    bounds = np.where(model.jnt_limited[joints, None], model.jnt_range[joints], [-np.inf, np.inf])
    return ids, model.jnt_dofadr[joints], model.jnt_qposadr[joints], bounds.T, foot_points(model, rig, side)


def correct_flexion(model, poses, source, rig, *, retain_height=False, slack_degrees=3.):
    """Soft upper bound on *additional* knee flexion, with forward-kinematic contact.

    Use observed segment angles, not actuator coordinates. Preserve horizontal
    stride, ankle rotation and all non-leg joints. Keep the lowest contact
    trajectory for airborne clips, since their authored travel is added by UE.
    """
    chains = [leg_chain(model, rig, side) for side in SIDES]
    ref = np.array([flexion([source[f"{side}_{role}"] for role in JOINTS]) for side in SIDES]).T
    out = np.array(poses, dtype=float, copy=True)
    if not np.isfinite(out).all() or not np.isfinite(ref).all() or len(out) != len(ref):
        raise ValueError("Invalid source or retargeted pose stream")
    data = mj.MjData(model)
    jac, angular = np.empty((3, 3, model.nv)), np.empty((3, model.nv))
    before, after = np.zeros_like(ref), np.zeros_like(ref)

    def floor():
        return min(data.xpos[ids[-1], 2] + data.xmat[ids[-1], 6:] @ p - radius
                   for ids, _, _, _, samples in chains for p, radius in samples)

    for i, q in enumerate(out):
        data.qpos[:] = q
        mj.mj_forward(model, data)
        minimum = floor()
        if i == 0:
            base = minimum
        for j, (ids, cols, indices, bounds, _) in enumerate(chains):
            foot = ids[-1]
            before[i, j] = angle = flexion(data.xpos[ids])
            limit = ref[i, j] + np.deg2rad(slack_degrees)
            if angle > limit:
                xy = data.xpos[foot, :2].copy()
                rotation = Rotation.from_matrix(data.xmat[foot].reshape(3, 3))
                for _ in range(9):
                    for n, bone in enumerate(ids):
                        mj.mj_jacBody(model, data, jac[n], angular, bone)
                    links = np.diff(data.xpos[ids], axis=0)
                    lengths = np.linalg.norm(links, axis=1)
                    a, b = links / lengths[:, None]
                    cosine = a @ b
                    du, dv = np.diff(jac[:, :, cols], axis=0) / lengths[:, None, None]
                    grad = -((b - cosine*a) @ du + (a - cosine*b) @ dv) / max(np.sin(angle), 1e-6)
                    w = 2. / lengths.sum()
                    J = np.vstack([grad, w * jac[2][:2, cols], angular[:, cols], .05*np.eye(len(cols))])
                    current = Rotation.from_matrix(data.xmat[foot].reshape(3, 3))
                    err = np.r_[limit-angle, w*(xy-data.xpos[foot, :2]),
                                (rotation * current.inv()).as_rotvec(), .05*(q[indices]-data.qpos[indices])]
                    step = np.linalg.lstsq(J, err, rcond=None)[0]
                    data.qpos[indices] = np.clip(data.qpos[indices] + step / max(1., np.max(abs(step))/.28), *bounds)
                    mj.mj_forward(model, data)
                    angle = flexion(data.xpos[ids])
                    if np.linalg.norm(step) < 1.e-5:
                        break
            after[i, j] = angle
        q[:] = data.qpos
        q[2] += (minimum - base if retain_height else 0.) - floor()
    return out, {k: np.rad2deg(v).tolist() for k, v in zip(("source", "raw", "fitted"), (ref, before, after))}
