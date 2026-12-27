"""One geometry-based policy for all mechanical bodies and all clips."""

import time

import numpy as np
from scipy.spatial.transform import Rotation

from . import ground_box
from . import pose_refinement as pose
from . import refine_palm_contact as palm


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-12)


def cues(s, anchors, f):
    names = list(s["joint_names"])
    rot = Rotation.from_quat(s["object_quat_xyzw"]).as_matrix()
    normals, refs, source_arms = [], {}, {}
    for i, side in enumerate(("left", "right")):

        def joints(*suffix):
            return s["positions"][:, [names.index(side.title() + x) for x in suffix]]

        wrist, index, middle = joints("Hand", "HandIndex1", "HandMiddle1").transpose(1, 0, 2)
        normal = np.cross(0.5 * (index + middle) - wrist, index - middle) * (1.0 - 2 * i)
        normals.append((unit(normal)[:, None] @ rot)[:, 0])
        source_arms[side] = unit(np.diff(joints("Arm", "ForeArm", "Hand"), axis=1) @ rot)
        a = anchors[f[:, i], i]
        if len(a):
            refs[side] = a[np.argmin(np.linalg.norm(a - np.median(a, axis=0), axis=-1))]
    return np.stack(normals, axis=1), source_arms, refs


def solve(rigged, binding, skins, s, locations, f, scale, calibrated, h, body_model):
    start = time.monotonic()
    anchors = locations * scale
    normals, source_arms, refs = cues(s, anchors, f)
    verts = s["object_vertices"] * scale
    faces = s["object_faces"]
    args = (rigged, verts, faces, binding, f, anchors, normals, refs, 30.0)
    opts = dict(source_arms=source_arms, depth_budget_mm=1.5)
    z = palm.fit(*args, steps=48, **opts)
    surface = palm.ObjectSurface(verts, faces, z["objects"])
    grip = surface.planes is not None and bool((surface.airborne & f.all(axis=1)).any())
    if grip:
        z = palm.fit(*args, steps=24, warm=z, lock_grip=True, **opts)
    arm_time = time.monotonic()
    z, body = ground_box.apply(z, s, f, scale, body_model)
    held = np.array([refs.get(d, np.full(3, np.nan)) for d in ("left", "right")])
    c, limbs = pose.refine_replay(
        z,
        s,
        f,
        support_model=calibrated,
        hand_model=h,
        skins=skins,
        surface=surface,
        contact_anchors=held,
        object_scale=scale,
    )
    final, corr = pose.repair_loaded_pose(
        c, s, f, support_model=calibrated, hand_model=h, skins=skins, object_scale=scale
    )
    return final, dict(
        arm_seconds=round(arm_time - start, 3),
        body_seconds=round(time.monotonic() - arm_time, 3),
        box=body["mode"],
        grip=grip,
        digits=limbs["hand"].get("digits", {}).get("applied", False),
        repair=corr.get("changed"),
        reason=corr.get("reason"),
    )
