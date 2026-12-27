"""Physical arm, foot and torso passes on one calibrated robot."""

import json

import numpy as np

from . import (
    articulation,
    closure,
    ease,
    free_arm,
    gait,
    material,
    pathfit,
    posture,
    stance,
    stride_relief,
    upper,
    withdraw,
)


def hands(z, source, flags, scale, probes):
    surface = material.Surface(
        source["object_vertices"] * material.F * scale, source["object_faces"]
    )
    world = z["world"]
    rotation = material.mat(z["objects"][:, 3:7])
    origin = z["objects"][:, None, :3] * 0.01
    rotations = material.mat(world[..., 3:7])
    result = {}
    for i, side in enumerate(("left", "right")):
        distance, _ = surface.closest((probes[i].cloud(world, rotations) - origin) @ rotation)
        result[side] = (
            closure.describe(distance, flags[:, i]) if flags[:, i].any() else dict(active=0)
        )
    return result


def arm_path(z, source, flags, scale, rig):
    args = (source, flags, scale, rig.probes, rig.calibrated)
    result, goals = material.refine(z, *args, rig.hand)
    result = free_arm.refine(result, *args)
    result = ease.refine(result, *args, goals)
    return result, dict(arms=hands(result, source, flags, scale, rig.probes))


def supported_reach(z, source, flags, scale, rig):
    args = (source, flags, scale, rig.probes, rig.calibrated)
    result = pathfit.refine(z, *args)
    result = withdraw.refine(result, *args)
    result = upper.refine(result, *args)
    result = stance.refine(result, *args)
    result, legs = gait.improve(result, source, rig.calibrated, rig, scale)
    return result, dict(gait=legs)


def smooth_arms(z, source, flags, scale, rig):
    result = articulation.refine(z, source, flags, scale, rig.probes, rig.calibrated)
    return result, {}


def balance(z, source, flags, scale, rig):
    result, correction = posture.improve(z, source, rig.calibrated, rig, scale)
    return result, dict(posture=correction)


def describe(z, result, source, flags, scale, rig):
    foot = [gait.sup.foot(z, rig.calibrated, s)[0] for s in gait.sup.SIDES]
    foot_diff = material.norm(result["world"][:, foot, :3] - z["world"][:, foot, :3])
    before, after = (material.mat(q["world"][:, foot, 3:7]) for q in (z, result))
    foot_angle = material.norm(material.log(after @ material.tr(before)))

    def peak(packet):
        joints = packet["qpos"][:, 7:]
        return round(float(np.rad2deg(np.abs(np.diff(joints, axis=0, n=2)).max())), 4)

    return dict(
        arms=hands(result, source, flags, scale, rig.probes),
        motion=dict(input_acceleration_deg=peak(z), peak_acceleration_deg=peak(result)),
        foot_delta_mm=float(foot_diff.max() * 10.0),
        foot_delta_deg=float(np.rad2deg(foot_angle.max())),
    )


def stride(z, src, scale, rig):
    out, report = stride_relief.improve(z, src, rig.calibrated, rig, scale)
    try:
        json.dumps(report, default=lambda value: value.tolist(), allow_nan=False)
    except ValueError:
        return z, dict(status="rejected", rejected=["undefined kinematic diagnostic"])
    if (out is not z) != (report["status"] == "accepted"):
        raise RuntimeError("Stride report does not match the selected pose")
    return out, report
