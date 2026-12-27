"""Run the coupled mechanical refinement stages without reading motion caches."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ... import hand_fit, support_posture
from . import (
    arm,
    clearance,
    closure,
    final_clearance,
    final_withdraw,
    placement,
    recovery,
    stages,
    untangle,
)
from .geometry import WeightedSkin
from .palm_contact_pose import MechanicalArms


@dataclass(frozen=True)
class Calibration:
    urdf: Path
    binding: Path
    body: dict
    hand: dict
    calibrated: dict
    probes: tuple


def _check_input(packet, source, anchors, flags, scale, model):
    count = len(packet["world"])
    if count < 3 or flags.shape != (count, 2) or anchors.shape != (count, 2, 3):
        raise ValueError(
            "Expected frame-aligned left/right contacts, anchors and at least three frames"
        )
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Object scale must be positive and finite")
    if not np.array_equal(packet["names"], model["names"]):
        raise ValueError("Mechanical body calibration and native bone order differ")
    if not np.array_equal(packet["source_frames"], np.arange(count)) or np.any(
        packet["blend_alpha"]
    ):
        raise ValueError("Mechanical refinement needs a native packet before blending or retiming")
    times = np.asarray(source["time_seconds"], dtype=float)
    if times.shape != (count,) or not np.allclose(np.diff(times), 1 / 30, atol=1.0e-7, rtol=0.0):
        raise ValueError("Mechanical refinement requires source measurements sampled at 30 Hz")
    if any(len(source[key]) != count for key in ("positions", "object_pos", "object_quat_xyzw")):
        raise ValueError("Source and target timelines differ")
    if len(packet["objects"]) != count or len(packet["qpos"]) != count:
        raise ValueError("Objects and robot drivers must be frame-aligned")


def _check_output(name, before, after, rig=None):
    if before.keys() != after.keys():
        raise ValueError(f"{name} changed the set of native pose channels")
    for key, original in before.items():
        value = after[key]
        if original.shape != value.shape:
            raise ValueError(f"{name} changed the shape of {key}")
        if key in ("world", "qpos", "finger_angles"):
            if not np.isfinite(value).all():
                raise ValueError(f"{name} produced non-finite {key}")
        elif not np.array_equal(original, value):
            raise ValueError(f"{name} changed immutable channel {key}")
    if rig is None:
        return
    if not np.allclose(
        np.linalg.norm(after["world"][..., 3:7], axis=-1), 1.0, atol=1.0e-5, rtol=0.0
    ):
        raise ValueError(f"{name} produced non-unit bone rotations")
    for field, offset, limits in (
        ("qpos", 7, rig.calibrated["limit"]),
        ("finger_angles", 0, rig.hand["limits"]),
    ):
        lo, hi = limits.T
        old = before[field][:, offset:]
        new = after[field][:, offset:]
        if np.any(new < np.minimum(old, lo) - 1.0e-5) or np.any(new > np.maximum(old, hi) + 1.0e-5):
            raise ValueError(f"{name} moved a driver outside its calibrated bounds")


def solve(
    packet,
    source,
    object_local_points,
    flags,
    *,
    profile,
    resources,
    body_coefficients,
    hand_coefficients,
    scale,
    on_stage,
):
    anchors = np.asarray(object_local_points)
    flags = np.asarray(flags, dtype=bool)
    scale = float(scale)
    model = hand_fit.load_coefficients(body_coefficients)
    fingers = hand_fit.load_coefficients(hand_coefficients)
    _check_input(packet, source, anchors, flags, scale, model)
    reports = {}

    def publish(name, result, details):
        reports[name] = details
        if on_stage is not None:
            on_stage(name, result, details)

    placed, info = placement.place(packet, source, anchors, flags, scale, model)
    _check_output("placement", packet, placed)
    publish("placement", placed, info)

    chain = MechanicalArms(placed, resources, profile, "cpu")
    urdf = chain.rig.robot.path
    binding = chain.rig.binding_path
    skins = hand_fit.load_skins(binding, model["names"])
    weighted = tuple(WeightedSkin(**vars(skin)) for skin in skins)
    rig = Calibration(
        urdf,
        binding,
        model,
        fingers,
        support_posture.with_urdf_leg_limits(placed, model, urdf),
        tuple(closure.Probes.build(skin) for skin in skins),
    )
    result, info = arm.solve(
        chain,
        dict(skins=skins),
        weighted,
        source,
        anchors,
        flags,
        scale,
        rig.calibrated,
        fingers,
        model,
    )
    # Native FK derives the drives from the calibrated bind for packets
    # that arrive with only a body qpos and the complete bone transforms.
    drives = np.asarray([chain.rig.joint_names[i] for i in chain.rig.finger_ids])
    if not np.array_equal(result["finger_joint_names"], drives) or result[
        "finger_angles"
    ].shape != (len(flags), len(drives)):
        raise ValueError("Native hand export changed the driver order or timeline")
    native_input = dict(placed)
    native_input.setdefault("finger_joint_names", drives)
    native_input.setdefault("finger_angles", result["finger_angles"])
    _check_output("native", native_input, result)
    publish("native", result, info)

    for name, operation in [
        ("arm_stage", stages.arm_path),
        ("body10", stages.supported_reach),
        ("smooth11", stages.smooth_arms),
        ("steady13", stages.balance),
        ("guarded15", clearance.solve),
        ("stride16", stages.stride),
        ("withdraw143", final_withdraw.solve),
        ("upper143", untangle.solve),
        ("release143", recovery.solve),
        ("poses", final_clearance.solve),
    ]:
        previous = result
        if operation in (clearance.solve, stages.stride):
            result, info = operation(previous, source, scale, rig)
        else:
            result, info = operation(previous, source, flags, scale, rig)
        constrained = operation in (
            stages.arm_path,
            stages.supported_reach,
            stages.smooth_arms,
            stages.balance,
            stages.stride,
        )
        _check_output(name, previous, result, rig if constrained else None)
        if operation in (stages.supported_reach, stages.smooth_arms, stages.balance):
            info.update(stages.describe(previous, result, source, flags, scale, rig))
        publish(name, result, info)
    return result, reports
