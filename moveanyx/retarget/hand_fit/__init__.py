"""Palm-relative finger fitting on supported mechanical hand packets."""
from __future__ import annotations

import numpy as np

from . import _anchor, _chains, _digits, _guard
from .bindings import HandSkin, from_native_rig, load_coefficients, load_skins, with_skin_supports

__all__ = [
    "HandSkin", "from_native_rig", "load_coefficients", "load_skins", "with_skin_supports",
    "blend", "propose", "refine",
]


def _validate(packet, model):
    if model is None:
        raise ValueError("Mechanical hand fitting requires calibrated joint descriptors")
    for key, name in (("names", "names"), ("joint_names", "finger_joint_names")):
        if not np.array_equal(model[key], packet[name]):
            raise ValueError(f"Pose and coefficients disagree on {name}")
    count = len(packet["finger_joint_names"])
    n = len(packet["world"])
    if packet["finger_angles"].shape != (n, count) or not np.isfinite(packet["finger_angles"]).all():
        raise ValueError("Invalid finger angle array")
    bones = model["bone"]
    axes = model["axis"]
    drivers = model["driver"]
    if not len(bones) or len(set(bones)) != len(bones) or axes.shape != (len(bones), 3):
        raise ValueError("Expected one axis per driven link")
    if not np.isfinite(axes).all() or np.any(np.linalg.norm(axes, axis=1) == 0):
        raise ValueError("Invalid joint axis")
    if len(drivers) != len(bones) or set(drivers) != set(range(count)):
        raise ValueError("Incomplete or out-of-range finger drivers")
    if min(bones) < 0 or max(bones) >= len(packet["names"]):
        raise ValueError("Driven link is absent from the packet")
    limits = model["limits"]
    if limits.shape != (count, 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] > limits[:, 1]):
        raise ValueError("Invalid joint limits")


def blend(packet, candidate, alpha, model):
    """Blend at driver level with a [frames, 2] left/right schedule, then run FK."""
    if "finger_angles" in packet:
        _validate(packet, model)
    return _chains.blend(packet, candidate, alpha, model)


def propose(packet, source, flags, model, *, skins, scale=1., per_digit=True):
    """Generate an unverified proposal for a caller that owns the final guard.

    Packet world poses are in UE centimetres. Source positions and object
    vertices are right-handed metres. Scale is the linear object multiplier.
    """
    if "finger_angles" not in packet:
        return packet, {"mode": "identity", "reason": "no_finger_drivers"}
    _validate(packet, model)
    flags = np.asarray(flags, dtype=bool)
    n = len(packet["world"])
    if n == 0 or flags.shape != (n, 2) or len(source["positions"]) != n:
        raise ValueError("Pose, source and left/right contact flags must be frame aligned")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a positive object scale")
    candidate, report = _chains.refine(packet, source, flags, model, scale)
    if per_digit:
        if len(skins) != 2:
            raise ValueError("Expected left and right hand skins")
        candidate, report["digits"] = _digits.apply(packet, candidate, source, flags, scale, model, skins)
    return candidate, report


def refine(packet, source, flags, model, *, skins, surface, scale=1., per_digit=True,
           contact_anchors=None):
    """Fit fingers and independently verify the actual weighted mesh.

    Supply both hand skins and the same metric object surface used for
    evaluation. Only the finger angles and their descendant world poses
    may change. Input arrays are never written to. When supplied, the
    two contact anchors are already in scaled object-local metres.
    """
    candidate, report = propose(
        packet, source, flags, model, skins=skins, scale=scale, per_digit=per_digit
    )
    if candidate is packet or np.array_equal(packet["world"], candidate["world"]):
        return candidate, report
    if surface is None or len(skins) != 2:
        raise ValueError("The final guard needs both hand skins and the metric object surface")
    result, report["guard"] = _guard.check(
        packet, candidate, np.asarray(flags, dtype=bool), model, skins, surface
    )
    if contact_anchors is None and "object_relative_contacts" in source:
        contact_anchors = _anchor.landmarks(source, scale)
    if contact_anchors is not None:
        checked = result

        def invalid(proposal, mask):
            return _guard.check(packet, checked, np.asarray(flags, dtype=bool), model,
                                skins, surface, validation_mask=mask, proposal=proposal)

        result, report["anchors"] = _anchor.apply(
            packet, result, flags, _anchor.distances(contact_anchors, skins, surface),
            lambda a, b, weights: _chains.blend(a, b, weights, model), invalid,
        )
    return result, report
