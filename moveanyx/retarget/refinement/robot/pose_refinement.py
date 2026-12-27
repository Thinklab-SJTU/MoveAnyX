"""Postprocess retarget packets with calibrated geometry and a fixed object track.

No file selection, task IDs or evaluation scores enter the solver. This
entry point operates on the same packets that feed a UE replay.
"""

from __future__ import annotations

import numpy as np

from ... import hand_fit, support_posture


def refine_replay(
    packet,
    source,
    flags,
    *,
    support_model,
    hand_model=None,
    skins=(),
    surface=None,
    object_scale=1.0,
    contact_anchors=None,
):
    """Fit fingers, recheck the weighted skins, then place the legs.

    A rig with finger drivers requires calibrated hand data, two skins,
    and a surface for exactly this object track. Other packets keep the
    supplied hands.
    Pass contact_anchors as fixed left and right local landmarks in metres
    after scaling the object to additionally protect the source grasp.
    The returned packet may share unchanged arrays with the input.
    """
    if "finger_angles" in packet and (hand_model is None or len(skins) != 2 or surface is None):
        raise ValueError("Expected calibrated hands, both skins and the tracked object surface")
    hands, hand_report = hand_fit.refine(
        packet,
        source,
        flags,
        hand_model,
        skins=skins,
        surface=surface,
        scale=object_scale,
        contact_anchors=contact_anchors,
    )
    result, body_report = support_posture.fit_support(hands, source, support_model, object_scale)
    # Protect all weighted transforms, including any unexpected skin weights
    # outside the hand subtree. A change would invalidate the geometry check.
    for skin in skins:
        joints = np.unique(skin.map[skin.ids][skin.weights != 0])
        if not np.array_equal(hands["world"][:, joints], result["world"][:, joints]):
            raise ValueError("Support solve moved a bone affecting the verified hand skin")
    if not np.array_equal(result["objects"], packet["objects"]):
        raise ValueError("Object track changed")
    return result, {"hand": hand_report, "support": body_report}


def repair_loaded_pose(
    packet,
    source,
    flags,
    *,
    support_model=None,
    hand_model=None,
    skins=(),
    object_scale=1.0,
):
    """Optional source-relative repair on the *finished* synchronized replay.

    Unlike fit_support, this pass is allowed to change the thorax and arms.
    For rigid driven packets pass a calibrated support_model with physical
    hinge limits. A slipping grasp also requires the matching finger model
    and both skins. The object track, timebase and array order are preserved.
    """
    from .reach_posture import repair_loaded_reach

    out, report = repair_loaded_reach(
        packet,
        source,
        flags,
        support_model,
        hand_model=hand_model,
        skins=skins,
        object_scale=object_scale,
    )
    for key in ("objects", "source_frames", "blend_frames", "blend_alpha"):
        if key in packet and not np.array_equal(packet[key], out[key]):
            raise ValueError(f"Repair changed {key}")
    return out, report
