"""Offline refinement of final replay poses stored in UE coordinate conventions."""
from pathlib import Path

import numpy as np


def _check_scope(source, result, rig):
    """Refuse changes outside the two shoulder subtrees and their drivers."""
    from .support_patches import _descendants

    if source.keys() != result.keys():
        raise ValueError("Packet fields changed")
    for key, original in source.items():
        actual = result[key]
        if original.shape != actual.shape or original.dtype != actual.dtype:
            raise ValueError("Packet layout changed: " + key)
        if key not in {"world", "qpos", "finger_angles"} and not np.array_equal(original, actual):
            raise ValueError("Protected field changed: " + key)

    names = [str(n).lower() for n in source["names"]]
    mutable = np.zeros(len(names), bool)
    for side in ("left", "right"):
        root = names.index(side + ("_shoulder_pitch_link" if "qpos" in source else "_shoulder"))
        mutable[_descendants(np.asarray(rig.parents), root)] = True

    before, after = source["world"], result["world"]
    if not np.array_equal(before[:, ~mutable], after[:, ~mutable]):
        raise ValueError("Pose changed outside the arms")
    if not np.array_equal(before[..., 7:], after[..., 7:]):
        raise ValueError("Bone scale changed")
    if "qpos" in source:
        body = np.asarray(rig.bone_ids)[rig.body_ids]
        frozen = np.r_[np.ones(7, bool), ~mutable[body]]
        if not np.array_equal(source["qpos"][:, frozen], result["qpos"][:, frozen]):
            raise ValueError("Root or non-arm joint driver changed")


def refine_final_poses(poses, output=None, *, enabled=False, flags=None, rig=None,
                       skins=(), surface=None, arm_intersections=None):
    """Return (path_to_play, diagnostics) for a finished 30 Hz poses.npz.

    Off, inapplicable or rejected returns the source path without writing.
    On success output must be a new .npz path. Supply aligned bindings as for
    refine_grasp, with a triangle intersection callback for final export.
    By default, contact flags are read from the pose file's contact_flags
    array. Pass a binding.json path or a calibrated pair of HandSkin objects
    as skins.
    """
    source = Path(poses)
    if not enabled:
        return source, dict(applied=False, reason="disabled")
    if output is None or Path(output).suffix.lower() != ".npz":
        raise ValueError("Choose a new .npz output for the extra hand pass")
    target = Path(output)
    if target.exists() or target.resolve() == source.resolve():
        raise FileExistsError(target)
    if not callable(arm_intersections):
        raise ValueError("Final export needs per-frame arm mesh intersection checks")
    from .grasp_refinement import refine_grasp

    with np.load(source, allow_pickle=False) as archive:
        packet = dict(archive)
    if flags is None:
        flags = packet.get("contact_flags")
    if isinstance(skins, (str, Path)):
        from .hand_fit import load_skins

        skins = load_skins(skins, packet["names"])
    for value in packet.values():
        value.flags.writeable = False
    result, report = refine_grasp(
        packet, flags, enabled=True, rig=rig, skins=skins, surface=surface,
        arm_intersections=arm_intersections,
    )
    if not report["applied"]:
        return source, report
    _check_scope(packet, result, rig)
    if report["after"]["arm_collision_frames"] or report["after"]["collision_hand_frames"]:
        raise ValueError("Collision in selected final pose")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        np.savez_compressed(stream, **result)
    return target, report
