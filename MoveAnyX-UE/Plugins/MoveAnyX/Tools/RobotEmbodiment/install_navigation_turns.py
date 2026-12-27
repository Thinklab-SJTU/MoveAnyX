"""Create an Unreal navigation profile and its retargeted turn sequences."""

from fractions import Fraction
import json
import os
from pathlib import Path

import unreal


def install_component_root(clip, template, mesh, root, count):
    bone = root["bone"]
    if not mesh or len(root["positions_cm"]) != count:
        raise ValueError(f"Invalid component-space root track for {bone}")
    parent = unreal.get_editor_subsystem(unreal.SkeletalMeshEditorSubsystem).get_bone_parent(mesh, bone)
    options = unreal.AnimPoseEvaluationOptions()
    options.set_editor_property("optional_skeletal_mesh", mesh)
    positions, rotations, scales = [], [], []
    for frame, component in enumerate(root["positions_cm"]):
        pose = template.get_anim_pose_at_frame(frame, options)
        local = pose.get_bone_pose(bone)
        position = unreal.Vector(*component)
        if str(parent) != "None":
            parent_pose = pose.get_bone_pose(parent, unreal.AnimPoseSpaces.WORLD)
            position = parent_pose.inverse_transform_location(position)
        positions.append(position)
        rotations.append(local.rotation)
        scales.append(local.scale3d)
    if not clip.controller.set_bone_track_keys(bone, positions, rotations, scales, False):
        raise ValueError(f"Could not set the centered root on {clip.get_path_name()}")


def install_clip(tools, folder, name, base, motion, *, loop=None, mesh=None):
    if unreal.EditorAssetLibrary.does_asset_exist(f"{folder}/{name}"):
        raise FileExistsError(f"{folder}/{name}")
    template = unreal.load_asset(motion["template"]) if "template" in motion else base
    if not isinstance(template, unreal.AnimSequence) or template.get_editor_property(
            "skeleton") != base.get_editor_property("skeleton"):
        raise ValueError(f"Missing animation template on the target skeleton for {name}")
    clip = tools.duplicate_asset(name, folder, template)
    if not isinstance(clip, unreal.AnimSequence):
        raise RuntimeError(f"Cannot create {folder}/{name}")
    count = motion["frames"]
    rate = Fraction(motion["fps"]).limit_denominator(1001)
    if "tracks" in motion:
        controller = clip.controller
        controller.open_bracket("Install retargeted animation tracks", False)
        try:
            controller.remove_all_bone_tracks(False)
            controller.set_frame_rate(unreal.FrameRate(rate.numerator, rate.denominator), False)
            controller.set_number_of_frames(unreal.FrameNumber(count - 1), False)
            for bone, frames in motion["tracks"].items():
                positions = [unreal.Vector(*key[:3]) for key in frames]
                rotations = [unreal.Quat(*key[3:7]) for key in frames]
                scales = [unreal.Vector(*key[7:]) for key in frames]
                if len(frames) != count or not controller.add_bone_curve(bone, False):
                    raise ValueError(f"Invalid animation track {bone} in {name}")
                if not controller.set_bone_track_keys(bone, positions, rotations, scales, False):
                    raise ValueError(f"Could not write animation track {bone} in {name}")
        finally:
            controller.close_bracket(False)
    if "component_root" in motion:
        install_component_root(clip, template, mesh, motion["component_root"], count)
    for curve, values in motion["footplants"].items():
        if len(values) != count:
            raise ValueError(f"Foot contact curve does not match the animation clock for {name}")
        animations = unreal.AnimationLibrary
        if animations.does_curve_exist(clip, curve, unreal.RawCurveTrackTypes.RCT_FLOAT):
            animations.remove_curve(clip, curve)
        animations.add_curve(clip, curve)
        animations.add_float_curve_keys(clip, curve, [frame / float(rate) for frame in range(count)], values)
    clip.set_editor_property("enable_root_motion", False)
    if loop is not None:
        clip.set_editor_property("loop", loop)
        if bool(clip.get_editor_property("loop")) != loop:
            raise RuntimeError(f"Could not set animation looping for {name}")
    if abs(clip.get_play_length() - (count - 1) / float(rate)) > 1e-4:
        raise ValueError(f"Unreal changed the sampled animation clock for {name}")
    if not unreal.EditorAssetLibrary.save_loaded_asset(clip):
        raise RuntimeError(f"Could not save {clip.get_path_name()}")
    return clip


def install_rig(root, name, spec):
    folder = f"{root}/{name}"
    if unreal.EditorAssetLibrary.does_directory_exist(folder) and unreal.EditorAssetLibrary.list_assets(folder):
        raise FileExistsError(folder)
    walk = unreal.load_asset(spec["walk"])
    mesh = unreal.load_asset(spec["mesh"])
    if not isinstance(walk, unreal.AnimSequence) or not isinstance(mesh, unreal.SkeletalMesh):
        raise ValueError(f"Missing walk template or target mesh for {name}")
    skeleton = mesh.get_editor_property("skeleton")
    if walk.get_editor_property("skeleton") != skeleton:
        raise ValueError(f"Walk template has a different skeleton for {name}")
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    turns = {action: install_clip(tools, folder, action, walk, motion, mesh=mesh)
             for action, motion in spec["actions"].items()}
    cls = unreal.load_class(None, "/Script/MoveAnyX.HumanoidNavigationProfile")
    factory = unreal.DataAssetFactory()
    factory.set_editor_property("data_asset_class", cls)
    profile = tools.create_asset("DA_Navigation", folder, cls, factory)
    profile.set_editor_property("forward_walk", walk)
    if spec["backward_walk"]:
        backward = unreal.load_asset(spec["backward_walk"])
        if not isinstance(backward, unreal.AnimSequence) or backward.get_editor_property("skeleton") != skeleton:
            raise ValueError(f"Backward clip has a different skeleton for {name}")
        profile.set_editor_property("backward_walk", backward)
    profile.set_editor_property("clip_yaw_offset", spec["clip_yaw_offset"])
    profile.set_editor_property("turn_animations", turns)
    if not unreal.EditorAssetLibrary.save_loaded_asset(profile):
        raise RuntimeError(f"Could not save {profile.get_path_name()}")
    return dict(profile=profile.get_path_name(), mesh=mesh.get_path_name(),
                turns={name: clip.get_path_name() for name, clip in turns.items()})


def main():
    packet = Path(os.environ["MOVEANYX_TURN_TRACKS"])
    root = os.environ["MOVEANYX_TURN_PROFILE_ROOT"].rstrip("/")
    output = Path(os.environ["MOVEANYX_TURN_PROFILE_RECEIPT"])
    if output.exists():
        raise FileExistsError(output)
    rigs = json.loads(packet.read_text(encoding="utf8"))
    receipt = {name: install_rig(root, name, spec) for name, spec in rigs.items()}
    with output.open("x", encoding="utf8") as file:
        json.dump(receipt, file, indent=2)
    unreal.log(f"TURN_PROFILE_INSTALL {len(receipt)} {output}")


if __name__ == "__main__":
    main()
