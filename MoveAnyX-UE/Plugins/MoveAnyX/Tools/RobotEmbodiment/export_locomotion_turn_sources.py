"""Sample the source catalog's authored and in-place turns for retargeting.

Run through the Unreal Python commandlet with MOVEANYX_TURN_SOURCE_OUTPUT
pointing to a new JSON file. The authored and in-place tracks share a clock.
"""

import json
import os
from pathlib import Path

import unreal


def pack(transform):
    translation = transform.translation
    rotation = transform.rotation
    return [translation.x, translation.y, translation.z, rotation.x, rotation.y,
            rotation.z, rotation.w]


def scale(transform):
    value = transform.scale3d
    return [value.x, value.y, value.z]


def sample(animation, options):
    if not isinstance(animation, unreal.AnimSequence):
        raise ValueError("Expected an animation sequence")
    count = animation.get_editor_property("number_of_sampled_keys")
    duration = animation.get_play_length()
    if count < 2 or duration <= 0:
        raise ValueError(f"Empty turn sequence {animation.get_path_name()}")
    # The sampled key count can differ from the animation data model's clock.
    # GetAnimPoseAtFrame uses the latter, truncating high-rate source clips.
    poses = [animation.get_anim_pose_at_time(duration * frame / (count - 1), options)
             for frame in range(count)]
    bones = poses[0].get_bone_names()
    space = unreal.AnimPoseSpaces.WORLD
    return dict(
        asset=animation.get_path_name(),
        duration_seconds=duration,
        reference={str(bone): pack(poses[0].get_ref_bone_pose(bone, space)) for bone in bones},
        component={str(bone): [pack(pose.get_bone_pose(bone, space)) for pose in poses]
                   for bone in bones},
    )


def sample_targets(targets):
    result = {}
    skeletal_editor = unreal.get_editor_subsystem(unreal.SkeletalMeshEditorSubsystem)
    for name, target in targets.items():
        mesh = unreal.load_asset(target["mesh"])
        walk = unreal.load_asset(target["walk"])
        if not isinstance(mesh, unreal.SkeletalMesh) or not isinstance(walk, unreal.AnimSequence):
            raise ValueError(f"Missing skeletal mesh or navigation sequence for {name}")
        if walk.get_editor_property("skeleton") != mesh.get_editor_property("skeleton"):
            raise ValueError(f"The navigation sequence uses a different skeleton for {name}")
        options = unreal.AnimPoseEvaluationOptions()
        options.set_editor_property("optional_skeletal_mesh", mesh)
        pose = walk.get_anim_pose_at_frame(0, options)
        bones = pose.get_bone_names()
        result[name] = dict(
            mesh=mesh.get_path_name(), walk=walk.get_path_name(),
            parents={str(bone): str(skeletal_editor.get_bone_parent(mesh, bone)) for bone in bones},
            reference={str(bone): pack(pose.get_ref_bone_pose(bone, unreal.AnimPoseSpaces.WORLD))
                       for bone in bones},
            reference_local={str(bone): pack(pose.get_ref_bone_pose(bone)) for bone in bones},
            walk_entry={str(bone): pack(pose.get_bone_pose(bone, unreal.AnimPoseSpaces.WORLD))
                        for bone in bones},
            walk_entry_local={str(bone): pack(pose.get_bone_pose(bone)) for bone in bones},
            walk_local_scale={str(bone): scale(pose.get_bone_pose(bone)) for bone in bones},
        )
    return result


def main():
    output = Path(os.environ["MOVEANYX_TURN_SOURCE_OUTPUT"])
    if output.exists():
        raise FileExistsError(output)
    catalog = unreal.load_asset("/Game/AutoLocomotion/DA_LocomotionCatalog")
    mesh = unreal.load_asset("/Game/SMPL_ACTIONS/SMPL_walk_001")
    if catalog is None or not isinstance(mesh, unreal.SkeletalMesh):
        raise ValueError("Install the default locomotion catalog and its source rig first")
    options = unreal.AnimPoseEvaluationOptions()
    options.set_editor_property("optional_skeletal_mesh", mesh)
    actions = {}
    for action in catalog.get_editor_property("turn_actions"):
        name = str(action.get_editor_property("name"))
        authored = sample(unreal.load_asset(f"/Game/AutoLocomotion/Clips/{name}"), options)
        in_place = sample(action.get_editor_property("animation"), options)
        progress = list(action.get_editor_property("progress"))
        count = len(authored["component"]["pelvis"])
        if (len(in_place["component"]["pelvis"]) != count or len(progress) != count
                or abs(authored["duration_seconds"] - in_place["duration_seconds"]) > 1e-5):
            raise ValueError(f"Turn assets and heading curve disagree for {name}")
        actions[name] = dict(
            nominal_yaw=action.get_editor_property("nominal_yaw"),
            measured_yaw=action.get_editor_property("measured_yaw"),
            heading_progress=progress,
            authored=authored,
            in_place=in_place,
        )
    if not actions:
        raise ValueError("The locomotion catalog has no authored turn actions")
    target_spec = os.environ.get("MOVEANYX_TURN_TARGETS")
    targets = sample_targets(json.loads(Path(target_spec).read_text(encoding="utf-8-sig"))) if target_spec else {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(dict(rig=mesh.get_path_name(), actions=actions, targets=targets),
                  file, separators=(",", ":"))
    unreal.log(f"TURN_SOURCE_EXPORT {len(actions)} {output}")


if __name__ == "__main__":
    main()
