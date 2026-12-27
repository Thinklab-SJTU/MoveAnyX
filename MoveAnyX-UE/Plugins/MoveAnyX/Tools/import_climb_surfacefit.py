"""Run inside Unreal Editor to create an AnimSequence from target-rig JSON.

Required environment variables:
  SMPLX_TRACK_JSON     absolute JSON path from write_unreal_tracks
  SMPLX_SOURCE_ANIM    existing AnimSequence on the desired Skeleton
  SMPLX_DESTINATION    destination asset path, e.g. /Game/Foo/MyClip
"""
from __future__ import annotations

import json

import unreal


def import_one(json_path: str, source_path: str, destination: str,
               timeline_mode: str = "frame_index",
               skip_missing_bones: bool = False,
               translation_scale: float = 1.0,
               preserve_source_tracks: bool = False,
               track_names: list[str] | None = None,
               rotation_basis: str = "identity",
               preserve_source_transforms: bool = False,
               reference_skeletal_mesh: str | None = None) -> list[str]:
    destination = destination.rstrip("/")
    folder, name = destination.rsplit("/", 1)
    payload = json.loads(open(json_path, encoding="utf-8").read())
    if payload.get("format") != "unreal-animation-tracks-v1":
        raise RuntimeError("unsupported Unreal track file")
    source = unreal.load_asset(source_path)
    if source is None:
        raise RuntimeError("source animation does not exist: " + source_path)
    old = unreal.load_asset(destination + "." + name)
    if old is not None:
        unreal.EditorAssetLibrary.delete_asset(destination)
    asset = unreal.AssetToolsHelpers.get_asset_tools().duplicate_asset(name, folder, source)
    if asset is None:
        raise RuntimeError("failed to create animation: " + destination)
    controller = asset.controller
    controller.open_bracket("Import canonical SMPL-X target animation")
    if not preserve_source_tracks:
        controller.remove_all_bone_tracks()
    fps = float(payload["fps"])
    frames = int(payload["frames"])
    sample_rate = int(round(fps))
    controller.set_frame_rate(unreal.FrameRate(sample_rate, 1))
    # Set the discrete sample count directly. Deriving play length through a
    # float can leave a sub-frame residue and crash UE 5.8 compression.
    if timeline_mode == "frame_index":
        controller.set_number_of_frames(unreal.FrameNumber(max(1, frames - 1)))
    elif timeline_mode == "sample_count":
        controller.set_play_length(frames / sample_rate)
    else:
        raise RuntimeError("unknown timeline_mode: " + timeline_mode)
    zero = [unreal.Vector(0.0, 0.0, 0.0) for _ in range(frames)]
    scales = [unreal.Vector(1.0, 1.0, 1.0) for _ in range(frames)]
    source_poses = None
    reference_mesh = None
    if reference_skeletal_mesh:
        reference_mesh = unreal.load_asset(reference_skeletal_mesh)
        if not isinstance(reference_mesh, unreal.SkeletalMesh):
            raise RuntimeError("reference SkeletalMesh unavailable: " + reference_skeletal_mesh)
    if preserve_source_transforms:
        options = unreal.AnimPoseEvaluationOptions()
        source_frames = int(source.get_editor_property("number_of_sampled_keys"))
        source_poses = [
            source.get_anim_pose_at_frame(
                min(frame, max(0, source_frames - 1)), options)
            for frame in range(frames)
        ]
    skipped_tracks = []
    for track in payload["tracks"]:
        if track_names is not None and track["name"] not in track_names:
            continue
        try:
            if preserve_source_tracks:
                controller.remove_bone_track(track["name"])
            controller.add_bone_track(track["name"])
        except RuntimeError:
            if not skip_missing_bones:
                raise
            skipped_tracks.append(track["name"])
            unreal.log_warning(
                "Skipping animation track missing from target skeleton: "
                + track["name"]
            )
            continue
        if rotation_basis == "identity":
            rotations = [
                unreal.Quat(float(q[1]), float(q[2]), float(q[3]), float(q[0]))
                for q in track["rotations_wxyz"]
            ]
        elif rotation_basis == "smplx_blender_to_ue":
            # Blender/SMPL-X and this UE-imported SMPL-X rig differ by a
            # handedness change whose local quaternion conjugation is
            # (x,y,z,w) -> (-x,y,-z,w).  FBX applies this conversion for the
            # source clip; JSON tracks must apply the same conversion here.
            rotations = [
                unreal.Quat(-float(q[1]), float(q[2]), -float(q[3]), float(q[0]))
                for q in track["rotations_wxyz"]
            ]
        else:
            raise RuntimeError("unknown rotation_basis: " + rotation_basis)
        def convert_position(value):
            x, y, z = map(float, value)
            if rotation_basis == "smplx_blender_to_ue":
                # This SMPL-X asset is displayed with component Roll=+90.
                # Store root translation in that rotation's inverse basis so
                # the resulting world trajectory is (x, -y, z), matching the
                # fitted replay and its interaction object.
                y, z = -z, -y
            return unreal.Vector(
                x * translation_scale,
                y * translation_scale,
                z * translation_scale,
            )
        if source_poses is not None:
            source_transforms = [pose.get_bone_pose(track["name"])
                                 for pose in source_poses]
            # Preserve the template skeleton's rigid local offsets for tracks
            # that only author rotation. A root track may still carry qpos
            # translation and must retain that explicit trajectory.
            if track["positions_cm"] is None and reference_mesh is not None:
                reference_transform = unreal.WalkAnywhereSkeletalLibrary.get_reference_bone_transform(
                    reference_mesh, track["name"])
                positions = [reference_transform.translation for _ in range(frames)]
                track_scales = [reference_transform.scale3d for _ in range(frames)]
            else:
                positions = (
                    [value.translation for value in source_transforms]
                    if track["positions_cm"] is None else
                    [convert_position(v) for v in track["positions_cm"]]
                )
                track_scales = [value.scale3d for value in source_transforms]
        else:
            positions = (zero if track["positions_cm"] is None else
                     [convert_position(v) for v in track["positions_cm"]])
            track_scales = scales
        controller.set_bone_track_keys(
            track["name"], positions, rotations, track_scales, False)
    controller.close_bracket()
    unreal.EditorAssetLibrary.save_loaded_asset(asset)
    unreal.log_warning("SMPLX_TARGET_READY=" + asset.get_path_name())
    # Animation compression runs asynchronously. Starting another destructive
    # edit while the previous sequence is compiling can trip UE 5.8's sample
    # frame assertion, so drain compilation between manifest jobs.
    manager_type = getattr(unreal, "AssetCompilingManager", None)
    if manager_type is not None:
        manager_type.get().finish_all_compilation()
    return skipped_tracks
