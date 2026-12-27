"""Step 1: Extract Mixamo joint positions + SMPL reference.
Blender script. Imports Mixamo FBX, creates SMPL-X skeleton, dumps
world-space joint positions for both to .npz for offline fitting.

Usage:
  blender --background --python dump_positions.py -- \
    <mixamo.fbx> <out.npz> [--gender neutral]
"""
import addon_utils
import os
import sys

import bpy
from mathutils import Vector
import numpy as np

# 22-joint Mixamo skeleton (mixamorig naming)
MIXAMO_NAMES = [
    "mixamorig:Hips", "mixamorig:LeftUpLeg", "mixamorig:RightUpLeg",
    "mixamorig:Spine", "mixamorig:LeftLeg", "mixamorig:RightLeg",
    "mixamorig:Spine1", "mixamorig:LeftFoot", "mixamorig:RightFoot",
    "mixamorig:Spine2", "mixamorig:LeftToeBase", "mixamorig:RightToeBase",
    "mixamorig:Neck", "mixamorig:LeftShoulder", "mixamorig:RightShoulder",
    "mixamorig:Head", "mixamorig:LeftArm", "mixamorig:RightArm",
    "mixamorig:LeftForeArm", "mixamorig:RightForeArm",
    "mixamorig:LeftHand", "mixamorig:RightHand",
]

# SMPL-X body joints (first 22, matching Mixamo 1:1 by index)
SMPLX_BODY = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
]

SMPLX_PARENT = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]


def world_pos_3d(rig, bone):
    """World-space position of a pose bone's origin."""
    m = rig.matrix_world @ bone.matrix
    return Vector((m[0][3], m[1][3], m[2][3]))


def process_file(fbx, out_npz, gender="neutral"):
    """Import Mixamo FBX, create SMPL skeleton, dump joint positions to npz."""
    addon_root = os.environ.get("MOVEANYX_BLENDER_ADDONS")
    if addon_root:
        sys.path.insert(0, addon_root)
    if addon_utils.enable("smplx_blender_addon") is None:
        raise RuntimeError("Install the SMPL-X Blender add-on in this Blender installation")
    bpy.ops.import_scene.fbx(
        filepath=fbx, use_anim=True, ignore_leaf_bones=True,
        automatic_bone_orientation=True,
    )
    src = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    sc = bpy.context.scene

    # ---- 2) Create SMPL-X skeleton ----
    bpy.context.window_manager.smplx_tool.smplx_gender = gender
    bpy.ops.scene.smplx_add_gender()
    smpl = bpy.context.object.parent
    for o in list(bpy.data.objects):
        if o.type == "MESH":
            bpy.data.objects.remove(o, do_unlink=True)

    # ---- 3) Determine frame range ----
    fb, le = int(sc.frame_start), int(sc.frame_end)
    if src.animation_data and src.animation_data.action:
        fb = int(src.animation_data.action.frame_range[0])
        le = int(src.animation_data.action.frame_range[1])
    n_frames = le - fb + 1
    print(f"[dump] frames {fb}..{le} ({n_frames} frames)")

    # Reset SMPL to identity pose
    for j in range(22):
        name = SMPLX_BODY[j]
        if name not in smpl.data.bones:
            continue
        smpl.pose.bones[name].rotation_mode = "QUATERNION"
        smpl.pose.bones[name].rotation_quaternion = (1, 0, 0, 0)
    bpy.context.view_layer.update()

    # ---- 4) Dump world positions per frame ----
    mix_frames = np.zeros((n_frames, 22, 3), dtype=np.float32)
    # Remove each FBX bone's bind frame before comparing orientations. This
    # cancels Blender's per-bone axis conventions and automatic bone rolls.
    bind = [src.matrix_world @ src.data.bones[name].matrix_local for name in MIXAMO_NAMES]
    bind_pos = np.array([list(m.translation) for m in bind], dtype=np.float32)
    bind_inv = [m.to_quaternion().inverted() for m in bind]
    mix_rotations = np.empty((n_frames, 22, 3, 3), dtype=np.float32)
    smpl_frames = np.zeros((n_frames, 22, 3), dtype=np.float32)

    for i, f in enumerate(range(fb, le + 1)):
        sc.frame_set(f)

        # Mixamo positions
        for j in range(22):
            matrix = src.matrix_world @ src.pose.bones[MIXAMO_NAMES[j]].matrix
            mix_frames[i, j] = matrix.translation
            mix_rotations[i, j] = (matrix.to_quaternion() @ bind_inv[j]).to_matrix()

        # SMPL identity positions (rest pose, not animated)
        for j in range(22):
            name = SMPLX_BODY[j]
            if name not in smpl.data.bones:
                continue
            p = world_pos_3d(smpl, smpl.pose.bones[name])
            smpl_frames[i, j] = [p.x, p.y, p.z]

        if i % 50 == 0:
            print(f"[dump] frame {i}/{n_frames}")

    np.savez(
        out_npz,
        mix_frames=mix_frames,
        mix_bind=bind_pos,
        mix_rotations=mix_rotations,
        smpl_frames=smpl_frames,
        parents=np.array(SMPLX_PARENT, dtype=np.int32),
        framerate=np.array(sc.render.fps / sc.render.fps_base, dtype=np.float32),
        mix_names=np.array(MIXAMO_NAMES, dtype=object),
        smpl_names=np.array(SMPLX_BODY, dtype=object),
    )
    print(f"[dump] saved {out_npz}")


if __name__ == "__main__":
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        print("Usage: blender --background --python dump_positions.py -- <mixamo.fbx> <out.npz> [--gender neutral]")
        sys.exit(1)

    fbx = argv[0]
    out_npz = argv[1]
    gender = "neutral"
    for a in argv[2:]:
        if a.startswith("--gender="):
            gender = a.split("=")[1]

    process_file(fbx, out_npz, gender)
