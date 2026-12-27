"""Reference-skeleton frames shared by ordinary and HOI sensor mounting."""
from dataclasses import dataclass
from functools import cache
import json
import re

import numpy as np
from scipy.spatial.transform import Rotation


_EYES = (("left_eye_smplhf", "right_eye_smplhf"), ("left_eye", "right_eye"))
_SHOULDERS = (("left_shoulder", "right_shoulder"),
              ("left_shoulder_pitch_link", "right_shoulder_pitch_link"),
              ("left_upper_arm_pitch_link", "right_upper_arm_pitch_link"),
              ("AL1", "AR1"), ("LINK_SHOULDER_PITCH_L", "LINK_SHOULDER_PITCH_R"))
_PELVIS = ("pelvis", "pelvis_link", "hips", "base_link", "root_link", "Trunk", "LINK_BASE")
_CAMERA_BONES = ("d435_link", "std_head_stereo_camera_link")
_HEAD_BONES = ("head", "head_link", "head_pitch_link", "ultra_head_pitch_link", "H2", "LINK_HEAD_YAW")
_TRUNK_BONES = ("torso_link", "spine3", "chest", "chest_link",
                "waist_pitch_link", "waist_link", *_PELVIS)
_BODY_BONES = (*_HEAD_BONES, *_CAMERA_BONES, *_TRUNK_BONES, "head_yaw_link",
               "neck", "neck_01", "neck_pitch_link", "neck_yaw_link", "spine1", "spine2",
               "waist_roll_link", "waist_yaw_link")
_LIMB = re.compile(
    r"(left|right)_(collar|clavicle|shoulder|elbow|upper_arm|lower_arm|forearm|hip|knee|ankle|"
    r"foot|toe)(?:_(?:pitch|roll|yaw))?(?:_link)?"
)
_HAND = re.compile(
    r"(left|right)_(?:wrist(?:_(?:pitch|yaw|roll))?|hand|palm|"
    r"(?:hand_)?(?:thumb|index|middle|ring|pinky)\w*)(?:_link)?"
)
# The eye joints are inside the cornea. Place the virtual lens in front
# of them so the default mount clears the face in the head's own frame.
_EYE_CLEARANCE_CM = 4.0


def mount_kind(mount):
    """Return the known basis, or None for an asset-defined frame."""
    if mount.frame == "native":
        return None
    if mount.view:
        return mount.view
    if mount.apply_smpl_axis_correction or mount.use_head_eye_midpoint:
        return None
    socket = (mount.socket_name or "").lower()
    if socket in (*_HEAD_BONES, *_CAMERA_BONES) and mount.tracking == "smpl":
        return "first_person"
    hand = _HAND.fullmatch(socket)
    if hand:
        return f"{hand[1]}_palm"
    if socket in _BODY_BONES or _LIMB.fullmatch(socket):
        return "body"
    return None


def _value(wire):
    if isinstance(wire, str) and wire.startswith("{"):
        wire = json.loads(wire)
    return wire.get("ReturnValue", wire) if isinstance(wire, dict) else wire


def _axis(wire, names):
    components = {str(key).lower(): value for key, value in wire.items()}
    return np.array([components[name] for name in names], dtype=float)


def _transform(wire):
    data = {str(key).lower(): value for key, value in _value(wire).items()}
    return (_axis(data["translation"], "xyz"),
            Rotation.from_quat(_axis(data["rotation"], "xyzw")),
            _axis(data["scale3d"], "xyz"))


def socket_exists(mesh, name):
    return bool(_value(mesh.DoesSocketExist(InSocketName=name)))


def native_basis_in_centimetres(socket_transform, offset):
    return SkeletalMountBind(np.zeros(3), Rotation.identity()).world_pose(socket_transform, offset)


class _MissingLandmarks(ValueError):
    pass


def _normalized(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-6:
        raise _MissingLandmarks("Mount landmarks do not define distinct axes")
    return vector / length


def _basis(forward, across):
    forward = _normalized(forward)
    across = _normalized(across - forward * np.dot(forward, across))
    return Rotation.from_matrix(np.column_stack((forward, across, np.cross(forward, across))))


@dataclass(frozen=True)
class SkeletalMountBind:
    origin_in_bone: np.ndarray
    rotation_in_bone: Rotation
    eye_clearance_cm: float = 0.

    def world_pose(self, socket_transform, offset):
        location, rotation, scale = _transform(socket_transform)
        basis = rotation * self.rotation_in_bone
        position = location + rotation.apply(scale * self.origin_in_bone)
        # SensorPose is in physical cm even if the imported mesh is scaled.
        position += basis.apply((offset.x + self.eye_clearance_cm, offset.y, offset.z))
        rotation = basis * Rotation.from_euler(
            "ZYX", [offset.yaw, -offset.pitch, -offset.roll], degrees=True)
        yaw, pitch, roll = rotation.as_euler("ZYX", degrees=True)
        return dict(zip("XYZ", map(float, position))), dict(
            Pitch=-float(pitch), Yaw=float(yaw), Roll=-float(roll))


def resolve_mount_frame(mesh, mount):
    """Return the attachment name and optional calibration for this skeleton."""
    @cache
    def index(name):
        return int(_value(mesh.GetBoneIndex(BoneName=name)))

    @cache
    def reference(name):
        position, rotation, scale = _transform(
            mesh.GetRefPoseTransform(BoneIndex=index(name), as_dict=True))
        linear = rotation.as_matrix() @ np.diag(scale)
        parent = _value(mesh.GetParentBone(BoneName=name))
        if not parent or str(parent).lower() == "none":
            return position, rotation, linear
        joint, orientation, parent_linear = reference(str(parent))
        return joint + parent_linear @ position, orientation * rotation, parent_linear @ linear

    def available(names):
        return next((name for name in names if index(name) >= 0), None)

    kind = mount_kind(mount)
    bone = mount.socket_name
    if kind == "first_person":
        if not bone:
            bone = next((name for name in (*_CAMERA_BONES, *_HEAD_BONES)
                         if socket_exists(mesh, name)), None)
        elif mount.view is None and bone.lower() == "head_link":
            bone = available(("d435_link",)) or bone
        if not bone:
            raise ValueError("Skeleton has no known head anchor. Provide an explicit head socket.")
    elif kind == "third_person" and not bone:
        bone = available(_TRUNK_BONES)
    if not bone or kind is None or index(bone) < 0:
        return bone, None
    # Unreal may resolve a socket with this name to a different bone.
    owner = str(_value(mesh.GetSocketBoneName(InSocketName=bone)))
    if owner.lower() != bone.lower():
        return bone, None

    eye_origin = None
    try:
        if kind in {"left_palm", "right_palm"}:
            side = kind.removesuffix("_palm")
            # Same physical axes as SemanticPalmFrame in G1ReplayActor.
            triples = (("wrist_yaw_link", "hand_index_0_link", "hand_middle_0_link"),
                       ("wrist", "index1", "middle1"))
            for parts in triples:
                landmarks = tuple(f"{side}_{part}" for part in parts)
                if all(index(name) >= 0 for name in landmarks):
                    break
            else:
                return bone, None
            wrist, index_finger, middle = (reference(name)[0] for name in landmarks)
            basis = _basis((index_finger + middle) * 0.5 - wrist, index_finger - middle)
        else:
            eyes = next((pair for pair in _EYES if all(index(name) >= 0 for name in pair)), None)
            shoulders = next((pair for pair in _SHOULDERS if all(index(name) >= 0 for name in pair)), None)
            pelvis = available(_PELVIS)
            lateral_pair = (eyes or shoulders) if kind == "first_person" else (shoulders or eyes)
            if not lateral_pair or not pelvis:
                return bone, None
            left, right = (reference(name)[0] for name in lateral_pair)
            top = np.mean([reference(name)[0] for name in (shoulders or eyes)], axis=0)
            lateral = right - left
            basis = _basis(np.cross(lateral, top - reference(pelvis)[0]), lateral)
            if kind == "first_person" and eyes and bone.lower() in _HEAD_BONES:
                eye_origin = (left + right) * 0.5
    except _MissingLandmarks:
        return bone, None

    origin, rest_rotation, rest_linear = reference(bone)
    origin_in_bone = np.zeros(3)
    if eye_origin is not None:
        origin_in_bone = np.linalg.solve(rest_linear, eye_origin - origin)
    return bone, SkeletalMountBind(origin_in_bone, rest_rotation.inv() * basis,
                                   _EYE_CLEARANCE_CM if eye_origin is not None else 0.)
