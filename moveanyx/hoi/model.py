"""Validated three-phase humanoid-object navigation requests."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import csv
import json
import pickle
from math import isfinite
from pathlib import Path

import numpy as np

from moveanyx.interactions.model import CarryInteraction
from moveanyx.motion_search.segmentation import load_interaction_sequence
from moveanyx.motion_search.three_phase import PhaseClip, segment_three_phases
from moveanyx.motion_search.bvh import load_bvh, world_positions


# The SMPL-X conversion first rotates HiPHI Y-up into canonical Z-up.  UE's
# imported SMPL-X skeleton then applies the measured handedness-changing basis
# (x, y, z) -> (-y, -x, z).  Raw HiPHI object/joint tracks must receive both
# stages so they follow the imported AnimSequence root motion.  Applying only
# the first stage makes the body travel along UE +X while the prop escapes
# along UE -Y.
_HIPHI_YUP_TO_UE = np.asarray((
    (0.0, 0.0, 1.0),
    (-1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
))

# Offline SMPL-X fitting and contact optimization stay in the canonical
# right-handed Z-up frame produced by ``hiphi_amass_yup_to_zup.py``.  Keep this
# transform separate from the net raw-capture-to-imported-UE transform above:
# the latter also includes the handedness change applied by the UE skeleton.
_HIPHI_YUP_TO_SMPLX_ZUP = np.asarray((
    (1.0, 0.0, 0.0),
    (0.0, 0.0, -1.0),
    (0.0, 1.0, 0.0),
))


def _hiphi_yup_positions_to_ue(values: np.ndarray) -> np.ndarray:
    """Rotate HiPHI Y-up positions into the imported SMPL-X/UE basis."""
    return np.asarray(values, dtype=np.float64) @ _HIPHI_YUP_TO_UE.T


# Contact optimization runs after HiPHI has already been converted to the
# SMPL-X Z-up convention.  The imported UE skeleton uses a left-handed basis
# whose measured displacement mapping is (x, y, z) -> (-y, -x, z).  This is
# deliberately separate from ``_HIPHI_YUP_TO_UE``: applying the raw-capture
# conversion twice makes the character and prop follow different axes.
_SMPLX_ZUP_TO_UE = np.asarray((
    (0.0, -1.0, 0.0),
    (-1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0),
))


def _smplx_zup_positions_to_ue(values: np.ndarray) -> np.ndarray:
    """Map optimized SMPL-X Z-up positions to the imported UE basis."""
    return np.asarray(values, dtype=np.float64) @ _SMPLX_ZUP_TO_UE.T


def _rotation_matrix_to_ue_rotator(rotation: np.ndarray) -> tuple[float, float, float]:
    """Return Unreal Roll/Pitch/Yaw for a rotation matrix in UE axes."""
    roll = np.arctan2(-rotation[2, 1], rotation[2, 2])
    pitch = np.arcsin(np.clip(rotation[2, 0], -1.0, 1.0))
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    return tuple(float(value) for value in np.degrees((roll, pitch, yaw)))


def _wxyz_smplx_to_ue_rotator(q: np.ndarray) -> tuple[float, float, float]:
    """Convert an optimized SMPL-X WXYZ quaternion to an Unreal rotator."""
    q = np.asarray(q, dtype=np.float64)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    w, x, y, z = q
    source_rotation = np.asarray((
        (1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)),
        (2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)),
        (2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)),
    ))
    rotation = _SMPLX_ZUP_TO_UE @ source_rotation @ _SMPLX_ZUP_TO_UE.T
    return _rotation_matrix_to_ue_rotator(rotation)


# The G1 contact solver is right-handed while UE is left-handed.  The imported
# G1 mesh also has actor-space yaw -90, so the measured world mapping is the
# handedness-changing (x, y, z) -> (-y, -x, z), not a pure +90 degree yaw.
# Keep this independent from the SMPL-X conversion.
_G1_MUJOCO_ZUP_TO_UE = np.asarray((
    (0.0, -1.0, 0.0),
    (-1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0),
))


def _g1_mujoco_zup_positions_to_ue(values: np.ndarray) -> np.ndarray:
    """Map optimized G1 MuJoCo Z-up positions to its imported UE basis."""
    return np.asarray(values, dtype=np.float64) @ _G1_MUJOCO_ZUP_TO_UE.T


def _wxyz_g1_to_ue_rotator(q: np.ndarray) -> tuple[float, float, float]:
    """Convert an optimized G1 MuJoCo WXYZ quaternion to an UE rotator."""
    q = np.asarray(q, dtype=np.float64)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    w, x, y, z = q
    source_rotation = np.asarray((
        (1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)),
        (2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)),
        (2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)),
    ))
    rotation = (
        _G1_MUJOCO_ZUP_TO_UE @ source_rotation
        @ _G1_MUJOCO_ZUP_TO_UE.T
    )
    return _rotation_matrix_to_ue_rotator(rotation)

class HoiNavPlaybackMode(str, Enum):
    """How HoiNav turns a source HOI recording into engine motion."""

    ORIGINAL = "original"
    NAVIGATION = "navigation"
    STAGED = "staged"


@dataclass(frozen=True)
class HoiNavOriginalPlan:
    """One untouched contiguous human/object timeline from HiPHI.

    Object locations are expressed in UE centimetres relative to the source
    pelvis at the first frame.  Applying one world anchor to both the imported
    root-motion clip and these locations preserves the authored relationship
    without task-space pickup, navigation, IK, looping, or endpoint edits.
    """

    motion_path: str
    object_id: str
    start: int
    end: int
    fps: float
    source_frame_indices: tuple[int, ...]
    pelvis_locations_cm: tuple[tuple[float, float, float], ...]
    left_hand_locations_cm: tuple[tuple[float, float, float], ...]
    right_hand_locations_cm: tuple[tuple[float, float, float], ...]
    object_locations_cm: tuple[tuple[float, float, float], ...]
    object_rotations_degrees: tuple[tuple[float, float, float], ...]
    scale_to_smplx: float
    # Outward object-contact normals inferred from each captured palm plane and
    # expressed in the tracked object's local frame.  Wrist position alone is
    # ambiguous at a box edge: in 0107 the left wrist overhangs the front and
    # top faces, while the captured palm actually faces the left/top edge.
    left_palm_surface_normals_local: tuple[tuple[float, float, float], ...] = ()
    right_palm_surface_normals_local: tuple[tuple[float, float, float], ...] = ()
    left_contact_locations_cm: tuple[tuple[float, float, float], ...] = ()
    right_contact_locations_cm: tuple[tuple[float, float, float], ...] = ()
    # Embedded HiPHI surface anchors, expressed in the contact solver's object
    # local frame and converted to UE centimetres. These are the invariant
    # contact locations; fitted/optimized palms may move toward them, but the
    # anchors themselves must never be re-estimated from a retargeted wrist.
    left_contact_points_local_cm: tuple[tuple[float, float, float], ...] = ()
    right_contact_points_local_cm: tuple[tuple[float, float, float], ...] = ()
    left_contact_normals_local: tuple[tuple[float, float, float], ...] = ()
    right_contact_normals_local: tuple[tuple[float, float, float], ...] = ()
    # Optional embodiment-specific body-frame origin evaluated by the offline
    # solver.  This is intentionally distinct from the animation pelvis/root:
    # some retargeted skeletons keep that root at the actor origin while their
    # physical torso is represented by other links.
    body_frame_origin_locations_cm: tuple[tuple[float, float, float], ...] = ()
    # True when object/pelvis tracks came from the evaluated offline contact
    # solve rather than the raw mocap tracks.  The SPEAR backend then replays
    # this rigid relationship and must not infer the prop pose from wrist
    # joints a second time.
    offline_contact_solved: bool = False
    # Provenance also defines the meaning of contact_points_object. Measured
    # anchors are surface points; the original-wrist patch stores wrist IK
    # targets in the same object-local slot.
    contact_target_source: str = "embedded_measured_surface"
    source_facing_yaws_degrees: tuple[float, ...] = ()
    # Captured left and right knuckle centres relative to the tracked object.
    source_palm_points_local_cm: tuple[tuple[tuple[float, float, float], ...], ...] = ()
    # In the same scaled, pelvis-origin coordinates as the raw object track.
    source_floor_z_cm: float | None = None
    source_leg_length_cm: float | None = None
    source_foot_locations_cm: tuple[tuple[tuple[float, float, float], ...], ...] = ()

    @property
    def frame_count(self) -> int:
        return self.end - self.start

    @property
    def duration_seconds(self) -> float:
        return self.frame_count / self.fps


def _offline_contact_plan(
    plan: HoiNavOriginalPlan,
    motion_path: str,
    pelvis_bone: str,
    body_frame_origin_bones: tuple[str, ...],
    left_palm_bones: tuple[str, ...],
    right_palm_bones: tuple[str, ...],
) -> HoiNavOriginalPlan:
    path = Path(motion_path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"hoi_nav offline contact motion does not exist: {path}")

    if path.suffix.lower() in {".pkl", ".pickle"}:
        with path.open("rb") as stream:
            values = pickle.load(stream)
        if not isinstance(values, dict):
            raise ValueError("G1 offline contact motion must contain a mapping")
        required = {
            "fps", "world_body_pos", "link_body_list", "object_pos",
            "object_rot", "contact_target_source",
        }
        missing = sorted(required.difference(values))
        if missing:
            raise ValueError(
                "G1 offline contact motion is missing evaluated tracks: "
                + ", ".join(missing)
            )
        if str(values["contact_target_source"]) != "embedded_measured_surface":
            raise ValueError(
                "G1 fragmented HoiNav requires embedded measured-surface "
                "contact targets"
            )
        links = tuple(str(value) for value in values["link_body_list"])
        # Runtime palm names belong to the UE target skeleton. G1's imported
        # skeleton has an explicit hand_palm_link, while the MuJoCo contact
        # export attaches middle_0 directly to wrist_yaw and therefore has no
        # matching palm link. Keep the runtime socket honest and use middle_0
        # only as the source-track proxy when loading the solver result.
        def source_link_name(value: str) -> str:
            if value in links:
                return value
            alias = value.replace("_hand_palm_link", "_hand_middle_0_link")
            return alias if alias in links else value

        source_left_palm_bones = tuple(
            source_link_name(value) for value in left_palm_bones
        )
        source_right_palm_bones = tuple(
            source_link_name(value) for value in right_palm_bones
        )
        requested_links = (
            pelvis_bone, *body_frame_origin_bones,
            *source_left_palm_bones, *source_right_palm_bones,
        )
        absent_links = tuple(value for value in requested_links if value not in links)
        if absent_links:
            raise ValueError(
                "G1 offline contact motion is missing body links: "
                + ", ".join(absent_links)
            )
        world_body_pos = np.asarray(values["world_body_pos"], dtype=np.float64)
        object_world = np.asarray(values["object_pos"], dtype=np.float64)
        object_rot_wxyz = np.asarray(values["object_rot"], dtype=np.float64)
        fps = float(np.asarray(values["fps"]).reshape(-1)[0])
        expected = plan.frame_count
        if world_body_pos.ndim != 3 or world_body_pos.shape[2] != 3:
            raise ValueError(
                "G1 world_body_pos must have shape (frames, links, 3), got "
                f"{world_body_pos.shape}"
            )
        if (world_body_pos.shape[0] != expected
                or world_body_pos.shape[1] != len(links)
                or object_world.shape != (expected, 3)
                or object_rot_wxyz.shape != (expected, 4)):
            raise ValueError(
                "G1 offline contact tracks must match the selected source range: "
                f"expected {expected} frames, got bodies={world_body_pos.shape}, "
                f"object={object_world.shape}, rotations={object_rot_wxyz.shape}"
            )
        pelvis_world = world_body_pos[:, links.index(pelvis_bone)]
        body_origin_world = (
            world_body_pos[:, [
                links.index(value) for value in body_frame_origin_bones
            ]].mean(axis=1)
            if body_frame_origin_bones else pelvis_world
        )
        left_palm_world = world_body_pos[:, [
            links.index(value) for value in source_left_palm_bones
        ]].mean(axis=1)
        right_palm_world = world_body_pos[:, [
            links.index(value) for value in source_right_palm_bones
        ]].mean(axis=1)
        if (not np.isfinite(world_body_pos).all()
                or not np.isfinite(object_world).all()
                or not np.isfinite(object_rot_wxyz).all()):
            raise ValueError("G1 offline contact tracks contain non-finite values")
        if abs(fps - plan.fps) > 1e-4:
            raise ValueError(
                f"G1 offline contact fps {fps} does not match source fps {plan.fps}"
            )
        origin = pelvis_world[0]
        pelvis_cm = _g1_mujoco_zup_positions_to_ue(
            pelvis_world - origin
        ) * 100.0
        object_cm = _g1_mujoco_zup_positions_to_ue(
            object_world - origin
        ) * 100.0
        left_palm_cm = _g1_mujoco_zup_positions_to_ue(
            left_palm_world - origin
        ) * 100.0
        right_palm_cm = _g1_mujoco_zup_positions_to_ue(
            right_palm_world - origin
        ) * 100.0
        body_origin_cm = _g1_mujoco_zup_positions_to_ue(
            body_origin_world - origin
        ) * 100.0
        contact_points = np.asarray(
            values.get("contact_points_object", np.empty((0, 2, 3))),
            dtype=np.float64,
        )
        contact_normals = np.asarray(
            values.get("contact_normals_object", np.empty((0, 2, 3))),
            dtype=np.float64,
        )
        if contact_points.shape not in {(0, 2, 3), (expected, 2, 3)}:
            raise ValueError("G1 contact_points_object must have shape (frames, 2, 3)")
        if contact_normals.shape not in {(0, 2, 3), (expected, 2, 3)}:
            raise ValueError("G1 contact_normals_object must have shape (frames, 2, 3)")
        # The G1 object rotation is reflected into UE as M R M^T. Therefore
        # object-local contact vectors must also use p_ue = M p_solver (and
        # likewise for normals) so R_ue p_ue = M R p_solver.
        points_ue = (
            _g1_mujoco_zup_positions_to_ue(contact_points) * 100.0
            if contact_points.shape == (expected, 2, 3) else None
        )
        normals_ue = (
            _g1_mujoco_zup_positions_to_ue(contact_normals)
            if contact_normals.shape == (expected, 2, 3) else None
        )
        if normals_ue is not None:
            normals_ue /= np.maximum(
                np.linalg.norm(normals_ue, axis=-1, keepdims=True), 1e-8,
            )
        left_track = tuple(
            tuple(float(v) for v in row) for row in left_palm_cm
        )
        right_track = tuple(
            tuple(float(v) for v in row) for row in right_palm_cm
        )
        return replace(
            plan,
            pelvis_locations_cm=tuple(
                tuple(float(v) for v in row) for row in pelvis_cm
            ),
            left_hand_locations_cm=left_track,
            right_hand_locations_cm=right_track,
            object_locations_cm=tuple(
                tuple(float(v) for v in row) for row in object_cm
            ),
            object_rotations_degrees=tuple(
                _wxyz_g1_to_ue_rotator(value) for value in object_rot_wxyz
            ),
            left_contact_locations_cm=left_track,
            right_contact_locations_cm=right_track,
            body_frame_origin_locations_cm=tuple(
                tuple(float(v) for v in row) for row in body_origin_cm
            ),
            left_contact_points_local_cm=(
                tuple(tuple(float(v) for v in row) for row in points_ue[:, 0])
                if points_ue is not None else ()
            ),
            right_contact_points_local_cm=(
                tuple(tuple(float(v) for v in row) for row in points_ue[:, 1])
                if points_ue is not None else ()
            ),
            left_contact_normals_local=(
                tuple(tuple(float(v) for v in row) for row in normals_ue[:, 0])
                if normals_ue is not None else ()
            ),
            right_contact_normals_local=(
                tuple(tuple(float(v) for v in row) for row in normals_ue[:, 1])
                if normals_ue is not None else ()
            ),
            offline_contact_solved=True,
        )

    with np.load(path, allow_pickle=True) as values:
        required = {
            "object_pos", "optimized_pelvis_world", "optimized_palms_world",
            "contact_points_object", "contact_normals_object",
        }
        missing = sorted(required.difference(values.files))
        if missing:
            raise ValueError(
                "hoi_nav offline contact motion is missing evaluated tracks: "
                + ", ".join(missing)
            )
        object_world = np.asarray(values["object_pos"], dtype=np.float64)
        pelvis_world = np.asarray(
            values["optimized_pelvis_world"], dtype=np.float64
        )
        palms_world = np.asarray(
            values["optimized_palms_world"], dtype=np.float64
        )
        contact_points_object = np.asarray(
            values["contact_points_object"], dtype=np.float64,
        )
        contact_normals_object = np.asarray(
            values["contact_normals_object"], dtype=np.float64,
        )
        contact_target_source = str(np.asarray(values.get(
            "contact_target_source", "embedded_measured_surface",
        )).reshape(-1)[0])
        object_rot_wxyz = (
            np.asarray(values["object_rot_wxyz"], dtype=np.float64)
            if "object_rot_wxyz" in values.files else None
        )
        fps = float(np.asarray(values.get("mocap_frame_rate", plan.fps)).reshape(-1)[0])
    expected = plan.frame_count
    if (object_world.shape != (expected, 3)
            or pelvis_world.shape != (expected, 3)
            or palms_world.shape != (expected, 2, 3)
            or contact_points_object.shape != (expected, 2, 3)
            or contact_normals_object.shape != (expected, 2, 3)):
        raise ValueError(
            "hoi_nav offline contact tracks must match the selected source range: "
            f"expected {(expected, 3)}, got object={object_world.shape}, "
            f"pelvis={pelvis_world.shape}, palms={palms_world.shape}, "
            f"contact_points={contact_points_object.shape}, "
            f"contact_normals={contact_normals_object.shape}"
        )
    if (not np.isfinite(object_world).all()
            or not np.isfinite(pelvis_world).all()
            or not np.isfinite(palms_world).all()
            or not np.isfinite(contact_points_object).all()
            or not np.isfinite(contact_normals_object).all()
            or (object_rot_wxyz is not None
                and not np.isfinite(object_rot_wxyz).all())):
        raise ValueError("hoi_nav offline contact tracks contain non-finite values")
    if object_rot_wxyz is not None and object_rot_wxyz.shape != (expected, 4):
        raise ValueError(
            "hoi_nav offline object rotations must match the selected source "
            f"range: expected {(expected, 4)}, got {object_rot_wxyz.shape}"
        )
    if abs(fps - plan.fps) > 1e-4:
        raise ValueError(
            f"hoi_nav offline contact fps {fps} does not match source fps {plan.fps}"
        )
    origin = pelvis_world[0]
    pelvis_cm = _smplx_zup_positions_to_ue(pelvis_world - origin) * 100.0
    object_cm = _smplx_zup_positions_to_ue(object_world - origin) * 100.0
    palms_cm = _smplx_zup_positions_to_ue(
        palms_world - origin[None, None, :]
    ) * 100.0
    # The optimizer carries these embedded anchors through unchanged in the
    # HiPHI mesh's already converted object-local frame. Applying the SMPL-X
    # world-to-UE map here would rotate a valid top/front grasp onto a side.
    contact_points_cm = contact_points_object * 100.0
    contact_normals_ue = contact_normals_object.copy()
    contact_normals_ue /= np.maximum(
        np.linalg.norm(contact_normals_ue, axis=-1, keepdims=True), 1e-8,
    )
    rotations = plan.object_rotations_degrees
    if object_rot_wxyz is not None:
        rotations = tuple(
            _wxyz_smplx_to_ue_rotator(value) for value in object_rot_wxyz
        )
    return replace(
        plan,
        pelvis_locations_cm=tuple(tuple(float(v) for v in row) for row in pelvis_cm),
        object_locations_cm=tuple(tuple(float(v) for v in row) for row in object_cm),
        left_contact_locations_cm=tuple(
            tuple(float(v) for v in row) for row in palms_cm[:, 0]
        ),
        right_contact_locations_cm=tuple(
            tuple(float(v) for v in row) for row in palms_cm[:, 1]
        ),
        left_contact_points_local_cm=tuple(
            tuple(float(v) for v in row) for row in contact_points_cm[:, 0]
        ),
        right_contact_points_local_cm=tuple(
            tuple(float(v) for v in row) for row in contact_points_cm[:, 1]
        ),
        left_contact_normals_local=tuple(
            tuple(float(v) for v in row) for row in contact_normals_ue[:, 0]
        ),
        right_contact_normals_local=tuple(
            tuple(float(v) for v in row) for row in contact_normals_ue[:, 1]
        ),
        object_rotations_degrees=rotations,
        offline_contact_solved=True,
        contact_target_source=contact_target_source,
    )

def _quat_to_ue_rotator(q: np.ndarray) -> tuple[float, float, float]:
    """Return Unreal Roll/Pitch/Yaw in the imported SMPL-X motion basis."""
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    x, y, z, w = q
    source_rotation = np.asarray((
        (1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)),
        (2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)),
        (2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)),
    ))
    rotation = _HIPHI_YUP_TO_UE @ source_rotation @ _HIPHI_YUP_TO_UE.T
    # Unreal's FRotator matrix maps the local X axis to a vector whose world-Z
    # component is +sin(pitch), and maps local Y to world Z as
    # -sin(roll)*cos(pitch).  The former signs were the inverse convention:
    # yaw-only clips happened to pass, while tilted tracked objects acquired a
    # wrong centre offset and contact-plane orientation.
    return _rotation_matrix_to_ue_rotator(rotation)


def _read_original_motion(path: str, fps: float, start: int, end: int,
                     requested_object_id: str) -> HoiNavOriginalPlan:
    directory = _motion_directory(path)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    objects = metadata.get("objects") or []
    if requested_object_id:
        matches = [item for item in objects if item.get("object_id") == requested_object_id]
    else:
        matches = objects
    if len(matches) != 1:
        names = [str(item.get("object_id", "")) for item in objects]
        raise ValueError(
            "hoi_nav original mode requires exactly one selected object; "
            f"available objects: {names}"
        )
    object_spec = matches[0]
    track_file = directory / object_spec["trajectory_path"]
    if not track_file.is_file():
        raise ValueError(f"hoi_nav object trajectory does not exist: {track_file}")

    motion = load_bvh(directory / "motion_actor.bvh", target_fps=fps)
    if not 0 <= start < end <= len(motion.frame_indices):
        raise ValueError(
            f"hoi_nav original range [{start}, {end}) is outside 0..{len(motion.frame_indices)}"
        )
    names = (
        "Hips", "LeftHand", "RightHand", "LeftUpLeg", "RightUpLeg",
        "LeftLeg", "RightLeg", "LeftFoot", "RightFoot",
        "LeftHandIndex1", "LeftHandMiddle1", "LeftHandPinky1",
        "RightHandIndex1", "RightHandMiddle1", "RightHandPinky1",
    )
    toes = tuple(name for name in ("LeftToeBase", "RightToeBase")
                 if any(joint.name == name for joint in motion.joints))
    names += toes
    tracks = world_positions(motion, names, position_channels_replace_offset=True)
    source_leg_length_m = float(np.median(np.stack([
        (np.linalg.norm(tracks[hip] - tracks[knee], axis=1)
         + np.linalg.norm(tracks[knee] - tracks[ankle], axis=1)) / 100.0
        for hip, knee, ankle in (("LeftUpLeg", "LeftLeg", "LeftFoot"),
                                 ("RightUpLeg", "RightLeg", "RightFoot"))
    ], axis=1)))
    scale = 0.7832055 / source_leg_length_m
    source_indices = tuple(int(value) for value in motion.frame_indices[start:end])
    with track_file.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if source_indices[-1] >= len(rows):
        raise ValueError("hoi_nav object trajectory is shorter than the selected BVH range")
    selected = [rows[index] for index in source_indices]
    object_positions = np.asarray([
        (float(row["px"]), float(row["py"]), float(row["pz"])) for row in selected
    ]) * scale
    pelvis = tracks["Hips"][start:end].astype(np.float64) / 100.0 * scale
    pelvis0 = pelvis[0]
    relative = object_positions - pelvis0
    # Use the same +90 degree X basis change as hiphi_amass_yup_to_zup.py.
    # The previous (z, -x, y) permutation did not match the imported SMPL-X
    # motion: across the 12-action suite it rotated/mirrored wrist relations by
    # 60--93 degrees and displaced the object by roughly 35--57 cm.
    relative_ue = _hiphi_yup_positions_to_ue(relative)
    pelvis_relative = pelvis - pelvis0
    pelvis_ue = _hiphi_yup_positions_to_ue(pelvis_relative)
    # Forward follows the labelled hips in the same coordinate frame as the
    # tracked prop. The signed direction is independent of the travel vector.
    across = _hiphi_yup_positions_to_ue(
        tracks["RightUpLeg"][start:end] - tracks["LeftUpLeg"][start:end])
    source_facing = np.rad2deg(np.arctan2(-across[:, 0], across[:, 1]))
    foot_locations = tuple(
        tuple(tuple(float(v) for v in point) for point in _hiphi_yup_positions_to_ue(
            tracks[name][start:end].astype(np.float64) * scale - pelvis0 * 100.0))
        for name in ("LeftFoot", "RightFoot")
    )
    hand_locations = {}
    for side in ("Left", "Right"):
        hand = tracks[f"{side}Hand"][start:end].astype(np.float64) / 100.0 * scale
        hand_relative = hand - pelvis0
        hand_ue = _hiphi_yup_positions_to_ue(hand_relative)
        hand_locations[side] = tuple(
            tuple(float(v) for v in row * 100.0) for row in hand_ue
        )
    pelvis_locations = tuple(
        tuple(float(v) for v in row * 100.0) for row in pelvis_ue
    )
    locations = tuple(tuple(float(v) for v in row * 100.0) for row in relative_ue)
    quaternions = [np.asarray((
        float(row["qx"]), float(row["qy"]), float(row["qz"]), float(row["qw"])
    )) for row in selected]
    rotations = tuple(_quat_to_ue_rotator(value) for value in quaternions)

    def object_rotation_matrix(q: np.ndarray) -> np.ndarray:
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        x, y, z, w = q
        source = np.asarray((
            (1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)),
            (2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)),
            (2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)),
        ))
        return _HIPHI_YUP_TO_UE @ source @ _HIPHI_YUP_TO_UE.T

    object_matrices = tuple(object_rotation_matrix(value) for value in quaternions)

    object_world = _hiphi_yup_positions_to_ue(object_positions) * 100.0
    source_palm_points = []
    for side in ("Left", "Right"):
        knuckles = np.mean([
            tracks[f"{side}Hand{finger}1"][start:end]
            for finger in ("Index", "Middle", "Pinky")
        ], axis=0)
        world_palm = _hiphi_yup_positions_to_ue(knuckles.astype(np.float64) * scale)
        source_palm_points.append(tuple(
            tuple(float(value) for value in matrix.T @ (palm - center))
            for matrix, palm, center in zip(object_matrices, world_palm, object_world)
        ))

    def palm_surface_normals(side: str) -> tuple[tuple[float, float, float], ...]:
        wrist = _hiphi_yup_positions_to_ue(
            tracks[f"{side}Hand"][start:end].astype(np.float64)
        )
        index = _hiphi_yup_positions_to_ue(
            tracks[f"{side}HandIndex1"][start:end].astype(np.float64)
        )
        middle = _hiphi_yup_positions_to_ue(
            tracks[f"{side}HandMiddle1"][start:end].astype(np.float64)
        )
        pinky = _hiphi_yup_positions_to_ue(
            tracks[f"{side}HandPinky1"][start:end].astype(np.float64)
        )
        values = []
        for frame in range(end - start):
            across = index[frame] - pinky[frame]
            fingers = middle[frame] - wrist[frame]
            palm = np.cross(across, fingers)
            length = float(np.linalg.norm(palm))
            if length <= 1e-8:
                # Degenerate capture frames are rare.  Preserve a deterministic
                # side-facing fallback rather than emitting NaNs into the IK.
                palm = np.asarray((0.0, -1.0 if side == "Left" else 1.0, 0.0))
            else:
                palm /= length
            object_world_cm = relative_ue[frame] * 100.0
            wrist_world_cm = _hiphi_yup_positions_to_ue(
                tracks[f"{side}Hand"][start + frame].astype(np.float64)
                / 100.0 * scale - pelvis0
            ) * 100.0
            # Choose the palm-plane sign that points into the captured object;
            # its opposite is the object's outward contact normal.
            if float(np.dot(palm, object_world_cm - wrist_world_cm)) < 0.0:
                palm *= -1.0
            local = object_matrices[frame].T @ (-palm)
            local /= max(float(np.linalg.norm(local)), 1e-12)
            values.append(tuple(float(component) for component in local))
        return tuple(values)

    left_palm_normals = palm_surface_normals("Left")
    right_palm_normals = palm_surface_normals("Right")
    source_floor = (float(np.percentile(np.min([tracks[name][start:end, 1] for name in toes], axis=0), 5))
                    * scale - pelvis0[1] * 100.0) if len(toes) == 2 else None
    return HoiNavOriginalPlan(
        motion_path=str(directory), object_id=str(object_spec["object_id"]),
        start=start, end=end, fps=fps, source_frame_indices=source_indices,
        pelvis_locations_cm=pelvis_locations,
        left_hand_locations_cm=hand_locations["Left"],
        right_hand_locations_cm=hand_locations["Right"],
        object_locations_cm=locations,
        object_rotations_degrees=rotations,
        scale_to_smplx=float(scale),
        source_facing_yaws_degrees=tuple(float(value) for value in source_facing),
        left_palm_surface_normals_local=left_palm_normals,
        right_palm_surface_normals_local=right_palm_normals,
        source_palm_points_local_cm=tuple(source_palm_points),
        source_floor_z_cm=source_floor,
        source_leg_length_cm=source_leg_length_m * scale * 100.0,
        source_foot_locations_cm=foot_locations,
    )


@dataclass(frozen=True)
class HoiNavMotionPlan:
    """One contiguous authored start/loop/end cycle from a source HOI motion."""

    motion_path: str
    cycle: int
    start: PhaseClip
    loop: PhaseClip
    end: PhaseClip
    reference_speed_cm_per_second: float
    reference_distance_cm: float | None = None

    @property
    def travel_direction(self) -> str:
        """Anatomical travel direction measured from the authored carry loop."""
        lateral = self.loop.signed_lateral_speed_cm_s
        if self.loop.mirrored:
            lateral = -lateral
        forward = self.loop.signed_forward_speed_cm_s
        if abs(lateral) > max(abs(forward), 1.0):
            return "right" if lateral > 0.0 else "left"
        return "backward" if forward < -1.0 else "forward"

    @property
    def move_backward(self) -> bool:
        """Whether route translation must occur behind the authored facing."""
        return self.travel_direction == "backward"

    @property
    def path_facing_offset_degrees(self) -> float:
        """Actor-facing offset from each current NavMesh path tangent."""
        return {"forward": 0.0, "backward": 180.0, "left": 90.0, "right": -90.0}[
            self.travel_direction
        ]


def _motion_directory(path: str | Path) -> Path:
    source = Path(path).expanduser().resolve()
    if source.is_file():
        if source.name.lower() != "motion_actor.bvh":
            raise ValueError(
                "hoi_nav motion_path file must be motion_actor.bvh inside a HiPHI motion directory"
            )
        source = source.parent
    if not source.is_dir():
        raise ValueError(f"hoi_nav motion_path does not exist: {source}")
    for required in ("motion_actor.bvh", "metadata.json"):
        if not (source / required).is_file():
            raise ValueError(f"hoi_nav motion directory is missing {required}: {source}")
    return source


def _split_source_motion(path: str, fps: float, requested_cycle: int | None) -> HoiNavMotionPlan:
    directory = _motion_directory(path)
    sequence = load_interaction_sequence(directory, fps=fps)
    from moveanyx.motion_search.ground_move import GROUND_MOVE_LABELS, segment_ground_move
    frame_label = sequence.metadata.get("frame_lu")
    if frame_label in GROUND_MOVE_LABELS.values():
        cycles = segment_ground_move(sequence, fps=fps)
        matches = [item for item in cycles if requested_cycle is None
                   or item.move.cycle == requested_cycle]
        if not matches:
            raise ValueError(f"no grounded engage/move/settle cycle {requested_cycle} in {directory.name}")
        selected = max(matches, key=lambda item: item.move.duration_seconds)
        loop = selected.move
        return HoiNavMotionPlan(str(directory), loop.cycle, selected.engage, loop,
            selected.settle, loop.root_net_speed_cm_s, loop.root_displacement_cm)
    if sequence.metadata.get('frame_lu')=='Bringing-take':
        from moveanyx.motion_search.take_source_cycles import segment_take
        clips=segment_take(sequence,fps=fps)
    else:
        clips = segment_three_phases(sequence, fps=fps)
    by_cycle: dict[int, dict[str, PhaseClip]] = {}
    for clip in clips:
        by_cycle.setdefault(clip.cycle, {})[clip.phase] = clip
    contiguous = {
        cycle: phases for cycle, phases in by_cycle.items()
        if {"lift", "carry", "place"}.issubset(phases)
        and phases["lift"].end == phases["carry"].start
        and phases["carry"].end == phases["place"].start
    }

    def quality_errors(phases: dict[str, PhaseClip]) -> list[str]:
        """Reject only phases that cannot provide a locomotion interval.

        Pickup root/object drift is the actor bringing an object toward the
        torso, and authored heading changes are handled by task-space stance
        placement.  Neither is a reason to discard the correct vertical
        pickup/place semantics.
        """
        loop = phases["carry"]
        errors: list[str] = []
        if loop.duration_seconds < 0.3:
            errors.append("carry duration is shorter than 0.3 seconds")
        if max(abs(float(loop.signed_forward_speed_cm_s)),
               float(loop.horizontal_speed_cm_s)) < 1.0:
            errors.append("carry phase contains no usable locomotion")
        return errors

    rejected = {cycle: quality_errors(phases) for cycle, phases in contiguous.items()}
    complete = {cycle: phases for cycle, phases in contiguous.items() if not rejected[cycle]}
    if requested_cycle is not None:
        if requested_cycle not in complete:
            if requested_cycle in contiguous:
                details = "; ".join(rejected[requested_cycle])
                raise ValueError(
                    f"hoi_nav cycle {requested_cycle} has contiguous lift/carry/place phases "
                    f"but is not reusable for staged navigation: {details}"
                )
            raise ValueError(
                f"hoi_nav source cannot be split into a contiguous lift/carry/place "
                f"cycle {requested_cycle}; complete cycles: {sorted(complete)}"
            )
        cycle = requested_cycle
    elif complete:
        # Prefer the longest usable authored locomotion interval.
        cycle = max(complete, key=lambda item: complete[item]["carry"].duration_seconds)
    else:
        raise ValueError(
            "hoi_nav source cannot be split into contiguous lift/carry/place phases"
        )
    phases = complete[cycle]
    loop = phases["carry"]
    hips = sequence.positions_cm[:, sequence.joint_names.index("Hips")]
    reference_distance = float(np.linalg.norm(
        hips[loop.end, [0, 2]] - hips[loop.start, [0, 2]]
    ))
    if loop.duration_seconds < 0.3:
        raise ValueError("hoi_nav carry phase is too short to form a stable loop")
    if not isfinite(reference_distance) or reference_distance < 1.0:
        raise ValueError("hoi_nav carry phase has no usable authored travel distance")
    # Native pace is path displacement divided by authored time.  The signed
    # anatomical projection is only a facing/direction signal; side-stepping
    # carry clips can move quickly while that projection is near zero.
    reference_speed = reference_distance / loop.duration_seconds
    if not isfinite(reference_speed) or reference_speed < 1.0:
        raise ValueError("hoi_nav carry phase has no usable authored travel speed")
    return HoiNavMotionPlan(
        motion_path=str(directory), cycle=cycle,
        start=phases["lift"], loop=loop, end=phases["place"],
        reference_speed_cm_per_second=reference_speed,
        reference_distance_cm=reference_distance,
    )


def split_hoi_nav_motion(
    motion_path: str | Path, *, fps: float = 15.0, cycle: int | None = None,
) -> HoiNavMotionPlan:
    """Validate and split one source HOI motion or reject it before navigation."""
    if not isfinite(fps) or fps <= 0.0:
        raise ValueError("hoi_nav source_fps must be finite and positive")
    if cycle is not None and cycle < 0:
        raise ValueError("hoi_nav motion_cycle must be non-negative")
    return _split_source_motion(str(Path(motion_path).expanduser().resolve()), float(fps), cycle)


@dataclass(frozen=True)
class HoiNavInteraction(CarryInteraction):
    """Run an authored HOI start, speed-matched loop, and end along a route.

    ``motion_path`` is the original HiPHI-style motion directory (or its
    ``motion_actor.bvh``).  The three UE assets must be conversions of the
    validated source phases.  SPEAR rejects the request before navigation if
    the source does not contain one contiguous lift/carry/place cycle.
    """

    motion_path: str = ""
    playback_mode: HoiNavPlaybackMode | str = HoiNavPlaybackMode.STAGED
    motion_cycle: int | None = None
    source_fps: float = 15.0
    original_start_frame: int | None = None
    original_end_frame: int | None = None
    original_object_id: str = ""
    # Geometry-center offset from the tracked HiPHI object origin, expressed in
    # UE local axes and already scaled with the converted humanoid.  HiPHI OBJ
    # pivots are not generally at their bounds centre; a centred UE proxy must
    # follow this point rather than the raw trajectory origin.
    original_object_local_center_cm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    original_animation_asset: str = ""
    original_action_name: str = "hoi_nav_original"
    # Runtime bone names belong to the retargeted target skeleton.  Keeping
    # them on the request lets the same HoiNav orchestration consume SMPL-X,
    # G1, or another offline-retargeted humanoid without guessing aliases.
    pelvis_bone: str = "pelvis"
    # Bones averaged into the body-frame origin used only for solved prop
    # replay.  Empty preserves the historical pelvis-based SMPL-X behavior.
    body_frame_origin_bones: tuple[str, ...] = ()
    left_wrist_bone: str = "left_wrist"
    right_wrist_bone: str = "right_wrist"
    # Support joints used to preserve the already-grounded scene height when
    # the runtime switches from its idle/default pose to authored frame zero.
    # They are target-skeleton names for the same reason as the wrist fields.
    left_ankle_bone: str = "left_ankle"
    right_ankle_bone: str = "right_ankle"
    left_palm_bones: tuple[str, ...] = (
        "left_index1", "left_middle1", "left_pinky1", "left_ring1",
    )
    right_palm_bones: tuple[str, ...] = (
        "right_index1", "right_middle1", "right_pinky1", "right_ring1",
    )
    navigation_upper_body_root: str = "spine1"
    # Runtime surface IK reanchors wrists and fingers to the live prop. It is
    # complementary to offline retargeting: the source pose still supplies the
    # motion, while this constraint removes small target-skeleton/contact
    # residuals during navigation.
    navigation_hand_contact_ik: bool = True
    # Optional UE-only digit solve. Disable this to preserve every finger
    # rotation authored in the imported AnimSequence while still allowing the
    # wrists to drive the prop through the accepted offline contact anchors.
    runtime_finger_grip: bool = True
    # Production HoiNav policy for contact-optimized motion. At the stable
    # lift/carry boundary, capture one rigid object transform in the frame made
    # by the evaluated body origin and both palms. During the path slice, the
    # live body/palms carry that transform; fixed object-local contacts keep the
    # prop attached without re-solving the optimized arms or fingers. Set this
    # false only to reproduce the legacy runtime hand-IK path.
    use_rigid_body_grip_solver: bool = True
    # Keep the calibrated object frame fixed during hand-driven carry. Disable
    # to reproduce the legacy live-wrist three-axis orientation reconstruction.
    lock_navigation_object_rotation: bool = True
    # Contact-solved SMPL-X NPZ containing object_pos and the evaluated target
    # pelvis. When supplied, these synchronized tracks are the authoritative
    # object placement source during lift, navigation, and place.
    offline_contact_motion_path: str = ""
    # The SMPL-X contact solver exports object-local anchors in its right-handed
    # Z-up basis.  UE's imported SMPL-X world uses the handedness-changing map
    # (x, y, z) -> (-y, -x, z).  Keep this correction opt-in so legacy/G1
    # manifests can disable it and retain their native object-local contract.
    transform_offline_contact_local_basis: bool = False
    # Diagnostic replay controls.  Defaults preserve the production runtime:
    # the navigation path may remap the solved prop through the evaluated body
    # grip, and AnimAction may skip an imported bind-pose key at time zero.
    # Strict replay instead starts the AnimSequence at t=0 and can use the
    # synchronized optimized pelvis/object tracks without live grip remapping.
    strict_animsequence_replay: bool = False
    # ``fragmented`` keeps the pre-grasp lift on the authoritative optimized
    # pelvis/object track. Once contact has been acquired, carry and place map
    # the solved prop through the evaluated palm/pelvis frame so navigation
    # hand-off differences cannot make the prop visibly detach from the hands.
    offline_contact_object_replay: str = "body_grip"
    # Some measured clips stop labeling hand contact before a floor placement
    # has actually reached support.  When enabled by action metadata, retain the
    # calibrated carry contacts until the prop reaches its terminal height and
    # release it there.  Keep this opt-in because elevated placements can use an
    # authored sliding/regrasp motion that must remain untouched.
    extend_place_contact_until_support: bool = False
    navigation_min_upper_body_play_rate: float = 0.25
    navigation_max_upper_body_play_rate: float = 3.0
    # Signed palm-pad clearance at the measured object surface. Runtime IK
    # derives the corresponding wrist target from the live palm-to-wrist
    # offset, so this describes visible hand contact rather than the wrist-bone
    # centre. 1.5 cm matches the fitted SMPL-X palm clearance.
    contact_surface_clearance_cm: float = 1.5
    transition_seconds: float | None = None
    max_initial_grounding_correction_cm: float = 30.0
    strict_asset_phase_match: bool = True
    pickup_animation_asset: str = ""
    # In navigation mode, an optional target-rig gait for the travel phase.
    walk_animation_asset: str = ""
    place_animation_asset: str = ""
    pickup_animation_contains_lift: bool = True
    loop_walk_animation: bool = True

    @property
    def kind(self) -> str:
        return "hoi_nav"

    @property
    def normalized_playback_mode(self) -> HoiNavPlaybackMode:
        try:
            return HoiNavPlaybackMode(self.playback_mode)
        except ValueError as error:
            choices = ", ".join(mode.value for mode in HoiNavPlaybackMode)
            raise ValueError(
                f"hoi_nav playback_mode must be one of: {choices}"
            ) from error

    def resolved_runtime_contact_policy(
        self, plan: HoiNavOriginalPlan,
    ) -> tuple[bool, bool, bool]:
        """Return rigid-prop, runtime-arm-IK, and runtime-finger-IK flags.

        An offline contact solve is already the authoritative target-skeleton
        pose. The production path therefore slices that clip for navigation,
        keeps its upper body and fingers untouched, and carries the prop by one
        rigid body/palm calibration. Raw clips retain the caller's legacy IK
        settings.
        """
        rigid_prop = bool(
            self.use_rigid_body_grip_solver and plan.offline_contact_solved
        )
        return (
            rigid_prop,
            bool(self.navigation_hand_contact_ik and not rigid_prop),
            bool(self.runtime_finger_grip and not rigid_prop),
        )

    def validate(self) -> None:
        if not self.motion_path:
            raise ValueError("hoi_nav motion_path is required")
        if not isfinite(self.source_fps) or self.source_fps <= 0.0:
            raise ValueError("hoi_nav source_fps must be finite and positive")
        if (len(self.original_object_local_center_cm) != 3
                or not all(isfinite(float(value))
                           for value in self.original_object_local_center_cm)):
            raise ValueError(
                "hoi_nav original_object_local_center_cm must contain three "
                "finite components"
            )
        if self.normalized_playback_mode in {
            HoiNavPlaybackMode.ORIGINAL, HoiNavPlaybackMode.NAVIGATION,
        }:
            if self.normalized_mode.value != "animation":
                raise ValueError("hoi_nav original/navigation modes require animation mode")
            if self.original_start_frame is None or self.original_end_frame is None:
                raise ValueError(
                    "hoi_nav original/navigation modes require original_start_frame "
                    "and original_end_frame"
                )
            if not 0 <= self.original_start_frame < self.original_end_frame:
                raise ValueError("hoi_nav original frame range must satisfy 0 <= start < end")
            if not self.original_animation_asset or not self.original_action_name:
                raise ValueError(
                    "hoi_nav original/navigation modes require original_animation_asset "
                    "and original_action_name"
                )
            if (not isfinite(self.max_initial_grounding_correction_cm)
                    or self.max_initial_grounding_correction_cm <= 0.0):
                raise ValueError(
                    "hoi_nav max_initial_grounding_correction_cm must be "
                    "finite and positive"
                )
            if (self.transition_seconds is not None
                    and (not isfinite(self.transition_seconds)
                         or self.transition_seconds < 0.0)):
                raise ValueError(
                    "hoi_nav transition_seconds must be finite and non-negative"
                )
            if (self.offline_contact_motion_path
                    and not Path(self.offline_contact_motion_path).expanduser().is_file()):
                raise ValueError(
                    "hoi_nav offline_contact_motion_path does not exist: "
                    f"{self.offline_contact_motion_path}"
                )
            if self.offline_contact_object_replay not in {
                    "body_grip", "pelvis_track", "fragmented"}:
                raise ValueError(
                    "hoi_nav offline_contact_object_replay must be "
                    "'body_grip', 'pelvis_track', or 'fragmented'"
                )
            if self.normalized_playback_mode is HoiNavPlaybackMode.ORIGINAL:
                return
            if self.destination is None or len(self.destination) != 3:
                raise ValueError(
                    "hoi_nav navigation mode requires a three-component destination"
                )
            if not all(isfinite(float(value)) for value in self.destination):
                raise ValueError("hoi_nav destination components must be finite")
            if not self.navigation_upper_body_root:
                raise ValueError("hoi_nav navigation_upper_body_root cannot be empty")
            for name, value in (
                ("pelvis_bone", self.pelvis_bone),
                ("left_wrist_bone", self.left_wrist_bone),
                ("right_wrist_bone", self.right_wrist_bone),
                ("left_ankle_bone", self.left_ankle_bone),
                ("right_ankle_bone", self.right_ankle_bone),
            ):
                if not value:
                    raise ValueError(f"hoi_nav {name} cannot be empty")
            if not self.left_palm_bones or not all(self.left_palm_bones):
                raise ValueError("hoi_nav left_palm_bones cannot be empty")
            if not self.right_palm_bones or not all(self.right_palm_bones):
                raise ValueError("hoi_nav right_palm_bones cannot be empty")
            if not all(self.body_frame_origin_bones):
                raise ValueError(
                    "hoi_nav body_frame_origin_bones cannot contain empty names"
                )
            if self.navigation_min_upper_body_play_rate <= 0.0:
                raise ValueError(
                    "hoi_nav navigation_min_upper_body_play_rate must be positive"
                )
            if (self.navigation_max_upper_body_play_rate
                    < self.navigation_min_upper_body_play_rate):
                raise ValueError(
                    "hoi_nav navigation_max_upper_body_play_rate cannot be below the minimum"
                )
            if (not isfinite(self.contact_surface_clearance_cm)
                    or self.contact_surface_clearance_cm < -5.0):
                raise ValueError(
                    "hoi_nav contact_surface_clearance_cm must be finite and at least -5 cm"
                )
            for name, value in (
                ("navigation_speed", self.navigation_speed),
                ("navigation_acceptance_radius", self.navigation_acceptance_radius),
            ):
                if not isfinite(value) or value < 0.0:
                    raise ValueError(f"hoi_nav {name} must be finite and non-negative")
            return
        super().validate()
        if self.destination is None:
            raise ValueError("hoi_nav staged mode requires destination")
        if not self.place_animation_asset:
            raise ValueError("hoi_nav staged mode requires place_animation_asset")
        if not self.loop_walk_animation:
            raise ValueError("hoi_nav staged middle animation must be looped")
        if self.motion_cycle is not None and self.motion_cycle < 0:
            raise ValueError("hoi_nav motion_cycle must be non-negative")
        if (self.transition_seconds is not None
                and (not isfinite(self.transition_seconds)
                     or self.transition_seconds < 0.0)):
            raise ValueError("hoi_nav transition_seconds must be finite and non-negative")

    def split_motion(self) -> HoiNavMotionPlan:
        self.validate()
        if self.normalized_playback_mode is HoiNavPlaybackMode.ORIGINAL:
            raise ValueError("hoi_nav original mode has one continuous clip and cannot be split")
        if (self.normalized_playback_mode is HoiNavPlaybackMode.NAVIGATION
                and self.motion_cycle is None):
            assert self.original_start_frame is not None
            assert self.original_end_frame is not None
            directory = _motion_directory(self.motion_path)
            sequence = load_interaction_sequence(directory, fps=self.source_fps)
            cycles = sorted({
                clip.cycle for clip in segment_three_phases(sequence, fps=self.source_fps)
            })
            contained: list[HoiNavMotionPlan] = []
            for cycle in cycles:
                try:
                    candidate = _split_source_motion(
                        str(directory), float(self.source_fps), cycle,
                    )
                except ValueError:
                    continue
                if (candidate.start.start >= self.original_start_frame
                        and candidate.end.end <= self.original_end_frame):
                    contained.append(candidate)
            if len(contained) != 1:
                spans = [
                    (item.cycle, item.start.start, item.end.end) for item in contained
                ]
                raise ValueError(
                    "hoi_nav navigation asset must contain exactly one reusable "
                    f"lift/carry/place cycle; contained cycles: {spans}"
                )
            return contained[0]
        return split_hoi_nav_motion(
            self.motion_path, fps=self.source_fps, cycle=self.motion_cycle,
        )

    def original_motion(self) -> HoiNavOriginalPlan:
        self.validate()
        if self.normalized_playback_mode not in {
            HoiNavPlaybackMode.ORIGINAL, HoiNavPlaybackMode.NAVIGATION,
        }:
            raise ValueError(
                "hoi_nav original_motion is available only in original/navigation modes"
            )
        assert self.original_start_frame is not None
        assert self.original_end_frame is not None
        plan = _read_original_motion(
            str(Path(self.motion_path).expanduser().resolve()),
            float(self.source_fps), self.original_start_frame,
            self.original_end_frame, self.original_object_id,
        )
        if self.offline_contact_motion_path:
            return _offline_contact_plan(
                plan,
                str(Path(self.offline_contact_motion_path).expanduser().resolve()),
                self.pelvis_bone,
                tuple(self.body_frame_origin_bones),
                tuple(self.left_palm_bones),
                tuple(self.right_palm_bones),
            )
        return plan

    def prepare_retarget_job(
        self, *, smplx_motion_path: str | Path, output_dir: str | Path,
        **options,
    ):
        """Prepare this HoiNav interaction for an offline retarget backend."""
        from moveanyx.retarget import prepare_hiphi_hoi_nav_job

        return prepare_hiphi_hoi_nav_job(
            self,
            smplx_motion_path=Path(smplx_motion_path),
            output_dir=Path(output_dir),
            **options,
        )

    def retarget(
        self, *, smplx_motion_path: str | Path, output_dir: str | Path,
        backend=None, **options,
    ):
        """Run this HoiNav interaction through an offline retarget backend."""
        from moveanyx.retarget import retarget_hiphi_hoi_nav

        return retarget_hiphi_hoi_nav(
            self,
            smplx_motion_path=Path(smplx_motion_path),
            output_dir=Path(output_dir),
            backend=backend,
            **options,
        )

    def validate_original_asset(self, plan: HoiNavOriginalPlan) -> None:
        if not self.strict_asset_phase_match:
            return
        motion_number = Path(plan.motion_path).name.rsplit("_", 1)[-1]
        expected = f"_{motion_number}_original_{plan.start}_{plan.end}".lower()
        if expected not in self.original_animation_asset.lower():
            raise ValueError(
                "hoi_nav original asset does not match the selected source span; "
                f"expected an asset name containing {expected!r}, "
                f"got {self.original_animation_asset!r}"
            )

    def navigation_phase_times(
        self, plan: HoiNavOriginalPlan, motion: HoiNavMotionPlan,
    ) -> tuple[float, float]:
        """Return carry-loop bounds inside the one continuous imported asset."""
        if self.normalized_playback_mode is not HoiNavPlaybackMode.NAVIGATION:
            raise ValueError("navigation_phase_times requires navigation playback mode")
        if motion.loop.start < plan.start or motion.loop.end > plan.end:
            raise ValueError(
                "hoi_nav carry interval is outside the imported original asset span: "
                f"carry=[{motion.loop.start}, {motion.loop.end}), "
                f"asset=[{plan.start}, {plan.end})"
            )
        return (
            (motion.loop.start - plan.start) / plan.fps,
            (motion.loop.end - plan.start) / plan.fps,
        )

    def validate_phase_assets(self, plan: HoiNavMotionPlan) -> None:
        """Ensure converted UE assets identify the validated source spans."""
        if not self.strict_asset_phase_match:
            return
        motion_number = plan.start.motion_id.rsplit("_", 1)[-1]
        checks = (
            ("start", self.pickup_animation_asset, plan.start, "lift"),
            ("loop", self.walk_animation_asset, plan.loop, "carry"),
            ("end", self.place_animation_asset, plan.end, "place"),
        )
        for label, asset, clip, phase in checks:
            expected = f"_{motion_number}_{phase}_{clip.start}_{clip.end}_".lower()
            if expected not in asset.lower():
                raise ValueError(
                    f"hoi_nav {label} asset does not match the validated source span; "
                    f"expected an asset name containing {expected!r}, got {asset!r}"
                )

    def resolved_transition_seconds(self, humanoid_default: float) -> float:
        return float(humanoid_default if self.transition_seconds is None
                     else self.transition_seconds)


__all__ = [
    "HoiNavInteraction", "HoiNavMotionPlan", "HoiNavOriginalPlan",
    "HoiNavPlaybackMode", "split_hoi_nav_motion",
]

