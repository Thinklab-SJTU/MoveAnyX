"""HoiNav-facing retargeting entry points.

HoiNav owns route and interaction planning.  The retarget backend owns the
offline conversion of the selected interaction clip to a target embodiment.
Keeping this boundary explicit prevents Unreal runtime code from depending on
the scientific solver environment.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .base import (
    ContactInterval,
    MotionSource,
    ObjectTrack,
    RetargetBackend,
    RetargetRequest,
    RetargetResult,
    RetargetStage,
    retarget_motion,
)
from .hoi_retarget import HoiRetargetBackend
from .source import convert_smplx_npz_to_hoi_source


@dataclass(frozen=True)
class HoiNavRetargetJob:
    """Offline retargeting inputs selected by a HoiNav interaction plan.

    ``prepared_motion_path`` is the canonical source staged by the dataset
    adapter. For HoiNav the preferred format is the native ``smplx-hoi-npz``;
    InterMimic ``.pt`` and CARI4D ``.pth`` remain available for their own data.
    The prepared file contains SMPL-X and the object trajectory. The raw
    trajectory is retained separately for provenance and cache invalidation.
    """

    prepared_motion_path: Path
    source_format: str
    object_name: str
    object_mesh_path: Path
    object_trajectory_path: Path
    output_dir: Path
    target: str = "unitree_g1"
    fps: float = 30.0
    stage: RetargetStage = RetargetStage.CONTACT
    contacts: Sequence[ContactInterval] = field(default_factory=tuple)
    object_scale: float | None = None
    source_metadata: Mapping[str, Any] = field(default_factory=dict)
    options: Mapping[str, Any] = field(default_factory=dict)
    cache: bool = True

    def to_request(self) -> RetargetRequest:
        return RetargetRequest(
            source=MotionSource(
                path=self.prepared_motion_path,
                format=self.source_format,
                fps=self.fps,
                metadata={"pipeline": "hoi-nav", **dict(self.source_metadata)},
            ),
            target=self.target,
            output_dir=self.output_dir,
            stage=self.stage,
            objects=(
                ObjectTrack(
                    name=self.object_name,
                    mesh_path=self.object_mesh_path,
                    trajectory_path=self.object_trajectory_path,
                    scale=self.object_scale,
                ),
            ),
            contacts=tuple(self.contacts),
            options=dict(self.options),
            cache=self.cache,
        )


def retarget_hoi_nav(
    job: HoiNavRetargetJob,
    *,
    backend: RetargetBackend | None = None,
) -> RetargetResult:
    """Retarget one HoiNav interaction through the selected offline backend."""

    selected = backend or HoiRetargetBackend()
    return retarget_motion(job.to_request(), backend=selected)


def prepare_and_retarget_hoi_nav(
    *,
    smplx_motion_path: Path,
    object_name: str,
    object_mesh_path: Path,
    object_trajectory_path: Path,
    object_pos,
    output_dir: Path,
    object_rot_wxyz=None,
    object_rotvec=None,
    contacts: Sequence[ContactInterval] = (),
    target: str = "unitree_g1",
    fps: float | None = None,
    gender: str | None = None,
    object_scale: float | None = None,
    stage: RetargetStage = RetargetStage.CONTACT,
    options: Mapping[str, Any] | None = None,
    cache: bool = True,
    backend: RetargetBackend | None = None,
) -> RetargetResult:
    """Prepare a native SMPL-X HOI source and retarget one HoiNav clip.

    ``object_pos`` and rotations must already be expressed in the same z-up,
    metre SMPL-X frame as ``smplx_motion_path``. Dataset-specific coordinate
    conversion stays in HoiNav's HiPHI reader, where it can be tested against
    the human and object tracks together.
    """

    prepared_path = output_dir.expanduser().resolve() / "walkanywhere_smplx_hoi_source.npz"
    convert_smplx_npz_to_hoi_source(
        smplx_motion_path,
        prepared_path,
        object_pos=object_pos,
        object_rot_wxyz=object_rot_wxyz,
        object_rotvec=object_rotvec,
        fps=fps,
        gender=gender,
    )
    if fps is None:
        with np.load(prepared_path) as prepared:
            resolved_fps = float(np.asarray(prepared["mocap_frame_rate"]).reshape(-1)[0])
    else:
        resolved_fps = float(fps)
    job = HoiNavRetargetJob(
        prepared_motion_path=prepared_path,
        source_format="smplx-hoi-npz",
        object_name=object_name,
        object_mesh_path=object_mesh_path,
        object_trajectory_path=object_trajectory_path,
        output_dir=output_dir,
        target=target,
        fps=resolved_fps,
        stage=stage,
        contacts=tuple(contacts),
        object_scale=object_scale,
        source_metadata={"smplx_motion_path": str(smplx_motion_path.expanduser().resolve())},
        options=dict(options or {}),
        cache=cache,
    )
    return retarget_hoi_nav(job, backend=backend)


def _rotation_matrix_xyzw(quaternion: Sequence[float]) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    x, y, z, w = q
    return np.asarray((
        (1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)),
        (2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)),
        (2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)),
    ))


def _matrix_to_quaternion_wxyz(matrix: np.ndarray) -> np.ndarray:
    """Numerically stable 3x3 rotation matrix to scalar-first quaternion."""

    m = np.asarray(matrix, dtype=np.float64)
    trace = float(np.trace(m))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        result = np.asarray((0.25*s, (m[2, 1]-m[1, 2])/s,
                             (m[0, 2]-m[2, 0])/s, (m[1, 0]-m[0, 1])/s))
    else:
        i = int(np.argmax(np.diag(m)))
        if i == 0:
            s = np.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 0.0)) * 2.0
            result = np.asarray(((m[2, 1]-m[1, 2])/s, 0.25*s,
                                 (m[0, 1]+m[1, 0])/s, (m[0, 2]+m[2, 0])/s))
        elif i == 1:
            s = np.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 0.0)) * 2.0
            result = np.asarray(((m[0, 2]-m[2, 0])/s, (m[0, 1]+m[1, 0])/s,
                                 0.25*s, (m[1, 2]+m[2, 1])/s))
        else:
            s = np.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 0.0)) * 2.0
            result = np.asarray(((m[1, 0]-m[0, 1])/s, (m[0, 2]+m[2, 0])/s,
                                 (m[1, 2]+m[2, 1])/s, 0.25*s))
    return result / max(float(np.linalg.norm(result)), 1e-12)


def _smooth_signal(values: np.ndarray, radius: int = 3) -> np.ndarray:
    if radius <= 0:
        return np.asarray(values).copy()
    kernel = np.ones(radius * 2 + 1, dtype=np.float64) / (radius * 2 + 1)
    padded = np.pad(np.asarray(values), (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _true_runs(mask: np.ndarray, minimum: int) -> list[tuple[int, int]]:
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [
        (int(start), int(end))
        for start, end in zip(starts, ends)
        if end - start >= minimum
    ]


def _two_hand_contact_window(
    plan,
    *,
    carry_start: int,
    carry_end: int,
) -> tuple[int, int]:
    """Infer the complete grasp run that contains HoiNav's carry phase.

    This mirrors the contact signal used by ``segment_three_phases``.  Using
    only the carry loop would disable contact constraints during the authored
    lift and placement even though both hands are already holding the object.
    """

    left = np.asarray(plan.left_hand_locations_cm, dtype=np.float64)
    right = np.asarray(plan.right_hand_locations_cm, dtype=np.float64)
    obj = np.asarray(plan.object_locations_cm, dtype=np.float64)
    if left.shape != obj.shape or right.shape != obj.shape or obj.ndim != 2 or obj.shape[1] != 3:
        raise ValueError("HoiNav hand/object tracks must all have shape (T, 3)")
    distance = _smooth_signal(
        np.maximum(
            np.linalg.norm(left - obj, axis=1),
            np.linalg.norm(right - obj, axis=1),
        ),
        radius=3,
    )
    threshold = min(float(np.percentile(distance, 5.0)) + 15.0, 55.0)
    runs = _true_runs(distance <= threshold, minimum=max(3, int(plan.fps)))
    enclosing = [
        run for run in runs if run[0] <= carry_start and run[1] >= carry_end
    ]
    if len(enclosing) != 1:
        raise ValueError(
            "could not infer exactly one two-hand contact run enclosing the "
            f"HoiNav carry interval [{carry_start}, {carry_end}); runs={runs}"
        )
    return enclosing[0]


def prepare_hiphi_hoi_nav_job(
    interaction,
    *,
    smplx_motion_path: Path,
    output_dir: Path,
    observed_path: Path | None = None,
    target: str = "unitree_g1",
    stage: RetargetStage = RetargetStage.CONTACT,
    object_scale: float | None = None,
    contact_anchor_mode: str = "locked",
    contact_anchor_calibration_frames: int = 5,
    options: Mapping[str, Any] | None = None,
    cache: bool = True,
) -> HoiNavRetargetJob:
    """Build a contact-aware retarget job from an existing HoiNav request.

    The SMPL-X file must be the Z-up conversion of the same HiPHI excerpt. Its
    sibling ``observed.npz`` supplies the exact 90 Hz source-frame indices used
    during fitting, preventing body/object resampling drift.
    """

    # Import lazily to keep the retarget package independent from HoiNav at
    # module import time and to guarantee one shared coordinate basis.
    from moveanyx.hoi.model import (
        _HIPHI_YUP_TO_SMPLX_ZUP,
        _HIPHI_YUP_TO_UE,
        HoiNavPlaybackMode,
    )

    if interaction.normalized_playback_mode is not HoiNavPlaybackMode.NAVIGATION:
        raise ValueError("HiPHI retarget job currently requires HoiNav navigation mode")
    if contact_anchor_mode not in {"locked", "framewise"}:
        raise ValueError("contact_anchor_mode must be 'locked' or 'framewise'")
    if contact_anchor_calibration_frames < 1:
        raise ValueError("contact_anchor_calibration_frames must be positive")
    plan = interaction.original_motion()
    phases = interaction.split_motion()
    interaction.validate_original_asset(plan)

    motion_dir = Path(plan.motion_path).expanduser().resolve()
    metadata = json.loads((motion_dir / "metadata.json").read_text(encoding="utf-8"))
    matches = [
        item for item in metadata.get("objects", ())
        if str(item.get("object_id", "")) == plan.object_id
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected one HiPHI object {plan.object_id!r}, found {len(matches)}"
        )
    object_spec = matches[0]
    trajectory_path = motion_dir / str(object_spec["trajectory_path"])
    mesh_path = motion_dir.parents[1] / str(object_spec["mesh_path"])
    for label, path in (
        ("SMPL-X motion", smplx_motion_path),
        ("HiPHI object trajectory", trajectory_path),
        ("HiPHI object mesh", mesh_path),
    ):
        if not path.expanduser().resolve().is_file():
            raise FileNotFoundError(f"{label} does not exist: {path}")

    observed = (
        observed_path.expanduser().resolve()
        if observed_path is not None
        else smplx_motion_path.expanduser().resolve().with_name("observed.npz")
    )
    if not observed.is_file():
        raise FileNotFoundError(
            f"HiPHI observed frame map does not exist: {observed}"
        )
    with np.load(observed, allow_pickle=True) as values:
        frame_indices = np.asarray(values["source_frame_indices"], dtype=np.int64)
        reference_pelvis_world = (
            np.asarray(values["mix_frames"], dtype=np.float32)[:, 0]
            @ _HIPHI_YUP_TO_SMPLX_ZUP.T
        )
    if frame_indices.ndim != 1 or not frame_indices.size:
        raise ValueError("HiPHI observed frame map must be a non-empty vector")
    if int(frame_indices.min()) < 0:
        raise ValueError("HiPHI observed frame map contains a negative frame")
    expected_indices = np.asarray(plan.source_frame_indices, dtype=np.int64)
    if not np.array_equal(frame_indices, expected_indices):
        raise ValueError(
            "SMPL-X observed frame map does not match HoiNav original plan; "
            "regenerate both from the same start/end/fps"
        )

    with trajectory_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) <= int(frame_indices.max()):
        raise ValueError("HiPHI object trajectory is shorter than the observed frame map")
    selected = [rows[int(index)] for index in frame_indices]
    selected_row_frames = np.asarray(
        [int(row["frame"]) for row in selected], dtype=np.int64
    )
    if not np.array_equal(selected_row_frames, frame_indices):
        raise ValueError("HiPHI object trajectory rows are not indexed by frame number")
    positions_yup = np.asarray([
        (float(row["px"]), float(row["py"]), float(row["pz"]))
        for row in selected
    ], dtype=np.float64) * plan.scale_to_smplx
    positions_zup = positions_yup @ _HIPHI_YUP_TO_SMPLX_ZUP.T
    rotations_wxyz = []
    rotations_zup = []
    for row in selected:
        source_rotation = _rotation_matrix_xyzw((
            float(row["qx"]), float(row["qy"]),
            float(row["qz"]), float(row["qw"]),
        ))
        project_rotation = (
            _HIPHI_YUP_TO_SMPLX_ZUP
            @ source_rotation
            @ _HIPHI_YUP_TO_SMPLX_ZUP.T
        )
        rotations_zup.append(project_rotation)
        rotations_wxyz.append(_matrix_to_quaternion_wxyz(project_rotation))
    rotations_wxyz_array = np.asarray(rotations_wxyz, dtype=np.float32)

    # Preserve HiPHI's measured hand/object relationship and full palm frames.
    # The fitted SMPL-X hands may drift substantially from the captured wrists;
    # deriving targets from that fit would faithfully optimize the wrong grasp.
    # ``original_motion`` exposes runtime tracks in imported-UE coordinates.
    # Convert those relative tracks back to canonical SMPL-X Z-up before
    # combining them with the canonical object rotations above.
    ue_to_smplx_zup = _HIPHI_YUP_TO_SMPLX_ZUP @ _HIPHI_YUP_TO_UE.T
    hands_world = (
        np.stack((
            np.asarray(plan.left_hand_locations_cm, dtype=np.float64),
            np.asarray(plan.right_hand_locations_cm, dtype=np.float64),
        ), axis=1)
        / 100.0
    ) @ ue_to_smplx_zup.T
    object_world = (
        np.asarray(plan.object_locations_cm, dtype=np.float64)
        / 100.0 @ ue_to_smplx_zup.T
    )
    measured_points_object = np.einsum(
        "tci,tij->tcj",
        hands_world - object_world[:, None, :],
        np.asarray(rotations_zup, dtype=np.float64),
    )
    # Pin the robot palm pads to the actual object surface. Captured wrist
    # joints sit several centimetres inside the hand and therefore must not be
    # used as literal surface points on a robot link.
    try:
        import trimesh
    except ImportError as exc:
        raise RuntimeError(
            "preparing HiPHI contact targets requires trimesh"
        ) from exc
    source_mesh = trimesh.load_mesh(mesh_path, process=False)
    if not isinstance(source_mesh, trimesh.Trimesh):
        source_mesh = trimesh.util.concatenate(tuple(source_mesh.geometry.values()))
    mesh_vertices = (
        np.asarray(source_mesh.vertices, dtype=np.float64)
        / 100.0
        * float(plan.scale_to_smplx)
    ) @ _HIPHI_YUP_TO_SMPLX_ZUP.T
    contact_mesh = trimesh.Trimesh(
        vertices=mesh_vertices,
        faces=np.asarray(source_mesh.faces),
        process=False,
    )
    closest, _, closest_faces = trimesh.proximity.closest_point(
        contact_mesh, measured_points_object.reshape(-1, 3)
    )
    contact_points_object = np.asarray(closest, dtype=np.float32).reshape(
        measured_points_object.shape
    )
    contact_normals_object = np.asarray(
        contact_mesh.face_normals[np.asarray(closest_faces, dtype=np.int64)],
        dtype=np.float32,
    ).reshape(measured_points_object.shape)
    # Some source meshes have inconsistent winding. A contact offset along an
    # inward normal would push the palm through the object, so orient every
    # selected face normal away from the mesh centroid before optimization.
    radial = contact_points_object - np.asarray(
        contact_mesh.centroid, dtype=np.float32
    ).reshape(1, 1, 3)
    inward = np.sum(contact_normals_object * radial, axis=-1) < 0.0
    contact_normals_object[inward] *= -1.0

    frame_count = len(frame_indices)

    carry_start = phases.loop.start - plan.start
    carry_end = phases.loop.end - plan.start
    if not 0 <= carry_start < carry_end <= frame_count:
        raise ValueError(
            f"HoiNav carry [{carry_start}, {carry_end}) is outside retarget source "
            f"with {frame_count} frames"
        )
    contact_start, contact_end = _two_hand_contact_window(
        plan, carry_start=carry_start, carry_end=carry_end
    )
    anchor_source_frames: list[int] = []
    if contact_anchor_mode == "locked":
        # Calibrate once from the first stable part of the grasp, then keep the
        # same two object-local points for the entire clip. Per-frame nearest
        # surface projection makes noisy tracked wrists slide along the box and
        # teaches the optimizer to reproduce that drift.
        stable_end = min(
            contact_end, contact_start + int(contact_anchor_calibration_frames)
        )
        anchor_source_frames = list(range(contact_start, stable_end))
        calibration_points = np.median(
            measured_points_object[contact_start:stable_end], axis=0,
        )
        locked_closest, _, locked_faces = trimesh.proximity.closest_point(
            contact_mesh, calibration_points,
        )
        locked_normals = contact_mesh.face_normals[
            np.asarray(locked_faces, dtype=np.int64)
        ]
        locked_radial = locked_closest - np.asarray(
            contact_mesh.centroid, dtype=np.float32,
        )
        locked_inward = np.sum(locked_normals * locked_radial, axis=-1) < 0.0
        locked_normals[locked_inward] *= -1.0
        contact_points_object = np.broadcast_to(
            np.asarray(locked_closest, dtype=np.float32)[None],
            measured_points_object.shape,
        ).copy()
        contact_normals_object = np.broadcast_to(
            np.asarray(locked_normals, dtype=np.float32)[None],
            measured_points_object.shape,
        ).copy()
    contacts = tuple(
        ContactInterval(plan.object_id, side, contact_start, contact_end)
        for side in ("left_hand", "right_hand")
    )
    prepared_path = output_dir.expanduser().resolve() / "walkanywhere_smplx_hoi_source.npz"
    convert_smplx_npz_to_hoi_source(
        smplx_motion_path,
        prepared_path,
        object_pos=positions_zup,
        object_rot_wxyz=rotations_wxyz_array,
        fps=plan.fps,
        contact_points_object=contact_points_object,
        contact_normals_object=contact_normals_object,
        contact_point_links=("left_palm_pad", "right_palm_pad"),
        reference_pelvis_world=reference_pelvis_world,
    )
    return HoiNavRetargetJob(
        prepared_motion_path=prepared_path,
        source_format="smplx-hoi-npz",
        object_name=plan.object_id,
        object_mesh_path=mesh_path,
        object_trajectory_path=trajectory_path,
        output_dir=output_dir,
        target=target,
        fps=plan.fps,
        stage=stage,
        contacts=contacts,
        object_scale=object_scale,
        source_metadata={
            "motion_id": Path(plan.motion_path).name,
            "source_start": plan.start,
            "source_end": plan.end,
            "source_frame_indices": [int(value) for value in frame_indices],
            "carry_start": int(carry_start),
            "carry_end": int(carry_end),
            "contact_start": int(contact_start),
            "contact_end": int(contact_end),
            "contact_anchor_mode": contact_anchor_mode,
            "contact_anchor_calibration_frames": anchor_source_frames,
            "contact_anchor_local_m": contact_points_object[0].astype(float).tolist(),
            "framewise_contact_anchor_drift_cm": (
                np.linalg.norm(
                    (np.asarray(closest, dtype=np.float64).reshape(
                        measured_points_object.shape
                    ) - contact_points_object), axis=-1,
                ).max(axis=0) * 100.0
            ).astype(float).tolist(),
            "smplx_motion_path": str(smplx_motion_path.expanduser().resolve()),
            "observed_path": str(observed),
        },
        options=dict(options or {}),
        cache=cache,
    )


def retarget_hiphi_hoi_nav(
    interaction,
    *,
    smplx_motion_path: Path,
    output_dir: Path,
    backend: RetargetBackend | None = None,
    **job_options,
) -> RetargetResult:
    """Prepare and execute contact-aware retargeting for one HoiNav request."""

    job = prepare_hiphi_hoi_nav_job(
        interaction,
        smplx_motion_path=smplx_motion_path,
        output_dir=output_dir,
        **job_options,
    )
    return retarget_hoi_nav(job, backend=backend)
