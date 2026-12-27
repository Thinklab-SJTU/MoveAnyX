"""Opt-in final hand pass for one freshly solved HOI Nav trajectory.

The caller records the final actor transforms, prop track and actual contacts
on a common clock. Export once per run. Feed the *returned* path to playback,
then measure the displayed motion again. This never changes a live solver.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation


class TrackedSurface:
    """Bind a navigation target_surface in scaled local metres to its UE track.

    The target mesh must already be scaled about the same origin as the
    exported object. Only HOI Nav's verified closed convex loads can use
    plane depths. Scans and open meshes retain triangle crossing checks.
    """

    def __init__(self, target_surface, objects, airborne):
        from moveanyx.retarget.triangle_collision_surface import TriangleCollisionSurface

        poses = np.asarray(objects)
        if poses.ndim != 2 or not len(poses) or poses.shape[1] not in (7, 10):
            raise ValueError("Need a single prop track")
        if not np.allclose(poses[:, 7:], poses[0, 7:]):
            raise ValueError("One rigid mesh cannot represent changing object scale")
        self.airborne = np.asarray(airborne)
        if self.airborne.dtype != bool or self.airborne.shape != (len(poses),):
            raise ValueError("Need an aligned airborne mask")
        reflect = np.diag([1., -1., 1.])
        self.position = poses[:, :3] * [.01, -.01, .01]
        self.rotation = reflect @ Rotation.from_quat(poses[:, 3:7]).as_matrix() @ reflect
        self.vertices, self.faces = target_surface.vertices, target_surface.faces
        self.bounds = self.vertices.min(0), self.vertices.max(0)
        self._mesh = TriangleCollisionSurface(self.vertices, self.faces)
        self.planes = None
        if getattr(target_surface, "convex_volume_verified", False):
            from scipy.spatial import ConvexHull
            self.planes = np.unique(ConvexHull(self.vertices).equations, axis=0)

    def world_to_local(self, points, frame):
        return (points - self.position[frame]) @ self.rotation[frame]

    def nearest(self, points):
        result = self._mesh.surface.nearest(points)
        return result["points"], result["distance"], result["triangles"]

    def scan_pairs(self, points, faces):
        return self._mesh.crossings(points[faces]).T


def profiled_world(fk_m, rest_m, calibration):
    """Reconstruct UE world transforms from a profiled HOI binding's final FK.

    As in SpearProfiledHoiBinding.update the mesh transform is identity.
    Use the actual imported bind basis and any unmapped armature parents.
    """
    local = calibration.apply_fk(rest_m, fk_m, align_link_origins=True)
    world = np.empty_like(local)
    for i, parent in enumerate(calibration.parent_indices):
        if parent >= i:
            raise ValueError("Expected topologically ordered profiled bones")
        base = calibration.external_parent_components[i] if parent < 0 else world[:, parent]
        world[:, i] = base @ local[:, i]
    return _ue_vectors(world)


def _ue_vectors(world):
    linear = world[..., :3, :3]
    scale = np.linalg.norm(linear, axis=-2)
    if not np.all(scale > 0):
        raise ValueError("Singular profiled transform")
    rot = linear / scale[..., None, :]
    if np.any(np.linalg.det(rot) < 0) or not np.allclose(
            rot.swapaxes(-1, -2) @ rot, np.eye(3), atol=1.e-5):
        raise ValueError("Shear or reflection in profiled UE transforms")
    quat = Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_quat().reshape(*scale.shape[:-1], 4)
    return np.concatenate((world[..., :3, 3], quat, scale), axis=-1)


def _ue_matrices(poses):
    mats = np.broadcast_to(np.eye(4), (*poses.shape[:-1], 4, 4)).copy()
    rotation = Rotation.from_quat(poses[..., 3:7].reshape(-1, 4)).as_matrix()
    mats[..., :3, :3] = rotation.reshape(*poses.shape[:-1], 3, 3) * poses[..., None, 7:10]
    mats[..., :3, 3] = poses[..., :3]
    return mats


def bind_display_plan(plan, calibration, rest_cm):
    """Map solved rig axes to the current mesh bind pose before playback.

    Use this only for poses in the input rig basis. The returned plan is
    also the expected raw UE readback. Already-bound worlds need no remap.
    """
    rest = np.asarray(rest_cm, float)
    if (not np.array_equal(plan["names"], calibration.names)
            or rest.shape != calibration.reference_components.shape
            or not np.isfinite(rest).all() or not np.allclose(rest[:, 3], [0., 0., 0., 1.])):
        raise ValueError("Invalid rig bind pose for this mesh")
    correction = np.linalg.solve(rest, calibration.reference_components)
    return dict(plan, world=_ue_vectors(_ue_matrices(plan["world"]) @ correction))


def iter_profiled_poses(selected_path, calibration, **placement):
    """Yield (UE parent-local matrices, UE prop transform) on the exported clock.

    Pass the matrices to the bound SpearProfiledPose.apply(identity, local)
    and use the corresponding object sample on that same playback frame.
    Optional placement and repeat parameters are passed to plan_replay.
    """
    with np.load(selected_path, allow_pickle=False) as data:
        if (not np.array_equal(data["names"], calibration.names) or
                not np.array_equal(data["parents"], calibration.parent_indices)):
            raise ValueError("Replay and bound bone order or hierarchy differ")
        from moveanyx.hoi.planning.cycle import plan_replay
        plan, _ = plan_replay(data, **placement)
    yield from iter_bound_poses(plan, calibration)


def iter_bound_poses(plan, calibration):
    """Drive a verified final-pose plan without another contact or leg solve."""
    if not np.array_equal(plan["names"], calibration.names):
        raise ValueError("World poses and display skeleton differ")
    world, objects = plan["world"], plan["objects"]
    mapped = calibration.parent_indices >= 0
    parents = calibration.external_parent_components.copy()
    for frame, prop in zip(world, objects, strict=True):
        matrices = _ue_matrices(frame)
        parents[mapped] = matrices[calibration.parent_indices[mapped]]
        local = np.linalg.solve(parents, matrices)
        # FTransform composes rotations separately from component-wise
        # scale. A matrix quotient alone shears a rotated child when the
        # parent's scale is nonuniform. The translation still uses the inverse.
        scale = np.linalg.norm(parents[:, :3, :3], axis=1)
        basis = parents[:, :3, :3] / scale[:, None, :]
        local[:, :3, :3] = (basis.transpose(0, 2, 1) @ matrices[:, :3, :3]) / scale[:, None, :]
        yield local, prop


def export_profiled_poses(output_dir, *, calibration, rest_m, fk_m, objects, flags,
                          extra_hand=False, skins=(), surface=None, arm_intersections=None,
                          source_clock=None):
    """Export a completed 30 Hz HOI Nav display track, with optional hand IK.

    Supply the same driven calibration and FK samples as the current run.
    This is for world-space playback only. Native robot trajectories use
    export_final_poses with the native rig, qpos and finger drivers.
    """
    rig = SimpleNamespace(names=calibration.names, parents=calibration.parent_indices)
    return export_final_poses(
        output_dir, world=profiled_world(fk_m, rest_m, calibration), objects=objects,
        flags=flags, rig=rig, enabled=extra_hand, skins=skins, surface=surface,
        arm_intersections=arm_intersections, source_clock=source_clock,
    )


def _motion_packet(world, objects, flags, rig, fps, qpos, finger_angles):
    names = np.asarray(rig.names, str)
    parents = np.asarray(rig.parents)
    world, objects, flags = map(np.asarray, (world, objects, flags))
    if names.ndim != 1 or not len(names) or len(np.unique(names)) != len(names):
        raise ValueError("Need unique ordered bone names")
    if (parents.shape != names.shape or parents.dtype.kind not in "iu" or
            np.any(parents < -1) or np.any(parents >= np.arange(len(names)))):
        raise ValueError("Invalid bone hierarchy")
    if world.ndim != 3 or not len(world) or world.shape[1:] != (len(names), 10):
        raise ValueError("Need final UE world poses (frames, bones, 10)")
    frames = len(world)
    if objects.shape not in ((frames, 7), (frames, 10)):
        raise ValueError("Need one aligned UE object transform per frame")
    for poses in (world, objects):
        if (poses.dtype.kind != "f" or not np.all(np.isfinite(poses)) or
                not np.allclose(np.linalg.norm(poses[..., 3:7], axis=-1), 1., atol=1.e-5) or
                np.any(poses[..., 7:] <= 0)):
            raise ValueError("Expected finite UE transforms with unit quaternions and positive scale")
    if flags.shape != (frames, 2) or flags.dtype != bool:
        raise ValueError("Need left/right boolean contact flags on the final clock")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid playback frequency")
    packet = dict(world=world, objects=objects, names=names, parents=parents,
                  fps=np.asarray(fps), contact_flags=flags)
    if qpos is not None or finger_angles is not None:
        if qpos is None or finger_angles is None:
            raise ValueError("Native poses need both qpos and finger_angles")
        for key, values, size in (("qpos", qpos, 7 + len(rig.body_ids)),
                                  ("finger_angles", finger_angles, len(rig.finger_ids))):
            values = np.asarray(values)
            if values.shape != (frames, size) or values.dtype.kind != "f" or not np.isfinite(values).all():
                raise ValueError(f"Invalid final native driver track {key}")
            packet[key] = values
        packet["finger_joint_names"] = np.asarray([rig.joint_names[j] for j in rig.finger_ids], str)
    return packet


def export_final_poses(output_dir, *, world, objects, flags, rig, fps=30., enabled=False,
                       skins=(), surface=None, arm_intersections=None, qpos=None, finger_angles=None,
                       source_clock=None):
    """Export this run's final navigation solve and return (path_to_play, report).

    'rig' provides names and parents for world-only animation. Mechanical
    playback needs the calibrated NativeRobotRig and its two driver tracks.
    'skins' may be a UE binding.json path or its calibrated pair of HandSkins.
    'surface' is the metric ObjectSurface fitted to this exact object track.
    'arm_intersections' must measure real meshes for arbitrary frame subsets.
    Rejection and unsupported motion select the unmodified source explicitly.
    Missing calibration is an error, never a pass or an implicit fallback.
    """
    if not isinstance(enabled, bool):
        raise TypeError("enabled must be a boolean")
    packet = _motion_packet(world, objects, flags, rig, fps, qpos, finger_angles)
    if source_clock is not None:
        for key in ("source_frames", "blend_frames", "blend_alpha"):
            values = np.asarray(source_clock.get(key))
            if (values.shape != (len(packet["world"]),) or values.dtype.kind not in "iuf"
                    or not np.isfinite(values).all()):
                raise ValueError(f"Missing or misaligned {key}")
            packet[key] = values
        if np.any((packet["blend_alpha"] < 0.) | (packet["blend_alpha"] > 1.)):
            raise ValueError("Invalid blend_alpha")
    if enabled:
        if not np.isclose(fps, 30.):
            raise ValueError("Extra hand refinement requires a final 30 Hz trajectory")
        if "qpos" not in packet and hasattr(rig, "body_ids"):
            raise ValueError("Native poses require final qpos and finger_angles")
        if isinstance(skins, (str, Path)):
            from moveanyx.retarget.hand_fit import load_skins
            skins = load_skins(skins, packet["names"])
        if skins is None or len(skins) != 2 or surface is None or not callable(arm_intersections):
            raise ValueError("Extra hand needs two skins, a tracked surface and arm mesh checks")
        airborne = np.asarray(surface.airborne)
        if airborne.shape != (len(packet["world"]),) or airborne.dtype != bool:
            raise ValueError("Need measured airborne flags on the final clock")
        packet["airborne"] = airborne

    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    original = folder / "poses.npz"
    refined = folder / "extra_hand" / "poses.npz"
    selection = folder / "selection.json"
    if refined.exists() or selection.exists():
        raise FileExistsError("Choose a fresh HOI Nav export directory")
    with original.open("xb") as stream:
        np.savez_compressed(stream, **packet)

    selected, report = original, dict(applied=False, reason="disabled")
    if enabled:
        from moveanyx.retarget.extra_hand import refine_final_poses
        selected, report = refine_final_poses(
            original, refined, enabled=True, flags=packet["contact_flags"], rig=rig,
            skins=skins, surface=surface, arm_intersections=arm_intersections,
        )

    def identity(path):
        return dict(file=path.relative_to(folder).as_posix(),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    source = identity(original)
    audit = dict(enabled=enabled, frames=len(packet["world"]), fps=float(fps),
                 source=source, playback=source if selected == original else identity(selected),
                 refinement=report)
    with selection.open("x", encoding="utf-8") as stream:
        json.dump(audit, stream, ensure_ascii=False, allow_nan=False,
                  default=lambda a: a.tolist(), indent=2)
    return selected, report
