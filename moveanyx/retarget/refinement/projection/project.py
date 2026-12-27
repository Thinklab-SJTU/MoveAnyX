"""Project a profile-driven initialization and construct a native pose packet."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import contact_tree


def _forward(robot, angles, root=None, basis=None):
    import torch

    with torch.no_grad():
        p, r = robot.forward(
            torch.as_tensor(angles, dtype=torch.float64),
            root_position=None if root is None else torch.as_tensor(root, dtype=torch.float64),
            root_rotation=None if basis is None else torch.as_tensor(basis, dtype=torch.float64),
        )
    return p.numpy(), r.numpy()


def _anchors(contacts, flags, vertices, faces):
    """Transport the original surface barycentrics onto the task geometry."""
    anchors = np.full((*flags.shape, 3), np.nan)
    for col, side in enumerate(("left", "right")):
        contact = contacts["object_relative_contacts"].get(side)
        if contact is None:
            continue
        evidence = contact["source_surface_provenance"]
        ids = np.asarray(evidence["source_triangle_vertex_ids"], dtype=int)
        if not np.array_equal(faces[evidence["source_triangle"]], ids):
            raise ValueError("The source contact triangle no longer matches the mesh")
        anchors[flags[:, col], col] = np.asarray(evidence["source_barycentric"]) @ vertices[ids]
    return anchors


def _wxyz(matrices):
    quats = Rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_quat()
    return np.roll(quats, 1, axis=-1).reshape(*matrices.shape[:-2], 4)


def _prepare(robot, initial, vertices, faces, flags, contacts, skeleton, objects, directory):
    from hoi_retarget.config import FootContactConfig, ObjectConfig, ProjectionConfig, TrackingWeights
    from ..robot.native import F

    n = len(objects)
    fps = float(initial["fps"])
    if n < 2 or fps <= 0 or flags.shape != (n, 2) or objects.shape != (n, 10):
        raise ValueError("Object track and bilateral contact flags must cover the source clock")
    if not np.isfinite(objects).all() or not np.allclose(objects[:, 7:], 1., rtol=0., atol=1e-10):
        raise ValueError("Provide finite unit-scale object transforms and an explicit task scale")
    names = list(initial["dof_names"])
    if len(set(names)) != len(names) or set(names) != set(robot.joint_names):
        raise ValueError("The initialization and the configured joints differ")
    angles = initial["dof_pos"][:, [names.index(j) for j in robot.joint_names]]
    root, quat = initial["root_pos"], initial["root_rot_xyzw"]
    if len(angles) != n or root.shape != (n, 3) or quat.shape != (n, 4):
        raise ValueError("Initializer must retain the full source clock")
    basis = Rotation.from_quat(quat).as_matrix()
    positions, rotations = _forward(robot, angles, root, basis)
    tree = directory / "solver.urdf"
    locked, hands, links, positions, rotations = contact_tree(robot, positions, rotations, tree)
    for name, angle in locked.items():
        if not np.allclose(angles[:, robot.joint_index[name]], angle, rtol=0, atol=1e-12):
            raise ValueError(f"Expected static finger rest for {name}")
    active = [j for j in robot.joint_names if j not in locked]
    mesh = directory / "object.obj"
    with mesh.open("x", encoding="ascii") as stream:
        np.savetxt(stream, vertices, fmt="v %.17g %.17g %.17g")
        np.savetxt(stream, faces + 1, fmt="f %d %d %d")

    profile = robot.profile.data
    roles = profile["solver_roles"]
    feet = tuple(profile["feet"][side]["link"] for side in ("left", "right"))
    cfg = ProjectionConfig(
        urdf_path=str(tree), object_model_path=str(mesh), base_body_name=robot.root_link,
        tracking=TrackingWeights(link_weights_base={roles["torso_link"]: 1.},
                                 link_weights_world={roles["upright_link"]: 1., **dict.fromkeys(feet, 100.)}),
        object=ObjectConfig(pin_orient_links=tuple(hands)),
        foot_contact=FootContactConfig(foot_link_names=feet),
    )
    source_names = list(skeleton["names"])
    foot = skeleton["world"][:, [source_names.index(s + "_foot") for s in ("left", "right")], :3]
    if len(foot) != n:
        raise ValueError("The source skeleton and contact timeline differ")
    foot = foot * [.01, -.01, .01]
    speed = np.linalg.norm(np.gradient(foot, 1 / fps, axis=0), axis=2)
    grounded = (foot[:, :, 2] < cfg.foot_contact.z_thresh) & (speed < cfg.foot_contact.vel_thresh)
    position = objects[:, :3] * [.01, -.01, .01]
    rotation = F @ Rotation.from_quat(objects[:, 3:7]).as_matrix() @ F
    up = Rotation.from_quat(Rotation.from_matrix(rotation).as_quat()).as_matrix()[:, 2]
    height = -np.min(np.einsum("tj,vj->tv", up, vertices), axis=1)
    data = dict(
        fps=fps, root_pos=root, root_rot=quat[:, [3, 0, 1, 2]], dof_names=active,
        dof_pos=angles[:, [robot.joint_index[j] for j in active]], link_body_list=links,
        world_body_pos=positions, world_body_orient=_wxyz(rotations),
        local_body_pos=np.einsum("tij,tkj->tki", basis.transpose(0, 2, 1), positions - root[:, None]),
        local_body_orient=_wxyz(basis[:, None].transpose(0, 1, 3, 2) @ rotations),
        object_pos=position, object_rot=_wxyz(rotation), object_contact_sequence=flags.any(1)[:, None],
        per_link_contact_flags=flags, contact_link_names=hands,
        fixed_contact_points_per_frame_in_object_frame=_anchors(contacts, flags, vertices, faces),
        object_ground_contact_sequence=(position[:, 2] <= height + cfg.object.ground_contact_tol)[:, None],
        robot_foot_ground_contact_flags=grounded, object_min_height_per_frame=height,
    )
    return cfg, data, locked


def _world(positions, rotations):
    from ..robot.native import F

    result = np.ones((*positions.shape[:2], 10))
    result[:, :, :3] = positions * [100., -100., 100.]
    rotation = Rotation.from_matrix((F @ rotations @ F).reshape(-1, 3, 3))
    result[:, :, 3:7] = rotation.as_quat().reshape(*positions.shape[:2], 4)
    return result


def _native(robot, result, locked, objects, fps):
    solved = list(result["dof_names"])
    if (len(solved) != len(set(solved)) or set(solved).intersection(locked)
            or set(robot.joint_names) != set(solved).union(locked)):
        raise ValueError("Projected coordinates and finger rests must partition the physical joints")
    n = len(objects)
    angles = np.stack([np.full(n, locked[j]) if j in locked else result["dof_pos"][:, solved.index(j)]
                       for j in robot.joint_names], axis=1)
    position = result["root_pos"]
    quat = result["root_rot"]
    if position.shape != (n, 3) or quat.shape != (n, 4) or not np.allclose(np.linalg.norm(quat, axis=1), 1., atol=1e-6):
        raise ValueError("Invalid root pose or incomplete projection")
    orientation = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
    world = _world(*_forward(robot, angles, position, orientation))
    if not np.isfinite(world).all():
        raise ValueError("Non-finite projected skeleton")
    body = robot.profile.data["joint_groups"]["body"]
    body_angles = angles[:, [robot.joint_index[j] for j in body]]
    frames = np.arange(n)
    return dict(names=np.array(robot.names), parents=np.asarray(robot.parents), world=world,
                qpos=np.concatenate((position, quat, body_angles), axis=1), objects=objects,
                source_frames=frames, blend_frames=frames, blend_alpha=np.zeros(n),
                measurement_kind=np.asarray("offline_urdf_native_preparation"), fps=np.asarray(fps))


def _resources(robot, binding, output):
    """Reuse the registered static skin after checking its physical rest pose."""
    binding = Path(binding).resolve(strict=True)
    skin = json.loads(binding.read_bytes())
    bones = skin["skin_bones"]
    if [b["name"] for b in bones] != list(robot.names) or [b["parent"] for b in bones] != list(robot.parents):
        raise ValueError("Static skin and URDF skeletons differ")
    rest = _world(*_forward(robot, np.zeros((1, len(robot.joint_names)))))[0]
    for key, values in (("position_cm", rest[:, :3]), ("rotation_xyzw", rest[:, 3:7]), ("scale", rest[:, 7:])):
        if not np.allclose([b[key] for b in bones], values, rtol=0, atol=1e-11):
            raise ValueError(f"Static skin and URDF disagree on {key}")

    def relative(path):
        target = path.resolve(strict=True)
        try:
            return os.path.relpath(target, output)
        except ValueError:
            return str(target)  # Distinct Windows drives.

    for side in ("left", "right"):
        for key, value in skin[side].items():
            if key.endswith("_file"):
                skin[side][key] = relative(binding.parent / value)
    reference = np.zeros(7 + len(robot.profile.data["joint_groups"]["body"]))
    reference[3] = 1.
    mechanical = dict(reference_qpos=reference.tolist(), pose=dict(bones=bones))
    keys = robot.profile.data["native_bindings"]
    paths = {keys["mechanical"]: "mechanical_binding.json", keys["skin"]: "binding.json",
             keys["urdf"]: relative(robot.path)}
    return {"binding.json": skin, "mechanical_binding.json": mechanical, "resources.json": paths}


def configured(nominal, source, *, urdf, profile, binding, flags, contacts, skeleton, objects, scale, output):
    """Project a nominal clip and return the full native packet.

    Source geometry uses metres. The mesh multiplier is applied once, apart
    from the fixed T-by-10 UE object track. Pass the source distance flags and
    the common frozen triangle contacts, independent of later evaluation masks.
    """
    from hoi_retarget.optimization.window import PinocchioMotionProjectorWindow
    from ..robot.model import RobotModel

    robot = RobotModel(urdf, profile)
    output = Path(output).resolve()
    documents = _resources(robot, binding, output)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a positive geometry multiplier")
    objects = np.asarray(objects, dtype=float)
    with TemporaryDirectory() as tmp:
        cfg, data, locked = _prepare(robot, nominal, source["object_vertices"] * scale,
                                     source["object_faces"], np.asarray(flags, dtype=bool),
                                     contacts, skeleton, objects, Path(tmp))
        projector = PinocchioMotionProjectorWindow(
            cfg, float(np.median(data["object_min_height_per_frame"])), data["contact_link_names"])
        result = projector.project_motion(data)
    if not np.allclose(result["object_pos"], data["object_pos"], rtol=0, atol=1e-7):
        raise ValueError("Projection changed the target object trajectory")
    rotations = np.abs(np.sum(result["object_rot"] * data["object_rot"], axis=1))
    if not np.allclose(rotations, 1., rtol=0, atol=1e-7):
        raise ValueError("Projection changed the target object orientation")
    packet = _native(robot, result, locked, objects, data["fps"])
    documents["solver_windows.json"] = projector.window_status
    output.mkdir(parents=True, exist_ok=True)
    for name, document in documents.items():
        with (output / name).open("x", encoding="utf-8") as stream:
            json.dump(document, stream, indent=2, default=str)
    with (output / "poses.npz").open("xb") as stream:
        np.savez_compressed(stream, **packet)
    return packet
