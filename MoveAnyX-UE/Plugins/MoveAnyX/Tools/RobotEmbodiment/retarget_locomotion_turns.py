"""Retarget the locomotion catalog's source turns to configured MuJoCo rigs."""

import argparse
from contextlib import redirect_stdout
from importlib import import_module
import json
from pathlib import Path
import sys
from types import ModuleType

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


UP = np.array([0., 0., 1.])
SMPLX_NEUTRAL = Rotation.from_quat([.5, .5, .5, .5]).as_matrix()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_solver(repository):
    repository = repository.resolve()
    sys.path.insert(0, str(repository))
    # The numerical solver has no viewer or fitted-SMPLX dependency.
    root = import_module("hoi_retarget")
    if not Path(root.__file__).resolve().is_relative_to(repository):
        raise ValueError("GMR must be imported from the specified repository")
    module = ModuleType("hoi_retarget.gmr")
    module.__path__ = [str(repository / "hoi_retarget/gmr")]
    sys.modules[module.__name__] = module
    return import_module("hoi_retarget.gmr.motion_retarget")


def heading(lateral):
    planar = np.cross(lateral, UP)[..., :2]
    if (np.linalg.norm(planar, axis=-1) <= 1e-6).any():
        raise ValueError("Shoulder landmarks cannot define a heading")
    return np.arctan2(planar[..., 1], planar[..., 0])


def ue_heading(pose, left, right):
    return heading(np.asarray(pose[right])[:3] - np.asarray(pose[left])[:3])


def model_to_ue(facing):
    return Rotation.from_rotvec(UP * facing).as_matrix() @ np.diag([1., -1., 1.])


def source_frames(source, roles):
    reference = source["reference"]
    basis = model_to_ue(ue_heading(reference, "left_shoulder", "right_shoulder")).T
    origin = np.asarray(source["component"]["pelvis"][0][:3])
    origin[2] = 0.
    entries = {}
    for role in roles:
        transforms = np.asarray(source["component"][role])
        positions = (transforms[:, :3] - origin) @ basis.T / 100.
        in_reference = Rotation.from_quat(reference[role][3:]).inv()
        pose_delta = (Rotation.from_quat(transforms[:, 3:]) * in_reference).as_matrix()
        rotations = basis @ pose_delta @ basis.T @ SMPLX_NEUTRAL
        entries[role] = (positions, Rotation.from_matrix(rotations).as_quat(scalar_first=True))
    return [
        {role: (positions[frame].copy(), rotations[frame].copy())
         for role, (positions, rotations) in entries.items()}
        for frame in range(len(source["component"]["pelvis"]))
    ]


def source_footplants(action):
    """Infer the planted phases from the original world-space forefoot motion."""
    source = action["authored"]
    tracks = source["component"]
    count = len(tracks["pelvis"])
    fps = (count - 1) / source["duration_seconds"]
    curves = {}
    for side in ("left", "right"):
        forefoot = np.asarray(tracks[f"{side}_foot"])[:, :3]
        speed = fps * np.linalg.norm(np.gradient(forefoot, axis=0), axis=1)
        ground = np.quantile(forefoot[:, 2], .15)
        # A rolling or swinging foot can be low while it travels a long way.
        # Treat it as support only while the source contact patch remains stable.
        planted = (speed <= 28.) & (forefoot[:, 2] <= ground + 1.2)
        curves[f"footplant_{side[0]}"] = planted.astype(float).tolist()
    return curves


def centered_root_positions(positions_cm, root_to_clip, first_height_cm):
    delta = positions_cm - positions_cm[0]
    centered = (root_to_clip @ delta[..., None])[..., 0]
    centered[:, 2] = delta[:, 2] + first_height_cm
    return centered


def source_turn_root(action):
    tracks = action["authored"]["component"]
    pelvis = np.asarray(tracks["pelvis"])[:, :3]
    lateral = np.asarray(tracks["right_shoulder"])[:, :3] - np.asarray(tracks["left_shoulder"])[:, :3]
    yaw = np.unwrap(heading(lateral))
    neutral = Rotation.from_rotvec((yaw[0] - yaw)[:, None] * UP).as_matrix()
    return dict(bone="pelvis", positions_cm=centered_root_positions(pelvis, neutral, pelvis[0, 2]).tolist())


def compile_tracks(model, qpos, target, root, shoulders, *, turns_in_place=True,
                   preserve_planar_root=False):
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    rest = data.xmat.copy().reshape(-1, 3, 3)
    shot_positions, shot_rotations = [], []
    for frame in qpos:
        data.qpos[:] = frame
        mj.mj_forward(model, data)
        shot_positions.append(data.xpos.copy())
        shot_rotations.append(data.xmat.copy().reshape(-1, 3, 3))
    positions, rotations = np.asarray(shot_positions), np.asarray(shot_rotations)
    body_ids = {mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, i): i for i in range(1, model.nbody)}
    reference = target["reference"]
    entry = target["walk_entry"]
    left, right = shoulders
    facing = heading(positions[:, body_ids[left]] - positions[:, body_ids[right]])
    heading_to_remove = facing if turns_in_place else np.full(len(facing), facing[0])
    neutral = Rotation.from_rotvec(-heading_to_remove[:, None] * UP).as_matrix()
    ref_yaw = ue_heading(reference, left, right)
    walk_yaw = ue_heading(entry, left, right) if turns_in_place else ref_yaw
    basis = model_to_ue(ref_yaw)
    match_gait = Rotation.from_rotvec(UP * (walk_yaw - ref_yaw)).as_matrix()
    wanted = {}
    for bone, index in body_ids.items():
        if bone not in reference:
            continue
        ref_rotation = Rotation.from_quat(reference[bone][3:]).as_matrix()
        wanted[bone] = match_gait @ basis @ neutral @ rotations[:, index] @ rest[index].T @ basis.T @ ref_rotation
    if root not in wanted:
        raise ValueError(f"Missing locomotion root {root} on the target skeleton")

    count = len(qpos)
    # Navigation supplies the actor's translation and turn heading. Express
    # the clip's weight shift about that pivot in the same basis as its pose.
    pelvis_cm = centered_root_positions(100. * positions[:, body_ids[root]],
                                        match_gait @ basis @ neutral, entry[root][2])
    if not turns_in_place and not preserve_planar_root:
        pelvis_cm[:, :2] = 0.

    world_rotation = {"None": np.broadcast_to(np.eye(3), (count, 3, 3))}
    world_scale = {"None": np.ones(3)}
    world_translation = {"None": np.zeros((count, 3))}
    tracks = {}
    for bone, entry_local in target["walk_entry_local"].items():
        parent = target["parents"][bone]
        if parent not in world_rotation:
            raise ValueError(f"Target bones must be in hierarchy order: {bone} before {parent}")
        parent_rotation = world_rotation[parent]
        scale = np.asarray(target["walk_local_scale"][bone])
        if not np.isfinite(scale).all() or (scale <= 0.).any():
            raise ValueError(f"Invalid imported walk scale for {bone}: {scale}")
        world_scale[bone] = world_scale[parent] * scale
        local = Rotation.from_quat(entry_local[3:]).as_matrix()
        desired = wanted.get(bone, parent_rotation @ local)
        world_rotation[bone] = desired
        local_rotation = parent_rotation.swapaxes(1, 2) @ desired
        translation = np.broadcast_to(entry_local[:3], (count, 3)).copy()
        if bone == root:
            delta = pelvis_cm - world_translation[parent]
            translation = (parent_rotation.swapaxes(1, 2) @ delta[..., None])[..., 0] / world_scale[parent]
        world_translation[bone] = world_translation[parent] + (
            parent_rotation @ (translation * world_scale[parent])[..., None])[..., 0]
        tracks[bone] = np.column_stack((
            translation, Rotation.from_matrix(local_rotation).as_quat(canonical=True),
            np.broadcast_to(scale, (count, 3)),
        )).tolist()
    return tracks, np.rad2deg(np.unwrap(facing) - facing[0])


def retarget_turns(solver_module, name, configuration, target, actions):
    profile = read(configuration["ik_profile"])
    roles = profile["human_scale_table"]
    limbs = {role: bone for table in ("ik_match_table1", "ik_match_table2")
             for bone, (role, *_) in profile[table].items()}
    solver_module.ROBOT_XML_DICT[name] = str(Path(configuration["mjcf"]).resolve())
    solver_module.IK_CONFIG_DICT["smplx"][name] = str(Path(configuration["ik_profile"]).resolve())
    results = {}
    for action_name, action in actions.items():
        source = action["authored"]
        frames = source_frames(source, roles)
        with redirect_stdout(sys.stderr):
            solver = solver_module.GeneralMotionRetargeting("smplx", name, verbose=False)
            qpos = np.asarray([solver.retarget(frame) for frame in frames])
        if not np.isfinite(qpos).all():
            raise ValueError(f"Non-finite retargeted turn: {name} {action_name}")
        tracks, fitted_yaw = compile_tracks(
            solver.model, qpos, target, profile["robot_root_name"],
            (limbs["left_shoulder"], limbs["right_shoulder"]),
        )
        # The UE and MuJoCo headings change sign under the handedness conversion.
        if (fitted_yaw[-1] * action["measured_yaw"] >= 0
                or abs(abs(fitted_yaw[-1]) - abs(action["measured_yaw"])) > 25.):
            raise ValueError(f"Retargeted heading mismatch for {name} {action_name}: {fitted_yaw[-1]:.1f}°")
        results[action_name] = dict(
            source=source["asset"], fps=(len(frames) - 1) / source["duration_seconds"],
            frames=len(frames), fitted_yaw_deg=float(fitted_yaw[-1]), tracks=tracks,
            footplants=source_footplants(action),
        )
    return dict(mesh=target["mesh"], walk=target["walk"], actions=results,
                clip_yaw_offset=configuration["clip_yaw_offset"],
                backward_walk=configuration.get("backward_walk"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--rigs", type=Path, required=True)
    parser.add_argument("--hoi-retarget", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-walk", help="Also install the source rig with the same contact phases")
    parser.add_argument("--source-backward-walk")
    args = parser.parse_args()
    source = read(args.sources)
    configurations = read(args.rigs)
    solver = load_solver(args.hoi_retarget)
    rigs = {name: retarget_turns(solver, name, configuration, source["targets"][name], source["actions"])
            for name, configuration in configurations.items()}
    if args.source_walk:
        source_actions = {}
        for name, action in source["actions"].items():
            in_place = action["in_place"]
            count = len(in_place["component"]["pelvis"])
            source_actions[name] = dict(
                template=in_place["asset"], source=action["authored"]["asset"],
                frames=count, fps=(count - 1) / in_place["duration_seconds"],
                footplants=source_footplants(action), component_root=source_turn_root(action),
            )
        rigs["smplx"] = dict(
            mesh=source["rig"], walk=args.source_walk, backward_walk=args.source_backward_walk,
            clip_yaw_offset=0., actions=source_actions,
        )
    with args.output.open("x", encoding="utf8") as file:
        json.dump(rigs, file, separators=(",", ":"))


if __name__ == "__main__":
    main()
