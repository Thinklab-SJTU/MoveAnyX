"""Refine exported carry poses and record the same track in UE or Isaac Sim."""
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from moveanyx import ActorResource, CaptureConfig, EntityPose, Recording, SensorConfig, Simulator
from moveanyx.backend.isaac import IsaacBackendConfig
from moveanyx.backend.isaac.replay.pose_replay import replay_articulated_poses
from moveanyx.backend.spear.replay.profiled_pose import SpearProfiledPose
from moveanyx.hoi.hand_refinement import iter_profiled_poses
from moveanyx.retarget.extra_hand import refine_final_poses


@contextmanager
def spear_pose_frames(world, poses, body, prop, bone_names):
    backend = world.backend
    driven = backend.call(lambda: SpearProfiledPose(backend, body.value, bone_names))
    mesh_to_world = np.eye(4)

    def apply_frame(local_bones, object_sample):
        driven.apply(mesh_to_world, local_bones)
        # The export stores an Unreal world-space XYZ and XYZW quaternion.
        yaw, pitch, roll = Rotation.from_quat(object_sample[3:7]).as_euler("ZYX", degrees=True)
        prop_pose = EntityPose(
            *object_sample[:3].tolist(), pitch=float(-pitch), yaw=float(yaw), roll=float(-roll),
        )
        backend.set_entity_pose(prop.value, prop_pose)
        if len(object_sample) == 10:
            prop.value.SetActorScale3D(NewScale3D=dict(zip("XYZ", object_sample[7:].tolist())))

    def apply_frames():
        for local_bones, object_sample in iter_profiled_poses(poses, driven.calibration):
            yield backend.call(lambda: apply_frame(local_bones, object_sample))

    try:
        # The hidden skeletal mesh supplies the calibration for the driven copy.
        body.set_state(visible=False, collision=False)
        yield apply_frames()
    finally:
        backend.call(driven.close)


def record_refined_carry(
    simulator_config, level, humanoid_config, camera_pose, *,
    rig, skin_binding, tracked_surface, check_arm_intersections,
    enabled=True, ue_object_mesh=None,
    source="results/carry/poses.npz",
    refined="results/carry/refined/poses.npz",
    video="results/carry/refined/rgb.mp4",
):
    isaac = simulator_config.backend == "isaac"
    if not isaac and not ue_object_mesh:
        raise ValueError("Specify the matching Unreal prop in ue_object_mesh.")
    # Optimize once, using the same pose file and inputs for both backends.
    poses_to_play, report = refine_final_poses(
        source, refined, enabled=enabled, rig=rig, skins=skin_binding,
        surface=tracked_surface, arm_intersections=check_arm_intersections,
    )

    dt = ((simulator_config.isaac or IsaacBackendConfig()).control_delta_time if isaac
          else simulator_config.fixed_delta_time)
    with np.load(poses_to_play, allow_pickle=False) as track:
        bone_names = track["names"].tolist()
        fps = float(track["fps"])
    if not np.isclose(dt, 1 / fps):
        raise ValueError("Match the simulator timestep to the exported pose rate.")

    video = Path(video)
    video.parent.mkdir(parents=True, exist_ok=True)
    with Simulator(simulator_config) as simulator:
        world = simulator.load_world(level)
        camera = world.actors.sensor("overview", SensorConfig(
            "overview", pose=camera_pose, width=960, height=540,
        ))
        if isaac:
            # The USD supplies the robot. Reuse the exact prop surface from the export.
            playback = replay_articulated_poses(
                world.backend, poses_to_play, humanoid_config, rig=rig, surface=tracked_surface,
            )
        else:
            # UE uses the skeletal mesh and the matching native prop asset for rendering.
            body = world.actors.humanoid("performer", humanoid_config)
            prop = world.actors.resource("prop", ActorResource(
                "static_mesh", ue_object_mesh, collision=False,
            ))
            playback = spear_pose_frames(world, poses_to_play, body, prop, bone_names)
        world.spawn_all()
        world.start()

        # Both branches apply the selected body and object poses before capturing each frame.
        with playback as frames, world.capture(CaptureConfig((Recording(camera, video, fps=fps),))):
            for _ in frames:
                world.step()
    return video, report
