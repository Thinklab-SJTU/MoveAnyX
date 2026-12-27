"""Carry a box with G1 using a freshly prepared motion."""
from pathlib import Path

import numpy as np
from moveanyx import (
    Adaptation, CaptureConfig, HiphiAction, HiphiHoiNavRequest,
    Interact, ObjectMotionGoal, Recording, Route, SensorConfig,
    Simulator, TaskSpec,
)
from moveanyx.retarget.hiphi.hiphi_source import read_object_mesh
from moveanyx.tasks.hoi_profiles import HoiNavReference
from session import VIEW, configure_solver, hoi_scene, resource, settings

# Keep the adapted motion and camera recording together for this carry.
OUTPUT = Path("results/hoi_nav")


def record():
    # Prepare the G1 profile, carry reference and matching box mesh.
    cfg = settings()
    configure_solver()
    out = OUTPUT.resolve()
    out.mkdir(parents=True)
    simulator, level, humanoid = hoi_scene(cfg, out, transition=0.5)
    body = cfg["embodiment"]
    mesh = resource("box")
    replay = resource("carry")
    if replay.suffix == ".txt":
        # Follow the pointer written by convert_carry.py.
        replay = Path(replay.read_text(encoding="utf-8").strip())
    source = HiphiAction(replay=replay, smplx_model=resource("model"))
    vertices, _ = read_object_mesh(mesh)
    size = tuple(np.ptp(vertices, axis=0) * 100)
    # Put the centre of the box half its height above the floor.
    start = (-300, -230, size[2] / 2)
    end = (-100, -230, start[2])
    with Simulator(simulator) as sim:
        world = sim.load_world(level, fix_map=True)
        # Declare the actors and the overview camera.
        g1 = world.actors.humanoid("g1", humanoid, embodiment=body,
                                   ground_location=dict(X=-350, Y=-250, Z=0))
        box = world.actors.box("box", size, location=dict(zip("XYZ", start)))
        camera = world.actors.sensor("rgb", SensorConfig(
            "rgb", pose=VIEW, width=960, height=540, fov=57,
        ))

        # Adapt the carry reference to a route anchored on the box.
        request = HiphiHoiNavRequest(
            source, body, start, end, out / "solver",
            humanoid_config=humanoid, interaction_type="carry", walking_speed_cm_s=55.47,
            task_object_mesh=mesh, source_object_mesh=mesh,
            preserve_native_object_geometry=True, retain_foot_state_during_blends=True,
            task_hand_pose_policy="object_relative_pose_v2",
            foot_lock_enabled=True, foot_grounding_enabled=True,
        )
        motion = world.resources.motion("carry", HoiNavReference(request))
        route = Route((start, end), anchor="object")
        task = TaskSpec(Interact(g1, box, "carry", ObjectMotionGoal(end, route)),
                        motion=motion, adaptation=Adaptation(mode="contact"))

        # Execute the task and record the camera.
        video = out / "rgb.mp4"
        capture = CaptureConfig((Recording(camera, video, fps=30),))
        world.spawn_all()
        result = world.run(task, capture=capture, max_frames=1000)
    print(result.state.value, video)


if __name__ == "__main__":
    record()
