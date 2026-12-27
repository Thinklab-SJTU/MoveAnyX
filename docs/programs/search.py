"""Find a carry motion for an object and route, then play it on G1."""
from pathlib import Path
from moveanyx import HiphiAction
from moveanyx.episodes import (
    Assets, Box, Camera, Capture, Environment, Episode, HiPHICollection,
    Person, PreparationContext, prepare_episode, run_episode,
)
from moveanyx.tasks import (
    Interact, ObjectMotionGoal, Route, Search, Sequence, TaskSpec,
)
from session import VIEW, configure_solver, hoi_scene, resource, settings

# Store the selected source motion, episode result, and camera recording together.
OUTPUT = Path("results/searched_hoi_nav")


def carry_episode():
    # Register the searchable reference collection.
    assets = Assets(collections={"carry": HiPHICollection(foot_lock=True)})

    # Declare G1, the box and the overview camera.
    g1 = Person("g1")
    box = Box("box", (-250, -250, 55), (40, 20, 25))
    camera = Camera("rgb", VIEW, fov=57)

    # Search picks an action for the box goal and walking route.
    route = Route(((-120, -310, 0),), anchor="humanoid_ground")
    goal = ObjectMotionGoal((20, -180, 20), route)
    task = TaskSpec(Interact(g1.name, box.name, "carry", goal), motion=Search("carry"))
    return Episode("search", assets, (g1, box), Sequence((task,)),
                   Capture((camera,), width=960, height=540))


def record():
    # Prepare the simulator and source-motion loader.
    cfg = settings()
    configure_solver()
    out = OUTPUT.resolve()
    simulator, level, humanoid = hoi_scene(cfg, out)
    model = resource("model")

    def load_action(sample, *, cycle, cache_dir):
        return HiphiAction(sample=sample, cycle=cycle, cache_dir=cache_dir, smplx_model=model)

    preparation = PreparationContext(resource_root=resource("resources"), output=out,
        embodiment=cfg["embodiment"], humanoid_config=humanoid,
        load_action=load_action, retarget_cache=out / "conversion")
    environment = Environment(simulator, level, humanoid, preparation)

    # Resolve a source motion, then run and record the episode.
    prepared = prepare_episode(carry_episode(), environment)
    result = run_episode(prepared)
    print(result.state.value, out / "rgb.mp4")


if __name__ == "__main__":
    record()
