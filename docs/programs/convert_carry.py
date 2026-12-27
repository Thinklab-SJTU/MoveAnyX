"""Retarget one annotated HiPHI carry cycle and print its replay directory."""
from pathlib import Path
from moveanyx import HiphiAction
from session import configure_solver, hoi_scene, resource, settings

# Choose the exact HiPHI animation and annotated carry cycle.
SOURCE_MOTION = Path("HiPHI/motions/Bringing-carry_0162/motion_actor.bvh")
CYCLE = 3
# Write the retarget result, including the synchronized object track, here.
OUTPUT = Path("results/Carry_0162")


def prepare():
    configure_solver()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    assets = resource("resources")
    action = HiphiAction(
        sample=assets / SOURCE_MOTION,
        cycle=CYCLE,
        smplx_model=resource("model"),
        cache_dir=OUTPUT.resolve() / "conversion",
    )
    replay = action.resolve_replay()
    cfg = settings()
    if cfg["backend"] == "spear":
        from moveanyx.backend.spear.replay.asset_import import bind_hiphi_replay

        simulator, _, _ = hoi_scene(cfg, OUTPUT.resolve())
        replay = bind_hiphi_replay(replay, simulator, cfg["ue_replay_binding"],
                                  base_dir=resource("ue_resources"))
    # Store the exact run directory so carry.py can consume it.
    pointer = OUTPUT / "replay_path.txt"
    with pointer.open("x", encoding="utf-8") as stream:
        stream.write(str(replay) + "\n")
    print(replay)


if __name__ == "__main__":
    prepare()
