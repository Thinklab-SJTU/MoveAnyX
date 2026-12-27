"""Sample registered AnimSequences and build a MoveAnyX locomotion bank for UE."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace


def read(file):
    return json.loads(file.read_text(encoding="utf-8-sig"))


def build(config_path):
    """Build a fresh bank and return the directory containing bindings.json."""
    config_path = Path(config_path).expanduser().resolve(strict=True)
    cfg = read(config_path)
    if cfg["source_format"] != "ue-animsequence":
        raise ValueError("The UE bank builder expects source_format='ue-animsequence'")
    name = cfg["name"]
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
        raise ValueError("Use a letter followed by letters, digits or underscores for name")

    def path(key):
        return (config_path.parent / Path(cfg[key]).expanduser()).resolve(strict=True)

    editor, project = path("editor"), path("project")
    scripts = project.parent / "Plugins" / "MoveAnyX" / "Tools" / "RobotEmbodiment"
    compiler = (scripts / "compile_locomotion_bank.py").resolve(strict=True)
    source = path("registration")
    model, models, solver = path("model"), path("models"), path("solver")
    rigs = read(source / "rigs.json")
    for rig in rigs.values():
        for field in ("mjcf", "ik_profile"):
            rig[field] = str((source / Path(rig[field]).expanduser()).resolve(strict=True))
    targets = read(source / "targets.json")
    terrain_spec = read(source / "sources.json")
    if targets != terrain_spec["targets"] or set(targets) != set(rigs):
        raise ValueError("Use identical turn and terrain target registrations")
    from scripts.prepare_locomotion_bank import prepare
    from scripts.retarget_locomotion_bank import solve

    out = (config_path.parent / Path(cfg["output"]).expanduser()).resolve()
    asset_folder = f"Walk_{name}"
    destination = project.parent / "Content" / asset_folder
    if destination.exists():
        raise FileExistsError(destination)
    out.mkdir(parents=True)
    # Reserve the UE folder before a concurrent run can select the same name.
    destination.mkdir(parents=True)
    resolved_rigs = out / "rigs.json"
    resolved_rigs.write_text(json.dumps(rigs, indent=2), encoding="utf-8")
    root = f"/Game/{asset_folder}"
    bank = out / "bank"
    turns, terrain = out / "turns.json", out / "terrain.json"
    clips, poses = out / "source", out / "poses"

    def editor_step(label, args, **settings):
        env = dict(os.environ)
        env.update({"MOVEANYX_" + k: str(v) for k, v in settings.items()})
        with (out / (label + ".log")).open("xb") as log:
            subprocess.run([str(editor), str(project), *args, "-unattended",
                            "-nop4", "-nosplash", "-stdout", "-nullrhi", "-NoSound"],
                           cwd=project.parent, env=env, check=True,
                           stdout=log, stderr=subprocess.STDOUT)

    def script(name, **settings):
        tool = (scripts / (name + ".py")).resolve(strict=True)
        editor_step(name, ["-run=pythonscript", "-script=" + str(tool)], **settings)

    # Export source tracks, retarget them and compile the bank.
    script("export_locomotion_turn_sources",
           TURN_TARGETS=source / "targets.json", TURN_SOURCE_OUTPUT=turns)
    script("export_terrain_sources",
           TERRAIN_SOURCES=source / "sources.json", TERRAIN_SOURCE_OUTPUT=terrain)
    prepare(turns, terrain, model, clips)
    solve(SimpleNamespace(clips=clips / "index.json", rigs=resolved_rigs,
                          output=poses, hoi_retarget_root=solver, smplx_model_root=models))
    with (out / "compile.log").open("xb") as log:
        subprocess.run([
            sys.executable, str(compiler), "--source", str(clips), "--results", str(poses),
            "--readback", str(turns), "--rigs", str(resolved_rigs),
            "--vault", str(source / "events.json"), "--asset-root", root, "--output", str(bank),
        ], check=True, stdout=log, stderr=subprocess.STDOUT)

    # Install the clips and profiles before registering the catalog.
    script("install_terrain_clips", TERRAIN_TRACKS=bank / "tracks.json",
           TERRAIN_ASSET_ROOT=root, TERRAIN_CLIP_RECEIPT=out / "clips.json")
    script("install_navigation_turns", TURN_TRACKS=bank / "turn_tracks.json",
           TURN_PROFILE_ROOT=root + "/Navigation",
           TURN_PROFILE_RECEIPT=out / "profiles.json")
    installed, profiles = read(out / "clips.json"), read(out / "profiles.json")
    bindings = read(bank / "bindings.json")
    if not bindings.keys() == installed.keys() == profiles.keys() == rigs.keys():
        raise ValueError("Missing robot registration after import")
    for body, entry in bindings.items():
        if (installed[body]["mesh"] != entry["mesh"]
                or installed[body]["clips"]["walk"] != entry["walk"]
                or profiles[body]["mesh"] != entry["mesh"]
                or profiles[body]["profile"] != entry["profile"]):
            raise ValueError(f"Unexpected installed assets for {body}")
        spec = bank / (body + ".json")
        editor_step(body, ["-run=EgoLocomotionSetup", "-TerrainCatalogSpec=" + str(spec)])
    return bank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="JSON bank configuration")
    print(build(parser.parse_args().config))


if __name__ == "__main__":
    main()
