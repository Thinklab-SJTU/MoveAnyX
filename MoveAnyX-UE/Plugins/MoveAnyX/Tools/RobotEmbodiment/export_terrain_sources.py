"""Sample skeletal clips and their authored foot support curves in Unreal."""

import json
import os
from pathlib import Path
import sys

import unreal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_locomotion_turn_sources import sample, sample_targets


def main():
    spec = json.loads(Path(os.environ["MOVEANYX_TERRAIN_SOURCES"]).read_text(encoding="utf-8-sig"))
    output = Path(os.environ["MOVEANYX_TERRAIN_SOURCE_OUTPUT"])
    if output.exists():
        raise FileExistsError(output)
    mesh = unreal.load_asset(spec["source_mesh"])
    if not isinstance(mesh, unreal.SkeletalMesh):
        raise ValueError("Terrain source mesh is unavailable")
    options = unreal.AnimPoseEvaluationOptions()
    options.set_editor_property("optional_skeletal_mesh", mesh)
    clips = {}
    for alias, path in spec["clips"].items():
        animation = unreal.load_asset(path)
        if not isinstance(animation, unreal.AnimSequence) or animation.get_editor_property(
                "skeleton") != mesh.get_editor_property("skeleton"):
            raise ValueError(f"Clip does not use the source skeleton: {path}")
        entry = sample(animation, options)
        entry["preserve_planar_root"] = alias in spec.get("preserve_planar_root", ())
        if alias in spec.get("nonlooping", ()):
            entry["loop"] = False
        curves = unreal.AnimationLibrary
        entry["footplants"] = {}
        for name in ("footplant_l", "footplant_r"):
            if curves.does_curve_exist(animation, name, unreal.RawCurveTrackTypes.RCT_FLOAT):
                time, values = curves.get_float_keys(animation, name)
                entry["footplants"][name] = dict(time=list(time), values=list(values))
        clips[alias] = entry
    targets = sample_targets(spec["targets"])
    with output.open("x", encoding="utf-8") as file:
        json.dump(dict(clips=clips, targets=targets), file, separators=(",", ":"))
    unreal.log(f"TERRAIN_SOURCE_EXPORT {len(clips)} clips {len(targets)} targets to {output}")


if __name__ == "__main__":
    main()
