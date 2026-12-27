"""Bind a canonical GMR bank to UE skeletons and compile native navigation/terrain inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from assemble_vault_catalog import component_poses
from vault_support_geometry import support_action
from locomotion_support import correct_flexion, flexion, JOINTS, SIDES
from retarget_locomotion_turns import compile_tracks, source_footplants, read, ue_heading


def dump(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, separators=(",", ":"), allow_nan=False)


def compile_bank(source, results, readback, rigs, events, root, output):
    index = read(source / "index.json")
    output.mkdir(parents=True)
    turns, terrain, audit, bindings = {}, {}, {}, {}
    for body, rig in rigs.items():
        target = readback["targets"][body]
        spec = rig["catalog"]
        if target["mesh"] != spec["mesh"]:
            raise ValueError(f"Wrong mesh for {body}")
        pelvis = spec["pelvis"]
        shoulders = tuple(spec[side]["shoulder"] for side in SIDES)
        model = mj.MjModel.from_xml_path(rig["mjcf"])
        stem = f"{root}/{body}"
        walk = f"{stem}/Clips/walk.walk"
        # All generated motions use the reference facing, including turns.
        offset = -np.rad2deg(ue_heading(target["reference"], *shoulders))
        turns[body] = dict(mesh=target["mesh"], walk=walk, actions={}, backward_walk=None,
                           clip_yaw_offset=float(offset))
        terrain[body] = dict(mesh=target["mesh"], template=target["walk"], clips={})
        audit[body] = {}
        for name, entry in index.items():
            raw = read(source / (name+".json"))
            authored = entry["turn"]
            count = entry["frames"]
            times = np.linspace(0., raw["duration_seconds"], count)
            if hashlib.sha256((source/entry["path"]).read_bytes()).hexdigest() != entry["sha"]:
                raise ValueError(f"Changed source {name}")
            with np.load(results/name/(body+".npz")) as pose, np.load(results/name/"source.npz") as xyz:
                if str(pose["source"]) != entry["sha"] or len(pose["qpos"]) != count:
                    raise ValueError("Mismatched canonical clip")
                q, metrics = correct_flexion(model, pose["qpos"], xyz, rig, retain_height=name in events)
            # Read local rest transforms from the template. Do not inherit its
            # authored root height, heading, stride or previous IK posture.
            basis = dict(target["reference"])
            basis[pelvis] = [0., 0., float(q[0, 2]*100.), *basis[pelvis][3:]]
            tracks, yaw = compile_tracks(model, q, dict(target, walk_entry=basis), pelvis, shoulders,
                                         turns_in_place=authored)
            if authored:
                action = readback["actions"][name]
                if abs(yaw[-1] + action["measured_yaw"]) > 25.:
                    raise ValueError(f"Turn angle mismatch {name}, {body}, {yaw[-1]}")
                curves = source_footplants(action)
            else:
                curves = {key: np.interp(times, values["time"], values["values"]).tolist()
                          for key, values in raw.get("footplants", {}).items()}
            poses = component_poses(tracks, target["parents"], count)
            metrics["compiled"] = np.rad2deg(np.array([
                flexion([poses[spec[side][role]][0] for role in JOINTS]) for side in SIDES]).T).tolist()
            metrics["yaw"] = float(yaw[-1])
            audit[body][name] = metrics
            packet = dict(source=raw["asset"], fps=1./times[1], frames=count, fitted_yaw_deg=float(yaw[-1]),
                          tracks=tracks, footplants=curves, loop=name not in events and not authored)
            destination = turns[body]["actions"] if authored else terrain[body]["clips"]
            destination[name] = packet
        paths = {k: f"{stem}/Clips/{k}.{k}" for k in terrain[body]["clips"]}
        native_spec = spec
        for k, event in events.items():
            native_spec, action = support_action(rig, target, event, terrain[body]["clips"][k],
                                                 read(source / (k + ".json"))["component"])
            paths[k] = dict(animation=paths[k], action=action)
        native = f"{stem}/Native"
        dump(output/(body+".json"), dict(native_spec, destination=native, **paths))
        bindings[body] = dict(mesh=target["mesh"], walk=walk,
                              profile=f"{root}/Navigation/{body}/DA_Navigation.DA_Navigation",
                              catalog=f"{native}/DA_TerrainCatalog.DA_TerrainCatalog",
                              anim=f"{native}/ABP_Terrain.ABP_Terrain_C")
        print(body, "walk mean degrees", {k: np.round(np.mean(v, axis=0),1)
                                        for k,v in audit[body]["walk"].items() if k!="yaw"}, flush=True)
    for name, obj in (("tracks", terrain), ("turn_tracks", turns), ("audit", audit), ("bindings", bindings)):
        dump(output/(name+".json"), obj)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "results", "readback", "rigs", "vault", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--asset-root", required=True)
    args = parser.parse_args()
    compile_bank(args.source, args.results, read(args.readback), read(args.rigs),
                 {"vault": read(args.vault)}, args.asset_root.rstrip("/"), args.output)


if __name__ == "__main__":
    main()
