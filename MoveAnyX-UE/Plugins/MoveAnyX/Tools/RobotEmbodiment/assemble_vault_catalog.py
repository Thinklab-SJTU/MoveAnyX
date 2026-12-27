"""Build vault collision samples from the target clip and calibrated contact surfaces."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from retarget_locomotion_turns import model_to_ue, read, ue_heading
from locomotion_support import foot_points


SIDES = ("left", "right")


def vector(values):
    return dict(zip("xyz", map(float, values), strict=True))


def quaternion(rotation):
    return dict(zip("xyzw", map(float, rotation.as_quat()), strict=True))


def component_poses(tracks, parents, frames):
    poses = {"None": (np.zeros((frames, 3)), Rotation.identity(frames), np.ones((frames, 3)))}
    for bone, values in tracks.items():
        keys = np.asarray(values)
        translation, rotation, scale = poses[parents[bone]]
        poses[bone] = (translation + rotation.apply(scale * keys[:, :3]),
                       rotation * Rotation.from_quat(keys[:, 3:7]), scale * keys[:, 7:])
    return poses


def target_action(source, target, clip, rig):
    spec = rig["catalog"]
    left, right = (spec[side]["shoulder"] for side in SIDES)
    yaw = ue_heading(target["reference"], left, right)
    clip_to_vault = Rotation.from_euler("z", np.pi / 2. - yaw)
    model_to_mesh = model_to_ue(yaw)
    frame_count = clip["frames"]
    times = np.arange(frame_count) / clip["fps"]
    if abs(times[-1] - source["duration_seconds"]) > .001:
        raise ValueError("Target clip changed the authored vault clock")
    poses = component_poses(clip["tracks"], target["parents"], frame_count)
    model = mj.MjModel.from_xml_path(rig["mjcf"])
    bind = mj.MjData(model)
    mj.mj_forward(model, bind)

    def local_geometry(bone, link, point):
        owner = model.body(link).id
        pivot = model.body(bone).id
        to_local = Rotation.from_quat(target["reference"][bone][3:]).inv()
        geometry = bind.xmat[owner].reshape(3, 3)
        offset = bind.xpos[owner] + geometry @ point - bind.xpos[pivot]
        return to_local.apply(100. * model_to_mesh @ offset)

    def local_normal(bone, link, normal):
        owner = model.body(link).id
        mesh_normal = model_to_mesh @ (bind.xmat[owner].reshape(3, 3) @ normal)
        return Rotation.from_quat(target["reference"][bone][3:]).inv().apply(mesh_normal)

    def canonical_position(bone, offset=None):
        position, rotation, scale = poses[bone]
        if offset is not None:
            position = position + rotation.apply(offset)
        return clip_to_vault.apply(position - initial_xy)

    pelvis = poses[spec["pelvis"]][0]
    initial_xy = pelvis[0].copy()
    initial_xy[2] = 0.
    # Scale the collision envelopes to the target anatomy. Keep the authored
    # task trajectory in scene centimetres for every target, then let native
    # preflight fit that trajectory to the measured obstacle and landing.
    leg_lengths = []
    for side in SIDES:
        p, q, r = (poses[spec[side][role]][0][0] for role in ("hip", "knee", "ankle"))
        leg_lengths.append(np.linalg.norm(p-q) + np.linalg.norm(q-r))
    scale = np.mean(leg_lengths) / source["pelvis_height_cm"]
    travel_source = np.asarray(source["travel_cm_y_forward"])
    phase = times / times[-1]
    clock = np.linspace(0., 1., len(travel_source))
    travel = np.column_stack([np.interp(phase, clock, values) for values in travel_source.T])

    bones, radii, body = [], [], []
    def sample(bone, radius, local=None):
        index = len(bones)
        bones.append(bone)
        radii.append(float(radius))
        body.append(canonical_position(bone, local) + travel)
        return index

    pelvis_index = sample(spec["pelvis"], 12. * scale)
    torso = sample(rig["torso"], 13. * scale)
    head = sample(rig["head"], 10. * scale)
    sweeps = [(pelvis_index, torso), (torso, head)]
    soles, legs, arms, hands, wrist_rotations = [], [], [], [], []
    for side, phases in zip(SIDES, source["hand_phases_seconds"], strict=True):
        leg = spec[side]
        hip, knee, ankle = (sample(leg[role], radius * scale)
                            for role, radius in (("hip", 7.), ("knee", 6.), ("ankle", 3.)))
        sweeps.extend(((hip, knee), (knee, ankle)))
        ankle_name = leg["ankle"]
        foot_samples = []
        for position, radius in foot_points(model, rig, side):
            offset = local_geometry(ankle_name, ankle_name, position)
            foot_samples.append(sample(ankle_name, 100. * radius, offset))
        soles.extend(foot_samples)
        legs.append(dict(chain=vector((hip, knee, ankle)), footSamples=foot_samples))

        wrist = leg["wrist"]
        arm = [sample(leg[role], radius * scale)
               for role, radius in (("shoulder", 6.), ("elbow", 4.), ("wrist", 2.))]
        arms.append(vector(arm))
        pad = rig["palms"][side]
        point = local_geometry(wrist, pad["link"], np.asarray(pad["position_m"]))
        normal = local_normal(wrist, pad["link"], np.asarray(pad["normal"]))
        normal /= np.linalg.norm(normal)
        palm = sample(wrist, 0., point)
        rotation = clip_to_vault * poses[wrist][1]
        wrist_rotations.append(rotation)
        index = int(np.argmin(np.abs(times - (phases["plant"] + phases["release"]) * .5)))
        surface_normal = rotation[index].apply(normal)
        align, _ = Rotation.align_vectors([np.array([0., 0., -1.])], [surface_normal])
        planted = align * rotation[index]
        hands.append({**phases, "wrist": vector(body[arm[-1]][index]), "rotation": quaternion(planted),
                      "palmOffset": vector(point), "palmNormal": vector(normal), "contactSamples": [palm]})

    packet = [dict(travel=vector(travel[i]), body=[vector(p[i]) for p in body],
                   handRotations=[quaternion(q[i]) for q in wrist_rotations]) for i in range(frame_count)]
    # The source clip's calibrated support plane is the reference for
    # obstacle-height adaptation. The uncorrected wrist need not be on it.
    return dict(name=source["name"], duration=float(times[-1]), referenceHeight=source["reference_height_cm"],
                pelvisHeight=float(pelvis[0, 2]), hands=hands, poses=packet, bodyBones=bones, bodyRadii=radii,
                soleSamples=soles, legs=legs, armChains=arms, bodySweeps=[dict(x=i, y=j) for i, j in sweeps])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--readback", type=Path, required=True)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--rigs", type=Path, required=True)
    parser.add_argument("--asset-root", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, readback, retargets, rigs = map(read, (args.source, args.readback, args.tracks, args.rigs))
    for identity, rig in rigs.items():
        motion = retargets[identity]["clips"]["vault"]
        motion["loop"] = False
        action = target_action(source, readback["targets"][identity], motion, rig)
        stem = args.asset_root.rstrip("/") + "/" + identity
        spec = {**rig["catalog"], "destination": f"{stem}/Native",
                "vault": dict(animation=f"{stem}/Clips/vault.vault", action=action)}
        with (args.output / f"{identity}.json").open("x", encoding="utf-8") as file:
            json.dump(spec, file, separators=(",", ":"), allow_nan=False)
    with (args.output / "tracks.json").open("x", encoding="utf-8") as file:
        json.dump(retargets, file, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    main()
