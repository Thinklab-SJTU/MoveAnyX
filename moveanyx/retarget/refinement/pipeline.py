"""Native contact retargeting, shared between normal playback and evaluation.

Source geometry is metric, right-handed, z-up. Native bone and object packets
are in centimetres with Y reflected. Only the configured display offset is
added to the two world-space channels. Floating joint coordinates stay metric.
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..hiphi.hiphi_pipeline import sha256
from .observations import frozen_contacts, measure, phased
from .profiles import load_profile
from .tracks import human_tracks, joint_tracks


def _arrays(file):
    with np.load(file, allow_pickle=False) as data:
        return dict(data)


def _save(path, packet):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as output:
        np.savez_compressed(output, **packet)


def object_track(position, quaternion, offset):
    track = np.ones((len(position), 10))
    track[:, :3] = position * np.array([100., -100., 100.]) + offset
    reflect = np.diag([1., -1., 1.])
    track[:, 3:7] = Rotation.from_matrix(
        reflect @ Rotation.from_quat(quaternion).as_matrix() @ reflect).as_quat()
    return track


def _packet(tracks, objects, **drivers):
    frame = np.arange(len(objects))
    return dict(tracks, objects=objects, source_frames=frame, blend_frames=frame,
                blend_alpha=np.zeros(len(frame)), fps=np.asarray(30.), **drivers)


def _finish(root, profile, source, obs, packet, scale):
    """Refine a native projection once, preserving both sides of the comparison."""
    before = root / "projection" / "poses.npz"
    if profile.config["kind"] != "configured":
        _save(before, packet)
    flags = obs["inference_flags"]
    anchors = obs["object_local_points"]
    for value in packet.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    if profile.config["kind"] == "human":
        from ..hand_fit import load_skins
        from .human import refine

        skins = load_skins(profile.path("binding"), packet["names"])
        result, details = refine(packet, source, flags, anchors, scale=scale,
                                 skins=skins, sole=_arrays(profile.path("sole")))
    else:
        from .robot import refine

        resources = (before.parent / "resources.json" if profile.config["kind"] == "configured"
                     else profile.path("resources"))
        result, details = refine(
            packet, source, anchors, flags, scale=scale, resources=resources,
            profile=profile.path("profile"), body_coefficients=profile.path("body_coefficients"),
            hand_coefficients=profile.path("hand_coefficients"))
    if not np.array_equal(result["objects"], packet["objects"]):
        raise ValueError("Contact refinement moved the requested object")
    after = root / "contact" / "poses.npz"
    _save(after, result)
    receipt = dict(target=profile.name, frames=len(flags), geometry_scale=scale,
                   display_offset_cm=profile.config["offset"], phases=source["phase_boundaries"],
                   projection_sha256=sha256(before), poses_sha256=sha256(after),
                   contacts_sha256=sha256(root / "contact_candidates.npz"),
                   profiles_sha256=sha256(profile.root / "profiles.json"),
                   stages=list(details))
    if "qpos" in result:
        if profile.config["kind"] == "joint":
            names = packet["dof_names"]
        else:
            names = json.loads(profile.path("profile").read_bytes())["joint_groups"]["body"]
        if len(names) != result["qpos"].shape[1] - 7:
            raise ValueError("Joint order and driver count disagree")
        receipt["dof_names"] = list(names)
    for name, value in (("refinement.json", receipt), ("stages.json", details)):
        with (root / name).open("x", encoding="utf-8") as output:
            json.dump(value, output, indent=2, default=lambda x: x.tolist(), allow_nan=False)
    return result


def finish_joint(root, profile, source, obs, projected, objects, scale):
    """Bind the named floating-root projection to the calibrated skeleton."""
    from ..hiphi.hiphi_replay import ordered_qpos

    names = json.loads(profile.path("profile").read_bytes())["joint_groups"]["body"]
    q = ordered_qpos(projected, names)
    tracks = joint_tracks(q, names, profile.path("binding"), profile.path("xml"),
                          profile.path("reference"), np.asarray(profile.config["offset"]))
    result = _finish(root, profile, source, obs, _packet(tracks, objects, qpos=q, dof_names=np.asarray(names)), scale)
    return result, list(names)


def _joint(root, fit, model, report, source, position, scale, profile):
    from ..hiphi.hiphi_pipeline import project

    body, fitted, parameters = fitted_body(fit, model)
    names = source["joint_names"].tolist()
    _, projected, obs = project(
        root, report, body, fitted, parameters, source["positions"], names, source["object_pos"],
        source["object_quat_xyzw"], source["object_vertices"], source["object_faces"],
        report["metadata"], explicit_target=(position, scale), profile=profile)
    np.testing.assert_allclose(projected["object_pos"], position, atol=1e-7, rtol=0)
    np.testing.assert_allclose(projected["object_rot"], source["object_quat_xyzw"][:, [3, 0, 1, 2]],
                               atol=1e-7, rtol=0)
    return projected, obs


def solve_prepared(fit, model, target, output, *, assets=None, phase_boundaries=None,
                   position=None, scale=1.):
    """Solve one target from a verified, freshly prepared adapter directory."""
    root = Path(output)
    fit = Path(fit)
    profile = load_profile(target, assets)
    cfg = profile.config
    report = json.loads((fit / "conversion.json").read_bytes())
    if not report.get("source_adaptation_passed") or "fit_reused" in report:
        raise ValueError("Expected a successful fresh source fit")
    for file in ("smplx_fitted.npz", "source_vertices.npy", "fit_errors.npz"):
        if sha256(fit / file) != report["fit_artifact_sha256"][file]:
            raise ValueError(f"Source fit changed: {file}")
    if sha256(Path(model)) != report["model_sha256"]:
        raise ValueError("Source fit belongs to a different SMPL-X model")
    source = _arrays(fit / "source_sampled.npz")
    positions = source["object_pos"]
    if position is None:
        position = positions
    position = np.asarray(position, dtype=float)
    if position.shape != positions.shape or not np.isfinite(position).all():
        raise ValueError("Expected a finite target position for every source frame")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Object scale must be positive and finite")
    objects = object_track(position, source["object_quat_xyzw"], cfg["offset"])
    root.mkdir(parents=True, exist_ok=False)
    if cfg["kind"] == "joint":
        projected, obs = _joint(root, fit, model, report, source, position, scale, profile)
        source = phased(source, obs, phase_boundaries)
        return finish_joint(root, profile, source, obs, projected, objects, scale)[0]
    obs = measure(source["positions"], source["joint_names"].tolist(), positions,
                  source["object_quat_xyzw"], source["object_vertices"], source["object_faces"],
                  source["time_seconds"])
    _save(root / "contact_candidates.npz", obs)
    source = phased(source, obs, phase_boundaries)
    human = profile if cfg["kind"] == "human" else load_profile("smplx", assets)
    tracks = human_tracks(fit, human.path("binding"), human.path("template"),
                          np.asarray(human.config["offset"]))
    if cfg["kind"] == "human":
        packet = _packet(tracks, objects)
    elif cfg["kind"] == "configured":
        from .projection import configured, nominal

        inputs = dict(urdf=profile.path("urdf"), profile=profile.path("profile"))
        motion = nominal(fit / "smplx_fitted.npz", model=model, **inputs,
                         ik_config=profile.path("ik_config"), kinematics=cfg["kinematics"],
                         calibration=cfg.get("calibration"), solver=cfg["solver"])
        packet = configured(motion, source, **inputs, binding=profile.path("binding"),
                            flags=obs["flags"], contacts=frozen_contacts(source, obs["flags"]),
                            skeleton=tracks, objects=objects, scale=scale, output=root / "projection")
    else:
        raise ValueError(f"Unsupported profile kind: {cfg['kind']}")
    return _finish(root, profile, source, obs, packet, scale)


def fitted_body(fit, model):
    import smplx
    import torch
    from ..hiphi.hiphi_fit import validate_cached_vertices

    parameters = _arrays(fit / "smplx_fitted.npz")
    mesh = np.load(fit / "source_vertices.npy", allow_pickle=False)
    count = len(mesh)
    body = smplx.create(str(model), "smplx", gender="neutral", use_pca=False,
                        flat_hand_mean=True, ext="npz", num_betas=10)
    with torch.no_grad():
        fitted = body(betas=torch.tensor(parameters["betas"]).reshape(1, -1),
                      global_orient=torch.tensor(parameters["root_orient"]),
                      body_pose=torch.tensor(parameters["pose_body"]),
                      transl=torch.tensor(parameters["trans"]),
                      left_hand_pose=torch.tensor(parameters["left_hand_pose"]),
                      right_hand_pose=torch.tensor(parameters["right_hand_pose"]),
                      jaw_pose=torch.zeros(count, 3), leye_pose=torch.zeros(count, 3),
                      reye_pose=torch.zeros(count, 3),
                      expression=torch.zeros(count, body.num_expression_coeffs), return_full_pose=True)
    validate_cached_vertices(mesh, fitted.vertices.numpy())
    return body, fitted, parameters
