"""Opt-in source-contact playback; legacy carry_grasp_v1 stays unchanged.

Bringing-carry can opt in only after the task adapter has verified its
unchanged original object geometry. Other existing callers retain their policy.
"""
from pathlib import Path
import json
import hashlib
import os
import shutil

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


POLICY = "interaction_grasp_v2"



def source_contact_profile(source):
    """Derive source-only per-hand timing without changing any native animation.

    This is evidence preparation, not task calibration or engine acceptance.
    Bringing-carry execution still requires verified original-object geometry.
    """
    source=Path(source).resolve()
    manifest=json.loads((source/'g1_replay.json').read_text(encoding='utf-8'))
    report=json.loads((source.parent/'conversion.json').read_text(encoding='utf-8'))
    candidate=source.parent/'contact_candidates.npz'
    with np.load(candidate,allow_pickle=False) as data:
        field = 'inference_flags' if 'inference_flags' in data else 'flags'
        flags = np.asarray(data[field], dtype=float)
        method = str(data['inference_method']) if field == 'inference_flags' else 'Original geometry-derived per-hand contact flags'
    if flags.shape!=(int(manifest['frames']),2) or not np.isfinite(flags).all() or np.any((flags<0)|(flags>1)):
        raise ValueError('Original per-hand contact evidence does not match this source timeline')
    if not manifest.get('skeletal_replay'):
        raise ValueError('Import the source native animation assets before profiling')
    weights=gaussian_filter1d(flags,.1*float(manifest['fps']),axis=0,mode='nearest')
    weights[weights>=.999]=1.;weights[weights<=.001]=0.
    if not np.any(weights>=.99):raise ValueError('No observed original full hand contact')
    return dict(skeletal_replay=dict(manifest['skeletal_replay']),weights=weights.tolist(),
        provenance=dict(motion_id=report['metadata']['motion_id'],source=str(candidate),
            sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
            method=method+'; 0.1 second timing regularization',
            animation_regularization='None: unchanged source native assets, root, legs, wrists and fingers'))

def locomotion_profile(source, *, skeletal_assets=None):
    """Choose gait from original root travel relative to authored root orientation."""
    source=Path(source);manifest=json.loads((source/'g1_replay.json').read_text(encoding="utf-8"))
    start,end=map(int,manifest['hoi_nav_phases']['carry'])
    with np.load(source.parent/'smplx_fitted.npz') as data:
        delta=data['trans'][end-1]-data['trans'][start]
        forward=Rotation.from_rotvec(data['root_orient'][start:end]).apply(np.tile([0,0,1],(end-start,1))).mean(0)
    if np.linalg.norm(delta[:2])<.2:raise ValueError('No reusable original root travel for locomotion')
    angle=float((np.degrees(np.arctan2(delta[1],delta[0])-np.arctan2(forward[1],forward[0]))+180)%360-180)
    directions={'walk_forward':0.,'walk_left':90.,'walk_backward':180.,'walk_right':-90.}
    clip=min(directions,key=lambda name:abs((angle-directions[name]+180)%360-180))
    assets = manifest["skeletal_replay"] if skeletal_assets is None else skeletal_assets
    profile = dict(clip=clip, blend_seconds=.35, original_root_travel_relative_degrees=angle,
                   facing_relative_travel_yaw_degrees=-directions[clip],
                   authority="original SMPL-X root translation and global orientation")
    for role in ("source", "target"):
        catalog = assets.get(role, {}).get("animation_assets", {})
        if clip in catalog:
            profile[f"{role}_asset"] = catalog[clip]
    return profile


def profiled_gait_assets(profile, role, humanoid_config):
    """Resolve the visible rig's directed gait before starting playback."""
    assets = {track: profile.get(f"{track}_asset", "") for track in ("source", "target")}
    clip = profile.get("clip")
    if not assets[role] and clip:
        assets[role] = getattr(humanoid_config, "animation_assets", {}).get(clip, "")
    if not isinstance(assets[role], str) or not assets[role].strip():
        raise ValueError(f"No gait animation for the active {role} track ({clip or 'unspecified direction'})")
    return assets["source"], assets["target"]


def validate_profile(manifest):
    weights = np.asarray(manifest.get("interaction_contact_weights"), dtype=float)
    if weights.shape != (int(manifest["frames"]), 2) or not np.isfinite(weights).all():
        raise ValueError("interaction_grasp_v2 needs finite per-hand source contact weights")
    if np.any(weights < 0) or np.any(weights > 1) or not np.any(weights >= .99):
        raise ValueError("invalid or unobservable interaction grasp")
    motion = manifest.get("interaction_contact_provenance", {}).get("motion_id", "")
    if not motion or (motion.startswith("Bringing-carry_") and manifest.get('native_object_geometry_preserved') is not True):
        raise ValueError("Bringing-carry needs the explicit verified original-object profile; legacy defaults remain unchanged")
    return weights


def prepare_profiled_replay(source, output, *, skeletal_assets=None, lower_body_strategy="locomotion"):
    """Clone one converted replay and attach real per-hand timing; import assets first."""
    source, output = Path(source), Path(output)
    manifest = json.loads((source / "g1_replay.json").read_text())
    report = json.loads((source.parent / "conversion.json").read_text())
    candidate = source.parent / "contact_candidates.npz"
    with np.load(candidate) as data:
        flags = np.asarray(data["flags"], dtype=float)
    if flags.shape != (manifest["frames"], 2):
        raise ValueError("source contact labels and animation timeline differ")
    weights = gaussian_filter1d(flags, .1 * float(manifest["fps"]), axis=0, mode="nearest")
    weights[weights >= .999] = 1.; weights[weights <= .001] = 0.
    manifest.update(task_hand_pose_policy=POLICY,
        interaction_contact_weights=weights.tolist(),
        interaction_contact_provenance={"motion_id":report["metadata"]["motion_id"],
            "source":str(candidate.resolve()),"method":"geometry-derived source contacts; per hand; 0.1s regularization"})
    if skeletal_assets is not None:
        manifest["skeletal_replay"] = dict(skeletal_assets)
    if lower_body_strategy not in ('authored','locomotion'):
        raise ValueError('lower_body_strategy must be authored or locomotion')
    manifest['interaction_lower_body_strategy']=lower_body_strategy
    manifest['interaction_locomotion'] = (
        locomotion_profile(source, skeletal_assets=manifest["skeletal_replay"])
        if lower_body_strategy == "locomotion" else {})
    validate_profile(manifest)
    output.mkdir(parents=True, exist_ok=False)
    for path in source.iterdir():
        if not path.is_file() or path.name == "g1_replay.json":continue
        try:os.link(path, output / path.name)
        except OSError:shutil.copy2(path, output / path.name)
    (output / "g1_replay.json").write_text(json.dumps(manifest, separators=(",", ":")))
    return output


def contact_metrics(trace, manifest, *, prefix, tolerance_cm=.1):
    """Require real fixed material points whenever the original hand fully grasps."""
    report = dict(available=False, passed=False, tolerance_cm=tolerance_cm, hands={})
    try:
        weights = validate_profile(manifest)
        samples = np.asarray([row["source_frame"] for row in trace])
        for col, side in enumerate(("left", "right")):
            required = np.flatnonzero(np.interp(samples, np.arange(len(weights)), weights[:,col]) >= .99)
            def value(row, suffix):
                return row.get(side+suffix, row.get(prefix+"_"+side+suffix))
            hand = dict(frames=len(required), maximum_closure_error_cm=0., required=bool(len(required)))
            if not len(required):
                hand["passed"] = all((value(row,"_hand_contact_alpha") or 0.) <= .001 for row in trace)
            else:
                rows = [trace[i] for i in required]
                if not all(value(row,"_grasp_closure_active") and value(row,"_grasp_closure_measurement")=="skinned_material_vertex" for row in rows):
                    raise ValueError(f"missing actual material measurements: {side}")
                poses=np.asarray([row["object_pose_cm_quat_xyzw"] for row in rows])
                contact=np.asarray([value(row,"_grasp_closure_contact_world") for row in rows])
                anchors=np.asarray([row[prefix+"_"+side+"_object_anchor_local"] for row in rows])
                if not all(np.isfinite(v).all() for v in (poses,contact,anchors)):raise ValueError("nonfinite grasp geometry")
                local=Rotation.from_quat(poses[:,3:]).inv().apply(contact-poses[:,:3]);error=local-anchors
                maximum=float(np.linalg.norm(error,axis=1).max())
                drift=float(np.linalg.norm(error-error[0],axis=1).max())
                anchor_change=float(np.linalg.norm(anchors-anchors[0],axis=1).max())
                hand.update(maximum_closure_error_cm=maximum,maximum_material_drift_cm=drift,
                            anchor_change_cm=anchor_change,passed=bool(maximum<=tolerance_cm and drift<=tolerance_cm and anchor_change<1.e-6))
            report["hands"][side]=hand
        report.update(available=True,passed=bool(report["hands"] and all(h["passed"] for h in report["hands"].values())))
    except (KeyError,TypeError,ValueError) as error:report["error"]=str(error)
    return report


def motion_metrics(trace, *, prefix):
    """Check all rendered frames, including acquisition/release and free hands."""
    result=dict(available=False,passed=False,hands={},max_flexion_step_degrees=10.,max_rotation_step_degrees=15.)
    try:
        for side in ("left","right"):
            poses={joint:np.asarray([row[prefix+"_"+side+"_"+joint] for row in trace]) for joint in ("shoulder","elbow","wrist")}
            if not all(np.isfinite(v).all() and v.shape==(len(trace),7) for v in poses.values()):raise ValueError("invalid actual arm poses")
            a=poses["elbow"][:,:3]-poses["shoulder"][:,:3];b=poses["wrist"][:,:3]-poses["elbow"][:,:3]
            flex=np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i",a,b)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)),-1,1)))
            steps={}
            for joint,pose in poses.items():
                r=Rotation.from_quat(pose[:,3:]);steps[joint]=float(np.degrees((r[:-1].inv()*r[1:]).magnitude()).max())
            translation=float(max(row[prefix+"_anatomical_translation_change_cm"] for row in trace))
            bend=float(np.abs(np.diff(flex)).max())
            result["hands"][side]=dict(maximum_flexion_step_degrees=bend,rotation_steps_degrees=steps,
                maximum_anatomical_translation_change_cm=translation,
                passed=bool(bend<=10.+1.e-6 and max(steps.values())<=15. and translation<.001))
        body = {}
        for joint in ("head", "pelvis", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"):
            poses = np.asarray([row[prefix+"_"+joint] for row in trace])
            if poses.shape != (len(trace), 7) or not np.isfinite(poses).all():
                raise ValueError("missing final body joint poses: "+joint)
            rotation = Rotation.from_quat(poses[:,3:])
            steps = np.degrees((rotation[:-1].inv()*rotation[1:]).magnitude())
            body[joint] = dict(maximum_rotation_step_degrees=float(steps.max()), frame=int(steps.argmax())+1,
                passed=bool(steps.max()<=20.+1.e-6))
        result["body"] = body
        result.update(available=True,passed=all(h["passed"] for h in result["hands"].values())
            and all(j["passed"] for j in body.values()))
    except (KeyError,ValueError,TypeError) as error:result["error"]=str(error)
    return result
