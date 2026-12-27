"""Independent checks of final recorded HOI geometry, never planned substitutes."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from moveanyx.replay.tracks import replay_object_indices


def ankle_motion_metrics(trace, *, prefix):
    """Locate jumps introduced between the input pose and the displayed pose."""
    report = {}
    for index, side in enumerate(("left", "right")):
        key = f"{prefix}_{side}_ankle"
        peaks = {}
        for previous, current in zip(trace, trace[1:]):
            if current["frame"] != previous["frame"] + 1:
                continue
            before, after = previous.get(key), current.get(key)
            if before is None or after is None:
                continue
            step = np.subtract(after[:3], before[:3])
            measurements = {"displayed": float(np.linalg.norm(step))}
            raw_before = previous.get("uncorrected_carry_ankles_cm")
            raw_after = current.get("uncorrected_carry_ankles_cm")
            if raw_before is not None and raw_after is not None:
                input_step = np.subtract(raw_after[index], raw_before[index])
                measurements["before_grounding"] = float(np.linalg.norm(input_step))
                measurements["correction_change"] = float(np.linalg.norm(step - input_step))
            for kind, distance in measurements.items():
                if np.isfinite(distance) and (kind not in peaks or distance > peaks[kind]["cm"]):
                    peaks[kind] = {"cm": distance, "frame": current["frame"]}
        if peaks:
            report[side] = peaks
    return report


def backend_authored_pose_metrics(trace, *, angular_tolerance_degrees=0.1, position_tolerance_cm=1.e-5):
    """Require real backend pose measurements; missing data never passes."""
    report = dict(required=True, available=False, passed=False,
                  role='authored animation fidelity; contact geometry remains diagnostic')
    angular, positional, kinds = [], [], set()
    try:
        if not trace:
            raise ValueError('empty pose trace')
        for row in trace:
            audit = row['authored_pose_fidelity']
            kind = audit['kind']
            kinds.add(kind)
            if kind in {'g1_joint_angles', 'named_joint_angles'}:
                expected = np.asarray(audit['expected_joint_radians'], float)
                actual = np.asarray(audit['actual_joint_radians'], float)
                names = audit.get('joint_names')
                if names is None and kind == 'g1_joint_angles':
                    count = 29  # old receipts predate named joint lists
                elif (isinstance(names, (list, tuple)) and names
                      and all(isinstance(name, str) and name.strip() for name in names)
                      and len(set(names)) == len(names)):
                    count = len(names)
                else:
                    raise ValueError('incomplete joint-name readback')
                if (expected.shape != (count,) or actual.shape != expected.shape
                        or (kind == "g1_joint_angles" and count != 29)):
                    raise ValueError('incomplete authored joint readback')
                value = float(np.degrees(np.max(np.abs(actual-expected))))
                angular.append(value)
            elif kind == 'smplx_mesh_vertices':
                vertex_count = int(audit['vertices'])
                expected_count = audit.get('expected_vertices')
                if ((expected_count is not None and (vertex_count != expected_count or vertex_count < 3))
                        or (expected_count is None and vertex_count < 1000)):
                    raise ValueError('incomplete SMPL-X mesh measurement')
                value = float(audit['maximum_local_position_error_cm'])
                positional.append(value)
            else:
                raise ValueError('unsupported authored pose measurement')
            if not np.isfinite(value) or value < 0:
                raise ValueError('invalid authored pose error')
        angle, position = max(angular, default=0.), max(positional, default=0.)
        return dict(report, available=True,
                    passed=angle <= angular_tolerance_degrees and position <= position_tolerance_cm,
                    frames=len(trace), representations=sorted(kinds),
                    maximum_joint_error_degrees=angle, maximum_mesh_error_cm=position)
    except (KeyError, TypeError, ValueError) as error:
        return dict(report, error=str(error))


def grounded_object_metrics(trace, manifest, role, ground_height_cm, *, tolerance_cm=3.0):
    """Check every actual transformed mesh vertex against the support plane."""
    report = {"available": False, "passed": False, "tolerance_cm": tolerance_cm,
              "source": "actual_object_pose_and_task_mesh_vertices"}
    try:
        parts = manifest["target_meshes"]
        meshes = [parts[index] for index in replay_object_indices(manifest) if parts[index].get("role") == role]
        if len(meshes) != 1 or not trace:
            raise ValueError('missing unique task prop geometry or actual trace')
        vertices = np.asarray(meshes[0]['vertices'], dtype=float)
        poses = np.asarray([s['object_pose_cm_quat_xyzw'] for s in trace], dtype=float)
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
                or poses.shape != (len(trace),7)
                or not np.isfinite(vertices).all() or not np.isfinite(poses).all()):
            raise ValueError('invalid actual prop poses/geometry')
        if not all(s.get('grounded_object_interaction') is True for s in trace):
            raise ValueError('runtime did not confirm grounded object ownership')
        rotations = Rotation.from_quat(poses[:,3:]).as_matrix()
        bottom = (np.einsum('tij,vj->tvi', rotations, vertices)[:,:,2].min(axis=1)
                  + poses[:,2])
        gaps = bottom-float(ground_height_cm)
        worst = int(np.abs(gaps).argmax())
    except (KeyError, ValueError, TypeError) as error:
        return {**report, 'error': str(error)}
    return {**report, 'available': True, 'passed': bool(np.abs(gaps).max() <= tolerance_cm),
            'minimum_gap_cm': float(gaps.min()), 'maximum_gap_cm': float(gaps.max()),
            'worst_frame': worst, 'frames': len(trace)}


def authored_hand_pose_metrics(trace, *, prefix="source", tolerance_degrees=.1, verify_wrist=True,
                               finger_tolerance_degrees=None):
    """Audit authored fingers and report wrist deviation during surface fitting."""
    report = {"available": False, "passed": False, "tolerance_degrees": tolerance_degrees,
              "authored_wrist_required": verify_wrist,
              "frames": len(trace), "hands": {}}
    if finger_tolerance_degrees is None:
        finger_tolerance_degrees = tolerance_degrees
    report["finger_tolerance_degrees"] = finger_tolerance_degrees
    try:
        modes = ("position_only_authored_hand_v1", "authored_animation_v1")
        if not verify_wrist:
            modes += ("task_surface_patch_v1","task_surface_patch_v2")
        if not trace or any(row.get("ground_palm_contact_mode") not in modes
                            for row in trace):
            raise ValueError("missing original-pose position-only runtime mode")
        for side in ("left", "right"):
            key = f"{prefix}_{side}_authored_hand_"
            audit = [row["authored_hand_pose_audit"] for row in trace]
            expected = np.asarray([row[key+"expected_xyzw"] for row in audit], dtype=float)
            actual = np.asarray([row[key+"actual_xyzw"] for row in audit], dtype=float)
            fingers = np.asarray([row[key+"finger_error_degrees"] for row in audit], dtype=float)
            if (expected.shape != (len(trace), 4) or actual.shape != expected.shape
                    or not all(np.isfinite(v).all() for v in (expected, actual, fingers))):
                raise ValueError(f"invalid original hand pose telemetry: {side}")
            wrist = np.degrees((Rotation.from_quat(expected).inv()*Rotation.from_quat(actual)).magnitude())
            step = np.degrees((Rotation.from_quat(actual[:-1]).inv()*Rotation.from_quat(actual[1:])).magnitude()) if len(actual)>1 else np.zeros(1)
            report["hands"][side] = {
                "maximum_wrist_error_degrees": float(wrist.max()),
                "maximum_wrist_step_degrees": float(step.max()),
                "maximum_finger_error_degrees": float(fingers.max()),
                "passed": bool(fingers.max() <= finger_tolerance_degrees
                               and (not verify_wrist or wrist.max() <= tolerance_degrees)),
            }
    except (KeyError, ValueError, TypeError) as error:
        return {**report, "error": str(error)}
    return {**report, "available": True, "passed": all(h["passed"] for h in report["hands"].values())}


def authored_upper_body_metrics(trace, *, prefix="source", tolerance_degrees=.1,
                                translation_tolerance_cm=1.e-5):
    """Compare every upper-body joint with this sample's original animation."""
    report = {"available": False, "passed": False, "frames": len(trace),
              "tolerance_degrees": tolerance_degrees,
              "translation_tolerance_cm": translation_tolerance_cm}
    try:
        if not trace:
            raise ValueError("missing original upper-body trace")
        required = ({"spine1", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                     "left_wrist", "right_wrist", "left_index1", "right_index1"}
                    if prefix == "source" else
                    {"torso_link", "left_shoulder_pitch_link", "right_shoulder_pitch_link",
                     "left_elbow_link", "right_elbow_link", "left_wrist_yaw_link", "right_wrist_yaw_link",
                     "left_hand_index_0_link", "right_hand_index_0_link"})
        per_frame = []
        max_translation = max_scale = 0.
        names = None
        for row in trace:
            if (row.get("task_hand_pose_policy") != "authored_animation_v1"
                    or row.get("task_object_hand_driven") is not False):
                raise ValueError("runtime did not confirm original-animation task policy")
            audit = row["authored_upper_body_audit"]
            if audit.get("reference") != "sampled_animation_before_task_adaptation":
                raise ValueError("upper-body reference is not the sampled original animation")
            bones = audit["bone_names"]
            if not required.issubset(bones) or len(set(bones)) != len(bones):
                raise ValueError("missing arm/torso/finger bones in original-pose audit")
            if names is not None and names != bones:
                raise ValueError("upper-body skeleton changed between frames")
            names = bones
            expected = np.asarray(audit["expected_local_quaternions_xyzw"], dtype=float)
            actual = np.asarray(audit["actual_local_quaternions_xyzw"], dtype=float)
            translation = float(audit["maximum_translation_error_cm"])
            scale = float(audit["maximum_scale_error"])
            if (expected.shape != (len(bones),4) or actual.shape != expected.shape
                    or not all(np.isfinite(v).all() for v in (expected, actual))
                    or not np.isfinite([translation, scale]).all() or min(translation, scale)<0.):
                raise ValueError("invalid original upper-body pose telemetry")
            error = np.degrees((Rotation.from_quat(expected).inv()*Rotation.from_quat(actual)).magnitude())
            per_frame.append(float(error.max()))
            max_translation = max(max_translation, translation)
            max_scale = max(max_scale, scale)
        report.update(available=True, bone_count=len(names),
                      maximum_rotation_error_degrees=max(per_frame),
                      maximum_translation_error_cm=max_translation, maximum_scale_error=max_scale,
                      per_frame_maximum_rotation_error_degrees=per_frame)
        report["passed"] = bool(max(per_frame)<=tolerance_degrees
            and max_translation<=translation_tolerance_cm and max_scale<=1.e-6)
    except (KeyError, ValueError, TypeError) as error:
        report["error"] = str(error)
    return report


def source_hand_pose_metrics(trace, *, prefix="target", tolerance_degrees=.1):
    """Compare actual semantic palms with the native source target at each full grasp frame."""
    report = {"available": False, "passed": False, "tolerance_degrees": tolerance_degrees, "hands": {}}
    try:
        for side in ("left", "right"):
            rows = [s for s in trace if s.get(f"{side}_grasp_closure_active") is True]
            if not rows or any(s.get(f"{prefix}_hand_orientation_mode") != "source_semantic_per_frame" for s in rows):
                raise ValueError(f"missing per-frame source mode for {side}")
            def poses(key):
                values = np.asarray([s[key] for s in rows], dtype=float)
                if values.shape != (len(rows), 7) or not np.isfinite(values).all():
                    raise ValueError(f"invalid {key}")
                return Rotation.from_quat(values[:, 3:])
            actual = poses("object_pose_cm_quat_xyzw").inv()*poses(f"{prefix}_{side}_palm_frame")
            expected = poses(f"{prefix}_{side}_source_grip_frame")
            errors = np.degrees((expected.inv()*actual).magnitude())
            report["hands"][side] = {"frames": len(rows), "maximum_error_degrees": float(errors.max()),
                                     "passed": bool(errors.max() <= tolerance_degrees)}
    except (KeyError, ValueError, TypeError) as error:
        return {**report, "error": str(error)}
    report.update(available=True, passed=all(h["passed"] for h in report["hands"].values()))
    return report


def rigid_carry_metrics(trace, progress, *, prefix="target", tolerance_cm=.1, preserve_wrist_articulation=False):
    report = {"available": False, "passed": False, "tolerance_cm": tolerance_cm,
              "rotation_tolerance_degrees": .5, "hands": {}}
    source_pose = any(s.get(f"{prefix}_hand_orientation_mode") == "source_semantic_per_frame" for s in trace)
    report["orientation_criterion"] = ("authored_wrist_articulation" if preserve_wrist_articulation
        else "source_semantic_per_frame" if source_pose else "constant_wrist_in_object")
    if source_pose:
        report["source_hand_pose"] = source_hand_pose_metrics(trace, prefix=prefix)
    progress = np.asarray(progress, dtype=float)
    if progress.shape != (len(trace),) or not np.isfinite(progress).all():
        return {**report, "error": "trace/progress mismatch"}
    indices = np.flatnonzero((progress > 0.) & (progress < 1.))
    report["carry_frames"] = len(indices)
    if not len(indices):
        return {**report, "error": "no moving carry frames"}
    samples = [trace[i] for i in indices]
    try:
        objects = np.asarray([s["object_pose_cm_quat_xyzw"] for s in samples], dtype=float)
        if objects.shape != (len(samples), 7) or not np.isfinite(objects).all():
            raise ValueError("invalid actual object poses")
        rotations = Rotation.from_quat(objects[:, 3:])
        for side in ("left", "right"):
            if not all(s.get(f"{side}_grasp_closure_active") is True for s in samples):
                raise ValueError(f"{side} hand loses its grasp during carry")
            if not all(s.get(f"{side}_grasp_closure_measurement") == "skinned_material_vertex" for s in samples):
                raise ValueError(f"{side} contact is not an actual skinned material measurement")
            contact = np.asarray([s[f"{side}_grasp_closure_contact_world"] for s in samples], dtype=float)
            anchor = np.asarray([s[f"{prefix}_{side}_object_anchor_local"] for s in samples], dtype=float)
            wrist = np.asarray([s[f"{prefix}_{side}_wrist"] for s in samples], dtype=float)
            if (contact.shape != (len(samples), 3) or anchor.shape != contact.shape
                    or wrist.shape != (len(samples), 7)
                    or not all(np.isfinite(a).all() for a in (contact, anchor, wrist))):
                raise ValueError(f"invalid {side} final contact geometry")
            relative = rotations.inv().apply(contact-objects[:, :3])
            closure = np.linalg.norm(relative-anchor, axis=1)
            drift = np.linalg.norm(relative-relative[0], axis=1)
            anchor_drift = np.linalg.norm(anchor-anchor[0], axis=1)
            orientation = rotations.inv()*Rotation.from_quat(wrist[:, 3:])
            angle = np.degrees((orientation[0].inv()*orientation).magnitude())
            report["hands"][side] = {
                "maximum_closure_error_cm": float(closure.max()),
                "worst_closure_frame": int(indices[closure.argmax()]),
                "maximum_relative_contact_drift_cm": float(drift.max()),
                "maximum_anchor_drift_cm": float(anchor_drift.max()),
                "maximum_relative_wrist_rotation_degrees": float(angle.max()),
                "passed": bool(closure.max() <= tolerance_cm and drift.max() <= tolerance_cm
                               and anchor_drift.max() <= 1e-4
                               and (preserve_wrist_articulation or (report["source_hand_pose"]["passed"] if source_pose else angle.max() <= .5))),
            }
    except (KeyError, ValueError, TypeError) as error:
        return {**report, "error": str(error)}
    report.update(available=True, passed=all(h["passed"] for h in report["hands"].values()))
    return report


def object_endpoint_metrics(trace, manifest, role, start_cm, goal_cm, *, tolerance_cm=.1):
    report = {"available": False, "passed": False, "tolerance_cm": tolerance_cm,
              "source": "actual_object_pose_and_local_geometry_centre"}
    try:
        matches = [m for m in manifest["target_meshes"] if m.get("role") == role]
        if len(matches) != 1 or not trace:
            raise ValueError("missing unique object geometry or actual trace")
        vertices = np.asarray(matches[0]["vertices"], dtype=float)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all():
            raise ValueError("invalid object vertices")
        poses = np.asarray([trace[i]["object_pose_cm_quat_xyzw"] for i in (0, -1)], dtype=float)
        if poses.shape != (2, 7) or not np.isfinite(poses).all():
            raise ValueError("invalid actual endpoint poses")
        center = .5*(vertices.min(axis=0)+vertices.max(axis=0))
        actual = poses[:, :3]+Rotation.from_quat(poses[:, 3:]).apply(np.repeat(center[None], 2, axis=0))
        expected = np.asarray([start_cm, goal_cm], dtype=float)
        if expected.shape != (2, 3) or not np.isfinite(expected).all():
            raise ValueError("invalid requested endpoints")
        errors = np.linalg.norm(actual-expected, axis=1)
    except (KeyError, ValueError, TypeError) as error:
        return {**report, "error": str(error)}
    return {**report, "available": True, "passed": bool(errors.max() <= tolerance_cm),
            "actual_start_cm": actual[0].tolist(), "actual_goal_cm": actual[1].tolist(),
            "start_error_cm": float(errors[0]), "final_error_cm": float(errors[1])}


def full_grasp_metrics(trace, *, prefix="target", tolerance_cm=.1, object_part=None):
    """Check real material points throughout full pickup/carry/place contact."""
    report = {"available": False, "passed": False, "tolerance_cm": tolerance_cm, "hands": {}}
    try:
        surface = None
        if object_part is not None:
            from moveanyx.contact.object_surface import TriangleSurface
            surface = TriangleSurface(object_part["vertices"], np.asarray(object_part["triangles"]).reshape(-1, 3))
        for side in ("left", "right"):
            indices = [i for i, s in enumerate(trace) if s.get(f"{side}_grasp_closure_active") is True]
            if not indices:
                raise ValueError(f"no measured full grasp for {side}")
            rows = [trace[i] for i in indices]
            if not all(s.get(f"{side}_grasp_closure_measurement") == "skinned_material_vertex" for s in rows):
                raise ValueError(f"{side} requires actual skinned material measurements")
            objects = np.asarray([s["object_pose_cm_quat_xyzw"] for s in rows], dtype=float)
            local = np.asarray([s[f"{prefix}_{side}_object_anchor_local"] for s in rows], dtype=float)
            contact = np.asarray([s[f"{side}_grasp_closure_contact_world"] for s in rows], dtype=float)
            if (objects.shape != (len(rows), 7) or local.shape != (len(rows), 3)
                    or contact.shape != local.shape
                    or not all(np.isfinite(a).all() for a in (objects, local, contact))):
                raise ValueError(f"invalid {side} full grasp geometry")
            rotation = Rotation.from_quat(objects[:, 3:])
            expected = objects[:, :3]+rotation.apply(local)
            errors = np.linalg.norm(contact-expected, axis=1)
            report["hands"][side] = {"frames": len(rows), "maximum_closure_error_cm": float(errors.max()),
                                      "worst_frame": indices[errors.argmax()],
                                      "passed": bool(errors.max() <= tolerance_cm)}
            if surface is not None:
                distances = surface.nearest(rotation.inv().apply(contact - objects[:, :3]))["distance"]
                report["hands"][side]["target_mesh_distance"] = {
                    "maximum_unsigned_distance_cm": float(distances.max()),
                    "worst_frame": indices[distances.argmax()],
                }
    except (KeyError, ValueError, TypeError) as error:
        return {**report, "error": str(error)}
    report.update(available=True, passed=all(h["passed"] for h in report["hands"].values()))
    return report


def hand_contact_verdict(full_grasp, error_available, blended_error_cm):
    """Select one consistent contact criterion for alignment and final status."""
    if full_grasp.get("required"):
        hands = full_grasp.get("hands", {})
        maximum = max((h["maximum_closure_error_cm"] for h in hands.values()), default=None)
        return {"source": "full_grasp_skinned_material_geometry",
                "tolerance_cm": full_grasp.get("tolerance_cm", .1),
                "maximum_error_cm": maximum,
                "passed": bool(full_grasp.get("available") and full_grasp.get("passed"))}
    return {"source": "legacy_blended_ik_residual", "tolerance_cm": 2.,
            "maximum_error_cm": blended_error_cm if error_available else None,
            "passed": bool(not error_available or blended_error_cm <= 2.)}


def calibrated_camera_pose(packed_pose, first_pose, binding, view):
    """Predict the camera from the exported install and measured bone transforms."""
    expected = np.array(packed_pose, dtype=float, copy=True)
    if 'anchor_actor' not in binding:
        return expected
    anchor = np.asarray(binding['anchor_actor'], dtype=float)
    if view == 'first_person':
        expected[:3] = anchor[:3]
    elif 'bind_anchor_actor' in binding:
        initial = np.asarray(binding['bind_anchor_actor'], dtype=float)
        bind_rotation = Rotation.from_quat(initial[3:7])
        rotation = Rotation.from_quat(anchor[3:7])
        local = bind_rotation.inv().apply(first_pose[:3] - initial[:3]) / initial[7:10]
        expected[:3] = anchor[:3] + rotation.apply(anchor[7:10] * local)
        expected[3:] = (rotation * bind_rotation.inv() * Rotation.from_quat(first_pose[3:])).as_quat()
    return expected


def body_follow_mount_pose(bone_world, actor_location_cm, actor_yaw_degrees, *, embodiment):
    """Fixed bone calibration, retaining all pitch/roll/yaw in actor space."""
    from scipy.spatial.transform import Rotation
    bone = np.asarray(bone_world, dtype=float)
    if bone.shape != (7,) or not np.isfinite(bone).all():
        raise ValueError("body-follow mount needs a finite final bone pose")
    bases = {"smplx": ([0,0,1], [-1,0,0], [0,-1,0]),
             "g1": ([0,-1,0], [0,0,1], [-1,0,0])}
    if embodiment not in bases:
        raise ValueError("unsupported body-follow camera skeleton")
    actor = Rotation.from_euler("z", actor_yaw_degrees, degrees=True)
    calibration = Rotation.from_matrix(np.column_stack(bases[embodiment]))
    rotation = actor.inv() * Rotation.from_quat(bone[3:]) * calibration
    return np.r_[actor.inv().apply(bone[:3] - np.asarray(actor_location_cm)), rotation.as_quat()]


def grounded_hand_surface_metrics(trace, *, prefix, penetration_tolerance_cm=.1, contact_tolerance_cm=.5):
    """Measure all rendered hand vertices; point-only closure cannot pass this gate.

    The runtime audits the displayed prop's oriented box, matching current
    cuboid push/pull tasks. This is not a concave-mesh collision certificate.
    Contact requires a surface point near the prop during full engagement;
    nonpenetration applies to approach and release as well.
    """
    report = {"required": True, "available": False, "passed": False,
              "source": "final_skinned_hand_vertices_vs_displayed_object_box",
              "penetration_tolerance_cm": penetration_tolerance_cm,
              "contact_tolerance_cm": contact_tolerance_cm, "hands": {}}
    try:
        if not trace:
            raise ValueError("missing actual surface trace")
        for side in ("left", "right"):
            key = f"{prefix}_{side}_hand_surface"
            values = []
            for row in trace:
                audit = row.get("hand_surface_audit", {})
                if (audit.get(key + "_available") is not True
                        or audit.get(key + "_geometry") != "displayed_object_oriented_box"
                        or audit.get(key + "_vertex_count", 0) <= 0):
                    raise ValueError(f"missing full {side} hand surface geometry")
                values.append(float(audit[key + "_min_signed_distance_cm"]))
            distances = np.asarray(values)
            if not np.isfinite(distances).all():
                raise ValueError(f"invalid {side} hand distances")
            active = np.array([r.get(f"{side}_hand_contact_alpha", 0.) >= .99 for r in trace])
            if not active.any():
                raise ValueError(f"no full engagement samples for {side}")
            penetration = max(0., float(-distances.min()))
            separation = max(0., float(distances[active].max()))
            worst = int(distances.argmin())
            regions = {}
            for region in ("thumb","palm_core","other_hand"):
                samples = [row["hand_surface_audit"][key+f"_{region}_min_signed_cm"] for row in trace
                           if key+f"_{region}_min_signed_cm" in row["hand_surface_audit"]]
                if samples:
                    regions[region] = float(min(samples))
            report["hands"][side] = {
                "measured_frames": len(trace), "full_contact_frames": int(active.sum()),
                "maximum_penetration_cm": penetration,
                "worst_penetration_frame": worst,
                "worst_region": trace[worst]["hand_surface_audit"].get(key+"_worst_region"),
                "region_min_signed_cm": regions,
                "maximum_contact_gap_cm": separation,
                "passed": penetration <= penetration_tolerance_cm and separation <= contact_tolerance_cm,
            }
    except (KeyError, ValueError, TypeError) as error:
        return {**report, "error": str(error)}
    report.update(available=True, passed=all(x["passed"] for x in report["hands"].values()))
    return report


def grounded_palm_patch_metrics(trace, manifest, *, prefix, interaction,
                                contact_tolerance_cm=.5, minimum_area_cm2=2.,
                                maximum_normal_error_degrees=25., require_load_geometry=True):
    """Require distributed palmar skin contact; fingertips cannot satisfy this.

    Raw final skinned material landmarks are transformed into the actual box
    frame. Contact area is the convex hull of near-face palm landmarks, not a
    count of densely tessellated vertices or a requested/IK contact point.
    """
    from scipy.spatial import ConvexHull, QhullError
    report = {"required": True, "available": False, "passed": False,
              "source": "final_skinned_palmar_patch", "hands": {},
              "minimum_area_cm2": minimum_area_cm2,
              "contact_tolerance_cm": contact_tolerance_cm,
              "maximum_normal_error_degrees": maximum_normal_error_degrees}
    try:
        role = "source_object" if prefix == "source" else "target_object"
        parts = manifest["target_meshes"]
        matches = [parts[index] for index in replay_object_indices(manifest) if parts[index].get("role") == role]
        if len(matches) != 1:
            raise ValueError("Palm patch evaluation requires one task prop")
        vertices = np.asarray(matches[0]["vertices"])
        lower, upper = vertices.min(axis=0), vertices.max(axis=0)
        center, half = (lower+upper)/2, (upper-lower)/2
        poses = np.asarray([r["object_pose_cm_quat_xyzw"] for r in trace], dtype=float)
        travel = poses[-1,:3]-poses[0,:3]
        travel /= max(np.linalg.norm(travel), 1.e-9)
        normals = {}
        for side in ("left", "right"):
            areas, angles, rows, clearance, thumb_gaps, ids_seen = [], [], [], [], [], None
            key = f"{prefix}_{side}_palm_patch"
            for index, row in enumerate(trace):
                audit = row.get("palm_contact_audit", {})
                if row.get("ground_palm_contact_mode") not in (
                        "task_surface_patch_v1", "task_surface_patch_v2", "position_only_authored_hand_v1"):
                    raise ValueError("missing task palm mode")
                points = np.asarray(audit[key+"_vertices_world"], dtype=float)
                normal = np.asarray(audit[key+"_normal_world"], dtype=float)
                ids = audit[key+"_vertex_indices"]
                if (points.shape != (len(ids),3) or len(ids)<4 or not np.isfinite(points).all()
                        or normal.shape != (3,) or not np.isfinite(normal).all()):
                    raise ValueError("invalid actual palm geometry")
                if ids_seen is None: ids_seen = ids
                if ids != ids_seen: raise ValueError("palm material landmarks changed during replay")
                if row.get(f"{side}_hand_contact_alpha",0.) < .99: continue
                pose = poses[index]; rotation = Rotation.from_quat(pose[3:])
                local = rotation.inv().apply(points-pose[:3])-center
                axis, sign = int(audit[key+"_face_axis"]), float(audit[key+"_face_sign"])
                if axis not in (0,1,2) or sign not in (-1.,1.): raise ValueError("invalid contact face")
                outward = np.eye(3)[axis]*sign
                world_normal = rotation.apply(outward)
                normals[side,index] = world_normal
                tangent = [a for a in range(3) if a != axis]
                gaps = sign*local[:,axis]-half[axis]
                near = ((gaps >= -.1) & (gaps <= contact_tolerance_cm)
                        & (np.abs(local[:,tangent]) <= half[tangent]+.01).all(axis=1))
                area = 0.
                if near.sum() >= 3:
                    try: area = float(ConvexHull(local[near][:,tangent]).volume)
                    except QhullError: pass
                angle = float(np.degrees(np.arccos(np.clip(
                    np.dot(normal/max(np.linalg.norm(normal),1.e-9),-world_normal),-1.,1.))))
                surface_audit = row.get("hand_surface_audit", {})
                signed = surface_audit.get(f"{prefix}_{side}_hand_surface_min_signed_distance_cm",0.)
                clearance.append(signed >= -.1)
                thumb_gaps.append(surface_audit.get(f"{prefix}_{side}_hand_surface_thumb_min_signed_cm",np.nan))
                areas.append(area);angles.append(angle);rows.append(index)
            if not rows: raise ValueError("no complete contact phase")
            ok = np.array(areas)>=minimum_area_cm2
            ok &= np.array(angles)<=maximum_normal_error_degrees
            pad_only_count = int(ok.sum())
            thumb_gaps = np.asarray(thumb_gaps)
            thumb_only_count = int((~ok & (thumb_gaps >= -.1) & (thumb_gaps <= contact_tolerance_cm)).sum())
            ok &= clearance
            report["hands"][side] = {"full_contact_frames": len(rows),
                "minimum_contact_area_cm2": float(min(areas)),
                "maximum_normal_error_degrees": float(max(angles)),
                "failed_frames": [i for i,good in zip(rows,ok) if not good],
                "areas_cm2": areas, "area_and_normal_passed_frames": pad_only_count,
                "thumb_near_without_palm_frames": thumb_only_count if np.isfinite(thumb_gaps).any() else None,
                "passed": bool(ok.all())}
        force_ok = []
        for index in range(len(trace)):
            if ("left",index) not in normals or ("right",index) not in normals: continue
            left,right = normals['left',index],normals['right',index]
            if interaction == "push":
                force_ok.append(np.dot(left,right)>.8 and np.dot(-(left+right)/2,travel)>.5)
            elif interaction == "pull": force_ok.append(np.dot(left,right)<-.8)
            else: raise ValueError("unsupported grounded interaction")
        report["force_geometry_passed"] = bool(force_ok and all(force_ok))
    except (KeyError, ValueError, TypeError, StopIteration) as error:
        return {**report, "error": str(error)}
    report.update(available=True, passed=bool((not require_load_geometry or report['force_geometry_passed'])
        and all(h['passed'] for h in report['hands'].values())))
    return report


def _grasp_closure_metrics(trace: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Audit final wrist/object material points, independently of pose fitting."""
    available = False
    counts = {"left": 0, "right": 0}
    maximum = 0.0
    maximum_frame = -1
    invalid = 0
    for frame, sample in enumerate(trace):
        for side in counts:
            active = sample.get(f"{side}_grasp_closure_active")
            available |= active is not None
            if not active:
                continue
            counts[side] += 1
            error = sample.get(f"{side}_grasp_closure_error_cm")
            if error is None or not math.isfinite(float(error)) or float(error) < 0:
                invalid += 1
                continue
            if float(error) > maximum:
                maximum, maximum_frame = float(error), frame
    return {"available": available, "active_hand_frames": counts,
            "invalid_samples": invalid, "maximum_error_cm": maximum,
            "maximum_error_frame": maximum_frame,
            "passed": bool(available and all(counts.values())
                           and invalid == 0 and maximum <= 2.0)}


def _object_trace_metrics(trace: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize sampled object motion and key grasp/latch frame indices."""
    valid: list[tuple[int, np.ndarray, np.ndarray]] = []
    authored_frames: list[int] = []
    acquired_frames: list[int] = []
    grip_frames: list[float] = []
    held_positions: list[np.ndarray] = []
    for item in trace:
        frame = int(item.get("frame", -1))
        pose = item.get("object_pose_cm_quat_xyzw")
        if pose is not None:
            value = np.asarray(pose, dtype=float).reshape(-1)
            if value.size == 7 and np.isfinite(value).all():
                valid.append((frame, value[:3], value[3:]))
                grip_alpha = float(item.get(
                    "temporal_grip_alpha",
                    item.get("object_hand_drive_alpha", 0.0),
                ))
                if grip_alpha >= 0.99:
                    held_positions.append(value[:3])
        if item.get("authored_object_motion_active"):
            authored_frames.append(frame)
        if item.get("hand_drive_acquired"):
            acquired_frames.append(frame)
        if item.get("source_grip_contact_started"):
            sample = float(item.get("source_grip_contact_sample", -1.0))
            if sample >= 0:
                grip_frames.append(sample)

    translation_path_cm = 0.0
    angular_path_degrees = 0.0
    height_min_cm: float | None = None
    height_max_cm: float | None = None
    first_object_motion_frame: int | None = None
    previous: tuple[int, np.ndarray, np.ndarray] | None = None
    for current in valid:
        _, position, quat = current
        height_min_cm = float(position[2]) if height_min_cm is None else min(
            height_min_cm, float(position[2]),
        )
        height_max_cm = float(position[2]) if height_max_cm is None else max(
            height_max_cm, float(position[2]),
        )
        if previous is not None:
            frame, previous_position, previous_quat = previous
            translation_step = float(np.linalg.norm(position - previous_position))
            q0_norm = float(np.linalg.norm(previous_quat))
            q1_norm = float(np.linalg.norm(quat))
            if q0_norm > 1e-12 and q1_norm > 1e-12:
                cosine = float(np.clip(
                    abs(np.dot(previous_quat, quat) / (q0_norm * q1_norm)),
                    0.0, 1.0,
                ))
                angle_step = math.degrees(2.0 * math.acos(cosine))
            else:
                angle_step = 0.0
            translation_path_cm += translation_step
            angular_path_degrees += angle_step
            if first_object_motion_frame is None and (
                translation_step > 0.1 or angle_step > 0.1
            ):
                first_object_motion_frame = current[0]
        previous = current

    net_translation_cm = (
        float(np.linalg.norm(valid[-1][1] - valid[0][1])) if len(valid) >= 2 else 0.0
    )
    held = np.asarray(held_positions, dtype=float)
    held_acceleration = np.diff(held, n=2, axis=0) if len(held) >= 3 else np.empty((0, 3))
    held_jerk = np.diff(held, n=3, axis=0) if len(held) >= 4 else np.empty((0, 3))
    acceleration_norm = np.linalg.norm(held_acceleration, axis=1)
    jerk_norm = np.linalg.norm(held_jerk, axis=1)
    return {
        "object_pose_sample_count": len(valid),
        "object_translation_path_cm": translation_path_cm,
        "object_net_translation_cm": net_translation_cm,
        "object_angular_path_degrees": angular_path_degrees,
        "object_height_range_cm": [height_min_cm, height_max_cm],
        "first_object_motion_frame": first_object_motion_frame,
        "authored_motion_start_frame": min(authored_frames) if authored_frames else None,
        "hand_drive_acquired_frame": min(acquired_frames) if acquired_frames else None,
        "source_grip_contact_sample": min(grip_frames) if grip_frames else None,
        "held_pose_sample_count": len(held),
        "held_translation_acceleration_rms_cm_per_frame2": (
            float(np.sqrt(np.mean(np.square(acceleration_norm))))
            if len(acceleration_norm) else 0.0
        ),
        "held_translation_acceleration_max_cm_per_frame2": (
            float(np.max(acceleration_norm)) if len(acceleration_norm) else 0.0
        ),
        "held_translation_jerk_rms_cm_per_frame3": (
            float(np.sqrt(np.mean(np.square(jerk_norm))))
            if len(jerk_norm) else 0.0
        ),
        "held_translation_jerk_max_cm_per_frame3": (
            float(np.max(jerk_norm)) if len(jerk_norm) else 0.0
        ),
    }
