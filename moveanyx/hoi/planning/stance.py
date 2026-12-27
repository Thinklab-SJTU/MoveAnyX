"""Solve interaction stance from the selected embodiment's native replay geometry."""
from __future__ import annotations

import math
import numpy as np


def native_interaction_route(root_centres, pelvis_centres, object_centres,
                             carry_frames, start, goal, route, endpoint_offsets_cm=None):
    """Preserve native endpoint pelvis/object offsets and route-tangent headings.

    All three source tracks are in the same replay frame. Layout offsets cancel
    in pelvis minus object; direction comes only from recorded locomotion.
    Interior waypoints and ground heights remain the caller's path constraints.
    """
    roots, pelvis, objects = (np.asarray(x, dtype=float) for x in
                             (root_centres, pelvis_centres, object_centres))
    path = np.asarray(route, dtype=float).copy()
    if (roots.ndim != 2 or roots.shape[1] != 3 or pelvis.shape != roots.shape
            or objects.shape != roots.shape or path.ndim != 2
            or path.shape[1] != 3 or len(path) < 2
            or not all(np.isfinite(x).all() for x in (roots, pelvis, objects, path))):
        raise ValueError("native stance needs finite matching XYZ tracks and a ground route")
    first, last = map(int, carry_frames)
    if not 0 <= first < last < len(roots):
        raise ValueError("native stance carry interval is outside the replay")
    delta = roots[last, :2]-roots[first, :2]
    if np.linalg.norm(delta) < 1e-6:
        raise ValueError("native stance needs measurable source locomotion")
    source_heading = math.atan2(delta[1], delta[0])

    def rotate(v, angle):
        c, s = math.cos(angle), math.sin(angle)
        return np.array((c*v[0]-s*v[1], s*v[0]+c*v[1]))

    extra = np.zeros((2, 3)) if endpoint_offsets_cm is None else np.asarray(endpoint_offsets_cm, dtype=float)
    if extra.shape != (2, 3) or not np.isfinite(extra).all():
        raise ValueError("endpoint stance corrections must be finite (2, 3)")
    offsets = [rotate((pelvis[i]-objects[i]+extra[j])[:2], -source_heading)
               for j, i in enumerate((0, -1))]
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)

    def heading(vector, lateral):
        distance = np.linalg.norm(vector)
        if distance <= abs(lateral)+1e-6:
            raise ValueError("route waypoint is too close for the native interaction stance")
        return math.atan2(vector[1], vector[0])+math.asin(lateral/distance)

    if len(path) > 2:
        angles = (heading(path[1, :2]-start[:2], -offsets[0][1]),
                  heading(goal[:2]-path[-2, :2], offsets[1][1]))
    else:
        angle = heading(goal[:2]-start[:2], offsets[1][1]-offsets[0][1])
        angles = (angle, angle)
    for index, support, offset, angle in zip((0, -1), (start, goal), offsets, angles):
        path[index, :2] = support[:2]+rotate(offset, angle)
    for vector, angle in ((path[1, :2]-path[0, :2], angles[0]),
                          (path[-1, :2]-path[-2, :2], angles[1])):
        if np.dot(vector, (math.cos(angle), math.sin(angle))) <= 1e-6:
            raise ValueError("route waypoint lies behind the native interaction stance")
    return path


def source_semantic_wrist(source_palm, source_object, target_palm, target_wrist):
    """Transfer each source palm pose; retain its time variation and rig semantics."""
    from scipy.spatial.transform import Rotation as R
    local_palm=R.from_quat(target_wrist).inv()*R.from_quat(target_palm)
    return (R.from_quat(source_object).inv()*R.from_quat(source_palm)*local_palm.inv()).as_quat()


def solve_arm_standoff(samples, object_centres, height_delta_cm, *, max_offset_cm=20.,
                       object_rotations=None, native_half_extent=None, task_half_extent=None,
                       grasp_reference=None, source_object_rotations=None, active_track="target", reference_track="source"):
    """Find a minimal shared base retreat from actual shoulder/elbow/palm geometry.

    A two-link arm reaches a circle of elbow positions. Its best attainable
    forearm direction relative to the native palm gives an orientation cost,
    alongside extension and elbow-fold costs. This is a planning estimate;
    final material contact and wrist angles still require runtime validation.
    """
    objects = np.asarray(object_centres, dtype=float)
    if not samples or not np.isfinite(height_delta_cm):
        raise ValueError("stance solve needs native samples and finite task height")
    ids = np.array([s["frame"] for s in samples], dtype=int)
    pelvis = np.array([s[f"{active_track}_pelvis"][:3] for s in samples])
    away = np.median(pelvis[:, :2] - objects[ids, :2], axis=0)
    norm = np.linalg.norm(away)
    if norm < 1e-6:
        raise ValueError("object/body stand-off direction is undefined")
    away = np.r_[away/norm, 0.]
    arms = []
    measured_targets = {}
    for side in ("left", "right"):
        shoulder, elbow, wrist = [np.array([s[f"{active_track}_{side}_{b}"][:3] for s in samples])
                                   for b in ("shoulder", "elbow", "wrist")]
        upper = np.linalg.norm(elbow-shoulder, axis=1)
        lower = np.linalg.norm(wrist-elbow, axis=1)
        if np.min(np.r_[upper,lower]) < 1e-3:
            raise ValueError("native arm geometry is degenerate")
        material_key = f"{active_track}_{side}_material_grasp"
        captured = [sample.get(material_key, {}).get("grounded_wrist_actor_cm") for sample in samples]
        targets = wrist + [0,0,height_delta_cm]
        native_lower = (wrist-elbow)/lower[:,None]
        measured_targets[side] = all(point is not None for point in captured)
        if measured_targets[side]:
            targets = np.asarray(captured, dtype=float) + [0, 0, height_delta_cm]
        elif object_rotations is not None:
            from scipy.spatial.transform import Rotation
            rotation = Rotation.from_quat(np.asarray(object_rotations)[ids])
            old_half, new_half = np.asarray(native_half_extent), np.asarray(task_half_extent)
            if old_half.shape != (3,) or new_half.shape != (3,) or np.any(old_half <= 0) or np.any(new_half <= 0):
                raise ValueError("object extents must be positive XYZ half sizes")
            if grasp_reference is not None:
                reference_frame = grasp_reference["frame"]
                reference_object_rotation = Rotation.from_quat(object_rotations[reference_frame])
                reference_wrist = np.asarray(grasp_reference[f"{active_track}_{side}_wrist"])
                local = reference_object_rotation.inv().apply(reference_wrist[:3]-objects[reference_frame])
                local = np.broadcast_to(local,(len(ids),3)).copy()
                original_palm = reference_object_rotation.inv()*Rotation.from_quat(reference_wrist[3:7])
                if source_object_rotations is not None:
                    source_objects=Rotation.from_quat(np.asarray(source_object_rotations)[ids])
                    captured_palm=Rotation.from_quat(source_semantic_wrist(
                        [s[f"{reference_track}_{side}_palm_rotation"] for s in samples], source_objects.as_quat(),
                        [s[f"{active_track}_{side}_palm_rotation"] for s in samples],
                        [s[f"{active_track}_{side}_wrist"][3:7] for s in samples]))
                    source_lower=np.array([np.asarray(s[f"{reference_track}_{side}_wrist"][:3])-np.asarray(s[f"{reference_track}_{side}_elbow"][:3]) for s in samples])
                    source_lower/=np.linalg.norm(source_lower,axis=1)[:,None]
                    native_lower=(rotation*source_objects.inv()).apply(source_lower)
                else:
                    captured_palm=original_palm
                    native_palm = Rotation.from_quat([s[f"{active_track}_{side}_wrist"][3:7] for s in samples])
                    native_lower = (rotation*captured_palm*native_palm.inv()).apply(native_lower)
                targets = objects[ids]+rotation.apply(local)+[0,0,height_delta_cm]
            surface = np.clip(local if grasp_reference is not None else rotation.inv().apply(wrist-objects[ids]), -old_half, old_half)
            face_source = local if grasp_reference is not None else rotation.inv().apply(wrist-objects[ids])
            faces = np.argmax(np.abs(face_source)/old_half, axis=1)
            surface[np.arange(len(ids)), faces] = np.where(face_source[np.arange(len(ids)),faces]>=0,1.,-1.)*old_half[faces]
            correction=surface*(new_half/old_half-1.)
            if grasp_reference is not None:
                # Rotate the contact lever with the calibrated grip; otherwise
                # planning still assumes the old downward wrist offset.
                lever=surface-local
                correction+=lever-(captured_palm*original_palm.inv()).apply(lever)
            targets += rotation.apply(correction)
        other = "right" if side=="left" else "left"
        outward = shoulder-np.array([s[f"{active_track}_{other}_shoulder"][:3] for s in samples])
        arms.append((shoulder, targets, upper, lower, native_lower, outward))
    def evaluate(distance):
        penalties=[]; bends=[]; wrist_errors=[]; deficits=[]
        for shoulder,target,u,l,native_lower,outward in arms:
            vector = target-shoulder-away*distance
            d = np.maximum(np.linalg.norm(vector,axis=1), 1e-6)
            bend = np.degrees(np.arccos(np.clip((d*d-u*u-l*l)/(2*u*l), -1.,1.)))
            cone = np.arccos(np.clip((d*d+l*l-u*u)/(2*d*l), -1.,1.))
            native_cone = np.arccos(np.clip(np.sum(vector/d[:,None]*native_lower,axis=1),-1.,1.))
            wrist_error = np.degrees(np.abs(cone-native_cone))
            # Match the runtime elbow hemisphere, otherwise the theoretical
            # minimum secretly requires an elbow passing through the torso.
            aim = vector/d[:,None]
            out = outward-aim*np.sum(outward*aim,axis=1)[:,None]
            out_length = np.linalg.norm(out,axis=1)
            valid = out_length>1e-6
            out /= np.maximum(out_length,1e-6)[:,None]
            pole = -native_lower+aim*np.sum(native_lower*aim,axis=1)[:,None]
            pole /= np.maximum(np.linalg.norm(pole,axis=1),1e-6)[:,None]
            alignment = np.sum(pole*out,axis=1)
            tangent = pole-out*alignment[:,None]
            tangent /= np.maximum(np.linalg.norm(tangent,axis=1),1e-6)[:,None]
            constrained = tangent+.25*out
            constrained /= np.maximum(np.linalg.norm(constrained,axis=1),1e-6)[:,None]
            pole = np.where((alignment<.2)[:,None],constrained,pole)
            along = (u*u-l*l+d*d)/(2*d)
            radius = np.sqrt(np.maximum(u*u-along*along,0.))
            solved_lower = vector-aim*along[:,None]-pole*radius[:,None]
            solved_lower /= np.maximum(np.linalg.norm(solved_lower,axis=1),1e-6)[:,None]
            constrained_error = np.degrees(np.arccos(np.clip(np.sum(solved_lower*native_lower,axis=1),-1.,1.)))
            wrist_error = np.where(valid,constrained_error,wrist_error)
            deficit = np.maximum(d-(u+l)*.985,0.)
            penalty = 100*deficit**2 + (np.maximum(bend-120.,0.)/4.)**2 
            penalty += (np.maximum(wrist_error-30.,0.)/3.)**2
            penalties.extend(penalty); bends.extend(bend); wrist_errors.extend(wrist_error); deficits.extend(deficit)
        return {"cost": float(np.mean(penalties)+np.max(penalties)+.015*distance**2),
                "max_reach_deficit_cm": float(max(deficits)),
                "max_elbow_bend_degrees": float(max(bends)),
                "max_extra_wrist_bend_degrees": float(max(wrist_errors))}
    # A low/high support can require approaching rather than retreating. Keep
    # this in the planned stance, never in a per-frame root-reach fallback.
    candidates=np.arange(-10.,max_offset_cm+.25,.5)
    costs=[evaluate(float(d)) for d in candidates]
    best=int(np.argmin([c["cost"] for c in costs]));distance=float(candidates[best])
    return away*distance, {"retreat_cm":distance, "direction_native":away.tolist(),
        "height_delta_cm":float(height_delta_cm), "frames":ids.tolist(),
        "grasp_reference_frame":None if grasp_reference is None else grasp_reference["frame"],
        "before":evaluate(0.), "after":costs[best], "measured_material_targets": measured_targets,
        "scope":"native_arm_planning_estimate"}


def authored_object_motion_window(poses):
    """Use the source prop's motion onset/stop, matching replay noise thresholds."""
    from scipy.spatial.transform import Rotation
    poses=np.asarray(poses,dtype=float)
    translation=np.linalg.norm(np.diff(poses[:,:3],axis=0),axis=1)
    rotations=Rotation.from_quat(poses[:,3:7])
    angular=np.degrees((rotations[:-1].inv()*rotations[1:]).magnitude())
    moving=(translation>.05)|(angular>.10)
    strong=(translation>.5)|(angular>1.)
    starts=np.flatnonzero(strong | (moving & np.r_[moving[1:],False]))+1
    stops=np.flatnonzero(moving)+1
    if not len(starts) or not len(stops):
        raise ValueError("source object has no detectable grasp/lift motion")
    return int(starts[0]),int(stops[-1])
