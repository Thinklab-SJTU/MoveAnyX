"""Ground paired skeletal replay using the selected track's mechanical model."""
import json

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from moveanyx.contact.grounded_transport_support import GroundedTransportSupport
from moveanyx.motion.profiled_kinematics import ProfiledKinematics


def _read(value):
    result = value if isinstance(value, dict) else json.loads(value)
    if result.get("error"):
        raise ValueError(result["error"])
    return result


class _Leg:
    def __init__(self, rig, foot):
        self.names = []
        axes, bind, limits = [], [], []
        drivers = set()
        for bone in foot["chain"]:
            name = bone["name"]
            if name.casefold() not in rig:
                raise ValueError(f"Mechanical model does not describe replay leg bone {name!r}")
            model, idx = rig[name.casefold()]
            ops = model.operations[idx]
            if not ops:
                continue
            if len(ops) != 1:
                raise ValueError(f"Multiple joints on the same leg link are unsupported: {name}")
            driver, scale, kind, axis, anchor = ops[0]
            if kind != "hinge" or abs(scale) < 1e-9 or np.linalg.norm(anchor) > 1e-6:
                raise ValueError(f"Expected a revolute joint at the leg link origin: {name}")
            if driver in drivers:
                raise ValueError(f"Coupled leg joints require a shared driver: {model.joints[driver]}")
            drivers.add(driver)
            # FK packets use (x,-y,z). For an axial vector the reflection
            # also changes the rotation sign. Then express it in the FBX bind.
            axis_world = (model.rest[idx,:3,:3] @ axis) * [-1., 1., -1.]
            axes.append(Rotation.from_quat(bone["bind_xyzw"]).inv().apply(axis_world))
            limits.append(np.sort(scale * (model.limits[driver] - model.reference_angles[driver])))
            bind.append(bone["local_bind_xyzw"])
            self.names.append(name)
        if not self.names:
            raise ValueError("No mechanical joints on the replay leg")
        self.axes = np.asarray(axes)
        self.bind = Rotation.from_quat(bind)
        self.limits = np.array(limits)
        self.foot_surface = np.asarray(foot["foot_surface_cm"])
        self.foot_vertex_indices = foot["foot_surface_vertex_indices"]
        cloud = np.unique(self.foot_surface, axis=0)
        self.hull = cloud
        self.sole_faces = None
        if np.linalg.matrix_rank(cloud-cloud.mean(0)) == 3:
            hull = ConvexHull(cloud)
            triangles = cloud[hull.simplices]
            areas = np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0]),axis=1)
            self.sole_faces = (hull.equations[:,:3], areas)
            self.hull = cloud[hull.vertices]
        self.span = float(np.linalg.norm(np.ptp(self.hull,axis=0)))
        self.reset()

    def reset(self):
        self.previous = np.zeros(len(self.names))
        self.anchor = None
        self.anchor_rotation = None
        self.anchor_heading = None
        self.rolling_vertex = None
        self.rolling_anchor = None
        self.started_rolling = False
        self.release_position = None
        self.release_rotation = None
        self.release_time = 0.
        self.last_ankle = None

    def solve(self, foot, desired_gap, is_locked, dt, read_vertex, *, constrain_swing, heading=None):
        bones = {b["name"]: b for b in foot["chain"]}
        joints = [bones[name] for name in self.names]
        pos = np.array([j["world_cm"] for j in joints] + [foot["chain"][-1]["world_cm"]])
        world_axes = Rotation.from_quat([j["world_xyzw"] for j in joints]).apply(self.axes)
        local = Rotation.from_quat([j["local_xyzw"] for j in joints])
        relative = self.bind.inv() * local
        quat = relative.as_quat(canonical=True)
        angles = 2.*np.arctan2(np.sum(quat[:,:3]*self.axes,axis=1),quat[:,3])
        off_axis = (Rotation.from_rotvec(self.axes*angles[:,None]).inv()*relative).magnitude()
        if max(off_axis) > .025:
            bad = int(np.argmax(off_axis))
            raise ValueError(f"Authored leg joint {self.names[bad]} lies {np.rad2deg(off_axis[bad]):.2f} degrees off its declared axis")
        limits = self.limits - angles[:,None]
        normal = np.asarray(foot["normal"])
        floor = np.asarray(foot["floor_world_cm"])
        sole = np.asarray(foot["sole_world_cm"])
        end = pos[-1]
        raw_gap = float((sole-floor) @ normal)
        target = end.copy()
        target[2] += (desired_gap-raw_gap)/normal[2]
        distal = Rotation.from_quat(foot["chain"][-1]["world_xyzw"])
        desired_ankle_rotation = distal
        self.captured = is_locked and self.anchor is None
        self.started_rolling = False
        if is_locked:
            if self.anchor is None:
                self.anchor = target.copy()
                self.anchor_rotation = distal
                self.anchor_heading = heading
                if heading is not None and self.last_ankle is not None:
                    position, self.anchor_rotation = self.last_ankle
                    self.anchor = position.copy()
                    offsets = self.anchor_rotation.apply(self.foot_surface)
                    self.anchor += normal * (desired_gap - np.min((self.anchor + offsets - floor) @ normal))
                elif self.sole_faces is not None:
                    normals, areas = self.sole_faces
                    alignment = normals @ distal.inv().apply(-normal)
                    score = areas * np.maximum(alignment, 0.) ** 4
                    face = int(np.argmax(score))
                    if score[face] > 0:
                        outward = distal.apply(normals[face])
                        axis = np.cross(outward, -normal)
                        sine = np.linalg.norm(axis)
                        if sine > 1.e-8:
                            roll = Rotation.from_rotvec(axis/sine*np.arctan2(sine,alignment[face]))
                            self.anchor_rotation = roll * distal
                        height = np.min(self.anchor_rotation.apply(self.hull) @ normal)
                        self.anchor[2] += (desired_gap-height-(self.anchor-floor)@normal)/normal[2]
            target = self.anchor
            self.release_position = None
            self.release_rotation = None
        else:
            if self.anchor is not None and self.last_ankle is not None:
                last_position, last_rotation = self.last_ankle
                self.release_position = last_position
                self.release_rotation = last_rotation
                self.release_time = 0.
            self.anchor = None
            self.rolling_vertex = None
            self.rolling_anchor = None
            if self.release_position is not None:
                self.release_time += dt
                fraction = min(self.release_time / .20, 1.)
                blend = fraction * fraction * (3. - 2. * fraction)
                target = (1. - blend) * self.release_position + blend * target
                rotation_step = (self.release_rotation.inv() * distal).as_rotvec()
                desired_ankle_rotation = self.release_rotation * Rotation.from_rotvec(blend * rotation_step)
                if fraction == 1.:
                    self.release_position = None
                    self.release_rotation = None
            if constrain_swing and self.last_ankle is not None:
                # Bound catch-up to the authored pose in terms of sole travel.
                # A pure translation cap misses the toe/heel sweep of a turn.
                last_position, last_rotation = self.last_ankle
                translation = target - last_position
                turn = (last_rotation.inv() * desired_ankle_rotation).as_rotvec()
                radius = np.linalg.norm(self.hull, axis=1).max()
                travel = np.linalg.norm(translation) + radius * np.linalg.norm(turn)
                step = min(1., 12. * self.span * dt / max(travel, 1.e-6))
                target = last_position + step * translation
                desired_ankle_rotation = last_rotation * Rotation.from_rotvec(step * turn)
        hull = distal.apply(self.hull)
        # The public mesh may have articulated toes. Include today's actual
        # lowest material point even when it differs from the first-frame hull.
        hull = np.vstack((hull,sole-end))
        offsets = np.diff(pos,axis=0)
        desired_rotation = (self.anchor_rotation if is_locked else desired_ankle_rotation) * distal.inv()
        turn = 0. if not is_locked or heading is None or self.anchor_heading is None else heading - self.anchor_heading
        if turn:
            desired_rotation = Rotation.from_rotvec(normal * turn) * desired_rotation

        def evaluate(delta):
            increments = Rotation.from_rotvec(world_axes*delta[:,None]).as_matrix()
            orientation = np.eye(3)
            location = pos[0].copy()
            for r,segment in zip(increments, offsets, strict=True):
                orientation = orientation @ r
                location += orientation @ segment
            gap = (location-floor) @ normal + np.min(hull @ (orientation.T @ normal))
            orientation_error = (desired_rotation.inv()*Rotation.from_matrix(orientation)).as_rotvec()
            return location, orientation, gap, orientation_error

        def residual(delta, rolling_lever=None):
            location, orientation, gap, orientation_error = evaluate(delta)
            if rolling_lever is not None:
                # Allow the ankle to roll about an immutable point on the sole.
                # Keep all skinned geometry above the ground plane.
                error = location + orientation @ rolling_lever - self.rolling_anchor
                rotation_cost = orientation_error if heading is not None else Rotation.from_matrix(orientation).as_rotvec()
                return np.r_[50. * error, 250. * min(0., gap - .02),
                    rotation_cost * self.span, .1 * (delta - self.previous)]
            weight = 10. if is_locked else 1.
            return np.r_[weight * (location - target),
                         weight * orientation_error * self.span,
                         5. * weight * min(0., gap - .1),
                         .25 * delta, .5 * (delta - self.previous)]

        moving = limits[:,1] > limits[:,0]+1e-10
        def expand(active):
            full = limits[:,0].copy()
            full[moving] = active
            return full

        if moving.any():
            lower, upper = limits[moving].T
            seed = np.clip(self.previous[moving],lower,upper)
            solution = least_squares(lambda x: residual(expand(x)), seed, bounds=(lower,upper), max_nfev=32)
            if np.linalg.norm(evaluate(expand(solution.x))[0] - target) > .1:
                interior = .5 * (lower + upper)
                other = least_squares(lambda x: residual(expand(x)), interior, bounds=(lower,upper), max_nfev=48)
                if other.cost < solution.cost:
                    solution = other
            result = expand(solution.x)
            location, orientation, _, rotation_error = evaluate(result)
            if is_locked and self.rolling_vertex is None and (
                    abs(turn) > .001 or np.linalg.norm(location-target) > .09 or np.linalg.norm(rotation_error) > np.deg2rad(.09)):
                # A nominally flat foot can switch to a heel/toe edge if
                # its full pose becomes unreachable. Use a vertex already on
                # the captured support plane, favouring the lowest point
                # under today's authored ankle rotation.
                captured_offsets = self.anchor_rotation.apply(self.foot_surface)
                heights = captured_offsets @ normal
                candidates = np.flatnonzero(heights <= heights.min() + .05)
                index = candidates[np.argmin(distal.apply(self.foot_surface[candidates]) @ normal)]
                self.rolling_vertex = self.foot_vertex_indices[index]
                self.rolling_anchor = self.anchor + captured_offsets[index]
                self.started_rolling = True
            if self.rolling_vertex is not None:
                lever = np.asarray(read_vertex(self.rolling_vertex)) - end
                rolling_seed = solution.x if self.started_rolling else seed
                rolling = least_squares(lambda x: residual(expand(x), lever),
                    rolling_seed, bounds=(lower,upper), max_nfev=64)
                result = expand(rolling.x)
            self.previous = result
        else:
            self.previous = expand([])
        solved = local * Rotation.from_rotvec(self.axes*self.previous[:,None])
        return [dict(name=name,local_xyzw=q.tolist()) for name,q in zip(self.names,solved.as_quat(),strict=True)]


class PairedMechanicalGrounding:
    """Apply bounded rotations strictly below the two leg branches."""
    def __init__(self, actor, track, model_path, locking):
        model = ProfiledKinematics(model_path)
        links = {name.casefold():(model,i) for i,name in enumerate(model.names)}
        if len(links) != len(model.names):
            raise ValueError("Model contains ambiguous UE bone names")
        self.track = track
        feet = _read(actor.ReadReplayLegPose(Track=track,bIncludeBindPose=True))["feet"]
        self.legs = [_Leg(links,foot) for foot in feet]
        self.locking = locking
        self.reset()

    def reset(self):
        self.support = GroundedTransportSupport(max(leg.span for leg in self.legs))
        for leg in self.legs:
            leg.reset()

    def apply(self, actor, dt, *, heading=None):
        feet = _read(actor.ReadReplayLegPose(Track=self.track,bIncludeBindPose=False))["feet"]
        if not all(f["floor_hit"] for f in feet):
            self.reset()
            return dict(correction_supported=True,applied=False,foot_lock_accepted=False,
                        rollback_reason="floor_not_observed",feet=[])
        gaps = np.array([(np.asarray(f["sole_world_cm"])-f["floor_world_cm"]) @ f["normal"] for f in feet])
        centres = [f["chain"][-1]["world_cm"][:2] for f in feet]
        handoff = self.support.update(centres,gaps,dt) if self.locking else None
        support = handoff.foot if handoff else None
        packets = []
        def sole_vertex(side, vertex):
            return _read(actor.ReadReplaySoleVertex(Track=self.track, Side=side, Vertex=int(vertex)))["world_cm"]

        for side,(leg,foot) in enumerate(zip(self.legs,feet,strict=True)):
            desired = .15 if side == support else max(.15,gaps[side])
            if handoff and side != support:
                desired = max(desired, gaps[side]-gaps[support], handoff.swing_clearance_cm)
            packets.extend(leg.solve(foot,desired,side==support,dt,lambda vertex: sole_vertex(side,vertex),
                                     constrain_swing=handoff is not None, heading=heading))
        _read(actor.ApplyReplayLegPose(PacketJson=json.dumps(dict(track=self.track,bones=packets))))
        final = _read(actor.ReadReplayLegPose(Track=self.track,bIncludeBindPose=False))["feet"]
        result = []
        for side,foot in enumerate(final):
            if not foot["floor_hit"]:
                raise RuntimeError("Grounded foot moved beyond the observed floor")
            gap = float((np.asarray(foot["sole_world_cm"])-foot["floor_world_cm"]) @ foot["normal"])
            leg = self.legs[side]
            final_ankle = foot["chain"][-1]
            leg.last_ankle = np.asarray(final_ankle["world_cm"]), Rotation.from_quat(final_ankle["world_xyzw"])
            anchor = leg.anchor
            locked = anchor is not None
            drift = float(np.linalg.norm(np.asarray(foot["chain"][-1]["world_cm"])-anchor)) if locked else 0.
            rolling = leg.rolling_vertex is not None
            plant = dict(supporting=locked,locked=locked and not rolling,captured_this_update=leg.captured,
                         full_lock_applied=locked and not rolling,position_error_cm=drift,lock_satisfied=locked and drift<=1.)
            extra = {}
            if rolling:
                actual_point = sole_vertex(side,leg.rolling_vertex)
                drift = float(np.linalg.norm(np.subtract(actual_point[:2],leg.rolling_anchor[:2])))
                point_gap = float(np.subtract(actual_point,foot["floor_world_cm"]) @ foot["normal"])
                plant.update(position_error_cm=drift,lock_satisfied=drift<=.1 and -.1<=point_gap<=1.)
                extra["floor"] = foot["floor_world_cm"]
                extra["landing"] = dict(active=True,started_this_update=leg.started_rolling,
                    vertex=leg.rolling_vertex,actual_contact_world=actual_point,
                    actual_contact_error_xy_cm=drift,contact_world=leg.rolling_anchor.tolist())
            elif locked:
                plant.update(anchor_position_world=anchor.tolist(),
                             anchor_rotation_world=leg.anchor_rotation.as_quat().tolist())
                actual = Rotation.from_quat(foot["chain"][-1]["world_xyzw"])
                plant["orientation_error_degrees"] = float(np.degrees(
                    (leg.anchor_rotation.inv() * actual).magnitude()))
            result.append(dict(side=("left","right")[side],before_gap_cm=float(gaps[side]),after_gap_cm=gap,
                               ground_hit=True,after_ground_hit=True,plant=plant,**extra))
        accepted = min(f["after_gap_cm"] for f in result)>=-.3 and (
            support is None or abs(result[support]["after_gap_cm"])<=1. and result[support]["plant"]["lock_satisfied"])
        return dict(solver="model_hinge_grounding",correction_supported=True,applied=True,feet=result,
                    foot_lock_enabled=self.locking, foot_lock_accepted=bool(accepted),
                    planned_support=("left","right")[support] if support is not None else None)
