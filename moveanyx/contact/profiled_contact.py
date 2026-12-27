"""Joint-limit constrained Cartesian contact fitting for a profiled robot."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class RobotPointTrack:
    """Point constraint with an optional share of the fitted root translation."""

    link: str
    local_m: tuple[float, float, float]
    target_m: np.ndarray
    weight: np.ndarray
    root_follow: float = 0.
    rigid_patch: bool = False


@dataclass(frozen=True)
class RobotContactResult:
    angles: np.ndarray
    error_m: np.ndarray
    roots: np.ndarray
    carried_offsets_m: np.ndarray | None = None


@dataclass(frozen=True)
class CarriedPropFit:
    """Translation freedom for a held prop, zero at pickup and placement."""
    tracks: tuple[int, ...]
    bounds_m: np.ndarray
    previous_offset_m: np.ndarray
    step_limit_m: float
    penetration_m: float = .01
    reference_offset_m: np.ndarray | None = None
    reference_weight: float = .55
    previous_residual_step_m: np.ndarray | None = None
    residual_acceleration_m: float | None = None


@dataclass(frozen=True)
class RobotSoleClearance:
    """Lower bound on the height of the actual foot surface."""

    link: str
    vertices_m: np.ndarray
    minimum_m: np.ndarray
    previous_world_m: np.ndarray | None = None
    step_m: float | None = None


@dataclass(frozen=True)
class HeldBoxClearance:
    """Rigid-link skin samples and a carried box in the same world frame."""
    links: np.ndarray
    samples_m: np.ndarray
    centre_m: np.ndarray
    rotation: np.ndarray
    half_extent_m: np.ndarray
    body_links: np.ndarray | None = None

    def approach_witnesses(self, pose):
        """Keep the trunk on the approach side while contact IK moves the root."""
        if self.body_links is None:
            return np.empty((0,2), dtype=int)
        local = self.local_points(pose[None],slice(None))[0]
        pelvis = (pose[0,:3,3] - self.centre_m) @ self.rotation
        # A floor-supported body can step away horizontally, even when the
        # carried item is on the floor below its pelvis.
        axes = np.flatnonzero(np.abs(self.rotation[2]) < .7)
        if not len(axes):
            return np.empty((0,2),dtype=int)
        axis = axes[np.argmax(np.abs(pelvis[axes])-self.half_extent_m[axes])]
        sign = 1. if pelvis[axis] >= 0. else -1.
        face = axis if sign > 0. else axis + 3
        other = np.arange(3) != axis
        beside = np.all(np.abs(local[:,other]) <= self.half_extent_m[other]+.015,axis=1)
        near = beside & self.body_links & (np.abs(local[:,axis]) < self.half_extent_m[axis]+.12)
        groups = []
        for link in np.unique(self.links[near]):
            indices = np.flatnonzero(near & (self.links == link))
            deepest = indices[np.argmin(sign*local[indices,axis])]
            groups.append((deepest,face))
        return np.asarray(groups,dtype=int).reshape(-1,2)

    def local_points(self, poses, subset):
        links = self.links[subset]
        sample_poses = poses[:, links]
        world = (sample_poses[..., :3, :3] @ self.samples_m[subset, :, None])[..., 0] + sample_poses[..., :3, 3]
        return (world - self.centre_m) @ self.rotation

    def signed_distances(self, poses, subset):
        return (np.abs(self.local_points(poses,subset)) - self.half_extent_m).max(axis=-1)

    def witnesses(self, pose, tolerance_m=.0005, *, floor_locked=False):
        local = self.local_points(pose[None], slice(None))[0]
        signed = (np.abs(local) - self.half_extent_m).max(axis=-1)
        inside = np.flatnonzero(signed < -tolerance_m)
        # Sample several of the deepest points on each intersecting link.
        # Re-evaluate the entire surface after solving; the active vertices
        # can change as the wrist bends, even while the material grip is fixed.
        groups = []
        for link in np.unique(self.links[inside]):
            candidates = inside[self.links[inside] == link]
            # One rigid link must escape through one face. Nearest-face
            # gradients per vertex can oppose each other inside the box.
            face_gaps = np.concatenate((local[candidates]-self.half_extent_m,
                                        -local[candidates]-self.half_extent_m),axis=1)
            if floor_locked:
                # The underside resting on the floor is not an exit face.
                face_gaps[:,np.r_[self.rotation[2],-self.rotation[2]] < -.7] = -np.inf
            face = int(np.argmax(face_gaps.min(axis=0)))
            indices = candidates[np.argsort(face_gaps[:,face])[:4]]
            groups.extend((i,face) for i in indices)
        return np.asarray(groups, dtype=int).reshape(-1,2), max(0., -float(signed.min()))


def fit_contact_points(rig, seed, roots, tracks, adjust_joints, *, joint_prior=.015,
                       temporal_prior=.008, previous_delta=None,
                       root_slack_m=0., previous_root_delta=None, sole_clearance=(),
                       previous_angles=None, joint_step_limit=None, held_box=None,
                       carried_prop=None, root_step_limit_m=None, predicted_root_m=None,
                       root_motion_weight=0., clearance_priority=1.,
                       previous_root_xy_m=None, max_root_xy_step_m=None,
                       root_turn_step=None, previous_attitude=None, root_xy_weight=None):
    """Adjust named independent joints against both hand and foot point tracks.

    Points and regularization are weights in metres. A zero per-frame point
    weight disables that constraint and can be used for release and swing.
    Limits remain defined by the model, including coupled-joint bounds.
    Optional step limits further constrain the change from the last
    displayed pose, in the same units as each independent joint.
    Root slack may be a scalar or a positive limit on each world axis.
    root_xy_weight leaves horizontal motion under its original trajectory
    prior when a low contact separately tightens vertical reach. When
    omitted, the same motion weight applies on all three axes.
    Against a fixed prop, root_turn_step allows a base rotation in radians
    from the previous displayed attitude. The first frame without a prior
    is a placement. All point and clearance terms use the rotated pose.
    An optional planar step bounds the final world position, independently
    of the limit on changes to the correction relative to the source pose.
    """
    seed, roots = np.asarray(seed,dtype=float), np.asarray(roots,dtype=float)
    if seed.ndim!=2 or seed.shape[1]!=len(rig.joints) or roots.shape!=(len(seed),4,4) or not len(seed):
        raise ValueError("Expected one floating root and named joint vector per frame")
    if not np.isfinite(seed).all() or not np.isfinite(roots).all():
        raise ValueError("Invalid nominal pose")
    if previous_root_xy_m is not None:
        previous_root_xy_m = np.asarray(previous_root_xy_m, dtype=float)
        if previous_root_xy_m.shape != (2,) or not np.isfinite(previous_root_xy_m).all():
            raise ValueError("Expected a finite previous root XY position")
    if max_root_xy_step_m is not None and (
            not np.isfinite(max_root_xy_step_m) or max_root_xy_step_m <= 0.):
        raise ValueError("Expected a positive finite planar root step")
    if not tracks or not adjust_joints or len(set(adjust_joints))!=len(adjust_joints):
        raise ValueError("Declare contact tracks and unique adjustable joints")
    joint_prior = np.broadcast_to(np.asarray(joint_prior, dtype=float), (len(rig.joints),))
    if (not np.isfinite(joint_prior).all() or (joint_prior < 0.).any()
            or not np.isfinite(temporal_prior) or temporal_prior < 0.):
        raise ValueError("Invalid motion regularization")
    prediction_weight = root_motion_weight
    if root_xy_weight is not None:
        if not np.isfinite(root_xy_weight) or root_xy_weight < 0.:
            raise ValueError("Expected a finite nonnegative horizontal prediction weight")
        prediction_weight = np.array([root_xy_weight, root_xy_weight, root_motion_weight])
    if predicted_root_m is not None:
        predicted_root_m = np.asarray(predicted_root_m, dtype=float)
        if predicted_root_m.shape != (len(seed), 3) or not np.isfinite(predicted_root_m).all():
            raise ValueError("Expected finite frame-aligned inertial root predictions")
        if not np.isfinite(root_motion_weight) or root_motion_weight <= 0.:
            raise ValueError("Expected a positive finite root motion weight")
    indices = np.asarray([rig.names.index(track.link) for track in tracks])
    local = np.asarray([track.local_m for track in tracks],dtype=float)
    targets = np.asarray([track.target_m for track in tracks],dtype=float).transpose(1,0,2)
    weight = np.asarray([track.weight for track in tracks],dtype=float).T
    root_follow = np.asarray([track.root_follow for track in tracks],dtype=float)
    rigid_patch = np.asarray([track.rigid_patch for track in tracks],dtype=bool)
    if local.shape!=(len(tracks),3) or targets.shape!=(len(seed),len(tracks),3) or weight.shape!=targets.shape[:2]:
        raise ValueError("Contact points, targets and weights must share the execution clock")
    if (not all(np.isfinite(array).all() for array in (targets,weight,local,root_follow)) or np.min(weight)<0
            or (root_follow < 0.).any() or (root_follow > 1.).any()):
        raise ValueError("Contact targets and non-negative weights must be finite")
    adjusted = np.asarray([rig.joints.index(name) for name in adjust_joints])
    lo,hi = rig.limits[:,0],rig.limits[:,1]
    adjustable = adjusted[hi[adjusted]>lo[adjusted]]
    if not len(adjustable):
        raise ValueError("Contact profile exposes no adjustable joints within real limits")
    nominal = np.clip(seed,lo,hi)
    corrected = nominal.copy()
    corrected_roots = roots.copy()
    carried_offsets = None
    if carried_prop is not None:
        if (carried_prop.bounds_m.shape != (len(seed), 2, 3)
                or not np.isfinite(carried_prop.bounds_m).all()
                or (carried_prop.bounds_m[:, 0] > carried_prop.bounds_m[:, 1]).any()
                or (carried_prop.bounds_m[:, 0] > 0.).any() or (carried_prop.bounds_m[:, 1] < 0.).any()
                or not np.isfinite(carried_prop.previous_offset_m).all()
                or carried_prop.previous_offset_m.shape != (3,)
                or not np.isfinite([carried_prop.step_limit_m, carried_prop.penetration_m,
                                    carried_prop.reference_weight]).all()
                or carried_prop.step_limit_m <= 0. or carried_prop.penetration_m < 0.
                or carried_prop.reference_weight < 0.
                or not carried_prop.tracks or any(not 0 <= i < len(tracks) for i in carried_prop.tracks)):
            raise ValueError("Carried prop requires finite ordered bounds and valid moving hand tracks")
        carried_offsets = np.zeros((len(seed), 3))
        carried_offset = carried_prop.previous_offset_m.copy()
        prop_reference = (np.zeros_like(carried_offsets) if carried_prop.reference_offset_m is None
                          else np.asarray(carried_prop.reference_offset_m, dtype=float))
        if prop_reference.shape != carried_offsets.shape or not np.isfinite(prop_reference).all():
            raise ValueError("Carried prop reference must share the execution clock")
        residual_step = carried_prop.previous_residual_step_m
        acceleration = carried_prop.residual_acceleration_m
        if acceleration is not None and (not np.isfinite(acceleration) or acceleration <= 0.
                or residual_step is None or residual_step.shape != (3,) or not np.isfinite(residual_step).all()):
            raise ValueError("Carried prop acceleration requires a finite previous residual step")
        carried_mask = np.isin(np.arange(len(tracks)), carried_prop.tracks)
    prior_delta = (np.zeros(len(adjustable)) if previous_delta is None else
                   np.asarray(previous_delta, dtype=float)[adjustable].copy())
    root_delta = (np.zeros(3) if previous_root_delta is None else
                  np.asarray(previous_root_delta,dtype=float).copy())
    joint_count = len(adjustable)
    joint_prior = joint_prior[adjustable]
    root_slack = np.broadcast_to(np.asarray(root_slack_m, dtype=float), (3,))
    move_root = bool(root_slack.any())
    if not np.isfinite(root_slack).all() or (move_root and (root_slack <= 0.).any()):
        raise ValueError("Expected positive finite root slack on each axis or zero root slack")
    root_end = joint_count + 3 * move_root
    if joint_step_limit is not None:
        joint_step_limit = np.asarray(joint_step_limit, dtype=float)
        if (joint_step_limit.shape != (len(rig.joints),) or np.isnan(joint_step_limit).any()
                or (joint_step_limit <= 0.).any()):
            raise ValueError("Expected positive per-joint step limits")
        joint_step_limit = joint_step_limit[adjustable]
    if previous_angles is not None:
        previous_angles = np.asarray(previous_angles, dtype=float)
        if previous_angles.shape != (len(rig.joints),) or not np.isfinite(previous_angles).all():
            raise ValueError("Expected the full previous joint vector")
        previous_angles = np.clip(previous_angles[adjustable], lo[adjustable], hi[adjustable])
    eps = 1.e-6
    surfaces = []
    for sole in sole_clearance:
        vertices = np.asarray(sole.vertices_m, dtype=float)
        minimum = np.asarray(sole.minimum_m, dtype=float)
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
                or minimum.shape != (len(seed),) or not np.isfinite(vertices).all()
                or not np.isfinite(minimum).all()):
            raise ValueError("Sole clearance requires a finite local surface and frame-aligned heights")
        prior = sole.previous_world_m
        if prior is not None:
            prior = np.asarray(prior, dtype=float)
            if (prior.shape != vertices.shape or not np.isfinite(prior).all()
                    or sole.step_m is None or not 0 < sole.step_m < np.inf):
                raise ValueError("Expected finite previous sole points and a positive step")
        # Bound motion at extremal points in the 26 signed directions. A full
        # mesh per Jacobian row would dominate the solve. Floor clearance and
        # the post-solve step measurement still use every vertex.
        if prior is not None:
            directions = np.indices((3,3,3)).reshape(3,-1)-1
            corners = np.unique((vertices @ directions[:, :13]).argmax(axis=0))
            corners = np.union1d(corners,(vertices @ directions[:, :13]).argmin(axis=0))
            prior = prior[corners]
        else:
            corners = None
        surfaces.append((rig.names.index(sole.link), vertices, minimum, prior, sole.step_m, corners))

    def points(poses):
        poses = poses[:,indices]
        return (poses[..., :3,:3] @ local[...,None])[...,0]+poses[..., :3,3]

    turn_root = root_turn_step is not None
    if turn_root and (not move_root or carried_prop is not None
                      or not np.isfinite(root_turn_step) or root_turn_step <= 0.):
        raise ValueError("A free base turn requires a positive step and free root against a fixed prop")
    if turn_root and previous_attitude is not None:
        previous_attitude = np.asarray(previous_attitude, dtype=float)
        if (previous_attitude.shape != (3,3) or not np.isfinite(previous_attitude).all()
                or not np.allclose(previous_attitude.T @ previous_attitude, np.eye(3), atol=1.e-6)
                or np.linalg.det(previous_attitude) < 0.):
            raise ValueError("Expected a proper previous root rotation")

    for frame, rest in enumerate(nominal):
        strength = np.sqrt(weight[frame])[:,None]
        rest_fit = rest[adjustable]
        target = targets[frame]
        root = roots[frame]
        previous = rest_fit+prior_delta
        fit_lo, fit_hi = lo[adjustable], hi[adjustable]
        if joint_step_limit is not None and previous_angles is not None:
            fit_lo = np.maximum(fit_lo, previous_angles - joint_step_limit)
            fit_hi = np.minimum(fit_hi, previous_angles + joint_step_limit)
            if carried_prop is None:
                previous = previous_angles
        last_xy = corrected_roots[frame-1,:2,3] if frame else previous_root_xy_m
        bound_xy = move_root and max_root_xy_step_m is not None and last_xy is not None
        if not strength.any() and not surfaces and held_box is None and not bound_xy:
            previous_angles = np.clip(rest_fit, fit_lo, fit_hi)
            corrected[frame, adjustable] = previous_angles
            prior_delta = previous_angles - rest_fit
            root_delta.fill(0.)
            continue
        if move_root:
            root_lo, root_hi = -root_slack, root_slack
            # The first frame is a placement, not a step from the origin.
            if root_step_limit_m is not None and (frame or previous_root_delta is not None):
                # At the edge of a smaller envelope, step back from its
                # nearest feasible point instead of reversing the bounds.
                step_start = np.clip(root_delta, root_lo, root_hi)
                root_lo = np.maximum(root_lo, step_start-root_step_limit_m)
                root_hi = np.minimum(root_hi, step_start+root_step_limit_m)
            if bound_xy:
                # Inscribe a box in the planar speed disk. If the authored
                # path jumps outside the allowed slack, retain the closest
                # feasible correction without expanding the rig envelope.
                centre = last_xy - root[:2,3]
                radius = max_root_xy_step_m / np.sqrt(2.)
                lo_xy, hi_xy = root_lo[:2], root_hi[:2]
                margin = np.minimum(1.e-9, (hi_xy-lo_xy)*.25)
                root_lo, root_hi = root_lo.copy(), root_hi.copy()
                root_lo[:2] = np.clip(centre-radius,lo_xy,hi_xy-margin)
                root_hi[:2] = np.clip(centre+radius,root_lo[:2]+margin,hi_xy)
            fit_lo, fit_hi = np.r_[fit_lo, root_lo], np.r_[fit_hi, root_hi]

        if turn_root:
            reference = corrected_roots[frame-1,:3,:3] if frame else previous_attitude
            # The component box is inscribed in the angular speed ball.
            step = root_turn_step/np.sqrt(3.)
            if reference is None:
                reference = root[:3,:3]
                step = .32
            fit_lo = np.r_[fit_lo, [-step]*3]
            fit_hi = np.r_[fit_hi, [step]*3]
            desired_turn = Rotation.from_matrix(root[:3,:3] @ reference.T).as_rotvec()

        moving_prop = False
        if carried_prop is not None:
            prop_lo, prop_hi = carried_prop.bounds_m[frame]
            moving_axes = prop_hi - prop_lo > 1.e-7
            if moving_axes.any():
                # The endpoint envelope wins if it closes faster than the
                # change bound. Clamp the previous offset into that envelope.
                carry_start = np.clip(carried_offset, prop_lo, prop_hi)
                lo_step = np.maximum(prop_lo, carry_start-carried_prop.step_limit_m)
                hi_step = np.minimum(prop_hi, carry_start+carried_prop.step_limit_m)
                if acceleration is not None:
                    predicted = np.clip(carry_start + residual_step, lo_step, hi_step)
                    lo_step = np.maximum(lo_step, predicted - acceleration)
                    hi_step = np.minimum(hi_step, predicted + acceleration)
                fit_lo, fit_hi = np.r_[fit_lo,lo_step[moving_axes]], np.r_[fit_hi,hi_step[moving_axes]]
                moving_prop = True
            else:
                carried_offset = np.zeros(3)

        witnesses = np.empty((0,2),dtype=int)
        contact_penalty = 48.
        # For a turning pelvis the approach side of the nominal trunk
        # need not be the side occupied by either planted foot. Generate
        # witnesses on the actual fitted links in the clearance loop.
        if held_box is not None and carried_prop is None and not turn_root:
            witnesses = held_box.approach_witnesses(rig.forward(rest[None],root[None])[0])

        def forward(values):
            pose = np.repeat(rest[None],len(values),axis=0)
            pose[:,adjustable] = values[:,:joint_count]
            fit_roots=np.repeat(root[None],len(values),axis=0)
            if move_root:
                fit_roots[:,:3,3] += values[:,joint_count:root_end]
            if turn_root:
                fit_roots[:,:3,:3] = Rotation.from_rotvec(values[:,root_end:]).as_matrix() @ reference
            return rig.forward(pose,fit_roots)

        def prop_offsets(values):
            offset = np.zeros((len(values), 3))
            offset[:,moving_axes] = values[:,root_end:]
            return offset

        def residual(values):
            poses = forward(values)
            joint_values = values[:, :joint_count]
            error = points(poses)-target
            if move_root:
                delta = values[:,joint_count:root_end]
                error -= delta[:,None]*root_follow[None,:,None]
            if moving_prop:
                offset = prop_offsets(values)
                error[:,carried_mask] -= offset[:,None]
            error *= strength
            regularizers = [
                error.reshape(len(values),-1),
                (joint_values-rest_fit)*joint_prior,
                (joint_values-previous)*temporal_prior,
            ]
            if move_root:
                reference_strength, history_strength = (.20, .35)
                if carried_prop is not None:
                    reference_strength = np.array([.45,.45,.45+.17*root_motion_weight])
                    history_strength = .8
                regularizers.extend([reference_strength*delta,history_strength*(delta-root_delta)])
                if predicted_root_m is not None:
                    regularizers.append(prediction_weight*(root[:3,3]+delta-predicted_root_m[frame]))
            if turn_root:
                turn = values[:,root_end:]
                regularizers.extend([.14*(turn-desired_turn),.36*turn])
            if moving_prop:
                regularizers.extend([carried_prop.reference_weight * (offset - prop_reference[frame]),
                                     1.1 * (offset - carried_offset)])
            for link, vertices, minimum, prior, limit, corners in surfaces:
                foot = poses[:, link]
                gap = foot[:, 2, :3] @ vertices.T + foot[:, 2, 3, None] - minimum[frame]
                floor_weight = 60. if carried_prop is not None else 32.
                regularizers.append(floor_weight * np.minimum(gap.min(axis=1, keepdims=True), 0.))
                if prior is not None:
                    # Limit actual world displacement, including pelvis and ankle
                    # rotation, not just the distance between planned footsteps.
                    moved = vertices[corners] @ foot[:, :3, :3].transpose(0,2,1) + foot[:,None,:3,3]
                    distance = np.linalg.norm(moved-prior, axis=2)
                    regularizers.append(12. * np.maximum(0., distance-limit))
            if witnesses.size:
                indices, faces = witnesses.T
                axes = faces % 3
                local = held_box.local_points(poses, indices)
                if moving_prop:
                    local -= (offset @ held_box.rotation)[:,None]
                signed = local[:, np.arange(len(indices)), axes] * np.where(faces < 3, 1., -1.) - held_box.half_extent_m[axes]
                margin = .0005 if carried_prop is None else -carried_prop.penetration_m
                clearance_weight = clearance_priority * (contact_penalty if turn_root else 5. if carried_prop is None else 8.)
                # A grasp can press into the surface. The supporting body
                # should not enter the object to meet a hand target.
                if carried_prop is not None and held_box.body_links is not None:
                    clearance_weight = clearance_weight * np.where(held_box.body_links[indices],4.,1.)
                regularizers.append(clearance_weight * np.minimum(signed-margin,0.))
            return np.concatenate(regularizers,axis=1)

        def jacobian(value):
            samples = np.vstack((value,value+np.eye(len(value))*eps))
            evaluated = residual(samples)
            return (evaluated[1:]-evaluated[0]).T/eps

        initial = np.r_[previous,root_delta] if move_root else previous
        if moving_prop:
            initial = np.r_[initial,carry_start[moving_axes]]
        if turn_root:
            initial = np.r_[initial, np.zeros(3)]
        initial = np.clip(initial,fit_lo,fit_hi)
        solved = least_squares(lambda value:residual(value[None])[0],initial,jac=jacobian,
                              method="dogbox",bounds=(fit_lo,fit_hi),max_nfev=30,ftol=1.e-4)
        if move_root and weight[frame].any() and np.linalg.norm(solved.fun[:len(tracks)*3].reshape(-1,3),axis=1).max()>.035:
            # Near a hard joint limit, the active set can trap a warm start.
            # Retry from the authored pose with a contact-directed root seed.
            weighted_offset = (target-points(rig.forward(rest[None],root[None]))[0])*weight[frame,:,None]
            translation = weighted_offset.sum(axis=0)/weight[frame].sum()
            retry = np.r_[rest_fit,translation]
            if moving_prop:
                retry = np.r_[retry,carry_start[moving_axes]]
            if turn_root:
                retry = np.r_[retry,desired_turn]
            start = np.clip(retry,fit_lo,fit_hi)
            alternate = least_squares(lambda value:residual(value[None])[0],start,jac=jacobian,
                method="trf",bounds=(fit_lo,fit_hi),max_nfev=30,ftol=1.e-4)
            if alternate.cost<solved.cost:
                solved=alternate
        # Near a hinge bound the active set may end a coupled IK step with
        # appreciable patch error. Refine the same objective and bounds from
        # the fitted pose before generating clearance witnesses.
        if rigid_patch.any():
            def unresolved(result):
                error = result.fun[:3*len(tracks)].reshape(-1,3)[rigid_patch]
                load = strength[rigid_patch]
                return np.any(np.linalg.norm(error,axis=1,keepdims=True) > .002 * np.maximum(1.,load))

            def refine(start, incumbent):
                candidate = least_squares(lambda value:residual(value[None])[0], start,
                    jac=jacobian, method="trf", bounds=(fit_lo,fit_hi), max_nfev=18, ftol=1.e-5)
                return candidate if candidate.cost < incumbent.cost else incumbent

            if unresolved(solved):
                solved = refine(solved.x, solved)
                # A new route heading can put a prior correction at the edge
                # of the root envelope. Warm-start the rigid grasp itself:
                # translate the previous pose by the mean active pad error.
                if turn_root and previous_attitude is not None and unresolved(solved):
                    start = initial.copy()
                    patch = points(forward(start[None]))[0,rigid_patch]
                    delta = np.average(target[rigid_patch]-patch, axis=0,
                                       weights=weight[frame,rigid_patch])
                    start[joint_count:root_end] += delta
                    solved = refine(np.clip(start,fit_lo,fit_hi), solved)
        if held_box is not None:
            tolerance = .0004 if turn_root else .001 if carried_prop is None else carried_prop.penetration_m
            for iteration in range(4):
                box = (replace(held_box, centre_m=held_box.centre_m + prop_offsets(solved.x[None])[0])
                       if moving_prop else held_box)
                active,depth = box.witnesses(forward(solved.x[None])[0],tolerance, floor_locked=turn_root)
                if depth <= tolerance:
                    break
                # On a fixed object increase contact stiffness only when a
                # previous projection left part of the skin embedded.
                if turn_root and iteration:
                    contact_penalty *= 2.
                witnesses = np.unique(np.concatenate((witnesses,active)),axis=0)
                before = residual(solved.x[None])[0]
                candidate = least_squares(lambda value:residual(value[None])[0],solved.x,
                    jac=jacobian,method="trf",bounds=(fit_lo,fit_hi),max_nfev=18,ftol=1.e-4)
                if candidate.cost >= .5 * np.dot(before,before):
                    if turn_root:
                        continue
                    break
                solved = candidate
        if turn_root:
            corrected_roots[frame,:3,:3] = Rotation.from_rotvec(solved.x[root_end:]).as_matrix() @ reference
        corrected[frame,adjustable] = solved.x[:joint_count]
        if frame+1 < len(seed) and any(row[3] is not None for row in surfaces):
            fitted = forward(solved.x[None])[0]
            for link,vertices,_,prior,_,corners in surfaces:
                if prior is not None:
                    prior[:] = vertices[corners] @ fitted[link,:3,:3].T + fitted[link,:3,3]
        previous_angles = solved.x[:joint_count]
        prior_delta = solved.x[:joint_count]-rest_fit
        if move_root:
            root_delta = solved.x[joint_count:root_end]
            corrected_roots[frame,:3,3] += root_delta
        if moving_prop:
            carried_offset = prop_offsets(solved.x[None])[0]
            carried_offsets[frame] = carried_offset
            if acceleration is not None:
                residual_step = carried_offset - carry_start

    error = points(rig.forward(corrected,corrected_roots))-targets
    error -= (corrected_roots[:,:3,3]-roots[:,:3,3])[:,None]*root_follow[None,:,None]
    if carried_offsets is not None:
        error[:,carried_mask] -= carried_offsets[:,None]
    return RobotContactResult(corrected,np.linalg.norm(error,axis=-1),corrected_roots,carried_offsets)
