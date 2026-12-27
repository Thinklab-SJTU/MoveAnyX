"""HOI Nav contact projection in calibrated mechanical frames."""
from copy import copy
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


_REFLECT = np.diag([1., -1., 1.])


def _log_jacobian(error):
    """Derivative of log(R) for a world-space angular increment exp(dw) R."""
    x, y, z = error
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    theta = np.linalg.norm(error)
    b = (1./12. if theta < 1.e-4 else
         (1. - .5 * theta / np.tan(.5 * theta)) / theta**2)
    return np.eye(3) - .5 * cross + b * (cross @ cross)


class ContactChain:
    """Use the existing contact timing, lever, calibrated bind and source elbow.

    Project both wrist frames and the pelvis together. The pelvis rotation stays fixed.
    Keep the grounded leg angles unchanged. Time continuity is imposed on the final
    projected translation, including any original reference correction.
    """
    def __init__(self, helper, hierarchy, hands):
        self.helper = helper
        # Each proposal is a single-frame target. Only our final poses enter
        # the navigation history restored by the native skin feedback loop.
        self.solver = copy(helper.solver)
        self.joints, self.arms, self.elbows = {}, {}, {}
        def ancestors(node):
            while node >= 0 and node != hierarchy.indices['pelvis']:
                yield node
                node = hierarchy.parents[node]
        shared = set.intersection(*(set(ancestors(w)) for _, _, w in hierarchy.arms.values()))
        spans = {}
        for side in hands:
            _, elbow, wrist = hierarchy.arms[side]
            chain = {}
            self.arms[side] = helper.fk.names[hierarchy.names[wrist]], chain
            i = wrist
            region = 'wrist'
            while i >= 0 and i != hierarchy.indices['pelvis']:
                name = hierarchy.names[i]
                if name in helper.bind:
                    node = self.joints[name] = helper.fk.names[name]
                    joint = helper.fk.nodes[node][3]
                    if joint >= 0:
                        if i == elbow:
                            self.elbows[side] = joint
                        span = np.deg2rad(8. if i == elbow or i in shared else
                                          (90. if region == 'wrist' else 45.))
                        chain[joint] = span
                        spans[joint] = min(span, spans.get(joint, span))
                if i == elbow:
                    region = 'shoulder'
                i = hierarchy.parents[i]
        self.ids = np.array(sorted(spans), dtype=int)
        self.spans = np.array([spans[j] for j in self.ids])

    def __getattr__(self, field):
        return getattr(self.helper, field)

    def _targets(self, state, pose, corrections):
        ref = np.asarray(pose['reference_qpos'])
        origin = np.asarray(pose['reference_pelvis_native_m']) - ref[:3]
        obj = _REFLECT @ Rotation.from_quat(state['object_rotation_xyzw']).as_matrix() @ _REFLECT
        _, authored, _, _ = self.helper.fk.forward(ref)
        targets = {}
        for side, (wrist, chain) in self.arms.items():
            hand = self.current.metrics[side]
            contact = self.helper.solver.contacts[side]
            point = np.asarray(hand['wanted_material_native_m']) - origin + corrections.get(side, 0.)
            # Match the upstream interpolation, including the entry/release phases.
            weight = float(hand['alpha'])
            orient = authored[wrist]
            if contact['rotation_mode'] != 'authored':
                locked = obj @ contact['wrist_rotation']
                if weight >= .99:
                    orient = locked
                else:
                    delta = Rotation.from_matrix(locked @ orient.T).as_rotvec()
                    orient = Rotation.from_rotvec(weight * delta).as_matrix() @ orient
            mask = np.array([j in chain for j in self.ids], dtype=float)
            targets[side] = wrist, contact['lever'], point, orient, mask
        return targets

    def _linearize(self, q, targets):
        p, r, origins, axes = self.helper.fk.forward(q)
        residual, jacobian = [], []
        for wrist, lever, goal, orient, mask in targets.values():
            point = p[wrist] + r[wrist] @ lever
            angle = Rotation.from_matrix(r[wrist] @ orient.T).as_rotvec()
            active = axes[self.ids] * mask[:, None]
            residual.extend((point - goal, angle))
            jacobian.extend((np.c_[np.eye(3)[:, :2], np.cross(active, point - origins[self.ids]).T],
                             np.c_[np.zeros((3, 2)), _log_jacobian(angle) @ active.T]))
        return np.concatenate(residual), np.vstack(jacobian)

    def project(self, q, ref, targets):
        """Joint projection with fixed material identity and a hard root trust region."""
        s = self.solver
        seed = self.current.solver
        columns = np.r_[0, 1, 7 + self.ids]
        bounds = s.fk.limits[self.ids]
        origin = ref[columns]
        low = np.r_[[-.8, -.8], np.maximum(bounds[:, 0] - origin[2:], -self.spans)]
        high = np.r_[[.8, .8], np.minimum(bounds[:, 1] - origin[2:], self.spans)]
        for side, constraint in seed.pose_audit.get('original_human_elbow_constraints', {}).items():
            if side in self.elbows:
                j = 2 + np.searchsorted(self.ids, self.elbows[side])
                lower, upper = constraint['joint_bounds_radians']
                low[j] = max(low[j], lower - origin[j])
                high[j] = min(high[j], upper - origin[j])
        if np.any(low > high):
            raise ValueError('Empty navigation contact joint interval')
        proposal = q[columns] - origin
        prior = proposal.copy()
        if s.previous is not None:
            prior = (s.previous - s.previous_reference)[columns]
        bias = np.zeros(3)
        if seed.previous_full_correction is not None:
            bias = seed.previous_full_correction - np.r_[proposal[:2], 0.]
        step = .04999  # Leave readback precision inside the 5 cm bound.
        center = prior[:2].copy()
        if s.previous_full_correction is not None:
            offset = s.previous_full_correction - bias
            if abs(offset[2]) >= step:
                raise ValueError('Vertical reference correction exceeds the navigation step')
            step = np.sqrt(step**2 - offset[2]**2)
            center = offset[:2]
        constraints = []
        if s.previous is not None:
            constraints.append(dict(type='ineq',
                fun=lambda x: step**2 - np.sum((x[:2] - center)**2),
                jac=lambda x: np.r_[2.*(center - x[:2]), np.zeros(len(self.ids))]))
        cache = {}
        def evaluate(x):
            if 'x' not in cache or not np.array_equal(cache['x'], x):
                trial = q.copy()
                trial[columns] = origin + x
                cache.update(x=x.copy(), pair=self._linearize(trial, targets))
            return cache['pair']

        scale = np.r_[10., 10., 1./self.spans]
        # A planar contact correction also translates the planted foot. Charge
        # for that displacement, and for the actual (not reference-relative)
        # hinge velocities, so the shoulders cannot absorb it in one frame.
        soft_step = np.deg2rad(6.)
        def energy(x):
            delta, drift = (x - proposal) * scale, (x - prior) * scale
            extra = np.zeros_like(x)
            extra[:2] = 100. * x[:2]
            value = extra[:2] @ x[:2]
            if s.previous is not None:
                change = x[:2] - center
                extra[:2] += 4800. * change
                value += 4800. * (change @ change)
                angular_step = origin[2:] + x[2:] - s.previous[columns[2:]]
                excess = angular_step - np.clip(angular_step, -soft_step, soft_step)
                extra[2:] += 35. * angular_step + 350. * excess
                value += 35. * (angular_step @ angular_step + 10. * (excess @ excess))
            return .5 * (delta @ delta + 4.*(drift @ drift) + value), (delta + 4.*drift) * scale + extra

        def minimize_pose(initial, objective, rows):
            return minimize(objective, np.clip(initial, low, high), jac=True,
                            bounds=list(zip(low, high)), method='SLSQP',
                            constraints=[*constraints, dict(type='eq', fun=lambda x: evaluate(x)[0][rows],
                                                            jac=lambda x: evaluate(x)[1][rows])],
                            options=dict(maxiter=36, ftol=1.e-11))
        result = minimize_pose(prior, energy, slice(None))
        error = evaluate(result.x)[0].reshape(-1, 6)
        # If rigid orientations cannot be reached, keep the same material
        # points and minimize angular error. Readback still tests both.
        if np.max(np.abs(error)) > 1.e-7:
            point = np.arange(error.size) % 6 < 3
            def angular(x):
                residual, jac = evaluate(x)
                value, grad = energy(x)
                angle = residual[~point]
                return .5*(angle @ angle) + 1.e-6*value, jac[~point].T @ angle + 1.e-6*grad
            result = minimize_pose(result.x, angular, point)
            error = evaluate(result.x)[0].reshape(-1, 6)
        if (not np.all(np.isfinite(result.x)) or not np.all(np.isfinite(error))
                or np.any(result.x < low - 1.e-9)
                or np.any(result.x > high + 1.e-9)
                or (s.previous is not None and np.linalg.norm(result.x[:2] - center) > step + 1.e-6)):
            raise ValueError('Infeasible navigation pose or discontinuous body correction')
        q[columns] = origin + result.x
        s.previous, s.previous_reference = q.copy(), ref.copy()
        if seed.previous_full_correction is not None:
            s.previous_full_correction = bias + np.r_[result.x[:2], 0.]
        return dict(iterations=int(result.nit), status=str(result.message),
                    optimizer_converged=bool(result.success),
                    rigid_residual_converged=bool(np.max(np.abs(error)) <= 1.e-7),
                    residual_m=float(np.linalg.norm(error[:, :3], axis=1).max()),
                    rotation_rad=float(np.linalg.norm(error[:, 3:], axis=1).max()))

    def solve(self, state, *args, **kwargs):
        self.current = copy(self.helper)
        self.current.solver = copy(self.helper.solver)
        packet = self.current.solve(state, *args, **kwargs)
        self.metrics = self.current.metrics
        self.pose_audit = pose = self.current.pose_audit
        before = np.asarray(pose['solved_qpos'])
        ref = np.asarray(pose['reference_qpos'])
        q = before.copy()
        targets = self._targets(state, pose, kwargs.get('material_corrections') or {})
        pose['contact_projection'] = self.project(q, ref, targets)
        pose['contact_projection_rad'] = (q[7:] - before[7:]).tolist()
        pose['solved_qpos'] = q.tolist()
        shift = q[:3] - ref[:3]
        pose['body_translation_m'] = shift.tolist()
        packet['body_translation_cm'] = (shift * [100., -100., 100.]).tolist()
        points, solved, _, _ = self.helper.fk.forward(q)
        for side, hand in self.metrics.items():
            hand['body_translation_m'] = shift.tolist()
            if side in targets:
                node, lever, target, orient, _ = targets[side]
                hand['wrist_position_error_cm'] = 100. * float(np.linalg.norm(points[node]-target+orient@lever))
                hand['wrist_rotation_error_degrees'] = float(np.rad2deg(
                    Rotation.from_matrix(solved[node] @ orient.T).magnitude()))
        for bone in packet['bones']:
            name = bone['name']
            if name in self.joints:
                world = solved[self.joints[name]] @ self.helper.bind[name]
                bone['rotation_xyzw'] = Rotation.from_matrix(_REFLECT @ world @ _REFLECT).as_quat().tolist()
        return packet

    def audit(self, state):
        return self.current.audit(state)


def bind_navigation_contact(runtime):
    """Interpret calibrated hinge rotations only on mechanical contact chains.

    Skeletal contact already works directly in native joint frames.
    """
    helper = getattr(runtime, "helper", None)
    if getattr(helper, "fk", None) is None or getattr(helper, "bind", None) is None:
        return
    if runtime.materials:
        runtime.helper = ContactChain(helper, runtime.hierarchy, runtime.materials)
