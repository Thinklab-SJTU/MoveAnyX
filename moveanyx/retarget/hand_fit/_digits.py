"""Digit-local guard for single-influence rigid hand skins.

All input coordinates in numerical checks are UE cm. The solver never receives
benchmark scores. The full hand including fixed supports is tested each time.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, minimum_filter1d
from scipy.spatial import ConvexHull
from . import _chains as h


class BoxHand:
    def __init__(self, z, groups, links, points, box, active, model):
        self.model = model
        self.active = active
        self.groups = groups
        self.n = len(active)
        self.g = len(groups)
        # Align the box to its measured axes. The source mesh retains a
        # small rotation in object space. Do not inflate it to its AABB.
        v = box.vertices
        self.center = v.mean(0)
        labels = np.sign(v - self.center)
        assert v.shape == (8, 3) and len(np.unique(labels, axis=0)) == 8
        axes = (v - self.center).T @ labels
        a, _, b = np.linalg.svd(axes)
        rot = a @ b
        local = (v - self.center) @ rot
        self.half = np.abs(local).max(0)
        assert np.max(self.half - abs(local)) < .0001
        self.o = box.o + box.r @ self.center
        self.r = box.r @ rot
        self.center = np.zeros(3)
        part = {j: i for i, c in enumerate(groups.values()) for j in c.ids}
        self.parts = []
        samples = np.linspace(0, len(links) - 1, min(2048, len(links)), dtype=int)
        for b in np.unique(links):
            scale = z['world'][0, b, 7:10].astype(float)
            if not np.allclose(scale, z['world'][:, b, 7:10], rtol=1.e-5):
                raise ValueError('Changing scale on a rigid hand link')
            full = np.unique(points[links == b], axis=0)
            self.parts.append((part.get(b, self.g), b, full, points[samples[links[samples] == b]]))

        # Preserve any near-contact proximal link without freezing its free
        # descendants. Use every digit, and both sides of the approach.
        self.mobility = [np.ones_like(c.q) for c in groups.values()]
        for col, b, _, sample in self.parts:
            if col == self.g or not len(sample):
                continue
            c = list(groups.values())[col]
            w = z['world'][:, b]
            r = self.r.transpose(0, 2, 1) @ h.mat(w[:, 3:7])
            p = h.mv(self.r.transpose(0, 2, 1), w[:, :3] - self.o)
            box_space = (r * w[:, None, 7:10]) @ sample.T + p[..., None]
            dist = abs(box_space) - self.half[:, None]
            gap = np.maximum(-dist.max(1), np.linalg.norm(dist.clip(min=0.), axis=1)).min(1)
            free = np.clip((gap - .14) / .45, 0, 1)
            free = free**2 * (3 - 2 * free)
            for d in c.drivers[:c.ids.index(b) + 1]:
                if d >= 0:
                    self.mobility[col][:, d] = np.minimum(self.mobility[col][:, d], free)

        for w in self.mobility:
            edge = minimum_filter1d(w, 11, axis=0, mode='nearest')
            w[:] = np.minimum(w, gaussian_filter1d(edge, 2.8, axis=0, mode='nearest'))

    def measure(self, z, changed=None, prior=None, witness=False):
        w = z['world']
        f = self.n
        depth, near = [np.full((f, self.g + 1), np.inf) for _ in range(2)]
        if witness:
            hit = np.zeros((f, self.g, 3))
            normal = np.zeros_like(hit)
            bone = np.zeros((f, self.g), dtype=int)
        if prior is not None:
            depth[:] = prior[0]
            near[:] = prior[1]
            near[changed] = np.inf
            depth[changed] = np.inf
        if changed is None:
            changed = np.ones_like(depth, dtype=bool)
        for col, b, v, samp in self.parts:
            frames = np.flatnonzero(changed[:, col])
            if not len(frames):
                continue
            xyz = w[frames, b, :3]
            p = h.mv(self.r[frames].transpose(0, 2, 1), xyz - self.o[frames]) - self.center
            r = self.r[frames].transpose(0, 2, 1) @ h.mat(w[frames, b, 3:7])
            r = r * w[frames, b, None, 7:10]
            half = self.half[:, None]
            if len(samp):
                d = abs(r @ samp.T + p[..., None]) - half
                dist = np.maximum(d.max(1) * -1., np.linalg.norm(d.clip(min=0.), axis=1))
                near[frames, col] = np.minimum(near[frames, col], dist.min(1))
            # Reject a link only when every vertex lies beyond a common
            # separating box face. Full vertex depth is still used on the rest.
            if col == self.g:
                continue
            lo, hi = v.min(0), v.max(0)
            mid, span = .5 * (lo + hi), .5 * (hi - lo)
            pc = p + r @ mid
            radii = abs(r) @ span
            separation = abs(pc) - radii - self.half
            index = np.flatnonzero(separation.max(1) < 1e-8)
            if not len(index):
                continue
            cols = separation[index].argmax(1)
            sign = np.sign(pc[index, cols])
            axis = r[index, cols, :] * sign[:, None]
            offsets = p[index, cols] * sign - self.half[cols]
            # More precise support test for the selected separating plane.
            check = (axis @ v.T).min(1) + offsets
            index = index[check < 1.e-8]
            frames = frames[index]
            p = p[index]
            r = r[index]
            # Full surface vertices, bounded peak memory.
            for a in range(0, len(frames), 64):
                sec = slice(a, a + 64)
                i = frames[sec]
                d = abs(r[sec] @ v.T + p[sec, ..., None]) - half
                margin = np.maximum(np.maximum(d[:, 0], d[:, 1]), d[:, 2])
                floor = margin.min(1)
                if witness:
                    mask = (floor < depth[i, col]) & (floor < 0.)
                    if mask.any():
                        row = i[mask]
                        vertex = margin[mask].argmin(1)
                        point = h.mv(r[sec][mask], v[vertex]) + p[sec][mask]
                        axis = np.argmax(abs(point) - self.half, axis=1)
                        sign = np.sign(point[np.arange(len(axis)), axis])
                        norm = np.eye(3)[axis] * sign[:, None]
                        hit[row, col] = h.mv(self.r[row], point + self.center) + self.o[row]
                        normal[row, col] = h.mv(self.r[row], norm)
                        bone[row, col] = b
                depth[i, col] = np.minimum(depth[i, col], floor)
        if witness:
            return depth, near, (hit, normal, bone)
        return depth, near

    def failures(self, before, after):
        d0, s0 = before
        d1, s1 = after
        blocked = (d1[:, :self.g] < np.minimum(d0[:, :self.g], 0) - 1.e-8)
        base, current = s0.min(1), s1.min(1)
        released = self.active & (base < 1.8) & (current > base + .00998)
        approached = ~self.active & (current < 1.8) & (base > current + .00998)
        return blocked, released, approached

    def project(self, z, result, before, active=None, prior=None):
        current = self.measure(result, active, prior, witness=True)
        active = np.ones((self.n, self.g + 1), dtype=bool) if active is None else active.copy()
        counts = []
        for trial in range(14):
            # Local minimum driver correction in the contact normal direction.
            # The penetrating link is part of the Jacobian only up to its
            # corresponding pivot. Corrections are constrained by actual limits.
            d, near, (hit, normal, bone) = current
            lower = np.minimum(before[0], 0.)
            bad = (d < lower - 1.e-8) & active
            if not bad.any():
                break
            counts.append(int(bad.sum()))
            active[:] = False
            for k, c in enumerate(self.groups.values()):
                rows = np.flatnonzero(bad[:, k])
                if not len(rows):
                    continue
                q = result['finger_angles'][:, c.idx].astype(float)
                delta = q - c.q
                p, t = c.fk(delta)
                axes = h.mv(t[rows], c.axes[rows])
                arm = hit[rows, k, None] - p[rows]
                valid = np.arange(len(c.ids)) <= np.searchsorted(c.ids, bone[rows, k, None])
                J = h.dot(np.cross(axes, arm), normal[rows, k, None]) * valid
                J = J @ c.velocity
                margin = lower[rows, k] - d[rows, k] + .006
                max_change = np.maximum(.03, np.minimum(.18, .75 * np.linalg.norm(delta[rows], axis=1)))
                fix = np.zeros_like(delta)
                # Active-set projection across limited and coupled hinges.
                for _ in range(len(c.idx)):
                    residual = margin - h.dot(J, fix[rows])
                    free = np.where(J >= 0, c.hi - q[rows] - fix[rows], q[rows] + fix[rows] - c.lo) > 1.e-7
                    grad = J * free * self.mobility[k][rows]
                    du = grad * (residual / (h.dot(grad, grad) + .00002))[:, None]
                    fix[rows] = np.clip(q[rows] + fix[rows] + du, c.lo, c.hi) - q[rows]
                fix[rows] = np.clip(fix[rows], -max_change[:, None], max_change[:, None])
                if trial < 2 and prior is None:
                    # Smooth the adjustment only within the moving support.
                    kernel = gaussian_filter1d(fix, 1.7, axis=0, mode='nearest')
                    smooth = np.any(abs(delta) > 1.e-5, axis=1)
                    fix[smooth] = kernel[smooth] * self.mobility[k][smooth]
                active[:, k] = np.any(fix != 0., axis=1)
                result['world'][:, c.ids] = z['world'][:, c.ids]
                c.write(result, delta + fix)
            current = self.measure(result, active, current[:2], witness=True)
        return counts, current[:2]

    def condition(self, z, result, target):
        # Fit relative opposition with a change penalty. A hand already near
        # the observed opposition needs little additional motion. Smooth in
        # actuator space and solve penetration on the resulting path.
        thumb = self.groups['thumb']
        middle = self.groups['middle']
        def direction(w, c):
            return h.unit(w[:, c.ids[-1], :3] - w[:, c.ids[0], :3])
        a = direction(z['world'], thumb)
        m = direction(z['world'], middle)
        prior = np.arccos(np.clip(h.dot(a, m), -1, 1))
        mismatch = abs(gaussian_filter1d(prior - target, 3, mode='nearest'))
        trust = 1. - np.exp(-(mismatch / .30)**2)
        anchor = result['finger_angles'][:, thumb.idx] - thumb.q
        mobile = self.mobility[list(self.groups).index('thumb')]
        delta = anchor * trust[:, None] * mobile
        axis = direction(result['world'], middle)
        goal = gaussian_filter1d(target, 2.4, mode='nearest')
        for _ in range(6):
            p, t = thumb.fk(delta)
            lever = p[:, -1, None] - p
            jac = np.cross(h.mv(t, thumb.axes), lever).transpose(0, 2, 1) @ thumb.velocity
            v = p[:, -1] - p[:, 0]
            u = h.unit(v)
            cos = h.dot(u, axis).clip(-1., 1.)
            grad = (u * cos[:, None] - axis) / np.sqrt((1 - cos * cos).clip(min=.0001))[:, None]
            J = h.mv(jac.transpose(0, 2, 1), grad) / np.linalg.norm(v, axis=1, keepdims=True)
            J *= mobile
            gap = goal - np.arccos(cos)
            step = J * (gap / (h.dot(J, J) + .055))[:, None]
            delta += np.clip(step, -.15, .15)
            delta = np.clip(delta, (thumb.lo - thumb.q) * mobile, (thumb.hi - thumb.q) * mobile)
            delta = gaussian_filter1d(delta, 2.0, axis=0, mode='nearest')
        delta = np.clip(thumb.q + delta, thumb.lo, thumb.hi) - thumb.q
        delta = np.clip(delta, (thumb.lo - thumb.q) * mobile, (thumb.hi - thumb.q) * mobile)
        result['world'][:, thumb.ids] = z['world'][:, thumb.ids]
        thumb.write(result, delta)
        palm = z['parents'][thumb.ids[0]]
        points = self.model.get('v' + str(palm), ())
        changes = [result['finger_angles'][:, c.idx] - c.q for c in self.groups.values()]
        count = h.self_guard(self.groups, palm, points, z['world'].astype(float), changes)
        if count:
            for c, du in zip(self.groups.values(), changes):
                result['world'][:, c.ids] = z['world'][:, c.ids]
                c.write(result, du)
        return count

    def proximity(self, z, result, before, current):
        # Correct isolated near-contact violations locally before fading.
        for attempt in range(5):
            _, off, on = self.failures(before, current)
            if not (off.any() or on.any()):
                break
            edited = np.zeros_like(before[0], bool)
            for k, c in enumerate(self.groups.values()):
                rows = np.flatnonzero((off & (before[1].argmin(1) == k)) | (on & (current[1].argmin(1) == k)))
                if not len(rows):
                    continue
                delta = result['finger_angles'][:, c.idx] - c.q
                p, t = c.fk(delta)
                dmin = np.full(len(rows), np.inf)
                J = np.zeros_like(delta[rows])
                for g, b, v, samp in self.parts:
                    if k != g or not len(samp):
                        continue
                    w = result['world'][rows, b]
                    xyz = w[:, None, :3] + (samp * w[:, None, 7:10]) @ h.mat(w[:, 3:7]).transpose(0, 2, 1)
                    points = (xyz - self.o[rows, None]) @ self.r[rows]
                    sd = abs(points) - self.half
                    d = np.maximum(np.linalg.norm(sd.clip(min=0.), axis=2), -sd.max(2))
                    rr = np.arange(len(rows))
                    j = d.argmin(1)
                    hit = d[rr, j] < dmin
                    if not hit.any():
                        continue
                    dmin[hit] = d[rr, j][hit]
                    vtx = points[rr, j]
                    normal = h.unit(vtx - np.clip(vtx, -self.half, self.half))
                    inside = np.linalg.norm(normal, axis=1) < .1
                    if inside.any():
                        ax = sd[rr, j].argmax(1)
                        normal[inside] = (-np.eye(3)[ax] * np.sign(vtx[rr, ax, None]))[inside]
                    axes = h.mv(t[rows], c.axes[rows])
                    diff = xyz[rr, j, None] - p[rows]
                    jac = h.dot(np.cross(axes, diff), h.mv(self.r[rows], normal)[:, None])
                    jac[:, c.ids.index(b) + 1:] = 0.
                    J[hit] = (jac @ c.velocity)[hit]
                q = delta[rows] + c.q[rows]
                target = np.minimum(1.801, before[1][rows].min(1) - np.where(on[rows], .006, -.006))
                shift = target - dmin
                allow = np.where(J * shift[:, None] > 0, c.hi - q, q - c.lo) > 1.e-7
                J *= allow
                fix = J * (shift / (h.dot(J, J) + .000001))[:, None]
                delta[rows] += np.clip(fix, -.055, .055)
                result['world'][:, c.ids] = z['world'][:, c.ids]
                c.write(result, delta)
                edited[rows, k] = True
            _, current = self.project(z, result, before, edited, current)
        return current

    def regularize(self, z, result, before, current):
        # Diffuse only short-lived spikes in corrected driver trajectories.
        for _ in range(2):
            edited = np.zeros_like(before[0], bool)
            for k, c in enumerate(self.groups.values()):
                d = result['finger_angles'][:, c.idx] - c.q
                target = gaussian_filter1d(d, 2.1, axis=0, mode='nearest')
                ratio = np.clip(np.max(abs(target - d), axis=1) / .04 - .25, 0., 1.)
                weight = gaussian_filter1d(ratio, 1.5, mode='nearest')
                if not weight.any():
                    continue
                new = d + weight[:, None] * (target - d) * self.mobility[k]
                edited[:, k] = (new != d).any(1)
                result['world'][:, c.ids] = z['world'][:, c.ids]
                c.write(result, new)
            _, current = self.project(z, result, before, edited, current)
        return self.proximity(z, result, before, current)

    def guard(self, z, candidate, target):
        before = self.measure(z)
        result = h.clone(candidate)
        own = self.condition(z, result, target)
        alpha = np.ones((self.n, self.g))
        zero = np.zeros_like(alpha, dtype=bool)
        counts, current = self.project(z, result, before)
        current = self.regularize(z, result, before, current)
        q = [result['finger_angles'][:, c.idx] - c.q for c in self.groups.values()]
        steps = []
        for trial in range(24):
            bad, released, approached = self.failures(before, current)
            if not (bad.any() or released.any() or approached.any()):
                break
            # Restore a lost contact on the digit that was holding it.
            # A release caused by a fixed palm would be an implementation error.
            for mask, state in ((released, before), (approached, current)):
                cols = state[1][mask].argmin(1)
                assert (cols < self.g).all()
                bad[mask, cols] = True
            steps.append(bad.sum(0).tolist())
            zero |= bad
            prior = alpha.copy()
            for i, c in enumerate(self.groups.values()):
                if not bad[:, i].any():
                    continue
                x = np.clip((distance_transform_edt(~zero[:, i]) - 1.) / 13., 0, 1)
                alpha[:, i] = x**3 * (10 + x * (-15 + 6 * x))
                # If a partial pose remains infeasible, advance only that
                # digit's fade. No other finger is discarded along with it.
                if trial == 23:
                    alpha[:, i] = 0.
                values = result['finger_angles'][:, c.idx] - c.q
                update = prior[:, i] != alpha[:, i]
                values[update] = q[i][update] * alpha[update, i, None]
                result['world'][:, c.ids] = z['world'][:, c.ids]
                c.write(result, values)
            edited = np.column_stack([prior != alpha, np.zeros(self.n, dtype=bool)])
            _, current = self.project(z, result, before, edited, current)
        if any(b.any() for b in self.failures(before, current)):
            raise AssertionError('unresolved fingertip geometry')
        return result, dict(restrained=own, projected=counts, steps=steps, unchanged=(alpha == 0).sum(0).tolist(), mean_alpha=alpha.mean(0).round(3).tolist())


def source_angle(raw, side):
    names = [str(n).lower() for n in raw['joint_names']]
    def axis(d):
        return (raw['positions'][:, names.index(side + 'hand' + d + '3')] -
                raw['positions'][:, names.index(side + 'hand' + d + '1')])
    a, b = axis('thumb'), axis('middle')
    norms = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    if not np.all(norms > 1.e-10):
        raise ValueError('Degenerate source hand')
    return np.deg2rad(np.rad2deg(np.arccos(np.clip((a * b).sum(axis=-1) / norms, -1, 1))))


def support(z, raw, scale):
    if 'finger_angles' not in z:
        return None
    v = raw['object_vertices'] * np.array([100., -100., 100.]) * float(scale)
    f = raw['object_faces']
    if v.shape != (8, 3) or f.shape != (12, 3):
        return None
    edges = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    if not (np.unique(edges, axis=0, return_counts=True)[1] == 2).all():
        return None
    center = v.mean(0)
    labels = np.sign(v - center)
    if len(np.unique(labels, axis=0)) != 8 or np.any(labels == 0):
        return None
    a, _, b = np.linalg.svd((v - center).T @ labels)
    local = abs((v - center) @ (a @ b))
    if np.any(local.min(0) < .01) or np.ptp(local, axis=0).max() >= .0001:
        return None
    hull = ConvexHull(v)
    tri = v[f]
    distance = tri.mean(1) @ hull.equations[:, :3].T + hull.equations[:, 3]
    area = .5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
    if (distance.max(1) < -.00002).any() or abs(area - hull.area) > hull.area * 1e-5:
        return None
    box = h.Surface(z, raw, scale)
    box.vertices = v
    return box


def apply(z, candidate, raw, flags, scale, model, hands):
    box = support(z, raw, scale)
    if box is None:
        return candidate, dict(applied=False, reason='no_rigid_drivers_or_box')
    surfaces = []
    for skin in hands:
        w = skin.weights
        if not (((w != 0).sum(1) == 1).all() and ((w == 1.).sum(1) == 1).all()):
            return candidate, dict(applied=False, reason='weighted_skin')
        mask = w != 0
        links = skin.map[skin.ids[mask]]
        points = skin.local[mask] * [100., -100., 100.]
        surfaces.append((links, points))
    assert len(surfaces) == 2
    diag = dict(applied=True)
    for s, (side, groups) in enumerate(h.specs(z, model)):
        guard = BoxHand(z, groups, *surfaces[s], box, flags[:, s], model)
        candidate, diag[side] = guard.guard(z, candidate, source_angle(raw, side))
    return candidate, diag
