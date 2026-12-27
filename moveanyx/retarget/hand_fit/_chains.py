"""Palm-relative finger transfer, in UE cm. No changes proximal to the fingers.

The caller supplies calibrated axes, limits, couplings and local supports.
Mesh samples are an optimization proxy. Final evaluation uses the independent
surface measurements of the benchmark.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

DIGITS = ('index', 'middle', 'ring', 'pinky', 'thumb')


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def dot(a, b):
    return (a * b).sum(-1)


def mv(r, v):
    return (r @ v[..., None])[..., 0]


def basis(p, wrist, index, middle):
    radial = unit(p[:, index] - p[:, middle])
    x = p[:, middle] - p[:, wrist]
    forward = unit(x - radial * dot(x, radial)[:, None])
    return np.stack([forward, radial, np.cross(forward, radial)], -1)


def mat(q):
    return Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(q.shape[:-1] + (3, 3))


def specs(z, k):
    names = z['names']
    for side in ('left', 'right'):
        groups = {}
        for digit in DIGITS:
            ids = [j for j, b in enumerate(names) if b.lower().startswith((side + '_', side[0] + '_')) and digit in b.lower()]
            if ids:
                if not np.array_equal(z['parents'][ids[1:]], ids[:-1]):
                    raise ValueError(f'Expected a serial {side} {digit} chain')
                groups[digit] = Chain(z, k, ids)
        if not {'index', 'middle', 'thumb'} <= groups.keys():
            raise ValueError(f'{side} requires index, middle, and thumb chains')
        yield side, groups


class Chain:
    """Forward kinematics from existing link frames, including coupled joints."""
    def __init__(self, z, k, ids):
        self.ids = ids
        row = {b: (d, a) for b, d, a in zip(k['bone'], k['driver'], k['axis'])}
        self.idx = sorted(set(row[b][0] for b in ids if b in row))
        self.q = z['finger_angles'][:, self.idx].astype(float)
        self.lo, self.hi = k['limits'][self.idx].T
        self.drivers = [self.idx.index(row[b][0]) if b in row else -1 for b in ids]
        self.points = [k.get('v' + str(b), np.zeros((1, 3))) for b in ids]
        w = z['world'][:, ids]
        self.p = w[..., :3].astype(float)
        self.r = mat(w[..., 3:7])
        self.axes = mv(self.r, np.array([row.get(b, (0, np.zeros(3)))[1] for b in ids]))
        self.velocity = np.zeros((len(ids), len(self.idx)))
        for i, d in enumerate(self.drivers):
            if d >= 0:
                self.velocity[i, d] = 1.

    def fk(self, delta):
        a = self.axes * delta[:, self.drivers, None]
        turn = Rotation.from_rotvec(a.reshape(-1, 3)).as_matrix().reshape(self.r.shape)
        pos = np.empty_like(self.p)
        pos[:, 0] = self.p[:, 0]
        for i in range(1, len(self.ids)):
            pos[:, i] = pos[:, i - 1] + mv(turn[:, i - 1], self.p[:, i] - self.p[:, i - 1])
            turn[:, i] = turn[:, i - 1] @ turn[:, i]
        return pos, turn

    def write(self, out, delta):
        q = out['finger_angles']
        q[:, self.idx] = np.where(delta == 0., self.q, np.clip(self.q + delta, self.lo, self.hi))
        delta = q[:, self.idx].astype(float) - self.q
        p, t = self.fk(delta)
        world = out['world']
        live = np.flatnonzero(np.any(delta != 0, axis=1))
        if not len(live):
            return
        ix = np.ix_(live, self.ids)
        quat = Rotation.from_matrix((t[live] @ self.r[live]).reshape(-1, 3, 3)).as_quat().reshape(len(live), -1, 4)
        quat *= np.where(dot(quat, world[ix][..., 3:7]) < 0, -1, 1)[..., None]
        world[live[:, None], self.ids, :3] = p[live]
        world[live[:, None], self.ids, 3:7] = quat

    def solve(self, goal, distal):
        # Fit the chord, plus a weaker distal orientation for terminal hinges
        # whose origin does not move when the last joint is actuated.
        delta = np.zeros_like(self.q)
        identity = np.eye(len(self.idx))
        terminal = self.points[-1]
        if len(terminal) > 1 and np.ptp(terminal, axis=0).max() > 1.:
            tail = terminal[np.linalg.norm(terminal, axis=1).argsort()[-6:]].mean(0)
            v = mv(self.r[:, -1], unit(tail))
            use = len(self.ids)
        else:
            # Offset of the final marker from its last distinct ancestor.
            use = next(i for i in range(len(self.ids) - 1, 0, -1) if
                       np.linalg.norm(self.p[0, -1] - self.p[0, i - 1]) > .1)
            v = unit(self.p[:, -1] - self.p[:, use - 1])
        for _ in range(8):
            p, t = self.fk(delta)
            axis = mv(t, self.axes)
            tip = p[:, -1]
            chord = tip - p[:, 0]
            length = np.maximum(np.linalg.norm(chord, axis=-1, keepdims=True), .01)
            x = chord / length
            j = np.cross(axis, tip[:, None] - p) / length[:, None]
            j -= x[:, None] * dot(j, x[:, None])[..., None]
            jac = j.transpose(0, 2, 1) @ self.velocity
            end = mv(t[:, use - 1], v)
            jac2 = np.cross(axis[:, :use], end[:, None]).transpose(0, 2, 1) @ self.velocity[:use]
            A = jac.transpose(0, 2, 1) @ jac + .10 * (jac2.transpose(0, 2, 1) @ jac2)
            b = mv(jac.transpose(0, 2, 1), goal - x) + .10 * mv(jac2.transpose(0, 2, 1), distal - end)
            b -= .028 * delta
            step = np.linalg.solve(A + .09 * identity, b[..., None])[..., 0]
            step *= np.minimum(1., .32 / np.maximum(abs(step).max(1, keepdims=True), 1e-8))
            delta = np.clip(self.q + delta + step, self.lo, self.hi) - self.q
        return gaussian_filter1d(delta, 2.6, axis=0, mode='nearest')

    def surface(self, p, t, count):
        world = t @ self.r
        cloud = []
        for i, v in enumerate(self.points):
            if len(v) > count:
                v = v[np.linspace(0, len(v) - 1, count, dtype=int)]
            cloud.append(p[:, i, None] + v @ world[:, i].transpose(0, 2, 1))
        return np.concatenate(cloud, axis=1)


def clone(z):
    return dict(z, world=z['world'].copy(), finger_angles=z['finger_angles'].copy())


def blend(z, candidate, alpha, model):
    """Per-frame, per-side driver interpolation followed by exact FK."""
    if 'finger_angles' not in z:
        return z
    out = clone(z)
    alpha = np.asarray(alpha, float)
    if alpha.shape != (len(z['world']), 2) or not np.all((alpha >= 0) & (alpha <= 1)):
        raise ValueError('Expected two [0, 1] weights per frame')
    for s, (_, groups) in enumerate(specs(z, model)):
        for c in groups.values():
            c.write(out, (candidate['finger_angles'][:, c.idx] - c.q) * alpha[:, s, None])
            for a, src in ((0., z), (1., candidate)):
                rows = np.flatnonzero(alpha[:, s] == a)
                for field, j in (('world', c.ids), ('finger_angles', c.idx)):
                    ix = np.ix_(rows, j)
                    out[field][ix] = src[field][ix]
    return out


class Surface:
    def __init__(self, z, source, scale):
        self.o = z['objects'][:, :3]
        self.r = mat(z['objects'][:, 3:7])
        v = source['object_vertices'] * np.array([100., -100., 100.]) * float(scale)
        self.lo, self.hi = v.min(0), v.max(0)
        self.box = v.shape == (8, 3) and np.minimum(abs(v - self.lo), abs(v - self.hi)).max() < .05
        if not self.box:
            tri = v[source['object_faces']]
            self.tree = cKDTree(np.vstack([v, tri.mean(1)]))

    def box_guard(self, c, delta, active):
        # Constrain the actual support with a one-sided linearization of
        # the local surface gap. Recompute the closest link and face at every
        # iteration; a blocked driver can be traded for another on this digit.
        n = len(delta)
        sample = [v if len(v) <= 44 else v[np.linspace(0, len(v) - 1, 44, dtype=int)] for v in c.points]
        ids = np.repeat(np.arange(len(sample)), [len(v) for v in sample])
        ii = np.arange(n)
        center, half = (self.lo + self.hi) * .5, (self.hi - self.lo) * .5
        def test(values, jacobian=False):
            p, t = c.fk(values)
            pos = (p - self.o[:, None]) @ self.r - center
            rot = ((t @ c.r).transpose(0, 1, 3, 2)) @ self.r[:, None]
            # xyz kept separate for contiguous reductions over vertices.
            xyz = np.concatenate([pos[:, i, :, None] + rot[:, i].transpose(0, 2, 1) @ v.T
                                  for i, v in enumerate(sample)], axis=-1)
            dist = np.abs(xyz) - half[:, None]
            margins = np.maximum(np.maximum(dist[:, 0], dist[:, 1]), dist[:, 2])
            k = margins.argmin(1)
            d = margins[ii, k]
            if not jacobian:
                return d
            axis = mv(t, c.axes) @ self.r
            col = dist[ii, :, k].argmax(1)
            x = xyz[ii, :, k]
            normal = np.eye(3)[col] * np.sign(x[ii, col, None])
            proj = dot(np.cross(axis, x[:, None] - pos), normal[:, None])
            proj *= np.arange(len(c.ids)) <= ids[k, None]
            return d, proj @ c.velocity
        baseline = test(np.zeros_like(delta))
        down = np.minimum(baseline - .002, np.where(active, .095, 1.8))
        up = np.where(active & (baseline < .6), np.maximum(.21, baseline + .012), np.inf)
        # Reallocate blocked motion to tangential degrees of freedom before
        # the final attenuation. Buffer small sampling and interpolation errors.
        values = delta.copy()
        if len(c.idx) > 1:
            for _ in range(5):
                d, j = test(values, True)
                shift = np.clip(d, down + .025, up - .015) - d
                if np.max(abs(shift)) < .002:
                    break
                fix = j * (shift / (dot(j, j) + .004))[:, None]
                values = np.clip(c.q + values + fix.clip(-.4, .4), c.lo, c.hi) - c.q
            values = np.clip(c.q + gaussian_filter1d(values, 2.3, axis=0), c.lo, c.hi) - c.q
        amount = np.ones(n)
        for _ in range(4):
            d = test(values * amount[:, None])
            ok = (d >= down) & (d <= up)
            if ok.all():
                break
            amount[~ok] *= .56
        amount[~ok] = 0.
        envelope = minimum_filter1d(amount, size=7, mode='nearest')
        amount = np.minimum(amount, gaussian_filter1d(envelope, 2.8, mode='nearest'))
        return values * amount[:, None]

    def guard(self, chain, delta, active):
        # Keep existing near contacts on this digit, and reject newly
        # obstructed movement. Open scans use near-surface correspondences,
        # not a closed-volume sign assumption.
        if self.box:
            return self.box_guard(chain, delta, active)
        def local(a):
            p, t = chain.fk(delta * a[:, None])
            return (chain.surface(p, t, 10) - self.o[:, None]) @ self.r
        n = len(delta)
        base = local(np.zeros(n))
        dist, i = self.tree.query(base, distance_upper_bound=12.)
        ref = self.tree.data[i.clip(max=len(self.tree.data) - 1)]
        normal = unit(base - ref)
        def gap(x):
            # A point crossed its tangent plane if the projected gap is negative.
            proj = dot(x - ref, normal)
            return np.minimum(np.where(dist < 2., proj, np.inf).min(1),
                              self.tree.query(x, distance_upper_bound=3.)[0].min(1))
        d0 = gap(base)
        down = np.minimum(d0 - .008, np.where(active, .07, 1.6))
        up = np.where(active & (d0 < .58), np.maximum(.38, d0 + .025), np.inf)
        amount = np.ones(n)
        for _ in range(4):
            x = local(amount)
            d = gap(x)
            ok = (d >= down) & (d <= up)
            if ok.all():
                break
            amount[~ok] *= .54
        amount[~ok] = 0.
        # A conservative lower envelope on both sides of a tight frame.
        envelope = minimum_filter1d(amount, size=7, mode='nearest')
        amount = np.minimum(amount, gaussian_filter1d(envelope, 2.4, mode='nearest'))
        return delta * amount[:, None]


def self_guard(groups, palm, points, world, deltas):
    """Approximate finger/palm collisions by fitting phalanx spheres.

    Each sphere tracks a single rigid link. Assess each pair against its own
    input clearance to avoid penalizing an intentionally embedded knuckle.
    """
    n = len(world)
    group = []
    center = []
    radii = []
    links = []
    labels = list(groups)
    for digit, c in groups.items():
        for bone, v in zip(c.ids, c.points):
            if len(v) < 5:
                continue
            _, _, r = np.linalg.svd(v - v.mean(0), full_matrices=False)
            u = v @ r.T
            lo, hi = u.min(0), u.max(0)
            radius = .40 * min((hi - lo)[1:])
            if radius < .34:
                continue
            a = (lo + hi) * .5
            edge = max(0., .5 * (hi[0] - lo[0]) - radius)
            for t in np.linspace(-edge, edge, 3 if edge > 1.2 else 2 if edge > .15 else 1):
                center.append((a + [t, 0., 0.]) @ r)
                group.append(labels.index(digit))
                links.append(bone)
                radii.append(radius)
    if not center:
        return 0
    # Fixed palm, narrow side, and long side of each phalanx all covered.
    if len(points) > 4:
        _, _, r = np.linalg.svd(points - points.mean(0), full_matrices=False)
        u = points @ r.T
        lo, hi = u.min(0), u.max(0)
        radius = .31 * (hi - lo)[2]
        if radius > .4:
            for x in np.linspace(lo[0] + radius, hi[0] - radius, 4):
                for y in np.linspace(lo[1] + radius, hi[1] - radius, 3):
                    group.append(-1)
                    links.append(palm)
                    radii.append(radius)
                    center.append(np.array([x, y, .5 * (lo[2] + hi[2])]) @ r)
    group = np.array(group)
    radius = np.array(radii)
    i, j = np.nonzero(np.triu(group[:, None] != group, 1))
    # Root hinges and metacarpal links are intentionally enclosed by the palm.
    fixed_adjacent = [b for c in groups.values() for b in c.ids[:min(2, len(c.ids) - 1)]]
    keep = ~((group[j] < 0) & np.isin(np.array(links)[i], fixed_adjacent))
    i, j = i[keep], j[keep]
    if not len(i):
        return 0
    p = world[:, links, :3] + mv(mat(world[:, links, 3:7]), np.array(center))
    def d2(x):
        # Gram expansion avoids materializing the per-pair xyz tensor.
        norm = dot(x, x)
        return norm[:, i] + norm[:, j] - 2 * (x @ x.transpose(0, 2, 1))[:, i, j]
    target = np.minimum((radius[i] + radius[j])**2, d2(p)) - .015
    proposed = p.copy()
    amount = np.ones((n, len(groups)))
    for trial in range(5):
        for k, c in enumerate(groups.values()):
            pos, turn = c.fk(deltas[k] * amount[:, k, None])
            for m, b in enumerate(c.ids):
                idx = np.where(np.asarray(links) == b)[0]
                if not len(idx):
                    continue
                proposed[:, idx] = pos[:, m, None] + mv(turn[:, m, None], p[:, idx] - c.p[:, m, None])
        bad = d2(proposed) < target
        if not bad.any():
            break
        for k, c in enumerate(groups.values()):
            hit = bad[:, (group[i] == k) | (group[j] == k)].any(1)
            if hit.any():
                a = amount[:, k].copy()
                a[hit] *= .58 if trial < 3 else 0.
                envelope = minimum_filter1d(a, 5, mode='nearest')
                amount[:, k] = np.minimum(a, gaussian_filter1d(envelope, 2., mode='nearest'))
    for k in range(len(groups)):
        deltas[k] *= amount[:, k, None]
    return int((amount < .999).any(1).sum())


def refine(z, source, flags, model, scale):
    if 'finger_angles' not in z:
        return z, dict(mode='identity', reason='no_finger_drivers')
    out = clone(z)
    flags = np.asarray(flags, bool)
    world = z['world'][..., :3]
    assert flags.shape == (len(world), 2)
    src = source['positions'] * np.array([100., -100., 100.])
    names = [str(b).lower() for b in source['joint_names']]
    surface = Surface(z, source, scale)
    diagnostics = dict(mode='palm_space', geometry='box' if surface.box else 'scan')
    for s, (side, groups) in enumerate(specs(z, model)):
        def index(d):
            return names.index(side + 'hand' + d)
        source_frame = basis(src, index(''), index('index1'), index('middle1'))
        palm = z['parents'][groups['index'].ids[0]]
        hand_frame = basis(world, palm, groups['index'].ids[0], groups['middle'].ids[0])
        mapping = hand_frame @ source_frame.transpose(0, 2, 1)
        goals = []
        deltas = []
        for digit, c in groups.items():
            def target(b):
                return mv(mapping, unit(src[:, index(digit + '3')] - src[:, index(digit + b)]))
            goal = target('1')
            fit = goal
            if digit == 'thumb':
                # Preserve opposition when the object stops the middle finger
                # short of the source flexion. Blend the measured palm direction
                # with its projection onto the source opposition cone.
                m = groups['middle'].ids
                middle = unit(out['world'][:, m[-1], :3] - out['world'][:, m[0], :3])
                cos = dot(goal, mv(mapping, unit(src[:, index('middle3')] - src[:, index('middle1')]))).clip(-1., 1.)
                radial = unit(goal - middle * dot(goal, middle)[:, None])
                cone = middle * cos[:, None] + radial * np.sqrt(1 - cos * cos)[:, None]
                fit = unit(.40 * goal + .60 * cone)
            delta = c.solve(fit, target('2'))
            delta = np.clip(c.q + delta, c.lo, c.hi) - c.q
            delta = surface.guard(c, delta, flags[:, s])
            if digit == 'middle':
                c.write(out, delta)
            goals.append(goal)
            deltas.append(delta)
        k = model
        count = self_guard(groups, palm, k.get('v' + str(palm), ()), z['world'].astype(float), deltas)
        diagnostics['self_' + side] = dict(attenuated=count)
        errors = []
        for c, delta, goal in zip(groups.values(), deltas, goals):
            # Overwrite all frames including those returned to the input pose.
            out['world'][:, c.ids] = z['world'][:, c.ids]
            c.write(out, delta)
            def error(w):
                direction = unit(w[:, c.ids[-1], :3] - w[:, c.ids[0], :3])
                return np.rad2deg(np.arccos(dot(direction, goal).clip(-1., 1.))).mean()
            errors.append([error(z['world']), error(out['world'])])
        diagnostics[side] = dict(mean_direction_deg=np.mean(errors, axis=0).tolist(),
                                 thumb_direction_deg=np.array(errors[-1]).tolist())
    return out, diagnostics
