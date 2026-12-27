"""Bounded, endpoint-locked walking posture correction.

Only geometry, source kinematics and calibrated mechanical limits are used.
Neither task names, edited frame intervals nor collected evaluation values
participate in the correction. A failed independent audit returns the input.
"""

import igl
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, minimum_filter1d

from . import gait, posture
from .articulation import constrained_step, differences
from .box_posture import _bounded
from .gait import NS, F, angles, exp, flex, log, mat, mv, norm, quintic, tr, unit


def prepare(z, src, model, rig, scale):
    model = posture.complete(z, model, rig.binding, rig.urdf)
    g = gait.setup_walk(NS(z=z, src=src, m=model, rig=rig, scale=scale))
    if g is None:
        return None
    c = g.c
    # Full gait windows, without a binary cut on wrist-to-thigh axis distance.
    # A close hand can be safe if the actual shell is narrow on that side.
    bend = np.rad2deg(g.src.mean(1))
    lean = angles(g.source_axis)
    upright = quintic((42.0 - bend) / 22.0) * quintic((33.0 - lean) / 18.0)
    crouch = quintic((np.rad2deg(g.original.mean(1)) - 44.0) / 22.0)
    g.intent = g.alpha * upright * crouch
    if not np.any(g.intent > 0.6) or not (g.alpha > 0.95).any():
        return None
    g.movable = g.active.copy()
    g.support_margin = g.detail["distance_cm"] * 0.01
    if not np.all(np.isfinite(g.support_margin[g.active])):
        return None
    c.lock = g.wrist
    g.hands = set(gait.descendants(c))
    c.lock = g.feet
    g.shoes = set(gait.descendants(c))
    c.lock = g.fixed
    g.static = g.hands | g.shoes
    return g


class Shells:
    """Calibrated collision shells, cached for the duration of one solve."""

    def __init__(self, g):
        c = g.c
        d = g.d
        self.g = g
        self.mesh = gait.visuals(d.rig, tuple(c.names)).copy()
        self.axis = posture.collision_basis(c.names, d.m, self.mesh, d.z["world"])
        self.obj = len(c.names)
        self.mesh[self.obj] = gait.hier(
            np.ascontiguousarray(d.src["object_vertices"][d.src["object_faces"]] * d.scale)
        )
        self.object_rotation = mat(d.z["objects"][:, 3:7]) * F
        self.o = d.z["objects"][:, :3] * 0.01
        self.initial = self.transform(d.z)
        self.trees = {}
        self.samples = {}
        self.previous = {}

    def transform(self, z):
        R = np.concatenate(
            [mat(z["world"][:, :, 3:7]) @ self.axis, self.object_rotation[:, None]], axis=1
        )
        P = np.concatenate([z["world"][:, :, :3] * 0.01, self.o[:, None]], axis=1)
        bounds = {}
        for i, data in self.mesh.items():
            box = data[1][0]
            bounds[i] = P[:, i] + mv(R[:, i], box[:3]), mv(abs(R[:, i]), box[3:])
        return R, P, bounds

    def collide(self, i, j, view, check):
        R, P, boxes = view
        p, a = boxes[i]
        q, b = boxes[j]
        near = check & (np.abs(p - q) <= a + b + 1.0e-10).all(1)
        hits = np.zeros_like(check)
        if near.any():
            U = tr(R[near, i])
            hits[near] = gait.intersects(
                self.mesh[i], self.mesh[j], U @ R[near, j], mv(U, P[near, j] - P[near, i])
            )
        return hits

    def crossings(self, z, check):
        # Check the changing pairs to localize a constrained re-solve.
        # Fixed relative transforms still undergo the independent final audit.
        g = self.g
        c = g.c
        fixed = g.static | {self.obj}
        view = self.transform(z)
        hits = {}
        for i in self.mesh:
            for j in self.mesh:
                if i >= j or (i in fixed and j in fixed):
                    continue
                if j != self.obj and np.count_nonzero(c.mask[i] != c.mask[j]) <= 1:
                    continue
                active = g.active & check
                if (i, j) in self.previous:
                    active &= ~self.previous[i, j]
                if not active.any():
                    continue
                proposed = self.collide(i, j, view, active)
                if not proposed.any():
                    continue
                if (i, j) not in self.previous:
                    self.previous[i, j] = self.collide(i, j, self.initial, g.movable)
                added = proposed & ~self.previous[i, j]
                if added.any():
                    hits[i, j] = added
        return hits

    def samples_on(self, i):
        if i not in self.samples:
            tri = self.mesh[i][0]
            # Uniform spatial bins bound query count while retaining vertices
            # and triangle centroids on small fingers and knee covers.
            points = np.vstack((tri.reshape(-1, 3), tri.mean(1)))
            _, idx = np.unique(np.rint(points / 0.013), axis=0, return_index=True)
            self.samples[i] = points[idx]
        return self.samples[i]

    def tree_for(self, i):
        if i not in self.trees:
            V = np.ascontiguousarray(self.mesh[i][0].reshape(-1, 3), float)
            T = np.arange(len(V), dtype=np.int64).reshape(-1, 3)
            A = igl.AABB()
            A.init(V, T)
            self.trees[i] = (A, V, T)
        return self.trees[i]

    def gap(self, reference, query):
        """Nearest surface pair per frame across a group of probe meshes."""
        g = self.g
        c = g.c
        R, P, B = self.initial
        p, a = B[reference]
        gap = np.full(c.t, np.inf)
        X = np.zeros((c.t, 3))
        Y = X.copy()
        link = np.full(c.t, -1, int)
        for i in query:
            q, b = B[i]
            take = np.flatnonzero(g.movable & (np.abs(p - q) <= a + b + 0.065).all(1))
            if not len(take):
                continue
            tree, V, T = self.tree_for(reference)
            sample = self.samples_on(i)
            U = R[take, reference]
            local = (
                sample @ (tr(R[take, i]) @ U) + mv(tr(U), P[take, i] - P[take, reference])[:, None]
            )
            d, _, near = tree.squared_distance(V, T, np.ascontiguousarray(local.reshape(-1, 3)))
            d = np.sqrt(d.reshape(len(take), -1).clip(0.0))
            ids = np.arange(len(take)), d.argmin(1)
            keep = d[ids] < gap[take]
            frames = take[keep]
            if not len(frames):
                continue
            gap[frames] = d[ids][keep]
            X[frames] = mv(U[keep], near.reshape(local.shape)[ids][keep]) + P[frames, reference]
            Y[frames] = mv(U[keep], local[ids][keep]) + P[frames, reference]
            link[frames] = i
        return gap, X, Y, link


def proximity(g, geo):
    """Clearance-based damping and one-sided planes for the moving links."""
    c = g.c
    lower = []
    for b in sorted(geo.mesh):
        if b == geo.obj or b in g.static:
            continue
        if b == c.root or any(c.mask[b, 6 + c.bybone[h], 0] for h in g.hip):
            lower.append(b)
    wrist_cover = {c.par[h] for h in g.wrist} | {c.par[c.par[h]] for h in g.wrist}
    hand = sorted(set(geo.mesh) & g.hands)
    planes = []
    margin = np.full(c.t, np.inf)

    def plane(b, d, x, y):
        keep = d < 0.05
        if not keep.any():
            return
        local = mv(tr(c.rot[:, b]), x - c.orig[:, b])
        normal = unit(x - y)
        strength = quintic((0.05 - d) / 0.035)
        planes.append(NS(b=b, x=x, local=local, n=normal, d=d, strength=strength))

    for b in lower:
        d, x, y, _ = geo.gap(b, hand)
        margin = np.minimum(margin, d)
        plane(b, d, x, y)
    for b in sorted(set(geo.mesh) & (set(lower) | wrist_cover)):
        d, x, y, _ = geo.gap(geo.obj, [b])
        plane(b, d, y, x)
    # Avoid threshold chatter when the wrist grazes a protruding corner.
    sigma = max(1.0, 0.06 / g.dt)
    gap = minimum_filter1d(margin.clip(0.0, 0.075), max(1, int(round(0.08 / g.dt))))
    g.gap = margin
    g.damp = gaussian_filter1d(0.18 + 0.82 * quintic((gap - 0.005) / 0.038), sigma)
    g.planes = planes
    geo.trees.clear()
    geo.samples.clear()


def barrier(g, add):
    c = g.c
    for s in g.planes:
        pt = c.P[:, s.b] + mv(c.R[:, s.b], s.local)
        d = pt - s.x
        J = c.jac(s.b, pt)
        # Project only the inward component while a reliable normal exists.
        e = -(d * s.n).sum(1) - np.maximum(0.0, s.d - 0.005) * 0.40
        w = s.strength * (e > 0.0) * (s.d > 0.002)
        add((s.n[:, None] @ J) * w[:, None, None], (e.clip(0.0) * w)[:, None], 950.0)
        # When the normal is ambiguous, preserve this particular point.
        w = (s.d <= 0.002).astype(float)
        if w.any():
            add(J * w[:, None, None], -d * w[:, None], 510.0)


def offset(g):
    c = g.c
    return np.column_stack([c.p - g.p0, log(c.rootR @ tr(g.r0)), c.q - c.q0])


def endpoints(g):
    c = g.c
    J = []
    r = []
    for i in g.fixed:
        J.extend((c.jac(i, c.P[:, i]), 0.24 * tr(c.X * c.mask[i])))
        r.extend((c.orig[:, i] - c.P[:, i], 0.24 * log(c.rot[:, i] @ tr(c.R[:, i]))))
    return np.concatenate(J, axis=1), np.column_stack(r)


def apply(c, x):
    c.p += x[:, :3]
    c.rootR = exp(x[:, 3:6]) @ c.rootR
    c.q += x[:, 6:]
    c.fk()


def restore(g):
    c = g.c
    c.p = g.p0.copy()
    c.rootR = g.r0.copy()
    c.q = c.q0.copy()
    c.fk()


def limits(g, amount):
    c = g.c
    # Small trust region per joint, with an additional spherical bound
    # on the pelvis rotation in the continuous solve below.
    span = np.r_[0.047, 0.047, 0.059, [0.115] * 3, [np.deg2rad(11.0)] * c.n]
    lower = -span * amount[:, None]
    upper = span * amount[:, None]
    lower[:, 6:] = np.maximum(lower[:, 6:], np.minimum(0.0, c.lim[:, 0] - c.q0))
    upper[:, 6:] = np.minimum(upper[:, 6:], np.maximum(0.0, c.lim[:, 1] - c.q0))
    waist = np.flatnonzero(c.mask[g.torso, 6:, 0])
    lower[:, 6 + waist[1:]] = upper[:, 6 + waist[1:]] = 0.0
    for side in gait.sup.SIDES:
        r = c.bybone[c.ix[side + "_hip_roll_link"]]
        p = c.bybone[c.ix[side + "_hip_pitch_link"]]
        stop = np.min(np.abs(c.lim[r] - c.q0[:, r, None]), axis=1) < np.deg2rad(1.5)
        lower[stop, 6 + p] = 0.0
        lower[:, 6 + r] = np.maximum(lower[:, 6 + r], np.minimum(0.0, -0.33 - c.q0[:, r]))
        upper[:, 6 + r] = np.minimum(upper[:, 6 + r], np.maximum(0.0, 0.33 - c.q0[:, r]))
    return lower, upper


def posture_bounds(g, delta, add, eye):
    c = g.c
    line = c.P[:, g.shoulder].mean(1) - c.P[:, g.hip].mean(1)
    Jline = 0.5 * sum(c.jac(s, c.P[:, s]) - c.jac(h, c.P[:, h]) for s, h in zip(g.shoulder, g.hip))
    direction = unit(line)
    up = unit(np.array([0.0, 0.0, 1.0]) - direction * direction[:, 2:3])
    excess = np.deg2rad(angles(line) - g.lean_cap)
    add(
        (up[:, None] @ Jline) * (excess > 0.0)[:, None, None],
        (norm(line) * excess.clip(0.0))[:, None],
        800.0,
    )
    rot = delta[:, 3:6]
    excess = norm(rot) - np.deg2rad(6.5)
    add(
        (unit(rot)[:, None] @ eye[3:6]) * (excess > 0.0)[:, None, None],
        -excess.clip(0.0)[:, None],
        120.0,
    )
    com, J = gait.center(g)
    A = g.support[:, :, :2]
    B = g.support[:, :, 2]
    # Tighten directly against the original support hull, including points
    # already outside. Never make an existing violation any deeper.
    slack = np.maximum(g.support_margin - 0.002, -0.004)
    error = mv(A, com[:, :2]) + B - slack[:, None]
    add((A @ J[:, :2]) * (error > 0.0)[:, :, None], -error.clip(0.0), 45000.0)


def trajectory(g, gate, iterations=25):
    c = g.c
    restore(g)
    sigma = 0.10 / g.dt
    w0 = gaussian_filter1d(g.intent * g.damp, sigma) * gate
    amount = np.minimum(1.0, w0 * 1.5) * gate
    amount[~g.movable] = 0.0
    g.active = amount > 1.0e-4
    amount[~g.active] = 0.0
    lower, upper = limits(g, amount)
    eye = np.eye(c.d)
    target = -np.minimum(np.maximum(g.original - g.src, 0.0), np.deg2rad(11.0)) * w0[:, None]
    g.lean_cap = np.maximum(
        angles(c.orig[:, g.shoulder].mean(1) - c.orig[:, g.hip].mean(1)) - 0.25, 14.0
    )
    reg = np.r_[[2.0, 2.0, 0.55], [0.50] * 3, [0.22] * c.n]
    reg[6 + g.kcol] = 0.04
    factors = np.r_[[5.0] * 3, [1.3] * 3, [1.0] * c.n]
    bands = differences(c.t, [0.0, 12.0, 780.0])
    blocks = []
    for w in bands:
        v = np.zeros((len(w), c.d, c.d))
        d = np.arange(c.d)
        v[:, d, d] = w[:, None] * (factors**2)
        blocks.append(v)
    for it in range(iterations):
        delta = offset(g)
        H = [blocks[0].copy()] + blocks[1:]
        rhs = -delta * reg**2
        H[0] += (reg**2 + 0.001) * eye
        for lag, w in enumerate(bands):
            q = w[:, None] * (factors**2)
            rhs[lag:] -= q * delta[: len(w)]
            if lag:
                rhs[: len(w)] -= q * delta[lag:]

        def add(J, v, k):
            H[0][:] += tr(J) @ J * k
            rhs[:] += mv(tr(J), v) * k

        J, e = endpoints(g)
        add(J, e, min(1.0e6, 1800.0 * 1.55**it))
        add(eye[6 + g.kcol][None], target - delta[:, 6 + g.kcol], 2.0)
        posture_bounds(g, delta, add, eye)
        barrier(g, add)
        x = constrained_step(H, rhs, lower - delta, upper - delta)
        x *= np.minimum(0.75, 0.045 / abs(x).max(1, keepdims=True).clip(1.0e-9))
        x[~g.active] = 0.0
        apply(c, x)
    for _ in range(9):
        J, e = endpoints(g)
        if np.abs(e[g.active]).max(initial=0.0) < 1.0e-8:
            break
        delta = offset(g)
        x = _bounded(tr(J) @ J + eye * 1.0e-6, mv(tr(J), e), lower - delta, upper - delta)
        x[~g.active] = 0.0
        apply(c, x)
    result = c.export(g.d.z)
    for key in ("world", "qpos"):
        result[key][~g.active] = g.d.z[key][~g.active]
    return result


def new_support(g, z):
    _, detail = gait.bal.measure(g.d.rig, z, g.d.m, True)
    margin = detail["distance_cm"]
    return g.active & (
        (margin > np.maximum(0.0, g.detail["distance_cm"]) + 1.0e-6) | ~np.isfinite(margin)
    )


def report_dynamics(g, z):
    def dynamics(q):
        speed = norm(np.diff(q, axis=0))
        acc = norm(np.diff(q, axis=0, n=2))
        return dict(speed=float(np.degrees(speed).max()), accel=float(np.degrees(acc).max()))

    def physical(packet):
        q = packet["qpos"][:, 7:]
        acc = np.rad2deg(np.abs(np.diff(q, n=2, axis=0)))
        xyz = packet["world"][:, :, :3] * 0.01
        vel = np.diff(xyz, axis=0)
        jerk = norm(np.diff(vel, n=2, axis=0)) * 1000.0
        ang = mat(packet["world"][:, :, 3:7])
        spin = log(ang[1:] @ tr(ang[:-1]))
        return dict(
            step=float(np.rad2deg(np.abs(np.diff(q, axis=0))).max()),
            acceleration=float(acc.max()),
            jerk_mm=float(jerk.max()),
            spin_acc=float(np.rad2deg(norm(np.diff(spin, axis=0))).max()),
        )

    c = g.c
    q = z["qpos"][:, 7:] - c.q0
    P = z["world"][:, :, :3] * 0.01
    spin = log(mat(z["world"][:, :, 3:7]) @ tr(c.rot))
    lean = angles(P[:, g.shoulder].mean(1) - P[:, g.hip].mean(1))
    bend = flex(P[:, g.hip], P[:, g.knee], P[:, g.ankle])
    dz = P[:, g.hip, 2].mean(1) - c.orig[:, g.hip, 2].mean(1)
    area = g.intent > 0.6
    return dict(
        original=physical(g.d.z),
        candidate=physical(z),
        max_joint=float(np.rad2deg(abs(q)).max()),
        max_joint_step=float(np.rad2deg(abs(np.diff(q, axis=0))).max()),
        max_joint_acceleration=float(np.rad2deg(abs(np.diff(q, n=2, axis=0))).max()),
        max_root_angle=float(np.degrees(norm(spin[:, c.root])).max()),
        max_link_angle=float(np.degrees(norm(spin)).max()),
        lean_peak=float(lean[g.movable].max()),
        relief_deg_mean=float(np.degrees((g.original - bend)[area]).mean()),
        relief_deg_median=float(np.median(np.degrees((g.original - bend)[area].mean(1)))),
        hip_gain_mm=float(1000.0 * dz[area].mean()),
        target_frames=int(area.sum()),
    )


def check(g, z):
    peak = int(np.argmax(g.intent * (g.original - g.src).mean(1)))
    result = gait.audit(g, z, peak)
    trouble = result["rejected"]
    if new_support(g, z).any():
        trouble.append("new support loss")
    record = report_dynamics(g, z)
    result["dynamics"] = record
    before = record["original"]
    after = record["candidate"]
    if after["acceleration"] > max(3.0, before["acceleration"] * 1.05):
        trouble.append("joint acceleration")
    if after["spin_acc"] > max(4.0, before["spin_acc"] * 1.05):
        trouble.append("link angular acceleration")
    if record["max_joint_acceleration"] > 2.0 or record["max_joint_step"] > 2.5:
        trouble.append("abrupt correction")
    if record["max_root_angle"] > 7.0:
        trouble.append("root rotation")
    if record["relief_deg_mean"] < 0.5:
        trouble.append("negligible gain")
    return result


def attenuate(g, delta, gate):
    # Interpolate the entire correction in the tangent space of the input.
    # The endpoint residual is second order, so finish with a few bounded
    # orthogonal projections. The same gate is used by every joint.
    c = g.c
    restore(g)
    x = delta * gate[:, None]
    g.active = g.movable & (gate > 1.0e-6) & (np.max(abs(x), axis=1) > 1.0e-9)
    x[~g.active] = 0.0
    apply(c, x)
    low, high = limits(g, gate)
    identity = np.eye(c.d)
    for _ in range(10):
        J, e = endpoints(g)
        need = g.active & (np.abs(e).max(1) > 1.0e-8)
        if not need.any():
            break
        step = np.zeros_like(x)
        Q = J[need]
        change = offset(g)[need]
        step[need] = _bounded(
            tr(Q) @ Q + identity * 1.0e-6,
            mv(tr(Q), e[need]),
            low[need] - change,
            high[need] - change,
        )
        apply(c, step)
    out = c.export(g.d.z)
    for field in ("world", "qpos"):
        out[field][~g.active] = g.d.z[field][~g.active]
    return out


def project(g, geo, log_rows, rounds=4):
    proximity(g, geo)
    gate = quintic(distance_transform_edt(g.movable) * g.dt / 0.33)
    z = trajectory(g, gate)
    delta = offset(g)
    attenuation = np.ones(g.c.t)
    recheck = g.active.copy()
    for attempt in range(rounds):
        if not g.active.any():
            return None
        support = new_support(g, z)
        hits = geo.crossings(z, recheck)
        names = list(map(str, g.c.names)) + ["object"]
        log_rows.append(
            dict(
                active=gait.intervals(g.active),
                support=gait.intervals(support),
                mesh={
                    names[i] + " / " + names[j]: gait.intervals(hit) for (i, j), hit in hits.items()
                },
            )
        )
        if not hits and not support.any():
            return z
        if attempt == rounds - 1:
            return None
        blocked = support.copy()
        for hit in hits.values():
            blocked |= hit
        clearance = distance_transform_edt(~blocked) * g.dt
        fresh = np.minimum(attenuation, quintic((clearance - 0.035) / 0.29))
        recheck = attenuation != fresh
        attenuation = fresh
        z = attenuate(g, delta, attenuation)
    return None


def improve(z, src, model, rig, scale):
    """Universal offline API. Physical tests only, revert on any violation."""
    g = prepare(z, src, model, rig, scale)
    if g is None:
        return z, dict(status="unchanged")
    rows = []
    geo = Shells(g)
    changed = project(g, geo, rows)
    if changed is None:
        return z, dict(status="unchanged", constraints=rows)
    result = check(g, changed)
    result["constraints"] = rows
    if not result["rejected"]:
        full = posture.audit_collision(g, changed, True)
        result["full_mesh"] = full
        if "introduced" in full:
            result["rejected"].append("new mesh crossing")
    result["status"] = "rejected" if result["rejected"] else "accepted"
    return (z if result["rejected"] else changed), result
