"""Contact IK for ball-joint arms. Inputs are UE bone/mesh arrays and observed motion.

Every hold is solved in the moving object's frame. Candidate hand shapes are
sampled from the source animation. A supporting material point on the measured
mesh and its outward direction determine the wrist. No clip names or tags.
"""

from types import SimpleNamespace

import igl
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from ...support_posture import exp, log, mat, mv, norm, tr

F = np.array([1.0, -1.0, 1.0])


def unit(a):
    return a / np.maximum(norm(a)[..., None], 1e-10)


def dot(a, b):
    return (a * b).sum(-1)


def turn(a, b):
    a, b = unit(a), unit(b)
    axis = np.cross(a, b)
    angle = np.arctan2(norm(axis), dot(a, b))
    fallback = np.cross(a, np.eye(3)[np.argmin(abs(a), axis=-1)])
    return (
        unit(np.where(norm(axis)[..., None] < 1e-9, fallback, axis)) * angle[..., None]
    )


def smooth(x, sigma=2.0):
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest")


def ramp(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (10.0 + x * (6.0 * x - 15.0))


def skin_cloud(h, w, ids=None):
    if ids is None:
        ids = np.arange(len(h.ids))
    bones = h.map[h.ids[ids]]
    i, j = np.nonzero(h.weights[ids])
    keys = bones[i, j]
    p = w[..., keys, :3] * 0.01
    r = mat(w[..., 3:7])[..., keys, :, :]
    point = (p + mv(r, h.local[ids[i], j] * F * w[..., keys, 7:10])) * h.weights[
        ids[i], j, None
    ]
    return np.add.reduceat(point, np.searchsorted(i, np.arange(len(ids))), axis=-2)


class Mesh:
    """A target in local metres with an exact triangle index and a convex envelope."""

    def __init__(self, v, f):
        self.v = np.ascontiguousarray(v, dtype=float)
        self.f = np.ascontiguousarray(f, dtype=np.int32)
        self.tree = igl.AABB()
        self.tree.init(self.v, self.f)
        self.hull = ConvexHull(v)
        self.box = (
            len(v) == 8
            and np.max(np.minimum(abs(v - v.min(0)), abs(v - v.max(0)))) < 0.0005
        )

    def closest(self, x):
        sq, ix, q = self.tree.squared_distance(
            self.v, self.f, np.ascontiguousarray(x.reshape(-1, 3))
        )
        return np.sqrt(np.maximum(0.0, sq)).reshape(x.shape[:-1]), ix, q

    def seats(self, anchor, approach):
        # Support planes guarantee a rigid hand stays outside the full mesh.
        # The contact point must lie on a real triangle, including on open scans.
        n = self.hull.equations[:, :3]
        h = -self.hull.equations[:, 3]
        proj = anchor + n * (h - n @ anchor)[:, None]
        dist, _, q = self.closest(proj)
        vertices = self.v[self.hull.simplices]
        near = vertices[np.arange(len(n)), norm(vertices - anchor).argmin(1)]
        q = np.where((abs(dot(q, n) - h) < 0.00035)[:, None], q, near)
        order = np.argsort(norm(q - anchor) - 0.018 * (n @ approach))
        seats = []
        for i in order:
            if len(seats) >= 10:
                break
            if seats and norm(q[i] - anchor) > max(
                0.15, norm(seats[0][1] - anchor) + 0.08
            ):
                continue
            if any(n[i] @ e > 0.955 and norm(q[i] - y) < 0.055 for e, y in seats):
                continue
            seats.append((n[i], q[i]))
        if self.box:
            lo = self.v.min(0)
            hi = self.v.max(0)
            for m, y in list(seats):
                for ax in np.eye(3)[abs(m) < 0.01]:
                    for sign in (-1.0, 1.0):
                        z = np.clip(y + ax * sign * 0.062, lo, hi)
                        if norm(z - y) > 0.02:
                            seats.append((m, z))
        # Also search real concave regions where the convex envelope is empty.
        if not self.box and min(norm(y - anchor) for _, y in seats) > 0.013:
            _, ix, q = self.closest(anchor)
            tri = self.v[self.f[ix[0]]]
            m = unit(np.cross(tri[1] - tri[0], tri[2] - tri[0]))
            if m @ approach < 0:
                m = -m
            if norm(m) > 0.9:
                seats.append((m, q[0]))
            # Search the supporting envelope of the observed neighborhood.
            # A global hull may bridge a hole or a large gap between two legs.
            near = self.v[norm(self.v - anchor) < 0.112]
            if len(near) > 4 and np.linalg.matrix_rank(near - near.mean(0)) == 3:
                hull = ConvexHull(near)
                basis = hull.equations[:, :3]
                corners = near[hull.simplices]
                selected = corners[
                    np.arange(len(basis)), norm(corners - anchor).argmin(1)
                ]
                rank = norm(selected - anchor) - 0.018 * (basis @ approach)
                added = 0
                for j in rank.argsort():
                    if added >= 6:
                        break
                    if any(
                        basis[j] @ v > 0.92 and norm(selected[j] - y) < 0.05
                        for v, y in seats
                    ):
                        continue
                    seats.append((basis[j], selected[j]))
                    added += 1
        return seats


def shape(d, i):
    """Sample palm contact candidates in the wrist frame of a source pose."""
    # Enumerate measured supporting skin vertices and normals on the palm side.
    raw = skin_cloud(d.skin, d.world[i])
    x = (raw - d.world[i, d.w, :3] * 0.01) @ mat(d.world[i, d.w, 3:7])
    local = (d.p[i, d.tips] - d.p[i, d.w]) @ d.r[i, d.w]
    heading = unit(local.mean(0))
    palm = unit(np.cross(heading, local[0] - local[1])) * d.sign
    s = np.arange(210) + 0.5
    a = np.arccos(1.0 - s / len(s))
    phase = s * 2.39996323
    u = unit(np.cross(palm, heading))
    n = palm * np.cos(a[:, None]) + np.sin(a[:, None]) * (
        heading * np.cos(phase[:, None]) + u * np.sin(phase[:, None])
    )
    score = n @ x.T
    idx = score.argmax(1)
    good = ((x[idx] @ heading) > 0.018) & (x[idx] @ palm > -0.003)
    breadth = (score.max(1)[:, None] - score < 0.004).sum(1)
    rank = a * 0.32 - breadth * 0.035 + np.maximum(0.0, x[idx] @ heading - 0.095) * 5
    valid = np.flatnonzero(good)
    if len(valid) == 0:
        valid = np.flatnonzero((x[idx] @ heading) > 0.005)
    order = valid[np.argsort(rank[valid])]
    chosen = []
    for j in order:
        if not chosen or (n[chosen] @ n[j]).max() < 0.96:
            chosen.append(j)
        if len(chosen) == 12:
            break
    return SimpleNamespace(
        x=x,
        n=n[chosen],
        idx=idx[chosen],
        heading=heading,
        palm=palm,
        frame=i,
        broad=np.minimum(12, breadth[chosen]),
    )


def choose(d, frames):
    """Rank candidate contacts by reach and arm posture, then check skin clearance."""
    mid = np.median(d.points[frames], 0)
    anchor = d.points[frames][norm(d.points[frames] - mid).argmin()]
    approach = unit(np.median(d.p[frames, d.w] - anchor, 0))
    seats = d.mesh.seats(anchor, approach)
    ns, qs = map(np.asarray, zip(*seats))
    ref = Rotation.from_matrix(d.r[frames, d.w]).mean().as_matrix()
    t = frames[
        np.unique(np.linspace(0, len(frames) - 1, min(17, len(frames)), dtype=int))
    ]
    A, B, W = (d.p[t, b] for b in (d.a, d.b, d.w))
    upper = B - A
    lower = W - B
    old_length = norm(W - A)
    reach = norm(upper) + norm(lower)
    candidates = []
    for f in np.unique(np.quantile(frames, [0.16, 0.5, 0.84]).astype(int)):
        g = shape(d, f)
        if not len(g.idx):
            continue
        # Shortest twist preserving the observed hand heading, with neighbors.
        ii, jj, phi = np.meshgrid(
            np.arange(len(seats)),
            np.arange(len(g.idx)),
            [-0.38, 0.0, 0.38],
            indexing="ij",
        )
        i, j, phi = ii.ravel(), jj.ravel(), phi.ravel()
        n, q = ns[i], qs[i]
        delta = turn(g.n[j] @ ref.T, -n)
        orient = exp(n * phi[:, None]) @ exp(delta) @ ref
        wrist = q + n * 0.0017 - mv(orient, g.x[g.idx[j]])
        ray = wrist[:, None] - A
        L = norm(ray)
        # Score extension error and source-relative upper/forearm posture.
        slip = norm(wrist[:, None] - W)
        extension = np.maximum(0.0, L - reach + 0.007)
        deviation = abs(L - old_length)
        finger = mv(orient, g.heading)
        # Estimate the elbow's actual pole when evaluating wrist flexion.
        axis = unit(ray)
        pole = mv(
            exp(turn(W - A, ray)),
            upper - unit(W - A) * dot(unit(W - A), upper)[..., None],
        )
        length = L.clip(0.03, reach - 0.002)
        along = (length**2 + dot(upper, upper) - dot(lower, lower)) / (2.0 * length)
        radius = np.sqrt(np.maximum(0.0, dot(upper, upper) - along**2))
        before = unit(
            (length - along)[..., None] * axis - radius[..., None] * unit(pole)
        )
        fold = np.maximum(0.0, 0.32 - dot(before, finger[:, None]))
        shortening = np.maximum(0.0, old_length - L - 0.03)
        natural = np.maximum(0.0, 0.06 - dot(unit(W - A), unit(ray)))
        cost = (
            10.0 * norm(q - anchor)
            + 0.37 * norm(delta)
            + 0.22 * abs(phi)
            + 2.3 * slip.mean(1)
            + 4.8 * deviation.mean(1)
            + 18.0 * extension.mean(1)
            + 8.0 * extension.max(1)
            + 1.65 * fold.mean(1)
            + 1.34 * fold.max(1)
            + 1.8 * natural.mean(1)
            + 4.9 * shortening.mean(1)
            + 0.13 * norm(log(orient @ d.r[f, d.w].T))
            - 0.014 * g.broad[j]
        )
        keep = np.argmin(cost.reshape(len(seats), -1), axis=1) + np.arange(
            len(seats)
        ) * (len(cost) // len(seats))
        for a in np.union1d(np.argsort(cost)[:12], keep):
            candidates.append(
                SimpleNamespace(
                    cost=float(cost[a]),
                    normal=n[a],
                    q=q[a],
                    target=wrist[a],
                    orient=orient[a],
                    index=int(g.idx[j[a]]),
                    shape=g,
                    heading=finger[a],
                    anchor=anchor,
                )
            )
    best = None
    for e in sorted(candidates, key=lambda x: x.cost):
        if best is not None and best.cost <= e.cost:
            break
        x = e.target + e.shape.x @ e.orient.T
        margin = (x - e.q) @ e.normal
        if margin.min() < -0.0001:
            continue
        # Only local (non-supporting) tangent patches require a dense search.
        if ((d.mesh.v - e.q) @ e.normal).max() > 0.0005:
            gap, _, _ = d.mesh.closest(x)
            if gap.min() < 0.001:
                continue
            # Catch narrow triangles crossing the skinned palm interior.
            m = x[d.skin.faces]
            if d.mesh.closest(m.mean(1))[0].min() < 0.0009:
                continue
            edge = (m + m[:, [1, 2, 0]]) * 0.5
            if d.mesh.closest(edge)[0].min() < 0.0008:
                continue
        best = e
    if best is None:
        raise ValueError("no valid hand support")
    return best


def plan(data, side, h, active, points):
    """Choose one material contact per hold and blend across gaps in contact."""
    names = data.names
    d = SimpleNamespace(
        **vars(data),
        skin=h,
        sign=-1 if side == "left" else 1,
        points=points,
        active=active,
        side=side,
    )
    d.c, d.a, d.b, d.w = [
        names.index(side + "_" + j) for j in ("collar", "shoulder", "elbow", "wrist")
    ]
    d.tips = [
        names.index(side + "_" + j + "1") for j in ("index", "middle", "ring", "pinky")
    ]
    d.fingers = [i for i, b in enumerate(names) if b.startswith(side + "_") and i > d.w]
    d.frames = np.arange(len(active))
    spans = np.flatnonzero(np.diff(np.r_[0, active, 0])).reshape(-1, 2)
    d.holds = []
    if not len(spans):
        return d
    for start, stop in spans:
        e = choose(d, np.arange(start, stop))
        e.start = int(start)
        e.stop = int(stop)
        d.holds.append(e)
    d.age = np.min(abs(d.frames[:, None] - d.frames[active]), axis=1)
    d.alpha = ramp(1 - d.age / 18.0)
    d.which = np.zeros(len(active), int)
    for i, (a, b) in enumerate(zip(d.holds, d.holds[1:])):
        d.which[d.frames >= (a.stop + b.start) / 2] = i + 1

    def curve(field):
        items = np.stack([getattr(e, field) for e in d.holds])
        y = items[d.which].copy()
        for i, (a, b) in enumerate(zip(d.holds, d.holds[1:])):
            m = (d.frames >= a.stop) & (d.frames < b.start)
            t = ramp((d.frames[m] - a.stop + 1) / (b.start - a.stop + 1))
            if field == "orient":
                y[m] = exp(log(items[i + 1] @ items[i].T) * t[:, None]) @ items[i]
            else:
                y[m] = items[i] + t[:, None] * (items[i + 1] - items[i])
        return y

    d.goals = curve("target")
    d.orient = curve("orient")
    d.heading = curve("heading")
    d.normal = curve("normal")
    d.goals += d.normal * (0.05 * np.tanh(d.age / 5.0))[:, None]
    # During fast ungrasped spins the object can rotate through several turns
    # before a hand closes. Approach the observed seat in *world space*.
    edge = d.frames.clip(d.holds[0].start, d.holds[-1].stop - 1)
    delta = tr(d.object_rotation) @ d.object_rotation[edge]
    rate = norm(log(tr(d.object_rotation[1:]) @ d.object_rotation[:-1]))
    rate = np.r_[rate, 0.0]
    rate = gaussian_filter1d(rate, 3.0, mode="nearest")
    weight = ramp((np.maximum(rate, rate[edge]) - 0.06) / 0.18)
    weight *= ~d.active
    goal = mv(tr(d.object_rotation), d.o[edge] - d.o) + mv(delta, d.goals)
    d.goals += (goal - d.goals) * weight[:, None]
    d.orient = exp(log(delta) * weight[:, None]) @ d.orient
    return d
