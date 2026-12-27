"""Collision-free hand withdrawal for a reconstructed full-body stance.

All positions in metres, hinge angles in radians. Never changes the source
contact mask. Only the free shoulder-to-wrist chain can receive increments.
"""

import numpy as np
from scipy.spatial import cKDTree

from . import recovery
from . import stance_path as stance
from .articulation import constrained_step, differences
from .gait import intervals, mv, norm, tr


def local_barrier(g, t, hits, radius):
    """Find the local separating plane for each intersecting pair.

    Restrict the prop support points to a palm-sized neighbourhood. A global
    convex hull would bridge the gaps between handles and furniture legs.
    """
    c = g.c
    R, P, _ = g.geo.transform(t)
    idx = np.arange(200)
    z = (idx + 0.5) * (2.0 / len(idx)) - 1.0
    a = idx * np.pi * (3.0 - np.sqrt(5.0))
    r = np.sqrt(1.0 - z * z)
    dirs = np.column_stack((np.cos(a) * r, np.sin(a) * r, z))
    rows = []
    for (i, j), mask in hits.items():
        for f in np.flatnonzero(mask):
            X = g.geo.samples_on(i) @ R[f, i].T + P[f, i]
            Y = g.geo.samples_on(j) @ R[f, j].T + P[f, j]
            gap = cKDTree(X).query(Y)[0]
            Y = Y[gap <= gap.min() + radius]
            scores = (X @ dirs.T).min(0) - (Y @ dirs.T).max(0)
            n = dirs[scores.argmax()]
            ix = (X @ n).argmin()
            y = Y[(Y @ n).argmax()]
            x = c.R[f, i].T @ (X[ix] - c.P[f, i])
            if j != g.geo.obj:
                y = c.R[f, j].T @ (y - c.P[f, j])
            rows.append((f, i, j, n, x, y))
    g.planes.append(tuple(map(np.asarray, zip(*rows))))


def relief(g, t):
    """Refit free-arm hinges with bounded, temporally coupled increments."""
    c = g.c
    hit = g.geo.crossings(t, g.active)
    hit = {k: m for k, m in hit.items() if k[1] == g.geo.obj}
    if not hit:
        return t
    # Free-arm variables are bounded and vanish at the next contact.
    ids = np.zeros((c.t, c.d), bool)
    for j, w in enumerate(g.wrist):
        arm = (c.mask[w, :, 0] - c.mask[g.shoulder[j], :, 0]).astype(bool)
        arm[6 + c.bybone[g.shoulder[j]]] = True
        for a, b in intervals(~g.flags[:, j]):
            if a:
                ids[a : min(b, a + round(0.6 / g.dt)), arm] = True
    g.planes = []
    q = c.q.copy()
    v = np.zeros((c.t, c.d))
    lo = np.zeros_like(v)
    hi = lo.copy()
    lo[:, 6:] = np.maximum(-0.35, c.lim[:, 0] - q)
    hi[:, 6:] = np.minimum(0.35, c.lim[:, 1] - q)
    lo[~ids] = hi[~ids] = 0.0
    # Penalize the magnitude, velocity and acceleration of corrections.
    # Refresh the supporting planes after each exact mesh pass.
    T = differences(c.t, [1.0, 5.0, 35.0])
    for _ in range(4):
        local_barrier(g, t, hit, 0.085)
        for iteration in range(24):
            H = [np.eye(c.d) * h[:, None, None] for h in T]
            rhs = np.zeros_like(v)
            for lag, h in enumerate(T):
                rhs[lag:] -= h[:, None] * v[: len(h)]
                if lag:
                    rhs[: len(h)] -= h[:, None] * v[lag:]
            recovery.repel(g, H[0], rhs, 3000.0)
            # Velocity residuals couple consecutive frames in the same system.
            speed = np.diff(c.q, axis=0)
            excess = speed - np.clip(speed, -g.dt * 5.8, g.dt * 5.8)
            W = (np.abs(excess) > 0.0)[:, :, None] * np.eye(c.n) * 550.0
            H[0][1:, 6:, 6:] += W
            H[0][:-1, 6:, 6:] += W
            H[1][:, 6:, 6:] -= W
            rhs[1:, 6:] -= excess * 550.0
            rhs[:-1, 6:] += excess * 550.0
            for w in g.wrist:
                pos = c.P[:, w]
                J = c.jac(w, pos)
                x = np.diff(pos, axis=0)
                e = x * (1.0 - (2.8 * g.dt) / norm(x).clip(1.0e-6))[:, None].clip(0.0)
                strength = 4200.0 * (norm(e) > 0.0)[:, None, None]
                H[0][1:] += (tr(J[1:]) @ J[1:]) * strength
                H[0][:-1] += (tr(J[:-1]) @ J[:-1]) * strength
                H[1] -= (tr(J[1:]) @ J[:-1]) * strength
                rhs[1:] -= mv(tr(J[1:]), e) * 4200.0
                rhs[:-1] += mv(tr(J[:-1]), e) * 4200.0
            ds = constrained_step(H, rhs, lo - v, hi - v)
            v += 0.45 * ds
            c.q[:] = q + v[:, 6:]
            c.fk()
            if abs(ds).max() < 1.0e-6:
                break
        t = c.export(g.d.z)
        hit = g.geo.crossings(t, g.active)
        if not hit:
            break
    return t


def solve(z, source, flags, scale, rig):
    """Retry an infeasible stance without changing its acceptance criteria."""
    original, report = stance.solve(z, source, flags, scale, rig)
    if report["status"] != "rejected":
        return original, report
    g = stance.prepare(z, source, flags, scale, rig)
    stance.source_axes(g)
    base = stance.misalignment(g, g.c.orig)
    if not stance.ground(g):
        return original, report
    t = stance.fit(g)
    candidate = relief(g, t)
    if candidate is t:
        return original, report
    stats, reasons = stance.evaluate(g, candidate, base)
    result = dict(
        status="rejected" if reasons else "accepted",
        angles_deg=report["angles_deg"],
        leg_contact_frames=report["leg_contact_frames"],
        previous=report,
        result=stats,
        reasons=reasons,
        method="withdrawal",
    )
    return (original if reasons else candidate), result
