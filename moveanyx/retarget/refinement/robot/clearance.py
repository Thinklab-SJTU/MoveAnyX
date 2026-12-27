"""Adjust rigid support offsets without changing wrist trajectories."""

import numpy as np

from . import gait, posture
from . import torso_clearance as fit
from . import torso_guard as guard
from . import torso_smooth as smooth


def solve(z, src, scale, rig):
    urdf = rig.urdf
    m = gait.sup.with_urdf_leg_limits(z, rig.body, urdf)
    m = posture.complete(z, m, rig.binding, urdf)
    # Some scene files include a non-physical parent above the URDF root.
    # Fill the rectangular array for those entries only. They have no mesh,
    # mass or joint and are excluded from all intersection calculations.
    missing = [n for n in m["names"] if n not in m["frame_keys"]]
    if missing:
        mass, *_ = gait.bal.inertia(rig, tuple(z["names"]))
        forbidden = set(mass) | set(m["visual_indices"]) | set(m["index"])
        assert all(list(m["names"]).index(n) not in forbidden for n in missing)
        m = dict(
            m,
            frame_keys=np.concatenate([m["frame_keys"], missing]),
            frames=np.concatenate([m["frames"], np.tile(np.diag(gait.F), (len(missing), 1, 1))]),
        )
    g = fit.setup(z, src, m, rig, scale)
    if g is None:
        return z, dict(status="unchanged")
    geo = smooth.Geometry(g)
    hits = [geo.original(i, geo.object) for i in (g.c.root, *g.hip) if i in geo.shapes]
    if not hits or not np.any(hits):
        return z, dict(status="unchanged")
    record = dict(status="rejected", prior=gait.intervals(np.any(hits, axis=0)))
    fit.trial(g)
    smooth.smooth_candidate(g, geo)
    result = guard.project(g, geo)
    if result is None or any(not np.isfinite(result[k]).all() for k in ("world", "qpos")):
        return z, dict(**record, rejected=["infeasible"])
    # Check that the solution does not slip the feet in time and is bounded
    # by the anatomical reach of each leg, regardless of absolute rig size.
    c = g.c
    legs = gait.norm(c.orig[:, g.hip] - c.orig[:, g.knee]) + gait.norm(
        c.orig[:, g.knee] - c.orig[:, g.feet]
    )
    record["shift_m"] = g.shift.tolist()
    if abs(g.shift[2]) > 1.0e-7 or gait.norm(g.shift) > legs.min():
        return z, dict(**record, rejected=["support displacement"])
    risk, history = geo.audit(result)
    record.update(smooth.validate(g, result, risk, history))
    record["body_object"] = history
    record["stats"] = smooth.inspect(g, result)
    if record["rejected"]:
        # A candidate can lose its entire support polygon. Absence of a
        # finite distance disqualifies that candidate, not the input track.
        for key, value in record["stats"].items():
            if isinstance(value, float) and not np.isfinite(value):
                assert "nonfinite" in record["rejected"]
                record["stats"][key] = None
                record.setdefault("undefined", []).append(key)
        return z, record
    assert g.active.all()
    # Include locked groups as an independent check. This routine uses
    # calibrated mesh axes and import scales for the entire trajectory.
    full = posture.audit_collision(g, result, False)
    record["collision"] = full
    if "introduced" in full:
        record["rejected"].append("new mesh crossing")
        return z, record
    assert not any(row["introduced"] for row in full["hits"].values())
    record["status"] = "accepted"
    return result, record
