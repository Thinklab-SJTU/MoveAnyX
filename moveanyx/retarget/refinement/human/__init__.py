"""Contact and support refinement of a fitted SMPL-X skeleton."""

import numpy as np

__all__ = ["refine"]


def refine(packet, source, flags, object_local_points, *, skins, sole, scale=1.0):
    """Return a new pose packet and diagnostics for a synchronized 30 Hz clip.

    `packet` holds names, parents and UE world and object transforms
    (centimetres, xyzw, scale). `source` contains source joint positions and
    the original triangle mesh in right-handed metres. The contact flags
    and nearest object-local palm points come from the same source frames,
    in left/right order. `scale` maps those mesh and point coordinates to
    the requested object size. The supplied object track is never changed.

    Supply two calibrated HandSkin instances in left/right order and the
    corresponding ankle-local points and axes from the sole profile.
    """
    from ..robot.closure import Probes, correct
    from .motion import apply

    world = packet["world"]
    n = len(world)
    parents = np.asarray(packet["parents"])
    active = np.asarray(flags, dtype=bool)
    points = np.asarray(object_local_points)
    if "qpos" in packet or world.shape != (n, len(packet["names"]), 10):
        raise ValueError("Expected skeletal world transforms without joint drivers")
    if parents.shape != (world.shape[1],) or not np.issubdtype(
        parents.dtype, np.integer
    ):
        raise ValueError("Expected one parent index per bone")
    if np.any(parents < -1) or np.any(parents >= np.arange(len(parents))):
        raise ValueError("The skeleton must be ordered from root to children")
    if n < 2 or packet["objects"].shape not in ((n, 7), (n, 10)):
        raise ValueError("Expected synchronized pose and object transforms")
    if not np.isclose(float(packet.get("fps", 30.0)), 30.0):
        raise ValueError("Resample the pose packet at 30 Hz before refinement")
    if active.shape != (n, 2) or points.shape != (n, 2, 3) or len(skins) != 2:
        raise ValueError("Expected aligned left and right contact tracks and skins")
    if not np.isfinite(points[active]).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected finite contact points and positive object scale")

    fitted, details = apply(packet, source, active, points, scale, skins, parents, sole)
    probes = tuple(Probes.build(skin) for skin in skins)
    result, arms = correct(fitted, source, active, scale, probes)
    solved = result["world"]
    if not np.isfinite(solved).all() or not np.allclose(
        np.linalg.norm(solved[..., 3:7], axis=-1), 1.0, atol=1e-5, rtol=0.0
    ):
        raise ValueError("Invalid world transforms after skeletal refinement")
    for name in packet.keys() - {"world"}:
        if not np.array_equal(packet[name], result[name]):
            raise ValueError(f"Unexpected change to {name} during skeletal refinement")

    children = np.flatnonzero(parents >= 0)

    def lengths(w):
        delta = w[:, children, :3] - w[:, parents[children], :3]
        return np.linalg.norm(delta, axis=-1)

    error = float(np.max(np.abs(lengths(solved) - lengths(world))))
    if error >= 0.001:
        raise ValueError(
            f"Bone length changed by {error} cm during skeletal refinement"
        )
    return result, {
        "details": details,
        "final": {"arms": arms, "gait": {"status": "skeletal support"}},
        "contact_frames": active.sum(axis=0).tolist(),
        "max_segment_length_change_cm": error,
    }
