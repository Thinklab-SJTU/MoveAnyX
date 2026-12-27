"""Mechanical contact refinement on native, frame-aligned pose packets."""

__all__ = ["refine"]


def refine(
    packet,
    source,
    object_local_points,
    flags,
    *,
    profile,
    resources,
    body_coefficients,
    hand_coefficients,
    scale=1.0,
    on_stage=None,
):
    """Return (refined_packet, reports) for a 30 Hz mechanical HOI clip.

    The native packet supplies UE bone transforms (centimetres, xyzw), joint
    drivers and the exact object track. Source landmarks, geometry and the
    unscaled left/right object-local anchors are in right-handed metres.
    Supply the adapter contact mask and original phase boundaries in seconds.
    Scale multiplies the source mesh and anchors only, never the object track.

    The profile and resource JSON files name the URDF, static skin and
    mechanical bindings. The two calibration archives describe body hinges,
    foot hulls, finger drives and local support samples. If supplied,
    on_stage(name, packet, details) must treat arrays as read-only.
    """
    from .pipeline import solve

    return solve(
        packet,
        source,
        object_local_points,
        flags,
        profile=profile,
        resources=resources,
        body_coefficients=body_coefficients,
        hand_coefficients=hand_coefficients,
        scale=scale,
        on_stage=on_stage,
    )
