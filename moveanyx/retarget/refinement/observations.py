"""Collect inference contacts on the original, unmodified source geometry."""
import numpy as np
from scipy.spatial.transform import Rotation

from ..hiphi import hiphi_source as h


def measure(sampled, names, op, oq, vertices, faces, times):
    palms = np.stack([.5 * (sampled[:, names.index(side + "Hand")] +
                            sampled[:, names.index(side + "HandMiddle3")])
                      for side in ("Left", "Right")], axis=1)
    distance, nearest = h.surface_contacts(palms, op, oq, vertices, faces)
    fingers = np.empty_like(distance)
    for col, side in enumerate(("Left", "Right")):
        ids = [names.index(f"{side}Hand{finger}{n}")
               for finger in ("Index", "Middle", "Pinky", "Ring", "Thumb") for n in (1, 2, 3)]
        fingers[:, col] = h.surface_contacts(sampled[:, ids], op, oq, vertices, faces)[0].min(axis=1)
    flags = h.motion_contact_mask(distance, fingers, palms, op, oq, fps=30.)
    if not flags.any():
        raise ValueError("No genuine hand/object contact candidates")
    return dict(surface_distance_m=distance, object_local_points=nearest,
                finger_surface_distance_m=fingers, palm_only_flags=h.contact_mask(distance, .04, 3),
                flags=h.combined_contact_mask(distance, fingers), inference_flags=flags,
                inference_method=h.CONTACT_METHOD, time_seconds=times)


def phased(source, observations, bounds=None):
    """Use authored interaction phases when supplied, otherwise the observed contact span."""
    times = source["time_seconds"]
    if bounds is None:
        active = np.flatnonzero(observations["inference_flags"].any(axis=1))
        bounds = [times[0], times[active[0]], times[active[-1]] + 1/30, times[-1] + 1/30]
    bounds = np.asarray(bounds, dtype=float)
    if (bounds.shape != (4,) or not np.isfinite(bounds).all() or np.any(np.diff(bounds) < 0)
            or bounds[1] >= bounds[2] or abs(bounds[0] - times[0]) > 1e-6
            or abs(bounds[-1] - times[-1] - 1/30) > 1e-6):
        raise ValueError("Interaction phases must cover the source time range in seconds")
    return dict(source, phase_boundaries=bounds)


def frozen_contacts(source, flags):
    from moveanyx.contact.box_source_contact import freeze_raw_patch
    from moveanyx.contact.object_surface import TriangleSurface

    times = source["time_seconds"]
    start, stop = np.rint((source["phase_boundaries"][1:3] - times[0]) * 30).astype(int)
    matrices = Rotation.from_quat(source["object_quat_xyzw"]).as_matrix()
    local = (source["positions"] - source["object_pos"][:, None]) @ matrices
    names = source["joint_names"].tolist()
    for side in ("left", "right"):
        names[names.index(side.title() + "Hand")] = side + "_wrist"
        for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            for j in (1, 2, 3):
                key = side.title() + "Hand" + finger + str(j)
                names[names.index(key)] = side + "_" + finger.lower() + str(j)
    surface = TriangleSurface(source["object_vertices"], source["object_faces"])
    result = {}
    for column, side in enumerate(("left", "right")):
        valid = np.flatnonzero(flags[start:stop, column])
        if not len(valid):
            continue
        frame = int(start + valid[0])
        result[side] = dict(source_surface_provenance=freeze_raw_patch(
            surface, local[frame], names, side, frame=frame,
            source_time_seconds=float(times[frame]), source_frame_index=frame,
            source_identity={"fresh_observation": True}))
    return dict(object_relative_contacts=result)
