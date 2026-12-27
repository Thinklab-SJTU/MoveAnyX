"""Select one fixed support feature without changing wrist pose or object UV."""
import numpy as np


def select_support_material(points,normal,reference,*,tolerance_m=1e-5):
    """Closest authored lever among the hand's inward-facing support vertices.

    Anchoring this feature outside a known convex face keeps the whole rigid
    hand outside that plane. This is a single calibration, never per-frame
    nearest-point attraction, finger flattening or a new object grasp point.
    """
    points=np.asarray(points,float);normal=np.asarray(normal,float);reference=np.asarray(reference,float)
    if points.ndim!=2 or points.shape[1]!=3 or not len(points) or normal.shape!=(3,) or reference.shape!=(3,):
        raise ValueError('Invalid hand support calibration geometry')
    if not np.isfinite(points).all() or not np.isfinite([normal,reference]).all() or np.linalg.norm(normal)<1e-12:
        raise ValueError('Nonfinite or degenerate hand support geometry')
    if not np.isfinite(tolerance_m) or tolerance_m<0:raise ValueError('Invalid support tolerance')
    normal=normal/np.linalg.norm(normal);projection=points@normal
    candidates=np.flatnonzero(projection<=projection.min()+tolerance_m)
    return int(candidates[np.linalg.norm(points[candidates]-reference,axis=1).argmin()])


def select_sequence_support(points,normals,reference,*,budget_m=.0005):
    """One material vertex over a complete authored wrist-normal trajectory.

    Reject incompatible motion instead of changing the material every frame.
    This bounds plane support slack; it does not certify concave mesh volume.
    """
    points=np.asarray(points,float);normals=np.asarray(normals,float);reference=np.asarray(reference,float)
    if (points.ndim!=2 or points.shape[1]!=3 or not len(points) or
            normals.ndim!=2 or normals.shape[1]!=3 or not len(normals) or reference.shape!=(3,)):
        raise ValueError('Invalid hand support trajectory geometry')
    lengths=np.linalg.norm(normals,axis=1)
    if not np.isfinite(points).all() or not np.isfinite(normals).all() or not np.isfinite(reference).all() or np.min(lengths)<1e-12:
        raise ValueError('Nonfinite or degenerate support normal trajectory')
    if not np.isfinite(budget_m) or budget_m<0:raise ValueError('Invalid support trajectory budget')
    normals=normals/lengths[:,None];violation=np.zeros(len(points))
    for start in range(0,len(normals),16):
        values=points@normals[start:start+16].T
        violation=np.maximum(violation,(values-values.min(0)).max(1))
    candidates=np.flatnonzero(violation<=budget_m)
    if not len(candidates):
        raise ValueError(f'No fixed rigid-hand support within {budget_m*1000:.3f}mm over original wrist motion; minimum necessary slack {violation.min()*1000:.3f}mm')
    selected=int(candidates[np.linalg.norm(points[candidates]-reference,axis=1).argmin()])
    return selected,float(violation[selected])
