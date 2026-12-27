"""Rigid clearance that respects the finite extent of every prop face."""
import numpy as np
from moveanyx.contact.ground_contact import box_distance


def box_clearance_offset(points, lower, upper, *, clearance=.0002, max_correction=.03):
    """Choose the smallest exact one-axis escape of the complete hand cloud.

    Vertices outside a face's tangential rectangle do not obstruct escape
    through that face. Applying an infinite face plane to those vertices can
    otherwise move a wrapping hand tens of centimetres unnecessarily.
    """
    points,lower,upper=map(lambda x:np.asarray(x,float),(points,lower,upper))
    if points.ndim!=2 or points.shape[1]!=3 or not len(points) or lower.shape!=(3,) or upper.shape!=(3,):
        raise ValueError('Clearance needs an XYZ hand cloud and prop bounds')
    if not np.isfinite(points).all() or not np.isfinite([lower,upper]).all() or np.any(upper<=lower):
        raise ValueError('Invalid hand/prop geometry')
    if box_distance(points,lower,upper).min()>=-1e-7:
        return np.zeros(3)
    candidates=[]
    for axis in range(3):
        other=[i for i in range(3) if i!=axis]
        slab=np.all((points[:,other]>=lower[other]-clearance)&
                    (points[:,other]<=upper[other]+clearance),axis=1)
        if not slab.any():continue
        for sign in (-1,1):
            offset=np.zeros(3)
            offset[axis]=(lower[axis]-clearance-points[slab,axis].max() if sign<0
                          else upper[axis]+clearance-points[slab,axis].min())
            if np.sign(offset[axis])!=sign:continue
            if box_distance(points+offset,lower,upper).min()>=clearance-1e-10:
                candidates.append(offset)
    if not candidates:raise ValueError('No finite prop-face escape for the complete observed hand')
    result=min(candidates,key=np.linalg.norm)
    if np.linalg.norm(result)>max_correction:
        raise ValueError('Observed hand requires excessive clearance; reject this source/target match')
    return result
