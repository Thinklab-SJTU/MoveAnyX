"""Isaac replay-specific continuity repair at custom-object phase boundaries."""
from dataclasses import replace
import numpy as np
from scipy.interpolate import CubicHermiteSpline

def continuous_object_plan(plan, offsets_cm, *, fps):
    """Blend detected route/placement jumps while preserving task endpoints.

    Source qpos remains unmodified. The correction is applied to the requested
    object path and its actor-local offset together, so readback still compares
    against an explicit plan rather than hiding a render-only adjustment.
    """
    original=np.asarray(plan.desired_centres_cm,float)
    adjusted=original.copy()
    steps=np.linalg.norm(np.diff(original,axis=0),axis=1)
    normal=float(np.median(steps[steps>.01])) if np.any(steps>.01) else 0.
    jumps=np.flatnonzero(steps>max(8.,4.*normal))
    radius=max(4,int(round(.25*fps)))
    windows=[]
    for jump in jumps:
        lo=max(1,int(jump)-radius);hi=min(len(original)-2,int(jump)+radius+1)
        if windows and lo<=windows[-1][1]:windows[-1]=(windows[-1][0],hi)
        else:windows.append((lo,hi))
    for lo,hi in windows:
        velocity=np.stack(((original[lo+1]-original[lo-1])/2,
                           (original[hi+1]-original[hi-1])/2))
        curve=CubicHermiteSpline([lo,hi],original[[lo,hi]],velocity,axis=0)
        adjusted[lo:hi+1]=curve(np.arange(lo,hi+1))
    delta=adjusted-original
    yaw=np.deg2rad(plan.actor_yaw_degrees);c=np.cos(yaw);s=np.sin(yaw)
    local=delta.copy();local[:,0]=c*delta[:,0]+s*delta[:,1];local[:,1]=-s*delta[:,0]+c*delta[:,1]
    report=dict(boundary_frames=jumps.tolist(),blend_windows=windows,
        maximum_original_step_cm=float(steps.max()),
        maximum_corrected_step_cm=float(np.linalg.norm(np.diff(adjusted,axis=0),axis=1).max()))
    return replace(plan,desired_centres_cm=adjusted),np.asarray(offsets_cm)+local,report
