"""Object-relative grasp constraints and body placement, independent of engines.

Contact identity, box face and surface coordinates are calibrated once from
the source. A common body translation is solved before residual arm IK.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares,minimize


class IncompatibleContact(ValueError):
    """The requested contact cannot preserve the source within its pose budget."""


def coupled_object_warp(root_offsets_cm, object_offsets_cm):
    """Apply the SAME horizontal navigation warp to the human and prop.

    Independent path warps change their authored relative pose and force arm
    IK to compensate. Vertical prop adaptation remains a separate physical
    height condition; it must not lift/sink the human's feet with the prop.
    """
    roots,objects=map(lambda x:np.asarray(x,float),(root_offsets_cm,object_offsets_cm))
    if roots.ndim!=2 or roots.shape[1]!=3 or objects.shape!=roots.shape:
        raise ValueError('Need matching per-frame XYZ root and object offsets')
    if not np.isfinite(roots).all() or not np.isfinite(objects).all():
        raise ValueError('Nonfinite human/object task warp')
    result=roots.copy();result[:,:2]=objects[:,:2]
    return result


def arm_bend(shoulder, elbow, wrist):
    upper, lower = np.asarray(elbow)-shoulder, np.asarray(wrist)-elbow
    lengths = np.linalg.norm(upper,axis=-1)*np.linalg.norm(lower,axis=-1)
    if np.any(lengths < 1e-12):
        raise ValueError('Degenerate anatomical arm')
    return np.arccos(np.clip(np.sum(upper*lower,axis=-1)/lengths,-1.,1.))


@dataclass(frozen=True)
class SurfaceContact:
    """An immutable material feature at the same face and UV as the source."""
    material_id: int
    axis: int
    sign: int
    normalized_surface: tuple[float,float,float]

    @classmethod
    def from_source(cls, material_id, point, lower, upper):
        lower,upper,point=map(lambda x:np.asarray(x,float),(lower,upper,point))
        half=(upper-lower)/2
        if any(x.shape!=(3,) for x in (lower,upper,point)) or np.any(half<=0):
            raise ValueError('Contact calibration requires finite nondegenerate XYZ bounds')
        if not np.isfinite([*lower,*upper,*point]).all():
            raise ValueError('Nonfinite source contact')
        uv=(point-(lower+upper)/2)/half
        axis=int(np.argmax(abs(uv)));sign=1 if uv[axis]>=0 else -1
        uv=np.clip(uv,-1.,1.);uv[axis]=sign
        return cls(int(material_id),axis,sign,tuple(map(float,uv)))

    def target(self, lower, upper):
        lower,upper=map(lambda x:np.asarray(x,float),(lower,upper))
        if np.any(upper<=lower) or not np.isfinite([*lower,*upper]).all():
            raise ValueError('Invalid target contact bounds')
        return (lower+upper)/2+np.asarray(self.normalized_surface)*(upper-lower)/2


def place_body_for_contacts(arms, targets, *, previous=None,
                            max_shift=.8, bend_budget_degrees=8., body_height_budget=0.,body_height_rise=0.):
    """Choose planar body placement from both authored arm reach shells.

    Each arm is a shoulder/elbow/wrist triple, in metres. Holding shoulder-to-
    wrist distance holds its elbow bend exactly. Circle intersections solve the
    bilateral case without shortening arms to absorb a wrong navigation stance.
    The remaining minimization is only for incompatible/noisy reach shells;
    it must still meet the explicit source-relative bend budget.
    """
    arms=np.asarray(arms,float);targets=np.asarray(targets,float)
    if arms.ndim!=3 or arms.shape[1:]!=(3,3) or targets.shape!=(len(arms),3):
        raise ValueError('Need N anatomical arm triples and N fixed wrist targets')
    if not len(arms) or not np.isfinite(arms).all() or not np.isfinite(targets).all():
        raise ValueError('Missing/nonfinite contact placement inputs')
    shoulder,elbow,wrist=arms.transpose(1,0,2)
    lengths=np.linalg.norm(arms[:,1:]-arms[:,:-1],axis=2)
    native_bend=arm_bend(shoulder,elbow,wrist)
    reach=np.linalg.norm(wrist-shoulder,axis=1)
    centres=targets[:,:2]-shoulder[:,:2]
    radii2=reach**2-(targets[:,2]-shoulder[:,2])**2
    preferred=np.mean(targets-wrist,axis=0)[:2]
    seeds=[preferred,np.zeros(2)]
    if previous is not None:
        previous_height=float(np.asarray(previous)[2]) if len(previous)>2 else 0.
        previous=np.asarray(previous,float)[:2]
        seeds.insert(0,previous)
    if len(arms)==1 and radii2[0]>=0:
        direction=preferred-centres[0]
        if np.linalg.norm(direction)<1e-9:direction=(wrist-shoulder)[0,:2]
        if np.linalg.norm(direction)<1e-9:direction=np.array([1.,0.])
        seeds.append(centres[0]+np.sqrt(radii2[0])*direction/np.linalg.norm(direction))
    if len(arms)==2 and np.min(radii2)>=0:
        delta=centres[1]-centres[0];distance=np.linalg.norm(delta)
        if distance>1e-9:
            u=delta/distance
            along=(radii2[0]-radii2[1]+distance**2)/(2*distance)
            height2=radii2[0]-along**2
            if height2>=-1e-10:
                middle=centres[0]+along*u
                transverse=np.array([-u[1],u[0]])*np.sqrt(max(0.,height2))
                seeds.extend([middle+transverse,middle-transverse])
    dimension=3 if body_height_budget>0 else 2
    if dimension==3:
        seeds=[np.r_[seed,0.] for seed in seeds]
        seeds.extend(np.r_[preferred,z] for z in (-body_height_budget,-body_height_budget/2,body_height_budget/2))
        previous=None if previous is None else np.r_[previous,previous_height]
    def xyz(shift):return np.r_[shift,0.] if dimension==2 else shift
    def bends(shift):
        span=np.linalg.norm(targets-shoulder-xyz(shift),axis=1)
        cosine=(span**2-np.sum(lengths**2,axis=1))/(2*np.prod(lengths,axis=1))
        return np.arccos(np.clip(cosine,-1.,1.)),span
    def residual(shift):
        # Reach-shell residual stays differentiable at a straight elbow.
        span=np.linalg.norm(targets-shoulder-xyz(shift),axis=1)
        preference=preferred if dimension==2 else np.r_[preferred,0.]
        return np.r_[(span-reach),.0001*(shift-preference)]
    candidates=[]
    limit=np.array([max_shift,max_shift]+([body_height_budget] if dimension==3 else []))
    upper=limit.copy()
    if dimension==3:upper[2]=max(0.,min(body_height_budget,body_height_rise))
    if previous is not None:
        # Retain height as well as XY when transporting a contact across
        # samples. Restarting the pelvis at zero biases alternating branches.
        seeds.insert(0,np.clip(previous,-limit,upper))
    # Express the original bend budget as exact squared-radius inequalities.
    # Unlike clipped acos, these have a usable gradient outside arm reach.
    product=2*np.prod(lengths,axis=1)
    squared=(lengths**2).sum(1)
    budget=np.radians(max(0.,bend_budget_degrees-1.e-6))
    inner=squared+product*np.cos(np.minimum(np.pi,native_bend+budget))
    outer=squared+product*np.cos(np.maximum(0.,native_bend-budget))
    def shells(shift):
        span2=np.sum((targets-shoulder-xyz(shift))**2,axis=1)
        return np.r_[span2-inner,outer-span2,max_shift**2-shift[:2]@shift[:2]]
    anchor=preferred if dimension==2 else np.r_[preferred,0.]
    if previous is not None:
        anchor=previous
    def score_pose(shift):
        bend,_=bends(shift)
        change=np.abs(np.degrees(bend-native_bend))
        desired=targets-shoulder-xyz(shift)
        angular=np.linalg.norm(desired-(wrist-shoulder),axis=1).mean()
        continuity=np.linalg.norm(shift-anchor)
        # Express costs in meaningful degrees and centimetres. The old degree
        # squared cost overwhelmed its metre squared continuity term, selecting
        # distant exact-shell branches instead of continuous feasible stances.
        return float(np.mean((change/2.)**2)+.05*(angular/.1)**2+
                     (continuity/.006)**2+(.1*(shift[2]/.03)**2 if dimension==3 else 0.))
    def project(seed):
        start=np.clip(seed,-limit,upper)
        if np.min(shells(start))>=0:
            shift=start
        else:
            projected=minimize(lambda x:np.sum((x-start)**2),start,method='SLSQP',
                bounds=list(zip(-limit,upper)),constraints=[dict(type='ineq',fun=shells)],
                options=dict(maxiter=80,ftol=1.e-12))
            shift=projected.x
        if np.isfinite(shift).all() and np.min(shells(shift))>=-1.e-11:
            bend,_=bends(shift)
            change=np.abs(np.degrees(bend-native_bend))
            if np.max(change)<=bend_budget_degrees:
                candidates.append((score_pose(shift),shift.copy(),change))
    # Start from the closest pose retaining the previous contact branch.
    # An exact-shell intersection farther away may require jumping across
    # the prop just to reduce an already admissible bend deviation.
    project(anchor)
    for seed in ([] if candidates and previous is not None else seeds):
        if not np.isfinite(seed).all():continue
        for shift in (seed,least_squares(residual,np.clip(seed,-limit,upper),
                bounds=(-limit,upper),max_nfev=80,gtol=1e-11,xtol=1e-11,ftol=1e-11).x):
            bend,span=bends(shift)
            change=np.abs(np.degrees(bend-native_bend))
            reachable=np.all(span<=lengths.sum(1)+1e-7) and np.all(span>=abs(lengths[:,0]-lengths[:,1])-1e-7)
            if np.linalg.norm(shift[:2])>max_shift or (np.any(shift < -limit-1e-8) or np.any(shift > upper+1e-8)) or not reachable or np.max(change)>bend_budget_degrees:
                continue
            score=score_pose(shift)
            candidates.append((score,shift.copy(),change))
    # A least-squares compromise between reach spheres may lie outside
    # one of the allowed annuli even when their intersection is nonempty.
    if not candidates:
        for seed in seeds:
            if not np.isfinite(seed).all():
                continue
            project(seed)
    if not candidates:
        raise IncompatibleContact('No body stance preserves the authored elbow bend within '
                                  f'{bend_budget_degrees:g} degrees; choose another source or object.')
    _,shift,change=min(candidates,key=lambda x:x[0])
    # Continuous constrained refinement prevents staircase motion between a
    # previous stance and discrete circle intersections. Contacts remain hard
    # wrist targets; output smoothing never lets the hands lag behind the prop.
    def feasible(value):
        bend,span=bends(value)
        return np.r_[bend_budget_degrees-np.abs(np.degrees(bend-native_bend)),
                     lengths.sum(1)-span-1e-7,span-abs(lengths[:,0]-lengths[:,1])-1e-7,
                     max_shift-np.linalg.norm(value[:2])]
    refined=minimize(score_pose,shift,method='SLSQP',bounds=list(zip(-limit,upper)),
        constraints=[dict(type='ineq',fun=feasible)],options=dict(maxiter=40,ftol=1e-9))
    if np.isfinite(refined.x).all() and np.min(feasible(refined.x))>=-1e-8 and score_pose(refined.x)<score_pose(shift):
        shift=refined.x;change=np.abs(np.degrees(bends(shift)[0]-native_bend))
    return xyz(shift),dict(maximum_elbow_bend_change_degrees=float(np.max(change)),
        body_translation_m=xyz(shift).tolist(),source='authored arm reach shells and fixed object-relative contact')


def fixed_contact_metrics(points_world, object_positions, object_rotations, contact, bounds):
    """Measure a fixed material feature, never nearest-point distance alone."""
    points,positions,rotations=map(np.asarray,(points_world,object_positions,object_rotations))
    if points.shape!=positions.shape or rotations.shape!=(len(points),3,3) or not len(points):
        raise ValueError('Missing full contact trajectory')
    if not all(np.isfinite(x).all() for x in (points,positions,rotations)):
        raise ValueError('Nonfinite material contact readback')
    local=np.einsum('nji,nj->ni',rotations,points-positions)
    anchor=contact.target(*bounds)
    error=np.linalg.norm(local-anchor,axis=1)
    drift=np.linalg.norm(local-local[0],axis=1)
    return dict(maximum_material_error_cm=float(error.max()*100),
        maximum_material_drift_cm=float(drift.max()*100),
        authored_face_axis=contact.axis,authored_face_sign=contact.sign,
        normalized_surface=list(contact.normalized_surface),material_id=contact.material_id)
