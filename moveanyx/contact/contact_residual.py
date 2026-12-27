"""Pure bounded contact-residual and hand-triangle geometry helpers.

All distances use native object-local metres. A residual is one complete,
constant translation for an entire episode; it does not modify the raw patch.
"""
import time
import numpy as np

MAX_CONTACT_RESIDUAL_M=.0005
DEFAULT_NORMAL_OFFSET_M=.0002
SAT_NUMERICAL_SEPARATION_M=1e-6


def contact_residual_m(contract,normal):
    """Read a complete residual, or preserve the legacy normal offset."""
    if 'target_contact_residual_m' in contract:
        result=np.asarray(contract['target_contact_residual_m'],float)
        if result.shape!=(3,) or not np.isfinite(result).all():
            raise ValueError('Contact residual must be one finite native object-local 3-vector')
        if np.linalg.norm(result)>MAX_CONTACT_RESIDUAL_M+1e-12:
            raise ValueError('Contact residual exceeds existing 0.5mm contact-error limit')
        return result.copy()
    normal=np.asarray(normal,float)
    if normal.shape!=(3,) or not np.isfinite(normal).all() or abs(np.linalg.norm(normal)-1)>1e-7:
        raise ValueError('Legacy contact normal must be one finite unit 3-vector')
    return DEFAULT_NORMAL_OFFSET_M*normal


def triangle_box_overlap(triangles,lower,upper):
    """Separating-axis theorem, matching the independently used SAT check."""
    t=np.asarray(triangles,float)-(lower+upper)/2;half=(upper-lower)/2
    passed=np.all(t.min(1)<=half,axis=1)&np.all(t.max(1)>=-half,axis=1)
    edges=np.roll(t,-1,axis=1)-t;axes=[np.cross(edges[:,0],edges[:,1])]
    axes.extend(np.cross(edges[:,edge],axis) for edge in range(3) for axis in np.eye(3))
    for axis in axes:
        projected=np.einsum('tvi,ti->tv',t,axis);radius=abs(axis)@half
        separated=(projected.min(1)>radius+1e-12)|(projected.max(1)<-radius-1e-12)
        passed&=~(separated&(np.linalg.norm(axis,axis=1)>1e-14))
    return passed


def hand_triangle_indices(source_faces,vertex_ids):
    faces=np.asarray(source_faces,int).reshape(-1,3);ids=np.asarray(vertex_ids,int)
    membership=np.isin(faces,ids);contained=faces[membership.all(1)]
    if not len(contained):raise ValueError('No complete hand triangles; cannot claim surface verification')
    lookup={int(v):i for i,v in enumerate(ids)}
    local=np.array([[lookup[int(v)] for v in face] for face in contained],int)
    return local,int(np.sum(membership.any(1)&~membership.all(1)))


def audit_hand_surface(base,residual,local_faces,lower,upper,*,tolerance_m=.001):
    """Check every contained hand triangle on every supplied active frame."""
    delta=contact_residual_m({'target_contact_residual_m':residual},None)
    lower,upper=np.asarray(lower,float),np.asarray(upper,float)
    if np.any(upper-lower<=2*tolerance_m):raise ValueError('Box too small for existing collision tolerance')
    points=np.asarray(base,float)+delta;faces=np.asarray(local_faces,int)
    if faces.ndim!=2 or faces.shape[1]!=3 or not len(faces):raise ValueError('Need nonempty hand triangle topology')
    hits=[]
    for index,p in enumerate(points):
        count=int(triangle_box_overlap(p[faces],lower+tolerance_m,upper-tolerance_m).sum())
        if count:hits.append(dict(active_frame_index=index,triangle_count=count))
    q=abs(points-(lower+upper)/2)-(upper-lower)/2
    sdf=np.linalg.norm(np.maximum(q,0),axis=-1)+np.minimum(q.max(-1),0)
    return dict(passed=bool(not hits and sdf.min()>=-tolerance_m),
        vertex_minimum_sdf_m=float(sdf.min()),triangle_violations=hits,
        active_frames=len(points),contained_hand_triangles_per_frame=len(faces),
        contact_residual_norm_m=float(np.linalg.norm(delta)),
        penetration_limit_m=float(tolerance_m),contact_residual_limit_m=MAX_CONTACT_RESIDUAL_M)


def precompute_sat(base,local_faces,lower,upper,radius,*,separation_margin_m=0.):
    triangles=np.asarray(base)[:,local_faces].reshape(-1,3,3);center=(lower+upper)/2;half=(upper-lower)/2
    mask=np.all(triangles.min(1)<=upper+radius,axis=1)&np.all(triangles.max(1)>=lower-radius,axis=1)
    indices=np.flatnonzero(mask);triangles=triangles[mask]-center;edges=np.roll(triangles,-1,axis=1)-triangles
    axes=[np.broadcast_to(a,(len(triangles),3)) for a in np.eye(3)]
    axes.append(np.cross(edges[:,0],edges[:,1]))
    axes.extend(np.cross(edges[:,e],a) for e in range(3) for a in np.eye(3))
    axes=np.stack(axes,axis=1);projected=np.einsum('tvi,tai->tav',triangles,axes);r=np.einsum('tai,i->ta',abs(axes),half)
    eps=np.zeros((1,13));eps[:,3:]=1e-12;valid=np.linalg.norm(axes,axis=2)>1e-14
    # A conservative 0.1nm numerical guard prevents operation-order noise
    # from making a precisely tangent precomputed sample look separated.
    # The unchanged independent SAT remains the final acceptance gate.
    if not np.isfinite(separation_margin_m) or separation_margin_m<0:
        raise ValueError('SAT numerical separation must be finite and nonnegative')
    guard=(1e-10+separation_margin_m)*np.linalg.norm(axes,axis=2)
    lo=-r-projected.max(2)-eps-guard;hi=r-projected.min(2)+eps+guard
    lo[~valid]=-np.inf;hi[~valid]=np.inf
    return axes,lo,hi,indices,len(mask)


def precomputed_collision_count(deltas,data):
    axes,lo,hi,_,_=data;values=np.einsum('tac,dc->dta',axes,np.asarray(deltas))
    return np.all((values>=lo)&(values<=hi),axis=2).sum(1)


def _directions(count):
    i=np.arange(count)+.5;z=1-2*i/count;angle=np.pi*(3-np.sqrt(5))*i
    v=np.stack([np.sqrt(1-z*z)*np.cos(angle),np.sqrt(1-z*z)*np.sin(angle),z],axis=1)
    corners=np.array([[x,y,z] for x in (-1,0,1) for y in (-1,0,1) for z in (-1,0,1) if x or y or z],float)
    corners/=np.linalg.norm(corners,axis=1)[:,None]
    return np.concatenate([v,corners])


def find_constant_contact_residual(base,local_faces,lower,upper,*,tolerance_m=.001,direction_count=2048,radius_count=21):
    """One deterministic bounded search, then independent all-frame SAT.

    Failure is not a proof of infeasibility. Success is not global optimality.
    This function never selects materials or changes the source patch/pose.
    """
    started=time.monotonic();lower,upper=np.asarray(lower,float),np.asarray(upper,float)
    radius=MAX_CONTACT_RESIDUAL_M
    # Keep 1 micrometre of separating-axis margin to absorb the observed
    # float32-source/LBS evaluation round-off at an otherwise tangent edge.
    # Final collision/contact gates remain the existing 1mm / 0.5mm gates.
    data=precompute_sat(base,local_faces,lower+tolerance_m,upper-tolerance_m,
        radius+SAT_NUMERICAL_SEPARATION_M,separation_margin_m=SAT_NUMERICAL_SEPARATION_M)
    directions=_directions(direction_count);radii=np.linspace(0,radius,radius_count)
    candidates=np.concatenate([r*directions for r in radii]);counts=[]
    # Bound working memory by triangle count, as well as vector count.
    chunk_size=max(1,min(128,1000000//max(1,len(data[3])*13)))
    for start in range(0,len(candidates),chunk_size):
        counts.extend(precomputed_collision_count(candidates[start:start+chunk_size],data).tolist())
    counts=np.asarray(counts);passing=np.flatnonzero(counts==0);best=None
    if len(passing):
        best=candidates[passing[np.linalg.norm(candidates[passing],axis=1).argmin()]]
        for step in (2.5e-5,5e-6,1e-6,2e-7,4e-8):
            grid=np.array([[x,y,z] for x in range(-3,4) for y in range(-3,4) for z in range(-3,4)],float)*step+best
            grid=grid[np.linalg.norm(grid,axis=1)<=radius];feasible=grid[precomputed_collision_count(grid,data)==0]
            if len(feasible):best=feasible[np.linalg.norm(feasible,axis=1).argmin()]
    report=dict(method='fixed Fibonacci plus axis/corner directions and radial samples, five bounded local grids',
        possible_triangles=len(data[3]),all_frame_triangles=data[4],directions=len(directions),radii=len(radii),
        tested_vectors=len(candidates),passing_vectors=len(passing),minimum_intersections=int(counts.min()),
        global_optimality_proven=False,global_infeasibility_proven=False,numerical_sat_search_guard_m=1e-10,
        numerical_separating_axis_margin_m=SAT_NUMERICAL_SEPARATION_M,
        numerical_margin_reason='stabilize float32-source versus LBS evaluation at tangent contact; existing acceptance gates unchanged',
        contact_residual_limit_m=radius,penetration_limit_m=float(tolerance_m))
    if best is not None:
        audit=audit_hand_surface(base,best,local_faces,lower,upper,tolerance_m=tolerance_m)
        report.update(target_contact_residual_m=best.tolist(),independent_audit=audit,accepted=audit['passed'])
        if not audit['passed']:best=None
    else:report['accepted']=False
    report['elapsed_seconds']=time.monotonic()-started
    return best,report
