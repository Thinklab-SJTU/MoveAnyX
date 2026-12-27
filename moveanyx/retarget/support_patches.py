"""Opposed support patches on convex surfaces, in replay coordinates (cm).

Both native hinges and articulated world tracks use the same contact fit.
The only differences are the calibrated joint parameterizations.
"""
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from .hand_fit._chains import mat, mv, unit, dot, DIGITS
from .grasp_refinement import _Arm, _smooth, _exp, _log, _frame, _points, _norm, _ramp


def _patches(surface, lateral):
    """Pair broad, opposite faces. No task, object or rig labels are used."""
    if surface.planes is None:
        return
    v = surface.vertices * [100., -100., 100.]
    tri = v[surface.faces]
    cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    area = _norm(cross)*.5
    if not area.size or area.max() < 1.e-6:
        return
    candidates = unit(cross[area > .001*area.sum()])
    candidates *= np.sign(candidates @ lateral)[:, None]
    for normal in candidates[np.argsort(-candidates @ lateral)]:
        if normal @ lateral < .68:
            break
        d = v @ normal
        patches = []
        for end in (d.max(), d.min()):
            ix = (abs(d[surface.faces]-end) < .09).all(1)
            if area[ix].sum() < max(45., .035*area.sum()):
                break
            patches.append(np.average(tri[ix].mean(1), axis=0, weights=area[ix]))
        if len(patches) == 2:
            return normal, patches


def _hand_chains(names):
    for side in ('left','right'):
        chains = {}
        for digit in DIGITS:
            ids = [i for i,n in enumerate(names)
                   if n.lower().startswith((side+'_',side[0]+'_')) and digit in n.lower()]
            if ids:
                chains[digit] = SimpleNamespace(ids=ids)
        if not {'index','middle','thumb'} <= chains.keys():
            raise ValueError('Missing hand landmarks')
        yield side, chains


def _controls(z, rig, side, chains, basis):
    """Return joints in topological order. Repeated drivers encode couplings."""
    w = z['world']
    names = [n.lower() for n in z['names']]
    links, bounds, writes = [], [], []
    def add(j, axis, lo, hi, driver=None):
        if driver is None:
            driver = len(bounds)
            bounds.append((lo,hi))
        links.append((j,axis,driver))
        return driver
    if 'qpos' in z:
        wrist = names.index(side+'_wrist_yaw_link')
        arm = _Arm(z, rig, wrist)
        for i,j in enumerate(arm.joints):
            d = add(j, arm.world_axes[:, i], arm.lo[:, i], arm.hi[:, i])
            writes.append(('qpos',7+arm.cols[i],d))
        for chain in chains.values():
            first = {}
            for k,j in enumerate(chain.ids):
                a = chain.drivers[k]
                if a < 0:
                    continue
                d = add(j,chain.axes[:, k], np.minimum(0.,chain.lo[a]-chain.q[:,a]),
                        np.maximum(0.,chain.hi[a]-chain.q[:,a]),first.get(a))
                if a not in first:
                    writes.append(('finger_angles',chain.idx[a],d))
                    first[a] = d
    else:
        shoulder,elbow,wrist = [names.index(side+'_'+n) for n in ('shoulder','elbow','wrist')]
        def ball(j,cap):
            for axis in mat(w[:,j,3:7]).transpose(2,0,1):
                add(j,axis,-cap,cap)
        ball(shoulder,1.1)
        a,b = unit(w[:,elbow,:3]-w[:,shoulder,:3]),unit(w[:,wrist,:3]-w[:,elbow,:3])
        bend = np.arccos(np.clip(dot(a,b),-1,1))
        add(elbow,unit(np.cross(a,b)),np.minimum(0.,.04-bend),np.maximum(0.,2.58-bend))
        ball(wrist,1.25)
        for name,chain in chains.items():
            for k,j in enumerate(chain.ids):
                if name=='thumb' and not k:
                    ball(j,.5)
                else:
                    add(j,basis[:,:,1]* (1 if side=='left' else -1),-.42,.51)
    limits = np.asarray([np.broadcast_to(x,(len(w),)) for pair in bounds for x in pair])
    return links, writes, limits[::2].T, limits[1::2].T


def _descendants(parents,j):
    children = [j]
    for b in children:
        for child in np.flatnonzero(parents == b):
            if child in children:
                raise ValueError("Cycle in hand hierarchy")
            children.append(child)
    return children


def _surface_polygon(vertices, normal, rear, up):
    """Project the support facet into material coordinates (cm)."""
    from scipy.spatial import ConvexHull
    points = vertices[abs(vertices @ normal) < .09]
    xy = np.column_stack((points @ rear, points @ up))
    if len(xy) < 3 or np.linalg.matrix_rank(xy-xy.mean(0)) < 2:
        return None
    return ConvexHull(xy).equations


def _project(x, polygon, margin):
    """Clip the anchor to a pad-sized inset of the real convex facet."""
    if polygon is None:
        raise ValueError('No supporting face')
    # The triangle area centroid is the local origin and lies inside.
    bound = np.maximum(0., -polygon[:, 2]-margin)
    for _ in range(8):
        violation = polygon[:, :2] @ x - bound
        k = violation.argmax()
        if violation[k] < 1.e-6:
            break
        x = x - violation[k]*polygon[k, :2]
    excess = polygon[:, :2] @ x
    mask = excess > bound
    return x if not mask.any() else x * np.min(bound[mask]/excess[mask])


def _recenter(start, current, errors, polygon, margin):
    """Minimize hold-wide squared reach residual with a prior on the seed.

    One shared point for the whole hold. Weight hard-to-reach frames more,
    but cap their leverage to keep a single outlier from moving the grip.
    """
    weight = np.clip(_norm(errors), 1., 5.)
    shift = np.average(errors, axis=0, weights=weight)
    return _project(current + .38*shift + .12*(start-current), polygon, margin)


class _BodyClearance:
    """Anatomical separating planes and swept forearm vs. trunk capsules (cm)."""
    def __init__(self,w,names,side,delayed=False,steady=False):
        self.delayed=delayed
        def joint(prefix):
            return w[:,next(i for i,x in enumerate(names) if x.startswith(prefix)),:3]
        sh=joint(side+'_shoulder')
        el=joint(side+'_elbow')
        other=joint(('right' if side=='left' else 'left')+'_shoulder')
        self.pelvis=joint('pelvis')
        self.hip=joint(side+'_hip')
        self.knee=joint(side+'_knee')
        self.mid=(sh+other)*.5
        self.up=unit(self.mid-self.pelvis)
        self.lat=unit(sh-other)
        self.front=unit(np.cross(self.up,self.lat))*(1 if side=='left' else -1)
        self.arm=float(np.median(_norm(el-sh)))
        self.width=float(np.median(_norm(sh-other))*.5)
        self.radius=max(.66*self.arm,1.28*self.width)
        self.out=self.lat+(.65 if delayed else .59 if steady else .46)*self.front
        self.bound=self.width+(.34 if delayed or steady else .39)*self.arm

    def constrain(self,h,g,ax,pv):
        # Match the proximal arm in the same solve as the hand. A lateral
        # half-space disambiguates elbows inside or behind the chest.
        elbow=pv[:,3]
        wrist=pv[:,6]
        def add(j,e,weight):
            j=j*(e>0)[:,None]
            h[:,:7,:7]+=weight*j[:,:,None]*j[:,None,:]
            g[:,:7]+=weight*j*e[:,None]
        def jac(p,axis,stop):
            j=dot(np.cross(ax[:,:7],p[:,None]-pv[:,:7]),axis[:,None])
            j[:,stop:]=0.
            return j
        add(jac(elbow,self.out,3),self.bound-dot(elbow-self.mid,self.out),3. if self.delayed else 5.)
        # Keep the upper arm beyond the outside of its shoulder socket.
        outside=dot(elbow-self.mid,self.lat)
        if not self.delayed:
            add(jac(elbow,self.lat,3), self.width+self.socket*self.arm-outside,15.)
        for alpha in (.42,.78,1.):
            p=elbow*(1-alpha)+wrist*alpha
            s=self.mid-self.pelvis
            u=np.clip(dot(p-self.pelvis,s)/dot(s,s),0.,1.)
            v=p-(self.pelvis+s*u[:,None])
            axis=unit(v+.05*self.front)
            j=(1-alpha)*jac(elbow,axis,3)+alpha*jac(wrist,axis,6)
            add(j,self.radius-_norm(v),3.)

    def protect(self,h,g,ax,pv,palm,grip,skin):
        # Segment-to-segment samples on the forearm, and a palm/knuckle pad.
        # A single signed clearance bound is enforced at each moving landmark.
        self.constrain(h,g,ax,pv)
        e=pv[:,3]
        w=pv[:,6]
        pts=np.stack((e,(w+e)*.5,w,(palm+w)*.5,palm,grip),axis=1)
        if self.delayed:
            pad=self.arm*np.array([.28,.25,.21,.21,.22,.17])
        else:
            pts=np.concatenate([pts,skin],1)
            pad=self.arm*np.r_[.265,.215,.205,.205,.205,.16,np.full(skin.shape[1],.11)]
        leg=self.knee-self.hip
        u=np.clip(dot(pts-self.hip[:,None],leg[:,None])/dot(leg,leg)[:,None],0.,1.)
        nearest=self.hip[:,None]+leg[:,None]*u[:,:,None]
        v=pts-nearest
        # Prefer lateral separation in the otherwise ambiguous centreline case.
        axis=unit(v+.01*self.lat[:,None])
        gap=pad[None]+self.arm*((.39-.04*u) if self.delayed else (.42-.080*u))-_norm(v)
        j=dot(np.cross(ax[:,None,:7],pts[:,:,None]-pv[:,None,:7]),axis[:,:,None])
        j[:,0,3:]=0.
        j[:,1,3:]*=.5
        if not self.delayed:
            gap[:,6:]-=np.arange(skin.shape[1])[None,:]*1.e-9
            gap[:,6:]=np.where(gap[:,6:]==gap[:,6:].max(1,keepdims=True),gap[:,6:],-2.)
        j*=np.clip((gap+1.)*2.,0,1)[:,:,None]
        penalty=18. if self.delayed else 26.
        h+=penalty*j.transpose(0,2,1)@j
        g+=penalty*mv(j.transpose(0,2,1),np.maximum(gap,0.))

    def anchor_cap(self,center,rear,length,held):
        # Reserve room for the palm behind the MCP target.
        v=center-self.mid
        v-=self.up*dot(v,self.up)[:,None]
        return float(np.percentile(dot(v,-rear)[held],18)-length-1.02*self.radius)


def _swivel(w,names,side,body):
    """Use the free shoulder swivel while holding the entire hand pose fixed."""
    sh,el,wr=[names.index(side+'_'+k) for k in ('shoulder','elbow','wrist')]
    point=w[:,sh,:3]
    axis=unit(w[:,wr,:3]-point)
    bone=w[:,el,:3]-point
    circle=bone-dot(bone,axis)[:,None]*axis
    x=unit(circle)
    y=np.cross(axis,x)
    target=body.lat+.28*body.front
    angle=np.arctan2(dot(target,y),dot(target,x))
    weight=_ramp((_norm(circle)-1.5)/6.)
    angle=_smooth(weight*np.clip(angle,-1.35,1.35),2.5)
    rot=Rotation.from_rotvec(axis*angle[:,None])
    w[:,el,:3]=point+rot.apply(bone)
    for j in [sh,el]:
        old=w[:,j,3:7]
        q=(rot*Rotation.from_quat(old)).as_quat()
        q[dot(q,old)<0]*=-1.
        w[:,j,3:7]=q


def _body_flags(w,names):
    """Coarse fallback when calibrated body triangles are unavailable."""
    names=[x.lower() for x in names]
    flags=[]
    for side in ('left','right'):
        body=_BodyClearance(w,names,side)
        def get(prefix):
            return w[:,next(i for i,n in enumerate(names) if n.startswith(side+'_'+prefix)),:3]
        e=get('elbow')
        r=get('wrist')
        pts=np.stack((e,.5*(e+r),r),axis=1)
        def dist(a,b):
            v=b-a
            t=dot(pts-a[:,None],v[:,None])/np.maximum(dot(v,v)[:,None],1.e-9)
            return _norm(pts-a[:,None]-v[:,None]*np.clip(t,0.,1.)[:,:,None]).min(1)
        flags.append((dist(body.pelvis,body.mid)<.90*body.radius)|
                     (dist(body.hip,body.knee)<.42*body.arm))
    return np.stack(flags,1)


def _separate_arms(packet,rig,intersections,raise_arm=False):
    """Restore clearance around crossing frames. Return residual mask too.

    intersections(world) returns left and right booleans at each input frame.
    Correct only flagged intervals, with symmetric temporal falloff. Mechanical
    changes use the native driver, not an independently rotated rendered bone.
    """
    from scipy.ndimage import maximum_filter1d
    w=packet['world']
    names=[x.lower() for x in rig.names]
    native='qpos' in packet
    def check(x):
        flags=np.asarray(intersections(x))
        if flags.shape!=(len(x),2) or flags.dtype!=np.bool_:
            raise ValueError('Expected per-frame arm intersection flags')
        return flags.copy()
    mask=check(w)
    if not mask.any():
        return packet,mask
    sides=[]
    for side in ('left','right'):
        first=next(i for i,name in enumerate(names) if name.startswith(side+'_shoulder'))
        peer=next(i for i,name in enumerate(names) if '_shoulder' in name and not name.startswith(side+'_'))
        lat=unit(w[:,first,:3]-w[:,peer,:3])
        if native:
            joint=next(i for i,name in enumerate(names) if name.startswith(side+('_shoulder_pitch' if raise_arm else '_shoulder_roll')))
            col=int(np.flatnonzero(rig.bone_ids[rig.body_ids]==joint)[0])
            idx=rig.body_ids[col]
            axis=mv(mat(w[:,joint,3:7]),rig.axes[idx]*[-1.,1.,-1.])
            q=packet['qpos'][:,7+col].astype(float)
            lo=np.minimum(0.,rig.lower[idx]-q)
            hi=np.maximum(0.,rig.upper[idx]-q)
            tree=_descendants(packet['parents'],joint)
        else:
            joint=first
            tree=_descendants(np.asarray(rig.parents),joint)
            col=None
            axis=unit(np.cross(w[:,names.index('pelvis'),:3]-w[:,joint,:3],lat))
            lo,hi=-.46,.46
        p=w[:,joint,:3]
        el=next(i for i,name in enumerate(names) if name.startswith(side+'_elbow'))
        direction=np.sign(dot(np.cross(axis,w[:,el,:3]-p),lat))
        if native and raise_arm:
            center=(w[:,first,:3]+w[:,peer,:3])*.5
            pelvis=next(j for j,v in enumerate(names) if v.startswith('pelvis'))
            front=unit(np.cross(center-w[:,pelvis,:3],lat))*(1 if side=='left' else -1)
            direction=np.sign(np.median(dot(np.cross(axis,w[:,el,:3]-p),front)))
        sides.append((tree,p,axis,direction,col,lo,hi))
    d=np.zeros(mask.shape)
    out={**packet,'world':w.copy()}
    if native:
        out['qpos']=packet['qpos'].copy()
    for _ in range(8 if not raise_arm else 12):
        if not mask.any():
            break
        # Widen before smoothing so a single violating frame can be corrected
        # without introducing a single-frame jump in joint velocity.
        d+=_smooth(maximum_filter1d(mask.astype(float),7,axis=0),2.2)*.041
        for i,(tree,p,axis,direction,col,lo,hi) in enumerate(sides):
            if not mask[:,i].any():continue
            amt=np.clip(d[:,i]*direction,lo,hi)
            if native:
                out['qpos'][:,col+7]=packet['qpos'][:,col+7]+amt
                amt=out['qpos'][:,col+7]-packet['qpos'][:,col+7]
            frames=np.flatnonzero(amt!=0.)
            rot=_exp(axis[frames]*amt[frames,None])
            ii=np.ix_(frames,tree)
            a=w[ii]
            b=out['world'][ii]
            pivot=p[frames,None,:]
            b[:,:,:3]=(a[:,:,:3]-pivot)@rot.transpose(0,2,1)+pivot
            quat=Rotation.from_matrix((rot[:,None]@mat(a[:,:,3:7])).reshape(-1,3,3)).as_quat().reshape(len(frames),len(tree),4)
            quat[dot(quat,a[:,:,3:7])<0]*=-1.
            b[:,:,3:7]=quat
            out['world'][ii]=b
        active=np.any(d>0.,axis=1)
        mask[active]=check(out['world'][active])
    return out,mask


def _hand_fk(z,rig,skin,chains,links,writes,lo,spacing=.62):
    """Joint and sample Jacobians shared by support and curved-surface fits."""
    w=z['world']
    n=len(w)
    parents = np.asarray(z['parents'] if 'parents' in z else rig.parents)
    trees = [_descendants(parents,j) for j,_,_ in links]
    cloud,bones = _points(w,skin,spacing)
    # Vectorized FK of skin samples, with exact LBS re-evaluation at acceptance.
    fingers = {k:np.isin(bones,c.ids) for k,c in chains.items()}
    fingers['palm'] = ~np.any(list(fingers.values()),axis=0)
    groups = [(k,np.flatnonzero(mask)) for k,mask in fingers.items() if mask.any()]
    # Links share a driver for a coupled finger. Its Jacobian is a sum.
    affects = np.array([np.isin(bones,tree) for tree in trees]).T
    drivers = np.array([c for _,_,c in links])
    driver_map = np.eye(lo.shape[1])[drivers]
    pivots = np.stack([w[:,j,:3] for j,_,_ in links],1)
    axes = np.stack([a for _,a,_ in links],1)
    chains_up = [next((k for k in range(i-1,-1,-1) if j in trees[k]),-1)
                 for i,(j,_,_) in enumerate(links)]
    owners = np.max(np.where(affects,np.arange(len(links)),-1),axis=1)
    by_owner = {k:np.flatnonzero(owners==k) for k in np.unique(owners)}
    delta = np.zeros_like(lo)
    arm = 7
    prior = np.r_[np.full(arm,1.05),np.full(lo.shape[1]-arm,.85)]**2
    I = np.broadcast_to(np.eye(3),(n,3,3))
    zeros = np.zeros((n,3))
    # The solver can replace its iterate after clipping. Always use the current array.
    def forward_fk(delta):
        turns,shifts,world_axes,joints = [],[],[],[]
        for i,k in enumerate(chains_up):
            r,s = (turns[k],shifts[k]) if k>=0 else (I,zeros)
            pivot = mv(r,pivots[:,i])+s
            world_axes.append(mv(r,axes[:,i]))
            joints.append(pivot)
            r = r @ _exp(axes[:,i]*delta[:,drivers[i],None])
            turns.append(r)
            shifts.append(pivot-mv(r,pivots[:,i]))
        return turns,shifts,np.stack(world_axes,1),np.stack(joints,1)
    reference=np.zeros_like(delta)
    for key,col,d in writes:
        reference[:,d]=z[key][:,col]
    def commit(out, delta):
        for key,col,d in writes:
            out[key][:,col]+=delta[:,d]
            delta[:,d]=out[key][:,col].astype(float)-z[key][:,col]
        rotations,translations,_,_ = forward_fk(delta)
        owners_bone={b:k for k,tree in enumerate(trees) for b in tree}
        for b,k in owners_bone.items():
            rot = rotations[k]
            q = Rotation.from_matrix(rot@mat(w[:,b,3:7])).as_quat()
            q[dot(q,w[:,b,3:7])<0]*=-1
            out['world'][:,b,:3] = mv(rot,w[:,b,:3])+translations[k]
            out['world'][:,b,3:7] = q
    return (trees,cloud,bones,groups,affects,owners,by_owner,driver_map,delta,arm,prior,forward_fk,reference,commit)


def _wrist_residual(h, g, axes, pivots, knuckles, weight):
    """Hinge loss on forearm/palm alignment. Include offset wrist pivots."""
    elbow, wrist = pivots[:, 3], pivots[:, 6]
    forearm = wrist-elbow
    a, b = unit(forearm), unit(knuckles-wrist)
    cosine = dot(a, b)
    slack = np.maximum(0., np.cos(np.deg2rad(75.))-cosine)
    # Shoulder and elbow turn both vectors together. Only the final three
    # hinges can change their dot product (also works for co-located axes).
    axis = axes[:, 4:7]
    dw = np.cross(axis, wrist[:, None]-pivots[:, 4:7])
    da = (b-a*cosine[:, None])/np.maximum(_norm(forearm)[:, None], 1.e-6)
    jac = dot(dw, da[:, None])+dot(axis, np.cross(b, a)[:, None])
    jac *= (slack > 0.)[:, None]
    h[:, 4:7, 4:7] += weight*jac[:, :, None]*jac[:, None, :]
    g[:, 4:7] += weight*slack[:, None]*jac


def _solve(z, out, rig, side, chains, skin, normal, center, forward, held, fade, rear, width, edge, placement, delayed, steady, wrist_weight):
    w = z['world']
    if not np.any(held):
        raise ValueError('Empty hold interval')
    n = len(w)
    rows = np.arange(n)
    names = [s.lower() for s in z['names']]
    wrist = names.index(side+('_wrist_yaw_link' if 'qpos' in z else '_wrist'))
    index, middle = [w[:,chains[k].ids[0],:3] for k in ('index','middle')]
    mcp = (index+middle)/2
    basis = _frame(mcp-w[:,wrist,:3],index-middle)
    links,writes,lo,hi = _controls(z,rig,side,chains,basis)
    sign = 1 if side=='left' else -1
    tilt=edge[0] if edge else -.2
    forward=unit(forward+tilt*np.cross(sign*normal,forward))
    target = _frame(forward, np.cross(sign*normal,forward)) @ basis.transpose(0,2,1)
    # Keep the entire pad on the support patch, with room for the distal joints.
    length = np.median(_norm(mcp-w[:,wrist,:3]))
    if edge:
        anchor = center+normal*2.1 + rear*(width-length*edge[1]) + np.cross(rear,sign*normal)*edge[2]
    else:
        anchor = center-forward*(.45*length)+normal*(.20*length)+np.cross(sign*normal,forward)*(.48*length)
        width = np.inf
    body = _BodyClearance(w,names,side,delayed,steady)
    body.socket=(.21 if steady else .26) if writes else (.62 if steady else .68)
    search = placement is not None
    if search:
        polygon, planes, record = placement
        up = np.cross(rear,sign*normal)
        axes2 = np.stack([rear, up],axis=2)
        margin = min(.17*length, .26*width)
        start = _project(np.array([min(width-length*edge[1],body.anchor_cap(center,rear,length,held)+(edge[4] if len(edge)>4 else 0.)*length),edge[2]*width]),polygon,margin)
        xy = start.copy()
        anchor = center+normal*2.1 + axes2 @ xy
    (trees,cloud,bones,groups,affects,owners,by_owner,driver_map,delta,arm,prior,forward_fk,reference,commit)=_hand_fk(
        z,rig,skin,chains,links,writes,lo)
    if search and len(edge)>3:
        # Try an alternative basin by moving hinges toward their neutral
        # position before fitting the coupled hand and arm.
        delta = np.clip(-reference*edge[3], lo, hi)
    for iteration in range(60):
        rotations,translations,ax,pv = forward_fk(delta)
        r = rotations[arm-1]
        p = mv(r,mcp)+translations[arm-1]
        J = np.zeros((n,6+len(groups),lo.shape[1]))
        err = np.zeros(J.shape[:2])
        J[:,:3,:arm] = np.cross(ax[:,:arm],p[:,None]-pv[:,:arm]).transpose(0,2,1)
        if search and iteration in (12,19,26,33,40,47):
            residual = mv(axes2.transpose(0,2,1), p-anchor)
            xy = _recenter(start, xy, residual[held], polygon, margin)
            anchor = center+normal*2.1 + axes2 @ xy
        err[:,:3] = anchor-p
        orient = 8. if iteration<15 else (5. if edge else 6.)
        J[:,3:6,:arm] = ax[:,:arm].transpose(0,2,1)*orient
        err[:,3:6] = _log(target @ r.transpose(0,2,1))*orient
        if iteration>=(18 if search and len(edge)>3 else 9):
            gaps = np.full(cloud.shape[:2],1.e4)
            back=gaps.copy()
            for owner,ix in by_owner.items():
                if owner<0:
                    continue
                v = mv(rotations[owner].transpose(0,2,1),normal)
                gaps[:,ix] = np.einsum('nij,nj->ni',cloud[:,ix],v)+dot(translations[owner]-center,normal)[:,None]
                u = mv(rotations[owner].transpose(0,2,1),rear)
                back[:,ix] = np.einsum('nij,nj->ni',cloud[:,ix],u)+dot(translations[owner]-center,rear)[:,None]-width
            gaps=np.maximum(gaps,back)
            for k,(name,ix) in enumerate(groups,6):
                idx = ix[gaps[:,ix].argmin(1)]
                e = .135-gaps[rows,idx]
                # Rotational Jacobian of each active support vertex.
                pos = np.empty_like(p)
                for o in np.unique(owners[ix]):
                    take = owners[idx]==o
                    pos[take] = mv(rotations[o][take],cloud[rows[take],idx[take]])+translations[o][take]
                axis = np.where((gaps[rows,idx]==back[rows,idx])[:,None],rear,normal)
                j = dot(np.cross(ax,pos[:,None]-pv),axis[:,None])*affects[idx]
                weight = np.where(e>0,6.,1. if name=='thumb' else 3.)
                J[:,k] = (j@driver_map)*weight[:,None]
                err[:,k] = e*weight
        jt = J.transpose(0,2,1)
        h = jt@J+np.diag(prior)
        g = mv(jt,err)-(delta+(.55*reference if search and len(edge)>3 else 0.))*prior
        body.constrain(h,g,ax,pv)
        if wrist_weight:
            _wrist_residual(h,g,ax,pv,p,wrist_weight)
        for _ in range(4):
            step = np.linalg.solve(h,g[...,None])[...,0]
            bound = np.clip(delta+step,lo,hi)-delta
            weight = (abs(step-bound)>1.e-5)*1.e5
            if not weight.any():
                break
            h[:,np.arange(len(prior)),np.arange(len(prior))]+=weight
            g+=weight*bound
        delta = np.clip(_smooth(delta+reference+(.65 if iteration<20 else .30 if iteration<40 else .12)*np.clip(step,-.14,.14),
                                2. if iteration<40 else 1.15)-reference,lo,hi)
    if edge:
        # Solve one consistent wrist and digit pose in object space where reachable.
        R=mat(z['objects'][:,3:7])
        Rt=R.transpose(0,2,1)
        turns,shifts,_,_=forward_fk(delta)
        local=mv(Rt,mv(turns[arm-1],mcp)+shifts[arm-1]-center)
        local_r=Rt@turns[arm-1]@basis
        keep=held & (_norm(local-np.median(local[held],axis=0))<6)
        if keep.sum()<6:keep=held
        pin=center+mv(R,np.median(local[keep],axis=0))
        if search:
            record.update(start_cm=start.tolist(), target_cm=xy.tolist())
            offset = mv(axes2.transpose(0,2,1), pin-center)[0]
            pin += .6*(axes2 @ (xy-offset))
            record['pin_cm'] = (.6*xy + .4*offset).tolist()
        orientation=R@Rotation.from_matrix(local_r[keep]).mean().as_matrix()
        joined=delta[:,arm:]+reference[:,arm:]
        delta[:,arm:]=np.clip(np.median(joined[keep],axis=0)-reference[:,arm:],lo[:,arm:],hi[:,arm:])
        for t in range(42):
            turns,shifts,ax,pv=forward_fk(delta)
            rot=turns[arm-1]
            p=mv(rot,mcp)+shifts[arm-1]
            J=np.concatenate([np.cross(ax[:,:arm],p[:,None]-pv[:,:arm]),ax[:,:arm]*7],axis=2)
            e=np.column_stack((pin-p,_log(orientation@(rot@basis).transpose(0,2,1))*7))
            h=J@J.transpose(0,2,1)+np.eye(arm)*2
            g=mv(J,e)
            body.constrain(h,g,ax,pv)
            if wrist_weight:
                _wrist_residual(h,g,ax,pv,p,wrist_weight)
            d=delta[:,:arm]
            for _ in range(5):
                dq=np.linalg.solve(h,g[...,None])[...,0]
                capped=np.clip(d+dq,lo[:,:arm],hi[:,:arm])-d
                penalty=(abs(dq-capped)>1e-6)*1e6
                if not penalty.any():break
                h[:,np.arange(arm),np.arange(arm)]+=penalty
                g+=penalty*capped
            q=d+.65*np.clip(dq,-.12,.12)
            d[:]=np.clip(_smooth(q+reference[:,:arm],1.5 if t<31 else .62)-reference[:,:arm],lo[:,:arm],hi[:,:arm])
        delta*=fade[:,None]
    else:
        delta = np.clip(_smooth(delta+reference,2.2)-reference,lo,hi)*fade[:,None]
    # Clearance projection on the refined skin. Only move available hinges.
    # Use the signed gap of the closest point on this side, including the
    # interpolation into and out of contact.
    if edge:
        # Smooth only excessive hinge speeds in the fitted arm, in driver space.
        for _ in range(8):
            q=delta+reference
            speed=abs(np.diff(q,axis=0))
            high=np.maximum(np.vstack([speed[:1],speed]),np.vstack([speed,speed[-1:]]))
            high=np.maximum(high,abs(np.gradient(np.gradient(q,axis=0),axis=0))*3.)
            weight=np.clip((high-.12)/.09,0.,1.)
            weight=np.maximum(weight,_smooth(weight,1.2))
            corr=(_smooth(q,1.45)-q)*weight
            delta=np.clip(delta+corr*_ramp(fade*2)[:,None],lo,hi)
        if search:
            # Smooth palm motion relative to the material, not the moving base.
            for iteration in range(10):
                turns, shifts, ax, pv = forward_fk(delta)
                rot = turns[arm-1]
                p = mv(rot, mcp) + shifts[arm-1]
                local = mv(Rt, p-center)
                local_r = Rt @ rot @ basis
                mask = held.astype(float)[:,None]
                norm = np.maximum(_smooth(mask, 2.5), 1.e-8)
                target_pos = _smooth(mask*local, 2.5)/norm
                rv = _log(local_r @ (Rt@orientation).transpose(0,2,1))
                err = np.column_stack((mv(R,target_pos-local),
                                       7*mv(R,_smooth(mask*rv, 2.5)/norm-rv)))
                J = np.concatenate([np.cross(ax[:,:arm],p[:,None]-pv[:,:arm]),ax[:,:arm]*7],axis=2)
                h = J @ J.transpose(0,2,1) + np.eye(arm)*10
                g = mv(J,err)
                d = delta[:,:arm]
                for _ in range(3):
                    dq = np.linalg.solve(h,g[...,None])[...,0]
                    capped = np.clip(d+dq,lo[:,:arm],hi[:,:arm])-d
                    penalty = (abs(dq-capped)>1.e-6)*1.e6
                    h[:,np.arange(arm),np.arange(arm)] += penalty
                    g += penalty*capped
                d[:]=np.clip(d+.62*_smooth(np.clip(dq,-.055,.055)*mask,.8)*fade[:,None],lo[:,:arm],hi[:,:arm])
    # Solve through both transitions too. The original reach may already
    # cross the hips before the first contact frame.
    upper=delta[:,:arm]
    ref=upper.copy()
    hold_r,hold_s,_,_=forward_fk(delta)
    goal=mv(hold_r[arm-1],mcp)+hold_s[arm-1]
    tip=w[:,chains['middle'].ids[-1],:3]
    probe=np.stack([w[:,j,:3] for chain in chains.values() for j in chain.ids[-2:]],axis=1)
    for t in range(32 if delayed else 28 if steady else 24):
        turns,shifts,ax,pv=forward_fk(delta)
        r=turns[arm-1]
        p=mv(r,mcp)+shifts[arm-1]
        weight=(.008+fade**2*2.) if delayed else .025+fade**2*(1.8 if steady else 1.)
        j=np.concatenate([np.cross(ax[:,:arm],p[:,None]-pv[:,:arm]),ax[:,:arm]*6],axis=2)
        err=np.column_stack((goal-p,6*_log(hold_r[arm-1]@r.transpose(0,2,1))))
        h=(j@j.transpose(0,2,1))*weight[:,None,None]+np.eye(arm)*3.
        g=mv(j,err)*weight[:,None]-3.*(upper-ref)
        if wrist_weight:
            _wrist_residual(h,g,ax,pv,p,wrist_weight)
        body.protect(h,g,ax,pv,p,mv(r,tip)+shifts[arm-1],
                     probe@r.transpose(0,2,1)+shifts[arm-1][:,None])
        if delayed:
            # Preserve grip normal while moving the upper arm clear of the flank.
            # The wrist term is stronger during the hold than on approach.
            trial_elbow=pv[:,3]
            outward=body.lat+.09*body.front
            margin=body.width+.285*body.arm-dot(trial_elbow-body.mid,outward)
            j=dot(np.cross(ax[:,:arm],trial_elbow[:,None]-pv[:,:arm]),outward[:,None])
            j[:,3:]=0.
            j*=_ramp((margin+1.5)/1.5)[:,None]
            h+=18.*j[:,:,None]*j[:,None,:]
            g+=18.*j*margin[:,None]
            # Secondary hand envelope covers off-axis thumb and curled fingertips.
            # During the approach, bias a hand trapped inside a leg toward the outside.
            knuckles=probe@r.transpose(0,2,1)+shifts[arm-1][:,None]
            leg=body.knee-body.hip
            u=np.clip(dot(knuckles-body.hip[:,None],leg[:,None])/dot(leg,leg)[:,None],0.,1.)
            off=knuckles-body.hip[:,None]-u[:,:,None]*leg[:,None]
            threat=body.arm*(.545-.08*u)-_norm(off)
            ix=threat.argmax(1)
            axis=unit(off[rows,ix]+(1.-fade)[:,None]*5.*body.lat)
            j=dot(np.cross(ax[:,:arm],knuckles[rows,ix,None]-pv[:,:arm]),axis[:,None])
            gap=threat[rows,ix]
            j*=_ramp((gap+1.)/1.)[:,None]
            h+=12.*j[:,:,None]*j[:,None,:]
            g+=12.*j*gap[:,None]

        for _ in range(4):
            dq=np.linalg.solve(h,g[...,None])[...,0]
            capped=np.clip(upper+dq,lo[:,:arm],hi[:,:arm])-upper
            penalty=(abs(dq-capped)>1.e-6)*1.e6
            if not penalty.any():break
            h[:,np.arange(arm),np.arange(arm)]+=penalty
            g+=penalty*capped
        cap=.072 if steady else .09
        raw=upper+.6*np.clip(dq,-cap,cap)+reference[:,:arm]
        sigma=(1.8 if t<22 else .75) if delayed else (1.7 if t<14 else .8)
        if steady:sigma=2.1 if t<20 else 1.1
        upper[:]=np.clip(_smooth(raw,sigma)-reference[:,:arm],lo[:,:arm],hi[:,:arm])
    if steady:
        for _ in range(12):
            q=upper+reference[:,:arm]
            v=np.abs(np.diff(q,axis=0))
            speed=np.maximum(np.vstack([v[:1],v]),np.vstack([v,v[-1:]]))
            acc=np.abs(np.gradient(np.gradient(q,axis=0),axis=0))
            strength=_ramp(np.maximum((speed-.14)/.08,(acc-.045)/.035))
            strength=np.maximum(strength,_smooth(strength,1.25))
            upper[:]=np.clip(upper+strength*(_smooth(q,1.75)-q),lo[:,:arm],hi[:,:arm])
    for step_no in range(42 if wrist_weight else 30 if edge else 18):
        rotations,translations,ax,pv=forward_fk(delta)
        r=rotations[arm-1]
        if step_no==0:
            # initial hand shape, in the arm's pre-rotation frame
            tmp=dict(z,world=w.copy())
            tip={b:k for k,tree in enumerate(trees) for b in tree}
            for b,k in tip.items():
                rr=r.transpose(0,2,1)@rotations[k]
                tmp['world'][:,b,:3]=mv(rr,w[:,b,:3])+mv(r.transpose(0,2,1),translations[k]-translations[arm-1])
                tmp['world'][:,b,3:7]=Rotation.from_matrix(rr@mat(w[:,b,3:7])).as_quat()
            fine,_=_points(tmp['world'],skin,.32)
        v=mv(r.transpose(0,2,1),normal)
        gaps=np.einsum('nij,nj->ni',fine,v)+dot(translations[arm-1]-center,normal)[:,None]
        # Project against the finite convex solid. A point outside the side
        # face's footprint must not be counted as touching its infinite plane.
        if search:
            face_idx = np.zeros(gaps.shape,dtype=np.int16)
            for fi, (vec, distance) in enumerate(planes,1):
                local_n = mv(r.transpose(0,2,1),vec)
                plane = np.einsum('nij,nj->ni', fine, local_n)
                plane += (dot(translations[arm-1]-center,vec)-distance)[:,None]
                outside = plane>gaps
                face_idx[outside] = fi
                np.maximum(gaps, plane, out=gaps)
        else:
            back=np.einsum('nij,nj->ni',fine,mv(r.transpose(0,2,1),rear))+dot(translations[arm-1]-center,rear)[:,None]-width
            back[~held]-=np.clip((1.-fade[~held])*12,0,10)[:,None]
            gaps=np.maximum(back,gaps)
        idx=gaps.argmin(1)
        g=gaps[rows,idx]
        e=np.where(held,.135-g,np.maximum(0.,.12-g))
        e=np.clip(e,-.7,1.3)
        if abs(e).max()<.006:
            break
        p=mv(r,fine[rows,idx])+translations[arm-1]
        if search:
            axis=np.stack([normal]+[a for a,_ in planes],axis=1)[rows,face_idx[rows,idx]]
        else:
            axis=np.where((gaps[rows,idx]==back[rows,idx])[:,None],rear,normal)
        j=dot(np.cross(ax[:,:arm],p[:,None]-pv[:,:arm]),axis[:,None])
        bound=delta[:,:arm]
        j[((bound<=lo[:,:arm]+1e-6)&(j*e[:,None]<0))|
          ((bound>=hi[:,:arm]-1e-6)&(j*e[:,None]>0))]=0.
        step=j*(e/(dot(j,j)+2.))[:,None]
        sigma = (1.45 if step_no<21 else .4) if edge else (1. if step_no<10 else .46)
        if step_no < 30:
            step = _smooth(step, sigma)
        bound[:] = np.clip(bound+step, lo[:,:arm], hi[:,:arm])

    commit(out, delta)



def support_fit(z,rig,skins,surface,held,fade,hands,edge=None,locations=None,delayed=False,steady=False,wrist_weight=0.):
    w=z['world']
    names=[s.lower() for s in z['names']]
    wrists=[names.index(s+('_wrist_yaw_link' if 'qpos' in z else '_wrist')) for s,_ in hands]
    obj=mat(z['objects'][:,3:7])
    inv=obj.transpose(0,2,1)
    origin=z['objects'][:,:3]
    lateral=unit(np.median(mv(inv,w[:,wrists[0],:3]-w[:,wrists[1],:3])[held],axis=0))
    patches=_patches(surface,lateral)
    if patches is None:
        return
    normal,centers=patches
    up=unit(np.median(inv[held,:,2],axis=0))
    tangent=unit(np.cross(up,normal))
    if _norm(tangent)<.9:
        return
    # Lateral is left minus right. Orient the thumb upwards.
    forward=mv(obj,unit(tangent-.55*np.cross(normal,tangent)))
    out={**z,**{k:z[k].copy() for k in ('world','qpos','finger_angles') if k in z}}
    for i,((side,chains),skin) in enumerate(zip(hands,skins)):
        placement = None
        if locations is not None:
            vertices=surface.vertices*[100.,-100.,100.]-centers[i]
            side_normal=normal*(1-2*i)
            polygon=_surface_polygon(vertices,side_normal,-tangent,np.cross(normal,tangent))
            if polygon is None:
                return None
            directions=[]
            for tri in vertices[surface.faces]:
                vec=unit(np.cross(tri[1]-tri[0],tri[2]-tri[0]))
                if _norm(vec)<.99:
                    continue
                if vec @ (tri[0]-vertices.mean(0))<0:
                    vec=-vec
                if vec@side_normal<.99999 and not any(vec@v>.99999 for v in directions):
                    directions.append(vec)
                if len(directions)>18:
                    return None
            planes=[(mv(obj,v),float((vertices@v).max())) for v in directions]
            placement=(polygon,planes,locations.setdefault(side,{}))
        _solve(z,out,rig,side,chains,skin,mv(obj,normal*(1-2*i)),
               origin+mv(obj,centers[i]),forward,held,fade,mv(obj,-tangent),((surface.vertices*[100.,-100.,100.]-centers[i])@(-tangent)).max(),edge,placement,delayed,steady,wrist_weight)
        if delayed and 'qpos' not in z:
            _swivel(out['world'],names,side,_BodyClearance(w,names,side))
    return out
