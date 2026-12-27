"""Time-coherent, multi-region grasp IK. All solver distances in replay cm."""
import numpy as np
from .grasp_refinement import _frame, _log, _smooth, _norm, _sphere, _points
from .support_patches import _BodyClearance, _hand_fk, _controls, _patches
from .hand_fit._chains import mat, mv, unit, dot


# Each tuple defines a single clip-wide IK initialization.
# Pitch, vertical offset (relative to the object) and neutral-angle blend.
SEEDS = (
    ("reach", 0.38, 0.12, 0.94),
    ("reach", -0.21, -0.03, 0.4),
    ("reach", 0.7, -0.37, 1),
    ("reach", -0.48, 0.64, 0.98),
    ("guard", 0.19, 0.15, 0.92),
    ("guard", -0.51, 0.62, 0.64),
    ("guard", 0.67, 0.53, 0.98),
    ("guard", -0.17, -0.28, 0.9),
    ("rim", 0.14, 0.05, 0.96),
    ("rim", 0.7, 0.31, 0.75),
    ("rim", -0.33, 0.6, 0.91),
    ("extend", 0.45, -0.28, 1),
    ("extend", -0.65, 0.46, 0.36),
    ("extend", -0.1, 0.29, 0.9),
)


def _transpose(m):
    return m.swapaxes(1, 2)


def _contacts(z, surface, held, body, side, wrists, mcp, pitch, offset, mode):
    obj = mat(z['objects'][:, 3:7])
    origin = z['objects'][:, :3]
    sign = 1 if side == 'left' else -1
    sphere = _sphere(surface)
    if sphere is not None:
        # A round object may spin during transport. Its texture orientation
        # should not drag the wrist around the ball.
        center = origin + mv(obj, sphere[0])
        radius = sphere[1]
        approach = unit(_smooth(center-body.mid, 2.4))
        up = unit(np.cross(sign*body.lat, approach))
        lateral = unit(np.cross(approach, up))
        normal = unit(sign*lateral + offset*up)
        forward = unit(approach + pitch*np.cross(sign*normal, approach))
        anchor = (center + (radius+1.7)*normal - forward*3.4 if mode == "rim"
                  else center + (radius+2.)*normal - forward*1.6)
        def field(points):
            diff = points-center[:, None]
            return _norm(diff)-radius, diff
        return anchor, forward, normal, field, False
    local = _transpose(obj)
    lateral = unit(np.median(mv(local,wrists[:,0]-wrists[:,1])[held],axis=0))
    if _norm(lateral)<.9:
        return None
    patches = _patches(surface,lateral)
    verts = surface.vertices*[100.,-100.,100.]
    if patches is not None:
        direction, faces = patches
        norm = sign*direction
        center = faces[int(sign<0)]
        up = unit(np.median(local[held,:,2],axis=0))
        tangent = unit(np.cross(up,direction))
        if _norm(tangent)<.9:
            return None
        top = np.cross(direction,tangent)
        direction = unit(tangent+pitch*top)
        reach = np.max((center-verts) @ tangent)
        inset = {"guard": .34, "extend": -.3, "rim": .70, "reach": .94}[mode]
        anchor = center - tangent*(inset*reach) + top*(offset*reach) + norm*2.
        # A finite face, including the two adjacent edges, bounds the contact.
        basis = np.stack([norm,-tangent,top],axis=1)
        extent = (verts-center)@basis
        bounds = extent.max(0)
        def field(points):
            q = (points-origin[:,None])@obj
            v = (q-center)@basis
            axes = np.stack([v[:,:,0],v[:,:,1]-bounds[1],abs(v[:,:,2])-bounds[2]],axis=-1)
            k = axes.argmax(2)
            d = basis.T[k]
            d[(k==2)&(v[:,:,2]<0)] *= -1.
            return axes.max(2), d@local
    elif surface.planes is None and mode in ("rim","extend"):
        # Follow the exposed high rim. Cap the depth of the ray field
        # so an opening cannot pull a fingertip through the object.
        from .grasp_refinement import _Envelope
        up = unit(np.median(local[held,:,2],axis=0))
        lateral = unit(lateral-up*dot(lateral,up))
        if _norm(lateral)<.9:
            return None
        norm = sign*lateral
        tangent = np.cross(up,lateral)
        height = verts @ up
        band = verts[height>height.max()-5.]
        edge = band[band@norm > (band@norm).max()-2.]
        patch = np.median(edge,axis=0)
        direction = unit(-up+pitch*tangent)
        anchor = patch + norm*2.5 + (up*(offset*3.)+tangent*2. if mode=="extend" else up*(offset*6.))
        shell = _Envelope(surface,norm)
        outside = (edge@norm).max()
        def field(points):
            q = (points-origin[:,None])@obj
            gap = np.minimum(shell.clearance(q),q@norm-outside+(6. if mode=="extend" else 1.1))
            return gap,np.broadcast_to(mv(obj,norm)[:,None],points.shape)
    elif surface.planes is None:
        # Start from the measured grasp point and the nearest exposed surface.
        from .grasp_refinement import _Envelope
        start = np.median(mv(local,mcp-origin)[held],axis=0)
        base = unit(np.median(mv(local,body.mid-mcp)[held],axis=0))
        norm = sign*lateral
        if mode == "guard":
            # Retain a distinct support bank per hand on narrow open objects.
            up = unit(np.median(local[held,:,2],axis=0))
            norm = sign*unit(lateral - up*dot(lateral,up))
            if _norm(norm)<.9:
                return None
            start += norm*3.
        approach = unit(base-norm*dot(base,norm))
        if _norm(approach)<.9:
            return None
        direction = unit(-approach+pitch*np.cross(sign*norm,-approach))
        shell = _Envelope(surface,norm)
        anchor = verts[np.argmin(_norm(verts-start))]
        anchor = anchor+direction*(offset*(3. if mode=="guard" else 5.))
        anchor = anchor + norm*(2.-shell.clearance(anchor[None])[0])
        def field(points):
            q = (points-origin[:,None])@obj
            gap = shell.clearance(q)
            return gap, np.broadcast_to(mv(obj,norm)[:,None],points.shape)
    else:
        return None
    return origin+mv(obj,anchor),mv(obj,direction),mv(obj,norm),field,surface.planes is None


def _fit_side(z, out, rig, skin, side, chains, held, fade, body, wrist, contact, neutral, mode):
    anchor, forward, normal, field, surface_open = contact
    w = z['world']
    n = len(w)
    rows = np.arange(n)
    sign = 1 if side == 'left' else -1
    index, middle = [w[:, chains[k].ids[0], :3] for k in ('index','middle')]
    mcp = (index+middle)*.5
    basis = _frame(mcp-w[:, wrist, :3], index-middle)
    target = _frame(forward, np.cross(sign*normal, forward)) @ _transpose(basis)
    links, writes, lo, hi = _controls(z, rig, side, chains, basis)
    (trees, cloud, bones, groups, affects, owners, by_owner, driver_map,
     delta, arm, prior, fk, ref, commit) = _hand_fk(z, rig, skin, chains, links, writes, lo, .58)
    delta[:] = np.clip(-ref*neutral, lo, hi)
    # Blend absolute hinge angles over the transition, not independent
    # corrections to the sometimes discontinuous seed pose.
    weight = fade[:, None]
    goal = mcp + weight*(anchor-mcp)
    body.socket = {"guard": .19, "extend": .29, "rim": .32, "reach": .26}[mode]
    prior = np.r_[np.full(arm, 1.7),np.full(lo.shape[1]-arm, .52)]
    def cloud_fk(rot, trans):
        points = cloud.copy()
        for o, ix in by_owner.items():
            if o >= 0:
                points[:, ix] = cloud[:, ix] @ _transpose(rot[o]) + trans[o][:, None]
        return points

    for it in range(80):
        rot, trans, axes, piv = fk(delta)
        r = rot[arm-1]
        p = mv(r, mcp) + trans[arm-1]
        j = np.zeros((n, 6+len(groups), lo.shape[1]))
        e = np.zeros(j.shape[:2])
        attraction = 1.4 if it < 22 else (1.15 if mode in ("rim","extend") else .64)
        j[:,:3,:arm] = _transpose(np.cross(axes[:,:arm],p[:,None]-piv[:,:arm]))*attraction
        e[:,:3] = (goal-p)*attraction
        orient = 9. if it < 18 else 4. if it < 38 else 2.1
        j[:,3:6,:arm] = _transpose(axes[:,:arm])*orient
        e[:,3:6] = orient*(weight*_log(target@_transpose(r))-(1-weight)*_log(r))
        if it >= 13:
            points = cloud_fk(rot, trans)
            gap, directions = field(points)
            for k, (digit, ix) in enumerate(groups, 6):
                idx = ix[gap[:, ix].argmin(1)]
                axis = unit(directions[rows, idx])
                pos = points[rows, idx]
                grad = dot(np.cross(axes,pos[:,None]-piv),axis[:,None])*affects[idx]
                error = .13-gap[rows, idx]
                pull = 5.7 if digit=='palm' else 4.3 if digit in ('index','middle','thumb') else 1.8
                scale = np.where(error>0., 10., pull*held)
                j[:,k] = (grad @ driver_map)*scale[:,None]
                e[:,k] = np.clip(error, -3., 4.)*scale
        jt = _transpose(j)
        h = jt@j + np.diag(prior)
        g = mv(jt,e) - prior*(delta+ref*weight*.65)
        body.protect(h[:,:arm,:arm],g[:,:arm],axes,piv,p,p, p[:,None])
        if mode != "reach":
            # Keep the upper arm outside a raised knee. Apply a lateral
            # separating force, including when the two axes nearly coincide.
            knee = body.knee
            for alpha in (.58, .88, 1.):
                point = (1-alpha)*piv[:,0]+alpha*piv[:,3]
                direction = unit(point-knee+body.lat*4.)
                err = (.89 if mode in ("rim","extend") else .76)*body.arm - _norm(point-knee)
                grad = dot(np.cross(axes[:,:3],point[:,None]-piv[:,:3]),direction[:,None])
                grad[err<0.] = 0.
                h[:,:3,:3] += 35.*grad[:,:,None]*grad[:,None,:]
                g[:,:3] += 35.*grad*err[:,None]
            # A palm beside a large prop can fit while its thumb or wrist
            # camera contacts the torso. Keep the wrist and pad clear together.
            for point, scale in [(piv[:,6],1.25),(p,1.27)] if mode=="extend" else [(piv[:,6],1.1),(p,1.15)]:
                t = dot(point-body.pelvis,body.up)
                axis = body.pelvis+np.clip(t,0.,_norm(body.mid-body.pelvis))[:,None]*body.up
                direction = unit(point-axis+(5. if mode=="extend" else .2)*body.front)
                err = scale*body.radius - _norm(point-axis)
                grad = dot(np.cross(axes[:,:arm],point[:,None]-piv[:,:arm]),direction[:,None])
                grad[err<0.] = 0.
                h[:,:arm,:arm] += 26.*grad[:,:,None]*grad[:,None,:]
                g[:,:arm] += 26.*grad*err[:,None]
        # Hold the elbow outside the ribs while keeping the hand fixed.
        axis = body.lat + .18*body.front
        margin = body.width+.36*body.arm-dot(piv[:,3]-body.mid,axis)
        outward = dot(np.cross(axes[:,:3],piv[:,3,None]-piv[:,:3]),axis[:,None])
        outward[margin<0.] = 0.
        h[:,:3,:3] += 24.*outward[:,:,None]*outward[:,None,:]
        g[:,:3] += 24.*outward*margin[:,None]
        for _ in range(4):
            step = np.linalg.solve(h,g[...,None])[...,0]
            cap = np.clip(delta+step,lo,hi)-delta
            pen = (abs(cap-step)>1.e-6)*1.e5
            if not pen.any():
                break
            h[:,np.arange(len(prior)),np.arange(len(prior))] += pen
            g += pen*cap
        rate = .74 if it < 20 else .44 if it < 46 else .24
        sigma = 2.4 if it < 40 else 1.35 if it < 62 else .82
        q = _smooth(delta+ref+rate*np.clip(step,-.15,.15),sigma)
        delta[:] = np.clip(q-ref,lo,hi)

    # Joint smoothing alone misses discontinuities from upstream torso motion.
    # Track a low-pass trajectory in world space for wrist AND knuckle line.
    # Use fixed targets throughout the solve to prevent diffuse drift.
    witness = np.stack([w[:,wrist,:3],index,middle],1)
    for it in range({"guard": 9, "extend": 14, "rim": 14, "reach": 16}[mode]):
        rot, trans, axes, piv = fk(delta)
        points = witness @ _transpose(rot[arm-1])+trans[arm-1][:,None]
        if it == 0:
            target_points = _smooth(points,2.35 if mode=="reach" else 1.75)
        j = np.cross(axes[:,None,:arm],points[:,:,None]-piv[:,None,:arm])
        j = j.transpose(0,1,3,2).reshape(n,-1,arm)
        h = _transpose(j)@j + 9.*np.eye(arm)
        g = mv(_transpose(j),(target_points-points).reshape(n,-1))
        d = delta[:,:arm]
        for _ in range(4):
            step = np.linalg.solve(h,g[...,None])[...,0]
            cap = np.clip(d+step,lo[:,:arm],hi[:,:arm])-d
            penalty = (abs(cap-step)>1e-6)*1.e5
            if not penalty.any():
                break
            h[:,np.arange(arm),np.arange(arm)] += penalty
            g += penalty*cap
        d[:] = np.clip(d+.62*np.clip(step,-.095,.095),lo[:,:arm],hi[:,:arm])
    # Recompute the actual skinned surface once. Use rigid arm corrections
    # for the final clearance projection, preserving coupled finger drivers.
    commit(out, delta)
    fine, _ = _points(out['world'],skin,.32)
    rot, trans, _, _ = fk(delta)
    fine = (fine-trans[arm-1][:,None]) @ rot[arm-1]
    clearance = {"guard": .39, "extend": .31, "rim": .28, "reach": .33}[mode] if surface_open else (.22 if mode=="rim" else .14 if mode=="extend" else .12)
    for it in range(46 if mode=="reach" else 39):
        rot, trans, axes, piv = fk(delta)
        points = fine @ _transpose(rot[arm-1])+trans[arm-1][:,None]
        gap, directions = field(points)
        idx = gap.argmin(1)
        normal = unit(directions[rows,idx])
        err = clearance-gap[rows,idx]
        err = np.clip(np.where(held,err,np.maximum(0.,err)),-.34 if mode in ("rim","extend") else -.8,1.3)
        if abs(err).max()<.005:
            break
        j = dot(np.cross(axes[:,:arm],points[rows,idx,None]-piv[:,:arm]),normal[:,None])
        d = delta[:,:arm]
        j[((d<=lo[:,:arm]+1e-6)&(j*err[:,None]<0))|((d>=hi[:,:arm]-1e-6)&(j*err[:,None]>0))] = 0.
        step = j*(err/(dot(j,j)+2.))[:,None]
        d[:] = np.clip(d+_smooth(step,1.15 if it<18 else .68 if it<27 else .24),lo[:,:arm],hi[:,:arm])
    for key,col,_ in writes:
        out[key][:,col] = z[key][:,col]
    commit(out, delta)


def coupled_fit(z, rig, skins, surface, held, fade, hands, seed):
    mode, pitch, offset, neutral = seed
    names = [s.lower() for s in rig.names]
    wrists = [names.index(side+('_wrist_yaw_link' if 'qpos' in z else '_wrist')) for side,_ in hands]
    out = dict(z)
    for key in ('world','qpos','finger_angles'):
        if key in z:
            out[key] = z[key].copy()
    for (side, chains), skin, wrist in zip(hands, skins, wrists):
        body = _BodyClearance(z['world'],names,side,False,True)
        mcp = z['world'][:, [chains[k].ids[0] for k in ('index','middle')],:3].mean(1)
        contact = _contacts(z,surface,held,body,side,z['world'][:,wrists,:3],mcp,pitch,offset,mode)
        if contact is None:
            return None
        _fit_side(z,out,rig,skin,side,chains,held,fade,body,wrist,contact,neutral,mode)
    return out
