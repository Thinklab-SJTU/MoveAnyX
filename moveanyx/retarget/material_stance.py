"""Plan base stance from the runtime's fixed material grasps and native wrists.

This module is opt-in for interaction_grasp_v2. It never remaps a wrist/palm,
changes a grasp anchor, or uses an unobserved hand to constrain a stance.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from moveanyx.replay.tracks import paired_replay_track


def solve_material_standoff(samples, manifest, object_centres, object_rotations,
                            frames, height_delta_cm, *, embodiment,
                            reach_reserve_cm=None, max_offset_cm=35., maximum_crouch_cm=4.5):
    from .interaction_grasp import validate_profile
    weights=validate_profile(manifest)
    prefix=paired_replay_track(manifest,embodiment)
    frames=np.unique(np.asarray(frames,dtype=int))
    rows={int(sample['frame']):sample for sample in samples}
    if not len(frames) or any(int(i) not in rows for i in frames):
        raise ValueError('Material stance needs every requested native sample')
    centres=np.asarray(object_centres,dtype=float)
    rotations=Rotation.from_quat(np.asarray(object_rotations,dtype=float))
    mesh=next(mesh for mesh in manifest['target_meshes'] if mesh['role']==prefix+'_object')
    vertices=np.asarray(mesh['vertices'],dtype=float)
    centre=.5*(vertices.min(0)+vertices.max(0))
    constraints=[];hands={};motion_inputs=[]
    for column,side in enumerate(('left','right')):
        required=frames[weights[frames,column]>=.99]
        if not len(required):
            hands[side]=dict(required_frames=0,observed=False)
            continue
        geometry=[rows[int(i)].get(prefix+'_'+side+'_material_grasp') for i in required]
        if any(not isinstance(g,dict) for g in geometry):
            raise ValueError('Missing actual material grasp: '+side)
        anchors=np.asarray([g['object_anchor_local'] for g in geometry],dtype=float)
        if np.max(np.linalg.norm(anchors-anchors[0],axis=1))>1.e-6 or len({g['vertex_index'] for g in geometry})!=1:
            raise ValueError('Planner cannot change the material grasp identity')
        lever=np.asarray([g['wrist_to_material_local_cm'] for g in geometry],dtype=float)
        poses={joint:np.asarray([rows[int(i)][prefix+'_'+side+'_'+joint] for i in required])
               for joint in ('shoulder','elbow','wrist')}
        s,e,w=[poses[joint][:,:3] for joint in ('shoulder','elbow','wrist')]
        upper=np.linalg.norm(e-s,axis=1);lower=np.linalg.norm(w-e,axis=1)
        if min(np.min(upper),np.min(lower))<1.e-3:
            raise ValueError('Degenerate native arm')
        contact=centres[required]+rotations[required].apply(anchors-centre)+[0.,0.,height_delta_cm]
        # The wrist remains in its original orientation. Only the actual skin
        # lever supplies its target; the semantic wrist/palm proxy is absent.
        target=contact-Rotation.from_quat(poses['wrist'][:,3:]).apply(lever)
        # Keep the same percentage of reach available on each measured limb.
        reserve = .02 * (upper + lower) if reach_reserve_cm is None else float(reach_reserve_cm)
        maximum=upper+lower-reserve
        minimum=np.abs(upper-lower)+reserve
        if np.any(maximum<=minimum):raise ValueError('Arm too small for the requested reach reserve')
        native_cos=np.sum((e-s)*(w-e),axis=1)/(upper*lower)
        native_bend=np.arccos(np.clip(native_cos,-1.,1.))
        constraints.append((target-s,minimum,maximum,upper,lower,native_bend))
        motion_inputs.append((required,poses,target-s,upper,lower))
        hands[side]=dict(required_frames=len(required),observed=True,
                         reach_reserve_range_cm=[float(np.min(reserve)), float(np.max(reserve))],
                         vertex_index=geometry[0]['vertex_index'],object_anchor_local=anchors[0].tolist())
    if not constraints:
        return np.zeros(3),dict(applied=False,hands=hands,reason='No complete source contact in this window')
    def inequalities(x):
        shift=np.asarray(x)
        values=[np.array([max_offset_cm**2-np.dot(x[:2],x[:2])])]
        for vector,minimum,maximum,*_ in constraints:
            distance_squared=np.sum((vector-shift)**2,axis=1)
            values.extend((maximum**2-distance_squared,distance_squared-minimum**2))
        return np.concatenate(values)
    def cost(x):
        value=.01*np.dot(x[:2],x[:2])+float(x[2]**2)
        for vector,minimum,maximum,upper,lower,native_bend in constraints:
            d2=np.sum((vector-x)**2,axis=1)
            bend=np.arccos(np.clip((d2-upper**2-lower**2)/(2*upper*lower),-1.,1.))
            value+=float(np.mean((bend-native_bend)**2))
        return value
    # Multiple initial guesses resolve the inner reach-shell ambiguity. The
    # original route direction is preserved; these are base-position offsets.
    starts=[np.zeros(3)]+[np.array([x,y,-maximum_crouch_cm],dtype=float) for x,y in ((0,0),(10,0),(-10,0),(0,10),(0,-10))]
    candidates=[]
    for initial in starts:
        result=minimize(cost,initial,method='SLSQP',bounds=[(-max_offset_cm,max_offset_cm)]*2+[(-maximum_crouch_cm,0.)],
                        constraints=[dict(type='ineq',fun=inequalities)],
                        options=dict(maxiter=160,ftol=1.e-10))
        if np.isfinite(result.x).all() and inequalities(result.x).min()>=-1.e-5:
            candidates.append(result)
    if not candidates:
        raise ValueError('No common material-contact stance within the allowed base-position envelope')
    best=min(candidates,key=lambda value:cost(value.x));offset=np.asarray(best.x)
    subdivisions=np.ones(int(manifest['frames'])-1,dtype=int)
    for ids,poses,vector,upper,lower in motion_inputs:
        goal=vector-offset;distance=np.linalg.norm(goal,axis=1)
        bend=np.degrees(np.arccos(np.clip((distance**2-upper**2-lower**2)/(2*upper*lower),-1.,1.)))
        aim=goal/distance[:,None]
        native_upper=poses['elbow'][:,:3]-poses['shoulder'][:,:3]
        poles=native_upper-aim*np.sum(native_upper*aim,axis=1)[:,None]
        for i in range(len(poles)):
            if np.linalg.norm(poles[i])<1.e-6:
                poles[i]=poles[i-1] if i else np.cross(aim[i],[0,0,1])
                if np.linalg.norm(poles[i])<1.e-6:poles[i]=np.cross(aim[i],[1,0,0])
            poles[i]/=max(np.linalg.norm(poles[i]),1.e-9)
            if i and np.dot(poles[i],poles[i-1])<0:poles[i]*=-1
        along=(upper**2-lower**2+distance**2)/(2*distance)
        elbow=aim*along[:,None]+poles*np.sqrt(np.maximum(upper**2-along**2,0.))[:,None]
        axes=[elbow/upper[:,None],(goal-elbow)/lower[:,None]]
        changes=[np.abs(np.diff(bend))/2.5]
        changes.extend(np.degrees(np.arccos(np.clip(np.sum(a[:-1]*a[1:],axis=1),-1,1)))/4. for a in axes)
        wrist=Rotation.from_quat(poses['wrist'][:,3:])
        changes.append(np.degrees((wrist[:-1].inv()*wrist[1:]).magnitude())/4.)
        for j,delta in enumerate(np.max(changes,axis=0)):
            width=int(ids[j+1]-ids[j])
            factor=max(1,int(np.ceil(delta/max(width,1))))
            subdivisions[ids[j]:ids[j+1]]=np.maximum(subdivisions[ids[j]:ids[j+1]],factor)
    return offset,dict(applied=True,source='actual_fixed_material_grasp_and_authored_wrist',
        embodiment=embodiment,offset_native_cm=offset.tolist(),height_delta_cm=float(height_delta_cm),
        reach_reserve_cm=reach_reserve_cm,maximum_base_offset_cm=max_offset_cm,maximum_crouch_cm=maximum_crouch_cm,
        minimum_constraint_margin_squared_cm=float(inequalities(best.x).min()),hands=hands,
        required_source_substeps=subdivisions.tolist(),
        scope='Native geometric reach with unchanged wrists; final grounding/contact/motion still require runtime validation')


def retime_material_interactions(plan, task_offsets, endpoint_reports, carry_frames, additional_source_substeps=()):
    """Subdivide only acquisition/placement; retain carry rows and route timing."""
    from dataclasses import replace,fields
    count=len(plan.source_frames)
    observed=[np.asarray(r['required_source_substeps'],dtype=int) for r in endpoint_reports if r.get('applied')]
    if not observed:return plan,task_offsets,dict(applied=False,reason='No complete endpoint contacts')
    factors=np.maximum.reduce(observed)
    if len(additional_source_substeps):
        extra=np.asarray(additional_source_substeps,dtype=int)
        if extra.shape!=factors.shape or np.any(extra<1):raise ValueError('Invalid interaction source timing density')
        factors=np.maximum(factors,extra)
    begin,end=map(float,carry_frames)
    indices=[0.];inserted=0
    for i in range(1,count):
        a,b=float(plan.source_frames[i-1]),float(plan.source_frames[i]);steps=1
        outside=(b<=begin or a>=end)
        if outside and b>a and plan.source_blend_alpha[i-1]<=1.e-6 and plan.source_blend_alpha[i]<=1.e-6:
            lo=max(0,int(np.floor(a)));hi=min(len(factors),max(lo+1,int(np.ceil(b))))
            steps=max(1,int(np.max(factors[lo:hi])))
        indices.extend(i-1+np.arange(1,steps+1)/steps);inserted+=steps-1
    positions=np.asarray(indices)
    def interpolate(values,angular=False):
        value=np.asarray(values)
        if angular:value=np.degrees(np.unwrap(np.radians(value)))
        flat=value.reshape(count,-1)
        output=np.column_stack([np.interp(positions,np.arange(count),flat[:,j]) for j in range(flat.shape[1])])
        return output.reshape((len(positions),)+value.shape[1:])
    changes={field.name:interpolate(getattr(plan,field.name),'yaw' in field.name)
        for field in fields(plan) if isinstance(getattr(plan,field.name),np.ndarray)
        and len(getattr(plan,field.name))==count}
    retimed=replace(plan,**changes)
    return retimed,interpolate(task_offsets),dict(applied=bool(inserted),inserted_frames=inserted,
        source='native material wrist reach and joint-angle changes',
        original_frames=count,frames=len(positions),carry_walking_time_seconds=plan.walking_time_seconds,
        source_substeps=factors.tolist(),maximum_source_substeps=int(factors.max()),target_flexion_step_degrees=2.5,target_axis_step_degrees=4.,
        scope='One source traversal of interaction phases; carry samples, requested speed and grasp weights unchanged')


def refine_material_timing_from_trace(trace, manifest, *, embodiment, current_substeps=(), tolerance_cm=.1):
    """Refine interaction time only for measured, reachable grasps that lag.

    A carry-speed change, an unreachable target or missing material evidence
    cannot be repaired by this function. It never changes a grasp or pose.
    """
    from .interaction_grasp import validate_profile
    weights=validate_profile(manifest)
    prefix=paired_replay_track(manifest,embodiment)
    factors=np.ones(len(weights)-1,dtype=int)
    if len(current_substeps):
        if len(current_substeps)!=len(factors):raise ValueError('Source timing density length mismatch')
        factors=np.maximum(factors,np.asarray(current_substeps,dtype=int))
    original=factors.copy();begin,end=map(float,manifest['hoi_nav_phases']['carry'])
    evidence=[];blocked=0;unreachable=0
    def value(row,side,suffix):return row.get(side+suffix,row.get(prefix+'_'+side+suffix))
    for previous,row in zip(trace[:-1],trace[1:]):
        a,b=float(previous['source_frame']),float(row['source_frame'])
        if b<=a:continue
        for column,side in enumerate(('left','right')):
            if np.interp(b,np.arange(len(weights)),weights[:,column])<.99:continue
            if value(row,side,'_grasp_closure_measurement')!='skinned_material_vertex':continue
            contact=value(row,side,'_grasp_closure_contact_world')
            if contact is None or prefix+'_'+side+'_object_anchor_local' not in row:continue
            pose=np.asarray(row['object_pose_cm_quat_xyzw'],dtype=float)
            goal=pose[:3]+Rotation.from_quat(pose[3:]).apply(row[prefix+'_'+side+'_object_anchor_local'])
            error=float(np.linalg.norm(np.asarray(contact)-goal))
            if error<=tolerance_cm:continue
            if not (b<=begin or a>=end):blocked+=1;continue
            shoulder_key=prefix+'_'+side+('_solver_shoulder' if prefix+'_'+side+'_solver_shoulder' in row else '_shoulder')
            s,e,w=[np.asarray(row[key]) for key in (shoulder_key,prefix+'_'+side+'_elbow',prefix+'_'+side+'_wrist')]
            ps,pe,pw=[np.asarray(previous[key]) for key in (shoulder_key,prefix+'_'+side+'_elbow',prefix+'_'+side+'_wrist')]
            upper,lower=np.linalg.norm(e[:3]-s[:3]),np.linalg.norm(w[:3]-e[:3])
            target=w[:3]+goal-np.asarray(contact)
            distance=np.linalg.norm(target-s[:3])
            if distance>upper+lower+.05 or distance<abs(upper-lower)-.05:
                unreachable+=1;continue
            desired=np.degrees(np.arccos(np.clip((distance**2-upper**2-lower**2)/(2*upper*lower),-1,1)))
            u,l=pe[:3]-ps[:3],pw[:3]-pe[:3]
            prior=np.degrees(np.arccos(np.clip(np.dot(u,l)/np.linalg.norm(u)/np.linalg.norm(l),-1,1)))
            aim,previous_aim=target-s[:3],pw[:3]-ps[:3]
            angle=np.degrees(np.arccos(np.clip(np.dot(aim,previous_aim)/np.linalg.norm(aim)/np.linalg.norm(previous_aim),-1,1)))
            required=max(abs(desired-prior)/2.5,angle/3.)
            if required<=1.:continue
            density=int(np.ceil(required/(b-a)))
            if density>120:continue
            lo=max(0,int(np.floor(a)));hi=min(len(factors),int(np.ceil(b)))
            factors[lo:hi]=np.maximum(factors[lo:hi],density)
            evidence.append(dict(side=side,source_interval=[a,b],closure_error_cm=error,
                desired_bend_step_degrees=float(abs(desired-prior)),aim_step_degrees=float(angle),
                minimum_source_substeps=density))
    return tuple(map(int,factors)),dict(changed=bool(np.any(factors>original)),
        source='actual skinned material residual plus reachable wrist kinematics',
        blocked_carry_speed_samples=blocked,unreachable_samples=unreachable,evidence=evidence,
        scope='Only acquisition/placement timing; no target, pose, contact-weight or walking-speed relaxation')
