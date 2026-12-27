"""G1 body-first grasp IK with fixed object-frame material contacts.

No point-to-surface attraction, per-frame face selection, or elbow branch
changes. Both arms and the sampled foot trajectories share one body stance.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation,Slerp
from moveanyx.robots.g1.kinematics import G1Kinematics
from moveanyx.robots.g1 import G1_JOINT_NAMES_29
from moveanyx.contact.object_relative_contact import place_body_for_contacts,IncompatibleContact
from moveanyx.contact.ground_contact import box_distance
from moveanyx.contact.box_source_contact import contact_residual_m


class LegacyObjectRelativeContact:
    def __init__(self, replay, geometry, *, original_reference_roots=None, surface_mapping=None):
        self.fk=G1Kinematics();self.geometry=geometry;self.replay=replay
        m=replay.manifest
        if m.get('object_relative_surface_kind')=='triangle_material_v1' or m.get('g1_original_human_reference')=='semantic_arm_v1':
            self.fk.load_urdf_limits(self.fk.model_path.with_name('g1_29dof_w_hands_capsule.urdf'))
        mesh=next(x for x in m['target_meshes'] if x.get('role')=='target_object')
        v=np.asarray(mesh['vertices'])*[.01,-.01,.01]
        self.lower,self.upper=v.min(0),v.max(0)
        self.vertices=v
        self.surface_map=None
        if m.get('object_relative_surface_kind')=='triangle_material_v1':
            if surface_mapping is None:
                from moveanyx.contact.object_relative_surface import surface_map as surface_mapping
            self.surface_map = surface_mapping(m, 'target_object')
        self.weights=np.asarray(m['interaction_contact_weights'],float)
        if self.weights.shape!=(replay.frames,2) or not np.isfinite(self.weights).all():
            raise ValueError('Missing source per-hand contact timing')
        self.contacts={};self.previous=None;self.previous_reference=None
        self.original_human=None;self.source_elbow_bounds=None
        from .reference_roots import OriginalG1ReferenceRoots
        self.original_reference_roots=(OriginalG1ReferenceRoots(original_reference_roots,replay.frames)
            if original_reference_roots is not None else OriginalG1ReferenceRoots.from_replay(replay))
        self.previous_full_correction=None
        first=int(m['hoi_nav_phases'].get('grasp_reference_frame',m['hoi_nav_phases']['carry'][0]))
        for col,side in enumerate(('left','right')):
            required=np.flatnonzero(self.weights[:,col]>=.99)
            if not len(required):continue
            info=m['object_relative_contacts'][side]
            index=int(info.get('source_calibration_frame',required[np.argmin(abs(required-first))]))
            if index not in required:raise ValueError('G1 calibration must use original observed contact timing')
            sample=replay.sample(index)
            p,R,_,_=self.fk.forward(np.asarray(sample['qpos']))
            op=np.asarray(next(x['pose'] for x in sample['object_poses'] if x['role']=='target_object'))
            rotation=Rotation.from_quat(op[3:]*[-1,1,-1,1]).as_matrix()
            wrist=self.fk.names[side+'_wrist_yaw_link']
            local=geometry[side]@R[wrist].T@rotation
            if self.surface_map is not None:
                _,anchor,normal=self.surface_map.resolve(info)
                full_local=(p[wrist]+geometry[side]@R[wrist].T-op[:3]*[.01,-.01,.01])@rotation
                material=int(np.argmin(np.linalg.norm(full_local-anchor,axis=1)))
                axis=int(np.argmax(abs(normal)));sign=1 if normal[axis]>=0 else -1
            else:
                axis,sign=int(info['face_axis']),int(info['face_sign'])
                material=int(np.argmin(sign*local[:,axis]))
                anchor=(self.lower+self.upper)/2+np.asarray(info['normalized_surface'])*(self.upper-self.lower)/2
                normal=np.eye(3)[axis]*sign
            hint=m.get('object_relative_g1_material_hints',{}).get(side)
            if hint is not None:
                if hint.get('method')!='source_support_v1' or self.surface_map is not None:
                    raise ValueError('Hand support hint requires the explicit known box-face contract')
                from moveanyx.contact.grasp_material import select_support_material
                normal_in_wrist=R[wrist].T@rotation@normal
                material=select_support_material(geometry[side],normal_in_wrist,hint['reference_lever_local_m'])
            self.contacts[side]=dict(material=material,anchor=anchor,normal=normal,residual=contact_residual_m(info,normal),
                lever=geometry[side][material].copy(),wrist_rotation=rotation.T@R[wrist],
                source_contact=(p[wrist]+R[wrist]@geometry[side][material]-op[:3]*[.01,-.01,.01])@rotation,
                face_axis=axis,face_sign=sign,normalized_surface=info.get('normalized_surface'),rotation_mode=info.get('rotation_mode','rigid'))
        self.nodes={side+'_'+joint:self.fk.names[side+'_'+joint] for side in ('left','right')
                    for joint in ('wrist_yaw_link','ankle_roll_link')}
        self.masks={}
        for node in self.nodes.values():
            ids=[];i=node
            while i>=0:
                parent,_,_,jid,_=self.fk.nodes[i]
                if jid>=0:ids.append(jid)
                i=parent
            mask=np.zeros(29);mask[ids]=1.;self.masks[node]=mask

    def adapt(self,source_qpos,object_position,object_rotation,task_offset,root_offset,*,source_frame,source_frame_b=None,source_blend_alpha=0.,material_corrections=None):
        source=np.asarray(source_qpos,float);reference=source.copy();reference[:3]+=root_offset
        rp,rR,_,_=self.fk.forward(reference)
        obj=object_position+task_offset;targets={};alpha={};arms=[];desired_materials={}
        for col,side in enumerate(('left','right')):
            other=source_frame if source_frame_b is None else source_frame_b
            a=float((1-source_blend_alpha)*np.interp(source_frame,np.arange(len(self.weights)),self.weights[:,col])+source_blend_alpha*np.interp(other,np.arange(len(self.weights)),self.weights[:,col]));alpha[side]=a
            if a>=.99:a=1.
            if side not in self.contacts:continue
            c=self.contacts[side];w=self.fk.names[side+'_wrist_yaw_link']
            rotation=(rR[w].copy() if c['rotation_mode']=='authored' else object_rotation@c['wrist_rotation'])
            rotation=Slerp([0,1],Rotation.from_matrix([rR[w],rotation]))([a]).as_matrix()[0]
            authored_point=(rp[w]-root_offset+rR[w]@c['lever']-object_position)@object_rotation
            # Fade the entire contact displacement, including calibration
            # bias, so a released arm returns to its authored reach shell.
            contact=obj+object_rotation@(a*(c['anchor']+c['residual'])+(1-a)*authored_point)
            wrist=contact-rotation@c['lever']
            if a<.99 and self.surface_map is None:
                points=self.geometry[side]@rotation.T+wrist
                local=(points-obj)@object_rotation
                if self.replay.manifest.get('hoi_nav_interaction_type') in {'take','drag','shove'}:
                    from moveanyx.contact.contact_clearance import box_clearance_offset
                    wrist+=object_rotation@box_clearance_offset(local,self.lower,self.upper)
                elif box_distance(local,self.lower,self.upper).min()<.0002:
                    axis,sign=c['face_axis'],c['face_sign']
                    plane=sign*(self.upper if sign>0 else self.lower)[axis]
                    outward=max(0.,plane+.0002-np.min(sign*local[:,axis]))
                    wrist+=object_rotation@c['normal']*outward
            desired_materials[side]=wrist+rotation@c['lever']
            if material_corrections is not None and side in material_corrections:
                correction=np.asarray(material_corrections[side],float)
                if correction.shape!=(3,) or not np.isfinite(correction).all() or np.linalg.norm(correction)>.002:
                    raise ValueError('Native material feedback exceeds the 2mm numerical calibration envelope')
                wrist+=correction
            targets[side]=(wrist,rotation)
            ids=[self.fk.names[side+'_'+x] for x in ('shoulder_pitch_link','elbow_link','wrist_yaw_link')]
            arms.append(rp[ids])
        shift=np.zeros(3)
        if arms:
            try:
                shift,_=place_body_for_contacts(arms,[t[0] for t in targets.values()],
                    previous=None if self.previous is None else self.previous[:3]-self.previous_reference[:3])
            except IncompatibleContact:
                # The two-link reach shell is only an initializer for this
                # multijoint robot. Final FK constraints and elbow bounds own
                # acceptance, never the initial estimate.
                shift=np.mean([target[0]-rp[self.nodes[side+'_wrist_yaw_link']]
                    for side,target in targets.items()],axis=0);shift[2]=0.
        ids=np.arange(12,29)
        initial=np.r_[shift[:2],reference[19:]]
        lower=np.r_[[-.8,-.8],self.fk.limits[ids,0]]
        upper=np.r_[[.8,.8],self.fk.limits[ids,1]]
        prior=np.full(17,.01)
        for j,name in enumerate(G1_JOINT_NAMES_29[12:]):
            degrees=45.
            if name.startswith('waist'):degrees=5.;prior[j]=.05
            if 'elbow' in name:degrees=8.;prior[j]=.05
            if 'wrist' in name:degrees=90.;prior[j]=.005
            lower[2+j]=max(lower[2+j],reference[19+j]-np.deg2rad(degrees))
            upper[2+j]=min(upper[2+j],reference[19+j]+np.deg2rad(degrees))
        source_elbow_audit=None
        if self.replay.manifest.get('g1_original_human_reference')=='semantic_arm_v1':
            if self.original_human is None:
                from moveanyx.motion.original_source_pose import OriginalHumanPose
                from .source_elbow import G1SourceElbowBounds
                self.original_human=OriginalHumanPose.from_replay(self.replay.root,self.replay.manifest)
                self.source_elbow_bounds=G1SourceElbowBounds(self.fk)
            wanted=self.original_human.elbows(source_frame,
                source_frame if source_frame_b is None else source_frame_b,source_blend_alpha)
            source_elbow_audit={}
            for side in ('left','right'):
                joint=G1_JOINT_NAMES_29.index(side+'_elbow_joint');column=2+joint-12
                lower[column],upper[column]=self.source_elbow_bounds.nearest(side,wanted[side],
                    reference[7+joint],lower[column],upper[column])
                source_elbow_audit[side]=dict(original_human_degrees=wanted[side],
                    total_budget_degrees=8.,joint_bounds_radians=[lower[column],upper[column]])
        if self.previous is not None:
            initial[2:]+=self.previous[19:]-self.previous_reference[19:]
        cache={}

        def evaluate(x):
            if 'x' in cache and np.array_equal(x,cache['x']):return cache['value']
            q=reference.copy();q[:2]+=x[:2];q[19:]=x[2:]
            p,R,origins,axes=self.fk.forward(q);values=[];jac=[]
            for side in ('left','right'):
                entries=[]
                if side in targets:entries.append(('wrist_yaw_link',*targets[side],False))
                for joint,target,orientation,foot in entries:
                    node=self.nodes[side+'_'+joint];mask=self.masks[node]
                    J=np.zeros((3,19));J[:,:2]=np.eye(3)[:,:2]
                    J[:,2:]=np.cross(axes[ids],p[node]-origins[ids]).T*mask[ids]
                    JR=np.zeros((9,19))
                    JR[:,2:]=np.column_stack([np.cross(axis,R[node].T).T.ravel() for axis in axes[ids]])*mask[ids]
                    values.extend([100*(p[node]-target),10*(R[node]-orientation).ravel()])
                    jac.extend([100*J,10*JR])
            values.extend([prior*(x[2:]-reference[19:]),.01*(x[:2]-shift[:2])])
            jac.extend([np.c_[np.zeros((17,2)),np.diag(prior)],np.c_[np.eye(2)*.01,np.zeros((2,17))]])
            result=(np.concatenate(values),np.vstack(jac));cache.update(x=x.copy(),value=result)
            return result
        result=least_squares(lambda x:evaluate(x)[0],np.clip(initial,lower+1e-9,upper-1e-9),
            jac=lambda x:evaluate(x)[1],bounds=(lower,upper),max_nfev=100,
            ftol=1e-10,xtol=1e-10,gtol=1e-10)
        recovered=False
        reference_correction=None
        if self.original_reference_roots is not None:
            reference_correction=source[:3]-self.original_reference_roots.sample(source_frame,
                source_frame if source_frame_b is None else source_frame_b,source_blend_alpha)
        if self.previous is not None:
            previous_shift=self.previous[:2]-self.previous_reference[:2]
            step_radius=.05
            if reference_correction is not None and self.previous_full_correction is not None:
                dz=reference_correction[2]-self.previous_full_correction[2]
                if abs(dz)>=.05:
                    raise ValueError('Original-reference vertical correction is discontinuous; reject the match')
                previous_shift=self.previous_full_correction[:2]-reference_correction[:2]
                step_radius=float(np.sqrt(.05**2-dz**2))
            if np.linalg.norm(result.x[:2]-previous_shift)>step_radius:
                # Contact remains hard. Only a branch jump invokes this local
                # solve; ordinary accepted frames retain their exact behavior.
                contact_rows=12*len(targets)
                def continuous(x):
                    value,jacobian=evaluate(x)
                    value=value.copy();jacobian=jacobian.copy()
                    value[:contact_rows]*=10.;jacobian[:contact_rows]*=10.
                    delta=x[:2]-previous_shift;length=np.linalg.norm(delta)
                    excess=max(0.,length-max(0.,step_radius-.001))
                    radial=np.zeros(19)
                    if excess>0:radial[:2]=10.*delta/max(length,1e-12)
                    return (np.r_[value,.1*delta,10.*excess],
                        np.vstack([jacobian,np.c_[np.eye(2)*.1,np.zeros((2,17))],radial]))
                continuous_lower=lower.copy();continuous_upper=upper.copy()
                continuous_lower[:2]=np.maximum(lower[:2],previous_shift-step_radius)
                continuous_upper[:2]=np.minimum(upper[:2],previous_shift+step_radius)
                seed=initial.copy();seed[:2]=previous_shift
                refined=least_squares(lambda x:continuous(x)[0],
                    np.clip(seed,continuous_lower+1e-9,continuous_upper-1e-9),
                    jac=lambda x:continuous(x)[1],bounds=(continuous_lower,continuous_upper),
                    max_nfev=180,ftol=1e-11,xtol=1e-11,gtol=1e-11)
                if np.linalg.norm(refined.x[:2]-previous_shift)>step_radius+1e-6:
                    raise ValueError('Fixed G1 contacts require a discontinuous body correction; reject the match')
                result=refined;recovered=True
        q=reference.copy();q[:2]+=result.x[:2];q[19:]=result.x[2:]
        p,R,_,_=self.fk.forward(q);metrics={}
        for side in ('left','right'):
            palm=self.fk.names[side+'_palm_pad']
            surface=(obj+object_rotation@self.contacts[side]['anchor'] if side in self.contacts else p[palm])
            metrics[side]=dict(alpha=alpha[side],body_translation_m=np.r_[result.x[:2],0.].tolist(),
                target_m=p[palm].tolist(),surface_m=surface.tolist())
            if side not in targets:continue
            c=self.contacts[side];w=self.nodes[side+'_wrist_yaw_link'];contact=p[w]+R[w]@c['lever']
            anchor=obj+object_rotation@c['anchor']
            metrics[side].update(anchor_vertex=c['material'],anchor_local_m=c['anchor'].tolist(),
                wanted_material_native_m=desired_materials[side].tolist(),
                actual_contact_native_m=contact.tolist(),actual_anchor_native_m=anchor.tolist(),
                material_error_cm=float(np.linalg.norm(contact-anchor)*100),
                wrist_position_error_cm=float(np.linalg.norm(p[w]-targets[side][0])*100),
                wrist_rotation_error_degrees=float(np.degrees(Rotation.from_matrix(R[w]@targets[side][1].T).magnitude())))
        self.pose_audit=dict(kind='g1_object_relative_pose',reference_qpos=reference.tolist(),solved_qpos=q.tolist(),
            body_continuity_recovery_used=recovered)
        if source_elbow_audit is not None:self.pose_audit['original_human_elbow_constraints']=source_elbow_audit
        if reference_correction is not None:
            total=reference_correction+np.r_[result.x[:2],0.]
            self.pose_audit['full_original_reference_body_correction_m']=total.tolist()
            self.previous_full_correction=total.copy()
        self.previous=q.copy();self.previous_reference=reference.copy()
        q[:3]-=root_offset
        return q,metrics
