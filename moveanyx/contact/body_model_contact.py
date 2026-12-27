"""Body-first SMPL-X adaptation with fixed authored material grasps."""
import numpy as np
from scipy.spatial.transform import Rotation
from moveanyx.contact.ground_contact import SmplxGroundContact,two_bone,align_vectors,box_distance
from moveanyx.contact.material_contact_pose import solve_skinned_contacts
from moveanyx.motion.articulated_source import ArticulatedSource
from moveanyx.contact.box_source_contact import contact_residual_m

POLICY='object_relative_pose_v2'


class SmplxObjectRelativeContact(SmplxGroundContact):
    def __init__(self,root,manifest,source,transforms):
        super().__init__(root,manifest,source,transforms)
        self.articulated_source=ArticulatedSource(self.positions,self.rotations,self.parents,
            self.rest,self.weights,source)
        weights=np.asarray(manifest['interaction_contact_weights'],float)
        if weights.shape!=(len(source),2) or not np.isfinite(weights).all():
            raise ValueError('Object-relative contact requires original per-hand contact timing')
        self.contact_weights=weights
        self.wrist_in_object={};self.source_contact_in_object={};self.contact_residuals={}
        box_contract=manifest.get('object_relative_box_contract')
        if box_contract not in (None,'observed_surface_box_v1','raw_observed_surface_box_v2'):
            raise ValueError('Unknown original-surface box contract')
        frozen=(manifest['object_relative_contacts'] if box_contract else None)
        if frozen is not None:
            observed={side for column,side in enumerate(('left','right'))
                      if np.any(weights[:,column]>=.99)}
            if set(frozen)!=observed:
                raise ValueError('Frozen hands differ from original observed contact timing')
        for column,(side,w) in enumerate((('left',20),('right',21))):
            candidates=np.flatnonzero(weights[:,column]>=.99)
            if not len(candidates):continue
            frame=int(candidates[np.argmin(abs(candidates-manifest['hoi_nav_phases'].get('grasp_reference_frame',self.first)))])
            if frozen is not None:
                frame=int(frozen[side]['source_calibration_frame'])
                if frame not in candidates:
                    raise ValueError('Frozen box grasp must use observed contact timing')
            _,rotation=self.sample_rig(frame,frame,0.)
            pose=self.object(frame)
            obj=Rotation.from_quat(pose[3:]).as_matrix()
            self.wrist_in_object[side]=obj.T@rotation[w]
            _,_,axis,sign=self.anchors[side]
            ids=self.hands[side]
            native=(source[frame]*[.01,-.01,.01]-pose[:3])@obj
            if frozen is not None:
                contract=frozen[side]
                vertex=int(contract['source_material_vertex'])
                uv=np.asarray(contract['normalized_surface'],float)
                point=np.asarray(contract['source_point'],float)
                axis=int(contract['face_axis']);sign=int(contract['face_sign'])
                if (vertex not in ids or axis not in (0,1,2) or sign not in (-1,1)
                    or uv.shape!=(3,) or point.shape!=(3,)
                    or not np.isfinite([uv,point]).all() or np.max(abs(uv))>1.+1e-8
                    or abs(uv[axis]-sign)>1e-8):
                    raise ValueError('Invalid frozen original-surface box contact')
                if np.linalg.norm(native[vertex]-point)>1e-6:
                    raise ValueError('Frozen source material differs from original animation')
                declared=Rotation.from_quat(contract['source_wrist_rotation_in_object_xyzw']).as_matrix()
                if np.linalg.norm(declared-self.wrist_in_object[side])>1e-5:
                    raise ValueError('Frozen source wrist differs from original animation')
                self.anchors[side]=(vertex,self.centre+uv*self.half,axis,sign)
                self.contact_residuals[side]=contact_residual_m(contract,np.eye(3)[axis]*sign)
                self.source_contact_in_object[side]=point.copy()
                continue
            # One support material feature on the AUTHORED face. Choosing the
            # vertex nearest the box surface can leave the rest of the same
            # rigid hand inside the prop. Never reselect it during playback.
            vertex=int(ids[np.argmin(sign*native[ids,axis])])
            anchor=self.centre+(native[vertex]-self.centre)*self.scale
            anchor=np.clip(anchor,self.lower,self.upper)
            anchor[axis]=(self.upper if sign>0 else self.lower)[axis]
            self.anchors[side]=(vertex,anchor,axis,sign)
            self.source_contact_in_object[side]=native[vertex].copy()
        self.surface_map=None
        if manifest.get('object_relative_surface_kind')=='triangle_material_v1':
            from moveanyx.contact.object_relative_surface import configure_smplx
            configure_smplx(self)
        self.previous_body_shift=None

    def sample_rig(self,a,b,alpha):
        return self.articulated_source.rig(a,b,alpha)

    def adapt(self,vertices,a,b,blend,object_pose,task_offset,root_offset):
        p,r=self.sample_rig(a,b,blend)
        local,unposed=self.articulated_source.surface(a,b,blend,p,r)
        obj=np.asarray(object_pose,float).copy()
        obj[:3]+=np.asarray(self.m['target_offset_cm'])-np.asarray(self.m['source_offset_cm'])
        obj[:3]*=[.01,-.01,.01];obj[3:]*=[-1,1,-1,1]
        rotation=Rotation.from_quat(obj[3:]).as_matrix()
        source_object_position=obj[:3].copy()
        obj[:3]+=(task_offset-root_offset)*[.01,-.01,.01]
        alpha=np.array([(1-blend)*np.interp(a,np.arange(len(self.contact_weights)),self.contact_weights[:,i])+blend*np.interp(b,np.arange(len(self.contact_weights)),self.contact_weights[:,i]) for i in (0,1)])
        chains=[('left',16,18,20,25),('right',17,19,21,40)]
        targets={};desired_rotations={};metrics={};materials={};desired_points={}
        for col,(side,s,e,w,_) in enumerate(chains):
            source_weight=float(alpha[col]);weight=1. if source_weight>=.99 else source_weight
            vertex,anchor,axis,sign=self.anchors[side]
            metrics[side]=dict(alpha=source_weight,anchor_vertex=int(vertex),anchor_local_m=anchor.tolist(),face_axis=axis,face_sign=sign)
            if side not in self.wrist_in_object:continue
            mode=(self.surface_contacts[side].get('rotation_mode','rigid') if self.surface_map is not None else 'rigid')
            goal_rotation=(r[w].copy() if mode=='authored' else rotation@self.wrist_in_object[side])
            # Fade the authored acquisition/withdrawal displacement, never the
            # static source-to-target surface calibration. Fading the latter
            # pushes the body back to an incompatible stance at either end.
            delta=Rotation.from_matrix(goal_rotation@r[w].T).as_rotvec()*weight
            goal_rotation=Rotation.from_rotvec(delta).as_matrix()@r[w]
            lever=r[w].T@(local[vertex]-p[w])
            normal=(self.surface_normals[side] if self.surface_map is not None else np.eye(3)[axis]*sign)
            authored_point=(local[vertex]-source_object_position)@rotation
            withdrawal=(authored_point-self.source_contact_in_object[side])*(1-weight)
            targets[side]=obj[:3]+rotation@(anchor+self.contact_residuals.get(side,.0002*normal)+withdrawal)-goal_rotation@lever
            if weight<1. and self.surface_map is None:
                hand=(local[self.hands[side]]-p[w])@(goal_rotation@r[w].T).T+targets[side]
                relative=(hand-obj[:3])@rotation
                if self.m.get('hoi_nav_interaction_type') in {'take','drag','shove'}:
                    from moveanyx.contact.contact_clearance import box_clearance_offset
                    targets[side]+=rotation@box_clearance_offset(relative,self.lower,self.upper)
                elif box_distance(relative,self.lower,self.upper).min()<.0005:
                    plane=sign*(self.upper if sign>0 else self.lower)[axis]
                    outward=max(0.,plane+.0005-np.min(sign*relative[:,axis]))
                    targets[side]+=rotation@normal*outward
            desired_rotations[side]=goal_rotation
            materials[side]=vertex;desired_points[side]=targets[side]+goal_rotation@lever
        newp,newr,shift,pose_metrics=solve_skinned_contacts(p,r,targets,desired_rotations,self.previous_body_shift,
            materials=materials,desired_points=desired_points,unposed=unposed,weights=self.weights,rest=self.rest)
        self.previous_body_shift=shift.copy()
        for side,values in pose_metrics.items():metrics[side].update(values)
        ids=np.arange(len(local))
        newM,newS=self.skin_matrices(newp,newr,ids)
        result=np.einsum('vab,vb->va',newM,unposed)+newS
        self._solved_rotations=newr.copy()
        self.pose_audit=dict(kind='smplx_object_relative_pose',reference_positions_m=p.tolist(),
            solved_positions_m=newp.tolist(),parents=self.parents.tolist(),body_translation_m=shift.tolist(),
            reference_rotations_xyzw=Rotation.from_matrix(r).as_quat().tolist(),
            solved_rotations_xyzw=Rotation.from_matrix(newr).as_quat().tolist())
        return result,metrics

    def audit(self,actual_native,object_native,rotation,metrics):
        if self.surface_map is not None:
            from moveanyx.contact.object_relative_surface import smplx_audit
            report=smplx_audit(self,actual_native,object_native,rotation,metrics)
        else:report=super().audit(actual_native,object_native,rotation,metrics)
        for side,w in [('left',20),('right',21)]:
            vertex,anchor,_,_=self.anchors[side]
            metrics[side]['actual_contact_object_local_m']=((actual_native[vertex]-object_native)@rotation).tolist()
            metrics[side]['actual_wrist_rotation_in_object_xyzw']=Rotation.from_matrix(rotation.T@self._solved_rotations[w]).as_quat().tolist()
            metrics[side]['measurement']='actual_rendered_material_vertex'
        return report
