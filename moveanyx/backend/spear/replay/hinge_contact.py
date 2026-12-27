"""Native UE G1 bridge using measured geometry and fixed mechanical bind axes."""
import numpy as np
from scipy.spatial.transform import Rotation
from moveanyx.replay.tracks import ArticulatedHoiNavReplay
from moveanyx.robots.g1.object_relative_contact import LegacyObjectRelativeContact
from moveanyx.backend.spear.replay.skeletal_contact import REFLECTION


def bone_arrays(state,names):
    values={bone['name']:bone for bone in state['bones']}
    p={name:np.asarray(values[name]['position_cm'])*[.01,-.01,.01] for name in names}
    r={name:REFLECTION@Rotation.from_quat(values[name]['rotation_xyzw']).as_matrix()@REFLECTION for name in names}
    return p,r


def calibrated_pose(fk, q, measured):
    """Recover calibration hinge angles from immediate child bone origins.

    Imported animation may be filtered or clamped. Inferring bind rotations
    with an unfiltered motion sample would bake that difference permanently
    into the wrist lever. An origin on the joint axis carries no angle data;
    keep the reference angle there.
    """
    q = np.asarray(q, float).copy()
    by_node = {fk.names[k]:v for k,v in measured.items()}
    children = [[] for _ in fk.nodes]
    for i, (parent,offset,*_) in enumerate(fk.nodes):
        if parent>=0 and i in by_node:
            children[parent].append((offset, by_node[i]))
    rotation = {}
    for i, (parent, _, base, joint, axis) in enumerate(fk.nodes):
        if parent<0:
            rotation[i]=Rotation.from_quat(q[[4,5,6,3]]).as_matrix()
            continue
        rest=rotation[parent]@base
        if joint<0:
            rotation[i]=rest
            continue
        if i in by_node and children[i]:
            sine=cosine=0.
            for offset, child in children[i]:
                delta=rest.T@(child-by_node[i])
                radial=offset-axis*(axis@offset)
                sine+=np.dot(np.cross(axis,radial),delta)
                cosine+=radial@delta
            if np.hypot(sine,cosine)>1e-7:
                q[7+joint]=np.arctan2(sine,cosine)
        rotation[i]=rest@Rotation.from_rotvec(axis*q[7+joint]).as_matrix()
    return q


def native_link_offsets(fk, positions, rotations):
    """Express actual UE child origins in their calibrated parent frames.

    Rotation replacement preserves the native local translations. FK must
    use those same vectors before asking the renderer for skin feedback.
    No lengths or rotations are changed on the displayed asset.
    """
    points = {fk.names[k]: p for k,p in positions.items()}
    for node, position in points.items():
        parent, offset, base, joint, axis = fk.nodes[node]
        if parent not in points:
            continue
        measured = rotations[parent].T @ (position-points[parent])
        if abs(np.linalg.norm(measured)-np.linalg.norm(offset)) > .002:
            raise ValueError('Native link length differs from mechanical model by over 2mm')
        fk.nodes[node] = parent, measured, base, joint, axis


class NativeG1ObjectRelativeContact:
    def __init__(self,replay,calibration,geometry,frame):
        self.replay=ArticulatedHoiNavReplay(replay);self.m=self.replay.manifest
        from moveanyx.robots.g1.kinematics import G1Kinematics
        self.fk=G1Kinematics()
        self.names=tuple(name for name,node in self.fk.names.items() if node==0 or self.fk.nodes[node][3]>=0)
        p,native_r=bone_arrays(calibration,self.names)
        calibrated=calibrated_pose(self.fk,self.replay.sample(frame)['qpos'],p)
        _,physical_r,_,_=self.fk.forward(calibrated)
        native_link_offsets(self.fk,p,physical_r)
        self.bind={name:physical_r[self.fk.names[name]].T@native_r[name] for name in self.names}
        mechanical_geometry={}
        for side in ('left','right'):
            name=side+'_wrist_yaw_link';node=self.fk.names[name]
            mechanical_geometry[side]=(geometry[side]['points']-p[name])@physical_r[node]
        self.geometry=geometry
        self.solver=LegacyObjectRelativeContact(self.replay,mechanical_geometry)
        native_link_offsets(self.solver.fk,p,physical_r)
        # Measure the calibrated contact and orientation in the same object
        # frame as the solve, without changing the chosen surface or vertex.
        op=np.asarray(calibration['object_position_cm'])*[.01,-.01,.01]
        ro=REFLECTION@Rotation.from_quat(calibration['object_rotation_xyzw']).as_matrix()@REFLECTION
        for side,c in self.solver.contacts.items():
            name=side+'_wrist_yaw_link'
            wrist_rotation=physical_r[self.fk.names[name]]
            c['wrist_rotation']=ro.T@wrist_rotation
            c['source_contact']=(p[name]+wrist_rotation@c['lever']-op)@ro
        self.materials={side:int(geometry[side]['indices'][c['material']]) for side,c in self.solver.contacts.items()}

    def physical_readback(self,state):
        _,native=bone_arrays(state,self.names)
        rotations=np.zeros((len(self.fk.nodes),3,3));angles=np.empty(29)
        inverse_names={node:name for name,node in self.fk.names.items()}
        for node,(parent,_,base,joint,axis) in enumerate(self.fk.nodes):
            name=inverse_names[node]
            if name in self.bind:rotations[node]=native[name]@self.bind[name].T
            elif parent>=0 and joint<0:rotations[node]=rotations[parent]@base
            else:raise ValueError('Missing native driven G1 bone: '+name)
            if joint>=0:
                local=base.T@rotations[parent].T@rotations[node]
                angles[joint]=Rotation.from_matrix(local).as_rotvec()@axis
        return angles,rotations

    def solve(self,state,a,b,alpha,task_offset_cm,root_offset_cm,material_corrections=None):
        p,r=bone_arrays(state,self.names)
        sample=self.replay.sample(a,b,alpha);source=np.asarray(sample['qpos']).copy()
        original_clip_qpos=source.copy()
        before_angles,_=self.physical_readback(state)
        # Grounding and imported animation compression belong to this frame's
        # actual base pose. Read its rotations through the ONCE-frozen bind
        # axes; do not solve relative to an ungrounded parametric root.
        source[7:]=before_angles
        quat=Rotation.from_matrix(r['pelvis']@self.bind['pelvis'].T).as_quat()
        source[3:7]=quat[[3,0,1,2]]
        task=np.asarray(task_offset_cm)*[.01,-.01,.01]
        root=np.asarray(root_offset_cm)*[.01,-.01,.01]
        target_offset=np.asarray(self.m['target_offset_cm'])*[.01,-.01,.01]
        original_p,_,_,_=self.fk.forward(source)
        source[:3]+=p['pelvis']-target_offset-root-original_p[self.fk.names['pelvis']]
        reference=source.copy();reference[:3]+=root
        _,source_r,_,_=self.fk.forward(reference)
        object_position=np.asarray(state['object_position_cm'])*[.01,-.01,.01]-target_offset-task
        object_rotation=REFLECTION@Rotation.from_quat(state['object_rotation_xyzw']).as_matrix()@REFLECTION
        q,metrics=self.solver.adapt(source,object_position,object_rotation,task,root,
            source_frame=a,source_frame_b=b,source_blend_alpha=alpha,material_corrections=material_corrections)
        for hand in metrics.values():
            if 'wanted_material_native_m' in hand:
                hand['wanted_material_native_m']=(np.asarray(hand['wanted_material_native_m'])+target_offset).tolist()
        solved=q.copy();solved[:3]+=root
        _,solved_r,_,_=self.fk.forward(solved)
        bones=[]
        for name in self.names:
            node=self.fk.names[name]
            wanted=solved_r[node]@source_r[node].T@r[name]
            bones.append(dict(name=name,rotation_xyzw=Rotation.from_matrix(REFLECTION@wanted@REFLECTION).as_quat().tolist()))
        self.pose_audit=dict(kind='g1_object_relative_pose_native',
            reference_qpos=np.r_[reference[:7],before_angles].tolist(),
            source_reference_qpos=reference.tolist(),solved_qpos=solved.tolist(),
            original_clip_qpos=original_clip_qpos.tolist(),
            reference_pelvis_native_m=p['pelvis'].tolist(),
            body_translation_m=(q[:3]-source[:3]).tolist(),
            measurement_source='actual UE bone rotations with fixed mechanical bind calibration')
        self.metrics=metrics
        return dict(rig='g1',body_translation_cm=((q[:3]-source[:3])*[100.,-100.,100.]).tolist(),bones=bones)

    def audit(self,state):
        angles,rotations=self.physical_readback(state)
        self.pose_audit['actual_joint_radians']=angles.tolist()
        positions,_=bone_arrays(state,('pelvis',))
        self.pose_audit['actual_pelvis_native_m']=positions['pelvis'].tolist()
        op=np.asarray(state['object_position_cm'])*[.01,-.01,.01]
        ro=REFLECTION@Rotation.from_quat(state['object_rotation_xyzw']).as_matrix()@REFLECTION
        for side,c in self.solver.contacts.items():
            item=state['materials'][side]
            if int(item['vertex_index'])!=self.materials[side]:raise ValueError('Native G1 material identity changed')
            point=np.asarray(item['position_cm'])*[.01,-.01,.01]
            wrist=self.fk.names[side+'_wrist_yaw_link']
            self.metrics[side].update(anchor_vertex=self.materials[side],
                actual_contact_native_m=point.tolist(),
                actual_contact_object_local_m=((point-op)@ro).tolist(),
                actual_wrist_rotation_in_object_xyzw=Rotation.from_matrix(ro.T@rotations[wrist]).as_quat().tolist(),
                measurement='actual_rendered_material_vertex')
        return self.metrics,self.pose_audit
