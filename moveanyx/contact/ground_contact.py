"""Ground-supported position contact: source gestures, fixed material anchors.

Pure NumPy/SciPy implementation, independent of UE, Kit and Torch. Root, legs,
fingers and anatomical offsets are immutable. Bounded torso and arm rotations
close contact; the wrist's original world orientation is retained.
"""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.optimize import least_squares

POLICY = 'ground_contact_position_v1'


def capture_driven_render(headless, policies, sensor_count):
    """Headless position-contact replays render at actual sensor requests.

    Every control/physics tick still executes. Replicator already renders all
    products with physics paused in capture_sensor, including its first frame.
    """
    return bool(headless and sensor_count and policies and all(p in {POLICY,'object_relative_pose_v2'} for p in policies))


def box_distance(points, lower, upper):
    q=np.abs(np.asarray(points)-(lower+upper)/2)-(upper-lower)/2
    return np.linalg.norm(np.maximum(q,0),axis=-1)+np.minimum(np.max(q,axis=-1),0)


def contact_alpha(frame, first, last, fps):
    ramp=max(1.,.2*fps)
    t=min(np.clip((frame-first+ramp)/ramp,0,1),np.clip((last+ramp-frame)/ramp,0,1))
    return float(t*t*(3-2*t))


def align_vectors(a,b):
    if not np.isfinite([*a,*b]).all() or min(np.linalg.norm(a),np.linalg.norm(b))<1e-12:
        raise ValueError('A rotation needs two finite nonzero bone directions')
    a=np.asarray(a)/max(np.linalg.norm(a),1e-15)
    b=np.asarray(b)/max(np.linalg.norm(b),1e-15)
    cross=np.cross(a,b);s=np.linalg.norm(cross);c=np.clip(a@b,-1,1)
    if s<1e-10:
        if c>0:return np.eye(3)
        axis=np.eye(3)[np.argmin(abs(a))];axis=np.cross(a,axis);axis/=np.linalg.norm(axis)
        return Rotation.from_rotvec(axis*np.pi).as_matrix()
    return Rotation.from_rotvec(cross/s*np.arctan2(s,c)).as_matrix()


def two_bone(shoulder,elbow,wrist,target):
    """Source elbow plane, immutable segment lengths, no root/shoulder move."""
    a=np.linalg.norm(elbow-shoulder);b=np.linalg.norm(wrist-elbow)
    line=target-shoulder;length=np.linalg.norm(line)
    if min(a,b)<1e-12 or not np.isfinite([a,b,length]).all():raise ValueError('Invalid two-bone chain')
    direction=line/max(length,1e-12)
    if length<1e-12:
        direction=(wrist-shoulder)/max(np.linalg.norm(wrist-shoulder),1e-12)
        if np.linalg.norm(direction)<1e-12:direction=(elbow-shoulder)/a
    d=np.clip(length,abs(a-b)+1e-7,a+b-1e-7)
    pole=elbow-shoulder;pole-=direction*(pole@direction)
    if np.linalg.norm(pole)<1e-8:
        axis=np.eye(3)[np.argmin(abs(direction))];pole=np.cross(direction,axis)
    pole/=np.linalg.norm(pole)
    along=(a*a+d*d-b*b)/(2*d)
    e=shoulder+direction*along+pole*np.sqrt(max(a*a-along*along,0))
    w=shoulder+direction*d
    return e,w,float(abs(length-d))


def prepare_smplx_rig(replay,model_path,output):
    """Freeze exact FK and skin weights beside task replay, never edit source."""
    from moveanyx.retarget.smplx_parameters import smplx_forward_kinematics
    replay,output=Path(replay),Path(output)
    parameter=next((p for p in (replay.parent/'smplx_fitted.npz',replay/'smplx_parameters.npz') if p.is_file()),None)
    if parameter is None:raise FileNotFoundError('Contact adaptation requires the original SMPL-X fitted parameters')
    with np.load(parameter,allow_pickle=False) as data:
        params={k:data[k] for k in data.files}
    with np.load(model_path,allow_pickle=False) as model:
        positions,rotations,parents=smplx_forward_kinematics(model,params)
        rest=np.asarray(model['v_template'],float)+np.einsum('vci,i->vc',model['shapedirs'][:,:,:10],params['betas'])
        joints=np.asarray(model['J_regressor'])@rest
        weights=np.asarray(model['weights'],dtype='<f4')
    np.savez_compressed(output,positions=positions.astype('<f4'),rotations=rotations.astype('<f4'),
        parents=parents,rest_joints=joints.astype('<f4'),weights=weights)


class SmplxGroundContact:
    """Delta skinning from original posed surface using exact skeletal FK.

    Original pose-corrective surface detail is carried through the new skinning
    transforms. This is not per-vertex translation or stretching of bone lengths.
    """
    def __init__(self,root,manifest,source,transforms):
        self.m=manifest;self.source=source;self.transforms=transforms
        data=np.load(Path(root)/manifest['ground_contact_rig_file'])
        self.positions=data['positions'].astype(float);self.rotations=data['rotations'].astype(float)
        self.parents=data['parents'];self.rest=data['rest_joints'];self.weights=data['weights']
        self.dominant=self.weights.argmax(1)
        self.hands={side:np.flatnonzero(np.isin(self.dominant,[w]+list(range(f,f+15))))
            for side,w,f in [('left',20,25),('right',21,40)]}
        self.index=next(i for i,x in enumerate(manifest['target_meshes']) if x.get('role')=='source_object')
        vertices=np.asarray(manifest['target_meshes'][self.index]['vertices'])*[.01,-.01,.01]
        self.lower,self.upper=vertices.min(0),vertices.max(0)
        self.centre=(self.lower+self.upper)/2
        self.half=(self.upper-self.lower)/2
        self.scale=np.asarray(manifest['task_object_scale_from_source'])
        self.sourcehalf=self.half/self.scale
        self.first,self.last=map(float,manifest['hoi_nav_phases']['carry'])
        self.fps=float(manifest['fps'])
        grip=int(self.first)
        ref=source[grip]*[.01,-.01,.01]
        obj=self.object(grip)
        self.anchors={}
        for side,ids in self.hands.items():
            local=(ref[ids]-obj[:3])@Rotation.from_quat(obj[3:]).as_matrix()
            sd=box_distance(local,self.centre-self.sourcehalf,self.centre+self.sourcehalf)
            k=int(np.argmin(abs(sd)));p=local[k]
            scaled=self.centre+(p-self.centre)*self.scale
            normal=(scaled-self.centre)/self.half
            axis=int(np.argmax(abs(normal)));sign=1 if normal[axis]>=0 else -1
            anchor=np.clip(scaled,self.lower,self.upper)
            anchor[axis]=(self.upper if sign>0 else self.lower)[axis]
            self.anchors[side]=(ids[k],anchor,axis,sign)

    def object(self,frame):
        pose=self.transforms[int(np.clip(round(frame),0,len(self.transforms)-1)),self.index].copy()
        pose[:3]+=np.asarray(self.m['target_offset_cm'])-np.asarray(self.m['source_offset_cm'])
        pose[:3]*=[.01,-.01,.01]
        pose[3:]*=[-1,1,-1,1]
        return pose

    def sample_rig(self,a,b,alpha):
        def sample(frame):
            lo=int(np.clip(np.floor(frame),0,len(self.positions)-1));hi=min(lo+1,len(self.positions)-1)
            t=float(frame-lo)
            r=np.stack([Slerp([0,1],Rotation.from_matrix([x,y]))([t]).as_matrix()[0]
                        for x,y in zip(self.rotations[lo],self.rotations[hi])])
            return self.positions[lo]*(1-t)+self.positions[hi]*t,r
        pa,ra=sample(a);pb,rb=sample(b)
        r=np.stack([Slerp([0,1],Rotation.from_matrix([x,y]))([alpha]).as_matrix()[0] for x,y in zip(ra,rb)])
        return pa*(1-alpha)+pb*alpha,r

    def skin_matrices(self,p,r,ids):
        w=self.weights[ids]
        matrix=np.einsum('vj,jab->vab',w,r)
        shift=w@(p-np.einsum('jab,jb->ja',r,self.rest))
        return matrix,shift

    def adapt(self,vertices,a,b,blend,object_pose,task_offset,root_offset):
        frame=a*(1-blend)+b*blend
        alpha=contact_alpha(frame,self.first,self.last,self.fps)
        p,r=self.sample_rig(a,b,blend)
        local=np.asarray(vertices)*[.01,-.01,.01]
        obj=np.asarray(object_pose,float).copy()
        obj[:3]+=np.asarray(self.m['target_offset_cm'])-np.asarray(self.m['source_offset_cm'])+task_offset-root_offset
        obj[:3]*=[.01,-.01,.01];obj[3:]*=[-1,1,-1,1]
        rotation=Rotation.from_quat(obj[3:]).as_matrix()
        allids=np.arange(len(local))
        oldM,oldS=self.skin_matrices(p,r,allids)
        unposed=np.linalg.solve(oldM,(local-oldS)[...,None])[...,0]
        newp,newr=p.copy(),r.copy();metrics={};targets={}
        for side,s,e,w in [('left',16,18,20),('right',17,19,21)]:
            vertex,anchor,axis,sign=self.anchors[side]
            wanted=obj[:3]+rotation@anchor
            shift=alpha*(wanted-local[vertex])
            target=p[w]+shift
            # A rigid hand translation can still put another finger through the
            # face. Solve the whole observed hand against its fixed face normal.
            for _ in range(12):
                hand=(local[self.hands[side]]+shift-obj[:3])@rotation
                signed=box_distance(hand,self.lower,self.upper)
                index=int(np.argmin(signed));point=hand[index];distance=signed[index]
                if abs(distance-.0002)<1e-7:break
                if distance>=0:
                    nearest=np.clip(point,self.lower,self.upper)
                    gradient=(point-nearest)/max(distance,1e-12)
                else:
                    q=np.abs(point-self.centre)-self.half
                    face=int(np.argmax(q));gradient=np.zeros(3)
                    gradient[face]=1 if point[face]>=self.centre[face] else -1
                # Penetration is forbidden even during approach/release.
                weight=1. if distance<0 else alpha
                shift+=rotation@gradient*weight*(.0002-distance)
            target=p[w]+shift
            targets[side]=target
            metrics[side]=dict(alpha=alpha,anchor_local_m=anchor.tolist(),
                anchor_vertex=int(vertex),face_axis=axis,face_sign=sign,
                wanted_wrist_native_m=target.tolist(),shoulder_native_m=p[s].tolist(),
                arm_length_m=float(np.linalg.norm(p[e]-p[s])+np.linalg.norm(p[w]-p[e])))
        # Find a bounded, source-nearest torso rotation before arm IK. The root,
        # pelvis and feet are fixed; this changes rotations, never joint offsets.
        pivot=p[3]
        def torso_residual(angle):
            turn=Rotation.from_rotvec(angle).as_matrix()
            values=[]
            for side,s,e,w in [('left',16,18,20),('right',17,19,21)]:
                shoulder=pivot+turn@(p[s]-pivot)
                reach=np.linalg.norm(targets[side]-shoulder)-metrics[side]['arm_length_m']+.004
                values.append(max(reach,0.))
            return np.r_[values,.0005*angle]
        result=least_squares(torso_residual,np.zeros(3),bounds=(-np.deg2rad(15),np.deg2rad(15)),
            max_nfev=40,gtol=1e-10,ftol=1e-8,xtol=1e-8)
        turn=Rotation.from_rotvec(result.x).as_matrix()
        upper=[]
        for j in range(3,55):
            parent=j
            while parent>3:parent=int(self.parents[parent])
            if parent==3:upper.append(j)
        for j in upper:
            newp[j]=pivot+turn@(p[j]-pivot);newr[j]=turn@r[j]
        for side,s,e,w in [('left',16,18,20),('right',17,19,21)]:
            shoulder=newp[s].copy();elbow=newp[e].copy();wrist=newp[w].copy()
            ne,nw,residual=two_bone(shoulder,elbow,wrist,targets[side])
            ds=align_vectors(elbow-shoulder,ne-shoulder)
            newr[s]=ds@newr[s];newp[e]=ne
            de=align_vectors(ds@(wrist-elbow),nw-ne)
            newr[e]=de@ds@newr[e];newp[w]=nw
            newr[w]=r[w]
            # Wrist and all finger orientations remain the sampled original.
            finger_ids=range(25,40) if side=='left' else range(40,55)
            for j in finger_ids:
                parent=int(self.parents[j])
                newp[j]=newp[parent]+(p[j]-p[parent])
                newr[j]=r[j]
            metrics[side].update(reach_residual_cm=residual*100,
                torso_rotation_degrees=np.degrees(result.x).tolist())
        newM,newS=self.skin_matrices(newp,newr,allids)
        result=np.einsum('vab,vb->va',newM,unposed)+newS
        self.pose_audit=dict(kind='smplx_skeleton_delta_skinning',
            reference_positions_m=p.tolist(),solved_positions_m=newp.tolist(),parents=self.parents.tolist(),
            reference_rotations_xyzw=Rotation.from_matrix(r).as_quat().tolist(),
            solved_rotations_xyzw=Rotation.from_matrix(newr).as_quat().tolist())
        return result,metrics

    def audit(self,actual_native,object_native,rotation,metrics):
        report={}
        for side,ids in self.hands.items():
            points=(actual_native[ids]-object_native)@rotation
            distance=box_distance(points,self.lower,self.upper)
            key='source_'+side+'_hand_surface'
            report.update({key+'_available':True,key+'_geometry':'displayed_object_oriented_box',
                key+'_vertex_count':len(ids),key+'_min_signed_distance_cm':float(distance.min()*100)})
            vertex,anchor,axis,sign=self.anchors[side]
            metrics[side]['actual_contact_native_m']=actual_native[vertex].tolist()
            metrics[side]['actual_anchor_native_m']=(object_native+rotation@anchor).tolist()
            metrics[side]['material_error_cm']=float(np.linalg.norm(actual_native[vertex]-object_native-rotation@anchor)*100)
        return report


def _named_contact_pose_metrics(trace):
    """Check actual bound wrists and every joint outside their adjustable chains."""
    maximum_rotation = maximum_unchanged_joint = 0.
    joint_names = trace[0]["ground_contact_pose_audit"]["joint_names"]
    for row in trace:
        audit = row["ground_contact_pose_audit"]
        authored = np.asarray(audit["reference_positions"], dtype=float)
        actual = np.asarray(audit["actual_positions"], dtype=float)
        indices = np.asarray(audit["adjustable_joint_indices"])
        if (audit["kind"] != "named_joint_position_contact" or audit["joint_names"] != joint_names
                or not joint_names or len(joint_names) != len(set(joint_names))
                or actual.shape != (len(joint_names),) or actual.shape != authored.shape
                or not np.isfinite(actual).all() or not np.isfinite(authored).all()
                or indices.ndim != 1 or not indices.size or indices.dtype.kind not in "iu"
                or indices.min() < 0 or indices.max() >= len(joint_names)):
            raise ValueError("Incomplete named articulation joint readback")
        unchanged = np.setdiff1d(np.arange(len(actual)), indices)
        maximum_unchanged_joint = max(maximum_unchanged_joint,
                                      float(np.abs(actual[unchanged] - authored[unchanged]).max(initial=0.)))
        for side in ("left", "right"):
            wrist = row["ground_contact_readback"][side]
            pair = np.asarray([wrist["reference_wrist_world_wxyz"], wrist["actual_wrist_world_wxyz"]])
            if (pair.shape != (2, 4) or not np.isfinite(pair).all()
                    or not np.allclose(np.linalg.norm(pair, axis=1), 1., atol=1e-4)):
                raise ValueError(f"Incomplete {side} wrist orientation readback")
            authored_rotation, live_rotation = Rotation.from_quat(pair[:, [1, 2, 3, 0]])
            error = np.rad2deg((live_rotation * authored_rotation.inv()).magnitude())
            maximum_rotation = max(maximum_rotation, float(error))
    return dict(required=True, available=True, frames=len(trace),
                role="rendered wrist orientation and joints outside the contact chains",
                maximum_wrist_rotation_error_degrees=maximum_rotation,
                maximum_unchanged_joint_error_si=maximum_unchanged_joint,
                passed=maximum_rotation <= .1 and maximum_unchanged_joint <= 1e-5)


def contact_pose_metrics(trace):
    """Independently verify recorded FK/joint arrays, never a default IK zero."""
    report=dict(required=True,available=False,passed=False,
        role='position contact preserving original wrist/fingers and anatomical offsets')
    maximum_rotation=maximum_length=maximum_leg=maximum_mesh=0.
    g1=None
    try:
        if not trace:raise ValueError('Missing contact pose readback')
        if trace[0]["ground_contact_pose_audit"]["kind"] == "named_joint_position_contact":
            return _named_contact_pose_metrics(trace)
        for row in trace:
            audit=row['ground_contact_pose_audit']
            if audit['kind']=='smplx_skeleton_delta_skinning':
                p=np.asarray(audit['reference_positions_m']);q=np.asarray(audit['solved_positions_m'])
                a=Rotation.from_quat(audit['reference_rotations_xyzw']).as_matrix()
                b=Rotation.from_quat(audit['solved_rotations_xyzw']).as_matrix()
                parents=np.asarray(audit['parents'],int)
                if p.shape!=(55,3) or q.shape!=p.shape or parents.shape!=(55,):raise ValueError('Incomplete contact skeleton')
                if not all(np.isfinite(x).all() for x in (p,q,a,b)):raise ValueError('Nonfinite contact skeleton')
                maximum_length=max(maximum_length,float(np.abs(np.linalg.norm(p[1:]-p[parents[1:]],axis=1)-np.linalg.norm(q[1:]-q[parents[1:]],axis=1)).max()*100))
                ids=[0,1,2,4,5,7,8,10,11]
                maximum_leg=max(maximum_leg,float(np.linalg.norm(q[ids]-p[ids],axis=1).max()*100))
                maximum_rotation=max(maximum_rotation,float(np.degrees(Rotation.from_matrix(b[[20,21]]@a[[20,21]].transpose(0,2,1)).magnitude()).max()))
                # Finger local rotations must remain original under each wrist.
                ids=np.arange(25,55)
                al=a[parents[ids]].transpose(0,2,1)@a[ids]
                bl=b[parents[ids]].transpose(0,2,1)@b[ids]
                maximum_rotation=max(maximum_rotation,float(np.degrees(Rotation.from_matrix(bl@al.transpose(0,2,1)).magnitude()).max()))
                mesh_error=float(row['authored_pose_fidelity']['maximum_local_position_error_cm'])
                if not np.isfinite(mesh_error) or mesh_error<0:raise ValueError('Invalid mesh readback')
                maximum_mesh=max(maximum_mesh,mesh_error)
            elif audit['kind']=='g1_joint_position_contact':
                from moveanyx.robots.g1.kinematics import G1Kinematics
                if g1 is None:g1=G1Kinematics()
                original=np.asarray(audit['reference_qpos'],float)
                actual=original.copy();actual[7:]=np.asarray(audit['actual_joint_radians'],float)
                if original.shape!=(36,) or actual.shape!=(36,):raise ValueError('Incomplete G1 joints')
                if not np.isfinite(original).all() or not np.isfinite(actual).all():raise ValueError('Nonfinite G1 joint readback')
                p,a,_,_=g1.forward(original);q,b,_,_=g1.forward(actual)
                maximum_leg=max(maximum_leg,float(np.max(abs(original[7:19]-actual[7:19]))))
                ids=[g1.names[side+'_wrist_yaw_link'] for side in ('left','right')]
                maximum_rotation=max(maximum_rotation,float(np.degrees(Rotation.from_matrix(b[ids]@a[ids].transpose(0,2,1)).magnitude()).max()))
            else:raise ValueError('Unknown contact pose readback')
        values=[maximum_rotation,maximum_length,maximum_leg,maximum_mesh]
        if not np.isfinite(values).all():raise ValueError('Nonfinite contact pose measurement')
        return dict(report,available=True,passed=maximum_rotation<=.1 and maximum_length<=1e-4 and maximum_leg<=1e-5 and maximum_mesh<=1e-5,
            maximum_wrist_finger_rotation_error_degrees=maximum_rotation,
            maximum_segment_length_change_cm=maximum_length,maximum_lower_body_change=maximum_leg,
            maximum_rendered_mesh_error_cm=maximum_mesh,frames=len(trace))
    except (KeyError,ValueError,TypeError) as error:
        return dict(report,error=str(error))
