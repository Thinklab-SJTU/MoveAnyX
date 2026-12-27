"""Take transport cycles bounded by observed prop rests, with grasp evidence.

No wrist-to-object-centre distance is used to invent a release. A static prop
may already be held; start/end states are reported as rests, not fabricated
pickups or placements. Route facing is always derived from recorded travel.
"""
from dataclasses import dataclass
from functools import lru_cache
import csv
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from .segmentation import _runs
from .three_phase import PhaseClip,_canonical_pose
from .source_travel import heading_for_search
from .ground_move import _mesh_path
from moveanyx.contact.object_surface import TriangleSurface
from moveanyx.retarget.hiphi.hiphi_source import read_object_mesh,Y_TO_Z

VERSION='take_actual_surface_rest_grasp_v3'


@dataclass(frozen=True)
class TakePhase(PhaseClip):
    source_surface_contact_ratio:float=0.
    source_bilateral_contact_ratio:float=0.
    source_left_grasp_translation_cm:float=0.
    source_right_grasp_translation_cm:float=0.
    source_left_grasp_rotation_degrees:float=0.
    source_right_grasp_rotation_degrees:float=0.
    source_grasp_reference_frame:int=-1
    source_start_rest_speed_cm_s:float=0.
    source_end_rest_speed_cm_s:float=0.


@lru_cache(maxsize=12)
def _surface(path,size,mtime):
    vertices,faces=read_object_mesh(path)
    vertices=vertices@Y_TO_Z*100.
    return vertices,TriangleSurface(vertices,faces)


def source_tracks(sequence):
    mesh=_mesh_path(sequence.directory,sequence.metadata);stat=mesh.stat()
    vertices,surface=_surface(str(mesh),stat.st_size,stat.st_mtime_ns)
    selected=set(map(int,sequence.motion.frame_indices))
    path=sequence.directory/sequence.metadata['objects'][0]['trajectory_path']
    with path.open(encoding='utf-8-sig',newline='') as stream:
        quats=np.array([[float(row[k]) for k in ('qx','qy','qz','qw')]
            for row in csv.DictReader(stream) if int(row['frame']) in selected])
    R=Rotation.from_quat(quats).as_matrix();origins=sequence.object_positions_cm
    if len(R)!=len(origins):raise ValueError('Source object and body timelines differ')
    centres=origins+np.einsum('nij,j->ni',R,(vertices.min(0)+vertices.max(0))/2)
    wrists=np.stack([sequence.positions_cm[:,sequence.joint_names.index(side+'Hand')]
                     for side in ('Left','Right')],axis=1)
    local=np.einsum('nji,nsj->nsi',R,wrists-origins[:,None])
    distance=surface.nearest(local.reshape(-1,3))['distance'].reshape(-1,2)
    # Raw BVH rotation channels, composed once on the actual parent hierarchy.
    global_rotation={};wanted={}
    for index,joint in enumerate(sequence.motion.joints):
        channels=[(i,c[0]) for i,c in enumerate(joint.channels) if c.endswith('rotation')]
        rotation=(Rotation.from_euler(''.join(c for _,c in channels),
            sequence.motion.channels[:,[joint.channel_start+i for i,_ in channels]],degrees=True).as_matrix()
            if channels else np.broadcast_to(np.eye(3),(len(origins),3,3)).copy())
        global_rotation[index]=rotation if joint.parent<0 else global_rotation[joint.parent]@rotation
        if joint.name in ('LeftHand','RightHand'):
            wanted[joint.name]=R.transpose(0,2,1)@global_rotation[index]
    wrist_rotation=np.stack([wanted[side+'Hand'] for side in ('Left','Right')],axis=1)
    return centres,local,distance,wrist_rotation


def _bridge(mask,max_gap):
    mask=mask.copy()
    for a,b in _runs(~mask,1):
        if a>0 and b<len(mask) and b-a<=max_gap:mask[a:b]=True
    return mask


def split_tracks(centres,root,distance,fps):
    """Return contiguous rest/acquire, actual travel, settle intervals."""
    smooth=gaussian_filter1d(centres,max(1.,.1*fps),axis=0,mode='nearest')
    velocity=np.gradient(smooth,axis=0)*fps
    speed=np.linalg.norm(velocity,axis=1)
    moving=_bridge(speed>5.,max(1,int(.4*fps)))
    root_velocity=np.gradient(gaussian_filter1d(root,max(1.,.1*fps),axis=0,mode='nearest'),axis=0)*fps
    rv,ov=root_velocity[:,[0,2]],velocity[:,[0,2]]
    rs,os=np.linalg.norm(rv,axis=1),np.linalg.norm(ov,axis=1)
    agreement=np.sum(rv*ov,axis=1)/np.maximum(rs*os,1e-6)
    near=distance.min(1)<=14.
    travel=_bridge((rs>8.)&(os>8.)&(agreement>.5)&(np.abs(velocity[:,1])<12.)&near,max(1,int(.2*fps)))
    margin=max(4,int(.5*fps));result=[]
    for a,b in _runs(moving,max(15,int(1.5*fps))):
        if a<margin or b+margin>len(root):continue
        start,end=a-margin,b+margin
        before=float(np.median(speed[start:a]));after=float(np.median(speed[b:end]))
        if max(before,after)>5.:continue
        for lo,hi in _runs(travel[a:b],max(7,int(.5*fps))):
            lo+=a;hi+=a
            if (lo-a)/fps>3. or (b-hi)/fps>3.:continue
            if np.mean(near[a:b])<.8:continue
            displacement=np.linalg.norm(root[hi-1,[0,2]]-root[lo,[0,2]])
            if displacement<20.:continue
            result.append((start,lo,hi,end,before,after))
    return result


def grasp_evidence(local,rotations,lo,hi):
    """The common reference is one observed pose, never a per-frame reanchor."""
    centre=np.median(local[lo:hi],axis=0)
    position_cost=np.sum((local[lo:hi]-centre)**2,axis=(1,2))
    reference=lo+int(np.argmin(position_cost))
    translation=np.linalg.norm(local[lo:hi]-local[reference],axis=2).max(0)
    rotation=np.array([np.degrees(Rotation.from_matrix(
        rotations[reference,side].T@rotations[lo:hi,side]).magnitude()).max() for side in (0,1)])
    return reference,translation,rotation


def segment_take(sequence,fps=15.):
    if sequence.metadata.get('frame_lu')!='Bringing-take':raise ValueError('Bringing-take must use its own raw source category')
    centres,local,distance,rotations=source_tracks(sequence)
    p=sequence.positions_cm;names=sequence.joint_names;root=p[:,names.index('Hips')]
    floor=float(np.percentile(np.minimum(p[:,names.index('LeftToeBase'),1],p[:,names.index('RightToeBase'),1]),10))
    _,heading=heading_for_search(sequence,fps)
    clips=[]
    for cycle,(start,lo,hi,end,before,after) in enumerate(split_tracks(centres,root,distance,fps)):
        reference,translation,rotation=grasp_evidence(local,rotations,lo,hi)
        tangent=(root[hi-1]-root[lo])[[0,2]];tangent/=np.linalg.norm(tangent)
        lateral=np.array([-tangent[1],tangent[0]])
        rel=(centres-root)[:,[0,2]]
        contact_ratio=float(np.mean(distance[lo:hi].min(1)<=14.))
        bilateral=float(np.mean(distance[lo:hi].max(1)<=14.))
        for phase,a,b in [('lift',start,lo),('carry',lo,hi),('place',hi,end)]:
            if b-a<3:break
            steps=np.diff(root[a:b,[0,2]],axis=0);length=float(np.linalg.norm(steps,axis=1).sum())
            displacement=float(np.linalg.norm(root[b-1,[0,2]]-root[a,[0,2]]))
            turns=np.abs(np.degrees(np.diff(heading[a:b])))
            clips.append(TakePhase(motion_id=sequence.motion_id,directory=str(sequence.directory),cycle=cycle,
                phase=phase,start=a,end=b,fps=fps,start_height_cm=float(np.median(centres[start:start+3,1])-floor),
                carry_height_cm=float(np.median(centres[lo:hi,1])-floor),end_height_cm=float(np.median(centres[end-3:end,1])-floor),
                horizontal_speed_cm_s=float(np.median(np.linalg.norm(np.diff(centres[a:b,[0,2]],axis=0),axis=1)*fps)),
                signed_forward_speed_cm_s=displacement/max((b-a)/fps,1e-6),path_efficiency=displacement/max(length,1e-6),
                heading_change_degrees=float(np.degrees(heading[b-1]-heading[a])),
                object_forward_start_cm=float(rel[a]@tangent),object_lateral_start_cm=float(rel[a]@lateral),
                object_forward_end_cm=float(rel[b-1]@tangent),object_lateral_end_cm=float(rel[b-1]@lateral),
                hand_center_distance_cm=float(np.median(distance[lo:hi].max(1))),
                start_pose=_canonical_pose(sequence,a),end_pose=_canonical_pose(sequence,b-1),
                root_displacement_cm=displacement,root_path_length_cm=length,
                heading_path_degrees=float(turns.sum()),max_heading_step_degrees=float(turns.max(initial=0.)),
                source_surface_contact_ratio=contact_ratio,source_bilateral_contact_ratio=bilateral,
                source_left_grasp_translation_cm=float(translation[0]),source_right_grasp_translation_cm=float(translation[1]),
                source_left_grasp_rotation_degrees=float(rotation[0]),source_right_grasp_rotation_degrees=float(rotation[1]),
                source_grasp_reference_frame=reference,source_start_rest_speed_cm_s=before,source_end_rest_speed_cm_s=after))
    # A failed phase must not leave two apparently complete phases behind.
    return [clip for clip in clips if sum(c.cycle==clip.cycle for c in clips)==3]
