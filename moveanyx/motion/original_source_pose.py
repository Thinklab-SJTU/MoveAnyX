"""Measure final arm bend against the unchanged fitted human, never target qpos.

This checks a declared geometric pivot profile, not actuator neutral angles or
robot dynamics. Source rotation interpolation follows the anatomical hierarchy.
"""
import hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from moveanyx.motion.articulated_source import ArticulatedSource
from moveanyx.contact.object_relative_contact import arm_bend
from moveanyx.replay.tracks import replay_object_indices


def canonical_source_object_poses(transforms,manifest):
    """Return native metres/rotations in the fitted human's canonical frame.

    source_object is in target_meshes and shares their preview lane; its raw
    transform precompensates the source/target lane difference. Preview offsets
    must be removed before computing source material or wrist-local positions.
    """
    objects=manifest['target_meshes']
    matches=[i for i in replay_object_indices(manifest) if objects[i].get('role')=='source_object']
    if len(matches)!=1:raise ValueError('Need exactly one original source object')
    transforms=np.asarray(transforms,float)
    if transforms.ndim!=3 or transforms.shape[1:]!=(len(objects),7):
        raise ValueError('Invalid object transforms')
    if not np.isfinite(transforms).all():raise ValueError('Nonfinite object transform')
    poses=transforms[:,matches[0]]
    lane=np.asarray(manifest['target_offset_cm'])-np.asarray(manifest['source_offset_cm'])
    if lane.shape!=(3,) or not np.isfinite(lane).all():raise ValueError('Invalid preview lanes')
    positions=(poses[:,:3]+lane)*[.01,-.01,.01]
    rotations=Rotation.from_quat(poses[:,3:]*[-1,1,-1,1]).as_matrix()
    return positions,rotations


class OriginalHumanPose:
    def __init__(self,positions,rotations,parents,rest):
        positions=np.asarray(positions,float);rotations=np.asarray(rotations,float)
        if positions.ndim!=3 or positions.shape[1:]!=(55,3) or rotations.shape!=positions.shape[:2]+(3,3):
            raise ValueError('Original human pose must contain 55 joints per frame')
        if not np.isfinite(positions).all() or not np.isfinite(rotations).all():
            raise ValueError('Nonfinite original human pose')
        self.frames=len(positions)
        self.sampler=ArticulatedSource(positions,rotations,parents,rest,np.eye(55),positions*[100.,-100.,100.])

    @classmethod
    def from_replay(cls,root,manifest):
        root=Path(root).resolve();path=(root/manifest['ground_contact_rig_file']).resolve()
        if not path.is_relative_to(root):raise ValueError('Original rig must belong to this replay')
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        expected=manifest.get('original_human_pose_sha256')
        if expected is not None and digest!=expected:raise ValueError('Original human pose identity changed')
        with np.load(path,allow_pickle=False) as data:
            result=cls(*(data[k] for k in ('positions','rotations','parents','rest_joints')))
        if result.frames!=manifest['frames']:raise ValueError('Original human frame count mismatch')
        result.sha256=digest;return result

    def elbows(self,a,b,t):
        values=np.asarray([a,b,t],float)
        if not np.isfinite(values).all() or not 0<=t<=1 or min(a,b)<0 or max(a,b)>self.frames-1+1e-6:
            raise ValueError('Invalid source interpolation identity')
        p,_=self.sampler.rig(a,b,t)
        return {side:float(np.degrees(arm_bend(*p[ids]))) for side,ids in
            [('left',[16,18,20]),('right',[17,19,21])]}


def measure_original_source_pose(trace,manifest,*,embodiment,replay_root,tolerance_degrees=8.):
    result=dict(required=True,available=False,passed=False,tolerance_degrees=tolerance_degrees,
        source='unchanged fitted human hierarchy; actual target joint readback',frames=0)
    try:
        if not trace:raise ValueError('Missing actual pose trace')
        original=OriginalHumanPose.from_replay(replay_root,manifest)
        fk=None
        role_indices=trace[0]['ground_contact_pose_audit'].get('role_indices')
        from moveanyx.replay.tracks import paired_contact_model, paired_replay_track
        model=(None if role_indices is not None else
               paired_contact_model(manifest,paired_replay_track(manifest,embodiment)))
        if role_indices is None and model=='g1_29dof':
            from moveanyx.robots.g1.kinematics import G1Kinematics
            fk=G1Kinematics()
            from moveanyx.robots.g1.arm_profile import G1ArmProfile
            profile=G1ArmProfile(fk);metadata=profile.metadata()
            result['arm_profile']=metadata
            result['target_pivot_profile']=metadata['target_pivot_profile']
            result['profile_scope']=metadata['scope']
        elif role_indices is None and model!='skeletal_landmarks':raise ValueError('Unknown embodiment')
        errors={s:[] for s in ('left','right')};worst={}
        for index,row in enumerate(trace):
            wanted=original.elbows(float(row['source_frame']),float(row['blend_frame']),float(row['blend_alpha']))
            audit=row['ground_contact_pose_audit']
            if fk is not None:
                q=np.zeros(36);q[3]=1.;angles=np.asarray(audit['actual_joint_radians'])
                if angles.shape!=(29,) or not np.isfinite(angles).all():raise ValueError('Invalid actual G1 joint readback')
                q[7:]=angles;p,_,_,_=fk.forward(q)
            else:
                p=np.asarray(audit['solved_positions_m'])
                if (p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all()
                        or audit.get('role_indices')!=role_indices or (role_indices is None and len(p)!=55)):
                    raise ValueError('Invalid final skeletal joint readback')
            for side,ids in [('left',[16,18,20]),('right',[17,19,21])]:
                if role_indices is not None:ids=[role_indices[side+'_'+j] for j in ('shoulder','elbow','wrist')]
                elif fk is not None:ids=[fk.names[name] for name in result['target_pivot_profile'][side]]
                actual=float(np.degrees(arm_bend(*p[ids])));error=abs(actual-wanted[side]);errors[side].append(error)
                if side not in worst or error>worst[side]['error_degrees']:
                    worst[side]=dict(frame=index,source_frame=row['source_frame'],blend_frame=row['blend_frame'],
                        blend_alpha=row['blend_alpha'],source_degrees=wanted[side],actual_degrees=actual,error_degrees=error)
        maximum=max(max(v) for v in errors.values())
        result.update(available=True,passed=maximum<=tolerance_degrees+1e-5,frames=len(trace),
            maximum_original_human_elbow_error_degrees=maximum,original_human_pose_sha256=original.sha256,
            sides={s:dict(error_percentiles_0_50_100_degrees=np.percentile(v,[0,50,100]).tolist(),worst=worst[s]) for s,v in errors.items()})
    except (ValueError,KeyError,TypeError,OSError) as exc:result['error']=str(exc)
    return result
