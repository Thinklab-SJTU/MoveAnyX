"""Final displayed world anchors and skinned rolling contacts, not solver flags."""
import numpy as np
from scipy.spatial.transform import Rotation


def plant_lock_metrics(trace, *, carry, track=None, rig=None):
    """Use the recorded track. Older callers identify the original paired rig by name."""
    if track is None and rig is not None:
        from moveanyx.replay.tracks import paired_replay_track
        track = paired_replay_track({}, rig)
    if track not in ("source", "target"):
        raise ValueError("Expected a source or target replay track")
    prefix=track
    result=dict(frames=len(trace),enabled_frames=0,feet={})
    for row in trace:
        if row.get('foot_grounding',{}).get('foot_lock_enabled'):result['enabled_frames']+=1
    for side in ('left','right'):
        captures=0;full=0;walking=0;errors=[];angles=[];anchor_steps=[];previous=None
        rolling=0;rolling_walking=0;roll_errors=[];roll_anchor_steps=[];previous_roll=None
        requested=0;unfulfilled=0;full_gaps=[];full_hits=[]
        for row in trace:
            foot=next((f for f in row.get('foot_grounding',{}).get('feet',[]) if f['side']==side),{})
            plant=foot.get('plant',{})
            captures+=int(bool(plant.get('captured_this_update')))
            if plant.get('locked'):requested+=1
            if plant.get('locked') and not plant.get('full_lock_applied'):unfulfilled+=1
            landing=foot.get('landing',{})
            grounding = row.get('foot_grounding',{})
            accepted = bool(grounding.get('lock_body_ik',{}).get(
                'final_pose_applied', grounding.get('foot_lock_accepted', False)))
            # The merged policy also supports a rolling toe/heel material point.
            # Verify the final displayed point, floor contact and immutable XY;
            # an active landing flag or a floating approach is insufficient.
            roll_ok=False
            if landing.get('active') and accepted and not plant.get('full_lock_applied'):
                actual_point=landing.get('actual_contact_world')
                if actual_point is not None and 'contact_world' in landing and 'floor' in foot:
                    point=np.asarray(actual_point,dtype=float);anchor=np.asarray(landing['contact_world'],dtype=float)
                    height=point[2]-foot['floor'][2]
                    roll_ok=bool(-.1<=foot.get('after_gap_cm',float('inf'))<=1.
                                 and -.1<=height<=1.)
                    if roll_ok:
                        rolling+=1;rolling_walking+=int(carry[0]<=row['source_frame']<=carry[1])
                        roll_errors.append(float(np.linalg.norm((point-anchor)[:2])))
                        if previous_roll is not None and not landing.get('started_this_update'):
                            roll_anchor_steps.append(float(np.linalg.norm((anchor-previous_roll)[:2])))
                        previous_roll=anchor
            if not roll_ok:previous_roll=None
            if not plant.get('full_lock_applied'):
                previous=None;continue
            full+=1;walking+=int(carry[0]<=row['source_frame']<=carry[1])
            full_gaps.append(foot.get('after_gap_cm',float('inf')))
            full_hits.append(bool(foot.get('ground_hit')))
            actual=np.asarray(row[f'{prefix}_{side}_ankle'],dtype=float)
            anchor=np.asarray(plant['anchor_position_world'],dtype=float)
            errors.append(float(np.linalg.norm(actual[:3]-anchor)))
            target=Rotation.from_quat(plant['anchor_rotation_world'])
            angles.append(float(np.degrees((target.inv()*Rotation.from_quat(actual[3:])).magnitude())))
            if previous is not None and not plant.get('captured_this_update'):
                anchor_steps.append(float(np.linalg.norm(anchor-previous)))
            previous=anchor
        result['feet'][side]=dict(captures=captures,full_plant_frames=full,
            walking_full_plant_frames=walking,requested_plant_frames=requested,
            unfulfilled_plant_frames=unfulfilled,
            rolling_material_contact_frames=rolling,walking_rolling_material_contact_frames=rolling_walking,
            maximum_rolling_material_xy_error_cm=max(roll_errors,default=None),
            maximum_immutable_rolling_anchor_step_cm=max(roll_anchor_steps,default=0.),
            walking_constrained_frames=walking+rolling_walking,
            maximum_full_plant_sole_gap_cm=max(full_gaps,default=None),
            maximum_final_ankle_anchor_error_cm=max(errors,default=None),
            maximum_final_ankle_anchor_angle_degrees=max(angles,default=None),
            maximum_immutable_anchor_step_cm=max(anchor_steps,default=0.))
        result['feet'][side]['passed']=bool((captures or rolling) and walking+rolling_walking>=5
            and max(errors,default=0.)<=.1 and max(angles,default=0.)<=.1
            and max(anchor_steps,default=0.)<=.1 and max(roll_errors,default=0.)<=.1
            and max(roll_anchor_steps,default=0.)<=.1 and all(full_hits)
            and max(full_gaps,default=0.)<=1. and min(full_gaps,default=0.)>=-.1)
    result['passed']=bool(trace and result['enabled_frames']==len(trace)
                          and all(f['passed'] for f in result['feet'].values()))
    return result

