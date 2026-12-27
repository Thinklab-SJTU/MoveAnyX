"""Source-relative quality gates for held material contacts and arm posture."""
import numpy as np
from scipy.spatial.transform import Rotation
from moveanyx.contact.object_relative_contact import arm_bend
from moveanyx.replay.tracks import paired_contact_model, paired_replay_track


def replay_placement_metrics(*,object_error_cm,applied_error_cm,source_pelvis_error_cm=0.,
                             source_object_pelvis_error_cm=0.,source_g1_root_error_cm=0.):
    """Separate strict application/prop errors from the existing import tolerance.

    Hand quality is verified separately from actual fixed materials. Obsolete
    palm-normal/hand-driven-object diagnostics cannot decide this policy's
    transport validity, since the authored object trajectory is authoritative.
    """
    errors=np.asarray([object_error_cm,applied_error_cm,source_pelvis_error_cm,
                       source_object_pelvis_error_cm,source_g1_root_error_cm],float)
    return dict(required=True,available=bool(np.isfinite(errors).all()),
        object_error_cm=float(errors[0]),applied_pose_error_cm=float(errors[1]),
        source_pelvis_error_cm=float(errors[2]),source_object_pelvis_error_cm=float(errors[3]),
        source_g1_root_error_cm=float(errors[4]),application_tolerance_cm=.001,source_import_tolerance_cm=1.,
        passed=bool(np.isfinite(errors).all() and np.min(errors)>=0 and np.max(errors[:2])<.001 and np.max(errors[2:])<1.))


def native_g1_body_correction(audit):
    """Compare the rendered pelvis delta with the independently solved shift."""
    before=np.asarray(audit['reference_pelvis_native_m'],float)
    after=np.asarray(audit['actual_pelvis_native_m'],float)
    reference=np.asarray(audit['reference_qpos'],float)
    solved=np.asarray(audit['solved_qpos'],float)
    if (before.shape!=(3,) or after.shape!=(3,) or reference.shape!=(36,)
            or solved.shape!=(36,) or not np.isfinite(np.r_[before,after,reference,solved]).all()):
        raise ValueError('Invalid native G1 pelvis readback or requested pose')
    measured=after-before
    expected=solved[:3]-reference[:3]
    return measured, float(np.linalg.norm(measured-expected)*100)


def actual_g1_body_correction(row,manifest,fk):
    audit=row['ground_contact_pose_audit']
    q=np.asarray(audit['reference_qpos']).copy();q[7:]=audit['actual_joint_radians']
    p,R,_,_=fk.forward(q)
    F=np.diag([1.,-1.,1.])
    actor=Rotation.from_euler('z',-float(row['actor_yaw_degrees']),degrees=True).as_matrix()
    objectR=F@Rotation.from_quat(row['object_pose_cm_quat_xyzw'][3:]).as_matrix()@F
    origin=np.asarray(row['actor_location_cm'])*[.01,-.01,.01]
    offset=np.asarray(row['target_navigation_root_offset_actor'])*[.01,-.01,.01]
    target_offset=np.asarray(manifest['target_offset_cm'])*[.01,-.01,.01]
    shifts=[]
    for side in ('left','right'):
        hand=row['ground_contact_readback'][side]
        if hand.get('measurement')!='actual_rendered_material_vertex':continue
        wristR=objectR@Rotation.from_quat(hand['actual_wrist_rotation_in_object_xyzw']).as_matrix()
        pad=np.array([.1057,-.0303 if side=='left' else .0303,0.])
        wrist=np.asarray(hand['actual_palm_world_m'])-wristR@pad
        local=actor.T@(wrist-origin)-target_offset
        shifts.append(local-p[fk.names[side+'_wrist_yaw_link']]-offset)
    if not shifts:raise ValueError('No actual wrist readback')
    shift=np.mean(shifts,axis=0)
    disagreement=float(np.max(np.linalg.norm(np.asarray(shifts)-shift,axis=1))*100)
    expected=np.asarray(next(iter(row['ground_contact_readback'].values()))['body_translation_m'])
    return shift,disagreement,float(np.linalg.norm(shift-expected)*100)


def _anatomical_edges(parents, roles):
    """The imported scene root can translate relative to the armature.

    Only the ancestry *into* the pelvis is placement. Keep all skeletal
    links out of the pelvis and any other branches under temporal audit.
    """
    keep = np.ones(len(parents)-1, dtype=bool)
    node = (roles or {}).get('pelvis', 0)
    if not isinstance(node, (int, np.integer)) or not 0 <= node < len(parents):
        raise ValueError('Invalid anatomical pelvis index')
    while node:
        keep[node-1] = False
        if not 0 <= parents[node] < node:
            raise ValueError('Invalid root ancestry')
        node = parents[node]
    if not keep.any():
        raise ValueError('No anatomical lengths to verify')
    return keep


def measure_object_relative_contact(trace,manifest,*,embodiment,replay_root=None,named_replay=None):
    result=dict(required=True,available=False,passed=False,hands={},pose={},
        material_tolerance_cm=.05,material_drift_tolerance_cm=.005,
        elbow_change_tolerance_degrees=8.,penetration_tolerance_cm=.1)
    try:
        if not trace:raise ValueError('No actual runtime contact frames')
        weights=np.asarray(manifest['interaction_contact_weights'],float)
        if (weights.shape!=(manifest['frames'],2) or not np.isfinite(weights).all()
                or np.any((weights<0)|(weights>1))):
            raise ValueError('Missing original per-hand contact weights')
        named = named_replay is not None
        native_contacts=(trace[0]['object_relative_native_contacts'] if named
                         else manifest.get('object_relative_native_contacts'))
        if named:
            observed={side for col,side in enumerate(('left','right')) if (weights[:,col]>=.99).any()}
            if (not observed or not native_contacts or set(native_contacts)!=observed
                    or set(manifest['object_relative_contacts'])!=observed
                    or any(row.get('object_relative_native_contacts')!=native_contacts for row in trace)):
                raise ValueError('Named contact calibration must match the observed hands and stay fixed')
            for side in observed:
                contact=manifest['object_relative_contacts'][side]
                if native_contacts[side]['calibration_frame']!=contact['source_calibration_frame']:
                    raise ValueError('Named hand calibration differs from the observed source frame')
        if native_contacts:result['native_calibration']=native_contacts
        prefix='target' if named else paired_replay_track(manifest,embodiment)
        role=(manifest['articulation_contact'].get('object_role','target_object') if named else prefix+'_object')
        first_pose=trace[0]['ground_contact_pose_audit']
        role_indices=first_pose.get('role_indices')
        skeletal='solved_positions_m' in first_pose
        triangle_mode=manifest.get('object_relative_surface_kind')=='triangle_material_v1'
        triangle_map=None
        if triangle_mode:
            from moveanyx.contact.object_relative_surface import surface_map
            triangle_map=surface_map(manifest,role)
            result['surface_geometry']='actual_triangle_surface'
            result['whole_hand_collision_scope']='unsigned surface measurements; open scans have no certified volume distance'
            result['whole_hand_volume_check_available']=False
        vertices=np.asarray(next(m['vertices'] for m in manifest['target_meshes'] if m.get('role')==role))*[.01,-.01,.01]
        lo,hi=vertices.min(0),vertices.max(0)
        max_bend=max_length=max_mesh=max_time_length=max_native_joint=0.;first_lengths=None
        max_root_travel=0.
        for col,side in enumerate(('left','right')):
            observed=[];active=[];distances=[];max_timing=0.;ids=[];hand_rotations=[]
            for index,row in enumerate(trace):
                hand=row['ground_contact_readback'][side]
                a,b,t=float(row['source_frame']),float(row['blend_frame']),float(row['blend_alpha'])
                expected=(1-t)*np.interp(a,np.arange(len(weights)),weights[:,col])+t*np.interp(b,np.arange(len(weights)),weights[:,col])
                measured=float(hand['alpha'])
                if not np.isfinite([a,b,t,measured]).all() or not 0<=t<=1 or not 0<=min(a,b)<=max(a,b)<=len(weights)-1+1e-6:
                    raise ValueError('Invalid contact frame or per-hand weight readback')
                max_timing=max(max_timing,abs(expected-measured))
                key=prefix+'_'+side+'_hand_surface'
                if triangle_mode:
                    surface=row['hand_surface_audit']
                    if surface.get(key+'_geometry')!='actual_triangle_surface_unsigned' or surface.get(key+'_vertex_count',0)<(1 if named else 50):
                        raise ValueError('Missing actual full-hand triangle surface readback')
                    distances.append(float(surface[key+'_min_unsigned_distance_cm']))
                else:distances.append(float(row['hand_surface_audit'][key+'_min_signed_distance_cm']))
                if named:
                    surface=row['hand_surface_audit']
                    count=surface[key+'_vertex_count']
                    if (not surface.get(key+'_available') or count<=0 or count!=hand['rendered_hand_vertices']
                            or not triangle_mode and surface[key+'_geometry']!='displayed_object_oriented_box'):
                        raise ValueError('Missing actual bound hand mesh readback')
                if expected<.99:continue
                if named and not 0<=hand['anchor_vertex']<count:
                    raise ValueError('Named material index is outside the rendered hand')
                if hand['measurement']!='actual_rendered_material_vertex':
                    raise ValueError('Contact is not a final rendered material feature')
                observed.append(hand['actual_contact_object_local_m']);active.append(index)
                ids.append(int(hand['anchor_vertex']))
                hand_rotations.append(hand['actual_wrist_rotation_in_object_xyzw'])
            if not np.isfinite(distances).all():raise ValueError('Nonfinite full hand surface')
            report=dict(active_frames=len(active),maximum_contact_timing_error=max_timing,
                maximum_penetration_cm=None if triangle_mode else max(0.,-min(distances)),
                minimum_unsigned_surface_distance_cm=float(min(distances)) if triangle_mode else None,
                required=bool(np.any(weights[:,col]>=.99)))
            collision_pass=(bool(min(distances)>=0.) if triangle_mode else report['maximum_penetration_cm']<=.1)
            if active:
                contract=manifest['object_relative_contacts'][side]
                if triangle_mode:
                    _,anchor,_=triangle_map.resolve(contract)
                    surface_identity=dict(triangle=contract['triangle'],barycentric=contract['barycentric'],
                        source_mesh_sha256=contract['source_mesh_sha256'],target_mesh_sha256=contract['target_mesh_sha256'])
                else:
                    uv=np.asarray(contract['normalized_surface']);anchor=(lo+hi)/2+uv*(hi-lo)/2
                    axis=int(contract['face_axis']);sign=int(contract['face_sign'])
                    if abs(uv[axis]-sign)>1e-9:raise ValueError('Source contact is not on its authored face')
                    surface_identity=dict(normalized_surface=uv.tolist(),face_axis=axis,face_sign=sign)
                points=np.asarray(observed,float)
                rotation_mode=contract.get('rotation_mode','rigid')
                if rotation_mode=='authored':
                    # Derive the source wrist from the unchanged sampled pose,
                    # then put it in the ACTUAL prop frame. Do not trust a
                    # predicted desired-hand quaternion as its own reference.
                    expected_rotation=[]
                    reflection=np.diag([1.,-1.,1.])
                    for frame_index in active:
                        original=trace[frame_index]['ground_contact_pose_audit']
                        if skeletal:
                            wrist=role_indices[side+'_wrist'] if role_indices is not None else (20 if side=='left' else 21)
                            reference=Rotation.from_quat(original['reference_rotations_xyzw'][wrist]).as_matrix()
                        else:
                            from moveanyx.robots.g1.kinematics import G1Kinematics
                            fk=G1Kinematics()
                            _,matrices,_,_=fk.forward(np.asarray(original['reference_qpos']))
                            reference=matrices[fk.names[side+'_wrist_yaw_link']]
                        row=trace[frame_index]
                        actor=Rotation.from_euler('z',-float(row['actor_yaw_degrees']),degrees=True).as_matrix()
                        actual_object=reflection@Rotation.from_quat(row['object_pose_cm_quat_xyzw'][3:]).as_matrix()@reflection
                        local_object=actor.T@actual_object
                        expected_rotation.append(Rotation.from_matrix(local_object.T@reference).as_quat())
                    expected_rotation=np.asarray(expected_rotation)
                elif rotation_mode=='rigid':
                    expected_rotation=(native_contacts[side]['expected_rotation_xyzw'] if native_contacts else contract[prefix+'_wrist_rotation_in_object_xyzw'])
                else:raise ValueError('Unknown contact rotation contract')
                report['rotation_contract']=rotation_mode
                if native_contacts and set(ids)!={native_contacts[side]['material_vertex']}:raise ValueError('Native material differs from the frozen source calibration')
                rotation_error=np.degrees((Rotation.from_quat(expected_rotation).inv()*Rotation.from_quat(hand_rotations)).magnitude())
                error=np.linalg.norm(points-anchor,axis=1)*100
                drift=np.linalg.norm(points-points[0],axis=1)*100
                if not np.isfinite(np.r_[error,drift,rotation_error]).all():raise ValueError('Nonfinite fixed contact geometry')
                report.update(maximum_material_error_cm=float(error.max()),maximum_material_drift_cm=float(drift.max()),
                    maximum_object_relative_wrist_rotation_error_degrees=float(rotation_error.max()),
                    material_identity_changes=len(set(ids))-1,**surface_identity)
                report['passed']=bool(error.max()<=result['material_tolerance_cm'] and drift.max()<=result['material_drift_tolerance_cm'] and rotation_error.max()<=.1
                    and len(set(ids))==1 and max_timing<1e-5 and collision_pass)
            else:
                report['passed']=bool(not report['required'] and max_timing<1e-5 and collision_pass)
            result['hands'][side]=report
        if named:
            from moveanyx.contact.named_contact_audit import measure_named_arm_pose
            result['pose']=measure_named_arm_pose(trace,named_replay)
        elif skeletal:
            for row in trace:
                audit=row['ground_contact_pose_audit'];p=np.asarray(audit['reference_positions_m']);q=np.asarray(audit['solved_positions_m']);parents=np.asarray(audit['parents'])
                if (p.shape!=(len(parents),3) or q.shape!=p.shape or not np.isfinite([p,q]).all()
                        or len(parents)==0 or parents[0]!=-1 or (parents[1:]<0).any()
                        or (parents[1:]>=np.arange(1,len(parents))).any()
                        or (role_indices is None and len(p)!=55)
                        or audit.get('role_indices')!=role_indices):
                    raise ValueError('Invalid or changing skeletal contact hierarchy')
                for side,ids in (("left",[16,18,20]),("right",[17,19,21])):
                    if role_indices is not None:
                        ids=[role_indices[side+'_'+joint] for joint in ('shoulder','elbow','wrist')]
                    max_bend=max(max_bend,float(abs(np.degrees(arm_bend(*p[ids])-arm_bend(*q[ids])))))
                lengths=np.linalg.norm(p[1:]-p[parents[1:]],axis=1)
                solved_lengths=np.linalg.norm(q[1:]-q[parents[1:]],axis=1)
                max_length=max(max_length,float(abs(solved_lengths-lengths).max()*100))
                if first_lengths is None:
                    first_lengths=solved_lengths.copy()
                    first_parents=parents.copy()
                    bones=_anatomical_edges(parents,role_indices)
                elif not np.array_equal(first_parents,parents):
                    raise ValueError('Skeletal parents changed during playback')
                delta=np.abs(solved_lengths-first_lengths)*100.
                max_time_length=max(max_time_length,float(delta[bones].max()))
                max_root_travel=max(max_root_travel,float(delta[~bones].max(initial=0.)))
                if native_contacts:
                    max_native_joint=max(max_native_joint,float(row['authored_pose_fidelity']['maximum_native_joint_position_error_cm']))
                else:max_mesh=max(max_mesh,float(row['authored_pose_fidelity']['maximum_local_position_error_cm']))
        elif paired_contact_model(manifest,prefix)=='g1_29dof':
            from moveanyx.robots.g1 import G1_JOINT_NAMES_29
            elbows=[G1_JOINT_NAMES_29.index(s+'_elbow_joint') for s in ('left','right')]
            for row in trace:
                audit=row['ground_contact_pose_audit'];reference=np.asarray(audit['reference_qpos'])[7:];actual=np.asarray(audit['actual_joint_radians'])
                if actual.shape!=(29,) or reference.shape!=actual.shape or not np.isfinite([actual,reference]).all():raise ValueError('Missing actual G1 joint readback')
                max_bend=max(max_bend,float(abs(np.degrees(actual[elbows]-reference[elbows])).max()))
                if np.max(abs(actual[:12]-reference[:12]))>1e-5:raise ValueError('G1 source lower-body motion was changed')
        else:raise ValueError('Unsupported contact embodiment')
        body_shifts=[];maximum_body_readback_error=0.;body_fk=None
        for row in (() if named else trace):
            original=row['ground_contact_pose_audit']
            if skeletal:
                shift=np.asarray(original['solved_positions_m'])[0]-np.asarray(original['reference_positions_m'])[0]
            elif original.get('kind')=='g1_object_relative_pose_native':
                shift,error=native_g1_body_correction(original)
                maximum_body_readback_error=max(maximum_body_readback_error,error)
            elif 'solved_qpos' in original:
                shift=np.asarray(original['solved_qpos'])[:3]-np.asarray(original['reference_qpos'])[:3]
            else:
                # Old Isaac traces contain raw source qpos, navigation offsets,
                # actual Fabric palms and actual joints. They must not mix
                # raw and placed roots. Recover the added translation from
                # measured wrists, checked independently from both arms.
                from moveanyx.robots.g1.kinematics import G1Kinematics
                if body_fk is None:body_fk=G1Kinematics()
                shift,disagreement,error=actual_g1_body_correction(row,manifest,body_fk)
                maximum_body_readback_error=max(maximum_body_readback_error,disagreement,error)
            body_shifts.append(shift)
        if not np.isfinite(body_shifts).all():raise ValueError('Nonfinite actual body correction')
        if not named:
            maximum_step=float(np.linalg.norm(np.diff(body_shifts,axis=0),axis=1).max(initial=0.)*100)
            result['pose']=dict(elbow_reference_kind='target_before_runtime_correction; original-human gate is separate',maximum_body_correction_step_cm=maximum_step,body_correction_step_tolerance_cm=5.,
            maximum_body_correction_readback_error_cm=maximum_body_readback_error,
            maximum_source_relative_elbow_change_degrees=max_bend,
            maximum_bone_length_change_cm=max_length,maximum_rendered_mesh_error_cm=max_mesh if skeletal and not native_contacts else None,
            maximum_native_joint_position_error_cm=max_native_joint if skeletal and native_contacts else None,
            maximum_bone_length_variation_over_time_cm=max_time_length,
            maximum_placement_link_variation_over_time_cm=max_root_travel,
            passed=bool(maximum_body_readback_error<=.001 and maximum_step<=5.+1e-4 and max_bend<=8.+1e-5 and max_length<=1e-4 and max_time_length<=1e-4 and max_mesh<=1e-5 and max_native_joint<=1e-4))
        original_required=replay_root is not None or manifest.get('original_human_pose_required',False)
        if original_required:
            from moveanyx.motion.original_source_pose import measure_original_source_pose
            original=(measure_original_source_pose(trace,manifest,embodiment=embodiment,replay_root=replay_root)
                      if replay_root is not None else dict(required=True,available=False,passed=False,error='Missing original human replay'))
        else:
            original=dict(required=False,available=False,passed=False,scope='Contact-only unit inputs; original-human fidelity not established')
        result['original_source_pose']=original
        result.update(available=True,passed=bool(result['pose']['passed'] and all(h['passed'] for h in result['hands'].values())
            and (not original_required or original['passed'])))
    except (KeyError,ValueError,TypeError,IndexError,OSError,StopIteration) as error:result['error']=str(error)
    return result
