"""Raw observed object patch and fitted target material are independent.

This preparation module performs no retargeting, fitting, body IK, file writes
or engine calls. A raw BVH bone-axis observation infers an object patch; it is
not a measured skin contact annotation. Target material selection cannot move
that patch. `source_point` retains the historical API meaning: the unchanged
input fitted target material position, used for lever/withdrawal validation.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from moveanyx.contact.object_surface import TriangleSurface
from moveanyx.motion.original_source_pose import canonical_source_object_poses
from moveanyx.contact.ground_contact import box_distance
from moveanyx.contact.material_surface import mesh_hash
from moveanyx.contact.contact_residual import (contact_residual_m,hand_triangle_indices,audit_hand_surface,
    find_constant_contact_residual,MAX_CONTACT_RESIDUAL_M)

KIND='raw_observed_surface_box_v2'
COLLISION_TOLERANCE_M=.001
SURFACE_OFFSET_M=.0002


def _sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):result.update(block)
    return result.hexdigest()


def _hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _bounds(lower,upper):
    lower,upper=np.asarray(lower,float),np.asarray(upper,float)
    if lower.shape!=(3,) or upper.shape!=(3,) or not np.isfinite([lower,upper]).all() or np.any(upper<=lower):
        raise ValueError('Need finite nondegenerate native-metre box bounds')
    return lower,upper


def source_contact_weights(flags,fps):
    """Exact existing source timing rule; do not clip to the carry interval."""
    flags=np.asarray(flags)
    if flags.ndim!=2 or flags.shape[1]!=2 or not np.isfinite(flags).all() or not np.isin(flags,[0,1]).all():
        raise ValueError('Original contact flags must be binary F x 2 observations')
    if not np.isfinite(fps) or fps<=0:raise ValueError('Invalid original source FPS')
    result=gaussian_filter1d(flags.astype(float),.1*fps,axis=0,mode='nearest')
    result[result>=.999]=1.;result[result<=.001]=0.
    return result


def validate_timing(manifest,flags,times,phases=None,contact_weights=None):
    count=int(manifest['frames']);fps=float(manifest['fps']);expected=np.asarray(manifest['source_time_seconds'],float)
    times=np.asarray(times,float)
    if expected.shape!=(count,) or times.shape!=(count,) or not np.isfinite([expected,times]).all():
        raise ValueError('Missing finite original source timestamps')
    if np.any(np.diff(times)<=0) or not np.allclose(times,expected,atol=1e-8,rtol=0):
        raise ValueError('Contact observations and replay source timestamps differ')
    if np.asarray(flags).shape!=(count,2):raise ValueError('Contact timing frame count differs from source replay')
    calculated=source_contact_weights(flags,fps)
    if contact_weights is not None:
        supplied=np.asarray(contact_weights,float)
        if supplied.shape!=calculated.shape or not np.isfinite(supplied).all() or not np.allclose(supplied,calculated,atol=1e-7,rtol=0):
            raise ValueError('Supplied contact weights differ from original observed timing')
    phases=dict(manifest['hoi_nav_phases'] if phases is None else phases)
    for key in ('lift','carry','place'):
        if key in manifest['hoi_nav_phases'] and list(phases.get(key,()))!=list(manifest['hoi_nav_phases'][key]):
            raise ValueError('Requested phase timing differs from original source: '+key)
    lo,hi=map(int,phases['carry'])
    if not 0<=lo<hi<=count:raise ValueError('Invalid original carry interval')
    wanted=phases.get('grasp_reference_frame',lo)
    if not isinstance(wanted,(int,np.integer)) or not 0<=wanted<count:raise ValueError('Invalid source calibration frame')
    return calculated,phases


def validate_fitted_identity(fitted_positions,rig_positions):
    fit,p=np.asarray(fitted_positions,float),np.asarray(rig_positions,float)
    if fit.ndim!=3 or fit.shape[1:]!=(52,3) or p.shape!=(len(fit),55,3) or not np.isfinite(fit).all() or not np.isfinite(p).all():
        raise ValueError('Original fit/rig identity requires finite matching 52/55-joint timelines')
    error=float(np.max(abs(p[:,[*range(22),*range(25,55)]]-fit)))
    if error>1e-6:raise ValueError('Rig is not the unchanged fitted input: '+str(error)+' m')
    return error


def freeze_raw_patch(surface,raw_frame,joint_names,side,*,frame,source_time_seconds,source_frame_index,source_identity):
    """Pure source-only observation. No target geometry/material argument."""
    raw=np.asarray(raw_frame,float);names=list(joint_names)
    if raw.shape!=(len(names),3) or not np.isfinite(raw).all():raise ValueError('Invalid raw joint observation')
    ids=[i for i,n in enumerate(names) if n.startswith(side+'_') and any(f in n for f in ('index','middle','pinky','ring','thumb'))]
    if len(ids)!=15:raise ValueError('Need all 15 observed source finger joints per hand')
    hit=surface.nearest(raw[ids]);choice=int(hit['distance'].argmin());joint=ids[choice]
    point=hit['points'][choice];tri=int(hit['triangles'][choice]);bary=hit['barycentric'][choice]
    triangle=surface.vertices[surface.faces[tri]];normal=np.cross(triangle[1]-triangle[0],triangle[2]-triangle[0]);normal/=np.linalg.norm(normal)
    winding=normal.copy();wrist=raw[names.index(side+'_wrist')];palm=.5*(wrist+raw[names.index(side+'_middle3')])
    witness=float(normal@(wrist-point))
    if abs(witness)<1e-9:raise ValueError('Raw wrist cannot disambiguate patch normal side')
    if witness<0:normal=-normal
    result=dict(kind='inferred_raw_BVH_object_patch',source_identity=source_identity,
        source_calibration_frame=int(frame),source_time_seconds=float(source_time_seconds),source_replay_frame_index=int(source_frame_index),
        raw_joint_name=names[joint],raw_joint_index_52=int(joint),raw_joint_object_local_m=raw[joint].tolist(),
        source_triangle=tri,source_triangle_vertex_ids=surface.faces[tri].tolist(),source_barycentric=bary.tolist(),
        source_surface_point_m=point.tolist(),source_surface_normal_native=normal.tolist(),source_triangle_winding_normal=winding.tolist(),
        source_lower_m=surface.vertices.min(0).tolist(),source_upper_m=surface.vertices.max(0).tolist(),
        uncertainty=dict(is_manual_contact_annotation=False,is_measured_source_skin_point=False,
            observation='BVH bone-axis nearest triangle; inferred contact region, not exact skin material',
            raw_joint_surface_distance_m=float(hit['distance'][choice]),raw_wrist_plane_distance_m=abs(witness),
            raw_palm_plane_distance_m=float(normal@(palm-point)),skin_contact_location_error_unknown=True))
    result['source_patch_sha256']=_hash(result)
    return result


def map_patch_to_box(patch,target_lower,target_upper):
    lo,hi=_bounds(patch['source_lower_m'],patch['source_upper_m']);tl,tu=_bounds(target_lower,target_upper)
    point=np.asarray(patch['source_surface_point_m']);normal=np.asarray(patch['source_surface_normal_native'])
    raw_uv=(point-(lo+hi)/2)/((hi-lo)/2)
    if np.max(abs(raw_uv))>1+1e-6:raise ValueError('Observed scan point is outside its own bounds')
    axis=int(np.argmax(abs(normal)));sign=1 if normal[axis]>=0 else -1
    uv=np.clip(raw_uv,-1,1);uv[axis]=sign
    scaled=(tl+tu)/2+raw_uv*(tu-tl)/2;target=(tl+tu)/2+uv*(tu-tl)/2
    return dict(method='raw_normal_face_and_tangential_source_bbox_uv',source_patch_sha256=patch['source_patch_sha256'],
        target_lower_m=tl.tolist(),target_upper_m=tu.tolist(),normalized_surface=uv.tolist(),face_axis=axis,face_sign=sign,
        target_point_m=target.tolist(),source_face_side_consistent=bool(sign*raw_uv[axis]>=0),
        mapped_surface_residual_m=float(np.linalg.norm(target-scaled)))


def select_target_material(local,wrists,rotations,ids,active_frames,reference_index,mapping,*,hand_triangles):
    """Fixed raw anchor; all same-hand target materials; no pose alteration."""
    local,wrists,rotations=np.asarray(local,float),np.asarray(wrists,float),np.asarray(rotations,float)
    ids=np.asarray(ids,int);active=np.asarray(active_frames,int);ri=int(reference_index)
    if local.shape!=(len(active),len(ids),3) or wrists.shape!=(len(active),3) or rotations.shape!=(len(active),3,3):
        raise ValueError('Target material/rig timeline mismatch')
    if not len(ids) or not np.isfinite(local).all() or not np.isfinite(wrists).all() or not np.isfinite(rotations).all():
        raise ValueError('Need nonempty finite target hand geometry')
    inwrist=np.einsum('fji,fnj->fni',rotations,local-wrists[:,None,:]);oriented=inwrist@rotations[ri].T
    lower,upper=_bounds(mapping['target_lower_m'],mapping['target_upper_m']);anchor=np.asarray(mapping['target_point_m'])
    normal=np.eye(3)[mapping['face_axis']]*mapping['face_sign'];rows=[]
    for k,material in enumerate(ids):
        target_wrists=anchor+SURFACE_OFFSET_M*normal-oriented[:,k]
        sd=box_distance(oriented+target_wrists[:,None,:],lower,upper);delta=target_wrists-wrists
        distance=np.linalg.norm(delta,axis=1);worst=np.unravel_index(int(sd.argmin()),sd.shape)
        rows.append(dict(material_vertex=int(material),hand_index=k,passed_1mm=bool(sd.min()>=-COLLISION_TOLERANCE_M),
            zero_penetration=bool(sd.min()>=-1e-9),minimum_sdf_cm=float(sd.min()*100),reference_sdf_cm=float(sd[ri].min()*100),
            worst_frame=int(active[worst[0]]),worst_vertex=int(ids[worst[1]]),
            wrist_rms_from_unadapted_fit_cm=float(np.sqrt(np.mean(distance**2))*100),wrist_max_from_unadapted_fit_cm=float(distance.max()*100),
            source_patch_sha256=mapping['source_patch_sha256']))
    feasible=sorted([x for x in rows if x['passed_1mm'] and mapping['source_face_side_consistent']],
        key=lambda x:(x['wrist_rms_from_unadapted_fit_cm'],x['material_vertex']))
    best=max(rows,key=lambda x:x['minimum_sdf_cm'])
    surface_checks=[];winner=None;residual_search=None
    def complete(row,residual,audit,method):
        chosen=dict(row);k=row['hand_index'];target_wrists=anchor+residual-oriented[:,k]
        sd=box_distance(oriented+target_wrists[:,None,:],lower,upper);distance=np.linalg.norm(target_wrists-wrists,axis=1)
        worst=np.unravel_index(sd.argmin(),sd.shape)
        chosen.update(passed_1mm=bool(sd.min()>=-COLLISION_TOLERANCE_M),zero_penetration=bool(sd.min()>=-1e-9),
            minimum_sdf_cm=float(sd.min()*100),reference_sdf_cm=float(sd[ri].min()*100),
            worst_frame=int(active[worst[0]]),worst_vertex=int(ids[worst[1]]),
            wrist_rms_from_unadapted_fit_cm=float(np.sqrt(np.mean(distance**2))*100),
            wrist_max_from_unadapted_fit_cm=float(distance.max()*100),
            target_contact_residual_m=residual.tolist(),surface_audit=audit,selection_method=method)
        return chosen
    # A failing triangle cannot be accepted just because its vertices pass.
    for row in feasible:
        base=oriented-oriented[:,row['hand_index']:row['hand_index']+1]+anchor
        residual=contact_residual_m({},normal)
        audit=audit_hand_surface(base,residual,hand_triangles,lower,upper)
        surface_checks.append(dict(material_vertex=row['material_vertex'],audit=audit))
        if audit['passed']:
            winner=complete(row,residual,audit,'minimum wrist RMS among default-residual materials passing full hand-surface gate')
            break
    # One mathematically bounded fallback candidate; no arbitrary hand/pose
    # changes and no claims that this is the best material over all choices.
    if winner is None and mapping['source_face_side_consistent']:
        row=best;k=row['hand_index'];base=oriented-oriented[:,k:k+1]+anchor
        residual,residual_search=find_constant_contact_residual(base,hand_triangles,lower,upper)
        residual_search['candidate_material_vertex']=row['material_vertex']
        residual_search['candidate_selection']='greatest minimum full-active vertex SDF at legacy default residual; one candidate only'
        if residual is not None:
            winner=complete(row,residual,residual_search['independent_audit'],
                'single best-clearance candidate; deterministic bounded constant residual; global material/offset optimality not proven')
    return winner,rows,dict(candidate_count=len(rows),default_vertex_passing_count=len(feasible),
        passing_count=len(feasible),zero_penetration_count=sum(x['zero_penetration'] for x in rows),
        best_clearance=best,default_material_surface_checks=surface_checks,residual_search=residual_search,
        accepted_full_hand_surface=winner is not None,
        source_patch_unchanged_for_all_candidates=all(x['source_patch_sha256']==mapping['source_patch_sha256'] for x in rows))


def calibrate_source_box_contacts(source_replay,original_rig,target_lower,target_upper,*,phases=None,contact_weights=None):
    root=Path(source_replay);rigpath=Path(original_rig);mp=root/'g1_replay.json';m=json.loads(mp.read_text(encoding='utf-8'))
    if m.get('task_object_scale_from_source') is not None or m.get('object_relative_box_contract') is not None:
        raise ValueError('Need original raw source view, not prepared task replay')
    lower,upper=_bounds(target_lower,target_upper);count=int(m['frames'])
    with np.load(root.parent/'fit_errors.npz',allow_pickle=False) as z:raw=z['source_positions'];fit=z['fitted_positions'];names=z['joint_names'].tolist()
    with np.load(root.parent/'contact_candidates.npz',allow_pickle=False) as z:flags=z['flags'];times=z['time_seconds'];recorded_distance=z['finger_surface_distance_m']
    timing,phases=validate_timing(m,flags,times,phases,contact_weights)
    with np.load(rigpath,allow_pickle=False) as z:p=z['positions'].astype(float);r=z['rotations'].astype(float);weights=np.asarray(z['weights'],float)
    identity_error=validate_fitted_identity(fit,p)
    if raw.shape!=(count,52,3) or len(names)!=52 or not np.isfinite(raw).all():raise ValueError('Raw evidence does not match replay identity')
    if r.shape!=(count,55,3,3) or not np.isfinite(r).all():raise ValueError('Invalid original fitted wrist rotations')
    if weights.shape!=(int(m['source_vertices']),55) or not np.isfinite(weights).all():raise ValueError('Skin identity differs from fitted input')
    conversion=root.parent/'conversion.json'
    if conversion.is_file():
        conversion_data=json.loads(conversion.read_text(encoding='utf-8'))
        recorded_hash=conversion_data.get('fit_artifact_sha256',{}).get('fit_errors.npz')
        if recorded_hash is not None and recorded_hash!=_sha(root.parent/'fit_errors.npz'):raise ValueError('Original fit evidence SHA differs from conversion identity')
    objects=[x for x in m['target_meshes'] if x.get('role')=='source_object']
    if len(objects)!=1:raise ValueError('Need one original source scan')
    mesh=objects[0];v=np.asarray(mesh['vertices'],float)*[.01,-.01,.01];faces=np.asarray(mesh['triangles'],int).reshape(-1,3)[:,[0,2,1]]
    surface=TriangleSurface(v,faces)
    transforms=np.fromfile(root/'g1_transforms.bin',dtype='<f4').reshape(count,len(m['target_meshes']),7)
    op,oR=canonical_source_object_poses(transforms,m);rawlocal=np.einsum('fji,fkj->fki',oR,raw-op[:,None,:])
    source=np.memmap(root/'source_vertices.bin',dtype='<f4',mode='r',shape=(count,int(m['source_vertices']),3))
    identity=dict(source_replay=str(root.resolve()),source_manifest_sha256=_sha(mp),source_object_mesh_sha256=mesh_hash(v,faces),
        raw_evidence_file=str((root.parent/'fit_errors.npz').resolve()),raw_evidence_sha256=_sha(root.parent/'fit_errors.npz'),
        contact_evidence_sha256=_sha(root.parent/'contact_candidates.npz'),object_transforms_sha256=_sha(root/'g1_transforms.bin'))
    target_identity=dict(original_rig=str(rigpath.resolve()),original_rig_sha256=_sha(rigpath),fitted_vertices_sha256=_sha(root/'source_vertices.bin'))
    dom=weights.argmax(1);joint_names=[*names[:22],'jaw','left_eye','right_eye',*names[22:]]
    contacts={};diagnostics={};lo,hi=map(int,phases['carry']);wanted=int(phases.get('grasp_reference_frame',lo))
    for col,(side,wrist,start) in enumerate((('left',20,25),('right',21,40))):
        active=np.flatnonzero(timing[:,col]>=.99)
        if not len(active):
            diagnostics[side]=dict(status='free_hand',raw_observed_frames=int(flags[:,col].sum()),active_frames=[]);continue
        # All strongly active frames are required, including engage/settle.
        outside=active[(active<lo)|(active>=hi)];ref=int(active[np.argmin(abs(active-wanted))]);ri=int(np.flatnonzero(active==ref)[0])
        patch=freeze_raw_patch(surface,rawlocal[ref],names,side,frame=ref,source_time_seconds=times[ref],
            source_frame_index=m['source_frame_indices'][ref],source_identity=identity)
        mapping=map_patch_to_box(patch,lower,upper)
        ids=np.flatnonzero(np.isin(dom,[wrist,*range(start,start+15)]))
        hand_triangles,boundary_triangle_count=hand_triangle_indices(m['source_triangles'],ids)
        local=np.einsum('fji,fnj->fni',oR[active],np.asarray(source[active[:,None],ids],float)*[.01,-.01,.01]-op[active,None,:])
        wrists=np.einsum('fji,fj->fi',oR[active],p[active,wrist]-op[active]);wr=oR[active].transpose(0,2,1)@r[active,wrist]
        selected,candidates,selection=select_target_material(local,wrists,wr,ids,active,ri,mapping,hand_triangles=hand_triangles)
        diagnostics[side]=dict(status='accepted_hand_surface_gate' if selected else 'no_material_passes_bounded_hand_surface_check',
            active_frames=active.tolist(),active_frames_outside_carry=outside.tolist(),carry=[lo,hi],source_calibration_frame=ref,
            source_surface_provenance=patch,target_box_mapping=mapping,selection=selection,selected=selected,candidates=candidates,
            raw_distance_reproduction_error_m=float(abs(patch['uncertainty']['raw_joint_surface_distance_m']-recorded_distance[ref,col])))
        if selected is None:continue
        k=selected['hand_index'];material=selected['material_vertex'];point=local[ri,k];lever=wr[ri].T@(point-wrists[ri]);top=np.argsort(weights[material])[-3:][::-1]
        material_info=dict(**target_identity,material_vertex=material,dominant_skin_joint=joint_names[int(dom[material])],
            region_scope='coarse dominant skin influence; not exact anatomical segmentation or correspondence with raw finger',
            skin_weights=[dict(joint=joint_names[int(j)],weight=float(weights[material,j])) for j in top],
            original_material_in_wrist_m=lever.tolist(),selection_cost=selected['selection_method'],
            active_frames=active.tolist(),collision_tolerance_m=COLLISION_TOLERANCE_M,legacy_default_normal_offset_m=SURFACE_OFFSET_M,
            selected_metrics=selected,full_triangle_surface_collision_checked=True,
            contained_hand_triangles=len(hand_triangles),excluded_boundary_forearm_triangles=boundary_triangle_count,
            contact_residual_limit_m=MAX_CONTACT_RESIDUAL_M,
            target_contact_residual_m=selected['target_contact_residual_m'],
            target_contact_residual_norm_m=float(np.linalg.norm(selected['target_contact_residual_m'])),
            residual_semantics='complete constant object-local vector added to mapped raw patch; replaces default normal offset',
            candidate_selection=selected['selection_method'],global_material_residual_optimality_proven=False)
        contacts[side]=dict(source_material_vertex=material,source_point=point.tolist(),
            source_point_semantics='unchanged fitted target material object-local coordinate; not raw source patch',
            normalized_surface=mapping['normalized_surface'],face_axis=mapping['face_axis'],face_sign=mapping['face_sign'],
            source_calibration_frame=ref,source_wrist_rotation_in_object_xyzw=Rotation.from_matrix(wr[ri]).as_quat().tolist(),
            target_contact_residual_m=selected['target_contact_residual_m'],
            rotation_mode='rigid',source_surface_provenance=patch,target_box_mapping=mapping,target_material_provenance=material_info)
    required=[s for s,d in diagnostics.items() if d['status']!='free_hand']
    return dict(object_relative_box_contract=KIND,calibration_revision='constant_residual_full_hand_surface_v4_numerical_margin',
        source_replay=str(root.resolve()),original_rig=str(rigpath.resolve()),
        object_relative_contacts=contacts,interaction_contact_weights=timing.tolist(),
        interaction_contact_provenance=dict(file=str((root.parent/'contact_candidates.npz').resolve()),
            sha256=identity['contact_evidence_sha256'],method='Original per-hand flags; production 0.1s Gaussian regularization, untrimmed'),
        accepted=bool(required) and all(s in contacts for s in required),diagnostics=dict(hands=diagnostics,
            original_fit_identity_max_error_m=identity_error,all_active_frames_checked=True,
            source_identity=identity,target_input_identity=target_identity,engine_started=False,new_fit=False,
            scope='offline full-active contained-hand triangle and vertex gate; body/forearm-boundary geometry and runtime acceptance remain separate'))
