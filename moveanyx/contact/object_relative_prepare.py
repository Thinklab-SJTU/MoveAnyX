"""Freeze source contact provenance and identical surface semantics for both rigs."""
from pathlib import Path
import hashlib,json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from moveanyx.contact.ground_contact import prepare_smplx_rig
from moveanyx.replay.tracks import ArticulatedHoiNavReplay, SourceMeshReplay
from moveanyx.robots.g1.kinematics import G1Kinematics
from moveanyx.contact.body_model_contact import SmplxObjectRelativeContact


def _prepare_legacy_contract(source,task_root,model):
    source,task_root=Path(source),Path(task_root)
    file=task_root/'g1_replay.json';m=json.loads(file.read_text())
    candidate=source.parent/'contact_candidates.npz'
    with np.load(candidate,allow_pickle=False) as data:flags=np.asarray(data['flags'],float)
    if flags.shape!=(m['frames'],2) or not np.isfinite(flags).all():
        raise ValueError('Source contact timing does not match the selected raw clip')
    weights=gaussian_filter1d(flags,.1*float(m['fps']),axis=0,mode='nearest')
    weights[weights>=.999]=1.;weights[weights<=.001]=0.
    if m.get('object_relative_surface_kind')=='triangle_material_v1':
        observed=np.any(weights>=.99,axis=0)
        common=np.flatnonzero(np.all(weights[:,observed]>=.99,axis=1))
        lo,hi=map(int,m['hoi_nav_phases']['carry'])
        common=common[(common>=lo)&(common<hi)]
        if not len(common):raise ValueError('No common observed grasp reference inside the actual move interval')
        wanted=int(m['hoi_nav_phases'].get('grasp_reference_frame',lo))
        m['hoi_nav_phases']['grasp_reference_frame']=int(common[np.argmin(abs(common-wanted))])
    m.update(interaction_contact_weights=weights.tolist(),
        interaction_contact_provenance=dict(file=str(candidate.resolve()),sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
            method='Original geometry-derived per-hand contact flags, 0.1s regularization; no fabricated second hand'),
        ground_contact_rig_file='ground_contact_rig.npz',object_relative_source_replay=str(source.resolve()),
        object_relative_body_warp='shared_horizontal_object_frame')
    prepare_smplx_rig(source,model,task_root/'ground_contact_rig.npz')
    m['original_human_pose_required']=True
    m['original_human_pose_sha256']=hashlib.sha256((task_root/'ground_contact_rig.npz').read_bytes()).hexdigest()
    # Bone labels belong to the frozen source contract, not to a heavy SMPL-X
    # model package in the lightweight simulator interpreter.
    with np.load(source.parent/'fit_errors.npz',allow_pickle=False) as fitted:
        observed_names=np.asarray(fitted['joint_names']).astype(str)
    if observed_names.shape!=(52,):raise ValueError('Source fit must declare 22 body and 30 finger joints')
    names=np.full(55,'',dtype='<U64');names[np.r_[np.arange(22),np.arange(25,55)]]=observed_names
    names[22:25]=['jaw','left_eye_smplhf','right_eye_smplhf']
    m['object_relative_joint_names']=names.tolist()
    file.write_text(json.dumps(m,separators=(',',':')))
    human=SourceMeshReplay(task_root)
    try:
        adapter=SmplxObjectRelativeContact(task_root,m,human.source,human.transforms)
        robot=(ArticulatedHoiNavReplay(task_root) if any((task_root/name).is_file() for name in ('g1_trajectory.npz','g1_contact_qpos.npz','g1_gmr.npz')) else None);fk=G1Kinematics() if robot is not None else None;contacts={}
        for col,side in enumerate(('left','right')):
            required=np.flatnonzero(weights[:,col]>=.99)
            if not len(required):continue
            frame=int(required[np.argmin(abs(required-m['hoi_nav_phases'].get('grasp_reference_frame',adapter.first)))])
            material,anchor,axis,sign=adapter.anchors[side]
            uv=(anchor-adapter.centre)/adapter.half
            if adapter.surface_map is not None:
                contacts[side]=dict(adapter.surface_contacts[side])
                if m.get('native_object_geometry_preserved'):
                    from moveanyx.contact.object_relative_surface import surface_map
                    contacts[side]['target_mesh_sha256_by_role']={role:surface_map(m,role).target_sha256
                        for role in ('source_object','target_object')}
                contacts[side].update(source_calibration_frame=frame,
                    source_wrist_rotation_in_object_xyzw=Rotation.from_matrix(adapter.wrist_in_object[side]).as_quat().tolist())
            else:
                contacts[side]=dict(source_material_vertex=int(material),normalized_surface=uv.tolist(),face_axis=axis,
                    face_sign=sign,source_calibration_frame=frame,
                    source_wrist_rotation_in_object_xyzw=Rotation.from_matrix(adapter.wrist_in_object[side]).as_quat().tolist())
            if robot is not None:
                sample=robot.sample(frame);_,rotations,_,_=fk.forward(np.asarray(sample['qpos']))
                op=np.asarray(next(x['pose'] for x in sample['object_poses'] if x['role']=='target_object'))
                objectR=Rotation.from_quat(op[3:]*[-1,1,-1,1]).as_matrix()
                wrist=objectR.T@rotations[fk.names[side+'_wrist_yaw_link']]
                contacts[side]['target_wrist_rotation_in_object_xyzw']=Rotation.from_matrix(wrist).as_quat().tolist()
        m['object_relative_contacts']=contacts
        file.write_text(json.dumps(m,separators=(',',':')))
    finally:human.close()
    return m

# Raw-source preparation and runtime reuse are deliberately separate paths.
RAW_BOX_KIND = 'raw_observed_surface_box_v2'
RAW_BINDING_SCHEMA = 'raw_source_task_binding_v1'


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _source_manifest_sha(manifest):
    value = dict(manifest)
    for name in ('skeletal_replay', 'replay_representation'):
        value.pop(name, None)
    return _json_sha(value)


def _box_task_geometry(manifest):
    """Identify actual task geometry, and reject non-boxes instead of using their bounds."""
    from moveanyx.contact.material_surface import mesh_hash
    roles = {}
    for role in ('source_object', 'target_object'):
        found = [item for item in manifest['target_meshes'] if item.get('role') == role]
        if len(found) != 1:
            raise ValueError('Raw box contract needs exactly one ' + role)
        item = found[0]
        vertices = np.asarray(item['vertices'], float) * [.01, -.01, .01]
        faces = np.asarray(item['triangles'], int).reshape(-1, 3)[:, [0, 2, 1]]
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
                or len(faces) == 0 or faces.min() < 0 or faces.max() >= len(vertices)):
            raise ValueError('Invalid task box geometry')
        lower, upper = vertices.min(0), vertices.max(0)
        if np.any(upper - lower <= 1e-8):
            raise ValueError('Task box must have positive XYZ dimensions')
        triangles = vertices[faces]
        plane_area = np.zeros((3, 2))
        for triangle in triangles:
            area = np.linalg.norm(np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])) / 2
            planes = [(axis, side) for axis in range(3) for side, bound in enumerate((lower[axis], upper[axis]))
                      if np.max(abs(triangle[:, axis] - bound)) <= 1e-7]
            if area <= 1e-14 or len(planes) != 1:
                raise ValueError('Raw box mapping cannot substitute bbox for a non-box task mesh')
            plane_area[planes[0]] += area
        expected = np.array([np.prod(np.delete(upper - lower, axis)) for axis in range(3)])
        if not np.allclose(plane_area, expected[:, None], rtol=1e-6, atol=1e-10):
            raise ValueError('Task mesh does not cover all six box faces exactly')
        # Weld duplicated OBJ seam vertices only for the closure check.
        _, inverse = np.unique(np.round(vertices, 9), axis=0, return_inverse=True)
        welded = inverse[faces]
        edges = np.sort(np.concatenate((welded[:, [0, 1]], welded[:, [1, 2]], welded[:, [2, 0]])), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        if not np.all(counts == 2):
            raise ValueError('Task box surface must be closed and manifold')
        roles[role] = dict(mesh_sha256=mesh_hash(vertices, faces), lower_m=lower.tolist(), upper_m=upper.tolist())
    if roles['source_object'] != roles['target_object'] or float(manifest.get('object_scale', 1.)) != 1.:
        raise ValueError('Raw box task must use the same actual prop for both embodiments')
    return dict(roles=roles, axis_assignment=manifest['task_object_axis_assignment'],
                source_input_mesh_sha256=_sha(manifest['source_object_mesh']),
                task_input_mesh_sha256=_sha(manifest['task_object_mesh']))


def validate_prepared_box_task(source_manifest, task_manifest):
    """Check an already prepared view before it is copied or its manifest is written."""
    binding = source_manifest.get('object_relative_raw_binding', {})
    if (source_manifest.get('object_relative_box_contract') != RAW_BOX_KIND
            or binding.get('schema') != RAW_BINDING_SCHEMA or binding.get('accepted') is not True):
        raise ValueError('Prepared raw box source lacks a verified source/task binding; prepare from original raw evidence')
    for candidate in (source_manifest, task_manifest):
        if _box_task_geometry(candidate) != binding['task_geometry']:
            raise ValueError('Prepared raw box task geometry changed; prepare a fresh task contract from the original source')
        if candidate.get('hoi_nav_interaction_type') != binding['interaction_type']:
            raise ValueError('Prepared raw box interaction type changed')
        if candidate.get('task_hand_pose_policy') != 'object_relative_pose_v2':
            raise ValueError('Prepared raw box contact policy changed')
        if _json_sha(candidate.get('object_relative_contacts')) != binding['contacts_sha256']:
            raise ValueError('Frozen raw contact dictionary changed after preparation')
    return binding


def _joint_names(source):
    with np.load(source.parent / 'fit_errors.npz', allow_pickle=False) as data:
        names = np.asarray(data['joint_names']).astype(str)
    if names.shape != (52,):
        raise ValueError('Original fitted source must declare 52 body/finger joints')
    return [*names[:22], 'jaw', 'left_eye_smplhf', 'right_eye_smplhf', *names[22:]]


def _verify_source_binding(manifest, source, model):
    """Read only the immutable original source; never reinterpret a derived display replay."""
    from moveanyx.contact.box_source_contact import validate_timing, validate_fitted_identity, map_patch_to_box
    from moveanyx.contact.contact_residual import contact_residual_m
    from moveanyx.contact.material_surface import mesh_hash
    binding = manifest['object_relative_raw_binding']
    original = Path(binding['original_source_replay']).resolve()
    original_manifest = json.loads((original / 'g1_replay.json').read_text(encoding='utf-8'))
    if original_manifest.get('task_object_scale_from_source') is not None or original_manifest.get('object_relative_box_contract'):
        raise ValueError('Frozen original source path now names a prepared task view')
    if _source_manifest_sha(original_manifest) != binding['original_manifest_sha256']:
        raise ValueError('Original source manifest identity changed')
    if _sha(model) != binding['model_sha256']:
        raise ValueError('Original SMPL-X model identity changed')
    for name, expected in binding['original_inputs'].items():
        path = original.parent / name if name in ('fit_errors.npz', 'contact_candidates.npz', 'smplx_fitted.npz') else original / name
        if _sha(path) != expected:
            raise ValueError('Original raw/fitted input identity changed: ' + name)
    for name in ('frames', 'fps', 'source_frame_indices', 'source_time_seconds', 'hoi_nav_phases'):
        if manifest.get(name) != original_manifest.get(name):
            raise ValueError('Prepared replay differs from frozen original timeline: ' + name)
    with np.load(original.parent / 'contact_candidates.npz', allow_pickle=False) as data:
        weights, _ = validate_timing(original_manifest, data['flags'], data['time_seconds'],
            phases=manifest['hoi_nav_phases'], contact_weights=manifest['interaction_contact_weights'])
    rig = source / manifest['ground_contact_rig_file']
    if _sha(rig) != binding['original_rig_sha256'] or manifest['original_human_pose_sha256'] != binding['original_rig_sha256']:
        raise ValueError('Prepared view no longer carries the unchanged original human rig')
    with np.load(original.parent / 'fit_errors.npz', allow_pickle=False) as data, np.load(rig, allow_pickle=False) as frozen:
        validate_fitted_identity(data['fitted_positions'], frozen['positions'])
    mesh = next(item for item in original_manifest['target_meshes'] if item.get('role') == 'source_object')
    vertices = np.asarray(mesh['vertices'], float) * [.01, -.01, .01]
    faces = np.asarray(mesh['triangles'], int).reshape(-1, 3)[:, [0, 2, 1]]
    source_mesh_sha = mesh_hash(vertices, faces)
    required = {side for col, side in enumerate(('left', 'right')) if np.any(weights[:, col] >= .99)}
    if required != set(manifest['object_relative_contacts']) or not required:
        raise ValueError('Frozen contacts omit an observed hand or invent an unobserved hand')
    bounds = binding['task_geometry']['roles']['target_object']
    for side, contact in manifest['object_relative_contacts'].items():
        patch = dict(contact['source_surface_provenance'])
        digest = patch.pop('source_patch_sha256')
        if digest != _json_sha(patch) or digest != binding['source_patch_sha256'][side]:
            raise ValueError('Frozen original raw patch identity changed')
        identity = patch['source_identity']
        if (Path(identity['source_replay']).resolve() != original
                or identity['source_object_mesh_sha256'] != source_mesh_sha
                or identity['raw_evidence_sha256'] != binding['original_inputs']['fit_errors.npz']
                or identity['contact_evidence_sha256'] != binding['original_inputs']['contact_candidates.npz']
                or identity['object_transforms_sha256'] != binding['original_inputs']['g1_transforms.bin']):
            raise ValueError('Frozen patch does not belong to the original raw source')
        frame = int(contact['source_calibration_frame'])
        col = 0 if side == 'left' else 1
        if (frame != patch['source_calibration_frame'] or not 0 <= frame < len(weights)
                or weights[frame, col] < .99 or contact['rotation_mode'] != 'rigid'):
            raise ValueError('Invalid per-hand raw box calibration frame or rotation mode')
        restored_patch = dict(patch, source_patch_sha256=digest)
        mapping = map_patch_to_box(restored_patch, bounds['lower_m'], bounds['upper_m'])
        if _json_sha(mapping) != _json_sha(contact['target_box_mapping']):
            raise ValueError('Task mapping no longer resolves the frozen raw patch')
        material = contact['target_material_provenance']
        if (material['original_rig_sha256'] != binding['original_rig_sha256']
                or material['fitted_vertices_sha256'] != binding['original_inputs']['source_vertices.bin']
                or int(material['material_vertex']) != int(contact['source_material_vertex'])):
            raise ValueError('Frozen target material identity changed')
        residual = contact_residual_m(contact, np.eye(3)[int(contact['face_axis'])] * int(contact['face_sign']))
        if not np.array_equal(residual, material['target_contact_residual_m']):
            raise ValueError('Task contact residual and material provenance differ')
    return original, rig


def _prepare_raw_box_contract(source, task_root, model):
    import shutil
    from moveanyx.contact.box_source_contact import calibrate_source_box_contacts
    source, task_root, model = Path(source).resolve(), Path(task_root).resolve(), Path(model).resolve()
    file = task_root / 'g1_replay.json'
    manifest = json.loads(file.read_text(encoding='utf-8'))
    source_manifest = json.loads((source / 'g1_replay.json').read_text(encoding='utf-8'))
    if source_manifest.get('object_relative_box_contract') == RAW_BOX_KIND:
        binding = validate_prepared_box_task(source_manifest, manifest)
        original, rig = _verify_source_binding(source_manifest, source, model)
        destination = task_root / 'ground_contact_rig.npz'
        if destination.exists():
            if _sha(destination) != binding['original_rig_sha256']:
                raise ValueError('Runtime task rig differs from frozen original rig')
        else:
            shutil.copy2(rig, destination)
        # Preserve every original source/material/timing field, including complete residuals.
        for name in ('object_relative_raw_binding', 'object_relative_contacts', 'object_relative_box_contract',
                     'object_relative_calibration_revision', 'interaction_contact_weights', 'interaction_contact_provenance',
                     'object_relative_joint_names', 'object_relative_body_warp', 'original_human_pose_required',
                     'original_human_pose_sha256', 'ground_contact_rig_file'):
            manifest[name] = source_manifest[name]
        manifest['object_relative_source_replay'] = str(original)
        manifest['ground_contact_source_replay'] = str(original)
    else:
        if source_manifest.get('task_object_scale_from_source') is not None or source_manifest.get('object_relative_box_contract'):
            raise ValueError('New raw box contract requires original raw evidence, not a derived/legacy prepared view')
        geometry = _box_task_geometry(manifest)
        rig = task_root / 'ground_contact_rig.npz'
        if rig.exists():
            raise ValueError('New source preparation requires a fresh rig output; preserve partial output for inspection')
        prepare_smplx_rig(source, model, rig)
        bounds = geometry['roles']['target_object']
        contract = calibrate_source_box_contacts(source, rig, bounds['lower_m'], bounds['upper_m'], phases=manifest['hoi_nav_phases'])
        if not contract['accepted']:
            (task_root / 'raw_contact_rejected.json').write_text(json.dumps(contract, indent=2, allow_nan=False), encoding='utf-8')
            raise ValueError('Original raw box contact failed the bounded hand-surface gate; no legacy fallback')
        inputs = {name: _sha(source.parent / name) for name in ('fit_errors.npz', 'contact_candidates.npz', 'smplx_fitted.npz')}
        inputs.update({name: _sha(source / name) for name in ('g1_transforms.bin', 'source_vertices.bin')})
        binding = dict(schema=RAW_BINDING_SCHEMA, accepted=True, original_source_replay=str(source),
            original_manifest_sha256=_source_manifest_sha(source_manifest), original_inputs=inputs,
            model_sha256=_sha(model), original_rig_sha256=_sha(rig), task_geometry=geometry,
            interaction_type=manifest['hoi_nav_interaction_type'],
            source_patch_sha256={side: c['source_surface_provenance']['source_patch_sha256'] for side, c in contract['object_relative_contacts'].items()},
            contacts_sha256=_json_sha(contract['object_relative_contacts']))
        manifest.update(object_relative_raw_binding=binding, object_relative_box_contract=RAW_BOX_KIND,
            object_relative_calibration_revision=contract['calibration_revision'], object_relative_contacts=contract['object_relative_contacts'],
            interaction_contact_weights=contract['interaction_contact_weights'], interaction_contact_provenance=contract['interaction_contact_provenance'],
            ground_contact_rig_file='ground_contact_rig.npz', original_human_pose_required=True,
            original_human_pose_sha256=binding['original_rig_sha256'], object_relative_source_replay=str(source),
            ground_contact_source_replay=str(source), object_relative_body_warp='shared_horizontal_object_frame',
            object_relative_joint_names=_joint_names(source))
        _verify_source_binding(manifest, task_root, model)
    file.write_text(json.dumps(manifest, separators=(',', ':'), allow_nan=False), encoding='utf-8')
    return manifest


def prepare_object_relative_contract(source, task_root, model):
    manifest = json.loads((Path(task_root) / 'g1_replay.json').read_text(encoding='utf-8'))
    if manifest.get('hoi_nav_interaction_type') in {'push', 'pull'}:
        if manifest.get('object_relative_surface_kind') == 'triangle_material_v1':
            raise ValueError('Box source preparation cannot silently replace a declared triangle contract')
        return _prepare_raw_box_contract(source, task_root, model)
    if manifest.get('object_relative_box_contract') == RAW_BOX_KIND:
        raise ValueError('Raw box v2 is not an arbitrary-mesh triangle contract')
    return _prepare_legacy_contract(source, task_root, model)


def bind_named_object_relative_contract(named, prepared, role):
    """Carry the validated source observations onto the named task prop."""
    from copy import deepcopy
    from moveanyx.contact.material_surface import mesh_hash
    from moveanyx.replay.tracks import replay_object_indices

    matches = [named["target_meshes"][i] for i in replay_object_indices(named)
               if named["target_meshes"][i].get("role") == role]
    if len(matches) != 1:
        raise ValueError(f"Named material contact requires one object with role {role!r}")
    if named["frames"] != prepared["frames"] or not np.isclose(named["fps"], prepared["fps"]):
        raise ValueError("Named and source contact observations have different time bases")
    for key in ("hoi_nav_phases", "interaction_contact_weights", "interaction_contact_provenance",
                "object_relative_contacts", "object_relative_source_replay", "object_relative_body_warp",
                "original_human_pose_required", "original_human_pose_sha256", "ground_contact_rig_file",
                "object_relative_box_contract", "object_relative_raw_binding", "object_relative_calibration_revision",
                "object_relative_surface_kind", "source_object_mesh"):
        if key in prepared:
            named[key] = deepcopy(prepared[key])
        else:
            named.pop(key, None)
    if named.get("object_relative_surface_kind") == "triangle_material_v1":
        from moveanyx.contact.object_relative_surface import surface_map
        surface = surface_map(named, role)
        for contract in named["object_relative_contacts"].values():
            accepted = set(contract.get("target_mesh_sha256_by_role", {}).values())
            accepted.add(contract["target_mesh_sha256"])
            if surface.target_sha256 not in accepted:
                raise ValueError("Named contact prop differs from the calibrated task surface")
            contract.setdefault("target_mesh_sha256_by_role", {})[role] = surface.target_sha256
            surface.resolve(contract)
    elif named.get("object_relative_box_contract") == RAW_BOX_KIND:
        mesh = matches[0]
        target_hash = mesh_hash(np.asarray(mesh["vertices"]) * [.01, -.01, .01],
                                np.asarray(mesh["triangles"]).reshape(-1, 3)[:, [0, 2, 1]])
        accepted = prepared["object_relative_raw_binding"]["task_geometry"]["roles"]
        if target_hash not in {item["mesh_sha256"] for item in accepted.values()}:
            raise ValueError("Named contact prop differs from the calibrated task box")
