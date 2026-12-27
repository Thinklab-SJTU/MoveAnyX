"""Export a fitted SMPL-X/contact-optimized G1 pair as an engine replay.

This is the authoritative MoveAnyX exporter used by the default HiPHI
HoiNav pipeline.  It intentionally lives in the framework rather than a demo
script because the replay coordinate contract is shared by every backend.
"""
import json
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from moveanyx.retarget.hiphi.hiphi_validation import analyze_model, save_diagnostics

SOURCE_OFFSET=np.array([0.,-300.,0.]); TARGET_OFFSET=np.array([0.,300.,0.])
B = np.diag([1., -1., 1.])
CAMERA_MOUNT_NAMES = (
    'smplx:first_person', 'smplx:third_person',
    'g1:first_person', 'g1:third_person',
)


def yaw_only_quaternion(rotation_matrix):
    """Keep a mount's heading while stabilizing its horizon in UE coordinates."""
    matrix = np.asarray(rotation_matrix, dtype=float)
    forward = matrix[..., :, 0].copy()
    forward[..., 2] = 0.0
    norm = np.linalg.norm(forward, axis=-1, keepdims=True)
    fallback = np.zeros_like(forward)
    fallback[..., 0] = 1.0
    forward = np.where(norm > 1e-8, forward / np.maximum(norm, 1e-8), fallback)
    right = np.stack(
        (-forward[..., 1], forward[..., 0], np.zeros_like(forward[..., 0])),
        axis=-1,
    )
    up = np.zeros_like(forward)
    up[..., 2] = 1.0
    return Rotation.from_matrix(np.stack((forward, right, up), axis=-1)).as_quat()


def ue_points(points):
    value = np.asarray(points, dtype=float)
    if not np.isfinite(value).all() or value.shape[-1] != 3:
        raise ValueError("Invalid points")
    return (value @ B * 100).astype("<f4")


def ue_rotation(matrix):
    value = np.asarray(matrix, dtype=float)
    if not np.isfinite(value).all() or value.shape[-2:] != (3, 3):
        raise ValueError("Invalid rotation")
    return B @ value @ B


def ue_faces(faces):
    return np.asarray(faces, dtype=np.int32)[:, [0, 2, 1]]


def model_joint_order(model):
    import mujoco as mj
    supported = (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE))
    ids = sorted(
        [index for index in range(model.njnt) if int(model.jnt_type[index]) in supported],
        key=lambda index: int(model.jnt_qposadr[index]),
    )
    records = sorted(
        [(mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, index),
          int(model.jnt_qposadr[index])) for index in ids],
        key=lambda item: item[1],
    )
    if [address for _, address in records] != list(range(7, 36)):
        raise ValueError("Unexpected G1 qpos ordering")
    names = [name for name, _ in records]
    if len(set(names)) != 29 or any(not name for name in names):
        raise ValueError("Missing or duplicate G1 joint names")
    return ids, names


def validate_trajectory(qpos, ranges, frames):
    value = np.asarray(qpos)
    if value.shape != (frames, 7 + len(ranges)):
        return dict(shape=False, finite=False, unit_quaternions=False, joint_limits=False)
    return dict(
        shape=True,
        finite=bool(np.isfinite(value).all()),
        unit_quaternions=bool(np.allclose(np.linalg.norm(value[:, 3:7], axis=1), 1, atol=1e-4)),
        joint_limits=bool(((value[:, 7:] >= ranges[:, 0] - 1e-4) &
                           (value[:, 7:] <= ranges[:, 1] + 1e-4)).all()),
    )


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def urdf_joint_ranges(path,names):
    """Return limits from the same URDF used by the contact optimizer."""
    joints={joint.attrib.get('name'):joint for joint in ET.parse(path).getroot().findall('joint')}
    ranges=[]
    for name in names:
        joint=joints.get(name)
        limit=None if joint is None else joint.find('limit')
        if limit is None or 'lower' not in limit.attrib or 'upper' not in limit.attrib:
            raise ValueError('Missing solver URDF joint limit: '+name)
        ranges.append([float(limit.attrib['lower']),float(limit.attrib['upper'])])
    result=np.asarray(ranges,dtype=float)
    if result.shape!=(len(names),2) or not np.isfinite(result).all() or np.any(result[:,0]>=result[:,1]):
        raise ValueError('Invalid solver URDF joint ranges')
    return result


def convex_surface_planes(vertices,faces):
    """Precompute the exporter閳ユ獨 existing oriented triangle planes once."""
    vertices=np.asarray(vertices,dtype=float)
    tri=vertices[np.asarray(faces,dtype=int)]
    normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    normal/=np.linalg.norm(normal,axis=1)[:,None]
    inward=np.sum(normal*(tri[:,0]-vertices.mean(axis=0)),axis=1)<0
    normal[inward]*=-1
    planes=np.column_stack((normal,-np.sum(normal*tri[:,0],axis=1)))
    # Test original faces facing each coordinate direction first. Plane order
    # cannot change the maximum signed distance defining this diagnostic.
    seed=np.unique(np.r_[np.argmax(normal,axis=0),np.argmin(normal,axis=0)])
    return planes[np.r_[seed,np.setdiff1d(np.arange(len(planes)),seed,assume_unique=True)]]


def convex_penetration(points,planes):
    """Return each point's depth inside a convex mesh from cached hull planes."""
    points=np.asarray(points,dtype=float)
    if not np.isfinite(planes).all():
        signed=points@planes[:,:3].T+planes[:,3]
        return np.maximum(0.,-signed.max(axis=1))
    maximum=np.full(len(points),-np.inf)
    active=np.arange(len(points))
    # A single nonnegative original plane proves zero interior depth. Stop
    # processing that point; interior points still see every original plane.
    for start,end in [(0,min(6,len(planes)))]+[(i,min(i+512,len(planes))) for i in range(6,len(planes),512)]:
        if not len(active):break
        block=planes[start:end]
        signed=points[active]@block[:,:3].T+block[:,3]
        maximum[active]=np.maximum(maximum[active],signed.max(axis=1))
        active=active[maximum[active]<0.]
    return np.maximum(0.,-maximum)


def ordered_qpos(md,names):
    actual=list(md['dof_names'])
    if len(set(actual))!=len(actual) or set(actual)!=set(names): raise ValueError('G1 joint order mismatch')
    q=np.column_stack([md['root_pos'],md['root_rot'],np.asarray(md['dof_pos'])[:,[actual.index(n) for n in names]]])
    if not np.isfinite(q).all(): raise ValueError('Invalid robot motion')
    return q


def object_poses(pos,quat,source=False):
    result=np.column_stack([ue_points(pos),Rotation.from_matrix(ue_rotation(Rotation.from_quat(quat).as_matrix())).as_quat()]).astype('<f4')
    if source: result[:,:3]+=SOURCE_OFFSET-TARGET_OFFSET
    return result


def source_camera_mounts(root, body, count):
    """Return camera-aligned head and pelvis transforms for fitted SMPL-X."""
    import torch
    from smplx.joint_names import JOINT_NAMES

    parameters = dict(np.load(Path(root) / 'smplx_fitted.npz'))
    with torch.no_grad():
        out = body(
            betas=torch.tensor(parameters['betas']).reshape(1, -1),
            global_orient=torch.tensor(parameters['root_orient']),
            body_pose=torch.tensor(parameters['pose_body']),
            transl=torch.tensor(parameters['trans']),
            left_hand_pose=torch.tensor(parameters['left_hand_pose']),
            right_hand_pose=torch.tensor(parameters['right_hand_pose']),
            jaw_pose=torch.zeros(count, 3), leye_pose=torch.zeros(count, 3),
            reye_pose=torch.zeros(count, 3),
            expression=torch.zeros(count, body.num_expression_coeffs),
            return_full_pose=True,
        )
    joints = out.joints.numpy()
    index = {name: JOINT_NAMES.index(name) for name in (
        'pelvis', 'spine3', 'head', 'left_eye_smplhf',
        'right_eye_smplhf', 'nose',
    )}
    pelvis = joints[:, index['pelvis']]
    head = joints[:, index['head']]
    eyes = 0.5 * (
        joints[:, index['left_eye_smplhf']]
        + joints[:, index['right_eye_smplhf']]
    )
    nose = joints[:, index['nose']]
    up = head - pelvis
    up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-8)
    forward = nose - eyes
    forward -= np.sum(forward * up, axis=1, keepdims=True) * up
    forward /= np.maximum(np.linalg.norm(forward, axis=1, keepdims=True), 1e-8)
    right = np.cross(up, forward)
    right /= np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-8)
    forward = np.cross(right, up)
    basis = np.stack((forward, right, up), axis=-1)
    ue_basis = ue_rotation(basis)
    quaternions = Rotation.from_matrix(ue_basis).as_quat()
    result = np.empty((count, 2, 7), dtype='<f4')
    result[:, 0, :3] = ue_points(eyes) + SOURCE_OFFSET
    result[:, 1, :3] = ue_points(pelvis) + SOURCE_OFFSET
    result[:, 0, 3:] = quaternions
    result[:, 1, 3:] = yaw_only_quaternion(ue_basis)
    return result


def export_replays(root,report,body,mesh,baseline,projected,op,oq,vertices,faces,object_id=None):
    import mujoco as mj
    if object_id is None:
        object_id = str(report['metadata']['objects'][0]['object_id'])
    from hoi_retarget.gmr.params import ROBOT_XML_DICT,ROBOT_URDF_DICT
    model=mj.MjModel.from_xml_path(str(ROBOT_XML_DICT['unitree_g1'])); ids,names=model_joint_order(model)
    diagnostic_ranges=model.jnt_range[ids].copy()
    ranges=urdf_joint_ranges(ROBOT_URDF_DICT['unitree_g1'],names)
    count=len(mesh); data=mj.MjData(model)
    differing=np.where(np.max(np.abs(ranges-diagnostic_ranges),axis=1)>1e-8)[0]
    report['joint_limit_authority']='contact solver URDF'
    report['diagnostic_xml_joint_limit_mismatches']=[dict(
        joint=names[i],solver_urdf=ranges[i].tolist(),diagnostic_xml=diagnostic_ranges[i].tolist())
        for i in differing]
    geoms=[i for i in range(model.ngeom) if int(model.geom_type[i])==int(mj.mjtGeom.mjGEOM_MESH) and int(model.geom_group[i])==1]
    meshes=[]
    for g in geoms:
        mid=int(model.geom_dataid[g]); va=int(model.mesh_vertadr[mid]); vn=int(model.mesh_vertnum[mid]); fa=int(model.mesh_faceadr[mid]); fn=int(model.mesh_facenum[mid])
        meshes.append(dict(name=mj.mj_id2name(model,mj.mjtObj.mjOBJ_GEOM,g) or str(g),role='g1',vertices=ue_points(model.mesh_vert[va:va+vn]).tolist(),triangles=ue_faces(model.mesh_face[fa:fa+fn]).ravel().tolist()))
    source_mounts = source_camera_mounts(root, body, count)
    head_body = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, 'd435_link')
    if head_body < 0:
        head_body = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, 'head_mocap')
    if head_body < 0:
        head_body = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, 'head_link')
    torso_body = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, 'torso_link')
    if head_body < 0 or torso_body < 0:
        raise ValueError('G1 model is missing d435/head or torso camera mount bodies')
    quality={}
    penetration_planes=convex_surface_planes(vertices*report['object_scale'],faces)
    for stage,md in [('kinematic',baseline),('contact',projected)]:
        output=root/stage; output.mkdir(exist_ok=True)
        q=ordered_qpos(md,names); checks=validate_trajectory(q,ranges,count)
        if not all(checks.values()): raise ValueError(f'{stage}: {checks}')
        np.savez_compressed(output/'g1_trajectory.npz',qpos=q,dof_names=names,joint_ranges=ranges,fps=30.)
        diag=save_diagnostics(output,stage,analyze_model(model,q,30.),30.)
        # Both stages must share the exact fixed object trajectory.
        if not np.allclose(md['object_pos'],baseline['object_pos'],atol=1e-7) or not np.allclose(md['object_rot'],baseline['object_rot'],atol=1e-7):
            raise ValueError('Contact projection changed fixed object reference')
        stage_meshes=list(meshes)+[
            dict(name='source_'+object_id,role='source_object',vertices=ue_points(vertices).tolist(),triangles=ue_faces(faces).ravel().tolist()),
            dict(name='target_'+object_id,role='target_object',vertices=ue_points(vertices*report['object_scale']).tolist(),triangles=ue_faces(faces).ravel().tolist())]
        transforms=np.empty((count,len(stage_meshes),7),dtype='<f4')
        camera_mounts = np.empty((count, len(CAMERA_MOUNT_NAMES), 7), dtype='<f4')
        camera_mounts[:, :2] = source_mounts
        contact_error=np.zeros((count,2))
        hand_penetration=np.zeros((count,2))
        flags=np.asarray(baseline['per_link_contact_flags'],dtype=bool)
        targets=np.asarray(baseline['fixed_contact_points_per_frame_in_object_frame'])
        objr=Rotation.from_quat(np.asarray(md['object_rot'])[:,[1,2,3,0]]).as_matrix()
        for i in range(count):
            data.qpos[:]=q[i]; mj.mj_forward(model,data)
            for j,g in enumerate(geoms):
                transforms[i,j,:3]=ue_points(data.geom_xpos[g]); transforms[i,j,3:]=Rotation.from_matrix(ue_rotation(data.geom_xmat[g].reshape(3,3))).as_quat()
            for j,link in enumerate(baseline['contact_link_names']):
                bid=mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,link)
                if bid<0: raise ValueError('Missing contact body '+link)
                goal=objr[i]@targets[i,j]+md['object_pos'][i]
                contact_error[i,j]=np.linalg.norm(data.xpos[bid]-goal) if flags[i,j] else 0
                side='left' if j==0 else 'right'
                hand_body=mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,side+'_wrist_yaw_link')
                hand_geoms=[g for g in geoms if int(model.geom_bodyid[g])==hand_body]
                if not hand_geoms: raise ValueError('Missing true hand mesh: '+side)
                for g in hand_geoms:
                    mid=int(model.geom_dataid[g]); va=int(model.mesh_vertadr[mid]); vn=int(model.mesh_vertnum[mid])
                    world=model.mesh_vert[va:va+vn]@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
                    local=(world-md['object_pos'][i])@objr[i]
                    hand_penetration[i,j]=max(hand_penetration[i,j],float(convex_penetration(local,penetration_planes).max()))
            for mount_index, body_id in ((2, head_body), (3, torso_body)):
                camera_mounts[i, mount_index, :3] = ue_points(data.xpos[body_id]) + TARGET_OFFSET
                ue_basis = ue_rotation(data.xmat[body_id].reshape(3, 3))
                camera_mounts[i, mount_index, 3:] = (
                    yaw_only_quaternion(ue_basis) if mount_index == 3
                    else Rotation.from_matrix(ue_basis).as_quat()
                )
        transforms[:,-2]=object_poses(op,oq,source=True)
        transforms[:,-1]=object_poses(np.asarray(md['object_pos']),np.asarray(md['object_rot'])[:,[1,2,3,0]])
        # Work-log cleanup can remove generated directories while a long
        # contact solve is still running. Recreate the destination immediately
        # before the potentially expensive export writes, not only at loop entry.
        output.mkdir(parents=True, exist_ok=True)
        transforms.tofile(output/'g1_transforms.bin')
        source_file=output/'source_vertices.bin'
        shared_source=root/'kinematic/source_vertices.bin'
        if stage=='contact' and shared_source.exists() and not source_file.exists():
            # Both stages display the identical frozen source body. Share its
            # immutable bytes instead of storing another hundreds-of-MB copy.
            import os,shutil
            try: os.link(shared_source,source_file)
            except OSError: shutil.copyfile(shared_source,source_file)
        else:
            ue_points(mesh).tofile(source_file)
        camera_mounts.tofile(output/'camera_mounts.bin')
        rootpos=(ue_points(np.asarray(baseline['root_pos']))+ue_points(np.asarray(report['source_roots'])))/2
        manifest=dict(version=1,frames=count,fps=30.,source_vertices=mesh.shape[1],source_triangles=ue_faces(body.faces).ravel().tolist(),
                      target_meshes=stage_meshes,root_centres=rootpos.tolist(),source_offset_cm=SOURCE_OFFSET.tolist(),target_offset_cm=TARGET_OFFSET.tolist(),
                      source_time_seconds=report['source_time_seconds'],source_frame_indices=(np.asarray(report['source_time_seconds'])*report['source_fps']).tolist(),
                      object_part_indices=[len(geoms),len(geoms)+1],object_scale=report['object_scale'],source_floor_shift_m=0.,
                      camera_mounts=list(CAMERA_MOUNT_NAMES),camera_mounts_file='camera_mounts.bin')
        (output/'g1_replay.json').write_text(json.dumps(manifest,separators=(',',':')))
        probes=[0,mesh.shape[1]//2,mesh.shape[1]-1]
        np.savez_compressed(output/'readback_expected.npz',source_probes=ue_points(mesh[:,probes])+SOURCE_OFFSET,target_poses=transforms,
                            source_original_frame_indices=manifest['source_frame_indices'],source_original_time_seconds=manifest['source_time_seconds'])
        conversion=dict(conversion_passed=True,frames=count,fps=30.,source_fps=report['source_fps'],motion_quality_passed=False,
                        object_part_indices=manifest['object_part_indices'],stage=stage,source_floor_shift_m=0.,object_scale=report['object_scale'],
                        artifact_sha256={n:sha256(output/n) for n in ('g1_replay.json','source_vertices.bin','g1_transforms.bin','g1_trajectory.npz','readback_expected.npz','camera_mounts.bin')})
        (output/'conversion.json').write_text(json.dumps(conversion,indent=2))
        np.savez_compressed(output/'contact_errors.npz',errors_m=contact_error,active=flags,hand_mesh_penetration_m=hand_penetration)
        selected=contact_error[flags]; quality[stage]=dict(mean_contact_error_m=(float(selected.mean()) if selected.size else None),p95_contact_error_m=(float(np.percentile(selected,95)) if selected.size else None),max_contact_error_m=(float(selected.max()) if selected.size else None),active_contact_samples=int(selected.size),hand_mesh_max_penetration_m=float(hand_penetration.max()),hand_mesh_penetration_over_2cm_frames=int((hand_penetration>.02).any(axis=1).sum()),foot_diagnostics=diag)
    report.update(conversion_passed=True,stage='exported',contact_metrics=quality,
                  hand_penetration_method='Maximum plane-based vertex depth on the MuJoCo retarget model wrist-child meshes',
                  hand_penetration_representation='Retarget proxy geometry. UE playback metrics require the imported skinned hand.',
                  contact_error_improved=(quality['contact']['mean_contact_error_m'] is not None and quality['kinematic']['mean_contact_error_m'] is not None and quality['contact']['mean_contact_error_m']<quality['kinematic']['mean_contact_error_m']))
