"""Live readback for fitted human surfaces; never fabricates robot joint states."""
import hashlib
import numpy as np


def human_snapshot(runtime, state, payload):
    from pxr import UsdGeom, Usd
    import omni.usd
    from moveanyx.backend.isaac.capture.camera_lens import read_calibration
    from moveanyx.calibration import camera_extrinsics
    from moveanyx.backend.isaac.scene_geometry import quaternion_matrix, triangles_intersect_box
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    matrix = np.asarray(cache.GetLocalToWorldTransform(state.mesh.GetPrim()), float)
    local = np.asarray(state.mesh.GetPointsAttr().Get(), dtype='<f4')
    world = (np.c_[local, np.ones(len(local))] @ matrix)[:, :3]
    expected = np.asarray(state.expected_local_points, dtype='<f4')
    color = np.asarray(state.mesh.GetDisplayColorPrimvar().Get(), dtype='<f4')
    st = UsdGeom.PrimvarsAPI(state.mesh).GetPrimvar('st')
    material_uv = np.asarray(st.Get(), dtype='<f4') if st else np.empty((0, 2), dtype='<f4')
    faces = np.asarray(state.mesh.GetFaceVertexIndicesAttr().Get(), int).reshape(-1, 3)
    layout_file = state.human_appearance_receipt['appearance']['surface_layout']
    with np.load(layout_file, allow_pickle=False) as data:
        dominant = data['dominant_joint']
    hands = {side: np.isin(dominant, [wrist] + list(range(first, first+15)))
             for side, wrist, first in [('left', 20, 25), ('right', 21, 40)]}
    hand_vertices = hands['left'] | hands['right']
    body_faces = faces[~hand_vertices[faces].any(axis=1)]
    feet = {}
    for side, ids in [('left', [7, 10]), ('right', [8, 11])]:
        points = world[np.isin(dominant, ids)]
        feet[side] = {'minimum_m':points.min(axis=0).tolist(), 'maximum_m':points.max(axis=0).tolist()}
    objects = []; tests = []; proximity = {};object_appearance=None
    for i, obj in state.objects.items():
        mat = cache.GetLocalToWorldTransform(obj.mesh.GetPrim())
        pos = np.asarray(mat.ExtractTranslation(), float)
        quat = mat.ExtractRotationQuat(); rot = np.r_[quat.GetReal(), np.asarray(quat.GetImaginary())]
        vertices = np.asarray(obj.mesh.GetPointsAttr().Get(), float)
        lower, upper = vertices.min(axis=0), vertices.max(axis=0)
        in_object = (world-pos) @ quaternion_matrix(rot)
        role = state.sampler.manifest['target_meshes'][i]['role']
        objects.append({'role':role, 'position_m':pos.tolist(), 'orientation_wxyz':rot.tolist(),
                        'local_minimum_m':lower.tolist(), 'local_maximum_m':upper.tolist()})
        if getattr(state,'object_appearance_receipt',None) is not None:
            from moveanyx.backend.isaac.object_appearance import appearance_readback
            object_appearance=appearance_readback(omni.usd.get_context().get_stage(),str(obj.mesh.GetPath()))
        tolerance = float(payload.get('penetration_tolerance_m', .01))
        hits = triangles_intersect_box(in_object[body_faces], lower+tolerance, upper-tolerance)
        tests.append({'role':role, 'nonhand_triangles_in_shrunken_object_aabb':int(hits.sum()),
                      'triangles_tested':len(hits), 'tolerance_m':tolerance,
                      'method':'triangle versus oriented object bounding box; conservative mesh proxy'})
        for side, mask in hands.items():
            p = in_object[mask]
            gap = np.linalg.norm(np.maximum(np.maximum(lower-p, p-upper), 0), axis=1)
            proximity[side] = {'surface_gap_m':float(gap.min()),
                'deepest_vertex_m':max(0., float(np.minimum(p-lower, upper-p).min(axis=1).max()))}
    sensors = []
    views = {sensor_id:(view, pose) for sensor_id, view, pose in state.mounts}
    for sensor_id, sensor in runtime.sensors.items():
        position, orientation = sensor.camera.get_world_pose(camera_axes='world')
        a, b = camera_extrinsics(position, orientation)
        calibration = read_calibration(sensor.camera)
        view, pose = views.get(sensor_id, ('fixed', {}))
        sensors.append({'name':sensor.config['name'], 'view':view,
            'position_m':np.asarray(position).tolist(), 'orientation_wxyz':np.asarray(orientation).tolist(),
            'calibration':calibration, 'intrinsics':calibration['K'],
            'T_world_camera_opencv':a.tolist(), 'T_camera_opencv_world':b.tolist(),
            'mount_relative_pose_public':pose})
    return {'source':'isaac_live_smplx_surface', 'representation':'smplx_vertex_mesh',
        'physics_frame':int(runtime.world.current_time_step_index),
        'simulation_time_seconds':float(runtime.world.current_time),
        'maximum_local_vertex_error_m':float(np.abs(local-expected).max()),
        'local_vertices_sha256':hashlib.sha256(local.tobytes()).hexdigest(),
        'expected_local_vertices_sha256':hashlib.sha256(expected.tobytes()).hexdigest(),
        'world_vertices_sha256':hashlib.sha256(world.astype('<f4').tobytes()).hexdigest(),
        'T_world_mesh_row_vectors':matrix.tolist(),
        'body_minimum_m':world.min(axis=0).tolist(), 'body_maximum_m':world.max(axis=0).tolist(),
        'object_appearance':object_appearance,
        'feet':feet, 'objects':objects, 'hand_object_proximity':proximity,
        'body_object_proxy_tests':tests, 'sensors':sensors,
        'vertex_color_sha256':hashlib.sha256(color.tobytes()).hexdigest(),
        'uv_sha256':hashlib.sha256(material_uv.tobytes()).hexdigest()}
