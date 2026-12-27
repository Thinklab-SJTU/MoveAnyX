"""Read-only live geometry/pose probes for dataset gates, imported inside Kit."""
from __future__ import annotations

import itertools
import numpy as np


def corners(minimum, maximum):
    return np.asarray(list(itertools.product(*zip(minimum, maximum))), dtype=float)


def world_corners(local, position, orientation):
    from moveanyx.backend.isaac.conversion import normalize_wxyz
    w, x, y, z = normalize_wxyz(orientation)
    qvec = np.asarray((x, y, z))
    local = np.asarray(local, dtype=np.float64)
    return local + 2.0 * np.cross(qvec, np.cross(qvec, local) + w * local) + position


def _bound_hand_surfaces(replay):
    if not replay.named_articulation:
        return None
    binding = replay.manifest.get('articulation_contact') or {}
    lookup = {}
    for side, paths in binding.get('hand_mesh_prims', {}).items():
        if side not in ('left', 'right') or not isinstance(paths, list):
            raise ValueError('Expected left/right lists of rendered hand meshes')
        for path in paths:
            if path in lookup:
                raise ValueError(f'Rendered hand mesh bound more than once: {path}')
            lookup[path] = side
    return lookup


def _hand_side(surface, body, bound_surfaces):
    if bound_surfaces is not None:
        return bound_surfaces.get(surface)
    # The historic G1 dataset did not declare mesh bindings.
    if any(word in body.lower() for word in ('hand', 'wrist', 'finger', 'thumb', 'palm')):
        return 'left' if 'left' in body else 'right'
    return None


def scene_snapshot(runtime, payload):
    import omni.usd
    from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils
    stage = omni.usd.get_context().get_stage()
    env = stage.GetPrimAtPath('/World/Environment')
    if not env:
        raise ValueError('Collection requires a referenced USD environment')
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render,
                                                   UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide])
    boxes = []
    dynamic = []
    for prim in Usd.PrimRange(env, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get():
            dynamic.append(str(prim.GetPath()))
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if not bounds.IsEmpty():
            boxes.append({'path': str(prim.GetPath()), 'minimum_m': list(bounds.GetMin()),
                          'maximum_m': list(bounds.GetMax())})
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(runtime.world_name)
    from pathlib import Path
    input_files = sorted({str(Path(p).resolve()) for p in
                          [str(layer.realPath) for layer in layers] + list(assets)
                          if p and Path(p).is_file()})
    runtime._collection_shape_cache = {}
    return {'source': 'composed_usd_collision_geometry', 'boxes': boxes,
            'up_axis': str(UsdGeom.GetStageUpAxis(stage)),
            'meters_per_unit': UsdGeom.GetStageMetersPerUnit(stage),
            'enabled_environment_rigid_bodies': dynamic,
            'unresolved': list(unresolved), 'asset_count': len(assets),
            'input_files': input_files,
            'world': runtime.world_name}


def replay_snapshot(runtime, payload):
    import omni.usd
    from pxr import Usd, UsdGeom, UsdPhysics
    state = runtime._replay(payload)
    runtime._sync_kinematic_transforms()
    stage = omni.usd.get_context().get_stage()
    # Cache immutable geometry in the owning runtime, keyed by the actual replay UUID.
    caches = getattr(runtime, '_collection_shape_cache', None)
    if caches is None:
        caches = runtime._collection_shape_cache = {}
    include_contacts = payload.get('include_contact_diagnostics', True)
    if not isinstance(include_contacts, bool):
        raise ValueError('include_contact_diagnostics must be a boolean')
    cache_key = (state.identifier, include_contacts)
    specs = caches.get(cache_key)
    if specs is None:
        specs = []
        bound_surfaces = _bound_hand_surfaces(state.replay)
        root = stage.GetPrimAtPath(state.robot_state.prim_path)
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        xforms = UsdGeom.XformCache(Usd.TimeCode.Default())
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            imageable = UsdGeom.Imageable(prim)
            if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            if imageable.ComputePurpose() in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
                # Collision-only guide/proxy geometry is not rendered body geometry.
                continue
            body = prim.GetParent()
            while body and body != root and not body.HasAPI(UsdPhysics.RigidBodyAPI):
                body = body.GetParent()
            if not body or not body.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            bounds = cache.ComputeRelativeBound(prim, body).ComputeAlignedRange()
            if bounds.IsEmpty():
                continue
            surface = str(prim.GetPath().MakeRelativePath(root.GetPath()))
            spec = {'name': '/' + surface, 'hand_side': _hand_side(surface, body.GetName(), bound_surfaces),
                    'body': body.GetName(), 'body_path': str(body.GetPath()),
                    'local_corners': corners(bounds.GetMin(), bounds.GetMax())}
            if include_contacts:
                mesh = UsdGeom.Mesh(prim)
                points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
                relative = np.asarray(xforms.GetLocalToWorldTransform(prim) * xforms.GetLocalToWorldTransform(body).GetInverse())
                local_vertices = (np.c_[points, np.ones(len(points))] @ relative)[:, :3]
                counts = mesh.GetFaceVertexCountsAttr().Get()
                indices = mesh.GetFaceVertexIndicesAttr().Get()
                triangles = []
                offset = 0
                for count in counts:
                    face = indices[offset:offset+count]
                    triangles.extend((face[0],face[j],face[j+1]) for j in range(1,count-1))
                    offset += count
                spec.update(vertices=local_vertices, triangles=np.asarray(triangles, dtype=int))
            specs.append(spec)
        if not specs:
            raise RuntimeError('No live visual robot mesh geometry; required gate unavailable')
        caches[cache_key] = specs
    body_poses = {}
    boxes = []
    for spec in specs:
        name = spec['body_path']
        if name not in body_poses:
            body_poses[name] = runtime._live_body_pose(name)
        position, orientation = body_poses[name]
        points = world_corners(spec['local_corners'], position, orientation)
        boxes.append({'name': spec['name'], 'body': spec['body'],
                      'minimum_m': points.min(axis=0).tolist(), 'maximum_m': points.max(axis=0).tolist()})
    objects = []
    body_object_tests = []
    hand_proximity = {side:{'surface_gap_m':None,'deepest_vertex_m':0.} for side in ('left','right')}
    from moveanyx.backend.isaac.scene_geometry import quaternion_matrix, triangles_intersect_box
    contact_role = (state.replay.manifest.get('articulation_contact') or {}).get('object_role')
    for role, item in state.object_prims.items():
        if state.replay.named_articulation:
            prim = stage.GetPrimAtPath(item.prim_path)
            if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
        elif not role.startswith('target_object'):
            continue
        position, orientation = runtime._live_body_pose(item.prim_path)
        points = world_corners(corners(item.local_bounds_minimum, item.local_bounds_maximum), position, orientation)
        objects.append({'role': role, 'position_m': position.tolist(), 'orientation_wxyz': orientation.tolist(),
                        'minimum_m': points.min(axis=0).tolist(), 'maximum_m': points.max(axis=0).tolist()})
        if not include_contacts or (contact_role is not None and role != contact_role):
            continue
        for spec, box in zip(specs, boxes):
            side = spec['hand_side']
            overlap = np.minimum(box['maximum_m'], points.max(axis=0)) - np.maximum(box['minimum_m'], points.min(axis=0))
            if overlap.min() <= 0 and side is None:
                continue
            body_position, body_orientation = body_poses[spec['body_path']]
            world_vertices = spec['vertices'] @ quaternion_matrix(body_orientation).T + body_position
            local_vertices = (world_vertices-position) @ quaternion_matrix(orientation)
            if side is not None:
                distance = np.linalg.norm(np.maximum(np.maximum(item.local_bounds_minimum-local_vertices,
                                                                local_vertices-item.local_bounds_maximum),0),axis=1)
                gap = float(distance.min())
                old_gap = hand_proximity[side]['surface_gap_m']
                hand_proximity[side]['surface_gap_m'] = gap if old_gap is None else min(old_gap,gap)
                depth = float(np.minimum(local_vertices-item.local_bounds_minimum,
                                         item.local_bounds_maximum-local_vertices).min(axis=1).max())
                hand_proximity[side]['deepest_vertex_m'] = max(hand_proximity[side]['deepest_vertex_m'],depth)
                continue
            local_triangles = local_vertices[spec['triangles']]
            tolerance = float(payload.get('penetration_tolerance_m', .01))
            hits = triangles_intersect_box(local_triangles,
                         item.local_bounds_minimum+tolerance, item.local_bounds_maximum-tolerance)
            body_object_tests.append({'mesh':spec['name'], 'body':spec['body'],
                'broad_phase_overlap_m':float(overlap.min()),
                'triangles_inside_shrunken_object':int(hits.sum()), 'triangles_tested':len(hits),
                'tolerance_m':tolerance})
    position, orientation = state.robot_state.robot.get_world_pose()
    joints = np.asarray(state.robot_state.robot.get_joint_positions())[state.robot_state.robot_joint_indices]
    qpos = np.r_[position, orientation, joints]
    sensors = []
    for sensor_id, sensor_state in runtime.sensors.items():
        mount = state.sensor_mounts.get(sensor_id)
        camera = sensor_state.camera
        pos, rot = camera.get_world_pose(camera_axes='world')
        from moveanyx.backend.isaac.capture.camera_lens import read_calibration
        from moveanyx.calibration import camera_extrinsics
        calibration = read_calibration(camera)
        world_cv, cv_world = camera_extrinsics(pos, rot)
        sensors.append({'name': sensor_state.config['name'],
                        'view': mount.view if mount else 'fixed', 'position_m': np.asarray(pos).tolist(),
                        'orientation_wxyz': np.asarray(rot).tolist(),
                        'intrinsics': calibration['K'], 'calibration': calibration,
                        'T_world_camera_opencv': world_cv.tolist(),
                        'T_camera_opencv_world': cv_world.tolist(),
                        'mount_relative_pose_public': mount.offset if mount else {}})
    appearance = None
    if getattr(state, 'collection_appearance_receipt', None):
        from moveanyx.backend.isaac.object_appearance import appearance_readback
        role = state.collection_appearance_receipt['role']
        appearance = appearance_readback(stage, state.object_prims[role].prim_path)
    result = {'object_appearance': appearance, 'source': 'isaac_live_fabric_visual_mesh_bounds', 'robot_boxes': boxes,
            'qpos': qpos.tolist(), 'objects': objects, 'sensors': sensors,
            'physics_frame': int(runtime.world.current_time_step_index),
            'simulation_time_seconds': float(runtime.world.current_time),
            'links': {body_path.rsplit('/', 1)[-1]: np.r_[p, q].tolist()
                      for body_path, (p, q) in body_poses.items()}}
    if include_contacts:
        result.update(body_object_narrow_phase=body_object_tests, hand_object_proximity=hand_proximity)
    else:
        # Omitted diagnostics are unavailable, never zero-contact observations.
        result.update(contact_diagnostics_requested=False, contact_diagnostics_available=False)
    return result
