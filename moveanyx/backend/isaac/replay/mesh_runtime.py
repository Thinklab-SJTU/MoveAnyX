"""Kit-side deforming-mesh representation behind ordinary Backend commands.

This module owns no demo tasks. Animation queues and navigation requests come
from Humanoid; HoiNav samples come from the shared domain pipeline.
"""
from types import SimpleNamespace
import uuid
import numpy as np
from moveanyx.motion.articulation import _quaternion_yaw, _rotate_xy, _yaw_quaternion
from moveanyx.backend.isaac.conversion import inverse_wxyz, rotate_vector_wxyz, multiply_wxyz
from moveanyx.backend.isaac.replay.mesh_animation import MeshAnimationScheduler, sample_array
from moveanyx.backend.isaac.navigation import advance_reference_navigation, advance_walk_phase, plan_grid_route

def public_point(value):
    return dict(zip('XYZ', (np.asarray(value) * 100).tolist()))

def ue_rotate(points, yaw):
    c, s = (np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw)))
    return np.asarray(points) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])

class MeshRuntime:

    def __init__(self, owner):
        self.owner = owner
        self.actors = {}
        self.replays = {}
        self.mounts = {}

    def mesh(self, path, points, faces, color=(0.12, 0.48, 0.86)):
        import omni.usd
        from pxr import UsdGeom, Gf
        mesh = UsdGeom.Mesh.Define(omni.usd.get_context().get_stage(), path)
        mesh.CreateFaceVertexCountsAttr([3] * len(faces))
        mesh.CreateFaceVertexIndicesAttr(np.asarray(faces).ravel().tolist())
        mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateDisplayColorAttr([Gf.Vec3f(*map(float, color))])
        self.points(mesh, points)
        return mesh

    @staticmethod
    def points(mesh, points):
        from pxr import Vt, UsdGeom, Gf
        a = np.asarray(points, dtype=np.float32)
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(a))
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int).reshape(-1, 3)
        normal = np.cross(a[faces[:, 1]]-a[faces[:, 0]], a[faces[:, 2]]-a[faces[:, 0]])
        normals = np.zeros_like(a)
        for corner in range(3):
            np.add.at(normals, faces[:, corner], normal)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
        mesh.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        mesh.GetExtentAttr().Set([Gf.Vec3f(*map(float, a.min(axis=0))), Gf.Vec3f(*map(float, a.max(axis=0)))])

    def spawn(self, payload):
        config = payload['config']
        identifier = uuid.uuid4().hex
        scheduler = MeshAnimationScheduler(config['mesh_library'])
        initial = scheduler._clip(next(iter(scheduler.mesh_clips))).sample(0)
        path = '/World/SkinnedHumanoids/H' + identifier
        import omni.usd
        from pxr import UsdGeom
        transform = UsdGeom.Xform.Define(omni.usd.get_context().get_stage(), path)
        location = payload.get('location_m')
        position = np.array(location if location is not None else
                            payload.get('ground_location_m') or [0, 0, 0], dtype=float)
        orientation = np.asarray(payload.get('orientation_wxyz', [1, 0, 0, 0]), float)
        if location is None:
            local_up = rotate_vector_wxyz(inverse_wxyz(orientation), (0., 0., 1.))
            position[2] += config.get('ground_contact_clearance_cm', 0.) / 100. - (initial @ local_up).min()
        state = SimpleNamespace(identifier=identifier, name=config['name'], config=config, scheduler=scheduler, path=path, mesh=self.mesh(path + '/Body', initial, scheduler.faces), translation=transform.AddTranslateOp(), rotation=transform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble), position=position, orientation=orientation, anchor=position.copy(), spawn=position.copy(), anchor_yaw=0.0, key=None, nav=None, phase=0.0, ground=float(position[2]))
        self.actors[identifier] = state
        self.draw(state, initial)
        return dict(identifier=identifier, prim_path=path)

    def draw(self, state, points):
        from pxr import Gf
        state.translation.Set(Gf.Vec3d(*map(float, state.position)))
        q = state.orientation
        state.rotation.Set(Gf.Quatd(float(q[0]), Gf.Vec3d(*map(float, q[1:]))))
        self.points(state.mesh, points)

    @staticmethod
    def read_root(state):
        from pxr import UsdGeom, Usd
        matrix = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(state.mesh.GetPrim())
        return np.array(matrix.ExtractTranslation(), dtype=float)

    def animation_status(self, state):
        return dict(state.scheduler.status(), root_location=public_point(self.read_root(state)))

    def nav_status(self, state):
        nav = state.nav
        if nav is None:
            return dict(state='Idle', error='', destination=public_point(state.position), current_location=public_point(self.read_root(state)), remaining_distance=0, speed=0)
        remaining = float(np.linalg.norm(state.position[:2] - nav['destination'][:2]))
        return dict(state=nav['state'], error=nav.get('error', ''), destination=public_point(nav['destination']), current_location=public_point(self.read_root(state)), remaining_distance=remaining * 100, speed=nav['speed'] * 100, route_points=[public_point(x) for x in nav['route']], route_index=nav['index'], execution_mode='kinematic_replay', controller='reference_replay', locomotion_action='mesh:walk_forward')

    def navigate(self, state, payload):
        state.scheduler.stop()
        target = np.asarray(payload['destination_m'], float)
        target[2] = state.ground
        if payload['speed_m_s'] <= 0:
            raise ValueError('Navigation speed must be positive')
        config = state.config
        if config.get('navigation_planner') == 'direct':
            route = [state.position.copy(), target]
        else:
            route = plan_grid_route(state.position, target, self.owner._navigation_obstacles(), grid_resolution_m=config.get('navigation_grid_resolution_m', 0.2), agent_radius_m=config.get('navigation_agent_radius_m', 0.35), start_yaw_radians=_quaternion_yaw(state.orientation), heading_lead_m=config.get('navigation_heading_lead_m', 0.8))
        state.nav = dict(state='Moving', destination=target, route=route, index=1, speed=float(payload['speed_m_s']), radius=float(payload['acceptance_radius_m']))
        return self.nav_status(state)

    def tick(self, dt):
        for state in self.actors.values():
            if state.nav is not None and state.nav['state'] == 'Moving':
                nav = state.nav
                clip = state.scheduler._clip('walk_forward')
                step = advance_reference_navigation(state.position, _quaternion_yaw(state.orientation), nav['route'][nav['index']], speed_m_s=nav['speed'], acceptance_radius_m=nav['radius'] if nav['index'] == len(nav['route']) - 1 else 0.01, turn_rate_degrees_per_second=state.config.get('turn_rate_degrees_per_second', 180), delta_seconds=dt)
                distance = float(np.linalg.norm(step.position[:2] - state.position[:2]))
                state.position = step.position
                state.orientation = _yaw_quaternion(step.yaw_radians)
                if distance > 0:
                    state.phase = advance_walk_phase(state.phase, clip_duration_seconds=clip.duration_seconds, clip_root_distance_m=float(np.linalg.norm(clip.root_xy[-1] - clip.root_xy[0])), requested_speed_m_s=nav['speed'], delta_seconds=dt)
                if step.reached:
                    nav['index'] += 1
                    if nav['index'] >= len(nav['route']):
                        nav['state'] = 'Reached'
                        nav['index'] -= 1
                state.position[2] = state.ground + float(sample_array(clip.root_z, state.phase * clip.fps) - clip.root_z[0])
                self.draw(state, clip.sample(state.phase))
                continue
            scheduler = state.scheduler
            points = scheduler.tick(dt)
            if points is None:
                continue
            key = (scheduler.status()['queue_index'], scheduler.status()['action'])
            if key != state.key:
                state.anchor = state.position.copy()
                state.anchor_yaw = _quaternion_yaw(state.orientation)
                state.key = key
            motion = scheduler.current_root_motion()
            mode = scheduler.current_request['root_motion_mode']
            if mode != 'freeze_root':
                local = motion.translation
                anchor = state.anchor if mode != 'force_origin' else state.spawn
                state.position = anchor + np.r_[_rotate_xy(local[:2], state.anchor_yaw), local[2]]
                state.orientation = scheduler.current_playback_root_orientation(state.anchor_yaw)
            self.draw(state, points)
        for sensor_id, (parent_id, pose) in list(self.mounts.items()):
            if sensor_id not in self.owner.sensors or parent_id not in self.actors:
                self.mounts.pop(sensor_id, None)
                continue
            parent = self.actors[parent_id]
            position, orientation = self.owner._sensor_pose(pose)
            self.owner.sensors[sensor_id].set_world_pose(
                parent.position + rotate_vector_wxyz(parent.orientation, position),
                multiply_wxyz(parent.orientation, orientation),
            )

    def spawn_replay(self, payload):
        from moveanyx.replay.tracks import SourceMeshReplay
        from pxr import UsdGeom
        import omni.usd
        identifier = uuid.uuid4().hex
        sampler = SourceMeshReplay(payload['replay'])
        root = sampler.root
        m = sampler.manifest
        source = sampler.source
        path = '/World/SkinnedReplays/R' + identifier
        transform = UsdGeom.Xform.Define(omni.usd.get_context().get_stage(), path)
        points = (source[0] + m['source_offset_cm']) * [0.01, -0.01, 0.01]
        state = SimpleNamespace(identifier=identifier, path=path, sampler=sampler, source=source, mesh=self.mesh(path + '/Body', points, np.asarray(m['source_triangles']).reshape(-1, 3)[:, [0, 2, 1]]), translation=transform.AddTranslateOp(), rotation=transform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble), root_offset=np.zeros(3), task_offset=np.zeros(3), mounts=[], objects={})
        for i in sampler.object_indices:
            spec = m['target_meshes'][i]
            if spec.get('role') != 'source_object':
                continue
            objpath = path + f'/Object{i}'
            xform = UsdGeom.Xform.Define(omni.usd.get_context().get_stage(), objpath)
            xform.SetResetXformStack(True)
            mesh = self.mesh(objpath + '/Mesh', np.asarray(spec['vertices']) * [0.01, -0.01, 0.01], np.asarray(spec['triangles']).reshape(-1, 3)[:, [0, 2, 1]], (0.92, 0.42, 0.08))
            state.objects[i] = SimpleNamespace(mesh=mesh, translation=xform.AddTranslateOp(), rotation=xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble))
        state.contact_adapter = None
        if m.get('task_hand_pose_policy') == 'ground_contact_position_v1':
            from moveanyx.contact.ground_contact import SmplxGroundContact
            state.contact_adapter = SmplxGroundContact(root, m, source, sampler.transforms)
        if m.get('task_hand_pose_policy') == 'object_relative_pose_v2':
            from moveanyx.contact.body_model_contact import SmplxObjectRelativeContact
            state.contact_adapter=SmplxObjectRelativeContact(root,m,source,sampler.transforms)
        self.replays[identifier] = state
        return dict(identifier=identifier)

    def replay_sample(self, state, payload):
        from pxr import Gf, UsdGeom, Usd
        from moveanyx.backend.isaac.conversion import unreal_camera_rotator_to_wxyz
        a = float(payload.get('frame_a', payload.get('frame', 0)))
        b = float(payload.get('frame_b', a))
        alpha = float(payload.get('blend_alpha', 0))
        if not 0 <= alpha <= 1:
            raise ValueError('Blend alpha must lie in [0,1]')
        m = state.sampler.manifest
        sample = state.sampler.sample(a, b, alpha)
        local = (1 - alpha) * sample_array(state.source, a) + alpha * sample_array(state.source, b)
        contact_metrics = {}
        if state.contact_adapter is not None:
            index = state.contact_adapter.index
            corrected, contact_metrics = state.contact_adapter.adapt(local, a, b, alpha,
                sample['target_poses'][index], state.task_offset, state.root_offset)
            local = corrected * [100., -100., 100.]
        local = local + np.asarray(m['source_offset_cm']) + state.root_offset
        state.expected_local_points = (local * [0.01, -0.01, 0.01]).astype('<f4')
        self.points(state.mesh, state.expected_local_points)
        location = np.asarray(payload['location_cm'], float)
        yaw = float(payload['yaw_degrees'])
        actorq = _yaw_quaternion(-np.deg2rad(yaw))
        state.translation.Set(Gf.Vec3d(*map(float, location * [0.01, -0.01, 0.01])))
        state.rotation.Set(Gf.Quatd(float(actorq[0]), Gf.Vec3d(*map(float, actorq[1:]))))
        poses = np.asarray(sample['target_poses'], float)
        target_offset = np.asarray(m['target_offset_cm']) + state.task_offset
        for i, obj in state.objects.items():
            pose = poses[i]
            position = ue_rotate(pose[:3] + target_offset, yaw) + location
            native = pose[[6, 3, 4, 5]] * [1, -1, 1, -1]
            q = multiply_wxyz(actorq, native)
            obj.translation.Set(Gf.Vec3d(*map(float, position * [0.01, -0.01, 0.01])))
            obj.rotation.Set(Gf.Quatd(float(q[0]), Gf.Vec3d(*map(float, q[1:]))))
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        matrix = cache.GetLocalToWorldTransform(state.mesh.GetPrim())
        actual = np.array(state.mesh.GetPointsAttr().Get(), dtype=float)
        probes = actual[[0, len(actual) // 2, len(actual) - 1]]
        probes = np.array([matrix.Transform(Gf.Vec3d(*map(float, p))) for p in probes]) * [100, -100, 100]
        output_poses = poses.copy()
        for i, obj in state.objects.items():
            objmatrix = cache.GetLocalToWorldTransform(obj.mesh.GetPrim())
            output_poses[i, :3] = np.array(objmatrix.ExtractTranslation()) * [100, -100, 100]
            q = objmatrix.ExtractRotationQuat()
            output_poses[i, 3:] = np.r_[np.array(q.GetImaginary()) * [-1, 1, -1], q.GetReal()]
        for sensor_id, mount, offset in state.mounts:
            native = np.asarray(sample['camera_mounts'][mount], float)
            body_shift=np.zeros(3)
            if m.get('task_hand_pose_policy')=='object_relative_pose_v2':
                body_shift=np.asarray(state.contact_adapter.pose_audit['body_translation_m'])*[100.,-100.,100.]
            mountpos = ue_rotate(native[:3] + state.root_offset + body_shift, yaw) + location
            mountq = multiply_wxyz(actorq, native[[6, 3, 4, 5]] * [1, -1, 1, -1])
            local_offset = np.asarray(offset['location_cm']) * [0.01, -0.01, 0.01]
            position = mountpos * [0.01, -0.01, 0.01] + rotate_vector_wxyz(mountq, local_offset)
            pitch, dyaw, roll = offset['rotation_degrees']
            relative = unreal_camera_rotator_to_wxyz(dict(Pitch=pitch, Yaw=-dyaw, Roll=roll))
            self.owner.sensors[sensor_id].set_world_pose(position, multiply_wxyz(mountq, relative))
        self.owner._last_sensor_render_physics_frame = -1
        # Measure the complete rendered mesh, not only its three alignment probes.
        fidelity = dict(kind='smplx_mesh_vertices', vertices=len(actual), expected_vertices=state.sampler.vertices,
            maximum_local_position_error_cm=float(np.linalg.norm(actual-state.expected_local_points, axis=1).max()*100))
        contact_audit = {}
        if state.contact_adapter is not None:
            from scipy.spatial.transform import Rotation
            i=state.contact_adapter.index
            op=np.asarray(sample['target_poses'][i], float)
            native_object=(op[:3]+np.asarray(m['target_offset_cm'])+state.task_offset)*[.01,-.01,.01]
            native_rotation=Rotation.from_quat(op[3:]*[-1,1,-1,1]).as_matrix()
            contact_audit=state.contact_adapter.audit(actual,native_object,native_rotation,contact_metrics)
        return dict(source_probes=probes.tolist(), target_poses=output_poses.tolist(),
            **contact_audit,
            ground_contact_readback=contact_metrics,
            ground_contact_pose_audit=(state.contact_adapter.pose_audit if state.contact_adapter is not None else None),
            contact_expected_probes_world_cm=(ue_rotate(state.expected_local_points[[0,len(actual)//2,len(actual)-1]]*[100.,-100.,100.],yaw)+location).tolist(),
            source_navigation_root_offset_actor=state.root_offset.tolist(),
            source_left_hand_contact_alpha=contact_metrics.get('left',{}).get('alpha',0.),
            source_right_hand_contact_alpha=contact_metrics.get('right',{}).get('alpha',0.),
            object_poses=[dict(role='source_object', pose=output_poses[i].tolist()) for i in state.objects],
            authored_pose_fidelity=fidelity, task_hand_pose_policy=m.get('task_hand_pose_policy'),
            task_object_hand_driven=state.contact_adapter is not None,
            grounded_object_interaction=m.get('hoi_nav_interaction_type') in {'push','pull','drag','shove'},
            source_visible=True, target_visible=False, ground_visible=False, visible_part_roles=['source_object'], representation='smplx_vertex_mesh')

    def dispatch(self, command, payload):
        if command == 'load_world':
            for replay in self.replays.values():
                replay.sampler.close()
            self.actors.clear()
            self.replays.clear()
            self.mounts.clear()
            return (False, None)
        if command == 'spawn_humanoid' and payload['config'].get('representation') == 'vertex_mesh':
            return (True, self.spawn(payload))
        if command == 'spawn_hoi_nav_replay' and (payload.get('representation') == 'smplx_vertex_mesh'
                or ('representation' not in payload and payload.get('embodiment') == 'smplx')):
            return (True, self.spawn_replay(payload))
        replay = self.replays.get(payload.get('identifier'))
        if replay is not None:
            if command == 'collection_replay_snapshot':
                from moveanyx.backend.isaac.replay.human_collection_runtime import human_snapshot
                return (True, human_snapshot(self.owner, replay, payload))
            if command == "set_hoi_nav_humanoid_appearance":
                import omni.usd
                from moveanyx.backend.isaac.human_appearance import apply_human_appearance
                before = int(self.owner.world.current_time_step_index)
                result = apply_human_appearance(omni.usd.get_context().get_stage(),
                    str(replay.mesh.GetPath()), payload["appearance"], payload["material_cache"])
                if int(self.owner.world.current_time_step_index) != before:
                    raise RuntimeError("Human appearance advanced physics")
                replay.human_appearance_receipt = result
                self.owner._last_sensor_render_physics_frame = -1
                return (True, result)
            if command == "set_hoi_nav_object_appearance":
                import omni.usd
                from moveanyx.backend.isaac.object_appearance import apply_appearance
                m = replay.sampler.manifest
                index = next(i for i in replay.objects if m["target_meshes"][i]["role"] == payload["role"])
                result = apply_appearance(omni.usd.get_context().get_stage(),
                    str(replay.objects[index].mesh.GetPath()), payload["appearance"])
                replay.object_appearance_receipt = result
                self.owner._last_sensor_render_physics_frame = -1
                return (True, result)
            if command in ('set_hoi_nav_replay_frame', 'set_hoi_nav_replay_blend'):
                return (True, self.replay_sample(replay, payload))
            if command == 'set_hoi_nav_replay_offset':
                value = np.asarray(payload['offset_cm'], float)
                if value.shape != (3,) or not np.isfinite(value).all():
                    raise ValueError('Invalid replay offset')
                setattr(replay, payload['kind'] + '_offset', value)
                return (True, {})
            if command == 'attach_hoi_nav_replay_sensor':
                from moveanyx.replay.tracks import replay_camera_channel
                view = payload['view']
                mount = replay_camera_channel(replay.sampler.camera_mount_names, payload['embodiment'], view)
                if mount is None:
                    raise ValueError(f"Mesh replay has no {view} camera track for {payload['embodiment']!r}")
                self.owner._clear_sensor_mount(payload['sensor'])
                replay.mounts.append((payload['sensor'], mount, payload['pose']))
                return (True, dict(attached=True))
            if command == 'destroy_hoi_nav_replay':
                import omni.usd
                omni.usd.get_context().get_stage().RemovePrim(replay.path)
                replay.sampler.close()
                del self.replays[replay.identifier]
                return (True, dict(destroyed=True))
            raise NotImplementedError(f'Skinned replay does not support {command}')
        if command == 'find_humanoid':
            match = next((s for s in self.actors.values() if s.name == payload['name']), None)
            if match:
                return (True, dict(found=True, identifier=match.identifier, prim_path=match.path))
        if command == 'attach_sensor' and payload.get('target', {}).get('identifier') in self.actors:
            self.owner._clear_sensor_mount(payload['identifier'])
            self.mounts[payload['identifier']] = (payload['target']['identifier'], payload.get('pose') or {})
            return (True, dict(attached=True, target=payload['target']['identifier']))
        if command == 'set_sensor_pose' and payload.get('relative') and (payload['identifier'] in self.mounts):
            parent_id, _ = self.mounts[payload['identifier']]
            self.mounts[payload['identifier']] = (parent_id, payload.get('pose') or {})
            return (True, dict(updated=True))
        state = self.actors.get(payload.get('identifier'))
        if state is None:
            return (False, None)
        if command == 'animation_status':
            return (True, self.animation_status(state))
        if command in ('play_animation', 'schedule_animations'):
            state.nav = None
            state.key = None
            if command == 'play_animation':
                state.scheduler.play(payload['action'], loop=payload.get('loop', False))
            else:
                state.scheduler.schedule(payload['actions'])
            return (True, self.animation_status(state))
        if command == 'stop_animation':
            state.scheduler.stop()
            return (True, self.animation_status(state))
        if command == 'navigate_to':
            return (True, self.navigate(state, payload))
        if command == 'navigation_status':
            return (True, self.nav_status(state))
        if command == 'cancel_navigation':
            if state.nav:
                state.nav['state'] = 'Cancelled'
            return (True, self.nav_status(state))
        if command == 'destroy_humanoid':
            import omni.usd
            omni.usd.get_context().get_stage().RemovePrim(state.path)
            del self.actors[state.identifier]
            return (True, dict(destroyed=True))
        raise NotImplementedError(f'Skinned-mesh humanoid does not support {command}')
