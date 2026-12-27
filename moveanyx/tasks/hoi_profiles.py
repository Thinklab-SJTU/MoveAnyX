"""HiPHI-specific resource adapters, independent of task/capture intent."""
from dataclasses import dataclass, replace
import json
from pathlib import Path
import numpy as np
import uuid

from .model import Interact, Search, Route
from .runtime import coordinates
from moveanyx.replay.tracks import paired_replay_track


def _kind(task):
    if isinstance(task, Interact) and task.kind in {'carry','push','pull','take','drag','shove'}:
        return task.kind
    raise NotImplementedError('This HOI provider supports carry/push/pull/take/drag/shove')


def _goal(task):
    if 'destination' not in task.goal:
        raise ValueError('HOI object-motion goal requires destination')
    unknown = set(task.goal)-{'destination','route'}
    if unknown:raise ValueError(f'Unsupported HOI goal fields: {sorted(unknown)}')
    return tuple(coordinates(task.goal['destination']).values()), task.goal.get('route',())


def _routes(route,start,end):
    if not isinstance(route,Route):return (),route
    points=tuple(tuple(coordinates(p).values()) for p in route.points)
    if route.anchor=='humanoid_ground':return (),points
    if route.anchor!='object':raise ValueError('Route anchor must be object or humanoid_ground')
    if len(points)<2 or not np.allclose(points[0],start,atol=1e-5,rtol=0) or not np.allclose(points[-1],end,atol=1e-5,rtol=0):
        raise ValueError('Object route must include the exact task endpoints')
    return points,()


def _profiled_body(actor):
    return getattr(getattr(actor, 'resource', None), 'hoi_body', None)


def _driver(world, task, actor, target, request, *, provenance, adaptation):
    profile = _profiled_body(actor)
    if profile is None:
        from .hoi_driver import HoiNavDriver
        return HoiNavDriver(world,task,actor,target,request,provenance=provenance)
    from .profiled_hoi_driver import ProfiledHoiDriver
    return ProfiledHoiDriver(world,task,actor,target,request,provenance=provenance,
                             profile=profile,adaptation=adaptation)


def _preflight(world, actor, target, embodiment):
    if _profiled_body(actor) is None:
        world.representations.check_hoi(actor, target, str(getattr(embodiment,'value',embodiment)))
    else:
        backend = world.backend
        if not callable(getattr(backend,'make_profiled_hoi_binding',None)):
            raise NotImplementedError('This backend cannot drive a profiled HOI rig')
        if not actor.embodiment:
            raise ValueError('Declare the humanoid embodiment for a profiled HOI rig')
        for entity, object_target in ((actor,False),(target,True)):
            for _, mount in world.actors.mounted_sensors(entity):
                backend.validate_hoi_sensor_mount(mount,object_target=object_target)
    state = target.state
    if any(abs(v)>1e-5 for v in (state.pose.pitch,state.pose.yaw,state.pose.roll)):
        raise NotImplementedError('HOI object task frames currently require an axis-aligned start pose')
    return (state.pose.x,state.pose.y,state.pose.z)


def _reference_object_vertices(replay, embodiment):
    path = Path(replay)
    if path.is_dir():
        path = path / 'g1_replay.json'
    manifest = json.loads(path.read_text(encoding='utf-8'))
    role = f'{paired_replay_track(manifest, embodiment)}_object'
    parts = [part for part in manifest['target_meshes'] if part.get('role') == role]
    if len(parts) != 1:
        raise ValueError('Reference geometry is not uniquely identifiable')
    return np.asarray(parts[0]['vertices'], dtype=float)


def _check_geometry(target, mesh, *, replay=None, embodiment=None, profiled=False):
    from moveanyx.retarget.hiphi.hiphi_source import read_object_mesh
    if replay is None:
        vertices, _ = read_object_mesh(Path(mesh).expanduser().resolve())
        size = np.ptp(vertices,axis=0)*100.
    else:
        vertices = _reference_object_vertices(replay, embodiment)
        if len(vertices)!=8:raise NotImplementedError('Reference binding currently accepts box geometry only')
        size=np.ptp(vertices,axis=0)
    resource = target.resource
    if resource is None:
        raise NotImplementedError('HOI requires a declared object asset')
    if profiled and resource.kind=='static_mesh':
        if replay is not None or not resource.geometry_source:
            raise ValueError('A custom object needs explicit source geometry for both the scene mesh and the task')
        if Path(resource.geometry_source).expanduser().resolve()!=Path(mesh).expanduser().resolve():
            raise ValueError('The scene mesh and task geometry refer to different sources')
        world=target.world
        asset_size=world._call(lambda: world.backend.profiled_hoi_target_bounds(target.value))
    elif resource.kind=='box':
        asset_size=resource.size_cm
        if profiled and replay is None:
            # A mesh with a box's extents can still be a sphere or a concave prop.
            corners = np.stack((vertices.min(axis=0),vertices.max(axis=0)))
            from itertools import product
            expected = np.asarray([corners[index,np.arange(3)] for index in product((0,1),repeat=3)])
            distances = np.linalg.norm(vertices[:,None,:]-expected[None,:,:],axis=2)
            if distances.min(axis=1).max()>.0008 or distances.min(axis=0).max()>.0008:
                raise ValueError('Non-box task geometry requires a matching scene mesh asset')
    else:
        raise NotImplementedError('HOI requires a centred box or a matching explicit mesh')
    if not np.allclose(size,asset_size,atol=.1,rtol=0):
        raise ValueError(f'Task object dimensions differ from solver geometry: {asset_size} vs {size.tolist()} cm')


@dataclass(frozen=True)
class HoiNavReference:
    """A reference action and solver profile; task endpoints never live here.

    `request` is the legacy solver settings bundle during migration. Its old
    endpoints/routes/cameras are ignored; they come from entities and tasks.
    Output is execution storage, separate from sensor recording configuration.
    """
    request: object

    @property
    def object_size_cm(self):
        request = self.request
        if getattr(request.humanoid_config, "hoi_body", None) is not None:
            request = request.for_source_track()
        vertices = _reference_object_vertices(
            request.action.resolve_replay(), request.embodiment)
        return tuple(map(float, np.ptp(vertices, axis=0)))

    def prepare(self, world, task, *, actor, target, selection=None, adaptation=None):
        from .model import Adaptation
        policy = adaptation or Adaptation()
        policy.validate()
        template = self.request.prepared_for_playback()
        if _profiled_body(actor) is not None:
            template = template.for_source_track()
        start = _preflight(world,actor,target,template.embodiment)
        end, route = _goal(task)
        object_route,human_route=_routes(route,start,end)
        if human_route:
            raise NotImplementedError('Reference HOI requires Route(anchor="object"); the search provider can also solve humanoid stance routes')
        if policy.mode=='authored':
            if template.task_object_mesh is not None:
                raise ValueError('Authored fidelity cannot replace source object geometry')
            request=replace(template,native_authored_motion=True,task_hand_pose_policy=None,
                use_native_interaction_stances=False,lower_body_locomotion_animation_asset='',
                lower_body_locomotion_target_animation_asset='')
        else:request=template
        # A box in the scene is a real target geometry, not just a handle name.
        mesh=request.task_object_mesh or request.source_object_mesh or request.action.object_mesh
        _check_geometry(target,mesh,
            replay=None if request.task_object_mesh is not None else request.action.resolve_replay(),
            embodiment=request.embodiment,profiled=_profiled_body(actor) is not None)
        request=replace(request,start_cm=start,goal_cm=end,route_anchor='object',
            route_waypoints_cm=object_route,humanoid_route_waypoints_cm=(),camera_mounts=(),
            output_dir=Path(request.output_dir)/uuid.uuid4().hex,
            interaction_type=_kind(task))
        request.validate()
        return _driver(world,task,actor,target,request,adaptation=policy.mode,provenance=dict(
            selection='reference',resource=selection.key if selection else None,
            adaptation=policy.mode,source_sample=str(self.request.action.sample or ''),
            source_replay=str(request.action.replay or ''),object_mesh=str(mesh)))


@dataclass(frozen=True)
class HoiNavCollection:
    """Search configuration and preparation hooks stored in a resource registry."""
    request: object
    resolved: object = None

    def resolve(self):
        """Offline resource preparation, before starting a backend editor."""
        profiled = getattr(self.request.humanoid_config, "hoi_body", None) is not None
        prepared = self.request.prepare(sample_source_track=True) if profiled else self.request.prepare()
        return replace(self,resolved=prepared)

    def prepare(self, world, task, *, actor, target, selection=None, adaptation=None):
        from .model import Adaptation
        policy = adaptation or Adaptation()
        policy.validate()
        if policy.mode!='contact':
            raise NotImplementedError('This search provider adapts task contacts; authored fidelity is unsupported')
        if not isinstance(selection,Search):raise TypeError('A collection requires Search selection')
        if selection.constraints:
            raise ValueError('Search filters belong to this registered collection profile; unsupported per-task filters')
        template = self.request
        profiled = _profiled_body(actor) is not None
        start = _preflight(world,actor,target,template.embodiment)
        end, route = _goal(task)
        object_route,human_route=_routes(route,start,end)
        if object_route and template.walking_time_seconds is not None:
            raise NotImplementedError('Object-route collection search currently requires an explicit walking speed')
        _check_geometry(target,template.object_mesh,profiled=_profiled_body(actor) is not None)
        query=replace(template,object_start_cm=start,object_end_cm=end,
            path_waypoints_cm=tuple(tuple(coordinates(p).values()) for p in human_route),
            camera_mounts=(),interaction_type=_kind(task))
        if (self.resolved is None and world.running and getattr(query.action_preparer,'native_action_preparer',None) is not None):
            raise RuntimeError('Prepare native task assets before world.start()')
        if self.resolved is None:
            prepared = query.prepare(sample_source_track=True) if profiled else query.prepare()
            playback = prepared.playback
        else:
            prepared=self.resolved
            for name in ('object_start_cm','object_end_cm','interaction_type','path_waypoints_cm',
                         'embodiment','object_mesh','walking_speed_cm_s','walking_time_seconds',
                         'max_height_adaptation_cm','max_interaction_standoff_cm',
                         'use_native_interaction_stances'):
                old=getattr(prepared.task,name);new=getattr(query,name)
                if name in {'interaction_type','embodiment','use_native_interaction_stances'}:same=old==new
                elif name=='object_mesh':same=Path(old).resolve()==Path(new).resolve()
                elif old is None or new is None:same=old is new
                else:same=np.asarray(old).shape==np.asarray(new).shape and np.allclose(old,new,atol=1e-5,rtol=0)
                if not same:raise ValueError(f'Resolved search resource does not match this task: {name}')
            playback = prepared.playback.for_source_track() if profiled else prepared.playback
        playback=replace(playback,output_dir=Path(playback.output_dir)/uuid.uuid4().hex,
                         camera_mounts=())
        if object_route:
            playback=replace(playback,route_waypoints_cm=object_route,humanoid_route_waypoints_cm=())
        return _driver(world,task,actor,target,playback,adaptation=policy.mode,provenance=dict(
            selection='search',collection=selection.collection,adaptation=policy.mode,
            search=prepared.selection.to_dict(),object_mesh=str(query.object_mesh)))
