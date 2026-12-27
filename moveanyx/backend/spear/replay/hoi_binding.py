"""SPEAR representation binding for ordinary entities controlled by HOI."""
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from moveanyx._cleanup import cleanup_all
from moveanyx.entities import EntityPose
from moveanyx.replay.tracks import paired_replay_track, replay_object_indices


def _object_pose(state, manifest, embodiment):
    role = f'{paired_replay_track(manifest, embodiment)}_object'
    parts=[manifest['target_meshes'][i] for i in replay_object_indices(manifest)]
    indices=[i for i,p in enumerate(parts) if p.get('role')==role]
    if len(indices)!=1:raise ValueError('HOI binding needs one unique rendered object')
    index=indices[0];pose=np.asarray(state['object_poses'][index],dtype=float)
    vertices=np.asarray(parts[index]['vertices'],dtype=float)
    centre=(vertices.min(axis=0)+vertices.max(axis=0))*.5
    position=pose[:3]+Rotation.from_quat(pose[3:7]).apply(centre)
    # UE FRotator uses the opposite roll/pitch signs to scipy XYZ Euler.
    roll,pitch,yaw=Rotation.from_quat(pose[3:7]).as_euler('xyz',degrees=True)
    return EntityPose(*map(float,position),pitch=-float(pitch),yaw=float(yaw),roll=-float(roll))


class SpearHoiEntityBinding:
    def __init__(self, backend, world, actor, target, runtime, plan, request):
        self.backend,self.world=backend,world
        self.actor,self.target,self.runtime=actor,target,runtime
        self.plan,self.request=plan,request
        self.embodiment=str(getattr(request.embodiment,'value',request.embodiment))
        # The execution may have compiled a different task replay. The native
        # runtime status below is authoritative; manifest geometry comes from
        # the bound execution's prepared replay, supplied by the driver.
        self.manifest=None
        self.saved={}
        self.poses={}
        self.installed=False
        self.destroyed=False
        self.frame=None
        self.sensor_mounts=[]

    def set_manifest(self, replay):
        path=Path(replay)
        if path.is_dir():path=path/'g1_replay.json'
        self.manifest=json.loads(path.read_text(encoding='utf-8'))

    def install(self):
        def bind():
            mounts = tuple(self.world.actors.mounted_sensors(self.actor))
            for _, mount in mounts:
                self.backend.validate_hoi_sensor_mount(mount, object_target=False)
            for _, mount in self.world.actors.mounted_sensors(self.target):
                self.backend.validate_hoi_sensor_mount(mount, object_target=True)
            for entity in (self.actor,self.target):
                state=self.backend.get_entity_state(entity.value)
                self.saved[entity.name]=state;self.poses[entity.name]=state.pose
                self.backend.set_entity_state(entity.value,visible=False,collision=False)
            native = self.backend._entity_actor(self.actor.value)
            mesh = self.backend.game.unreal_service.get_component_by_class(
                actor=native,uclass='USkeletalMeshComponent')
            pelvis_bone = self.backend._hoi_pelvis_bone(mesh)
            pelvis = mesh.GetSocketLocation(InSocketName=pelvis_bone)
            pelvis = {str(k).upper():v for k,v in pelvis.items()}
            origin = self.saved[self.actor.name].pose
            angle = np.deg2rad(origin.yaw)
            inverse = np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
            self.native_pelvis_offset_xy = inverse @ (np.array([pelvis['X'],pelvis['Y']]) - [origin.x,origin.y])
            for sensor, mount in mounts:
                # A failed attach may still have changed the native mount.
                self.sensor_mounts.append((sensor, mount))
                self.backend.transfer_hoi_sensor_mount(self.runtime, sensor.value, mount,
                                                       embodiment=self.embodiment, manifest=self.manifest)
            self.installed=True
        self.world._call(bind)

    def rollback(self):
        self._restore_native(apply_final_pose=False)

    def _restore_native(self, *, apply_final_pose):
        def restore_entity(entity):
            state = self.saved[entity.name]
            if apply_final_pose:
                self.backend.set_entity_pose(entity.value, self.pose(entity))
            self.backend.set_entity_state(entity.value, visible=state.visible, collision=state.collision)

        def restore_mount(sensor, mount):
            sensor.value.attach(replace(mount, target=self.actor.value))

        self.world._call(lambda: cleanup_all(
            *(lambda entity=entity: restore_entity(entity)
              for entity in (self.actor, self.target) if entity.name in self.saved),
            *(lambda sensor=sensor, mount=mount: restore_mount(sensor, mount)
              for sensor, mount in reversed(self.sensor_mounts)),
        ))

    def update(self, frame):
        if self.manifest is None:raise RuntimeError('HOI binding has no prepared manifest')
        self.frame=frame
        self.poses[self.target.name]=_object_pose(frame.state,self.manifest,self.embodiment)
        # An object-anchored plan's route can describe the object centre, not
        # the rendered body's ground projection. Never hand native control to
        # that centre (it would teleport the actor into the placed object).
        prefix = self.plan.track_role
        pelvis=np.asarray(frame.state[prefix+'_pelvis'][:3],dtype=float)
        yaw=float(self.plan.world_root_yaw_degrees[frame.index])
        angle=np.deg2rad(yaw)
        rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        xy=pelvis[:2]-rotation @ self.native_pelvis_offset_xy
        # Preserve the native capsule support height. The render skeleton can
        # bend independently; it does not redefine the logical actor origin.
        support=self.saved[self.actor.name].pose.z-self.request.ground_height_cm
        ground=float(self.plan.humanoid_ground_route_cm[frame.index,2])
        if self.request.route_anchor=='object':ground=self.request.ground_height_cm
        self.poses[self.actor.name]=EntityPose(float(xy[0]),float(xy[1]),
            ground+support,yaw=(yaw+180.)%360.-180.)

    def pose(self, entity):return self.poses[entity.name]

    def handoff(self):
        if self.destroyed:return
        self._restore_native(apply_final_pose=True)
        self.destroy()

    def destroy(self):
        if self.destroyed:return
        self.world._call(lambda:self.backend.destroy_hoi_nav_replay(self.runtime))
        self.destroyed=True


class SpearHoiBindingMixin:
    def validate_hoi_sensor_mount(self, mount, *, object_target):
        from moveanyx.backend.spear.mount_frames import mount_kind

        mount.validate()
        if object_target:
            raise NotImplementedError('HOI does not transfer object-mounted sensors')
        if mount_kind(mount):
            if mount.component_name:
                raise NotImplementedError('HOI sensor mounts use the active replay skeleton component')
            return
        if mount.tracking != 'socket' or mount.component_name or not mount.socket_name:
            raise NotImplementedError(
                'HOI transfers first/third-person views and named sockets on the humanoid replay skeleton')

    def transfer_hoi_sensor_mount(self, runtime, sensor, mount, *, embodiment, manifest=None):
        from moveanyx.backend.spear.mount_frames import mount_kind

        self.validate_hoi_sensor_mount(mount, object_target=False)
        track = paired_replay_track(manifest or {}, embodiment)
        # The UE accessor names predate named tracks. They return the two replay slots.
        mesh = runtime.GetSMPLXSkeletalMesh() if track == 'source' else runtime.GetG1SkeletalMesh()
        if mount_kind(mount):
            self.attach_skeletal_sensor(sensor, mesh, mount)
            return
        if mesh is None or not mesh.DoesSocketExist(InSocketName=mount.socket_name):
            raise ValueError(f'Replay skeleton has no socket or bone named {mount.socket_name!r}')
        self.attach_sensor_to_component(sensor, mesh, mount)

    def _hoi_pelvis_bone(self, mesh):
        pelvis = self._resolve_humanoid_bone(mesh, 'pelvis')
        if not pelvis:
            raise ValueError('The native mesh must bind a semantic pelvis for HOI handoff')
        return pelvis

    def check_hoi_entity_binding(self, humanoid, target, embodiment):
        # Read actual native actors now, before any runtime actor is spawned.
        self.get_entity_state(humanoid);self.get_entity_state(target)
        actor=self._entity_actor(humanoid)
        mesh=self.game.unreal_service.get_component_by_class(actor=actor,uclass='USkeletalMeshComponent')
        self._hoi_pelvis_bone(mesh)

    def profiled_hoi_target_bounds(self, entity):
        actor = self._entity_actor(entity)
        bounds = actor.GetActorBounds(bOnlyCollidingComponents=False,bIncludeFromChildActors=True,as_dict=True)
        centre = self._vector_xyz(bounds["Origin"])
        extent = self._vector_xyz(bounds["BoxExtent"])
        origin = self.get_entity_pose(actor)
        if np.linalg.norm([centre["X"]-origin.x,centre["Y"]-origin.y,centre["Z"]-origin.z])>.1:
            raise ValueError("The interaction scene mesh must be centred on its actor origin")
        return tuple(2.*extent[axis] for axis in "XYZ")

    def make_profiled_hoi_binding(self, world, actor, target, runtime, plan, request, motion):
        from moveanyx.backend.spear.replay.profiled_hoi_binding import SpearProfiledHoiBinding

        return SpearProfiledHoiBinding(self,world,actor,target,runtime,plan,request,motion)

    def make_hoi_entity_binding(self, world, actor, target, runtime, plan, request):
        return SpearHoiEntityBinding(self,world,actor,target,runtime,plan,request)
