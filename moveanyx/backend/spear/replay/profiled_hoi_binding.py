"""SPEAR binding for the authored joints of a configured mechanical rig."""

from dataclasses import replace
import json

import numpy as np

from moveanyx.entities import EntityPose
from moveanyx.backend.spear.replay.hoi_binding import SpearHoiEntityBinding, _object_pose
from moveanyx.backend.spear.mount_frames import mount_kind
from moveanyx.backend.spear.replay.profiled_pose import SpearProfiledPose


class SpearProfiledHoiBinding(SpearHoiEntityBinding):
    def __init__(self, backend, world, actor, target, runtime, plan, request, motion):
        super().__init__(backend,world,actor,target,runtime,plan,request)
        self.motion = motion
        self.driven = None

    def install(self):
        def bind():
            self.backend.set_entity_state(self.runtime,visible=False,collision=False)
            for entity in (self.actor,self.target):
                state = self.backend.get_entity_state(entity.value)
                self.saved[entity.name] = state
                self.poses[entity.name] = state.pose
            self.driven = SpearProfiledPose(self.backend,self.actor.value,self.motion.rig.names)
            palmar = getattr(self.motion, "grounded_palm_bounds", None) is not None
            if (getattr(self.motion, "box_bounds", None) is not None or palmar
                    or getattr(self.motion, "needs_sole_surface", False)):
                options = {}
                if palmar:
                    wrists = [point.link for point in self.motion.profile.hands]
                    axes = self.driven.runtime.GetBindPalmAxes(WristNames=wrists)
                    options["palm_axes"] = json.loads(axes) if isinstance(axes, str) else axes
                    surface = self.driven.runtime.GetBindAnatomicalSurfaceSamples(WristNames=wrists)
                else:
                    surface = self.driven.runtime.GetBindSurfaceSamples()
                if isinstance(surface, (str, bytes, bytearray)):
                    surface = json.loads(surface)
                self.motion.bind_surface(surface, self.driven.calibration.reference_components, **options)
            self.backend.set_entity_state(self.actor.value,visible=False,collision=False)
            self.backend.set_entity_state(self.target.value,collision=False)
            for sensor, mount in self.world.actors.mounted_sensors(self.actor):
                self.sensor_mounts.append((sensor,mount))
                if mount_kind(mount)=="first_person":
                    profile = self.motion.profile
                    name = mount.socket_name or profile.head
                    if name.casefold()==profile.head.casefold():
                        mount = replace(mount,socket_name=name,
                            pose=replace(mount.pose,x=mount.pose.x+profile.head_clearance_cm))
                self.backend.attach_skeletal_sensor(sensor.value,self.driven.mesh,mount)
        self.world._call(bind)

    def rollback(self):
        try:
            super().rollback()
        finally:
            self.destroy()

    def update(self, frame, fk):
        target_pose = _object_pose(frame.state,self.manifest,self.embodiment)
        local = self.driven.calibration.apply_fk(self.motion.rig.rest, fk,align_link_origins=True)[0]
        ground = self.motion.ground[frame.index]*100.
        root = fk[0,0,:3,3]*[100.,-100.,100.]
        origin = self.saved[self.actor.name].pose
        actor_pose = EntityPose(float(root[0]),float(root[1]),
            float(ground+origin.z-self.request.ground_height_cm),
            yaw=float((self.plan.world_root_yaw_degrees[frame.index]+180.)%360.-180.))
        def apply():
            self.driven.apply(np.eye(4),local)
            self.backend.set_entity_pose(self.target.value,target_pose)
        self.world._call(apply)
        self.poses[self.actor.name] = actor_pose
        self.poses[self.target.name] = target_pose
        self.frame = frame

    def readback(self, fk):
        indices = (0,*self.motion.indices)
        expected = fk[0,indices,:3,3]*[100.,-100.,100.]
        def sample():
            points = [self.backend._vector_xyz(self.driven.mesh.GetBoneLocationByName(
                      BoneName=self.motion.rig.names[i],BoneSpace="WorldSpace")) for i in indices]
            actual = np.asarray([[row[axis] for axis in "XYZ"] for row in points])
            prop = self.backend.get_entity_pose(self.target.value)
            return actual, np.asarray([prop.x,prop.y,prop.z])
        actual, prop = self.world._call(sample)
        desired = self.pose(self.target)
        return (float(np.linalg.norm(actual-expected,axis=1).max()),
                float(np.linalg.norm(prop-[desired.x,desired.y,desired.z])))

    def destroy(self):
        if self.driven is not None:
            self.world._call(self.driven.close)
            self.driven = None
        self.destroyed = True
