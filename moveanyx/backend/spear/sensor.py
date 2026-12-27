"""SPEAR camera creation, mounting, capture, and teardown operations."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import json

import numpy as np

from ...humanoid import Humanoid
from ...sensor import (GnssSensorConfig, ImuSensorConfig, LidarSensorConfig,
                       OpticalFlowSensorConfig, RadarSensorConfig, Sensor,
                       SensorCaptureFuture, SensorConfig, SensorFrame,
                       SensorMount, SensorPose, SensorType)
from .config import SpearSensorBlueprint, SpearSensorChannel, SpearSensorConfig
from .motion_vectors import DEPTH_TEXTURE, MOTION_TEXTURE, MotionVectorHistory
from .types import SPEAR_SENSOR_CHANNELS, SpearSensorHandle


class SpearSensorMixin:
    def list_sensor_types(self) -> Mapping[str, str]:
        return {**SPEAR_SENSOR_CHANNELS, "lidar": "/Script/SimCapture.LidarSensorActor",
                "radar": "/Script/SimCapture.RadarSensorActor",
                "gnss": "/Script/SimCapture.GnssSensorActor",
                "imu": "/Script/SimCapture.ImuSensorActor",
                "vertex":"/Script/SimCapture.VertexSensorActor",         
                "optical_flow": "UE native backward motion vectors and visibility masks"}

    @staticmethod
    def _native_sensor_kind(config: SensorConfig) -> str | None:
        channels = config.normalized_channels()
        if len(channels) == 1 and channels[0] in {
            SensorType.LIDAR.value, SensorType.RADAR.value,
            SensorType.GNSS.value, SensorType.IMU.value,
            SensorType.VERTEX.value             
        }:
            return channels[0]
        if len(channels) == 1 and channels[0] == SensorType.OPTICAL_FLOW.value:
            return SensorType.OPTICAL_FLOW.value
        return None

    def _spawn_native_ray_sensor(
        self, config: SensorConfig, kind: str, mount: SensorMount | None
    ) -> Sensor:
        if kind == SensorType.LIDAR.value:
            native = config if isinstance(config, LidarSensorConfig) else LidarSensorConfig(
                name=config.name, width=config.width, height=config.height, pose=config.pose)
            class_path = "/Script/SimCapture.LidarSensorActor"
        elif kind == SensorType.RADAR.value:
            native = config if isinstance(config, RadarSensorConfig) else RadarSensorConfig(
                name=config.name, width=config.width, height=config.height, pose=config.pose)
            class_path = "/Script/SimCapture.RadarSensorActor"
        elif kind == SensorType.GNSS.value:
            native = config if isinstance(config, GnssSensorConfig) else GnssSensorConfig(
                name=config.name, pose=config.pose)
            class_path = "/Script/SimCapture.GnssSensorActor"
        elif kind == SensorType.IMU.value:
            native = config if isinstance(config, ImuSensorConfig) else ImuSensorConfig(
                name=config.name, pose=config.pose)
            class_path = "/Script/SimCapture.ImuSensorActor"
        elif kind == SensorType.VERTEX.value:           
            native = config
            class_path = "/Script/SimCapture.VertexSensorActor"
        else:
            raise ValueError(f"Unsupported native sensor kind: {kind}")

        uclass = self.game.unreal_service.load_class(uclass="AActor", name=class_path)
        actor = self.game.unreal_service.spawn_actor(
            uclass=uclass, location=native.pose.location, rotation=native.pose.rotation)
        if actor is None:
            raise RuntimeError(f"Failed to spawn native {kind} sensor {class_path}")
        try:
            if kind == SensorType.LIDAR.value:
                actor.ConfigureLidar(
                    InLaserChannels=native.laser_channels,
                    InRangeMeters=native.range_m,
                    InPointsPerSecond=native.points_per_second,
                    InRotationFrequency=native.rotation_frequency_hz,
                    InUpperFovDegrees=native.upper_fov_deg,
                    InLowerFovDegrees=native.lower_fov_deg,
                    InHorizontalFovDegrees=native.horizontal_fov_deg,
                    InAtmosphereAttenuationRate=native.atmosphere_attenuation_rate,
                    InNoiseStdDevMeters=native.noise_stddev_m,
                    InDropoffGeneralRate=native.dropoff_general_rate,
                    InRandomSeed=native.random_seed,
                )
            elif kind == SensorType.RADAR.value:
                actor.ConfigureRadar(
                    InRangeMeters=native.range_m,
                    InHorizontalFovDegrees=native.horizontal_fov_deg,
                    InVerticalFovDegrees=native.vertical_fov_deg,
                    InPointsPerSecond=native.points_per_second,
                    InRandomSeed=native.random_seed,
                )
            elif kind == SensorType.GNSS.value:
                actor.ConfigureGnss(
                    InOriginLatitudeDegrees=native.origin_latitude_deg,
                    InOriginLongitudeDegrees=native.origin_longitude_deg,
                    InOriginAltitudeMeters=native.origin_altitude_m,
                )
            elif kind == SensorType.IMU.value:
                actor.ConfigureImu(
                    InGravityMetersPerSecondSquared=native.gravity_m_s2,
                    InAccelerometerNoiseStdDev=native.accelerometer_noise_stddev,
                    InGyroscopeNoiseStdDev=native.gyroscope_noise_stddev,
                    InRandomSeed=native.random_seed,
                )
            elif kind == SensorType.VERTEX.value:
                actor.ConfigureVertex()
            if kind in {SensorType.LIDAR.value, SensorType.RADAR.value} and native.include_static_visual_triangles:
                actor.set_property_value("bIncludeStaticVisualTriangles", True)
        except Exception:
            self.game.unreal_service.destroy_actor(actor=actor)
            raise

        sensor = self._create_sensor(
            SpearSensorHandle(actor=actor, components={}, native_kind=kind), native)
        if mount is not None:
            try:
                self.attach_sensor(sensor, mount)
            except Exception:
                self.destroy_sensor(sensor)
                raise
        return sensor

    @staticmethod
    def _native_frame(kind: str, raw: Any, *, copy: bool) -> SensorFrame:
        data = np.asarray(raw, dtype=np.float32).reshape(-1, 4)
        if copy:
            data = data.copy()
        fields = (("x", "y", "z", "intensity") if kind == "lidar" else
                  ("velocity", "azimuth", "elevation", "depth"))
        return SensorFrame(arrays={kind: {"data": data, "fields": fields}})

    @staticmethod
    def _native_ray_frame(kind: str, raw: Any, *, copy: bool) -> SensorFrame:
        metadata = raw["OutMetadata"]
        if isinstance(metadata, (str, bytes, bytearray)):
            metadata = json.loads(metadata)
        if metadata.get("errors"):
            raise RuntimeError(f"{kind} surface capture is incomplete: {metadata['errors']}")
        frame = SpearSensorMixin._native_frame(kind, raw["ReturnValue"], copy=copy)
        frame.arrays[kind]["surface_query"] = metadata
        return frame

    @staticmethod           
    def _native_vertex_frame(raw, *, copy: bool) -> SensorFrame:
        names = tuple(raw["OutActorNames"])
        counts = np.asarray(raw["OutVertexCounts"], dtype=np.int64)
        flat = np.asarray(raw["ReturnValue"], dtype=np.float32)

        if len(names) != len(counts) or np.any(counts < 0):
            raise ValueError("Invalid Vertex actor metadata")
        if flat.size != 3 * int(counts.sum()):
            raise ValueError("Vertex count does not match XYZ data")

        vertices = flat.reshape(-1, 3)
        if copy:
            vertices = vertices.copy()
        offsets = np.concatenate(([0], np.cumsum(counts)))

        bundle = {
            "data": vertices,
            "fields": ("x", "y", "z"),
            "actor_names": names,
            "vertex_counts": counts,
            "actor_offsets": offsets,
        }
        if "OutMetadata" in raw:
            metadata = raw["OutMetadata"]
            if isinstance(metadata, (str, bytes, bytearray)):
                metadata = json.loads(metadata)
            if metadata.get("errors"):
                raise RuntimeError(f"Vertex capture is incomplete: {metadata['errors']}")
            chunks = metadata["chunks"]
            if len(chunks) != len(counts):
                raise ValueError("Vertex component metadata does not match captured chunks")
            for index, chunk in enumerate(chunks):
                if (chunk["vertex_count"] != int(counts[index])
                        or chunk["actor_name"] != names[index]):
                    raise ValueError("Vertex metadata and positions belong to different chunks")
            # Each chunk is a visible component/section, not necessarily a
            # distinct actor. A point is (chunk key, section-local vertex index).
            bundle.update({
                "chunks": tuple(chunks),
                "chunk_offsets": offsets,
                "component_paths": tuple(chunk["component_path"] for chunk in chunks),
                "section_indices": np.asarray([chunk["section_index"] for chunk in chunks], dtype=np.int32),
                "topology_ids": tuple(chunk["topology_id"] for chunk in chunks),
                "chunk_keys": tuple((chunk["component_path"], chunk["section_index"], chunk["topology_id"])
                                    for chunk in chunks),
            })
        return SensorFrame(arrays={"vertex": bundle})

    @staticmethod
    def _native_scalar_frame(kind: str, raw: Any, *, copy: bool) -> SensorFrame:
        dtype = np.float64 if kind == "gnss" else np.float32
        data = np.asarray(raw, dtype=dtype).reshape(-1)
        expected = 3 if kind == "gnss" else 7
        if len(data) != expected or not np.isfinite(data).all():
            raise ValueError(f"Invalid {kind} measurement: expected {expected} finite values, got {data}")
        if copy:
            data = data.copy()
        fields = (("latitude_deg", "longitude_deg", "altitude_m") if kind == "gnss" else
                  ("accel_x_m_s2", "accel_y_m_s2", "accel_z_m_s2",
                   "gyro_x_rad_s", "gyro_y_rad_s", "gyro_z_rad_s", "compass_rad"))
        return SensorFrame(arrays={kind: {"data": data, "fields": fields}})

    @staticmethod
    def _optical_flow_frame(handle: SpearSensorHandle, raw_bundle: Mapping[str, Any], *,
                            copy: bool) -> SensorFrame:
        if handle.motion_vector_history is None:
            handle.motion_vector_history = MotionVectorHistory()
        return handle.motion_vector_history.decode(raw_bundle, copy=copy)

    @staticmethod
    def _component_path(channel: SpearSensorChannel) -> str:
        component = channel.component_name or SPEAR_SENSOR_CHANNELS.get(channel.name, channel.name)
        if component.startswith("DefaultSceneRoot."):
            return component
        if not component.endswith("_"):
            component += "_"
        return f"DefaultSceneRoot.{component}"

    @staticmethod
    def _copy_bundle(bundle: Mapping[str, Any], copy: bool) -> Mapping[str, Any]:
        if not copy:
            return bundle["arrays"]
        return {
            key: value.copy() if hasattr(value, "copy") else value
            for key, value in bundle["arrays"].items()
        }

    @staticmethod
    def _rgb_from_native_bgra(arrays: Mapping[str, Any]) -> Mapping[str, Any]:
        """Expose SPEAR's native BGRA render target through the RGB contract."""
        result = dict(arrays)
        pixels = np.asarray(result["data"])
        if pixels.ndim != 3 or pixels.shape[-1] < 3:
            raise ValueError(f"SPEAR RGB data must be HxWx3/4, got {pixels.shape}")
        # USpSceneCaptureComponent2D returns BGRA for final_tone_curve_hdr_.
        # The public MoveAnyX SensorFrame channel is RGB, so normalize once
        # at the backend boundary. Recorders can then perform the usual RGB to
        # OpenCV-BGR conversion without swapping red and blue twice.
        result["data"] = np.ascontiguousarray(pixels[..., [2, 1, 0]])
        return result

    @classmethod
    def _frame_from_bundles(
        cls, bundles: Mapping[str, Mapping[str, Any]], *, copy: bool
    ) -> SensorFrame:
        arrays = {}
        for name, bundle in bundles.items():
            values = cls._copy_bundle(bundle, copy)
            arrays[name] = (
                cls._rgb_from_native_bgra(values) if name == "rgb" else values
            )
        return SensorFrame(arrays=arrays)

    def spawn_sensor(
        self, config: SensorConfig, *, mount: SensorMount | None = None
    ) -> Sensor:
        if config.lens is not None:
            raise NotImplementedError("Explicit calibrated camera lenses are currently implemented by IsaacBackend")
        native_kind = self._native_sensor_kind(config)
        if native_kind is not None and native_kind != SensorType.OPTICAL_FLOW.value:
            return self._spawn_native_ray_sensor(config, native_kind, mount)
        spear_source_config = config
        sensor_config = config
        if native_kind == SensorType.OPTICAL_FLOW.value:
            sensor_config = config if isinstance(config, OpticalFlowSensorConfig) else OpticalFlowSensorConfig(
                name=config.name, width=config.width, height=config.height,
                fov=config.fov, pose=config.pose,
            )
            spear_source_config = SpearSensorConfig(
                name=sensor_config.name, width=sensor_config.width,
                height=sensor_config.height, fov=sensor_config.fov, pose=sensor_config.pose,
                blueprint=SpearSensorBlueprint.UST,
                channels=(SpearSensorChannel(
                    SensorType.RGB, user_scene_texture_names=(MOTION_TEXTURE, DEPTH_TEXTURE),
                    read_primary_pixel_data=True,
                ),),
            )
        spear_config = SpearSensorConfig.from_sensor_config(spear_source_config)
        channels = spear_config.normalized_channels()
        blueprint = spear_config.blueprint.value if hasattr(spear_config.blueprint, "value") else str(spear_config.blueprint)
        if (
            len(channels) == 1
            and channels[0].name == "*"
            and "CameraSensorPathTracer" in blueprint
        ):
            raise ValueError(
                "Path-tracer blueprints contain components with mutually incompatible UE show flags; "
                "select one component explicitly, or request all UST outputs from final_tone_curve_hdr_"
            )
        uclass = self.game.unreal_service.load_class(uclass="AActor", name=blueprint)
        actor = self.game.unreal_service.spawn_actor(
            uclass=uclass, location=spear_config.pose.location, rotation=spear_config.pose.rotation
        )
        if actor is None:
            raise RuntimeError(f"Failed to spawn SPEAR sensor blueprint {blueprint}")

        components: dict[str, Any] = {}
        try:
            if len(channels) == 1 and channels[0].name == "*":
                components = dict(
                    self.game.unreal_service.get_components_by_class_as_dict(
                        actor=actor, uclass="USpSceneCaptureComponent2D"
                    )
                )
            else:
                for channel in channels:
                    component = self.game.unreal_service.get_component_by_name(
                        actor=actor,
                        component_name=self._component_path(channel),
                        uclass="USpSceneCaptureComponent2D",
                    )
                    if component is None:
                        raise RuntimeError(
                            f"SPEAR sensor component not found: {self._component_path(channel)}"
                        )
                    components[channel.name] = component

            self._enable_custom_stencil(components, channels)
            needs_segmentation = any(
                "object_ids" in name or name in {"instance", "seg"}
                for name in components
            )
            if needs_segmentation and not self._segmentation_initialized:
                self.game.segmentation_service.initialize()
                self._segmentation_initialized = True
                self._hide_new_segmentation_manager()

            channel_by_name = {channel.name: channel for channel in channels}
            for name, component in components.items():
                channel = channel_by_name.get(name)
                component.Width = spear_config.width
                component.Height = spear_config.height
                component.FOVAngle = spear_config.fov
                component.bUseSharedMemory = spear_config.use_shared_memory
                component.BufferingMode = spear_config.buffering_mode
                if channel is not None:
                    if MOTION_TEXTURE in channel.user_scene_texture_names:
                        self._configure_motion_texture(component)
                    component.UserSceneTextureNames = list(channel.user_scene_texture_names)
                    component.bReadPrimaryPixelData = channel.read_primary_pixel_data
                component.Initialize()
                component.initialize_sp_funcs()
        except Exception:
            for component in components.values():
                try:
                    component.terminate_sp_funcs()
                    component.Terminate()
                except Exception:
                    pass
            self.game.unreal_service.destroy_actor(actor=actor)
            raise

        sensor = self._create_sensor(SpearSensorHandle(
            actor=actor, components=components,
            native_kind=SensorType.OPTICAL_FLOW.value if native_kind == SensorType.OPTICAL_FLOW.value else None,
        ), sensor_config)
        if mount is not None:
            try:
                self.attach_sensor(sensor, mount)
            except Exception:
                self.destroy_sensor(sensor)
                raise
        return sensor

    def _configure_motion_texture(self, component):
        """Register the MoveAnyX native-velocity material with SPEAR's UST reader."""
        descriptions = component.get_property_value("UserSceneTextureMaterialDescs")
        for key, asset, internal_name in (
            (MOTION_TEXTURE, "PPM_GroundTruthMotion", "MoveAnyXGroundTruthMotion"),
            (DEPTH_TEXTURE, "PPM_GroundTruthMotionDepth", "MoveAnyXGroundTruthMotionDepth"),
        ):
            asset_path = f"/MoveAnyX/Materials/{asset}.{asset}"
            material = self.game.unreal_service.load_object(uclass="UMaterial", name=asset_path)
            if material is None:
                raise RuntimeError("MoveAnyX native motion materials are missing. Reinstall the UE plugin.")
            descriptions[key] = dict(
                material=f"/Script/Engine.Material'{asset_path}'", internalName=internal_name,
                resolutionDivisorWidth=1, resolutionDivisorHeight=1,
            )
        component.set_property_value("UserSceneTextureMaterialDescs", descriptions)
        configured = component.get_property_value("UserSceneTextureMaterialDescs")
        if MOTION_TEXTURE not in configured or DEPTH_TEXTURE not in configured:
            raise RuntimeError("SPEAR did not register the motion/depth render textures")

    def get_sensor_actor(self, sensor: Sensor) -> Any:
        return self._get_sensor_handle(sensor).actor

    def _resolve_actor(self, target: Any) -> Any:
        if isinstance(target, Humanoid):
            return self._get_humanoid_handle(target)
        if isinstance(target, Sensor):
            return self._get_sensor_handle(target).actor
        return target

    def attach_sensor(self, sensor: Sensor, mount: SensorMount) -> None:
        from .mount_frames import mount_kind

        mount.validate()
        target_actor = self._resolve_actor(mount.target)
        if mount_kind(mount):
            service = self.game.unreal_service
            if mount.component_name:
                mesh = service.get_component_by_name(
                    actor=target_actor, component_name=mount.component_name,
                    uclass="USkinnedMeshComponent", include_from_child_actors=True)
            else:
                mesh = service.get_component_by_class(
                    actor=target_actor, uclass="USkinnedMeshComponent")
            if mesh is not None:
                self.attach_skeletal_sensor(sensor, mesh, mount)
                return
            if mount.view:
                raise ValueError("Semantic sensor views require a skinned component")
        handle = self._get_sensor_handle(sensor)
        sensor_actor = handle.actor
        if handle.mount_driver is not None:
            self.game.unreal_service.destroy_actor(actor=handle.mount_driver)
            handle.mount_driver = None
        if mount.tracking == "smpl":
            sensor_actor.K2_DetachFromActor(
                LocationRule="KeepWorld",
                RotationRule="KeepWorld",
                ScaleRule="KeepWorld",
            )
            mount_class = self.game.unreal_service.load_class(
                uclass="AActor", name="/Script/MoveAnyX.SensorMountActor"
            )
            driver = self.game.unreal_service.spawn_actor(uclass=mount_class)
            if driver is None:
                raise RuntimeError("Failed to spawn the SMPL sensor mount driver")
            configured = driver.ConfigureBoneMount(
                InSensorActor=sensor_actor,
                InTargetActor=target_actor,
                InComponentName=mount.component_name or "None",
                InBoneName=mount.socket_name,
                InOffsetLocation=mount.pose.location,
                InOffsetRotation=mount.pose.rotation,
                bInApplySMPLAxisCorrection=mount.apply_smpl_axis_correction,
                bInUseHeadEyeMidpoint=mount.use_head_eye_midpoint,
            )
            if not configured:
                self.game.unreal_service.destroy_actor(actor=driver)
                raise RuntimeError(f"Could not track bone {mount.socket_name!r}")
            # ConfigureBoneMount attaches the Sensor Actor itself to the
            # skeletal bone. The helper is one-shot and does not remain in the
            # runtime transform chain.
            self.game.unreal_service.destroy_actor(actor=driver)
            handle.mount_driver = None
            return
        if mount.component_name or mount.socket_name:
            if mount.component_name:
                parent = self.game.unreal_service.get_component_by_name(
                    actor=target_actor,
                    component_name=mount.component_name,
                    uclass="USceneComponent",
                    include_from_child_actors=True,
                )
            else:
                parent = self.game.unreal_service.get_component_by_class(
                    actor=target_actor, uclass="USkeletalMeshComponent"
                )
            if parent is None:
                label = mount.component_name or "USkeletalMeshComponent"
                raise RuntimeError(f"Attachment component not found: {label}")
            self.attach_sensor_to_component(sensor, parent, mount)
        else:
            attached = sensor_actor.K2_AttachToActor(
                ParentActor=target_actor, SocketName="None", LocationRule="KeepRelative",
                RotationRule="KeepRelative", ScaleRule="KeepRelative", bWeldSimulatedBodies=False)
            if attached is False:
                raise RuntimeError("Unreal rejected the sensor attachment")
            self.set_sensor_pose(sensor, mount.pose, relative=True)

    def attach_sensor_to_component(self, sensor, parent, mount):
        attached = self.get_sensor_actor(sensor).K2_AttachToComponent(
            Parent=parent, SocketName=mount.socket_name or "None", LocationRule="KeepRelative",
            RotationRule="KeepRelative", ScaleRule="KeepRelative", bWeldSimulatedBodies=False)
        if attached is False:
            raise RuntimeError("Unreal rejected the sensor attachment")
        self.set_sensor_pose(sensor, mount.pose, relative=True)

    def attach_skeletal_sensor(self, sensor, mesh, mount):
        """Install a fixed anatomy-to-bone transform on the active representation."""
        from dataclasses import replace
        from .mount_frames import native_basis_in_centimetres, resolve_mount_frame, socket_exists

        if mesh is None:
            raise ValueError("Skeletal sensor mounting requires a skinned component")
        socket, bind = resolve_mount_frame(mesh, mount)
        if not socket:
            self.attach_sensor_to_component(sensor, mesh, replace(mount, socket_name=socket))
            return
        if bind is None and not socket_exists(mesh, socket):
            raise ValueError(f"Skeleton has no socket or bone named {socket!r}")
        world = mesh.GetSocketTransform(InSocketName=socket, TransformSpace="RTS_World", as_dict=True)
        position, rotation = (native_basis_in_centimetres(world, mount.pose) if bind is None
                              else bind.world_pose(world, mount.pose))
        handle = self._get_sensor_handle(sensor)
        attached = handle.actor.K2_AttachToComponent(
            Parent=mesh, SocketName=socket, LocationRule="KeepWorld",
            RotationRule="KeepWorld", ScaleRule="KeepWorld", bWeldSimulatedBodies=False)
        if attached is False:
            raise RuntimeError("Unreal rejected the skeletal sensor attachment")
        handle.actor.K2_SetActorLocationAndRotation(
            NewLocation=position, NewRotation=rotation, bSweep=False, bTeleport=True)
        handle.actor.SetActorScale3D(NewScale3D=dict(X=1., Y=1., Z=1.))

    def set_sensor_pose(self, sensor: Sensor, pose: SensorPose, *, relative: bool = False) -> None:
        actor = self._get_sensor_handle(sensor).actor
        if relative:
            actor.K2_SetActorRelativeLocation(NewRelativeLocation=pose.location, bSweep=False, bTeleport=True)
            actor.K2_SetActorRelativeRotation(NewRelativeRotation=pose.rotation, bSweep=False, bTeleport=True)
        else:
            actor.K2_SetActorLocationAndRotation(
                NewLocation=pose.location,
                NewRotation=pose.rotation,
                bSweep=False,
                bTeleport=True,
            )

    def _enable_custom_stencil(self, component_names, channels) -> None:
        # Validate the startup pass; changing it here would re-register the world.
        # Mesh RenderCustomDepth / stencil IDs remain explicitly caller-owned.
        requested = any("custom_stencil" in name for name in component_names) or any(
            "custom_stencil" in self._component_path(channel) for channel in channels)
        if requested:
            kismet = self.game.get_unreal_object(uclass="UKismetSystemLibrary")
            mode = int(kismet.GetConsoleVariableIntValue(VariableName="r.CustomDepth"))
            if mode != 3:
                raise RuntimeError(
                    "custom_stencil requires r.CustomDepth=3 before world initialization. "
                    "Restart through Simulator or configure the engine startup setting. "
                    "Changing it during capture re-registers all scene components and resets animation samplers.")

    def _hide_new_segmentation_manager(self) -> None:
        """RGB/depth/etc cameras may predate the first instance camera.

        SPEAR initializes HiddenActors once, so backfill the new manager actor
        itself (not just its current components) to include future proxies too.
        Preserve user hide lists and leave object-ID show-only cameras alone.
        """
        import spear
        manager = self.game.segmentation_service.proxy_component_manager
        manager_id = spear.to_handle(manager)
        for sensor in tuple(self._sensors):
            for component in self._get_sensor_handle(sensor).components.values():
                proxy_class = component.get_property_value("MeshProxyComponentManagerClass", as_value=True)
                if spear.to_handle(proxy_class) != 0:
                    continue
                hidden = component.get_property_value("HiddenActors", as_value=True)
                if manager_id not in [spear.to_handle(actor) for actor in hidden]:
                    component.set_property_value("HiddenActors", [*hidden, manager])

    def _sync_instance_geometry(self, handle: SpearSensorHandle) -> None:
        if any("object_ids" in name or name in {"instance", "seg"}
               for name in handle.components):
            # A caller can edit replay poses while UE is paused. Synchronize
            # the final pose before scheduling render/readback, not next tick.
            self.game.segmentation_service.proxy_component_manager.SyncMeshProxyGeometry()

    def capture_sensor(self, sensor: Sensor, *, copy: bool = True) -> SensorFrame:
        handle = self._get_sensor_handle(sensor)
        if handle.native_kind == "vertex": 
            raw = handle.actor.CaptureVerticesWithMetadata(as_dict=True)
            return self._native_vertex_frame(raw, copy=copy)
        if handle.native_kind == "lidar":
            return self._native_ray_frame("lidar", handle.actor.CaptureLidarWithMetadata(as_dict=True), copy=copy)
        if handle.native_kind == "radar":
            return self._native_ray_frame("radar", handle.actor.CaptureRadarWithMetadata(as_dict=True), copy=copy)
        if handle.native_kind in {"gnss", "imu"}:
            raw = handle.actor.CaptureGnss() if handle.native_kind == "gnss" else handle.actor.CaptureImu()
            return self._native_scalar_frame(handle.native_kind, raw, copy=copy)
        self._sync_instance_geometry(handle)
        bundles = {name: component.read_pixels() for name, component in handle.components.items()}
        if handle.native_kind == "optical_flow":
            return self._optical_flow_frame(handle, bundles["rgb"], copy=copy)
        return self._frame_from_bundles(bundles, copy=copy)

    def refine_point_track_visibility(self, vertex_sensor, tracks, *, depth_m, instance_ids, descriptions):
        """Same-frame sparse geometry check; no camera/frame changes."""
        from moveanyx.capture.point_tracking import refine_subpixel_visibility
        if self.instance._engine_service._frame_state != "executing_end_frame":
            raise RuntimeError("Visibility refinement must run in after_step")
        paths={}
        for d in descriptions:
            if d.get("bIsValid") and d["rawId"]:
                # Unreal names identify the component; recover its full path
                # from the target chunks when possible, otherwise descriptors.
                for c in tracks['chunks']:
                    if c['actor_name']==d['actorUnrealName'] and c['component_path'].rsplit('.',1)[-1]==d['componentUnrealName']:
                        paths.setdefault(c['component_path'],[]).append(int(d['rawId']))
        def trace(origin,ends):
            native=self.get_sensor_actor(vertex_sensor)
            raw=native.TraceVisibilityRays(Origin=dict(zip('XYZ',origin.tolist())),
                EndPoints=[dict(zip('XYZ',p)) for p in ends.tolist()],as_dict=True)
            metadata=raw['OutMetadata']
            if isinstance(metadata,str):metadata=json.loads(metadata)
            # The centre ray can hit ordinary scene geometry. Resolve only
            # those few paths through UE instead of serializing every component.
            for path in set(raw['OutComponentPaths']):
                if path and path not in paths:
                    actor_name,component_name=path.rsplit(':',1)[-1].split('.')[-2:]
                    paths[path]=[int(d['rawId']) for d in descriptions if d.get('bIsValid')
                        and d['actorUnrealName']==actor_name and d['componentUnrealName']==component_name]
            return raw['ReturnValue'],raw['OutComponentPaths'],metadata
        return refine_subpixel_visibility(tracks,depth_m=depth_m,instance_ids=instance_ids,
            component_ids_by_path=paths,trace=trace)

    def capture_point_tracks(self, vertex_sensor: Sensor, camera_sensor: Sensor,
                             *, copy: bool = True, depth_tolerance_m: float = .02) -> SensorFrame:
        """Capture same-frame 3D vertices and conservative 2D raster visibility.

        Call in SpearBackend.step_world(after_step=...), after replay/IK and
        UE end-of-frame render-state updates, to avoid stale visibility readback.
        Camera must provide aligned, SingleBuffered instance and ray-depth
        channels. Unknown boundary labels have visibility_valid=False.
        """
        import spear
        from moveanyx.capture.point_tracking import build_point_tracks

        if self.instance._engine_service._frame_state != "executing_end_frame":
            raise RuntimeError("capture_point_tracks must run in step_world(after_step=...) for current-frame render state")

        handle = self._get_sensor_handle(camera_sensor)
        if self._get_sensor_handle(vertex_sensor).native_kind != "vertex":
            raise ValueError("vertex_sensor must be a VertexSensorActor")
        if "instance" not in handle.components or "depth" not in handle.components:
            raise ValueError("Point tracking needs camera instance and depth channels")
        if SpearSensorConfig.from_sensor_config(camera_sensor.config).buffering_mode != "SingleBuffered":
            raise ValueError("Point tracking requires SingleBuffered camera readback")
        component = handle.components["instance"]
        def pose(c):
            location = c.K2_GetComponentLocation()
            location = {str(k).lower(): v for k, v in location.get("ReturnValue", location).items()}
            rotation = c.K2_GetComponentRotation()
            rotation = {str(k).lower(): v for k, v in rotation.get("ReturnValue", rotation).items()}
            return ([location[k] for k in ("x", "y", "z")],
                    [rotation[k] for k in ("pitch", "yaw", "roll")], float(c.FOVAngle.get()))
        location, rotation, fov = pose(component)
        depth_location, depth_rotation, depth_fov = pose(handle.components["depth"])
        if (not np.allclose(location, depth_location, atol=1e-5)
                or not np.allclose(rotation, depth_rotation, atol=1e-5)
                or not np.isclose(fov, depth_fov)):
            raise ValueError("Instance and depth camera projections are not aligned")
        self.game.segmentation_service.update()
        vertices = self.capture_sensor(vertex_sensor, copy=copy).arrays["vertex"]
        images = self.capture_sensor(camera_sensor, copy=copy)
        raw_ids = spear.rendering.get_object_ids_bgra_uint8_as_uint32(
            object_ids_bgra_uint8=np.asarray(images.data("instance")))
        depth = np.asarray(images.data("depth")).squeeze()
        if depth.ndim == 3:
            depth = depth[..., 0]
        raw_ids = np.asarray(raw_ids).reshape(depth.shape)
        component_ids = {}
        for desc in self.game.segmentation_service.get_mesh_proxy_geometry_descs(as_raw=True):
            if desc.get("bIsValid") and int(desc["rawId"]) != 0:
                key = (desc["actorUnrealName"], desc["componentUnrealName"])
                component_ids.setdefault(key, []).append(int(desc["rawId"]))
        tracks = build_point_tracks(vertices, component_ids=component_ids,
            camera_location_cm=location, camera_rotation_deg=rotation,
            horizontal_fov_deg=fov, depth_m=depth, instance_ids=raw_ids,
            depth_tolerance_m=depth_tolerance_m)
        tracks=self.refine_point_track_visibility(vertex_sensor,tracks,depth_m=depth,instance_ids=raw_ids,
            descriptions=self.game.segmentation_service.get_mesh_proxy_geometry_descs(as_raw=True))
        return SensorFrame(arrays={**images.arrays, "vertex": vertices, "point_tracking": tracks})

    def capture_sensor_async(self, sensor: Sensor, *, copy: bool = True) -> SensorCaptureFuture:
        handle = self._get_sensor_handle(sensor)
        if handle.native_kind is not None:
            if handle.native_kind == "vertex":        
                future = handle.actor.call_async.CaptureVerticesWithMetadata(as_dict=True)
                return SensorCaptureFuture({"vertex": future}, 
                    lambda values: self._native_vertex_frame(values["vertex"], copy=copy),
                )
            if handle.native_kind == "optical_flow":
                # Resolve after rendering so that sensors and poses share a frame.
                return SensorCaptureFuture({}, lambda _: self.capture_sensor(sensor, copy=copy))
            if handle.native_kind in {"lidar", "radar"}:
                method = (handle.actor.call_async.CaptureLidarWithMetadata if handle.native_kind == "lidar"
                          else handle.actor.call_async.CaptureRadarWithMetadata)
                return SensorCaptureFuture({handle.native_kind: method(as_dict=True)},
                    lambda values: self._native_ray_frame(handle.native_kind, values[handle.native_kind], copy=copy))
            kind = handle.native_kind
            methods = {"gnss": handle.actor.call_async.CaptureGnss,
                       "imu": handle.actor.call_async.CaptureImu}
            return SensorCaptureFuture(
                {kind: methods[kind]()},
                lambda values: self._native_scalar_frame(kind, values[kind], copy=copy),
            )
        self._sync_instance_geometry(handle)
        futures = {
            name: component.call_async.read_pixels()
            for name, component in handle.components.items()
        }
        return SensorCaptureFuture(
            futures, lambda bundles: self._frame_from_bundles(bundles, copy=copy)
        )

    def capture_sensor_trajectory(
        self,
        sensor: Sensor,
        poses: Iterable[SensorPose | Mapping[str, float] | Any],
        *,
        relative: bool = False,
        single_step: bool = True,
        copy: bool = True,
    ) -> list[SensorFrame]:
        frames: list[SensorFrame] = []
        for value in poses:
            pose = SensorPose.from_value(value)
            with self._instance.begin_frame():
                self.set_sensor_pose(sensor, pose, relative=relative)
                future = self.capture_sensor_async(sensor, copy=copy)
            with self._instance.end_frame(single_step=single_step):
                frames.append(future.get())
        return frames

    def destroy_sensor(self, sensor: Sensor) -> None:
        handle = self._get_sensor_handle(sensor)
        for component in handle.components.values():
            component.terminate_sp_funcs()
            component.Terminate()
        if not self.game.unreal_service.destroy_actor(actor=handle.actor):
            raise RuntimeError("Failed to destroy sensor actor")
        if handle.mount_driver is not None:
            self.game.unreal_service.destroy_actor(actor=handle.mount_driver)
        self.invalidate_sensor(sensor)

    def attach_vertex_tag(self, actor: Any) -> None:
        handle = self._resolve_actor(actor)
        tags = handle.Tags.get()
        if "VertexTrackActor" not in tags:
            handle.Tags = tags + ["VertexTrackActor"]

    def remove_vertex_tag(self, actor: Any) ->None:
        handle = self._resolve_actor(actor)
        tags = handle.Tags.get()
        handle.Tags = [tag for tag in tags if tag != "VertexTrackActor"]
            
