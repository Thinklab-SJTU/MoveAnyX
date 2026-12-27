"""SPEAR-only camera blueprint and transport configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Mapping

from ...humanoid import HumanoidConfig
from ...sensor import SensorConfig, SensorType


if TYPE_CHECKING:
    from moveanyx.hoi.profiled import ProfiledHoiBody


DEFAULT_HUMANOID_CLASS_PATH = "/Game/SMPLCharacter.SMPLCharacter_C"


@dataclass(frozen=True)
class SpearHumanoidConfig(HumanoidConfig):
    """Unreal/SPEAR assets used to construct one humanoid."""

    actor_class_path: str = DEFAULT_HUMANOID_CLASS_PATH
    skeletal_mesh_path: str | None = None
    animation_blueprint_class_path: str | None = None
    mesh_component_name: str | None = None
    capsule_radius_cm: float | None = None
    animation_assets: Mapping[str, str] = field(default_factory=dict)
    navigation_profile_path: str | None = None
    locomotion_catalog_path: str | None = None
    hoi_body: ProfiledHoiBody | None = None
    ground_mesh_by_sole: bool = False

    @classmethod
    def from_locomotion_bank(
        cls, name: str, bindings: Mapping[str, Mapping[str, str]], *, terrain: bool = True
    ) -> SpearHumanoidConfig:
        """Load the mesh, gait, turns and optional native terrain stack as one unit.

        A missing entry must not silently bind the source character's blueprint.
        Flat Navigate uses its own single-node player instead of a terrain graph.
        """
        entry = bindings[name]
        fields = ("mesh", "walk", "profile") + (("anim", "catalog") if terrain else ())
        for key in fields:
            if not isinstance(entry.get(key), str) or not entry[key].startswith("/Game/"):
                raise ValueError(f"Missing or invalid {key} asset in locomotion bank for {name}")
        config = cls(name=name, actor_class_path="/Script/Engine.Character",
                     skeletal_mesh_path=entry["mesh"], animation_assets={"walk_forward": entry["walk"]},
                     navigation_profile_path=entry["profile"],
                     ground_mesh_by_sole=not terrain,
                     animation_blueprint_class_path=entry["anim"] if terrain else None,
                     locomotion_catalog_path=entry["catalog"] if terrain else None)
        config.validate()
        return config

    @classmethod
    def from_humanoid_config(cls, config: HumanoidConfig) -> SpearHumanoidConfig:
        if isinstance(config, cls):
            return config
        return cls(
            name=config.name,
            anim_transition=config.anim_transition,
            ground_contact_clearance=config.ground_contact_clearance,
            turn_rate_degrees_per_second=config.turn_rate_degrees_per_second,
        )

    def validate(self) -> None:
        super().validate()
        if not self.actor_class_path:
            raise ValueError("SPEAR humanoid actor_class_path cannot be empty")
        for value, label in (
            (self.skeletal_mesh_path, "skeletal_mesh_path"),
            (self.animation_blueprint_class_path, "animation_blueprint_class_path"),
            (self.mesh_component_name, "mesh_component_name"),
            (self.navigation_profile_path, "navigation_profile_path"),
            (self.locomotion_catalog_path, "locomotion_catalog_path"),
        ):
            if value is not None and not value:
                raise ValueError(f"SPEAR humanoid {label} cannot be empty")
        for action, path in self.animation_assets.items():
            if not action or not path:
                raise ValueError("SPEAR animation mappings need non-empty action names and paths")
        if self.capsule_radius_cm is not None and self.capsule_radius_cm <= 0.0:
            raise ValueError("SPEAR humanoid capsule_radius_cm must be positive")


class SpearSensorBlueprint(str, Enum):
    """Camera sensor blueprints shipped by SPEAR."""

    STANDARD = "/SpContent/Blueprints/BP_CameraSensor.BP_CameraSensor_C"
    UST = "/SpContent/Blueprints/BP_CameraSensor_UST.BP_CameraSensor_UST_C"
    PATH_TRACER = "/SpContent/Blueprints/BP_CameraSensorPathTracer.BP_CameraSensorPathTracer_C"
    PATH_TRACER_UST = "/SpContent/Blueprints/BP_CameraSensorPathTracer_UST.BP_CameraSensorPathTracer_UST_C"
    MULTI_VIEW_13 = "/SpContent/Blueprints/BP_CameraSensorMultiView_13.BP_CameraSensorMultiView_13_C"
    MULTI_VIEW_33 = "/SpContent/Blueprints/BP_CameraSensorMultiView_33.BP_CameraSensorMultiView_33_C"


@dataclass(frozen=True)
class SpearSensorChannel:
    """One SPEAR SceneCapture component and its optional UST readbacks."""

    sensor_type: SensorType | str
    component_name: str | None = None
    user_scene_texture_names: tuple[str, ...] = ()
    read_primary_pixel_data: bool = True

    @property
    def name(self) -> str:
        return self.sensor_type.value if isinstance(self.sensor_type, SensorType) else str(self.sensor_type)


@dataclass(frozen=True)
class SpearSensorConfig(SensorConfig):
    """SPEAR provider options layered on the generic SensorConfig."""

    channels: tuple[SpearSensorChannel | SensorType | str, ...] = (SensorType.RGB,)
    blueprint: SpearSensorBlueprint | str = SpearSensorBlueprint.STANDARD
    use_shared_memory: bool = True
    buffering_mode: str = "SingleBuffered"

    @classmethod
    def from_sensor_config(cls, config: SensorConfig) -> SpearSensorConfig:
        if isinstance(config, cls):
            return config
        return cls(
            name=config.name,
            channels=config.channels,
            width=config.width,
            height=config.height,
            fov=config.fov,
            pose=config.pose,
        )

    def normalized_channels(self) -> tuple[SpearSensorChannel, ...]:
        self.validate()
        channels = tuple(
            item if isinstance(item, SpearSensorChannel) else SpearSensorChannel(item)
            for item in self.channels
        )
        names = [channel.name for channel in channels]
        if any(not name for name in names):
            raise ValueError("sensor channel names cannot be empty")
        if len(names) != len(set(names)):
            raise ValueError("sensor channel names must be unique")
        if not self.buffering_mode:
            raise ValueError("SPEAR buffering mode cannot be empty")
        return channels

    def channel_names(self) -> tuple[str, ...]:
        return tuple(channel.name for channel in self.normalized_channels())
