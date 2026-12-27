"""Small, serializable episode declarations shared by all public examples."""
from dataclasses import dataclass, field
from typing import Mapping

from ..sensor import SensorPose
from ..tasks import Sequence


@dataclass(frozen=True)
class Person:
    name: str = 'ego'
    position: tuple = (-350., -250., 0.)  # ground point, cm


@dataclass(frozen=True)
class Box:
    name: str
    position: tuple                     # geometric centre, cm
    size_cm: tuple


@dataclass(frozen=True)
class HiPHIReference:
    sample: str                        # relative to the resource bundle
    cycle: int = 3
    speed_cm_s: float = 80.
    foot_lock: bool = True


@dataclass(frozen=True)
class HiPHICollection:
    dataset: str = 'HiPHI'
    object_mesh: str = 'searched_hoi_nav/compact_cuboid_40x25x20cm.obj'
    speed_cm_s: float | None = None
    walking_seconds: float | None = 4.
    max_height_error_cm: float = 12.5
    max_size_ratio: float = 2.6
    max_standoff_cm: float = 65.
    foot_lock: bool = False
    object_category: str = 'box'
    travel_direction: str = 'any'
    require_two_hands: bool = True
    max_size_difference_cm: float | None = None
    task_hand_pose_policy: str | None = None
    extra_hand: bool = False


@dataclass(frozen=True)
class Assets:
    animations: tuple[str, ...] = ()
    references: Mapping[str, HiPHIReference] = field(default_factory=dict)
    collections: Mapping[str, HiPHICollection] = field(default_factory=dict)


@dataclass(frozen=True)
class Camera:
    name: str
    pose: SensorPose
    target: str | None = None
    view: str | None = None
    fov: float = 75.


@dataclass(frozen=True)
class Capture:
    cameras: tuple[Camera, ...]
    every_n_frames: int = 1
    width: int = 800
    height: int = 600


@dataclass(frozen=True)
class Episode:
    name: str
    assets: Assets
    entities: tuple[Person | Box, ...]
    tasks: Sequence
    capture: Capture
    max_frames: int = 2000

    def validate(self):
        import math
        from ..tasks import task_to_dict
        names = [entity.name for entity in self.entities]
        names += [camera.name for camera in self.capture.cameras]
        if len(names) != len(set(names)):
            raise ValueError('Entity and camera names must be unique')
        for entity in self.entities:
            if not entity.name or len(entity.position) != 3:
                raise ValueError('Entities require a name and an XYZ position')
            if isinstance(entity, Box) and (len(entity.size_cm) != 3 or
                    any(not math.isfinite(v) or v <= 0 for v in entity.size_cm)):
                raise ValueError('Box dimensions must be three positive finite centimetre values')
        for camera in self.capture.cameras:
            if camera.target is not None and camera.target not in names:
                raise ValueError(f'Unknown mount target: {camera.target}')
            if camera.target is not None and camera.view not in {'first_person','third_person'}:
                raise ValueError('Episode body cameras require an explicit semantic view')
        if not isinstance(self.tasks, Sequence) or not self.tasks.tasks:
            raise ValueError('Episode.tasks must be a nonempty Sequence')
        if self.capture.every_n_frames < 1 or self.max_frames < 1:
            raise ValueError('Sampling interval and frame limit must be positive')
        keys = (*self.assets.animations, *self.assets.references, *self.assets.collections)
        if len(keys) != len(set(keys)):
            raise ValueError('Episode resource keys must be unique')
        task_to_dict(self)  # reject callbacks/native handles/nonfinite numbers
