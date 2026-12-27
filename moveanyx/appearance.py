"""Backend-independent visual appearance; geometry and physical properties are excluded."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
import random
from typing import Sequence


@dataclass(frozen=True)
class ObjectAppearance:
    name: str = 'default'
    base_color: tuple[float, float, float] = (1., 1., 1.)
    base_color_texture: str | Path | None = None
    roughness: float = .6
    roughness_texture: str | Path | None = None
    metallic: float = 0.
    uv_mapping: str = 'box'
    source_uv_mesh: str | Path | None = None
    texture_size_cm: float = 30.
    uv_scale: tuple[float, float] = (1., 1.)
    uv_offset: tuple[float, float] = (0., 0.)
    uv_rotation_degrees: float = 0.
    seed: int | None = None

    def validate(self):
        if not self.name.strip():
            raise ValueError('Appearance name must not be empty')
        for label, values, length in [('base_color',self.base_color,3),
                                      ('uv_scale',self.uv_scale,2),('uv_offset',self.uv_offset,2)]:
            if len(values)!=length or not all(math.isfinite(float(x)) for x in values):
                raise ValueError(f'Invalid {label}')
        if not all(0<=float(x)<=1 for x in self.base_color):
            raise ValueError('base_color must be linear RGB in [0,1]')
        if not all(float(x)>0 for x in self.uv_scale):
            raise ValueError('uv_scale must be positive')
        for key in ('roughness','metallic'):
            value=float(getattr(self,key))
            if not math.isfinite(value) or not 0<=value<=1:
                raise ValueError(f'{key} must be in [0,1]')
        if not math.isfinite(self.texture_size_cm) or self.texture_size_cm<=0:
            raise ValueError('texture_size_cm must be positive')
        if not math.isfinite(self.uv_rotation_degrees):
            raise ValueError('Invalid UV rotation')
        if self.uv_mapping not in ('box','source_uv'):
            raise ValueError('uv_mapping must be box or source_uv')
        if self.uv_mapping=='source_uv' and self.source_uv_mesh is None:
            raise ValueError('source_uv requires its original OBJ')
        for key in ('base_color_texture','roughness_texture','source_uv_mesh'):
            value=getattr(self,key)
            if value is not None and not Path(value).expanduser().is_file():
                raise FileNotFoundError(value)
        if self.seed is not None and (not isinstance(self.seed,int) or isinstance(self.seed,bool)):
            raise ValueError('seed must be an integer')

    def to_payload(self):
        self.validate()
        value=asdict(self)
        hashes={}
        for key in ('base_color_texture','roughness_texture','source_uv_mesh'):
            if value[key] is not None:
                path=Path(value[key]).expanduser().resolve()
                value[key]=str(path)
                hashes[key]=hashlib.sha256(path.read_bytes()).hexdigest()
        value['asset_sha256']=hashes
        return value

    @classmethod
    def from_payload(cls,value):
        data=dict(value)
        expected=data.pop('asset_sha256',{})
        result=cls(**data)
        actual=result.to_payload()['asset_sha256']
        if actual!=expected:
            raise ValueError('Appearance assets changed between caller and renderer')
        return result


@dataclass(frozen=True)
class ObjectAppearanceRandomizer:
    """Sample once per episode, then reuse the returned immutable specification."""
    appearances: Sequence[ObjectAppearance]
    brightness_range: tuple[float,float] = (.8,1.)
    roughness_range: tuple[float,float] = (.45,.85)
    uv_scale_range: tuple[float,float] = (.8,1.25)

    def sample(self,seed: int) -> ObjectAppearance:
        from dataclasses import replace
        if not isinstance(seed,int) or isinstance(seed,bool):
            raise ValueError('seed must be an integer')
        if not self.appearances:
            raise ValueError('At least one appearance is required')
        for label,limits in [('brightness',self.brightness_range),('roughness',self.roughness_range),
                             ('uv_scale',self.uv_scale_range)]:
            if (len(limits)!=2 or not all(math.isfinite(x) for x in limits)
                    or limits[0]<=0 or limits[0]>limits[1]
                    or (label!='uv_scale' and limits[1]>1)):
                raise ValueError(f'Invalid {label} sampling range')
        rng=random.Random(seed)
        original=rng.choice(tuple(self.appearances))
        brightness=rng.uniform(*self.brightness_range)
        scale=rng.uniform(*self.uv_scale_range)
        result=replace(original,seed=seed,
                       base_color=tuple(x*brightness for x in original.base_color),
                       roughness=rng.uniform(*self.roughness_range),
                       uv_scale=tuple(x*scale for x in original.uv_scale),
                       uv_offset=(rng.random(),rng.random()))
        result.validate()
        return result
