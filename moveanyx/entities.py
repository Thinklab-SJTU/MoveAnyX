"""Ordinary scene resources and poses, independent of simulator handles."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class EntityPose:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0

    def validate(self):
        if not all(isfinite(v) for v in (self.x,self.y,self.z,self.pitch,self.yaw,self.roll)):
            raise ValueError('Entity pose must be finite (world cm/degrees, actor origin)')

    @property
    def location(self):return dict(X=self.x,Y=self.y,Z=self.z)

    @property
    def rotation(self):return dict(Pitch=self.pitch,Yaw=self.yaw,Roll=self.roll)


@dataclass(frozen=True)
class ActorResource:
    kind: str
    asset: str = ''
    size_cm: tuple[float,float,float] = (100.,100.,100.)
    collision: bool = True
    # Location of the geometry used to build a centred interaction mesh.
    geometry_source: str | None = None

    def validate(self):
        if self.kind not in {'class','box','static_mesh','usd'}:raise ValueError('Unknown actor resource kind')
        if self.kind != 'box' and not self.asset:raise ValueError('Actor resource requires an asset identifier')
        if self.geometry_source is not None and (self.kind!='static_mesh' or not self.geometry_source):
            raise ValueError('A geometry source is only valid for an explicit static mesh')
        if len(self.size_cm)!=3 or any(not isfinite(x) or x<=0 for x in self.size_cm):
            raise ValueError('Actor dimensions must be positive and finite cm')


@dataclass(frozen=True)
class EntityState:
    pose: EntityPose
    visible: bool
    collision: bool | None
    valid: bool = True
