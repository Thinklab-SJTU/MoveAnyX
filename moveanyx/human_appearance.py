"""Backend-independent appearance for an untextured SMPL-X surface.

The fitted body remains unchanged. A template-topology layout assigns skin,
close-fitting sportswear and socks; rest-space UVs deform with the surface.
"""
from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
import random


@dataclass(frozen=True)
class HumanAppearance:
    surface_layout: str | Path
    seed: int = 0
    skin_color_srgb: tuple[float,float,float] = (.62,.43,.32)
    top_color_srgb: tuple[float,float,float] = (.20,.32,.44)
    bottom_color_srgb: tuple[float,float,float] = (.14,.17,.20)
    socks_color_srgb: tuple[float,float,float] = (.12,.12,.13)
    fabric_pattern: str = 'weave'
    texture_size_cm: float = 20.
    style: str = 'close_fitting_sportswear'

    def validate(self):
        if self.style!='close_fitting_sportswear':
            raise ValueError('Only geometry-preserving close-fitting sportswear is supported')
        if self.fabric_pattern not in ('weave','heather'):
            raise ValueError('Unknown fabric pattern')
        if not isinstance(self.seed,int) or isinstance(self.seed,bool):
            raise ValueError('Human appearance seed must be an integer')
        for name in ('skin_color_srgb','top_color_srgb','bottom_color_srgb','socks_color_srgb'):
            color=getattr(self,name)
            if len(color)!=3 or not all(math.isfinite(x) and 0<=x<=1 for x in color):
                raise ValueError('Invalid sRGB color: '+name)
        if not math.isfinite(self.texture_size_cm) or self.texture_size_cm<=0:
            raise ValueError('Invalid fabric tile size')
        if not Path(self.surface_layout).expanduser().is_file():
            raise FileNotFoundError(self.surface_layout)

    def to_payload(self):
        self.validate()
        payload=asdict(self)
        path=Path(self.surface_layout).expanduser().resolve()
        payload['surface_layout']=str(path)
        payload['surface_layout_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        return payload

    @classmethod
    def from_payload(cls,payload):
        data=dict(payload)
        expected=data.pop('surface_layout_sha256')
        result=cls(**data)
        if result.to_payload()['surface_layout_sha256']!=expected:
            raise ValueError('Human surface layout changed between caller and renderer')
        return result


def sample_human_appearance(seed, surface_layout):
    """Natural skin tones and coordinated clothing palettes; no global RNG changes."""
    rng=random.Random(seed)
    skin=rng.choice(((.86,.68,.55),(.73,.52,.38),(.60,.39,.27),(.42,.25,.17),(.30,.18,.13)))
    top,bottom=rng.choice((
        ((.19,.31,.46),(.13,.16,.20)),
        ((.48,.26,.21),(.19,.20,.21)),
        ((.38,.42,.30),(.12,.17,.22)),
        ((.54,.56,.55),(.18,.23,.32)),
        ((.20,.35,.31),(.26,.22,.20))))
    appearance=HumanAppearance(surface_layout=surface_layout,seed=seed,
        skin_color_srgb=skin,top_color_srgb=top,bottom_color_srgb=bottom,
        socks_color_srgb=rng.choice(((.08,.09,.10),(.72,.71,.68))),
        fabric_pattern=rng.choice(('weave','heather')))
    appearance.validate()
    return appearance
