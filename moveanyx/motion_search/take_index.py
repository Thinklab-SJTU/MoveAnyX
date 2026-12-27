"""Explicit Bringing-take search input, isolated from carry's five families.

This extractor preserves the raw contiguous phase boundaries. It measures
object centres from actual geometry and uses recorded root travel as its path
basis; no shoulder geometry is used to rotate a task's walking direction.
"""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

from .segmentation import load_interaction_sequence
from .three_phase import PhaseClip, segment_three_phases, _source_inventory
from .ground_move import _mesh_path

LABEL = 'Bringing-take'


from .take_source_cycles import TakePhase,segment_take,VERSION


class HiPHITakeIndex:
    def __init__(self, clips, category):
        self.clips = tuple(clips)
        self.category = category

    @classmethod
    def build(cls, root, *, category='box', fps=15., cache_path=None):
        root = Path(root)/'motions'
        meshes={}
        for directory in sorted(root.glob(LABEL+'_*')):
            metadata=json.loads((directory/'metadata.json').read_text(encoding='utf-8'))
            if len(metadata.get('objects',()))!=1 or metadata['objects'][0]['object_category']!=category:
                continue
            path=_mesh_path(directory,metadata)
            if path not in meshes:meshes[path]=hashlib.sha256(path.read_bytes()).hexdigest()
        fingerprint = hashlib.sha256(repr((VERSION, category, fps,
            _source_inventory(root, (LABEL,)),sorted((str(p),h) for p,h in meshes.items()))).encode()).hexdigest()
        cache = Path(cache_path) if cache_path else None
        if cache and cache.is_file():
            payload = json.loads(cache.read_text(encoding='utf-8'))
            if payload.get('fingerprint') == fingerprint:
                return cls([TakePhase(**row) for row in payload['clips']], category)
        clips, errors, packages = [], {}, 0
        for directory in sorted(root.glob(LABEL+'_*')):
            metadata = json.loads((directory/'metadata.json').read_text(encoding='utf-8'))
            if metadata.get('mirrored') or len(metadata.get('objects', ())) != 1:
                continue
            if metadata['objects'][0]['object_category'] != category:
                continue
            packages += 1
            try:
                clips.extend(segment_take(load_interaction_sequence(directory, fps=fps), fps))
            except (ValueError, FileNotFoundError) as error:
                errors[directory.name] = str(error)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(dict(version=VERSION, fingerprint=fingerprint,
                category=category, packages=packages, rejected_packages=errors,
                clips=[asdict(c) for c in clips])), encoding='utf-8')
        return cls(clips, category)
