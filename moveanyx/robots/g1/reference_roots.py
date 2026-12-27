"""Frozen original GMR roots for budgeting the complete task correction."""
import hashlib
from pathlib import Path
import numpy as np


class OriginalG1ReferenceRoots:
    def __init__(self, positions, frames):
        positions=np.asarray(positions,float)
        if positions.shape!=(frames,3) or not np.isfinite(positions).all() or frames<1:
            raise ValueError('Original G1 reference roots must be finite (frames,3) metres')
        self.positions=positions.copy();self.positions.setflags(write=False)

    @classmethod
    def from_replay(cls,replay):
        manifest=replay.manifest
        name=manifest.get('g1_original_reference_roots_file')
        if name is None:return None
        if name!='g1_original_reference_roots.npz':
            raise ValueError('Unsupported original G1 reference root filename')
        root=Path(replay.root).resolve();path=(root/name).resolve()
        if not path.is_relative_to(root):raise ValueError('Original G1 roots must belong to this replay')
        expected=manifest['g1_original_reference_roots_sha256']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('Original G1 reference root identity changed')
        with np.load(path,allow_pickle=False) as data:
            return cls(data['positions_m'],int(manifest['frames']))

    def sample(self,a,b,t):
        if not np.isfinite([a,b,t]).all() or not 0<=t<=1 or min(a,b)<0 or max(a,b)>len(self.positions)-1+1e-6:
            raise ValueError('Invalid original G1 root interpolation identity')
        times=np.arange(len(self.positions))
        return np.asarray([(1-t)*np.interp(a,times,self.positions[:,i])+t*np.interp(b,times,self.positions[:,i]) for i in range(3)])
