"""Interpolate rotations on the anatomical hierarchy, then skin the surface.

World-space joint/vertex interpolation shortens bones during turns. Pose
correctives are instead interpolated in the unposed material coordinates.
Only the explicit object-relative policy uses this sampler.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def blend_rotations(a, b, alpha):
    delta = np.einsum('...ba,...bc->...ac', a, b)
    step = Rotation.from_rotvec(Rotation.from_matrix(delta).as_rotvec()*alpha).as_matrix()
    return a @ step


class ArticulatedSource:
    def __init__(self, positions, rotations, parents, rest, weights, source):
        self.positions = np.asarray(positions, float)
        self.rotations = Rotation.from_matrix(np.asarray(rotations).reshape(-1,3,3)).as_matrix().reshape(np.shape(rotations))
        self.parents = np.asarray(parents, int)
        self.rest = np.asarray(rest, float)
        self.weights = np.asarray(weights, float)
        self.source = source
        self.local = self.rotations.copy()
        for j in range(1,len(self.parents)):
            parent = self.parents[j]
            if not 0 <= parent < j:
                raise ValueError('Articulated source requires a parent-first hierarchy')
            self.local[:,j] = self.rotations[:,parent].transpose(0,2,1) @ self.rotations[:,j]
        self.unposed_cache = {}

    def _indices(self, frame):
        value = float(np.clip(frame,0,len(self.positions)-1))
        lo = int(np.floor(value))
        return lo,min(lo+1,len(self.positions)-1),value-lo

    def _sample(self, frame):
        lo,hi,t = self._indices(frame)
        return (self.positions[lo,0]*(1-t)+self.positions[hi,0]*t,
                blend_rotations(self.local[lo],self.local[hi],t))

    def rig(self, a, b, alpha):
        pa,ra = self._sample(a)
        pb,rb = self._sample(b)
        local = blend_rotations(ra,rb,alpha)
        positions = np.empty_like(self.rest)
        rotations = np.empty_like(local)
        positions[0] = pa*(1-alpha)+pb*alpha
        rotations[0] = local[0]
        for j in range(1,len(self.parents)):
            parent = self.parents[j]
            rotations[j] = rotations[parent] @ local[j]
            positions[j] = positions[parent]+rotations[parent] @ (self.rest[j]-self.rest[parent])
        return positions,rotations

    def matrices(self, p, r):
        return (np.einsum('vj,jab->vab',self.weights,r),
                self.weights @ (p-np.einsum('jab,jb->ja',r,self.rest)))

    def _unposed(self, frame):
        if frame not in self.unposed_cache:
            matrix,shift = self.matrices(self.positions[frame],self.rotations[frame])
            surface = np.asarray(self.source[frame])*[.01,-.01,.01]
            self.unposed_cache[frame] = np.linalg.solve(matrix,(surface-shift)[...,None])[...,0]
        return self.unposed_cache[frame]

    def _sample_unposed(self, frame):
        lo,hi,t = self._indices(frame)
        return self._unposed(lo)*(1-t)+self._unposed(hi)*t

    def surface(self, a, b, alpha, positions, rotations):
        unposed = self._sample_unposed(a)*(1-alpha)+self._sample_unposed(b)*alpha
        matrix,shift = self.matrices(positions,rotations)
        return np.einsum('vab,vb->va',matrix,unposed)+shift,unposed
