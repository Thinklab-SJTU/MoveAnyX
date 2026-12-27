"""Actual scan-surface crossing checks, including open/concave meshes.

An open surface does not define an inside volume. This class reports triangle
crossings and separation certificates only; closed-solid depth is a separate gate.
"""
import numpy as np
from moveanyx.contact.object_surface import TriangleSurface

def triangle_pair_separation(a,b):
    """Maximum normalized SAT projection gap for paired triangles.

Extra in-plane axes handle coplanar triangles. Positive separation certifies
disjoint triangles; touching/overlap are not called collision-free.
"""
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.shape!=b.shape or a.ndim!=3 or a.shape[1:]!=(3,3):raise ValueError('Need paired XYZ triangles')
    ea=np.roll(a,-1,axis=1)-a;eb=np.roll(b,-1,axis=1)-b
    na=np.cross(ea[:,0],ea[:,1]);nb=np.cross(eb[:,0],eb[:,1])
    axes=[na,nb]
    axes.extend(np.cross(ea[:,i],eb[:,j]) for i in range(3) for j in range(3))
    axes.extend(np.cross(na,ea[:,i]) for i in range(3))
    axes.extend(np.cross(nb,eb[:,i]) for i in range(3))
    gap=np.full(len(a),-np.inf)
    for axis in axes:
        length=np.linalg.norm(axis,axis=1);valid=length>1e-14
        pa=np.einsum('nvi,ni->nv',a,axis);pb=np.einsum('nvi,ni->nv',b,axis)
        distance=np.maximum(pa.min(1)-pb.max(1),pb.min(1)-pa.max(1))
        gap=np.maximum(gap,np.where(valid,distance/np.maximum(length,1e-30),-np.inf))
    return gap

class TriangleCollisionSurface:
    def __init__(self,vertices,faces):
        self.surface=TriangleSurface(vertices,faces)
        self.triangles=self.surface.triangles
        self.lower=self.triangles.min(1);self.upper=self.triangles.max(1)

    def candidate_pairs(self,hand_triangles,guard_m=0.):
        tri=np.asarray(hand_triangles,float)
        if tri.ndim==3:low,high=tri.min(1),tri.max(1)
        elif tri.ndim==4:low,high=tri.min((0,2)),tri.max((0,2))
        else:raise ValueError('Need hand triangles, optionally with complete time axis')
        if guard_m<0 or not np.isfinite(guard_m):raise ValueError('Invalid geometry guard')
        low,high=low-guard_m,high+guard_m;queue=[(0,np.arange(len(low)))];pairs=[]
        while queue:
            node,selected=queue.pop();a,b,left,right,ids=self.surface.nodes[node]
            selected=selected[np.all(high[selected]>=a,axis=1)&np.all(low[selected]<=b,axis=1)]
            if not len(selected):continue
            if ids is None:
                queue.extend(((left,selected),(right,selected)));continue
            overlap=np.all(high[selected,None]>=self.lower[ids],axis=2)&np.all(low[selected,None]<=self.upper[ids],axis=2)
            x,y=np.nonzero(overlap)
            if len(x):pairs.append(np.column_stack((selected[x],ids[y])))
        return np.concatenate(pairs) if pairs else np.empty((0,2),int)

    def separations(self,hand_triangles,pairs):
        pairs=np.asarray(pairs,int).reshape(-1,2)
        if not len(pairs):return np.empty(0)
        return triangle_pair_separation(np.asarray(hand_triangles)[pairs[:,0]],self.triangles[pairs[:,1]])

    def crossings(self,hand_triangles,pairs=None,tolerance_m=1e-9):
        tri=np.asarray(hand_triangles,float)
        pairs=self.candidate_pairs(tri,guard_m=tolerance_m) if pairs is None else np.asarray(pairs)
        if not len(pairs):return pairs
        area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
        pairs=pairs[area[pairs[:,0]]>1e-14]
        return pairs[self.separations(tri,pairs)<=tolerance_m]

    def first_crossing(self,hand_triangles,tolerance_m=1e-9):
        """Same SAT predicate, with one exact witness sufficient for rejection.

        A negative answer still visits every overlapping BVH leaf. Full-count
        runtime audits use crossings(); this is only an early-rejection query.
        """
        tri=np.asarray(hand_triangles,float)
        if tri.ndim!=3 or tri.shape[1:]!=(3,3):raise ValueError('Need XYZ triangles')
        if tolerance_m<0 or not np.isfinite(tolerance_m):raise ValueError('Invalid geometry guard')
        low,high=tri.min(1)-tolerance_m,tri.max(1)+tolerance_m
        area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
        queue=[(0,np.flatnonzero(area>1e-14))]
        while queue:
            node,selected=queue.pop();a,b,left,right,ids=self.surface.nodes[node]
            selected=selected[np.all(high[selected]>=a,axis=1)&np.all(low[selected]<=b,axis=1)]
            if not len(selected):continue
            if ids is None:
                queue.extend(((left,selected),(right,selected)));continue
            overlap=np.all(high[selected,None]>=self.lower[ids],axis=2)&np.all(low[selected,None]<=self.upper[ids],axis=2)
            x,y=np.nonzero(overlap)
            if not len(x):continue
            pairs=np.column_stack((selected[x],ids[y]));hits=np.flatnonzero(self.separations(tri,pairs)<=tolerance_m)
            if len(hits):return pairs[hits[:1]]
        return np.empty((0,2),int)
