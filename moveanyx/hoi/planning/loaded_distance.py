"""Exact distance from a point cloud to a triangle mesh.

The point tree and each triangle's enclosing sphere prune impossible pairs.
Every remaining point/triangle pair is evaluated analytically.
"""
import numpy as np
from scipy.spatial import cKDTree, ConvexHull
from moveanyx.contact.object_surface import TriangleSurface


def pair_distances2(p,t):
    a,b,c=np.moveaxis(t,1,0)
    u,v=b-a,c-a
    n=np.cross(u,v)
    nn=np.sum(n*n,axis=1)
    w=p-a
    plane=np.sum(w*n,axis=1)/nn
    q=w-plane[:,None]*n
    uu=np.sum(u*u,axis=1);uv=np.sum(u*v,axis=1);vv=np.sum(v*v,axis=1)
    qu=np.sum(q*u,axis=1);qv=np.sum(q*v,axis=1)
    det=uu*vv-uv*uv
    s=(qu*vv-qv*uv)/det;tcoord=(qv*uu-qu*uv)/det
    inside=(s>=0)&(tcoord>=0)&(s+tcoord<=1)
    best=np.where(inside,plane*plane*nn,np.inf)
    for start,end in ((a,b),(b,c),(c,a)):
        edge=end-start
        residual=p-start
        fraction=np.clip(np.sum(residual*edge,axis=1)/np.sum(edge*edge,axis=1),0.,1.)
        distance=np.sum((residual-fraction[:,None]*edge)**2,axis=1)
        best=np.minimum(best,distance)
    return best


class LoadedTriangleSurface(TriangleSurface):
    def __init__(self,vertices,faces):
        super().__init__(vertices,faces)
        t=self.triangles
        area=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)
        self.valid_triangles=t[area>1.e-14]
        self.centres=self.valid_triangles.mean(axis=1)
        self.radii=np.linalg.norm(self.valid_triangles-self.centres[:,None],axis=2).max(axis=1)
        self.lower=self.valid_triangles.min(axis=1)
        self.upper=self.valid_triangles.max(axis=1)
        v=np.asarray(vertices,float)
        f=np.asarray(faces,int)
        # The convex envelope equals the actual solid only when all edges are
        # manifold and the signed solid volume equals its convex hull.
        _,count=np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),
                          axis=0,return_counts=True)
        volume=abs(np.einsum('ij,ij->i',v[f[:,0]],np.cross(v[f[:,1]],v[f[:,2]])).sum()/6.)
        hull=ConvexHull(v).volume
        self.convex_volume_verified=bool(np.all(count==2) and abs(volume-hull)<=1.e-4*hull)

    def minimum_distance(self,points,seed_index=0):
        points=np.asarray(points,float)
        if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all():
            raise ValueError("Need finite nonempty point cloud")
        if not 0<=seed_index<len(points):raise ValueError("Invalid material seed")
        bound=float(self.nearest(points[[seed_index]])["distance"][0])
        if bound==0:return 0.
        # The minimum distance to the enclosing axis-aligned volume is a
        # lower bound for the distance to every triangle. Drop far skin
        # samples before constructing a point tree.
        lower=self.lower.min(0)
        upper=self.upper.max(0)
        separation=np.maximum(np.maximum(lower-points,points-upper),0.)
        eligible=np.sum(separation*separation,axis=1)<=(bound+1.e-10)**2
        points=points[eligible]
        if not len(points):
            return bound
        tree=cKDTree(points)
        bound=min(bound,float(tree.query(self.valid_triangles.reshape(-1,3))[0].min()))
        if bound==0:return 0.
        candidates=tree.query_ball_point(self.centres,self.radii+bound+1.e-10)
        lengths=np.fromiter(map(len,candidates),int)
        if not lengths.sum():return bound
        face=np.repeat(np.arange(len(lengths)),lengths)
        ids=np.concatenate([np.asarray(i,int) for i in candidates if len(i)])
        best=bound*bound
        for start in range(0,len(ids),16384):
            q=slice(start,start+16384)
            xyz=points[ids[q]]
            triangles=face[q]
            radius=np.sqrt(best)+1.e-10
            # Any point closer than the incumbent lies in the triangle's
            # bounding box expanded by that distance. This is exact pruning.
            keep=((xyz>=self.lower[triangles]-radius)&
                  (xyz<=self.upper[triangles]+radius)).all(axis=1)
            if keep.any():
                best=min(best,float(pair_distances2(xyz[keep],self.valid_triangles[triangles[keep]]).min()))
        return float(np.sqrt(best))
