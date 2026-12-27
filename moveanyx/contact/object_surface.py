"""Exact triangle contacts, including open and concave source props.

Unsigned distances remain meaningful for open scanned meshes. This module
does not pretend that an open surface defines an inside/outside volume.
"""
from dataclasses import dataclass
import numpy as np


def _closest_pairs(points,triangles):
    a,b,c=triangles.transpose(1,0,2)
    u,v=b-a,c-a
    n=np.cross(u,v);nn=np.sum(n*n,axis=1)
    relative=points[:,None,:]-a
    projected=points[:,None,:]-n[None,:,:]*(np.sum(relative*n,axis=2)/nn)[...,None]
    w=projected-a
    uu=np.sum(u*u,axis=1);uv=np.sum(u*v,axis=1);vv=np.sum(v*v,axis=1)
    wu=np.sum(w*u,axis=2);wv=np.sum(w*v,axis=2)
    denominator=uu*vv-uv*uv
    s=(wu*vv-wv*uv)/denominator;t=(wv*uu-wu*uv)/denominator
    bary=np.stack([1-s-t,s,t],axis=2)
    distance=np.sum((projected-points[:,None,:])**2,axis=2)
    distance=np.where((s>=0)&(t>=0)&(s+t<=1),distance,np.inf)
    result=projected.copy()
    for i,j in ((0,1),(1,2),(2,0)):
        start,end=triangles[:,i],triangles[:,j]
        edge=end-start
        alpha=np.clip(np.sum((points[:,None,:]-start)*edge,axis=2)/np.sum(edge*edge,axis=1),0,1)
        point=start+alpha[...,None]*edge
        d=np.sum((point-points[:,None,:])**2,axis=2)
        better=d<distance
        candidate=np.zeros_like(bary);candidate[:,:,i]=1-alpha;candidate[:,:,j]=alpha
        result=np.where(better[...,None],point,result)
        bary=np.where(better[...,None],candidate,bary);distance=np.minimum(distance,d)
    return result,bary,distance


class TriangleSurface:
    def __init__(self,vertices,faces,leaf_size=16):
        self.vertices=np.asarray(vertices,float);self.faces=np.asarray(faces,int)
        if self.vertices.ndim!=2 or self.vertices.shape[1]!=3 or not np.isfinite(self.vertices).all():
            raise ValueError('Need finite XYZ mesh vertices')
        if self.faces.ndim!=2 or self.faces.shape[1]!=3 or not len(self.faces) or self.faces.min()<0 or self.faces.max()>=len(self.vertices):
            raise ValueError('Need valid triangle indices')
        self.triangles=self.vertices[self.faces]
        area=np.linalg.norm(np.cross(self.triangles[:,1]-self.triangles[:,0],self.triangles[:,2]-self.triangles[:,0]),axis=1)
        ids=np.flatnonzero(area>1e-14)
        if not len(ids):raise ValueError('Mesh has no nondegenerate surface')
        self.nodes=[];centres=self.triangles.mean(1)
        def build(indices):
            triangles=self.triangles[indices];node=len(self.nodes)
            self.nodes.append(None)
            low,high=triangles.min((0,1)),triangles.max((0,1))
            if len(indices)<=leaf_size:self.nodes[node]=(low,high,None,None,indices)
            else:
                axis=int(np.argmax(np.ptp(centres[indices],axis=0)))
                order=indices[np.argsort(centres[indices,axis],kind='stable')];half=len(order)//2
                left,right=build(order[:half]),build(order[half:])
                self.nodes[node]=(low,high,left,right,None)
            return node
        build(ids)

    def nearest(self,points):
        points=np.asarray(points,float)
        if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
            raise ValueError('Need finite query points')
        best=np.full(len(points),np.inf);faces=np.full(len(points),-1,int)
        positions=np.empty_like(points);barycentric=np.empty_like(points)
        queue=[(0,np.arange(len(points)))]
        while queue:
            node,selected=queue.pop();low,high,left,right,indices=self.nodes[node]
            offset=np.maximum(np.maximum(low-points[selected],points[selected]-high),0.)
            selected=selected[np.sum(offset*offset,axis=1)<=best[selected]]
            if not len(selected):continue
            if indices is None:
                queue.extend(((right,selected),(left,selected)));continue
            for start in range(0,len(selected),256):
                ids=selected[start:start+256]
                candidate,bary,distance=_closest_pairs(points[ids],self.triangles[indices])
                winners=np.argmin(distance,axis=1);rows=np.arange(len(ids))
                value=distance[rows,winners];better=value<best[ids]
                targets=ids[better];sources=rows[better];which=winners[better]
                best[targets]=value[better];faces[targets]=indices[which]
                positions[targets]=candidate[sources,which];barycentric[targets]=bary[sources,which]
        return dict(distance=np.sqrt(best),points=positions,triangles=faces,barycentric=barycentric)


    def minimum_distance(self,points,seed_index=0):
        """Exact minimum over every point; no point-cloud subsampling.

        A measured distance from one actual point is a valid global upper
        bound. That bound prunes distant BVH nodes and distant hand vertices
        together, unlike computing a full nearest point for every vertex.
        """
        points=np.asarray(points,float)
        if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all():
            raise ValueError('Need a nonempty finite XYZ cloud')
        if not 0<=int(seed_index)<len(points):raise ValueError('Invalid material seed index')
        best=float(self.nearest(points[[int(seed_index)]])['distance'][0])**2
        queue=[(0,np.arange(len(points)))]
        while queue:
            node,selected=queue.pop();low,high,left,right,indices=self.nodes[node]
            offset=np.maximum(np.maximum(low-points[selected],points[selected]-high),0.)
            selected=selected[np.sum(offset*offset,axis=1)<=best]
            if not len(selected):continue
            if indices is None:
                queue.extend(((right,selected),(left,selected)));continue
            for start in range(0,len(selected),256):
                ids=selected[start:start+256]
                _,_,distance=_closest_pairs(points[ids],self.triangles[indices])
                best=min(best,float(distance.min()))
        return float(np.sqrt(best))


@dataclass(frozen=True)
class TriangleMaterialContact:
    triangle:int
    barycentric:tuple[float,float,float]
    material_vertex:int

    @classmethod
    def calibrate(cls,surface,point,material_vertex):
        hit=surface.nearest(np.asarray(point,float)[None,:])
        return cls(int(hit['triangles'][0]),tuple(map(float,hit['barycentric'][0])),int(material_vertex))

    def point(self,vertices,faces):
        triangle=np.asarray(vertices)[np.asarray(faces)[self.triangle]]
        bary=np.asarray(self.barycentric)
        if bary.shape!=(3,) or np.min(bary)<-1e-9 or abs(bary.sum()-1)>1e-9:
            raise ValueError('Invalid frozen surface coordinates')
        return bary@triangle
