"""Frozen triangle coordinates and whole-interval hand-material selection.

Only affine copies with identical triangle topology have an automatic semantic
correspondence. Different topologies need an explicit correspondence rather
than a bounding-box face guess.
"""
from dataclasses import dataclass
import hashlib
import numpy as np
from moveanyx.contact.object_surface import TriangleSurface,TriangleMaterialContact


def mesh_hash(vertices,faces):
    digest=hashlib.sha256()
    digest.update(np.asarray(vertices,dtype='<f8').tobytes())
    digest.update(np.asarray(faces,dtype='<i8').tobytes())
    return digest.hexdigest()


@dataclass
class AffineSurfaceMap:
    source_vertices:np.ndarray
    source_faces:np.ndarray
    target_vertices:np.ndarray
    target_faces:np.ndarray
    target_role:str|None=None

    def __post_init__(self):
        self.source_vertices=np.asarray(self.source_vertices,float)
        self.target_vertices=np.asarray(self.target_vertices,float)
        self.source_faces=np.asarray(self.source_faces,int)
        self.target_faces=np.asarray(self.target_faces,int)
        if self.source_vertices.ndim!=2 or self.source_vertices.shape[1]!=3 or not np.isfinite(self.source_vertices).all() or not np.isfinite(self.target_vertices).all():
            raise ValueError('Surface correspondence requires finite XYZ geometry')
        if self.source_vertices.shape!=self.target_vertices.shape or not np.array_equal(self.source_faces,self.target_faces):
            raise ValueError('Different mesh topology requires an explicit surface correspondence')
        source=np.c_[self.source_vertices,np.ones(len(self.source_vertices))]
        affine,_,rank,_=np.linalg.lstsq(source,self.target_vertices,rcond=None)
        if rank!=4 or np.max(abs(source@affine-self.target_vertices))>1e-6:
            raise ValueError('Target mesh is not the declared affine copy of the source surface')
        self.linear=affine[:3].T
        if abs(np.linalg.det(self.linear))<1e-10:
            raise ValueError('Degenerate source-to-target surface map')
        self.source=TriangleSurface(self.source_vertices,self.source_faces)
        self.source_sha256=mesh_hash(self.source_vertices,self.source_faces)
        self.target_sha256=mesh_hash(self.target_vertices,self.target_faces)

    def resolve(self,contract):
        targets=contract.get('target_mesh_sha256_by_role')
        if targets is not None and self.target_role not in targets:
            raise ValueError('Frozen contact requires an explicit calibrated target role')
        target_hash=targets[self.target_role] if targets is not None else contract['target_mesh_sha256']
        if contract['source_mesh_sha256']!=self.source_sha256 or target_hash!=self.target_sha256:
            raise ValueError('Frozen surface mesh changed after contact calibration')
        feature=TriangleMaterialContact(int(contract['triangle']),tuple(contract['barycentric']),int(contract['source_material_vertex']))
        if feature.triangle<0 or feature.triangle>=len(self.source_faces) or feature.material_vertex<0:
            raise ValueError('Frozen material/triangle identity is invalid')
        anchor=feature.point(self.target_vertices,self.target_faces)
        source_normal=np.asarray(contract['source_normal'],float)
        triangle=self.source.triangles[feature.triangle]
        face_normal=np.cross(triangle[1]-triangle[0],triangle[2]-triangle[0])
        face_normal/=np.linalg.norm(face_normal)
        if source_normal.shape!=(3,) or not np.isfinite(source_normal).all() or abs(np.linalg.norm(source_normal)-1.)>1e-6 or abs(source_normal@face_normal)<1.-1e-6:
            raise ValueError('Frozen normal must belong to the actual source triangle')
        normal=np.linalg.solve(self.linear.T,source_normal);normal/=np.linalg.norm(normal)
        return feature.material_vertex,anchor,normal


def select_stable_material(surface_map,points,wrists,wrist_rotations,material_ids,*,reference_index=0,rotation_mode='rigid'):
    """Select one real hand feature once, using the entire authored hold.

    The score measures the wrist displacement needed to hold each candidate
    feature with the original reference wrist rotation. Distal finger motion
    is therefore observable and cannot silently become whole-body correction.
    Input points are in source-object local metres, shape frames x candidates x 3.
    """
    points=np.asarray(points,float);wrists=np.asarray(wrists,float)
    rotations=np.asarray(wrist_rotations,float);ids=np.asarray(material_ids,int)
    if points.ndim!=3 or points.shape[2]!=3 or wrists.shape!=(len(points),3) or rotations.shape!=(len(points),3,3) or ids.shape!=(points.shape[1],):
        raise ValueError('Stable contact selection needs complete matched source trajectories')
    if not points.shape[1] or not np.isfinite(points).all() or not np.isfinite(wrists).all() or not np.isfinite(rotations).all():
        raise ValueError('No finite source hand candidates')
    hit=surface_map.source.nearest(points[reference_index])
    source_anchors=hit['points']
    triangles=surface_map.source.triangles[hit['triangles']]
    normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    normals/=np.linalg.norm(normals,axis=1,keepdims=True)
    sign=np.sign(np.sum(normals*(wrists[reference_index]-source_anchors),axis=1))
    sign[sign==0]=1.;normals*=sign[:,None]
    anchors=np.einsum('ni,nij->nj',hit['barycentric'],surface_map.target_vertices[
        surface_map.target_faces[hit['triangles']]])
    target_normals=np.linalg.solve(surface_map.linear.T,normals.T).T
    target_normals/=np.linalg.norm(target_normals,axis=1,keepdims=True)
    lever=np.einsum('fnj,fjk->fnk',points-wrists[:,None],rotations)
    if rotation_mode not in {'rigid','authored'}:raise ValueError('Unknown contact rotation contract')
    goal_lever=(np.einsum('fnj,fkj->fnk',lever,rotations) if rotation_mode=='authored'
                else lever@rotations[reference_index].T)
    wanted=anchors[None]+.0002*target_normals[None]-goal_lever
    delta=wanted-wrists[:,None]
    magnitude=np.linalg.norm(delta,axis=2)
    # A stable palm feature stays close to the source wrist path; a curling
    # fingertip creates a larger, time-varying target and loses this comparison.
    score=np.mean(magnitude*magnitude,axis=0)+.5*np.max(magnitude,axis=0)**2+np.sum(np.var(delta,axis=0),axis=1)
    nearest=float(hit['distance'].min())
    if nearest>.02:
        raise ValueError('No observed hand material lies within 2cm of the actual source surface')
    eligible=hit['distance']<=max(.005,nearest+.002)
    score=np.where(eligible,score,np.inf)
    choice=int(np.argmin(score))
    contract=dict(surface_kind='triangle_material_v1',rotation_mode=rotation_mode,triangle=int(hit['triangles'][choice]),
        barycentric=hit['barycentric'][choice].tolist(),source_material_vertex=int(ids[choice]),
        source_normal=normals[choice].tolist(),source_mesh_sha256=surface_map.source_sha256,
        target_mesh_sha256=surface_map.target_sha256,source_point=points[reference_index,choice].tolist(),
        selection=dict(method='minimum source-relative wrist correction over the complete hold',
            observed_frames=len(points),candidate_count=len(ids),
            near_surface_candidates=int(eligible.sum()),
            maximum_required_wrist_correction_cm=float(magnitude[:,choice].max()*100),
            rms_required_wrist_correction_cm=float(np.sqrt(np.mean(magnitude[:,choice]**2))*100),
            source_reference_surface_distance_cm=float(hit['distance'][choice]*100)))
    return contract
