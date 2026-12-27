"""Actual prop-surface semantics shared by all new fixed-contact adapters."""
import numpy as np
from scipy.spatial.transform import Rotation
from moveanyx.contact.material_surface import AffineSurfaceMap,select_stable_material
from moveanyx.retarget.hiphi.hiphi_source import read_object_mesh
from moveanyx.replay.tracks import replay_object_indices

KIND='triangle_material_v1'


def surface_map(manifest,role='source_object'):
    source,faces=read_object_mesh(manifest['source_object_mesh'])
    meshes = manifest['target_meshes']
    target = next(meshes[i] for i in replay_object_indices(manifest) if meshes[i].get('role') == role)
    vertices=np.asarray(target['vertices'])*[.01,-.01,.01]
    triangles=np.asarray(target['triangles'],int).reshape(-1,3)[:,[0,2,1]]
    if manifest.get("loaded_surface_correspondence") == "projected_triangle_v1":
        from moveanyx.hoi.planning.loaded_surface import LoadedSurfaceMap
        return LoadedSurfaceMap(source, faces, vertices, triangles, target_role=role)
    return AffineSurfaceMap(source,faces,vertices,triangles,target_role=role)


def configure_smplx(adapter):
    adapter.surface_map=surface_map(adapter.m)
    adapter.surface_contacts={};adapter.surface_normals={}
    lo,hi=map(int,(adapter.first,adapter.last))
    frames=np.arange(lo,hi)
    poses=np.asarray([adapter.object(i) for i in frames])
    R=Rotation.from_quat(poses[:,3:]).as_matrix()
    for side,wrist in [('left',20),('right',21)]:
        if side not in adapter.wrist_in_object:continue
        col=0 if side=='left' else 1
        required=np.flatnonzero(adapter.contact_weights[:,col]>=.99)
        reference=int(adapter.m['hoi_nav_phases'].get('grasp_reference_frame',adapter.first))
        reference=int(required[np.argmin(abs(required-reference))])
        reference_index=reference-lo
        if not 0<=reference_index<len(frames):raise ValueError('Surface grasp reference must be inside the actual move interval')
        if adapter.m.get('object_relative_contacts'):
            contract=adapter.m['object_relative_contacts'][side]
        else:
            ids=adapter.hands[side]
            local=np.einsum('fji,fnj->fni',R,adapter.source[frames[:,None],ids]*[.01,-.01,.01]-poses[:,None,:3])
            wrists=np.einsum('fji,fj->fi',R,adapter.positions[frames,wrist]-poses[:,:3])
            rotations=R.transpose(0,2,1)@adapter.rotations[frames,wrist]
            mode='authored' if adapter.m.get('hoi_nav_interaction_type')=='shove' else 'rigid'
            contract=select_stable_material(adapter.surface_map,local,wrists,rotations,ids,
                reference_index=reference_index,rotation_mode=mode)
            contract['source_calibration_frame']=reference
        material,anchor,normal=adapter.surface_map.resolve(contract)
        axis=int(np.argmax(abs(normal)));sign=1 if normal[axis]>=0 else -1
        adapter.anchors[side]=(material,anchor,axis,sign)
        adapter.source_contact_in_object[side]=np.asarray(contract['source_point'])
        adapter.surface_contacts[side]=contract;adapter.surface_normals[side]=normal


def hand_surface_audit(surface,points,key,seed_index=0):
    """Unsigned actual surface distance; no invented inside/outside for scans."""
    points=np.asarray(points,float)
    # Target geometry has its own BVH because it may be anisotropically scaled.
    if not hasattr(surface,'target_surface'):
        from moveanyx.contact.object_surface import TriangleSurface
        surface.target_surface=TriangleSurface(surface.target_vertices,surface.target_faces)
    minimum=surface.target_surface.minimum_distance(points,seed_index)
    return {key+'_available':True,key+'_geometry':'actual_triangle_surface_unsigned',
        key+'_vertex_count':len(points),key+'_min_unsigned_distance_cm':float(minimum*100),
        key+'_volume_distance_available':False}


def smplx_audit(adapter,actual,object_position,object_rotation,metrics):
    report={}
    for side,ids in adapter.hands.items():
        local=(actual[ids]-object_position)@object_rotation
        seed=0
        if side in adapter.surface_contacts:
            seed=int(np.flatnonzero(ids==adapter.anchors[side][0])[0])
        report.update(hand_surface_audit(adapter.surface_map,local,'source_'+side+'_hand_surface',seed))
        if side not in adapter.surface_contacts:continue
        material,anchor,_,_=adapter.anchors[side]
        metrics[side].update(actual_contact_native_m=actual[material].tolist(),
            actual_anchor_native_m=(object_position+object_rotation@anchor).tolist(),
            material_error_cm=float(np.linalg.norm((actual[material]-object_position)@object_rotation-anchor)*100))
    return report
