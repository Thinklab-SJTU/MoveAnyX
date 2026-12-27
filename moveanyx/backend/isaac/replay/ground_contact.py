"""Read and measure rendered contact geometry in the Isaac scene."""

import numpy as np
from scipy.spatial.transform import Rotation

from moveanyx.contact.ground_contact import box_distance


def transformed_mesh_points(mesh,matrix):
    """USD uses row-vector affine matrices; transform all real vertices at once."""
    points=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
    affine=np.asarray(matrix,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
        raise ValueError('Missing/nonfinite rendered hand points')
    return points@affine[:3,:3]+affine[3,:3]


def hand_geometry(owner,state,binding=None):
    """Cache the actual rendered hand vertices in each distal wrist frame."""
    anchors = binding["wrist_prims"] if binding is not None else None
    surfaces = binding["hand_mesh_prims"] if binding is not None else None
    return rigid_surface_geometry(owner, state, anchors, surfaces)


def rigid_surface_geometry(owner, state, anchors, surfaces):
    """Read visible surfaces in their rigid link frames, including instance proxies."""
    import omni.usd
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics
    owner._sync_kinematic_transforms()
    stage=omni.usd.get_context().get_stage()
    root=stage.GetPrimAtPath(state.robot_state.prim_path)
    cache=UsdGeom.XformCache(Usd.TimeCode.Default())
    wrists={};meshes={'left':[],'right':[]}
    if anchors is not None:
        def bound_path(name):
            relative = Sdf.Path(name)
            if not relative.IsPrimPath() or relative.IsAbsolutePath() or ".." in name.split("/"):
                raise ValueError(f"Expected a prim path relative to the articulation: {name}")
            return str(root.GetPath().AppendPath(relative))

        for side in meshes:
            wrists[side] = bound_path(anchors[side])
            mesh_names = surfaces[side]
            if not isinstance(mesh_names, list) or not mesh_names:
                raise ValueError(f"Expected rendered mesh prims for {side}")
            meshes[side] = [bound_path(name) for name in mesh_names]
    else:
        for prim in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
            for side in ('left','right'):
                if prim.GetName()==side+'_wrist_yaw_link':wrists[side]=str(prim.GetPath())
                if (prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputePurpose()!='guide'
                        and UsdGeom.Imageable(prim).ComputeVisibility()!='invisible'
                        and any(s in str(prim.GetPath()) for s in (side+'_hand',side+'_palm'))):
                    meshes[side].append(str(prim.GetPath()))
    answer={}
    for side in meshes:
        if side not in wrists or not meshes[side]:
            raise RuntimeError('Missing rendered hand geometry: '+side)
        wrist_prim = stage.GetPrimAtPath(wrists[side])
        if not wrist_prim or (anchors is not None and not wrist_prim.HasAPI(UsdPhysics.RigidBodyAPI)):
            raise ValueError(f"Unknown rigid link prim: {wrists[side]}")
        inverse=cache.GetLocalToWorldTransform(wrist_prim).GetInverse()
        points=[]
        for path in meshes[side]:
            mesh=UsdGeom.Mesh(stage.GetPrimAtPath(path))
            if not mesh or UsdGeom.Imageable(mesh).ComputePurpose() == "guide" or UsdGeom.Imageable(mesh).ComputeVisibility() == "invisible":
                raise ValueError(f"Expected a rendered USD mesh: {path}")
            if anchors is not None:
                rigid = mesh.GetPrim()
                while rigid and not rigid.HasAPI(UsdPhysics.RigidBodyAPI):
                    rigid = rigid.GetParent()
                if rigid != wrist_prim:
                    raise ValueError(f"Mesh must move rigidly with its declared link: {path}")
            matrix=cache.GetLocalToWorldTransform(mesh.GetPrim())*inverse
            points.append(transformed_mesh_points(mesh,matrix))
        answer[side]=np.vstack(points)
    return answer,wrists,meshes


def live_hand_audit(owner,state,paths,objects,metrics):
    import omni.usd
    from pxr import Usd,UsdGeom,Gf
    stage=omni.usd.get_context().get_stage();cache=UsdGeom.XformCache(Usd.TimeCode.Default())
    actual=next(x for x in objects if x['role']==getattr(state.arm_adapter,"object_role","target_object"))
    position=np.asarray(actual['position_m']);R=Rotation.from_quat(actual['orientation_wxyz'], scalar_first=True).as_matrix()
    adapter=state.arm_adapter;report={}
    for side,meshpaths in paths.items():
        points=[]
        for path in meshpaths:
            mesh=UsdGeom.Mesh(stage.GetPrimAtPath(path))
            matrix=cache.GetLocalToWorldTransform(mesh.GetPrim())
            points.append(transformed_mesh_points(mesh,matrix))
        points=np.vstack(points)
        local=(points-position)@R
        key='target_'+side+'_hand_surface'
        if getattr(adapter,'surface_map',None) is not None:
            from moveanyx.contact.object_relative_surface import hand_surface_audit
            # A REAL held material supplies a tight upper bound. The shared
            # BVH routine still searches every hand point for the exact global
            # minimum; this is not sampling or a relaxed collision check.
            contract=getattr(adapter,'contacts',{}).get(side)
            seed=int(contract['material']) if contract is not None else 0
            measured=hand_surface_audit(adapter.surface_map,local,key,seed)
            report.update(measured)
            metrics[side]['live_surface_gap_cm']=measured[key+'_min_unsigned_distance_cm']
        else:
            distances=box_distance(local,adapter.vertices.min(0),adapter.vertices.max(0))
            report.update({key+'_available':True,key+'_geometry':'displayed_object_oriented_box',
                key+'_vertex_count':len(points),key+'_min_signed_distance_cm':float(distances.min()*100)})
            metrics[side]['live_surface_gap_cm']=float(distances.min()*100)
        metrics[side]['rendered_hand_vertices']=len(points)
        if state.replay.manifest.get('task_hand_pose_policy')=='object_relative_pose_v2':
            contract=adapter.contacts.get(side)
            if contract is not None:
                wrist=stage.GetPrimAtPath(state.ground_hand_wrist_paths[side])
                wristR=np.asarray(cache.GetLocalToWorldTransform(wrist))[:3,:3].T
                metrics[side].update(anchor_vertex=contract['material'],
                    actual_contact_object_local_m=local[contract['material']].tolist(),
                    actual_wrist_rotation_in_object_xyzw=Rotation.from_matrix(R.T@wristR).as_quat().tolist(),
                    measurement='actual_rendered_material_vertex',
                    material_error_cm=float(np.linalg.norm(local[contract['material']]-contract['anchor'])*100))
    return report
