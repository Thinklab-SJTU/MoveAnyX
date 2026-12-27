"""Read genuine HiPHI inputs without removing world motion or fabricating objects.

Internal coordinates: right-handed Z-up metres; rotations XYZW unless named otherwise.
HiPHI: BVH and OBJ centimetres, object translations metres, right-handed Y-up.
"""
import csv
import json
import re
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def combined_contact_mask(palm_distance,finger_distance):
    """Distance-only candidates used in the original evaluation."""
    candidate=(palm_distance<=.04)|(finger_distance<=.02)
    return contact_mask(np.where(candidate,0.,1.),.5,3)


CONTACT_METHOD = "source_comotion_v2"


def motion_contact_mask(palm_distance, finger_distance, palms, positions, quaternions, *, fps=30.):
    """Infer missed holds from 3D source trajectories, before fitting any target.

    Keep the original high-confidence seeds. A slightly larger distance is
    admissible only during coherent movement of the hand and a point fixed
    to the object. Work separately per hand, including objects turning in place.
    All coordinates and distances are in metres. No target data is used.
    """
    palm, finger, hand, p, q = (
        np.asarray(a, float) for a in (palm_distance, finger_distance, palms, positions, quaternions)
    )
    n = len(p)
    if (p.shape != (n, 3) or q.shape != (n, 4) or hand.shape != (n, 2, 3)
            or palm.shape != (n, 2) or finger.shape != (n, 2)
            or not all(np.isfinite(a).all() for a in (palm, finger, hand, p, q))
            or np.any(palm < 0) or np.any(finger < 0) or not np.isfinite(fps) or fps <= 0):
        raise ValueError("Expected frame-aligned finite source hand/object measurements")
    seeds = combined_contact_mask(palm, finger)
    if n < 3:
        return seeds
    rot = Rotation.from_quat(q).as_matrix()
    # Local drift rejects a hand merely passing by or a moving object
    # passing a stationary hand. The two-sided window suppresses sensor jitter.
    local = (hand - p[:, None]) @ rot
    radius = max(1, round(fps * .13))
    t = np.arange(n)
    a, b = np.maximum(0, t - radius), np.minimum(n - 1, t + radius)
    drift = np.linalg.norm(local[b] - local[a], axis=-1)
    change = (local @ (rot[b] - rot[a]).swapaxes(1, 2)) + (p[b] - p[a])[:, None]
    travel = np.linalg.norm(change, axis=-1)
    step = np.linalg.norm(np.diff(local, axis=0), axis=-1)
    stable = np.minimum(np.vstack([step[:1], step]), np.vstack([step, step[-1:]])) < .45 / fps
    near = ((finger <= .040) & (palm <= .100)) | (palm <= .055)
    follows = (travel >= .018) & (drift <= .005 + .38 * travel) & stable
    out = seeds.copy()
    for side in range(2):
        edges = np.diff(np.r_[0, near[:, side].astype(int), 0])
        for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            span = slice(start, stop)
            good = np.flatnonzero(follows[span, side]) + start
            if len(good) < max(3, round(.13 * fps)):
                continue
            # Recover a completely missed hand only for sustained, very tight
            # co-motion. This is stricter than extending an established grasp.
            seeded = seeds[span, side].any()
            if not seeded:
                locked = good[(drift[good, side] < .012) & (finger[good, side] <= .035)]
                # Allow sliding along a short rim if the opposite hand already
                # holds it. Require substantial motion and bounded local slip.
                paired = good[seeds[good, 1-side] & (drift[good, side] < .22 * travel[good, side])
                              & (travel[good, side] > .045) & (palm[good, side] < .090)]
                if (len(paired) >= max(8, round(fps * .6))
                        and np.median(np.linalg.norm(local[paired, 0]-local[paired, 1], axis=1)) > .12):
                    locked = np.union1d(locked, paired)
                    if (start == 0 and paired[0] < fps and np.all(stable[:paired[0], side])
                            and np.max(np.linalg.norm(local[:paired[0]+1, side]-local[paired[0], side], axis=1)) < .03):
                        locked = np.union1d(np.arange(paired[0]), locked)
                if len(locked) < max(8, round(fps * .6)):
                    continue
                good = locked
            # Stop at real separations, even if a later grab occurs nearby.
            runs = np.split(good, np.flatnonzero(np.diff(good) > radius + 1) + 1)
            for run in runs:
                if len(run) < max(3, round(.1 * fps)):
                    continue
                i, j = run[0], run[-1] + 1
                if seeded and not seeds[max(start, i-radius):min(stop, j+radius), side].any():
                    continue
                # Include the brief settle at either end, but never backtrack
                # past an approaching hand or follow a departing one.
                while i > max(start, run[0] - radius) and step[i-1, side] <= .21 / fps:
                    i -= 1
                while j < min(stop, run[-1]+2+radius) and step[j-1, side] <= .21 / fps:
                    j += 1
                out[i:j, side] = True
            if not seeded:
                # Only synchronize the on/off ramps of a sustained bilateral
                # hold if both hands closely follow opposite parts of the object.
                other = seeds[span, 1-side]
                support = np.flatnonzero(other) + start
                if len(support) and len(np.intersect1d(support, good)) > .75 * len(support):
                    across = np.linalg.norm(local[good, 0] - local[good, 1], axis=1)
                    if np.median(across) > .12:
                        out[support, side] = True
    # Bridge isolated threshold crossings strictly inside an established hold.
    out[1:-1] |= out[:-2] & out[2:] & near[1:-1] & stable[1:-1]
    return out

Y_TO_Z = np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])


def read_package(directory):
    root=Path(directory).resolve(); metadata=json.loads((root/'metadata.json').read_text(encoding='utf-8'))
    if metadata.get('is_hoi') is not True or metadata.get('mirrored') is not False:
        raise ValueError('First trial requires original non-mirrored HOI package')
    objects=metadata.get('objects',[])
    if not objects: raise ValueError('HiPHI fitting requires at least one tracked object')
    trajectory=(root/objects[0]['trajectory_path']).resolve()
    if not trajectory.is_relative_to(root): raise ValueError('Object trajectory escapes package')
    if not trajectory.is_file(): raise FileNotFoundError(str(trajectory))
    motion=read_bvh_text((root/'motion_actor.bvh').read_text(encoding='utf-8'))
    if metadata['frame_count']!=motion['frames']: raise ValueError('Metadata/BVH frame count mismatch')
    return metadata,motion,trajectory


def read_bvh_text(text):
    try:
        hierarchy, motion=text.split('MOTION',1)
        tokens=re.findall(r'[{}]|[^\s{}]+',hierarchy)
        cursor=0; joints=[]; count=0
        def take():
            nonlocal cursor
            value=tokens[cursor]; cursor+=1; return value
        def joint(parent):
            nonlocal count
            kind=take()
            if kind not in ('ROOT','JOINT'): raise ValueError('Expected ROOT/JOINT')
            name=take(); index=len(joints)
            row=dict(name=name,parent=parent,offset=None,channels=[],start=count)
            joints.append(row)
            if take()!='{': raise ValueError('Expected joint block')
            while tokens[cursor]!='}':
                field=tokens[cursor]
                if field=='OFFSET':
                    take(); row['offset']=np.array([float(take()) for _ in range(3)])
                elif field=='CHANNELS':
                    take(); n=int(take()); row['channels']=[take() for _ in range(n)]
                    row['start']=count; count+=n
                elif field=='JOINT': joint(index)
                elif field=='End':
                    take()
                    if take()!='Site' or take()!='{' or take()!='OFFSET': raise ValueError('Invalid End Site')
                    for _ in range(3): float(take())
                    if take()!='}': raise ValueError('Invalid End Site end')
                else: raise ValueError('Unknown BVH field '+field)
            take()
            if row['offset'] is None or len(row['channels']) not in (3,6): raise ValueError('Missing joint definition')
            rotations=[x for x in row['channels'] if x.endswith('rotation')]
            if sorted(rotations)!=['Xrotation','Yrotation','Zrotation']: raise ValueError('Invalid rotation channels')
        if take()!='HIERARCHY': raise ValueError('Missing hierarchy')
        joint(-1)
        if cursor!=len(tokens): raise ValueError('Trailing hierarchy tokens')
        n=int(re.search(r'Frames:\s*(\d+)',motion)[1])
        dt=float(re.search(r'Frame Time:\s*([\d.eE+-]+)',motion)[1])
        values=np.fromstring(motion.split('Frame Time:',1)[1].split('\n',1)[1],sep=' ')
        if n<1 or dt<=0 or not np.isfinite(dt) or values.size!=n*count or not np.isfinite(values).all():
            raise ValueError('Invalid BVH frame count/channels/values')
        if len(set(x['name'] for x in joints))!=len(joints): raise ValueError('Duplicate joints')
        return dict(joints=joints,values=values.reshape(n,count),frame_time=dt,frames=n)
    except (IndexError,TypeError,AttributeError) as error:
        raise ValueError('Invalid BVH structure') from error


def world_motion(motion,frame_slice=None):
    values=motion['values'] if frame_slice is None else motion['values'][frame_slice]
    joints=motion['joints']; n=len(values)
    positions=np.empty((n,len(joints),3)); rotations=np.empty((n,len(joints),3,3))
    for i,row in enumerate(joints):
        data=values[:,row['start']:row['start']+len(row['channels'])]
        translation=np.broadcast_to(row['offset'],(n,3)).copy()
        angles=[]; axes=''
        for j,channel in enumerate(row['channels']):
            # HiPHI's six-channel nodes record full local translation, including
            # rest offsets. Blender's BVH importer also subtracts rest_head_local.
            if channel.endswith('position'): translation[:,'XYZ'.index(channel[0])]=data[:,j]
            elif channel.endswith('rotation'): axes+=channel[0]; angles.append(data[:,j])
            else: raise ValueError('Unknown channel')
        local=Rotation.from_euler(axes,np.stack(angles,axis=1),degrees=True).as_matrix()
        parent=row['parent']
        if parent<0: positions[:,i]=translation; rotations[:,i]=local
        else:
            positions[:,i]=positions[:,parent]+np.einsum('nij,nj->ni',rotations[:,parent],translation)
            rotations[:,i]=rotations[:,parent]@local
    return positions@Y_TO_Z.T*.01,Y_TO_Z@rotations@Y_TO_Z.T


def sample_times(frames,dt,start,seconds,fps=30):
    if (frames<2 or not np.isfinite([dt,start,seconds,fps]).all() or dt<=0 or fps!=30
            or start<0 or seconds<=0 or start+seconds>frames*dt+1e-6):
        raise ValueError('Invalid/out-of-bounds clip')
    count=int(np.floor(seconds*fps+1e-8)); times=start+np.arange(count)/fps
    if count<2 or times[-1]>(frames-1)*dt+1e-8: raise ValueError('Clip exceeds available time samples')
    return times


def read_object_track(path,frames,dt):
    columns=['frame','time_sec','px','py','pz','qx','qy','qz','qw']
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream)
        if reader.fieldnames!=columns: raise ValueError('Unexpected object CSV columns')
        rows=np.array([[float(row[k]) for k in columns] for row in reader])
    if rows.shape!=(frames,9) or not np.isfinite(rows).all(): raise ValueError('Invalid object track')
    if not np.array_equal(rows[:,0],np.arange(frames)) or not np.allclose(rows[:,1],np.arange(frames)*dt,rtol=0,atol=1.1e-6):
        raise ValueError('Object/BVH time mismatch')
    q=rows[:,5:]; norm=np.linalg.norm(q,axis=1)
    if not np.allclose(norm,1,rtol=0,atol=1e-3): raise ValueError('Invalid object quaternion')
    r=Rotation.from_quat(q/norm[:,None]).as_matrix()
    return rows[:,2:5]@Y_TO_Z.T,Rotation.from_matrix(Y_TO_Z@r@Y_TO_Z.T).as_quat()


def resample_poses(positions,quaternions,times,new_times):
    positions=np.asarray(positions); quaternions=np.asarray(quaternions)
    if (positions.shape!=(len(times),3) or quaternions.shape!=(len(times),4)
            or not np.isfinite(positions).all() or not np.isfinite(quaternions).all()
            or np.any(np.diff(times)<=0) or new_times[0]<times[0] or new_times[-1]>times[-1]):
        raise ValueError('Invalid pose timeline')
    p=np.stack([np.interp(new_times,times,positions[:,j]) for j in range(3)],axis=1)
    q=Slerp(times,Rotation.from_quat(quaternions))(new_times).as_quat()
    return p,q


def read_object_mesh(path):
    if not Path(path).is_file(): raise FileNotFoundError('Official object mesh missing: '+str(path))
    points=[]; triangles=[]
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        fields=line.split()
        if not fields: continue
        if fields[0]=='v': points.append([float(x) for x in fields[1:4]])
        elif fields[0]=='f':
            indices=[int(x.split('/')[0]) for x in fields[1:]]
            indices=[i-1 if i>0 else len(points)+i for i in indices]
            if len(indices)<3 or min(indices)<0 or max(indices)>=len(points): raise ValueError('Invalid OBJ face')
            for i in range(1,len(indices)-1): triangles.append([indices[0],indices[i],indices[i+1]])
    vertices=np.asarray(points); faces=np.asarray(triangles)
    if vertices.ndim!=2 or vertices.shape[1]!=3 or len(vertices)<3 or not np.isfinite(vertices).all() or faces.size==0:
        raise ValueError('Invalid object mesh')
    return vertices@Y_TO_Z.T*.01,faces.astype(np.int32)


def surface_query_backend():
    import importlib.util
    return 'exact_triangle_index_argmin_batched' if importlib.util.find_spec('rtree') is not None else 'exact_triangle_naive_batched'


def _closest_indexed_argmin(mesh, queries, face_bounds=None):
    # The vertex distance is a certified upper bound. A face whose AABB is
    # farther away cannot contain the closest point. Preserve original face
    # order, exact triangle projection and first argmin; never use normals to
    # reselect a near tie. Limit projection storage even for dense object meshes.
    import trimesh
    if face_bounds is None:
        face_bounds=(mesh.triangles.min(axis=1),mesh.triangles.max(axis=1))
    lower,upper=face_bounds
    # Isolated OBJ vertices are not points on the triangle surface and cannot
    # certify an upper bound. Match nearby_faces' referenced-vertex convention.
    if mesh.referenced_vertices.all():
        vertex_distance,_=mesh.kdtree.query(queries)
    else:
        from scipy.spatial import cKDTree
        vertex_distance,_=cKDTree(mesh.vertices[mesh.referenced_vertices]).query(queries)
    candidates=trimesh.proximity.nearby_faces(mesh,queries)
    nearest=np.empty_like(queries);distance=np.empty(len(queries));chosen=np.empty(len(queries),dtype=int)
    for i,(query,ids) in enumerate(zip(queries,candidates)):
        ids=np.sort(ids)
        delta=np.maximum(np.maximum(lower[ids]-query,query-upper[ids]),0.)
        bound=vertex_distance[i]**2
        ids=ids[np.einsum('ij,ij->i',delta,delta)<=bound+1e-12*max(1.,bound)]
        if not len(ids): raise ValueError('Spatial query returned no surface candidate')
        best=np.inf
        for start in range(0,len(ids),300_000):
            faces=ids[start:start+300_000]
            projected=trimesh.triangles.closest_point(mesh.triangles[faces],np.broadcast_to(query,(len(faces),3)))
            squared=np.sum((projected-query)**2,axis=1)
            index=int(np.argmin(squared))
            if squared[index]<best:
                best=squared[index];nearest[i]=projected[index];chosen[i]=faces[index]
        distance[i]=np.sqrt(best)
    return nearest,distance,chosen


def surface_contacts(points,object_positions,object_quaternions,vertices,faces):
    import trimesh
    points=np.asarray(points); r=Rotation.from_quat(object_quaternions).as_matrix()
    if points.ndim!=3 or points.shape[0]!=len(r) or points.shape[2]!=3 or not np.isfinite(points).all():
        raise ValueError('Invalid contact positions')
    local=np.einsum('nij,ncj->nci',r.transpose(0,2,1),points-object_positions[:,None,:])
    mesh=trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
    # Keep exact triangle projection, but bound the query/triangle broadcast.
    # A full 55s articulated-hand clip can otherwise create >200M pairs.
    queries=local.reshape(-1,3)
    indexed=surface_query_backend()=='exact_triangle_index_argmin_batched'
    # The spatial index prunes impossible faces, then projects onto the same
    # real triangles. It is not a nearest-vertex or hull approximation.
    bounds=(mesh.triangles.min(axis=1),mesh.triangles.max(axis=1)) if indexed else None
    project=(lambda m,q:_closest_indexed_argmin(m,q,bounds)) if indexed else trimesh.proximity.closest_point_naive
    batch=max(1,min(256,(2_000_000 if indexed else 300_000)//max(1,len(faces))))
    nearest=np.empty_like(queries); distance=np.empty(len(queries),dtype=float)
    for start in range(0,len(queries),batch):
        end=min(start+batch,len(queries))
        nearest[start:end],distance[start:end],_=project(mesh,queries[start:end])
    return distance.reshape(points.shape[:2]),nearest.reshape(points.shape)


def contact_mask(distances,threshold=.04,minimum=3):
    distances=np.asarray(distances)
    if distances.ndim!=2 or not np.isfinite(distances).all() or threshold<=0 or minimum<1:
        raise ValueError('Invalid contact distances')
    mask=distances<=threshold
    for col in range(mask.shape[1]):
        edges=np.diff(np.r_[False,mask[:,col],False].astype(int))
        for start,end in zip(np.where(edges==1)[0],np.where(edges==-1)[0]):
            if end-start<minimum: mask[start:end,col]=False
    return mask
