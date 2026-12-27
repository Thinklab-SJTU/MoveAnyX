"""Map a captured contact onto another load using its actual triangle surface."""
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from moveanyx.contact.material_surface import mesh_hash
from moveanyx.contact.object_surface import TriangleSurface, TriangleMaterialContact
from moveanyx.hoi.planning.loaded_distance import LoadedTriangleSurface


class LoadedSurfaceMap:
    """Align bounding frames and project the source triangle point onto the target.

    Source material identity remains fixed. The projection is evaluated in
    object-local coordinates, so the mapped point follows the load through turns.
    """

    def __init__(self, source, faces, target, triangles, *, target_role):
        self.source_vertices = np.asarray(source, float)
        self.source_faces = np.asarray(faces, int)
        self.target_vertices = np.asarray(target, float)
        self.target_faces = np.asarray(triangles, int)
        self.source_sha256 = mesh_hash(self.source_vertices, self.source_faces)
        self.target_sha256 = mesh_hash(self.target_vertices, self.target_faces)
        self.target_role = target_role
        self.source = TriangleSurface(self.source_vertices, self.source_faces)
        self.target_surface = LoadedTriangleSurface(self.target_vertices, self.target_faces)
        source_span = np.ptp(self.source_vertices, axis=0)
        target_span = np.ptp(self.target_vertices, axis=0)
        if np.any(source_span <= 0) or np.any(target_span <= 0):
            raise ValueError("A carried volume needs three nonzero dimensions")
        self.scale = target_span / source_span
        self.source_centre = (self.source_vertices.min(0)+self.source_vertices.max(0))/2
        self.target_centre = (self.target_vertices.min(0)+self.target_vertices.max(0))/2

    def source_feature(self, contract):
        feature = TriangleMaterialContact(int(contract['triangle']),
                    tuple(contract['barycentric']), int(contract['source_material_vertex']))
        return feature.point(self.source_vertices, self.source_faces)

    def project_pair(self, contracts):
        """Choose opposing surface patches in a shared object frame.

        Preserve the captured grip axis and midpoint. A broad planar support
        provides room to preserve individual source tangential offsets; on
        curved or narrow patches, opposed tangencies remain preferred.
        """
        sides = tuple(contracts)
        source = np.asarray([self.source_feature(contracts[s]) for s in sides])
        axis = source[0] - source[1]
        axis /= np.linalg.norm(axis)
        normal = np.asarray([contracts[s]['source_normal'] for s in sides])
        opposing = normal[0] - normal[1]
        if np.linalg.norm(opposing) > 1.e-6:
            axis = opposing / np.linalg.norm(opposing)
        wanted = self.target_centre + (source-self.source_centre)*self.scale
        mid = wanted.mean(axis=0)
        # Support friction acts on opposite sides. Search in a common plane
        # through the scaled captured midpoint, with a soft preference for
        # the object's centre to accommodate curved or tapered geometry.
        tri = self.target_surface.triangles
        normal = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        area=.5*np.linalg.norm(normal,axis=1)
        valid = area>5.e-11
        normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1.e-12)
        centroid = tri.mean(axis=1)
        normal *= np.where(np.sum(normal*(centroid-self.target_centre),axis=1)<0.,-1.,1.)[:,None]
        # Add projected samples on the two side supports and triangle centres.
        local = self.target_vertices-self.target_centre
        half = np.max(np.abs(local @ axis))
        radius = max(half,.02)
        samples = []
        flatness = []
        for index,sign in enumerate((1.,-1.)):
            guess = mid + axis*(sign*half-(mid-self.target_centre)@axis)
            hit = self.target_surface.nearest(guess[None])
            face=int(hit["triangles"][0])
            # Measure coplanar area independently of how a face is triangulated.
            flat = ((normal@normal[face])>np.cos(np.deg2rad(5.)))
            flat &= np.abs((centroid-centroid[face])@normal[face])<.001
            planar=float(np.clip(2.*area[flat].sum()/radius**2-1.,0.,1.))
            flatness.append(planar)
            target=mid+planar*(wanted[index]-mid)
            preferred=target+axis*(sign*half-(target-self.target_centre)@axis)
            if planar>0.:
                hit=self.target_surface.nearest(np.stack((guess,preferred,.5*(guess+preferred))))
            ids = np.r_[hit['triangles'],np.flatnonzero(valid)]
            points = np.vstack([hit['points'],centroid[valid]])
            bary = np.vstack([hit['barycentric'],np.full((valid.sum(),3),1/3)])
            normals = normal[ids]
            offset = points-target
            tangents = offset-(offset@axis)[:,None]*axis
            alignment = normals @ (sign*axis)
            cost = (np.linalg.norm(tangents,axis=1)/radius)**2 + 2.*(1.-alignment)**2
            cost += .3*(((points-mid)@axis-sign*half)/radius)**2
            keep = np.argsort(cost)[:min(36,len(cost))]
            samples.append((points[keep],normals[keep],ids[keep],bary[keep],cost[keep]))
        a,na,ia,ba,ca = samples[0]
        b,nb,ib,bb,cb = samples[1]
        delta = a[:,None]-b
        span = delta@axis
        lateral = delta-span[...,None]*axis
        planar=float(min(flatness))
        authored=wanted[0]-wanted[1]
        authored-=axis*(authored@axis)
        pair=ca[:,None]+cb+(1.8-1.3*planar)*np.sum(lateral*lateral,axis=2)/radius**2
        pair+=.7*planar*np.sum((lateral-authored)**2,axis=2)/radius**2
        pair += .8*(1.+na@nb.T)**2 + 2.*np.maximum(0.,.8-span/radius)**2
        i,j = np.unravel_index(pair.argmin(),pair.shape)
        return {side:dict(triangle=int(ids[index]),barycentric=bary[index].tolist(),
                         normal=normals[index].tolist(),point=points[index].tolist(),
                         mesh_sha256=self.target_sha256)
                for side,(points,normals,ids,bary,cost),index in zip(sides,samples,(i,j))}
    def resolve(self, contract):
        if self.source_sha256 != contract['source_mesh_sha256']:
            raise ValueError("Source surface changed")
        target = contract['loaded_target_triangles'][self.target_role]
        if target['mesh_sha256'] != self.target_sha256:
            raise ValueError("Mapped load geometry changed")
        feature = TriangleMaterialContact(target['triangle'], tuple(target['barycentric']),
                                         int(contract['source_material_vertex']))
        point = feature.point(self.target_vertices, self.target_faces)
        return feature.material_vertex, point, np.asarray(target['normal'])


def prepare_load_surface(replay, output, request):
    from moveanyx.hoi.pipeline import _task_object_replay, _link_replay_input
    from moveanyx.contact.object_relative_surface import surface_map
    original = json.loads((replay/'g1_replay.json').read_bytes())
    if original.get('object_relative_surface_kind') != 'triangle_material_v1':
        raise ValueError("Loaded source must have an observed triangle contact")
    # The standard mesh replacement is geometry-only here. Retain original
    # fitted bones, source-contact weights and material identities.
    from moveanyx.hoi.planning.loaded_mesh import prepare_geometry
    mesh,geometry_receipt=prepare_geometry(request.task_object_mesh,output/"loaded_target.obj",
                                          request.query_axis_for_source_axis)
    task = _task_object_replay(replay, output, replace(request, task_object_mesh=mesh,
                               contact_strategy=None, task_hand_pose_policy=None,
                               preserve_native_object_geometry=False))
    file = task/'g1_replay.json'
    manifest = json.loads(file.read_bytes())
    manifest.update(task_hand_pose_policy="object_relative_pose_v2",
                    loaded_surface_correspondence="projected_triangle_v1",
                    loaded_target_geometry=geometry_receipt,
                    ground_contact_source_replay=str(replay),
                    object_relative_source_replay=str(replay))
    for key in ('ground_contact_rig_file','original_human_pose_sha256'):
        if key in original:
            manifest[key] = original[key]
    _link_replay_input(replay, task, Path(original['ground_contact_rig_file']))
    contacts = manifest['object_relative_contacts']
    maps = {role: surface_map(manifest, role) for role in ('source_object','target_object')}
    pairs = {role:mapping.project_pair(contacts) for role,mapping in maps.items()}
    for side, contract in contacts.items():
        contract['loaded_target_triangles'] = {role:pair[side] for role,pair in pairs.items()}
        contract['target_mesh_sha256_by_role'] = {role:mapping.target_sha256 for role,mapping in maps.items()}
    file.write_text(json.dumps(manifest,separators=(',',':')),encoding='utf8')
    return task

