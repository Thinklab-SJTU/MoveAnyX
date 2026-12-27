"""Ray queries over optional non-colliding USD polygon geometry."""

from dataclasses import dataclass

import numpy as np
import warp as wp


_CUBE_CORNERS = np.array(((-1., -1., -1.), (1., -1., -1.), (1., 1., -1.), (-1., 1., -1.),
                          (-1., -1., 1.), (1., -1., 1.), (1., 1., 1.), (-1., 1., 1.)))
_CUBE_TRIANGLES = np.array(((0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
                            (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
                            (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)), dtype=np.int32)


@wp.kernel
def _trace(mesh: wp.uint64, origin: wp.vec3, directions: wp.array(dtype=wp.vec3),
           max_distance: float, distances: wp.array(dtype=float),
           velocities: wp.array(dtype=wp.vec3), faces: wp.array(dtype=int)):
    i = wp.tid()
    hit = wp.mesh_query_ray(mesh, origin, directions[i], max_distance)
    if hit.result:
        distances[i] = hit.t
        velocities[i] = wp.mesh_eval_velocity(mesh, hit.face, hit.u, hit.v)
        faces[i] = hit.face


@dataclass(frozen=True)
class _MeshSnapshot:
    points_world_m: np.ndarray
    faces: np.ndarray


def _triangles(counts: np.ndarray, indices: np.ndarray, holes: set[int]) -> np.ndarray:
    if len(counts) == 0:
        return np.empty((0, 3), dtype=np.int32)
    if np.all(counts == 3) and not holes:
        return indices.reshape((-1, 3))
    result = []
    offset = 0
    for face_index, count in enumerate(counts):
        if face_index not in holes and count >= 3:
            face = indices[offset:offset + count]
            result.extend((face[0], face[index], face[index + 1]) for index in range(1, count - 1))
        offset += count
    return np.asarray(result, dtype=np.int32).reshape((-1, 3))


class VisualRayScene:
    """World-space raycast mesh from visible USD polygons and cubes without colliders.

    Rigid collider geometry is handled by PhysX. This path covers imported
    visuals and task props driven by authored USD transforms/points.
    """

    def __init__(self):
        self._last_time = None
        self._snapshots: dict[str, _MeshSnapshot] = {}
        self._previous_time = None
        self._previous_snapshots: dict[str, _MeshSnapshot] = {}

    def query(self, stage, origin, directions, max_range, timestamp, stage_time_code, ignore_path, *, velocity):
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdSkel

        ray_count = len(directions)
        distances = np.full(ray_count, np.inf, dtype=np.float32)
        velocities = np.zeros((ray_count, 3), dtype=np.float32)
        valid = np.zeros(ray_count, dtype=bool)
        if not ray_count:
            return distances, velocities, valid

        # These stages use metres. Sample authored time values when available
        # and fall back to default-time geometry and transforms otherwise.
        time = Usd.TimeCode(stage_time_code)
        xforms = UsdGeom.XformCache(time)
        ignored = Sdf.Path(ignore_path) if ignore_path else None
        if self._last_time is not None and timestamp != self._last_time:
            self._previous_time = self._last_time
            self._previous_snapshots = self._snapshots
        snapshots = {}
        points = []
        points_velocity = []
        faces = []
        face_validity = []
        vertex_offset = 0
        for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
            if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cube)):
                continue
            if ignored is not None and prim.GetPath().HasPrefix(ignored):
                continue
            if prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get(time):
                continue
            # Use collider geometry for articulated and rigid bodies. Their
            # render poses may live exclusively in Fabric instead of USD.
            ancestor = prim
            while ancestor and not ancestor.IsPseudoRoot() and not ancestor.HasAPI(UsdPhysics.RigidBodyAPI):
                ancestor = ancestor.GetParent()
            if ancestor and ancestor.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            imageable = UsdGeom.Imageable(prim)
            if imageable.ComputeVisibility(time) == UsdGeom.Tokens.invisible or imageable.ComputePurpose() in (
                UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy,
            ):
                continue
            if prim.IsA(UsdGeom.Cube):
                local = _CUBE_CORNERS * (0.5 * UsdGeom.Cube(prim).GetSizeAttr().Get(time))
                topology = _CUBE_TRIANGLES
            else:
                if UsdSkel.BindingAPI(prim).GetInheritedSkeleton():
                    continue
                mesh = UsdGeom.Mesh(prim)
                local = np.asarray(mesh.GetPointsAttr().Get(time), dtype=np.float64)
                if local.ndim != 2 or len(local) < 3:
                    continue
                counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(time), dtype=np.int32)
                indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(time), dtype=np.int32)
                holes = set(mesh.GetHoleIndicesAttr().Get(time) or [])
                if (counts.ndim != 1 or indices.ndim != 1 or not indices.size or counts.sum() != len(indices)
                        or indices.min() < 0 or indices.max() >= len(local)):
                    continue
                topology = _triangles(counts, indices, holes)
                if not topology.size:
                    continue
            transform = np.asarray(xforms.GetLocalToWorldTransform(prim))
            world = local @ transform[:3, :3] + transform[3, :3]
            path = str(prim.GetPath())
            if velocity:
                snapshots[path] = _MeshSnapshot(world, topology)
            # Cull distant meshes before constructing the shared acceleration structure.
            closest = np.clip(origin, np.min(world, axis=0), np.max(world, axis=0))
            if np.linalg.norm(closest - origin) > max_range:
                continue
            old = self._previous_snapshots.get(path)
            moving_sample_valid = (velocity and old is not None and timestamp > self._previous_time
                                   and old.points_world_m.shape == world.shape
                                   and np.array_equal(old.faces, topology))
            if moving_sample_valid:
                points_velocity.append((world - old.points_world_m) / (timestamp - self._previous_time))
            else:
                points_velocity.append(np.zeros_like(world))
            points.append(world)
            faces.append(topology + vertex_offset)
            face_validity.append(np.full(len(topology), moving_sample_valid, dtype=bool))
            vertex_offset += len(world)

        self._last_time = timestamp
        self._snapshots = snapshots
        if not faces:
            return distances, velocities, valid
        device = "cpu"
        mesh = wp.Mesh(points=wp.array(np.concatenate(points), dtype=wp.vec3, device=device),
                       indices=wp.array(np.concatenate(faces).ravel(), dtype=wp.int32, device=device),
                       velocities=wp.array(np.concatenate(points_velocity), dtype=wp.vec3, device=device))
        distance_buffer = wp.array(distances, dtype=wp.float32, device=device)
        velocity_buffer = wp.zeros(ray_count, dtype=wp.vec3, device=device)
        face_buffer = wp.full(ray_count, -1, dtype=wp.int32, device=device)
        wp.launch(_trace, dim=ray_count, inputs=[mesh.id, wp.vec3(*origin),
                  wp.array(directions, dtype=wp.vec3, device=device), float(max_range)],
                  outputs=[distance_buffer, velocity_buffer, face_buffer], device=device)
        face_index = face_buffer.numpy()
        has_face = face_index >= 0
        valid[has_face] = np.concatenate(face_validity)[face_index[has_face]]
        return distance_buffer.numpy().copy(), velocity_buffer.numpy().copy(), valid
