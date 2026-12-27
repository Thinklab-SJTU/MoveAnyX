"""Sparse surface tracks from the USD geometry underlying an Isaac render product."""

from dataclasses import dataclass
from hashlib import blake2b

import numpy as np

from moveanyx.calibration import project_points
from moveanyx.capture.point_tracking import PointVisibility, projected_point_visibility


_GEOMETRY_UNAVAILABLE = max(PointVisibility) + 1


@dataclass(frozen=True)
class _Source:
    path: str
    instance_id: int
    kind: str
    offset: int
    indices: np.ndarray
    mesh_signature: bytes = b""


def _mesh_topology(mesh, time):
    attributes = (mesh.GetFaceVertexCountsAttr(), mesh.GetFaceVertexIndicesAttr(), mesh.GetHoleIndicesAttr())
    values = [attribute.Get(time) for attribute in attributes]
    return tuple(np.asarray(value if value is not None else (), dtype=np.int32) for value in values)


def _mesh_signature(topology, point_count):
    digest = blake2b(digest_size=16)
    digest.update(np.asarray((point_count, *(len(array) for array in topology)), dtype=np.int64).tobytes())
    for array in topology:
        digest.update(array.tobytes())
    return digest.digest()


class _FrameGeometry:
    """Read time-sampled USD and live rigid poses from a single render snapshot."""

    def __init__(self, stage, time_code, live_body_pose):
        from pxr import Usd, UsdGeom, UsdSkel

        self.stage = stage
        self.time = Usd.TimeCode(time_code)
        self.meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
        self.xforms = UsdGeom.XformCache(self.time)
        self.skeletons = UsdSkel.Cache()
        self.skeleton_roots = set()
        self.body_xforms = {}
        self.live_body_pose = live_body_pose

    def world_matrix(self, prim):
        from pxr import Gf, UsdGeom, UsdPhysics

        authored = self.xforms.GetLocalToWorldTransform(prim)
        if self.live_body_pose is None:
            return np.asarray(authored)
        cursor = prim
        while cursor and not cursor.IsPseudoRoot():
            if cursor.HasAPI(UsdPhysics.RigidBodyAPI):
                rigid = UsdPhysics.RigidBodyAPI(cursor)
                if rigid.GetRigidBodyEnabledAttr().Get(self.time):
                    path = str(cursor.GetPath())
                    if path not in self.body_xforms:
                        body_authored = self.xforms.GetLocalToWorldTransform(cursor)
                        position, quat = self.live_body_pose(path)
                        if not np.isfinite(position).all() or not np.isfinite(quat).all():
                            raise ValueError("non-finite Fabric rigid body pose")
                        world_transform = Gf.Transform(body_authored)
                        world_transform.SetTranslation(Gf.Vec3d(*map(float, position)))
                        rotation = Gf.Quatd(float(quat[0]), Gf.Vec3d(*map(float, quat[1:])))
                        world_transform.SetRotation(Gf.Rotation(rotation))
                        self.body_xforms[path] = body_authored.GetInverse() * world_transform.GetMatrix()
                    return np.asarray(authored * self.body_xforms[path])
            xformable = UsdGeom.Xformable(cursor)
            if xformable and xformable.GetResetXformStack():
                break
            cursor = cursor.GetParent()
        return np.asarray(authored)

    def mesh_points(self, prim, points):
        from pxr import Usd, UsdSkel, Vt

        binding = UsdSkel.BindingAPI(prim)
        skeleton = binding.GetInheritedSkeleton()
        if not skeleton:
            return np.asarray(points), prim
        root = UsdSkel.Root.Find(prim)
        if not root:
            raise ValueError("bound skeleton has no SkelRoot")
        path = root.GetPath()
        if path not in self.skeleton_roots:
            self.skeletons.Populate(root, Usd.TraverseInstanceProxies())
            self.skeleton_roots.add(path)
        skin = self.skeletons.GetSkinningQuery(prim)
        skel = self.skeletons.GetSkelQuery(skeleton)
        if not skin or not skel:
            raise ValueError("USD skinning query unavailable for bound skeleton")
        # These USD APIs mutate the Vt array. Keep the stage-owned source intact.
        deformed = Vt.Vec3fArray.FromNumpy(np.array(points, dtype=np.float32, copy=True))
        if skin.HasBlendShapes():
            animation = skel.GetAnimQuery()
            if animation and animation.GetBlendShapeOrder():
                weights = animation.ComputeBlendShapeWeights(self.time)
                mapper = skin.GetBlendShapeMapper()
                if mapper is None or mapper.IsNull():
                    raise ValueError("USD blend shape order unavailable")
                weights = mapper.Remap(weights)
                shapes = UsdSkel.BlendShapeQuery(binding)
                sub_weights, shape_indices, sub_indices = shapes.ComputeSubShapeWeights(weights)
                if not shapes.ComputeDeformedPoints(
                    sub_weights, shape_indices, sub_indices, shapes.ComputeBlendShapePointIndices(),
                    shapes.ComputeSubShapePointOffsets(), deformed,
                ):
                    raise ValueError("USD blend shape evaluation failed")
        if skin.HasJointInfluences():
            transforms = skel.ComputeSkinningTransforms(self.time)
            if not skin.ComputeSkinnedPoints(transforms, deformed, self.time):
                raise ValueError("USD joint skinning failed")
            return np.asarray(deformed), skeleton.GetPrim()
        return np.asarray(deformed), prim


def _cube_points(size):
    # Face interiors reduce ambiguous raster labels right at an analytic edge.
    grid = np.array([(u, v) for u in (-.5, 0., .5) for v in (-.5, 0., .5)])
    faces = [np.roll(np.column_stack((np.full(len(grid), sign), grid)), axis, axis=1)
             for axis in range(3) for sign in (-1., 1.)]
    return np.concatenate(faces) * (size / 2.)


def _sphere_points(radius, count):
    index = np.arange(count) + .5
    z = 1. - 2. * index / count
    angle = index * (np.pi * (3. - np.sqrt(5.)))
    horizontal = np.sqrt(1. - z * z)
    return radius * np.column_stack((horizontal * np.cos(angle), horizontal * np.sin(angle), z))


class PointTracker:
    """Assign stable point indices as supported prims enter the camera view.

    Each source is enrolled once per sensor. Its original sample positions in
    the topology are re-evaluated after motion, including after full occlusion.
    """

    def __init__(self, *, points_per_source=64, max_sources=128, depth_tolerance_m=.02):
        self.points_per_source = points_per_source
        self.max_sources = max_sources
        self.depth_tolerance_m = depth_tolerance_m
        self.sources = {}
        self.point_count = 0

    def _mesh_source(self, geometry, prim, instance_id):
        from pxr import UsdGeom

        mesh = UsdGeom.Mesh(prim)
        if mesh.GetSubdivisionSchemeAttr().Get(geometry.time) != "none":
            raise ValueError("subdivision surface is not supported")
        points = mesh.GetPointsAttr().Get(geometry.time)
        topology = _mesh_topology(mesh, geometry.time)
        counts, indices, holes = topology
        if (points is None or not counts.size or counts.sum() != len(indices)
                or counts.min() < 3 or indices.min() < 0 or indices.max() >= len(points)):
            raise ValueError("empty or malformed mesh topology")
        face_offsets = np.concatenate(([0], np.cumsum(counts)))
        triangles = np.flatnonzero(counts == 3)
        triangles = triangles[~np.isin(triangles, holes)]
        if len(triangles):
            anchors = indices[face_offsets[triangles, None] + np.arange(3)]
            kind = "triangle_centroid"
        else:
            face_for_corner = np.repeat(np.arange(len(counts)), counts)
            anchors = np.unique(indices[~np.isin(face_for_corner, holes)])[:, None]
            kind = "mesh_vertex"
        if not len(anchors):
            raise ValueError("mesh has no usable surface faces")
        sampled = np.linspace(0, len(anchors), min(len(anchors), self.points_per_source), endpoint=False)
        return _Source(str(prim.GetPath()), instance_id, kind, self.point_count,
                       anchors[sampled.astype(np.intp)], _mesh_signature(topology, len(points)))

    def _add_source(self, geometry, path, instance_id):
        from pxr import UsdGeom

        prim = geometry.stage.GetPrimAtPath(path)
        if not prim:
            raise ValueError("render instance has no accessible USD prim")
        if prim.IsA(UsdGeom.Mesh):
            return self._mesh_source(geometry, prim, instance_id)
        if prim.IsA(UsdGeom.Cube):
            indices = np.linspace(0, 54, min(54, self.points_per_source), endpoint=False).astype(np.intp)
            return _Source(path, instance_id, "cube_surface", self.point_count, indices)
        if prim.IsA(UsdGeom.Sphere):
            return _Source(path, instance_id, "sphere_surface", self.point_count,
                           np.arange(self.points_per_source, dtype=np.intp))
        raise ValueError(f"geometry type {prim.GetTypeName() or 'unknown'} is not supported")

    @staticmethod
    def _sample_source(geometry, source):
        from pxr import UsdGeom

        prim = geometry.stage.GetPrimAtPath(source.path)
        if not prim or UsdGeom.Imageable(prim).ComputeVisibility(geometry.time) == "invisible":
            raise ValueError("tracked geometry is inactive or hidden")
        if source.kind == "cube_surface" and prim.IsA(UsdGeom.Cube):
            size = UsdGeom.Cube(prim).GetSizeAttr().Get(geometry.time)
            points = _cube_points(size)[source.indices]
        elif source.kind == "sphere_surface" and prim.IsA(UsdGeom.Sphere):
            radius = UsdGeom.Sphere(prim).GetRadiusAttr().Get(geometry.time)
            points = _sphere_points(radius, len(source.indices))
        elif source.mesh_signature and prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            points = mesh.GetPointsAttr().Get(geometry.time)
            if (mesh.GetSubdivisionSchemeAttr().Get(geometry.time) != "none" or points is None
                    or _mesh_signature(_mesh_topology(mesh, geometry.time), len(points)) != source.mesh_signature):
                raise ValueError("tracked mesh topology changed")
            points, prim = geometry.mesh_points(prim, points)
            points = points[source.indices].mean(axis=1)
        else:
            raise ValueError("tracked geometry type changed")
        matrix = geometry.world_matrix(prim)
        world = (points @ matrix[:3, :3] + matrix[3, :3]) * geometry.meters_per_unit
        if not np.isfinite(world).all():
            raise ValueError("tracked geometry has non-finite world positions")
        return world

    def capture(self, stage, *, time_code, calibration, T_camera_opencv_world,
                depth_m, instance_ids, instance_paths, clipping_range, live_body_pose=None):
        """Return aligned per-point arrays and serializable per-frame metadata."""
        from pxr import Tf

        height, width = np.asarray(depth_m).shape
        if (instance_ids.shape != (height, width) or list(calibration["resolution"]) != [width, height]):
            raise ValueError("Point tracking needs aligned depth, instance IDs and camera calibration")
        geometry = _FrameGeometry(stage, time_code, live_body_pose)
        ids, pixel_counts = np.unique(instance_ids, return_counts=True)
        order = np.lexsort((ids, -pixel_counts))
        unsupported = []
        for index in order:
            instance_id = int(ids[index])
            path = instance_paths.get(str(instance_id)) or instance_paths.get(instance_id)
            if not path or path in self.sources or len(self.sources) >= self.max_sources:
                continue
            try:
                source = self._add_source(geometry, path, instance_id)
            except (ValueError, RuntimeError, Tf.ErrorException) as error:
                unsupported.append({"prim_path": path, "reason": str(error)})
                continue
            self.sources[path] = source
            self.point_count += len(source.indices)

        world = np.full((self.point_count, 3), np.nan, dtype=np.float32)
        uv = np.full((self.point_count, 2), np.nan, dtype=np.float32)
        point_z = np.full(self.point_count, np.nan, dtype=np.float32)
        residual = np.full_like(point_z, np.nan)
        sampled_ids = np.zeros(self.point_count, dtype=np.uint32)
        states = np.full(self.point_count, _GEOMETRY_UNAVAILABLE, dtype=np.uint8)
        chunks = []
        transform = np.asarray(T_camera_opencv_world)
        near, far = np.asarray(clipping_range) * geometry.meters_per_unit
        for source in self.sources.values():
            count = len(source.indices)
            rows = slice(source.offset, source.offset + count)
            chunk = dict(prim_path=source.path, instance_id=source.instance_id, point_offset=source.offset,
                         point_count=count, anchor_kind=source.kind)
            chunks.append(chunk)
            try:
                points = self._sample_source(geometry, source)
            except (ValueError, RuntimeError, Tf.ErrorException) as error:
                chunk["geometry_error"] = str(error)
                continue
            local = points @ transform[:3, :3].T + transform[:3, 3]
            pixels, forward = project_points(local, calibration["model"], calibration["K"], calibration["distortion"])
            z = local[:, 2]
            in_frame = (forward & (z >= near) & (z <= far) & (pixels[:, 0] >= 0.) & (pixels[:, 0] < width)
                        & (pixels[:, 1] >= 0.) & (pixels[:, 1] < height))
            visibility = projected_point_visibility(pixels, in_frame, z, depth_m=depth_m,
                instance_ids=instance_ids, expected_ids=(source.instance_id,), depth_tolerance_m=self.depth_tolerance_m)
            world[rows], uv[rows], point_z[rows] = points, pixels, z
            states[rows] = visibility["visibility_state"]
            sampled_ids[rows] = visibility["sampled_instance_id"]
            residual[rows] = visibility["depth_residual_m"]

        visible = states == PointVisibility.VISIBLE
        occluded = np.isin(states, [PointVisibility.OCCLUDED_OTHER, PointVisibility.SELF_OCCLUDED])
        arrays = {
            "vertex": uv,
            "vertex_world_m": world,
            "vertex_index": np.arange(self.point_count, dtype=np.uint32),
            "vertex_visible": visible,
            "vertex_visibility_valid": visible | occluded,
            "vertex_visibility_state": states,
            "vertex_view_z_m": point_z,
            "vertex_sampled_instance_id": sampled_ids,
            "vertex_depth_residual_m": residual,
        }
        return arrays, {"point_tracking": {
            "chunks": chunks,
            "unsupported_visible_prims": unsupported,
            "max_sources": self.max_sources,
            "points_per_source": self.points_per_source,
            "usd_time_code": float(time_code),
            "vertex_units": "continuous image XY in pixels, pixel centres at half integers",
            "vertex_world_coordinates": "native Isaac USD world XYZ in metres",
            "vertex_depth_convention": "OpenCV camera +Z in metres",
            "visibility_source": "current render depth and exact prim instance at the containing pixel",
            "depth_tolerance_m": self.depth_tolerance_m,
            "visibility_states": {**{item.name: int(item) for item in PointVisibility},
                                  "GEOMETRY_UNAVAILABLE": _GEOMETRY_UNAVAILABLE},
        }}
