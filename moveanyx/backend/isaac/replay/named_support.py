"""Vertical support for a placed kinematic interaction on a scene collision plane."""
import numpy as np
from scipy.spatial.transform import Rotation

from moveanyx.backend.isaac.replay.ground_contact import rigid_surface_geometry


def vertical_gap(points, origin, normal):
    """Signed vertical distance above a support plane in world metres."""
    return float(((points - origin) @ normal).min() / normal[2])


class RenderedFootSupport:
    def __init__(self, worker, state, binding):
        import omni.usd
        from pxr import UsdGeom, UsdPhysics

        for key in ("links", "rigid_prims", "mesh_prims"):
            if not isinstance(binding.get(key), dict) or set(binding[key]) != {"left", "right"}:
                raise ValueError(f"Foot support {key} requires both left and right bindings")
        self.fk = state.arm_adapter.fk
        self.links = {side: self.fk.rig.names.index(name) for side, name in binding["links"].items()}
        self.points, self.rigid_paths, _ = rigid_surface_geometry(
            worker, state, binding["rigid_prims"], binding["mesh_prims"])
        self.stage = omni.usd.get_context().get_stage()
        # Collision planes are infinite in PhysX. Ambiguous/elevated platforms
        # are left to a terrain-specific policy with an explicitly selected plane.
        path = binding.get("support_plane_prim")
        prims = [self.stage.GetPrimAtPath(path)] if path else self.stage.Traverse()
        self.planes = [p for p in prims if p and p.IsA(UsdGeom.Plane)
                       and p.HasAPI(UsdPhysics.CollisionAPI)
                       and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()]
        if path and not self.planes:
            raise ValueError(f"Foot support plane is not a scene collision plane: {path}")

    def plane(self):
        from pxr import UsdGeom

        planes = []
        cache = UsdGeom.XformCache()
        for prim in self.planes:
            affine = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float)
            axis = "XYZ".index(UsdGeom.Plane(prim).GetAxisAttr().Get())
            normal = np.linalg.solve(affine[:3,:3], np.eye(3)[axis])
            if abs(normal[2]) > 1.e-6 * np.linalg.norm(normal):
                planes.append((str(prim.GetPath()), affine[3,:3], normal * np.sign(normal[2])))
        return planes[0] if len(planes) == 1 else None

    def correction(self, qpos, position_offset_m, local_offset_m, yaw_radians):
        plane = self.plane()
        if plane is None:
            return 0., {"available": False, "reason": "expected_one_scene_support_plane"}
        path, origin, normal = plane
        positions, rotations, _, _ = self.fk.forward(qpos)
        placement = Rotation.from_euler("Z", yaw_radians).as_matrix()
        gaps = {}
        for side, link in self.links.items():
            points = self.points[side] @ rotations[link].T + positions[link]
            world = (points + local_offset_m) @ placement.T + position_offset_m
            gaps[side] = vertical_gap(world, origin, normal)
        # Only resolve penetration. An already airborne foot retains its clearance.
        lift = max(0., -min(gaps.values()))
        return lift, {"available": True, "plane_prim": path, "lift_m": lift, "original_sole_gaps_m": gaps}

    def rendered_gaps(self):
        from pxr import UsdGeom

        _, origin, normal = self.plane()
        cache = UsdGeom.XformCache()
        gaps = {}
        for side, path in self.rigid_paths.items():
            prim = self.stage.GetPrimAtPath(path)
            affine = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float)
            world = self.points[side] @ affine[:3,:3] + affine[3,:3]
            gaps[side] = vertical_gap(world, origin, normal)
        return gaps
