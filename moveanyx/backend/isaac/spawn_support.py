"""Measure the lower surface of a rigid articulation in its current USD pose."""

import numpy as np


def lowest_support_z(root, *, physical=False):
    from pxr import Usd, UsdGeom, UsdPhysics

    transforms = UsdGeom.XformCache()
    visible_z = collision_z = np.inf
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        shape = UsdGeom.Gprim(prim)
        collider = UsdPhysics.CollisionAPI(prim)
        active_collider = collider and collider.GetCollisionEnabledAttr().Get()
        visible = (shape.ComputePurpose() in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)
                   and shape.ComputeVisibility() != UsdGeom.Tokens.invisible)
        if not (visible or active_collider):
            continue
        # USD row vectors: dot a local point with this column for world Z.
        transform = np.asarray(transforms.GetLocalToWorldTransform(prim))
        axis_z = transform[:3, 2]
        height = transform[3, 2]
        if prim.IsA(UsdGeom.Mesh):
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
            if points.size == 0 or points.ndim != 2:
                continue
            height += np.min(points @ axis_z)
        elif prim.IsA(UsdGeom.Sphere):
            height -= prim.GetAttribute("radius").Get() * np.linalg.norm(axis_z)
        elif prim.IsA(UsdGeom.Cube):
            height -= prim.GetAttribute("size").Get() * np.abs(axis_z).sum() / 2
        elif prim.GetTypeName() in ("Capsule", "Cylinder", "Cone"):
            axis = ("X", "Y", "Z").index(prim.GetAttribute("axis").Get())
            half = prim.GetAttribute("height").Get() * axis_z[axis] / 2
            radius = prim.GetAttribute("radius").Get()
            if prim.IsA(UsdGeom.Capsule):
                height -= abs(half) + radius * np.linalg.norm(axis_z)
            else:
                radial = radius * np.linalg.norm(np.delete(axis_z, axis))
                if prim.IsA(UsdGeom.Cone):
                    height += min(half, -half - radial)
                else:
                    height -= abs(half) + radial
        else:
            # An authored extent is a conservative support bound for other Gprims.
            extent = shape.GetExtentAttr().Get()
            if extent is None:
                continue
            height += np.minimum(np.asarray(extent[0]) * axis_z,
                                 np.asarray(extent[1]) * axis_z).sum()
        if not np.isfinite(height):
            raise ValueError(f"Invalid support geometry at {prim.GetPath()}")
        if visible:
            visible_z = min(visible_z, height)
        if active_collider:
            collision_z = min(collision_z, height)
    # Collision approximations can protrude visibly below the shoes. For
    # kinematic replay the rendered surface defines ground contact. Physics
    # position control seats the actual collision shapes on the support.
    for height in ((collision_z, visible_z) if physical else (visible_z, collision_z)):
        if np.isfinite(height):
            return float(height)
    raise ValueError(f"Ground spawn requires visible or collision geometry under {root.GetPath()}")
