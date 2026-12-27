"""Local, approach-facing surface for hand contact on an open scan."""

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch.nn.functional import grid_sample


class ContactSheet:
    """Rasterize the first original triangle seen along the palm approach.

    The chart only covers the contact neighborhood. It closes no mesh and is
    not a collision metric. The original triangles remain the acceptance test.
    """

    def __init__(self, triangles, centre, forward, tangent, normal, radius, device):
        self.centre = centre
        self.axes = np.stack((forward, tangent, normal))
        self.radius = radius
        self.size = 161
        self.spacing = 2 * radius / (self.size - 1)
        z = np.full((self.size, self.size), -np.inf)
        bottom = np.full_like(z, np.inf)
        local = (triangles - centre) @ self.axes.T
        nearby = np.abs(local.mean(axis=1)[:, 2]) < 0.065
        nearby &= (local[:, :, :2].min(axis=1) <= radius).all(axis=-1)
        nearby &= (local[:, :, :2].max(axis=1) >= -radius).all(axis=-1)
        for triangle in local[nearby]:
            xy = (triangle[:, :2] + radius) / self.spacing
            edge = (xy[1:] - xy[0]).T
            if abs(np.linalg.det(edge)) < 1e-8:
                continue
            lower = np.maximum(np.floor(xy.min(axis=0)).astype(int), 0)
            upper = np.minimum(np.ceil(xy.max(axis=0)).astype(int) + 1, self.size)
            x = np.arange(lower[0], upper[0])
            y = np.arange(lower[1], upper[1])
            if not len(x) or not len(y):
                continue
            xx, yy = np.meshgrid(x, y)
            bary = (np.stack((xx, yy), axis=-1) - xy[0]) @ np.linalg.inv(edge).T
            valid = (bary >= -1e-8).all(axis=-1) & (bary.sum(axis=-1) <= 1.0 + 1e-8)
            height = triangle[0, 2] + bary @ (triangle[1:, 2] - triangle[0, 2])
            z[yy[valid], xx[valid]] = np.maximum(z[yy[valid], xx[valid]], height[valid])
            bottom[yy[valid], xx[valid]] = np.minimum(bottom[yy[valid], xx[valid]], height[valid])
        valid = np.isfinite(z)
        if not valid.any():
            raise ValueError("Palm approach did not find a local scan surface")
        distance, nearest = distance_transform_edt(~valid, return_indices=True)
        self.height = z[tuple(nearest)]
        self.bottom = bottom[tuple(nearest)]
        # Retain a small footprint margin for raster discretization. Leave
        # genuine scan holes and apertures outside the constraint.
        self.coverage = np.maximum(1.0 - distance / 2.0, 0.0)
        self.grid = torch.as_tensor(
            np.stack((self.height, self.bottom, self.coverage))[None],
            device=device,
            dtype=torch.float32,
        )

    def project(self, points, offset):
        coords = (points - self.centre) @ self.axes.T
        indices = np.clip(
            np.rint((coords[:, :2] + self.radius) / self.spacing).astype(int), 0, self.size - 1
        )
        coords[:, 2] = self.height[indices[:, 1], indices[:, 0]] + offset
        return coords @ self.axes + self.centre

    def local(self, points):
        centre = torch.as_tensor(self.centre, device=points.device, dtype=points.dtype)
        axes = torch.as_tensor(self.axes, device=points.device, dtype=points.dtype)
        return (points - centre) @ axes.T

    def depth(self, points, margin=0.0006):
        flat = self.local(points).reshape(-1, 3)
        xy = (flat[:, :2] / self.radius).reshape(1, 1, -1, 2)
        height, bottom, coverage = grid_sample(self.grid, xy, align_corners=True)[0, :, 0]
        depth = torch.minimum(height - flat[:, 2], flat[:, 2] - bottom)
        depth = torch.relu(depth + margin) * coverage
        return depth.reshape(points.shape[:-1])
