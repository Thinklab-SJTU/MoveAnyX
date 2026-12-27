"""SMPL-X vertex clips using the same animation queue as articulation clips.

Vertices are an internal representation, never robot joint coordinates.
Only the floating root uses the shared root-motion transform helper.
"""
from pathlib import Path
import numpy as np
from moveanyx.motion.articulation import ArticulationClip
from moveanyx.backend.isaac.animation import AnimationScheduler

def sample_array(values, frame):
    x = float(np.clip(frame, 0, len(values) - 1))
    a = int(x)
    b = min(a + 1, len(values) - 1)
    return (1 - (x - a)) * values[a] + (x - a) * values[b]

class MeshAnimationClip:

    def __init__(self, archive, name, path):
        prefix = name + '__'
        self.path = Path(path)
        self.vertices = np.asarray(archive[prefix + 'vertices'], dtype=np.float32)
        self.root_xy = np.asarray(archive[prefix + 'root_xy'], dtype=float)
        self.root_z = np.asarray(archive[prefix + 'root_z'], dtype=float)
        self.fps = float(archive[prefix + 'fps'])
        yaw = np.asarray(archive[prefix + 'yaw'], dtype=float)
        if self.vertices.ndim != 3 or self.vertices.shape[-1] != 3 or len(self.vertices) < 2:
            raise ValueError(f'Invalid vertex clip: {name}')
        n = len(self.vertices)
        if self.root_xy.shape != (n, 2) or self.root_z.shape != (n,) or yaw.shape != (n,) or (self.fps <= 0):
            raise ValueError(f'Invalid mesh root track: {name}')
        if not all((np.isfinite(a).all() for a in (self.vertices, self.root_xy, self.root_z, yaw))):
            raise ValueError(f'Non-finite mesh animation: {name}')
        q = np.zeros((n, 7))
        q[:, :2] = self.root_xy
        q[:, 2] = self.root_z
        q[:, 3] = np.cos(yaw / 2)
        q[:, 6] = np.sin(yaw / 2)
        self.root = ArticulationClip(self.path, q, self.fps, ())
        self.local = self.vertices - q[:, None, :3]
        c = np.cos(-yaw)
        s = np.sin(-yaw)
        x = self.local[:, :, 0].copy()
        y = self.local[:, :, 1].copy()
        self.local[:, :, 0] = c[:, None] * x - s[:, None] * y
        self.local[:, :, 1] = s[:, None] * x + c[:, None] * y

    @property
    def duration_seconds(self):
        return self.root.duration_seconds

    @property
    def dof_names(self):
        return ()

    def sample(self, seconds):
        return sample_array(self.local, seconds * self.fps)

    def root_motion_pose(self, *args, **kwargs):
        return self.root.root_motion_pose(*args, **kwargs)

    def playback_root_orientation(self, *args, **kwargs):
        return self.root.playback_root_orientation(*args, **kwargs)

class MeshAnimationScheduler(AnimationScheduler):
    IMPLEMENTATION_VERSION = 'isaac_smplx_mesh_shared_queue_v1'

    def __init__(self, library_path):
        self.library_path = Path(library_path).resolve()
        with np.load(self.library_path, allow_pickle=False) as a:
            self.mesh_clips = {str(name): MeshAnimationClip(a, str(name), self.library_path) for name in a['names']}
            self.faces = np.asarray(a['faces'], dtype=np.int32)
        if self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError('Mesh library needs triangle faces')
        shapes = {clip.local.shape[1:] for clip in self.mesh_clips.values()}
        if len(shapes) != 1 or self.faces.min() < 0 or self.faces.max() >= next(iter(shapes))[0]:
            raise ValueError('Mesh library topology is inconsistent')
        super().__init__({name: self.library_path for name in self.mesh_clips}, robot_name='smplx_mesh')

    def _clip(self, action):
        try:
            return self.mesh_clips[action]
        except KeyError:
            raise KeyError(f'Unknown SMPL-X animation action: {action}') from None
