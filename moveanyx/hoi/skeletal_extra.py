"""Run the existing extra hand solver on measured UE poses for comparison."""

import json
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from moveanyx.hoi.hand_refinement import TrackedSurface
from moveanyx.hoi.planning.loaded_distance import LoadedTriangleSurface
from moveanyx.hoi.planning.loaded_mesh import orient_mesh
from moveanyx.retarget.grasp_refinement import refine_grasp
from moveanyx.retarget.hand_fit import load_skins


def _decode(payload):
    data = payload if isinstance(payload, dict) else json.loads(payload)
    if data.get("error"):
        raise ValueError(data["error"])
    return data


class SkeletalExtraCapture:
    """Observe the final skin and pose without modifying the running UE actor."""

    def __init__(self, actor, track, folder):
        folder.mkdir(parents=True, exist_ok=False)
        self.actor = actor
        self.track = track
        self.folder = folder
        request = dict(track=track, directory=str(folder.resolve()),
                       include_topology=True, include_skin_binding=True)
        binding = _decode(actor.ExportObjectRelativeHandGeometry(RequestJson=json.dumps(request)))
        self.binding = folder / "binding.json"
        self.binding.write_text(json.dumps(binding), encoding="utf-8")
        self.names = np.asarray([bone["name"] for bone in binding["skin_bones"]])
        self.parents = np.asarray([bone["parent"] for bone in binding["skin_bones"]])
        self.world = []

    def observe(self):
        skeleton = _decode(self.actor.GetReplaySkeletonDebugJson())["tracks"][self.track]
        if not np.array_equal(skeleton["names"], self.names):
            raise ValueError("UE skeleton changed after capturing the hand binding")
        self.world.append(skeleton["world"])

    def refine(self, trace, object_part, fps):
        if len(trace) != len(self.world):
            raise ValueError("UE hand and object readbacks must use the same frame clock")
        flags = np.array([[row.get(f"{side}_grasp_closure_active") is True
                           for side in ("left", "right")] for row in trace])
        objects = np.asarray([row["object_pose_cm_quat_xyzw"] for row in trace], dtype=float)
        reflect = np.diag([1., -1., 1.])
        vertices, faces, _ = orient_mesh(np.asarray(object_part["vertices"]) @ reflect * .01,
                                         np.asarray(object_part["triangles"]).reshape(-1, 3)[:, [0, 2, 1]])
        surface = LoadedTriangleSurface(vertices, faces)
        rotation = reflect @ Rotation.from_quat(objects[:, 3:7]).as_matrix() @ reflect
        bottom = objects[:, 2] * .01 + (rotation[:, 2] @ vertices.T).min(axis=1)
        airborne = bottom > max(bottom[0], bottom[-1]) + .025
        packet = dict(world=np.asarray(self.world), objects=objects, names=self.names,
                      parents=self.parents, contact_flags=flags, airborne=airborne, fps=np.asarray(fps))
        np.savez_compressed(self.folder / "measured.npz", **packet)
        rig = SimpleNamespace(names=self.names, parents=self.parents)
        selected, proposal = refine_grasp(packet, flags, enabled=True, rig=rig,
                                           skins=load_skins(self.binding, self.names),
                                           surface=TrackedSurface(surface, objects, airborne))
        if proposal["applied"]:
            from moveanyx.retarget.extra_hand import _check_scope
            _check_scope(packet, selected, rig)
            np.savez_compressed(self.folder / "proposed.npz", **selected)
        return dict(requested=True, applied=False, proposal=proposal,
                    reason="Skeletal proposal measured offline; recorded UE bones were not changed")
