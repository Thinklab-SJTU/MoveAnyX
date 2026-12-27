"""Read final retarget motion and source geometry for HOI Nav."""
from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

def _read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


@dataclass(frozen=True)
class RetargetNavigationInput:
    packet: dict
    source: dict
    mesh: dict
    phases: dict
    pose_sha256: str

    def plan_route(self, request, *, support_model, tolerance_cm=.1, route_report=None,
                   keep_aligned_preview=False):
        """Compose a loaded track using its recorded object mesh and phase clock."""
        vertices = np.asarray(self.mesh["vertices"], dtype=float)
        manifest = dict(frames=len(self.packet["world"]), fps=float(self.packet["fps"]),
                        hoi_nav_phases=self.phases)
        return request.plan_final_poses(
            self.packet, manifest, support_model=support_model, source=self.source,
            tolerance_cm=tolerance_cm, object_vertices_cm=vertices,
            local_centre_cm=(vertices.min(axis=0) + vertices.max(axis=0)) * .5,
            route_report=route_report, keep_aligned_preview=keep_aligned_preview,
        )

    @classmethod
    def load(cls, final_directory, source_directory, job):
        """Use the retarget producer's final track and original contact observations."""
        stage, source = Path(final_directory), Path(source_directory)
        receipt = json.loads((stage / "receipt.json").read_bytes())
        conversion = json.loads((source / "conversion.json").read_bytes())
        if not conversion.get("conversion_passed") or "fit_reused" in conversion:
            raise ValueError("Final retarget planning requires this run's fresh source fit")
        path = stage / "poses.npz"
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if receipt.get("pose_sha256", digest) != digest:
            raise ValueError("Final retarget poses differ from their receipt")
        if (conversion["input_sha256"] != job["input_sha256"]
                or not np.allclose(
                    [conversion["start_seconds"], conversion["seconds"]],
                    [job["clip_start_seconds"], job["clip_seconds"]], rtol=0., atol=1.e-6)):
            raise ValueError("Retarget output belongs to a different source interval")

        packet = _read_npz(path)
        geometry = _read_npz(source / "source_sampled.npz")
        flags = _read_npz(source / "contact_candidates.npz")["inference_flags"].astype(bool)
        n = len(packet["world"])
        fps = float(packet["fps"])
        if (n != len(geometry["time_seconds"]) or flags.shape != (n, 2)
                or not np.array_equal(packet["source_frames"], np.arange(n))
                or not np.isfinite(fps) or fps <= 0.
                or not np.allclose(geometry["time_seconds"], conversion["source_time_seconds"],
                                   rtol=0., atol=1.e-7)):
            raise ValueError("Final retarget poses, source geometry and contacts use different clocks")
        objects = packet["objects"]
        if (objects.shape not in ((n, 7), (n, 10)) or float(conversion["object_scale"]) != 1.
                or (objects.shape[1] == 10 and not np.allclose(objects[:, 7:], 1., rtol=0., atol=1.e-6))):
            raise ValueError("HOI Nav requires the original object dimensions")

        start, move, end = job["phase_intervals"]
        origin = float(geometry["time_seconds"][0])

        def frame(phase, key):
            return round((phase[key] / phase["fps"] - origin) * fps)

        first, last = frame(move, "start"), frame(move, "end")
        if not (frame(start, "end") == first and frame(end, "start") == last and 0 < first < last < n):
            raise ValueError("Original phases do not align with the final retarget clock")
        phases = dict(carry=[first, last], interaction_type=job["interaction"],
                      phase_names=[phase["phase"] for phase in (start, move, end)])
        # The source mesh is in right-handed metres. Match the pose packet's
        # left-handed centimetres without using a replay asset or changing scale.
        vertices = np.asarray(geometry["object_vertices"], float) * [100., -100., 100.]
        faces = np.asarray(geometry["object_faces"], np.int32)[:, [0, 2, 1]]
        mesh = dict(vertices=vertices.astype("<f4").tolist(), triangles=faces.ravel().tolist())
        return cls(dict(packet, contact_flags=flags), geometry, mesh, phases, digest)
