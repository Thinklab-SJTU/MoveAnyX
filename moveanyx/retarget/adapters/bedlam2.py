"""BEDLAM2 raw scene coordinates to the replay's Z-up world."""
from .smplx import SMPLXAdapter


class BEDLAM2Adapter(SMPLXAdapter):
    format = "bedlam2-npz"

    def normalize_root(self, parameters, source):
        basis = source.metadata.get("coordinates", "bedlam-scene")
        if basis == "bedlam-scene":
            from scipy.spatial.transform import Rotation

            # Same composition as DataConversion/smplx_pipeline/coordinates.py.
            scene_to_amass = Rotation.from_euler("y", 180, degrees=True)
            to_z_up = Rotation.from_euler("x", 90, degrees=True)
            self.rotate_root(parameters, to_z_up * scene_to_amass)
        elif basis != "z-up":
            raise ValueError("BEDLAM2 coordinates must be 'bedlam-scene' or 'z-up'")
        return basis
