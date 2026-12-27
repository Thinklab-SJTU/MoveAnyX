"""AMASS releases containing SMPL-X body parameters."""
from .smplx import SMPLXAdapter


class AMASSAdapter(SMPLXAdapter):
    format = "amass-npz"

    def normalize_root(self, parameters, source):
        # The project's ACCAD stage-II data is already Z-up.
        basis = source.metadata.get("coordinates", "z-up")
        if basis == "y-up":
            from scipy.spatial.transform import Rotation

            self.rotate_root(parameters, Rotation.from_euler("x", 90, degrees=True))
        elif basis != "z-up":
            raise ValueError("AMASS coordinates must be 'z-up' or 'y-up'")
        return basis
