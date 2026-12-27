"""Position-only contact must preserve the original pose even during transitions."""
import unittest
from scipy.spatial.transform import Rotation
from moveanyx.hoi.planning.validation import authored_hand_pose_metrics


class AuthoredHandPoseTests(unittest.TestCase):
    def rows(self, prefix="source"):
        rows=[]
        for alpha in (0., .2, 1., .3, 0.):
            audit={}
            for side in ("left", "right"):
                key=f"{prefix}_{side}_authored_hand_"
                audit.update({key+"expected_xyzw":[0,0,0,1],
                              key+"actual_xyzw":[0,0,0,1],
                              key+"finger_error_degrees":0.})
            rows.append({"ground_palm_contact_mode":"position_only_authored_hand_v1",
                         "left_hand_contact_alpha":alpha,"right_hand_contact_alpha":alpha,
                         "authored_hand_pose_audit":audit})
        return rows

    def test_preserved_pose_both_rigs(self):
        for prefix in ("source", "target"):
            self.assertTrue(authored_hand_pose_metrics(self.rows(prefix), prefix=prefix)["passed"])

    def test_release_wrist_rotation_rejected(self):
        rows=self.rows()
        rows[-2]["authored_hand_pose_audit"]["source_left_authored_hand_actual_xyzw"]=Rotation.from_euler("x", 20, degrees=True).as_quat()
        self.assertFalse(authored_hand_pose_metrics(rows)["passed"])

    def test_approach_finger_reshaping_rejected(self):
        rows=self.rows()
        rows[1]["authored_hand_pose_audit"]["source_right_authored_hand_finger_error_degrees"]=12.
        self.assertFalse(authored_hand_pose_metrics(rows)["passed"])

    def test_missing_or_nonfinite_data_is_not_success(self):
        self.assertFalse(authored_hand_pose_metrics([])["passed"])
        rows=self.rows()
        rows[0]["authored_hand_pose_audit"]["source_left_authored_hand_expected_xyzw"]=[float("nan"),0,0,1]
        self.assertFalse(authored_hand_pose_metrics(rows)["passed"])
