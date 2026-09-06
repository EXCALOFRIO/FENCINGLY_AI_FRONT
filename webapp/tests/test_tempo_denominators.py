import unittest

import numpy as np

from fencingly_v2 import clip_stats as CS


class TempoDenominatorTests(unittest.TestCase):
    def features(self, hip):
        hip = np.asarray(hip, float)
        return np.column_stack([hip, np.full(len(hip), .7), np.zeros(len(hip))]), ["L_hip_x_abs", "L_arm_ext", "L_wrist_speed"]

    def test_unknown_velocity_is_not_stationary(self):
        X, names = self.features([np.nan] * 20)
        result = CS.tempo_stats(X, names, "L", 19, 10)
        self.assertIsNone(result["frac_still"])
        self.assertIsNone(result["frac_adv"])
        self.assertIsNone(result["v_peak_fwd"])
        self.assertIsNone(result["n_dir_changes"])
        self.assertEqual(result["motion_evaluable_frames"], 0)
        self.assertEqual(result["motion_unknown_frames"], 20)

    def test_unknown_gap_does_not_join_advance_runs(self):
        X, names = self.features([*range(7), np.nan, *range(7, 14)])
        supported = np.isfinite(X[:, 0])
        result = CS.tempo_stats(X, names, "L", len(X) - 1, 10, {"supported": supported})
        self.assertEqual(result["n_adv_runs"], 2)
        self.assertEqual(result["motion_evaluable_frames"], 14)
        self.assertEqual(result["frac_adv"], 1)
        self.assertEqual(result["frac_still"], 0)

    def test_direction_change_requires_connected_observations(self):
        X, names = self.features([*range(7), np.nan, *range(6, -1, -1)])
        result = CS.tempo_stats(X, names, "L", len(X) - 1, 10, {"supported": np.isfinite(X[:, 0])})
        self.assertEqual(result["n_dir_changes"], 0)
        self.assertEqual(result["frac_adv"], .5)
        self.assertEqual(result["frac_ret"], .5)
        self.assertEqual(result["frac_still"], 0)

    def test_camera_boundary_and_derivative_mask_are_respected(self):
        X, names = self.features([*range(7), *range(6, -1, -1)])
        ids = np.r_[np.zeros(7, int), np.ones(7, int)]
        derivative = np.ones(len(X), bool)
        derivative[[0, 7]] = False
        result = CS.tempo_stats(X, names, "L", len(X) - 1, 10, {"segment_id": ids, "derivative_valid": derivative})
        self.assertEqual(result["n_dir_changes"], 0)
        self.assertEqual(result["motion_evaluable_frames"], 12)
        self.assertEqual(result["frac_still"], 0)


if __name__ == "__main__":
    unittest.main()
