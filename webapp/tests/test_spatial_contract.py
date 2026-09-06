import unittest
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd

from fencingly_v2 import calibration as C, piste_abs as PA, dossier as DS


class SpatialContractTests(unittest.TestCase):
    def test_rejected_estimator_does_not_raise_scale_confidence(self):
        poses = np.zeros((20, 2, 17, 3), np.float32)
        poses[..., 2] = 1
        poses[:, :, 0, 1] = .1
        poses[:, :, 15:17, 1] = .8
        sample = {"meta": {"size": [1280, 720]}}
        body = {"m_per_x": 10., "method": "body_gender", "agreement": 1., "per_side": {"L": {}, "R": {}}}
        with patch.object(C.D, "prepare", return_value=(poses, None, None, 30.)), patch.object(C, "body_scale", return_value=body), patch.object(C, "allez_scale", return_value={"m_per_x": 100., "lag_s": 0.}):
            result = C.clip_scale(sample)
        self.assertEqual(result["method"], "body_gender")
        self.assertEqual(result["confidence"], .45)
        self.assertEqual(result["accepted_estimators"], ["body_gender"])

    def test_reverse_pan_has_opposite_sign(self):
        rng = np.random.default_rng(12)
        image = rng.integers(0, 256, (240, 480, 3), np.uint8)
        images = {i: cv2.warpAffine(image, np.array([[1., 0., i * 3], [0., 1., 0.]], np.float32), (480, 240), borderMode=cv2.BORDER_WRAP) for i in (0, 3, 6)}
        with patch.object(PA, "read_frames", side_effect=lambda _, ids: {i: images[i] for i in ids}):
            forward = PA.pan_segment("synthetic", 0, 6)["px"]
            backward = PA.pan_segment("synthetic", 6, 0)["px"]
        self.assertLess(forward, -10)
        self.assertGreater(backward, 10)
        self.assertAlmostEqual(forward + backward, 0, delta=1.)

    def test_meters_are_not_guessed_from_numeric_range(self):
        result = DS._x_to_meters(pd.Series([.2, .3]), unit="m")
        np.testing.assert_allclose(result, [.2, .3])
        result = DS._x_to_meters(pd.Series([.2, .3]))
        self.assertTrue(result.isna().all())

    def test_out_of_range_positions_are_preserved_not_clipped(self):
        result = DS._x_to_meters(pd.Series([-8., 9.]), unit="m")
        np.testing.assert_allclose(result, [-8., 9.])


if __name__ == "__main__":
    unittest.main()
