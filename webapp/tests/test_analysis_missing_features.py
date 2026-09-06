import unittest

import numpy as np

from fencingly_v2 import dataset as D, rules_fie as RF


class AnalysisMissingFeaturesTests(unittest.TestCase):
    def test_model_fill_zeros_are_not_reported_as_measured_values(self):
        sample = {"poses": np.full((20, 2, 17, 3), np.nan, np.float32),
                  "lights": np.zeros((20, 4), np.float32), "meta": {"fps": 30., "f0": 0, "size": [1280, 720]},
                  "source": np.full((20, 2), 3, np.uint8), "light_observed": np.ones((20, 4), bool)}
        sample["lights"][-3:, 0] = 1
        model_data = D.to_feature_data(sample, context=False)
        self.assertTrue((model_data["X"] == 0).all())
        X, valid, _ = RF.sample_features(sample)
        self.assertTrue(np.isnan(X[:, :-4]).all())
        self.assertFalse(valid.any())
        self.assertTrue(np.isfinite(X[:, -4:]).all())
        self.assertEqual(X[-1, -4], 1)


if __name__ == "__main__":
    unittest.main()
