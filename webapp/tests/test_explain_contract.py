import unittest

import numpy as np
import torch

from fencingly_v2 import explain as EX


class SmallModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(2, 2)
        self.feature_contract = {"temporal": {"T_max": 12}}

    def forward(self, x, mask):
        weights = mask / mask.sum(1, keepdim=True).clamp_min(1)
        return self.projection((x * weights.unsqueeze(-1)).sum(1)), weights


class ExplainContractTests(unittest.TestCase):
    def test_explanation_uses_declared_sequence_length(self):
        result = EX.explain(SmallModel(), np.ones((20, 2), np.float32), ["L_hip_vx", "R_hip_vx"], n_steps=2, make_fig=False)
        self.assertEqual(len(result["attention"]), 12)
        self.assertEqual(result["prediction"]["probability_kind"], "uncalibrated_single_view")

    def test_all_invalid_is_not_a_prediction(self):
        result = EX.explain(SmallModel(), np.ones((20, 2), np.float32), ["L_hip_vx", "R_hip_vx"],
                            valid_mask=np.zeros(20, bool), n_steps=2, make_fig=False)
        self.assertTrue(result["abstained"])
        self.assertIsNone(result["prediction"])


if __name__ == "__main__":
    unittest.main()
