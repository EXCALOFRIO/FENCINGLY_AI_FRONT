import unittest

from fencingly_v2.evidence_metrics import classification_evidence, proportion, profile_evidence


class EvidenceMetricsTests(unittest.TestCase):
    def test_coverage_is_not_accuracy(self):
        report = classification_evidence(["L", "R", "L"], ["L", None, "R"], reference_kind="human_review")
        self.assertEqual(report["n_reference"], 3)
        self.assertEqual(report["n_decided"], 2)
        self.assertAlmostEqual(report["coverage"], 2 / 3)
        self.assertAlmostEqual(report["agreement_all"], 1 / 3)
        self.assertEqual(report["selective_agreement"], 0.5)

    def test_llm_annotations_are_not_ground_truth(self):
        report = classification_evidence([0, 1], [0, 1], reference_kind="llm_review")
        self.assertEqual(report["agreement_all"], 1.0)
        self.assertIsNone(report["validated_accuracy"])
        self.assertTrue(report["warnings"])

    def test_feint_majority_baseline_and_precision(self):
        truth = [1, 1] + [0] * 72
        pred = [1, 1] + [1] * 7 + [0] * 65
        report = classification_evidence(truth, pred, reference_kind="llm_review")
        self.assertAlmostEqual(report["majority_baseline"], 72 / 74)
        self.assertAlmostEqual(report["classes"]["1"]["precision"], 2 / 9)
        self.assertEqual(report["classes"]["1"]["recall"], 1.0)
        self.assertLess(report["agreement_all"], report["majority_baseline"])

    def test_unknown_truth_is_excluded_but_unknown_prediction_is_abstention(self):
        report = classification_evidence(["?", "L", "R"], ["R", "L", "?"], reference_kind="llm_review")
        self.assertEqual(report["n_reference"], 2)
        self.assertEqual(report["n_unlabeled"], 1)
        self.assertEqual(report["n_abstained"], 1)

    def test_no_data_does_not_become_zero_percent(self):
        report = classification_evidence([], [], reference_kind="llm_review")
        self.assertIsNone(report["agreement_all"])
        self.assertIsNone(proportion(0, 0)["rate"])
        self.assertIsNone(proportion(0, 0)["interval_95"])

    def test_interval_does_not_claim_certainty(self):
        evidence = proportion(15, 15)
        self.assertEqual(evidence["rate"], 1.0)
        self.assertLess(evidence["interval_95"][0], 0.81)
        self.assertAlmostEqual(evidence["interval_95"][1], 1.0)

    def test_invalid_counts_are_rejected(self):
        with self.assertRaises(ValueError):
            proportion(16, 15)
        with self.assertRaises(ValueError):
            classification_evidence([1], [], reference_kind="llm_review")

    def test_profile_counts_unique_processed_clips_and_known_formats(self):
        import pandas as pd
        clips = pd.DataFrame({"clip_id": ["a", "a", "b", "c"]})
        index = pd.DataFrame({"clip_id": ["a", "b", "d"], "status": ["ok", "no_lights", "ok"]})
        bouts = pd.DataFrame({"bout_id": ["x", "y"], "bout_format": ["individual_15", "unknown"], "complete": [True, False]})
        evidence = profile_evidence(clips, index, bouts)
        self.assertEqual(evidence["n_clips"], 3)
        self.assertEqual(evidence["n_processed"], 1)
        self.assertEqual(evidence["n_unresolved"], 1)
        self.assertEqual(evidence["format_counts"], {"individual_15": 1, "unknown": 1})


if __name__ == "__main__":
    unittest.main()
