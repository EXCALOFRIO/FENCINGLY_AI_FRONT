import hashlib
import json
from pathlib import Path
import tempfile
import types
import unittest

from webapp_react.analysis_store import AnalysisRepository
from webapp_react.analysis_service import matching_review, _apply_motion_review, _review_rows


class MeasurementReviewTests(unittest.TestCase):
    def test_review_applies_only_to_exact_input_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "analysis").mkdir()
            sample = root / "clip.npz"
            sample.write_bytes(b"original reviewed bytes")
            review = {"clip_id": "clip", "npz_sha256": hashlib.sha256(sample.read_bytes()).hexdigest(), "action": "quarantine_pose_scalars"}
            (root / "analysis" / "measurement_reviews.json").write_text(json.dumps({"schema": "fencingly.measurement-reviews.v1", "reviews": [review]}), encoding="utf-8")
            repository = AnalysisRepository([], root / "cache", source_paths=[])
            store = types.SimpleNamespace(work_dir=root, analysis_repository=lambda: repository)
            self.assertEqual(matching_review(store, "clip", sample), review)
            sample.write_bytes(b"a new extraction")
            self.assertIsNone(matching_review(store, "clip", sample))

    def test_quarantine_preserves_identity_and_labels_not_measurements(self):
        row = {"clip_id": "clip", "fotl_name": "A", "fotr_name": "B", "touch": "right", "bout_id": "bout"}
        result = _review_rows(row, {"corrected": False})
        self.assertEqual([r["fencer_name"] for r in result["rows"]], ["A", "B"])
        self.assertEqual([r["scored"] for r in result["rows"]], [False, True])
        self.assertTrue(all(r["err_cs"] == "review_quarantined" for r in result["rows"]))
        self.assertFalse(any("cs_dist_touch_m" in r for r in result["rows"]))

    def test_motion_is_diagnostic_but_recorded_lights_are_preserved(self):
        frame = {"t": 0, "left": [[.1, .2, .9]]}
        payload = {"provenance": {}, "events": [{"key": "extension"}], "pose": {"frames": [frame]}, "series": [
            {"source": "pose_estimate", "points": [{"t": 0, "value": 2.3, "supported": True, "observed": True}], "provenance": {"n_supported": 1}},
            {"source": "recorded_light_channel", "points": [{"t": 0, "value": 1, "supported": True}]}]}
        result = _apply_motion_review(payload, {"corrected": False})
        self.assertIsNone(result["series"][0]["points"][0]["value"])
        self.assertEqual(result["series"][0]["provenance"]["n_supported"], 0)
        self.assertEqual(result["series"][1]["points"][0]["value"], 1)
        self.assertEqual(result["pose"]["frames"], [frame])
        self.assertEqual(result["events"], [])
        self.assertEqual(result["provenance"]["pose_replay_purpose"], "diagnostic_only_not_corrected")


if __name__ == "__main__":
    unittest.main()
