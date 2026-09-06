import copy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from fencingly_v2 import artifact_bundle as A, dataset as D, measurement_artifacts as M, coach_panel as CP
from portable_colab_fixtures import npz

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "agents" / "deep_colab_20260905"


def fake_module(sample, row):
    return [{"side": side, "value": np.float32(1.25), "unknown": np.nan,
             "nested": np.array([1.0, np.nan, np.inf]), "scored": (row["touch"] == ("left" if side == "L" else "right")) if row["touch"] in ("left", "right") else None}
            for side in ("L", "R")]


class MeasurementArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.producer = M.measurement_producer()
        cls.motion_producer = M.motion_producer()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="measurement_fixture_", dir=HERE)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.work = self.root / "work"
        self.work.mkdir()
        self.path = self.work / "npz" / "clipA.npz"
        self.row = npz(self.path)
        self.row.update(gender="female", bout_format="individual_15", statistics_scope="individual", format_source="declared")
        self.sample = D.load_sample(self.path)

    def export(self, **kwargs):
        functions = {name: fake_module for name in M.MODULES}
        with patch.object(CP, "_modules", return_value=(D, functions)):
            return M.export_measurements(self.sample, self.row, self.work, producer=self.producer, **kwargs)

    def load(self, **kwargs):
        return M.load_measurements(self.work, "clipA", self.path, self.row, **kwargs)

    def test_roundtrip_materialized_rows_unknowns_and_no_input_mutation(self):
        before = {key: value.copy() if isinstance(value, np.ndarray) else copy.deepcopy(value) for key, value in self.sample.items()}
        row_before = copy.deepcopy(self.row)
        source_hash = A.sha256_file(self.path)
        receipt = self.export()
        result = self.load(expected_producer=self.producer)
        self.assertEqual(result["status"], "hit")
        self.assertEqual(len(result["rows"]), 2)
        self.assertIsNone(result["rows"][0]["cs_unknown"])
        self.assertEqual(result["rows"][0]["cs_nested"], [1., None, None])
        self.assertFalse(result["provenance"]["recomputed_current"])
        self.assertEqual(result["provenance"]["origin"], "producer_materialized")
        self.assertFalse(result["provenance"]["reviewed"])
        self.assertEqual(self.row, row_before)
        self.assertEqual(A.sha256_file(self.path), source_hash)
        for key, value in before.items():
            if isinstance(value, np.ndarray):
                self.assertTrue(np.array_equal(self.sample[key], value, equal_nan=True))
            else:
                self.assertEqual(self.sample[key], value)
        text = Path(receipt["path"]).read_text(encoding="utf-8")
        self.assertNotIn("NaN", text)
        self.assertNotIn("Infinity", text)
        self.assertNotIn(str(self.root).replace("\\", "\\\\"), text)

    def test_csv_numeric_aliases_missing_gender_and_unknowns_are_canonical(self):
        first = {**self.row, "gender": "F", "left_score": "1.0", "right_score": "0", "coverage_L": "1.0", "dt_ms": np.nan,
                 "touch_lights": "{'red_L': 0.4, 'green_R': None, 'white_L': None, 'white_R': None}"}
        second = {**self.row, "gender": "female", "dt_ms": "unknown", "right_score": np.float64(0), "coverage_L": 1}
        self.assertEqual(M.canonical_row(first), M.canonical_row(second))
        for value in (None, np.nan, pd.NA, "unknown", "None", "nan", ""):
            self.assertIsNone(M.canonical_row({**self.row, "scorer_type": value})["scorer_type"])
        with self.assertRaises(M.MeasurementArtifactError):
            M.canonical_row({**self.row, "dt_ms": 10, "dt_ms_green_minus_red": 20})

    def test_semantic_changes_invalidate_names_side_gender_touch_scores_lights_and_calibration(self):
        self.export()
        changes = {"fotl_name": "Another fencer", "fotr_name": "Other opponent", "side": "R", "gender": "male", "weapon": "epee",
                   "touch": "right", "left_score": 2, "right_score": 2, "n_valid_lights": 2, "dt_ms": 5, "coverage_L": .2,
                   "bout_format": "team_relay", "statistics_scope": "relay", "format_source": "FIE verified", "scorer_type": "team",
                   "tournament_scale": {self.row["bout_id"]: 8.5}, "m_per_x": 8.5, "fie_heights": {self.row["fotl_name"]: 1.74}}
        for key, value in changes.items():
            with self.subTest(field=key):
                result = M.load_measurements(self.work, "clipA", self.path, {**self.row, key: value})
                self.assertEqual(result["status"], "miss")
                self.assertEqual(result["reason"], "semantic_metadata_changed")
                self.assertIn(key, result["changed_fields"])
        changed_lights = {**self.row, "touch_lights": {**self.row["touch_lights"], "red_L": .5}}
        self.assertEqual(M.load_measurements(self.work, "clipA", self.path, changed_lights)["reason"], "semantic_metadata_changed")

    def test_unrelated_paths_mtime_rank_and_work_location_do_not_change_binding(self):
        self.export()
        unrelated = {**self.row, "path": "C:/private/original.mp4", "npz_path": "/content/work/clipA.npz", "mtime": 999999,
                     "folder": "/some/other/workspace", "current_rank": 1, "fetched_at": "later"}
        self.assertEqual(self.load()["rows"], M.load_measurements(self.work, "clipA", self.path, unrelated)["rows"])
        moved = self.root / "elsewhere"
        shutil.copytree(self.work, moved)
        moved_result = M.load_measurements(moved, "clipA", moved / "npz" / "clipA.npz", unrelated)
        self.assertEqual(self.load()["rows"], moved_result["rows"])
        self.assertEqual(self.load()["provenance"], moved_result["provenance"])

    def test_source_hash_mismatch_and_missing_source_are_misses_not_recomputed(self):
        self.export()
        altered = self.root / "changed.npz"
        altered.write_bytes(self.path.read_bytes() + b"changed")
        result = M.load_measurements(self.work, "clipA", altered, self.row)
        self.assertEqual(result["reason"], "source_npz_changed")
        result = M.load_measurements(self.work, "clipA", self.root / "missing.npz", self.row)
        self.assertEqual(result["reason"], "source_npz_missing")

    def test_load_performs_no_coaching_feature_source_reads_or_numpy_loading(self):
        self.export()
        with patch.object(CP, "_one_clip", side_effect=AssertionError("no CP calculation")), \
             patch.object(CP, "build_video_stats", side_effect=AssertionError("no global rebuild")), \
             patch.object(D, "load_sample", side_effect=AssertionError("no NPZ decode")), \
             patch.object(np, "load", side_effect=AssertionError("no numpy IO")), \
             patch.object(M, "measurement_producer", side_effect=AssertionError("no source traversal")), \
             patch.object(M, "_producer", side_effect=AssertionError("no source hashing")):
            result = self.load()
        self.assertEqual(result["status"], "hit")
        self.assertEqual(result["provenance"]["method_comparison"], "not_requested")

    def test_method_mismatch_rejects_unless_explicitly_read_as_historical(self):
        self.export()
        changed = copy.deepcopy(self.producer)
        changed["source_ast_sha256"]["clip_stats.py"] = "0" * 64
        changed["producer_sha256"] = M._sha({key: value for key, value in changed.items() if key != "producer_sha256"})
        result = self.load(expected_producer=changed)
        self.assertEqual(result["reason"], "producer_method_changed")
        result = self.load(expected_producer=changed, allow_historical=True)
        self.assertEqual(result["status"], "hit")
        self.assertEqual(result["provenance"]["method_comparison"], "different_method_explicit_historical_read")
        self.assertFalse(result["provenance"]["recomputed_current"])
        self.assertEqual(result["provenance"]["producer"], self.producer)

    def test_producer_ast_is_path_independent_and_ignores_comments_not_logic(self):
        original = M._ast_sha("def value():\n    return 1\n")
        self.assertEqual(original, M._ast_sha("\n\ndef value():\n    \"description\"\n    return 1\n"))
        self.assertNotEqual(original, M._ast_sha("def value():\n    return 2\n"))
        mirror = self.root / "source_copy"
        mirror.mkdir()
        for name in M.MEASUREMENT_SOURCES:
            (mirror / name).write_bytes((M.SOURCE_ROOT / name).read_bytes())
        with patch.object(M, "SOURCE_ROOT", mirror):
            copied = M.measurement_producer()
        self.assertEqual(copied["producer_sha256"], self.producer["producer_sha256"])
        self.assertTrue(all("/" not in name and "\\" not in name for name in copied["source_ast_sha256"]))

    def test_tampered_payload_producer_review_and_identity_fail_clearly(self):
        receipt = self.export()
        path = Path(receipt["path"])
        original = json.loads(path.read_text(encoding="utf-8"))
        mutations = [lambda value: value["rows"][0].update(cs_value=42),
                     lambda value: value["producer"]["source_ast_sha256"].update({"clip_stats.py": "0" * 64}),
                     lambda value: value.update(reviewed="false"), lambda value: value.update(clip_id="other")]
        for mutate in mutations:
            value = copy.deepcopy(original)
            mutate(value)
            path.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaises(M.MeasurementArtifactError):
                self.load()
        path.write_text(json.dumps(original), encoding="utf-8")

    def test_missing_and_legacy_schema_return_explicit_misses(self):
        self.assertEqual(self.load()["reason"], "materialization_missing")
        path = self.work / "analysis" / "measurements" / "clipA.json"
        path.parent.mkdir(parents=True)
        path.write_text('{"schema":"legacy"}', encoding="utf-8")
        self.assertEqual(self.load()["reason"], "legacy_or_unsupported_schema")

    def test_corrupt_json_oversize_and_private_semantic_paths_are_rejected(self):
        path = self.work / "analysis" / "measurements" / "clipA.json"
        path.parent.mkdir(parents=True)
        for payload in ('{"x": NaN}', '{"x": 1, "x": 2}', '{"x": 1e999}', 'broken'):
            path.write_text(payload, encoding="utf-8")
            with self.subTest(payload=payload), self.assertRaises(M.MeasurementArtifactError):
                self.load()
        path.write_text("x" * 20, encoding="utf-8")
        with patch.object(M, "MAX_JSON_BYTES", 10), self.assertRaises(M.MeasurementArtifactError):
            self.load()
        with self.assertRaises(M.MeasurementArtifactError):
            M.canonical_row({**self.row, "format_source": "C:/private/source.json"})
        with self.assertRaises(M.MeasurementArtifactError):
            M.load_measurements(self.work, "../escape", self.path, self.row)

    def test_wrong_sample_or_mutated_sample_does_not_get_original_npz_binding(self):
        changed = copy.deepcopy(self.sample)
        changed["poses"][0, 0, 0, 0] += 1
        with self.assertRaisesRegex(M.MeasurementArtifactError, "does not match"):
            M.export_measurements(changed, self.row, self.work, producer=self.producer)
        self.assertFalse((self.work / "analysis" / "measurements" / "clipA.json").exists())

    def test_unknown_touch_does_not_become_a_loss(self):
        for touch in (None, "unknown", "double"):
            self.row["touch"] = touch
            with tempfile.TemporaryDirectory(prefix="touch_", dir=self.root) as directory:
                with patch.object(CP, "_modules", return_value=(D, {name: fake_module for name in M.MODULES})):
                    M.export_measurements(self.sample, self.row, directory, npz_path=self.path, producer=self.producer)
                result = M.load_measurements(directory, "clipA", self.path, self.row)
                self.assertTrue(all(item["scored"] is None and item["cs_scored"] is None for item in result["rows"]))

    def test_existing_valid_export_reuses_without_recalculation_and_never_overwrites_conflict(self):
        first = self.export()
        before = Path(first["path"]).read_bytes()
        with patch.object(CP, "_one_clip", side_effect=AssertionError("must not recompute")):
            again = self.export()
        self.assertTrue(again["reused"])
        self.row["left_score"] = 9
        with self.assertRaises(M.MeasurementArtifactError):
            self.export()
        self.assertEqual(Path(first["path"]).read_bytes(), before)

    def test_module_failure_never_publishes_a_complete_artifact(self):
        def fail(sample, row):
            raise RuntimeError("private path not to export")
        functions = {name: fake_module for name in M.MODULES}
        functions["fw"] = fail
        with patch.object(CP, "_modules", return_value=(D, functions)), self.assertRaises(M.MeasurementArtifactError):
            M.export_measurements(self.sample, self.row, self.work, producer=self.producer)
        self.assertFalse((self.work / "analysis" / "measurements" / "clipA.json").exists())

    def test_workspace_zip_carries_measurements_and_preserves_payload_on_restore(self):
        self.export()
        archive = A.export_workspace(self.work, self.root / "workspace.zip")
        restored = A.restore_to_new_directory(archive["path"], self.root / "restored")
        target = Path(restored["destination"])
        result = M.load_measurements(target, "clipA", target / "npz" / "clipA.npz", self.row)
        self.assertEqual(result["rows"], self.load()["rows"])

    def test_native_motion_roundtrip_preserves_masks_anchor_and_does_not_rebind_url(self):
        from fencingly_v2 import analysis_payloads as AP
        receipt = M.export_cached_motion(self.sample, self.row, self.work, producer=self.motion_producer)
        original = json.loads(Path(receipt["path"]).read_text(encoding="utf-8"))
        with patch.object(AP, "build_clip_motion", side_effect=AssertionError("no recompute")), patch.object(D, "load_sample", side_effect=AssertionError("no NPZ decode")):
            result = M.load_cached_motion(self.work, "clipA", self.path, self.row, expected_producer=self.motion_producer)
        self.assertEqual(result["status"], "hit")
        self.assertEqual(result["payload"], original)
        self.assertIsNone(result["payload"]["video_url"])
        self.assertIn("anchor_semantics", result["payload"]["provenance"])
        self.assertFalse(result["payload"]["pose"]["interpolate"])
        self.assertIn("joint_supported", result["payload"]["pose"]["frames"][0])
        changed = M.load_cached_motion(self.work, "clipA", self.path, {**self.row, "m_per_x": 7})
        self.assertEqual(changed["reason"], "semantic_metadata_changed")

    def test_legacy_motion_hash_alone_is_not_a_semantic_binding(self):
        path = self.work / "analysis" / "moments" / "clipA.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"schema": M.MOTION_SCHEMA, "clip_id": "clipA", "provenance": {"input_npz_sha256": A.sha256_file(self.path)}}), encoding="utf-8")
        self.assertEqual(M.load_cached_motion(self.work, "clipA", self.path, self.row)["reason"], "legacy_motion_without_semantic_binding")

    def test_motion_tamper_and_bad_joint_masks_are_rejected(self):
        receipt = M.export_cached_motion(self.sample, self.row, self.work, producer=self.motion_producer)
        path = Path(receipt["path"])
        value = json.loads(path.read_text(encoding="utf-8"))
        value["pose"]["frames"][0]["joint_observed"][0][0] = "true"
        path.write_text(json.dumps(value), encoding="utf-8")
        with self.assertRaises(M.MeasurementArtifactError):
            M.load_cached_motion(self.work, "clipA", self.path, self.row)


if __name__ == "__main__":
    unittest.main()
