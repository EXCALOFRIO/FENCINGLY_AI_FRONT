import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from webapp_react.analysis_store import AnalysisRepository


class AnalysisStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.first = self.root / "first"
        self.second = self.root / "second"
        self.first.mkdir()
        self.second.mkdir()
        self.repo = AnalysisRepository([self.first, self.second], self.root / "cache", source_paths=[])

    def tearDown(self):
        self.temp.cleanup()

    def index(self, folder, rows):
        pd.DataFrame(rows).to_csv(folder / "index.csv", index=False)
        for row in rows:
            (folder / (row["clip_id"] + ".npz")).write_bytes(b"test fixture, not a real pose sample")

    def test_root_priority_is_explicit_and_clips_are_unique(self):
        self.index(self.first, [dict(clip_id="same", status="ok", marker="first")])
        self.index(self.second, [dict(clip_id="same", status="ok", marker="second"), dict(clip_id="other", status="ok", marker="second")])
        result = self.repo.index()
        self.assertEqual(len(result), 2)
        self.assertEqual(result.set_index("clip_id").loc["same", "marker"], "first")
        self.assertEqual(self.repo.sample_path("same"), self.first / "same.npz")

    def test_failed_preferred_record_is_not_replaced_by_old_success(self):
        self.index(self.first, [dict(clip_id="same", status="no_lights")])
        self.index(self.second, [dict(clip_id="same", status="ok")])
        with self.assertRaises(FileNotFoundError):
            self.repo.sample_path("same")

    def test_invalid_identifiers_are_not_normalized_to_a_different_clip(self):
        for clip_id in ("../same", "same/other", "same.npz", "", "C:\\same"):
            with self.subTest(clip_id=clip_id), self.assertRaises(ValueError):
                self.repo.sample_path(clip_id)

    def test_changed_index_reloads_without_restarting(self):
        self.index(self.first, [dict(clip_id="one", status="ok")])
        self.assertEqual(self.repo.index().clip_id.tolist(), ["one"])
        self.index(self.first, [dict(clip_id="one", status="ok"), dict(clip_id="two", status="ok")])
        self.assertEqual(self.repo.index().clip_id.tolist(), ["one", "two"])

    def test_metadata_does_not_replace_extraction_status_or_timing(self):
        self.index(self.first, [dict(clip_id="one", status="ok", fps=30, t_touch_s=3.0)])
        man = pd.DataFrame([dict(clip_id="one", fotl_name="A", fotr_name="B", bout_id="official",
                                 status="finished", fps=60, t_touch_s=9.0, tournament_id="event", weapon="foil")])
        row = self.repo.selected_index(man, "A").iloc[0]
        self.assertEqual(row.status, "ok")
        self.assertEqual(row.fps, 30)
        self.assertEqual(row.t_touch_s, 3.0)
        self.assertEqual(row.bout_id, "official")
        self.assertTrue(self.repo.selected_index(man, "A", {"opponent": "A"}).empty)

    def test_cache_is_keyed_by_content_and_not_shared_mutable_data(self):
        source = self.root / "source.txt"
        source.write_text("one", encoding="utf-8")
        calls = []
        def build():
            calls.append(1)
            return {"value": [len(calls)]}
        result, key = self.repo.cached("case", {"name": "A"}, [source], build)
        result["value"][0] = 99
        repeat, repeat_key = self.repo.cached("case", {"name": "A"}, [source], build)
        self.assertEqual(repeat["value"], [1])
        self.assertEqual(key, repeat_key)
        source.write_text("two", encoding="utf-8")
        changed, changed_key = self.repo.cached("case", {"name": "A"}, [source], build)
        self.assertEqual(changed["value"], [2])
        self.assertNotEqual(key, changed_key)

    def test_cache_rejects_non_json_measurements(self):
        with self.assertRaises(ValueError):
            self.repo.cached("bad", {}, [], lambda: {"value": float("nan")})
        self.assertEqual(list((self.root / "cache").glob("*.json")), [])


if __name__ == "__main__":
    unittest.main()
