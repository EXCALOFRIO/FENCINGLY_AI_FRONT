import importlib
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import pandas as pd


class ApiEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        with patch.dict(os.environ, {"FENCINGLY_WORK": cls.temp.name, "FENCINGLY_FIE": "0"}):
            cls.server = importlib.import_module("webapp_react.server")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_partial_bout_has_no_winner_even_when_one_side_leads(self):
        row = dict(bout_id="one", tournament_id="event", year=2022, left="A", right="B", final_left=5,
                   final_right=3, winner=None, n_touches=8, seq="LLLLLRRR", known="11111111", format="unknown", complete=False)
        fs = types.SimpleNamespace(bouts_table=lambda _: pd.DataFrame([row]))
        with patch.object(self.server, "_opt", return_value=fs):
            actual = self.server._direct_bouts(pd.DataFrame(), "A", "B")[0]
        self.assertIsNone(actual["winner"])
        self.assertFalse(actual["complete"])
        self.assertEqual(actual["known"], "11111111")

    def test_relay_score_and_personal_contribution_are_different(self):
        row = dict(bout_id="relay7", tournament_id="teams", year=2022, left="A", right="B", final_left=35,
                   final_right=32, winner="A", n_touches=9, seq="LLLLLLLRR", known="111111111", format="relevo",
                   complete=True, start_left=28, start_right=30, L_touches_for=7, R_touches_for=2,
                   bout_format="team_relay", statistics_scope="relay")
        fs = types.SimpleNamespace(bouts_table=lambda _: pd.DataFrame([row]))
        with patch.object(self.server, "_opt", return_value=fs):
            actual = self.server._direct_bouts(pd.DataFrame(), "B", "A")[0]
        self.assertEqual((actual["score_a"], actual["score_b"]), (32, 35))
        self.assertEqual((actual["touches_a"], actual["touches_b"]), (2, 7))
        self.assertEqual((actual["start_score_a"], actual["start_score_b"]), (30, 28))

    def test_missing_stats_module_never_guesses_a_final_result(self):
        man = pd.DataFrame([dict(bout_id="x", tournament_id="event", year=2022, fotl_name="A", fotr_name="B",
                                left_score=14, right_score=13)])
        with patch.object(self.server, "_opt", return_value=None):
            actual = self.server._direct_bouts(man, "A", "B")[0]
        self.assertIsNone(actual["winner"])
        self.assertFalse(actual["complete"])

    def test_remote_clips_are_not_used_by_default(self):
        store = self.server.Store(self.temp.name, None, [], None, use_fie=False)
        with patch.object(store, "local_video", return_value=None):
            url, local = store.video_url("external", "https://clips.fencingdatabase.com/external.mp4")
        self.assertIsNone(url)
        self.assertFalse(local)

    def test_cache_reloads_after_file_change(self):
        store = self.server.Store(self.temp.name, None, [], None, use_fie=False)
        path = Path(self.temp.name) / "cache_probe.csv"
        pd.DataFrame({"value": [1]}).to_csv(path, index=False)
        self.assertEqual(store._csv("probe", path).value.tolist(), [1])
        pd.DataFrame({"value": [2, 3]}).to_csv(path, index=False)
        self.assertEqual(store._csv("probe", path).value.tolist(), [2, 3])

    def test_snapshot_fetch_date_does_not_replace_data_period(self):
        import json
        root = Path(self.temp.name) / "version_case"
        root.mkdir(exist_ok=True)
        pd.DataFrame([dict(clip_id="c", year=2023, fotl_name="A", fotr_name="B", tournament_id="event2023", bout_id="x")]).to_csv(root / "manifest_foil.csv", index=False)
        (root / "data_version.json").write_text(json.dumps({"json_date": "2026-09-05", "version": "snapshot"}), encoding="utf-8")
        store = self.server.Store(str(root), None, [], None, use_fie=False)
        with patch.object(store, "tournaments", return_value=pd.DataFrame()):
            actual = store.data_version()
        self.assertEqual(actual["data_until"]["label"], "2023")
        self.assertEqual(actual["dataset_version"]["json_date"], "2026-09-05")


if __name__ == "__main__":
    unittest.main()
