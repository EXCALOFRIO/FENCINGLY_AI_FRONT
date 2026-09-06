import importlib
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import pandas as pd


class ApiAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session = tempfile.TemporaryDirectory()
        with patch.dict(os.environ, {"FENCINGLY_WORK": cls.session.name, "FENCINGLY_FIE": "0"}):
            cls.server = importlib.import_module("webapp_react.server")

    @classmethod
    def tearDownClass(cls):
        cls.session.cleanup()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        pd.DataFrame([dict(clip_id="one", fotl_name="A", fotr_name="B", tournament_id="event", year=2023,
                           weapon="foil", gender="female", touch="left", left_score=1, right_score=0, bout_id="group")]).to_csv(self.root / "manifest_foil.csv", index=False)
        self.store = self.server.Store(str(self.root), None, [], None, use_fie=False)
        self.store_patch = patch.object(self.server, "STORE", self.store)
        self.store_patch.start()

    def tearDown(self):
        self.store_patch.stop()
        self.temp.cleanup()

    def test_light_profile_avoids_typology_and_population_profile(self):
        from fencingly_v2 import fencer_stats as FS
        with patch.object(FS, "fencer_profile", side_effect=AssertionError("heavy population build")), patch.object(self.store, "typology", side_effect=AssertionError("typology build")):
            result = self.server.api_fencer_profile("A", detail=False)
        self.assertEqual(result["name"], "A")
        self.assertFalse(result["detail"])
        self.assertIsNone(result["profile"])
        self.assertEqual(result["clips_summary"]["n_touches"], 1)
        self.assertEqual(result["evidence"]["n_complete"], 0)

    def test_legacy_best_rank_is_not_a_current_rank(self):
        pd.DataFrame([dict(dataset_name="A", rank=1, country="ITA", gender="F")]).to_csv(self.root / "fie_attributes.csv", index=False)
        result = self.store.fencer_meta("A")
        self.assertIsNone(result["rank"])
        self.assertEqual(result["best_rank"], 1)

    def test_profile_route_passes_exact_filters_and_returns_cache_key(self):
        from webapp_react import analysis_service
        payload = {"schema": "fencingly.analysis.v1", "name": "A", "metric_groups": []}
        with patch.object(analysis_service, "profile_analysis", return_value=(payload, "abc")) as function:
            response = self.server.api_fencer_analysis("A", tournament_id="event", opponent="B")
        self.assertEqual(json.loads(response.body), payload)
        self.assertEqual(response.headers["x-analysis-key"], "abc")
        self.assertEqual(function.call_args.args[2], {"tournament_id": "event", "opponent": "B"})

    def test_missing_motion_is_a_clear_404(self):
        from webapp_react import analysis_service
        with patch.object(analysis_service, "clip_motion", side_effect=FileNotFoundError("No pose data")):
            with self.assertRaises(self.server.HTTPException) as error:
                self.server.api_clip_motion("one")
        self.assertEqual(error.exception.status_code, 404)

    def test_pdf_alias_defaults_to_new_analysis_renderer(self):
        expected = object()
        with patch.object(self.server, "_analysis_pdf_response", return_value=expected) as function:
            self.assertIs(self.server.api_fencer_card("A"), expected)
            self.assertIs(self.server.api_fencer_ficha("A", opponent="B", bout_id="group", clip_id="one"), expected)
        self.assertEqual(function.call_args.args, ("A", "B", "group", "one"))


if __name__ == "__main__":
    unittest.main()
