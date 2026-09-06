"""Consumer-side regression gates, owned tests only; never edit the web consumers.

These assert authoritative changed/cleared manifest metadata reaches the helper.
A failure is a real caller contract gap, not an expected failure or a weakened binding.
"""
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from fencingly_v2 import measurement_artifacts as MA, coach_panel as CP, analysis_payloads as AP
from webapp_react import analysis_service as AS
from test_interop_web_bridge import HERE, materialize, real_store, fail_recompute

EVIDENCE = []


class ConsumerMetadataContractTests(unittest.TestCase):
    def require_recompute(self, field, value, *, gender="F", motion_only=False):
        with tempfile.TemporaryDirectory(prefix="web_consumer_contract_", dir=HERE) as directory:
            bridge = materialize(directory, "explicit_alias", gender)
            work = bridge["restored"]
            store = real_store(work)
            with fail_recompute():
                AS.profile_analysis(store, "Ada Fixture")
                AS.clip_motion(store, "bridgeA")
            path = work / "manifest_foil.csv"
            frame = pd.read_csv(path)
            frame[field] = value
            frame.to_csv(path, index=False)
            evidence = {"field": field, "manifest_value": value, "calls": [], "requested_recompute": {}}
            measure, motion = MA.load_measurements, MA.load_cached_motion

            def observe(loader, kind):
                def call(*args, **kwargs):
                    result = loader(*args, **kwargs)
                    effective = MA.canonical_row(args[3], clip_id=args[1])[field]
                    evidence["calls"].append({"kind": kind, "status": result["status"], "reason": result.get("reason"),
                                              "changed_fields": result.get("changed_fields", []), "effective_metadata_value": effective})
                    return result
                return call

            with ExitStack() as stack:
                stack.enter_context(patch.object(MA, "load_measurements", side_effect=observe(measure, "measurements")))
                stack.enter_context(patch.object(MA, "load_cached_motion", side_effect=observe(motion, "motion")))
                stack.enter_context(patch.object(CP, "_one_clip", side_effect=AssertionError("explicit recompute")))
                stack.enter_context(patch.object(AP, "build_clip_motion", side_effect=AssertionError("explicit recompute")))
                routes = [("motion", lambda: AS.clip_motion(store, "bridgeA"))]
                if not motion_only:
                    routes.insert(0, ("profile", lambda: AS.profile_analysis(store, "Ada Fixture")))
                for name, call in routes:
                    try:
                        call()
                    except AssertionError as exc:
                        if str(exc) != "explicit recompute":
                            raise
                        evidence["requested_recompute"][name] = True
                    else:
                        evidence["requested_recompute"][name] = False
            EVIDENCE.append(evidence)
            self.assertTrue(all(evidence["requested_recompute"].values()), evidence)
            for call in evidence["calls"]:
                self.assertEqual(call["status"], "miss", evidence)
                self.assertIn(field, call["changed_fields"], evidence)

    def test_changed_scores_scorer_and_calibration_are_not_hidden_by_index_overlay(self):
        for field, value in (("left_score", 2), ("right_score", 1), ("scorer_type", "team"), ("m_per_x", 9.25)):
            with self.subTest(field=field):
                self.require_recompute(field, value)

    def test_explicitly_cleared_touch_and_gender_are_not_replaced_with_stale_index_values(self):
        for field in ("touch", "gender"):
            with self.subTest(field=field):
                self.require_recompute(field, None, motion_only=(field == "gender"))


if __name__ == "__main__":
    unittest.main()
