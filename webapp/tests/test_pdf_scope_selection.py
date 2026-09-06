import unittest
from unittest.mock import patch

from webapp_react import analysis_service as AS


class PdfScopeSelectionTests(unittest.TestCase):
    def setUp(self):
        self.scope = {"weapon": "foil", "gender": "female", "bout_format": "unknown", "statistics_scope": "observed_segment"}
        self.catalogue = {"by_scope": [{"selectable": True, "selection_filters": self.scope}], "provenance": {"kind": "fixture"}}

    def test_default_pdf_selects_the_same_first_available_scope_as_ui(self):
        selected = {"provenance": {"kind": "fixture"}, "filters": self.scope}
        with patch.object(AS, "profile_analysis", side_effect=[(self.catalogue, "all"), (selected, "scoped")]) as build:
            payload, key = AS.pdf_profile(None, "Fixture")
        self.assertEqual(build.call_args.args, (None, "Fixture", self.scope))
        self.assertEqual(key, "scoped")
        self.assertEqual(payload["provenance"]["pdf_scope_selection"], "first_available_scope")
        self.assertNotIn("pdf_scope_selection", selected["provenance"])

    def test_explicit_scope_and_sample_filters_are_not_replaced(self):
        requested = dict(self.scope, tournament_id="event", opponent="Other")
        with patch.object(AS, "profile_analysis", return_value=(self.catalogue, "explicit")) as build:
            payload, key = AS.pdf_profile(None, "Fixture", filters=requested)
        self.assertEqual(build.call_count, 1)
        self.assertEqual(build.call_args.args, (None, "Fixture", requested))
        self.assertEqual(payload["provenance"]["pdf_scope_selection"], "explicit_scope")
        self.assertEqual(key, "explicit")

    def test_explicit_all_scopes_remains_counts_only(self):
        with patch.object(AS, "profile_analysis", return_value=(self.catalogue, "all")) as build:
            payload, _ = AS.pdf_profile(None, "Fixture", selection="all")
        self.assertEqual(build.call_count, 1)
        self.assertEqual(payload["provenance"]["pdf_scope_selection"], "all_scopes")

    def test_sample_filter_is_retained_when_choosing_a_scope(self):
        with patch.object(AS, "profile_analysis", side_effect=[(self.catalogue, "all"), ({"provenance": {}}, "scoped")]) as build:
            AS.pdf_profile(None, "Fixture", filters={"tournament_id": "event"})
        self.assertEqual(build.call_args.args[-1], dict(self.scope, tournament_id="event"))


if __name__ == "__main__":
    unittest.main()
