import unittest

from fencingly_v2.crossref import bout_story, _pattern_rows


class ReferenceIntegrityTests(unittest.TestCase):
    def test_unknown_sequence_has_no_invented_comeback_or_score_path(self):
        story = bout_story("RRRRRLLLLLL", "00000111111")
        self.assertEqual(story["facts"], [])
        self.assertEqual(story["score_path"], [])
        self.assertFalse(story["sequence_is_observed"])

    def test_partial_sequence_does_not_claim_final_victory(self):
        story = bout_story("RRRLLLLL", "11111111", complete=False)
        self.assertFalse(any("gano" in fact or "remonto" in fact or "cerro" in fact for fact in story["facts"]))

    def test_empty_sequence_is_valid(self):
        self.assertEqual(bout_story("", "")["facts"], [])

    def test_mixed_sequence_is_not_equal_to_known_scoring_order(self):
        story = bout_story("LRLL", "1111", sequence_complete=False)
        self.assertEqual(story["score_path"], [])

    def test_patterns_are_not_causal_recommendations(self):
        rows = _pattern_rows({"bout_win_pct": .8, "n_decided": 20}, {"bout_win_pct": .5})
        self.assertEqual(len(rows), 1)
        self.assertNotIn(rows[0]["verdict"], ("funciona", "en contra"))
        self.assertEqual(rows[0]["evidence_kind"], "retrospective_association")


if __name__ == "__main__":
    unittest.main()
