import unittest

import pandas as pd

from fencingly_v2 import tournaments as TN


class TournamentScopeTests(unittest.TestCase):
    def test_max_score_is_not_format_or_winner_evidence(self):
        df = pd.DataFrame([dict(clip_id=str(i), tournament_id="event", fotl_name="A", fotr_name="B",
                                weapon="foil", left_score=i, right_score=0, touch="left") for i in range(1, 6)])
        formats, matches = TN.detect_format(df)
        self.assertTrue(pd.isna(formats.iloc[0].event_format))
        self.assertTrue(matches.empty)
        bouts = TN.bout_results(df)
        self.assertTrue(pd.isna(bouts.iloc[0].winner))

    def test_explicit_team_relay_is_not_individual(self):
        df = pd.DataFrame([dict(clip_id="c", tournament_id="event", fotl_name="A", fotr_name="B", weapon="foil",
                                left_score=35, right_score=32, touch="left", bout_format="team_relay", match_id="M",
                                relay_index=7, start_left=28, start_right=30)])
        formats, _ = TN.detect_format(df)
        self.assertEqual(formats.iloc[0].event_format, "team")
        self.assertEqual(formats.iloc[0].relay_idx, 7)
        self.assertEqual(formats.iloc[0].target_score, 35)


if __name__ == "__main__":
    unittest.main()
