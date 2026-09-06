import unittest

import pandas as pd

from fencingly_v2.data_source import FencerIndex


class ClipOutcomeTests(unittest.TestCase):
    def test_double_and_unknown_are_not_losses(self):
        man = pd.DataFrame({"fotl_name": ["A"] * 4, "fotr_name": ["B"] * 4,
                            "touch": ["left", "right", "double", None], "weapon": ["epee"] * 4, "clip_id": ["a", "b", "c", "d"]})
        clips = FencerIndex(man).clips_of("A").set_index("clip_id")
        self.assertTrue(clips.loc["a", "won"])
        self.assertFalse(clips.loc["b", "won"])
        self.assertTrue(pd.isna(clips.loc["c", "won"]))
        self.assertTrue(pd.isna(clips.loc["d", "won"]))
        self.assertTrue(clips.loc["c", "scored"])
        self.assertTrue(clips.loc["c", "received"])
        self.assertTrue(pd.isna(clips.loc["d", "scored"]))

    def test_foil_two_lights_are_not_two_points(self):
        man = pd.DataFrame({"fotl_name": ["A"], "fotr_name": ["B"], "weapon": ["foil"], "touch": ["double"]})
        clips = FencerIndex(man).clips_of("A")
        self.assertTrue(pd.isna(clips.iloc[0].scored))
        self.assertTrue(pd.isna(clips.iloc[0].received))


if __name__ == "__main__":
    unittest.main()
