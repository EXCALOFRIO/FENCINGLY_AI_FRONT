import unittest

import pandas as pd

from fencingly_v2 import fencer_stats as FS


class ProfileMissingValuesTests(unittest.TestCase):
    def test_json_profile_can_be_rendered_without_nan_or_none(self):
        man = pd.DataFrame([dict(clip_id="a", bout_id="e|A|B", tournament_id="e", year=2023, weapon="foil",
                                gender="female", fotl_name="A", fotr_name="B", left_score=5, right_score=3, touch="left")])
        profile = FS.to_jsonable(FS.fencer_profile(man, "A", min_touches_pop=1, n_perm=2))
        text = FS.profile_markdown(profile)
        self.assertNotIn("nan", text.lower())
        self.assertNotIn("None", text)
        self.assertIn("n/d", text)


if __name__ == "__main__":
    unittest.main()
