from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from fencingly_v2.typology import Typology


class SimilarityEvidenceTests(unittest.TestCase):
    def make_typology(self):
        rows = pd.DataFrame({"gender": ["F"] * 4, "weapon": ["foil", "foil", "foil", "epee"],
                             "u": [1., 1.1, np.nan, 1.], "v": [1., 1.1, np.nan, 1.],
                             "cluster": [0] * 4, "cluster_name": ["sample"] * 4, "touches": [100] * 4,
                             "touch_win_pct": [.5] * 4, "height": [np.nan] * 4, "age": [20] * 4,
                             "hand": ["R"] * 4, "country": ["ITA"] * 4}, index=["A", "B", "Missing", "OtherWeapon"])
        models = {"F": {"mu": pd.Series({"u": 0., "v": 0.}), "sd": pd.Series({"u": 1., "v": 1.})}}
        return Typology(rows, models)

    def test_missing_features_and_other_weapon_do_not_create_neighbors(self):
        result = self.make_typology().similar_fencers("A", features=["u", "v"], k=5)
        self.assertEqual(result.index.tolist(), ["B"])
        self.assertEqual(result.iloc[0]["n_shared_features"], 2)
        self.assertEqual(result.iloc[0]["feature_coverage"], 1.0)

    def test_missing_cluster_features_do_not_receive_low_trait_labels(self):
        from fencingly_v2.typology import _name_cluster
        _, descriptions = _name_cluster(pd.Series({"x": np.nan}), {"x": ("metric", "high", "low", False)})
        self.assertEqual(descriptions, [])

    def test_legacy_typology_cache_is_not_accepted_as_new_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_typology().table.to_csv(root / "typology_table.csv")
            (root / "typology.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                Typology.load(root)


if __name__ == "__main__":
    unittest.main()
