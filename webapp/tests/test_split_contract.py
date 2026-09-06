import tempfile
from pathlib import Path
import unittest

import pandas as pd

from fencingly_v2.split_contract import frozen_splits, validate_splits


class SplitContractTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({"clip_id": ["a", "b", "c"], "tournament_id": ["one", "two", "three"],
                             "bout_id": ["x", "y", "z"], "split": ["train", "val", "test"]})

    def test_tournament_assignments_survive_dataset_growth_and_reordering(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "splits.json"
            first = self.frame()
            assigned = frozen_splits(first, path)
            incoming = pd.concat([first.assign(split="test"), pd.DataFrame([dict(clip_id="d", tournament_id="four", bout_id="w", split="train")])]).iloc[::-1]
            again = frozen_splits(incoming, path)
            actual = again.set_index("clip_id").loc[assigned.clip_id, "split"].tolist()
            self.assertEqual(actual, ["train", "val", "test"])
            self.assertEqual(validate_splits(again)["shared_tournaments"], 0)

    def test_missing_split_is_not_all_three_datasets(self):
        with self.assertRaises(ValueError):
            validate_splits(self.frame().drop(columns="split"))

    def test_bout_and_clip_overlap_are_rejected(self):
        for column in ("bout_id", "clip_id", "tournament_id"):
            with self.subTest(column=column):
                frame = self.frame()
                frame.loc[1, column] = frame.loc[0, column]
                with self.assertRaises(ValueError):
                    validate_splits(frame)

    def test_holdout_is_not_replaced_by_validation(self):
        with self.assertRaises(ValueError):
            validate_splits(self.frame().query("split != 'test'"))

    def test_empty_and_unknown_tournament_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_splits(self.frame().iloc[:0])
        frame = self.frame()
        frame.loc[0, "tournament_id"] = None
        with self.assertRaises(ValueError):
            validate_splits(frame)


if __name__ == "__main__":
    unittest.main()
