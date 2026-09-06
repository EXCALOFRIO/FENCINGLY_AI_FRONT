import unittest

from fencingly_v2.taxonomy import _end_frame


class TaxonomyAnchorTests(unittest.TestCase):
    def test_explicit_event_is_not_replaced_by_last_minus_post(self):
        self.assertEqual(_end_frame(85, 30, {"end_frame": 70}), 70)

    def test_explicit_unknown_or_invalid_event_is_rejected(self):
        for frame in (None, -1, 85, 1.5):
            with self.subTest(frame=frame), self.assertRaises(ValueError):
                _end_frame(85, 30, {"end_frame": frame})


if __name__ == "__main__":
    unittest.main()
