"""Contract tests for raw observation brackets; no training, images or scorers."""
import json
import unittest
import numpy as np

from fencingly_v2.motion_timing import OnsetInterval, compare_onsets, observable_delay, onset_intervals


class MotionTimingTests(unittest.TestCase):
    def estimate(self, times, values, **kwargs):
        n = len(times)
        options = dict(valid=np.ones(n, bool), observed=np.ones(n, bool), segment_id=np.zeros(n, int),
                       raw_cadence_s=1 / 30, clock_id="clip-A")
        options.update(kwargs)
        return onset_intervals(times, values, .5, **options)

    def bracket(self, lo, hi, **kwargs):
        return OnsetInterval(lo, hi, "bounded", raw_resolution_s=kwargs.pop("raw_resolution_s", hi - lo),
                             available_at_s=kwargs.pop("available_at_s", hi), clock_id=kwargs.pop("clock_id", "clip-A"),
                             segment_id=kwargs.pop("segment_id", "0"), **kwargs)

    def test_raw_cadence_not_upsampled_precision(self):
        for fps in (10, 15, 25, 30, 49.985, 50, 60.007):
            with self.subTest(fps=fps):
                dt = 1 / fps
                e = self.estimate([0, dt, 2 * dt], [0, 1, 1], raw_cadence_s=dt)[0]
                self.assertAlmostEqual(e.upper_s - e.lower_s, dt)
                self.assertEqual(e.status, "bounded")

    def test_denser_values_do_not_create_observations(self):
        t = np.arange(11) / 300
        x = np.linspace(0, 1, 11)
        observed = np.zeros(11, bool)
        observed[[0, -1]] = True
        e = self.estimate(t, x, observed=observed)[0]
        self.assertAlmostEqual(e.lower_s, 0)
        self.assertAlmostEqual(e.upper_s, 1 / 30)
        self.assertEqual(e.masked_count, 9)

    def test_explicit_raw_floor_even_for_narrow_bracket(self):
        e = self.estimate([0, .001], [0, 1])[0]
        self.assertAlmostEqual(e.upper_s - e.lower_s, 1 / 30)
        self.assertLess(e.lower_s, 0)

    def test_jitter_widens_both_ends(self):
        e = self.estimate([0, .04], [0, 1], timestamp_jitter_s=.006)[0]
        self.assertAlmostEqual(e.lower_s, -.006)
        self.assertAlmostEqual(e.upper_s, .046)

    def test_masks_widen_instead_of_filling(self):
        e = self.estimate([0, .03, .06, .09], [0, 999, -999, 1], valid=[1, 0, 0, 1])[0]
        self.assertEqual(e.reason, "masked_observation_bracket")
        self.assertAlmostEqual(e.upper_s - e.lower_s, .09)
        self.assertEqual(e.masked_count, 2)

    def test_value_uncertainty_is_not_keypoint_confidence(self):
        e = self.estimate([0, .04, .08], [.2, .49, .8], value_error=.1)[0]
        self.assertAlmostEqual(e.lower_s, 0)
        self.assertAlmostEqual(e.upper_s, .08)
        self.assertEqual(e.masked_count, 1)

    def test_no_bridging_long_gap(self):
        e = self.estimate([0, .201], [0, 1])[0]
        self.assertEqual(e.status, "unknown")
        self.assertEqual(e.reason, "gap_exceeds_limit")

    def test_exact_gap_limit_allowed(self):
        self.assertEqual(self.estimate([0, .2], [0, 1])[0].status, "bounded")

    def test_camera_cut(self):
        e = self.estimate([0, .03], [0, 1], segment_id=[0, 1])[0]
        self.assertEqual(e.reason, "camera_or_identity_boundary")
        self.assertEqual(e.status, "unknown")

    def test_masked_segment_with_reused_id_still_splits(self):
        e = self.estimate([0, .03, .06], [0, np.nan, 1], valid=[1, 0, 1], segment_id=[0, 1, 0])[0]
        self.assertEqual(e.status, "unknown")

    def test_identity_change(self):
        e = self.estimate([0, .03], [0, 1], identity_id=["A", "B"])[0]
        self.assertEqual(e.reason, "camera_or_identity_boundary")

    def test_left_censored(self):
        e = self.estimate([0, .03], [1, 1])[0]
        self.assertEqual(e.status, "unknown")
        self.assertIsNone(e.lower_s)

    def test_no_event_is_not_negative_ground_truth(self):
        self.assertEqual(self.estimate([0, .03], [0, 0]), [])
        self.assertEqual(self.estimate([], []), [])

    def test_confirmation_reports_real_availability(self):
        e = self.estimate([0, .04, .08, .12], [0, 1, 1, 1], min_active_s=.07,
                          available_at_s=[.02, .06, .10, .14])[0]
        self.assertEqual(e.status, "bounded")
        self.assertAlmostEqual(e.upper_s, .04)
        self.assertAlmostEqual(e.available_at_s, .14)

    def test_confirmation_cannot_cross_missing_or_cut(self):
        for extra in (dict(valid=[1, 1, 0, 1]), dict(segment_id=[0, 0, 1, 1])):
            e = self.estimate([0, .04, .08, .12], [0, 1, 1, 1], min_active_s=.07, **extra)[0]
            self.assertEqual(e.status, "unknown")

    def test_multi_event_no_duplicate_candidates(self):
        events = self.estimate(np.arange(6) * .04, [0, 1, 1, 0, 1, 1])
        self.assertEqual(len(events), 2)
        self.assertTrue(all(e.status == "bounded" for e in events))

    def test_strict_left_right(self):
        a, b = self.bracket(0, .04), self.bracket(.05, .09)
        self.assertEqual(compare_onsets(a, b)["relation"], "left-before")
        self.assertEqual(compare_onsets(b, a)["relation"], "right-before")
        self.assertAlmostEqual(compare_onsets(a, b)["delta_lower_s"], .01)

    def test_overlap_and_touch_are_unresolved_not_simultaneous(self):
        a = self.bracket(0, .04)
        for lo, hi in ((.02, .06), (.04, .08), (0, .04)):
            out = compare_onsets(a, self.bracket(lo, hi))
            self.assertEqual(out["relation"], "overlap-unresolved")
            self.assertIsNone(out["fie_simultaneous"])

    def test_one_missing_side_does_not_win(self):
        self.assertEqual(compare_onsets(self.bracket(0, .04), None)["relation"], "unknown")
        self.assertEqual(compare_onsets(OnsetInterval(), self.bracket(0, .04))["relation"], "unknown")

    def test_different_clocks_segments_unknown(self):
        a = self.bracket(0, .04)
        for b in (self.bracket(.1, .14, clock_id="clip-B"), self.bracket(.1, .14, segment_id="1")):
            self.assertEqual(compare_onsets(a, b)["relation"], "unknown")

    def test_online_comparison_cannot_use_future(self):
        a = self.bracket(0, .04, available_at_s=.2)
        b = self.bracket(.1, .14)
        self.assertEqual(compare_onsets(a, b, as_of_s=.15)["reason"], "evidence_not_yet_available")
        self.assertEqual(compare_onsets(a, b, as_of_s=.2)["relation"], "left-before")

    def test_delay_requires_independent_association(self):
        a, b = self.bracket(0, .04), self.bracket(.1, .14)
        self.assertEqual(observable_delay(a, b)["status"], "unknown")
        result = observable_delay(a, b, same_event_confirmed=True)
        self.assertAlmostEqual(result["lower_s"], .06)
        self.assertAlmostEqual(result["upper_s"], .14)
        self.assertFalse(result["hidden_contact_time_identified"])

    def test_json_null_not_nan(self):
        for e in (OnsetInterval(), self.bracket(0, .04)):
            json.dumps(e.to_dict(), allow_nan=False)
        json.dumps(compare_onsets(None, None), allow_nan=False)

    def test_inputs_are_not_mutated(self):
        t, x = np.arange(4) * .04, np.array([0., 0., 1., 1.])
        tc, xc = t.copy(), x.copy()
        self.estimate(t, x)
        np.testing.assert_array_equal(t, tc)
        np.testing.assert_array_equal(x, xc)

    def test_invalid_inputs_fail_closed(self):
        bad_options = [dict(raw_cadence_s=0), dict(raw_cadence_s=None), dict(raw_cadence_s="invalid"),
                       dict(timestamp_jitter_s=-1), dict(max_gap_s=.21),
                       dict(valid=[1, np.nan]), dict(observed=[1, 2]), dict(segment_id=[0]),
                       dict(identity_id=[None, "A"]), dict(clock_id=""), dict(value_error=-.1),
                       dict(available_at_s=[0, 0]), dict(min_active_s=-1)]
        for opts in bad_options:
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                self.estimate([0, .04], [0, 1], **opts)
        for t in ([0, 0], [1, 0], [0, np.nan]):
            with self.assertRaises(ValueError):
                self.estimate(t, [0, 1])

    def test_interval_validation_rejects_false_precision(self):
        with self.assertRaises(ValueError):
            self.bracket(0, .001, raw_resolution_s=1 / 30)
        with self.assertRaises(ValueError):
            OnsetInterval(lower_s=0)
        with self.assertRaises(ValueError):
            OnsetInterval(jitter_s=float("nan"))

    def test_threshold_unknown_values_do_not_form_evidence(self):
        e = self.estimate([0, .04, .08], [np.nan, 0, 1])[0]
        self.assertAlmostEqual(e.lower_s, .04)
        self.assertAlmostEqual(e.upper_s, .08)

    def test_jitter_cannot_hide_a_possible_long_gap(self):
        e = self.estimate([0, .195], [0, 1], timestamp_jitter_s=.005)[0]
        self.assertEqual(e.status, "unknown")

    def test_confirmation_duration_accounts_for_jitter(self):
        e = self.estimate([0, .02, .04, .06, .08], [0, 1, 1, 1, 1], raw_cadence_s=.02,
                          min_active_s=.03, timestamp_jitter_s=.01)[0]
        self.assertEqual(e.status, "bounded")
        self.assertAlmostEqual(e.available_at_s, .08)
        self.assertAlmostEqual(e.upper_s, .03)

    def test_acquisition_below_five_hz_cannot_gain_support_from_dense_grid(self):
        e = self.estimate([0, .04], [0, 1], raw_cadence_s=.25)[0]
        self.assertEqual(e.status, "unknown")

    def test_machine_roundoff_is_not_a_motion_order(self):
        a = self.bracket(.1, .3)
        b = self.bracket(.1 + .2, .5)
        self.assertEqual(compare_onsets(a, b)["relation"], "overlap-unresolved")

    def test_numpy_scalars_serialize_and_invalid_metadata_fails(self):
        e = self.bracket(np.float32(0), np.float32(.04), raw_resolution_s=.039,
                         masked_count=np.int64(2), evidence_times_s=(np.float32(0),))
        json.dumps(e.to_dict(), allow_nan=False)
        for extra in (dict(clock_id=float("nan")), dict(masked_count=float("nan")), dict(reason=np.array([1]))):
            with self.assertRaises(ValueError):
                OnsetInterval(**extra)


if __name__ == "__main__":
    unittest.main()
