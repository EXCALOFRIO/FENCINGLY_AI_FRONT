import unittest

import numpy as np

from fencingly_v2 import dataset as D


def make_sample(fps=30.0, n=70, f0=90, touch_index=60):
    t = (f0 + np.arange(n)) / fps
    poses = np.ones((n, 2, 17, 3), np.float32)
    poses[..., 0] = t[:, None, None]
    poses[..., 1] = 0.5
    return {
        "poses": poses,
        "boxes": np.ones((n, 2, 4), np.float32),
        "source": np.zeros((n, 2), np.uint8),
        "lights": np.zeros((n, 4), np.float32),
        "pan": np.zeros(n, np.float32),
        "dup": np.zeros(n, bool),
        "audio": None,
        "meta": {"fps": fps, "f0": f0, "f1": f0 + n, "t_touch_s": (f0 + touch_index) / fps},
    }


class PrepareRegressionTests(unittest.TestCase):
    def test_prepare_does_not_mutate_dup(self):
        sample = make_sample()
        sample["dup"][0] = True
        before = sample["dup"].copy()
        D.prepare(sample)
        np.testing.assert_array_equal(sample["dup"], before)

    def test_readonly_dup_is_supported(self):
        sample = make_sample()
        sample["dup"].flags.writeable = False
        D.prepare(sample)

    def test_empty_sample_keeps_shapes(self):
        sample = make_sample(n=0)
        sample["audio"] = np.empty((0, 7), np.float32)
        poses, lights, audio, fps = D.prepare(sample)
        self.assertEqual(poses.shape, (0, 2, 17, 3))
        self.assertEqual(lights.shape, (0, 4))
        self.assertEqual(audio.shape, (0, 7))
        self.assertEqual(fps, 30.0)

    def test_one_frame_keeps_shapes(self):
        sample = make_sample(n=1, touch_index=0)
        sample["audio"] = np.ones((1, 7), np.float32)
        poses, lights, audio, fps = D.prepare(sample)
        self.assertEqual(poses.shape, (1, 2, 17, 3))
        self.assertEqual(lights.shape, (1, 4))
        self.assertEqual(audio.shape, (1, 7))
        self.assertEqual(fps, 30.0)

    def test_overlay_and_audio_changes_on_duplicate_are_not_removed(self):
        sample = make_sample(n=31, touch_index=15)
        sample["dup"][15] = True
        sample["lights"][15, 0] = 1
        sample["audio"] = np.zeros((31, 7), np.float32)
        sample["audio"][15, 0] = 1
        _, lights, audio, _ = D.prepare(sample)
        self.assertEqual(lights[15, 0], 1)
        self.assertEqual(audio[15, 0], 1)

    def test_regular_label_does_not_compress_a_freeze(self):
        sample = make_sample(n=121, f0=0, touch_index=111)
        sample["dup"][5::6] = True
        sample["dup"][30:61] = True
        sample["meta"].update(src_fps=25.0, dup_mode="regular", dup_period=6)
        poses, _, _, _ = D.prepare(sample)
        self.assertEqual(len(poses), 121)
        self.assertTrue(np.isnan(poses[45]).all())

    def test_long_irregular_duplicate_run_is_not_interpolated(self):
        sample = make_sample(n=61, f0=0, touch_index=51)
        sample["dup"][10:41] = True
        sample["meta"]["dup_mode"] = "irregular"
        poses, _, _, _ = D.prepare(sample)
        self.assertTrue(np.isnan(poses[25]).all())
        self.assertTrue(np.isfinite(poses[9]).all())
        self.assertTrue(np.isfinite(poses[41]).all())

    def test_resampling_does_not_cross_a_cut(self):
        sample = make_sample(fps=50.0, n=11, f0=0, touch_index=0)
        sample["meta"]["cuts"] = [2]
        sample["poses"][:2, ..., 0] = 0
        sample["poses"][2:, ..., 0] = 1
        poses, _, _, _ = D.prepare(sample)
        self.assertTrue(np.isnan(poses[1]).all())
        self.assertTrue(np.isfinite(poses[2]).all())

    def test_prepared_store_pan_none_is_idempotent(self):
        sample = make_sample(n=31, touch_index=21)
        sample.update(prepared=True, pan=None, dup=None)
        sample["meta"] = {"fps": 30.0, "src_fps": 30.0}
        poses, lights, audio, fps = D.prepare(sample)
        np.testing.assert_array_equal(poses, sample["poses"])
        np.testing.assert_array_equal(lights, sample["lights"])
        self.assertIsNone(audio)
        self.assertEqual(fps, 30.0)


class SampleTimeContractTests(unittest.TestCase):
    def setUp(self):
        from fencingly_v2 import sample_time
        self.ST = sample_time

    def test_fps_variants_anchor_touch_not_end(self):
        for fps in (30.0, 50.0, 60.0):
            with self.subTest(fps=fps):
                touch = int(2 * fps)
                sample = make_sample(fps, n=touch + 3, f0=int(fps), touch_index=touch)
                ts = self.ST.prepared_time_axis(sample)
                poses, lights, _, _ = D.prepare(sample)
                end = self.ST.sample_touch_frame(sample)
                self.assertEqual(len(ts), len(poses))
                self.assertEqual(len(ts), len(lights))
                self.assertAlmostEqual(ts[end], 3.0)
                self.assertAlmostEqual(ts[0], 1.0)
                np.testing.assert_allclose(np.diff(ts), 1 / 30.0)
                np.testing.assert_allclose(poses[:, 0, 0, 0], ts, atol=1e-6)
                self.assertNotEqual(end, len(ts) - 1 - 9)
                self.assertLessEqual(ts[-1], (sample["meta"]["f1"] - 1) / fps + 1e-9)
                self.assertIn("post_window_truncated", self.ST.time_reliability(sample)["flags"])

    def test_touch_does_not_use_side_or_light_count(self):
        sample = make_sample()
        expected = self.ST.sample_touch_frame(sample)
        for side, count in (("left", 1), ("right", 2), (None, 0)):
            sample["meta"].update(touch=side, n_valid_lights=count, n_lights=count, first_light=side)
            sample["lights"][:] = count
            self.assertEqual(self.ST.sample_touch_frame(sample), expected)

    def test_regular_and_irregular_dups_keep_container_duration(self):
        for fps, src_fps, step in ((30.0, 25.0, 6), (50.0, 25.0, 2), (60.0, 50.0, 6)):
            for mode in ("regular", "irregular"):
                with self.subTest(fps=fps, mode=mode):
                    sample = make_sample(fps, n=int(fps * 2) + 1, f0=0, touch_index=int(fps))
                    sample["dup"][step - 1::step] = True
                    sample["meta"].update(src_fps=src_fps, dup_mode=mode)
                    ts = self.ST.prepared_time_axis(sample)
                    self.assertEqual(len(ts), 61)
                    self.assertAlmostEqual(ts[0], 0)
                    self.assertAlmostEqual(ts[-1], 2)
                    self.assertEqual(self.ST.sample_touch_frame(sample), 30)

    def test_explicit_irregular_timestamps_are_authoritative(self):
        sample = make_sample(n=7, f0=0, touch_index=3)
        sample["time_s"] = np.array([0, 0.03, 0.06, 0.5, 0.54, 0.58, 0.62])
        sample["meta"].update(t_touch_s=0.5, src_fps=25.0, dup_mode="regular")
        sample["poses"][..., 0] = sample["time_s"][:, None, None]
        ts = self.ST.prepared_time_axis(sample)
        poses, _, _, _ = D.prepare(sample)
        self.assertAlmostEqual(ts[self.ST.sample_touch_frame(sample)], 0.5)
        gap = (ts > 0.06) & (ts < 0.5)
        self.assertTrue(np.isnan(poses[gap]).all())
        self.assertIn("long_gap", self.ST.time_reliability(sample)["flags"])

    def test_bad_timestamps_and_fps_fail_explicitly(self):
        for times in ([0, 0, 0.1], [0, np.nan, 0.1], [0, 0.1]):
            with self.subTest(times=times):
                sample = make_sample(n=3, f0=0, touch_index=1)
                sample["time_s"] = np.array(times)
                with self.assertRaises(ValueError):
                    D.prepare(sample)
        for fps in (0, -1, np.nan):
            sample = make_sample()
            sample["meta"]["fps"] = fps
            with self.assertRaises(ValueError):
                D.prepare(sample)

    def test_missing_and_outside_touch_are_not_fabricated(self):
        sample = make_sample()
        sample["meta"].pop("t_touch_s")
        self.assertIsNone(self.ST.sample_touch_frame(sample))
        self.assertIn("missing_touch_time", self.ST.time_reliability(sample)["flags"])
        sample["meta"]["t_touch_s"] = 1000
        self.assertIsNone(self.ST.sample_touch_frame(sample))
        self.assertIn("touch_outside_window", self.ST.time_reliability(sample)["flags"])

    def test_rounded_touch_time_maps_to_container_frame(self):
        sample = make_sample(n=41, f0=1, touch_index=31)
        sample["meta"]["t_touch_s"] = round(sample["meta"]["t_touch_s"], 3)
        self.assertEqual(self.ST.sample_touch_frame(sample), 31)
        self.assertEqual(len(self.ST.prepared_time_axis(sample)), 41)

    def test_empty_and_one_frame_timeline(self):
        sample = make_sample(n=0)
        self.assertEqual(len(self.ST.prepared_time_axis(sample)), 0)
        self.assertIsNone(self.ST.sample_touch_frame(sample))
        sample = make_sample(n=1, touch_index=0)
        self.assertEqual(self.ST.sample_touch_frame(sample), 0)
        self.assertEqual(len(self.ST.prepared_time_axis(sample)), 1)

    def test_legacy_store_has_unknown_touch_and_no_pan_crash(self):
        sample = make_sample(n=31)
        sample.update(prepared=True, pan=None, dup=None)
        sample["meta"] = {"fps": 30.0, "src_fps": 30.0}
        prepared = D.prepare_sample(sample)
        self.assertIsNone(prepared["touch_frame"])
        self.assertFalse(prepared["time_reliability"]["absolute_time"])
        self.assertIn("missing_time_origin", prepared["time_reliability"]["flags"])
        np.testing.assert_array_equal(prepared["poses"], sample["poses"])

    def test_helper_separates_image_and_pan_coordinates(self):
        sample = make_sample(fps=50.0, n=116, f0=0, touch_index=100)
        sample["pan"] = np.arange(116, dtype=np.float32) / 1000
        prepared = D.prepare_sample(sample)
        self.assertTrue(prepared["prepared"])
        self.assertIsNone(prepared["pan"])
        self.assertIsNone(prepared["dup"])
        self.assertEqual(prepared["meta"]["pose_coordinate_space"], "pan_compensated")
        self.assertEqual(prepared["meta"]["box_coordinate_space"], "image_normalized")
        np.testing.assert_allclose(prepared["poses"][..., 0],
                                   prepared["poses_image"][..., 0] + prepared["pan_applied"][:, None, None], atol=1e-6)
        again = D.prepare_sample(prepared)
        np.testing.assert_allclose(again["poses"], prepared["poses"], equal_nan=True)
        np.testing.assert_array_equal(again["time_s"], prepared["time_s"])
        np.testing.assert_array_equal(again["time_reliability"]["pose_observed"],
                                      prepared["time_reliability"]["pose_observed"])
        np.testing.assert_array_equal(again["time_reliability"]["observed"],
                                      prepared["time_reliability"]["observed"])
        self.assertEqual(again["touch_frame"], prepared["touch_frame"])

    def test_interpolated_poses_are_not_observations(self):
        sample = make_sample(n=31, f0=0, touch_index=21)
        sample["dup"][10] = True
        sample["source"][15] = 2
        rel = self.ST.time_reliability(sample)
        self.assertTrue(rel["supported"][10])
        self.assertFalse(rel["pose_observed"][10].any())
        self.assertFalse(rel["pose_observed"][15].any())
        self.assertTrue(rel["pose_observed"][9].all())
        self.assertTrue(rel["pose_observed"][16].all())

    def test_cut_invalidates_velocity_edge_without_hiding_observed_frame(self):
        sample = make_sample(n=31, f0=0, touch_index=21)
        sample["meta"]["cuts"] = [10]
        rel = self.ST.time_reliability(sample)
        self.assertTrue(rel["pose_observed"][10].all())
        self.assertFalse(rel["derivative_valid"][10])
        self.assertTrue(rel["derivative_valid"][11])
        self.assertIn("camera_cuts", rel["flags"])

    def test_nd_segments_remain_missing(self):
        sample = make_sample(n=31, f0=0, touch_index=21)
        sample["meta"].update(cuts=[10, 20], nd_segments=[[10, 20]])
        poses, _, _, _ = D.prepare(sample)
        self.assertTrue(np.isnan(poses[10:20]).all())
        rel = self.ST.time_reliability(sample)
        self.assertFalse(rel["supported"][10:20].any())

    def test_prepared_native_rate_is_not_relabelled(self):
        sample = make_sample(fps=50.0, n=101, f0=0, touch_index=75)
        sample.update(prepared=True, pan=None, dup=None)
        poses, _, _, fps = D.prepare(sample, target_fps=30.0)
        self.assertEqual(fps, 30.0)
        self.assertEqual(len(poses), 61)

    def test_helper_does_not_relabel_a_gap_as_a_camera_cut(self):
        sample = make_sample(n=61, f0=0, touch_index=51)
        sample["dup"][10:41] = True
        prepared = D.prepare_sample(sample)
        again = D.prepare_sample(prepared)
        self.assertNotIn("camera_cuts", again["time_reliability"]["flags"])
        np.testing.assert_array_equal(again["time_reliability"]["supported"],
                                      prepared["time_reliability"]["supported"])
        np.testing.assert_allclose(again["poses"], prepared["poses"], equal_nan=True)

    def test_no_extrapolation_after_last_unique_frame(self):
        sample = make_sample(n=31, f0=0, touch_index=21)
        sample["dup"][25:] = True
        poses, _, _, _ = D.prepare(sample)
        self.assertEqual(len(poses), 31)
        self.assertTrue(np.isnan(poses[25:]).all())
        self.assertFalse(self.ST.time_reliability(sample)["supported"][25:].any())

    def test_missing_endpoint_does_not_become_finite_by_nearest_fill(self):
        sample = make_sample(fps=50.0, n=11, f0=0, touch_index=0)
        sample["poses"][2] = np.nan
        poses, _, _, _ = D.prepare(sample)
        self.assertTrue(np.isnan(poses[1]).all())
        self.assertTrue(np.isfinite(poses[0]).all())

    def test_frame_count_mismatch_is_flagged_without_stretching(self):
        sample = make_sample(n=31, f0=0, touch_index=21)
        sample["meta"]["f1"] = 1000
        self.assertIn("frame_count_mismatch", self.ST.time_reliability(sample)["flags"])
        self.assertEqual(len(self.ST.prepared_time_axis(sample)), 31)

    def test_partial_channel_shapes_are_rejected(self):
        for key in ("lights", "pan", "dup", "audio"):
            with self.subTest(key=key):
                sample = make_sample(n=31, f0=0, touch_index=21)
                sample["audio"] = np.zeros((31, 7), np.float32)
                sample[key] = sample[key][:-1]
                with self.assertRaises(ValueError):
                    D.prepare(sample)


if __name__ == "__main__":
    unittest.main()
