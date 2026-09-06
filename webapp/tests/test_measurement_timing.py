import copy
import hashlib
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from fencingly_v2 import dataset as D, sample_time as ST
from fencingly_v2 import footwork as FW, armwork as AW, distance_control as DC
from fencingly_v2 import clip_stats as CS, attack_continuity as AC
from fencingly_v2 import rules_fie as R1, rules_fie_v2 as R2
from fencingly_v2 import taxonomy_v2 as T2, taxonomy_v3 as T3, discover as DISC


def sample_fixture(fps=30.0, post_frames=2):
    touch = int(2 * fps)
    n = touch + post_frames + 1
    p = np.ones((n, 2, 17, 3), np.float32)
    xy = np.array([[0.31, 0.20], [0.30, 0.19], [0.32, 0.19], [0.29, 0.20], [0.33, 0.20],
                   [0.30, 0.32], [0.32, 0.32], [0.32, 0.40], [0.36, 0.37], [0.33, 0.45],
                   [0.43, 0.34], [0.29, 0.52], [0.31, 0.52], [0.24, 0.67], [0.37, 0.65],
                   [0.19, 0.84], [0.42, 0.84]], np.float32)
    p[:, 0, :, :2] = xy
    p[:, 1, :, :2] = xy
    p[:, 1, :, 0] = 1 - xy[:, 0]
    times = np.arange(n) / fps
    p[:, 0, :, 0] += (0.012 * times)[:, None]
    p[:, 1, :, 0] -= (0.009 * times)[:, None]
    lights = np.zeros((n, 4), np.float32)
    lights[touch:, :2] = 1
    boxes = np.tile(np.array([[0.15, 0.15, 0.48, 0.9], [0.52, 0.15, 0.85, 0.9]], np.float32), (n, 1, 1))
    return {"poses": p, "lights": lights, "boxes": boxes, "source": np.zeros((n, 2), np.uint8),
            "pan": np.zeros(n, np.float32), "dup": np.zeros(n, bool), "audio": None,
            "meta": {"fps": fps, "f0": int(fps), "f1": int(fps) + n, "t_touch_s": 3.0,
                     "size": [1280, 720], "temporal_version": ST.TEMPORAL_VERSION}}


def sample_outputs(sample):
    frames = FW.footwork_frames(sample)
    return {"footwork": frames.attrs, "armwork": AW.arm_frames(sample),
            "distance": DC.distance_frames(sample), "clip_stats": CS.clip_stats(sample)[0],
            "continuity": AC.attack_episodes(sample)}


class MeasurementTimingTests(unittest.TestCase):
    def test_truncated_post_and_native_fps_use_touch(self):
        for fps in (30.0, 50.0, 60.0):
            sample = sample_fixture(fps)
            expected = ST.sample_touch_frame(sample)
            for name, out in sample_outputs(sample).items():
                with self.subTest(fps=fps, consumer=name):
                    self.assertEqual(out.get("end"), expected)
                    self.assertEqual(out.get("end_frame"), expected)
                    self.assertEqual(out.get("touch_time_source"), "sample_time")
                    self.assertIn("post_window_truncated", out.get("timing_warnings", []))

    def test_blind_sample_is_assumed_ineligible_without_absolute_date(self):
        sample = D.prepare_sample(sample_fixture())
        sample.pop("time_s")
        sample.pop("time_reliability")
        sample.pop("touch_frame")
        sample["meta"] = {"fps": 30.0, "size": [1280, 720]}
        legacy = len(sample["poses"]) - 10
        for name, out in sample_outputs(sample).items():
            with self.subTest(consumer=name):
                self.assertEqual(out.get("end"), legacy)
                self.assertFalse(out.get("timing_eligible", True))
                self.assertEqual(out.get("touch_time_source"), "legacy_post_window_assumed")
                self.assertIsNone(out.get("touch_time_s"))
                self.assertIn("touch_frame_assumed", out.get("timing_warnings", []))

    def test_explicit_analysis_anchor_is_used_without_guessing_absolute_time(self):
        sample = sample_fixture()
        sample["meta"] = {"fps": 30.0, "size": [1280, 720], "analysis_touch_frame": 41}
        for name, out in sample_outputs(sample).items():
            with self.subTest(consumer=name):
                self.assertEqual(out.get("end"), 41)
                self.assertEqual(out.get("touch_time_source"), "analysis_touch_frame")
                self.assertIsNone(out.get("touch_time_s"))

    def test_x_only_rules_and_taxonomy_accept_anchor_and_flag_fallback(self):
        X, _, names, _ = D.to_features(sample_fixture(), context=False)
        for module in (R1, R2):
            for key in ("touch_frame", "end_frame"):
                with self.subTest(module=module.__name__, key=key):
                    res = module.referee(X, names, 30.0, {key: 51})
                    self.assertEqual(res["end"], 51)
                    self.assertEqual(res.get("touch_time_source"), key)
            res = module.referee(X, names, 30.0)
            self.assertFalse(res.get("timing_eligible", True))
            self.assertIn("touch_frame_assumed", res.get("timing_warnings", []))
        for module in (T2, T3):
            with self.subTest(module=module.__name__):
                res = module.label_clip(X, names, {"end_frame": 51})
                self.assertEqual(res.get("end_frame"), 51)
                self.assertFalse(module.label_clip(X, names, {}).get("timing_eligible", True))

    def test_sample_anchor_reaches_nested_rules_taxonomy_and_discover(self):
        sample = sample_fixture(60)
        X, _, names, _ = D.to_features(sample, context=False)
        end = ST.sample_touch_frame(sample)
        arms = AW.arm_frames(sample)
        self.assertEqual(arms["ref"]["end"], end)
        for module in (T2, T3):
            result = module.label_clip(X, names, {}, sample=sample)
            self.assertEqual(result.get("end_frame"), end)
            self.assertEqual(result.get("touch_time_source"), "sample_time")
        result = DISC.fencer_discover_features(X, names, 30.0, R1.referee(X, names, 30.0, {"end_frame": end}), "L", 0.2)
        self.assertEqual(result.get("end_frame"), end)


class MeasurementAnchorEdgeTests(unittest.TestCase):
    def test_explicit_keyword_wins_in_nested_referee(self):
        X, _, names, _ = D.to_features(sample_fixture(), context=False)
        for module in (T2, T3):
            with self.subTest(module=module.__name__):
                with patch.object(R2, "referee", wraps=R2.referee) as call:
                    result = module.label_clip(X, names, pd.Series({"touch_frame": 43}), end_frame=51)
                self.assertEqual(result["end_frame"], 51)
                self.assertEqual(call.call_args.args[3]["end_frame"], 51)
                actual = R2.referee(X, names, 30.0, call.call_args.args[3])
                self.assertEqual(actual["end"], 51)

    def test_invalid_explicit_anchor_is_never_clipped_into_measured_time(self):
        X, _, names, _ = D.to_features(sample_fixture(), context=False)
        for module in (R1, R2):
            for value in (-1, len(X), np.nan, 2.2):
                result = module.referee(X, names, 30.0, {"end_frame": value})
                self.assertFalse(result["timing_eligible"])
                self.assertIn("invalid_end_frame", result["timing_warnings"])

    def test_prepared_variants_keep_api_and_do_not_mutate_input(self):
        sample = D.prepare_sample(sample_fixture(50))
        before = copy.deepcopy(sample)
        for name, out in sample_outputs(sample).items():
            with self.subTest(consumer=name):
                self.assertEqual(out["end"], sample["touch_frame"])
        np.testing.assert_array_equal(sample["poses"], before["poses"])
        np.testing.assert_array_equal(sample["time_s"], before["time_s"])
        self.assertEqual(sample["meta"], before["meta"])

    def test_frame_maps_follow_real_grid_not_reconstructed_source_cadence(self):
        for fps in (30.0, 50.0, 60.0):
            sample = sample_fixture(fps)
            sample["meta"].update(src_fps=fps * 5 / 6, dup_mode="regular")
            sample["dup"][5::6] = True
            sample["dup"][20:30] = True
            times = ST.prepared_time_axis(sample)
            local, absolute = AW.frame_map(sample)
            mapped = FW.grid_to_video_frames(sample)
            self.assertEqual(len(local), len(times))
            self.assertEqual(len(mapped), len(times))
            self.assertEqual(int(absolute[ST.sample_touch_frame(sample)]), int(3 * fps))
            np.testing.assert_array_equal(mapped, absolute)


class MeasurementMissingTests(unittest.TestCase):
    def test_low_confidence_or_nan_wrists_are_not_observed_extensions(self):
        for bad in (0.0, np.nan):
            sample = sample_fixture()
            end = ST.sample_touch_frame(sample)
            sample["poses"][end, :, 9:11, 2] = bad
            frames = AW.arm_frames(sample)
            rows = AW.arm_stats(sample, F=frames)
            clip = CS.clip_stats(sample)
            for i, side in enumerate(("L", "R")):
                with self.subTest(bad=bad, side=side):
                    self.assertFalse(np.isfinite(frames[side]["ext"][end]))
                    self.assertIsNone(rows[i]["ext_hit"])
                    self.assertEqual(rows[i]["hand_hit"], "nd")
                    self.assertTrue(rows[i].get("extension_reason"))
                    self.assertIsNone(clip[i]["arm_ext_touch"])
                    self.assertTrue(clip[i].get("extension_reason"))
                    self.assertIsNone(frames[side]["final_onset"]["onset"])

    def test_low_confidence_torso_does_not_fall_back_to_nearby_distance(self):
        for bad in (0.0, np.nan):
            sample = sample_fixture()
            end = ST.sample_touch_frame(sample)
            sample["poses"][end, 0, [5, 6, 11, 12], 2] = bad
            fr = DC.distance_frames(sample)
            cat = DC.touch_category(fr)
            self.assertIsNone(cat["dist_touch_cat"])
            self.assertIsNone(cat["dist_touch_h_med"])
            self.assertTrue(cat.get("distance_reason"))
            self.assertIsNone(DC.distance_stats(sample)[0]["dist_touch_h"])
            self.assertIsNone(CS.clip_stats(sample)[0]["dist_touch"])
            self.assertIsNone(AW.arm_stats(sample)[0]["ext_hit"])

    def test_feet_missing_keep_raw_frame_and_vote_but_abstain_at_touch(self):
        sample = sample_fixture()
        end = ST.sample_touch_frame(sample)
        sample["poses"][end, :, 15:17, 2] = 0
        rows = FW.footwork_stats(sample)
        for row in rows:
            self.assertEqual(row["phase_at_touch"], "nd")
            self.assertEqual(row.get("end_frame"), end)
            self.assertIn("phase_at_touch_raw", row)
            self.assertIn("phase_vote_reliable", row)
            self.assertFalse(row.get("phase_frame_reliable", True))
            self.assertTrue(row.get("phase_reason"))
            self.assertIsNone(row["lunge_pose_at_touch"])
            self.assertEqual(row["phase_at_touch_raw"], row["phase_at_touch_frame"])

    def test_unreliable_vote_does_not_erase_an_observed_touch_frame(self):
        sample = sample_fixture()
        end = ST.sample_touch_frame(sample)
        sample["source"][:] = 2
        sample["source"][end] = 0
        row = FW.footwork_stats(sample)[0]
        self.assertTrue(row["phase_frame_reliable"])
        self.assertFalse(row["phase_vote_reliable"])
        self.assertEqual(row["phase_at_touch"], row["phase_at_touch_raw"])
        self.assertNotEqual(row["phase_at_touch"], "nd")
        self.assertEqual(row["end_frame"], end)

    def test_unknown_arm_cannot_claim_opponent_extends_first(self):
        onsets = {"L": {"onset": None, "t_onset_s": None, "kind": "nd"},
                  "R": {"onset": 30, "t_onset_s": -1.0, "kind": "extension"}}
        out = AW.who_extends_first(None, None, 30.0, onsets=onsets)
        self.assertEqual(out["first"], "?")
        self.assertTrue(out.get("reason"))

    def test_missing_opponent_torso_invalidates_line_deviation(self):
        sample = sample_fixture()
        end = ST.sample_touch_frame(sample)
        sample["poses"][end, 1, [5, 6, 11, 12], 2] = 0
        row = AW.arm_stats(sample)[0]
        self.assertIsNone(row["dev_line_hit"])
        self.assertTrue(row.get("dev_line_reason"))

    def test_nan_coordinate_with_high_confidence_is_not_an_observation(self):
        sample = sample_fixture()
        end = ST.sample_touch_frame(sample)
        sample["poses"][end, :, 9:11, 1] = np.nan
        self.assertIsNone(AW.arm_stats(sample)[0]["ext_hit"])
        self.assertIsNone(CS.clip_stats(sample)[0]["arm_ext_touch"])

    def test_interpolated_pose_at_touch_is_not_observed(self):
        sample = sample_fixture()
        end = ST.sample_touch_frame(sample)
        sample["source"][end] = 2
        self.assertIsNone(AW.arm_stats(sample)[0]["ext_hit"])
        self.assertIsNone(DC.touch_category(DC.distance_frames(sample))["dist_touch_cat"])
        self.assertEqual(FW.footwork_stats(sample)[0]["phase_at_touch"], "nd")

    def test_both_fencers_missing_return_unknown_without_exceptions(self):
        sample = sample_fixture()
        sample["poses"][:] = np.nan
        sample["source"][:] = 3
        self.assertIsNone(AW.arm_stats(sample)[0]["ext_hit"])
        self.assertIsNone(DC.distance_stats(sample)[0]["dist_touch_h"])
        self.assertIsNone(CS.clip_stats(sample)[0]["arm_ext_touch"])
        self.assertEqual(FW.footwork_stats(sample)[0]["phase_at_touch"], "nd")
        self.assertEqual(AC.attack_stats(sample)[0]["state_at_touch"], "nd")
        X, _, names, _ = D.to_features(sample, context=False)
        for module in (T2, T3):
            out = module.label_clip(X, names, {}, sample=sample)
            self.assertEqual(out["footwork"], "nd")
            self.assertEqual(out["arm"], "nd")
            self.assertIsNone(out["dist_at_hit"])

    def test_legacy_numeric_extension_units_are_unchanged_when_observed(self):
        sample = sample_fixture(post_frames=9)
        poses, _, _, fps = D.prepare(sample)
        X, _, names, _ = D.to_features(sample, context=False)
        end = ST.sample_touch_frame(sample)
        expected = R1.medfilt(X[:, names.index("L_arm_ext")], R1._odd(round(R1.PARAMS["med_win_s"] * fps)))[end]
        self.assertEqual(CS.clip_stats(sample)[0]["arm_ext_touch"], round(float(expected), 3))
        expected_arm = AW._fencer_signals(poses[:, 0], "L", poses[:, 1], fps, AW.PARAMS, ar=1280 / 720)["ext"][end]
        self.assertAlmostEqual(AW.arm_frames(sample)["L"]["ext"][end], expected_arm)


class MeasurementCutTests(unittest.TestCase):
    def test_valid_mask_wins_over_lunge(self):
        n = 18
        S = {"v_hip_L": np.ones(n), "valid": np.zeros(n, bool), "lunge": np.ones(n, bool), "bent": np.zeros(n, bool)}
        np.testing.assert_array_equal(AC.offensive_state(S, 30), ["nd"] * n)

    def test_cut_does_not_create_motion_from_stationary_segments(self):
        sample = sample_fixture()
        sample["poses"][:] = sample["poses"][0]
        sample["poses"][30:, :, :, 0] += 0.4
        sample["meta"]["cuts"] = [30]
        frames = FW.footwork_frames(sample)
        for name in ("hip_vx", "front_ank_speed", "back_ank_speed"):
            self.assertLess(np.nanmax(np.abs(frames[name])), 1e-4, name)
        arms = AW.arm_frames(sample)
        self.assertLess(np.nanmax(np.abs(arms["L"]["hip_vx"])), 1e-4)
        dist = DC.distance_frames(sample)
        self.assertLess(np.nanmax(np.abs(dist["vL"])), 1e-4)
        X, _, names, _ = D.to_features(sample, context=False)
        timing = R1._sample_timing(sample)
        for module in (R1, R2):
            sig = module.clean_signals(X, names, 30.0, meta=timing)
            self.assertLess(np.nanmax(np.abs(sig["L"]["hv"])), 1e-4)
        self.assertLess(abs(CS.clip_stats(sample)[0]["v_peak_fwd"]), 1e-4)

    def test_resampled_cut_and_unsupported_interval_preserve_shapes(self):
        sample = sample_fixture(50)
        sample["meta"]["cuts"] = [42]
        sample["meta"]["nd_segments"] = [[42, 52]]
        sample["poses"][42:, :, :, 0] += 0.4
        expected = ST.sample_touch_frame(sample)
        for name, out in sample_outputs(sample).items():
            with self.subTest(consumer=name):
                self.assertEqual(out["end"], expected)
                self.assertIn("camera_cuts", out["timing_warnings"])

    def test_attack_episodes_cannot_join_segments_or_missing_frames(self):
        for gap in (False, True):
            n, cut = 61, 30
            valid = np.ones(n, bool)
            if gap:
                valid[cut] = False
            S = {"v_hip_L": np.ones(n), "valid": valid, "lunge": np.zeros(n, bool), "bent": np.zeros(n, bool),
                 "threat": np.ones(n, bool), "arm_ext": np.full(n, 1.3), "hip_x_L": np.arange(n, dtype=float) / 30,
                 "thr_threat": 1.0, "segment_id": np.r_[np.zeros(cut), np.ones(n - cut)] if not gap else np.zeros(n)}
            st = AC.offensive_state(S, 30)
            out = AC.segment_attacks(S, st, 60, 60, 30)
            with self.subTest(gap=gap):
                self.assertGreaterEqual(len(out["episodes"]), 2)
                for ep in out["episodes"]:
                    self.assertFalse(ep["start"] < cut < ep["end"])
                self.assertIn(out["episodes"][0]["end_reason"], ("camera_cut", "missing_pose"))

    def test_missing_segment_does_not_backward_fill_arm_or_feet(self):
        sample = sample_fixture()
        sample["meta"]["cuts"] = [30]
        sample["poses"][:30, :, [9, 10, 15, 16], :2] = np.nan
        arms = AW.arm_frames(sample)
        self.assertFalse(np.isfinite(arms["L"]["ext"][:30]).any())
        fw = FW.footwork_frames(sample)
        self.assertTrue((fw[(fw.side == "L") & (fw.frame < 30)].phase == "nd").all())


class RealMeasurementApiTests(unittest.TestCase):
    def test_four_local_npz_api_without_mutation(self):
        folder = Path(os.environ.get("FENCINGLY_MEASUREMENT_NPZ_DIR", Path(__file__).resolve().parents[2] / "work" / "npz36_v3"))
        names = ("AbandonedSaneCrow", "disgustedPlatinumArowanaStilettoSnake", "AbandonedBigheartedAmericancicada", "AbleInferiorHind")
        paths = [folder / (name + ".npz") for name in names]
        if not all(path.is_file() for path in paths):
            self.skipTest("four local NPZ fixtures unavailable")
        for path in paths:
            with self.subTest(clip=path.stem):
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                sample = D.load_sample(path)
                expected = ST.sample_touch_frame(sample)
                for consumer, out in sample_outputs(sample).items():
                    self.assertEqual(out["end"], expected, consumer)
                    if "ref" in out:
                        self.assertNotEqual(out["ref"].get("decision"), "error")
                X, _, features, _ = D.to_features(sample, context=False)
                for module in (T2, T3):
                    result = module.label_clip(X, features, sample["meta"], sample=sample)
                    self.assertEqual(result["end_frame"], expected)
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)


if __name__ == "__main__":
    unittest.main()
