"""Small offline selection/tracking contracts; no detector weights or accuracy claim."""
import copy
from types import SimpleNamespace
import unittest
import warnings

import cv2
import numpy as np

from fencingly_v2 import pose as P

cv2.setNumThreads(1)
W, H = 1000, 600
CLIP = SimpleNamespace(w=W, h=H)


def detection(tid, cx, *, cy=300., width=140., height=300.):
    box = np.array([cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2], np.float32)
    kps = np.tile([cx, cy], (17, 1)).astype(np.float32)
    for j, dx, dy in ((5, -.2, -.3), (6, .2, -.3), (11, -.15, .05), (12, .15, .05),
                      (13, -.2, .25), (14, .2, .25), (15, -.25, .47), (16, .25, .47)):
        kps[j] = [cx + dx * width, cy + dy * height]
    return {"id": tid, "box": box, "kps": kps, "kconf": np.ones(17, np.float32), "conf": .9}


def scores():
    return {1: {"score": 1.2, "mean_x": .2, "early_x": .2, "mean_h": .5, "static_dark": False},
            2: {"score": 1.1, "mean_x": .8, "early_x": .8, "mean_h": .5, "static_dark": False}}


class TrackerIdentityTests(unittest.TestCase):
    def test_detections_have_unique_ids_and_order_does_not_swap_them(self):
        tracker = P.SimpleTracker()
        first = tracker.update([detection(-1, 200), detection(-1, 800)], W, H)
        ids = [d["id"] for d in first]
        self.assertEqual(len(set(ids)), 2)
        second = tracker.update([detection(-1, 790), detection(-1, 210)], W, H)
        self.assertEqual([d["id"] for d in second], list(reversed(ids)))

    def test_short_occlusion_keeps_id_without_creating_a_detection(self):
        tracker = P.SimpleTracker(max_age=3)
        first = tracker.update([detection(-1, 200), detection(-1, 800)], W, H)
        right_id = first[1]["id"]
        middle = tracker.update([detection(-1, 210)], W, H)
        self.assertEqual(len(middle), 1)
        self.assertIn(right_id, tracker.tracks)
        last = tracker.update([detection(-1, 220), detection(-1, 790)], W, H)
        self.assertEqual(last[1]["id"], right_id)

    def test_expired_track_is_not_relabelled_as_a_new_observation_of_old_id(self):
        tracker = P.SimpleTracker(max_age=1)
        old = tracker.update([detection(-1, 200)], W, H)[0]["id"]
        tracker.update([], W, H)
        tracker.update([], W, H)
        self.assertNotIn(old, tracker.tracks)
        new = tracker.update([detection(-1, 200)], W, H)[0]["id"]
        self.assertNotEqual(old, new)


class JointAssignmentTests(unittest.TestCase):
    def test_one_candidate_cannot_fill_both_fencers_during_occlusion(self):
        dets = [[detection(1, 200), detection(2, 800)], [detection(1, 210)],
                [detection(1, 220), detection(2, 790)]]
        out = P.assemble(CLIP, dets, scores(), cuts=[])
        present = np.isfinite(out["boxes"][..., 0])
        np.testing.assert_array_equal(present.sum(1), [2, 1, 2])
        self.assertTrue(np.isnan(out["boxes"][1, 1]).all())
        self.assertEqual(out["source"][1, 1], 3)

    def test_explicit_stable_ids_survive_a_crossing(self):
        centers = [(200, 800), (380, 620), (620, 380), (800, 200)]
        dets = [[detection(1, left), detection(2, right)] for left, right in centers]
        out = P.assemble(CLIP, dets, scores(), cuts=[], close_dx=None)
        final = out["boxes"][-1]
        self.assertTrue(np.isfinite(final).all())
        self.assertGreater(final[0, [0, 2]].mean(), final[1, [0, 2]].mean())
        self.assertEqual(out["meta"]["track_ids"], [1, 2])

    def test_single_track_window_abstains_instead_of_inventing_an_opponent(self):
        out = P.assemble(CLIP, [[detection(1, 200)]], {1: scores()[1]}, cuts=[])
        self.assertIn("error", out["meta"])
        self.assertTrue(np.isnan(out["boxes"]).all())
        self.assertTrue(np.isnan(out["poses"]).all())

    def test_large_dark_foreground_without_ankles_does_not_win_over_clear_fencers(self):
        left, right = detection(1, 200), detection(2, 800)
        official = detection(3, 500, cy=390, width=210, height=400)
        official["kconf"][[15, 16]] = .1
        image = np.zeros((H, W, 3), np.uint8)
        for d in (left, right):
            x0, y0, x1, y1 = d["box"].astype(int)
            image[y0:y1, x0:x1] = 255
        dets = [[copy.deepcopy(left), copy.deepcopy(right), copy.deepcopy(official)] for _ in range(4)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sc = P.score_tracks(CLIP, dets, frames_iter=[image] * 4)
        self.assertTrue(sc[3]["static_dark"])
        out = P.assemble(CLIP, dets, sc, cuts=[])
        self.assertEqual(out["meta"]["track_ids"], [1, 2])


class KeypointAndRedetectionTests(unittest.TestCase):
    def test_outside_box_keypoint_is_removed_not_repositioned(self):
        d = detection(1, 200)
        saved = d["kps"].copy()
        d["kps"][15] = [600, 500]
        original = d["kps"].copy()
        k = P._clean_kps(d, W, H)
        self.assertTrue(np.isnan(k[15]).all())
        np.testing.assert_array_equal(d["kps"], original)
        np.testing.assert_array_equal(k[16], saved[16])

    def test_low_confidence_is_not_a_recovered_ankle(self):
        d = detection(1, 200)
        d["kconf"][15] = .2
        out = P.assemble(CLIP, [[d, detection(2, 800)]], scores(), cuts=[])
        self.assertTrue(np.isnan(out["poses"][0, 0, 15, :2]).all())
        self.assertEqual(out["poses"][0, 0, 15, 2], 0.)

    def test_excluded_other_person_is_not_used_as_missing_fencer(self):
        other = detection(-1, 200)
        result = P._pick_nearest([other], np.array([200, 300]), np.array([140, 300]),
                                 other["box"], .5, None, .35)
        self.assertIsNone(result)

    def test_bottom_jump_exclusion_and_empty_candidates_abstain(self):
        old = detection(1, 200)
        background = detection(-1, 200, cy=100)
        self.assertTrue(P._excluded(background["box"], None, .5, old["box"], .35))
        self.assertIsNone(P._pick_nearest([], np.array([200, 300]), np.array([140, 300]), None, .5, None, .35))


class GapBoundaryTests(unittest.TestCase):
    def fixture(self):
        poses = np.full((4, 2, 17, 3), np.nan, np.float32)
        boxes = np.full((4, 2, 4), np.nan, np.float32)
        source = np.full((4, 2), 3, np.int8)
        for t in (0, 3):
            for s, x in ((0, 200), (1, 800)):
                P._put(poses, boxes, t, s, detection(s + 1, x), W, H, .08)
                source[t, s] = 0
        return {"poses": poses, "boxes": boxes, "source": source, "meta": {}}, np.zeros((4, H, W, 3), np.uint8)

    def test_no_filling_when_probe_disables_interpolation(self):
        out, images = self.fixture()
        P.fill_gaps(out, None, images, max_interp=0)
        self.assertTrue(np.isnan(out["boxes"][1:3]).all())
        self.assertTrue((out["source"][1:3] == 3).all())

    def test_pose_interpolation_does_not_bridge_a_camera_cut(self):
        out, images = self.fixture()
        out["meta"]["cuts"] = [2]
        P.fill_gaps(out, None, images, max_interp=6)
        self.assertTrue(np.isnan(out["boxes"][1:3]).all())
        self.assertTrue((out["source"][1:3] == 3).all())

    def test_non_piste_segment_is_not_interpolated(self):
        out, images = self.fixture()
        out["meta"]["nd_segments"] = [[1, 3]]
        P.fill_gaps(out, None, images, max_interp=6)
        self.assertTrue(np.isnan(out["boxes"][1:3]).all())


if __name__ == "__main__":
    unittest.main()
