from copy import deepcopy
import unittest

import cv2
import numpy as np

from fencingly_v2 import blade_evidence as B


def actor(x=70., y=120., side=0):
    points = np.full((17, 2), [x - 25, y], np.float32)
    points[[5, 6]] = [x - 25, y - 40]
    points[[11, 12]] = [x - 25, y + 40]
    points[10], points[8] = [x, y], [x - 25, y + 12]
    points[9], points[7] = [x - 55, y + 20], [x - 35, y + 5]
    return {'keypoints': points.tolist(), 'confidence': np.ones(17).tolist(), 'box': [x - 70, y - 60, x + 15, y + 95], 'weapon_wrist': 10}


def candidate(a=(90, 110), b=(200, 75), score=1.):
    return {'segments': [[list(a), list(b)]], 'anchor': [70., 120.], 'score': score, 'wrist': 10,
            'length': float(np.linalg.norm(np.asarray(b) - a)), 'support': .9, 'root_gap': 22., 'gaps_px': 0., 'contrast': 20.}


class BladeEvidenceTests(unittest.TestCase):
    def test_invalid_configuration_and_images_are_explicit(self):
        for values in ({'score_threshold': float('nan')}, {'max_candidates': 0}, {'min_joint_confidence': True}, {'max_pixels': -1}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                B.BladeConfig(**values)
        for image in (np.zeros((0, 5, 3), np.uint8), np.zeros((20, 20), np.uint8), np.zeros((20, 20, 3), float)):
            with self.subTest(shape=image.shape), self.assertRaises(ValueError):
                B.detect_candidates(image, actor())

    def test_bright_and_dark_blades_are_image_supported_without_audio(self):
        for background, colour in ((40, 225), (215, 25)):
            image = np.full((240, 320, 3), background, np.uint8)
            cv2.line(image, (90, 110), (210, 70), (colour, colour, colour), 2, cv2.LINE_AA)
            found = B.detect_candidates(image, actor())
            self.assertTrue(found)
            samples = B.candidate_points(found[0])
            direction = np.array([120., -40.]); direction /= np.linalg.norm(direction)
            distances = np.abs((samples - [90., 110.]) @ np.array([-direction[1], direction[0]]))
            self.assertLess(float(np.median(distances)), 3.)
            self.assertGreater(found[0]['length'], 80)
            self.assertFalse(found[0]['tip_verified'])

    def test_no_pixels_do_not_become_a_blade_from_the_wrist_prior(self):
        image = np.full((240, 320, 3), 100, np.uint8)
        self.assertEqual(B.detect_candidates(image, actor()), [])
        value = actor()
        value['confidence'][10] = 0
        cv2.line(image, (90, 110), (210, 70), (255, 255, 255), 2)
        self.assertEqual(B.detect_candidates(image, value), [])

    def test_broad_scene_edge_is_not_a_thin_blade(self):
        image = np.full((240, 320, 3), 40, np.uint8)
        image[115:180] = 210
        self.assertEqual(B.detect_candidates(image, actor()), [])

    def test_nearby_line_must_extend_toward_the_hand_not_just_pass_nearby(self):
        image = np.full((240, 320, 3), 100, np.uint8)
        cv2.line(image, (90, 165), (240, 165), (230, 230, 230), 2, cv2.LINE_AA)
        self.assertEqual(B.detect_candidates(image, actor()), [])
        image[:] = 100
        cv2.line(image, (105, 105), (220, 55), (230, 230, 230), 2, cv2.LINE_AA)
        self.assertTrue(B.detect_candidates(image, actor()))

    def test_unknown_hand_is_not_silently_replaced_by_the_free_hand(self):
        value = actor()
        value['weapon_wrist'] = None
        image = np.full((240, 320, 3), 100, np.uint8)
        self.assertEqual(B.detect_candidates(image, value), [])

    def test_hand_consensus_requires_repeated_unambiguous_evidence(self):
        frames = [{'actors': [actor(100), actor(230)], 'size': [320, 240]} for _ in range(4)]
        original = deepcopy(frames)
        hands = B.estimate_weapon_hands(frames)
        self.assertEqual(hands[0]['wrist'], 10)
        self.assertEqual(hands[1]['wrist'], 9)
        self.assertEqual(frames, original)
        self.assertIsNone(B.estimate_weapon_hands(frames[:2])[0]['wrist'])
        for frame in frames[:2]:
            frame['actors'][0]['keypoints'][9][0] = 200
        self.assertIsNone(B.estimate_weapon_hands(frames)[0]['wrist'])

    def test_shared_line_is_ambiguous_but_single_crossing_is_not_duplicate_ownership(self):
        a = candidate((50, 100), (200, 100))
        shared = candidate((190, 100), (60, 100))
        crossing = candidate((125, 30), (125, 170))
        self.assertGreater(B.shared_pixel_fraction(a, shared), .8)
        self.assertLess(B.shared_pixel_fraction(a, crossing), .2)

    def test_tracker_does_not_fill_a_missing_frame_or_cross_a_gap(self):
        frames = [{'frame_index': i, 'time_s': i / 30, 'segment_id': 0, 'candidates': [[candidate()], []]} for i in range(5)]
        frames[2]['candidates'] = [[], []]
        original = deepcopy(frames)
        result = B.stabilize(frames)
        self.assertIsNone(result[2]['selected'][0])
        self.assertEqual(result[2]['reasons'][0], 'no_image_support')
        self.assertEqual(frames, original)
        frames[3]['segment_id'] = frames[4]['segment_id'] = 1
        result = B.stabilize(frames)
        self.assertTrue(result[3]['track_reset'])
        with self.assertRaises(ValueError):
            B.stabilize([frames[1], frames[0]])

    def test_shared_pixels_never_create_two_blades_or_a_confirmed_contact(self):
        a, b = candidate((50, 100), (200, 100)), candidate((190, 100), (60, 100))
        frames = [{'frame_index': i, 'time_s': i / 30, 'segment_id': 0, 'candidates': [[a], [b]]} for i in range(3)]
        result = B.stabilize(frames)
        self.assertTrue(all(row['selected'] == [None, None] for row in result))
        self.assertTrue(all(row['reasons'] == ['ambiguous_shared_pixels'] * 2 for row in result))
        self.assertTrue(all(row['priority'] is None and row['confirmed_contact'] is None for row in result))

    def test_weak_rival_candidate_still_prevents_false_exclusive_ownership(self):
        a, b = candidate((50, 100), (200, 100)), candidate((190, 100), (60, 100), score=.3)
        frames = [{'frame_index': i, 'time_s': i / 30, 'segment_id': 0, 'candidates': [[a], [b]]} for i in range(3)]
        result = B.stabilize(frames)
        self.assertTrue(all(row['selected'][0] is None for row in result))
        self.assertTrue(all(row['reasons'][0] == 'ambiguous_shared_pixels' for row in result))

    def test_bad_candidate_numbers_and_unknown_time_segments_are_rejected(self):
        for field, value in (('score', True), ('score', float('inf')), ('length', -1)):
            item = candidate()
            item[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                B.stabilize([{'frame_index': 0, 'time_s': 0., 'segment_id': 0, 'candidates': [[item], []]}])
        with self.assertRaises(ValueError):
            B.stabilize([{'frame_index': 0, 'time_s': 0., 'candidates': [[], []]}])
        with self.assertRaises(ValueError):
            B.candidate_points(candidate(), spacing=0)

    def test_summary_uses_evaluable_candidates_not_a_whole_bout_denominator(self):
        frames = [{'frame_index': i, 'time_s': i / 30, 'segment_id': 0, 'candidates': [[candidate()], []]} for i in range(5)]
        frames[2]['candidates'] = [[], []]
        result = B.summarize(B.stabilize(frames))
        self.assertEqual(result['n_frames'], 5)
        self.assertEqual(result['actors'][0]['candidate_frames'], 4)
        self.assertEqual(result['actors'][1]['candidate_frames'], 0)
        self.assertIsNone(result['actors'][1]['median_visible_length_px'])
        self.assertEqual(result['priority_status'], 'not_inferred')
        self.assertEqual(result['scope'], 'analysed_frame_window_not_full_bout_or_career')


if __name__ == '__main__':
    unittest.main()
