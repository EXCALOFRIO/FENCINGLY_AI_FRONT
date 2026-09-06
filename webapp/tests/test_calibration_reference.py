import unittest

import cv2
import numpy as np

from fencingly_v2 import calibration_reference as R

cv2.setNumThreads(1)


def chain_pose(n=12):
    p = np.zeros((n, 17, 3), float)
    p[..., 2] = 1
    for joints, x in (((5, 11, 13, 15), .4), ((6, 12, 14, 16), .5)):
        p[:, joints, 0] = x
        p[:, joints, 1] = [.2, .4, .6, .8]
    return p


def project(points, matrix):
    hp = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    return hp[:, :2] / hp[:, 2:3]


class ProjectedChainTests(unittest.TestCase):
    def test_complete_chain_not_mixed_from_different_frames_or_sides(self):
        p = chain_pose(4)
        observed = np.ones((4, 17), bool)
        observed[:, 15] = False
        observed[:, 6] = False
        result = R.projected_chain(p, (1280, 720), observed=observed)
        self.assertEqual(result["n"], 0)
        self.assertTrue(np.isnan(result["values"]).all())

    def test_single_complete_side_is_used_but_partial_side_is_not(self):
        p = chain_pose(4)
        p[:, 15, 2] = .2
        r = R.projected_chain(p, (1280, 720), observed=np.ones((4, 17), bool))
        np.testing.assert_allclose(r["values"], .6 * 720)
        np.testing.assert_array_equal(r["complete_sides"], 1)

    def test_confidence_does_not_create_observations(self):
        p = chain_pose()
        r = R.projected_chain(p, (1280, 720), observed=np.zeros((len(p), 17), bool))
        self.assertEqual(r["coverage"], 0)
        self.assertTrue(np.isnan(r["values"]).all())

    def test_nan_mask_and_wrong_units_are_rejected(self):
        with self.assertRaises(ValueError):
            R.projected_chain(chain_pose(), (1280, 720), observed=np.full((12, 17), np.nan))
        with self.assertRaises(ValueError):
            R.projected_chain(chain_pose(), (0, 720), observed=np.ones((12, 17)))

    def test_resize_aspect_translation_reflection_and_no_mutation(self):
        p = chain_pose()
        p[:, 13:15, 0] += .07
        saved = p.copy()
        obs = np.ones((12, 17), bool)
        original = R.projected_chain(p, (1280, 720), observed=obs)["values"]
        resized = p.copy()
        # Same pixel coordinates represented in a different image canvas.
        resized[..., :2] *= [1280 / 1920, 720 / 800]
        np.testing.assert_allclose(R.projected_chain(resized, (1920, 800), observed=obs)["values"], original)
        reflected = p.copy()
        reflected[..., 0] = 2.0 - reflected[..., 0]
        reflected[..., 1] += .4
        np.testing.assert_allclose(R.projected_chain(reflected, (1280, 720), observed=obs)["values"], original)
        np.testing.assert_array_equal(p, saved)

    def test_bending_preserves_in_plane_chain_not_vertical_height(self):
        p = chain_pose(2)
        for joints in ((5, 11, 13, 15), (6, 12, 14, 16)):
            # Three equal 200px links; two bent in the image plane.
            xy = np.array([[300, 100], [300, 300], [460, 420], [300, 540]])
            p[1, joints, :2] = xy / [1000, 1000]
        values = R.projected_chain(p, (1000, 1000), observed=np.ones((2, 17)))["values"]
        np.testing.assert_allclose(values, [600, 600])
        self.assertLess(p[1, 15, 1] - p[1, 5, 1], p[0, 15, 1] - p[0, 5, 1])

    def test_out_of_plane_projection_shortens_rigid_chain(self):
        xyz = np.array([[0., 0., 0.], [0., 1., 0.], [0., 2., 0.], [0., 3., 0.]])
        angle = np.pi / 3
        rotate = np.array([[1., 0., 0.], [0., np.cos(angle), -np.sin(angle)],
                           [0., np.sin(angle), np.cos(angle)]])
        turned = xyz @ rotate.T
        self.assertAlmostEqual(np.linalg.norm(np.diff(turned, axis=0), axis=1).sum(), 3.)
        self.assertAlmostEqual(np.linalg.norm(np.diff(turned[:, :2], axis=0), axis=1).sum(), 1.5)


class ReferenceTests(unittest.TestCase):
    def test_zero_mad_rejects_outlier_not_clips_it(self):
        a = np.array([100.] * 10 + [10000., 0., np.nan])
        saved = a.copy()
        e, keep = R.robust_positive(a, unit="px", source="synthetic")
        self.assertAlmostEqual(e.value, 100.)
        self.assertEqual(e.n, 10)
        self.assertEqual(e.uncertainty["rejected_outliers"], 1)
        self.assertFalse(keep[10])
        np.testing.assert_array_equal(a, saved)

    def test_insufficient_empty_and_negative_samples_remain_missing(self):
        for a in ([], [0, -1, np.nan], [1., 1.]):
            e, _ = R.robust_positive(a, unit="px", source="synthetic")
            self.assertIsNone(e.value)
            self.assertEqual(e.status, "insufficient_support")

    def test_scale_units_sensitivity_and_reference_lineage(self):
        chain, _ = R.robust_positive([300.] * 10, unit="px", source="synthetic")
        scale = R.anthropometric_scale(chain, 1.77, reference_id="user:volpi", reference_source="user_provided")
        self.assertEqual(scale.unit, "m/px")
        self.assertAlmostEqual(scale.value, 1.77 * .779 / 300)
        self.assertLess(scale.uncertainty["bounds"][0], scale.value)
        self.assertGreater(scale.uncertainty["bounds"][1], scale.value)
        self.assertIn("user:volpi", scale.reference_ids)
        with self.assertRaises(ValueError):
            R.anthropometric_scale(R.Estimate(3., "m", "x", "x", 1, 1), 1.77,
                                   reference_id="user:volpi", reference_source="user_provided")

    def test_reference_recovery_is_not_validation_even_in_another_frame(self):
        e = R.Estimate(1.77, "m", "height_input_scale_other_frame", "conditional", 12, 12,
                       reference_ids=("user:volpi",))
        out = R.compare_reference(e, 1.77, reference_id="user:volpi", unit="m", independently_verified=True)
        self.assertEqual(out["status"], "reference_reused_for_calibration_not_validation")
        self.assertIsNone(out["absolute_error"])
        self.assertIsNone(out["signed_deviation"])

    def test_unverified_user_reference_gives_deviation_not_accuracy(self):
        e = R.Estimate(1.65, "m", "independent_measurement", "conditional", 8, 10)
        out = R.compare_reference(e, 1.77, reference_id="user:volpi", unit="m", independently_verified=False)
        self.assertAlmostEqual(out["signed_deviation"], -.12)
        self.assertIsNone(out["absolute_error"])
        self.assertEqual(out["coverage"], .8)
        verified = R.compare_reference(e, 1.77, reference_id="measured:volpi", unit="m", independently_verified=True)
        self.assertAlmostEqual(verified["absolute_error"], .12)

    def test_reference_unit_mismatch_is_not_implicitly_converted(self):
        with self.assertRaises(ValueError):
            R.compare_reference(R.Estimate(177, "cm", "x", "x", 1, 1), 1.77,
                                reference_id="user:v", unit="m", independently_verified=False)


class GroundMapTests(unittest.TestCase):
    def setUp(self):
        cv2.setRNGSeed(20260905)
        self.world = np.array([[-2., 0.], [-2., 1.], [2., 0.], [2., 1.], [0., 0.], [0., 1.]])
        self.h = np.array([[180., 20., 700.], [12., 90., 400.], [.03, .015, 1.]])
        self.image = project(self.world, self.h)

    def fit(self, image=None, world=None, **kwargs):
        image = self.image if image is None else image
        world = self.world if world is None else world
        defaults = dict(reference_ids=[f"mark:{i}" for i in range(len(image))], source="synthetic_identified_marks",
                        camera_id="camera:frame", marks_identified=True)
        defaults.update(kwargs)
        return R.fit_ground_map(image, world, **defaults)

    def test_projectivity_recovers_longitudinal_metres_with_unknown_width(self):
        # Calibrate only guard intersections; the centre line is held out.
        m = self.fit(self.image[:4], self.world[:4])
        targets = np.array([[-1., .3], [0., .4], [1., .7]])
        r = R.project_ground(project(targets, self.h), m, point_kind="ground_contact", camera_id="camera:frame")
        np.testing.assert_allclose(r["values"], targets, atol=1e-5)
        self.assertEqual(r["unit"], ["m", "width_fraction"])

    def test_mapping_homogeneous_scale_does_not_change_result(self):
        m = self.fit()
        target = np.array([[0., .5]])
        image = project(target, self.h)
        m["matrix"] *= -1e-18
        r = R.project_ground(image, m, point_kind="ground_contact", camera_id="camera:frame")
        np.testing.assert_allclose(r["values"], target, atol=1e-5)

    def test_ransac_rejects_gross_anchor_outlier(self):
        world = np.array([[x, y] for x in (-2., -1., 0., 1., 2.) for y in (0., 1.)])
        image = project(world, self.h)
        image[-1] += [400, -300]
        m = self.fit(image, world)
        self.assertEqual(m["uncertainty"]["rejected_anchors"], 1)
        self.assertFalse(m["inliers"][-1])
        self.assertLess(m["uncertainty"]["rms_px"], 1e-3)

    def test_missing_unidentified_or_collinear_anchors_abstain(self):
        self.assertEqual(self.fit(marks_identified=False)["status"], "not_identifiable")
        self.assertEqual(self.fit(self.image[:3], self.world[:3])["status"], "not_identifiable")
        line = np.array([[0., 0.], [1., 0.], [2., 0.], [3., 0.]])
        self.assertEqual(self.fit(line, line)["status"], "not_identifiable")
        self.assertEqual(self.fit(reference_ids=["same"] * 6)["status"], "not_identifiable")

    def test_no_head_hip_or_camera_transfer_and_no_extrapolation(self):
        m = self.fit()
        image = project(np.array([[0., .5], [4., .5]]), self.h)
        for kind, camera in (("hip", "camera:frame"), ("head", "camera:frame"),
                             ("ankle", "camera:frame"), ("ground_contact", "other_camera")):
            r = R.project_ground(image, m, point_kind=kind, camera_id=camera)
            self.assertEqual(r["n"], 0)
        r = R.project_ground(image, m, point_kind="ground_contact", camera_id="camera:frame")
        np.testing.assert_array_equal(r["valid"], [True, False])
        self.assertTrue(np.isnan(r["values"][1]).all())

    def test_unknown_transverse_units_never_become_metres(self):
        with self.assertRaises(ValueError):
            self.fit(transverse_unit="unknown")

    def test_identical_pixels_admit_arbitrarily_scaled_world_without_external_scale(self):
        # Algebraic scale ambiguity, NOT a real measurement.
        first = self.fit()
        second = self.fit(world=self.world * 2)
        image = project(np.array([[1., .4]]), self.h)
        a = R.project_ground(image, first, point_kind="ground_contact", camera_id="camera:frame")
        b = R.project_ground(image, second, point_kind="ground_contact", camera_id="camera:frame")
        np.testing.assert_allclose(b["values"], 2 * a["values"], atol=1e-5)


class VelocityTests(unittest.TestCase):
    def run_velocity(self, t, x, valid=None, ids=None, **kwargs):
        return R.interval_velocity(t, x, valid=np.ones(len(t)) if valid is None else valid,
                                   segment_id=np.zeros(len(t)) if ids is None else ids,
                                   position_unit="px", source="synthetic_image_motion", **kwargs)

    def test_real_time_uniform_motion_invariant_at_noninteger_fps(self):
        for fps in (24.993, 29.991, 50., 60.007):
            t = np.arange(100) / fps
            r = self.run_velocity(t, 3 * t + 10)
            np.testing.assert_allclose(r["values"], 3., atol=1e-11)
            self.assertEqual(r["unit"], "px/s")
            self.assertEqual(r["n"], 99)

    def test_gaps_cuts_and_missing_values_do_not_create_speed(self):
        t = np.array([0., .1, .2, 1., 1.1, 1.2, 1.3])
        x = t * 2
        x[5] = np.nan
        r = self.run_velocity(t, x, ids=[0, 0, 1, 1, 1, 1, 1])
        np.testing.assert_array_equal(r["valid"], [True, False, False, True, False, False])
        np.testing.assert_allclose(r["values"][[0, 3]], 2.)
        self.assertTrue(np.isnan(r["values"][[1, 2, 4, 5]]).all())

    def test_unsupported_endpoint_not_filled_and_large_speed_not_clipped(self):
        r = self.run_velocity([0., .1, .2], [0., 100., 101.], valid=[1, 1, 0])
        self.assertEqual(r["values"][0], 1000)
        self.assertTrue(np.isnan(r["values"][1]))

    def test_duplicate_time_empty_and_vector_positions(self):
        with self.assertRaises(ValueError):
            self.run_velocity([0, 0], [1, 2])
        r = self.run_velocity([], [])
        self.assertEqual(r["coverage"], 0.)
        r = self.run_velocity([0., .1], [[0., 0.], [.2, .3]])
        np.testing.assert_allclose(r["values"], [[2., 3.]])


if __name__ == "__main__":
    unittest.main()
