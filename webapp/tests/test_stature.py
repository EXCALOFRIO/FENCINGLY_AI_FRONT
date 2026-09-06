"""Synthetic contract tests for the stature estimator; these do not measure real-world accuracy.

Every number here comes from poses built at a KNOWN metric scale and a KNOWN stature, so a failure means the algebra
or the provenance bookkeeping is wrong, never that the detector is inaccurate on video.
"""
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from fencingly_v2 import calibration as CAL, stature as SA
from fencingly_v2.calibration_reference import Estimate

WIDTH, HEIGHT = 1920, 1080
ASPECT = WIDTH / HEIGHT
STATURE = 1.77
M_PER_X = 6.0                      # metres spanned by the image width
M_PER_Y = M_PER_X / ASPECT


def chain_metres(stature=STATURE, crouch_deg=35.0):
    """Sagittal en-garde chain ankle->knee->hip->shoulder in metres (X fore-aft, Y up, Z lateral)."""
    torso, femur, tibia = CAL.R_TORSO * stature, CAL.R_FEMUR * stature, CAL.R_TIBIA * stature
    theta = math.radians(crouch_deg)
    ankle = np.zeros(3)
    knee = ankle + [-math.sin(theta) * tibia, math.cos(theta) * tibia, 0.0]
    hip = knee + [math.sin(theta) * femur, math.cos(theta) * femur, 0.0]
    shoulder = hip + [math.sin(math.radians(12)) * torso, math.cos(math.radians(12)) * torso, 0.0]
    return np.stack([shoulder, hip, knee, ankle])


def project(points, yaw_deg=0.0):
    yaw = math.radians(yaw_deg)
    rotation = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]])
    return (points @ rotation.T)[:, :2]


def pose_of(chain, x0, facing, frames, width=WIDTH, height=HEIGHT, m_per_x=M_PER_X, jitter_px=0.0, seed=0):
    """(T,17,3) COCO keypoints in image fractions for one fencer standing at x0 with a given chain."""
    aspect = width / height
    poses = np.full((frames, 17, 3), np.nan, np.float32)
    poses[..., 2] = 0.9
    x = x0 + facing * chain[:, 0] / m_per_x
    y = 0.85 - chain[:, 1] / (m_per_x / aspect)
    for joints, index in (((5, 6), 0), ((11, 12), 1), ((13, 14), 2), ((15, 16), 3)):
        for joint in joints:
            poses[:, joint, 0] = x[index]
            poses[:, joint, 1] = y[index]
    poses[:, 0, 0], poses[:, 0, 1] = x[0], y[0] - 0.05
    if jitter_px:
        rng = np.random.default_rng(seed)
        poses[:, :, 0] += rng.normal(0, jitter_px / width, poses[:, :, 0].shape)
        poses[:, :, 1] += rng.normal(0, jitter_px / height, poses[:, :, 1].shape)
    return poses


def sample_of(stature=STATURE, *, frames=40, hip_m=CAL.ALLEZ_HIP_M, allez=True, size=(WIDTH, HEIGHT),
              m_per_x=M_PER_X, yaw_deg=0.0, jitter_px=0.0, fps=30.0):
    """A minimal raw sample with two fencers whose hips are hip_m apart, optionally starting on the clock."""
    chain = project(chain_metres(stature), yaw_deg)
    separation = hip_m / m_per_x
    poses = np.stack([pose_of(chain, .5 - separation / 2, +1, frames, *size, m_per_x, jitter_px, 1),
                      pose_of(chain, .5 + separation / 2, -1, frames, *size, m_per_x, jitter_px, 2)], axis=1)
    meta = {"clip_id": "synthetic-stature", "fps": fps, "size": list(size), "f0": 0}
    if allez:
        # clock_running_s[0] must be > CAL.ALLEZ_CLOCK_MIN_S: a value of 0 means the clock was ALREADY running in
        # the first frame, i.e. the allez happened before the clip and the fencers are not on their guard lines.
        # lights.allez_frame has always rejected that case; calibration.allez_scale now does too (measured: those
        # clips have a median hip separation of 3.8 m against the 5.0 m the geometry assumes).
        meta["clock_running_s"] = [0.30, 5.0]
    return {"poses": poses.astype(np.float32), "meta": meta}


def scale_of(sample, **kwargs):
    """calibration.clip_scale needs a prepared sample; here the geometry is static so a direct build is enough."""
    poses = sample["poses"]
    width, height = sample["meta"]["size"][:2]
    aspect = width / height
    heights = {side: (CAL.HEIGHT_M[None], "gender") for side in CAL.SIDES}
    heights.update(kwargs.pop("heights", {}))
    body = CAL.body_scale(poses, aspect, heights)
    allez = CAL.allez_scale(sample, poses, sample["meta"]["fps"])
    return {"m_per_x": body["m_per_x"], "method": body["method"], "per_side": body["per_side"],
            "m_per_x_allez": allez["m_per_x"], "allez_lag_s": allez["lag_s"], "aspect": aspect,
            "confidence": 0.5, **kwargs}


class DerivationTests(unittest.TestCase):
    def test_inversion_round_trips_body_scale_exactly(self):
        # body_scale: stature -> m_per_x. stature_from_segments must be its exact inverse, aspect included.
        sample = sample_of()
        segments = CAL.body_segments(sample["poses"][:, 0], ASPECT)
        scale = CAL.body_scale(sample["poses"], ASPECT, {s: (STATURE, "fie") for s in CAL.SIDES})
        self.assertAlmostEqual(scale["m_per_x"], M_PER_X, places=5)
        recovered = SA.stature_from_segments(segments["seg_sum"], ASPECT, scale["m_per_x"])
        self.assertAlmostEqual(recovered, STATURE, places=5)

    def test_segment_sum_is_a_height_fraction_so_aspect_divides(self):
        # Same physical scene, different canvas aspect: the recovered stature must not move.
        recovered = []
        for width, height in ((1920, 1080), (1280, 720), (1440, 1080)):
            aspect = width / height
            sample = sample_of(size=(width, height))
            segments = CAL.body_segments(sample["poses"][:, 0], aspect)
            recovered.append(SA.stature_from_segments(segments["seg_sum"], aspect, M_PER_X))
        for value in recovered:
            self.assertAlmostEqual(value, STATURE, places=4)
        # Forgetting the aspect division would scale the answer by ~1.78 on a 16:9 canvas.
        naive = CAL.body_segments(sample_of()["poses"][:, 0], ASPECT)["seg_sum"] * M_PER_X / CAL.R_ALL
        self.assertGreater(naive / STATURE, 1.7)

    def test_metres_per_height_fraction_and_length_metres_agree(self):
        self.assertAlmostEqual(SA.metres_per_height_fraction(M_PER_X, ASPECT), M_PER_Y, places=9)
        self.assertAlmostEqual(SA.length_metres(0.5, ASPECT, M_PER_X), 0.5 * M_PER_Y, places=9)
        for bad in (None, 0.0, float("nan"), -1.0):
            self.assertIsNone(SA.metres_per_height_fraction(bad, ASPECT))
            self.assertIsNone(SA.stature_from_segments(0.4, ASPECT, bad))

    def test_allez_geometry_recovers_stature_without_any_height_input(self):
        sample = sample_of()
        result = SA.clip_anthropometry(sample, {"gender": "female"}, scale=scale_of(sample))
        self.assertTrue(result["scale"]["height_free"])
        self.assertEqual(result["scale"]["source"], SA.CLIP_ALLEZ)
        self.assertAlmostEqual(result["scale"]["m_per_x"], M_PER_X, places=2)
        for side in ("L", "R"):
            self.assertAlmostEqual(result[side]["stature_m"], STATURE, places=2)
            self.assertAlmostEqual(result[side]["leg_length_m"], (CAL.R_FEMUR + CAL.R_TIBIA) * STATURE, places=2)
            self.assertAlmostEqual(result[side]["torso_length_m"], CAL.R_TORSO * STATURE, places=2)
            self.assertEqual(result[side]["reference_ids"], (SA.PISTE_REFERENCE_ID,))

    def test_allez_hip_assumption_moves_the_answer_proportionally(self):
        # The +-8 % systematic on ALLEZ_HIP_M is the honest dominant term when the fencers are not exactly on the lines.
        sample = sample_of(hip_m=CAL.ALLEZ_HIP_M * 1.08)
        result = SA.clip_anthropometry(sample, None, scale=scale_of(sample))
        self.assertAlmostEqual(result["L"]["stature_m"] / STATURE, 1 / 1.08, places=2)


class CircularityTests(unittest.TestCase):
    def test_a_stature_conditioned_scale_publishes_no_stature(self):
        sample = sample_of(allez=False)
        result = SA.clip_anthropometry(sample, None, scale=scale_of(sample))
        self.assertFalse(result["scale"]["height_free"])
        self.assertEqual(result["scale"]["source"], "body_gender")
        for side in ("L", "R"):
            self.assertIsNone(result[side]["stature_m"])
            # The diagnostic value simply repeats the gender prior that fixed the scale.
            self.assertAlmostEqual(result[side]["circular_stature_m"], CAL.HEIGHT_M[None], places=2)
            self.assertEqual(result[side]["reference_ids"], (SA.GENDER_PRIOR_ID,))
            # Leg and torso are still published: the segment PROPORTION is measured, only the overall size is
            # conditional, exactly like every other metre value in the application.
            self.assertAlmostEqual(result[side]["leg_length_m"],
                                   (CAL.R_FEMUR + CAL.R_TIBIA) * CAL.HEIGHT_M[None], places=2)
            self.assertAlmostEqual(result[side]["torso_length_m"], CAL.R_TORSO * CAL.HEIGHT_M[None], places=2)

    def test_declared_height_lineage_makes_compare_reference_refuse(self):
        sample = sample_of(allez=False)
        scale = scale_of(sample, heights={s: (1.77, "fie") for s in CAL.SIDES})
        result = SA.clip_anthropometry(sample, None, scale=scale,
                                       height_reference_ids={s: "reference_heights:Alice Volpi" for s in CAL.SIDES})
        rows = [SA.anthropometry_columns(result[side], result["scale"]) for side in ("L", "R")] * 3
        aggregated = SA.fencer_anthropometrics(rows, denominator=6)
        verdict = SA.reference_comparison(aggregated["circular_estimate"],
                                          {"name": "Alice Volpi", "height_m": 1.77, "independently_verified_here": True})
        self.assertEqual(verdict["status"], "reference_reused_for_calibration_not_validation")
        self.assertIsNone(verdict["absolute_error"])
        self.assertIsNone(aggregated["stature_m"].value)
        # The leg length is published, but it inherits the same lineage, so it cannot validate against that height.
        legs = aggregated["leg_length_m"]
        self.assertIsNotNone(legs.value)
        self.assertEqual(legs.reference_ids, ("reference_heights:Alice Volpi",))
        self.assertEqual(SA.reference_comparison(legs, {"name": "Alice Volpi", "height_m": 1.77,
                                                        "independently_verified_here": True})["status"],
                         "reference_reused_for_calibration_not_validation")

    def test_height_free_estimate_may_be_compared_but_an_unverified_reference_is_not_accuracy(self):
        rows = [{"an_scale_height_free": True, "an_stature_m": 1.78, "an_leg_length_m": .88,
                 "an_torso_length_m": .51, "an_scale_source": SA.CLIP_ALLEZ,
                 "an_reference_ids": SA.PISTE_REFERENCE_ID} for _ in range(6)]
        aggregated = SA.fencer_anthropometrics(rows, denominator=6)
        unverified = SA.reference_comparison(aggregated["stature_m"], {"name": "Alice Volpi", "height_m": 1.77,
                                                                       "independently_verified_here": False})
        self.assertEqual(unverified["status"], "consistency_only_unverified_reference")
        self.assertIsNone(unverified["absolute_error"])
        self.assertAlmostEqual(unverified["signed_deviation"], .01, places=6)
        verified = SA.reference_comparison(aggregated["stature_m"], {"name": "Alice Volpi", "height_m": 1.77,
                                                                     "independently_verified_here": True})
        self.assertEqual(verified["status"], "independent_reference_comparison")
        self.assertAlmostEqual(verified["absolute_error"], .01, places=6)

    def test_reference_comparison_requires_a_usable_reference(self):
        estimate = Estimate(1.8, "m", "test", "conditional", 3, 3)
        self.assertIsNone(SA.reference_comparison(estimate, {"name": "X"}))
        self.assertIsNone(SA.reference_comparison(estimate, None))
        self.assertIsNone(SA.reference_comparison(None, {"name": "X", "height_m": 1.8}))


class AggregationTests(unittest.TestCase):
    def rows(self, values, source=SA.CLIP_ALLEZ):
        return [{"an_scale_height_free": True, "an_stature_m": v, "an_leg_length_m": v * .5,
                 "an_torso_length_m": v * .29, "an_scale_source": source,
                 "an_reference_ids": SA.PISTE_REFERENCE_ID} for v in values]

    def test_leg_and_torso_use_every_clip_but_stature_only_the_height_free_ones(self):
        mixed = self.rows([1.75, 1.77, 1.79]) + [
            {"an_scale_height_free": False, "an_circular_stature_m": 1.68, "an_leg_length_m": .86,
             "an_torso_length_m": .49, "an_scale_source": "body_gender",
             "an_reference_ids": SA.GENDER_PRIOR_ID} for _ in range(3)]
        aggregated = SA.fencer_anthropometrics(mixed, denominator=6)
        self.assertEqual(aggregated["stature_m"].n, 3)
        self.assertEqual(aggregated["leg_length_m"].n, 6)
        self.assertEqual(aggregated["stature_m"].reference_ids, (SA.PISTE_REFERENCE_ID,))
        self.assertEqual(set(aggregated["leg_length_m"].reference_ids), {SA.PISTE_REFERENCE_ID, SA.GENDER_PRIOR_ID})
        self.assertEqual(aggregated["leg_length_m"].status, "conditional_on_assumed_stature")
        self.assertEqual(aggregated["stature_m"].status, "conditional_height_free_piste_geometry")

    def test_dispersion_is_reported_and_never_a_confidence_interval(self):
        aggregated = SA.fencer_anthropometrics(self.rows([1.74, 1.77, 1.80, 1.76, 1.79]), denominator=10)
        estimate = aggregated["stature_m"]
        self.assertIsInstance(estimate, Estimate)
        self.assertAlmostEqual(estimate.value, 1.77, places=2)
        self.assertEqual(estimate.n, 5)
        self.assertEqual(estimate.denominator, 10)
        self.assertEqual(estimate.coverage, .5)
        self.assertEqual(estimate.status, "conditional_height_free_piste_geometry")
        self.assertIn("not_CI", estimate.uncertainty["kind"])
        self.assertIsNotNone(estimate.uncertainty["between_clip_log_mad"])
        self.assertEqual(estimate.reference_ids, (SA.PISTE_REFERENCE_ID,))
        self.assertNotIn("confidence_interval", estimate.uncertainty)
        self.assertEqual(aggregated["coverage"]["clips_height_free"], 5)
        self.assertEqual(aggregated["coverage"]["fraction_height_free"], .5)

    def test_gross_outliers_are_rejected_not_clipped_and_a_short_sample_yields_no_value(self):
        aggregated = SA.fencer_anthropometrics(self.rows([1.75, 1.76, 1.77, 1.78, 12.0]), denominator=5)
        self.assertEqual(aggregated["stature_m"].n, 4)
        self.assertEqual(aggregated["stature_m"].uncertainty["rejected_outliers"], 1)
        self.assertLess(aggregated["stature_m"].value, 1.8)
        short = SA.fencer_anthropometrics(self.rows([1.75, 1.78]), denominator=2)
        self.assertIsNone(short["stature_m"].value)
        self.assertEqual(short["stature_m"].status, "insufficient_support")

    def test_sensitivity_terms_are_measured_multiplicative_bounds_not_a_standard_error(self):
        sensitivity = SA.assumption_sensitivity(1.77, height_free=True)
        self.assertEqual(set(sensitivity["terms"]), set(SA._HEIGHT_FREE_TERMS))
        low, high = sensitivity["combined_factor"]
        self.assertLess(low, 1.0)
        self.assertGreater(high, 1.0)
        self.assertAlmostEqual(sensitivity["bounds"][0], round(1.77 * low, 3), places=3)
        self.assertAlmostEqual(sensitivity["bounds"][1], round(1.77 * high, 3), places=3)
        self.assertIn("worst_case", sensitivity["combination"])
        # A stature-conditioned estimate carries no piste-geometry assumption.
        conditioned = SA.assumption_sensitivity(1.77, height_free=False)
        self.assertNotIn("allez_hip_m_systematic", conditioned["terms"])
        self.assertGreater(conditioned["combined_factor"][0], low)

    def test_no_records_produces_an_auditable_absence_not_a_zero(self):
        aggregated = SA.fencer_anthropometrics([], denominator=None)
        self.assertIsNone(aggregated["stature_m"].value)
        self.assertEqual(aggregated["stature_m"].source, "no_height_free_scale")
        self.assertEqual(aggregated["coverage"]["clips_height_free"], 0)
        self.assertIsNone(aggregated["circular_check"]["value"])


class ClipIntegrationTests(unittest.TestCase):
    def test_implausible_statures_are_flagged_and_withheld(self):
        sample = sample_of()
        scale = scale_of(sample)
        scale["m_per_x_allez"] = scale["m_per_x_allez"] * 4                 # a broken guard-line estimate
        result = SA.clip_anthropometry(sample, None, scale=scale)
        self.assertTrue(result["L"]["implausible"])
        self.assertIsNone(result["L"]["stature_m"])
        self.assertIsNone(result["L"]["leg_length_m"])
        self.assertIsNone(result["L"]["torso_length_m"])

    def test_group_allez_scale_extends_coverage_to_clips_without_their_own_allez(self):
        sample = sample_of(allez=False)
        scale = scale_of(sample)
        self.assertTrue(np.isnan(scale["m_per_x_allez"]))
        result = SA.clip_anthropometry(sample, {"bout_id": "b1"}, scale=scale, group_allez={"b1": M_PER_X})
        self.assertTrue(result["scale"]["height_free"])
        self.assertEqual(result["scale"]["source"], SA.GROUP_ALLEZ)
        self.assertEqual(result["scale"]["group_kind"], "bout")
        self.assertAlmostEqual(result["L"]["stature_m"], STATURE, places=2)

    def test_group_allez_map_rejects_thin_or_zoom_flagged_groups(self):
        import pandas as pd
        table = pd.DataFrame([{"level": "bout", "key": "b1", "n_clips": 4, "n_allez": 3, "m_per_x": 6.0, "mad_rel": .02},
                              {"level": "bout", "key": "b2", "n_clips": 4, "n_allez": 1, "m_per_x": 6.0, "mad_rel": .02},
                              {"level": "bout", "key": "b3", "n_clips": 9, "n_allez": 5, "m_per_x": 6.0, "mad_rel": .40},
                              {"level": "tournament", "key": "t1", "n_clips": 20, "n_allez": 9, "m_per_x": 5.5, "mad_rel": .05}])
        mapping = SA.group_allez_map(table)
        self.assertEqual(set(mapping), {"b1", "t1"})

    def test_attach_anthropometry_never_raises_and_records_its_own_error(self):
        sample = sample_of()
        rows = [{"side": "L"}, {"side": "R"}]
        SA.attach_anthropometry(rows, sample, {"gender": "female"}, scale=scale_of(sample))
        for row in rows:
            self.assertIsNone(row["err_an"])
            self.assertAlmostEqual(row["an_stature_m"], STATURE, places=2)
            self.assertAlmostEqual(row["an_m_per_y"], M_PER_Y, places=1)
            self.assertTrue(row["an_scale_height_free"])
            self.assertEqual(row["an_reference_ids"], SA.PISTE_REFERENCE_ID)
        broken = [{"side": "L"}, {"side": "R"}]
        SA.attach_anthropometry(broken, {"meta": {}}, None)
        self.assertTrue(all(row["err_an"] for row in broken))
        self.assertTrue(all("an_stature_m" not in row for row in broken))

    def test_out_of_plane_projection_can_only_shorten_the_chain(self):
        # Foreshortening is a one-sided negative bias: this is why the sensitivity term is [0.955, 1.000].
        values = []
        for yaw in (0, 20, 40):
            sample = sample_of(yaw_deg=yaw)
            values.append(SA.clip_anthropometry(sample, None, scale=scale_of(sample))["L"]["stature_m"])
        self.assertAlmostEqual(values[0], STATURE, places=2)
        self.assertLess(values[1], values[0] + 1e-9)
        self.assertLess(values[2], values[1])
        self.assertGreater(values[2] / STATURE, 1 - .10)


class CalibrationArtifactTests(unittest.TestCase):
    """The fitted constants arrive as an optional artifact; absent, unreadable or absurd, the literature wins."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="stature_calibration_")
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(SA._CALIBRATION_CACHE.clear)
        self.root = Path(self.temp.name)

    def write(self, payload):
        path = self.root / "stature_calibration.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        SA._CALIBRATION_CACHE.clear()
        return path

    def test_absent_artifact_keeps_the_literature_constants(self):
        constants = SA.calibration_constants(self.root / "missing.json")
        self.assertEqual((constants["r_all"], constants["allez_hip_m"]), (CAL.R_ALL, CAL.ALLEZ_HIP_M))
        self.assertFalse(constants["fitted"])
        self.assertFalse(constants["present"])
        self.assertEqual(constants["status"], "literature_default")

    def test_a_fitted_artifact_replaces_the_constants_and_carries_its_held_out_error(self):
        validation = {"reference": "fie_published_height", "n_athletes": 137, "n_clips": 4821,
                      "grouping": "grouped_k_fold_by_athlete", "folds": 5, "held_out_mae_m": .041,
                      "independently_verified": True}
        path = self.write({"schema": SA.CALIBRATION_SCHEMA, "fit": {"r_all": .771, "allez_hip_m": 5.12},
                           "sensitivity": {"allez_hip_m_systematic": {"range": [4.95, 5.30], "factor": [.967, 1.035]}},
                           "validation": validation, "provenance": {"source": "gpu_fit_2026"}})
        constants = SA.calibration_constants(path)
        self.assertEqual((constants["r_all"], constants["allez_hip_m"]), (.771, 5.12))
        self.assertTrue(constants["fitted"])
        self.assertEqual(constants["status"], "empirically_fitted")
        self.assertEqual(constants["validation"], validation)
        self.assertAlmostEqual(SA.stature_from_segments(.4085, ASPECT, M_PER_X, .771),
                               .4085 * M_PER_Y / .771, places=9)

    def test_an_invalid_or_absurd_artifact_is_ignored_out_loud_not_applied_silently(self):
        for payload in ({"schema": "other.schema.v1", "fit": {"r_all": .771}},
                        {"schema": SA.CALIBRATION_SCHEMA, "fit": {"r_all": 0.2, "allez_hip_m": 5.0}},
                        {"schema": SA.CALIBRATION_SCHEMA, "fit": {"r_all": .78, "allez_hip_m": 42.0}}):
            constants = SA.calibration_constants(self.write(payload))
            self.assertEqual(constants["r_all"], CAL.R_ALL)
            self.assertEqual(constants["allez_hip_m"], CAL.ALLEZ_HIP_M)
            self.assertFalse(constants["fitted"])
            self.assertEqual(constants["status"], "literature_default_calibration_artifact_ignored")
            self.assertTrue(constants["ignored_reason"])

    def test_a_fitted_hip_distance_rescales_the_height_free_scale_without_touching_calibration(self):
        sample = sample_of()
        base = SA.clip_anthropometry(sample, None, scale=scale_of(sample))["L"]["stature_m"]
        path = self.write({"schema": SA.CALIBRATION_SCHEMA, "fit": {"r_all": CAL.R_ALL, "allez_hip_m": CAL.ALLEZ_HIP_M * 1.05}})
        with patch.dict("os.environ", {SA.CALIBRATION_ENV: str(path)}):
            SA._CALIBRATION_CACHE.clear()
            fitted = SA.clip_anthropometry(sample, None, scale=scale_of(sample))["L"]["stature_m"]
            terms = SA.sensitivity_terms(True)
        SA._CALIBRATION_CACHE.clear()
        self.assertAlmostEqual(fitted / base, 1.05, places=3)
        self.assertEqual(CAL.ALLEZ_HIP_M, 5.0)
        self.assertFalse(terms["allez_hip_m_systematic"].get("fitted", False))

    def test_the_sensitivity_envelope_reports_the_effective_constants_and_any_held_out_error(self):
        path = self.write({"schema": SA.CALIBRATION_SCHEMA, "fit": {"r_all": .77, "allez_hip_m": 5.1},
                           "validation": {"held_out_mae_m": .038, "grouping": "grouped_k_fold_by_athlete"}})
        with patch.dict("os.environ", {SA.CALIBRATION_ENV: str(path)}):
            SA._CALIBRATION_CACHE.clear()
            sensitivity = SA.assumption_sensitivity(1.8, height_free=True)
        SA._CALIBRATION_CACHE.clear()
        self.assertTrue(sensitivity["constants"]["fitted"])
        self.assertEqual(sensitivity["constants"]["r_all"], .77)
        self.assertEqual(sensitivity["held_out_validation"]["held_out_mae_m"], .038)
        self.assertIn("worst_case", sensitivity["combination"])


if __name__ == "__main__":
    unittest.main()
