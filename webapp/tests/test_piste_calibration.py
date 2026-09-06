"""Piste calibration: rule constants, synthetic recovery, and the refusals that matter."""
import unittest

import cv2
import numpy as np

from fencingly_v2 import piste_calibration as P

cv2.setNumThreads(1)

PISTE_HALF_W = 0.75          # combat area half width, t.18.1
BORDER_W = 0.25              # conductive safety border, excluded from the piste by t.18.3


def yawed(matrix, yaw_deg):
    """Rotate the ground plane under the camera: the piste edges then converge in view."""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return matrix @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def ground_homography(*, distance=11.0, height=4.5, focal=1800.0, size=(1280, 720)):
    """Image <- ground homography of a synthetic broadcast camera aimed at the piste centre.

    World: X along the piste, Y across it, Z up. Camera at (0, -distance, height).
    Defaults give a piste about 85 px tall and a 4 m on-guard span about 600 px
    wide at 720p, which is what the real broadcast frames in this study look like.
    """
    width, hgt = size
    cx, cy = width / 2.0, hgt / 2.0
    span = float(np.hypot(distance, height))
    matrix = np.array([
        [focal, cx * distance / span, cx * span],
        [0.0, -focal * height / span + cy * distance / span, cy * span],
        [0.0, distance / span, span],
    ])
    return matrix / matrix[2, 2]


def render_piste(matrix, *, size=(1280, 720), marks=(-7.0, -2.0, 0.0, 2.0, 7.0), line_w=0.03,
                 dash=0.14, noise=2.0, seed=0):
    """Render a rule-compliant piste: solid marks, a BROKEN centre line (t.19.1), borders, floor."""
    width, hgt = size
    ys, xs = np.mgrid[0:hgt, 0:width]
    pix = np.stack((xs, ys, np.ones_like(xs)), -1).reshape(-1, 3).astype(float)
    world = pix @ np.linalg.inv(matrix).T
    behind = world[:, 2] <= 1e-9
    world[:, 2] = np.where(behind, 1.0, world[:, 2])
    gx = (world[:, 0] / world[:, 2]).reshape(hgt, width)
    gy = (world[:, 1] / world[:, 2]).reshape(hgt, width)
    behind = behind.reshape(hgt, width)
    img = np.full((hgt, width), 70.0)                                  # floor
    on_piste = (np.abs(gy) <= PISTE_HALF_W) & (np.abs(gx) <= 9.0) & ~behind
    border = (np.abs(gy) > PISTE_HALF_W) & (np.abs(gy) <= PISTE_HALF_W + BORDER_W) & (np.abs(gx) <= 9.0) & ~behind
    img[on_piste] = 120.0
    img[border] = 185.0
    for m in marks:
        hit = on_piste & (np.abs(gx - m) <= line_w / 2)
        if m == 0.0:
            hit &= (np.floor((gy + PISTE_HALF_W) / dash).astype(int) % 2 == 0)
        img[hit] = 205.0
    rng = np.random.default_rng(seed)
    img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_GRAY2BGR)


def true_scale_at(matrix, point, *, width, delta=8.0):
    """Analytic metres per image-width-fraction along the piste at an image point."""
    inv = np.linalg.inv(matrix)
    probes = np.array([[point[0] - delta, point[1], 1.0], [point[0] + delta, point[1], 1.0]])
    w = probes @ inv.T
    w = w[:, :2] / w[:, 2:3]
    return abs(w[1, 0] - w[0, 0]) / (2 * delta) * width


class GeometryConstantTests(unittest.TestCase):
    def test_rule_numbers_match_the_cited_fie_articles(self):
        g = P.FIE_PISTE_GEOMETRY
        self.assertEqual((g["length_m"], g["combat_width_m"]), (14.0, 1.50))
        self.assertEqual((g["on_guard_line_m"], g["rear_limit_line_m"]), (2.0, 7.0))
        self.assertEqual(g["length_tolerance_m"], 0.04)
        self.assertEqual(P.ON_GUARD_SEPARATION_M, 4.0)
        self.assertIn("t.19", g["clauses"])
        self.assertIn("broken line", g["clauses"]["t.19"])
        self.assertTrue(g["source"]["url"].startswith("https://static.fie.org/"))

    def test_five_metre_zone_is_not_an_anchor_because_no_line_is_required_there(self):
        # t.19.4 asks for a colour distinction, not a painted line: anchoring there
        # would fail on rule-compliant pistes.
        self.assertNotIn(5.0, P.RULE_POSITIONS_M)
        self.assertNotIn(-5.0, P.RULE_POSITIONS_M)
        self.assertEqual(P.FIE_PISTE_GEOMETRY["warning_zone_start_m"], 5.0)

    def test_width_is_documented_as_unusable_as_a_ruler(self):
        joined = " ".join(P.FIE_PISTE_GEOMETRY["notes"]).lower()
        self.assertIn("never used as a ruler", joined)
        self.assertIn("run-back", joined)


class SyntheticRecoveryTests(unittest.TestCase):
    def test_recovers_scale_and_marks_on_a_rendered_rule_compliant_piste(self):
        matrix = ground_homography()
        frame = render_piste(matrix)
        origin = matrix @ np.array([0.0, 0.0, 1.0])
        feet_row = float(origin[1] / origin[2])
        res = P.calibrate_frame(frame, camera_id="synthetic", feet_rows=[feet_row])
        self.assertEqual(res["status"], "calibrated", res.get("reason"))
        self.assertIn(0.0, res["mapping"]["marks_m"])
        self.assertIn(2.0, res["mapping"]["marks_m"])
        self.assertIn(-2.0, res["mapping"]["marks_m"])
        hull = np.asarray(res["mapping"]["image_hull"], float).mean(0)
        expected = true_scale_at(matrix, hull, width=frame.shape[1])
        self.assertLess(abs(res["scale"].value / expected - 1.0), 0.05)
        self.assertEqual(res["scale"].unit, "m/image_width_fraction")
        self.assertEqual(res["mapping"]["unit"], ["m", "width_fraction"])
        self.assertTrue(all("fie_t19" in r for r in res["mapping"]["reference_ids"]))

    def test_recovers_scale_when_the_camera_is_off_axis_and_the_edges_converge(self):
        # The side-on case is the easy one. With yaw the piste edges meet at a finite
        # vanishing point, which is exactly the case the affine rectification exists for.
        matrix = yawed(ground_homography(distance=12.0, height=4.0, focal=1500.0), 9.0)
        frame = render_piste(matrix)
        origin = matrix @ np.array([0.0, 0.0, 1.0])
        res = P.calibrate_frame(frame, camera_id="synthetic-yaw",
                                feet_rows=[float(origin[1] / origin[2])])
        self.assertEqual(res["status"], "calibrated", res.get("reason"))
        hull = np.asarray(res["mapping"]["image_hull"], float).mean(0)
        expected = true_scale_at(matrix, hull, width=frame.shape[1])
        self.assertLess(abs(res["scale"].value / expected - 1.0), 0.06)

    def test_marks_only_at_the_centre_cannot_be_identified(self):
        matrix = ground_homography()
        frame = render_piste(matrix, marks=(0.0,))
        origin = matrix @ np.array([0.0, 0.0, 1.0])
        res = P.calibrate_frame(frame, camera_id="synthetic-centre-only",
                                feet_rows=[float(origin[1] / origin[2])])
        self.assertEqual(res["status"], "abstain")
        self.assertIsNone(res["scale"])

    def test_vanishing_line_survives_when_the_marks_cannot_be_identified(self):
        # Two on-guard lines and no centre: t.19 identity is unavailable, so there is
        # no metric scale, but the ground vanishing line -- and therefore the depth
        # correction -- is still recoverable. This is the partial-result tier.
        matrix = ground_homography()
        origin = matrix @ np.array([0.0, 0.0, 1.0])
        frame = render_piste(matrix, marks=(-2.0, 2.0))
        res = P.calibrate_frame(frame, camera_id="synthetic-partial",
                                feet_rows=[float(origin[1] / origin[2])])
        self.assertEqual(res["status"], "abstain")
        self.assertIsNone(res["scale"])
        self.assertEqual(res["vanishing"]["status"], "measured")
        self.assertFalse(res["vanishing"]["assumes_zero_camera_roll"])
        line = np.asarray(res["vanishing"]["vanishing_line"], float)
        truth = np.linalg.inv(matrix).T @ np.array([0.0, 0.0, 1.0])
        truth = truth / np.linalg.norm(truth[:2])
        line = line / np.linalg.norm(line[:2])
        for probe in ([200.0, 400.0], [1000.0, 500.0]):
            q = np.array([*probe, 1.0])
            self.assertLess(abs(abs(line @ q) - abs(truth @ q)), 0.06 * abs(truth @ q) + 12.0)

    def test_a_horizon_is_refused_rather_than_invented_when_it_is_unobservable(self):
        # Side-on camera: the piste edges are parallel in the image, so their meet is
        # at infinity and fixes the horizon's direction but not its height. With only
        # one transverse mark there is no second vanishing point either.
        matrix = ground_homography()
        origin = matrix @ np.array([0.0, 0.0, 1.0])
        frame = render_piste(matrix, marks=(0.0,))
        res = P.calibrate_frame(frame, camera_id="synthetic-degenerate",
                                feet_rows=[float(origin[1] / origin[2])])
        self.assertEqual(res["vanishing"]["status"], "unavailable")
        self.assertIsNone(res["vanishing"].get("vanishing_line"))


class IdentificationRefusalTests(unittest.TestCase):
    @staticmethod
    def mark(x, *, broken=False, score=30.0, coverage=None):
        return {"x_rect": float(x), "coverage": coverage if coverage is not None else (0.5 if broken else 0.95),
                "runs": 5 if broken else 1, "score": score, "polarity": "bright",
                "solid": not broken, "broken": broken, "slope": 0.0}

    def test_two_marks_are_never_enough(self):
        out = P.identify_marks([self.mark(300), self.mark(600, broken=True)])
        self.assertEqual(out["status"], "abstain")
        self.assertEqual(out["reason"], "fewer_than_three_transverse_marks")

    def test_symmetric_triplet_with_a_broken_centre_is_identified(self):
        out = P.identify_marks([self.mark(300), self.mark(600, broken=True), self.mark(900)])
        self.assertEqual(out["status"], "identified")
        self.assertAlmostEqual(out["px_per_m_rect"], 150.0, places=6)
        self.assertEqual(out["assignment"][300.0], -2.0)
        self.assertEqual(out["assignment"][900.0], 2.0)
        self.assertTrue(out["broken_centre"])

    def test_a_solid_centre_alone_is_not_rule_identity(self):
        out = P.identify_marks([self.mark(300), self.mark(600), self.mark(900)])
        self.assertEqual(out["status"], "abstain")
        self.assertIn("identity_evidence", out["reason"])

    def test_a_solid_centre_is_accepted_when_a_rear_limit_line_corroborates(self):
        # -7 m must land where the +-2 m spacing predicts: an independent check, not a guess.
        marks = [self.mark(100), self.mark(600), self.mark(800), self.mark(1000)]
        out = P.identify_marks(marks, rect_width=1200)
        self.assertEqual(out["status"], "identified")
        self.assertEqual(out["assignment"][100.0], -7.0)
        self.assertEqual(out["n_fitted_marks"], 4)
        self.assertIn("overdetermined_fit_4_marks", out["identity_evidence"])
        self.assertLess(out["residual_m"], 1e-6)

    def test_an_asymmetric_triplet_is_refused(self):
        # 300/600/1000 is 12% asymmetric: the single testable residual of a
        # three-mark fit is 0.23 m on the ground, far outside the tolerance.
        out = P.identify_marks([self.mark(300), self.mark(600, broken=True), self.mark(1000)])
        self.assertEqual(out["status"], "abstain")

    def test_a_one_sided_fit_against_a_rear_limit_line_is_allowed(self):
        # centre, -2 m and -7 m with the far on-guard line out of frame: still a
        # testable fit (three marks, two parameters), so it need not abstain.
        out = P.identify_marks([self.mark(100), self.mark(600), self.mark(800, broken=True)],
                               rect_width=1200)
        self.assertEqual(out["status"], "identified")
        self.assertEqual(out["assignment"], {100.0: -7.0, 600.0: -2.0, 800.0: 0.0})

    def test_a_strong_off_rule_mark_forces_abstention(self):
        marks = [self.mark(300), self.mark(600, broken=True), self.mark(900), self.mark(745)]
        out = P.identify_marks(marks)
        self.assertEqual(out["status"], "abstain")
        self.assertTrue(out["reason"].startswith("unexplained_strong"))

    def test_weak_clutter_is_tolerated_but_recorded(self):
        marks = [self.mark(300), self.mark(600, broken=True), self.mark(900),
                 self.mark(745, score=2.0, coverage=0.7)]
        out = P.identify_marks(marks)
        self.assertEqual(out["status"], "identified")
        self.assertEqual(out["unexplained_weak"], 1)

    def test_a_hypothesis_implying_an_illegally_long_piste_is_rejected(self):
        # 30 rectified px per metre over 1200 px would be a 40 m piste: t.18.2 says 14 m.
        marks = [self.mark(570), self.mark(600, broken=True), self.mark(630)]
        out = P.identify_marks(marks, rect_width=1200)
        self.assertEqual(out["status"], "abstain")


class GroundMapContractTests(unittest.TestCase):
    def test_unidentified_marks_never_reach_fit_ground_map(self):
        out = P.ground_map_from_marks({"status": "abstain", "reason": "ambiguous"}, np.eye(3),
                                      camera_id="c", source="s", rect_shape=(160, 1200))
        self.assertIsNone(out["matrix"])
        self.assertEqual(out["status"], "not_identifiable")
        self.assertEqual(out["uncertainty"]["kind"], "unavailable_without_identified_ground_anchors")

    def test_anchor_ids_are_distinct_and_name_the_rule_article(self):
        identity = {"status": "identified", "assignment": {200.0: -2.0, 600.0: 0.0, 1000.0: 2.0}}
        out = P.ground_map_from_marks(identity, np.eye(3), camera_id="cam", source="src",
                                      rect_shape=(160, 1200))
        self.assertIsNotNone(out["matrix"])
        self.assertEqual(len(set(out["reference_ids"])), 6)
        self.assertTrue(any("on_guard" in r for r in out["reference_ids"]))
        self.assertTrue(any("centre_line" in r for r in out["reference_ids"]))
        self.assertEqual(out["unit"], ["m", "width_fraction"])

    def test_scale_is_unavailable_without_a_mapping(self):
        est = P.longitudinal_scale({"matrix": None, "source": "s", "reason": "x", "denominator": 4,
                                    "reference_ids": ()}, (1280, 720))
        self.assertIsNone(est.value)
        self.assertEqual(est.status, "insufficient_support")


class DepthCorrectionTests(unittest.TestCase):
    def test_depth_factor_refuses_without_a_vanishing_line(self):
        out = P.ground_depth_factor(np.array([[10.0, 20.0]]), {"vanishing_line": None},
                                    image_size=(1280, 720))
        self.assertEqual(out["status"], "not_identifiable")
        self.assertFalse(out["valid"].any())

    def test_depth_factor_is_relative_and_grows_away_from_the_horizon(self):
        vanishing = {"vanishing_line": [0.0, 1.0, -100.0], "assumes_zero_camera_roll": True,
                     "source": "test"}
        pts = np.array([[640.0, 360.0], [640.0, 700.0], [640.0, 200.0]])
        out = P.ground_depth_factor(pts, vanishing, image_size=(1280, 720))
        self.assertEqual(out["n"], 3)
        self.assertAlmostEqual(out["values"][0], 1.0, places=6)      # normalised at the image centre
        self.assertLess(out["values"][1], out["values"][0])          # nearer camera: fewer metres per px
        self.assertGreater(out["values"][2], out["values"][0])
        self.assertIn("never_a_metric_scale", out["uncertainty"]["kind"])


if __name__ == "__main__":
    unittest.main()
