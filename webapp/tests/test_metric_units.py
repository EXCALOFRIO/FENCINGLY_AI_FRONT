"""Contract tests for physical units in the metric catalog and for how the height is presented.

Synthetic rows only: these check that a metre is a metre, that an estimate is labelled as one, and that a supplied
reference height is never presented as the athlete's height. They do not measure detector accuracy.
"""
import json
import unittest

import numpy as np

from fencingly_v2 import analysis_payloads as AP, analysis_pdf as PDF, stature as SA

LEG_IMG = .30                      # footwork leg length, isotropic fraction of the image height
M_PER_Y = 3.0                      # metres per that unit, from a height-free clip scale
METRIC_UNITS = ("m", "m/s", "deg")


def manifest_row(cid, **overrides):
    row = dict(clip_id=cid, bout_id="b1", tournament_id="t1", year=2020, fotl_name="A", fotr_name="B",
               weapon="foil", gender="female", left_score=1, right_score=0, touch="left", phrase_idx=0)
    row.update(overrides)
    return row


def video_row(cid, *, height_free=True, **overrides):
    row = dict(clip_id=cid, side="L", fencer_name="A", opponent_name="B",
               fw_valid_frac=1., aw_valid_frac=1., an_valid_frac=1.,
               fw_leg_len_img=LEG_IMG, fw_lunge_len=1.3, fw_step_len_fwd=.5, fw_lunge_v_foot=6.,
               fw_g_stance_width=1., fw_g_hip_height=.9, fw_g_bounce=.02,
               fw_g_knee_front=142., fw_g_knee_back=168., fw_g_trunk_lean=11.,
               fw_lunge_knee_front_land=96., fw_lunge_knee_back_land=171., fw_lunge_trunk_land=21.,
               aw_elbow_ang_guard=96., aw_elbow_ang_hit=171., aw_elbow_ang_max=174.,
               aw_fore_ang_guard=-12., aw_fore_ang_hit=4.,
               an_m_per_y=M_PER_Y, an_m_per_x=M_PER_Y * 16 / 9, an_aspect=16 / 9,
               an_scale_source=SA.CLIP_ALLEZ if height_free else "body_gender", an_scale_height_free=height_free,
               an_stature_m=1.77 if height_free else None, an_leg_length_m=.9 if height_free else None,
               an_torso_length_m=.51 if height_free else None,
               an_circular_stature_m=None if height_free else 1.68,
               an_reference_ids=SA.PISTE_REFERENCE_ID if height_free else SA.GENDER_PRIOR_ID)
    row.update(overrides)
    return row


def profile(n=4, *, height_free=True, reference=None, **kwargs):
    man = [manifest_row(f"c{i}", left_score=i + 1) for i in range(n)]
    video = [video_row(f"c{i}", height_free=height_free, **kwargs) for i in range(n)]
    return AP.build_profile_analysis("A", man, video_stats_df=video, min_clips=1, reference_height=reference)


def metric(payload, key):
    return next(m for g in payload["metric_groups"] for m in g["metrics"] if m["key"] == key)


class CatalogUnitTests(unittest.TestCase):
    def test_every_metric_declares_a_unit_a_bilingual_definition_and_a_scale_dependency(self):
        for spec in AP.metric_catalog():
            self.assertTrue(spec["unit"].strip(), spec["key"])
            self.assertEqual(set(spec["definition"]), {"en", "es"}, spec["key"])
            self.assertTrue(spec["definition"]["en"].strip() and spec["definition"]["es"].strip(), spec["key"])
            self.assertIn(spec["scale_dependency"],
                          {"metric_scale_estimate", "body_unit_normalisation_scale_free", "scale_free"}, spec["key"])
            self.assertEqual(spec["scale_dependency"] == "metric_scale_estimate", spec["unit"] in ("m", "m/s"), spec["key"])

    def test_physical_units_are_primary_and_body_unit_variants_are_kept_but_demoted(self):
        catalog = {spec["key"]: spec for spec in AP.metric_catalog()}
        for key in ("an_stature_m", "fw_lunge_len_m", "fw_step_len_fwd_m", "fw_g_stance_width_m", "fw_g_hip_height_m",
                    "fw_g_bounce_m", "fw_lunge_v_foot_ms", "aw_elbow_ang_guard", "fw_g_knee_back"):
            self.assertIn(catalog[key]["unit"], METRIC_UNITS, key)
            self.assertTrue(catalog[key]["primary"], key)
        for key in ("fw_lunge_len", "fw_step_len_fwd", "fw_g_stance_width", "fw_lunge_v_foot", "aw_h_sho_guard"):
            self.assertIn(catalog[key]["unit"], AP.BODY_UNITS, key)
            self.assertFalse(catalog[key]["primary"], key)
        for group in AP.build_profile_analysis("A", [])["metric_groups"]:
            flags = [m["primary"] for m in group["metrics"]]
            self.assertEqual(flags, sorted(flags, key=lambda value: not value), group["id"])

    def test_angles_are_degrees_and_carry_no_metric_scale_dependency(self):
        angles = [spec for spec in AP.metric_catalog() if spec["unit"] == "deg"]
        self.assertTrue({"aw_elbow_ang_guard", "aw_elbow_ang_hit", "aw_elbow_ang_max",
                         "aw_fore_ang_guard", "aw_fore_ang_hit"} <= {spec["key"] for spec in angles})
        for spec in angles:
            self.assertEqual(spec["scale_dependency"], "scale_free", spec["key"])
        payload = profile(height_free=False)
        for key, expected in (("aw_elbow_ang_guard", 96.), ("aw_elbow_ang_max", 174.), ("fw_g_knee_back", 168.),
                              ("fw_lunge_trunk_land", 21.), ("aw_fore_ang_guard", -12.)):
            item = metric(payload, key)
            self.assertEqual((item["value"], item["unit"], item["status"]), (expected, "deg", "estimated"), key)
            self.assertIsNone(item["scale_provenance"], key)


class MetreConversionTests(unittest.TestCase):
    def test_leg_length_values_become_metres_with_the_clip_leg_length_and_scale(self):
        payload = profile()
        for key, source in (("fw_lunge_len_m", 1.3), ("fw_step_len_fwd_m", .5), ("fw_g_stance_width_m", 1.),
                            ("fw_g_hip_height_m", .9), ("fw_g_bounce_m", .02)):
            item = metric(payload, key)
            self.assertAlmostEqual(item["value"], source * LEG_IMG * M_PER_Y, places=9, msg=key)
            self.assertEqual(item["unit"], "m", key)
            self.assertEqual(item["status"], "estimated", key)
        speed = metric(payload, "fw_lunge_v_foot_ms")
        self.assertAlmostEqual(speed["value"], 6. * LEG_IMG * M_PER_Y, places=9)
        self.assertEqual(speed["unit"], "m/s")
        # The dimensionless originals survive untouched next to them.
        self.assertEqual(metric(payload, "fw_lunge_len")["value"], 1.3)
        self.assertEqual(metric(payload, "fw_lunge_len")["unit"], "leg_length")

    def test_a_missing_scale_or_leg_length_leaves_a_gap_not_a_zero(self):
        for override in ({"an_m_per_y": None}, {"fw_leg_len_img": None}, {"an_m_per_y": 0.}):
            payload = profile(**override)
            item = metric(payload, "fw_lunge_len_m")
            self.assertIsNone(item["value"], override)
            self.assertEqual(item["n"], 0, override)
            self.assertEqual(metric(payload, "fw_lunge_len")["value"], 1.3, override)
        self.assertIsNone(metric(profile(), "lunge_length")["value"])          # still gated on a real metre source

    def test_metre_metrics_carry_their_scale_provenance_and_between_clip_dispersion(self):
        payload = profile(n=5)
        item = metric(payload, "fw_lunge_len_m")
        self.assertEqual(item["scale_provenance"]["status"], "height_free_piste_geometry")
        self.assertTrue(item["scale_provenance"]["height_free"])
        self.assertEqual(item["scale_provenance"]["clips_height_free"], 5)
        self.assertEqual(item["provenance"]["scale_status"], "unverified")
        self.assertIn("not_accuracy_or_CI", item["dispersion"]["kind"])
        self.assertIsNone(item["interval"])
        conditioned = metric(profile(n=5, height_free=False), "fw_lunge_len_m")
        self.assertEqual(conditioned["scale_provenance"]["status"], "conditional_on_assumed_stature")
        self.assertFalse(conditioned["scale_provenance"]["height_free"])

    def test_dispersion_is_absent_below_three_clips_and_never_becomes_an_interval(self):
        payload = profile(n=2)
        self.assertIsNone(metric(payload, "fw_lunge_len_m")["dispersion"])
        varied = AP.build_profile_analysis(
            "A", [manifest_row(f"c{i}", left_score=i + 1) for i in range(4)],
            video_stats_df=[video_row(f"c{i}", fw_lunge_len=value) for i, value in enumerate((1.1, 1.2, 1.3, 1.4))],
            min_clips=1)
        dispersion = metric(varied, "fw_lunge_len_m")["dispersion"]
        self.assertEqual(dispersion["n"], 4)
        self.assertGreater(dispersion["p75"], dispersion["p25"])
        self.assertGreater(dispersion["log_mad"], 0)
        self.assertIsNone(metric(varied, "fw_lunge_len_m")["interval"])


class StaturePresentationTests(unittest.TestCase):
    reference = {"name": "A", "height_m": 1.77, "source_kind": "user_provided", "independently_verified_here": False}

    def test_the_reported_height_is_the_algorithm_estimate_with_unit_n_and_dispersion(self):
        payload = profile(n=5, reference=self.reference)
        block = payload["stature"]
        self.assertEqual(block["schema"], "fencingly.stature.v1")
        self.assertAlmostEqual(block["value"], 1.77, places=6)
        self.assertEqual((block["unit"], block["n"], block["value_kind"]), ("m", 5, "estimated"))
        self.assertEqual(block["status"], "conditional_height_free_piste_geometry")
        self.assertEqual(block["reference_ids"], [SA.PISTE_REFERENCE_ID])
        self.assertIn("not_CI", block["uncertainty"]["kind"])
        self.assertEqual(len(block["uncertainty"]["assumption_sensitivity"]["bounds"]), 2)
        self.assertAlmostEqual(block["leg_length_m"]["value"], .9, places=6)
        self.assertAlmostEqual(block["torso_length_m"]["value"], .51, places=6)
        self.assertEqual(block["clip_coverage"]["clips_height_free"], 5)

    def test_segment_lengths_stay_available_in_metres_when_the_stature_itself_cannot_be_reported(self):
        payload = profile(n=5, height_free=False, reference=self.reference,
                          an_leg_length_m=.88, an_torso_length_m=.5)
        block = payload["stature"]
        self.assertIsNone(block["value"])
        self.assertAlmostEqual(block["leg_length_m"]["value"], .88, places=6)
        self.assertEqual(block["leg_length_m"]["status"], "conditional_on_assumed_stature")
        self.assertEqual(metric(payload, "an_leg_length_m")["unit"], "m")
        self.assertAlmostEqual(metric(payload, "an_leg_length_m")["value"], .88, places=6)
        self.assertIsNone(metric(payload, "an_stature_m")["value"])
        self.assertEqual(metric(payload, "an_leg_length_m")["scale_provenance"]["status"],
                         "conditional_on_assumed_stature")

    def test_a_user_provided_reference_is_provenance_and_never_the_reported_height(self):
        payload = profile(n=5, height_free=False, reference=self.reference)
        block = payload["stature"]
        self.assertIsNone(block["value"])
        self.assertEqual(block["reason"], "no_height_free_scale_support")
        self.assertNotEqual(block["value"], self.reference["height_m"])
        self.assertEqual(block["reference"]["presentation"], "provenance_diagnostic_not_the_athlete_height")
        self.assertFalse(block["reference"]["used_to_validate_own_estimate"])
        self.assertEqual(payload["reference_height"]["presentation"], "provenance_diagnostic_not_the_athlete_height")
        codes = {w["code"] for w in payload["warnings"]}
        self.assertIn("reference_height_is_not_the_athlete_height", codes)
        self.assertIn("stature_unavailable", codes)
        for warning in payload["warnings"]:
            self.assertEqual(set(warning["message"]), {"en", "es"})

    def test_the_circular_diagnostic_is_kept_visible_and_refuses_to_validate_itself(self):
        payload = profile(n=5, height_free=False, reference=self.reference)
        circular = payload["stature"]["circular_check"]
        self.assertAlmostEqual(circular["value"], 1.68, places=6)
        self.assertEqual(circular["meaning"], "reproduces_the_assumed_stature_not_a_measurement")
        self.assertEqual(circular["reference_comparison"]["status"], "consistency_only_unverified_reference")
        reused = profile(n=5, height_free=False, reference=self.reference,
                         an_reference_ids="reference_heights:A")["stature"]["circular_check"]
        self.assertEqual(reused["reference_comparison"]["status"], "reference_reused_for_calibration_not_validation")

    def test_scoped_payloads_and_json_serialization_keep_the_stature_contract(self):
        payload = profile(n=5, reference=self.reference)
        self.assertTrue(all(scope["stature"]["schema"] == "fencingly.stature.v1" for scope in payload["by_scope"]))
        loaded = json.loads(json.dumps(payload, allow_nan=False))
        self.assertAlmostEqual(loaded["stature"]["value"], 1.77, places=6)
        self.assertIsNone(AP.build_profile_analysis("A", [])["stature"]["value"])


class RendererTests(unittest.TestCase):
    def test_pdf_marks_estimates_and_renders_the_new_units(self):
        self.assertEqual(PDF._metric_value({"value": 1.24, "unit": "m", "status": "estimated"}), "~ 1,24 m")
        self.assertEqual(PDF._metric_value({"value": 5.4, "unit": "m/s", "status": "estimated"}), "~ 5,4 m/s")
        self.assertEqual(PDF._metric_value({"value": 171., "unit": "deg", "status": "estimated"}), "~ 171 °")
        self.assertEqual(PDF._metric_value({"value": .971, "unit": "leg_length", "status": "estimated"}), "~ 0,971 L pierna")
        self.assertTrue(PDF._estimated({"status": "conditional_height_free_piste_geometry"}))

    def test_pdf_reports_the_estimated_stature_and_never_a_supplied_height(self):
        available = PDF._stature_text(profile(n=5, reference=StaturePresentationTests.reference))
        self.assertIn("~ 1,77 m", available)
        self.assertIn("Estatura estimada", available)
        self.assertIn("ni una altura aportada por el usuario", available)
        missing = PDF._stature_text(profile(n=5, height_free=False, reference=StaturePresentationTests.reference))
        self.assertIn("n/d", missing)
        self.assertNotIn("1,77", missing)
        self.assertEqual(PDF._stature_text({}).startswith("Estatura estimada"), True)


class ArtifactUnitTests(unittest.TestCase):
    def test_the_producer_publishes_the_new_columns_units_and_the_stature_policy(self):
        from fencingly_v2 import measurement_artifacts as MA
        producer = MA.measurement_producer()
        columns = producer["units"]["columns"]
        for key in ("an_stature_m", "an_leg_length_m", "fw_lunge_len_m_est", "fw_lunge_v_foot_ms", "aw_elbow_ang_guard"):
            self.assertIn(key, columns, key)
        self.assertEqual(columns["an_stature_m"]["unit"], "m")
        self.assertEqual(columns["fw_lunge_v_foot_ms"]["unit"], "m/s")
        self.assertEqual(columns["aw_elbow_ang_guard"]["unit"], "deg")
        self.assertIn("stature.py", producer["source_ast_sha256"])
        self.assertIn("body_unit_to_metres", producer["units"])
        self.assertIn("height_free", producer["policy"]["stature"])
        self.assertIs(producer["policy"]["independent_accuracy_validated"], False)
        self.assertEqual(producer["runtime_parameters"]["calibration"]["ALLEZ_HIP_M"], 5.0)
        self.assertIn("r_all_interindividual", producer["runtime_parameters"]["stature"]["SENSITIVITY"])


if __name__ == "__main__":
    unittest.main()
