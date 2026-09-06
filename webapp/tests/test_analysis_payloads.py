"""Synthetic contract tests; these do not measure detector accuracy."""
import copy
import io
import json
from pathlib import Path
import tokenize
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from fencingly_v2 import analysis_payloads as AP
from fencingly_v2 import dataset as D, sample_time as ST


def synthetic_sample(n=91, fps=30.0, size=(1920, 1080)):
    """Explicitly synthetic COCO points with known image-space orientation."""
    p = np.empty((n, 2, 17, 3), np.float32)
    p[..., 2] = .95
    for i, facing in enumerate((1, -1)):
        x = (.25 if i == 0 else .75) + facing * np.arange(n) / fps * .02
        p[:, i, :, 0] = x[:, None]
        p[:, i, :, 1] = .5
        p[:, i, :5, 1] = .20
        p[:, i, [5, 6], 1] = .35
        p[:, i, [7, 8], 1] = .4
        p[:, i, [9, 10], 1] = .4
        p[:, i, [11, 12], 1] = .6
        p[:, i, [13, 14], 1] = .75
        p[:, i, [15, 16], 1] = .9
        p[:, i, 9, 0] += facing * .05
        p[:, i, 10, 0] += facing * .13
        p[:, i, 15, 0] += facing * .05
        p[:, i, 16, 0] -= facing * .05
    t = 2 + np.arange(n) / fps
    touch = min(n - 1, int(round(2 * fps)))
    lights = np.zeros((n, 4), np.float32)
    lights[touch:, 0] = 1
    return dict(poses=p, lights=lights, source=np.zeros((n, 2), np.uint8),
                light_observed=np.ones((n, 4), bool), time_s=t,
                pan=np.linspace(0, .15, n, dtype=np.float32), dup=np.zeros(n, bool),
                meta=dict(clip_id="synthetic-motion", fps=fps, size=list(size),
                          temporal_version=ST.TEMPORAL_VERSION, time_source="synthetic_timestamps",
                          time_origin="clip_start", t_touch_s=float(t[touch]),
                          pose_coordinate_space="image_normalized", light_channels_source="synthetic_overlay"))


def manifest_row(cid="c1", bout="exact|round=1", **overrides):
    row = dict(clip_id=cid, bout_id=bout, tournament_id="synthetic-2020", year=2020,
               fotl_name="A", fotr_name="B", weapon="foil", gender="female",
               left_score=1, right_score=0, touch="left", phrase_idx=0)
    row.update(overrides)
    return row


def stats_row(cid="c1", name="A", side="L", **overrides):
    row = dict(clip_id=cid, fencer_name=name, opponent_name="B" if name == "A" else "A",
               side=side, weapon="foil", gender="female", bout_format="unknown",
               statistics_scope="observed_segment", dist_prep_m=2., arm_ext_touch=1.1,
               action_type="ataque (fondo)", scored=True, scale_method="body_gender",
               valid_frac=1., timing_eligible=True)
    row.update(overrides)
    return row


def metric(payload, key):
    return next(m for g in payload["metric_groups"] for m in g["metrics"] if m["key"] == key)


def series(payload, key):
    return next(s for s in payload["series"] if s["key"] == key)


class ProfilePayloadTests(unittest.TestCase):
    def test_empty_schema_stable_localized_slots_and_strict_json(self):
        p = AP.build_profile_analysis("A", [])
        self.assertEqual(p["schema"], "fencingly.analysis.v1")
        self.assertEqual(p["coverage"]["registered_clips"], 0)
        self.assertEqual({g["id"] for g in p["metric_groups"]}, {"anthropometry", "footwork", "hand", "distance", "speed"})
        for g in p["metric_groups"]:
            for m in g["metrics"]:
                self.assertEqual(set(m["definition"]), {"en", "es"})
                self.assertIsNone(m["value"])
                self.assertEqual(m["n"], 0)
                self.assertIsNone(m["reference_value"])
                self.assertIsNone(m["percentile"])
                self.assertEqual(m["reference_n"], 0)
                self.assertTrue(m["reason"])
        json.dumps(p, allow_nan=False)

    def test_unique_counts_do_not_make_small_sample_eligible(self):
        man = [manifest_row(), manifest_row()]
        rows = [stats_row()] * 40
        p = AP.build_profile_analysis("A", man, rows, min_clips=30)
        self.assertEqual(p["coverage"]["registered_clips"], 1)
        self.assertEqual(p["coverage"]["processed_clips"], 1)
        m = metric(p, "cs_dist_prep_m")
        self.assertEqual(m["n"], 1)
        self.assertEqual(m["value"], 2.)
        self.assertEqual(m["status"], "estimated")
        self.assertFalse(m["profile_eligible"])
        self.assertIsNone(m["reference_value"])

    def test_conflicting_duplicates_do_not_choose_first_measurement(self):
        p = AP.build_profile_analysis("A", [manifest_row()], [stats_row(), stats_row(dist_prep_m=9)])
        self.assertIsNone(metric(p, "cs_dist_prep_m")["value"])
        self.assertEqual(metric(p, "cs_dist_prep_m")["n"], 0)

    def test_missing_is_not_zero_and_string_unknown_not_defeat(self):
        man = [manifest_row(touch="unknown")]
        p = AP.build_profile_analysis("A", man, [stats_row(dist_prep_m=np.nan, scored="False")])
        self.assertIsNone(metric(p, "cs_dist_prep_m")["value"])
        self.assertEqual(sum(a["unknown_count"] for a in p["actions"]), 1)
        self.assertEqual(sum(a["against_count"] for a in p["actions"]), 0)
        self.assertEqual(p["outcomes"]["unknown"], 1)
        self.assertEqual(p["outcomes"]["lost"], 0)
        json.dumps(p, allow_nan=False)

    def test_exact_bout_filters_do_not_merge_same_pair(self):
        man = [manifest_row(), manifest_row("c2", "exact|round=2", left_score=2),
               manifest_row("c3", "exact|round=3", tournament_id="other")]
        p = AP.build_profile_analysis("A", man, [stats_row(), stats_row("c2", dist_prep_m=4)],
                                      filters={"bout_id": "exact|round=2"})
        self.assertEqual([b["id"] for b in p["bouts"]], ["exact|round=2"])
        self.assertEqual(p["coverage"]["registered_clips"], 1)
        self.assertEqual(metric(p, "cs_dist_prep_m")["value"], 4)
        self.assertEqual(p["filters"]["bout_id"], "exact|round=2")

    def test_mixed_scopes_are_not_a_reference_or_aggregate(self):
        man = [manifest_row(), manifest_row("c2", "epee-bout", weapon="epee")]
        p = AP.build_profile_analysis("A", man, [stats_row(), stats_row("c2", weapon="epee", dist_prep_m=10)])
        self.assertIsNone(metric(p, "cs_dist_prep_m")["value"])
        self.assertEqual(metric(p, "cs_dist_prep_m")["reason"], "mixed_scopes")
        self.assertEqual(len(p["by_scope"]), 2)
        self.assertTrue(all(metric(s, "cs_dist_prep_m")["reference_value"] is None for s in p["by_scope"]))

    def test_full_coach_catalog_keeps_native_leg_units_and_fraction_values(self):
        vs = [dict(stats_row(), fw_lunge_len=1.3, fw_main_action="paso_fondo", fw_valid_frac=1.)]
        p = AP.build_profile_analysis("A", [manifest_row()], video_stats_df=vs)
        self.assertEqual(metric(p, "fw_lunge_len")["unit"], "leg_length")
        self.assertEqual(metric(p, "fw_lunge_len")["value"], 1.3)
        self.assertEqual(metric(p, "fw_is_paso_fondo")["unit"], "fraction")
        self.assertEqual(metric(p, "fw_is_paso_fondo")["value"], 1.)
        self.assertIsNone(metric(p, "lunge_length")["value"])

    def test_metric_errors_and_explicit_measurement_reasons_are_respected(self):
        rows = [stats_row(dist_touch_m=4., distance_reason="pose_not_observed", valid_frac=0.)]
        p = AP.build_profile_analysis("A", [manifest_row()], rows)
        self.assertIsNone(metric(p, "cs_dist_touch_m")["value"])
        self.assertIsNone(metric(p, "cs_dist_prep_m")["value"])

    def test_actions_against_use_opponent_action_not_own(self):
        man = [manifest_row(touch="right", left_score=0, right_score=1)]
        rows = [stats_row(action_type="avance"), stats_row(name="B", side="R", action_type="parada-respuesta")]
        p = AP.build_profile_analysis("A", man, rows)
        self.assertEqual(next(a for a in p["actions"] if a["key"] == "parry_riposte")["against_count"], 1)
        self.assertFalse(any(a["against_count"] for a in p["actions"] if a["key"] == "advance"))

    def test_stats_not_in_manifest_or_wrong_side_do_not_enter_population(self):
        rows = [stats_row(side="R"), stats_row("orphan")]
        p = AP.build_profile_analysis("A", [manifest_row()], rows)
        self.assertEqual(p["coverage"]["processed_clips"], 0)
        self.assertIsNone(metric(p, "cs_dist_prep_m")["value"])

    def test_pure_and_strict_json_nested_provenance(self):
        man, stats = pd.DataFrame([manifest_row()]), pd.DataFrame([stats_row()])
        before, before_stats = man.copy(deep=True), stats.copy(deep=True)
        p = AP.build_profile_analysis("A", man, stats, provenance={"test": np.array([np.nan, np.inf, 1])})
        pd.testing.assert_frame_equal(man, before)
        pd.testing.assert_frame_equal(stats, before_stats)
        self.assertEqual(p["provenance"]["test"], [None, None, 1.])
        json.dumps(p, allow_nan=False)


class BoutPayloadTests(unittest.TestCase):
    def test_unknown_format_terminal_number_is_not_whole_bout_win(self):
        man = [manifest_row(left_score=15, right_score=10)]
        p = AP.build_bout_analysis("exact|round=1", "A", man)
        self.assertFalse(p["complete"])
        self.assertFalse(p["outcome_known"])
        self.assertIsNone(p["result"])
        self.assertEqual(p["video_coverage"], "fragments")
        self.assertEqual(p["axis"], "observed_event_index")
        self.assertFalse(any("t" in v for v in p["score_points"]))

    def test_validated_format_limit_and_right_side_projection(self):
        man = [manifest_row(left_score=3, right_score=5, touch="right", bout_format="individual_5")]
        p = AP.build_bout_analysis("exact|round=1", "B", man)
        self.assertTrue(p["complete"])
        self.assertTrue(p["outcome_known"])
        self.assertEqual(p["result"], "won")
        self.assertEqual(p["end_for"], 5)
        self.assertEqual(p["end_against"], 3)
        self.assertEqual(p["video_coverage"], "fragments")

    def test_double_gap_and_unknown_do_not_expand_into_ordered_touches(self):
        man = [manifest_row(weapon="epee", bout_format="individual_5"),
               manifest_row("c2", weapon="epee", bout_format="individual_5", left_score=2, right_score=1, touch="double"),
               manifest_row("c3", weapon="epee", bout_format="individual_5", left_score=4, right_score=3, touch=None)]
        p = AP.build_bout_analysis("exact|round=1", "A", man)
        kinds = [x["kind"] for x in p["score_points"]]
        self.assertEqual(kinds.count("double"), 1)
        self.assertEqual(kinds.count("gap"), 1)
        gap = next(x for x in p["score_points"] if x["kind"] == "gap")
        self.assertFalse(gap["known"])
        self.assertFalse(gap["connect_previous"])
        self.assertEqual(len(p["clips"]), 3)

    def test_duplicate_score_has_one_event_with_multiple_clip_ids(self):
        man = [manifest_row(bout_format="individual_5"), manifest_row("dup", bout_format="individual_5")]
        p = AP.build_bout_analysis("exact|round=1", "A", man)
        scored = [v for v in p["score_points"] if v["kind"] == "single"]
        self.assertEqual(len(scored), 1)
        self.assertEqual(set(scored[0]["clip_ids"]), {"c1", "dup"})
        self.assertEqual(len({c["index"] for c in p["clips"]}), 1)

    def test_relay_does_not_credit_a_match_win(self):
        man = [manifest_row(bout_format="team_relay", relay_index=3, start_left=9, start_right=10,
                            left_score=15, right_score=12)]
        p = AP.build_bout_analysis("exact|round=1", "A", man)
        self.assertFalse(p["outcome_known"])
        self.assertIsNone(p["result"])
        self.assertEqual(p["start_for"], 9)

    def test_missing_id_not_replaced_with_pair_lookup(self):
        p = AP.build_bout_analysis("absent", "A", [manifest_row()])
        self.assertEqual(p["clips"], [])
        self.assertEqual(p["reason"], "bout_not_found")

    def test_ambiguous_same_id_across_tournaments_is_unavailable(self):
        p = AP.build_bout_analysis("exact|round=1", "A", [manifest_row(), manifest_row("c2", tournament_id="other")])
        self.assertEqual(p["reason"], "ambiguous_bout_id")
        self.assertFalse(p["outcome_known"])

    def test_clip_series_are_ordinal_with_null_missing_and_explicit_video(self):
        man = [manifest_row(), manifest_row("c2", left_score=2)]
        p = AP.build_bout_analysis("exact|round=1", "A", man, [stats_row()], {"c1": "/api/videos/c1"})
        self.assertEqual(p["clips"][0]["video_url"], "/api/videos/c1")
        self.assertTrue(p["clips"][0]["processed"])
        self.assertFalse(p["clips"][1]["processed"])
        self.assertTrue(all("t" not in pt for s in p["series"] for pt in s["points"]))
        self.assertIsNone(series(p, "distance_m")["points"][1]["value"])
        json.dumps(p, allow_nan=False)


class MotionPayloadTests(unittest.TestCase):
    def test_image_replay_not_pan_compensated_or_reflected(self):
        sample = synthetic_sample()
        p = AP.build_clip_motion(sample)
        self.assertEqual(p["schema"], "fencingly.motion.v1")
        self.assertEqual(p["pose"]["space"], "image_normalized")
        self.assertEqual((p["pose"]["width"], p["pose"]["height"]), (1920, 1080))
        self.assertAlmostEqual(p["pose"]["frames"][-1]["right"][11][0], float(sample["poses"][-1, 1, 11, 0]), places=5)
        self.assertEqual(len(p["pose"]["frames"][0]["left"]), 17)
        self.assertIn([5, 7], p["pose"]["links"])
        self.assertIn([15, 13], p["pose"]["links"])
        self.assertEqual(p["time_origin"], "touch")
        self.assertTrue(any(pt["t"] == 0 for pt in p["pose"]["frames"]))
        json.dumps(p, allow_nan=False)

    def test_prepared_image_lineage_is_preserved(self):
        s = synthetic_sample()
        prepared = D.prepare_sample(s)
        raw = AP.build_clip_motion(s)
        ready = AP.build_clip_motion(prepared)
        self.assertEqual(raw["pose"]["frames"], ready["pose"]["frames"])

    def test_missing_anchor_is_window_relative_not_legacy_touch(self):
        s = synthetic_sample()
        del s["meta"]["t_touch_s"]
        p = AP.build_clip_motion(s)
        self.assertEqual(p["time_origin"], "window_start")
        self.assertEqual(p["pose"]["frames"][0]["t"], 0.)
        self.assertIsNone(p["provenance"]["touch_time_s"])

    def test_missing_features_never_become_ml_zero_measurements(self):
        s = synthetic_sample()
        s["poses"][:] = np.nan
        s["source"][:] = 3
        p = AP.build_clip_motion(s)
        self.assertTrue(all(pt["value"] is None for pt in series(p, "distance_m")["points"]))
        self.assertTrue(all(pt["value"] is None for pt in series(p, "L_arm_extension")["points"]))
        self.assertTrue(any(pt["value"] == 1 for pt in series(p, "L_light")["points"]))
        json.dumps(p, allow_nan=False)

    def test_short_supported_resampling_is_not_observation(self):
        p = AP.build_clip_motion(synthetic_sample(151, fps=50.0))
        self.assertEqual(p["fps"], 30.)
        self.assertEqual(p["source_fps"], 50.)
        frames = p["pose"]["frames"]
        self.assertTrue(any(any(f["supported"]) and not any(f["observed"]) for f in frames))
        self.assertTrue(any(any(f["observed"]) for f in frames))

    def test_camera_and_omitted_gaps_cannot_join_after_decimation(self):
        s = synthetic_sample(601)
        s["poses"][201:215] = np.nan
        s["source"][201:215] = 3
        s["meta"]["cuts"] = [300]
        p = AP.build_clip_motion(s, max_frames=135)
        self.assertLessEqual(len(p["pose"]["frames"]), 135)
        pts = series(p, "distance_image_width")["points"]
        self.assertTrue(any(pt["value"] is None for pt in pts))
        self.assertGreater(len({pt["segment"] for pt in pts}), 1)
        self.assertTrue(any(pt["break_before"] for pt in pts[1:]))
        self.assertLessEqual(max(len(s["points"]) for s in p["series"]), 135)

    def test_units_and_scale_are_explicit_estimates(self):
        p = AP.build_clip_motion(synthetic_sample(), {"gender": "female"})
        dist = series(p, "distance_m")
        self.assertEqual(dist["unit"], "m")
        self.assertEqual(dist["status"], "estimated")
        self.assertFalse(dist["provenance"]["independent_scale_validation"])
        self.assertTrue(any(pt["value"] is not None for pt in dist["points"]))
        self.assertEqual(series(p, "L_hand_speed")["unit"], "torso_length/s")

    def test_prepared_without_image_coordinates_does_not_fake_replay(self):
        s = D.prepare_sample(synthetic_sample())
        del s["poses_image"]
        p = AP.build_clip_motion(s)
        self.assertEqual(p["pose"]["status"], "unavailable")
        self.assertTrue(all(j[0] is None for f in p["pose"]["frames"] for j in f["left"]))

    def test_nonfinite_provenance_and_no_input_mutation(self):
        s = synthetic_sample()
        original = copy.deepcopy(s)
        p = AP.build_clip_motion(s, provenance={"value": np.inf})
        np.testing.assert_equal(s["poses"], original["poses"])
        self.assertEqual(s["meta"], original["meta"])
        self.assertIsNone(p["provenance"]["value"])
        json.dumps(p, allow_nan=False)

    def test_hard_frame_limit_and_missing_aspect(self):
        s = synthetic_sample(601)
        del s["meta"]["size"]
        p = AP.build_clip_motion(s, max_frames=900)
        self.assertLessEqual(len(p["pose"]["frames"]), 300)
        self.assertIsNone(p["pose"]["width"])
        self.assertIsNone(p["pose"]["aspect"])
        self.assertEqual(series(p, "L_arm_extension")["status"], "unavailable")


class AdditionalEvidenceTests(unittest.TestCase):
    def test_native_coach_keys_are_all_present_and_catalog_is_not_mutable(self):
        from fencingly_v2 import coach_panel as CP
        catalog = AP.metric_catalog()
        self.assertTrue({r[0] for r in CP.METRICS} <= {r["key"] for r in catalog})
        catalog[0]["label"]["en"] = "mutated"
        self.assertNotEqual(AP.metric_catalog()[0]["label"]["en"], "mutated")

    def test_minimum_applies_to_each_metric_not_total_processed_clips(self):
        man = [manifest_row(f"c{i}", left_score=i + 1) for i in range(30)]
        rows = [stats_row(f"c{i}", dist_prep_m=2 if i == 0 else np.nan) for i in range(30)]
        p = AP.build_profile_analysis("A", man, rows)
        m = metric(p, "cs_dist_prep_m")
        self.assertEqual(p["coverage"]["processed_clips"], 30)
        self.assertEqual(m["n"], 1)
        self.assertFalse(m["profile_eligible"])
        self.assertIsNone(m["percentile"])

    def test_null_in_preferred_cache_does_not_resurrect_older_value(self):
        p = AP.build_profile_analysis("A", [manifest_row()], [stats_row()],
                                      [dict(stats_row(), cs_dist_prep_m=None)])
        self.assertIsNone(metric(p, "cs_dist_prep_m")["value"])

    def test_legacy_stationary_residual_is_not_a_measured_fraction(self):
        p = AP.build_profile_analysis("A", [manifest_row()], [stats_row(frac_still=1.)])
        m = metric(p, "cs_frac_still")
        self.assertIsNone(m["value"])
        self.assertEqual(m["reason"], "motion_frame_denominator_unavailable")

    def test_legacy_format_heuristic_does_not_create_completed_bout(self):
        man = [manifest_row(left_score=15, right_score=10, bout_format="individual_15", format_source="score_max_heuristic", is_complete=True)]
        p = AP.build_bout_analysis("exact|round=1", "A", man)
        self.assertFalse(p["complete"])
        self.assertIsNone(p["result"])

    def test_score_correction_and_missing_score_have_no_connected_increments(self):
        man = [manifest_row(left_score=2, right_score=0), manifest_row("c2", left_score=1, right_score=1),
               manifest_row("c3", left_score=None, right_score=None)]
        p = AP.build_bout_analysis("exact|round=1", "A", man)
        self.assertFalse(p["outcome_known"])
        self.assertFalse(any(pt["connect_previous"] for pt in p["score_points"]))
        self.assertTrue(any(pt["for"] is None for pt in p["score_points"]))

    def test_unknown_action_with_known_direction_is_not_dropped(self):
        p = AP.build_profile_analysis("A", [manifest_row()], [stats_row(action_type=None)])
        unknown = next(a for a in p["actions"] if a["key"] == "unknown")
        self.assertEqual(unknown["for_count"], 1)
        self.assertEqual(sum(a["n"] for a in p["actions"]), 1)

    def test_unprocessed_other_scope_does_not_mix_available_measurements(self):
        man = [manifest_row(), manifest_row("unprocessed", "other-scope", weapon="epee")]
        p = AP.build_profile_analysis("A", man, [stats_row()])
        self.assertEqual(metric(p, "cs_dist_prep_m")["value"], 2.)
        self.assertEqual(p["metric_scope"]["weapon"], "foil")
        self.assertIsNone(p["outcomes"]["touches_for"])

    def test_missing_optional_timing_module_is_explicit_not_onset_zero(self):
        with patch.object(AP.importlib, "import_module", side_effect=ImportError("optional helper")):
            p = AP.build_clip_motion(synthetic_sample())
        self.assertEqual(p["events"], [])
        self.assertEqual(p["motion_timing"]["reason"], "motion_timing_module_unavailable")

    def test_raw_threshold_intervals_respect_source_cadence_and_never_fie_priority(self):
        s = synthetic_sample(181, fps=60.)
        s["poses"][61:, 0, 10, 0] += .05
        s["poses"][62:, 1, 10, 0] -= .05
        p = AP.build_clip_motion(s)
        self.assertTrue(p["events"])
        self.assertIsNone(p["motion_timing"]["comparison"]["fie_simultaneous"])
        for e in p["events"]:
            self.assertGreaterEqual(e["end"] - e["start"] + 1e-8, 1 / 60)
            self.assertEqual(e["status"], "estimated")
        s["meta"]["touch"] = "right"
        changed = AP.build_clip_motion(s, {"touch": "right"})
        self.assertEqual(p["events"], changed["events"])

    def test_prepared_sample_is_not_used_as_raw_onset_evidence(self):
        p = AP.build_clip_motion(D.prepare_sample(synthetic_sample()))
        self.assertEqual(p["events"], [])
        self.assertEqual(p["motion_timing"]["reason"], "raw_samples_and_aspect_required")

    def test_low_confidence_joint_stays_null_while_other_joints_are_visible(self):
        s = synthetic_sample()
        s["poses"][:, 0, 10, 2] = .1
        p = AP.build_clip_motion(s)
        self.assertTrue(p["pose"]["frames"][0]["supported"][0])
        self.assertFalse(p["pose"]["frames"][0]["joint_supported"][0][10])
        self.assertIsNone(p["pose"]["frames"][0]["left"][10][0])
        self.assertTrue(all(pt["value"] is None for pt in series(p, "L_arm_extension")["points"]))

    def test_zero_measured_velocity_is_retained_with_support(self):
        s = synthetic_sample()
        s["pan"][:] = 0
        s["poses"][:] = s["poses"][0]
        p = AP.build_clip_motion(s)
        points = series(p, "L_hip_velocity")["points"]
        self.assertTrue(any(pt["value"] == 0. and pt["supported"] for pt in points))
        self.assertIsNone(points[0]["value"])

    def test_native_light_samples_are_not_lost_to_pose_resampling(self):
        s = synthetic_sample(151, fps=50.)
        s["dup"][10:25] = True
        p = AP.build_clip_motion(s)
        light = series(p, "L_light")
        self.assertEqual(len(light["points"]), 151)
        self.assertTrue(all(pt["observed"] for pt in light["points"]))
        self.assertEqual(light["provenance"]["time_grid"], "source_observations")
        self.assertAlmostEqual(light["points"][1]["t"] - light["points"][0]["t"], .02)

    def test_inferred_latched_lights_are_not_promoted_to_observations(self):
        s = synthetic_sample()
        s["meta"]["light_channels_source"] = "touch_onset_latched"
        for sample in (s, D.prepare_sample(s)):
            p = AP.build_clip_motion(sample)
            light = series(p, "L_light")
            self.assertEqual(light["reason"], "inferred_light_channel_not_observed")
            self.assertTrue(all(pt["value"] is None and not pt["observed"] for pt in light["points"]))

    def test_empty_motion_and_invalid_limits(self):
        s = synthetic_sample()
        for key in ("poses", "lights", "source", "light_observed", "time_s", "pan", "dup"):
            s[key] = s[key][:0]
        p = AP.build_clip_motion(s)
        self.assertEqual(p["pose"]["frames"], [])
        json.dumps(p, allow_nan=False)
        with self.assertRaises(ValueError):
            AP.build_clip_motion(s, max_frames=0)


class AnalysisPayloadContractFollowupTests(unittest.TestCase):
    def test_fraction_units_are_not_percentages_scaled_twice(self):
        man = [manifest_row(), manifest_row("c2", left_score=2)]
        raw = [stats_row(cid, frac_adv=.25, frac_ret=0., frac_still=.75, motion_evaluable_frames=4) for cid in ("c1", "c2")]
        video = [dict(clip_id=cid, side="L", fencer_name="A", fw_main_action=action, fw_valid_frac=1., aw_parry=parry)
                 for cid, action, parry in (("c1", "paso_fondo", True), ("c2", "carrera", False))]
        p = AP.build_profile_analysis("A", man, raw, video, min_clips=1)
        for key, expected in (("fw_is_paso_fondo", .5), ("aw_parry", .5), ("cs_frac_adv", .25), ("cs_frac_ret", 0.), ("cs_frac_still", .75)):
            m = metric(p, key)
            self.assertEqual(m["unit"], "fraction")
            self.assertEqual(m["value"], expected)
            self.assertIsNone(m["reference_value"])
            self.assertIsNone(m["interval"])
            self.assertEqual(m["definition"].keys(), {"en", "es"})
        self.assertNotIn("%", {s["unit"] for s in AP.metric_catalog()})
        loaded = json.loads(json.dumps(p, allow_nan=False))
        self.assertEqual(metric(loaded, "aw_parry")["value"], .5)

    def test_min_one_is_descriptive_not_a_stable_profile(self):
        p = AP.build_profile_analysis("A", [manifest_row()], [stats_row(arm_ext_touch=None)], min_clips=1)
        m = metric(p, "cs_dist_prep_m")
        self.assertEqual((m["value"], m["n"]), (2., 1))
        self.assertFalse(m["profile_eligible"])
        self.assertEqual(m["minimum_unique_clips"], 30)
        self.assertEqual(m["requested_min_clips"], 1)
        self.assertEqual(m["profile_eligibility_kind"], "sample_count_only_not_validation")
        self.assertIsNone(metric(p, "cs_arm_ext_touch")["value"])
        warning = next(w for w in p["warnings"] if w["code"] == "small_sample")
        self.assertIn("30", warning["message"]["en"])
        self.assertIn("descriptive", warning["message"]["en"].lower())
        self.assertIn("descriptiv", warning["message"]["es"].lower())
        json.dumps(p, allow_nan=False)

    def test_min_one_preserves_missing_values_but_allows_measured_zero(self):
        p = AP.build_profile_analysis("A", [manifest_row()], [stats_row(dist_prep_m=np.nan, arm_ext_touch=None, wrist_speed_p95=0.)], min_clips=1)
        self.assertEqual(metric(p, "cs_dist_prep_m")["n"], 0)
        self.assertIsNone(metric(p, "cs_dist_prep_m")["value"])
        self.assertIsNone(metric(p, "cs_arm_ext_touch")["value"])
        self.assertEqual(metric(p, "cs_wrist_speed_p95")["value"], 0.)
        self.assertEqual(metric(p, "cs_wrist_speed_p95")["n"], 1)
        self.assertTrue(all(m["reference_value"] is None and m["percentile"] is None for g in p["metric_groups"] for m in g["metrics"]))
        json.dumps(p, allow_nan=False)

    def test_min_one_scope_selection_keeps_unknown_and_does_not_mix(self):
        man = [manifest_row(), manifest_row("c2", "unknown-scope", left_score=None, right_score=None, touch=None),
               manifest_row("c3", "unprocessed-epee", weapon="epee")]
        rows = [stats_row(), stats_row("c2", dist_prep_m=8.)]
        p = AP.build_profile_analysis("A", man, rows, min_clips=1)
        self.assertEqual(metric(p, "cs_dist_prep_m")["reason"], "mixed_scopes")
        self.assertIsNone(metric(p, "cs_dist_prep_m")["value"])
        self.assertEqual(len(p["by_scope"]), 3)
        unknown = next(s for s in p["by_scope"] if s["scope"]["statistics_scope"] == "unknown")
        self.assertTrue(unknown["selectable"])
        self.assertGreater(unknown["available_metric_count"], 0)
        self.assertEqual(unknown["selection_filters"], unknown["scope"])
        self.assertEqual(unknown["scope"]["bout_format"], "unknown")
        empty = next(s for s in p["by_scope"] if s["scope"]["weapon"] == "epee")
        self.assertFalse(empty["selectable"])
        self.assertEqual(empty["available_metric_count"], 0)
        filtered = AP.build_profile_analysis("A", man, rows, min_clips=1, filters=unknown["selection_filters"])
        self.assertEqual(filtered["coverage"]["registered_clips"], 1)
        self.assertEqual(filtered["metric_scope"], unknown["scope"])
        self.assertEqual(metric(filtered, "cs_dist_prep_m")["value"], 8.)
        self.assertFalse(metric(filtered, "cs_dist_prep_m")["profile_eligible"])
        self.assertEqual(filtered["outcomes"]["unknown"], 1)
        json.dumps(filtered, allow_nan=False)

    def test_frame_denominator_must_be_positive_in_raw_and_prefixed_stats(self):
        for prefixed in (False, True):
            for count in (None, 0, -1, np.nan, np.inf, False, "0"):
                with self.subTest(prefixed=prefixed, count=count):
                    if prefixed:
                        row = dict(clip_id="c1", side="L", fencer_name="A", cs_frac_adv=0., cs_frac_ret=0., cs_frac_still=1., cs_motion_evaluable_frames=count)
                        p = AP.build_profile_analysis("A", [manifest_row()], video_stats_df=[row], min_clips=1)
                    else:
                        row = stats_row(frac_adv=0., frac_ret=0., frac_still=1., motion_evaluable_frames=count)
                        p = AP.build_profile_analysis("A", [manifest_row()], [row], min_clips=1)
                    for key in ("cs_frac_adv", "cs_frac_ret", "cs_frac_still"):
                        m = metric(p, key)
                        self.assertIsNone(m["value"])
                        self.assertEqual(m["n"], 0)
                        self.assertEqual(m["reason"], "motion_frame_denominator_unavailable")
                    json.dumps(p, allow_nan=False)

    def test_positive_frame_denominator_retains_a_real_zero_fraction(self):
        raw = stats_row(frac_adv=.5, frac_ret=0., frac_still=.5, motion_evaluable_frames=2)
        video = dict(clip_id="c1", side="L", fencer_name="A", cs_frac_adv=.5, cs_frac_ret=0., cs_frac_still=.5, cs_motion_evaluable_frames=2)
        for kwargs in ({"clip_stats_df": [raw]}, {"clip_stats_df": [raw], "video_stats_df": [video]}):
            p = AP.build_profile_analysis("A", [manifest_row()], min_clips=1, **kwargs)
            self.assertEqual(metric(p, "cs_frac_ret")["value"], 0.)
            self.assertEqual(metric(p, "cs_frac_ret")["n"], 1)
            self.assertEqual(metric(p, "cs_frac_ret")["unit"], "fraction")

    def test_motion_fraction_definitions_use_evaluable_frames_and_exclude_gaps(self):
        for spec in AP.metric_catalog():
            if spec["key"] in ("cs_frac_adv", "cs_frac_ret", "cs_frac_still"):
                self.assertIn("evaluable frames", spec["definition"]["en"].lower())
                self.assertIn("frames evaluables", spec["definition"]["es"].lower())
                self.assertIn("gaps", spec["definition"]["en"].lower())
                self.assertIn("huecos", spec["definition"]["es"].lower())

    def test_declared_anchor_is_not_contact_and_no_constant_delay_is_applied(self):
        sample = synthetic_sample(53, fps=50.)
        p = AP.build_clip_motion(sample, {"apparatus_delay_s": .125, "overlay_delay_s": .05}, motion_timing={"events": []})
        self.assertEqual(p["time_origin"], "touch")
        self.assertIn("declared", p["time_origin_label"]["en"].lower())
        self.assertIn("declarada", p["time_origin_label"]["es"].lower())
        semantics = p["provenance"]["anchor_semantics"]
        self.assertEqual(semantics["kind"], "declared_event_or_light_anchor")
        self.assertFalse(semantics["physical_contact_time_known"])
        self.assertIsNone(semantics["physical_contact_time_s"])
        self.assertIsNone(semantics["apparatus_delay_s"])
        self.assertIsNone(semantics["overlay_delay_s"])
        self.assertFalse(semantics["delay_correction_applied"])
        self.assertIsNone(semantics["constant_offset_applied_s"])
        self.assertIn("physical contact", semantics["description"]["en"])
        self.assertIn("contacto físico", semantics["description"]["es"])
        prepared = D.prepare_sample(sample)
        origin = prepared["time_s"][prepared["touch_frame"]]
        expected = np.round(prepared["time_s"] - origin, 6)
        np.testing.assert_array_equal([f["t"] for f in p["pose"]["frames"]], expected)
        np.testing.assert_array_equal([pt["t"] for pt in series(p, "L_light")["points"]], np.round(sample["time_s"] - origin, 6))
        self.assertIn("break_before", series(p, "L_light")["points"][0])
        json.dumps(p, allow_nan=False)

    def test_window_origin_label_does_not_claim_a_contact_or_event_anchor(self):
        sample = synthetic_sample(31)
        del sample["meta"]["t_touch_s"]
        p = AP.build_clip_motion(sample, motion_timing={"events": []})
        self.assertEqual(p["time_origin"], "window_start")
        self.assertIn("window", p["time_origin_label"]["en"].lower())
        self.assertEqual(p["provenance"]["anchor_semantics"]["kind"], "window_start")
        self.assertIsNone(p["provenance"]["touch_time_s"])
        self.assertFalse(p["provenance"]["anchor_semantics"]["physical_contact_time_known"])
        json.dumps(p, allow_nan=False)

    def test_overlapping_motion_brackets_do_not_determine_fie_simultaneity(self):
        sample = synthetic_sample(61, fps=60.)
        sample["poses"][20:, 0, 10, 0] += .05
        sample["poses"][20:, 1, 10, 0] -= .05
        p = AP.build_clip_motion(sample)
        comparison = p["motion_timing"]["comparison"]
        self.assertEqual(comparison["relation"], "overlap-unresolved")
        self.assertIsNone(comparison["fie_simultaneous"])
        self.assertTrue(p["events"])
        self.assertFalse(p["provenance"]["anchor_semantics"]["physical_contact_time_known"])
        json.dumps(p, allow_nan=False)

    def test_owned_python_sources_have_no_comment_tokens(self):
        for path in (Path(AP.__file__), Path(__file__)):
            tokens = tokenize.generate_tokens(io.StringIO(path.read_text(encoding="utf-8")).readline)
            comments = [t.start for t in tokens if t.type == tokenize.COMMENT]
            self.assertEqual(comments, [], str(path))


_REAL_ROOT = Path(__file__).resolve().parents[1] / "outputs" / "audit_notebooks_20260905T151808Z"
if not (_REAL_ROOT / "npz").is_dir():
    _REAL_ROOT = Path(__file__).resolve().parents[1] / "data"


@unittest.skipUnless((_REAL_ROOT / "npz").is_dir(), "Local audit NPZ fixtures are not installed")
class LocalRealPayloadSmokeTests(unittest.TestCase):
    def test_six_existing_npz_strict_json_and_preserved_orientation(self):
        paths = sorted((_REAL_ROOT / "npz").glob("*.npz"))
        self.assertEqual(len(paths), 6)
        index = pd.read_csv(_REAL_ROOT / "npz" / "index.csv").set_index("clip_id")
        for path in paths:
            with self.subTest(clip_id=path.stem):
                sample = D.load_sample(path)
                p = AP.build_clip_motion(sample, index.loc[path.stem], provenance={"data_kind": "real_local_audit_npz"})
                json.dumps(p, allow_nan=False)
                self.assertEqual(p["clip_id"], path.stem)
                self.assertLessEqual(len(p["pose"]["frames"]), 180)
                self.assertGreater(len(p["pose"]["frames"]), 0)
                self.assertEqual(p["pose"]["width"], sample["meta"]["size"][0])
                self.assertEqual(p["pose"]["height"], sample["meta"]["size"][1])
                self.assertFalse(p["pose"]["orientation"]["canonicalized"])
                prepared = D.prepare_sample(sample)
                for frame in p["pose"]["frames"]:
                    i = frame["frame_index"]
                    for side, label in enumerate(("left", "right")):
                        for joint, point in enumerate(frame[label]):
                            if point[0] is not None:
                                np.testing.assert_allclose(point[:2], prepared["poses_image"][i, side, joint, :2], atol=6e-6)
                self.assertTrue(all(v["status"] in ("estimated", "unavailable", "observed") for v in p["series"]))


if __name__ == "__main__":
    unittest.main()
