from __future__ import annotations
import unittest
import json

import numpy as np
import pandas as pd

from fencingly_v2 import fencer_stats as fs
from fencingly_v2 import manifest as manifest


def clips(scores, **metadata):
    rows = []
    previous = (0, 0)
    for i, score in enumerate(scores):
        left, right = score[:2]
        touch = score[2] if len(score) > 2 else ("left" if left > previous[0] else "right")
        rows.append(dict(gfycat_gfy_id=f"clip{i}", tournament_id="test2026", weapon="foil", gender="female",
                         fotl_name="A", fotr_name="B", left_score=left, right_score=right, touch=touch,
                         **metadata))
        previous = left, right
    return rows


def make_man(scores, **metadata):
    return manifest.build_manifest(clips(scores, **metadata), weapon=None, test_tournaments=0, val_tournaments=0)


class BoutFormatsTests(unittest.TestCase):
    def setUp(self):
        fs._CACHE.clear()

    def test_boolean_scores_are_invalid_not_integer_points(self):
        from fencingly_v2.bout_formats import score_evidence
        for value in (True, False, np.bool_(True), np.bool_(False)):
            for column in ("left_score", "right_score"):
                with self.subTest(value=repr(value), column=column):
                    frame = pd.DataFrame({"left_score": [0, 1, 2], "right_score": [0, 0, 0]}, dtype=object)
                    frame.loc[1, column] = value
                    result = score_evidence(frame)
                    self.assertEqual(result["n_invalid"], 1)
                    self.assertFalse(result["valid"].iloc[1])

    def test_boolean_score_cannot_create_a_known_touch_sequence(self):
        result = fs.reconstruct_sequence([0, True, 2], [0, 0, 0], start_left=0, start_right=0)
        self.assertEqual(result["n_invalid"], 1)
        self.assertEqual(result["seq"], "")
        self.assertEqual(result["events"], [])
        self.assertFalse(result["path_complete"])

    def test_manifest_preserves_boolean_source_and_excludes_its_training_label(self):
        source = clips([(0, 0, None), (True, 0, "left"), (2, 0, "left")], bout_format="individual_15")
        man = manifest.build_manifest(source, weapon=None, test_tournaments=0, val_tournaments=0)
        invalid = man.loc[man.clip_id.eq("clip1")].iloc[0]
        self.assertFalse(invalid.score_valid)
        self.assertFalse(invalid.label_ok)
        self.assertTrue(pd.isna(invalid.left_score))
        self.assertIs(invalid.left_score_raw, True)

    def test_numeric_zero_and_integer_strings_remain_valid(self):
        from fencingly_v2.bout_formats import score_evidence
        result = score_evidence(pd.DataFrame({"left_score": [0, "1", 2.0], "right_score": [0, "0", 0.0]}))
        self.assertEqual(result["n_invalid"], 0)
        self.assertEqual(result["points"], [(0, 0), (1, 0), (2, 0)])

    def test_partial_a15_at_five_is_not_a_poule_or_winner(self):
        man = make_man([(1, 0), (5, 3)], bout_format="individual_15")
        bout = fs.bouts_table(man).iloc[0]
        self.assertEqual(bout["format"], "a15")
        self.assertFalse(bout.complete)
        self.assertTrue(pd.isna(bout.winner))
        self.assertEqual(fs.fencer_bouts(man).result.tolist(), ["?", "?"])

    def test_unknown_five_and_fifteen_do_not_determine_format(self):
        for score in ((5, 3), (15, 14)):
            with self.subTest(score=score):
                bout = fs.bouts_table(make_man([score])).iloc[0]
                self.assertEqual(bout["format"], "unknown")
                self.assertFalse(bout.complete)
                self.assertTrue(pd.isna(bout.winner))

    def test_explicit_time_result_at_four_three(self):
        man = make_man([(1, 0), (4, 3)], bout_format="individual_5", completion_reason="time", winner_side="left")
        bout = fs.bouts_table(man).iloc[0]
        self.assertTrue(bout.complete)
        self.assertEqual(bout.winner, "A")
        self.assertEqual(bout.completion_source, "explicit_time")
        self.assertEqual(bout.target_score, 5)
        self.assertEqual(fs.fencer_bouts(man).result.tolist(), ["G", "P"])

    def test_partial_four_three_is_not_a_result(self):
        man = make_man([(4, 3)], bout_format="individual_5")
        fb = fs.fencer_bouts(man)
        self.assertEqual(fb.result.tolist(), ["?", "?"])
        self.assertEqual(fs.aggregate(fb)["n_bouts_decided"], 0)

    def test_known_limit_completes_an_individual(self):
        bout = fs.bouts_table(make_man([(15, 12)], bout_format="individual_15")).iloc[0]
        self.assertTrue(bout.complete)
        self.assertEqual(bout.winner, "A")
        self.assertEqual(bout.completion_source, "score_limit")

    def test_team_match_is_not_a_relay_or_individual_points(self):
        man = make_man([(45, 39)], bout_format="team_match", match_id="teams1")
        bout = fs.bouts_table(man).iloc[0]
        self.assertEqual(bout.get("bout_format"), "team_match")
        self.assertTrue(bout.complete)
        self.assertEqual(bout.target_score, 45)
        self.assertEqual(bout.winner, "A")
        fb = fs.fencer_bouts(man)
        self.assertEqual(fs.aggregate(fb)["touches"], 0)
        self.assertEqual(fs.aggregate(fb)["n_bouts_decided"], 0)

    def test_relay_uses_carried_score_and_not_five_points_per_fencer(self):
        man = make_man([(29, 30), (35, 32)], bout_format="team_relay", match_id="teams1", relay_index=7,
                       start_left=28, start_right=30)
        bout = fs.bouts_table(man).iloc[0]
        self.assertEqual(bout.get("bout_format"), "team_relay")
        self.assertEqual(bout.target_score, 35)
        self.assertTrue(bout.complete)
        self.assertTrue(pd.isna(bout.winner))
        own = fs.fencer_bouts(man).iloc[0]
        self.assertEqual((own.touches_for, own.touches_against), (7, 2))
        self.assertEqual(own.result, "?")
        self.assertEqual(own.statistics_scope, "relay")

    def test_time_limited_relay_can_finish_below_target(self):
        man = make_man([(33, 32)], bout_format="team_relay", relay_index=7, start_left=28, start_right=30,
                       completion_reason="time")
        bout = fs.bouts_table(man).iloc[0]
        self.assertTrue(bout.complete)
        self.assertEqual(bout.target_score, 35)
        own = fs.fencer_bouts(man).iloc[0]
        self.assertEqual((own.touches_for, own.touches_against), (5, 2))
        self.assertEqual(own.result, "?")

    def test_cumulative_without_start_does_not_assign_team_points_to_fencer(self):
        man = make_man([(34, 32), (35, 32)])
        bout = fs.bouts_table(man).iloc[0]
        self.assertEqual(bout.get("bout_format"), "cumulative_unknown")
        self.assertTrue(pd.isna(bout.start_left))
        self.assertFalse(bout.complete)
        own = fs.fencer_bouts(man).iloc[0]
        self.assertTrue(pd.isna(own.touches_for))
        self.assertEqual(own.statistics_scope, "unknown")

    def test_low_score_can_be_a_team_relay(self):
        man = make_man([(10, 9)], bout_format="team_relay", relay_index=2, start_left=5, start_right=4)
        bout = fs.bouts_table(man).iloc[0]
        self.assertEqual(bout["format"], "relevo")
        self.assertEqual(bout.target_score, 10)

    def test_zero_zero_is_retained_without_result(self):
        man = make_man([(0, 0)], bout_format="individual_15")
        bout = fs.bouts_table(man).iloc[0]
        self.assertEqual((bout.final_left, bout.final_right), (0, 0))
        self.assertFalse(bout.complete)
        self.assertTrue(pd.isna(bout.winner))
        self.assertEqual(len(fs.fencer_bouts(man)), 2)

    def test_double_epee_is_one_simultaneous_event_not_lr(self):
        rows = clips([(0, 0, None), (1, 1, "double")], bout_format="individual_5")
        for row in rows:
            row["weapon"] = "epee"
        man = manifest.build_manifest(rows, weapon=None)
        bout = fs.bouts_table(man).iloc[0]
        self.assertEqual(bout.seq, "")
        self.assertEqual(bout.get("n_double_events"), 1)
        fb = fs.fencer_bouts(man)
        self.assertEqual(fb.touches_for.tolist(), [1, 1])
        self.assertEqual(fs.aggregate(fb)["n_after_score"], 0)

    def test_mixed_gap_does_not_invent_momentum_streak_or_comeback(self):
        man = make_man([(0, 3), (4, 4), (15, 14)], bout_format="individual_15")
        own = fs.fencer_bouts(man).iloc[0]
        self.assertEqual(own.seq, "")
        self.assertEqual(own.as_den, 0)
        self.assertEqual(own.ac_den, 0)
        self.assertFalse(own.comeback)
        self.assertFalse(own.comeback_eligible)
        self.assertTrue(pd.isna(own.streak_own_max))
        self.assertTrue(pd.isna(own.max_deficit_overcome))
        self.assertEqual(own.start5_n, 0)
        self.assertEqual(own.close5_n, 0)

    def test_match_ids_separate_repeated_pair_in_same_tournament(self):
        rows = clips([(5, 3)], bout_format="individual_5", match_id="m1") + clips([(3, 5)], bout_format="individual_5", match_id="m2")
        man = manifest.build_manifest(rows, weapon=None)
        self.assertEqual(man.bout_id.nunique(), 2)
        self.assertEqual(len(fs.bouts_table(man)), 2)

    def test_rounds_separate_repeated_pair(self):
        rows = clips([(5, 3)], round="pool") + clips([(3, 5)], round="T64")
        self.assertEqual(manifest.build_manifest(rows, weapon=None).bout_id.nunique(), 2)

    def test_pair_only_identity_remains_unresolved(self):
        bout = fs.bouts_table(make_man([(5, 3)])).iloc[0]
        self.assertEqual(bout.get("identity_source"), "pair_only")
        self.assertEqual(bout.get("identity_confidence"), "unresolved")

    def test_in_place_dataframe_mutation_invalidates_cache(self):
        man = make_man([(4, 3)], bout_format="individual_5")
        before = fs.bouts_table(man).iloc[0]
        man.loc[man.index[-1], "left_score"] = 5
        after = fs.bouts_table(man).iloc[0]
        self.assertEqual(before.final_left, 4)
        self.assertEqual(after.final_left, 5)
        self.assertTrue(after.complete)

    def test_manifest_retains_weapon_and_event_metadata(self):
        man = make_man([(1, 0)], event_id="event1", event_format="direct_elimination", round="T32",
                       match_id="m1", metadata={"venue": "test"})
        for field in ("weapon", "event_id", "event_format", "round", "match_id", "metadata"):
            self.assertIn(field, man.columns)
        self.assertEqual(man.iloc[0].metadata, {"venue": "test"})

    def test_empty_tables_and_population_keep_schema(self):
        man = pd.DataFrame(columns=["bout_id", "fotl_name", "fotr_name", "left_score", "right_score", "tournament_id", "year", "gender"])
        self.assertIn("winner", fs.bouts_table(man).columns)
        self.assertIn("result", fs.fencer_bouts(man).columns)
        self.assertIn("touches", fs.population_stats(man).columns)
        self.assertEqual(fs.aggregate(fs.fencer_bouts(man))["n_bouts_decided"], 0)

    def test_period_clock_expiry_is_not_a_bout_result(self):
        man = make_man([(4, 3)], bout_format="individual_15", time_expired=True, period=1)
        bout = fs.bouts_table(man).iloc[0]
        self.assertFalse(bout.complete)
        self.assertTrue(pd.isna(bout.winner))

    def test_explicit_winner_overrides_leader_without_inventing_margin(self):
        man = make_man([(4, 3)], winner="B", completion_reason="disqualification")
        bout = fs.bouts_table(man).iloc[0]
        self.assertEqual(bout.winner, "B")
        self.assertEqual(bout.winner_source, "explicit_result")
        own = fs.fencer_bouts(man).iloc[1]
        self.assertTrue(own.won)
        self.assertTrue(pd.isna(own.final_diff))

    def test_result_without_side_or_winner_is_insufficient(self):
        bout = fs.bouts_table(make_man([(4, 3)], bout_format="individual_5", result="G")).iloc[0]
        self.assertFalse(bout.complete)
        self.assertTrue(pd.isna(bout.winner))

    def test_explicit_result_can_decide_without_score_metrics(self):
        man = make_man([(None, None, None)], bout_format="individual_5", match_id="m1", winner="A")
        fb = fs.fencer_bouts(man)
        self.assertEqual(fb.result.tolist(), ["G", "P"])
        self.assertTrue(fb.touches_for.isna().all())
        self.assertEqual(fs.aggregate(fb)["n_bouts_touches"], 0)

    def test_complete_tied_score_without_winner_is_not_decided(self):
        man = make_man([(3, 3)], bout_format="individual_5", is_complete=True, completion_reason="time")
        bout = fs.bouts_table(man).iloc[0]
        self.assertTrue(bout.complete)
        self.assertTrue(pd.isna(bout.winner))
        self.assertEqual(fs.fencer_bouts(man).result.tolist(), ["?", "?"])

    def test_priority_winner_at_zero_is_explicit(self):
        man = make_man([(0, 0)], bout_format="individual_5", completion_reason="priority", winner_side="right")
        fb = fs.fencer_bouts(man)
        self.assertEqual(fb.result.tolist(), ["P", "G"])
        self.assertEqual(fb.n_touches.tolist(), [0, 0])

    def test_explicit_partial_overrides_score_limit(self):
        bout = fs.bouts_table(make_man([(15, 12)], bout_format="individual_15", is_complete=False)).iloc[0]
        self.assertFalse(bout.complete)
        self.assertEqual(bout.completion_source, "explicit_partial")
        self.assertTrue(pd.isna(bout.winner))

    def test_conflicting_target_is_not_a_result(self):
        bout = fs.bouts_table(make_man([(5, 3)], bout_format="individual_5", target_score=15)).iloc[0]
        self.assertEqual(bout["format"], "unknown")
        self.assertEqual(bout.format_confidence, "conflict")
        self.assertFalse(bout.complete)
        self.assertTrue(pd.isna(bout.winner))

    def test_numeric_target_alone_does_not_exclude_a_team(self):
        for target in (5, 15, 45):
            with self.subTest(target=target):
                bout = fs.bouts_table(make_man([(4, 3)], target_score=target)).iloc[0]
                self.assertEqual(bout.bout_format, "unknown")
                self.assertFalse(bout.complete)

    def test_individual_context_plus_target_is_evidence(self):
        bout = fs.bouts_table(make_man([(5, 3)], event_type="individual", target_score=15)).iloc[0]
        self.assertEqual(bout.bout_format, "individual_15")
        self.assertFalse(bout.complete)

    def test_team_context_with_small_score_stays_cumulative(self):
        bout = fs.bouts_table(make_man([(5, 3)], is_team=True)).iloc[0]
        self.assertEqual(bout.bout_format, "cumulative_unknown")
        self.assertTrue(pd.isna(bout.start_left))
        self.assertEqual(bout.statistics_scope, "unknown")

    def test_relay_target_is_not_ceil_of_observed_score(self):
        bout = fs.bouts_table(make_man([(37, 35)], bout_format="team_relay", start_left=30, start_right=32)).iloc[0]
        self.assertTrue(pd.isna(bout.target_score))
        self.assertTrue(pd.isna(bout.relay_index))
        self.assertFalse(bout.complete)

    def test_full_relay_sequence_uses_absolute_carry_context(self):
        scores = [(29, 30), (30, 30), (31, 30), (31, 31), (32, 31), (32, 32), (33, 32), (34, 32), (35, 32)]
        man = make_man(scores, bout_format="team_relay", relay_index=7, start_left=28, start_right=30)
        own = fs.fencer_bouts(man).iloc[0]
        self.assertEqual(own.seq, "LLLRLRLLL")
        self.assertEqual(own.n_touches, 9)
        self.assertEqual(own.max_deficit_overcome, 2)
        self.assertEqual(own.min_diff, -2)
        self.assertEqual(own.start5_for, 4)
        self.assertEqual(own.close5_for, 4)
        self.assertFalse(own.comeback_eligible)

    def test_gap_breaks_adjacency_but_keeps_observed_totals(self):
        man = make_man([(1, 0), (3, 2), (4, 2), (5, 2)], bout_format="individual_15")
        own = fs.fencer_bouts(man).iloc[0]
        self.assertEqual((own.touches_for, own.touches_against), (5, 2))
        self.assertEqual(own.seq, "LLL")
        self.assertEqual(own.known, "101")
        self.assertEqual(own.as_den, 1)
        self.assertEqual(own.ac_den, 0)
        self.assertEqual(own.streak_own_max_observed, 2)
        self.assertTrue(pd.isna(own.streak_own_max))
        self.assertFalse(own.comeback_eligible)

    def test_double_breaks_single_touch_transitions(self):
        rows = clips([(0, 0, None), (1, 0, "left"), (2, 1, "double"), (2, 2, "right")], bout_format="individual_5")
        for row in rows:
            row["weapon"] = "epee"
        man = manifest.build_manifest(rows, weapon=None)
        own = fs.fencer_bouts(man).iloc[0]
        self.assertEqual((own.touches_for, own.touches_against), (2, 2))
        self.assertEqual(own.seq, "LR")
        self.assertEqual(own.ac_den + own.as_den, 0)
        self.assertEqual([e["kind"] for e in own.events], ["single", "double", "single"])

    def test_tied_at_limit_is_flagged_not_counted(self):
        man = make_man([(5, 5, "double")], bout_format="individual_5")
        bout = fs.bouts_table(man).iloc[0]
        self.assertIn("tied_at_target", bout.metadata_issues)
        self.assertFalse(bout.complete)
        self.assertTrue(fs.fencer_bouts(man).touches_for.isna().all())

    def test_complete_small_sequence_has_valid_phase_denominators(self):
        man = make_man([(1, 0), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1)], bout_format="individual_5")
        own = fs.fencer_bouts(man).iloc[0]
        self.assertEqual(own.start5_for, 4)
        self.assertEqual(own.close5_for, 4)
        self.assertEqual(own.start5_n + own.close5_n, 10)
        self.assertEqual(own.t1_n + own.t2_n + own.t3_n, 6)
        self.assertTrue(own.first_scorer)
        self.assertTrue(own.last_scorer)
        self.assertTrue(own.comeback_eligible)
        summary = fs.aggregate(fs.fencer_bouts(man).iloc[:1])
        self.assertEqual(summary["start_n"], 5)
        self.assertEqual(summary["n_bouts_decided"], 1)

    def test_single_touch_time_finish_does_not_crash(self):
        man = make_man([(1, 0)], bout_format="individual_5", completion_reason="time")
        own = fs.fencer_bouts(man).iloc[0]
        self.assertEqual(own.n_touches, 1)
        self.assertEqual(own.as_den + own.ac_den + own.a2c_den, 0)
        self.assertEqual(own.start5_n, 1)
        self.assertEqual(own.close5_n, 1)

    def test_unknown_start_is_not_reconstructed_from_zero(self):
        rec = fs.reconstruct_sequence(np.array([28, 29]), np.array([30, 30]))
        self.assertEqual(rec["seq"], "L")
        self.assertEqual(rec["anchor_left"], 28)
        self.assertIsNone(rec["start_left"])
        self.assertFalse(rec["sequence_complete"])

    def test_invalid_scores_are_retained_as_unknown_not_cast_to_points(self):
        man = make_man([(-1, -1, "double"), ("bad", 4, "left"), (0, 77, "right")])
        self.assertEqual(man.flag.tolist(), ["invalid_score"] * 3)
        bout = fs.bouts_table(man).iloc[0]
        self.assertEqual(bout.n_invalid_scores, 3)
        self.assertEqual(bout.final_score, "?")
        self.assertFalse(bout.complete)
        self.assertTrue(fs.fencer_bouts(man).touches_for.isna().all())

    def test_conflicting_states_without_id_do_not_choose_a_winner(self):
        man = make_man([(1, 0), (0, 1), (5, 3)], bout_format="individual_5", winner_side="left")
        bout = fs.bouts_table(man).iloc[0]
        self.assertTrue(bout.identity_ambiguous)
        self.assertEqual(bout.seq, "")
        self.assertTrue(pd.isna(bout.winner))
        self.assertFalse(bout.complete)

    def test_conflicting_winner_metadata_is_not_resolved_arbitrarily(self):
        rows = clips([(1, 0), (5, 3)], bout_format="individual_5", match_id="m1")
        rows[0]["winner_side"] = "left"
        rows[1]["winner_side"] = "right"
        bout = fs.bouts_table(manifest.build_manifest(rows, weapon=None)).iloc[0]
        self.assertIn("conflicting_winners", bout.metadata_issues)
        self.assertFalse(bout.complete)
        self.assertTrue(pd.isna(bout.winner))

    def test_source_bout_ids_are_preserved_and_separate_groups(self):
        rows = clips([(5, 3)], bout_id="b1") + clips([(3, 5)], bout_id="b2")
        man = manifest.build_manifest(rows, weapon=None)
        self.assertEqual(set(man.source_bout_id), {"b1", "b2"})
        self.assertEqual(len(fs.bouts_table(man)), 2)

    def test_legacy_id_is_preserved_without_metadata(self):
        man = make_man([(1, 0), (2, 0)])
        self.assertEqual(man.bout_id.iloc[0], "test2026|A|B")
        self.assertEqual(fs.bouts_table(man).bout_id.iloc[0], man.bout_id.iloc[0])

    def test_weapon_collision_ids_survive_filtering(self):
        rows = clips([(1, 0)]) + clips([(1, 0)])
        rows[-1]["weapon"] = "epee"
        man = manifest.build_manifest(rows, weapon=None)
        self.assertEqual(man.bout_id.nunique(), 2)
        foil = man[man.weapon == "foil"]
        self.assertEqual(fs.bouts_table(foil).bout_id.iloc[0], foil.bout_id.iloc[0])

    def test_nested_result_mutation_invalidates_all_cached_aggregations(self):
        man = make_man([(4, 3)], bout_format="individual_5", result={"winner": "A"})
        before = fs.population_stats(man, min_touches=0)
        self.assertEqual(before.loc["A", "bouts_won"], 1)
        man.iloc[0]["result"]["winner"] = "B"
        after = fs.population_stats(man, min_touches=0)
        self.assertEqual(after.loc["A", "bouts_lost"], 1)
        self.assertNotEqual(fs.bouts_table(man).winner.iloc[0], "A")

    def test_population_empty_above_threshold_and_json_profile(self):
        man = make_man([(1, 0), (5, 3)], bout_format="individual_5")
        self.assertTrue(fs.population_stats(man, min_touches=10000).empty)
        prof = fs.fencer_profile(man, "A", n_perm=5)
        self.assertEqual(prof["schema_version"], 2)
        json.dumps(fs.to_jsonable(prof), allow_nan=False)
        self.assertIn("evidencia insuficiente", fs.profile_markdown(prof))
        self.assertIn("most_touches", fs.top_lists(man, min_touches=10000))

    def test_empty_manifest_builder_and_aggregate(self):
        man = manifest.build_manifest([], weapon=None)
        self.assertTrue(fs.bouts_table(man).empty)
        self.assertEqual(fs.population_baseline(man)["touches"], 0)
        self.assertTrue(pd.isna(fs.population_baseline(man)["bout_win_pct"]))

    def test_permutation_exact_expectation_uses_segment_length(self):
        fb = pd.DataFrame({"seq": ["LLRR"], "known": ["1111"]})
        self.assertEqual(fs.permutation_test(fb, n_perm=5)["expected"], 0.5)

    def test_completion_without_scoring_reason_does_not_invent_winner(self):
        for reason in (None, "disqualification", "abandonment", "referee_decision"):
            with self.subTest(reason=reason):
                man = make_man([(4, 3)], bout_format="individual_5", is_complete=True, completion_reason=reason)
                bout = fs.bouts_table(man).iloc[0]
                self.assertTrue(bout.complete)
                self.assertTrue(pd.isna(bout.winner))
                self.assertEqual(fs.fencer_bouts(man).result.tolist(), ["?", "?"])

    def test_last_double_never_marks_legacy_sequence_complete(self):
        rows = clips([(1, 0, "left"), (2, 0, "left"), (3, 1, "double")], bout_format="individual_5", completion_reason="time")
        for row in rows:
            row["weapon"] = "epee"
        man = manifest.build_manifest(rows, weapon=None)
        bout = fs.bouts_table(man).iloc[0]
        self.assertTrue(bout.path_complete)
        self.assertFalse(bout.sequence_complete)
        self.assertEqual(bout.seq, "LL")
        own = fs.fencer_bouts(man).iloc[0]
        self.assertTrue(own.path_metrics_known)
        self.assertFalse(own.phase_metrics_known)
        self.assertTrue(pd.isna(own.last_scorer))

    def test_classifier_direct_api_retains_discriminator(self):
        from fencingly_v2.bout_formats import classify_bout
        result = classify_bout(dict(tournament_id="test2026", fotl_name="A", fotr_name="B", left_score=15,
                                    right_score=12, bout_format="individual_15", match_id="m1"))
        self.assertEqual(result["identity_source"], "match_id")
        self.assertEqual(result["identity_confidence"], "explicit")
        self.assertTrue(result["is_complete"])

    def test_explicit_result_end_does_not_fabricate_missing_path(self):
        man = make_man([(1, 0)], bout_format="individual_15", end_left=15, end_right=12, winner="A")
        bout = fs.bouts_table(man).iloc[0]
        self.assertTrue(bout.complete)
        self.assertEqual((bout.end_left, bout.end_right), (15, 12))
        self.assertFalse(bout.sequence_complete)
        own = fs.fencer_bouts(man).iloc[0]
        self.assertEqual((own.touches_for, own.touches_against), (15, 12))
        self.assertEqual(own.close5_n, 0)
        self.assertFalse(own.comeback_eligible)

    def test_observed_complete_comeback_retains_its_true_denominator(self):
        man = make_man([(0, 1), (0, 2), (0, 3), (1, 3), (2, 3), (3, 3), (4, 3), (5, 3)], bout_format="individual_5")
        fb = fs.fencer_bouts(man)
        own = fb.iloc[0]
        self.assertTrue(own.comeback)
        self.assertTrue(own.comeback_eligible)
        self.assertEqual(own.max_deficit_overcome, 3)
        summary = fs.aggregate(fb.iloc[:1])
        self.assertEqual(summary["comeback_rate"], 1)
        self.assertEqual(summary["bouts_trailed3"], 1)
        self.assertEqual(summary["n_bouts_comeback_eligible"], 1)

    def test_known_relay_without_start_has_unknown_personal_metrics(self):
        man = make_man([(9, 9), (10, 9)], bout_format="team_relay", relay_index=2)
        bout = fs.bouts_table(man).iloc[0]
        self.assertTrue(bout.complete)
        self.assertEqual(bout.target_score, 10)
        self.assertEqual(bout.statistics_scope, "unknown")
        self.assertTrue(pd.isna(bout.start_left))
        fb = fs.fencer_bouts(man)
        self.assertTrue(fb.touches_for.isna().all())
        self.assertEqual(fs.aggregate(fb)["n_ordered_touches"], 0)


if __name__ == "__main__":
    unittest.main()
