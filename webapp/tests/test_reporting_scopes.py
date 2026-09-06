from __future__ import annotations
import contextlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from fencingly_v2 import bout_time as BT, card_pdf as CARD, coach_panel as CP
from fencingly_v2 import dossier as DS, fencer_stats as FS, fencer_video_profile as VP, psychology as PS

try:
    import fitz
except ImportError:  # PyMuPDF solo hace falta para inspeccionar el PDF, no para generarlo.
    fitz = None

AUDIT = Path(os.environ.get("FENCINGLY_REPORT_AUDIT_DIR", str(Path(__file__).resolve().parents[2] / "agents" / "audit_reporting_20260905")))


def manifest(scores, **metadata):
    rows = []
    previous = metadata.get("start_left", 0), metadata.get("start_right", 0)
    for i, score in enumerate(scores):
        left, right = score[:2]
        touch = score[2] if len(score) > 2 else ("left" if left is not None and left > previous[0] else "right")
        row = dict(clip_id=f"{metadata.get('match_id', 'sample')}_{i}", tournament_id="sample2026", year=2026,
                   weapon="foil", gender="female", fotl_name="A", fotr_name="B", left_score=left,
                   right_score=right, touch=touch, phrase_idx=i, label_ok=True, flag="ok", download_url=None)
        row.update(metadata)
        rows.append(row)
        previous = left, right
    return PS.reporting_manifest(pd.DataFrame(rows))


def dossier(man):
    return DS.compute_stats("A", man, clip_stats_df=pd.DataFrame(columns=["clip_id"]),
                            taxonomy_df=pd.DataFrame(columns=["clip_id"]), tournaments_df=pd.DataFrame(columns=["tournament_id"]))


def timed(man, clocks=None):
    clocks = clocks or [170 - i * 10 for i in range(len(man))]
    ocr = pd.DataFrame(dict(clip_id=man.clip_id, clock_s_at_touch=clocks, period=1))
    return BT.touch_features(BT.from_notebook(ocr, man))


def video_rows(n=30, **values):
    rows = []
    for i in range(n):
        row = dict(clip_id=f"v{i}", side="L", fencer_name="A", opponent_name="B", tournament_id="sample2026",
                   bout_id="sample2026|A|B", phrase_idx=i, scored=(i % 2 == 0), gender="female", weapon="foil",
                   bout_format="unknown", statistics_scope="unknown")
        row.update(values)
        rows.append(row)
    return pd.DataFrame(rows)


class ReportingScopesTests(unittest.TestCase):
    def setUp(self):
        FS._CACHE.clear()
        PS._CACHE.clear()

    def test_partial_individual15_is_not_poule_winner_or_matchpoint(self):
        man = manifest([(1, 0), (5, 3)], bout_format="individual_15")
        s = dossier(man)
        b = s["bouts"].iloc[0]
        self.assertEqual(b.bout_format, "individual_15")
        self.assertFalse(b.complete)
        self.assertFalse(b.outcome_known)
        self.assertEqual(b.result, "?")
        self.assertTrue(pd.isna(b.margin))
        self.assertEqual(s["k"]["n_evaluable"], 0)
        self.assertEqual(s["k"]["matchpoint_n"], 0)
        self.assertEqual(s["k"]["touch_clip_n"], 2)
        self.assertEqual(s["k"]["touch_clip_rate"], 1.0)

    def test_unknown14_14_has_no_outcome_or_pressure(self):
        man = manifest([(14, 13), (14, 14)])
        s = dossier(man)
        self.assertEqual(s["bouts"].iloc[0].bout_format, "unknown")
        self.assertEqual(s["k"]["n_evaluable"], 0)
        self.assertEqual(s["k"]["matchpoint_n"], 0)
        p = PS.psych_profile(man, "A", min_touches_pop=0)
        self.assertEqual(p["metrics"]["p1414_n"], 0)
        self.assertEqual(p["metrics"]["clutch_n"], 0)
        self.assertTrue(pd.isna(p["metrics"]["win_rate"]))
        self.assertEqual(p["metrics"]["n_evaluable"], 0)

    def test_relay_keeps_seven_two_contribution_not_team_victory(self):
        man = manifest([(29, 30), (35, 32)], bout_format="team_relay", relay_index=7,
                       match_id="relay", start_left=28, start_right=30)
        s = dossier(man)
        b = s["bouts"].iloc[0]
        self.assertEqual(b.statistics_scope, "relay")
        self.assertEqual((b.observed_points_for, b.observed_points_against), (7, 2))
        self.assertEqual(b.observed_score, "7-2")
        self.assertEqual(b.score, "35-32")
        self.assertEqual(b.result, "?")
        self.assertTrue(pd.isna(b.margin))
        self.assertEqual(s["k"]["matchpoint_n"], 0)
        p = PS.psych_profile(man, "A", min_touches_pop=0)
        self.assertEqual(p["metrics"]["n_evaluable"], 0)
        self.assertEqual(p["metrics"]["n_touches"], 9)

    def test_team_match_does_not_assign_personal_points(self):
        s = dossier(manifest([(45, 39)], bout_format="team_match", match_id="team"))
        b = s["bouts"].iloc[0]
        self.assertEqual(b.statistics_scope, "team_match")
        self.assertFalse(b.outcome_known)
        self.assertTrue(pd.isna(b.observed_points_for))
        self.assertEqual(s["k"]["touch_clip_n"], 1)

    def test_gap_cannot_create_runs_or_psychology(self):
        man = manifest([(0, 3), (4, 4), (15, 14)], bout_format="individual_15")
        s = dossier(man)
        self.assertTrue(pd.isna(s["bouts"].iloc[0].max_run_won))
        self.assertTrue(s["k"]["comebacks"].empty)
        p = PS.psych_profile(man, "A", min_touches_pop=0)
        m = p["metrics"]
        self.assertEqual(m["comeback3_n"], 0)
        self.assertEqual(m["after2_n"], 0)
        self.assertEqual(m["n_phase_evaluable"], 0)
        self.assertTrue(pd.isna(m["streak_max"]))
        self.assertEqual(m["n_touches"], 29)
        self.assertNotIn("se hunde", PS.psych_markdown(p))

    def test_double_is_atomic_and_breaks_adjacency(self):
        man = manifest([(0, 0, None), (1, 1, "double"), (1, 2, "right")], weapon="epee", bout_format="individual_5")
        tt = PS.touch_table(man)
        own = tt[tt.fencer.eq("A")]
        self.assertEqual(own.kind.tolist(), ["double", "single"])
        self.assertEqual(own.own_points.sum(), 1)
        self.assertEqual(own.opp_points.sum(), 2)
        self.assertFalse(own.prev_known.any())
        self.assertEqual(FS.fencer_bouts(man).iloc[0].n_touches, 3)
        self.assertEqual(len(FS.fencer_bouts(man).iloc[0].seq), 1)

    def test_event_context_uses_relay_start_and_original_side(self):
        man = manifest([(29, 30), (30, 30)], bout_format="team_relay", relay_index=7,
                       match_id="relay", start_left=28, start_right=30)
        tt = PS.touch_table(man)
        right = tt[tt.fencer.eq("B")].iloc[0]
        self.assertEqual((right.my_before, right.op_before), (30, 28))
        self.assertEqual(right.own, 0)

    def test_population_keeps_formats_and_genders_separate(self):
        a = manifest([(1, 0), (5, 3)], bout_format="individual_15", match_id="i15")
        b = manifest([(1, 0), (5, 3)], bout_format="individual_5", gender="male", match_id="i5")
        c = manifest([(29, 30), (35, 32)], bout_format="team_relay", relay_index=7,
                     start_left=28, start_right=30, match_id="relay")
        man = pd.concat([a, b, c], ignore_index=True)
        pop = DS.population_table(man, min_touches=0)
        own = pop.loc[["A"]]
        self.assertEqual(len(own), 3)
        self.assertEqual(set(own.statistics_scope), {"individual", "relay"})
        self.assertEqual(set(own.gender), {"female", "male"})
        self.assertEqual(int(own.n_evaluable.sum()), 1)
        psycho = PS.population_psych(man, min_touches_pop=0)
        self.assertEqual(len(psycho.loc[["A"]]), 3)
        self.assertTrue(pd.isna(PS.psych_profile(man, "A", min_touches_pop=0)["metrics"]["win_rate"]))

    def test_legacy_tournament_inference_does_not_restore_results(self):
        man = manifest([(15, 10)])
        man["event_format"] = "direct_elimination"
        man["comp_type_es"] = "Copa del Mundo"
        man["bout_to"] = 15
        s = dossier(man)
        self.assertEqual(s["bouts"].iloc[0].bout_format, "unknown")
        self.assertEqual(s["k"]["n_evaluable"], 0)
        self.assertTrue(pd.isna(s["k"]["bout_wr"]))

    def test_psych_cache_invalidated_by_dataframe_mutation(self):
        man = manifest([(1, 0), (2, 0)], bout_format="individual_15")
        first = PS.touch_table(man)
        man.loc[man.index[-1], ["left_score", "right_score", "touch"]] = [1, 1, "right"]
        second = PS.touch_table(man)
        self.assertEqual(first[first.fencer.eq("A")].own.sum(), 2)
        self.assertEqual(second[second.fencer.eq("A")].own.sum(), 1)

    def test_unknown_period_or_format_does_not_invent_elapsed_time(self):
        self.assertIsNone(VP.bout_elapsed_s(None, 100))
        self.assertIsNone(VP.bout_elapsed_s(3, 10))
        self.assertEqual(VP.bout_elapsed_s(3, 10, "individual_15", "individual", "foil"), 530)
        d = timed(manifest([(14, 13), (14, 14)]))
        self.assertTrue(d.elapsed_s.isna().all())
        self.assertFalse(d.last_minute_bout.any())
        profile = BT.fencer_time_profile(d, "A", min_clips=1)
        self.assertEqual(profile["touch_clip_n"], 2)
        self.assertEqual(profile["touch_clip_rate"], .5)
        self.assertEqual(profile["n_elapsed_known"], 0)

    def test_time_population_rejects_old_winner_table(self):
        man = manifest([(1, 0), (2, 0)])
        d = timed(man)
        legacy = pd.DataFrame([dict(bout_id=man.bout_id.iloc[0], winner="A", complete=True, format="a15")])
        result = BT.population_time(d, legacy)
        self.assertEqual(result["n_evaluable"], 0)
        self.assertTrue(pd.isna(result["winner_share"]))
        self.assertEqual(result["observed_left_touch_rate"]["n_evaluable"], 2)

    def test_unknown_labels_are_not_defeats_in_time_profile(self):
        man = manifest([(0, 0, None), (1, 1, "double")], weapon="epee", bout_format="individual_5")
        p = BT.fencer_time_profile(timed(man), "A", min_clips=1)
        self.assertEqual(p["touch_clip_n"], 0)
        self.assertTrue(pd.isna(p["share_all"]))

    def test_timeline_preserves_double_gap_and_unknown_time(self):
        man = manifest([(0, 0, None), (1, 1, "double"), (4, 3, "left")], weapon="epee", bout_format="individual_5")
        d = timed(man, [170, None, 120])
        table = BT.bout_timeline_table(d, man.bout_id.iloc[0], man)
        self.assertEqual(table.kind.tolist(), ["observed_anchor", "double", "gap"])
        self.assertTrue(pd.isna(table.loc[table.kind.eq("double"), "elapsed_s"].iloc[0]))
        self.assertTrue(table.elapsed_estimated_s.isna().all())
        self.assertEqual(table.loc[table.kind.eq("gap"), "left_delta"].iloc[0], 3)

    def test_empty_touch_table_has_stable_schema(self):
        man = manifest([(0, 0, None)], bout_format="individual_15").iloc[:0]
        tt = PS.touch_table(man)
        self.assertTrue(tt.empty)
        met = PS.fencer_metrics(tt, FS.fencer_bouts(man))
        self.assertEqual(met["n_evaluable"], 0)
        self.assertTrue(pd.isna(met["streak_max"]))

    def test_missing_numeric_is_not_a_real_zero(self):
        df = CP.add_derived(video_rows(2, scored=None, n_valid_lights=None, fw_main_action=None))
        for col in ("fw_is_carrera", "fw_touch_in_lunge", "aw_parry_b", "lights2", "scored_b"):
            self.assertTrue(df[col].isna().all(), col)
        self.assertEqual(CP._fmt("{:.1f}", 0), "0.0")
        self.assertEqual(CP._fmt("{:.1f}", None), "nd")
        self.assertEqual(CARD._number(0), "0.00")
        self.assertEqual(CARD._number(None), "n/d")

    def test_coach_minimum_uses_unique_clips_and_keeps_label_rates(self):
        df = pd.concat([video_rows(15, scored=True)] * 4, ignore_index=True)
        result = CP.coach_summary(df, "A")
        self.assertEqual(result["n_clips"], 15)
        self.assertEqual(result["n_evaluable"], 15)
        self.assertEqual(result["touch_clip_rate"], 1)
        self.assertFalse(result["eligible"])
        self.assertFalse(result["strengths"])
        self.assertFalse(any(m["pct"] is not None for m in result["metrics"]))

    def test_coach_does_not_fallback_to_other_gender_or_format(self):
        own = video_rows(30, bout_format="individual_15", statistics_scope="individual", fw_g_bounce=.1)
        other = video_rows(50, fencer_name="C", gender="male", bout_format="individual_5", statistics_scope="individual", fw_g_bounce=.9)
        other["clip_id"] = "op" + other.clip_id
        result = CP.coach_summary(pd.concat([own, other], ignore_index=True), "A")
        self.assertEqual(result["population"]["n_clips"], 0)
        metric = next(m for m in result["metrics"] if m["key"] == "fw_g_bounce")
        self.assertAlmostEqual(metric["value"], .1)
        self.assertIsNone(metric["pct"])

    def test_gender_missing_remains_unknown(self):
        df = video_rows(2)
        df.loc[0, "gender"] = None
        result = CP.fill_gender(df)
        self.assertEqual(result.loc[0, "gender"], "unknown")

    def test_video_minimum_is_unique_clips_not_rows(self):
        df = pd.concat([video_rows(15)] * 4, ignore_index=True)
        with self.assertWarns(UserWarning):
            self.assertIsNone(VP.video_profile("A", df, None))

    def test_video_unknown_values_and_legacy_are_explicit(self):
        result = VP.video_profile("A", video_rows(30, scored=None), None)
        self.assertEqual(result["n_clips"], 30)
        self.assertEqual(result["n_evaluable"], 0)
        self.assertIsNone(result["scored_rate"])
        self.assertIsNone(result["ground"]["frac_gained"])
        self.assertFalse(result["cache_verified"])
        self.assertFalse(result["terrain"])
        text = VP.video_profile_markdown(result)
        self.assertIsNone(re.search(r"\b(?:nan|none)\b", text, re.I))
        json.dumps(result, allow_nan=False, default=lambda x: x.item())

    def test_video_reference_uses_only_compatible_stratum(self):
        own = video_rows(30, bout_format="individual_15", statistics_scope="individual", dist_prep_m=2.0)
        other = video_rows(40, fencer_name="C", gender="male", bout_format="team_relay", statistics_scope="relay", dist_prep_m=5.0)
        result = VP.video_profile("A", own, None, population_df=other)
        self.assertEqual(result["population"]["n_rows"], 0)

    def test_card_does_not_train_typology_or_infer_final_victory(self):
        man = manifest([(1, 0), (5, 3)], bout_format="individual_15")
        with patch.object(CARD.MU, "get_typology", side_effect=AssertionError("training forbidden")):
            data = CARD.card_data("A", man, opponent="B", cs=pd.DataFrame(columns=["clip_id", "fencer_name"]))
        self.assertEqual(data["n_evaluable"], 0)
        self.assertEqual(data["profile"]["observed_clips"]["n_evaluable"], 2)
        self.assertEqual(data["matchup"]["h2h"]["n_evaluable"], 0)


class ReportingEdgeCasesTests(unittest.TestCase):
    def test_missing_scores_year_and_labels_render_as_unknown(self):
        man = manifest([(None, None, None)], year=None)
        s = dossier(man)
        text = DS.dossier_markdown("A", man, stats=s)
        self.assertEqual(s['k']['touch_clip_n'], 0)
        self.assertTrue(pd.isna(s['bouts'].iloc[0].my_final))
        self.assertIsNone(re.search(r"\b(?:nan|none)\b", text, re.I))
        text = CARD.card_markdown("A", man, cs=pd.DataFrame(columns=['clip_id', 'fencer_name']), data_version={'json_date': None, 'n_clips': np.nan})
        self.assertIsNone(re.search(r"\b(?:nan|none)\b", text, re.I))

    def test_population_exposes_evaluable_bouts_separately_from_groups(self):
        pop = DS.population_table(manifest([(5, 3)]), min_touches=0)
        self.assertEqual(pop.loc['A', 'groups'], 1)
        self.assertEqual(pop.loc['A', 'bouts'], 0)
        self.assertEqual(pop.loc['A', 'n_evaluable'], 0)

    def test_empty_taxonomy_does_not_claim_coverage(self):
        self.assertIsNone(dossier(manifest([(1, 0)]))['txsrc'])

    def test_compact_labels_keep_gender_and_scope_distinguishable(self):
        first = DS._scope_label('2022 | foil | female | unknown | observed_segment')
        other = DS._scope_label('2022 | foil | male | unknown | unknown')
        self.assertNotEqual(first, other)
        self.assertIn('F', first)
        self.assertIn('seg', first)
        self.assertIn('M', other)

    def test_minimal_clip_stats_without_optional_measures(self):
        man = manifest([(1, 0)])
        stats = pd.DataFrame([{'clip_id': man.clip_id.iloc[0], 'fencer_name': 'A'}])
        result = DS.compute_stats('A', man, clip_stats_df=stats, taxonomy_df=pd.DataFrame(columns=['clip_id']),
                                  tournaments_df=pd.DataFrame(columns=['tournament_id']))
        self.assertEqual(result['k']['touch_clip_n'], 1)

    def test_legacy_completion_boolean_is_not_trusted(self):
        man = manifest([(15, 10)])
        man['event_format'] = 'direct_elimination'
        man['bout_to'] = 15
        man['comp_type_es'] = 'Copa'
        man['complete'] = True
        man['winner_side'] = 'left'
        result = dossier(man)
        self.assertEqual(result['k']['n_evaluable'], 0)

    def test_legacy_format_filter_preserves_clip_extraction_status(self):
        man = manifest([(1, 0), (5, 3)])
        man['event_format'] = 'direct_elimination'
        man['bout_to'] = 15
        man['comp_type_es'] = 'Copa'
        man['status'] = ['ok', 'no_lights']
        result = PS.reporting_manifest(man)
        self.assertEqual(result.status.tolist(), ['ok', 'no_lights'])
        self.assertTrue(result.event_format.isna().all())

    def test_empty_video_inputs_keep_schema_and_counts(self):
        result = CP.coach_summary(pd.DataFrame(columns=CP.ID_COLS), 'A')
        self.assertEqual(result['n_clips'], 0)
        self.assertEqual(result['n_evaluable'], 0)
        self.assertIsNone(result['scored_rate'])
        self.assertFalse(result['eligible'])
        with self.assertWarns(UserWarning):
            self.assertIsNone(VP.video_profile('A', pd.DataFrame(columns=['clip_id', 'fencer_name']), None))

    def test_legacy_fencer_rows_without_scope_do_not_enable_psychology(self):
        fb = pd.DataFrame([{'won': True, 'result': 'G', 'seq': 'LLLRRRLLL', 'known': '111111111', 'complete': True}])
        tt = pd.DataFrame([{'own': True, 'known': True, 'prev_known': True}])
        result = PS.fencer_metrics(tt, fb)
        self.assertEqual(result['n_evaluable'], 0)
        self.assertEqual(result['after2_n'], 0)
        self.assertTrue(pd.isna(result['streak_max']))

    def test_time_coherence_accepts_missing_optional_confidence(self):
        result = BT.coherence(timed(manifest([(1, 0), (2, 0)])))
        self.assertEqual(result['n_clips'], 2)
        self.assertEqual(result['n_evaluable'], 0)
        self.assertTrue(pd.isna(result['by_tournament'].clock_conf_mean.iloc[0]))

    def test_confirmed_winner_is_not_rejected_with_unknown_sequence(self):
        man = manifest([(1, 0), (5, 3)], bout_format='individual_5')
        result = BT.population_time(timed(man), FS.bouts_table(man))
        self.assertEqual(result['n_evaluable'], 2)
        self.assertEqual(result['winner_share'], 1)
        self.assertEqual(dossier(man)['k']['n_evaluable'], 1)

    def test_zero_clock_does_not_complete_individual15(self):
        man = manifest([(4, 3)], bout_format='individual_15')
        data = timed(man, [0])
        self.assertTrue(data.time_expired.iloc[0])
        self.assertFalse(data.is_complete.iloc[0])
        self.assertFalse(data.last_minute_bout.iloc[0])

    def test_end_of_individual5_clock_stays_in_third_minute(self):
        man = manifest([(4, 3)], bout_format='individual_5')
        data = timed(man, [0])
        self.assertEqual(data.minute.iloc[0], 2)
        self.assertEqual(data.elapsed_s.iloc[0], 180)

    def test_video_ocr_unknown_does_not_create_fatigue_or_full_timeline(self):
        own = video_rows(30, score_own=14, score_opp=14)
        clock = pd.DataFrame({'clip_id': own.clip_id, 'clock_s_at_touch': np.linspace(170, 20, 30), 'period': 3})
        p = VP.video_profile('A', own, None, ocr_df=clock)
        self.assertEqual(p['clock']['n_with_clock'], 30)
        self.assertEqual(p['clock']['n_elapsed_known'], 0)
        self.assertFalse(p['clock']['timeline'])
        self.assertEqual(p['clock']['fatigue']['v_peak_fwd_ms']['vs_elapsed']['n'], 0)
        self.assertEqual(p['clock']['last_minute_of_bout']['n'], 0)

    def test_double_is_not_scored_agreement_for_both_sides(self):
        man = manifest([(1, 1, 'double')], weapon='epee')
        cs = pd.DataFrame([dict(clip_id=man.clip_id.iloc[0], fencer_name='A', side='L', scored=False)])
        result = VP.validate_coherence(cs, man, None)
        self.assertEqual(result['scored_vs_touch']['n_evaluable'], 0)
        self.assertIsNone(result['scored_vs_touch']['frac_ok'])

    def test_scoped_profile_does_not_pool_years_or_h2h_formats(self):
        man = pd.concat([manifest([(5, 3)], bout_format='individual_5', match_id='i5'),
                         manifest([(5, 3)], bout_format='individual_15', match_id='i15')], ignore_index=True)
        p = PS.scoped_profile(man, 'A', min_touches_pop=0, n_perm=5)
        self.assertEqual(len(p['by_year']), 2)
        self.assertEqual(len(p['h2h']), 2)
        self.assertEqual(sum(r['n_evaluable'] for r in p['h2h']), 1)

    @unittest.skipIf(fitz is None, "PyMuPDF needed for presentation QA, not PDF generation")
    def test_null_plotters_do_not_crash_or_print_null_literals(self):
        import matplotlib.pyplot as plt
        AUDIT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=AUDIT) as temporary:
            out = Path(temporary)
            summary = CP.coach_summary(video_rows(30, scored=None), 'A')
            CP.plot_coach_panel(summary, out / 'coach.pdf')
            p = VP.video_profile('A', video_rows(30, scored=None), None)
            VP.plot_video_profile(p, out / 'video.pdf')
            fig = BT.plot_minute_winrate({'name': 'A', 'by_minute': {1: {'rate': None, 'n': 0}}}, {}, out / 'time.pdf')
            plt.close(fig)
            for path in out.glob('*.pdf'):
                with fitz.open(path) as doc:
                    text = '\n'.join(page.get_text() for page in doc)
                self.assertIsNone(re.search(r"\b(?:nan|none)\b", text, re.I), path.name)


class ReportingCacheTests(unittest.TestCase):
    def setUp(self):
        AUDIT.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=AUDIT)
        self.root = Path(self.tmp.name)
        self.npz = self.root / "poses"
        self.npz.mkdir()
        self.clip = self.npz / "sample_0.npz"
        self.clip.write_bytes(b"one")
        self.idx = self.npz / "index.csv"
        self.man = manifest([(1, 0)])
        self.man["status"] = "ok"
        self.man.to_csv(self.idx, index=False)
        self.cache = self.root / "cache.csv"
        self.loader = Mock(return_value={"meta": {}, "time_s": None})
        self.fns = {"cs": lambda sample, row: [{"side": "L", "v_peak_fwd_ms": 1.0}, {"side": "R", "v_peak_fwd_ms": 2.0}]}

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, revision="v1"):
        with patch.object(CP, "_modules", return_value=(SimpleNamespace(load_sample=self.loader), self.fns)), patch.object(CP, "_source_fingerprint", return_value=revision):
            return CP.build_video_stats(self.npz, cache_csv=self.cache, verbose=False)

    def test_old_cache_without_key_is_rebuilt(self):
        pd.DataFrame([dict(clip_id="sample_0", side=side, cs_v_peak_fwd_ms=99) for side in ("L", "R")]).to_csv(self.cache, index=False)
        result = self.build()
        self.assertEqual(self.loader.call_count, 1)
        self.assertEqual(result.cs_v_peak_fwd_ms.tolist(), [1, 2])
        self.assertTrue(result.cache_key.notna().all())

    def test_cache_is_reused_only_if_source_index_and_npz_unchanged(self):
        first = self.build()
        second = self.build()
        self.assertEqual(self.loader.call_count, 1)
        self.assertEqual(first.cache_key.tolist(), second.cache_key.tolist())
        third = self.build("v2")
        self.assertEqual(self.loader.call_count, 2)
        self.assertNotEqual(first.cache_key.iloc[0], third.cache_key.iloc[0])

    def test_annotated_legacy_index_still_processes_available_npz(self):
        self.man['event_format'] = 'direct_elimination'
        self.man['bout_to'] = 15
        self.man['comp_type_es'] = 'Copa'
        self.man.to_csv(self.idx, index=False)
        result = self.build()
        self.assertEqual(self.loader.call_count, 1)
        self.assertEqual(len(result), 2)
        self.assertEqual(set(result.bout_format), {'unknown'})

    def test_empty_index_returns_empty_cache_with_schema(self):
        self.man.iloc[:0].to_csv(self.idx, index=False)
        result = self.build()
        self.assertTrue(result.empty)
        self.assertIn('fencer_name', result)
        self.assertEqual(CP.coach_summary(result, 'A')['n_clips'], 0)

    def test_npz_same_size_mtime_but_new_content_invalidates_cache(self):
        first = self.build()
        stamp = self.clip.stat()
        self.clip.write_bytes(b"two")
        os.utime(self.clip, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        second = self.build()
        self.assertEqual(self.loader.call_count, 2)
        self.assertNotEqual(first.cache_key.iloc[0], second.cache_key.iloc[0])

    def test_changed_index_invalidates_cache(self):
        first = self.build()
        self.man["touch"] = "right"
        self.man.to_csv(self.idx, index=False)
        second = self.build()
        self.assertEqual(self.loader.call_count, 2)
        self.assertNotEqual(first.cache_key.iloc[0], second.cache_key.iloc[0])
        self.assertFalse(bool(second.loc[second.side.eq("L"), "scored"].iloc[0]))

    def test_double_label_is_unknown_for_both_fencers(self):
        result = CP._one_clip({}, {"touch": "double"}, {})
        self.assertIsNone(result[0]["scored"])
        self.assertIsNone(result[1]["scored"])


class ReportingDocumentTests(unittest.TestCase):
    @unittest.skipIf(fitz is None, "PyMuPDF needed for presentation QA, not PDF generation")
    def test_unknown_pdf_and_card_render_without_null_text_or_false_record(self):
        AUDIT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=AUDIT) as temporary:
            out = Path(temporary)
            man = manifest([(1, 0), (5, 3)])
            stats = dossier(man)
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                path = DS.build_dossier("A", man, out / "unknown.pdf", stats=stats)
            self.assertIsInstance(path, str)
            exported = pd.read_csv(Path(path).with_suffix('.clips.csv'))
            self.assertTrue({'touch_scored', 'touch_source', 'statistics_scope', 'bout_format', 'outcome_known'} <= set(exported.columns))
            self.assertFalse(exported.outcome_known.any())
            self.assertNotIn("fallo", log.getvalue())
            with fitz.open(path) as doc:
                text = "\n".join(page.get_text() for page in doc)
                self.assertGreaterEqual(len(doc), 8)
            self.assertIsNone(re.search(r"\b(?:nan|none)\b", text, re.I))
            self.assertIn("Sin resultados finales evaluables", text)
            card = CARD.build_card("A", man, out / "card.pdf", opponent="B", cs=pd.DataFrame(columns=["clip_id", "fencer_name"]))
            self.assertIsInstance(card, Path)
            with fitz.open(card) as doc:
                self.assertEqual(len(doc), 4)
                card_text = "\n".join(page.get_text() for page in doc)
            self.assertIsNone(re.search(r"\b(?:nan|none)\b", card_text, re.I))
            self.assertIn("n_evaluable=0", card_text)


if __name__ == "__main__":
    unittest.main()
