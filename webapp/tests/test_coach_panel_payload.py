"""Contrato del payload de entrenador que consume la vista `components/coach`.

Comprueba lo que la interfaz dibuja: temas, base de comparacion por tipo de medida, posicion de trazado, dispersion de
remuestreo, sensibilidad a la escala metrica y deriva por anio. No valida ninguna afirmacion deportiva ni la deteccion.
"""
from __future__ import annotations
import json
import math
import unittest

import numpy as np
import pandas as pd

from fencingly_v2 import coach_panel as CP

YEARS = (2018, 2019, 2021, 2022, 2023)


def clips(n, name, shift=0.0, gender="female", bout_format="individual_15", years=YEARS, seed=0, **overrides):
    """Filas de video_stats sinteticas y deterministas: una por clip, con las columnas que leen METRICS y la deriva."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        year = years[min(len(years) - 1, int(i * len(years) / max(1, n)))]
        era = (year - years[0]) / max(1, years[-1] - years[0])
        row = dict(
            clip_id=f"{name}-{i}", side="L", fencer_name=name, opponent_name="rival", year=year,
            tournament_id=f"cup{year}", bout_id=f"cup{year}|{name}", phrase_idx=i, weapon="foil", gender=gender,
            bout_format=bout_format, statistics_scope="individual", n_valid_lights=1 + (i % 2),
            touch="left" if i % 2 == 0 else "right",
            reporting_version=CP.REPORTING_VERSION, extraction_provenance="declared_temporal_contract",
            # geometria: la anchura de guardia deriva con los anios, y el encuadre tambien (el control de instrumento)
            fw_g_stance_width=1.0 + 0.25 * shift + 0.30 * era + rng.normal(0, 0.05),
            fw_g_hip_height=0.9 - 0.08 * shift + rng.normal(0, 0.04),
            fw_g_knee_front=138 + rng.normal(0, 5),
            fw_step_len_fwd=0.42 + 0.12 * shift + rng.normal(0, 0.05),
            fw_cadence=1.9 + rng.normal(0, 0.2),
            fw_leg_len_img=0.19 + 0.03 * era + rng.normal(0, 0.004),
            fw_main_action="paso_fondo" if i % 3 else "pasos",
            fw_phase_at_touch="fondo" if i % 2 else "guardia",
            aw_h_sho_guard=-0.3 + rng.normal(0, 0.05),
            aw_still_guard=0.05 + rng.normal(0, 0.008),
            aw_arm_first=bool((i + int(10 * shift)) % 3),
            aw_parry=bool(i % 5 == 0),
            cs_action_type="ataque (fondo)" if i % 2 else "contraataque",
            cs_initiative=bool(i % 2),
            cs_torso_img=0.1 + 0.01 * era, cs_height_img=0.30 + 0.05 * era,
            cs_scale_method="allez" if era > 0.5 else "legacy_height",
            cs_scale_confidence=0.25 + 0.4 * era,
            ac_attack=True, ac_ataque_continuo=bool(i % 2), ac_se_para=bool(i % 4 == 0), ac_attack_len_s=1.1 + rng.normal(0, 0.2),
            dc_dist_guard_m=2.5 + 0.2 * shift + 0.2 * era + rng.normal(0, 0.1),
            dc_dist_guard_h=1.5 + 0.12 * shift + 0.12 * era + rng.normal(0, 0.06),
            dc_dist_touch_m=1.4 + rng.normal(0, 0.1), dc_dist_touch_h=0.85 + rng.normal(0, 0.06),
            dc_h_pair_img=0.30 + 0.05 * era,
            dc_control_share=0.5 + 0.08 * shift + rng.normal(0, 0.06),
            dc_pressure_n=float(i % 3), dc_pressure_recv_n=float((i + 1) % 3),
            dc_tempo_n=float(i % 2), dc_tempo_recv_n=float((i + 1) % 2),
            dc_break_n=float(i % 4 == 0), dc_break_recv_n=float(i % 5 == 0),
            dc_touch_in_cq=bool(i % 9 == 0),
        )
        row.update(overrides)
        rows.append(row)
    return pd.DataFrame(rows)


def population(sizes=(45, 44, 43, 46, 42, 41, 47), gender="female", bout_format="individual_15"):
    rng = np.random.default_rng(11)
    return pd.concat([clips(size, f"ref{index}", shift=float(rng.normal(0, 0.35)), gender=gender,
                            bout_format=bout_format, seed=100 + index)
                      for index, size in enumerate(sizes)], ignore_index=True)


def summarise(own, pop=None, name="subject", **kwargs):
    frame = pd.concat([own, pop], ignore_index=True) if pop is not None else own.copy()
    stamp = CP._source_fingerprint()
    frame["cache_source_hash"] = stamp
    frame.attrs["cache_source_hash"] = stamp
    return CP.coach_summary(frame, name, **kwargs)


class CoachThemesTests(unittest.TestCase):
    def test_every_metric_has_exactly_one_theme(self):
        keys = [spec[0] for spec in CP.METRICS]
        themed = [key for keys_of_theme in CP.METRIC_THEMES.values() for key in keys_of_theme]
        self.assertEqual(sorted(keys), sorted(themed))
        self.assertEqual(len(themed), len(set(themed)), "una medida no puede estar en dos temas")

    def test_payload_carries_the_theme_and_keeps_the_legacy_group(self):
        summary = summarise(clips(60, "subject", 0.8), population())
        for metric in summary["metrics"]:
            self.assertIn(metric["theme"], CP.METRIC_THEMES, metric["key"])
            self.assertIn(metric["group"], ("PIES", "MANO", "DISTANCIA"), metric["key"])


class CoachComparisonTests(unittest.TestCase):
    def setUp(self):
        self.summary = summarise(clips(60, "subject", 0.8), population())

    def test_rates_are_placed_against_reference_fencers_not_against_zero_one_clips(self):
        rates = [m for m in self.summary["metrics"] if m["kind"] == "rate" and m["pct"] is not None]
        self.assertTrue(rates, "la muestra deberia situar alguna tasa")
        for metric in rates:
            self.assertEqual(metric["pct_basis"], "reference_fencers", metric["key"])
            self.assertLessEqual(metric["n_reference"], self.summary["population"]["n_fencers"])
        medians = [m for m in self.summary["metrics"] if m["kind"] == "median" and m["pct"] is not None]
        self.assertTrue(medians)
        for metric in medians:
            self.assertEqual(metric["pct_basis"], "reference_clips", metric["key"])
            self.assertEqual(metric["n_reference"], metric["n_pop"])

    def test_direction_and_percentile_never_contradict_each_other(self):
        for metric in self.summary["metrics"]:
            if metric["pct"] is None or metric["direction"] is None:
                continue
            above = metric["direction"] == "above"
            self.assertEqual(above, metric["pct"] > 50, f"{metric['key']}: p{metric['pct']:.0f} vs {metric['direction']}")

    def test_plotting_position_stops_a_tiny_reference_from_reaching_the_extremes(self):
        seven = np.arange(7, dtype=float)
        self.assertAlmostEqual(CP._pct_rank(99.0, seven), 100 - 50 / 7)
        self.assertAlmostEqual(CP._pct_rank(-99.0, seven), 50 / 7)
        many = np.arange(400, dtype=float)
        self.assertGreater(CP._pct_rank(1e6, many), 99.8)
        self.assertIsNone(CP._pct_rank(1.0, []))
        self.assertIsNone(CP._pct_rank(None, seven))

    def test_resampling_spread_stays_inside_the_axis_and_narrows_with_more_clips(self):
        reference = np.random.default_rng(3).normal(0, 1, 600)
        few = np.random.default_rng(4).normal(0.6, 1, 10)
        many = np.random.default_rng(5).normal(0.6, 1, 300)
        narrow = CP._pct_spread(many, reference, "median", np.random.default_rng(0))
        wide = CP._pct_spread(few, reference, "median", np.random.default_rng(0))
        for band in (narrow, wide):
            self.assertEqual(len(band), 2)
            self.assertLessEqual(band[0], band[1])
            self.assertGreaterEqual(band[0], 0.0)
            self.assertLessEqual(band[1], 100.0)
        self.assertLess(narrow[1] - narrow[0], wide[1] - wide[0], "10 clips no pueden situarse tan firme como 300")
        self.assertIsNone(CP._pct_spread([1.0], reference, "median", np.random.default_rng(0)))

    def test_previously_discarded_statistics_now_travel_with_every_placed_metric(self):
        placed = [m for m in self.summary["metrics"] if m["pct"] is not None]
        self.assertTrue(placed)
        for metric in placed:
            self.assertIsNotNone(metric["pct_of_mean"], metric["key"])
            self.assertIsNotNone(metric["pct_spread"], metric["key"])
            self.assertIsNotNone(metric["p_value"], metric["key"])
            self.assertIn(metric["p_value_kind"], ("binomial_vs_reference_rate", "mann_whitney_two_sided"))
            self.assertGreaterEqual(metric["p_value"], 0.0)
            self.assertLessEqual(metric["p_value"], 1.0)
        self.assertEqual(self.summary["comparison"]["p_value_correction"], "none")
        self.assertEqual(self.summary["comparison"]["spread_kind"], "resample_of_own_clips_not_confidence_interval")

    def test_higher_is_stays_neutral_and_no_strength_is_certified(self):
        self.assertTrue(all(metric["higher_is"] == "neutral" for metric in self.summary["metrics"]))
        self.assertFalse(self.summary["strengths"])
        self.assertFalse(self.summary["weaknesses"])
        self.assertEqual(self.summary["summary_kind"], "observations_of_sample")

    def test_without_a_compatible_reference_nothing_is_placed(self):
        other = population(gender="male", bout_format="individual_5")
        other["clip_id"] = "x" + other["clip_id"]
        summary = summarise(clips(60, "subject", 0.8), other)
        self.assertEqual(summary["population"]["n_clips"], 0)
        self.assertFalse(summary["comparison"]["eligible"])
        self.assertEqual(summary["comparison"]["n_comparable"], 0)
        for metric in summary["metrics"]:
            self.assertIsNone(metric["pct"], metric["key"])
            self.assertIsNone(metric["pct_spread"], metric["key"])
            self.assertIsNone(metric["p_value"], metric["key"])
            self.assertIsNone(metric["pct_scale_band"], metric["key"])
        self.assertFalse(summary["signature"])


class CoachSignatureTests(unittest.TestCase):
    def test_signature_only_keeps_positions_that_survive_their_own_resampling(self):
        summary = summarise(clips(60, "subject", 0.9), population())
        by_key = {metric["key"]: metric for metric in summary["metrics"]}
        self.assertLessEqual(len(summary["signature"]), CP.SIGNATURE_MAX)
        for item in summary["signature"]:
            metric = by_key[item["key"]]
            self.assertGreaterEqual(abs(metric["pct"] - 50), CP.SIGNATURE_MIN_DISTANCE)
            self.assertGreaterEqual(metric["n_evaluable"], CP.SIGNATURE_MIN_CLIPS)
            low, high = metric["pct_spread"]
            self.assertTrue(low > 50 or high < 50, f"{item['key']}: el recorrido {low:.0f}-{high:.0f} cruza el centro")
        distances = [item["distance"] for item in summary["signature"]]
        self.assertEqual(distances, sorted(distances, reverse=True))
        for key in summary["signature_held_back"]:
            metric = by_key[key]
            low, high = metric["pct_spread"] or (50.0, 50.0)
            self.assertTrue(metric["n_evaluable"] < CP.SIGNATURE_MIN_CLIPS or (low <= 50 <= high), key)
            self.assertNotIn(key, [item["key"] for item in summary["signature"]])


class CoachScaleTests(unittest.TestCase):
    def setUp(self):
        self.summary = summarise(clips(60, "subject", 0.8), population())
        self.by_key = {metric["key"]: metric for metric in self.summary["metrics"]}

    def test_only_metre_measures_depend_on_the_assumed_stature(self):
        for metric in self.summary["metrics"]:
            expected = CP.SCALE_KIND_BY_UNIT.get(metric["unit"], "scale_free")
            self.assertEqual(metric["scale_kind"], expected, metric["key"])
            if expected == "assumed_stature_metres":
                self.assertEqual(metric["scale_relative"], CP.SCALE_REL_POPULATION_MEAN, metric["key"])
            else:
                self.assertIsNone(metric["scale_relative"], metric["key"])
                self.assertIsNone(metric["pct_scale_band"], metric["key"])

    def test_the_scale_band_brackets_the_position_of_a_metre_measure(self):
        metric = self.by_key["dc_dist_guard_m"]
        self.assertIsNotNone(metric["pct"])
        low, high = metric["pct_scale_band"]
        self.assertLessEqual(low, metric["pct"] + 1e-6)
        self.assertGreaterEqual(high, metric["pct"] - 1e-6)
        self.assertGreater(high - low, 0.0, "una escala supuesta no puede dejar la posicion exacta")
        self.assertEqual(metric["dimensionless_key"], "dc_dist_guard_h")

    def test_the_declared_scale_block_names_its_assumption_and_its_target(self):
        scale = self.summary["scale"]
        self.assertEqual(scale["metres_from"], "assumed_population_mean_stature_by_sex")
        self.assertAlmostEqual(scale["relative_uncertainty"], 0.04)
        self.assertAlmostEqual(scale["calibrated_target_relative"], 0.017)
        self.assertEqual(scale["calibrated_target_status"], "target_not_current_state")
        self.assertTrue(scale["body_normalised_unaffected"])


class CoachDriftTests(unittest.TestCase):
    def setUp(self):
        self.own = clips(60, "subject", 0.8)
        self.summary = summarise(self.own, population())

    def test_one_entry_per_year_and_the_clip_counts_add_up(self):
        years = self.summary["by_year"]
        self.assertEqual([entry["year"] for entry in years], sorted(YEARS))
        self.assertEqual(sum(entry["n_clips"] for entry in years), self.summary["n_clips"])
        self.assertEqual(sum(entry["n_clips_pop"] for entry in years), self.summary["population"]["n_clips"])
        self.assertEqual(self.summary["drift"]["year_source"], "declared_index_year")

    def test_each_year_carries_the_instrument_denominators_that_could_explain_the_drift(self):
        for entry in self.summary["by_year"]:
            self.assertIn("leg_length_image_fraction", entry["instrument"])
            self.assertIsNotNone(entry["instrument"]["leg_length_image_fraction"]["value"])
            self.assertGreater(entry["n_scale_methods"], 0)
            self.assertIsNotNone(entry["scale_geometry_share"])
        legs = [entry["instrument"]["leg_length_image_fraction"]["value"] for entry in self.summary["by_year"]]
        self.assertGreater(legs[-1], legs[0], "la muestra sintetica cambia de encuadre: el control debe verlo")

    def test_metre_measures_publish_their_dimensionless_twin_per_year(self):
        for entry in self.summary["by_year"]:
            measure = entry["metrics"]["dc_dist_guard_m"]
            self.assertIsNotNone(measure["value"])
            self.assertIsNotNone(measure["twin_value"], "sin la pareja adimensional no hay control de escala")
            self.assertGreater(measure["twin_n"], 0)
        scale_free = self.summary["by_year"][0]["metrics"]["fw_g_knee_front"]
        self.assertIsNone(scale_free["twin_value"])

    def test_the_year_is_read_from_the_tournament_when_the_index_does_not_declare_it(self):
        own = self.own.drop(columns=["year"])
        summary = summarise(own, population().drop(columns=["year"]))
        self.assertEqual(summary["drift"]["year_source"], "parsed_from_tournament_id")
        self.assertEqual([entry["year"] for entry in summary["by_year"]], sorted(YEARS))

    def test_a_sample_without_any_year_reports_no_drift_instead_of_inventing_one(self):
        own = self.own.drop(columns=["year"]).assign(tournament_id="cup", bout_id="cup|subject")
        pop = population().drop(columns=["year"]).assign(tournament_id="cup", bout_id="cup|ref")
        summary = summarise(own, pop)
        self.assertEqual(summary["drift"]["year_source"], "unavailable")
        self.assertEqual(summary["by_year"], [])

    def test_resolution_is_declared_missing_rather_than_guessed(self):
        self.assertFalse(self.summary["drift"]["resolution_recorded"])
        self.assertGreaterEqual(self.summary["drift"]["min_clips_own"], 1)
        self.assertGreaterEqual(self.summary["drift"]["min_clips_pop"], self.summary["drift"]["min_clips_own"])


class CoachPayloadShapeTests(unittest.TestCase):
    def test_the_whole_payload_is_json_safe_and_free_of_nan(self):
        summary = summarise(clips(60, "subject", 0.8), population())
        text = json.dumps(summary, ensure_ascii=False)
        self.assertNotIn("NaN", text)
        self.assertNotIn("Infinity", text)
        reloaded = json.loads(text)
        self.assertEqual(reloaded["name"], "subject")

        def numbers(node):
            if isinstance(node, dict):
                for value in node.values():
                    yield from numbers(value)
            elif isinstance(node, list):
                for value in node:
                    yield from numbers(value)
            elif isinstance(node, float):
                yield node
        self.assertTrue(all(math.isfinite(value) for value in numbers(reloaded)))

    def test_an_empty_frame_keeps_the_schema_the_view_reads(self):
        summary = CP.coach_summary(pd.DataFrame(columns=CP.ID_COLS), "nobody")
        for key in ("metrics", "signature", "signature_held_back", "by_year", "results"):
            self.assertIsInstance(summary[key], list, key)
        for key in ("comparison", "drift", "scale", "population"):
            self.assertIsInstance(summary[key], dict, key)
        self.assertEqual(summary["n_clips"], 0)
        self.assertFalse(summary["comparison"]["eligible"])

    def test_a_short_sample_is_described_but_never_compared(self):
        summary = summarise(clips(12, "subject", 0.8), population())
        self.assertFalse(summary["eligible"])
        self.assertEqual(summary["comparison"]["n_comparable"], 0)
        self.assertTrue(any(metric["value"] is not None for metric in summary["metrics"]))
        self.assertFalse(summary["signature"])


if __name__ == "__main__":
    unittest.main()
