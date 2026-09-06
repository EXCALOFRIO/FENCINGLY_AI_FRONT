"""Synthetic presentation/contract tests, not accuracy tests for fencing models."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib as mpl

from fencingly_v2 import analysis_pdf as PDF

try:
    import fitz
except ImportError:  # PyMuPDF is QA-only, not a runtime renderer dependency.
    fitz = None


def synthetic_profile(full=False):
    scope = {"weapon": "foil", "gender": "female", "bout_format": "individual_15",
             "statistics_scope": "observed_segment"}
    payload = {
        "schema": "fencingly.analysis.v1", "name": "PERFIL SINTÉTICO · No es evidencia deportiva",
        "filters": {"tournament_id": None, "opponent": None, "bout_id": None},
        "coverage": {"registered_clips": 1216, "processed_clips": 49, "bout_groups": 47, "complete_bouts": 0},
        "scope": scope, "reference_scope": deepcopy(scope),
        "metric_groups": [{"id": "footwork", "label": {"es": "Pies", "en": "Footwork"}, "metrics": [
            {"key": "lunge_length", "label": {"es": "Longitud del fondo", "en": "Lunge length"},
             "value": 1.23456, "unit": "m", "n": 7, "reference_value": 1.11111,
             "reference_n": 23, "percentile": 62.5, "comparison_eligible": True,
             "status": "estimated", "source": "pose_estimate",
             "definition": {"es": "Longitud estimada a partir de pose 2D.", "en": "Estimated length from 2D pose."},
             "reason": None, "interval": [1.05, 1.49], "interval_kind": "iqr"},
            {"key": "missing", "label": {"es": "Medida ausente", "en": "Missing measurement"},
             "value": None, "unit": "m/s", "n": 0, "reference_value": None, "reference_n": 0,
             "percentile": None, "status": "unavailable", "source": "pose_estimate",
             "definition": {"es": "Velocidad con soporte válido."},
             "reason": {"es": "No hay articulaciones utilizables."}, "interval": None, "interval_kind": None},
            {"key": "zero", "label": {"es": "Cero observado", "en": "Observed zero"}, "value": 0,
             "unit": "n/clip", "n": 5, "status": "observed", "source": "manifest_label",
             "reference_value": None, "reference_n": None, "percentile": None,
             "definition": {"es": "Un cero real se conserva."}, "interval": None, "interval_kind": None},
        ]}],
        "actions": [], "bouts": [],
        "outcomes": {"known": 0, "unknown": 47, "won": 0, "lost": 0, "touches_for": 217, "touches_against": 206},
        "warnings": [{"code": "fixture", "message": {"es": "FIXTURE SINTÉTICA: controles de presentación, no validación de detección.", "en": "Synthetic fixture."}}],
        "provenance": {"kind": "synthetic_fixture", "source_version": "fixture-1", "generated_at": None,
                       "parameters": {"min_clips": 30, "selection": "test_only"}},
    }
    if not full:
        return payload
    for group_index, label in enumerate(("Brazo", "Distancia", "Ritmo"), 1):
        group = {"id": f"group_{group_index}", "label": {"es": label}, "metrics": []}
        for index in range(8):
            metric = deepcopy(payload["metric_groups"][0]["metrics"][0])
            metric.update(key=f"metric_{group_index}_{index}", label={"es": f"Medida {label.lower()} {index + 1}"},
                          value=round(.27 + index * .14, 4), unit="s" if group_index == 3 else "m",
                          n=11 + index, reference_value=round(.2 + index * .14, 4), interval=None,
                          interval_kind=None)
            group["metrics"].append(metric)
        payload["metric_groups"].append(group)
    payload["actions"] = [
        {"key": f"action_{i}", "label": {"es": label}, "for_count": 4 + i, "against_count": 2 + i,
         "unknown_count": i % 3, "n": 6 + 2 * i + i % 3}
        for i, label in enumerate(("Ataque estimado", "Contraataque estimado", "Parada candidata", "Desconocida",
                                   "Extensión estimada", "Marcha", "Acción larga fuera de selección", "Otra etiqueta"))
    ]
    formats = ("individual_15", "team_match", "team_relay", "cumulative_unknown", "unknown", "individual_5")
    payload["bouts"] = [
        {"id": f"fixture_bout_{i}", "opponent": f"Rival sintético {i + 1}", "tournament_id": "fixture_event",
         "year": None, "format": format_, "complete": format_ in {"team_match", "team_relay"},
         "outcome_known": format_ in {"team_match", "team_relay"}, "result": "won",
         "start_for": 30 if format_ == "team_relay" else None,
         "start_against": 28 if format_ == "team_relay" else None,
         "end_for": 35 if format_ == "team_relay" else 15, "end_against": 33 if format_ == "team_relay" else 14,
         "clip_count": 9 + i, "processed_count": 3 if i != 4 else None}
        for i, format_ in enumerate(formats)
    ]
    return payload


def synthetic_motion():
    points = [{"t": round((i - 10) / 30, 6), "value": None if i == 7 else round(2.4 - .05 * i, 3),
               "observed": i not in {7, 8}, "supported": i != 7, "segment": 0 if i < 10 else 1}
              for i in range(16)]
    frames = []
    for i, t in enumerate((-.2, 0., .16)):
        left = [[.22 + (k % 4) * .025 + i * .01, .16 + (k // 4) * .17, .92] for k in range(17)]
        right = [[.78 - (k % 4) * .025 - i * .01, .16 + (k // 4) * .17, .89] for k in range(17)]
        frames.append({"t": t, "left": left, "right": right, "observed": [i != 1, True],
                       "supported": [True, True], "segment": 0 if i == 0 else 1})
    return {"schema": "fencingly.motion.v1", "clip_id": "FIXTURE · clip sintético seleccionado",
            "time_unit": "s", "time_origin": "touch", "fps": 30, "source_fps": 29.97, "video_url": None,
            "series": [{"key": "distance_m", "label": {"es": "Distancia estimada"}, "unit": "m",
                        "status": "estimated", "definition": {"es": "Separación estimada en imagen."}, "points": points},
                       {"key": "speed", "label": {"es": "Velocidad estimada"}, "unit": "m/s",
                        "status": "estimated", "points": [dict(p, value=None if p["value"] is None else round(p["value"] * .4, 3)) for p in points]},
                       {"key": "extra", "label": {"es": "Serie adicional"}, "unit": "m", "points": []}],
            "pose": {"space": "image_normalized", "width": 1280, "height": 720,
                     "links": [[5, 7], [7, 9], [5, 11], [11, 13], [13, 15], [6, 8], [8, 10]], "frames": frames},
            "events": [{"key": "extension", "label": {"es": "Extensión estimada"}, "status": "estimated",
                        "side": "L", "start": -.15, "end": .1},
                       {"key": "step", "label": {"es": "Paso estimado"}, "status": "estimated",
                        "side": "R", "start": -.2, "end": -.05}],
            "warnings": [], "provenance": {"kind": "synthetic_fixture", "source_version": "fixture-1"}}


def synthetic_bout():
    return {"schema": "fencingly.bout.v1", "bout_id": "fixture_selected_bout", "fencer": "Perfil sintético",
            "opponent": "Rival sintético · fragmento no final", "format": "unknown", "complete": False,
            "outcome_known": False, "result": "won", "video_coverage": "fragments", "axis": "observed_event_index",
            "score_points": [{"index": 0, "for": 0, "against": 0, "known": True, "kind": "anchor", "clip_id": "a"},
                             {"index": 1, "for": 1, "against": 0, "known": True, "kind": "single", "clip_id": "a"},
                             {"index": 2, "for": None, "against": None, "known": False, "kind": "gap", "clip_id": None},
                             {"index": 3, "for": 3, "against": 2, "known": True, "kind": "gap", "clip_id": "b"},
                             {"index": 4, "for": 4, "against": 3, "known": True, "kind": "single", "clip_id": "c"},
                             {"index": 5, "for": 4, "against": 4, "known": True, "kind": "double", "clip_id": "c"}],
            "clips": [{"clip_id": "a", "index": 0, "processed": True, "touch": "left", "video_url": None}],
            "series": [{"key": "distance_m", "label": {"es": "Distancia por clip"}, "unit": "m",
                        "points": [{"index": 0, "value": .8, "clip_id": "a", "n": 12},
                                   {"index": 1, "value": None, "clip_id": "b", "n": 0},
                                   {"index": 4, "value": 1.2, "clip_id": "c", "n": 15}]},
                       {"key": "missing", "label": {"es": "Medida ausente por clip"}, "unit": "s", "points": []}],
            "warnings": [], "provenance": {"kind": "synthetic_fixture", "source_version": "fixture-1"}}


def synthetic_matrix():
    partial = synthetic_profile()
    partial["coverage"]["processed_clips"] = None
    partial["metric_groups"][0]["metrics"][0]["reference_n"] = None
    partial["metric_groups"][0]["metrics"][0]["comparison_eligible"] = False
    full = synthetic_profile(full=True)
    teams = synthetic_profile()
    teams["metric_groups"] = []
    teams["bouts"] = [full["bouts"][2]]
    teams["scope"]["bout_format"] = "team_relay"
    unknown = synthetic_profile()
    unknown["scope"]["bout_format"] = "unknown"
    unknown["bouts"] = [full["bouts"][4]]
    missing = synthetic_profile()
    for _, metric in PDF._flatten(missing):
        metric.update(value=None, n=None, reference_value=None, percentile=None, status="unavailable")
    long_names = synthetic_profile(full=True)
    long_names["name"] = ("Nombre extremadamente largo con apellidos múltiples y caracteres $ literales " * 9).strip()
    for _, metric in PDF._flatten(long_names):
        metric["label"] = {"es": "Etiqueta de métrica extensa " * 14}
        metric["definition"] = {"es": "Definición extensa para comprobar ajuste de glifos y elipsis. " * 20}
    long_names["warnings"] += [{"code": "long", "message": {"es": "Advertencia extensa " * 80}}] * 5
    long_names["filters"] = {"opponent": "Un rival con nombre extenso " * 30,
                             "parameters": {"threshold": .123, "source_count": 12345, "window": [-.7, .1]}}
    long_names["provenance"]["parameters"]["api_token"] = "SENTINEL_SECRET_MUST_NOT_APPEAR"
    other = synthetic_profile()
    other["name"] = "Rival sintético compatible"
    other["metric_groups"][0]["metrics"][0]["value"] = 1.54321
    return {
        "empty": ({}, None, None, None),
        "partial": (partial, None, None, None),
        "full": (full, synthetic_motion(), synthetic_bout(), other),
        "teams": (teams, None, None, None),
        "unknown": (unknown, None, synthetic_bout(), None),
        "missing_metrics": (missing, {}, {}, None),
        "long_names": (long_names, synthetic_motion(), synthetic_bout(), other),
    }


class AnalysisPdfValueTests(unittest.TestCase):
    def test_null_nonfinite_and_bool_are_not_zero(self):
        for value in (None, float("nan"), float("inf"), float("-inf"), True, "0"):
            with self.subTest(value=value):
                self.assertEqual(PDF._number(value), "n/d")
                self.assertEqual(PDF._count(value), "n/d")
        self.assertEqual(PDF._number(0), "0")
        self.assertEqual(PDF._count(0), "0")

    def test_metric_units_are_not_rescaled(self):
        self.assertEqual(PDF._metric_value({"value": .5, "unit": "%", "status": "observed"}), "0,5 %")
        self.assertEqual(PDF._metric_value({"value": None, "unit": "m", "status": "estimated"}), "n/d")
        self.assertEqual(PDF._metric_value({"value": 0, "unit": "m", "status": "estimated"}), "~ 0 m")

    def test_reference_needs_compatibility_and_a_real_denominator(self):
        profile = synthetic_profile()
        metric = profile["metric_groups"][0]["metrics"][0]
        self.assertTrue(PDF._reference_eligible(metric, profile))
        for field, value in (("comparison_eligible", False), ("reference_n", None), ("reference_n", 0),
                             ("reference_value", None), ("status", "unavailable"), ("value", None),
                             ("n", None), ("n", 0), ("n", .5), ("profile_eligible", False), ("unit", None)):
            altered = dict(metric, **{field: value})
            self.assertFalse(PDF._reference_eligible(altered, profile))
        self.assertFalse(PDF._reference_eligible({"reference_value": 1.2, "reference_n": 20}, {}))
        profile["scope"]["gender"] = "unknown"
        self.assertFalse(PDF._reference_eligible(metric, profile))

    def test_matchup_requires_same_definition_unit_scope_and_unique_metric(self):
        profile, other = synthetic_profile(), synthetic_profile()
        a, b = profile["metric_groups"][0]["metrics"][0], other["metric_groups"][0]["metrics"][0]
        self.assertIs(PDF._comparison_metric(a, profile, other, {a["key"]: [b]}), b)
        self.assertIsNone(PDF._comparison_metric(a, profile, other, {a["key"]: [b, b]}))
        for field, value in (("unit", "cm"), ("definition", {"es": "Otra definición"}), ("n", None)):
            changed = dict(b, **{field: value})
            self.assertIsNone(PDF._comparison_metric(a, profile, other, {a["key"]: [changed]}))
        other["scope"]["bout_format"] = "team_relay"
        self.assertIsNone(PDF._comparison_metric(a, profile, other, {a["key"]: [b]}))

    def test_intervals_do_not_invent_confidence_or_levels(self):
        self.assertEqual(PDF._interval_text({"interval": [1, 2]}), "Intervalo (tipo n/d): 1–2")
        self.assertEqual(PDF._interval_text({"interval": [1, 2], "interval_kind": "iqr"}), "Q25–Q75: 1–2")
        self.assertIn("nivel n/d", PDF._interval_text({"interval": [1, 2], "interval_kind": "confidence"}))
        self.assertNotIn("95", PDF._interval_text({"interval": [1, 2], "interval_kind": "confidence"}))
        self.assertIn("no válido", PDF._interval_text({"interval": [2, 1], "interval_kind": "range"}))

    def test_bout_results_never_inferred_from_scores_or_team_relay(self):
        bout = {"end_for": 15, "end_against": 2, "complete": False, "outcome_known": False,
                "result": "won", "format": "individual_15"}
        self.assertEqual(PDF._result_text(bout), "Resultado final n/d")
        bout.update(complete=True, outcome_known=True, format="team_relay")
        self.assertEqual(PDF._result_text(bout), "Resultado final n/d")
        bout["format"] = "unknown"
        self.assertEqual(PDF._result_text(bout), "Resultado final n/d")
        bout["format"] = "individual_15"
        self.assertEqual(PDF._result_text(bout), "Victoria declarada")

    def test_motion_gaps_segments_missing_masks_and_reverse_time_split(self):
        points = [dict(t=i / 30, value=i, observed=True, supported=True, segment=0) for i in range(8)]
        points[2]["value"] = None
        points[4]["segment"] = 1
        points[5]["observed"] = points[5]["supported"] = False
        points[7]["t"] = points[6]["t"] - .1
        runs = PDF._motion_runs(points)
        self.assertEqual([[p["value"] for p in run] for run in runs], [[0, 1], [3], [4], [6], [7]])
        self.assertEqual(len(PDF._motion_runs([{"t": 0, "value": 1, "observed": True},
                                              {"t": .1, "value": 2, "observed": True}])), 2)

    def test_score_gaps_and_nonadjacent_events_split(self):
        runs = PDF._score_runs(synthetic_bout()["score_points"], "for")
        self.assertEqual([[p["index"] for p in run] for run in runs], [[0, 1], [3], [4, 5]])

    def test_page_plan_is_bounded_and_selects_across_families(self):
        self.assertEqual(len(PDF._plan({}, None, None)["pages"]), 2)
        self.assertEqual(len(PDF._plan({}, {}, {})["pages"]), 2)
        profile = synthetic_profile(full=True)
        plan = PDF._plan(profile, synthetic_motion(), synthetic_bout())
        self.assertEqual(len(plan["pages"]), 6)
        self.assertEqual(plan["metrics_shown"], 11)
        selection = PDF._select_metrics(profile, 11)
        self.assertEqual(len({group["id"] for group, metric in selection}), 4)
        for profile, motion, bout, _ in synthetic_matrix().values():
            self.assertTrue(2 <= len(PDF._plan(profile, motion, bout)["pages"]) <= 6)

    def test_all_unavailable_slots_use_one_availability_page(self):
        profile = synthetic_profile(full=True)
        profile["actions"], profile["bouts"] = [], []
        for _, metric in PDF._flatten(profile):
            metric["value"] = None
        plan = PDF._plan(profile, None, None)
        self.assertEqual(len(plan["pages"]), 3)
        self.assertEqual(plan["metrics_shown"], 11)
        self.assertGreater(plan["metrics_total"], plan["metrics_shown"])

    def test_optional_scope_dimensions_and_unknowns_prevent_comparison(self):
        scope = synthetic_profile()["scope"]
        self.assertFalse(PDF._same_scope(dict(scope, category="senior"), dict(scope, category="junior")))
        self.assertFalse(PDF._same_scope(dict(scope, category=None), dict(scope, category=None)))
        self.assertFalse(PDF._same_scope(dict(scope, season="2023"), scope))

    def test_long_time_gap_stays_disconnected_without_inventing_samples(self):
        points = [{"t": 0, "value": 1, "observed": True, "segment": 0},
                  {"t": 1, "value": 2, "observed": True, "segment": 0}]
        self.assertEqual(PDF._motion_runs(points), [[points[0]], [points[1]]])

    def test_spanish_unit_names_do_not_change_numeric_values(self):
        self.assertEqual(PDF._metric_value({"value": .971, "unit": "leg_length", "status": "estimated"}), "~ 0,971 L pierna")
        self.assertEqual(PDF._metric_value({"value": .25, "unit": "fraction"}), "0,25 fracción")
        self.assertEqual(PDF._metric_value({"value": 1}), "1 unidad n/d")
        self.assertEqual(PDF._reason_text("no_processed_clips"), "Sin clips procesados para esta métrica.")

    def test_additive_motion_break_before_is_not_ignored(self):
        points = [{"t": 0, "value": 1, "observed": True, "segment": 0},
                  {"t": .03, "value": 2, "observed": True, "segment": 0, "break_before": True}]
        self.assertEqual(PDF._motion_runs(points), [[points[0]], [points[1]]])

    def test_score_known_is_not_the_same_as_chronology_known(self):
        points = [{"index": 0, "for": 3, "against": 2, "known": False, "score_known": True,
                   "kind": "gap", "connect_previous": False},
                  {"index": 1, "for": 4, "against": 2, "known": True, "kind": "single", "connect_previous": False},
                  {"index": 2, "for": 4, "against": 3, "known": True, "kind": "single", "connect_previous": False}]
        self.assertEqual(PDF._score_runs(points, "for"), [[points[0]], [points[1]], [points[2]]])

    def test_per_joint_masks_and_explicit_confidence_cutoff_are_respected(self):
        frame = {"left": [[.2, .4, .9], [.3, .5, .9], [.4, .6, .9], [.5, .7, .2]],
                 "observed": [True, True], "supported": [True, True],
                 "joint_observed": [[True, False, False, True], []],
                 "joint_supported": [[True, True, False, True], []]}
        points = PDF._pose_joints(frame, {"confidence_min": .3}, 0, "left")
        self.assertEqual(set(points), {0, 1})
        self.assertTrue(points[0][2])
        self.assertFalse(points[1][2])
        self.assertEqual(PDF._pose_joints(frame, {"confidence_min": None}, 0, "left"), {})

    def test_onset_bracket_is_not_labeled_as_a_statistical_ci(self):
        event = {"label": {"es": "Cruce estimado"}, "status": "estimated", "side": "R",
                 "interval_kind": "observation_bracket_not_statistical_ci"}
        description = PDF._event_description(event)
        self.assertIn("intervalo observado, no IC", description)
        self.assertIn("der.", description)
        self.assertTrue(description.startswith("~ "))

    def test_motion_selection_uses_complementary_series_without_rescaling(self):
        motion = {"series": [{"key": "distance_m", "unit": "m"}, {"key": "distance_image_width", "unit": "image_width"},
                             {"key": "L_arm_extension", "unit": "torso_length"}]}
        chosen = PDF._selected_motion_series(motion)
        self.assertEqual([row["key"] for row in chosen], ["distance_m", "L_arm_extension"])
        self.assertIs(chosen[1], motion["series"][2])

    def test_vector_font_widths_not_rounded_raster_pixel_advances(self):
        page = PDF._Page("Prueba", "Fixture", "Nombre", 1, 2)
        try:
            width = page._width("Definición extensa para comprobar ajuste de glifos y elipsi…", 7.4, False)
            self.assertGreater(width, 215)  # 72-dpi hinted Agg underestimates this at about 204 pt.
        finally:
            page.fig.clear()

    def test_motion_source_counts_do_not_fall_back_to_pose_array_length(self):
        motion = synthetic_motion()
        motion["provenance"].update(source_frame_count=1000, prepared_frame_count=20, returned_frame_count=None)
        page = PDF._Page("Prueba", "Fixture", "Nombre", 1, 2)
        try:
            PDF._motion_page(page, motion)
            text = "\n".join(artist.get_text() for artist, _ in page.text_artists)
            self.assertIn("1000 / 20 / n/d", text)
            self.assertNotIn("1000 / 20 / 3", text)
        finally:
            page.fig.clear()

    def test_large_action_denominator_is_not_replaced_by_an_ellipsis(self):
        profile = {"actions": [{"key": "unknown", "label": {"es": "Desconocida"}, "for_count": 661,
                                "against_count": 480, "unknown_count": 73, "n": 1214}]}
        page = PDF._Page("Prueba", "Fixture", "Nombre", 1, 2)
        try:
            PDF._activity(page, profile, {})
            text = "\n".join(artist.get_text() for artist, _ in page.text_artists)
            self.assertIn("1214", text)
            self.assertNotIn("12…", text)
        finally:
            page.fig.clear()

    def test_builder_metric_scope_is_consumed_without_filling_explicit_unknown_scope(self):
        scope = synthetic_profile()["scope"]
        self.assertIs(PDF._effective_scope({}, {"metric_scope": scope}), scope)
        self.assertIsNone(PDF._effective_scope({"scope": None}, {"metric_scope": scope}))

    def test_cover_displays_native_builder_metric_scope(self):
        profile = synthetic_profile()
        profile["metric_scope"] = profile.pop("scope")
        page = PDF._Page("Prueba", "Fixture", "Nombre", 1, 2)
        try:
            PDF._overview(page, profile, {"metrics_total": 3}, None)
            text = "\n".join(artist.get_text() for artist, _ in page.text_artists)
            self.assertIn("Ámbito: Florete · Femenino · Individual a 15 · Tramo observado", text)
        finally:
            page.fig.clear()

    def test_thin_true_proportion_bar_does_not_exceed_its_width(self):
        page = PDF._Page("Prueba", "Fixture", "Nombre", 1, 2)
        try:
            page.rect(38, 400, .85, 7, color="mint", radius=3)
            bounds = page.fig.artists[-1].get_extents()
            self.assertGreaterEqual(bounds.x0, 38 - .01)
            self.assertLessEqual(bounds.x1, 38.85 + .01)
        finally:
            page.fig.clear()

    def test_single_bout_point_does_not_create_fractional_event_ticks(self):
        page = PDF._Page("Prueba", "Fixture", "Nombre", 1, 2)
        try:
            axis = page.axes(80, 300, 450, 100)
            points = [{"index": 18, "value": 1.76}]
            PDF._series_bounds(axis, points, "index", ("value",))
            PDF._ordinal_axis(axis, points)
            self.assertEqual(list(axis.get_xticks()), [18])
            # FixedLocator returns numpy integer ticks, not JSON integers.
            self.assertEqual(axis.xaxis.get_major_formatter()(axis.get_xticks()[0], 0), "18")
        finally:
            page.fig.clear()

    def test_estimated_bout_series_keeps_its_tilde(self):
        page = PDF._Page("Prueba", "Fixture", "Nombre", 1, 2)
        bout = synthetic_bout()
        bout["series"][0]["status"] = "estimated"
        try:
            PDF._bout_page(page, bout)
            text = "\n".join(artist.get_text() for artist, _ in page.text_artists)
            self.assertIn("~ Distancia por clip · m", text)
        finally:
            page.fig.clear()

    def test_source_json_keeps_nested_parameters_and_redacts_secrets(self):
        value = {"n_clips": None, "parameters": {"alpha": .7, "window": [-.5, .2], "api_token": "never-print-me"}}
        text = PDF._json_text(value)
        self.assertIn('"n_clips": null', text)
        self.assertIn('"alpha": 0.7', text)
        self.assertIn('"window": [-0.5, 0.2]', text)
        self.assertNotIn("never-print-me", text)


@unittest.skipIf(fitz is None, "PyMuPDF needed for presentation QA, not PDF generation")
class AnalysisPdfRenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="fencingly_analysis_pdf_test_")
        cls.paths = {}
        cls.matrix = synthetic_matrix()
        for name, (profile, motion, bout, other) in cls.matrix.items():
            path = Path(cls.temp.name) / (name + ".pdf")
            cls.paths[name] = PDF.build_analysis_pdf(profile, path, motion, bout, other)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def text_of(self, name):
        with fitz.open(self.paths[name]) as document:
            return "\n".join(page.get_text() for page in document)

    def test_control_values_exact_counts_and_spanish_labels(self):
        text = self.text_of("partial")
        for expected in ("Resumen del perfil", "1216", "47", "1,23456", "Q25–Q75", "Medida ausente", "Cero observado", "n/d"):
            self.assertIn(expected, text)
        self.assertNotIn("P62,5", text)  # eligibility removed in this fixture
        self.assertNotRegex(text, r"(?i)\b(?:nan|infinity|inf|none)\b")
        self.assertNotIn("SENTINEL_SECRET", self.text_of("long_names"))

    def test_coverage_values_in_the_actual_card_positions(self):
        for name, expected in (("partial", ["1216", "n/d", "47", "0"]), ("full", ["1216", "49", "47", "0"])):
            with self.subTest(name=name), fitz.open(self.paths[name]) as document:
                spans = [span for block in document[0].get_text("dict")["blocks"]
                         for line in block.get("lines", []) for span in line.get("spans", [])
                         if 270 < span["bbox"][1] < 310 and span["size"] >= 20]
                self.assertEqual([span["text"] for span in sorted(spans, key=lambda span: span["bbox"][0])], expected)

    def test_dictionary_parameters_survive_a_long_opponent_name(self):
        text = self.text_of("long_names")
        self.assertIn('"source_count": 12345', text)
        self.assertIn('"threshold": 0.123', text)
        self.assertIn("fixture_selected_bout", text)

    def test_body_text_cannot_cross_footer(self):
        page = PDF._Page("Prueba", "Fixture", "Nombre", 1, 2)
        try:
            page.text("Texto invasor", PDF.MARGIN, PDF.FOOTER_TOP - 2, 120, size=12)
            with self.assertRaisesRegex(ValueError, "cabecera o pie"):
                page.validate_layout()
        finally:
            page.fig.clear()

    def test_empty_payload_does_not_claim_zero_coverage_or_source_version(self):
        text = self.text_of("empty")
        self.assertIn("Nombre no disponible", text)
        self.assertIn("Procedencia y parámetros: n/d", text)
        self.assertIn("Esquema: n/d", text)
        self.assertIn("Cobertura no calculable", text)

    def test_native_dark_background_all_pages_and_no_raster_embeds(self):
        for name, path in self.paths.items():
            with self.subTest(name=name), fitz.open(path) as document:
                self.assertTrue(2 <= len(document) <= 6)
                for page in document:
                    pix = page.get_pixmap(matrix=fitz.Matrix(.25, .25), alpha=False)
                    self.assertEqual(tuple(pix.samples[:3]), (9, 9, 11))
                    self.assertEqual(page.get_images(full=True), [])
                    self.assertGreater(len(page.get_drawings()), 1)

    def test_text_bounds_headers_footers_and_page_numbers(self):
        for name, path in self.paths.items():
            with self.subTest(name=name), fitz.open(path) as document:
                for index, page in enumerate(document, 1):
                    self.assertIn(f"{index} / {len(document)}", page.get_text())
                    for block in page.get_text("dict")["blocks"]:
                        for line in block.get("lines", []):
                            for span in line["spans"]:
                                box = fitz.Rect(span["bbox"])
                                self.assertGreaterEqual(box.x0, 12, (name, index, span))
                                self.assertLessEqual(box.x1, page.rect.width - 12, (name, index, span))
                                self.assertGreaterEqual(box.y0, 16, (name, index, span))
                                self.assertLessEqual(box.y1, page.rect.height - 15, (name, index, span))
                                # No text crossing the rules that delimit body/header/footer.
                                self.assertFalse(box.y0 < PDF.HEADER_BOTTOM < box.y1, (name, index, span))
                                self.assertFalse(box.y0 < PDF.FOOTER_TOP < box.y1, (name, index, span))

    def test_long_metric_text_has_a_real_vector_gutter(self):
        with fitz.open(self.paths["long_names"]) as document:
            page = document[1]
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    for span in line["spans"]:
                        box = fitz.Rect(span["bbox"])
                        if 163 <= box.y0 <= 732 and PDF.MARGIN + 10 <= box.x0 <= PDF.MARGIN + 14:
                            self.assertLessEqual(box.x1, PDF.MARGIN + 227, span)

    def test_unknown_and_team_relay_do_not_show_a_final_win(self):
        self.assertNotIn("Victoria declarada", self.text_of("teams"))
        self.assertNotIn("Victoria declarada", self.text_of("unknown"))
        self.assertIn("Relevo de equipos", self.text_of("teams"))
        self.assertIn("Resultado final n/d", self.text_of("teams"))

    def test_same_payload_not_mutated_and_matplotlib_style_restored(self):
        profile = synthetic_profile()
        before = json.dumps(profile, sort_keys=True)
        rc_before = deepcopy(mpl.rcParams["font.family"])
        output = Path(self.temp.name) / "immutable.pdf"
        self.assertEqual(PDF.build_analysis_pdf(profile, output), output)
        self.assertEqual(json.dumps(profile, sort_keys=True), before)
        self.assertEqual(mpl.rcParams["font.family"], rc_before)

    def test_existing_pdf_protected_and_explicit_overwrite(self):
        output = Path(self.temp.name) / "caller_owned.pdf"
        output.write_bytes(b"caller-owned sentinel")
        with self.assertRaises(FileExistsError):
            PDF.build_analysis_pdf({}, output)
        self.assertEqual(output.read_bytes(), b"caller-owned sentinel")
        with self.assertRaises(TypeError):
            PDF.build_analysis_pdf({}, output, overwrite="false")
        self.assertEqual(output.read_bytes(), b"caller-owned sentinel")
        PDF.build_analysis_pdf({}, output, overwrite=True)
        self.assertTrue(output.read_bytes().startswith(b"%PDF-"))
        self.assertFalse(list(Path(self.temp.name).glob(".fencingly-analysis-*")))

    def test_symlink_outputs_refused_without_requiring_windows_symlink_privileges(self):
        output = Path(self.temp.name) / "linked.pdf"
        with patch.object(Path, "is_symlink", return_value=True):
            with self.assertRaises(ValueError):
                PDF.build_analysis_pdf({}, output, overwrite=True)
        self.assertFalse(output.exists())

    def test_invalid_inputs_do_not_create_files_or_directories(self):
        output = Path(self.temp.name) / "invalid.pdf"
        with self.assertRaises(ValueError):
            PDF.build_analysis_pdf({"schema": "legacy.coach"}, output)
        with self.assertRaises(ValueError):
            PDF.build_analysis_pdf({}, output, language="en")
        with self.assertRaises(TypeError):
            PDF.build_analysis_pdf([], output)
        with self.assertRaises(ValueError):
            PDF.build_analysis_pdf({}, output.with_suffix(".txt"))
        with self.assertRaises(FileNotFoundError):
            PDF.build_analysis_pdf({}, Path(self.temp.name) / "missing" / "output.pdf")
        self.assertFalse(output.exists())
        self.assertFalse((Path(self.temp.name) / "missing").exists())


if __name__ == "__main__":
    unittest.main()
