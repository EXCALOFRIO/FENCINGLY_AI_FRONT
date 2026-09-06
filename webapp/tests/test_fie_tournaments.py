from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fencingly_v2 import fie_tournaments as ft

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "agents" / "deep_fie_20260905"


def raw(number):
    path = AUDIT / "raw" / f"get_{number:03d}.json"
    if not path.is_file():          # volcado crudo de la inspeccion FIE: no se distribuye con el codigo (data/DATA_README.md)
        raise unittest.SkipTest(f"falta {path.name}; el volcado FIE no viaja en el ZIP de codigo")
    return json.loads(path.read_text(encoding="utf-8"))


def synthetic_detail(**overrides):
    value = {"id": 6707, "competitionId": 145, "season": 2026, "tournamentId": 34, "type": "I", "weapon": "F", "gender": "M",
             "category": "S", "competitionCategory": "GP", "name": "Synthetic competition", "startDate": "2026-05-15", "endDate": "2026-05-17",
             "tableauList": [{"suiteTableId": "Suite_A", "tableId": "A8", "size": 8, "name": "Preliminary tableau of 8"},
                             {"suiteTableId": "Suite_B", "tableId": "B4", "size": 4, "name": "Semi-finals"},
                             {"suiteTableId": "Suite_B", "tableId": "B2", "size": 2, "name": "Final"},
                             {"suiteTableId": "Suite_C", "tableId": "C2", "size": 2, "name": "Troisième place"}]}
    value.update(overrides)
    return value


def side(identity=1, score=15, winner=True, status=None):
    return {"id": identity, "name": f"Synthetic {identity}", "nationality": "AAA", "score": score,
            "isWinner": winner, "status": status if status is not None else "V" if winner else "D", "newStatus": None}


def tableau(bouts=None, suite="Suite_B", round_id="B2"):
    return {"tableau": [{"suiteTableId": suite, "rounds": {round_id: bouts if bouts is not None else [{"fencer1": side(), "fencer2": side(2, 14, False), "referees": []}]}}]}


def normalize_table(payload=None, detail=None):
    detail = detail or synthetic_detail()
    return ft.normalize_event(detail, {"tableau": payload or tableau()})


def pool_payload():
    return {"pools": [{"poolId": 1, "piste": "Synthetic piste", "time": "15.05.2026", "referee": [], "rows": [
        {"fencerId": 1, "name": "Synthetic 1", "nationality": "AAA", "hs": 10, "hr": 7, "matches": [None, {"score": 5, "v": True}, {"score": 5, "v": True}]},
        {"fencerId": 2, "name": "Synthetic 2", "nationality": "BBB", "hs": 9, "hr": 7, "matches": [{"score": 4, "v": False}, None, {"score": 5, "v": True}]},
        {"fencerId": 3, "name": "Synthetic 3", "nationality": "CCC", "hs": 5, "hr": 10, "matches": [{"score": 3, "v": False}, {"score": 2, "v": False}, None]},
    ]}]}


def page(items, *, number=1, size=None, total=None):
    return {"items": items, "page": number, "pageSize": size if size is not None else max(1, len(items)), "totalFound": total if total is not None else len(items)}


def entry(identity=1, **overrides):
    value = {"rank": 1, "points": 32, "overallRanking": 99, "overallPoints": "4.500", "registeredAt": "2026-04-01",
             "fencer": {"id": identity, "name": f"Synthetic {identity}", "firstName": "Synthetic", "lastName": str(identity), "countryCode": "AAA", "gender": "M", "weapon": "F", "category": "S", "date": "1990-01-01"}}
    value.update(overrides)
    return value


def local_from(candidate):
    keys = ft.SCOPE_FIELDS + ("phase", "round_id", "suite_id", "pool_id", "participant_a", "participant_b", "format", "team_match_id", "relay_index")
    return {key: copy.deepcopy(candidate[key]) for key in keys if key in candidate}


class EventMetadataTests(unittest.TestCase):
    def test_supplied_url_uses_three_distinct_identifiers(self):
        result = ft.parse_event_metadata(raw(6), season=2026, competition_id=145, tournament_id=34)
        self.assertEqual((result["tournament_id"], result["competition_id"], result["calendar_id"]), (34, 145, 6707))
        self.assertEqual((result["weapon"], result["gender"], result["type"]), ("F", "M", "I"))
        self.assertEqual(result["route_event_id"], 145)

    def test_calendar_id_not_accepted_as_competition_id(self):
        with self.assertRaises(ft.FIEIdentityError):
            ft.parse_event_metadata(raw(6), competition_id=6707)

    def test_wrong_season_and_tournament_rejected(self):
        for kwargs in ({"season": 2025}, {"tournament_id": 145}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ft.FIEIdentityError):
                ft.parse_event_metadata(raw(6), **kwargs)

    def test_raw_equipes_code_maps_to_T_not_weapon_E(self):
        result = ft.parse_event_metadata(synthetic_detail(type="E", weapon="E", competitionCategory="A"))
        self.assertEqual(result["type"], "T")
        self.assertEqual(result["raw_type"], "E")
        self.assertEqual(result["weapon"], "E")

    def test_competition_type_T_is_not_assumed_an_observed_raw_schema(self):
        with self.assertRaises(ft.FIEStructureError):
            ft.parse_event_metadata(synthetic_detail(type="T"))

    def test_missing_type_never_inferred_from_score(self):
        data = synthetic_detail()
        data.pop("type")
        data["score"] = 45
        with self.assertRaises(ft.FIEStructureError):
            ft.parse_event_metadata(data)

    def test_unknown_dimensions_fail_explicitly(self):
        for key, value in (("weapon", "X"), ("gender", "X"), ("category", "U13")):
            with self.subTest(key=key), self.assertRaises(ft.FIEStructureError):
                ft.parse_event_metadata(synthetic_detail(**{key: value}))

    def test_event_dates_are_not_bout_dates(self):
        result = ft.parse_event_metadata(raw(26))
        self.assertEqual(result["date_role"], "event_range")
        self.assertIsNone(result["bout_date"])

    def test_season_not_inferred_from_year_in_date(self):
        result = ft.parse_event_metadata(synthetic_detail(season=2027, startDate="2026-09-05", endDate="2026-09-05"))
        self.assertEqual(result["season"], 2027)

    def test_invalid_calendar_dates_expose_identity_and_dates(self):
        with self.assertRaises(ft.FIEStructureError) as caught:
            ft.parse_event_metadata(synthetic_detail(startDate="2026-05-20"))
        self.assertEqual(caught.exception.code, "invalid_date_range")
        self.assertEqual(caught.exception.details["competition_id"], 145)

    def test_bad_integer_ids_rejected(self):
        for value in (True, 0, -1, 2.5, "145.0", "ambiguous", None):
            with self.subTest(value=value), self.assertRaises(ft.FIEStructureError):
                ft.parse_event_metadata(synthetic_detail(competitionId=value))

    def test_legacy_event_without_tournament_supported_without_invented_route(self):
        result = ft.parse_event_metadata(raw(24))
        self.assertIsNone(result["tournament_id"])
        self.assertIsNone(result["public_url"])
        self.assertTrue(result["detail_url"].endswith("/2023/755"))


class PaginationTests(unittest.TestCase):
    def test_real_pagination_metadata_valid(self):
        result = ft.parse_page(raw(13), requested_page=1, requested_page_size=100)
        self.assertEqual((result["total"], len(result["items"]), result["page_count"]), (233, 100, 3))

    def test_empty_calendar_endpoint_not_a_complete_empty_season(self):
        with self.assertRaises(ft.FIEPaginationError) as caught:
            ft.parse_calendar(raw(7))
        self.assertEqual(caught.exception.code, "unknown_pagination")

    def test_empty_with_explicit_total_is_valid(self):
        result = ft.parse_calendar(page([], size=100, total=0))
        self.assertTrue(result["coverage"]["complete"])
        self.assertEqual(result["items"], [])

    def test_page_parameters_must_be_honored(self):
        for kwargs in ({"requested_page": 2}, {"requested_page_size": 50}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ft.FIEPaginationError):
                ft.parse_page(raw(13), **kwargs)

    def test_pagination_unknown_total_oversized_short_and_premature_empty_fail(self):
        cases = [{"items": []}, page([], size=100, total=233), page([entry()], size=100, total=233), page([entry(), entry(2)], size=1, total=2)]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ft.FIEPaginationError):
                ft.parse_page(case)

    def test_zero_based_and_boolean_pagination_rejected(self):
        for value in (0, True, -1, None):
            with self.subTest(value=value), self.assertRaises(ft.FIEStructureError):
                ft.parse_page(dict(page([]), page=value))

    def test_partial_pages_are_explicit_not_complete(self):
        result = ft.normalize_event(synthetic_detail(), {"results": page([entry()], size=1, total=2)})
        coverage = result["coverage"]["sections"]["results"]
        self.assertFalse(coverage["complete"])
        self.assertEqual(coverage["missing_from_declared_total"], 1)
        self.assertEqual(coverage["status"], "partial")

    def test_changing_total_rejected(self):
        pages = [page([entry()], size=1, total=2), page([entry(2)], size=1, number=2, total=3)]
        with self.assertRaises(ft.FIEPaginationError):
            ft.normalize_event(synthetic_detail(), {"results": pages})

    def test_repeated_page_ids_rejected_even_if_counts_match(self):
        pages = [page([entry()], size=1, total=2), page([entry()], size=1, number=2, total=2)]
        with self.assertRaises(ft.FIEIdentityError):
            ft.normalize_event(synthetic_detail(), {"results": pages})

    def test_missing_page_number_in_sequence_rejected(self):
        with self.assertRaises(ft.FIEPaginationError):
            ft.normalize_event(synthetic_detail(), {"results": page([entry()], number=2, size=1, total=2)})

    def test_sources_one_per_page_and_pointer_retained(self):
        pages = [page([entry()], size=1, total=2), page([entry(2)], number=2, size=1, total=2)]
        result = ft.normalize_event(synthetic_detail(), {"results": pages}, section_sources={"results": [{"sha256": "first"}, {"sha256": "second"}]})
        self.assertEqual(result["results"][1]["source"], {"sha256": "second", "json_pointer": "/items/0"})
        with self.assertRaises(ft.FIEStructureError):
            ft.normalize_event(synthetic_detail(), {"results": pages}, section_sources={"results": [{}]})


class PoolTests(unittest.TestCase):
    def test_matrix_count_is_pairs_not_double_counted_cells(self):
        result = ft.normalize_event(synthetic_detail(), {"pools": pool_payload()})
        self.assertEqual(len(result["bouts"]), 3)
        self.assertEqual(sum(group["score_pair_denominator"] for group in result["statistics"]["groups"]), 3)
        first = result["bouts"][0]
        self.assertEqual((first["score_a"], first["score_b"]), (5, 4))
        self.assertTrue(first["reciprocal_source"]["json_pointer"].endswith("/1/matches/0"))

    def test_low_winning_pool_score_does_not_change_format(self):
        data = pool_payload()
        data["pools"][0]["rows"][0]["matches"][1]["score"] = 3
        data["pools"][0]["rows"][1]["matches"][0]["score"] = 2
        result = ft.normalize_event(synthetic_detail(), {"pools": data})["bouts"][0]
        self.assertEqual((result["format"], result["target_score"], result["state"]), ("individual_5", 5, "result"))

    def test_pool_null_scores_do_not_become_zero_or_tie(self):
        data = pool_payload()
        data["pools"][0]["rows"][0]["matches"][1] = None
        data["pools"][0]["rows"][1]["matches"][0] = None
        record = ft.normalize_event(synthetic_detail(), {"pools": data})["bouts"][0]
        self.assertIsNone(record["score_a"])
        self.assertIsNone(record["score_b"])
        self.assertFalse(record["outcome_known"])

    def test_asymmetric_missing_cell_is_flagged(self):
        data = pool_payload()
        data["pools"][0]["rows"][0]["matches"][1] = None
        record = ft.normalize_event(synthetic_detail(), {"pools": data})["bouts"][0]
        self.assertIn("asymmetric_missing_pool_cell", record["warnings"])
        self.assertFalse(record["score_usable"])

    def test_duplicate_pool_and_fencer_ids_rejected(self):
        for duplicate_pool in (False, True):
            data = pool_payload()
            if duplicate_pool:
                data["pools"].append(copy.deepcopy(data["pools"][0]))
            else:
                data["pools"][0]["rows"][1]["fencerId"] = 1
            with self.subTest(duplicate_pool=duplicate_pool), self.assertRaises(ft.FIEIdentityError):
                ft.normalize_event(synthetic_detail(), {"pools": data})

    def test_non_square_and_non_null_diagonal_rejected(self):
        for bad_diagonal in (False, True):
            data = pool_payload()
            row = data["pools"][0]["rows"][0]["matches"]
            if bad_diagonal:
                row[0] = {"score": 0, "v": False}
            else:
                row.pop()
            with self.subTest(bad_diagonal=bad_diagonal), self.assertRaises(ft.FIEStructureError):
                ft.normalize_event(synthetic_detail(), {"pools": data})

    def test_unknown_cell_structure_rejected(self):
        data = pool_payload()
        data["pools"][0]["rows"][0]["matches"][1] = {"value": "V5"}
        with self.assertRaises(ft.FIEStructureError):
            ft.normalize_event(synthetic_detail(), {"pools": data})

    def test_team_pool_matrix_not_reinterpreted_as_relays(self):
        with self.assertRaises(ft.FIEStructureError):
            ft.normalize_event(synthetic_detail(type="E"), {"pools": pool_payload()})

    def test_unfenced_pool_classification_not_false_zero_results(self):
        result = ft.normalize_event(raw(24), {"pool_results": raw(35)})
        self.assertTrue(all(row["participant_kind"] == "team" and row["athlete_id"] is None for row in result["pool_results"]))
        self.assertTrue(all(not row["fenced_pool"] for row in result["pool_results"]))
        self.assertEqual(result["bouts"], [])


class TableauTests(unittest.TestCase):
    def test_phase_and_round_preserved(self):
        for suite, round_id, phase in (("Suite_A", "A8", "preliminary"), ("Suite_B", "B2", "main"), ("Suite_C", "C2", "classification")):
            with self.subTest(phase=phase):
                result = normalize_table(tableau(suite=suite, round_id=round_id))["bouts"][0]
                self.assertEqual((result["suite_id"], result["round_id"], result["phase"]), (suite, round_id, phase))

    def test_score_five_can_be_individual_direct_elimination_fifteen(self):
        data = tableau([{"fencer1": side(score=5), "fencer2": side(2, 3, False)}])
        record = normalize_table(data)["bouts"][0]
        self.assertEqual((record["format"], record["target_score"]), ("individual_15", 15))

    def test_team_result_score_fifteen_not_an_individual_or_relay(self):
        event = normalize_table(tableau([{"fencer1": side(score=15), "fencer2": side(2, 14, False)}]), synthetic_detail(type="E", competitionCategory="A"))
        self.assertEqual(event["bouts"], [])
        self.assertEqual(event["relays"], [])
        row = event["team_matches"][0]
        self.assertEqual((row["format"], row["target_score"]), ("team_match", 45))
        self.assertEqual(row["participant_a"]["namespace"], "fie_team_event")

    def test_team_last_hit_plus_penalty_exception_not_clipped(self):
        event = normalize_table(tableau([{"fencer1": side(score=46), "fencer2": side(2, 38, False)}]), synthetic_detail(type="E", competitionCategory="A"))
        row = event["team_matches"][0]
        self.assertEqual((row["format"], row["target_score"], row["score_a"]), ("team_match", 45, 46))
        self.assertTrue(row["score_usable"])
        self.assertIn("t41_last_hit_and_penalty_exception_possible_not_inferred", row["warnings"])

    def test_score_fortyfive_does_not_override_published_individual_type(self):
        result = normalize_table(tableau([{"fencer1": side(score=45), "fencer2": side(2, 40, False)}]))["bouts"][0]
        self.assertEqual(result["format"], "individual_15")
        self.assertEqual(result["type"], "I")

    def test_unverified_veteran_format_not_guessed_from_score(self):
        result = normalize_table(detail=synthetic_detail(category="V"))["bouts"][0]
        self.assertEqual(result["format"], "unknown")
        self.assertIsNone(result["target_score"])

    def test_nonofficial_event_format_not_assumed_standard(self):
        record = normalize_table(detail=synthetic_detail(competitionCategory="NF"))["bouts"][0]
        self.assertEqual(record["format"], "unknown")

    def test_bye_awarded_score_not_a_fenced_win_or_touch_total(self):
        bye = {"fencer1": side(score=15), "fencer2": {"id": None, "name": "BYE", "score": None, "isWinner": False, "status": ""}, "isBye": True}
        event = normalize_table(tableau([bye]))
        row = event["bouts"][0]
        self.assertTrue(row["is_bye"])
        self.assertFalse(row["outcome_known"])
        group = event["statistics"]["groups"][0]
        self.assertEqual((group["byes"], group["known_outcomes"], group["score_pair_denominator"]), (1, 0, 0))
        self.assertIsNone(group["touches_total"])

    def test_bye_with_two_identified_people_rejected(self):
        data = tableau()
        data["tableau"][0]["rounds"]["B2"][0]["isBye"] = True
        with self.assertRaises(ft.FIEStructureError):
            normalize_table(data)

    def test_abandonment_zero_zero_keeps_explicit_winner_without_fenced_score(self):
        data = tableau([{"fencer1": side(score=0), "fencer2": side(2, 0, False, "A")}])
        result = normalize_table(data)
        row = result["bouts"][0]
        self.assertEqual(row["state"], "special_status")
        self.assertEqual(row["winner"], "a")
        self.assertFalse(row["score_usable"])
        self.assertEqual(result["statistics"]["groups"][0]["score_pair_denominator"], 0)

    def test_missing_score_and_explicit_winner_have_separate_denominators(self):
        data = tableau([{"fencer1": side(score=None), "fencer2": side(2, None, False)}])
        result = normalize_table(data)
        row = result["bouts"][0]
        self.assertIsNone(row["score_a"])
        self.assertEqual(row["winner"], "a")
        self.assertEqual((result["statistics"]["groups"][0]["known_outcomes"], result["statistics"]["groups"][0]["score_pair_denominator"]), (1, 0))

    def test_bool_negative_nan_and_infinity_scores_not_numbers(self):
        for value in (True, -1, float("nan"), float("inf")):
            with self.subTest(value=value):
                row = normalize_table(tableau([{"fencer1": side(score=value), "fencer2": side(2, 2, False)}]))["bouts"][0]
                self.assertIsNone(row["score_a"])
                self.assertFalse(row["score_usable"])
                json.dumps(row, allow_nan=False)

    def test_conflicting_winner_flags_and_score_do_not_become_wins(self):
        for a, b in ((side(winner=False), side(2, 2, True)), (side(), side(2, 14, True)), (side(score=0, winner=False), side(2, 0, False))):
            with self.subTest(a=a, b=b):
                row = normalize_table(tableau([{"fencer1": a, "fencer2": b}]))["bouts"][0]
                self.assertFalse(row["outcome_known"])
                self.assertFalse(row["score_usable"])

    def test_equal_scores_with_explicit_winner_are_valid_without_inferred_reason(self):
        for score in (0, 4, 12):
            event = normalize_table(tableau([{"fencer1": side(score=score), "fencer2": side(2, score, False)}]))
            row = event["bouts"][0]
            with self.subTest(score=score):
                self.assertEqual(row["winner"], "a")
                self.assertTrue(row["score_usable"])
                self.assertIn("equal_scores_with_explicit_winner_cause_not_published", row["warnings"])
                self.assertEqual(event["statistics"]["groups"][0]["equal_score_decided_results"], {"count": 1, "denominator": 1})

    def test_unknown_round_and_duplicate_round_metadata_fail(self):
        with self.assertRaises(ft.FIEStructureError):
            normalize_table(tableau(round_id="unknown"))
        detail = synthetic_detail()
        detail["tableauList"].append(copy.deepcopy(detail["tableauList"][0]))
        with self.assertRaises(ft.FIEIdentityError):
            normalize_table(detail=detail)

    def test_missing_participant_id_never_valid_result(self):
        row = normalize_table(tableau([{"fencer1": side(identity=None), "fencer2": side(2, 2, False)}]))["bouts"][0]
        self.assertEqual(row["state"], "missing_participant")
        self.assertFalse(row["outcome_known"])

    def test_same_identity_both_sides_rejected(self):
        with self.assertRaises(ft.FIEIdentityError):
            normalize_table(tableau([{"fencer1": side(), "fencer2": side(1, 2, False)}]))

    def test_sources_are_locators_not_claimed_official_bout_ids(self):
        row = normalize_table()["bouts"][0]
        self.assertIsNone(row["source_bout_id"])
        self.assertEqual(row["id_kind"], "source_locator_not_official_bout_id")
        self.assertEqual(row["source"]["json_pointer"], "/tableau/0/rounds/B2/0")


class RelayAndStatisticsTests(unittest.TestCase):
    def make_relay(self, **overrides):
        data = {"format": "team_relay", "score_semantics": "cumulative", "team_match_id": "synthetic-team-match", "relay_index": 8,
                "participant_a": dict(side(1), namespace="fie_fencer"), "participant_b": dict(side(2), namespace="fie_fencer"), "start_a": 30, "start_b": 35, "end_a": 40, "end_b": 38,
                "round_id": "B2", "suite_id": "Suite_B"}
        data.update(overrides)
        event = ft.parse_event_metadata(synthetic_detail(type="E", competitionCategory="A"))
        return ft.normalize_relay(data, event)

    def test_relay_contribution_subtracts_explicit_start_not_zero(self):
        row = self.make_relay()
        self.assertEqual((row["contribution_a"], row["contribution_b"], row["net_contribution"]), (10, 3, 7))
        self.assertIsNone(row["winner"])
        self.assertIsNone(row["target_score"])

    def test_relay_not_assumed_to_five_or_fifteen_from_contribution(self):
        row = self.make_relay(start_a=25, end_a=40)
        self.assertEqual(row["format"], "team_relay")
        self.assertEqual(row["contribution_a"], 15)
        self.assertIsNone(row["winner"])

    def test_missing_relay_start_stays_unknown_even_first_relay(self):
        for index in (1, 8):
            row = self.make_relay(relay_index=index, start_a=None)
            self.assertIsNone(row["contribution_a"])
            self.assertEqual(row["state"], "unknown")

    def test_decreasing_cumulative_scores_not_negative_performance(self):
        result = ft.relay_contribution(30, 30, 29, 35)
        self.assertFalse(result["valid"])
        self.assertIsNone(result["net"])

    def test_relay_team_id_namespace_refused(self):
        with self.assertRaises(ft.FIEIdentityError):
            self.make_relay(participant_a=dict(side(1), namespace="fie_team_event"))

    def test_relay_requires_parent_and_declared_semantics(self):
        for overrides in ({"team_match_id": None}, {"relay_index": 10}, {"format": "unknown"}, {"score_semantics": "unknown"}):
            with self.subTest(overrides=overrides), self.assertRaises(ft.FIETournamentError):
                self.make_relay(**overrides)

    def test_team_results_never_summed_with_relay_contributions(self):
        team = normalize_table(detail=synthetic_detail(type="E", competitionCategory="A"))["team_matches"][0]
        relay = self.make_relay()
        summary = ft.event_statistics([team, relay])
        self.assertEqual(len(summary["groups"]), 2)
        relay_group = next(group for group in summary["groups"] if group["kind"] == "team_relay")
        self.assertIsNone(relay_group["touches_total"])
        self.assertEqual(relay_group["relay_contributions"]["a"]["mean"], 10)

    def test_stats_separate_event_weapon_gender_type_category_round_and_phase(self):
        base = normalize_table()["bouts"][0]
        records = [base]
        for index, (key, value) in enumerate((("season", 2025), ("competition_id", 999), ("weapon", "E"), ("gender", "F"), ("type", "T"), ("category", "J"), ("round_id", "B4"), ("phase", "preliminary")), 1):
            records.append(dict(base, record_id=f"synthetic-{index}", **{key: value}))
        summary = ft.event_statistics(records)
        self.assertEqual(len(summary["groups"]), len(records))
        self.assertIsNone(summary["probabilities"])

    def test_duplicate_identical_records_not_counted_twice(self):
        record = normalize_table()["bouts"][0]
        result = ft.event_statistics([record, copy.deepcopy(record)])
        self.assertEqual(result["unique_records"], 1)
        self.assertEqual(result["duplicate_records_excluded"], 1)

    def test_conflicting_duplicates_raise_instead_of_average(self):
        record = normalize_table()["bouts"][0]
        with self.assertRaises(ft.FIEIdentityError):
            ft.event_statistics([record, dict(record, score_b=13)])

    def test_empty_statistics_unknown_means_not_zeros(self):
        self.assertEqual(ft.event_statistics([])["groups"], [])
        record = normalize_table(tableau([{"fencer1": side(score=None), "fencer2": side(2, None, False)}]))["bouts"][0]
        group = ft.event_statistics([record])["groups"][0]
        self.assertEqual(group["absolute_margin"]["n"], 0)
        self.assertIsNone(group["absolute_margin"]["mean"])

    def test_unknown_relay_json_section_is_not_faked(self):
        with self.assertRaises(ft.FIEStructureError):
            ft.normalize_event(synthetic_detail(), {"relays": []})


class ReconciliationTests(unittest.TestCase):
    def setUp(self):
        self.candidate = normalize_table()["bouts"][0]
        self.local = local_from(self.candidate)

    def test_exact_scoped_ids_match(self):
        result = ft.reconcile_bout(self.local, [self.candidate])
        self.assertEqual(result["status"], "matched")
        self.assertEqual(result["orientation"], "same")

    def test_swapped_identities_preserve_orientation(self):
        local = copy.deepcopy(self.local)
        local["participant_a"], local["participant_b"] = local["participant_b"], local["participant_a"]
        result = ft.reconcile_bout(local, [self.candidate])
        self.assertEqual(result["status"], "matched")
        self.assertEqual(result["orientation"], "reversed")

    def test_every_required_scope_dimension_blocks_acceptance_when_missing(self):
        for field in ft.SCOPE_FIELDS + ("phase", "round_id", "suite_id"):
            local = copy.deepcopy(self.local)
            local.pop(field)
            with self.subTest(field=field):
                self.assertEqual(ft.reconcile_bout(local, [self.candidate])["status"], "insufficient_evidence")

    def test_mismatched_scopes_rejected(self):
        for field, value in (("season", 2027), ("competition_id", 99), ("weapon", "E"), ("gender", "F"), ("category", "J"), ("type", "T"), ("round_id", "B4"), ("phase", "pool")):
            with self.subTest(field=field):
                self.assertEqual(ft.reconcile_bout(dict(self.local, **{field: value}), [self.candidate])["status"], "no_match")

    def test_names_without_ids_are_never_accepted(self):
        local = {key: value for key, value in self.local.items() if key not in ("participant_a", "participant_b")}
        local.update(fotl_name="Synthetic 1", fotr_name="Synthetic 2")
        self.assertEqual(ft.reconcile_bout(local, [self.candidate])["status"], "insufficient_evidence")

    def test_invalid_or_ambiguous_ids_are_not_accepted(self):
        for identity in ([1, 3], True, "1.0", None):
            local = copy.deepcopy(self.local)
            local["participant_a"]["id"] = identity
            with self.subTest(identity=identity):
                self.assertNotEqual(ft.reconcile_bout(local, [self.candidate])["status"], "matched")

    def test_numeric_team_id_cannot_match_fencer_id(self):
        local = copy.deepcopy(self.local)
        local["participant_a"]["namespace"] = "fie_team_event"
        self.assertEqual(ft.reconcile_bout(local, [self.candidate])["status"], "no_match")

    def test_score_closeness_does_not_break_ambiguity(self):
        other = dict(self.candidate, record_id="synthetic-other", score_b=4)
        local = dict(self.local, score_a=15, score_b=14)
        self.assertEqual(ft.reconcile_bout(local, [self.candidate, other])["status"], "ambiguous")

    def test_observed_fragment_scores_do_not_reject_correct_identity(self):
        local = dict(self.local, score_a=2, score_b=1, score_role="observed_clip")
        self.assertEqual(ft.reconcile_bout(local, [self.candidate])["status"], "matched")

    def test_verified_final_score_conflict_is_rejected_not_nearest(self):
        local = dict(self.local, score_a=15, score_b=13, score_role="verified_final")
        result = ft.reconcile_bout(local, [self.candidate])
        self.assertEqual(result["status"], "no_match")
        self.assertIn("verified_final_score_conflict", result["candidates"][0]["mismatches"])

    def test_duplicate_exact_same_record_not_ambiguity(self):
        self.assertEqual(ft.reconcile_bout(self.local, [self.candidate, copy.deepcopy(self.candidate)])["status"], "matched")

    def test_conflicting_duplicate_same_id_is_ambiguous(self):
        self.assertEqual(ft.reconcile_bout(self.local, [self.candidate, dict(self.candidate, score_b=13)])["status"], "ambiguous")

    def test_incomplete_compatible_candidate_blocks_unique_claim(self):
        other = dict(self.candidate, record_id="unresolved-candidate", round_id=None)
        self.assertEqual(ft.reconcile_bout(self.local, [self.candidate, other])["status"], "ambiguous")

    def test_local_slug_not_misinterpreted_as_official_tournament_id(self):
        result = ft.reconcile_bout({"tournament_id": "turinfoil2020", "weapon": "foil"}, [self.candidate])
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["unresolved_local_tournament_label"], "turinfoil2020")

    def test_bye_is_not_candidate_local_bout(self):
        self.assertEqual(ft.reconcile_bout(self.local, [dict(self.candidate, is_bye=True)])["status"], "no_match")

    def test_pool_id_required_in_addition_to_round(self):
        candidate = ft.normalize_event(synthetic_detail(), {"pools": pool_payload()})["bouts"][0]
        local = local_from(candidate)
        local.pop("pool_id")
        self.assertEqual(ft.reconcile_bout(local, [candidate])["status"], "insufficient_evidence")

    def test_does_not_mutate_inputs(self):
        before = copy.deepcopy((self.local, self.candidate))
        ft.reconcile_bout(self.local, [self.candidate])
        self.assertEqual(before, (self.local, self.candidate))


class RealFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shanghai = ft.normalize_event(raw(6), {"entries": [raw(14), raw(20), raw(21)], "results": [raw(13), raw(18), raw(19)], "pools": raw(16), "pool_results": raw(17), "tableau": raw(15)})
        cls.paris = ft.normalize_event(raw(24), {"entries": raw(32), "results": raw(33), "pools": raw(34), "pool_results": raw(35), "tableau": raw(25)})
        cls.turin = ft.normalize_event(raw(26), {"entries": [raw(39), raw(45)], "results": [raw(36), raw(44)], "pools": raw(37), "pool_results": raw(38), "tableau": raw(27)})

    def test_real_shanghai_entries_and_results_do_not_have_same_count(self):
        self.assertEqual((len(self.shanghai["entries"]), len(self.shanghai["results"])), (232, 233))
        self.assertIn("entry_result_counts_differ", self.shanghai["warnings"])
        self.assertIsNone(self.shanghai["coverage"]["complete"])

    def test_real_shanghai_pools_and_bye_slots(self):
        rows = self.shanghai["bouts"]
        self.assertEqual(sum(row["phase"] == "pool" for row in rows), 651)
        self.assertEqual(sum(row["is_bye"] for row in rows), 119)
        self.assertEqual(sum(row["phase"] == "main" for row in rows), 63)

    def test_real_medical_status_zero_zero_is_not_a_draw(self):
        row = next(row for row in self.shanghai["bouts"] if "MED" in row.get("raw_new_statuses", []))
        self.assertEqual((row["score_a"], row["score_b"]), (0, 0))
        self.assertTrue(row["outcome_known"])
        self.assertFalse(row["score_usable"])
        self.assertEqual(row["state"], "special_status")

    def test_real_paris_team_entries_are_fencers_not_team_rank_rows(self):
        self.assertEqual((len(self.paris["entries"]), len(self.paris["teams"]), len(self.paris["results"])), (89, 24, 23))
        self.assertEqual(self.paris["entries"][0]["name"], "LUKINS Tianji")
        self.assertEqual(self.paris["entries"][0]["published_name"], "Australia")
        self.assertTrue(all(row["participant_kind"] == "athlete" for row in self.paris["entries"]))
        self.assertTrue(all(row["participant_kind"] == "team" for row in self.paris["results"]))

    def test_real_paris_teams_36_29_and_all_39_fenced_matches(self):
        rows = self.paris["team_matches"]
        self.assertEqual(len(rows), 48)
        self.assertEqual(sum(row["score_usable"] for row in rows), 39)
        sample = next(row for row in rows if (row["score_a"], row["score_b"]) == (29, 36))
        self.assertEqual((sample["type"], sample["format"], sample["target_score"]), ("T", "team_match", 45))
        self.assertEqual(self.paris["relays"], [])

    def test_french_third_place_is_classification_not_second_final(self):
        sample = next(row for row in self.paris["team_matches"] if row["round_label"] == "Troisième place")
        self.assertEqual(sample["phase"], "classification")
        self.assertEqual(sum(row["phase"] == "main" and row["score_usable"] for row in self.paris["team_matches"]), 22)
        self.assertEqual(sum(row["phase"] == "classification" and row["score_usable"] for row in self.paris["team_matches"]), 17)

    def test_real_turin_candidate_volpi_kiefer_is_semifinal_14_15(self):
        pair = [row for row in self.turin["bouts"] if {participant["id"] for participant in (row["participant_a"], row["participant_b"]) if participant} == {19878, 21717}]
        self.assertEqual(len(pair), 1)
        self.assertEqual((pair[0]["round_id"], pair[0]["phase"]), ("B4", "main"))
        self.assertEqual((pair[0]["participant_a"]["id"], pair[0]["score_a"], pair[0]["score_b"]), (21717, 15, 14))
        local = {"athlete_a_id": 19878, "athlete_b_id": 21717, "weapon": "F", "tournament_id": "turinfoil2020"}
        self.assertEqual(ft.reconcile_bout(local, pair)["status"], "insufficient_evidence")

    def test_real_turin_victory_at_four_all_not_misclassified_as_unknown(self):
        row = next(row for row in self.turin["bouts"] if row["phase"] == "pool" and row["score_a"] == row["score_b"] == 4 and row["published_winner_flags"] == [False, True])
        self.assertEqual(row["winner"], "b")
        self.assertTrue(row["score_usable"])
        groups = [group for group in self.turin["statistics"]["groups"] if group["phase"] == "pool"]
        self.assertEqual(sum(group["score_pair_denominator"] for group in groups), 477)
        self.assertEqual(sum(group["equal_score_decided_results"]["count"] for group in groups), 1)
        self.assertEqual(sum(group["unknown_outcomes_excluding_byes"] for group in groups), 6)

    def test_real_turin_abandonment_not_competitive_zero_zero(self):
        rows = [row for row in self.turin["bouts"] if "A" in row.get("raw_statuses", [])]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["state"], "special_status")
        self.assertFalse(rows[0]["score_usable"])

    def test_classification_rank_is_not_current_or_historical_world_rank(self):
        row = self.shanghai["results"][0]
        self.assertEqual((row["placement"], row["published_overall_ranking"]), (1, 2))
        self.assertFalse(row["ranking_valid_for_history"])
        self.assertIsNone(row["ranking_effective_date"])

    def test_all_outputs_json_safe_and_raw_fixtures_unchanged(self):
        for result in (self.shanghai, self.paris, self.turin):
            json.dumps(result, allow_nan=False)
        ledger = json.loads((AUDIT / "network.json").read_text(encoding="utf-8"))
        for item in ledger:
            if item.get("raw_response"):
                with self.subTest(index=item["index"]):
                    self.assertEqual(hashlib.sha256((AUDIT / item["raw_response"]).read_bytes()).hexdigest(), item["sha256"])

    def test_historical_group_id_is_not_the_result_competition_id(self):
        group = next(item for item in raw(54)["items"] if item["location"] == "Turin")
        self.assertEqual(group["groupType"], "competition")
        self.assertEqual((group["id"], group["events"][0]["id"]), (6831, 458))
        self.assertEqual(group["events"][0]["season"], 2020)
        self.assertIsNone(self.turin["event"]["tournament_id"])

    def test_bad_calendar_dates_are_also_bad_in_official_detail(self):
        for number in (50, 51):
            with self.subTest(number=number), self.assertRaises(ft.FIEStructureError) as caught:
                ft.parse_event_metadata(raw(number))
            self.assertEqual(caught.exception.code, "invalid_date_range")

    def test_senior_all_weapons_calendar_has_181_explicit_records(self):
        result = ft.parse_calendar([raw(52), raw(53)])
        self.assertTrue(result["coverage"]["complete"])
        self.assertEqual(len(result["items"]), 181)
        self.assertEqual({row["weapon"] for row in result["items"]}, {"F", "E", "S"})

    def test_documents_keep_available_but_not_downloaded_status(self):
        document = next(item for item in self.paris["documents"] if item["source_field"] == "pools")
        self.assertIn("149299", document["url"])
        self.assertFalse(document["content_verified"])
        self.assertEqual(document["availability"], "published_link_not_fetched")


class FakeResponse:
    def __init__(self, data=None, *, body=None, status=200):
        self.content = body if body is not None else json.dumps(data, ensure_ascii=False).encode()
        self.status_code = status
        self.headers = {"Content-Type": "application/json", "Date": "Sat, 05 Sep 2026 10:00:00 GMT", "Set-Cookie": "never_record_this"}
        self.closed = False

    def iter_content(self, chunk_size):
        for i in range(0, len(self.content), chunk_size):
            yield self.content[i:i + chunk_size]

    def close(self):
        self.closed = True


class FakeSession:
    def __init__(self, responses=()):
        self.responses = list(responses)
        self.headers = {}
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if not self.responses:
            raise AssertionError("Unexpected network call")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class ClientTests(unittest.TestCase):
    def setUp(self):
        parent = AUDIT / "test_tmp"
        parent.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(self.temp.cleanup)
        delay_patch = patch("fencingly_v2.fie_tournaments.time.sleep")
        self.sleep = delay_patch.start()
        self.addCleanup(delay_patch.stop)

    def client(self, responses=(), **kwargs):
        self.session = FakeSession(responses)
        return ft.FIETournamentClient(self.temp.name, session=self.session, **kwargs)

    def test_minimum_pause_cannot_be_lowered(self):
        self.assertGreaterEqual(self.client(min_delay=0).min_delay, 0.65)

    def test_invalid_limits_and_delay_rejected(self):
        for kwargs in ({"min_delay": float("nan")}, {"cache_ttl_days": -1}, {"max_requests": -1}, {"max_documents": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, ft.FIETournamentError)):
                self.client(**kwargs)

    def test_original_response_bytes_and_fetch_timestamp_preserved(self):
        body = b'{\n  "answer" : 7\n}\n'
        client = self.client([FakeResponse(body=body)])
        self.assertEqual(client.get_json("/competitions/seasons"), {"answer": 7})
        first = copy.deepcopy(client.last_response_metadata)
        self.assertEqual(first["sha256"], hashlib.sha256(body).hexdigest())
        self.assertEqual(Path(first["raw_file"]).read_bytes(), body)
        client.get_json("/competitions/seasons")
        self.assertEqual(client.last_response_metadata["fetched_at"], first["fetched_at"])
        self.assertTrue(client.last_response_metadata["cache_hit"])
        self.assertEqual(len(self.session.calls), 1)
        self.assertNotIn("never_record_this", json.dumps(client.last_response_metadata))

    def test_level_type_and_other_public_params_retained_in_provenance(self):
        client = self.client([FakeResponse(page([synthetic_detail(type="E", gender="F")], size=100))])
        data = client.calendar(2026, weapon="F", gender="F", category="S", type_="T")
        params = data["sources"][0]["request_params"]
        self.assertEqual(params["level"], "S")
        self.assertEqual(params["type"], "E")
        self.assertNotIn("category", params)

    def test_offline_cache_miss_does_not_get(self):
        client = self.client(offline=True)
        with self.assertRaises(ft.FIEOfflineError):
            client.get_json("/competition/2026/145")
        self.assertEqual(self.session.calls, [])

    def test_offline_import_requires_original_hash_and_zoned_time(self):
        client = self.client(offline=True)
        body = b'{"items":[]}'
        metadata = {"source_url": ft.API + "/competitions", "request_params": {"level": "S"}, "fetched_at": "2020-01-01T00:00:00+00:00", "sha256": hashlib.sha256(body).hexdigest(), "status": 200}
        client.import_response(body, metadata)
        self.assertEqual(client.get_json("/competitions", {"level": "S"}), {"items": []})
        self.assertEqual(client.last_response_metadata["fetched_at"], metadata["fetched_at"])
        self.assertTrue(client.last_response_metadata["stale"])
        for changed in (dict(metadata, sha256="wrong"), dict(metadata, fetched_at="2020-01-01")):
            with self.subTest(changed=changed), self.assertRaises(ft.FIECacheError):
                client.import_response(body, changed)

    def test_tampered_raw_cache_fails_instead_of_timestamp_reuse(self):
        client = self.client([FakeResponse({"value": 1})])
        client.get_json("/competitions/seasons")
        Path(client.last_response_metadata["raw_file"]).write_bytes(b'{"value":2}')
        with self.assertRaises(ft.FIECacheError):
            client.get_json("/competitions/seasons")
        self.assertEqual(len(self.session.calls), 1)

    def test_new_fetch_does_not_overwrite_prior_payload(self):
        client = self.client([FakeResponse({"value": 1}), FakeResponse({"value": 2})])
        client.get_json("/competitions/seasons")
        first = Path(client.last_response_metadata["raw_file"])
        content = first.read_bytes()
        client.get_json("/competitions/seasons", use_cache=False)
        self.assertNotEqual(first, Path(client.last_response_metadata["raw_file"]))
        self.assertEqual(first.read_bytes(), content)

    def test_http_denial_redirect_rate_limit_not_retried_or_followed(self):
        for status in (302, 401, 403, 429, 500):
            response = FakeResponse({"error": "public failure"}, status=status)
            client = self.client([response])
            with self.subTest(status=status), self.assertRaises(ft.FIETournamentError):
                client.get_json(f"/competition/2026/{status}", use_cache=False)
            self.assertEqual(len(self.session.calls), 1)
            self.assertFalse(self.session.calls[0][1]["allow_redirects"])
            self.assertTrue(response.closed)
            self.assertTrue(Path(client.last_response_metadata["raw_file"]).exists())

    def test_failed_attempt_counts_against_budget(self):
        client = self.client([RuntimeError("network failed")], max_requests=1)
        with self.assertRaises(RuntimeError):
            client.get_json("/competitions/seasons")
        with self.assertRaises(ft.FIETournamentError) as caught:
            client.get_json("/competitions/seasons")
        self.assertEqual(caught.exception.code, "request_budget_exhausted")
        self.assertEqual(client.n_requests, 1)

    def test_json_nan_and_non_json_fail_and_preserve_raw_body(self):
        for body in (b'<!doctype html>not JSON', b'{"x":NaN}'):
            client = self.client([FakeResponse(body=body)])
            with self.subTest(body=body), self.assertRaises(ft.FIEStructureError):
                client.get_json("/competitions/seasons", use_cache=False)
            self.assertTrue(Path(client.last_response_metadata["raw_file"]).exists())

    def test_bounded_response_size(self):
        client = self.client([FakeResponse(body=b"x" * 101)], max_response_bytes=100)
        with self.assertRaises(ft.FIETournamentError) as caught:
            client.get_json("/competitions/seasons")
        self.assertEqual(caught.exception.code, "response_size_limit")

    def test_non_public_hosts_embedded_auth_and_secret_params_rejected(self):
        client = self.client()
        for path, params in (("https://example.com/api", {}), ("https://user:pass@fie.org/api/fie/competitions", {}), ("https://fie.org/api/fie/competitions?token=x", {}), ("/competitions", {"token": "x"})):
            with self.subTest(path=path), self.assertRaises(ft.FIETournamentError):
                client.get_json(path, params)
        self.assertEqual(self.session.calls, [])

    def test_two_page_calendar_is_exhausted_and_does_not_drop_pages(self):
        a, b = synthetic_detail(), synthetic_detail(id=7000, competitionId=146)
        client = self.client([FakeResponse(page([a], size=1, total=2)), FakeResponse(page([b], size=1, total=2, number=2))])
        result = client.calendar(2026, page_size=1)
        self.assertEqual(len(result["items"]), 2)
        self.assertTrue(result["coverage"]["complete"])
        self.assertEqual(result["coverage"]["pages"], 2)

    def test_page_limit_never_claims_completeness(self):
        client = self.client([FakeResponse(page([synthetic_detail()], size=1, total=2))])
        with self.assertRaises(ft.FIEPaginationError) as caught:
            client.calendar(2026, page_size=1, max_pages=1)
        self.assertEqual(caught.exception.code, "page_limit")

    def test_client_rejects_ignored_filter(self):
        client = self.client([FakeResponse(page([synthetic_detail(gender="M")], size=100))])
        with self.assertRaises(ft.FIEIdentityError):
            client.calendar(2026, gender="F")

    def test_offset_pagination(self):
        client = self.client([FakeResponse({"items": [{"id": 34}, {"id": 86}], "total": 3}), FakeResponse({"items": [{"id": 87}], "total": 3})])
        result = client.tournaments(2026, limit=2)
        self.assertEqual(result["coverage"]["retrieved"], 3)
        self.assertEqual(self.session.calls[1][1]["params"]["offset"], 2)

    def test_ignored_offset_and_repeated_ids_are_not_complete(self):
        client = self.client([FakeResponse({"items": [{"id": 34}], "total": 2}), FakeResponse({"items": [{"id": 34}], "total": 2})])
        with self.assertRaises(ft.FIEIdentityError):
            client.tournaments(2026, limit=1)

    def test_document_download_bounded_and_not_implicit(self):
        detail = synthetic_detail(invitationUrl="https://static.fie.org/uploads/1/synthetic.pdf")
        descriptor = ft.document_links(detail)[0]
        client = self.client([FakeResponse(body=b"%PDF-synthetic-not-an-official-fixture")], max_documents=1)
        result = client.download_document(descriptor)
        self.assertEqual(result["bytes"], len(b"%PDF-synthetic-not-an-official-fixture"))
        with self.assertRaises(ft.FIETournamentError):
            client.download_document(descriptor, use_cache=False)

    def test_event_unknown_section_rejected_before_get(self):
        client = self.client()
        with self.assertRaises(ft.FIEStructureError):
            client.event(2026, 34, 145, sections=["relays"])
        self.assertEqual(self.session.calls, [])

    def test_tournament_duplicate_event_ids_rejected(self):
        data = raw(22)
        data["events"].append(copy.deepcopy(data["events"][0]))
        client = self.client([FakeResponse(data)])
        with self.assertRaises(ft.FIEIdentityError):
            client.tournament(34)

    def test_authenticated_or_cookie_session_refused_before_get(self):
        for key in ("Authorization", "Cookie", "Proxy-Authorization"):
            session = FakeSession()
            session.headers[key] = "synthetic-secret-not-sent"
            with self.subTest(key=key), self.assertRaises(ft.FIETournamentError):
                ft.FIETournamentClient(self.temp.name, session=session)
            self.assertEqual(session.calls, [])

    def test_http_media_and_malformed_addresses_never_fetched(self):
        client = self.client()
        for path in ("http://fie.org/api/fie/competitions", "https://static.fie.org/movie.mp4", "https://fie.org:bad/api/fie/competitions", "//example.com/anything", "relative"):
            with self.subTest(path=path), self.assertRaises(ft.FIETournamentError):
                client.get_json(path)
        self.assertEqual(self.session.calls, [])

    def test_document_cannot_bypass_document_budget_via_json_method(self):
        client = self.client()
        for path in ("https://static.fie.org/uploads/1/synthetic.pdf", "/competition/2026/145/entry/pdf"):
            with self.subTest(path=path), self.assertRaises(ft.FIETournamentError):
                client.get_json(path)
        self.assertEqual(self.session.calls, [])

    def test_json_overflow_nonfinite_numbers_rejected(self):
        client = self.client([FakeResponse(body=b'{"x":1e999}')])
        with self.assertRaises(ft.FIEStructureError):
            client.get_json("/competitions/seasons")

    def test_text_booleans_not_silently_truthy(self):
        with self.assertRaises(ValueError):
            self.client(offline="false")
        client = self.client()
        with self.assertRaises(ValueError):
            client.tournaments(2026, finished="false")

    def test_cache_metadata_request_mismatch_raises(self):
        client = self.client([FakeResponse({"value": 1})])
        client.get_json("/competitions/seasons")
        path = next((Path(self.temp.name) / "responses").glob("*/*.json"))
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata["request_params"] = {"season": 9999}
        path.write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaises(ft.FIECacheError):
            client.get_json("/competitions/seasons")
        self.assertEqual(len(self.session.calls), 1)

    def test_future_fetch_timestamp_is_not_valid_provenance(self):
        body = b'{"items":[]}'
        client = self.client(offline=True)
        client.import_response(body, {"source_url": ft.API + "/competitions", "request_params": {}, "sha256": hashlib.sha256(body).hexdigest(), "fetched_at": "2999-01-01T00:00:00+00:00", "status": 200})
        with self.assertRaises(ft.FIECacheError):
            client.get_json("/competitions")

    def test_cache_prefers_fetch_time_over_later_import_time(self):
        client = self.client(offline=True)
        for year in (2021, 2020):
            body = json.dumps({"year": year}).encode()
            client.import_response(body, {"source_url": ft.API + "/competitions", "request_params": {}, "sha256": hashlib.sha256(body).hexdigest(), "fetched_at": f"{year}-01-01T00:00:00+00:00", "status": 200})
        self.assertEqual(client.get_json("/competitions"), {"year": 2021})


class AdditionalPureContractTests(unittest.TestCase):
    def test_same_season_competition_different_calendar_ids_are_ambiguous(self):
        items = [synthetic_detail(), synthetic_detail(id=9999)]
        with self.assertRaises(ft.FIEIdentityError):
            ft.parse_calendar(page(items))

    def test_large_integer_ids_are_not_rounded_into_a_match(self):
        candidate = normalize_table(tableau([{"fencer1": side(identity=9007199254740993), "fencer2": side(2, 14, False)}]))["bouts"][0]
        self.assertEqual(candidate["participant_a"]["id"], 9007199254740993)
        local = local_from(candidate)
        local["participant_a"]["id"] = "9007199254740992"
        self.assertEqual(ft.reconcile_bout(local, [candidate])["status"], "no_match")

    def test_conflicting_id_aliases_not_accepted(self):
        candidate = normalize_table()["bouts"][0]
        local = dict(local_from(candidate), athlete_a_id=999)
        self.assertEqual(ft.reconcile_bout(local, [candidate])["status"], "insufficient_evidence")

    def test_ambiguous_event_id_requires_explicit_namespace(self):
        candidate = normalize_table()["bouts"][0]
        local = dict(local_from(candidate), event_id=145)
        self.assertEqual(ft.reconcile_bout(local, [candidate])["status"], "insufficient_evidence")
        local.update(event_id=6707, calendar_id=6707)
        self.assertEqual(ft.reconcile_bout(local, [candidate])["status"], "matched")

    def test_explicit_bout_date_outside_event_is_rejected(self):
        candidate = normalize_table()["bouts"][0]
        local = dict(local_from(candidate), bout_date="2026-05-20")
        self.assertEqual(ft.reconcile_bout(local, [candidate])["status"], "no_match")
        local["bout_date"] = "2026-05-16"
        result = ft.reconcile_bout(local, [candidate])
        self.assertEqual(result["status"], "matched")
        self.assertIsNone(result["match"]["date"])

    def test_explicit_competition_class_mismatch_not_ignored(self):
        candidate = normalize_table()["bouts"][0]
        local = dict(local_from(candidate), competition_category="A")
        self.assertEqual(ft.reconcile_bout(local, [candidate])["status"], "no_match")

    def test_declared_classification_without_final_not_called_preliminary(self):
        detail = synthetic_detail()
        detail["tableauList"][0]["name"] = "Tableau 9-16 de 8"
        row = normalize_table(tableau(suite="Suite_A", round_id="A8"), detail)["bouts"][0]
        self.assertEqual(row["phase"], "classification")

    def test_inconsistent_score_does_not_change_format_or_enter_statistics(self):
        event = normalize_table(tableau([{"fencer1": side(score=45), "fencer2": side(2, 40, False)}]))
        row = event["bouts"][0]
        self.assertEqual(row["format"], "individual_15")
        self.assertFalse(row["score_usable"])
        self.assertEqual(event["statistics"]["groups"][0]["score_pair_denominator"], 0)

    def test_eligibility_conflict_between_duplicates_is_not_ignored(self):
        row = normalize_table()["bouts"][0]
        with self.assertRaises(ft.FIEIdentityError):
            ft.event_statistics([row, dict(row, score_usable=False)])

    def test_unknown_statistics_envelope_is_typed_error(self):
        with self.assertRaises(ft.FIEStructureError):
            ft.event_statistics({"matches": []})

    def test_not_requested_classification_counts_are_null_not_empty_population(self):
        stats = normalize_table()["statistics"]
        self.assertIsNone(stats["classification"]["entries"])
        self.assertIsNone(stats["classification"]["results"])

    def test_exception_details_are_json_safe(self):
        error = ft.FIEStructureError("synthetic", "invalid field", value=float("nan"))
        self.assertIsNone(error.details["value"])
        json.dumps(error.details, allow_nan=False)

    def test_normalization_preserves_all_original_payloads(self):
        detail, pools, tables = synthetic_detail(), pool_payload(), tableau()
        before = copy.deepcopy((detail, pools, tables))
        ft.normalize_event(detail, {"pools": pools, "tableau": tables})
        self.assertEqual((detail, pools, tables), before)


if __name__ == "__main__":
    unittest.main()
