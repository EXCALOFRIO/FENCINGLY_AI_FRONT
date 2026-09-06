from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fencingly_v2.fie_client import FIEClient, FIEError, enrich_with_profiles, match_names, norm_name

try:
    from fencingly_v2 import ranking_context as rc
except ImportError:
    rc = None

AUDIT = Path(__file__).resolve().parents[1] / "agents" / "audit_ranking_20260905"
SOURCE = {
    "source_url": "https://fie.org/api/fie/fencers/ranking",
    "fetched_at": "2026-09-05T10:00:00+00:00",
    "cache_mtime": "2026-09-05T10:00:00+00:00",
    "sha256": "a" * 64,
}
BASE = {"id": 19878, "rank": 13, "season": 2027, "category": "S", "weapon": "F", "gender": "F", "type": "I"}


def dated(rank=2, when="2023-03-01", **changes):
    return dict(BASE, rank=rank, season=2023, kind="as_of", effective_date=when) | changes


def rows(value):
    return value.to_dict("records") if hasattr(value, "to_dict") else value


def missing(value):
    return value is None or isinstance(value, float) and math.isnan(value)


class RankingContextTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(rc, "ranking_context module not implemented")

    def test_current_profile_birthdate_is_not_ranking_date(self):
        snap = rc.ranking_snapshot(dict(BASE, date="1992-04-15"), source=SOURCE)
        self.assertEqual(snap["rank"], 13)
        self.assertEqual(snap["kind"], "current")
        self.assertIsNone(snap["effective_date"])
        self.assertFalse(snap["valid_for_history"])
        self.assertEqual(snap["rank_semantics"], "ordinal_not_probability")

    def test_cache_mtime_is_not_fetch_timestamp(self):
        snap = rc.ranking_snapshot(BASE, source={"cache_mtime": "2019-01-01T00:00:00+00:00"})
        self.assertIsNone(snap["source"]["fetched_at"])
        self.assertIn("source_timestamp_unknown", snap["warnings"])
        self.assertIsNone(snap["effective_date"])

    def test_source_metadata_does_not_leak_headers_or_secrets(self):
        snap = rc.ranking_snapshot(BASE, source=SOURCE | {"Authorization": "secret", "headers": {"Cookie": "secret"}})
        self.assertNotIn("secret", json.dumps(snap))

    def test_date_missing_not_guessed_from_season(self):
        snap = rc.ranking_at_date([dict(BASE, season=2019)], "2020-01-01", source=SOURCE)
        self.assertIsNone(snap["rank"])
        self.assertFalse(snap["valid"])
        self.assertEqual(snap["samples"]["missing_date"], 1)

    def test_profile_and_ranking_page_birthdate_not_accepted_as_history(self):
        snap = rc.ranking_at_date([dict(BASE, season=2019, date="1992-04-15")], "2023-01-01")
        self.assertIsNone(snap["rank"])

    def test_future_date_is_excluded_and_latest_prior_selected(self):
        snap = rc.ranking_at_date([dated(8, "2023-01-01"), dated(1, "2023-12-01"), dated(3, "2023-03-01")], "2023-04-01")
        self.assertEqual(snap["rank"], 3)
        self.assertEqual(snap["effective_date"], "2023-03-01")
        self.assertEqual(snap["samples"]["future"], 1)

    def test_exact_date_is_allowed_for_ranking(self):
        snap = rc.ranking_at_date([dated()], "2023-03-01")
        self.assertTrue(snap["valid"])

    def test_season_end_after_target_is_not_available(self):
        row = dated(1, "2023-07-31", kind="season_end", season_end_date="2023-07-31")
        snap = rc.ranking_at_date([row], "2023-03-01")
        self.assertIsNone(snap["rank"])
        self.assertEqual(snap["samples"]["future"], 1)

    def test_season_end_date_must_be_explicit(self):
        snap = rc.ranking_snapshot(dict(BASE, season=2019), kind="season_end")
        self.assertFalse(snap["valid"])
        self.assertIn("missing_effective_date", snap["warnings"])

    def test_past_season_end_can_be_selected_but_remains_labelled(self):
        row = dict(BASE, rank=2, season=2022, kind="season_end", season_end_date="2022-07-31")
        snap = rc.ranking_at_date([row], "2023-01-01")
        self.assertEqual(snap["rank"], 2)
        self.assertEqual(snap["kind"], "season_end")
        self.assertTrue(snap["valid_for_history"])

    def test_contradictory_season_end_date_rejected(self):
        row = dated(kind="season_end", season_end_date="2023-07-31")
        self.assertFalse(rc.ranking_at_date([row], "2023-04-01")["valid"])

    def test_current_rank_never_used_by_historical_selector(self):
        row = dated(kind="current")
        self.assertIsNone(rc.ranking_at_date([row], "2023-04-01")["rank"])

    def test_invalid_as_of_date_rejected(self):
        for value in (None, float("nan"), "2023", "not a date", "2023-02-30"):
            with self.subTest(value=value):
                self.assertFalse(rc.ranking_at_date([dated()], value)["valid"])

    def test_invalid_rank_not_zero_or_probability(self):
        for value in (None, float("nan"), float("inf"), "NaN", "", 0, -1, True, 1.5):
            with self.subTest(value=value):
                snap = rc.ranking_snapshot(dict(BASE, rank=value), source=SOURCE)
                self.assertIsNone(snap["rank"])
                self.assertFalse(snap["valid"])
                json.dumps(snap, allow_nan=False)

    def test_numeric_strings_and_nan_points(self):
        snap = rc.ranking_snapshot(dict(BASE, rank="13.0", points=float("nan")), source=SOURCE)
        self.assertEqual(snap["rank"], 13)
        self.assertIsNone(snap["points"])
        json.dumps(snap, allow_nan=False)

    def test_history_category_filter_does_not_override_junior(self):
        snap = rc.ranking_at_date([dated(1, category="J"), dated(4, "2023-02-01")], "2023-04-01", category="S")
        self.assertEqual(snap["rank"], 4)
        self.assertEqual(snap["samples"]["incompatible_scope"], 1)

    def test_history_mixed_unfiltered_scope_requires_selection(self):
        snap = rc.ranking_at_date([dated(category="J"), dated(4, "2023-02-01")], "2023-04-01")
        self.assertFalse(snap["valid"])
        self.assertIn("ambiguous_history_scope", snap["warnings"])

    def test_conflicting_same_date_ranks_not_arbitrary(self):
        snap = rc.ranking_at_date([dated(1), dated(4)], "2023-04-01")
        self.assertIsNone(snap["rank"])
        self.assertIn("ambiguous_snapshot", snap["warnings"])

    def test_history_mixed_athlete_ids_rejected(self):
        snap = rc.ranking_at_date([dated(1), dated(4, "2023-02-01", id=21717)], "2023-04-01")
        self.assertFalse(snap["valid"])

    def test_identical_duplicates_do_not_change_selected_rank(self):
        snap = rc.ranking_at_date([dated(), dated()], "2023-04-01")
        self.assertEqual(snap["rank"], 2)
        self.assertEqual(snap["samples"]["duplicate_snapshots"], 1)

    def test_missing_scope_is_explicit(self):
        data = {k: v for k, v in BASE.items() if k != "type"}
        snap = rc.ranking_snapshot(data)
        self.assertIsNone(snap["type"])
        self.assertFalse(snap["valid"])

    def test_declared_source_scope_is_preserved_not_fabricated(self):
        data = {k: v for k, v in BASE.items() if k != "type"}
        snap = rc.ranking_snapshot(data, source=SOURCE | {"request_params": {"type": "I"}})
        self.assertEqual(snap["type"], "I")
        self.assertEqual(snap["scope_origin"]["type"], "request_params")

    def test_current_comparison_ordinal_only(self):
        a = rc.ranking_snapshot(BASE, source=SOURCE)
        b = rc.ranking_snapshot(dict(BASE, id=21717, rank=12), source=SOURCE)
        comparison = rc.compare_rankings(a, b)
        self.assertTrue(comparison["comparable"])
        self.assertEqual(comparison["higher_ranked"], "B")
        self.assertNotIn("probability", comparison)
        self.assertNotIn("win_probability", comparison)

    def test_comparison_rejects_category_weapon_gender_type_season_kind_mismatch(self):
        a = rc.ranking_snapshot(BASE, source=SOURCE)
        for field, value in (("category", "J"), ("weapon", "E"), ("gender", "M"), ("type", "T"), ("season", 2025)):
            with self.subTest(field=field):
                b = rc.ranking_snapshot(dict(BASE, id=21717, **{field: value}), source=SOURCE)
                self.assertFalse(rc.compare_rankings(a, b)["comparable"])
        b = rc.ranking_snapshot(dated(id=21717), kind="as_of", source=SOURCE)
        self.assertFalse(rc.compare_rankings(a, b)["comparable"])

    def test_current_unknown_or_different_observation_dates_not_comparable(self):
        a = rc.ranking_snapshot(BASE, source=SOURCE)
        for source in ({}, SOURCE | {"fetched_at": "2026-09-04T10:00:00+00:00"}):
            b = rc.ranking_snapshot(dict(BASE, id=21717), source=source)
            self.assertFalse(rc.compare_rankings(a, b)["comparable"])

    def test_historical_comparison_requires_same_effective_date(self):
        a = rc.ranking_at_date([dated()], "2023-04-01")
        b = rc.ranking_at_date([dated(1, "2023-02-01", id=21717)], "2023-04-01")
        self.assertFalse(rc.compare_rankings(a, b)["comparable"])

    def test_historical_comparison_rechecks_future_cutoff(self):
        a = rc.ranking_snapshot(dated(), kind="as_of")
        b = rc.ranking_snapshot(dated(id=21717), kind="as_of")
        self.assertFalse(rc.compare_rankings(a, b, as_of_date="2023-01-01")["comparable"])

    def test_real_profile_history_cannot_supply_2019_bout_ranking(self):
        profile = json.loads((AUDIT / "fixtures" / "profile_19878.json").read_text(encoding="utf-8"))
        result = rc.athlete_context(profile, as_of_date="2019-05-17", source=SOURCE, type_="I")
        self.assertEqual(result["current_rank"]["rank"], 13)
        self.assertIsNone(result["historical_rank"])
        self.assertGreater(result["historical_selection"]["samples"]["missing_date"], 0)

    def test_contextualize_matchup_is_pure_and_refuses_invalid_history(self):
        a = dict(BASE, name="VOLPI Alice", ranking=[dict(BASE, season=2019)])
        b = dict(BASE, id=21717, name="KIEFER Lee", rank=12)
        before = copy.deepcopy((a, b))
        result = rc.contextualize_matchup(a, b, as_of_date="2019-05-17", source_a=SOURCE, source_b=SOURCE)
        self.assertIsNone(result["historical_comparison"])
        self.assertTrue(result["current_comparison"]["comparable"])
        self.assertEqual(before, (a, b))
        json.dumps(result, allow_nan=False)

    def test_contextualize_valid_history(self):
        result = rc.contextualize_matchup(BASE, dict(BASE, id=21717), as_of_date="2023-04-01",
                                        history_a=[dated()], history_b=[dated(1, id=21717)], source_a=SOURCE, source_b=SOURCE)
        self.assertTrue(result["historical_comparison"]["comparable"])

    def test_snapshot_preserves_declared_kind_and_cannot_relabel_current(self):
        self.assertEqual(rc.ranking_snapshot(dated())["kind"], "as_of")
        snap = rc.ranking_snapshot(dict(BASE, kind="current"), kind="as_of", effective_date="2019-01-01")
        self.assertFalse(snap["valid_for_history"])
        self.assertIn("kind_mismatch", snap["warnings"])

    def test_explicit_date_cannot_override_conflicting_record(self):
        snap = rc.ranking_snapshot(dated(1, "2023-12-01"), effective_date="2023-01-01")
        self.assertFalse(snap["valid_for_history"])
        self.assertIn("effective_date_mismatch", snap["warnings"])

    def test_profile_id_and_metadata_endpoint_must_agree(self):
        source = SOURCE | {"source_url": "https://fie.org/api/fie/fencer/999"}
        snap = rc.ranking_snapshot(BASE, source=source)
        self.assertFalse(snap["valid"])
        self.assertIn("source_athlete_id_mismatch", snap["warnings"])

    def test_missing_or_conflicting_athlete_ids_rejected(self):
        for row in (dict(BASE, id=None), dict(BASE, id=float("nan")), dict(BASE, athlete_id=21717)):
            with self.subTest(row=row):
                self.assertFalse(rc.ranking_snapshot(row)["valid"])

    def test_invalid_kind_nan_does_not_leak_into_json(self):
        snap = rc.ranking_snapshot(dict(BASE, kind=float("nan")))
        self.assertFalse(snap["valid"])
        json.dumps(snap, allow_nan=False)

    def test_season_range_label_does_not_manufacture_dates(self):
        snap = rc.ranking_snapshot(dict(BASE, season="2022-2023"), kind="season_end")
        self.assertEqual(snap["season"], "2022-2023")
        self.assertIsNone(snap["effective_date"])
        self.assertFalse(snap["valid"])

    def test_competition_placement_not_world_ranking(self):
        row = dict(BASE, effective_date="2023-01-01", placement=1, place=1)
        del row["rank"]
        self.assertIsNone(rc.ranking_at_date([row], "2023-02-01")["rank"])

    def test_raw_history_profile_rejected_not_iterated_as_keys(self):
        result = rc.ranking_at_date(dict(BASE, ranking=[dated()]), "2023-04-01")
        self.assertFalse(result["valid"])
        self.assertIn("history_must_be_records_not_profile", result["warnings"])

    def test_nan_history_is_missing_not_an_iteration_error(self):
        result = rc.ranking_at_date(float("nan"), "2023-04-01")
        self.assertIsNone(result["rank"])
        context = rc.athlete_context(dict(BASE, ranking=float("nan")), as_of_date="2023-04-01")
        self.assertIsNone(context["historical_rank"])
        json.dumps(context, allow_nan=False)

    def test_source_query_secrets_and_credentials_removed(self):
        source = SOURCE | {"source_url": "https://user:secret@fie.org/api/fie/fencer/19878?token=secret#secret",
                           "request_params": {"season": 2027, "token": "secret"}}
        snap = rc.ranking_snapshot(BASE, source=source)
        self.assertNotIn("secret", json.dumps(snap))
        self.assertNotIn("user:", snap["source"]["source_url"])

    def test_profile_embedded_history_keeps_source(self):
        profile = dict(BASE, ranking=[dated()], _source=SOURCE)
        result = rc.athlete_context(profile, as_of_date="2023-04-01")
        self.assertEqual(result["historical_rank"]["source"]["sha256"], SOURCE["sha256"])
        self.assertEqual(result["historical_rank"]["source"]["json_pointer"], "/ranking/0")

    def test_current_comparison_is_never_historical_when_cutoff_supplied(self):
        a = rc.ranking_snapshot(BASE, source=SOURCE)
        b = rc.ranking_snapshot(dict(BASE, id=21717), source=SOURCE)
        result = rc.compare_rankings(a, b, as_of_date="2019-01-01")
        self.assertFalse(result["comparable"])

    def test_comparison_carries_temporal_scope_and_staleness_note(self):
        a = rc.ranking_at_date([dated()], "2023-04-01")
        b = rc.ranking_at_date([dated(1, id=21717)], "2023-04-01")
        result = rc.compare_rankings(a, b, as_of_date="2023-04-01")
        self.assertTrue(result["comparable"])
        self.assertEqual(result["kind"], "as_of")
        self.assertEqual(result["effective_date"], "2023-03-01")
        self.assertEqual(result["scope"]["type"], "I")
        self.assertIn("last_observation_not_interpolated", result["notes"])


class HeadToHeadTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(rc, "ranking_context module not implemented")
        self.row = {"score1": 15, "score2": 13, "bout_date": "2023-01-01", "category": "S", "weapon": "F", "gender": "F", "type": "I"}

    def payload(self, matches):
        return {"fencer1": {"id": "19878"}, "fencer2": {"id": "21717"}, "matches": matches}

    def summary(self, matches, **kwargs):
        return rc.head_to_head_summary(self.payload(matches), 19878, 21717, **kwargs)

    def test_missing_h2h_is_not_tied_zero_zero(self):
        for data in (None, {}, self.payload([])):
            result = rc.head_to_head_summary(data, 19878, 21717)
            self.assertEqual(result["groups"], [])
            self.assertIsNone(result["complete"])
            self.assertIsNone(result["unknown_total"])
            self.assertNotIn("tied", result)

    def test_only_explicit_results_count(self):
        result = self.summary([self.row, dict(self.row, score1=None), dict(self.row, score1=13), dict(self.row, score1=float("nan"))])
        group = result["groups"][0]
        self.assertEqual(group["wins_a"], 1)
        self.assertEqual(group["wins_b"], 0)
        self.assertEqual(group["unknown_results"], 3)
        self.assertEqual(group["explicit_results"], 1)

    def test_no_decided_results_remain_unknown(self):
        group = self.summary([dict(self.row, score1=0, score2=0)])["groups"][0]
        self.assertIsNone(group["wins_a"])
        self.assertIsNone(group["wins_b"])

    def test_swapped_endpoint_orientation_is_respected(self):
        result = rc.head_to_head_summary(self.payload([self.row]), 21717, 19878)
        self.assertEqual(result["groups"][0]["wins_b"], 1)

    def test_wrong_identity_not_counted(self):
        result = rc.head_to_head_summary(self.payload([self.row]), 999, 19878)
        self.assertEqual(result["groups"], [])
        self.assertIn("pair_identity_mismatch", result["warnings"])

    def test_prior_excludes_same_day_future_and_missing_dates(self):
        result = self.summary([self.row, dict(self.row, bout_date="2023-03-01"), dict(self.row, bout_date="2024-01-01"), dict(self.row, bout_date=None)], before_date="2023-03-01")
        self.assertEqual(result["samples"]["eligible"], 1)
        self.assertEqual(result["samples"]["excluded"]["future_or_same_day"], 2)
        self.assertEqual(result["samples"]["excluded"]["missing_date"], 1)

    def test_fie_event_start_date_not_a_verified_prior_bout_date(self):
        row = {k: v for k, v in self.row.items() if k != "bout_date"}
        row["date"] = "2023-01-01 00:00:00"
        result = self.summary([row], before_date="2023-01-02")
        self.assertEqual(result["samples"]["eligible"], 0)
        self.assertEqual(result["samples"]["excluded"]["unverified_event_date"], 1)

    def test_verified_event_end_bounds_prior_without_guessing(self):
        row = {k: v for k, v in self.row.items() if k != "bout_date"}
        row.update(date="2023-01-01", event_end_date="2023-01-04")
        self.assertEqual(self.summary([row], before_date="2023-01-05")["samples"]["eligible"], 1)
        self.assertEqual(self.summary([row], before_date="2023-01-04")["samples"]["eligible"], 0)

    def test_team_senior_junior_and_unknown_types_are_separate(self):
        unknown = {k: v for k, v in self.row.items() if k != "type"}
        result = self.summary([self.row, dict(self.row, type="T", score1=45, score2=40), dict(self.row, category="J"), unknown])
        self.assertEqual(len(result["groups"]), 4)
        self.assertEqual(result["samples"]["unknown_type"], 1)

    def test_relay_format_is_team_not_individual(self):
        row = {k: v for k, v in self.row.items() if k != "type"}
        result = self.summary([dict(row, format="relevo", score1=45, score2=43)])
        self.assertEqual(result["groups"][0]["type"], "T")

    def test_event_type_world_cup_does_not_define_individual(self):
        row = {k: v for k, v in self.row.items() if k != "type"}
        result = self.summary([dict(row, eventType="A")])
        self.assertIsNone(result["groups"][0]["type"])

    def test_explicit_winner_and_conflicting_scores(self):
        result = self.summary([dict(self.row, isWinner=False)])
        self.assertIsNone(result["groups"][0]["wins_a"])
        self.assertEqual(result["groups"][0]["unknown_results"], 1)

    def test_real_fie_response_is_partial_and_untyped(self):
        data = json.loads((AUDIT / "fixtures" / "h2h_minimal.json").read_text(encoding="utf-8"))
        result = rc.head_to_head_summary(data, 19878, 21717)
        self.assertGreater(result["samples"]["explicit_results"], 0)
        self.assertEqual(result["samples"]["unknown_type"], result["samples"]["eligible"])
        self.assertIsNone(result["complete"])
        self.assertTrue(all(g["type"] is None for g in result["groups"]))


class FakeResponse:
    status_code = 200
    url = "https://fie.org/api/fie/fencer/19878"
    headers = {"Date": "Sat, 05 Sep 2026 10:00:00 GMT", "Set-Cookie": "secret"}
    text = json.dumps(BASE)

    def json(self):
        return json.loads(self.text)


class FakeSession:
    def __init__(self):
        self.headers = {}
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return FakeResponse()


class FIEClientRegressionTests(unittest.TestCase):
    def setUp(self):
        path = AUDIT / "test_tmp"
        path.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=path)
        self.addCleanup(self.temp.cleanup)
        self.session = FakeSession()
        self.client = FIEClient(cache_dir=self.temp.name, min_delay=0, session=self.session)
        self.candidate = {"id": 21717, "firstName": "Lee", "lastName": "KIEFER", "name": "KIEFER Lee", "weapon": "F", "gender": "F", "category": "S"}

    def test_delay_cannot_be_lower_than_point_six(self):
        self.assertGreaterEqual(self.client.min_delay, 0.6)

    def test_legacy_cache_does_not_invent_fetched_at(self):
        cp = Path(self.client._cache_path(FakeResponse.url, {}))
        cp.write_text(FakeResponse.text, encoding="utf-8")
        self.assertEqual(self.client.athlete_profile(19878)["rank"], 13)
        self.assertEqual(len(self.session.calls), 0)
        meta = self.client.last_response_metadata
        self.assertIsNone(meta["fetched_at"])
        self.assertIsNotNone(meta["cache_mtime"])
        self.assertEqual(meta["metadata_status"], "legacy_cache")

    def test_fetch_sidecar_preserves_original_timestamp_on_cache_hit(self):
        self.client.athlete_profile(19878)
        meta = copy.deepcopy(self.client.last_response_metadata)
        self.client.athlete_profile(19878)
        cached = self.client.last_response_metadata
        self.assertEqual(cached["fetched_at"], meta["fetched_at"])
        self.assertEqual(cached["sha256"], meta["sha256"])
        self.assertTrue(cached["cache_hit"])
        self.assertEqual(len(self.session.calls), 1)
        self.assertNotIn("secret", json.dumps(cached))

    def test_changed_cache_cannot_reuse_other_payload_timestamp(self):
        self.client.athlete_profile(19878)
        cp = Path(self.client._cache_path(FakeResponse.url, {}))
        cp.write_text(json.dumps(dict(BASE, rank=99)), encoding="utf-8")
        self.client.athlete_profile(19878)
        self.assertIsNone(self.client.last_response_metadata["fetched_at"])
        self.assertEqual(self.client.last_response_metadata["metadata_status"], "hash_mismatch")

    def test_find_athlete_does_not_choose_first_homonym(self):
        with patch.object(self.client, "search_athlete", return_value=[self.candidate, dict(self.candidate, id=999)]):
            self.assertIsNone(self.client.find_athlete("Lee Kiefer"))

    def test_find_athlete_validates_weapon_and_gender_locally(self):
        data = [dict(self.candidate, id=999, weapon="S"), dict(self.candidate, id=777, gender="M"), self.candidate]
        with patch.object(self.client, "search_athlete", return_value=data):
            self.assertEqual(self.client.find_athlete("Lee Kiefer", weapon="F", gender="F")["id"], 21717)

    def test_matching_duplicate_normalized_names_is_ambiguous(self):
        result = rows(match_names(["Lee Kiefer"], [self.candidate, dict(self.candidate, id=999)], fuzzy=False))[0]
        self.assertTrue(missing(result["fie_id"]))
        self.assertEqual(result["match_type"], "ambiguous")

    def test_matching_scope_and_confirmed_id(self):
        data = [self.candidate, dict(self.candidate, id=999, weapon="S")]
        result = rows(match_names(["Lee Kiefer"], data, fuzzy=False, weapon="F", gender="F"))[0]
        self.assertEqual(result["fie_id"], 21717)
        result = rows(match_names(["Lee Kiefer"], data, fuzzy=False, confirmed_ids={"Lee Kiefer": 999}))[0]
        self.assertEqual(result["fie_id"], 999)
        self.assertEqual(result["match_type"], "confirmed_id")

    def test_repeated_same_athlete_is_not_an_ambiguity(self):
        result = rows(match_names(["Lee Kiefer"], [self.candidate, self.candidate], fuzzy=False))[0]
        self.assertEqual(result["fie_id"], 21717)

    def test_partial_name_requires_confirmation(self):
        result = rows(match_names(["Kiefer"], [self.candidate], fuzzy=False))[0]
        self.assertTrue(missing(result["fie_id"]))
        self.assertEqual(result["match_type"], "confirmation_required")

    def test_nan_name_is_missing(self):
        self.assertEqual(norm_name(float("nan")), "")

    def test_find_explicit_id_does_not_need_name_guess(self):
        with patch.object(self.client, "athlete_profile", return_value=self.candidate), patch.object(self.client, "search_athlete", side_effect=AssertionError("No name search")):
            self.assertEqual(self.client.find_athlete("alias", fencer_id=21717, weapon="F")["id"], 21717)
            self.assertIsNone(self.client.find_athlete("alias", fencer_id=21717, weapon="S"))

    def test_truncated_name_search_cannot_prove_uniqueness(self):
        with patch.object(self.client, "search_athlete", return_value=[self.candidate] * 50):
            self.assertIsNone(self.client.find_athlete("Lee Kiefer", max_pages=1))

    def test_missing_matching_scope_does_not_pass_filter(self):
        for field in ("weapon", "gender"):
            data = [dict(self.candidate, **{field: None})]
            with self.subTest(field=field):
                result = rows(match_names(["Lee Kiefer"], data, fuzzy=False, weapon="F", gender="F"))[0]
                self.assertTrue(missing(result["fie_id"]))

    def test_invalid_confirmed_id_cannot_override_weapon(self):
        result = rows(match_names(["Lee Kiefer"], [self.candidate], confirmed_ids={"Lee Kiefer": 21717}, weapon="S"))[0]
        self.assertTrue(missing(result["fie_id"]))
        self.assertEqual(result["match_type"], "confirmation_invalid")

    def test_ranking_keeps_team_type_and_page_source(self):
        self.client.last_response_metadata = SOURCE | {"request_params": {"type": "T"}}
        with patch.object(self.client, "ranking_page", return_value={"items": [BASE | {"type": "T"}], "totalFound": 1, "pageSize": 100}):
            result = rows(self.client.ranking(2023, "F", "F", type_="T"))[0]
        self.assertEqual(result["type"], "T")
        self.assertEqual(result["_source"]["fetched_at"], SOURCE["fetched_at"])

    def test_auth_or_redirect_does_not_retry_or_follow(self):
        for status in (401, 403, 302):
            response = FakeResponse()
            response.status_code = status
            with self.subTest(status=status), patch.object(self.session, "get", return_value=response) as get, patch("fencingly_v2.fie_client.time.sleep"):
                with self.assertRaises(FIEError):
                    self.client.athlete_profile(19878)
                self.assertEqual(get.call_count, 1)
                self.assertFalse(get.call_args.kwargs["allow_redirects"])
                self.assertIsNone(self.client.last_response_metadata)

    def test_enrich_skips_nan_or_unconfirmed_ids(self):
        data = [{"fie_id": float("nan")}, {"fie_id": 21717, "match_type": "ambiguous"}]
        with patch.object(self.client, "athlete_profile", side_effect=AssertionError("No lookup for unconfirmed ID")):
            self.assertEqual(len(rows(enrich_with_profiles(self.client, data))), 2)

    def test_enrich_marks_current_rank_and_source(self):
        result = rows(enrich_with_profiles(self.client, [{"fie_id": "19878.0", "match_type": "exact"}], only_missing=False))[0]
        self.assertEqual(result["profile_rank"], 13)
        self.assertEqual(result["profile_rank_kind"], "current")
        self.assertEqual(result["profile_rank_season"], 2027)
        self.assertIsNotNone(result["profile_rank_source"]["fetched_at"])

    def test_enrich_does_not_apply_profile_for_wrong_id(self):
        with patch.object(self.client, "athlete_profile", return_value=dict(BASE, id=999)):
            result = rows(enrich_with_profiles(self.client, [{"fie_id": 19878}], only_missing=False))[0]
        self.assertEqual(result["profile_error"], "profile_identity_mismatch")
        self.assertNotIn("profile_rank", result)


if __name__ == "__main__":
    unittest.main()
