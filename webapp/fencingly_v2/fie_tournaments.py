from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import statistics
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote, urlsplit
from uuid import uuid4

from .fie_client import API, BASE, FIEClient, FIEError, gender_code, weapon_code

SCHEMA = "fencingly.fie.v1"
RULES_URL = "https://static.fie.org/uploads/40/204283-Organisation%20rules%20August%202026%20ang.pdf"
TECHNICAL_RULES_URL = "https://static.fie.org/uploads/40/204138-Technical%20rules%20August%202026%20ang.pdf"
RULES_2020_URL = "https://static.fie.org/uploads/24/123994-Organisation%20rules%20ang_july2020.pdf"
SECTIONS = ("entries", "results", "pools", "pool_results", "tableau")
SCOPE_FIELDS = ("season", "competition_id", "weapon", "gender", "category", "type")
TYPE_CODES = {"I": "I", "E": "T", "T": "T"}
OFFICIAL_CATEGORIES = {"A", "GP", "CHM", "CHZ", "JO", "SA"}


class FIETournamentError(FIEError):
    def __init__(self, code: str, message: str, **details):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.details = _safe(details)


class FIEStructureError(FIETournamentError):
    pass


class FIEPaginationError(FIETournamentError):
    pass


class FIEIdentityError(FIETournamentError):
    pass


class FIEOfflineError(FIETournamentError):
    pass


class FIECacheError(FIETournamentError):
    pass


def _integer(value, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    if isinstance(value, str):
        if not re.fullmatch(r"[0-9]+", value):
            return None
        try:
            value = int(value)
        except ValueError:
            return None
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer() or abs(value) > 2 ** 53 - 1:
            return None
        value = int(value)
    return value if value >= minimum else None


def _required_integer(value, label, *, minimum=1):
    result = _integer(value, minimum=minimum)
    if result is None:
        raise FIEStructureError("invalid_integer", label, value=value)
    return result


def _mapping(value, label):
    if not isinstance(value, dict):
        raise FIEStructureError("unknown_structure", f"Expected object: {label}")
    return value


def _array(value, label):
    if not isinstance(value, list):
        raise FIEStructureError("unknown_structure", f"Expected array: {label}")
    return value


def _day(value, label):
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise FIEStructureError("invalid_date", label, value=value)
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError as error:
        raise FIEStructureError("invalid_date", label, value=value) from error


def _stamp(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo is not None else None
    except (AttributeError, ValueError, TypeError):
        return None


def _now():
    return datetime.now(timezone.utc).isoformat()


def _json_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite JSON number")
    return number


def _safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    return copy.deepcopy(value)


def _source(source=None, pointer=None):
    result = _safe(source or {})
    if pointer is not None:
        result["json_pointer"] = pointer
    return result


def _normal_type(value):
    return TYPE_CODES.get(value) if isinstance(value, str) else None


def parse_event_metadata(payload, *, source=None, season=None, competition_id=None, tournament_id=None):
    data = _mapping(payload, "competition detail")
    raw_type = data.get("type")
    if raw_type not in ("I", "E"):
        raise FIEStructureError("unknown_competition_type", "Competition API must declare I or E", raw_type=raw_type)
    for field, choices in (("weapon", {"F", "E", "S"}), ("gender", {"F", "M"}), ("category", {"S", "J", "C", "V", "GV"})):
        if data.get(field) not in choices:
            raise FIEStructureError("unknown_scope", field, value=data.get(field))
    actual_season = _required_integer(data.get("season"), "season")
    actual_competition = _required_integer(data.get("competitionId"), "competitionId")
    calendar_id = _required_integer(data.get("id"), "calendar event id")
    actual_tournament = None if data.get("tournamentId") is None else _required_integer(data["tournamentId"], "tournamentId")
    for label, expected, actual in (("season", season, actual_season), ("competition_id", competition_id, actual_competition), ("tournament_id", tournament_id, actual_tournament)):
        if expected is not None and _required_integer(expected, label) != actual:
            raise FIEIdentityError("event_identity_mismatch", label, expected=expected, actual=actual)
    start, end = _day(data.get("startDate"), "startDate"), _day(data.get("endDate"), "endDate")
    if start and end and start > end:
        raise FIEStructureError("invalid_date_range", "startDate exceeds endDate", season=actual_season, competition_id=actual_competition,
                                calendar_id=calendar_id, start_date=start, end_date=end, source=_source(source))
    public_url = f"{BASE}/tournaments/{actual_season}/{actual_tournament}/event/{actual_competition}/results" if actual_tournament else None
    return {
        "id": f"fie:{actual_season}:{actual_competition}", "season": actual_season,
        "competition_id": actual_competition, "calendar_id": calendar_id, "event_id": calendar_id,
        "route_event_id": actual_competition, "tournament_id": actual_tournament,
        "type": _normal_type(raw_type), "raw_type": raw_type, "weapon": data["weapon"], "gender": data["gender"],
        "category": data["category"], "competition_category": data.get("competitionCategory"),
        "name": data.get("name"), "location": data.get("location"), "country": data.get("country"),
        "start_date": start, "end_date": end, "date_role": "event_range", "bout_date": None,
        "timezone": data.get("timezone"), "public_url": public_url,
        "detail_url": f"{API}/competition/{actual_season}/{actual_competition}",
        "has_results_flag": data.get("hasResults"),
        "reported_counts": {key: data.get(key) for key in ("entriesCount", "fencerCount", "nationCount")},
        "source": _source(source),
        "warnings": ["season_not_calendar_year", "event_dates_not_bout_timestamps", "listing_hasResults_not_reliable_for_availability"],
    }


def parse_page(payload, *, requested_page=None, requested_page_size=None):
    data = _mapping(payload, "paginated response")
    if not all(key in data for key in ("items", "totalFound", "page", "pageSize")):
        raise FIEPaginationError("unknown_pagination", "Required items/totalFound/page/pageSize absent", keys=list(data))
    items = _array(data["items"], "items")
    page = _required_integer(data["page"], "page")
    size = _required_integer(data["pageSize"], "pageSize")
    total = _required_integer(data["totalFound"], "totalFound", minimum=0)
    if requested_page is not None and page != requested_page:
        raise FIEPaginationError("page_not_honored", "Requested and returned page differ", requested=requested_page, actual=page)
    if requested_page_size is not None and size != requested_page_size:
        raise FIEPaginationError("page_size_not_honored", "Requested and returned page size differ", requested=requested_page_size, actual=size)
    expected = max(0, min(size, total - (page - 1) * size))
    if len(items) != expected:
        raise FIEPaginationError("page_length_mismatch", "Cannot prove pagination coverage", expected=expected, actual=len(items), page=page, total=total)
    for item in items:
        _mapping(item, "items[]")
    return {"items": _safe(items), "page": page, "page_size": size, "total": total, "page_count": max(1, math.ceil(total / size))}


def _row_identity(row):
    if "competitionId" in row and "season" in row:
        return ("event", _required_integer(row.get("season"), "season"), _required_integer(row.get("competitionId"), "competitionId"))
    if "fencer" in row:
        fencer = _mapping(row["fencer"], "fencer")
        return ("fencer", _required_integer(fencer.get("id"), "fencer.id"))
    if "groupType" in row:
        if row["groupType"] not in ("tournament", "competition"):
            raise FIEStructureError("unknown_group_type", "groupType", value=row["groupType"])
        return (row["groupType"], _required_integer(row.get("id"), "group id"))
    if "id" in row:
        return ("id", _required_integer(row["id"], "id"))
    raise FIEIdentityError("unknown_row_identity", "Cannot detect repeated or ambiguous paginated rows")


def _collect_pages(payload, sources=None):
    pages = payload if isinstance(payload, list) else [payload]
    if not pages:
        raise FIEPaginationError("no_pages", "An empty list is not a verified empty result")
    source_list = sources if isinstance(sources, list) else [sources or {}] * len(pages)
    if len(source_list) != len(pages):
        raise FIEStructureError("source_count_mismatch", "Provide one source for each page")
    rows, seen, total, size = [], set(), None, None
    for number, (raw, source) in enumerate(zip(pages, source_list), 1):
        parsed = parse_page(raw, requested_page=number, requested_page_size=size)
        if total is not None and parsed["total"] != total:
            raise FIEPaginationError("total_changed", "Total changed between pages", before=total, after=parsed["total"])
        total, size = parsed["total"], parsed["page_size"]
        if number > parsed["page_count"]:
            raise FIEPaginationError("extra_page", "Page beyond declared last page", page=number)
        for index, item in enumerate(parsed["items"]):
            identity = _row_identity(item)
            if identity in seen:
                raise FIEIdentityError("duplicate_page_identity", "Repeated row within or across pages", identity=identity)
            seen.add(identity)
            rows.append((item, _source(source, f"/items/{index}")))
    return rows, {"complete": len(rows) == total, "endpoint_exhausted": len(rows) == total, "declared_total": total,
                  "retrieved": len(rows), "missing_from_declared_total": total - len(rows), "pages": len(pages),
                  "page_size": size, "scope": "published_endpoint_records", "publication_completeness": None}


def parse_calendar(payload, *, source=None):
    rows, coverage = _collect_pages(payload, source)
    items = [parse_event_metadata(row, source=item_source) for row, item_source in rows]
    return {"schema": SCHEMA, "kind": "calendar", "items": items, "coverage": coverage,
            "warnings": ["listing_hasResults_not_reliable_for_availability"] + ([] if coverage["complete"] else ["incomplete_pages"]),
            "sources": _safe(source if isinstance(source, list) else [source or {}])}


def _scope(event):
    return {key: event.get(key) for key in SCOPE_FIELDS + ("calendar_id", "tournament_id", "competition_category")}


def _format(event, phase, *, relay=False):
    supported = event.get("category") in ("S", "J", "C") and event.get("competition_category") in OFFICIAL_CATEGORIES
    if relay and event.get("type") == "T":
        label, target = "team_relay", None
    elif supported and event.get("type") == "I" and phase == "pool":
        label, target = "individual_5", 5
    elif supported and event.get("type") == "I" and phase in ("main", "preliminary", "classification"):
        label, target = "individual_15", 15
    elif supported and event.get("type") == "T" and event.get("category") in ("S", "J") and phase in ("main", "classification"):
        label, target = "team_match", 45
    else:
        label, target = "unknown", None
    return {"format": label, "target_score": target, "format_basis": "published_event_type_category_phase_and_rules" if label != "unknown" else "insufficient_format_evidence",
            "rules_reference": TECHNICAL_RULES_URL if label != "unknown" else None,
            "structure_rules_reference": RULES_URL if label != "unknown" else None,
            "target_basis": "standard_rules_not_a_published_per_bout_target" if label != "unknown" else None,
            "rules_version_caveat": "Reference rules are not proof of a historical publication date or an event-specific final score."}


def _participant(raw, event, *, pool=False):
    if raw is None:
        return None
    data = _mapping(raw, "participant")
    value = data.get("fencerId" if pool else "id")
    identity = _integer(value, minimum=1)
    if value is not None and identity is None:
        raise FIEIdentityError("invalid_participant_id", "Participant ID must be a positive integer", value=value)
    team = event["type"] == "T"
    return {"id": identity, "namespace": "fie_team_event" if team else "fie_fencer", "kind": "team" if team else "athlete",
            "name": data.get("name"), "nationality": data.get("nationality"), "identity_scope": "event" if team else "fie"}


def _outcome(raw_a, raw_b, *, is_bye=False):
    a, b = raw_a or {}, raw_b or {}
    score_a, score_b = _integer(a.get("score")), _integer(b.get("score"))
    flag_a, flag_b = a.get("isWinner", a.get("v")), b.get("isWinner", b.get("v"))
    statuses = [a.get("status"), b.get("status")]
    warnings = []
    for key, raw, score in (("a", a.get("score"), score_a), ("b", b.get("score"), score_b)):
        if raw is not None and score is None:
            warnings.append(f"invalid_score_{key}")
    winner = "a" if flag_a is True and flag_b is False else "b" if flag_b is True and flag_a is False else None
    special = any(status not in (None, "", "V", "D") for status in statuses)
    if is_bye:
        state, winner = "bye", None
        warnings.append("bye_slot_scores_not_a_fenced_result")
    elif raw_a is None or raw_b is None:
        state, winner = "missing_participant", None
    elif special:
        state = "special_status"
        warnings.append("special_status_not_a_regular_fenced_score")
    elif winner is None:
        state = "unknown"
        if flag_a is True and flag_b is True:
            warnings.append("contradictory_winner_flags")
    elif score_a is None or score_b is None:
        state = "result_with_missing_score"
    elif score_a != score_b and (winner == "a") != (score_a > score_b):
        state, winner = "conflicting_result", None
        warnings.append("winner_score_conflict")
    else:
        state = "result"
        if score_a == score_b:
            warnings.append("equal_scores_with_explicit_winner_cause_not_published")
    return {"score_a": score_a, "score_b": score_b, "winner": winner, "outcome_known": winner is not None,
            "published_winner_flags": [flag_a, flag_b], "raw_statuses": _safe(statuses),
            "raw_new_statuses": [a.get("newStatus"), b.get("newStatus")], "state": state, "is_bye": is_bye,
            "score_usable": state == "result", "warnings": warnings}


def _check_target(outcome, format_data):
    target = format_data.get("target_score")
    if outcome["score_usable"] and target is not None and max(outcome["score_a"], outcome["score_b"]) > target:
        outcome["warnings"].append("score_above_standard_target_not_a_different_format")
        if format_data.get("format") == "team_match" and max(outcome["score_a"], outcome["score_b"]) == target + 1:
            outcome["warnings"].append("t41_last_hit_and_penalty_exception_possible_not_inferred")
        else:
            outcome.update(score_usable=False, state="score_requires_review")
    return outcome


def parse_pools(payload, event, *, source=None):
    data = _mapping(payload, "pools response")
    pools = _array(data.get("pools"), "pools")
    if pools and event["type"] != "I":
        raise FIEStructureError("unverified_team_pool_structure", "Individual pool matrix cannot be relabeled a team relay")
    bouts, seen_pools, athletes = [], set(), set()
    for pool_index, pool in enumerate(pools):
        pool = _mapping(pool, "pool")
        pool_id = _required_integer(pool.get("poolId"), "poolId")
        if pool_id in seen_pools:
            raise FIEIdentityError("duplicate_pool", "Repeated pool identifier", pool_id=pool_id)
        seen_pools.add(pool_id)
        rows = _array(pool.get("rows"), "pool rows")
        identities = [_required_integer(row.get("fencerId"), "pool fencerId") for row in rows]
        if len(identities) != len(set(identities)):
            raise FIEIdentityError("ambiguous_pool_identity", "Repeated fencerId in one pool")
        athletes.update(identities)
        for i, row in enumerate(rows):
            matrix_row = _array(row.get("matches"), "matches")
            if len(matrix_row) != len(rows) or matrix_row[i] is not None:
                raise FIEStructureError("unknown_pool_matrix", "Expected square matrix with null diagonal", pool_id=pool_id, row=i)
            for cell in matrix_row:
                if cell is not None:
                    _mapping(cell, "pool cell")
                    if "score" not in cell or not isinstance(cell.get("v"), bool):
                        raise FIEStructureError("unknown_pool_cell", "Expected score and boolean v")
        for i, row in enumerate(rows):
            for j in range(i + 1, len(rows)):
                other = rows[j]
                a, b = row["matches"][j], other["matches"][i]
                format_data = _format(event, "pool")
                outcome = _check_target(_outcome(a, b), format_data)
                if (a is None) != (b is None):
                    outcome["warnings"].append("asymmetric_missing_pool_cell")
                pair = sorted((identities[i], identities[j]))
                bouts.append({**_scope(event), **format_data, **outcome,
                              "record_id": f"{event['id']}:pool:{pool_id}:{pair[0]}:{pair[1]}",
                              "source_bout_id": None, "id_kind": "derived_event_pool_pair", "kind": "individual_bout",
                              "phase": "pool", "round_id": f"pool:{pool_id}", "round_label": f"Pool {pool_id}",
                              "suite_id": None, "pool_id": pool_id, "round_size": None,
                              "participant_a": _participant(row, event, pool=True), "participant_b": _participant(other, event, pool=True),
                              "score_semantics": "individual_bout_result", "date": None, "date_role": "not_published",
                              "published_pool_time": pool.get("time"), "piste": pool.get("piste"), "referees": _safe(pool.get("referee", [])),
                              "source": _source(source, f"/pools/{pool_index}/rows/{i}/matches/{j}"),
                              "reciprocal_source": _source(source, f"/pools/{pool_index}/rows/{j}/matches/{i}"),
                              "event_start_date": event["start_date"], "event_end_date": event["end_date"]})
    return bouts, {"endpoint_exhausted": True, "complete": None, "scope": "published_pool_matrices", "pools": len(pools),
                   "athletes": len(athletes), "pair_slots": len(bouts), "publication_completeness": None}


def _round_metadata(detail):
    declarations = _array(detail.get("tableauList"), "tableauList")
    suites, rounds = defaultdict(list), {}
    for row in declarations:
        _mapping(row, "tableau declaration")
        if not all(isinstance(row.get(key), str) and row[key] for key in ("suiteTableId", "tableId", "name")):
            raise FIEStructureError("unknown_round_metadata", "Missing suiteTableId/tableId/name")
        size = _required_integer(row.get("size"), "tableau size", minimum=2)
        key = (row["suiteTableId"], row["tableId"])
        if key in rounds:
            raise FIEIdentityError("ambiguous_round_id", "Repeated suite/table identifier", identity=key)
        rounds[key] = dict(row, size=size)
        suites[row["suiteTableId"]].append(rounds[key])
    phases = {}
    for suite, rows in suites.items():
        names = " ".join(row["name"] for row in rows).lower()
        if re.search(r"\d+\s*[-–]\s*\d+|bronze|troisième place|troisieme place|third place|petite finale|\d+\s*(?:e|er|st|nd|rd|th)?\s*place", names):
            phases[suite] = "classification"
        elif re.search(r"preliminary|préliminaire|preliminaire", names) or not any(row["size"] == 2 for row in rows):
            phases[suite] = "preliminary"
        else:
            phases[suite] = "main"
    return rounds, phases


def parse_tableau(payload, event, detail, *, source=None):
    data = _mapping(payload, "tableau response")
    suites = _array(data.get("tableau"), "tableau")
    metadata, phases = _round_metadata(detail)
    records, seen_rounds = [], set()
    for suite_index, suite in enumerate(suites):
        suite = _mapping(suite, "tableau suite")
        suite_id = suite.get("suiteTableId")
        rounds = _mapping(suite.get("rounds"), "tableau rounds")
        for round_id, bouts in rounds.items():
            key = (suite_id, round_id)
            if key not in metadata:
                raise FIEStructureError("undeclared_tableau_round", "Round is absent from detail.tableauList", suite=suite_id, round_id=round_id)
            if key in seen_rounds:
                raise FIEIdentityError("duplicate_tableau_round", "Repeated round", suite=suite_id, round_id=round_id)
            seen_rounds.add(key)
            declaration, phase = metadata[key], phases[suite_id]
            for index, bout in enumerate(_array(bouts, "round bouts")):
                bout = _mapping(bout, "tableau bout")
                if "fencer1" not in bout or "fencer2" not in bout:
                    raise FIEStructureError("unknown_tableau_bout", "Expected fencer1/fencer2")
                raw_a, raw_b = bout["fencer1"], bout["fencer2"]
                a, b = _participant(raw_a, event), _participant(raw_b, event)
                is_bye = bout.get("isBye", False)
                if not isinstance(is_bye, bool):
                    raise FIEStructureError("invalid_bye_flag", "isBye must be boolean")
                if a and b and a["id"] is not None and a["id"] == b["id"]:
                    raise FIEIdentityError("same_participant_both_sides", "Same participant on both sides")
                if is_bye and a and b and a["id"] and b["id"]:
                    raise FIEStructureError("conflicting_bye", "Bye flag with two identified participants")
                format_data = _format(event, phase)
                outcome = _check_target(_outcome(raw_a, raw_b, is_bye=is_bye), format_data)
                if not is_bye and (a is None or b is None or a["id"] is None or b["id"] is None):
                    outcome.update(winner=None, outcome_known=False, score_usable=False, state="missing_participant")
                    outcome["warnings"].append("missing_participant_id")
                team = event["type"] == "T"
                records.append({**_scope(event), **format_data, **outcome,
                                "record_id": f"{event['id']}:tableau:{suite_id}:{round_id}:{index + 1}",
                                "source_bout_id": None, "id_kind": "source_locator_not_official_bout_id", "kind": "team_match" if team else "individual_bout",
                                "phase": phase, "phase_basis": "published_tableau_names_and_sizes_not_scores", "round_id": round_id,
                                "round_label": declaration["name"], "round_size": declaration["size"], "suite_id": suite_id, "pool_id": None,
                                "participant_a": a, "participant_b": b,
                                "score_semantics": "team_aggregate_result" if team else "individual_bout_result",
                                "date": None, "date_role": "not_published", "event_start_date": event["start_date"], "event_end_date": event["end_date"],
                                "referees": _safe(bout.get("referees", [])), "source": _source(source, f"/tableau/{suite_index}/rounds/{round_id}/{index}")})
    missing = sorted(f"{suite}/{round_id}" for suite, round_id in set(metadata) - seen_rounds)
    return records, {"endpoint_exhausted": True, "complete": None, "scope": "published_tableau_slots", "slots": len(records),
                     "rounds": len(seen_rounds), "declared_rounds_missing": missing, "publication_completeness": None}


def document_links(detail, *, source=None):
    result = []
    for field, kind in (("invitationUrl", "invitation"), ("pools", "published_attachment")):
        url = detail.get(field)
        if url is None:
            continue
        if not isinstance(url, str):
            raise FIEStructureError("unknown_document_link", field)
        parsed = urlsplit(url)
        if parsed.scheme == "https" and parsed.hostname in ("static.fie.org", "fie.org") and parsed.path.lower().endswith(".pdf"):
            result.append({"url": url, "kind": kind, "source_field": field, "availability": "published_link_not_fetched", "content_verified": False,
                           "source": _source(source, f"/{field}")})
    return result


def _normalize_classification(row, event, source, *, entry=False):
    fencer = _mapping(row.get("fencer"), "classification/entry fencer")
    identity = _required_integer(fencer.get("id"), "classification/entry participant ID")
    team_result = event["type"] == "T" and not entry
    athlete_name = " ".join(value.strip() for key in ("lastName", "firstName") if isinstance((value := fencer.get(key)), str) and value.strip())
    name = athlete_name if entry and event["type"] == "T" and athlete_name else fencer.get("name")
    return {**_scope(event), "participant_id": identity, "participant_kind": "team" if team_result else "athlete",
            "participant_namespace": "fie_team_event" if team_result else "fie_fencer", "name": name, "published_name": fencer.get("name"),
            "nationality": fencer.get("countryCode"), "placement": None if entry else _integer(row.get("rank"), minimum=1),
            "competition_points": None if entry else _safe(row.get("points")),
            "registered_at": row.get("registeredAt") if entry else None, "registered_at_role": "registration_date" if entry else None,
            "published_overall_ranking": _safe(row.get("overallRanking")), "published_overall_points": row.get("overallPoints"),
            "ranking_effective_date": None, "ranking_valid_for_history": False,
            "published_team_ranking": row.get("teamRanking"), "published_team_points": row.get("teamPoints"),
            "status": fencer.get("status"), "source": _source(source),
            "warnings": ["entry_not_proof_of_start_or_final_lineup"] if entry else ["placement_is_not_world_ranking"]}


def normalize_event(event_payload, section_payloads=None, *, source=None, section_sources=None, season=None, competition_id=None, tournament_id=None):
    detail = _mapping(event_payload, "event payload")
    sections = _mapping(section_payloads or {}, "section payloads")
    if set(sections) - set(SECTIONS):
        raise FIEStructureError("unverified_section", "Only verified competition sections are supported", sections=sorted(set(sections) - set(SECTIONS)))
    event = parse_event_metadata(detail, source=source, season=season, competition_id=competition_id, tournament_id=tournament_id)
    sources = section_sources or {}
    output = {"schema": SCHEMA, "kind": "event", "event": event, "entries": [], "results": [], "pools": [], "pool_results": [],
              "bouts": [], "team_matches": [], "relays": [], "teams": [], "documents": document_links(detail, source=source),
              "coverage": {"complete": None, "scope": "published_records_only", "sections": {}},
              "warnings": ["no_official_bout_ids", "event_dates_not_bout_timestamps", "relays_not_exposed_by_verified_json_endpoints"],
              "sources": [_source(source)]}
    for section in SECTIONS:
        if section not in sections:
            output["coverage"]["sections"][section] = {"status": "not_requested", "complete": None}
            continue
        section_source = sources.get(section)
        output["sources"].extend(_safe(section_source) if isinstance(section_source, list) else [_source(section_source)])
        if section in ("entries", "results"):
            rows, coverage = _collect_pages(sections[section], section_source)
            output[section] = [_normalize_classification(row, event, item_source, entry=section == "entries") for row, item_source in rows]
            coverage["status"] = "retrieved" if coverage["complete"] else "partial"
            output["coverage"]["sections"][section] = coverage
        elif section == "pools":
            bouts, coverage = parse_pools(sections[section], event, source=section_source)
            output["bouts"].extend(bouts)
            output["pools"] = _safe(sections[section]["pools"])
            output["coverage"]["sections"][section] = dict(coverage, status="retrieved")
        elif section == "tableau":
            bouts, coverage = parse_tableau(sections[section], event, detail, source=section_source)
            output["team_matches" if event["type"] == "T" else "bouts"].extend(bouts)
            output["coverage"]["sections"][section] = dict(coverage, status="retrieved")
        else:
            rows = _array(_mapping(sections[section], "pool/results").get("rows"), "pool/results.rows")
            seen = set()
            for index, row in enumerate(rows):
                _mapping(row, "pool result row")
                identity = _required_integer(row.get("fencerId"), "pool result fencerId")
                if identity in seen:
                    raise FIEIdentityError("duplicate_pool_result", "Repeated fencerId")
                seen.add(identity)
                output["pool_results"].append({"participant_id": identity, "athlete_id": identity if event["type"] == "I" else None,
                                               "participant_kind": "athlete" if event["type"] == "I" else "team",
                                               "participant_namespace": "fie_fencer" if event["type"] == "I" else "fie_team_event",
                                               "row": _safe(row), "fenced_pool": _integer(row.get("matches"), minimum=1) is not None,
                                               "source": _source(section_source, f"/rows/{index}")})
            output["coverage"]["sections"][section] = {"status": "retrieved", "complete": None, "endpoint_exhausted": True,
                                                         "scope": "published_pool_classification", "retrieved": len(rows)}
    output["coverage"]["sections"]["relays"] = {"status": "unavailable_in_verified_json", "complete": None, "retrieved": 0}
    if event["type"] == "T":
        rosters = defaultdict(list)
        for entry in output["entries"]:
            rosters[entry["nationality"]].append(entry["participant_id"])
        output["teams"] = [{"nationality": country, "registered_athlete_ids": ids, "basis": "entries_grouped_by_country", "match_lineup_known": False}
                           for country, ids in sorted(rosters.items(), key=lambda item: str(item[0]))]
        output["warnings"].append("team_result_ids_are_not_fencer_profile_ids")
    entries_cov, results_cov = (output["coverage"]["sections"].get(key, {}) for key in ("entries", "results"))
    if entries_cov.get("complete") and results_cov.get("complete"):
        entered = len(output["teams"]) if event["type"] == "T" else len(output["entries"])
        if entered != len(output["results"]):
            output["warnings"].append("entry_result_counts_differ")
    output["statistics"] = event_statistics(output)
    return output


def relay_contribution(start_a, start_b, end_a, end_b):
    values = [_integer(value) for value in (start_a, start_b, end_a, end_b)]
    if any(value is None for value in values):
        return {"a": None, "b": None, "net": None, "valid": False, "reason": "explicit_cumulative_start_and_end_required"}
    a, b = values[2] - values[0], values[3] - values[1]
    if a < 0 or b < 0:
        return {"a": None, "b": None, "net": None, "valid": False, "reason": "decreasing_cumulative_score_requires_correction_evidence"}
    return {"a": a, "b": b, "net": a - b, "valid": True, "reason": None}


def normalize_relay(record, event, *, source=None):
    data = _mapping(record, "explicit relay record")
    if event.get("type") != "T" or data.get("format") != "team_relay" or data.get("score_semantics") != "cumulative":
        raise FIEStructureError("explicit_relay_required", "No relay can be inferred from a team score")
    if event.get("category") not in ("S", "J") or event.get("competition_category") not in OFFICIAL_CATEGORIES:
        raise FIEStructureError("unverified_relay_rules_scope", "Only the verified senior/junior team relay scope is supported")
    relay_index = _required_integer(data.get("relay_index"), "relay_index")
    if relay_index > 9 or not isinstance(data.get("team_match_id"), str) or not data["team_match_id"]:
        raise FIEIdentityError("incomplete_relay_identity", "Need parent team_match_id and relay_index 1..9")
    if any(not isinstance(data.get(key), dict) or data[key].get("namespace") != "fie_fencer" for key in ("participant_a", "participant_b")):
        raise FIEIdentityError("relay_fencer_namespace_required", "Relay participants require explicit FIE fencer IDs, not team IDs")
    athlete_event = dict(event, type="I")
    a, b = _participant(data.get("participant_a"), athlete_event), _participant(data.get("participant_b"), athlete_event)
    if not a or not b or not a["id"] or not b["id"] or a["id"] == b["id"]:
        raise FIEIdentityError("incomplete_relay_identity", "Need two distinct explicit athlete IDs")
    contribution = relay_contribution(data.get("start_a"), data.get("start_b"), data.get("end_a"), data.get("end_b"))
    return {**_scope(event), **_format(event, "relay", relay=True), "record_id": f"{data['team_match_id']}:relay:{relay_index}",
            "kind": "team_relay", "team_match_id": data["team_match_id"], "relay_index": relay_index,
            "phase": "relay", "round_id": data.get("round_id"), "suite_id": data.get("suite_id"), "pool_id": None,
            "participant_a": a, "participant_b": b, "score_semantics": "relay_contribution_from_explicit_cumulative_bounds",
            "start_a": _integer(data.get("start_a")), "start_b": _integer(data.get("start_b")),
            "end_a": _integer(data.get("end_a")), "end_b": _integer(data.get("end_b")),
            "contribution_a": contribution["a"], "contribution_b": contribution["b"], "net_contribution": contribution["net"],
            "score_a": None, "score_b": None, "winner": None, "outcome_known": False, "score_usable": False,
            "is_bye": False, "state": "contribution" if contribution["valid"] else "unknown",
            "warnings": ["explicit_external_relay_input_not_a_verified_FIE_endpoint"] + ([contribution["reason"]] if contribution["reason"] else []),
            "source": _source(source)}


def _description(values):
    return {"n": len(values), "mean": statistics.fmean(values) if values else None, "median": statistics.median(values) if values else None,
            "min": min(values) if values else None, "max": max(values) if values else None}


def event_statistics(event_or_bouts):
    envelope = event_or_bouts if isinstance(event_or_bouts, dict) else None
    if envelope is not None and not isinstance(envelope.get("event"), dict):
        raise FIEStructureError("unknown_statistics_envelope", "Provide a normalized event or a list of normalized bout records")
    records = list(envelope.get("bouts", [])) + list(envelope.get("team_matches", [])) + list(envelope.get("relays", [])) if envelope is not None else list(event_or_bouts)
    fields = SCOPE_FIELDS + ("kind", "format", "phase", "suite_id", "round_id", "relay_index")
    groups, seen, duplicates = defaultdict(list), {}, 0
    for record in records:
        _mapping(record, "statistics record")
        identity = record.get("record_id")
        if not identity:
            raise FIEIdentityError("missing_record_id", "Statistics require stable source locators")
        signature = json.dumps({key: record.get(key) for key in fields + ("participant_a", "participant_b", "score_a", "score_b", "winner", "state", "contribution_a", "contribution_b", "is_bye", "score_usable", "outcome_known", "target_score", "start_a", "start_b", "end_a", "end_b")}, sort_keys=True, allow_nan=False)
        if identity in seen:
            if seen[identity] != signature:
                raise FIEIdentityError("conflicting_duplicate_result", "Same record_id with different result", record_id=identity)
            duplicates += 1
            continue
        seen[identity] = signature
        groups[tuple(record.get(key) for key in fields)].append(record)
    output = []
    for scope, rows in sorted(groups.items(), key=lambda item: str(item[0])):
        regular = [row for row in rows if row.get("score_usable") is True and not row.get("is_bye") and row.get("state") == "result"]
        valid = [row for row in regular if _integer(row.get("score_a")) is not None and _integer(row.get("score_b")) is not None]
        scores = [(_integer(row["score_a"]), _integer(row["score_b"])) for row in valid]
        decided = [row for row in rows if row.get("outcome_known") is True and row.get("winner") in ("a", "b") and not row.get("is_bye")]
        margins = [abs(a - b) for a, b in scores]
        totals = [a + b for a, b in scores]
        contributions = [row for row in rows if row.get("kind") == "team_relay" and row.get("contribution_a") is not None and row.get("contribution_b") is not None]
        participants = {(row[key].get("namespace"), row[key].get("id")) for row in rows for key in ("participant_a", "participant_b") if row.get(key) and row[key].get("id") is not None}
        output.append({**dict(zip(fields, scope)), "records": len(rows), "byes": sum(row.get("is_bye") is True for row in rows),
                       "participants": len(participants), "known_outcomes": len(decided),
                       "unknown_outcomes_excluding_byes": sum(not row.get("outcome_known") and not row.get("is_bye") for row in rows),
                       "special_status_records": sum(row.get("state") == "special_status" for row in rows),
                       "score_pair_denominator": len(scores), "excluded_from_score_statistics": len(rows) - len(scores),
                       "touches_total": sum(totals) if totals else None, "total_score": _description(totals), "absolute_margin": _description(margins),
                       "one_touch_results": {"count": sum(value == 1 for value in margins), "denominator": len(scores)},
                       "equal_score_decided_results": {"count": sum(value == 0 for value in margins), "denominator": len(scores)},
                       "below_target_results": {"count": sum(max(a, b) < row["target_score"] for row, (a, b) in zip(valid, scores) if row.get("target_score") is not None),
                                                "denominator": sum(row.get("target_score") is not None for row in valid)},
                       "relay_contributions": {"denominator": len(contributions), "a": _description([row["contribution_a"] for row in contributions]),
                                                "b": _description([row["contribution_b"] for row in contributions]),
                                                "net": _description([row["contribution_a"] - row["contribution_b"] for row in contributions])}})
    result = {"schema": SCHEMA, "kind": "descriptive_event_statistics", "groups": output, "input_records": len(records),
              "unique_records": len(seen), "duplicate_records_excluded": duplicates, "probabilities": None,
              "scope": "retrieved_published_records_not_career_or_population", "coverage": _safe(envelope.get("coverage")) if envelope else None,
              "warnings": ["no_predictive_or_causal_interpretation", "byes_and_special_status_scores_excluded", "team_aggregates_never_added_to_relay_contributions",
                           "score_totals_include_awarded_points_not_observed_physical_actions", "below_target_does_not_identify_duration_or_termination_reason"]}
    if envelope:
        coverage = envelope.get("coverage", {}).get("sections", {})
        entries_known = coverage.get("entries", {}).get("status") in ("retrieved", "partial")
        results_known = coverage.get("results", {}).get("status") in ("retrieved", "partial")
        pool_known = coverage.get("pool_results", {}).get("status") == "retrieved"
        result["classification"] = {"entries": len(envelope.get("entries", [])) if entries_known else None,
                                    "results": len(envelope.get("results", [])) if results_known else None,
                                    "entries_declared_total": coverage.get("entries", {}).get("declared_total"),
                                    "results_declared_total": coverage.get("results", {}).get("declared_total"),
                                    "entry_unit": "athletes", "result_unit": "teams" if envelope["event"]["type"] == "T" else "athletes",
                                    "registered_nations": len({row.get("nationality") for row in envelope.get("entries", []) if row.get("nationality")}) if entries_known else None,
                                    "count_scope": "retrieved_rows_not_necessarily_complete",
                                    "pool_classification_rows": len(envelope.get("pool_results", [])) if pool_known else None,
                                    "pool_exempt_or_unfenced_rows": sum(not row.get("fenced_pool") for row in envelope.get("pool_results", [])) if pool_known else None}
    return result


def _local_identity(local, side):
    identities = []
    value = local.get(f"participant_{side}")
    if value is not None:
        if not isinstance(value, dict):
            return None
        identity = _integer(value.get("id"), minimum=1)
        namespace = value.get("namespace")
        if not identity or namespace not in ("fie_fencer", "fie_team_event"):
            return None
        identities.append((namespace, identity))
    for prefix, namespace in (("athlete", "fie_fencer"), ("team", "fie_team_event")):
        field = f"{prefix}_{side}_id"
        if field in local:
            identity = _integer(local[field], minimum=1)
            if identity is None:
                return None
            identities.append((namespace, identity))
    return identities[0] if len(set(identities)) == 1 else None


def reconcile_bout(local_bout, candidates):
    local = _safe(_mapping(local_bout, "local bout"))
    candidates = list(candidates)
    for key, normalizer in (("weapon", weapon_code), ("gender", gender_code), ("type", _normal_type)):
        if local.get(key) is not None:
            local[key] = normalizer(local[key])
    local_tournament_label = local.get("tournament_id") if isinstance(local.get("tournament_id"), str) and _integer(local["tournament_id"], minimum=1) is None else None
    for key in ("season", "competition_id", "calendar_id", "tournament_id", "pool_id", "relay_index"):
        if key in local:
            local[key] = _integer(local[key], minimum=1)
    identities = (_local_identity(local, "a"), _local_identity(local, "b"))
    reasons = [f"missing_local:{key}" for key in SCOPE_FIELDS + ("phase", "round_id") if local.get(key) is None]
    if "event_id" in local and (local.get("calendar_id") is None or _integer(local["event_id"], minimum=1) != local["calendar_id"]):
        reasons.append("ambiguous_event_id_use_competition_id_and_calendar_id")
    if any(identity is None for identity in identities) or identities[0] == identities[1]:
        reasons.append("two_distinct_explicit_FIE_identities_required")
    required = list(SCOPE_FIELDS) + ["phase", "round_id"]
    if local.get("phase") == "pool":
        required.append("pool_id")
    elif local.get("phase") in ("main", "preliminary", "classification"):
        required.append("suite_id")
    if local.get("format") == "team_relay" or local.get("phase") == "relay":
        required.extend(("team_match_id", "relay_index"))
    reasons.extend(f"missing_local:{key}" for key in required if local.get(key) is None and f"missing_local:{key}" not in reasons)
    assessed, exact, compatible, seen = [], [], [], set()
    for candidate in candidates:
        _mapping(candidate, "candidate")
        fingerprint = json.dumps({key: candidate.get(key) for key in tuple(required) + ("record_id", "participant_a", "participant_b", "athlete_a_id", "athlete_b_id", "team_a_id", "team_b_id", "score_a", "score_b", "winner", "state", "format", "kind", "score_semantics")}, sort_keys=True, allow_nan=False)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        mismatch, missing = [], []
        if candidate.get("is_bye"):
            mismatch.append("bye_is_not_a_local_fenced_bout")
        candidate_ids = (_local_identity(candidate, "a"), _local_identity(candidate, "b"))
        orientation = None
        if all(identity is not None for identity in identities) and all(identity is not None for identity in candidate_ids):
            if identities == candidate_ids:
                orientation = "same"
            elif identities == candidate_ids[::-1]:
                orientation = "reversed"
            else:
                mismatch.append("participant_identity_mismatch")
        else:
            missing.append("participant_identity_incomplete")
        for key in required:
            if local.get(key) is None or candidate.get(key) is None:
                missing.append(key)
            elif local[key] != candidate[key]:
                mismatch.append(f"scope_mismatch:{key}")
        for key in ("calendar_id", "tournament_id", "competition_category", "format", "round_size", "team_match_id", "relay_index", "source_bout_id"):
            if local.get(key) is not None and local.get(key) != candidate.get(key):
                mismatch.append(f"scope_mismatch:{key}")
        if local.get("bout_date") is not None:
            day = _day(local["bout_date"], "local bout_date")
            if candidate.get("event_start_date") and day < candidate["event_start_date"] or candidate.get("event_end_date") and day > candidate["event_end_date"]:
                mismatch.append("bout_date_outside_event_range")
            if candidate.get("date_role") == "bout" and candidate.get("date") and day != candidate["date"]:
                mismatch.append("bout_date_mismatch")
        if local.get("score_role") == "verified_final" and orientation:
            expected = (candidate.get("score_a"), candidate.get("score_b"))
            if orientation == "reversed":
                expected = expected[::-1]
            final = (_integer(local.get("score_a")), _integer(local.get("score_b")))
            if None in final or None in expected:
                missing.append("final_score_unverifiable")
            elif final != expected:
                mismatch.append("verified_final_score_conflict")
        assessment = {"record_id": candidate.get("record_id"), "orientation": orientation, "mismatches": mismatch, "missing": missing,
                      "status": "rejected" if mismatch else "exact" if not missing and not reasons else "candidate",
                      "source": _source(candidate.get("source"))}
        assessed.append(assessment)
        if not mismatch:
            compatible.append((candidate, assessment))
            if not missing and not reasons:
                exact.append((candidate, assessment))
    if len(exact) == 1 and len(compatible) == 1:
        status, match = "matched", _safe(exact[0][0])
        orientation = exact[0][1]["orientation"]
    elif len(exact) > 1 or len(compatible) > 1 and not reasons:
        status, match, orientation = "ambiguous", None, None
    elif compatible:
        status, match, orientation = "insufficient_evidence", None, None
    else:
        status, match, orientation = "no_match", None, None
    return {"schema": SCHEMA, "status": status, "match": match, "orientation": orientation, "candidates": assessed,
            "reasons": reasons, "unresolved_local_tournament_label": local_tournament_label,
            "scope": "provided_candidates_only", "candidate_population_complete": None,
            "warnings": ["scores_never_establish_identity_or_format", "observed_clip_scores_are_not_verified_final_scores", "names_and_label_years_not_used_as_FIE_identity"]}


class FIETournamentClient(FIEClient):
    def __init__(self, cache_dir, *, offline=False, min_delay=0.65, timeout=60, cache_ttl_days=7,
                 max_requests=80, max_documents=3, max_response_bytes=3_000_000, session=None):
        if not isinstance(offline, bool):
            raise ValueError("offline must be a boolean, not a textual boolean")
        if not math.isfinite(float(min_delay)) or not math.isfinite(float(cache_ttl_days)) or cache_ttl_days < 0:
            raise ValueError("Finite min_delay and nonnegative cache_ttl_days required")
        super().__init__(str(cache_dir), min_delay=max(0.65, float(min_delay)), timeout=timeout, cache_ttl_days=cache_ttl_days, session=session)
        self.offline = bool(offline)
        self.max_requests = _required_integer(max_requests, "max_requests", minimum=0)
        self.max_documents = _required_integer(max_documents, "max_documents", minimum=0)
        self.max_response_bytes = _required_integer(max_response_bytes, "max_response_bytes")
        self.n_documents = 0
        if any(str(key).lower() in ("authorization", "cookie", "proxy-authorization") for key in self.s.headers):
            raise FIETournamentError("authenticated_session_forbidden", "Provide an independent unauthenticated public session")
        self.s.auth = lambda request: request
        self.s.headers.update({"Referer": BASE + "/events"})
        self.sources = []

    def _address(self, path, params):
        if not isinstance(path, str) or not (path.startswith("https://") or path.startswith("/") and not path.startswith("//")):
            raise FIETournamentError("non_public_address", "Expected an HTTPS URL or explicit relative API path")
        url = path if path.startswith("https://") else API + path
        try:
            parsed = urlsplit(url)
            valid = parsed.scheme == "https" and parsed.hostname in ("fie.org", "static.fie.org") and not parsed.username and not parsed.password and parsed.port in (None, 443) and not parsed.query and not parsed.fragment
        except ValueError:
            valid = False
        if not valid:
            raise FIETournamentError("non_public_address", "Only explicit public FIE HTTPS URLs without embedded query/auth are accepted")
        if not (parsed.hostname == "fie.org" and parsed.path.startswith("/api/fie/")) and not parsed.path.lower().endswith(".pdf"):
            raise FIETournamentError("unverified_resource", "Only JSON API paths and published PDF documents are supported, not media")
        if any(str(key).lower() in ("authorization", "token", "key", "password", "cookie") for key in params):
            raise FIETournamentError("non_public_parameters", "Authentication parameters are not supported")
        key = hashlib.sha256((url + "?" + json.dumps(params, sort_keys=True, allow_nan=False, separators=(",", ":"))).encode()).hexdigest()
        return url, Path(self.cache_dir) / "responses" / key

    def _cached(self, url, params, directory):
        records = sorted(directory.glob("*.json")) if directory.exists() else []
        if not records:
            return None
        selected = records[-1]
        try:
            snapshots = []
            for path in records:
                candidate = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(candidate, dict) or not _stamp(candidate.get("fetched_at")):
                    raise ValueError("invalid cache snapshot timestamp")
                stored = _stamp(candidate.get("stored_at")) or datetime.min.replace(tzinfo=timezone.utc)
                snapshots.append((_stamp(candidate["fetched_at"]), stored, path, candidate))
            _, _, selected, record = max(snapshots, key=lambda item: (item[0], item[1], item[2].name))
            if record.get("source_url") != url or record.get("request_params") != params:
                raise ValueError("request or timestamp mismatch")
            digest = record.get("sha256")
            if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ValueError("invalid SHA-256")
            path = Path(self.cache_dir) / "objects" / (digest + ".bin")
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("response hash mismatch")
        except (OSError, ValueError, TypeError, AttributeError) as error:
            raise FIECacheError("invalid_cache_provenance", str(error), cache_record=str(selected)) from error
        age = (datetime.now(timezone.utc) - _stamp(record["fetched_at"])).total_seconds()
        if age < -60:
            raise FIECacheError("future_fetch_timestamp", "Cache fetch time is in the future")
        if not self.offline and age >= self.cache_ttl:
            return None
        record.update(cache_hit=True, read_at=_now(), stale=age >= self.cache_ttl, metadata_status="verified_immutable_response", raw_file=str(path))
        return raw, record

    def import_response(self, raw: bytes, source: dict):
        metadata = _source(source)
        url, directory = self._address(metadata.get("source_url", ""), metadata.get("request_params", {}))
        if not isinstance(raw, bytes) or hashlib.sha256(raw).hexdigest() != metadata.get("sha256") or not _stamp(metadata.get("fetched_at")):
            raise FIECacheError("invalid_import_provenance", "Original bytes, SHA-256 and zoned fetched_at required")
        metadata["http_status"] = metadata.get("http_status", metadata.get("status"))
        if isinstance(metadata["http_status"], bool) or not isinstance(metadata["http_status"], int) or not 100 <= metadata["http_status"] < 600:
            raise FIECacheError("invalid_import_status", "Original HTTP status required")
        headers = metadata.get("response_headers", {})
        if isinstance(headers, dict):
            metadata["response_headers"] = {key: headers[key] for key in ("Date", "Last-Modified", "Content-Type", "Content-Length", "ETag") if key in headers}
            for key, header in (("http_date", "Date"), ("last_modified", "Last-Modified"), ("content_type", "Content-Type"), ("etag", "ETag")):
                metadata.setdefault(key, headers.get(header))
        metadata["source_url"] = url
        metadata["bytes"] = len(raw)
        metadata.setdefault("request_params", {})
        self._store(raw, metadata, directory)
        return _source(metadata)

    def _store(self, raw, metadata, directory):
        objects = Path(self.cache_dir) / "objects"
        objects.mkdir(parents=True, exist_ok=True)
        directory.mkdir(parents=True, exist_ok=True)
        path = objects / (metadata["sha256"] + ".bin")
        if path.exists():
            if path.read_bytes() != raw:
                raise FIECacheError("immutable_object_conflict", "Existing cache bytes differ")
        else:
            with path.open("xb") as output:
                output.write(raw)
        metadata["raw_file"] = str(path)
        metadata["stored_at"] = _now()
        metadata["hash_scope"] = "decoded_http_response_body"
        with (directory / f"{uuid4().hex}.json").open("x", encoding="utf-8") as output:
            json.dump(metadata, output, ensure_ascii=False, allow_nan=False, indent=2)

    def _fetch(self, path, params=None, *, use_cache=True, document=False):
        self.last_response_metadata = None
        params = {key: value for key, value in (params or {}).items() if value is not None and value != ""}
        url, directory = self._address(path, params)
        is_pdf = urlsplit(url).path.lower().endswith((".pdf", "/pdf"))
        if is_pdf != document:
            raise FIETournamentError("resource_kind_mismatch", "Use explicit document retrieval for published PDFs and get_json for API JSON")
        cached = self._cached(url, params, directory) if use_cache else None
        if cached is not None:
            raw, metadata = cached
        else:
            if self.offline:
                raise FIEOfflineError("offline_cache_miss", "No verified cached response", source_url=url, request_params=params)
            if self.n_requests >= self.max_requests or document and self.n_documents >= self.max_documents:
                raise FIETournamentError("request_budget_exhausted", "No further GET authorized")
            wait = self.min_delay - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self.n_requests += 1
            if document:
                self.n_documents += 1
            if hasattr(self.s, "cookies"):
                self.s.cookies.clear()
            response = None
            try:
                response = self.s.get(url, params=params, timeout=self.timeout, allow_redirects=False, stream=True)
                chunks, total = [], 0
                limit = 5_000_000 if document else self.max_response_bytes
                for chunk in response.iter_content(chunk_size=65536):
                    total += len(chunk)
                    if total > limit:
                        raise FIETournamentError("response_size_limit", "Bounded public response exceeded size limit", limit=limit)
                    chunks.append(chunk)
                raw = b"".join(chunks)
            except FIETournamentError:
                raise
            except Exception as error:
                raise FIETournamentError("network_error", "Public GET failed without retry", source_url=url, request_params=params,
                                         error_type=type(error).__name__, fetched_at=None, sha256=None) from error
            finally:
                self._last = time.monotonic()
                if response is not None:
                    response.close()
            metadata = {"source_url": url, "request_params": params, "fetched_at": _now(), "sha256": hashlib.sha256(raw).hexdigest(),
                        "bytes": len(raw), "http_status": response.status_code, "content_type": response.headers.get("Content-Type"),
                        "http_date": response.headers.get("Date"), "last_modified": response.headers.get("Last-Modified"), "etag": response.headers.get("ETag"),
                        "cache_hit": False, "metadata_status": "recorded_immutable_response", "document": document}
            self._store(raw, metadata, directory)
        self.last_response_metadata = _source(metadata)
        self.sources.append(_source(metadata))
        if metadata.get("http_status") != 200:
            raise FIETournamentError("http_status", "Public GET failed; no retry or redirect performed", status=metadata.get("http_status"), source=_source(metadata))
        return raw

    def get_json(self, path, params=None, use_cache=True):
        raw = self._fetch(path, params, use_cache=use_cache)
        try:
            return json.loads(raw, parse_float=_json_float, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        except (UnicodeError, ValueError) as error:
            raise FIEStructureError("invalid_json", "Expected JSON; raw response retained", source=self.last_response_metadata) from error

    def download_document(self, descriptor, *, use_cache=True):
        if not isinstance(descriptor, dict) or descriptor.get("availability") != "published_link_not_fetched":
            raise FIETournamentError("unverified_document", "Use a document descriptor from document_links")
        raw = self._fetch(descriptor["url"], use_cache=use_cache, document=True)
        if not raw.startswith(b"%PDF-"):
            raise FIEStructureError("not_pdf", "Advertised document did not return a PDF")
        return {"source": _source(self.last_response_metadata), "bytes": len(raw), "raw_file": self.last_response_metadata["raw_file"]}

    def _pages(self, path, params=None, *, page_size=100, max_pages=100):
        page_size = _required_integer(page_size, "page_size")
        max_pages = _required_integer(max_pages, "max_pages")
        pages, sources, total, seen = [], [], None, set()
        for page in range(1, max_pages + 1):
            data = self.get_json(path, dict(params or {}, page=page, pageSize=page_size))
            parsed = parse_page(data, requested_page=page, requested_page_size=page_size)
            if total is not None and parsed["total"] != total:
                raise FIEPaginationError("total_changed", "Total changed during pagination")
            total = parsed["total"]
            for row in parsed["items"]:
                identity = _row_identity(row)
                if identity in seen:
                    raise FIEIdentityError("duplicate_page_identity", "Page repeats an identity", identity=identity)
                seen.add(identity)
            pages.append(data)
            sources.append(_source(self.last_response_metadata))
            if page >= parsed["page_count"]:
                return pages, sources
        raise FIEPaginationError("page_limit", "max_pages reached before declared total", retrieved=len(seen), declared_total=total, max_pages=max_pages)

    def calendar(self, season, *, weapon=None, gender=None, category=None, type_=None, page_size=100, max_pages=100):
        season = _required_integer(season, "season")
        if type_ is not None and type_ not in TYPE_CODES:
            raise ValueError("type_ must be I or T (raw E also accepted)")
        params = {"season": season, "weapon": weapon_code(weapon), "gender": gender_code(gender), "level": category,
                  "type": "E" if _normal_type(type_) == "T" else type_}
        pages, sources = self._pages("/competitions", params, page_size=page_size, max_pages=max_pages)
        result = parse_calendar(pages, source=sources)
        expected = {"season": season, "weapon": weapon_code(weapon), "gender": gender_code(gender), "category": category, "type": _normal_type(type_)}
        for item in result["items"]:
            for key, value in expected.items():
                if value is not None and item.get(key) != value:
                    raise FIEIdentityError("filter_not_honored", "Returned event violates explicit filter", field=key, expected=value, actual=item.get(key))
        result["filters"] = expected
        return result

    def past_events(self, season, *, weapon=None, gender=None, category=None, type_=None, page_size=12, max_pages=100):
        params = {"season": _required_integer(season, "season"), "weapon": weapon_code(weapon), "gender": gender_code(gender),
                  "category": category, "eventType": "E" if _normal_type(type_) == "T" else type_}
        pages, sources = self._pages("/competitions/grouped", params, page_size=page_size, max_pages=max_pages)
        rows, coverage = _collect_pages(pages, sources)
        for row, _ in rows:
            if row.get("groupType") not in ("tournament", "competition"):
                raise FIEStructureError("unknown_group_type", "Past events are explicitly grouped")
        return {"schema": SCHEMA, "kind": "past_event_groups", "items": [dict(row, source=source) for row, source in rows],
                "coverage": coverage, "sources": sources, "warnings": ["groups_are_not_single_weapon_events", "group_ids_are_not_calendar_event_ids"]}

    def tournaments(self, season, *, weapon=None, category=None, finished=True, limit=100, max_pages=100):
        if not isinstance(finished, bool):
            raise ValueError("finished must be an explicit boolean")
        limit = _required_integer(limit, "limit")
        if limit > 100:
            raise ValueError("Verified tournament limit maximum is 100")
        max_pages = _required_integer(max_pages, "max_pages")
        items, sources, seen, total = [], [], set(), None
        for page in range(max_pages):
            params = {"season": _required_integer(season, "season"), "weapon": weapon_code(weapon), "category": category,
                      "finished": bool(finished), "limit": limit, "offset": page * limit}
            data = _mapping(self.get_json("/tournaments", params), "tournaments")
            batch = _array(data.get("items"), "tournament items")
            actual_total = _required_integer(data.get("total"), "total", minimum=0)
            if total is not None and total != actual_total:
                raise FIEPaginationError("total_changed", "Tournament total changed")
            total = actual_total
            if len(batch) != max(0, min(limit, total - page * limit)):
                raise FIEPaginationError("offset_length_mismatch", "Unknown or ignored offset pagination")
            source = _source(self.last_response_metadata)
            sources.append(source)
            for index, row in enumerate(batch):
                identity = _required_integer(_mapping(row, "tournament").get("id"), "tournament id")
                if identity in seen:
                    raise FIEIdentityError("duplicate_page_identity", "Repeated tournament ID")
                seen.add(identity)
                items.append(dict(_safe(row), source=_source(source, f"/items/{index}")))
            if len(items) == total:
                return {"schema": SCHEMA, "kind": "tournaments", "items": items, "sources": sources,
                        "coverage": {"complete": True, "endpoint_exhausted": True, "declared_total": total, "retrieved": len(items),
                                     "pages": page + 1, "scope": "published_tournaments_only", "publication_completeness": None},
                        "warnings": ["tournaments_endpoint_does_not_replace_historical_competitions"]}
        raise FIEPaginationError("page_limit", "Tournament offset pagination not exhausted", retrieved=len(items), declared_total=total)

    def tournament(self, tournament_id):
        identity = _required_integer(tournament_id, "tournament_id")
        data = _mapping(self.get_json(f"/tournaments/{identity}"), "tournament detail")
        if data.get("id") != identity:
            raise FIEIdentityError("tournament_identity_mismatch", "Wrong tournament ID returned")
        events = _array(data.get("events"), "tournament events")
        seen = set()
        for event in events:
            key = (_required_integer(event.get("season"), "event season"), _required_integer(event.get("competitionId"), "event competitionId"))
            if key in seen or not isinstance(event.get("isTeam"), bool):
                raise FIEIdentityError("ambiguous_tournament_event", "Repeated or untyped tournament event")
            seen.add(key)
            _required_integer(event.get("id"), "calendar event id")
        return {"schema": SCHEMA, "kind": "tournament", "tournament": _safe(data), "source": _source(self.last_response_metadata)}

    def event(self, season, tournament_id, competition_id, *, sections=SECTIONS, page_size=100, max_pages=100):
        season = _required_integer(season, "season")
        competition_id = _required_integer(competition_id, "competition_id")
        if set(sections) - set(SECTIONS):
            raise FIEStructureError("unverified_section", "Unknown section requested")
        path = f"/competition/{season}/{competition_id}"
        detail = self.get_json(path)
        source = _source(self.last_response_metadata)
        parse_event_metadata(detail, season=season, competition_id=competition_id, tournament_id=tournament_id)
        payloads, sources = {}, {}
        suffixes = {"entries": "/entries", "results": "/results/ranking", "pools": "/results/pools", "pool_results": "/pool/results", "tableau": "/results/tableau"}
        for section in sections:
            if section in ("entries", "results"):
                payloads[section], sources[section] = self._pages(path + suffixes[section], page_size=page_size, max_pages=max_pages)
            else:
                payloads[section] = self.get_json(path + suffixes[section])
                sources[section] = _source(self.last_response_metadata)
        return normalize_event(detail, payloads, source=source, section_sources=sources, season=season, competition_id=competition_id, tournament_id=tournament_id)
