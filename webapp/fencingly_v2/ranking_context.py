from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import urlsplit, urlunsplit

RANK_SEMANTICS = "ordinal_not_probability"
_SCOPE = ("season", "category", "weapon", "gender", "type")
_CODES = {
    "weapon": {"f": "F", "foil": "F", "florete": "F", "fleuret": "F", "e": "E", "epee": "E", "épée": "E", "espada": "E", "s": "S", "sabre": "S", "saber": "S", "sable": "S"},
    "gender": {"f": "F", "female": "F", "women": "F", "w": "F", "m": "M", "male": "M", "men": "M"},
    "category": {"s": "S", "senior": "S", "j": "J", "junior": "J", "c": "C", "cadet": "C", "v": "V", "veteran": "V"},
    "type": {"i": "I", "individual": "I", "t": "T", "team": "T", "teams": "T", "relevo": "T"},
}
_SOURCE_FIELDS = ("source_url", "cache_file", "source_path", "source_root", "sha256", "http_date", "last_modified", "metadata_status", "timestamp_basis", "json_pointer", "access")
_QUERY_FIELDS = ("season", "category", "weapon", "gender", "type", "page", "pageSize", "name", "country")


def _mapping(value: Any) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _integer(value: Any, minimum: int = 1) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = Decimal(str(value))
        if not number.is_finite() or number != number.to_integral_value() or number < minimum:
            return None
        return int(number)
    except (InvalidOperation, ValueError, TypeError, OverflowError):
        return None


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
        return number if math.isfinite(number) and number >= 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def _date(value: Any) -> date | None:
    if isinstance(value, date):
        try:
            return date(value.year, value.month, value.day)
        except (ValueError, TypeError):
            return None
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not re.match(r"^\d{4}-\d{2}-\d{2}(?:$|[T ])", value):
        return None
    try:
        return date.fromisoformat(value) if len(value) == 10 else datetime.fromisoformat(value.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def _timestamp(value: Any) -> str | None:
    try:
        dt = value if isinstance(value, datetime) else datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc).isoformat() if dt.tzinfo is not None else None
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None


def _iso(value: date | None) -> str | None:
    return value.isoformat() if value is not None else None


def _code(field: str, value: Any) -> Any:
    if field == "season":
        number = _integer(value)
        if number is not None:
            return number
        if isinstance(value, str) and re.fullmatch(r"\d{4}[-/]\d{4}", value.strip()):
            return value.strip()
        return None
    return _CODES[field].get(value.strip().lower()) if isinstance(value, str) else None


def _unique(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(values))


def source_metadata(source: Mapping | None) -> dict:
    raw = _mapping(source)
    out = {key: raw.get(key) if isinstance(raw.get(key), str) else None for key in _SOURCE_FIELDS}
    if out["source_url"]:
        try:
            parsed = urlsplit(out["source_url"])
            out["source_url"] = urlunsplit((parsed.scheme, parsed.netloc.rsplit("@", 1)[-1], parsed.path, "", ""))
        except ValueError:
            out["source_url"] = None
    out.update({key: _timestamp(raw.get(key)) for key in ("fetched_at", "read_at", "cache_mtime")})
    params = _mapping(raw.get("request_params"))
    out["request_params"] = {key: value for key, value in params.items() if key in _QUERY_FIELDS and isinstance(value, (str, int, float)) and not isinstance(value, bool) and (not isinstance(value, float) or math.isfinite(value))}
    out["cache_hit"] = raw.get("cache_hit") if isinstance(raw.get("cache_hit"), bool) else None
    return out


def ranking_snapshot(profile: Mapping | None, *, source: Mapping | None = None, kind: str | None = None,
                     season: Any = None, category: str | None = None, weapon: str | None = None,
                     gender: str | None = None, type_: str | None = None, athlete_id: Any = None,
                     effective_date: Any = None, season_end_date: Any = None) -> dict:
    row = _mapping(profile)
    provenance = source_metadata(source if source is not None else row.get("source", row.get("_source")))
    params = provenance["request_params"]
    expected = dict(season=season, category=category, weapon=weapon, gender=gender, type=type_)
    errors, warnings = [], []
    scope, origins = {}, {}
    for field in _SCOPE:
        candidates = (("record", row.get(field)), ("argument", expected[field]), ("request_params", params.get(field)))
        supplied = [(origin, _code(field, value)) for origin, value in candidates if value is not None]
        valid_values = [value for _, value in supplied if value is not None]
        if any(value is None for _, value in supplied):
            errors.append(f"invalid_{field}")
        if len(set(valid_values)) > 1:
            errors.append(f"{field}_mismatch")
        scope[field] = valid_values[0] if valid_values else None
        origins[field] = next((origin for origin, value in supplied if value is not None), None)
        if scope[field] is None:
            errors.append(f"missing_{field}")
    identifiers = [_integer(row[key]) for key in ("athlete_id", "id") if row.get(key) is not None]
    if None in identifiers:
        errors.append("invalid_athlete_id")
    identities = {value for value in identifiers if value is not None}
    if len(identities) > 1:
        errors.append("athlete_id_mismatch")
    identity = identifiers[0] if identifiers else None
    requested_id = _integer(athlete_id)
    if athlete_id is not None and (requested_id is None or identity is not None and identity != requested_id):
        errors.append("athlete_id_mismatch")
    identity = identity if identity is not None else requested_id
    if identity is None:
        errors.append("missing_athlete_id")
    endpoint_identity = re.search(r"/fencer/(\d+)(?:/ranking-breakdown)?$", provenance["source_url"] or "")
    if endpoint_identity and identity is not None and int(endpoint_identity[1]) != identity:
        errors.append("source_athlete_id_mismatch")
    rank = _integer(row.get("rank"))
    if rank is None:
        errors.append("missing_or_invalid_rank")
    if kind is None:
        kind = row.get("kind", "current")
    elif row.get("kind") is not None and (not isinstance(row["kind"], str) or row["kind"] != kind):
        errors.append("kind_mismatch")
    if not isinstance(kind, str) or kind not in ("current", "season_end", "as_of"):
        errors.append("invalid_kind")
        kind = None
    recorded_effective = row.get("effective_date", row.get("ranking_date"))
    recorded_ending = row.get("season_end_date")
    if effective_date is not None and recorded_effective is not None and _date(effective_date) != _date(recorded_effective):
        errors.append("effective_date_mismatch")
    if season_end_date is not None and recorded_ending is not None and _date(season_end_date) != _date(recorded_ending):
        errors.append("season_end_date_mismatch")
    effective_raw = effective_date if effective_date is not None else recorded_effective
    ending_raw = season_end_date if season_end_date is not None else recorded_ending
    effective, ending = _date(effective_raw), _date(ending_raw)
    if effective_raw is not None and effective is None:
        errors.append("invalid_effective_date")
    if ending_raw is not None and ending is None:
        errors.append("invalid_season_end_date")
    if kind == "season_end":
        if effective is not None and ending is not None and effective != ending:
            errors.append("season_end_date_mismatch")
        effective = ending if ending is not None else effective
        ending = effective
    if kind in ("as_of", "season_end") and effective is None:
        errors.append("missing_effective_date")
    if kind == "current":
        effective = None
        warnings.append("current_rank_not_historical")
    if provenance["fetched_at"] is None:
        warnings.append("source_timestamp_unknown")
    if provenance["source_url"] is None and provenance["source_path"] is None:
        warnings.append("source_unknown")
    valid = not errors
    return {
        "athlete_id": identity, "rank": rank, "points": _number(row.get("points", row.get("point"))),
        **scope, "scope_origin": origins, "kind": kind, "effective_date": _iso(effective),
        "season_end_date": _iso(ending), "source": provenance, "rank_semantics": RANK_SEMANTICS,
        "valid": valid, "valid_for_history": valid and kind in ("as_of", "season_end"),
        "validity": {"status": "current_only" if valid and kind == "current" else "dated_ranking" if valid else "invalid",
                     "errors": _unique(errors), "source_timestamp_known": provenance["fetched_at"] is not None,
                     "publication_time_verified": False},
        "warnings": _unique(errors + warnings),
    }


def ranking_at_date(history: Iterable[Mapping] | None, as_of_date: Any, *, source: Mapping | None = None,
                    athlete_id: Any = None, season: Any = None, category: str | None = None,
                    weapon: str | None = None, gender: str | None = None, type_: str | None = None) -> dict:
    target = _date(as_of_date)
    scope = dict(athlete_id=athlete_id, season=season, category=category, weapon=weapon, gender=gender, type_=type_)
    samples = dict(records=0, eligible=0, missing_date=0, future=0, incompatible_scope=0, invalid=0, current=0, duplicate_snapshots=0)
    result = ranking_snapshot({}, source=source, kind="as_of", **scope)
    result.update(as_of_date=_iso(target), samples=samples)
    if target is None:
        result["warnings"] = _unique(["invalid_as_of_date"] + result["warnings"])
        return result
    if history is None:
        entries = []
    elif not isinstance(history, Iterable) or isinstance(history, (Mapping, str, bytes)):
        result["warnings"].append("history_must_be_records_not_profile")
        return result
    else:
        entries = list(history)
    eligible = []
    for index, entry in enumerate(entries):
        samples["records"] += 1
        if not isinstance(entry, Mapping):
            samples["invalid"] += 1
            continue
        entry_source = entry.get("source", entry.get("_source", source))
        snap = ranking_snapshot(entry, source=entry_source, kind=entry.get("kind", "as_of"), **scope)
        errors = snap["validity"]["errors"]
        if snap["kind"] == "current":
            samples["current"] += 1
        elif any(error in {*(f"{field}_mismatch" for field in _SCOPE), "athlete_id_mismatch", "source_athlete_id_mismatch"} for error in errors):
            samples["incompatible_scope"] += 1
        elif snap["effective_date"] is None:
            samples["missing_date"] += 1
        elif _date(snap["effective_date"]) > target:
            samples["future"] += 1
        elif not snap["valid_for_history"]:
            samples["invalid"] += 1
        else:
            snap["history_index"] = index
            eligible.append(snap)
            samples["eligible"] += 1
    if not eligible:
        result["warnings"] = _unique(["no_valid_ranking_at_date"] + result["warnings"])
        return result
    scopes = {(s["category"], s["weapon"], s["gender"], s["type"]) for s in eligible}
    identities = {s["athlete_id"] for s in eligible if s["athlete_id"] is not None}
    if len(scopes) > 1 or len(identities) > 1:
        result["warnings"] = _unique(["ambiguous_history_scope"] + result["warnings"])
        return result
    latest = max(s["effective_date"] for s in eligible)
    candidates = [s for s in eligible if s["effective_date"] == latest]
    signatures = {(s["rank"], s["points"], s["season"], s["kind"], s["athlete_id"]) for s in candidates}
    if len(signatures) > 1:
        result["warnings"] = _unique(["ambiguous_snapshot"] + result["warnings"])
        return result
    samples["duplicate_snapshots"] = len(candidates) - 1
    selected = candidates[0]
    selected.update(as_of_date=_iso(target), samples=samples)
    selected["warnings"] = _unique(selected["warnings"] + ["last_observation_not_interpolated", "publication_time_not_verified"])
    return selected


def compare_rankings(a: Mapping, b: Mapping, *, as_of_date: Any = None) -> dict:
    a, b = _mapping(a), _mapping(b)
    warnings = []
    rank_a, rank_b = _integer(a.get("rank")), _integer(b.get("rank"))
    if a.get("valid") is not True or b.get("valid") is not True or rank_a is None or rank_b is None:
        warnings.append("invalid_snapshot")
    for field in (*_SCOPE, "kind"):
        if a.get(field) is None or b.get(field) is None:
            warnings.append(f"missing_{field}")
        elif a[field] != b[field]:
            warnings.append(f"{field}_mismatch")
    if a.get("athlete_id") is not None and a.get("athlete_id") == b.get("athlete_id"):
        warnings.append("same_athlete")
    if a.get("kind") == b.get("kind") == "current":
        observed = [_date(_mapping(s.get("source")).get("fetched_at")) for s in (a, b)]
        if None in observed:
            warnings.append("unknown_observation_date")
        elif observed[0] != observed[1]:
            warnings.append("observation_date_mismatch")
    else:
        if a.get("valid_for_history") is not True or b.get("valid_for_history") is not True:
            warnings.append("not_valid_historical_rankings")
        if any(_date(s.get("effective_date")) is None for s in (a, b)):
            warnings.append("missing_effective_date")
        if a.get("effective_date") != b.get("effective_date"):
            warnings.append("effective_date_mismatch")
    if as_of_date is not None:
        target = _date(as_of_date)
        if target is None:
            warnings.append("invalid_as_of_date")
        for snap in (a, b):
            effective = _date(snap.get("effective_date"))
            if not snap.get("valid_for_history") or effective is None:
                warnings.append("current_or_undated_rank_not_historical")
            elif target is not None and effective > target:
                warnings.append("ranking_after_as_of_date")
    comparable = not warnings
    return {
        "comparable": comparable, "rank_a": rank_a, "rank_b": rank_b,
        "higher_ranked": ("A" if rank_a < rank_b else "B" if rank_b < rank_a else "same_rank") if comparable else None,
        "rank_semantics": RANK_SEMANTICS, "warnings": _unique(warnings),
        "kind": a.get("kind") if comparable else None,
        "scope": {field: a.get(field) for field in _SCOPE} if comparable else None,
        "effective_date": a.get("effective_date") if comparable else None,
        "as_of_date": _iso(_date(as_of_date)),
        "notes": ["last_observation_not_interpolated", "publication_time_not_verified"] if comparable and a.get("kind") != "current" else [],
        "interpretation": "ranking_order_only_not_win_probability",
    }


def _result_winner(row: Mapping, first: int, second: int) -> int | None:
    score = _mapping(row.get("score"))
    one = _integer(row.get("score1", score.get("fencer")), 0)
    two = _integer(row.get("score2", score.get("opponent")), 0)
    choices = []
    if "winnerId" in row:
        winner = _integer(row["winnerId"])
        if winner not in (first, second):
            return None
        choices.append(winner)
    if isinstance(row.get("isWinner"), bool):
        choices.append(first if row["isWinner"] else second)
    if one is not None and two is not None:
        if one == two:
            return None
        choices.append(first if one > two else second)
    return choices[0] if choices and len(set(choices)) == 1 else None


def _prior_date(row: Mapping) -> tuple[date | None, bool]:
    if row.get("bout_date") is not None:
        return _date(row["bout_date"]), True
    if row.get("event_end_date") is not None:
        return _date(row["event_end_date"]), True
    return _date(row.get("date")), row.get("date_role") in ("bout", "event_end")


def head_to_head_summary(data: Mapping | None, athlete_a_id: Any, athlete_b_id: Any, *, before_date: Any = None,
                         category: str | None = None, weapon: str | None = None, gender: str | None = None,
                         source: Mapping | None = None) -> dict:
    raw = _mapping(data)
    target = _date(before_date)
    warnings = []
    samples = {"records": 0, "eligible": 0, "explicit_results": 0, "unknown_results": 0, "unknown_type": 0,
               "excluded": {"future_or_same_day": 0, "missing_date": 0, "unverified_event_date": 0, "scope": 0, "invalid_row": 0}}
    output = {"status": "unavailable", "before_date": _iso(target), "groups": [], "samples": samples,
              "complete": None, "unknown_total": None, "source": source_metadata(source), "warnings": warnings,
              "sample_unit": "reported_records_not_verified_unique_bouts", "date_policy": "strictly_before_verified_bout_date_or_event_end"}
    a, b = _integer(athlete_a_id), _integer(athlete_b_id)
    first = _integer(_mapping(raw.get("fencer1")).get("id"))
    second = _integer(_mapping(raw.get("fencer2")).get("id"))
    if a is None or b is None or a == b or first is None or second is None or {a, b} != {first, second}:
        warnings.append("pair_identity_mismatch")
        return output
    matches = raw.get("matches")
    if not isinstance(matches, list):
        warnings.append("missing_match_records")
        return output
    samples["records"] = len(matches)
    if before_date is not None and target is None:
        warnings.append("invalid_before_date")
        return output
    expected = {field: _code(field, value) for field, value in (("category", category), ("weapon", weapon), ("gender", gender)) if value is not None}
    groups = {}
    for row in matches:
        if not isinstance(row, Mapping):
            samples["excluded"]["invalid_row"] += 1
            continue
        scope = {field: _code(field, row.get(field)) for field in ("category", "weapon", "gender")}
        if any(value is None or scope[field] != value for field, value in expected.items()):
            samples["excluded"]["scope"] += 1
            continue
        when, verified = _prior_date(row)
        if target is not None:
            if when is None:
                samples["excluded"]["missing_date"] += 1
                continue
            if when >= target:
                samples["excluded"]["future_or_same_day"] += 1
                continue
            if not verified:
                samples["excluded"]["unverified_event_date"] += 1
                continue
        type_code = _code("type", row.get("type"))
        format_code = _code("type", row.get("format"))
        if type_code and format_code and type_code != format_code:
            warnings.append("type_format_mismatch")
            type_code = None
        elif type_code is None:
            type_code = format_code
        scope["type"] = type_code
        if type_code is None:
            samples["unknown_type"] += 1
        key = tuple(scope.values())
        if key not in groups:
            groups[key] = dict(scope, sample_count=0, explicit_results=0, unknown_results=0, wins_a=None, wins_b=None)
        group = groups[key]
        samples["eligible"] += 1
        group["sample_count"] += 1
        winner = _result_winner(row, first, second)
        if winner is None:
            samples["unknown_results"] += 1
            group["unknown_results"] += 1
        else:
            samples["explicit_results"] += 1
            group["explicit_results"] += 1
            group["wins_a"] = (group["wins_a"] or 0) + int(winner == a)
            group["wins_b"] = (group["wins_b"] or 0) + int(winner == b)
    output["groups"] = list(groups.values())
    output["status"] = "observed_records" if groups else "no_eligible_records"
    total = _integer(raw.get("totalFound"), 0)
    if raw.get("complete") is True and total == len(matches):
        output["complete"] = True
        output["unknown_total"] = 0
    elif raw.get("complete") is False:
        output["complete"] = False
    if output["complete"] is not True:
        warnings.append("history_completeness_unknown")
    if samples["unknown_type"]:
        warnings.append("individual_team_type_unknown")
    if samples["excluded"]["unverified_event_date"]:
        warnings.append("event_date_not_verified_bout_date")
    if any(any(group[field] is None for field in ("weapon", "gender", "category")) for group in groups.values()):
        warnings.append("match_scope_missing")
    output["warnings"] = _unique(warnings)
    return output


def athlete_context(profile: Mapping | None, *, as_of_date: Any = None, history: Iterable[Mapping] | None = None,
                    source: Mapping | None = None, history_source: Mapping | None = None,
                    athlete_id: Any = None, category: str | None = None, weapon: str | None = None,
                    gender: str | None = None, type_: str | None = None) -> dict:
    row = _mapping(profile)
    identity = _integer(row.get("id", row.get("athlete_id")))
    scope = dict(athlete_id=athlete_id, category=category, weapon=weapon, gender=gender, type_=type_)
    source = source if source is not None else row.get("source", row.get("_source"))
    current = ranking_snapshot(row, source=source, **scope)
    embedded = history is None
    entries = row.get("ranking", []) if embedded else history
    enriched = []
    if isinstance(entries, Iterable) and not isinstance(entries, (Mapping, str, bytes)):
        for index, entry in enumerate(entries):
            if not isinstance(entry, Mapping):
                enriched.append(entry)
                continue
            item = dict(entry)
            if embedded:
                if "id" not in item and "athlete_id" not in item:
                    item["athlete_id"] = identity
                if "gender" not in item:
                    item["gender"] = row.get("gender")
                item["source"] = source_metadata(source)
                item["source"]["json_pointer"] = f"/ranking/{index}"
            enriched.append(item)
    selection = ranking_at_date(enriched, as_of_date, source=history_source if not embedded else source,
                                **(scope | {"athlete_id": athlete_id if athlete_id is not None else identity}))
    warnings = list(current["warnings"])
    if identity is None:
        warnings.append("athlete_identity_unconfirmed")
    if not selection["valid_for_history"]:
        warnings.append("historical_rank_unavailable")
    return {"athlete_id": identity, "name": row.get("name") if isinstance(row.get("name"), str) else None,
            "current_rank": current, "historical_rank": selection if selection["valid_for_history"] else None,
            "historical_selection": selection, "warnings": _unique(warnings)}


def contextualize_matchup(profile_a: Mapping | None, profile_b: Mapping | None, *, as_of_date: Any = None,
                          history_a: Iterable[Mapping] | None = None, history_b: Iterable[Mapping] | None = None,
                          source_a: Mapping | None = None, source_b: Mapping | None = None,
                          history_source_a: Mapping | None = None, history_source_b: Mapping | None = None,
                          h2h: Mapping | None = None, h2h_source: Mapping | None = None,
                          category: str | None = None, weapon: str | None = None, gender: str | None = None,
                          type_: str | None = None) -> dict:
    scope = dict(category=category, weapon=weapon, gender=gender, type_=type_)
    a = athlete_context(profile_a, as_of_date=as_of_date, history=history_a, source=source_a, history_source=history_source_a, **scope)
    b = athlete_context(profile_b, as_of_date=as_of_date, history=history_b, source=source_b, history_source=history_source_b, **scope)
    current = compare_rankings(a["current_rank"], b["current_rank"])
    historical = compare_rankings(a["historical_selection"], b["historical_selection"], as_of_date=as_of_date)
    pair_scope = dict(category=category, weapon=weapon, gender=gender, source=h2h_source)
    observed = head_to_head_summary(h2h, a["athlete_id"], b["athlete_id"], **pair_scope)
    prior = head_to_head_summary(h2h, a["athlete_id"], b["athlete_id"], before_date=as_of_date, **pair_scope) if as_of_date is not None else None
    return {"A": a, "B": b, "as_of_date": _iso(_date(as_of_date)), "current_comparison": current,
            "historical_comparison": historical if historical["comparable"] else None,
            "historical_warnings": historical["warnings"], "h2h": observed, "prior_h2h": prior,
            "rank_semantics": RANK_SEMANTICS,
            "warnings": _unique(a["warnings"] + b["warnings"] + current["warnings"] + historical["warnings"] + observed["warnings"] + (prior["warnings"] if prior else []))}
