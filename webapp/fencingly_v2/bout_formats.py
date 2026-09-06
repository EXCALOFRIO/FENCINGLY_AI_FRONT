from __future__ import annotations
import json
from urllib.parse import quote

import numpy as np
import pandas as pd


FORMAT_ALIASES = {
    "individual_5": "individual_5", "a5": "individual_5", "poule": "individual_5", "pool": "individual_5",
    "individual_15": "individual_15", "a15": "individual_15", "direct_elimination": "individual_15",
    "team_match": "team_match", "team_45": "team_match", "a45": "team_match", "equipo": "team_match",
    "team_relay": "team_relay", "relay": "team_relay", "relevo": "team_relay",
    "team": "cumulative_unknown", "teams": "cumulative_unknown", "equipos": "cumulative_unknown",
    "cumulative_unknown": "cumulative_unknown", "acumulativo": "cumulative_unknown",
}
LEGACY_FORMATS = {"individual_5": "a5", "individual_15": "a15", "team_match": "a45",
                  "team_relay": "relevo", "cumulative_unknown": "acumulativo", "unknown": "unknown"}
FORMAT_COLUMNS = ["bout_format", "target_score", "format_source", "format_confidence", "is_complete", "completion_source",
                  "start_left", "start_right", "end_left", "end_right", "start_source", "end_source", "statistics_scope",
                  "match_id", "relay_index", "identity_source", "identity_confidence", "identity_ambiguous", "winner_side",
                  "winner_source", "score_valid", "score_conflict", "metadata_issues", "observed_start_left", "observed_start_right"]


def present(value):
    if value is None or value is pd.NA:
        return False
    if isinstance(value, (dict, list, tuple)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() not in ("", "nan", "none", "null", "<na>")
    return not bool(pd.isna(value))


def token(value):
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    if isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_)):
        return str(int(value)) if np.isfinite(value) and value == int(value) else str(value)
    return str(value).strip()


def integer(value, low=0, high=45):
    if not present(value) or isinstance(value, (bool, np.bool_)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if np.isfinite(number) and number.is_integer() and low <= number <= high else None


def truth(value):
    if not present(value):
        return None
    val = token(value).lower()
    if val in ("true", "1", "yes"):
        return True
    if val in ("false", "0", "no"):
        return False
    return None


def metadata_value(group, fields):
    found = {}
    for field in fields:
        if field in group:
            for value in group[field].tolist():
                if present(value):
                    found.setdefault(token(value), (value, field))
    if len(found) > 1:
        return None, "conflict:" + ",".join(fields), True
    if found:
        value, field = next(iter(found.values()))
        return value, field, False
    return None, "missing", False


def assign_bout_ids(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for field in ("tournament_id", "fotl_name", "fotr_name", "weapon"):
        if field not in out:
            out[field] = None
    base = out["tournament_id"].astype(str) + "|" + out["fotl_name"].astype(str) + "|" + out["fotr_name"].astype(str)
    if "source_bout_id" not in out:
        if "bout_id" in out and "identity_source" not in out:
            out["source_bout_id"] = out["bout_id"].where(out["bout_id"].notna() & (out["bout_id"].astype(str) != base))
        else:
            out["source_bout_id"] = None
    cross_weapon = out.assign(_base=base).groupby("_base", sort=False)["weapon"].transform("nunique") > 1
    if "identity_source" in out:
        cross_weapon |= out["identity_source"].fillna("").str.contains(r"(?:^|\+)weapon(?:$|\+)", regex=True)
    ids, sources, confidence = [], [], []
    fields = [c for c in ("source_bout_id", "event_id", "competition_id", "match_id", "team_match_id", "round_id", "round",
                           "phase", "stage", "pool_id", "relay_index", "relay_idx") if c in out]
    for pos, row in enumerate(out.to_dict("records")):
        parts = [(field, token(row[field])) for field in fields if present(row.get(field))]
        if bool(cross_weapon.iloc[pos]):
            parts.insert(0, ("weapon", token(row.get("weapon"))))
        valid = all(present(row.get(c)) for c in ("tournament_id", "fotl_name", "fotr_name"))
        ids.append(base.iloc[pos] + "".join("|" + field + "=" + quote(value, safe="") for field, value in parts) if valid else None)
        strong = [field for field, _ in parts if field in ("source_bout_id", "match_id", "team_match_id", "round_id", "round", "pool_id", "relay_index", "relay_idx")]
        sources.append("+".join(field for field, _ in parts) if parts else "pair_only")
        confidence.append("explicit" if strong else "unresolved")
    out["bout_id"] = pd.Series(ids, index=out.index, dtype=object)
    out["identity_source"] = pd.Series(sources, index=out.index, dtype=object)
    out["identity_confidence"] = pd.Series(confidence, index=out.index, dtype=object)
    return out


def numeric_scores(values: pd.Series) -> pd.Series:
    values = values.map(lambda value: np.nan if isinstance(value, (bool, np.bool_)) else value)
    return pd.to_numeric(values, errors="coerce")


def score_evidence(group: pd.DataFrame) -> dict:
    scores = group.reindex(columns=["left_score", "right_score"]).apply(numeric_scores)
    valid = scores.notna().all(axis=1) & (scores % 1 == 0).all(axis=1) & (scores >= 0).all(axis=1) & (scores <= 45).all(axis=1)
    points = sorted(set((int(l), int(r)) for l, r in scores[valid].itertuples(index=False, name=None)), key=lambda p: (sum(p), p))
    conflict = any(b[0] < a[0] or b[1] < a[1] for a, b in zip(points, points[1:]))
    first = points[0] if points and sum(p[0] + p[1] == sum(points[0]) for p in points) == 1 else (None, None)
    end = points[-1] if points and all(points[-1][0] >= p[0] and points[-1][1] >= p[1] for p in points) else (None, None)
    return dict(points=points, first=first, end=end, max_score=max((max(p) for p in points), default=None),
                n_invalid=int((~valid).sum()), conflict=conflict, valid=valid)


def classify_bout(group: pd.DataFrame) -> dict:
    if isinstance(group, (dict, pd.Series)):
        group = pd.DataFrame([group])
    if "identity_source" not in group:
        group = assign_bout_ids(group)
    ev = score_evidence(group)
    issues = []

    def get(*fields):
        value, source, conflict = metadata_value(group, fields)
        if conflict:
            issues.append(source)
        return value, source

    identity_source, _ = get("identity_source")
    identity_confidence, _ = get("identity_confidence")
    match, _ = get("match_id", "team_match_id")
    relay_raw, _ = get("relay_index", "relay_idx")
    relay = integer(relay_raw, 1, 9)
    if present(relay_raw) and relay is None:
        issues.append("invalid_relay_index")
    target_raw, target_source = get("target_score", "bout_to", "touch_limit")
    target = integer(target_raw, 1, 45)
    if present(target_raw) and target is None:
        issues.append("invalid_target_score")
    formats = {}
    for field in ("bout_format", "event_format", "format", "event_type"):
        if field in group:
            for val in group[field]:
                normalized = FORMAT_ALIASES.get(token(val).lower()) if present(val) else None
                if normalized:
                    formats.setdefault(normalized, field)
    team_raw, _ = get("is_team")
    team = truth(team_raw)
    individual = team is False or any(field in group and group[field].map(lambda v: token(v).lower() if present(v) else "").eq("individual").any()
                                      for field in ("event_type", "event_format"))
    if team is True:
        formats.setdefault("cumulative_unknown", "is_team")
    if individual and target in (5, 15):
        formats.setdefault("individual_" + str(target), "individual+" + target_source)
    explicit = {k: v for k, v in formats.items() if k != "cumulative_unknown"}
    if len(explicit) > 1:
        issues.append("conflicting_formats")
    fmt = next(iter(explicit), "cumulative_unknown" if formats else "unknown")
    source = "metadata:" + formats[fmt] if fmt in formats else "insufficient_evidence"
    if relay is not None:
        if fmt.startswith("individual") or fmt == "team_match":
            issues.append("relay_format_conflict")
        else:
            fmt, source = "team_relay", "metadata:relay_index"
    if "cumulative_unknown" in formats and fmt.startswith("individual"):
        issues.append("team_individual_conflict")
    if fmt == "unknown" and ev["max_score"] is not None and ev["max_score"] > 15:
        fmt, source = "cumulative_unknown", "score_above_15"
    expected = {"individual_5": 5, "individual_15": 15, "team_match": 45}.get(fmt)
    if fmt == "team_relay":
        expected = 5 * relay if relay is not None else None
        if target is not None and target % 5:
            issues.append("invalid_relay_target")
    if expected is not None:
        if target is not None and target != expected:
            issues.append("target_format_conflict")
        target = expected
    if fmt == "unknown":
        target = None
    sl_raw, sl_source = get("start_left", "start_left_score")
    sr_raw, sr_source = get("start_right", "start_right_score")
    sl, sr = integer(sl_raw), integer(sr_raw)
    start_source = "unknown"
    if present(sl_raw) or present(sr_raw):
        if sl is None or sr is None:
            issues.append("invalid_or_incomplete_start")
            sl = sr = None
        else:
            start_source = "metadata:" + sl_source + "," + sr_source
    elif fmt in ("individual_5", "individual_15", "team_match"):
        sl = sr = 0
        start_source = "format_origin"
    el_raw, el_source = get("end_left", "final_left", "result_left_score")
    er_raw, er_source = get("end_right", "final_right", "result_right_score")
    el, er = integer(el_raw), integer(er_raw)
    if present(el_raw) or present(er_raw):
        if el is None or er is None:
            issues.append("invalid_or_incomplete_end")
            el = er = None
        end_source = "metadata:" + el_source + "," + er_source
    else:
        el, er = ev["end"]
        end_source = "observed_score" if el is not None else "unknown"
    if el is not None and target is not None and max(el, er) > target:
        issues.append("score_above_target")
    if el is not None and target is not None and el == er == target:
        issues.append("tied_at_target")
    if el is not None and any(l > el or r > er for l, r in ev["points"]):
        issues.append("end_before_observation")
    if sl is not None and el is not None and (sl > el or sr > er):
        issues.append("start_after_end")
    if sl is not None and any(l < sl or r < sr for l, r in ev["points"]):
        issues.append("observation_before_start")
    if fmt == "team_relay" and relay is not None and sl is not None and max(sl, sr) > 5 * (relay - 1):
        issues.append("start_above_previous_target")
    names = [get("fotl_name")[0], get("fotr_name")[0]]
    winner_values = []
    for field in ("winner_side", "winner", "result_winner"):
        if field in group:
            winner_values.extend(v for v in group[field] if present(v))
    if "result" in group:
        for result in group["result"]:
            if isinstance(result, dict):
                value = result.get("winner_side", result.get("winner"))
                if present(value):
                    winner_values.append(value)
            elif present(result) and token(result).lower() in ("left", "right"):
                winner_values.append(result)
    winners = set()
    for value in winner_values:
        val = token(value).lower()
        if val in ("l", "left") or (present(names[0]) and val == token(names[0]).lower()):
            winners.add("left")
        elif val in ("r", "right") or (present(names[1]) and val == token(names[1]).lower()):
            winners.add("right")
    if len(winners) > 1:
        issues.append("conflicting_winners")
    winner = next(iter(winners)) if len(winners) == 1 else None
    completed_raw, _ = get("is_complete", "complete")
    completed = truth(completed_raw)
    if present(completed_raw) and completed is None:
        issues.append("invalid_completion_flag")
    status, _ = get("status", "result_status")
    status = token(status).lower() if present(status) else ""
    partial = completed is False or status in ("partial", "in_progress", "ongoing", "incomplete")
    reason, _ = get("completion_reason", "end_reason")
    reason = token(reason).lower() if present(reason) else ""
    by_time = reason in ("time", "time_expired", "time_limit", "time_expiry")
    terminal = completed is True or status in ("complete", "completed", "finished", "final") or by_time
    if reason in ("disqualification", "abandonment", "withdrawal", "referee_decision", "priority"):
        terminal = True
    if partial and (terminal or winner is not None):
        issues.append("completion_conflict")
    if ev["conflict"] and identity_confidence != "explicit" and (terminal or winner is not None):
        issues.append("ambiguous_result_identity")
    confidence = "explicit" if source.startswith("metadata:") else "score_evidence" if source == "score_above_15" else "unknown"
    if issues:
        confidence = "conflict"
    format_issues = any(x in issues for x in ("conflicting_formats", "team_individual_conflict", "relay_format_conflict", "target_format_conflict", "score_above_target", "invalid_target_score", "invalid_relay_target", "invalid_relay_index"))
    if format_issues:
        fmt, target, source = "unknown", None, "conflicting_evidence"
    score_valid = el is not None and ev["n_invalid"] == 0 and not ev["conflict"] and not issues
    limit = bool(score_valid and target is not None and fmt in ("individual_5", "individual_15", "team_match", "team_relay")
                 and max(el, er) == target and el != er)
    is_complete, completion_source = False, "insufficient_evidence"
    if not issues and not partial:
        if winner is not None:
            is_complete, completion_source = True, "explicit_time" if by_time else "explicit_result"
        elif terminal:
            is_complete, completion_source = True, "explicit_time" if by_time else "explicit_completion"
        elif limit:
            is_complete, completion_source = True, "score_limit"
    elif partial and not issues:
        completion_source = "explicit_partial"
    if issues:
        completion_source = "conflicting_evidence"
    winner_source = "explicit_result" if winner is not None and is_complete else "unknown"
    if not is_complete:
        winner = None
    score_decides = (limit or by_time) and reason not in ("disqualification", "abandonment", "withdrawal", "referee_decision")
    if winner is None and is_complete and score_valid and el != er and score_decides and fmt in ("individual_5", "individual_15", "team_match"):
        winner = "left" if el > er else "right"
        winner_source = "score_limit" if limit else "completed_time_score"
    if fmt in ("team_relay", "cumulative_unknown"):
        winner, winner_source = None, "not_a_match_result"
    if fmt == "team_match":
        scope = "team_match"
    elif not score_valid:
        scope = "unknown"
    elif fmt in ("individual_5", "individual_15"):
        scope = "individual" if sl == sr == 0 else "observed_segment"
    elif fmt == "team_relay" and sl is not None:
        scope = "relay"
    elif fmt == "unknown" and ev["first"][0] is not None:
        scope = "observed_segment"
    else:
        scope = "unknown"
    return dict(bout_format=fmt, target_score=target, format_source=source, format_confidence=confidence,
                is_complete=is_complete, completion_source=completion_source, start_left=sl, start_right=sr,
                end_left=el, end_right=er, start_source=start_source, end_source=end_source, statistics_scope=scope,
                match_id=match, relay_index=relay, identity_source=identity_source or "pair_only",
                identity_confidence=identity_confidence or "unresolved", identity_ambiguous=ev["conflict"],
                winner_side=winner, winner_source=winner_source, score_valid=score_valid, score_conflict=ev["conflict"],
                metadata_issues=";".join(issues), observed_start_left=ev["first"][0], observed_start_right=ev["first"][1])
