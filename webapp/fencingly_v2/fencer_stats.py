"""fencer_stats.py -- "Todo lo que hay que saber de un tirador antes de enfrentarte a el" (florete).

Autonomo: solo lee el manifiesto (manifest_foil.csv) y, opcionalmente, `fencingly_v2.data_source` (read-only) para
buscar nombres. Cada clip = un tocado; (left_score, right_score) es el marcador DESPUES del tocado.

Reconstruccion del asalto (robusta a dup_score / double / correction / gap):
  * se toman los ESTADOS unicos (L, R) del asalto y se camina desde (0,0) exigiendo dominancia (L'>=L, R'>=R);
    los estados que retroceden (correcciones, marcadores mal leidos) se descartan;
  * un salto de 1 punto = un tocado conocido ('L' o 'R'); un salto mayor = hueco: se rellena con dl 'L' + dr 'R'
    (orden conocido si solo sube un lado, desconocido -known=False- si suben ambos).
  * tarjetas (2a amarilla / roja) aparecen como un tocado normal del rival: NO se distinguen sin video.

API principal:
  load_manifest(path) -> DataFrame
  bouts_table(man) -> DataFrame (fila por asalto, metricas por tirador L_/R_)          [cache]
  fencer_bouts(man) -> DataFrame (fila por asalto x tirador, perspectiva propia)        [cache]
  population_stats(man, min_touches) -> DataFrame (fila por tirador, metricas agregadas) [cache]
  fencer_profile(man, name) -> dict ; compare(man, a, b) -> dict ; top_lists(man, min_touches) -> dict[DataFrame]
  plot_profile(profile) -> matplotlib Figure ; profile_markdown(profile) -> str
"""
from __future__ import annotations
import json, math, sys, time, unicodedata
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from .bout_formats import FORMAT_COLUMNS, LEGACY_FORMATS, assign_bout_ids, classify_bout, integer, metadata_value, present, score_evidence, token

import os
MANIFEST = Path(os.environ.get("FENCINGLY_MANIFEST", str(Path(os.environ.get("FENCINGLY_WORK", "work")) / "manifest_foil.csv")))
from .data_source import FencerIndex, norm_name  # noqa: F401

_CACHE: dict = {}


# --------------------------------------------------------------------------------------------- carga / cache
def load_manifest(path: str | Path | None = None) -> pd.DataFrame:
    man = pd.read_csv(path or MANIFEST, low_memory=False)
    man = man[man["bout_id"].notna()].copy()
    return man.reset_index(drop=True)


def _key(man: pd.DataFrame, tag: str) -> tuple:
    data = man.copy(deep=False)
    for col, dtype in data.dtypes.items():
        if pd.api.types.is_object_dtype(dtype):
            data[col] = data[col].map(lambda v: token(v) if isinstance(v, (dict, list, tuple, set)) else v)
    digest = hashlib.blake2b(digest_size=20)
    digest.update(repr([(c, str(t)) for c, t in zip(data.columns, data.dtypes)]).encode())
    digest.update(pd.util.hash_pandas_object(data, index=True).to_numpy().tobytes())
    return tag, digest.digest()


def _cached(man: pd.DataFrame, tag: str, fn):
    k = _key(man, tag)
    if k not in _CACHE:
        value = fn()
        if len(_CACHE) >= 24:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[k] = value
    return _CACHE[k]


# --------------------------------------------------------------------------------------------- reconstruccion
def reconstruct_sequence(left: np.ndarray, right: np.ndarray, touch=None, weapon=None, *,
                         start_left=None, start_right=None, end_left=None, end_right=None) -> dict:
    """Cadena de tocados de un asalto a partir de los marcadores (despues del tocado) de sus clips."""
    data = pd.DataFrame({"left_score": left, "right_score": right})
    ev = score_evidence(data)
    points = list(ev["points"])
    start = integer(start_left), integer(start_right)
    start_known = None not in start
    end = integer(end_left), integer(end_right)
    if None in end:
        end = ev["end"]
    labels = {}
    if touch is not None:
        for l, r, t in zip(left, right, touch):
            pair = integer(l), integer(r)
            if None not in pair and present(t):
                labels.setdefault(pair, set()).add(str(t).lower())
    if None not in end and end not in points:
        points.append(end)
        points.sort(key=lambda p: (sum(p), p))
    L, R = start if start_known else ev["first"]
    anchor = L, R
    seq, known, events = [], [], []
    n_gaps = n_gap_touches = n_discarded = 0
    ambiguous = ev["conflict"]
    previous_single = True
    totals = sorted(set(sum(p) for p in points))
    for total in totals:
        ties = [p for p in points if sum(p) == total]
        if len(ties) > 1:  # desempate: el estado desde el que se alcanzan mas estados futuros (evita marcadores mal leidos)
            ambiguous = True
            n_discarded += len(ties)
            break
        nl, nr = ties[0]
        if L is None or R is None:
            L, R = nl, nr
            continue
        dl, dr = nl - L, nr - R
        if dl < 0 or dr < 0:
            ambiguous = True
            n_discarded += 1
            break
        if dl + dr == 0:
            continue
        lab = labels.get((nl, nr), set())
        expected = "left" if dl else "right"
        if dl + dr == 1 and (not lab or lab == {expected}):
            kind = "single"
            seq.append("L" if dl else "R")
            known.append(previous_single)
        elif dl == dr == 1 and lab == {"double"} and str(weapon).lower() == "epee":
            kind = "double"
        else:
            kind = "gap"
            n_gaps += 1
            n_gap_touches += dl + dr
        events.append(dict(kind=kind, start_left=L, start_right=R, end_left=nl, end_right=nr,
                           left_delta=dl, right_delta=dr, known=kind in ("single", "double")))
        previous_single = kind == "single"
        L, R = nl, nr
    if ambiguous or ev["n_invalid"]:
        seq, known, events = [], [], []
    return dict(seq="".join(seq), known=np.array(known, bool), final_left=end[0], final_right=end[1],
                n_states=len(ev["points"]), n_gaps=n_gaps, n_gap_touches=n_gap_touches, n_discarded=n_discarded,
                n_invalid=ev["n_invalid"], events=events, n_double_events=sum(e["kind"] == "double" for e in events),
                start_left=start[0], start_right=start[1], anchor_left=anchor[0], anchor_right=anchor[1],
                ambiguous=ambiguous, start_known=start_known,
                path_complete=bool(start_known and not ambiguous and not ev["n_invalid"] and not n_gaps),
                sequence_complete=bool(start_known and not ambiguous and not ev["n_invalid"] and not n_gaps
                                       and all(e["kind"] == "single" for e in events)))


def _runs(mask: np.ndarray, valid: np.ndarray) -> list[int]:
    """Longitudes de rachas de True en `mask`; las posiciones no validas (orden desconocido) cortan la racha."""
    out, cur = [], 0
    for m, v in zip(mask, valid):
        if m and v:
            cur += 1
        else:
            if cur:
                out.append(cur)
            cur = 0
    if cur:
        out.append(cur)
    return out


def _metric_defaults():
    d = {k: np.nan for k in ("n_touches", "touches_for", "touches_against", "final_diff", "observed_diff", "max_deficit_overcome",
                             "max_lead_lost", "min_diff", "max_diff", "streak_own_max", "streak_own_mean", "streak_opp_max",
                             "streak_opp_mean", "first_scorer", "last_scorer")}
    d.update({k: False for k in ("won", "lost", "outcome_known", "comeback", "collapse", "trailed3", "led3", "behind_mid",
                                 "ahead_mid", "comeback_eligible", "path_metrics_known", "phase_metrics_known", "clutch_eligible")})
    d.update({k: 0 for k in ("n_runs_own", "n_runs_opp", "hot_for", "hot_against", "press_for", "press_against", "start5_for",
                             "start5_n", "close5_for", "close5_n", "n_ordered_touches", "streak_own_max_observed", "streak_opp_max_observed")})
    for prefix in ("as", "ac", "a2c", "lead", "trail", "tie"):
        d[prefix + "_num"] = d[prefix + "_den"] = 0
    for k in range(1, 4):
        d[f"t{k}_for"] = d[f"t{k}_n"] = 0
    return d


_METRIC_COLUMNS = list(_metric_defaults())


def fencer_bout_metrics(seq: str, known: np.ndarray, side: str, *, events=None, start_left=None, start_right=None,
                        end_left=None, end_right=None, start_known=False, sequence_complete=False, path_complete=None,
                        statistics_scope="observed_segment", is_complete=False, winner_side=None, target_score=None) -> dict:
    """Metricas de UN tirador en UN asalto (side = 'left'|'right')."""
    d = _metric_defaults()
    if events is None:
        events = []
        l, r = 0, 0
        for ch, valid in zip(seq, known):
            nl, nr = l + (ch == "L"), r + (ch == "R")
            events.append(dict(kind="single" if valid and ch in "LR" else "gap", start_left=l, start_right=r,
                               end_left=nl, end_right=nr, left_delta=nl - l, right_delta=nr - r))
            l, r = nl, nr
        start_left, start_right, end_left, end_right = 0, 0, l, r
    enabled = statistics_scope in ("individual", "relay", "observed_segment")
    bounds = [integer(x) for x in (start_left, start_right, end_left, end_right)]
    if enabled and None not in bounds and bounds[2] >= bounds[0] and bounds[3] >= bounds[1]:
        tf, ta = bounds[2] - bounds[0], bounds[3] - bounds[1]
        if side == "right":
            tf, ta = ta, tf
        d.update(n_touches=tf + ta, touches_for=tf, touches_against=ta, observed_diff=tf - ta)
        if is_complete and statistics_scope in ("individual", "relay"):
            d["final_diff"] = tf - ta
    outcome = is_complete and winner_side in ("left", "right") and statistics_scope not in ("relay", "team_match")
    d.update(outcome_known=outcome, won=bool(outcome and winner_side == side), lost=bool(outcome and winner_side != side))
    if not enabled or not events:
        return d
    n = len(events)
    me, opp = ("left", "right") if side == "left" else ("right", "left")
    own_points = np.array([e[me + "_delta"] for e in events], int)
    opp_points = np.array([e[opp + "_delta"] for e in events], int)
    known = np.array([e["kind"] == "single" for e in events], bool)
    scored = np.array([e["kind"] in ("single", "double") for e in events], bool)
    own = own_points == 1
    diff = np.array([e["end_" + me] - e["end_" + opp] for e in events])  # diferencia (yo - rival) DESPUES de cada tocado
    before = np.array([e["start_" + me] - e["start_" + opp] for e in events])  # ... ANTES de cada tocado
    my_before = np.array([e["start_" + me] for e in events])
    op_before = np.array([e["start_" + opp] for e in events])
    path_known = bool((sequence_complete if path_complete is None else path_complete) and start_known)
    full_order = bool(path_known and known.all() and is_complete)
    eligible = bool(path_known and outcome)
    path = np.concatenate([[before[0]], diff])
    # mayor desventaja remontada / mayor ventaja perdida (en cualquier momento, no solo al final)
    sufmax = np.maximum.accumulate(path[::-1])[::-1]
    sufmin = np.minimum.accumulate(path[::-1])[::-1]
    overcame = np.where((path < 0) & (sufmax >= 0), -path, 0)
    lost = np.where((path > 0) & (sufmin <= 0), path, 0)
    start_n = min(5, n) if start_known and (n >= 5 or full_order) and known[:min(5, n)].all() else 0
    close_n = min(5, n) if is_complete and (n >= 5 or full_order) and known[-min(5, n):].all() else 0
    clutch = target_score is not None and statistics_scope in ("individual", "relay", "observed_segment")
    threshold = (target_score - 5 if target_score > 5 else target_score - 1) if clutch else np.inf
    hot = scored & (((my_before >= threshold) & (op_before >= threshold)) |
                    ((np.arange(n) >= n - close_n) & (np.abs(before) <= 1))) & clutch
    press = scored & (np.abs(before) <= 1) & (np.maximum(my_before, op_before) >= threshold) & clutch
    runs_own, runs_opp = _runs(own, known), _runs(~own, known)
    # transiciones (solo tocados consecutivos de orden conocido)
    ok2 = known[1:] & known[:-1]
    prev_own = own[:-1]
    nxt_own = own[1:]
    ok3 = np.zeros(max(0, n - 1), bool)  # i>=2 con i-2,i-1,i conocidos
    prev2_opp = np.zeros(max(0, n - 1), bool)
    if n >= 3:
        ok3[1:] = known[2:] & known[1:-1] & known[:-2]
        prev2_opp[1:] = (~own[:-2]) & (~own[1:-1])
    lead_b, trail_b, tie_b = before[1:] > 0, before[1:] < 0, before[1:] == 0
    mid = n // 2
    d.update(
        max_deficit_overcome=int(overcame.max()) if path_known else np.nan,
        max_lead_lost=int(lost.max()) if path_known else np.nan,
        min_diff=int(path.min()) if path_known else np.nan, max_diff=int(path.max()) if path_known else np.nan,
        comeback=bool(eligible and d["won"] and path.min() <= -3), collapse=bool(eligible and d["lost"] and path.max() >= 3),
        trailed3=bool(eligible and path.min() <= -3), led3=bool(eligible and path.max() >= 3),
        comeback_eligible=eligible, path_metrics_known=path_known, phase_metrics_known=full_order, clutch_eligible=clutch,
        behind_mid=bool(full_order and before[mid] < 0), ahead_mid=bool(full_order and before[mid] > 0),
        streak_own_max=max(runs_own, default=0) if path_known else np.nan,
        streak_own_mean=float(np.mean(runs_own)) if path_known and runs_own else np.nan,
        streak_opp_max=max(runs_opp, default=0) if path_known else np.nan,
        streak_opp_mean=float(np.mean(runs_opp)) if path_known and runs_opp else np.nan,
        streak_own_max_observed=max(runs_own, default=0), streak_opp_max_observed=max(runs_opp, default=0),
        n_runs_own=len(runs_own) if path_known else 0, n_runs_opp=len(runs_opp) if path_known else 0,
        hot_for=int(own_points[hot].sum()), hot_against=int(opp_points[hot].sum()),
        press_for=int(own_points[press].sum()), press_against=int(opp_points[press].sum()),
        first_scorer=bool(own[0]) if start_known and known[0] else np.nan,
        last_scorer=bool(own[-1]) if is_complete and known[-1] else np.nan,
        start5_for=int(own[:start_n].sum()), start5_n=start_n,
        close5_for=int(own[n - close_n:].sum()), close5_n=close_n, n_ordered_touches=int(known.sum()),
        # transiciones: (exitos, intentos)
        as_num=int((ok2 & prev_own & nxt_own).sum()), as_den=int((ok2 & prev_own).sum()),
        ac_num=int((ok2 & ~prev_own & nxt_own).sum()), ac_den=int((ok2 & ~prev_own).sum()),
        a2c_num=int((ok3 & prev2_opp & nxt_own).sum()), a2c_den=int((ok3 & prev2_opp).sum()),
        lead_num=int((ok2 & lead_b & nxt_own).sum()), lead_den=int((ok2 & lead_b).sum()),
        trail_num=int((ok2 & trail_b & nxt_own).sum()), trail_den=int((ok2 & trail_b).sum()),
        tie_num=int((ok2 & tie_b & nxt_own).sum()), tie_den=int((ok2 & tie_b).sum()),
    )
    if full_order:
        thirds = np.arange(n) * 3 // n
        for k in range(3):
            m = thirds == k
            d[f"t{k + 1}_for"] = int((own & m).sum()); d[f"t{k + 1}_n"] = int(m.sum())
    return d


def _format(final_left: int, final_right: int, n: int) -> str:
    scores = [integer(final_left), integer(final_right)]
    return "acumulativo" if None not in scores and max(scores) > 15 else "unknown"


# --------------------------------------------------------------------------------------------- tablas
_KEEP_METRICS = ["touches_for", "max_deficit_overcome", "max_lead_lost", "streak_own_max", "hot_for", "press_for",
                 "first_scorer", "last_scorer", "comeback", "collapse"]
_BASE_COLUMNS = ["bout_id", "tournament_id", "year", "gender", "weapon", "left", "right", "final_left", "final_right",
                 "final_score", "winner", "n_touches", "n_clips", "n_gaps", "n_gap_touches", "n_discarded_states",
                 "n_invalid_scores", "known_frac", "format", "complete", "seq", "known", "events", "n_double_events",
                 "sequence_complete", "path_complete", "sequence_scope", "event_id", "round"] + FORMAT_COLUMNS
_BOUT_COLUMNS = _BASE_COLUMNS + [side + k for side in ("L_", "R_") for k in _KEEP_METRICS]
_FENCER_COLUMNS = list(dict.fromkeys(_BASE_COLUMNS + ["fencer", "opponent", "side", "score", "start_for", "start_against",
                                                    "end_for", "end_against", "result"] + _METRIC_COLUMNS))


def _score_text(left, right):
    return f"{int(left)}-{int(right)}" if pd.notna(left) and pd.notna(right) else "?"


def _build_bouts(man: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, frows = [], []
    data = assign_bout_ids(man)
    for field in ("year", "gender", "left_score", "right_score", "touch"):
        if field not in data:
            data[field] = None
    for bid, g in data.groupby("bout_id", sort=False):
        r0 = g.iloc[0]
        fmt = classify_bout(g)
        rec = reconstruct_sequence(g["left_score"].to_numpy(), g["right_score"].to_numpy(), g["touch"].to_numpy(), r0.weapon,
                                   start_left=fmt["start_left"], start_right=fmt["start_right"],
                                   end_left=fmt["end_left"], end_right=fmt["end_right"])
        seq, known = rec["seq"], rec["known"]
        if fmt["statistics_scope"] in ("unknown", "team_match"):
            seq, known = "", np.array([], bool)
        fl, fr = fmt["end_left"], fmt["end_right"]
        winner = r0.fotl_name if fmt["winner_side"] == "left" else r0.fotr_name if fmt["winner_side"] == "right" else None
        kwargs = dict(events=rec["events"], start_left=rec["anchor_left"], start_right=rec["anchor_right"], end_left=fl, end_right=fr,
                      start_known=rec["start_known"], sequence_complete=rec["sequence_complete"], path_complete=rec["path_complete"], statistics_scope=fmt["statistics_scope"],
                      is_complete=fmt["is_complete"], winner_side=fmt["winner_side"], target_score=fmt["target_score"])
        mL = fencer_bout_metrics(seq, known, "left", **kwargs)
        mR = fencer_bout_metrics(seq, known, "right", **kwargs)
        n = mL["n_touches"]
        base = dict(bout_id=bid, tournament_id=r0.tournament_id, year=integer(r0.year, 0, 9999),
                    gender=r0.gender if isinstance(r0.gender, str) else None, weapon=r0.weapon, left=r0.fotl_name, right=r0.fotr_name,
                    final_left=fl, final_right=fr, final_score=_score_text(fl, fr), winner=winner, n_touches=n,
                    n_clips=len(g), n_gaps=rec["n_gaps"], n_gap_touches=rec["n_gap_touches"], n_discarded_states=rec["n_discarded"],
                    n_invalid_scores=rec["n_invalid"], known_frac=mL["n_ordered_touches"] / n if pd.notna(n) and n > 0 else np.nan,
                    format=LEGACY_FORMATS[fmt["bout_format"]], complete=fmt["is_complete"], seq=seq,
                    known="".join("1" if k else "0" for k in known), events=rec["events"], n_double_events=rec["n_double_events"],
                    sequence_complete=rec["sequence_complete"], path_complete=rec["path_complete"], sequence_scope="observed_single_touches",
                    event_id=metadata_value(g, ("event_id",))[0], round=metadata_value(g, ("round", "round_id"))[0], **fmt)
        row = dict(base)
        for k in _KEEP_METRICS:
            row["L_" + k] = mL[k]; row["R_" + k] = mR[k]
        rows.append(row)
        for side, m, name, opp in (("left", mL, r0.fotl_name, r0.fotr_name), ("right", mR, r0.fotr_name, r0.fotl_name)):
            other = "right" if side == "left" else "left"
            fr_ = dict(base)
            fr_.update(fencer=name, opponent=opp, side=side, score=_score_text(m["touches_for"], m["touches_against"]),
                       start_for=fmt["start_" + side], start_against=fmt["start_" + other], end_for=fmt["end_" + side], end_against=fmt["end_" + other],
                       seq=seq if side == "left" else seq.translate(str.maketrans("LR", "RL")), result="G" if m["won"] else "P" if m["lost"] else "?")
            fr_.update(m)
            frows.append(fr_)
    bouts = pd.DataFrame(rows, columns=_BOUT_COLUMNS)
    fb = pd.DataFrame(frows, columns=_FENCER_COLUMNS)
    for field, value in _metric_defaults().items():
        fb[field] = fb[field].astype(bool if isinstance(value, bool) else float)
    return bouts, fb


def bouts_table(man: pd.DataFrame) -> pd.DataFrame:
    """Una fila por asalto: torneo, ano, genero, tiradores, marcador final, ganador, tocados, huecos, formato + metricas L_/R_."""
    return _cached(man, "bouts", lambda: _build_bouts(man))[0]


def fencer_bouts(man: pd.DataFrame) -> pd.DataFrame:
    """Una fila por (asalto, tirador) con todas las metricas desde la perspectiva del tirador (seq en 'yo'=L)."""
    return _cached(man, "bouts", lambda: _build_bouts(man))[1]


# --------------------------------------------------------------------------------------------- agregacion
def _rate(num, den):
    num, den = float(num), float(den)
    return num / den if den > 0 else np.nan


def aggregate(fb: pd.DataFrame) -> dict:
    """Agrega las filas (asalto x tirador) de UN tirador en un diccionario de metricas."""
    fb = fb.copy()
    for field, default in _metric_defaults().items():
        if field not in fb:
            fb[field] = pd.Series(default, index=fb.index, dtype=bool if isinstance(default, bool) else float)
    if "result" not in fb:
        fb["result"] = "?"
    s = fb.sum(numeric_only=True)
    n_dec = int(fb.outcome_known.sum())
    def maximum(field):
        values = fb[field].dropna()
        return int(values.max()) if len(values) else np.nan
    a = dict(
        n_bouts=int(len(fb)), n_bouts_decided=n_dec, bouts_won=int(fb.won.sum()), bouts_lost=int(fb.lost.sum()),
        bout_win_pct=_rate(fb.won.sum(), n_dec),
        touches=int(s.n_touches), touches_for=int(s.touches_for), touches_against=int(s.touches_against),
        touch_win_pct=_rate(s.touches_for, s.n_touches),
        mean_margin=float(fb.loc[fb.outcome_known, "final_diff"].mean()),
        comebacks=int(fb.comeback.sum()), collapses=int(fb.collapse.sum()),
        comeback_rate=_rate(fb.comeback.sum(), fb.trailed3.sum()), collapse_rate=_rate(fb.collapse.sum(), fb.led3.sum()),
        bouts_trailed3=int(fb.trailed3.sum()), bouts_led3=int(fb.led3.sum()),
        max_deficit_overcome=maximum("max_deficit_overcome"), max_lead_lost=maximum("max_lead_lost"),
        win_pct_behind_mid=_rate(fb.won[fb.behind_mid & (fb.result != "?")].sum(), (fb.behind_mid & (fb.result != "?")).sum()),
        win_pct_ahead_mid=_rate(fb.won[fb.ahead_mid & (fb.result != "?")].sum(), (fb.ahead_mid & (fb.result != "?")).sum()),
        n_behind_mid=int((fb.behind_mid & (fb.result != "?")).sum()), n_ahead_mid=int((fb.ahead_mid & (fb.result != "?")).sum()),
        streak_own_max=maximum("streak_own_max"), streak_own_max_mean=float(fb.streak_own_max.mean()),
        streak_own_mean=_rate((fb.streak_own_mean * fb.n_runs_own).sum(), fb.n_runs_own.sum()),
        streak_opp_max=maximum("streak_opp_max"), streak_opp_max_mean=float(fb.streak_opp_max.mean()),
        streak_opp_mean=_rate((fb.streak_opp_mean * fb.n_runs_opp).sum(), fb.n_runs_opp.sum()),
        hot_share=_rate(s.hot_for, s.hot_for + s.hot_against), hot_n=int(s.hot_for + s.hot_against),
        press_share=_rate(s.press_for, s.press_for + s.press_against), press_n=int(s.press_for + s.press_against),
        first_scorer_pct=float(fb.first_scorer.dropna().astype(float).mean()) if fb.first_scorer.notna().any() else np.nan,
        last_scorer_pct=float(fb.last_scorer.dropna().astype(float).mean()) if fb.last_scorer.notna().any() else np.nan,
        start_share=_rate(s.start5_for, s.start5_n), close_share=_rate(s.close5_for, s.close5_n),
        third1_share=_rate(s.t1_for, s.t1_n), third2_share=_rate(s.t2_for, s.t2_n), third3_share=_rate(s.t3_for, s.t3_n),
        p_after_score=_rate(s.as_num, s.as_den), p_after_concede=_rate(s.ac_num, s.ac_den),
        p_after_2conceded=_rate(s.a2c_num, s.a2c_den), p_leading=_rate(s.lead_num, s.lead_den),
        p_trailing=_rate(s.trail_num, s.trail_den), p_tied=_rate(s.tie_num, s.tie_den),
        n_after_score=int(s.as_den), n_after_concede=int(s.ac_den), n_after_2conceded=int(s.a2c_den),
        n_leading=int(s.lead_den), n_trailing=int(s.trail_den), n_tied=int(s.tie_den),
        n_bouts_touches=int(fb.n_touches.notna().sum()), n_bouts_unknown_touches=int(fb.n_touches.isna().sum()),
        n_bouts_ordered=int((fb.n_ordered_touches > 0).sum()), n_ordered_touches=int(s.n_ordered_touches),
        n_bouts_path=int(fb.path_metrics_known.sum()), n_bouts_comeback_eligible=int(fb.comeback_eligible.sum()),
        n_bouts_phase=int(fb.phase_metrics_known.sum()), n_bouts_clutch=int(fb.clutch_eligible.sum()),
        n_bouts_start=int((fb.start5_n > 0).sum()), n_bouts_close=int((fb.close5_n > 0).sum()),
        first_scorer_n=int(fb.first_scorer.notna().sum()), last_scorer_n=int(fb.last_scorer.notna().sum()),
        start_n=int(s.start5_n), close_n=int(s.close5_n), third1_n=int(s.t1_n), third2_n=int(s.t2_n), third3_n=int(s.t3_n),
        n_runs_own=int(s.n_runs_own), n_runs_opp=int(s.n_runs_opp),
    )
    scopes = fb.get("statistics_scope", pd.Series("unknown", index=fb.index)).value_counts()
    a["statistics_scopes"] = {str(k): int(v) for k, v in scopes.items()}
    # lifts: probabilidad condicional menos su propia media de tocados (aisla el momentum del nivel del tirador)
    for k in ("after_score", "after_concede", "after_2conceded", "leading", "trailing"):
        a[f"lift_{k}"] = a[f"p_{k}"] - a["touch_win_pct"] if not math.isnan(a[f"p_{k}"]) else np.nan
    a["momentum_delta"] = (a["p_after_score"] - a["p_after_concede"]) if not (math.isnan(a["p_after_score"]) or math.isnan(a["p_after_concede"])) else np.nan
    return a


def population_stats(man: pd.DataFrame, min_touches: int = 100) -> pd.DataFrame:
    """Fila por tirador (>= min_touches tocados) con las metricas de `aggregate`; sirve para percentiles."""
    def build():
        fb = fencer_bouts(man)
        rows = []
        for name, g in fb.groupby("fencer", sort=False):
            if g.n_touches.sum() < min_touches:
                continue
            a = aggregate(g); a["fencer"] = name
            rows.append(a)
        return pd.DataFrame(rows, columns=["fencer"] + list(aggregate(fb.iloc[:0]))).set_index("fencer")
    return _cached(man, f"pop{min_touches}", build)


def population_baseline(man: pd.DataFrame) -> dict:
    """Metricas de TODA la poblacion (todas las filas asalto x tirador agregadas)."""
    return _cached(man, "baseline", lambda: aggregate(fencer_bouts(man)))


# metricas con percentil: (clave, etiqueta, mayor_es_mejor)
PCT_METRICS = [
    ("touch_win_pct", "% tocados ganados", True), ("bout_win_pct", "% asaltos ganados", True),
    ("p_after_score", "P(marca | acaba de marcar)", True), ("p_after_concede", "P(marca | acaba de recibir)", True),
    ("p_after_2conceded", "P(marca | 2 recibidos seguidos) = corte de rachas", True),
    ("p_leading", "P(marca | va por delante)", True), ("p_trailing", "P(marca | va por detras)", True),
    ("lift_after_concede", "resiliencia: P(marca | recibio) - su media", True),
    ("lift_after_2conceded", "corte de rachas: P(marca | 2 recibidos) - su media", True),
    ("lift_after_score", "rachosidad: P(marca | marco) - su media", True),
    ("streak_own_mean", "racha propia media", True), ("streak_own_max_mean", "racha propia max media/asalto", True),
    ("streak_opp_mean", "racha concedida media", False), ("streak_opp_max_mean", "racha concedida max media/asalto", False),
    ("hot_share", "% tocados en momentos calientes", True), ("press_share", "% tocados bajo presion (dif<=1, cerca del objetivo)", True),
    ("start_share", "% tocados en el arranque (5 primeros)", True), ("close_share", "% tocados en el cierre (5 ultimos)", True),
    ("third1_share", "% tocados 1er tercio", True), ("third2_share", "% tocados 2o tercio", True), ("third3_share", "% tocados 3er tercio", True),
    ("comeback_rate", "tasa de remontada (perdia por >=3)", True), ("collapse_rate", "tasa de derrumbe (ganaba por >=3)", False),
    ("win_pct_behind_mid", "% victorias yendo por detras a mitad", True), ("win_pct_ahead_mid", "% victorias yendo por delante a mitad", True),
    ("first_scorer_pct", "% asaltos marcando primero", True), ("last_scorer_pct", "% asaltos marcando el ultimo", True),
    ("mean_margin", "margen medio final", True),
]


def _percentiles(a: dict, pop: pd.DataFrame) -> dict:
    out = {}
    for k, _, _ in PCT_METRICS:
        v = a.get(k, np.nan)
        if k in pop.columns and v is not None and not (isinstance(v, float) and math.isnan(v)):
            col = pop[k].dropna().to_numpy()
            if len(col):
                out[k] = float(100.0 * ((col < v).sum() + 0.5 * (col == v).sum()) / len(col))
    return out


# --------------------------------------------------------------------------------------------- momentum / permutacion
def permutation_test(fb: pd.DataFrame, n_perm: int = 300, seed: int = 0) -> dict:
    """H0: el orden de los tocados dentro de cada asalto es aleatorio (se barajan las cadenas conocidas de cada asalto).
    Estadistico: nº de pares consecutivos 'yo-yo' (repeticiones propias) sumado sobre asaltos. p = P(perm >= observado)."""
    rng = np.random.default_rng(seed)
    seqs, n_bouts = [], 0
    for s, k in zip(fb.seq, fb.known):
        arr = np.frombuffer(s.encode(), dtype="S1") == b"L"
        kn = np.frombuffer(k.encode(), dtype="S1") == b"1"
        # segmentos maximos de orden conocido (>= 3 tocados): se barajan por separado, conservando su composicion
        idx = np.flatnonzero(np.diff(np.concatenate([[0], kn.astype(int), [0]])))
        segs = [arr[a:b] for a, b in zip(idx[::2], idx[1::2]) if b - a >= 3]
        if segs:
            n_bouts += 1; seqs.extend(segs)
    if not seqs:
        return dict(n_bouts=0)
    def stat(arrs):
        return sum(int((a[1:] & a[:-1]).sum()) for a in arrs)
    obs = stat(seqs)
    exp = sum(a.sum() * (a.sum() - 1) / len(a) for a in seqs)  # esperanza exacta bajo permutacion
    perms = np.empty(n_perm)
    for i in range(n_perm):
        perms[i] = stat([rng.permutation(a) for a in seqs])
    sd = perms.std()
    return dict(n_bouts=n_bouts, n_segments=len(seqs), n_touches=int(sum(len(a) for a in seqs)), observed=obs, expected=float(exp),
                perm_mean=float(perms.mean()), perm_sd=float(sd),
                z=float((obs - perms.mean()) / sd) if sd > 0 else np.nan,
                p_value=float(((perms >= obs).sum() + 1) / (n_perm + 1)), n_perm=n_perm)


# --------------------------------------------------------------------------------------------- perfil
def resolve_name(man: pd.DataFrame, query: str) -> str:
    names = _cached(man, "names", lambda: sorted(set(pd.concat([man.fotl_name, man.fotr_name]).dropna().astype(str))))
    if query in names:
        return query
    q = norm_name(query)
    hits = [n for n in names if norm_name(n) == q] or [n for n in names if all(t in norm_name(n) for t in q.split())]
    if not hits:
        raise KeyError(f"tirador no encontrado: {query!r}")
    if len(hits) > 1:
        cnt = pd.concat([man.fotl_name, man.fotr_name]).value_counts()
        hits.sort(key=lambda n: -int(cnt.get(n, 0)))
    return hits[0]


def _group_table(fb: pd.DataFrame, by: str) -> list[dict]:
    rows = []
    for k, g in fb.groupby(by, dropna=False, sort=True):
        n_dec = int((g.result != "?").sum())
        rows.append({by: (None if (isinstance(k, float) and math.isnan(k)) else k), "bouts": int(len(g)),
                     "won": int(g.won.sum()), "lost": int(g.lost.sum()), "bouts_decided": n_dec,
                     "bouts_with_touches": int(g.n_touches.notna().sum()), "bout_win_pct": _rate(g.won.sum(), n_dec),
                     "touches": int(g.n_touches.sum()), "touches_for": int(g.touches_for.sum()),
                     "touch_win_pct": _rate(g.touches_for.sum(), g.n_touches.sum())})
    return rows


def fencer_profile(man: pd.DataFrame, name: str, min_touches_pop: int = 100, n_perm: int = 300) -> dict:
    """Perfil completo de un tirador (dict serializable a JSON)."""
    t0 = time.time()
    name = resolve_name(man, name)
    fb_all = fencer_bouts(man)
    fb = fb_all[fb_all.fencer == name]
    if len(fb) == 0:
        raise KeyError(name)
    a = aggregate(fb)
    pop = population_stats(man, min_touches_pop)
    base = population_baseline(man)
    # h2h
    h2h = []
    for opp, g in fb.groupby("opponent"):
        h2h.append(dict(opponent=opp, bouts=int(len(g)), won=int(g.won.sum()), lost=int(g.lost.sum()),
                        touches_for=int(g.touches_for.sum()), touches_against=int(g.touches_against.sum()),
                        touch_win_pct=_rate(g.touches_for.sum(), g.n_touches.sum()),
                        scores=", ".join(f"{r.tournament_id}: {r.score} ({r.result})" for r in g.itertuples())))
    h2h.sort(key=lambda d: (-d["bouts"], -d["touches_for"]))
    # tendencia: % tocados por ano y pendiente ponderada
    by_year = _group_table(fb, "year")
    yrs = [(r["year"], r["touch_win_pct"], r["touches"]) for r in by_year if r["year"] is not None and r["touches"] > 0]
    slope = np.nan
    if len(yrs) >= 2:
        x = np.array([y for y, _, _ in yrs], float); y_ = np.array([p for _, p, _ in yrs]); w = np.array([n for _, _, n in yrs], float)
        xm, ym = np.average(x, weights=w), np.average(y_, weights=w)
        den = np.sum(w * (x - xm) ** 2)
        slope = float(np.sum(w * (x - xm) * (y_ - ym)) / den) if den > 0 else np.nan
    # ultimos 5 asaltos (orden por ano+torneo) vs resto
    fb_sorted = fb.sort_values(["year", "tournament_id"])
    recent = fb_sorted.tail(5)
    comebacks = fb[fb.comeback][["tournament_id", "opponent", "score", "min_diff", "side"]].to_dict("records")
    collapses = fb[fb.collapse][["tournament_id", "opponent", "score", "max_diff", "side"]].to_dict("records")
    prof = dict(
        name=name, generated_at=time.strftime("%Y-%m-%d %H:%M"), summary=a, schema_version=2,
        evidence_notes=["Formato y resultado desconocidos no se deducen de quien va por delante.",
                        "seq contiene solo tocados individuales observables; events conserva huecos y dobles simultaneos.",
                        "Los grupos pair_only no identifican necesariamente un unico asalto.",
                        "format_confidence expresa tipo de evidencia, no probabilidad calibrada."],
        percentiles=_percentiles(a, pop), population_size=int(len(pop)), population_baseline=base,
        by_year=by_year, by_tournament=_group_table(fb, "tournament_id"), by_side=_group_table(fb, "side"),
        by_gender=_group_table(fb, "gender"), by_format=_group_table(fb, "format"),
        by_bout_format=_group_table(fb, "bout_format"), by_statistics_scope=_group_table(fb, "statistics_scope"),
        h2h=h2h, comebacks=comebacks, collapses=collapses,
        trend=dict(slope_touch_pct_per_year=slope, recent5_touch_win_pct=_rate(recent.touches_for.sum(), recent.n_touches.sum()),
                   recent5_bouts=recent[["tournament_id", "opponent", "score", "result"]].to_dict("records")),
        momentum=dict(
            p_after_score=a["p_after_score"], p_after_concede=a["p_after_concede"], p_after_2conceded=a["p_after_2conceded"],
            p_leading=a["p_leading"], p_trailing=a["p_trailing"], p_tied=a["p_tied"],
            pop_p_after_score=base["p_after_score"], pop_p_after_concede=base["p_after_concede"],
            pop_p_after_2conceded=base["p_after_2conceded"], pop_p_leading=base["p_leading"], pop_p_trailing=base["p_trailing"],
            streak_own_mean=a["streak_own_mean"], streak_own_max=a["streak_own_max"], streak_opp_mean=a["streak_opp_mean"],
            streak_opp_max=a["streak_opp_max"], win_pct_behind_mid=a["win_pct_behind_mid"], win_pct_ahead_mid=a["win_pct_ahead_mid"],
            permutation=permutation_test(fb, n_perm=n_perm)),
        bouts=fb_sorted[["tournament_id", "year", "opponent", "side", "score", "final_diff", "result", "n_touches", "n_gaps", "known",
                         "max_deficit_overcome", "max_lead_lost", "streak_own_max", "hot_for", "hot_against",
                         "first_scorer", "last_scorer", "comeback", "collapse", "seq", "events", "format", "complete",
                         "sequence_complete", "path_complete", "sequence_scope", "outcome_known", "comeback_eligible", "path_metrics_known",
                         "phase_metrics_known"] + FORMAT_COLUMNS].to_dict("records"),
        elapsed_s=round(time.time() - t0, 3),
    )
    return prof


def compare(man: pd.DataFrame, a: str, b: str) -> dict:
    pa, pb = fencer_profile(man, a), fencer_profile(man, b)
    rows = []
    for k, label, hib in PCT_METRICS:
        va, vb = pa["summary"].get(k), pb["summary"].get(k)
        rows.append(dict(metric=k, label=label, a=va, b=vb, pct_a=pa["percentiles"].get(k), pct_b=pb["percentiles"].get(k),
                         edge=(pa["name"] if ((va > vb) == hib) else pb["name"]) if (va is not None and vb is not None and not (math.isnan(va) or math.isnan(vb)) and va != vb) else None))
    h2h = [h for h in pa["h2h"] if h["opponent"] == pb["name"]]
    return dict(a=pa["name"], b=pb["name"], table=rows, h2h=h2h[0] if h2h else None)


def top_lists(man: pd.DataFrame, min_touches: int = 200, k: int = 10) -> dict[str, pd.DataFrame]:
    pop = population_stats(man, min_touches)
    out = {}
    for key, label, hib in PCT_METRICS:
        if key in pop.columns:
            s = pop[key].dropna().sort_values(ascending=not hib).head(k)
            out[key] = pd.DataFrame({"fencer": s.index, label: s.values, "touches": pop.loc[s.index, "touches"].values})
    out["most_touches"] = pop.sort_values("touches", ascending=False).head(k)[["touches", "touch_win_pct", "bout_win_pct"]].reset_index()
    return out


# --------------------------------------------------------------------------------------------- salida
def _f(x, pct=True, nd=1):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/d"
    return f"{100 * x:.{nd}f}%" if pct else f"{x:.{nd + 1}f}"


def _delta_text(value):
    return "n/d" if value is None or pd.isna(value) else f"{100 * value:+.1f} pts"


def profile_markdown(profile: dict) -> str:
    a, p, b = profile["summary"], profile["percentiles"], profile["population_baseline"]
    L = [f"# {profile['name']} — perfil (florete)", "",
         f"Datos: {a['touches']} puntos atribuibles en {a['n_bouts']} grupos candidatos ({a['bouts_won']} G / {a['bouts_lost']} P, "
         f"{a['n_bouts'] - a['n_bouts_decided']} sin resultado suficiente). Percentiles sobre {profile['population_size']} tiradores.", "",
         f"Cobertura: puntos en {a.get('n_bouts_touches', 0)} grupos; trayectoria desde inicio en {a.get('n_bouts_path', 0)}; "
         f"remontadas evaluables en {a.get('n_bouts_comeback_eligible', 0)}; arranque n={a.get('start_n', 0)}, cierre n={a.get('close_n', 0)} puntos. "
         "n/d significa evidencia insuficiente, no cero. Los relevos sin inicio conocido y los encuentros completos por equipos no aportan puntos individuales.", "",
         "## Resumen",
         f"- % tocados ganados: **{_f(a['touch_win_pct'])}** (pobl. {_f(b['touch_win_pct'])}; percentil {_f(p.get('touch_win_pct'), False, 0)})",
         f"- % asaltos ganados: **{_f(a['bout_win_pct'])}** ; margen medio {_f(a['mean_margin'], False)}",
         f"- Remontadas (perdia por >=3 y gano): {a['comebacks']} de {a['bouts_trailed3']} ({_f(a['comeback_rate'])}); "
         f"derrumbes (ganaba por >=3 y perdio): {a['collapses']} de {a['bouts_led3']} ({_f(a['collapse_rate'])})",
         f"- Mayor desventaja remontada: {_f(a['max_deficit_overcome'], False, 0)} ; mayor ventaja perdida: {_f(a['max_lead_lost'], False, 0)}",
         f"- Victorias yendo por detras a mitad de asalto: {_f(a['win_pct_behind_mid'])} (n={a['n_behind_mid']}) ; por delante: {_f(a['win_pct_ahead_mid'])} (n={a['n_ahead_mid']})",
         f"- Presion (dif<=1 cerca del objetivo conocido): {_f(a['press_share'])} de {a['press_n']} puntos ; momentos calientes: {_f(a['hot_share'])} de {a['hot_n']}",
         f"- Arranque (5 primeros) {_f(a['start_share'])} vs cierre (5 ultimos) {_f(a['close_share'])} ; tercios: "
         f"{_f(a['third1_share'])} / {_f(a['third2_share'])} / {_f(a['third3_share'])}",
         f"- Marca primero en {_f(a['first_scorer_pct'])} de los asaltos; marca el ultimo en {_f(a['last_scorer_pct'])}", "",
         "## Momentum (secuencia de tocados)",
         f"| condicion | tirador | poblacion | tirador - su media ({_f(a['touch_win_pct'])}) |", "|---|---|---|---|",
         f"| P(marca el siguiente) tras marcar | {_f(a['p_after_score'])} (n={a['n_after_score']}) | {_f(b['p_after_score'])} | {_delta_text(a['lift_after_score'])} (pobl. {_delta_text(b['lift_after_score'])}) |",
         f"| ... tras recibir | {_f(a['p_after_concede'])} (n={a['n_after_concede']}) | {_f(b['p_after_concede'])} | {_delta_text(a['lift_after_concede'])} (pobl. {_delta_text(b['lift_after_concede'])}) |",
         f"| ... tras 2 recibidos seguidos (corte de racha) | {_f(a['p_after_2conceded'])} (n={a['n_after_2conceded']}) | {_f(b['p_after_2conceded'])} | {_delta_text(a['lift_after_2conceded'])} (pobl. {_delta_text(b['lift_after_2conceded'])}) |",
         f"| ... yendo por delante | {_f(a['p_leading'])} (n={a['n_leading']}) | {_f(b['p_leading'])} | {_delta_text(a['lift_leading'])} |",
         f"| ... yendo por detras | {_f(a['p_trailing'])} (n={a['n_trailing']}) | {_f(b['p_trailing'])} | {_delta_text(a['lift_trailing'])} |",
         f"| ... empatado | {_f(a['p_tied'])} (n={a['n_tied']}) | {_f(b['p_tied'])} | |", "",
         f"- Rachas propias: media {_f(a['streak_own_mean'], False)} (pobl. {_f(b['streak_own_mean'], False)}), maxima {_f(a['streak_own_max'], False, 0)}; "
         f"rachas concedidas: media {_f(a['streak_opp_mean'], False)} (pobl. {_f(b['streak_opp_mean'], False)}), maxima {_f(a['streak_opp_max'], False, 0)}"]
    pm = profile["momentum"]["permutation"]
    if pm.get("n_bouts"):
        L.append(f"- Test de permutacion (¿sus rachas superan el azar?): pares 'marca-marca' observados {pm['observed']} vs esperados "
                 f"{pm['expected']:.1f} (z={pm['z']:+.2f}, p={pm['p_value']:.3f}, {pm['n_bouts']} grupos con segmentos de orden conocido, {pm['n_perm']} permutaciones)"
                 + (" → **rachas por encima del azar**" if pm["p_value"] < 0.05 else " → compatible con el azar"))
    # fuertes / debiles
    strong = [(lab + ('' if hib else ' [menos es mejor]'), p[k], a[k]) for k, lab, hib in PCT_METRICS if k in p and (p[k] >= 75 if hib else p[k] <= 25)]
    weak = [(lab + ('' if hib else ' [menos es mejor]'), p[k], a[k]) for k, lab, hib in PCT_METRICS if k in p and (p[k] <= 25 if hib else p[k] >= 75)]
    L += ["", "## Puntos fuertes (percentil >= 75 entre tiradores comparables)"]
    L += [f"- {lab}: {_f(v, pct=not lab.startswith('racha') and lab != 'margen medio final')} (percentil {pc:.0f})" for lab, pc, v in strong] or ["- (ninguno destacado)"]
    L += ["", "## Puntos debiles (percentil <= 25)"]
    L += [f"- {lab}: {_f(v, pct=not lab.startswith('racha') and lab != 'margen medio final')} (percentil {pc:.0f})" for lab, pc, v in weak] or ["- (ninguno destacado)"]
    L += ["", "## Tendencia", f"- Pendiente del % de tocados ganados por ano: {_delta_text(profile['trend']['slope_touch_pct_per_year'])} por año; "
          f"ultimos 5 asaltos: {_f(profile['trend']['recent5_touch_win_pct'])} de tocados", "", "| ano | asaltos | G | P | % asaltos | tocados | % tocados |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r['year']} | {r['bouts']} | {r['won']} | {r['lost']} | {_f(r['bout_win_pct'])} | {r['touches']} | {_f(r['touch_win_pct'])} |" for r in profile["by_year"]]
    L += ["", "## Lado del arbitro / genero / formato"]
    L += [f"- Lado {r['side']}: {r['bouts']} asaltos, {_f(r['bout_win_pct'])} asaltos, {_f(r['touch_win_pct'])} tocados" for r in profile["by_side"]]
    L += [f"- Genero {r['gender']}: {r['bouts']} asaltos, {_f(r['touch_win_pct'])} tocados" for r in profile["by_gender"]]
    L += [f"- Formato {r['format']}: {r['bouts']} asaltos, {_f(r['touch_win_pct'])} tocados" for r in profile["by_format"]]
    L += ["", "## Rivales mas frecuentes (h2h)", "| rival | asaltos | G | P | tocados F-C | % tocados | marcadores |", "|---|---|---|---|---|---|---|"]
    L += [f"| {h['opponent']} | {h['bouts']} | {h['won']} | {h['lost']} | {h['touches_for']}-{h['touches_against']} | {_f(h['touch_win_pct'])} | {h['scores']} |" for h in profile["h2h"][:12]]
    if profile["comebacks"]:
        L += ["", "## Remontadas", *[f"- {c['tournament_id']} vs {c['opponent']}: {c['score']} (llego a perder por {-c['min_diff']})" for c in profile["comebacks"]]]
    if profile["collapses"]:
        L += ["", "## Derrumbes", *[f"- {c['tournament_id']} vs {c['opponent']}: {c['score']} (llego a ganar por {c['max_diff']})" for c in profile["collapses"]]]
    L += ["", "## Torneos", "| torneo | asaltos | G | P | % tocados |", "|---|---|---|---|---|"]
    L += [f"| {r['tournament_id']} | {r['bouts']} | {r['won']} | {r['lost']} | {_f(r['touch_win_pct'])} |" for r in profile["by_tournament"]]
    L += ["", "_Nota: tarjetas (2a amarilla/roja) cuentan como punto del rival (no distinguibles sin video); no se rellena el orden de huecos. Los dobles de espada son eventos simultaneos y cortan las transiciones. Los grupos sin formato/inicio/resultado suficiente quedan fuera de las metricas que lo requieren._"]
    return "\n".join(L)


def plot_profile(profile, out_path: str | Path | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a, p, b, mo = profile["summary"], profile["percentiles"], profile["population_baseline"], profile["momentum"]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    fig.suptitle(f"{profile['name']} — {a['touches']} tocados, {a['n_bouts']} asaltos ({a['bouts_won']}G/{a['bouts_lost']}P)", fontsize=14)
    # 1 por ano
    ax = axes[0, 0]
    yrs = [r for r in profile["by_year"] if r["year"] is not None]
    ax.bar([str(r["year"]) for r in yrs], [100 * r["touch_win_pct"] for r in yrs], color="#1f77b4")
    for i, r in enumerate(yrs):
        ax.text(i, 100 * r["touch_win_pct"] + 0.5, f"{r['won']}G/{r['lost']}P\n{r['touches']} toc.", ha="center", fontsize=8)
    ax.axhline(50, color="grey", ls="--"); ax.set_ylim(30, 80); ax.set_title("% tocados ganados por ano"); ax.set_ylabel("%")
    # 2 momentum
    ax = axes[0, 1]
    keys = [("p_after_score", "tras\nmarcar"), ("p_after_concede", "tras\nrecibir"), ("p_after_2conceded", "tras 2\nrecibidos"),
            ("p_leading", "por\ndelante"), ("p_trailing", "por\ndetras"), ("p_tied", "empate")]
    x = np.arange(len(keys))
    ax.bar(x - 0.2, [100 * (mo.get(k) or np.nan) for k, _ in keys], 0.4, label=profile["name"], color="#d62728")
    ax.bar(x + 0.2, [100 * (b.get(k) or np.nan) for k, _ in keys], 0.4, label="poblacion", color="#7f7f7f")
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in keys], fontsize=8); ax.axhline(50, color="grey", ls="--")
    ax.set_ylim(30, 75); ax.set_title("P(marcar el siguiente | condicion)"); ax.legend(fontsize=8)
    # 3 fases
    ax = axes[0, 2]
    ph = [("start_share", "5 primeros"), ("third1_share", "1er tercio"), ("third2_share", "2o tercio"), ("third3_share", "3er tercio"),
          ("close_share", "5 ultimos"), ("press_share", "presion"), ("hot_share", "calientes")]
    vals = [100 * (a.get(k) if a.get(k) is not None else np.nan) for k, _ in ph]
    ax.bar([l for _, l in ph], vals, color=["#2ca02c" if v >= 50 else "#ff7f0e" for v in vals])
    ax.axhline(50, color="grey", ls="--"); ax.set_ylim(30, 80); ax.set_title("% tocados por fase del asalto"); ax.tick_params(axis="x", labelsize=8)
    # 4 margenes
    ax = axes[1, 0]
    margins = [r["final_diff"] for r in profile["bouts"]]
    ax.hist(margins, bins=np.arange(-15.5, 16.5, 1), color="#9467bd")
    ax.axvline(0, color="k"); ax.set_title("Distribucion del margen final (yo - rival)"); ax.set_xlabel("margen")
    # 5 h2h
    ax = axes[1, 1]
    hh = profile["h2h"][:10][::-1]
    ax.barh([f"{h['opponent']} ({h['won']}-{h['lost']})" for h in hh], [100 * h["touch_win_pct"] for h in hh], color="#17becf")
    ax.axvline(50, color="grey", ls="--"); ax.set_xlim(20, 80); ax.set_title("Rivales frecuentes: % tocados ganados"); ax.tick_params(axis="y", labelsize=8)
    # 6 percentiles
    ax = axes[1, 2]
    items = [(lab, p[k] if hib else 100 - p[k]) for k, lab, hib in PCT_METRICS if k in p]
    items = items[:16][::-1]
    ax.barh([l[:34] for l, _ in items], [v for _, v in items], color=["#2ca02c" if v >= 75 else ("#d62728" if v <= 25 else "#1f77b4") for _, v in items])
    ax.axvline(50, color="grey", ls="--"); ax.set_xlim(0, 100); ax.set_title("Percentil (100 = mejor) vs poblacion"); ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    if out_path:
        fig.savefig(out_path, dpi=110)
    return fig


def to_jsonable(o):
    if o is pd.NA or o is pd.NaT:
        return None
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.DataFrame):
        return to_jsonable(o.to_dict("records"))
    return o


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Perfil de tirador (florete)")
    ap.add_argument("names", nargs="*", default=["Lee Kiefer"])
    ap.add_argument("--out", default=str(Path(__file__).parent / "out"))
    ap.add_argument("--manifest", default=str(MANIFEST))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    man = load_manifest(args.manifest)
    t0 = time.time(); bt = bouts_table(man); print(f"bouts_table: {len(bt)} asaltos en {time.time() - t0:.2f} s")
    for nm in args.names:
        prof = fencer_profile(man, nm)
        slug = norm_name(prof["name"]).lower().replace(" ", "_")
        (out / f"{slug}.json").write_text(json.dumps(to_jsonable(prof), ensure_ascii=False, indent=1), encoding="utf-8")
        (out / f"{slug}.md").write_text(profile_markdown(prof), encoding="utf-8")
        plot_profile(prof, out / f"{slug}.png")
        print(f"{prof['name']}: perfil en {prof['elapsed_s']} s -> {out / slug}.*")
