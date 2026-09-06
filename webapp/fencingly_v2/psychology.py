"""psychology.py -- observaciones descriptivas de marcadores, no indices clinicos ni de mentalidad.

Reutiliza fencer_stats.fencer_bouts y sus eventos atomicos. Los dobles y huecos no se expanden en seq;
len(seq) no es el numero de puntos. events conserva los lados originales: se proyecta mediante side.
Resultados, remontadas y fases usan sus mascaras de evidencia y denominadores evaluables.

Los nombres legacy resiliencia/tilt/estabilidad sobreviven como claves de API, no como interpretaciones
psicologicas. clutch usa un objetivo conocido; p1414 se limita a individuales a 15 declarados.
Las correcciones de marcador son candidatas, no anulaciones arbitrales confirmadas.
Los percentiles son descriptivos de un estrato compatible de arma, genero, formato y alcance; no capacidad.

API: psych_profile(man, name) -> dict ; psych_markdown(profile) -> str ; plot_psych(profile, out_path) -> Figure ;
     population_psych(man) -> DataFrame (fila por tirador y estrato); touch_table(man) -> fila por evento y tirador.
     reporting_manifest(man), scope_frame(frame), scoped_profile(man, name) son adaptadores compartidos de reporting.
"""
from __future__ import annotations
import math, sys
import os
from pathlib import Path
import numpy as np
import pandas as pd

from . import fencer_stats as fs  # noqa: E402

_CACHE: dict = {}

from . import bout_formats as BF

SCOPE_COLUMNS = ["weapon", "gender", "bout_format", "statistics_scope"]


def scope_frame(frame):
    out = frame.copy()
    for col in SCOPE_COLUMNS:
        values = out[col] if col in out else pd.Series(None, index=out.index, dtype=object)
        out[col] = values.map(lambda v: str(v).strip() if BF.present(v) else "unknown")
        out[col] = out[col].replace({"n/d": "unknown", "nd": "unknown", "?": "unknown", "mixed": "unknown"})
    out["gender"] = out.gender.replace({"F": "female", "M": "male"})
    return out


def scope_mask(frame, scope):
    data = scope_frame(frame)
    return data[SCOPE_COLUMNS].eq(pd.Series(dict(zip(SCOPE_COLUMNS, scope)))).all(axis=1)


def reporting_manifest(man):
    out = man.copy()
    source = out.get("format_source", pd.Series(None, index=out.index, dtype=object)).fillna("").astype(str)
    canonical = out.get("bout_format", pd.Series(None, index=out.index, dtype=object)).isin(BF.FORMAT_ALIASES)
    legacy = source.str.contains("heuristic|fallback|score_max|tournaments", case=False, regex=True)
    if {"comp_type_es", "bout_to", "event_format"} <= set(out.columns):
        legacy |= ~canonical & ~source.str.startswith("metadata:")
    for col in ("bout_format", "format", "event_format", "event_type", "bout_to", "target_score", "touch_limit",
                "team_match_id", "relay_idx", "relay_index", "is_complete", "complete", "winner", "winner_side",
                "result", "result_winner", "result_status", "completion_reason", "end_reason"):
        if col in out and legacy.any():
            out[col] = out[col].astype(object).where(~legacy, None)
    if "status" in out:
        terminal = out.status.astype(str).str.lower().isin(["complete", "completed", "finished", "final", "partial", "in_progress", "ongoing", "incomplete"])
        out["status"] = out.status.astype(object).where(~(legacy & terminal), None)
    out["reporting_format_note"] = np.where(legacy, "legacy_format_inference_ignored", "input_metadata")
    for col in ("year", "gender", "touch", "clip_id", "phrase_idx", "left_score", "right_score"):
        if col not in out:
            out[col] = None
    return BF.assign_bout_ids(out)


def scoped_profile(man, name, min_touches_pop=100, n_perm=50):
    data = reporting_manifest(man)
    prof = fs.fencer_profile(data, name, min_touches_pop=min_touches_pop, n_perm=n_perm)
    fb = scope_frame(fs.fencer_bouts(data))
    own = fb[fb.fencer.eq(prof["name"])]
    groups = list(own.groupby(SCOPE_COLUMNS, sort=True, dropna=False))
    prof["by_scope"] = [{**dict(zip(SCOPE_COLUMNS, scope)), **fs.aggregate(g)} for scope, g in groups]
    prof["n_evaluable"] = int(own.outcome_known.sum())
    prof["scope_note"] = "Observaciones de muestra; puntos atribuibles y resultados evaluables no equivalen a clips ni a una carrera completa."
    if len(groups) == 1:
        scope, own = groups[0]
        ref = fb[scope_mask(fb, scope)]
        rows = [dict(fencer=nm, **fs.aggregate(g)) for nm, g in ref.groupby("fencer") if g.n_touches.sum() >= min_touches_pop]
        pop = pd.DataFrame(rows, columns=["fencer"] + list(fs.aggregate(ref.iloc[:0]))).set_index("fencer")
        prof["population_size"] = len(pop)
        prof["population_baseline"] = fs.aggregate(ref)
        prof["percentiles"] = fs._percentiles(prof["summary"], pop) if len(pop) >= 10 and "unknown" not in scope else {}
    else:
        prof["population_size"] = 0
        prof["population_baseline"] = fs.aggregate(fb.iloc[:0])
        prof["percentiles"] = {}
        prof["summary"] = dict(prof["summary"])
        for key, _, _ in fs.PCT_METRICS:
            prof["summary"][key] = np.nan
        prof["scope_note"] += " Alcances distintos: consultar by_scope; no se combinan sus tasas."
    prof["reference_scope"] = dict(zip(SCOPE_COLUMNS, groups[0][0])) if len(groups) == 1 else {c: "unknown" for c in SCOPE_COLUMNS}
    prof["momentum"] = dict(prof["momentum"])
    for key in ("p_after_score", "p_after_concede", "p_after_2conceded", "p_leading", "p_trailing", "p_tied"):
        if len(groups) != 1:
            prof["momentum"][key] = np.nan
        prof["momentum"]["pop_" + key] = prof["population_baseline"].get(key, np.nan)
    denominators = {"touch_win_pct": "touches", "bout_win_pct": "n_bouts_decided", "mean_margin": "n_bouts_decided",
                    "press_share": "press_n", "hot_share": "hot_n", "start_share": "start_n", "close_share": "close_n",
                    "comeback_rate": "bouts_trailed3", "collapse_rate": "bouts_led3", "first_scorer_pct": "first_scorer_n",
                    "last_scorer_pct": "last_scorer_n", "win_pct_behind_mid": "n_behind_mid", "win_pct_ahead_mid": "n_ahead_mid"}
    for key in ("after_score", "after_concede", "after_2conceded", "leading", "trailing", "tied"):
        denominators["p_" + key] = "n_" + key
        denominators["lift_" + key] = "n_" + key
    for i in (1, 2, 3):
        denominators[f"third{i}_share"] = f"third{i}_n"
    for key, _, _ in fs.PCT_METRICS:
        if key.startswith("streak"):
            denominators[key] = "n_bouts_path"
    prof["metric_denominators"] = {key: int(prof["summary"].get(col, 0)) for key, col in denominators.items()}
    prof["percentiles"] = {key: value for key, value in prof["percentiles"].items() if prof["metric_denominators"].get(key, 0) >= 5}
    for field in ("year", "tournament_id", "side", "gender", "format"):
        table = []
        by = list(dict.fromkeys([field] + SCOPE_COLUMNS))
        for values, group in own.groupby(by, dropna=False, sort=True):
            agg = fs.aggregate(group)
            row = {col: value if BF.present(value) else None for col, value in zip(by, values)}
            row.update(bouts=len(group), won=agg["bouts_won"], lost=agg["bouts_lost"], bouts_decided=agg["n_bouts_decided"],
                       bouts_with_touches=agg["n_bouts_touches"], bout_win_pct=agg["bout_win_pct"], touches=agg["touches"],
                       touches_for=agg["touches_for"], touch_win_pct=agg["touch_win_pct"], n_evaluable=agg["n_bouts_decided"])
            row["label"] = str(row[field]) if row[field] is not None else "unknown"
            if len(groups) > 1:
                row["label"] += " / " + " / ".join(str(row[col]) for col in SCOPE_COLUMNS)
            table.append(row)
        prof["by_" + ("tournament" if field == "tournament_id" else field)] = table
    prof["h2h"] = []
    for values, group in own.groupby(["opponent"] + SCOPE_COLUMNS, dropna=False, sort=True):
        agg = fs.aggregate(group)
        prof["h2h"].append(dict(opponent=values[0], **dict(zip(SCOPE_COLUMNS, values[1:])), bouts=len(group),
                               won=agg["bouts_won"], lost=agg["bouts_lost"], n_evaluable=agg["n_bouts_decided"],
                               touches_for=agg["touches_for"], touches_against=agg["touches_against"], touch_win_pct=agg["touch_win_pct"],
                               scores=", ".join(f"{r.tournament_id}: {r.score} ({r.result})" for r in group.itertuples())))
    prof["h2h"].sort(key=lambda row: (-row["bouts"], -row["touches_for"]))
    return prof


def _rate(num, den):
    return float(num) / float(den) if pd.notna(num) and pd.notna(den) and den > 0 else np.nan


# --------------------------------------------------------------------------------------------- tabla de tocados
def touch_table(man: pd.DataFrame) -> pd.DataFrame:
    """Una fila por evento atomico y tirador, con marcador ANTES y extremos originales.
    own/known se refieren a eventos simples; own_points/opp_points incluyen dobles confirmados.
    Los huecos y dobles interrumpen la adyacencia: no se reconstruye una trayectoria desde seq."""
    key = fs._key(man, "reporting_touch_table")
    if key in _CACHE:
        return _CACHE[key]
    fb = scope_frame(fs.fencer_bouts(reporting_manifest(man)))
    columns = ["fencer", "opponent", "bout_id", "tournament_id", "year", "side", "i", "n", "own", "known",
               "my_before", "op_before", "diff_before", "opp_run_before", "own_run_before", "won", "complete", "format",
               "prev_known", "kind", "own_points", "opp_points", "left_score", "right_score", "target_score",
               "outcome_known", "comeback_eligible", "phase_metrics_known", "sequence_complete", "path_metrics_known"] + SCOPE_COLUMNS
    rows = []
    for r in fb.itertuples(index=False):
        if r.statistics_scope not in ("individual", "relay", "observed_segment"):
            continue
        me, other = ("left", "right") if r.side == "left" else ("right", "left")
        ro = rw = 0
        previous = False
        for i, event in enumerate(r.events):
            single = event["kind"] == "single"
            known_points = event["kind"] in ("single", "double")
            own = bool(event[me + "_delta"]) if single else np.nan
            row = {c: getattr(r, c) for c in SCOPE_COLUMNS + ["fencer", "opponent", "bout_id", "tournament_id", "year", "side",
                   "won", "complete", "format", "target_score", "outcome_known", "comeback_eligible", "phase_metrics_known",
                   "sequence_complete", "path_metrics_known"]}
            row.update(i=i, n=len(r.events), own=own, known=single, kind=event["kind"],
                       my_before=event["start_" + me], op_before=event["start_" + other],
                       diff_before=event["start_" + me] - event["start_" + other],
                       left_score=event["end_left"], right_score=event["end_right"],
                       own_points=event[me + "_delta"] if known_points else np.nan,
                       opp_points=event[other + "_delta"] if known_points else np.nan,
                       opp_run_before=ro if single else 0, own_run_before=rw if single else 0, prev_known=bool(single and previous))
            rows.append(row)
            if not single:
                ro = rw = 0
            elif own:
                rw += 1; ro = 0
            else:
                ro += 1; rw = 0
            previous = single
    tt = pd.DataFrame(rows, columns=columns)
    # el tocado anterior tiene orden conocido -> las rachas 'before' son fiables
    for col in ("known", "prev_known", "won", "complete", "outcome_known", "comeback_eligible", "phase_metrics_known", "sequence_complete", "path_metrics_known"):
        tt[col] = tt[col].astype(bool)
    for col in ("own", "own_points", "opp_points", "my_before", "op_before", "diff_before", "target_score", "opp_run_before", "own_run_before"):
        tt[col] = pd.to_numeric(tt[col], errors="coerce")
    if len(_CACHE) >= 24:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = tt
    return tt


def annulments(man: pd.DataFrame) -> pd.DataFrame:
    """Candidatos de correccion: retroceso de un punto en clips con flag correction.
    No acredita video-arbitraje. next_own requiere anulacion y cronologia confirmadas explicitamente;
    en los demas casos es desconocido, no un fracaso del tirador."""
    key = fs._key(man, "reporting_annulments")
    if key in _CACHE:
        return _CACHE[key]
    m = reporting_manifest(man)
    m = m[m.bout_id.notna()].sort_values(["bout_id", "phrase_idx"])
    rows = []
    for bid, g in m.groupby("bout_id", sort=False):
        L = pd.to_numeric(g.left_score, errors="coerce").to_numpy(); R = pd.to_numeric(g.right_score, errors="coerce").to_numpy()
        fl = g.get("flag", pd.Series(None, index=g.index, dtype=object)).to_numpy(); tc = g.touch.to_numpy()
        for k in range(1, len(g)):
            if fl[k] != "correction":
                continue
            dl, dr = L[k] - L[k - 1], R[k] - R[k - 1]
            side = None
            if dl == -1 and dr in (0, 1):
                side = "left"
            elif dr == -1 and dl in (0, 1):
                side = "right"
            if side is None:
                continue
            # respuesta = el tocado del clip SIGUIENTE a la correccion (el clip de la correccion es la propia decision revisada)
            confirmed = BF.truth(g.iloc[k].get("annulment_confirmed")) is True and BF.truth(g.iloc[k].get("chronology_confirmed")) is True
            nxt = tc[k + 1] if confirmed and k + 1 < len(g) and fl[k + 1] == "ok" and tc[k + 1] in ("left", "right") else None
            name = g.fotl_name.iloc[0] if side == "left" else g.fotr_name.iloc[0]
            rows.append(dict(fencer=name, bout_id=bid, tournament_id=g.tournament_id.iloc[0], side=side,
                             confirmed=confirmed, source="correction_candidate", next_own=(nxt == side) if nxt is not None else np.nan))
    out = pd.DataFrame(rows, columns=["fencer", "bout_id", "tournament_id", "side", "next_own", "confirmed", "source"])
    if len(_CACHE) >= 24:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = out
    return out


# --------------------------------------------------------------------------------------------- metricas por tirador
def _runs_test(fb: pd.DataFrame) -> dict:
    """Test de rachas de Wald-Wolfowitz agregado sobre los asaltos sin huecos: Z < 0 = menos rachas de las esperadas
    (secuencias mas 'calientes'/agrupadas que el azar); Z > 0 = alternancia."""
    num = 0.0; var = 0.0; nb = 0
    for r in fb.itertuples(index=False):
        if not (BF.truth(getattr(r, "sequence_complete", None)) is True and BF.truth(getattr(r, "complete", None)) is True) or "0" in r.known or len(r.seq) < 6:
            continue
        s = r.seq; n1 = s.count("L"); n2 = s.count("R"); n = n1 + n2
        if n1 == 0 or n2 == 0:
            continue
        R = 1 + sum(1 for a, b in zip(s[:-1], s[1:]) if a != b)
        mu = 1 + 2 * n1 * n2 / n
        v = 2 * n1 * n2 * (2 * n1 * n2 - n) / (n * n * (n - 1))
        num += R - mu; var += v; nb += 1
    if nb == 0 or var <= 0:
        return dict(runs_z=np.nan, runs_p=np.nan, runs_n_bouts=nb)
    z = num / math.sqrt(var)
    from scipy.stats import norm
    return dict(runs_z=float(z), runs_p=float(2 * norm.sf(abs(z))), runs_n_bouts=nb)


def fencer_metrics(tt: pd.DataFrame, fb: pd.DataFrame, ann: pd.DataFrame | None = None, *, _grouped=False) -> dict:
    """Observaciones de UN tirador, con denominadores y estratos; no diagnosticos de mentalidad."""
    tt, fb = scope_frame(tt), scope_frame(fb)
    for col, default in fs._metric_defaults().items():
        if col not in fb:
            fb[col] = default
        if isinstance(default, bool):
            fb[col] = fb[col].map(lambda v: BF.truth(v) is True)
    for col, default in (("complete", False), ("sequence_complete", False), ("known", ""), ("seq", ""), ("bout_id", None), ("side", None), ("target_score", np.nan), ("tournament_id", None)):
        if col not in fb:
            fb[col] = default
    for col in ("complete", "sequence_complete"):
        fb[col] = fb[col].map(lambda v: BF.truth(v) is True)
    fb["won"] &= fb.outcome_known
    fb["lost"] &= fb.outcome_known
    for col in ("own", "own_points", "opp_points", "my_before", "op_before", "diff_before", "target_score", "opp_run_before", "own_run_before", "i"):
        if col not in tt:
            tt[col] = np.nan
    for col in ("known", "prev_known"):
        if col not in tt:
            tt[col] = False
        tt[col] = tt[col].map(lambda v: BF.truth(v) is True)
    if "kind" not in tt:
        tt["known"] = tt["prev_known"] = False
    d = {}
    aggregate = fs.aggregate(fb)
    d["n_touches"] = aggregate["touches"]; d["n_bouts"] = int(len(fb)); d["n_events"] = len(tt)
    points = tt.own_points.sum() + tt.opp_points.sum()
    share = _rate(tt.own_points.sum(), points); d["share"] = share; d["share_n"] = int(points)
    comp = fb[fb.outcome_known & fb.statistics_scope.eq("individual")]
    d["n_bouts_complete"] = int(fb.complete.sum()); d["n_evaluable"] = int(len(comp))
    d["win_rate"] = _rate(comp.won.sum(), len(comp))
    # clutch
    single = tt.known & tt.own.notna()
    target = pd.to_numeric(tt.target_score, errors="coerce")
    eligible = single & target.notna() & tt.bout_format.isin(["individual_5", "individual_15", "team_relay"])
    hi = np.maximum(tt.my_before, tt.op_before)
    m = eligible & (hi >= target - np.where(target > 5, 3, 1)) & (tt.diff_before.abs() <= 1)
    d["clutch_rate"] = _rate(tt.own[m].sum(), m.sum()); d["clutch_n"] = int(m.sum())
    m14 = single & tt.bout_format.eq("individual_15") & (tt.my_before == 14) & (tt.op_before == 14)
    d["p1414_rate"] = _rate(tt.own[m14].sum(), m14.sum()); d["p1414_n"] = int(m14.sum())
    matchpoint = eligible & tt.statistics_scope.eq("individual") & (tt.my_before == target - 1) & (tt.op_before == target - 1)
    d["matchpoint_rate"] = _rate(tt.own[matchpoint].sum(), matchpoint.sum()); d["matchpoint_n"] = int(matchpoint.sum())
    by1 = comp[comp.final_diff.abs() == 1]
    d["by1_win_rate"] = _rate(by1.won.sum(), len(by1)); d["by1_n"] = int(len(by1))
    # resiliencia
    ok = tt.prev_known & single
    for k in (2, 3):
        m = ok & (tt.opp_run_before >= k)
        d[f"after{k}_rate"] = _rate(tt.own[m].sum(), m.sum()); d[f"after{k}_n"] = int(m.sum())
    for k in (3, 4, 5):
        m = fb.comeback_eligible & fb.statistics_scope.eq("individual") & (fb.min_diff <= -k)
        d[f"comeback{k}_rate"] = _rate((fb.won & m).sum(), m.sum()); d[f"comeback{k}_n"] = int(m.sum())
    # cociente descriptivo: P(ganar | fue -3) / P(ganar); no ajusta por la fuerza del rival ni estima causalidad
    d["comeback3_rel"] = _rate(d["comeback3_rate"], d["win_rate"])
    # tilt: diferencia descriptiva de cuotas tras racha rival >= 2; no es una medida psicologica
    m = ok & (tt.opp_run_before >= 2)
    single_share = _rate(tt.own[single].sum(), single.sum())
    d["tilt_delta"] = float(_rate(tt.own[m].sum(), m.sum()) - single_share) if m.sum() else np.nan; d["tilt_n"] = int(m.sum())
    # cierre
    m = fb.comeback_eligible & fb.statistics_scope.eq("individual") & (fb.max_diff >= 3)
    d["close_lead3_rate"] = _rate((fb.won & m).sum(), m.sum()); d["close_lead3_n"] = int(m.sum())
    at14 = tt[single & tt.bout_format.eq("individual_15") & (tt.my_before == 14)]
    d["at14_share"] = _rate(at14.own.sum(), len(at14)); d["at14_n"] = int(len(at14))
    # tocados desde estar a uno del objetivo conocido, solo en asaltos ganados completos y ordenados
    w14 = fb[fb.won & fb.outcome_known & fb.phase_metrics_known & fb.statistics_scope.eq("individual")]
    t2c = []
    for r in w14.itertuples(index=False):
        touches = tt[tt.bout_id.eq(r.bout_id) & tt.side.eq(r.side) & single]
        closing = touches[touches.my_before == r.target_score - 1]
        if len(closing):
            t2c.append(int((touches.i >= closing.i.min()).sum()))  # eventos restantes desde estar a uno del objetivo
    d["touches_to_close_mean"] = float(np.mean(t2c)) if t2c else np.nan; d["touches_to_close_n"] = len(t2c)
    # arranque
    fsr = fb.first_scorer.dropna(); d["first_scorer_rate"] = _rate(fsr.sum(), len(fsr)); d["first_scorer_n"] = int(len(fsr))
    d["start5_share"] = _rate(fb.start5_for.sum(), fb.start5_n.sum()); d["start5_n"] = int(fb.start5_n.sum())
    # gestion de la ventaja (proxy sin reloj)
    m = single & (tt.diff_before >= 3)
    d["lead3_share"] = _rate(tt.own[m].sum(), m.sum()); d["lead3_n"] = int(m.sum())
    d["lead3_delta"] = float(d["lead3_share"] - single_share) if m.sum() else np.nan
    mt = single & (tt.diff_before <= -3)
    d["trail3_share"] = _rate(tt.own[mt].sum(), mt.sum()); d["trail3_n"] = int(mt.sum())
    # estabilidad
    g = comp[comp.n_touches > 0]
    d["bout_share_std"] = float((g.touches_for / g.n_touches).std(ddof=1)) if len(g) >= 3 else np.nan
    totals = fb.groupby("tournament_id")[["touches_for", "n_touches"]].sum(min_count=1)
    tshare = (totals.touches_for / totals.n_touches.where(totals.n_touches > 0)).dropna()
    d["tourn_share_std"] = float(tshare.std(ddof=1)) if len(tshare) >= 3 else np.nan; d["n_tournaments"] = int(len(tshare))
    # rachas
    paths = fb[fb.path_metrics_known]
    maximum = paths.streak_own_max.dropna()
    d["streak_mean"] = float(paths.streak_own_mean.mean()); d["streak_max"] = int(maximum.max()) if len(maximum) else np.nan
    ordered = fb[fb.sequence_complete & fb.complete]
    runs = [sum(1 for run in _own_runs(r.seq, r.known) if run >= 3) for r in ordered.itertuples(index=False)]
    d["streak_ge3_per_bout"] = float(np.mean(runs)) if runs else np.nan; d["streak_n"] = len(ordered)
    d.update(_runs_test(ordered))
    # video-arbitraje (anulaciones)
    if ann is not None and len(ann):
        a = ann.next_own.dropna()
        d["annul_n"] = int(len(ann)); d["annul_next_own_rate"] = _rate(a.sum(), len(a)); d["annul_next_n"] = int(len(a))
    else:
        d["annul_n"] = 0; d["annul_next_own_rate"] = np.nan; d["annul_next_n"] = 0
    d["n_comeback_evaluable"] = int(fb.comeback_eligible.sum()); d["n_phase_evaluable"] = int(fb.phase_metrics_known.sum())
    d["statistics_scopes"] = aggregate["statistics_scopes"]
    if not _grouped:
        groups = list(fb.groupby(SCOPE_COLUMNS, dropna=False, sort=True))
        d["by_scope"] = [{**dict(zip(SCOPE_COLUMNS, scope)), "metrics": fencer_metrics(tt[scope_mask(tt, scope)], g,
                          ann[ann.bout_id.isin(g.bout_id)] if ann is not None else None, _grouped=True)} for scope, g in groups]
        if len(groups) > 1:
            for key in METRICS:
                d[key] = np.nan
            d["matchpoint_rate"] = np.nan
    return d


def _own_runs(seq: str, known: str) -> list[int]:
    out, cur = [], 0
    for c, k in zip(seq, known):
        if c == "L" and k == "1":
            cur += 1
        else:
            if cur:
                out.append(cur)
            cur = 0
    if cur:
        out.append(cur)
    return out


# --------------------------------------------------------------------------------------------- poblacion / percentiles
# metrica -> (n_col, n_min, sentido: +1 mayor=mejor, -1 menor=mejor)
METRICS = {
    "clutch_rate": ("clutch_n", 15, +1), "p1414_rate": ("p1414_n", 3, +1), "by1_win_rate": ("by1_n", 3, +1),
    "after2_rate": ("after2_n", 20, +1), "after3_rate": ("after3_n", 10, +1),
    "comeback3_rate": ("comeback3_n", 4, +1), "comeback4_rate": ("comeback4_n", 3, +1), "comeback5_rate": ("comeback5_n", 3, +1),
    "comeback3_rel": ("comeback3_n", 4, +1),
    "tilt_delta": ("tilt_n", 20, +1), "close_lead3_rate": ("close_lead3_n", 4, +1), "at14_share": ("at14_n", 8, +1),
    "touches_to_close_mean": ("touches_to_close_n", 4, -1), "first_scorer_rate": ("first_scorer_n", 5, +1),
    "start5_share": ("start5_n", 25, +1), "lead3_share": ("lead3_n", 20, +1), "lead3_delta": ("lead3_n", 20, +1),
    "trail3_share": ("trail3_n", 20, +1), "bout_share_std": ("n_evaluable", 5, -1), "tourn_share_std": ("n_tournaments", 3, -1),
    "streak_mean": ("streak_n", 5, +1), "streak_ge3_per_bout": ("streak_n", 5, +1), "runs_z": ("runs_n_bouts", 5, -1),
    "annul_next_own_rate": ("annul_next_n", 3, +1), "share": ("share_n", 100, +1), "win_rate": ("n_evaluable", 5, +1),
}


def population_psych(man: pd.DataFrame, min_touches_pop: int = 100) -> pd.DataFrame:
    """Fila por tirador y estrato con >= min_touches_pop puntos observados; indice fencer puede repetirse."""
    key = fs._key(man, f"reporting_pop{min_touches_pop}")
    if key in _CACHE:
        return _CACHE[key]
    tt = touch_table(man); fb = scope_frame(fs.fencer_bouts(reporting_manifest(man))); ann = annulments(man)
    touch_groups = tt.groupby(["fencer"] + SCOPE_COLUMNS, sort=False, dropna=False).indices
    rows = []
    for group, bouts in fb.groupby(["fencer"] + SCOPE_COLUMNS, sort=True, dropna=False):
        nm, scope = group[0], group[1:]
        touches = tt.iloc[touch_groups.get(group, [])]
        if touches.own_points.sum() + touches.opp_points.sum() < min_touches_pop:
            continue
        d = fencer_metrics(touches, bouts, ann[ann.fencer.eq(nm) & ann.bout_id.isin(bouts.bout_id)], _grouped=True)
        d.update(fencer=nm, **dict(zip(SCOPE_COLUMNS, scope))); rows.append(d)
    columns = ["fencer"] + SCOPE_COLUMNS + list(fencer_metrics(tt.iloc[:0], fb.iloc[:0], _grouped=True))
    pop = pd.DataFrame(rows, columns=columns).set_index("fencer")
    if len(_CACHE) >= 24:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = pop
    return pop


def _pct(value, col: str, pop: pd.DataFrame):
    ncol, nmin, sign = METRICS[col]
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return np.nan
    ref = pop[(pop[ncol] >= nmin)][col].dropna()
    if len(ref) < 10:
        return np.nan
    if sign > 0:
        return float(100 * ((ref < value).mean() + 0.5 * (ref == value).mean()))
    return float(100 * ((ref > value).mean() + 0.5 * (ref == value).mean()))


def _pop_mean(col: str, pop: pd.DataFrame):
    ncol, nmin, _ = METRICS[col]
    ref = pop[pop[ncol] >= nmin][col].dropna()
    return float(ref.mean()) if len(ref) else np.nan


def psych_profile(man: pd.DataFrame, name: str, min_touches_pop: int = 100) -> dict:
    """Perfil descriptivo de muestra: metricas, denominadores, percentiles compatibles y desglose por alcance."""
    name = fs.resolve_name(man, name)
    tt = touch_table(man); fb = scope_frame(fs.fencer_bouts(reporting_manifest(man))); ann = annulments(man)
    population = population_psych(man, min_touches_pop)
    own = fb[fb.fencer.eq(name)]
    met = fencer_metrics(tt[tt.fencer.eq(name)], own, ann[ann.fencer.eq(name)])
    scopes = own[SCOPE_COLUMNS].drop_duplicates()
    pop = population[scope_mask(population, tuple(scopes.iloc[0]))] if len(scopes) == 1 else population.iloc[:0]
    n_ok = {k: bool(pd.notna(met.get(k)) and met.get(METRICS[k][0], 0) >= METRICS[k][1]) for k in METRICS}
    pct = {k: _pct(met.get(k), k, pop) if n_ok[k] else np.nan for k in METRICS}
    popm = {k: _pop_mean(k, pop) for k in METRICS}
    prof = dict(name=name, metrics=met, percentiles=pct, population_mean=popm, n_ok=n_ok, n_population=int(len(pop)),
                n_evaluable=met["n_evaluable"], reference_scope=scopes.to_dict("records"), by_scope=met["by_scope"],
                note="Observaciones de muestra, no diagnostico psicologico ni medida clinica de resiliencia o fatiga.")
    for block in prof["by_scope"]:
        ref = population[scope_mask(population, tuple(block[c] for c in SCOPE_COLUMNS))]
        block["percentiles"] = {k: _pct(block["metrics"].get(k), k, ref) if block["metrics"].get(METRICS[k][0], 0) >= METRICS[k][1] else np.nan for k in METRICS}
        block["n_population"] = len(ref)
    # indices resumen (0-100) para el radar: media de percentiles de cada bloque (solo metricas con n suficiente)
    blocks = {
        "clutch": ["clutch_rate", "p1414_rate", "by1_win_rate"],
        "resiliencia": ["after2_rate", "after3_rate", "comeback3_rate", "comeback4_rate", "comeback3_rel"],
        "anti-tilt": ["tilt_delta", "trail3_share"],
        "cierre": ["close_lead3_rate", "at14_share", "touches_to_close_mean"],
        "arranque": ["first_scorer_rate", "start5_share"],
        "gestion ventaja": ["lead3_share"],
        "estabilidad": ["bout_share_std", "tourn_share_std"],
        "rachas": ["streak_mean", "streak_ge3_per_bout", "runs_z"],
    }
    idx = {}
    for b, cols in blocks.items():
        vals = [pct[c] for c in cols if n_ok[c] and not math.isnan(pct[c])]
        idx[b] = float(np.mean(vals)) if vals else np.nan
    prof["indices"] = idx; prof["blocks"] = blocks
    prof["phrases"] = phrases(prof)
    return prof


# --------------------------------------------------------------------------------------------- texto / figuras
def _p(x, nd=0):
    return "s/d" if pd.isna(x) else f"{100 * x:.{nd}f} %"


def _pc(p):
    return "" if p is None or (isinstance(p, float) and math.isnan(p)) else f" (percentil {p:.0f})"


def phrases(prof: dict) -> list[str]:
    m, p = prof["metrics"], prof["percentiles"]
    out = ["Observaciones de muestra: las asociaciones de marcadores no identifican estados mentales ni causas deportivas.",
           f"Resultados individuales evaluables: {m['n_evaluable']} de {m['n_bouts']} grupos; cuota final {_p(m['win_rate'])}."]
    for key, denominator, label in (
        ("clutch_rate", "clutch_n", "Tocados simples cerca del objetivo conocido y con diferencia de uno o menos"),
        ("p1414_rate", "p1414_n", "Tocados a 14-14, solo individuales a 15 declarados"),
        ("after2_rate", "after2_n", "Siguiente tocado tras recibir dos consecutivos observados"),
        ("after3_rate", "after3_n", "Siguiente tocado tras recibir tres consecutivos observados"),
        ("comeback3_rate", "comeback3_n", "Resultados favorables tras -3, con trayectoria y resultado conocidos"),
        ("close_lead3_rate", "close_lead3_n", "Resultados favorables tras +3, con trayectoria y resultado conocidos"),
        ("first_scorer_rate", "first_scorer_n", "Primer tocado con inicio respaldado"),
        ("start5_share", "start5_n", "Cuota en los primeros cinco tocados evaluables"),
        ("lead3_share", "lead3_n", "Cuota de tocados simples observados con +3 o mas"),
        ("trail3_share", "trail3_n", "Cuota de tocados simples observados con -3 o peor")):
        if m.get(denominator, 0) and pd.notna(m.get(key)):
            out.append(f"{label}: {_p(m[key])} (n_evaluable={m[denominator]}){_pc(p.get(key))}.")
    if pd.notna(m.get("tilt_delta")) and m.get("tilt_n", 0):
        out.append(f"Tras racha rival, diferencia descriptiva de cuota: {100 * m['tilt_delta']:+.1f} puntos porcentuales (n={m['tilt_n']}); no mide reaccion psicologica.")
    if m.get("annul_n", 0):
        out.append(f"Correcciones de marcador candidatas: {m['annul_n']}; respuestas con anulacion y cronologia confirmadas: {m['annul_next_n']}.")
    if m.get("runs_n_bouts", 0) and pd.notna(m.get("runs_z")):
        out.append(f"Test descriptivo de rachas: Z={m['runs_z']:+.2f}, p={m['runs_p']:.3f}, n={m['runs_n_bouts']} secuencias completas; no es evidencia clinica.")
    return out


def psych_markdown(prof: dict) -> str:
    m = prof["metrics"]; idx = prof["indices"]
    lines = [f"## Observaciones de muestra (metadatos): {prof['name']}",
             f"{m['n_touches']} puntos atribuibles en {m['n_bouts']} grupos; resultados evaluables={m['n_evaluable']}, cuota final {_p(m['win_rate'])}. "
             f"Referencia compatible: {prof['n_population']} tiradores. Sin evidencia no equivale a cero.", ""]
    lines.append("| bloque descriptivo | percentil medio |"); lines.append("|---|---|")
    labels = {"resiliencia": "respuesta tras recibir", "anti-tilt": "variacion tras racha", "estabilidad": "variacion entre muestras"}
    for k, v in idx.items():
        lines.append(f"| {labels.get(k, k)} | {'s/d' if pd.isna(v) else f'{v:.0f}'} |")
    lines += ["", "| arma | genero | formato | alcance | grupos | resultados evaluables |", "|---|---|---|---|---|---|"]
    for block in prof.get("by_scope", []):
        lines.append("| " + " | ".join(str(block[c]) for c in SCOPE_COLUMNS) + f" | {block['metrics']['n_bouts']} | {block['metrics']['n_evaluable']} |")
    lines.append("")
    for s in prof["phrases"]:
        lines.append(f"- {s}")
    return "\n".join(lines)


def plot_psych(prof: dict, out_path: str | Path | None = None, others: list[dict] | None = None):
    """Radar de los indices (percentiles 0-100). `others`: perfiles adicionales a superponer."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = list(prof["indices"].keys())
    ang = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist(); ang += ang[:1]
    fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw=dict(polar=True))
    for pr, col in zip([prof] + list(others or []), ["#c0392b", "#2980b9", "#27ae60", "#8e44ad"]):
        vals = [pr["indices"][k] if pd.notna(pr["indices"][k]) else np.nan for k in labels]; vals += vals[:1]
        ax.plot(ang, vals, color=col, lw=2, label=pr["name"]); ax.fill(ang, vals, color=col, alpha=0.12)
    ax.plot(ang, [50] * len(ang), color="gray", ls="--", lw=1, label="mediana poblacion")
    display = {"resiliencia": "respuesta tras recibir", "anti-tilt": "variacion tras racha", "estabilidad": "variacion de muestra"}
    ax.set_xticks(ang[:-1]); ax.set_xticklabels([display.get(k, k) for k in labels], fontsize=9); ax.set_ylim(0, 100); ax.set_yticks([25, 50, 75, 100])
    ax.set_title("Observaciones de muestra: percentiles compatibles, no psicologia", fontsize=10, pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=8)
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=130)
    return fig


if __name__ == "__main__":
    man = fs.load_manifest(Path(os.environ.get("FENCINGLY_WORK", "work")) / "manifest_foil.csv")
    for nm in sys.argv[1:] or ["Alice Volpi"]:
        print(psych_markdown(psych_profile(man, nm)))
