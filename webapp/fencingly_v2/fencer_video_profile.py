"""fencer_video_profile.py - 'Todo lo que hace un tirador segun el VIDEO' (florete, FIE).

Combina tres fuentes por clip, todas derivadas del video (no de los metadatos del manifiesto salvo nombres/tocado):
  * clip_stats.clip_stats(sample, index_row)  -> 2 filas por clip (una por tirador: side L/R) con iniciativa, distancias,
    velocidad pico, fraccion avanzando/retrocediendo/quieto, reaccion, terreno ganado, luz blanca, tipo de accion propio...
  * taxonomy.label_clip(X, names, meta)       -> 1 fila por clip con la accion del que PUNTUA (action_type, footwork,
    distance, tempo, rule_label, scorer_side).
  * overlay_ocr.read_overlay(path)             -> 1 fila por clip con el reloj del asalto en el tocado (clock_s_at_touch =
    segundos que QUEDAN del periodo), period (1/2/3), score_before, nombres y tarjetas.

API principal
  video_profile(name, rows_clipstats, taxonomy_df, ocr_df=None, population_df=None, min_clips=30) -> dict | None
  plot_video_profile(profile, out_png) -> Path
  video_profile_markdown(profile) -> str            (8-10 frases en espanol)
  build_rows(npz_dir, index_csv=None, manifest_csv=None) -> (clipstats_df, taxonomy_df)   [lote: clip_stats + taxonomy]
  validate_coherence(clipstats_df, manifest_df, ocr_df) -> dict                             [validacion de coherencia]

Regla de minimo: menos de `min_clips` clips unicos con identificador (30 por defecto) devuelve None y avisa.

Convenciones: scored/received son etiquetas de clip, no victorias/derrotas de asalto. Los valores ausentes no son cero.
Reloj: bout_time calcula tiempo transcurrido solo con formato, alcance, periodo y arma conocidos. Los campos legacy
fatigue representan asociaciones temporales, no diagnosticos. Medidas y acciones son estimaciones de muestra;
confidence es soporte heuristico, no calibracion. Comparaciones separadas por arma, genero, formato y alcance.
"""
from __future__ import annotations
import json, math, re, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from . import bout_formats as BF, bout_time as BT
from .psychology import SCOPE_COLUMNS, scope_frame, scope_mask, reporting_manifest

MIN_CLIPS = 30
PERIOD_S = 180.0
OTHER = {"L": "R", "R": "L"}
# metricas continuas comparadas con la poblacion: (columna, etiqueta, unidad, mejor='alto'|'bajo'|None)
CONT_METRICS = [("dist_prep_m", "distancia en preparacion", "m", None), ("dist_touch_m", "distancia al tocar", "m", None),
                ("v_peak_fwd_ms", "velocidad pico hacia delante", "m/s", "alto"), ("reaction_s", "tiempo de reaccion", "s", "bajo"),
                ("ground_gained_m", "terreno ganado", "m", "alto"), ("frac_adv", "fraccion avanzando", "", None),
                ("frac_ret", "fraccion retrocediendo", "", None), ("frac_still", "fraccion quieto", "", None)]
RATE_METRICS = [("initiative", "iniciativa"), ("white_light", "luz blanca"), ("scored", "tocados ganados"), ("parry", "parada"), ("riposte", "respuesta")]


# ------------------------------------------------------------------------------------------------ utilidades
def _f(x, nd=3):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if not math.isfinite(v) else round(v, nd)


def _num(s) -> pd.Series:
    values = s if isinstance(s, pd.Series) else pd.Series(s, dtype=object)
    return pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _bool(s) -> pd.Series:
    """Serie de 0/1/NaN a partir de True/False/'True'/'False'/None."""
    values = s if isinstance(s, pd.Series) else pd.Series(s, dtype=object)
    return values.map(lambda v: float(BF.truth(v)) if BF.truth(v) is not None else np.nan).astype(float)


def _column(frame, col):
    return frame[col] if col in frame else pd.Series(np.nan, index=frame.index)


def _text_number(value, spec=".2f"):
    value = _f(value, 6)
    return format(value, spec) if value is not None else "n/d"


def _rate(s) -> float | None:
    b = _bool(s).dropna()
    return _f(b.mean()) if len(b) else None


def _stats(s) -> dict:
    v = _num(s).dropna()
    if not len(v):
        return {"n": 0, "mean": None, "median": None, "p10": None, "p90": None}
    return {"n": int(len(v)), "mean": _f(v.mean()), "median": _f(v.median()), "p10": _f(v.quantile(0.1)), "p90": _f(v.quantile(0.9))}


def _pct_rank(value, pop_values) -> float | None:
    """Percentil (0-100) de `value` dentro de la distribucion `pop_values`."""
    v = _num(pd.Series(pop_values)).dropna().values
    if _f(value) is None or not len(v):
        return None
    return _f(100.0 * (np.sum(v < value) + 0.5 * np.sum(v == value)) / len(v), 1)


def _year(tid) -> int | None:
    m = re.search(r"(20\d{2}|19\d{2})", str(tid))
    return int(m.group(1)) if m else None


def _dist(series, order=None) -> dict:
    """Distribucion {etiqueta: {n, frac}} ordenada por frecuencia."""
    s = series.dropna().astype(str)
    n = len(s)
    vc = s.value_counts()
    keys = list(vc.index) if order is None else [k for k in order if k in vc.index] + [k for k in vc.index if k not in order]
    return {k: {"n": int(vc[k]), "frac": _f(vc[k] / n)} for k in keys}


def _spearman(x, y):
    x = _num(pd.Series(x)).values; y = _num(pd.Series(y)).values
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return None, None, int(ok.sum())
    try:
        from scipy.stats import spearmanr
        r, p = spearmanr(x[ok], y[ok])
        return _f(r), _f(p, 4), int(ok.sum())
    except Exception:  # noqa: BLE001
        rx = pd.Series(x[ok]).rank().values; ry = pd.Series(y[ok]).rank().values
        r = float(np.corrcoef(rx, ry)[0, 1])
        return _f(r), None, int(ok.sum())


def _slope_per(x, y, per=60.0):
    """Pendiente de y por cada `per` unidades de x (p.ej. por minuto de asalto) y cambio relativo respecto a la media."""
    x = _num(pd.Series(x)).values; y = _num(pd.Series(y)).values
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5 or np.ptp(x[ok]) == 0:
        return None, None
    s = float(np.polyfit(x[ok], y[ok], 1)[0]) * per
    m = float(np.mean(y[ok]))
    return _f(s, 4), (_f(s / m, 4) if abs(m) > 1e-9 else None)


def bout_elapsed_s(period, clock_s, bout_format="unknown", statistics_scope="unknown", weapon="unknown") -> float | None:
    """Tiempo del alcance declarado; no presupone periodo uno ni individual a 15 si falta contexto."""
    return _f(BT.elapsed_clock(period, clock_s, bout_format, statistics_scope, weapon))


# ------------------------------------------------------------------------------------------------ construccion de filas
def build_index(npz_dir: str | Path, manifest_csv: str | Path | None = None) -> pd.DataFrame:
    """Indice (fila por clip) a partir del meta_json de cada npz + manifiesto (bout_id, phrase_idx, nombres, tocado...).
    Equivale a lo que process_media.py escribe en index.csv, pero sirve mientras ese fichero no existe."""
    rows = []
    for p in sorted(Path(npz_dir).glob("*.npz")):
        try:
            with np.load(p, allow_pickle=False) as z:
                meta = json.loads(z["meta_json"].item())
            meta["status"] = meta.get("status") or "ok"
            meta["clip_id"] = meta.get("clip_id") or p.stem
            rows.append(meta)
        except Exception as e:  # fichero a medio escribir por el otro proceso, etc.
            rows.append({"clip_id": p.stem, "status": "error", "error": repr(e)})
    idx = pd.DataFrame(rows)
    if manifest_csv is not None and len(idx):
        man = pd.read_csv(manifest_csv, low_memory=False)
        man = man[[c for c in man.columns if c not in idx.columns or c == "clip_id"]]
        idx = idx.merge(man, on="clip_id", how="left")
    return idx


def build_rows(npz_dir: str | Path, index_csv: str | Path | None = None, manifest_csv: str | Path | None = None,
               verbose: bool = True, clip_ids=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """clip_stats (2 filas/clip) + taxonomy.label_clip (1 fila/clip) para todos los npz 'ok' del directorio."""
    from . import dataset as D, clip_stats as CS, taxonomy as TX, rules_fie as RF
    npz_dir = Path(npz_dir)
    if index_csv is not None and Path(index_csv).is_file():
        idx = pd.read_csv(index_csv)
    else:
        idx = build_index(npz_dir, manifest_csv)
    if "status" not in idx.columns:
        idx["status"] = "ok"
    idx = reporting_manifest(idx)
    context = BT.FS.bouts_table(idx).set_index('bout_id')
    for col in ('bout_format', 'statistics_scope', 'format_source'):
        idx[col] = idx.bout_id.map(context[col]).fillna('unknown')
    from .coach_panel import _source_fingerprint, REPORTING_VERSION
    from .sample_time import TEMPORAL_VERSION
    source_hash = _source_fingerprint()
    cs_rows, tx_rows = [], []
    for _, r in idx.iterrows():
        cid = r["clip_id"]
        if clip_ids is not None and cid not in set(clip_ids):
            continue
        p = npz_dir / f"{cid}.npz"
        if str(r.get("status")) not in ("ok", "cached") or not p.is_file():
            continue
        try:
            s = D.load_sample(p)
            row = r.to_dict()
            origin = 'declared_temporal_contract' if s['meta'].get('temporal_version') == TEMPORAL_VERSION and s.get('time_s') is not None else 'legacy_npz'
            for item in CS.clip_stats(s, row):
                item.update({col: row.get(col) for col in SCOPE_COLUMNS + ['format_source', 'touch']})
                item.update(reporting_version=REPORTING_VERSION, cache_source_hash=source_hash, extraction_provenance=origin, metric_origin='recomputed_heuristics')
                cs_rows.append(item)
            X, _valid, names = RF.sample_features(s)
            meta = dict(s["meta"])
            meta.update({k: row.get(k) for k in ("touch", "touch_lights", "n_valid_lights", "dt_ms", "coverage_L", "coverage_R", "fotl_name", "fotr_name", "tournament_id")})
            meta.update(RF._sample_timing(s, len(X), 30.0))
            if not meta["timing_eligible"]:
                continue
            lab = TX.label_clip(X, names, meta)
            lab["clip_id"] = cid; lab["fotl_name"] = row.get("fotl_name"); lab["fotr_name"] = row.get("fotr_name")
            tx_rows.append(lab)
        except Exception as e:  # noqa: BLE001
            if verbose:
                print("ERROR", cid, repr(e), flush=True)
    cs = pd.DataFrame(cs_rows)
    cs.attrs['cache_source_hash'] = source_hash
    return cs, pd.DataFrame(tx_rows)


# ------------------------------------------------------------------------------------------------ perfil
def _own_and_opp(rows: pd.DataFrame, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = rows[rows.clip_id.map(BF.present).astype(bool)]
    own = rows[rows["fencer_name"] == name].copy()
    own = own.drop_duplicates(subset=["clip_id"], keep="first")
    opp = rows[(rows["fencer_name"] != name) & rows["clip_id"].isin(own["clip_id"])].copy()
    opp = opp.drop_duplicates(subset=["clip_id"], keep="first").set_index("clip_id")
    return own, opp


def _by_group(own: pd.DataFrame, col: str, min_n: int = 1) -> list[dict]:
    out = []
    if col not in own:
        return out
    own = scope_frame(own)
    by = list(dict.fromkeys([col] + SCOPE_COLUMNS))
    for group, d in own.groupby(by, dropna=False):
        if len(d) < min_n or not BF.present(group[0]):
            continue
        sc = _bool(d["scored"])
        out.append({**dict(zip(by, group)), "n": int(d.clip_id.nunique()), "n_evaluable": int(sc.notna().sum()),
                    "scored": int(sc.sum()), "lost": int((sc == 0).sum()), "scored_rate": _f(sc.mean()),
                    "initiative_rate": _rate(d["initiative"]) if "initiative" in d else None,
                    "v_peak_fwd_ms": _f(_num(d["v_peak_fwd_ms"]).mean()) if "v_peak_fwd_ms" in d else None})
    out.sort(key=lambda r: -r["n"])
    return out


def video_profile(name: str, rows_clipstats, taxonomy_df: pd.DataFrame | None, ocr_df: pd.DataFrame | None = None,
                  population_df: pd.DataFrame | None = None, min_clips: int = MIN_CLIPS) -> dict | None:
    """Perfil 'segun el video' de `name`. Devuelve None (con warning) si hay menos de `min_clips` clips."""
    rows = pd.DataFrame(rows_clipstats) if not isinstance(rows_clipstats, pd.DataFrame) else rows_clipstats.copy()
    if "error" in rows.columns:
        rows = rows[rows["error"].isna()] if rows["error"].notna().any() else rows
    for col in list(dict.fromkeys([c[0] for c in CONT_METRICS + RATE_METRICS] + ["clip_id", "fencer_name", "opponent_name", "side", "tournament_id", "bout_id", "phrase_idx", "action_type", "m_per_x", "x_img_start", "x_img_touch"])):
        if col not in rows:
            rows[col] = None
    rows = scope_frame(rows)
    own, opp = _own_and_opp(rows, name)
    n = int(own.clip_id.nunique())
    if n < min_clips:
        warnings.warn(f"{name}: solo {n} clips con estadisticas de video (< {min_clips}); perfil no calculado", stacklevel=2)
        return None
    own["scored_b"] = _bool(own["scored"])
    if "touch" in own:
        side_label = own.side.replace({"L": "left", "R": "right"})
        observed = own.touch.eq(side_label).astype(float).where(own.touch.isin(["left", "right"]) & side_label.isin(["left", "right"]))
        own["scored_b"] = observed.where(own.touch.map(BF.present), own.scored_b)
    own["scored"] = own.scored_b
    scopes = own[SCOPE_COLUMNS].drop_duplicates()
    from .coach_panel import _source_fingerprint, REPORTING_VERSION
    source_hash = _source_fingerprint()
    current = _column(own, "reporting_version").eq(REPORTING_VERSION) & _column(own, "cache_source_hash").eq(source_hash)
    verified = bool(current.all() and rows.attrs.get("cache_source_hash") == source_hash)
    own["year"] = own["tournament_id"].map(_year)
    own["phrase_idx"] = _num(own["phrase_idx"])
    scored = own[own["scored_b"] == 1]; received = own[own["scored_b"] == 0]
    P = {"name": name, "n_clips": n, "n_scored": int(len(scored)), "n_received": int(len(received)),
         "scored_rate": _f(own["scored_b"].mean()), "sides": {s: int((own["side"] == s).sum()) for s in ("L", "R")},
         "n_bouts": int(own["bout_id"].nunique()) if "bout_id" in own else None, "n_opponents": int(own["opponent_name"].nunique()),
         "n_tournaments": int(own["tournament_id"].nunique()), "years": sorted(int(y) for y in own["year"].dropna().unique()),
         "hand": None, "height_est_m": _f(_num(own["height_est_m"]).median(), 2) if "height_est_m" in own else None,
         "n_evaluable": int(own.scored_b.notna().sum()), "n_unknown_labels": int(own.scored_b.isna().sum()),
         "touch_clip_rate": _f(own.scored_b.mean()), "touch_clip_n": int(own.scored_b.notna().sum()),
         "confidence_kind": "heuristic_support_not_calibrated", "cache_verified": verified,
         "notes": ["Observaciones de muestra: etiquetas de clips, no resultados de asalto. Medidas y acciones son estimaciones."]}
    if not verified:
        P["notes"].append("CSV o extraccion legacy/no verificada; no se presenta como salida validada del codigo actual.")
    P["by_scope"] = [{**dict(zip(SCOPE_COLUMNS, scope)), "n_clips": group.clip_id.nunique(), "n_evaluable": int(group.scored_b.notna().sum()),
                      "touch_clip_rate": _f(group.scored_b.mean()), "metrics": {col: _stats(group[col]) for col, *_ in CONT_METRICS if col in group}}
                     for scope, group in own.groupby(SCOPE_COLUMNS, sort=True, dropna=False)]
    if "hand" in own:
        hv = own["hand"].dropna()
        if len(hv):
            P["hand"] = {"vote": hv.value_counts().idxmax(), "agreement": _f((hv == hv.value_counts().idxmax()).mean())}

    # ---- 1) tipos de accion con que TOCA y con que LE TOCAN (taxonomia: accion del que puntua)
    if taxonomy_df is not None and len(taxonomy_df) and "clip_id" in taxonomy_df:
        tx = taxonomy_df.drop_duplicates("clip_id").set_index("clip_id")
        tx = tx.reindex(columns=["scorer_side", "action_type", "footwork", "distance", "tempo", "rule_label", "dist_at_action", "t_final_s"])
        j = own.join(tx.add_prefix("tx_"), on="clip_id")
        j_sc = j[j["scored_b"] == 1]; j_rc = j[j["scored_b"] == 0]
        P["actions_scored"] = {"action_type": _dist(j_sc["tx_action_type"]), "footwork": _dist(j_sc["tx_footwork"]),
                               "distance": _dist(j_sc["tx_distance"], ["corta", "media", "larga"]), "tempo": _dist(j_sc["tx_tempo"]), "n": int(len(j_sc))}
        P["actions_received"] = {"action_type": _dist(j_rc["tx_action_type"]), "footwork": _dist(j_rc["tx_footwork"]),
                                 "distance": _dist(j_rc["tx_distance"], ["corta", "media", "larga"]), "tempo": _dist(j_rc["tx_tempo"]), "n": int(len(j_rc))}
        # combinaciones legibles mas frecuentes con que toca (accion + pie + preparacion previa del rival)
        combo = j_sc.assign(prep=np.where(_num(j_sc["ground_gained_m"]) > 0.3, "tras ganar terreno", np.where(_num(j_sc["ground_gained_m"]) < -0.3, "cediendo terreno", "sin desplazarse")))
        P["actions_scored"]["top_combos"] = [{"combo": f"{a} · {fw} · {pp}", "n": int(c)} for (a, fw, pp), c in combo.groupby(["tx_action_type", "tx_footwork", "prep"]).size().sort_values(ascending=False).head(5).items()]
        # coherencia: scorer_side de la taxonomia == lado del que puntua segun el manifiesto
        ok = j["tx_scorer_side"].isin(["L", "R"]) & j.scored_b.notna()
        P["taxonomy_coverage"] = _f(ok.mean())
        P["taxonomy_scorer_side_agree_n"] = int(ok.sum())
        P["taxonomy_reference_note"] = "Acuerdo con etiqueta de clip, no validacion independiente de deteccion."
        exp_side = np.where(j["scored_b"] == 1, j["side"], j["side"].map(OTHER))
        P["taxonomy_scorer_side_agree"] = _f((j.loc[ok, "tx_scorer_side"].values == exp_side[ok.values]).mean()) if ok.any() else None
    else:
        P["actions_scored"] = P["actions_received"] = None

    # ---- 2) iniciativa, distancia, velocidad, movimiento, reaccion, terreno, luz blanca
    P["initiative"] = {"rate": _rate(own["initiative"]), "rate_when_scoring": _rate(scored["initiative"]), "rate_when_receiving": _rate(received["initiative"]),
                       "scored_rate_when_initiating": _f(own.loc[_bool(own["initiative"]) == 1, "scored_b"].mean()) if (_bool(own["initiative"]) == 1).any() else None,
                       "scored_rate_when_not_initiating": _f(own.loc[_bool(own["initiative"]) == 0, "scored_b"].mean()) if (_bool(own["initiative"]) == 0).any() else None,
                       "n": int(_bool(own["initiative"]).notna().sum()),
                       "n_scored_when_initiating": int((_bool(own.initiative).eq(1) & own.scored_b.notna()).sum()),
                       "n_scored_when_not_initiating": int((_bool(own.initiative).eq(0) & own.scored_b.notna()).sum())}
    P["metrics"] = {}
    for col, label, unit, better in CONT_METRICS:
        if col not in own:
            continue
        m = {"label": label, "unit": unit, "all": _stats(own[col]), "scored": _stats(scored[col]), "received": _stats(received[col])}
        P["metrics"][col] = m
    P["rates"] = {}
    for col, label in RATE_METRICS:
        if col in own:
            P["rates"][col] = {"label": label, "all": _rate(own[col]), "scored": _rate(scored[col]), "received": _rate(received[col]),
                               "n_evaluable": int(_bool(own[col]).notna().sum()), "n_scored": int(_bool(scored[col]).notna().sum()),
                               "n_received": int(_bool(received[col]).notna().sum())}
    gg = _num(own["ground_gained_m"])
    P["ground"] = {"mean_m": _f(gg.mean(), 2), "n_evaluable": int(gg.notna().sum()),
                   "frac_gained": _f((gg.dropna() > 0.3).mean()), "frac_ceded": _f((gg.dropna() < -0.3).mean()), "frac_static": _f((gg.dropna().abs() <= 0.3).mean()),
                   "mean_m_scored": _f(_num(scored["ground_gained_m"]).mean(), 2), "mean_m_received": _f(_num(received["ground_gained_m"]).mean(), 2),
                   "scored_rate_when_gaining": _f(own.loc[gg > 0.3, "scored_b"].mean()) if (gg > 0.3).any() else None,
                   "scored_rate_when_ceding": _f(own.loc[gg < -0.3, "scored_b"].mean()) if (gg < -0.3).any() else None}
    P["white_light"] = {"rate": _rate(own["white_light"]), "rate_opponent": _rate(opp["white_light"]) if "white_light" in opp else None}
    # accion propia (clip_stats, definida para ambos tiradores) -> rendimiento por tipo de accion propia
    P["by_own_action"] = _by_group(own, "action_type")
    P["by_side"] = _by_group(own, "side")
    P["by_opponent"] = _by_group(own, "opponent_name")
    P["by_tournament"] = _by_group(own, "tournament_id")
    P["by_year"] = _by_group(own, "year")
    for r in P["by_year"]:
        r["year"] = int(r["year"])
    # rival: que hace el rival cuando le toca (accion del rival en los clips recibidos, clip_stats)
    if len(opp):
        P["opponent_actions_when_received"] = _dist(opp.loc[opp.index.isin(received["clip_id"]), "action_type"]) if "action_type" in opp else None

    # ---- 3) poblacion de referencia (filas de clip_stats de otros tiradores)
    P["population"] = None
    if population_df is not None and len(population_df):
        pop = scope_frame(population_df)
        pop = pop[pop["fencer_name"] != name] if "fencer_name" in pop else pop.iloc[:0]
        compatible = len(scopes) == 1 and not scopes.iloc[0].eq("unknown").any()
        pop = pop[scope_mask(pop, tuple(scopes.iloc[0]))] if compatible else pop.iloc[:0]
        if {"clip_id", "fencer_name"} <= set(pop.columns):
            pop = pop[pop.clip_id.map(BF.present).astype(bool)].drop_duplicates(["clip_id", "fencer_name"])
        reference_current = _column(pop, 'reporting_version').eq(REPORTING_VERSION) & _column(pop, 'cache_source_hash').eq(source_hash)
        reference_verified = bool(len(pop) and reference_current.all() and population_df.attrs.get('cache_source_hash') == source_hash)
        P["population"] = {"n_rows": int(len(pop)), "n_clips": int(pop.clip_id.nunique()) if "clip_id" in pop else 0, "cache_verified": reference_verified,
                           "n_fencers": int(pop["fencer_name"].nunique()) if "fencer_name" in pop else 0, "metrics": {}, "rates": {},
                           "scope_compatible": compatible, "note": "Referencia descriptiva de clips; sin fallback entre armas, generos o formatos."}
        for col, label, unit, better in CONT_METRICS:
            if col in pop and col in own:
                st = _stats(pop[col]); mine = _stats(own[col])["median"]
                P["population"]["metrics"][col] = {**st, "fencer_median": mine, "fencer_pct": _pct_rank(mine, pop[col]) if verified and reference_verified and st['n'] >= min_clips and _stats(own[col])['n'] >= min_clips else None, "better": None}
        for col, label in RATE_METRICS:
            if col in pop:
                P["population"]["rates"][col] = {"pop": _rate(pop[col]), "fencer": P["rates"].get(col, {}).get("all")}
        # valores crudos para violines (clip a clip)
        P["raw"] = {"fencer": {c: [_f(v) for v in _num(own[c]).dropna()] for c, *_ in CONT_METRICS if c in own},
                    "population": {c: [_f(v) for v in _num(pop[c]).dropna()] for c, *_ in CONT_METRICS if c in pop}}
    else:
        P["raw"] = {"fencer": {c: [_f(v) for v in _num(own[c]).dropna()] for c, *_ in CONT_METRICS if c in own}, "population": {}}
    # mapa de terreno: posiciones canonicas (el tirador siempre 'a la izquierda', avanza hacia +x), en metros desde el centro del encuadre
    mp = _num(own["m_per_x"])
    xs = _num(own["x_img_start"]); xt = _num(own["x_img_touch"]); flip = own.side.map({"L": 1.0, "R": -1.0})
    P["terrain"] = [{"x0": _f((x0 - 0.5) * fl * m, 2), "x1": _f((x1 - 0.5) * fl * m, 2),
                     "scored": bool(sc == 1) if pd.notna(sc) else None, "dist": _f(d, 2), "estimated": True,
                     "coordinate_scope": "camera_relative_not_piste"}
                    for x0, x1, fl, m, sc, d in zip(xs, xt, flip, mp, own["scored_b"], _num(own["dist_touch_m"]))
                    if all(pd.notna(v) for v in (x0, x1, fl, m)) and m > 0]

    # ---- 4) tiempo del asalto (OCR)
    P["clock"] = None
    if ocr_df is not None and len(ocr_df):
        index = own.copy()
        index['fotl_name'] = np.where(index.side.eq('L'), index.fencer_name, index.opponent_name)
        index['fotr_name'] = np.where(index.side.eq('R'), index.fencer_name, index.opponent_name)
        if 'left_score' not in index:
            index['left_score'] = np.where(index.side.eq('L'), _column(index, 'score_own'), _column(index, 'score_opp'))
            index['right_score'] = np.where(index.side.eq('R'), _column(index, 'score_own'), _column(index, 'score_opp'))
        if 'touch' not in index:
            side = index.side.map({'L': 'left', 'R': 'right'})
            other = index.side.map({'L': 'right', 'R': 'left'})
            index['touch'] = np.where(index.scored_b.eq(1), side, np.where(index.scored_b.eq(0), other, None))
        timed = BT.touch_features(BT.from_notebook(ocr_df, index)).drop_duplicates('clip_id').set_index('clip_id')
        oc = ocr_df.drop_duplicates('clip_id').set_index('clip_id')
        o = own.copy()
        for col in ('clock_s', 'period', 'elapsed_s', 'minute', 'last_minute_bout', 'gap_s', 'n_between'):
            o[col] = o.clip_id.map(timed[col])
        for col in ('score_before_L', 'score_before_R', 'cards_L', 'cards_R', 'n_cards_L', 'n_cards_R'):
            o[col] = o.clip_id.map(_column(oc, col))
        o['period_i'] = o.period
        o.loc[~o.clock_s.between(0, PERIOD_S), 'clock_s'] = np.nan      # lecturas imposibles (p.ej. '7:00')
        o['min_in_period'] = np.floor((PERIOD_S - o.clock_s) / 60.0).clip(0, 2).where(o.elapsed_s.notna())
        o['bout_minute'] = o.minute
        has = o.clock_s.notna()
        C = {'n_with_clock': int(has.sum()), 'n_with_period': int(o.period_i.notna().sum()), 'coverage': _f(has.mean()),
             'n_elapsed_known': int(o.elapsed_s.notna().sum()), 'note': 'OCR observado; tiempo total solo con formato y alcance conocidos.'}
        oc_ = o[has]
        def grouped_clock(frame, col, key, offset=0):
            return [{key: int(value) + offset, 'n': len(group), 'n_evaluable': int(group.scored_b.notna().sum()),
                     'scored': int(group.scored_b.eq(1).sum()), 'received': int(group.scored_b.eq(0).sum()),
                     'scored_rate': _f(group.scored_b.mean()), 'v_peak_fwd_ms': _f(_num(group.v_peak_fwd_ms).mean()),
                     'reaction_s': _f(_num(group.reaction_s).mean())} for value, group in frame.groupby(col)]
        C['by_scope'] = [{**dict(zip(SCOPE_COLUMNS, scope)), 'n_clips': len(group),
                          'by_period': grouped_clock(group, 'period_i', 'period'),
                          'by_bout_minute': grouped_clock(group, 'bout_minute', 'minute', 1)}
                         for scope, group in oc_.groupby(SCOPE_COLUMNS, sort=True, dropna=False)]
        comparable = len(C['by_scope']) == 1
        C['by_period'] = grouped_clock(oc_, 'period_i', 'period') if comparable else []
        C['by_minute_in_period'] = grouped_clock(oc_, 'min_in_period', 'minute', 1) if comparable else []
        C['by_bout_minute'] = grouped_clock(oc_, 'bout_minute', 'minute', 1) if comparable else []
        last_any = oc_[oc_.clock_s <= 60]; rest_any = oc_[oc_.clock_s > 60]
        C['last_minute_of_period'] = {'n': int(last_any.scored_b.notna().sum()), 'scored_rate': _f(last_any.scored_b.mean()),
                                      'scored_rate_rest': _f(rest_any.scored_b.mean()), 'n_rest': int(rest_any.scored_b.notna().sum())}
        last_b = oc_[oc_.last_minute_bout.eq(True)]
        C['last_minute_of_bout'] = {'n': int(last_b.scored_b.notna().sum()), 'scored_rate': _f(last_b.scored_b.mean())}
        # ritmo: tocados por minuto de reloj dentro de cada asalto (pares consecutivos de clips disponibles, con marcador)
        intervals = oc_[oc_.gap_s.notna() & oc_.n_between.gt(0)] if comparable else oc_.iloc[:0]
        C['tempo'] = None
        if len(intervals):
            seconds = float((intervals.gap_s * intervals.n_between).sum())
            points = float(intervals.n_between.sum())
            if seconds > 0 and points > 0:
                C['tempo'] = {'n_intervals': len(intervals), 'clock_minutes': _f(seconds / 60, 2),
                              'touches_per_min': _f(60 * points / seconds, 2), 'own_touches_per_min': None,
                              'opp_touches_per_min': None, 'mean_s_between_touches': _f(seconds / points, 1),
                              'source': 'adjacent_atomic_score_events'}
        # asociaciones temporales, no diagnostico de fatiga; phrase_idx no equivale a tocados ni tiempo
        C['fatigue'] = {}
        for col in ('v_peak_fwd_ms', 'reaction_s', 'frac_adv', 'frac_still'):
            times = o.elapsed_s if comparable else pd.Series(np.nan, index=o.index)
            r_el, p_el, n_el = _spearman(times, o[col]); sl_el, rel_el = _slope_per(times, o[col], 60.0)
            C['fatigue'][col] = {'vs_elapsed': {'spearman': r_el, 'p': p_el, 'n': n_el, 'slope_per_min': sl_el, 'rel_per_min': rel_el},
                                'vs_phrase': {'spearman': None, 'p': None, 'n': 0, 'slope_per_phrase': None, 'rel_per_phrase': None},
                                'interpretation': 'temporal_association_not_fatigue'}
        C['temporal_associations'] = C['fatigue']
        # tarjetas (deteccion en el overlay) para el lado del tirador
        cards = []
        for _, r in o.iterrows():
            v = r.get(f"cards_{r['side']}")
            if isinstance(v, str) and v.strip() not in ("", "[]"):
                try:
                    cards.append({"clip_id": r["clip_id"], "cards": json.loads(v)})
                except Exception:  # noqa: BLE001
                    cards.append({"clip_id": r["clip_id"], "cards": v})
            elif isinstance(v, (list, tuple)) and len(v):
                cards.append({"clip_id": r["clip_id"], "cards": list(v)})
        C["cards"] = {"n_clips_with_card": len(cards), "detail": cards[:10]}
        # puntos de la linea de tiempo (para la figura)
        C["timeline"] = [{"elapsed_s": _f(e, 1), "scored": bool(s == 1) if pd.notna(s) else None, "v_peak": _f(v, 2), "reaction_s": _f(rs), "period": (int(p) if pd.notna(p) else None)}
                         for e, s, v, rs, p in zip(o["elapsed_s"], o["scored_b"], _num(o["v_peak_fwd_ms"]), _num(o["reaction_s"]), o["period_i"]) if e is not None and np.isfinite(e)]
        # marcador en el tocado: cuando va por delante / detras
        if "score_before_L" in o:
            sb_own = np.where(o["side"] == "L", _num(o["score_before_L"]), _num(o["score_before_R"]))
            sb_opp = np.where(o["side"] == "L", _num(o["score_before_R"]), _num(o["score_before_L"]))
            diff = pd.Series(sb_own - sb_opp, index=o.index)
            C["by_score_state"] = [{"state": st, "n": int(len(d)), "scored_rate": _f(d["scored_b"].mean())}
                                   for st, d in o.groupby(np.where(diff > 0, "por delante", np.where(diff < 0, "por detras", np.where(diff.notna(), "empate", "sin marcador"))))]
        P["clock"] = C
    P["highlights"] = _highlights(P)
    return P


# ------------------------------------------------------------------------------------------------ frases
def _pct(x, nd=0):
    return "n/d" if _f(x) is None else f"{100 * x:.{nd}f} %"


def _top(dist: dict | None, k=1):
    if not dist:
        return []
    return list(dist.items())[:k]


def _highlights(P: dict) -> list[str]:
    """Frases cortas (espanol) que resumen el perfil; se usan en el markdown y en el panel."""
    S = [f"Observaciones de muestra de {P['name']}: {P['n_clips']} clips unicos; {P['n_scored']} etiquetas a favor y {P['n_received']} en contra, n_evaluable={P.get('n_evaluable', 0)}. No son victorias de asalto."]
    S.extend(P.get('notes', []))
    ini = P.get('initiative', {})
    if ini.get('rate') is not None:
        S.append(f"Iniciativa estimada en {_pct(ini['rate'])} de los clips con medida (n={ini['n']}); cuota etiquetada a favor cuando inicia {_pct(ini.get('scored_rate_when_initiating'))}.")
    for col, label, unit, _ in CONT_METRICS:
        metric = P.get('metrics', {}).get(col, {}).get('all', {})
        if metric.get('n', 0) and metric.get('median') is not None:
            S.append(f"{label.capitalize()}, estimacion mediana {_text_number(metric['median'])} {unit} (n_evaluable={metric['n']} clips).")
    for key, label in (('actions_scored', 'clips etiquetados a favor'), ('actions_received', 'clips etiquetados en contra')):
        actions = (P.get(key) or {}).get('action_type') or {}
        if actions:
            action, value = next(iter(actions.items()))
            total = sum(v['n'] for v in actions.values())
            S.append(f"Candidato de accion mas frecuente en {label}: {action}, {value['n']}/{total} con taxonomia disponible; no adjudicacion arbitral.")
    C = P.get('clock') or {}
    if C.get('n_with_clock'):
        S.append(f"OCR legible en {C['n_with_clock']} clips; tiempo del alcance conocido en {C.get('n_elapsed_known', 0)}. Sin formato no se supone un asalto de nueve minutos.")
        temporal = C.get('temporal_associations', {}).get('v_peak_fwd_ms', {}).get('vs_elapsed', {})
        if temporal.get('spearman') is not None:
            S.append(f"Asociacion temporal de velocidad estimada: rho={_text_number(temporal['spearman'], '+.2f')}, n={temporal['n']}; no diagnostico de fatiga ni causalidad.")
    return S


def video_profile_markdown(profile: dict | None) -> str:
    if profile is None:
        return "_Perfil no disponible: no alcanza el minimo configurado de clips unicos con estadisticas de video (30 por defecto)._"
    P = profile
    lines = [f"## Perfil de video: {P['name']}", ""]
    hl = P.get("highlights") or _highlights(P)
    lines += [f"- {s}" for s in hl[:10]]
    # detalle por rival / torneo
    if P.get("by_opponent"):
        lines += ["", "**Por rival** (n, ganados/perdidos): " + "; ".join(f"{r['opponent_name']} {r['scored']}/{r['n']}" for r in P["by_opponent"][:8])]
    if P.get("by_tournament"):
        lines += ["**Por torneo**: " + "; ".join(f"{r['tournament_id']} {r['scored']}/{r['n']}" for r in P["by_tournament"][:10])]
    if P.get("by_year"):
        lines += ["**Por ano**: " + "; ".join(f"{r['year']}: {_pct(r['scored_rate'])} (n_evaluable={r['n_evaluable']}), v.pico estimada {_text_number(r['v_peak_fwd_ms'])} m/s" for r in sorted(P["by_year"], key=lambda r: r["year"]))]
    lines += ["", "| arma | genero | formato | alcance | clips | n_evaluable | cuota clip |", "|---|---|---|---|---|---|---|"]
    for block in P.get('by_scope', []):
        lines.append('| ' + ' | '.join(str(block[c]) for c in SCOPE_COLUMNS) + f" | {block['n_clips']} | {block['n_evaluable']} | {_pct(block['touch_clip_rate'])} |")
    lines.append("Confianza: soporte heuristico no calibrado. Sin evidencia no equivale a cero; QA de presentacion no valida deteccion.")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ panel
def plot_video_profile(profile: dict, out_png: str | Path, dpi: int = 110) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import FancyArrowPatch, Rectangle
    P = profile
    GREEN, RED, GREY, BLUE = "#2a9d4f", "#d1495b", "#8d99ae", "#1f6fb2"
    fig = plt.figure(figsize=(20, 13), constrained_layout=False)
    fig.patch.set_facecolor("white")
    gs = GridSpec(3, 4, figure=fig, height_ratios=[1.0, 1.0, 1.0], hspace=0.5, wspace=0.3, left=0.075, right=0.975, top=0.90, bottom=0.14)
    pop = P.get("population") or {}
    fig.suptitle(f"{P['name']} — perfil segun el video · {P['n_clips']} clips · gana {_pct(P['scored_rate'])} de las frases · "
                 f"{P['n_opponents']} rivales · {P['n_tournaments']} torneos ({P['years'][0] if P['years'] else '?'}–{P['years'][-1] if P['years'] else '?'})"
                 + (f" · poblacion de referencia: {pop.get('n_rows')} filas" if pop else ""), fontsize=15, fontweight="bold", y=0.965)

    # (a) barras: tipos de accion con que toca / le tocan
    ax = fig.add_subplot(gs[0, 0:2])
    a_sc = (P.get("actions_scored") or {}).get("action_type") or {}; a_rc = (P.get("actions_received") or {}).get("action_type") or {}
    keys = sorted(set(a_sc) | set(a_rc), key=lambda k: -(a_sc.get(k, {}).get("n", 0) + a_rc.get(k, {}).get("n", 0)))
    y = np.arange(len(keys))
    vs = [a_sc.get(k, {}).get("n", 0) for k in keys]; vr = [a_rc.get(k, {}).get("n", 0) for k in keys]
    ax.barh(y + 0.2, vs, height=0.4, color=GREEN, label=f"con que TOCA (n={sum(vs)})")
    ax.barh(y - 0.2, vr, height=0.4, color=RED, label=f"con que LE TOCAN (n={sum(vr)})")
    for yi, a, b in zip(y, vs, vr):
        if a:
            ax.text(a + 0.2, yi + 0.2, str(a), va="center", fontsize=8, color=GREEN)
        if b:
            ax.text(b + 0.2, yi - 0.2, str(b), va="center", fontsize=8, color=RED)
    ax.set_yticks(y); ax.set_yticklabels(keys, fontsize=8.5); ax.invert_yaxis(); ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Tipos de accion (taxonomia del que puntua)", fontsize=11, fontweight="bold"); ax.grid(axis="x", alpha=0.3)
    # pie / distancia con que toca (eje x como pie de figura)
    fw = (P.get("actions_scored") or {}).get("footwork") or {}; dd = (P.get("actions_scored") or {}).get("distance") or {}
    if fw:
        ax.set_xlabel("pie al tocar: " + ", ".join(f"{k} {v['n']}" for k, v in list(fw.items())[:4]) + (" · distancia: " + ", ".join(f"{k} {v['n']}" for k, v in dd.items()) if dd else ""), fontsize=8, color="#444")

    # (b) violines vs poblacion
    raw = P.get("raw") or {}; rf = raw.get("fencer", {}); rp = raw.get("population", {})
    cols = [("dist_prep_m", "dist. prep (m)"), ("dist_touch_m", "dist. tocado (m)"), ("v_peak_fwd_ms", "v pico (m/s)"), ("reaction_s", "reaccion (s)"), ("ground_gained_m", "terreno (m)")]
    ax = fig.add_subplot(gs[0, 2:4])
    pos = 0; ticks, labels = [], []
    for c, lab in cols:
        f_v = [v for v in rf.get(c, []) if v is not None]; p_v = [v for v in rp.get(c, []) if v is not None]
        scale = max([abs(v) for v in f_v + p_v] + [1e-6])
        if p_v:
            vp = ax.violinplot([np.array(p_v) / scale], positions=[pos - 0.22], widths=0.4, showmedians=True)
            for b in vp["bodies"]:
                b.set_facecolor(GREY); b.set_alpha(0.55)
            vp["cmedians"].set_color("#333")
        if f_v:
            vf = ax.violinplot([np.array(f_v) / scale], positions=[pos + 0.22], widths=0.4, showmedians=True)
            for b in vf["bodies"]:
                b.set_facecolor(BLUE); b.set_alpha(0.7)
            vf["cmedians"].set_color("navy")
            ax.text(pos + 0.22, 1.02, f"{np.median(f_v):.2f}", ha="center", fontsize=8, color="navy")
        if p_v:
            ax.text(pos - 0.22, 1.02, f"{np.median(p_v):.2f}", ha="center", fontsize=8, color="#333")
        ticks.append(pos); labels.append(f"{lab}\n(x{scale:.2g})"); pos += 1
    ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=8); ax.set_ylim(-1.1, 1.15); ax.grid(axis="y", alpha=0.3)
    ax.set_title(f"Clip a clip: {P['name']} (azul) vs poblacion (gris); medianas arriba, eje normalizado", fontsize=10, fontweight="bold")
    ax.axhline(0, color="k", lw=0.5)

    # (c) radar vs poblacion
    ax = fig.add_subplot(gs[1, 0], polar=True)
    pm = pop.get("metrics", {}); pr = pop.get("rates", {})
    axes_def = [("iniciativa", P["initiative"]["rate"], pr.get("initiative", {}).get("pop"), (0, 1)),
                ("v. pico", P["metrics"].get("v_peak_fwd_ms", {}).get("all", {}).get("median"), pm.get("v_peak_fwd_ms", {}).get("median"), (pm.get("v_peak_fwd_ms", {}).get("p10"), pm.get("v_peak_fwd_ms", {}).get("p90"))),
                ("avanza", P["metrics"].get("frac_adv", {}).get("all", {}).get("mean"), pm.get("frac_adv", {}).get("mean"), (0, 1)),
                ("dist. prep", P["metrics"].get("dist_prep_m", {}).get("all", {}).get("median"), pm.get("dist_prep_m", {}).get("median"), (pm.get("dist_prep_m", {}).get("p10"), pm.get("dist_prep_m", {}).get("p90"))),
                ("rapidez\nreaccion", P["metrics"].get("reaction_s", {}).get("all", {}).get("median"), pm.get("reaction_s", {}).get("median"), (pm.get("reaction_s", {}).get("p90"), pm.get("reaction_s", {}).get("p10"))),
                ("terreno\nganado", P["metrics"].get("ground_gained_m", {}).get("all", {}).get("mean"), pm.get("ground_gained_m", {}).get("mean"), (pm.get("ground_gained_m", {}).get("p10"), pm.get("ground_gained_m", {}).get("p90"))),
                ("precision\n(sin blanca)", (1 - P["white_light"]["rate"]) if P["white_light"]["rate"] is not None else None, (1 - pr["white_light"]["pop"]) if pr.get("white_light", {}).get("pop") is not None else None, (0.5, 1)),
                ("clips\na favor", P["scored_rate"], pr.get("scored", {}).get("pop"), (0, 1))]
    def norm(v, lo, hi):
        if v is None or lo is None or hi is None or lo == hi:
            return np.nan
        return float(np.clip((v - lo) / (hi - lo), 0, 1))
    labs = [a[0] for a in axes_def]
    vf = [norm(a[1], a[3][0], a[3][1]) for a in axes_def]; vp = [norm(a[2], a[3][0], a[3][1]) for a in axes_def]
    ang = np.linspace(0, 2 * np.pi, len(labs), endpoint=False).tolist()
    ax.plot(ang + ang[:1], vp + vp[:1], color=GREY, lw=1.5, label="poblacion"); ax.fill(ang + ang[:1], vp + vp[:1], color=GREY, alpha=0.25)
    ax.plot(ang + ang[:1], vf + vf[:1], color=BLUE, lw=2, label=P["name"]); ax.fill(ang + ang[:1], vf + vf[:1], color=BLUE, alpha=0.25)
    ax.set_xticks(ang); ax.set_xticklabels(labs, fontsize=8); ax.set_yticks([0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels([]); ax.set_ylim(0, 1)
    ax.set_title("Radar vs poblacion (ejes escalados p10–p90 pobl.)", fontsize=10, fontweight="bold", pad=16); ax.legend(fontsize=7.5, loc="upper right", bbox_to_anchor=(1.35, 1.12))

    # (d) rendimiento por accion propia + por lado + iniciativa
    ax = fig.add_subplot(gs[1, 1])
    ba = [r for r in P["by_own_action"] if r.get("n_evaluable", 0) >= 3][:8]
    if ba:
        y = np.arange(len(ba))
        ax.barh(y, [r["scored"] for r in ba], color=GREEN, label="ganados"); ax.barh(y, [r["lost"] for r in ba], left=[r["scored"] for r in ba], color=RED, label="perdidos")
        for yi, r in zip(y, ba):
            ax.text(r["n"] + 0.2, yi, f"{_pct(r['scored_rate'])}", va="center", fontsize=8)
        ax.set_yticks(y); ax.set_yticklabels([r["action_type"] for r in ba], fontsize=8); ax.invert_yaxis(); ax.legend(fontsize=7.5, loc="lower right")
    ax.set_title("Rendimiento por accion PROPIA (clip_stats)", fontsize=10, fontweight="bold"); ax.grid(axis="x", alpha=0.3)
    ini = P["initiative"]
    ax.text(0.5, -0.22, f"inicia {_pct(ini['rate'])} de las acciones · gana {_pct(ini['scored_rate_when_initiating'])} cuando inicia / {_pct(ini['scored_rate_when_not_initiating'])} cuando no"
            + " · " + " / ".join(f"lado {r['side']}: {_pct(r['scored_rate'])} (n={r['n']})" for r in P["by_side"]), transform=ax.transAxes, ha="center", fontsize=7.5, color="#333")

    # (e) linea de tiempo del asalto por periodo (OCR)
    ax = fig.add_subplot(gs[1, 2:4])
    C = P.get("clock") or {}
    tl = C.get("timeline") or []
    if tl:
        bm = C.get("by_bout_minute") or []
        mins = [r["minute"] for r in bm]
        ax.bar([m - 0.5 - 0.2 for m in mins], [r["scored"] for r in bm], width=0.4, color=GREEN, label="toca")
        ax.bar([m - 0.5 + 0.2 for m in mins], [r["received"] for r in bm], width=0.4, color=RED, label="le tocan")
        for p in (1, 2):
            ax.axvline(3 * p, color="k", lw=1, ls="--")
        ymax = max([max(r["scored"], r["received"]) for r in bm] + [1])
        for p, r in enumerate(C.get("by_period") or [], start=0):
            ax.text(3 * (r["period"] - 1) + 1.5, ymax * 1.24, f"P{r['period']}: gana {_pct(r['scored_rate'])} (n={r['n']})", ha="center", fontsize=8.5, fontweight="bold")
        ax.set_xlim(0, 9); ax.set_ylim(0, ymax * 1.42); ax.set_xticks(range(0, 10)); ax.set_xlabel("minuto del asalto (3 periodos x 3 min; reloj OCR)", fontsize=9)
        ax.set_ylabel("tocados"); ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.80))
        # velocidad pico vs tiempo (eje secundario)
        ax2 = ax.twinx()
        xs = [t["elapsed_s"] / 60 for t in tl if t["v_peak"] is not None]; ys = [t["v_peak"] for t in tl if t["v_peak"] is not None]
        cs = [GREEN if t["scored"] else RED for t in tl if t["v_peak"] is not None]
        ax2.scatter(xs, ys, s=14, c=cs, alpha=0.6, marker="o", edgecolor="none")
        if len(xs) >= 5:
            co = np.polyfit(xs, ys, 1); xx = np.linspace(0, 9, 10); ax2.plot(xx, np.polyval(co, xx), color=BLUE, lw=1.5, ls="-")
            fv = (C.get("fatigue", {}).get("v_peak_fwd_ms", {}) or {}).get("vs_elapsed", {})
            ax2.text(0.99, 0.97, f"Asociacion temporal: rho={_text_number(fv.get('spearman'), '+.2f')} (n={fv.get('n', 0)}), no fatiga", transform=ax2.transAxes, ha="right", va="top", fontsize=8, color=BLUE)
        ax2.set_ylabel("v. pico (m/s)", color=BLUE, fontsize=9)
        tp = C.get("tempo")
        ttl = f"Tiempo del asalto (OCR, {C['n_with_clock']}/{P['n_clips']} clips con reloj)"
        if tp:
            ttl += f" · ritmo {tp['touches_per_min']:.1f} tocados/min de reloj"
        ax.set_title(ttl, fontsize=10, fontweight="bold")
    else:
        ax.text(0.5, 0.5, "sin datos de reloj (OCR)", ha="center", va="center"); ax.set_axis_off()

    # (f) mapa de terreno
    ax = fig.add_subplot(gs[2, 0:2])
    terr = P.get("terrain") or []
    if terr:
        L = max([abs(t["x0"]) for t in terr] + [abs(t["x1"]) for t in terr] + [3.0]) + 0.3
        ax.add_patch(Rectangle((-L, -0.5), 2 * L, len(terr) + 1, facecolor="#f3efe6", edgecolor="none", zorder=0))
        ax.axvline(0, color="#999", lw=1, ls="--"); ax.axvline(-2, color="#bbb", lw=0.8, ls=":"); ax.axvline(2, color="#bbb", lw=0.8, ls=":")
        order = sorted(range(len(terr)), key=lambda i: terr[i]["x0"])
        for k, i in enumerate(order):
            t = terr[i]; col = GREEN if t["scored"] is True else RED if t["scored"] is False else GREY
            ax.add_patch(FancyArrowPatch((t["x0"], k), (t["x1"], k), arrowstyle="-|>", mutation_scale=8, color=col, lw=1.2, alpha=0.8))
            ax.plot(t["x0"], k, "o", ms=2.5, color=col, alpha=0.8)
        ax.set_ylim(-0.5, len(terr) + 0.5); ax.set_xlim(-L, L); ax.set_yticks([])
        ax.set_xlabel("posicion en el encuadre (m desde el centro de la camara; vista canonica: la tiradora avanza hacia +x). punto = guardia, punta de flecha = tocado", fontsize=8.5)
        g = P["ground"]
        ax.set_title(f"Terreno estimado en encuadre (no pista): {len(terr)} clips · avanza {_pct(g['frac_gained'])} / retrocede {_pct(g['frac_ceded'])} · media {_text_number(g['mean_m'], '+.2f')} m", fontsize=10, fontweight="bold")
        ax.plot([], [], color=GREEN, label="toca"); ax.plot([], [], color=RED, label="le tocan"); ax.legend(fontsize=8, loc="upper left")
    else:
        ax.set_axis_off()

    # (g) rivales / torneos / anos + frases
    ax = fig.add_subplot(gs[2, 2])
    bo = [row for row in P.get("by_opponent", []) if row.get('n_evaluable', 0) > 0][:8]
    if bo:
        y = np.arange(len(bo))
        ax.barh(y, [r["scored"] for r in bo], color=GREEN); ax.barh(y, [r["lost"] for r in bo], left=[r["scored"] for r in bo], color=RED)
        ax.set_yticks(y); ax.set_yticklabels([r["opponent_name"] for r in bo], fontsize=8); ax.invert_yaxis()
        for yi, r in zip(y, bo):
            ax.text(r["n"] + 0.2, yi, _pct(r["scored_rate"]), va="center", fontsize=8)
    ax.set_title("Por rival (ganados / perdidos)", fontsize=10, fontweight="bold"); ax.grid(axis="x", alpha=0.3)
    ax = fig.add_subplot(gs[2, 3])
    by = sorted([row for row in P.get("by_year", []) if _f(row.get('scored_rate')) is not None], key=lambda r: r["year"])
    if by:
        x = [r["year"] for r in by]
        ax.bar(x, [r["scored_rate"] for r in by], color=BLUE, alpha=0.7, width=0.6)
        for r in by:
            ax.text(r["year"], r["scored_rate"] + 0.02, f"n={r['n']}", ha="center", fontsize=8)
        ax.axhline(0.5, color="k", lw=0.6, ls="--"); ax.set_ylim(0, 1.1); ax.set_xticks(x); ax.set_ylabel("fraccion de frases ganadas")
        ax2 = ax.twinx(); ax2.plot(x, [r["v_peak_fwd_ms"] for r in by], "o-", color="#e07a1f"); ax2.set_ylabel("v. pico media (m/s)", color="#e07a1f", fontsize=8)
    ax.set_title("Tendencia por ano (barras: % ganadas; linea: v. pico)", fontsize=10, fontweight="bold")
    # frases clave
    hl = (P.get("highlights") or [])[1:8]
    import textwrap
    txt = "\n".join("• " + textwrap.shorten(s, 230, placeholder=" …") for s in hl)
    fig.text(0.075, 0.008, txt, fontsize=8, va="bottom", ha="left", color="#222", linespacing=1.35,
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#f7f7f7", edgecolor="#cccccc"))
    out_png = Path(out_png); out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi); plt.close(fig)
    return out_png


# ------------------------------------------------------------------------------------------------ validacion de coherencia
def validate_coherence(clipstats_df: pd.DataFrame, manifest_df: pd.DataFrame | None, ocr_df: pd.DataFrame | None, name: str | None = None) -> dict:
    """(1) side del tirador en clip_stats == lado del manifiesto (fotl/fotr); (2) 'scored' == (touch == lado);
    (3) reloj OCR monotono dentro de cada asalto (bout_id, por phrase_idx): no crece dentro de un periodo, los periodos no
    decrecen; (4) marcador OCR antes del tocado == marcador del manifiesto - tocado; (5) nombres OCR == manifiesto."""
    out = {'reference_note': 'Coherencia con etiquetas provisionales; no exactitud independiente ni resultado final de asalto.'}
    cs = clipstats_df.copy()
    if {'clip_id', 'fencer_name'} <= set(cs.columns):
        cs = cs.drop_duplicates(['clip_id', 'fencer_name'])
    if name is not None:
        cs = cs[cs["fencer_name"] == name]
    if manifest_df is not None and len(cs):
        man = manifest_df.drop_duplicates("clip_id").set_index("clip_id")
        j = cs.join(man[["fotl_name", "fotr_name", "touch"]].add_prefix("man_"), on="clip_id")
        exp_side = np.where(j["fencer_name"] == j["man_fotl_name"], "L", np.where(j["fencer_name"] == j["man_fotr_name"], "R", None))
        known_side = pd.Series(exp_side, index=j.index).notna() & j.side.isin(['L', 'R'])
        ok_side = pd.Series(exp_side == j["side"].values, index=j.index) & known_side
        out["side_vs_manifest"] = {"n": int(len(j)), "n_evaluable": int(known_side.sum()), "ok": int(ok_side.sum()),
                                    "frac_ok": _f(ok_side.sum() / known_side.sum()) if known_side.any() else None,
                                    "mismatch_clips": list(j.loc[known_side & ~ok_side, "clip_id"].astype(str))[:10]}
        exp_scored = j.man_touch.eq(j.side.map({'L': 'left', 'R': 'right'}))
        sc = _bool(j["scored"])
        evaluated = known_side & j.man_touch.isin(['left', 'right']) & sc.notna()
        ok_sc = sc.eq(exp_scored.astype(float)) & evaluated
        out["scored_vs_touch"] = {"n": int(evaluated.sum()), "n_evaluable": int(evaluated.sum()), "ok": int(ok_sc.sum()),
                                  "frac_ok": _f(ok_sc.sum() / evaluated.sum()) if evaluated.any() else None,
                                  "mismatch_clips": list(j.loc[evaluated & ~ok_sc, "clip_id"].astype(str))[:10]}
        # luz de color del lado que puntua encendida (lamp_on) y arbitro
        if "lamp_on" in j:
            lamp = _bool(j["lamp_on"])
            out["lamp_on_when_scored"] = {"n": int((sc == 1).sum()), "frac_lamp_on": _f(lamp[sc == 1].mean()) if (sc == 1).any() else None,
                                          "frac_lamp_on_when_received": _f(lamp[sc == 0].mean()) if (sc == 0).any() else None}
        if "ref_correct" in j:
            rc = _bool(j["ref_correct"]).dropna()
            out["referee_rules_vs_touch"] = {"n": int(len(rc)), "frac_ok": _f(rc.mean()) if len(rc) else None}
    if ocr_df is not None and len(ocr_df):
        oc = ocr_df.drop_duplicates("clip_id").copy()
        mcols = [c for c in ("man_bout_id", "man_phrase_idx", "man_touch", "man_left_score", "man_right_score", "man_fotl_name", "man_fotr_name") if c in oc.columns]
        if "man_bout_id" not in oc.columns and manifest_df is not None:
            man = manifest_df.drop_duplicates("clip_id").set_index("clip_id")
            oc = oc.join(man[["bout_id", "phrase_idx", "touch", "left_score", "right_score", "fotl_name", "fotr_name"]].add_prefix("man_"), on="clip_id")
        oc["clock"] = _num(oc["clock_s_at_touch"]); oc["per"] = _num(oc["period"]); oc["ph"] = _num(oc["man_phrase_idx"])
        out["clock_impossible"] = {"n": int((oc["clock"] > PERIOD_S).sum()), "clips": list(oc.loc[oc["clock"] > PERIOD_S, "clip_id"].astype(str))[:10]}
        oc.loc[oc["clock"] > PERIOD_S, "clock"] = np.nan
        viol, pairs, bouts = [], 0, 0
        for bid, d in oc[oc["clock"].notna() & oc["man_bout_id"].notna()].groupby("man_bout_id"):
            d = d.sort_values("ph")
            if len(d) < 2:
                continue
            bouts += 1
            for (_, a), (_, b) in zip(d.iloc[:-1].iterrows(), d.iloc[1:].iterrows()):
                pairs += 1
                pa, pb = a["per"], b["per"]
                if np.isfinite(pa) and np.isfinite(pb) and pb < pa:
                    viol.append({"bout_id": bid, "clips": [a["clip_id"], b["clip_id"]], "why": f"periodo baja {int(pa)}->{int(pb)}", "clock": [a["clock"], b["clock"]], "phrase": [a["ph"], b["ph"]]})
                elif (not np.isfinite(pa) or not np.isfinite(pb) or pb == pa) and b["clock"] > a["clock"] + 1:
                    viol.append({"bout_id": bid, "clips": [a["clip_id"], b["clip_id"]], "why": f"reloj sube {a['clock']:.0f}->{b['clock']:.0f} s en el mismo periodo", "clock": [a["clock"], b["clock"]], "phrase": [a["ph"], b["ph"]]})
        out["clock_monotone"] = {"n_bouts": bouts, "n_pairs": pairs, "n_violations": len(viol), "frac_ok": _f(1 - len(viol) / pairs) if pairs else None, "violations": viol[:15]}
        out["clock_coverage"] = {"n": int(len(oc)), "with_clock": int(oc["clock"].notna().sum()), "with_period": int(oc["per"].notna().sum())}
        if "score_ok" in oc:
            s = _bool(oc["score_ok"]).dropna()
            out["score_before_vs_manifest"] = {"n": int(len(s)), "frac_ok": _f(s.mean()) if len(s) else None}
        if "name_ok_L" in oc:
            out["names_vs_manifest"] = {"n": int(len(oc)), "frac_ok_L": _f(_bool(oc["name_ok_L"]).mean()), "frac_ok_R": _f(_bool(oc["name_ok_R"]).mean())}
        # (1b) lado del tirador SEGUN EL VIDEO: apellido en la caja de nombre izquierda o derecha del overlay (OCR difuso)
        if name is not None and "ocr_name_L" in oc and "man_fotl_name" in oc:
            import difflib, unicodedata
            def norm(s):
                s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().upper()
                return re.sub(r"[^A-Z ]", " ", s)
            sur = norm(name).split()[-1]
            def has(s):
                toks = [t for t in norm(s).split() if len(t) >= 3]
                return any(sur in t or difflib.SequenceMatcher(None, sur, t).ratio() >= 0.75 for t in toks)
            side_ocr = np.where(oc["ocr_name_L"].map(has) & ~oc["ocr_name_R"].map(has), "L", np.where(oc["ocr_name_R"].map(has) & ~oc["ocr_name_L"].map(has), "R", None))
            side_man = np.where(oc["man_fotl_name"] == name, "L", np.where(oc["man_fotr_name"] == name, "R", None))
            det = pd.Series(side_ocr != None, index=oc.index)  # noqa: E711
            ok = pd.Series((side_ocr == side_man) & det.values, index=oc.index)
            out["side_from_ocr_names_vs_manifest"] = {"n": int(len(oc)), "n_determined": int(det.sum()), "ok": int(ok.sum()), "frac_ok_of_determined": _f(ok.sum() / max(det.sum(), 1)),
                                                      "mismatch_clips": list(oc.loc[det & ~ok, "clip_id"].astype(str))[:10]}
        # (2b) tocado SEGUN EL VIDEO: lado cuyo marcador sube tras el tocado (OCR) == touch del manifiesto
        if "score_after_L" in oc and "man_touch" in oc:
            bL, bR, aL, aR = (_num(oc[c]) for c in ("score_before_L", "score_before_R", "score_after_L", "score_after_R"))
            shown = aL.notna() & aR.notna() & bL.notna() & bR.notna() & ((aL != bL) | (aR != bR))
            side_v = np.where((aL > bL) & (aR == bR), "left", np.where((aR > bR) & (aL == bL), "right", None))
            det = pd.Series(shown.values & (side_v != None), index=oc.index)  # noqa: E711
            ok = pd.Series((side_v == oc["man_touch"].values) & det.values, index=oc.index)
            out["touch_from_ocr_score_change_vs_manifest"] = {"n": int(len(oc)), "n_determined": int(det.sum()), "ok": int(ok.sum()), "frac_ok_of_determined": _f(ok.sum() / max(det.sum(), 1)),
                                                              "mismatch_clips": list(oc.loc[det & ~ok, "clip_id"].astype(str))[:10]}
    return out


if __name__ == "__main__":
    print(__doc__)
