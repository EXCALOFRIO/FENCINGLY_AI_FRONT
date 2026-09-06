"""bout_time.py -- observaciones de reloj OCR y clips, separadas por formato y alcance.

Entrada: clock_s_at_touch, period, score_before_L/R, clock_running_s, idx_t_touch_s y man_*.
from_notebook conserva metadata declarada; touch_features delega el contexto a bout_formats/fencer_stats.
clock_s es una lectura observada. elapsed_s requiere formato individual o relevo, periodo y arma compatibles;
un contexto desconocido no se convierte en nueve minutos ni un periodo ausente se convierte en uno.

Las tasas se refieren a clips unicos con etiqueta left/right; los dobles no son derrotas de ambos tiradores.
El ritmo usa eventos atomicos adyacentes, no diferencias de phrase_idx ni longitud de seq.
Un reloj a cero no demuestra finalizacion. population_time exige evidencia suficiente del ganador individual.
fatigue sobrevive como alias de temporal_associations: asociaciones descriptivas, no diagnosticos.

fencer_time_profile conserva el minimo de 30 clips unicos con reloj. Figuras: plot_bout_timeline y
plot_minute_winrate devuelven Figure y solo guardan cuando out_path se proporciona.
"""
from __future__ import annotations
import ast, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
from . import bout_formats as BF, fencer_stats as FS
from .psychology import SCOPE_COLUMNS, reporting_manifest, scope_frame, scope_mask

import os
HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("FENCINGLY_WORK", "work"))
OCR_DIR = WORK / "ocr"          # csv de OCR por carpeta (ocr_<carpeta>.csv); en el notebook el OCR va en npz/overlay_ocr.csv
PERIOD_S = 180


def _col(frame, name, default=np.nan):
    return frame[name] if name in frame else pd.Series(default, index=frame.index)


def elapsed_clock(period, clock_s, bout_format="unknown", statistics_scope="unknown", weapon="unknown"):
    p = BF.integer(period, 1, 3)
    try:
        c = float(clock_s)
    except (TypeError, ValueError):
        return np.nan
    if p is None or not np.isfinite(c) or not 0 <= c <= PERIOD_S or weapon not in ("foil", "epee"):
        return np.nan
    if bout_format == "individual_15" and statistics_scope == "individual":
        return (p - 1) * PERIOD_S + PERIOD_S - c
    if p == 1 and ((bout_format == "individual_5" and statistics_scope == "individual") or (bout_format == "team_relay" and statistics_scope == "relay")):
        return PERIOD_S - c
    return np.nan


def _manifest_frame(frame):
    out = frame.copy()
    for col in ("bout_id", "phrase_idx", "left_score", "right_score", "touch", "fotl_name", "fotr_name", "tournament_id"):
        if "man_" + col in out:
            out[col] = out["man_" + col]
    return reporting_manifest(out)


def _parse_list(x):
    if isinstance(x, (list, tuple)):
        return list(x)
    if isinstance(x, str) and x.startswith("["):
        try:
            return list(ast.literal_eval(x))
        except Exception:  # noqa: BLE001
            return None
    return None


# --------------------------------------------------------------------------------------------- carga
def load_ocr(ocr_dir: str | Path = OCR_DIR, index_dirs: dict | None = None) -> pd.DataFrame:
    """Concatena ocr/ocr_*.csv; completa idx_t_touch_s / n_valid_lights / dt_ms desde los index.csv de luces si faltan
    (el csv de Volpi reutilizado no los trae)."""
    ocr_dir = Path(ocr_dir)
    parts = []
    for p in sorted(ocr_dir.glob("ocr_*.csv")):
        d = pd.read_csv(p, low_memory=False)
        d["folder"] = p.stem.replace("ocr_", "")
        parts.append(d)
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    if index_dirs is None:
        index_dirs = {"npz": WORK / "npz" / "index.csv"}
        if (WORK / "npz_media").is_dir():
            index_dirs.update({d.name: d / "index.csv" for d in (WORK / "npz_media").glob("*") if (d / "index.csv").is_file()})
    idx = []
    for f, p in index_dirs.items():
        if Path(p).is_file():
            i = pd.read_csv(p, low_memory=False)[["clip_id", "t_touch_s", "n_valid_lights", "dt_ms", "clock_running_s"]]
            i["folder"] = f; idx.append(i)
    if idx:
        idx = pd.concat(idx, ignore_index=True).drop_duplicates(["clip_id", "folder"])
        df = df.merge(idx, on=["clip_id", "folder"], how="left", suffixes=("", "_idx"))
        for c in ("t_touch_s", "n_valid_lights", "dt_ms"):
            if f"idx_{c}" in df.columns:
                df[f"idx_{c}"] = df[f"idx_{c}"].fillna(df[c])
            else:
                df[f"idx_{c}"] = df[c]
        if "clock_running_s_idx" in df.columns:
            df["clock_running_s"] = df["clock_running_s"].where(df["clock_running_s"].notna(), df["clock_running_s_idx"])
    df["weapon"] = _col(df, "weapon", "unknown").fillna("unknown")
    return df


def from_notebook(ocr_df: pd.DataFrame, index_df: pd.DataFrame) -> pd.DataFrame:
    """Adapta el `npz/overlay_ocr.csv` de la Parte 1 (salida de overlay_ocr.read_overlay por clip) + `npz/index.csv`
    (luces + manifiesto) al formato que espera `touch_features` (columnas man_*, score_before_L/R, idx_t_touch_s...)."""
    d = ocr_df.copy()
    if "score_before" in d.columns and "score_before_L" not in d.columns:
        sb = d["score_before"].apply(_parse_list)
        d["score_before_L"] = sb.apply(lambda v: v[0] if v and len(v) == 2 else np.nan)
        d["score_before_R"] = sb.apply(lambda v: v[1] if v and len(v) == 2 else np.nan)
    cols = {"touch": "man_touch", "left_score": "man_left_score", "right_score": "man_right_score", "bout_id": "man_bout_id",
            "phrase_idx": "man_phrase_idx", "fotl_name": "man_fotl_name", "fotr_name": "man_fotr_name", "tournament_id": "man_tournament_id",
            "t_touch_s": "idx_t_touch_s", "n_valid_lights": "idx_n_valid_lights", "dt_ms": "idx_dt_ms"}
    fields = list(cols) + ["clock_running_s", "year", "gender", "weapon", "bout_format", "format_source", "event_format", "event_type",
                            "target_score", "start_left", "start_right", "end_left", "end_right", "relay_index", "match_id", "source_bout_id",
                            "is_complete", "winner_side", "completion_reason", "comp_type_es", "bout_to", "relay_idx", "team_match_id"]
    keep = ["clip_id"] + [c for c in fields if c in index_df.columns]
    idx = index_df[keep].drop_duplicates("clip_id").rename(columns=cols)
    d = d.drop(columns=[c for c in d.columns if c in idx.columns and c != "clip_id"], errors="ignore").merge(idx, on="clip_id", how="left")
    for c in ("man_left_score", "man_right_score", "man_phrase_idx"):
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    if "clock_running_s" not in d.columns:
        d["clock_running_s"] = None
    d["folder"] = d.get("folder", "npz"); d["weapon"] = d.get("weapon", "unknown")
    return d


# --------------------------------------------------------------------------------------------- por tocado
def touch_features(df: pd.DataFrame) -> pd.DataFrame:
    """Anade las variables temporales por tocado (ver cabecera). Requiere man_bout_id, man_phrase_idx, man_touch,
    man_left_score/right_score (marcador DESPUES del tocado)."""
    d = df.copy()
    raw = _manifest_frame(d)
    bouts = FS.bouts_table(raw).set_index("bout_id")
    for col in ("bout_id", "phrase_idx", "left_score", "right_score", "touch", "fotl_name", "fotr_name", "tournament_id"):
        d["man_" + col] = raw[col]
    for col in SCOPE_COLUMNS + ["target_score", "is_complete", "sequence_complete", "format_source", "identity_confidence"]:
        d[col] = d.man_bout_id.map(bouts[col])
    d = scope_frame(d)
    d["clock_s"] = pd.to_numeric(_col(d, "clock_s_at_touch"), errors="coerce")
    d["period"] = _col(d, "period").map(lambda v: BF.integer(v, 1, 3)).astype(float)
    # reloj fuera de 0..180 no compatible con periodos de 3 min; no demuestra finalizacion del asalto
    d.loc[~d.clock_s.between(0, PERIOD_S), "clock_s"] = np.nan
    d["has_clock"] = d.clock_s.notna()
    d["elapsed_s"] = [elapsed_clock(p, c, f, s, w) for p, c, f, s, w in zip(d.period, d.clock_s, d.bout_format, d.statistics_scope, d.weapon)]
    d["clock_scope"] = np.where(d.elapsed_s.notna(), d.statistics_scope, "unknown")
    d["elapsed_known"] = d.elapsed_s.notna()
    last_minute = d.bout_format.map({"individual_15": 8, "individual_5": 2, "team_relay": 2})
    d["minute"] = np.minimum(np.floor(d.elapsed_s / 60), last_minute)
    d["last_minute_period"] = d.has_clock & (d.clock_s <= 60)
    final_period = (d.bout_format.eq("individual_15") & d.period.eq(3)) | (d.bout_format.eq("individual_5") & d.period.eq(1))
    d["last_minute_bout"] = d.elapsed_known & final_period & (d.clock_s <= 60)
    d["last30_period"] = d.has_clock & (d.clock_s <= 30)
    # marcador antes del tocado (manifiesto) y estado
    single = d.man_touch.isin(["left", "right"])
    double = d.man_touch.eq("double") & d.weapon.eq("epee")
    tl = (d.man_touch.eq("left") | double).astype(int); tr = (d.man_touch.eq("right") | double).astype(int)
    d["man_left_score"] = d.man_left_score.map(BF.integer).astype(float)
    d["man_right_score"] = d.man_right_score.map(BF.integer).astype(float)
    d["before_L"] = (d.man_left_score - tl).where(single | double); d["before_R"] = (d.man_right_score - tr).where(single | double)
    invalid = (d.before_L < 0) | (d.before_R < 0)
    d.loc[invalid, ["before_L", "before_R"]] = np.nan
    d["total_before"] = d.before_L + d.before_R
    d["diff_LR_before"] = d.before_L - d.before_R
    d["tied_before"] = d.diff_LR_before == 0
    left_ocr = pd.to_numeric(_col(d, "score_before_L"), errors="coerce")
    right_ocr = pd.to_numeric(_col(d, "score_before_R"), errors="coerce")
    sread = left_ocr.notna() & right_ocr.notna() & d.before_L.notna() & d.before_R.notna()
    d["score_ocr_ok"] = ((left_ocr == d.before_L) & (right_ocr == d.before_R)).astype(float).where(sread)
    # reloj a cero o empate en periodo final conocido: observaciones, no resultado ni prioridad inferidos
    d["time_expired"] = d.has_clock & (d.clock_s <= 0)
    d["tie_endgame"] = d.last_minute_bout & d.tied_before
    # duracion de la frase: allez (inicio del reloj corriendo) -> luz
    cr = _col(d, "clock_running_s").apply(_parse_list)
    d["allez_s"] = pd.to_numeric(cr.apply(lambda v: v[0] if v and len(v) == 2 else np.nan), errors="coerce")
    d["halte_s"] = pd.to_numeric(cr.apply(lambda v: v[1] if v and len(v) == 2 else np.nan), errors="coerce")
    d["phrase_dur_s"] = pd.to_numeric(_col(d, "idx_t_touch_s"), errors="coerce") - d.allez_s
    d.loc[(d.phrase_dur_s < 0) | (d.phrase_dur_s > 60), "phrase_dur_s"] = np.nan
    # ritmo: clips consecutivos del mismo asalto y periodo con delta de marcador y reloj decreciente
    event_rows = []
    for bid, row in bouts.iterrows():
        for event in row.events:
            event_rows.append(dict(man_bout_id=bid, man_left_score=event["end_left"], man_right_score=event["end_right"], event_kind=event["kind"]))
    keys = ["man_bout_id", "man_left_score", "man_right_score"]
    events = pd.DataFrame(event_rows, columns=keys + ["event_kind"])
    d = d.drop(columns=["event_kind"], errors="ignore").merge(events.drop_duplicates(keys), on=keys, how="left")
    d = d.sort_values(["man_bout_id", "man_phrase_idx"]).reset_index(drop=True)
    g = d.groupby("man_bout_id", sort=False)
    prev_clock = g.clock_s.shift(1); prev_period = g.period.shift(1); prev_total = g.man_left_score.shift(1) + g.man_right_score.shift(1)
    prev_diff = g.man_left_score.shift(1) - g.man_right_score.shift(1)
    dscore = d.man_left_score + d.man_right_score - prev_total   # puntos observados entre extremos; no longitud de seq
    dclock = prev_clock - d.clock_s
    adjacent = (d.before_L == g.man_left_score.shift(1)) & (d.before_R == g.man_right_score.shift(1))
    ok = d.has_clock & prev_clock.notna() & (prev_period == d.period) & adjacent & d.event_kind.isin(["single", "double"]) & (dclock > 0) & (dscore > 0)
    d["gap_s"] = np.where(ok, dclock / dscore.where(dscore > 0), np.nan)          # segundos de reloj por tocado
    d["pace_tpm"] = np.where(ok, 60.0 * dscore / dclock.where(dclock > 0), np.nan)   # tocados por minuto de reloj
    d["prev_diff_LR"] = prev_diff
    d["n_between"] = np.where(ok, dscore, np.nan)
    d["touch_label_known"] = d.man_touch.isin(["left", "right"])
    return d


# --------------------------------------------------------------------------------------------- coherencia
def coherence(d: pd.DataFrame) -> dict:
    """Legibilidad y coherencia del OCR: por carpeta/torneo % reloj legible, % periodo, % marcador == manifiesto;
    monotonia del reloj dentro del asalto (clips consecutivos del mismo periodo: el reloj no sube) y del periodo."""
    d = d.copy()
    for col in ("folder", "man_tournament_id"):
        d[col] = _col(d, col, "unknown").fillna("unknown")
    d = d.drop_duplicates("clip_id")
    out = {"n_clips": int(d.clip_id.nunique()), "clock_readable": float(d.clock_s.notna().mean()), "period_readable": float(d.period.notna().mean()),
           "score_match": float(d.score_ocr_ok.dropna().mean()) if d.score_ocr_ok.notna().any() else np.nan,
           "score_read": float(d.score_ocr_ok.notna().mean()), "n_evaluable": int(d.score_ocr_ok.notna().sum()),
           "confidence_kind": "heuristic_support_not_calibrated", "note": "Coherencia con metadatos, no exactitud validada de forma independiente."}
    rows = []
    for (f, t), g in d.groupby(["folder", "man_tournament_id"]):
        rows.append(dict(folder=f, tournament=t, n=len(g), clock_readable=g.clock_s.notna().mean(), period_readable=g.period.notna().mean(),
                         score_match=g.score_ocr_ok.dropna().mean() if g.score_ocr_ok.notna().any() else np.nan,
                         clock_conf_mean=pd.to_numeric(_col(g, "clock_conf"), errors="coerce").mean()))
    out["by_tournament"] = pd.DataFrame(rows)
    # monotonia
    dd = d.sort_values(["man_bout_id", "man_phrase_idx"])
    g = dd.groupby("man_bout_id", sort=False)
    pc, pp = g.clock_s.shift(1), g.period.shift(1)
    same = dd.has_clock & pc.notna() & (pp == dd.period)
    viol_clock = same & (dd.clock_s > pc + 1)   # tolerancia 1 s
    per_ok = dd.period.notna() & pp.notna()
    viol_period = per_ok & (dd.period < pp)
    out["pairs_same_period"] = int(same.sum()); out["clock_monotonic_violations"] = int(viol_clock.sum())
    out["clock_monotonic_rate"] = float(1 - viol_clock.sum() / same.sum()) if same.sum() else np.nan
    out["pairs_period"] = int(per_ok.sum()); out["period_violations"] = int(viol_period.sum())
    # columnas opcionales (el csv del notebook no trae clock_conf / clock_at_touch): solo las presentes
    viol_cols = [c for c in ("clip_id", "man_bout_id", "man_phrase_idx", "period", "clock_at_touch", "clock_conf", "score_before_L", "score_before_R") if c in dd.columns]
    out["violations"] = dd.loc[viol_clock | viol_period, viol_cols]
    # tiempos por periodo: un asalto de 15 dura <= 9 min de reloj
    out["elapsed_gt_9min"] = int((d.elapsed_s > 9 * 60).sum())
    return out


# --------------------------------------------------------------------------------------------- por tirador
def _side_of(d: pd.DataFrame, name: str) -> pd.Series:
    return np.where(d.man_fotl_name == name, "left", np.where(d.man_fotr_name == name, "right", None))


def _rate(num, den):
    return float(num) / float(den) if den and den > 0 else np.nan


def _wr(sub: pd.Series):
    values = pd.to_numeric(sub, errors="coerce").dropna()
    return dict(rate=float(values.mean()) if len(values) else np.nan, n=int(len(values)), n_evaluable=int(len(values)), n_observed=int(len(sub)))


def fencer_time_profile(d: pd.DataFrame, name: str, clip_stats: pd.DataFrame | None = None, min_clips: int = 30) -> dict:
    """Perfil temporal de un tirador: solo sus clips con reloj (>= min_clips)."""
    d = scope_frame(d)
    side = _side_of(d, name)
    f = d[pd.Series(side, index=d.index).notna()].copy()
    f["side"] = side[pd.Series(side, index=d.index).notna()]
    f = f[f.clip_id.map(BF.present).astype(bool)].drop_duplicates("clip_id")
    f["own"] = f.man_touch.eq(f.side).astype(float).where(f.man_touch.isin(["left", "right"]))
    f["my_before"] = np.where(f.side == "left", f.before_L, f.before_R); f["op_before"] = np.where(f.side == "left", f.before_R, f.before_L)
    f["diff_before"] = f.my_before - f.op_before
    fc = f[f.has_clock]
    prof = {"name": name, "n_clips": int(f.clip_id.nunique()), "n_clips_clock": int(fc.clip_id.nunique()),
            "share_all": _wr(f.own)["rate"], "touch_clip_rate": _wr(f.own)["rate"], "touch_clip_n": int(f.own.notna().sum()),
            "n_evaluable": int(fc.own.notna().sum()), "n_elapsed_known": int(fc.elapsed_s.notna().sum()), "by_period": {}, "by_minute": {},
            "source": "observed_clip_labels_and_ocr", "eligible": len(fc) >= min_clips,
            "note": "Observaciones de muestra; las cuotas son de clips etiquetados, no victorias de asalto. El reloj no demuestra finalizacion."}
    prof["by_scope"] = [{**dict(zip(SCOPE_COLUMNS, scope)), "n_clips": len(group), "n_evaluable": int(group.own.notna().sum()),
                         "touch_clip_rate": _wr(group.own)["rate"], "by_period": {int(p): _wr(g.own) for p, g in group.groupby("period")},
                         "by_minute": {int(m): _wr(g.own) for m, g in group.groupby("minute")}}
                        for scope, group in fc.groupby(SCOPE_COLUMNS, dropna=False, sort=True)]
    if len(fc) < min_clips:
        prof["note"] += f" Solo {len(fc)} clips unicos con reloj (< {min_clips}); no se resume el perfil temporal."
        prof["share_clock"] = _wr(fc.own)["rate"]
        return prof
    prof["share_clock"] = _wr(fc.own)["rate"]
    if len(prof["by_scope"]) == 1:
        prof["by_period"] = prof["by_scope"][0]["by_period"]
        prof["by_minute"] = prof["by_scope"][0]["by_minute"]
    prof["last_minute_period"] = _wr(fc.own[fc.last_minute_period]); prof["not_last_minute_period"] = _wr(fc.own[~fc.last_minute_period])
    prof["last_minute_bout"] = _wr(fc.own[fc.last_minute_bout]); prof["last30_period"] = _wr(fc.own[fc.last30_period])
    prof["tie_endgame"] = _wr(fc.own[fc.tie_endgame]); prof["time_expired"] = _wr(fc.own[fc.time_expired])
    # frases largas vs cortas (mediana de la duracion allez->luz en sus clips)
    ph = f[f.phrase_dur_s.notna()] if len(f[SCOPE_COLUMNS].drop_duplicates()) == 1 else f.iloc[:0]
    if len(ph) >= 10:
        med = float(ph.phrase_dur_s.median())
        prof["phrase_median_s"] = med
        prof["phrase_long"] = _wr(ph.own[ph.phrase_dur_s > med]); prof["phrase_short"] = _wr(ph.own[ph.phrase_dur_s <= med])
        prof["phrase_dur_own_mean"] = float(ph.phrase_dur_s[ph.own.eq(1)].mean()); prof["phrase_dur_opp_mean"] = float(ph.phrase_dur_s[ph.own.eq(0)].mean())
        q = ph.phrase_dur_s.quantile([0.33, 0.66]).to_numpy()
        prof["phrase_terciles"] = {"corta(<%.1fs)" % q[0]: _wr(ph.own[ph.phrase_dur_s <= q[0]]),
                                   "media": _wr(ph.own[(ph.phrase_dur_s > q[0]) & (ph.phrase_dur_s <= q[1])]),
                                   "larga(>%.1fs)" % q[1]: _wr(ph.own[ph.phrase_dur_s > q[1]])}
    # ritmo / tiempo entre tocados segun el estado del marcador (estado en el clip anterior, perspectiva propia)
    pc = fc[fc.gap_s.notna()].copy() if len(prof["by_scope"]) == 1 else fc.iloc[:0].copy()
    if len(pc):
        pdiff = np.where(pc.side == "left", pc.prev_diff_LR, -pc.prev_diff_LR)
        prof["gap_s_overall"] = float(pc.gap_s.median())
        prof["gap_s_by_state"] = {"ganando(+2 o mas)": float(pc.gap_s[pdiff >= 2].median()) if (pdiff >= 2).sum() else np.nan,
                                  "igualado(-1..+1)": float(pc.gap_s[np.abs(pdiff) <= 1].median()) if (np.abs(pdiff) <= 1).sum() else np.nan,
                                  "perdiendo(-2 o menos)": float(pc.gap_s[pdiff <= -2].median()) if (pdiff <= -2).sum() else np.nan}
        prof["gap_n_by_state"] = {"ganando(+2 o mas)": int((pdiff >= 2).sum()), "igualado(-1..+1)": int((np.abs(pdiff) <= 1).sum()), "perdiendo(-2 o menos)": int((pdiff <= -2).sum())}
        prof["pace_tpm_median"] = float(pc.pace_tpm.median())
    # fatiga: clip_stats (velocidad / reaccion) frente al tiempo transcurrido
    if clip_stats is not None and len(clip_stats) and "fencer_name" in clip_stats and len(prof["by_scope"]) == 1:
        cs = clip_stats[clip_stats.fencer_name == name].drop_duplicates("clip_id").merge(fc[["clip_id", "elapsed_s", "period", "minute", "own"]], on="clip_id")
        fat = {}
        from scipy.stats import spearmanr
        for col in ("v_peak_fwd_ms", "v_peak_fwd", "reaction_s", "wrist_speed_p95", "ext_v_max", "ground_gained_m", "dist_prep_m"):
            if col in cs.columns:
                x = pd.to_numeric(cs[col], errors="coerce"); ok = x.notna() & cs.elapsed_s.notna()
                if ok.sum() >= 10 and cs.elapsed_s[ok].nunique() > 1 and x[ok].nunique() > 1:
                    rho, p = spearmanr(cs.elapsed_s[ok], x[ok])
                    fat[col] = dict(rho=float(rho), p=float(p), n=int(ok.sum()), interpretation="temporal_association_not_fatigue",
                                    by_period={int(k): float(v) for k, v in x[ok].groupby(cs.period[ok]).mean().items()})
        prof["fatigue"] = fat; prof["fatigue_n"] = int(cs.elapsed_s.notna().sum())
        prof["temporal_associations"] = fat
    return prof


def population_time(d: pd.DataFrame, bouts: pd.DataFrame | None = None) -> dict:
    """Referencia poblacional con reloj: cuota del GANADOR del asalto por periodo/minuto (necesita bouts_table del manifiesto
    para saber quien gano), distribucion de duracion de frase, ritmo por estado."""
    fc = scope_frame(d[d.has_clock]).drop_duplicates("clip_id")
    out = {"n_clips_clock": int(fc.clip_id.nunique()), "n_bouts": int(fc.man_bout_id.nunique()), "n_evaluable": 0,
           "winner_share": np.nan, "winner_by_minute": {}, "winner_by_period": {},
           "winner_last_minute_period": _wr(pd.Series(dtype=float)), "winner_last_minute_bout": _wr(pd.Series(dtype=float))}
    labeled = fc.man_touch.isin(["left", "right"])
    out["observed_left_touch_rate"] = _wr(fc.man_touch.eq("left").astype(float).where(labeled))
    fc["winner_side"] = None
    required = {"bout_id", "winner", "winner_source", "is_complete", "statistics_scope", "bout_format"}
    if bouts is not None and required <= set(bouts.columns):
        valid = bouts.is_complete.map(lambda v: BF.truth(v) is True) & bouts.statistics_scope.eq("individual")
        valid &= bouts.bout_format.isin(["individual_5", "individual_15"]) & bouts.winner_source.isin(["explicit_result", "score_limit", "completed_time_score"])
        w = bouts[valid].drop_duplicates("bout_id").set_index("bout_id").winner
        fc["winner"] = fc.man_bout_id.map(w)
        fc["winner_side"] = np.where(fc.winner == fc.man_fotl_name, "left", np.where(fc.winner == fc.man_fotr_name, "right", None))
    fw = fc[fc.winner_side.notna() & labeled]
    fw_own = fw.man_touch.eq(fw.winner_side)
    out["n_evaluable"] = len(fw)
    out["by_scope"] = []
    for scope, group in fc.groupby(SCOPE_COLUMNS, dropna=False, sort=True):
        winners = group[group.winner_side.notna() & group.man_touch.isin(["left", "right"])]
        scored = winners.man_touch.eq(winners.winner_side)
        out["by_scope"].append({**dict(zip(SCOPE_COLUMNS, scope)), "n_clips": len(group), "winner_share": _wr(scored),
                                "winner_by_period": {int(p): _wr(scored[winners.period == p]) for p in sorted(winners.period.dropna().unique())},
                                "winner_by_minute": {int(m): _wr(scored[winners.minute == m]) for m in sorted(winners.minute.dropna().unique())}})
    if len(out["by_scope"]) == 1:
        out["winner_share"] = _wr(fw_own)["rate"]
        out["winner_by_minute"] = out["by_scope"][0]["winner_by_minute"]
        out["winner_by_period"] = out["by_scope"][0]["winner_by_period"]
        out["winner_last_minute_period"] = _wr(fw_own[fw.last_minute_period])
        out["winner_last_minute_bout"] = _wr(fw_own[fw.last_minute_bout])
    ph = d.phrase_dur_s.dropna()
    out["phrase_dur_median_s"] = float(ph.median()) if len(ph) else np.nan
    out["phrase_dur_p25_p75"] = [float(ph.quantile(0.25)), float(ph.quantile(0.75))] if len(ph) else None
    out["gap_s_median"] = float(fc.gap_s.median()) if fc.gap_s.notna().any() else np.nan
    out["pace_tpm_median"] = float(fc.pace_tpm.median()) if fc.pace_tpm.notna().any() else np.nan
    out["clips_per_period"] = fc.period.value_counts().sort_index().to_dict()
    out["clips_last_minute_period"] = int(fc.last_minute_period.sum()); out["clips_time_expired"] = int(fc.time_expired.sum())
    out["clips_tie_endgame"] = int(fc.tie_endgame.sum())
    return out


# --------------------------------------------------------------------------------------------- figuras
def bout_timeline_table(d: pd.DataFrame, bout_id: str, man: pd.DataFrame | None = None, gap_default_s: float = 8.8) -> pd.DataFrame:
    """Estados observados y eventos atomicos de FS con anclas OCR de alcance conocido.
    elapsed_s no contiene interpolacion ni extrapolacion. elapsed_estimated_s permanece desconocido;
    gap_default_s se conserva por compatibilidad, sin rellenar tocados ni tiempos ausentes."""
    bc = d[(d.man_bout_id == bout_id) & d.has_clock].sort_values("man_phrase_idx")
    if man is not None:
        # eventos atomicos de fencer_stats, con anclas respaldadas; no se acumula seq desde cero
        # cada estado se asocia al primer clip del manifiesto con ese marcador
        raw = reporting_manifest(man)
    else:
        raw = _manifest_frame(d)
    m = raw[raw.bout_id.eq(bout_id)].sort_values("phrase_idx")
    bt = FS.bouts_table(raw)
    selected = bt[bt.bout_id.eq(bout_id)]
    first_clip = {}
    for r in m.itertuples(index=False):
        pair = BF.integer(r.left_score), BF.integer(r.right_score)
        if None not in pair:
            first_clip.setdefault(pair, (r.clip_id, r.phrase_idx, r.touch))
    rows = []
    if len(selected) == 1:
        r = selected.iloc[0]
        for event in r.events:
            pair = event["end_left"], event["end_right"]
            cid, pidx, _ = first_clip.pop(pair, (None, np.nan, None))
            touch = "left" if event["left_delta"] == 1 else "right"
            rows.append(dict(clip_id=cid, phrase_idx=pidx, left=pair[0], right=pair[1],
                             touch=touch if event["kind"] == "single" else event["kind"], kind=event["kind"],
                             left_delta=event["left_delta"], right_delta=event["right_delta"],
                             bout_format=r.bout_format, statistics_scope=r.statistics_scope))
    for pair, (cid, pidx, touch) in first_clip.items():
        rows.append(dict(clip_id=cid, phrase_idx=pidx, left=pair[0], right=pair[1], touch=touch, kind="observed_anchor",
                         left_delta=np.nan, right_delta=np.nan,
                         bout_format=selected.iloc[0].bout_format if len(selected) == 1 else "unknown",
                         statistics_scope=selected.iloc[0].statistics_scope if len(selected) == 1 else "unknown"))
    columns = ["clip_id", "phrase_idx", "left", "right", "touch", "kind", "left_delta", "right_delta", "bout_format", "statistics_scope"]
    t = pd.DataFrame(rows, columns=columns)
    t["total"] = t.left + t.right
    t = t.sort_values(["total", "left", "right"]).reset_index(drop=True)   # un registro por estado observado o evento atomico
    anc = bc.drop_duplicates("clip_id").set_index("clip_id")
    t["clock_at_touch"] = t.clip_id.map(_col(anc, "clock_at_touch"))
    t["elapsed_anchor"] = pd.to_numeric(t.clip_id.map(_col(anc, "elapsed_s")), errors="coerce")
    t["anchored"] = t.elapsed_anchor.notna()
    t["clock_conflict"] = False
    # anclas no monotonas: se conservan como lecturas conflictivas, sin inventar tiempos alternativos
    previous = None
    for index in t.index[t.anchored]:
        if previous is not None and t.at[index, "elapsed_anchor"] < t.at[previous, "elapsed_anchor"]:
            t.loc[[previous, index], "clock_conflict"] = True
        previous = index
    t["elapsed_s"] = t.elapsed_anchor.where(~t.clock_conflict)
    t["elapsed_estimated_s"] = np.nan
    t["time_source"] = np.where(t.elapsed_s.notna(), "ocr_anchor", "unknown")
    t.attrs["note"] = "Eventos atomicos; dobles simultaneos y huecos no se expanden. Solo anclas OCR de alcance conocido; sin extrapolacion."
    return t


def plot_bout_timeline(d: pd.DataFrame, bout_id: str, out_path: str | Path | None = None, man: pd.DataFrame | None = None):
    """Estados con tiempo de reloj OCR de alcance conocido, sin unir huecos ni inventar un orden de dobles.
    Guarda la figura si out_path se proporciona y devuelve Figure; no implica finalizacion ni resultado del asalto."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    b = d[(d.man_bout_id == bout_id)].sort_values("man_phrase_idx")
    r0 = b.iloc[0] if len(b) else pd.Series({"man_fotl_name": "n/d", "man_fotr_name": "n/d"})
    t = bout_timeline_table(d, bout_id, man)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    x = t.elapsed_s / 60.0
    ax.scatter(x, t.left, color="#c0392b", s=28, label=f"{r0.man_fotl_name} (izq)")
    ax.scatter(x, t.right, color="#27ae60", s=28, label=f"{r0.man_fotr_name} (der)")
    for side, col, colname in (("left", "#c0392b", "left"), ("right", "#27ae60", "right")):
        m = t.touch == side
        ax.scatter(x[m & t.anchored], t[colname][m & t.anchored], color=col, s=42, zorder=3)
        ax.scatter(x[m & ~t.anchored], t[colname][m & ~t.anchored], facecolors="white", edgecolors=col, s=30, zorder=3)
    for k in ((1, 2) if len(t) and t.bout_format.eq("individual_15").all() else ()):
        ax.axvline(3 * k, color="gray", ls="--", lw=1)
    for xi, c in zip(x[t.anchored], t.clock_at_touch[t.anchored]):
        if pd.notna(xi) and BF.present(c):
            ax.annotate(str(c), (xi, -0.9), fontsize=7, ha="center", rotation=90, color="dimgray", annotation_clip=False)
    ax.set_xlabel("tiempo de reloj del alcance conocido (min); solo anclas OCR, sin interpolar huecos")
    ax.set_ylabel("marcador observado")
    if x.notna().any():
        ax.set_xlim(0, max(1.0, float(x.max()) + 0.2))
    else:
        ax.text(0.5, 0.5, "Sin tiempo transcurrido evaluable para este formato/alcance", transform=ax.transAxes, ha="center")
    ymax = t[["left", "right"]].max().max()
    ax.set_ylim(-1.5, float(ymax) + 1 if pd.notna(ymax) else 1)
    nread = f"{int(t.elapsed_s.notna().sum())} anclas OCR de {len(t)} estados/eventos"
    ax.set_title(f"{bout_id.split('|')[0]}: {r0.man_fotl_name} vs {r0.man_fotr_name} ({nread})", fontsize=10)
    ax.legend(loc="upper left", fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=130)
    return fig


def plot_minute_winrate(prof: dict, pop: dict, out_path: str | Path | None = None):
    """Cuota de tocados del tirador por minuto de asalto frente a la cuota del ganador en la poblacion con reloj."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4))
    own = {int(k): val for k, val in prof.get("by_minute", {}).items() if BF.integer(k, 0, 100) is not None}
    reference = {int(k): val for k, val in pop.get("winner_by_minute", {}).items() if BF.integer(k, 0, 100) is not None}
    mins = sorted(set(own) | set(reference))
    v = pd.to_numeric(pd.Series([own.get(m, {}).get("rate") for m in mins], dtype=object), errors="coerce").to_numpy(float)
    nv = [own.get(m, {}).get("n", 0) for m in mins]
    p = pd.to_numeric(pd.Series([reference.get(m, {}).get("rate") for m in mins], dtype=object), errors="coerce").to_numpy(float)
    npop = [reference.get(m, {}).get("n", 0) for m in mins]
    ax.bar(np.array(mins) - 0.2, v, width=0.4, color="#c0392b", label=f"{prof['name']} (cuota de tocados propios)")
    ax.bar(np.array(mins) + 0.2, p, width=0.4, color="#7f8c8d", label="poblacion con reloj: cuota del ganador del asalto")
    for m, a, n1, b, n2 in zip(mins, v, nv, p, npop):
        if not math.isnan(a):
            ax.text(m - 0.2, a + 0.01, f"n={n1}", ha="center", fontsize=7)
        if not math.isnan(b):
            ax.text(m + 0.2, b + 0.01, f"n={n2}", ha="center", fontsize=7, color="dimgray")
    ax.axhline(0.5, color="k", lw=0.8, ls=":")
    for k in (2.5, 5.5):
        if mins and max(mins) > k:
            ax.axvline(k, color="gray", ls="--", lw=1)
    ax.set_xticks(mins); ax.set_xticklabels([f"{m}-{m + 1}'" for m in mins]); ax.set_ylim(0, 1.05)
    ax.set_xlabel("minuto de reloj del alcance declarado; sin tiempo imputado"); ax.set_ylabel("cuota en clips etiquetados")
    ax.set_title("Cuota de tocados por minuto de asalto", fontsize=10); ax.legend(fontsize=8, loc="lower left"); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=130)
    return fig


if __name__ == "__main__":
    df = load_ocr(); d = touch_features(df)
    coh = coherence(d)
    print({k: v for k, v in coh.items() if not isinstance(v, pd.DataFrame)})
    print(coh["by_tournament"].to_string())
    for nm in sys.argv[1:] or ["Alice Volpi"]:
        import json
        print(json.dumps(fencer_time_profile(d, nm), indent=1, default=str, ensure_ascii=False))
