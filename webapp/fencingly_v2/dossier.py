"""Dossier de tirador (florete) a partir del manifiesto de fencingdatabase + productos opcionales de otros agentes.

API:
    build_dossier(name, man, out_pdf, clip_stats_df=None, taxonomy_df=None, tournaments_df=None,
                  fie_info=None, videos_dir=None) -> str
    dossier_markdown(name, man, clip_stats_df=None, taxonomy_df=None, tournaments_df=None, fie_info=None) -> str
    draw_piste(ax, width_m=1.5, fencer_relative=True)
    compute_stats(name, man, ...) -> dict   (todo lo que usan el PDF y el markdown)

Solo depende de numpy/pandas/matplotlib. Los productos de otros agentes son OPCIONALES:
  * clip_stats_df   : name/side/hand/height_ratio/x_start/x_touch/zone/ground_gained/action_type (+clip_id)
  * taxonomy_df     : clip_id, cluster_name, rule_label
  * tournaments_df  : tournament_id, comp_type, country, season, event_format
  * fencer_stats.py y bout_formats.py: nucleo compartido obligatorio de eventos, formato y resultado.
Los productos de video son estimaciones opcionales. Sin evidencia de formato/finalizacion, el resultado queda
unknown. Las cuotas de clips etiquetados no son victorias de asalto. Los metadatos de torneo no declaran el formato.
"""
from __future__ import annotations
import importlib.util
import os
import re
import sys
import textwrap
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle, FancyBboxPatch
from . import fencer_stats as FS, bout_formats as BF
from .psychology import SCOPE_COLUMNS, reporting_manifest, scope_frame, scope_mask, scoped_profile, touch_table

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
WORK = Path(os.environ.get("FENCINGLY_WORK", "work"))

# ---------------------------------------------------------------- estilo
C_WIN, C_LOSS, C_NEU, C_DARK, C_LIGHT = "#2a9d8f", "#e76f51", "#8d99ae", "#1d3557", "#f1f3f6"
C_HEAD = "#1d3557"
PAGE = (11.69, 8.27)  # A4 horizontal
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})

MIN_POP_TOUCHES = 50  # tiradores de la poblacion de referencia para percentiles
MIN_TYPE_TOUCHES = 5  # tocados etiquetados minimos para mostrar el grafico de tipos de tocado
MAX_CLIP_ROWS = 300   # filas del anexo de clips en el PDF (la lista completa va al CSV adjunto)

# ---------------------------------------------------------------- utilidades
def _short(s, n: int) -> str:
    s = "" if not BF.present(s) else str(s)
    return s if len(s) <= n else s[: max(1, n - 2)] + ".."


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode()
    return " ".join(s.upper().replace("-", " ").split())


def _load_module(path: Path, modname: str):
    """Importa un modulo por ruta (productos de otros agentes) sin tocar sys.path; None si no existe/falla."""
    try:
        if not path.is_file():
            return None
        spec = importlib.util.spec_from_file_location(modname, str(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception as e:  # pragma: no cover
        print(f"[dossier] no se pudo importar {path.name}: {e!r}")
        return None


def _fencer_index(man: pd.DataFrame):
    try:
        from .data_source import FencerIndex
        return FencerIndex(man)
    except Exception:
        return _MiniIndex(man)


class _MiniIndex:
    """Fallback minimo equivalente a fencingly_v2.data_source.FencerIndex."""
    def __init__(self, man):
        self.man = man
        names = pd.concat([man["fotl_name"], man["fotr_name"]]).dropna().astype(str)
        self.counts = names.value_counts()
        self._norm = {_norm(n): n for n in set(names)}

    def search(self, q, limit=15):
        toks = _norm(q).split()
        hits = [n for k, n in self._norm.items() if all(t in k for t in toks)]
        hits.sort(key=lambda n: -int(self.counts.get(n, 0)))
        return [(n, int(self.counts.get(n, 0))) for n in hits[:limit]]

    def clips_of(self, name):
        m = self.man
        sel = m[(m["fotl_name"] == name) | (m["fotr_name"] == name)].copy()
        sel["side"] = np.where(sel["fotl_name"] == name, "left", "right")
        sel["opponent"] = np.where(sel["side"] == "left", sel["fotr_name"], sel["fotl_name"])
        sel["won"] = sel["touch"] == sel["side"]
        return sel


def resolve_name(name: str, man: pd.DataFrame) -> str:
    fi = _fencer_index(man)
    names = set(pd.concat([man["fotl_name"], man["fotr_name"]]).dropna().astype(str))
    if name in names:
        return name
    hits = fi.search(name)
    if not hits:
        raise ValueError(f"tirador no encontrado en el manifiesto: {name!r}")
    return hits[0][0]


# ---------------------------------------------------------------- torneos (fallback)
_CITY_COUNTRY = [("anaheim", "USA"), ("belgrade", "SRB"), ("serbia", "SRB"), ("bonn", "GER"), ("tauberbischofsheim", "GER"),
                 ("incheon", "KOR"), ("katowice", "POL"), ("kazan", "RUS"), ("stpetersburg", "RUS"), ("paris", "FRA"),
                 ("qatar", "QAT"), ("doha", "QAT"), ("tbilisi", "GEO"), ("tokyo", "JPN"), ("turin", "ITA"), ("cairo", "EGY"),
                 ("worldchamps2022", "EGY"), ("eurochamps2022", "TUR"), ("eurosfoil2023", "BUL"), ("budapest", "HUN"),
                 ("shanghai", "CHN"), ("lapaz", "MEX"), ("cali", "COL"), ("havana", "CUB"), ("leipzig", "GER"), ("milan", "ITA")]


def _tour_meta_fallback(tid: str) -> dict:
    t = str(tid).lower()
    if "olympic" in t:
        ct = "JJOO"
    elif "worldchamps" in t or "wch" in t:
        ct = "Mundial"
    elif "euro" in t:
        ct = "Europeo"
    else:
        ct = "Copa del Mundo / GP"
    country = next((c for k, c in _CITY_COUNTRY if k in t), "n/d")
    m = re.search(r"(20\d\d)", t)
    season = f"{m.group(1)}" if m else "n/d"
    return {"comp_type": ct, "country": country, "season": season}


def tournaments_meta(man: pd.DataFrame, tournaments_df: pd.DataFrame | None) -> tuple[pd.DataFrame, str]:
    """Tabla tournament_id -> comp_type, country, season (de tournaments_df/tournaments.py si existen; si no fallback)."""
    tids = sorted(man["tournament_id"].dropna().astype(str).unique())
    base = pd.DataFrame({"tournament_id": tids})
    src = "fallback heuristico (nombre del torneo)"
    fb = pd.DataFrame([_tour_meta_fallback(t) for t in tids])
    out = pd.concat([base, fb], axis=1)
    if tournaments_df is None:
        csv = DATA / "tournaments.csv"
        if csv.is_file():
            try:
                tournaments_df = pd.read_csv(csv, low_memory=False); src = "agents/tournaments/tournaments.csv"
            except Exception as e:
                print(f"[dossier] tournaments.csv ilegible: {e!r}")
        if tournaments_df is None:
            from . import tournaments as mod
            if mod is not None and hasattr(mod, "load_tournaments"):
                try:
                    tournaments_df = mod.load_tournaments(); src = "agents/tournaments/tournaments.py:load_tournaments"
                except Exception as e:
                    print(f"[dossier] tournaments.load_tournaments fallo: {e!r}")
    else:
        src = "tournaments_df (parametro)"
    if tournaments_df is not None and "tournament_id" in tournaments_df.columns:
        td = tournaments_df.drop_duplicates("tournament_id").set_index("tournament_id")
        # preferir las columnas legibles del CSV real del agente (comp_type_es, country_code)
        alias = {"comp_type": ["comp_type_es", "comp_type"], "country": ["country_code", "country"], "season": ["season"], "event_format": ["event_format"]}
        for c, cands in alias.items():
            col = next((x for x in cands if x in td.columns), None)
            if col is not None:
                vals = out["tournament_id"].map(td[col])
                out[c] = vals.where(vals.notna(), out[c] if c in out.columns else "n/d").astype(str)
    if "event_format" not in out.columns:
        out["event_format"] = "n/d"
    return out, src


_FMT_ES = {"direct_elimination": "Directa", "de": "Directa", "poule": "Poule", "pool": "Poule", "team": "Equipos", "team_relay": "Equipos", "relay": "Equipos"}


def bout_formats() -> pd.Series | None:
    """bout_id -> formato (Poule/Directa/Equipos) desde agents/tournaments/bouts_format_foil.csv, si existe."""
    p = WORK / "bouts_format_foil.csv"
    if not p.is_file():
        return None
    try:
        d = pd.read_csv(p, low_memory=False)
        if not {"bout_id", "bout_format", "format_source"} <= set(d.columns):
            return None
        d = d[d.format_source.fillna("").str.startswith("metadata:")].drop_duplicates("bout_id")
        s = d.set_index("bout_id")["bout_format"]
        s = s[s.isin(BF.FORMAT_ALIASES)]
        s.attrs["src"] = str(p)
        return s
    except Exception as e:
        print(f"[dossier] bouts_format_foil.csv ilegible: {e!r}")
        return None


# ---------------------------------------------------------------- calculo central
def _prep_clips(name: str, man: pd.DataFrame, tmeta: pd.DataFrame) -> pd.DataFrame:
    man = reporting_manifest(man)
    fi = _fencer_index(man)
    c = fi.clips_of(name).copy()
    c = c.drop_duplicates("clip_id") if c.clip_id.notna().all() else c
    c["valid"] = c["touch"].isin(["left", "right"])
    c["won"] = c["valid"] & c["touch"].eq(c["side"])
    c["lost"] = c["valid"] & ~c["won"]
    c["touch_scored"] = c["won"].astype(float).where(c["valid"])
    c["touch_source"] = "manifest_label"
    for col in ("left_score", "right_score"):
        c[col] = c[col].map(BF.integer).astype(float)
    c["my_score"] = np.where(c["side"] == "left", c["left_score"], c["right_score"])
    c["opp_score"] = np.where(c["side"] == "left", c["right_score"], c["left_score"])
    c["my_before"] = (c["my_score"] - c["won"].astype(int)).where(c["valid"])
    c["opp_before"] = (c["opp_score"] - c["lost"].astype(int)).where(c["valid"])
    invalid = (c.my_before < 0) | (c.opp_before < 0)
    c.loc[invalid, ["my_before", "opp_before"]] = np.nan
    c["diff_before"] = c["my_before"] - c["opp_before"]
    c["state"] = np.select([c["diff_before"] > 0, c["diff_before"] < 0, c["diff_before"] == 0], ["Ventaja", "Desventaja", "Empate"], "unknown")
    # si el manifiesto ya viene anotado (tournaments.annotate) quitamos sus columnas para no duplicarlas con sufijos
    display_meta = tmeta.drop(columns=["event_format"], errors="ignore")
    dup_cols = [k for k in display_meta.columns if k != "tournament_id" and k in c.columns]
    c = c.drop(columns=dup_cols).merge(display_meta, on="tournament_id", how="left")
    fb = scope_frame(FS.fencer_bouts(man))
    mine = fb[fb.fencer.eq(name)].set_index("bout_id")
    for col in ["bout_format", "statistics_scope", "format_source", "target_score", "outcome_known", "comeback_eligible", "phase_metrics_known", "sequence_complete"]:
        c[col] = c.bout_id.map(mine[col])
    c = scope_frame(c)
    c = c.sort_values(["bout_id", "phrase_idx"], kind="stable").reset_index(drop=True)
    for col in ("flag", "download_url", "label_ok"):
        if col not in c:
            c[col] = None
    c["label_ok"] = c.label_ok.map(lambda v: float(BF.truth(v)) if BF.truth(v) is not None else np.nan)
    c["year"] = pd.to_numeric(c.year, errors="coerce")
    # posicion dentro del asalto (solo secuencias completas y ordenadas con finalizacion demostrada)
    tt = touch_table(man)
    tt = tt[tt.fencer.eq(name) & tt.known].copy()
    tt["k"] = tt.i.where(tt.phase_metrics_known)
    tt["n_in_bout"] = tt.n.where(tt.phase_metrics_known)
    tt["pos"] = tt.k / (tt.n_in_bout - 1).clip(lower=1)
    tt["third"] = pd.cut(tt.i * 3 / tt.n, [-0.01, 1, 2, 3], right=False, labels=["Inicio", "Medio", "Final"]).where(tt.phase_metrics_known)
    tt["phase"] = pd.Series(np.select([tt.k < 3, tt.k >= tt.n_in_bout - 3], ["Arranque (3 primeros)", "Cierre (3 ultimos)"], "Desarrollo"), index=tt.index).where(tt.phase_metrics_known)
    tt["prev_won"] = (tt.own_run_before > 0).astype(float).where(tt.prev_known)
    keys = ["bout_id", "side", "left_score", "right_score"]
    cols = ["k", "n_in_bout", "pos", "third", "phase", "prev_won"]
    c = c.drop(columns=cols, errors="ignore").merge(tt[keys + cols].drop_duplicates(keys), on=keys, how="left")
    return c


def bouts_table_fallback(c: pd.DataFrame) -> pd.DataFrame:
    """Adaptador legacy de fencer_bouts: extremos observados y resultados solo con evidencia."""
    data = reporting_manifest(c)
    fb = scope_frame(FS.fencer_bouts(data))
    sides = data.groupby("bout_id")["side"].first() if "side" in data else pd.Series(dtype=object)
    b = fb[fb.side.eq(fb.bout_id.map(sides))].copy()
    for col in ("comp_type", "country", "season", "event_format"):
        values = data.groupby("bout_id")[col].first() if col in data else pd.Series(dtype=object)
        b[col] = b.bout_id.map(values)
    for col, origin in (("my_final", "end_for"), ("opp_final", "end_against"), ("target", "target_score")):
        b[col] = b[origin]
    b["format"] = b["bout_format"]  # formato del nucleo compartido, no del CSV heuristico de tournaments
    b["result"] = np.select([b.outcome_known & b.won, b.outcome_known & b.lost], ["W", "L"], "?")
    b["margin"] = b.final_diff.where(b.outcome_known)
    b["n_evaluable"] = b.outcome_known.astype(int)
    b["observed_points_for"] = b.touches_for
    b["observed_points_against"] = b.touches_against
    b["observed_margin"] = b.observed_diff
    b["observed_score"] = b.score
    # racha maxima y deficit/ventaja maxima dentro del asalto
    b["max_run_won"] = b.streak_own_max
    b["max_run_lost"] = b.streak_opp_max
    b["max_deficit"] = b.min_diff
    b["max_lead"] = b.max_diff
    b["score"] = [FS._score_text(a, z) for a, z in zip(b.my_final, b.opp_final)]
    grouped = data.groupby("bout_id", sort=False)
    for dest, col in (("n_valid", "valid"), ("touches_won", "won"), ("touches_lost", "lost")):
        values = grouped[col].sum() if col in data else pd.Series(dtype=float)
        b[dest] = b.bout_id.map(values)
    values = grouped["label_ok"].mean() if "label_ok" in data else pd.Series(dtype=float)
    b["pct_ok"] = b.bout_id.map(values)
    return b.sort_values(["year", "tournament_id", "opponent"]).reset_index(drop=True)


def population_table(man: pd.DataFrame, min_touches: int = MIN_POP_TOUCHES) -> pd.DataFrame:
    """Por tirador: tocados, % tocados ganados, asaltos, % asaltos ganados (para percentiles)."""
    m = reporting_manifest(man)
    fb = scope_frame(FS.fencer_bouts(m))
    rows = []
    for group, bouts in fb.groupby(["fencer"] + SCOPE_COLUMNS, dropna=False, sort=True):
        name, scope = group[0], group[1:]
        clips = m[m.bout_id.isin(bouts.bout_id) & m.touch.isin(["left", "right"])].copy()
        if clips.clip_id.notna().all():
            clips = clips.drop_duplicates("clip_id")
        if len(clips) < min_touches:
            continue
        own_side = np.where(clips.fotl_name.eq(name), "left", "right")
        agg = FS.aggregate(bouts)
        rows.append(dict(fencer=name, **dict(zip(SCOPE_COLUMNS, scope)), touches=len(clips),
                         touch_wr=float(clips.touch.eq(own_side).mean()), bouts=agg["n_bouts_decided"], groups=len(bouts),
                         bout_wr=agg["bout_win_pct"], n_evaluable=agg["n_bouts_decided"],
                         observed_points=agg["touches"], observed_point_share=agg["touch_win_pct"],
                         touch_source="manifest_label", result_source="fencer_stats"))
    columns = ["fencer"] + SCOPE_COLUMNS + ["touches", "touch_wr", "bouts", "bout_wr", "groups", "n_evaluable", "observed_points", "observed_point_share", "touch_source", "result_source"]
    return pd.DataFrame(rows, columns=columns).set_index("fencer")


def _pct(pop: pd.Series, x: float) -> float:
    pop = pop.dropna()
    if len(pop) == 0 or pd.isna(x):
        return float("nan")
    return float((pop < x).mean() * 100)


def _wr(s: pd.Series) -> float:
    return float(s.mean()) if len(s) else float("nan")


def _fmt_pct(x) -> str:
    return "n/d" if pd.isna(x) else f"{100 * x:.0f}%"


def _fmt_num(x, spec=".0f") -> str:
    try:
        value = float(x)
        return format(value, spec) if np.isfinite(value) else "n/d"
    except (TypeError, ValueError):
        return "n/d"


_FIE_KEYS = {"name": "nombre FIE", "countryCode": "pais", "nacionalidad": "pais", "hand": "mano", "mano": "mano", "date": "nacimiento",
             "age": "edad", "height": "altura", "gender": "genero"}
_FIE_HAND = {"R": "diestro/a", "L": "zurdo/a"}


def _fmt_fie(fi: dict | None) -> str:
    """Linea legible de la ficha FIE: claves traducidas, sin ids internos ni valores vacios (None/nan)."""
    parts = []
    for k, v in (fi or {}).items():
        if k in ("id", "licenseNumber") or v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip().lower() in ("", "none", "nan", "n/d"):
            continue
        if k == "hand":
            v = _FIE_HAND.get(str(v).upper(), v)
        elif k == "height":
            try:
                v = f"{float(v):.0f} cm"
            except (TypeError, ValueError):
                pass
        parts.append(f"{_FIE_KEYS.get(k, k)}: {v}")
    return " | ".join(parts)


def _type_label(name, width: int = 26) -> str:
    """Etiqueta de tipo de tocado en 2 lineas: 'C2: ataque simple (7/21)' + 'fondo · dist media' (sin truncar el nombre)."""
    parts = [p.strip() for p in re.split(r"\s*[\u00b7|]\s*", str(name)) if p.strip()]
    if not parts:
        return ""
    first = _short(parts[0], width + 4)
    return first + ("\n" + _short(" \u00b7 ".join(parts[1:3]), width) if len(parts) > 1 else "")


# ---------------------------------------------------------------- integracion opcional: clip_stats / taxonomy
def _attach_clip_stats(c: pd.DataFrame, clip_stats_df: pd.DataFrame | None, name: str) -> tuple[pd.DataFrame, dict]:
    """Une clip_stats (por clip_id + name o side). Devuelve clips con columnas cs_* y un dict con la info del rival."""
    info = {"src": None, "hand": "n/d", "height_ratio": np.nan, "opp_hand": None, "opp_height": None}
    if clip_stats_df is None:
        p = WORK / "clip_stats.csv"
        if p.is_file():
            try:
                clip_stats_df = pd.read_csv(p, low_memory=False); info["src"] = str(p)
            except Exception as e:
                print(f"[dossier] clip_stats.csv ilegible: {e!r}")
    else:
        info["src"] = "clip_stats_df (parametro)"
    if clip_stats_df is None or "clip_id" not in clip_stats_df.columns:
        return c, info
    cs = clip_stats_df.copy()
    # alias de columnas del clip_stats real del agente (fencer_name, side L/R, x_piste_touch, zone_touch)
    for a, b in (("fencer_name", "name"), ("x_piste_touch", "x_touch"), ("x_piste_start", "x_start"), ("zone_touch", "zone")):
        if b not in cs.columns and a in cs.columns:
            cs[b] = cs[a]
    if "side" in cs.columns:
        cs["side"] = cs["side"].map({"L": "left", "R": "right", "left": "left", "right": "right"}).fillna(cs["side"])
    cols = [k for k in ("hand", "height_ratio", "x_start", "x_touch", "x_touch_unit", "x_touch_origin", "zone", "ground_gained", "action_type") if k in cs.columns]
    if "name" in cs.columns:
        mine = cs[cs["name"] == name]
        # mano/altura del tirador (mayoria / mediana)
        if "hand" in cs.columns and len(mine):
            info["hand"] = str(mine["hand"].mode().iloc[0]) if mine["hand"].notna().any() else "n/d"
        if "height_ratio" in cs.columns and len(mine):
            info["height_ratio"] = float(mine["height_ratio"].median())
        aggs = {"hand": ("hand", lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)} if "hand" in cs else {}
        if "height_ratio" in cs:
            aggs["height_ratio"] = ("height_ratio", "median")
        per_name = cs.groupby("name").agg(**aggs) if aggs else pd.DataFrame()
        if "hand" in per_name.columns:
            info["opp_hand"] = per_name["hand"]
        if "height_ratio" in per_name.columns:
            info["opp_height"] = per_name["height_ratio"]
        mine = mine.drop_duplicates("clip_id").set_index("clip_id")
        for k in cols:
            c["cs_" + k] = c["clip_id"].map(mine[k])
    elif "side" in cs.columns:
        key = cs.drop_duplicates(["clip_id", "side"]).set_index(["clip_id", "side"])
        idx = pd.MultiIndex.from_arrays([c["clip_id"], c["side"]])
        for k in cols:
            c["cs_" + k] = key[k].reindex(idx).to_numpy()
    else:
        key = cs.drop_duplicates("clip_id").set_index("clip_id")
        for k in cols:
            c["cs_" + k] = c["clip_id"].map(key[k])
    if info["opp_hand"] is not None:
        c["opp_hand"] = c["opponent"].map(info["opp_hand"])
    if info["opp_height"] is not None and not pd.isna(info["height_ratio"]):
        oh = c["opponent"].map(info["opp_height"])
        c["opp_taller"] = np.select([oh > info["height_ratio"] * 1.03, oh < info["height_ratio"] * 0.97], ["Rival mas alto", "Rival mas bajo"], "Altura similar")
        c.loc[oh.isna(), "opp_taller"] = np.nan
    return c, info


def _attach_taxonomy(c: pd.DataFrame, taxonomy_df: pd.DataFrame | None) -> tuple[pd.DataFrame, str | None]:
    src = None
    if taxonomy_df is None:
        p = WORK / "taxonomy.csv"
        if p.is_file():
            try:
                taxonomy_df = pd.read_csv(p, low_memory=False); src = str(p)
            except Exception as e:
                print(f"[dossier] taxonomy csv ilegible: {e!r}")
    else:
        src = "taxonomy_df (parametro)"
    if taxonomy_df is None or taxonomy_df.empty or "clip_id" not in taxonomy_df.columns:
        return c, None
    t = taxonomy_df.drop_duplicates("clip_id").set_index("clip_id")
    for k in ("cluster_name", "rule_label"):
        if k in t.columns:
            c["tx_" + k] = c["clip_id"].map(t[k])
    usable = any(c[col].notna().any() for col in ('tx_cluster_name', 'tx_rule_label') if col in c)
    return c, src if usable else None


# ---------------------------------------------------------------- stats
def compute_stats(name: str, man: pd.DataFrame, clip_stats_df=None, taxonomy_df=None, tournaments_df=None, fie_info=None, videos_dir=None) -> dict:
    man = reporting_manifest(man)
    name = resolve_name(name, man)
    tmeta, tsrc = tournaments_meta(man, tournaments_df)
    c = _prep_clips(name, man, tmeta)
    c, csinfo = _attach_clip_stats(c, clip_stats_df, name)
    c, txsrc = _attach_taxonomy(c, taxonomy_df)
    if videos_dir:
        vd = Path(videos_dir)
        have = {p.stem for p in vd.glob("*.mp4")} if vd.is_dir() else set()
        c["local_video"] = c["clip_id"].isin(have)
    else:
        c["local_video"] = False
    v = c[c["valid"]]
    b = bouts_table_fallback(c)
    dec = b[b.outcome_known & b["result"].isin(["W", "L"])]
    pop = population_table(man)
    scopes = b[SCOPE_COLUMNS].drop_duplicates()
    pop = pop[scope_mask(pop, tuple(scopes.iloc[0]))] if len(scopes) == 1 else pop.iloc[:0]
    tt = touch_table(man)
    tt = tt[tt.fencer.eq(name)]
    facts = FS.aggregate(b)
    fie = dict(fie_info or {})
    if not fie:  # ficha minima: nacionalidad del agente tournaments + mano de clip_stats, si existen
        p = DATA / "fencer_nationality_seed.csv"
        if p.is_file():
            try:
                nat = pd.read_csv(p).drop_duplicates("fencer").set_index("fencer")["country_code"]
                if name in nat.index:
                    fie["nacionalidad"] = str(nat[name])
            except Exception:
                pass
        if csinfo.get("hand") not in (None, "n/d", "nan"):
            fie["mano"] = csinfo["hand"]
    S = {"name": name, "clips": c, "valid": v, "bouts": b, "pop": pop, "tmeta": tmeta, "tsrc": tsrc, "csinfo": csinfo, "txsrc": txsrc,
         "fie_info": fie, "reporting_schema": "scopes_v1", "manifest_signature": FS._key(man, "reporting")[1].hex()}
    k = {}
    k["n_clips"] = int(len(c)); k["n_valid"] = int(len(v)); k["n_double"] = int((c["touch"] == "double").sum())
    k["touches_won"] = int(v["won"].sum()); k["touches_lost"] = int(v["lost"].sum())
    k["touch_wr"] = _wr(v["won"])
    k["n_bouts"] = int(len(b)); k["bouts_w"] = int((b["result"] == "W").sum()); k["bouts_l"] = int((b["result"] == "L").sum())
    k["bout_wr"] = k["bouts_w"] / len(dec) if len(dec) and len(scopes) == 1 else float("nan")
    k["n_evaluable"] = len(dec); k["n_unknown_results"] = len(b) - len(dec)
    k["touch_clip_rate"] = k["touch_wr"]; k["touch_clip_n"] = len(v); k["touch_source"] = "manifest_label"
    k["observed_points"] = facts["touches"]; k["observed_point_share"] = facts["touch_win_pct"]
    k["n_point_groups"] = facts["n_bouts_touches"]; k["n_phase_evaluable"] = facts["n_bouts_phase"]
    k["n_comeback_evaluable"] = facts["n_bouts_comeback_eligible"]
    k["n_tours"] = int(c["tournament_id"].nunique()); k["n_opps"] = int(c["opponent"].nunique())
    k["years"] = (int(c["year"].min()), int(c["year"].max())) if c.year.notna().any() else (None, None)
    k["pct_ok"] = float(c["label_ok"].mean()) if len(c) else float("nan")
    genders = c.gender.dropna().unique()
    k["gender"] = str(genders[0]) if len(genders) == 1 else "unknown"
    k["side_wr"] = v.groupby("side")["won"].agg(["mean", "size"]) if len(v) else pd.DataFrame()
    # percentiles
    k["p_touch_wr"] = _pct(pop["touch_wr"], k["touch_wr"]); k["p_bout_wr"] = _pct(pop["bout_wr"], k["bout_wr"])
    k["p_touches"] = _pct(pop["touches"], k["n_valid"]); k["p_bouts"] = _pct(pop["bouts"], len(dec)) if len(dec) else np.nan
    k["pop_touch_wr_median"] = float(pop["touch_wr"].median()) if len(pop) else float("nan")
    k["pop_n"] = int(len(pop))
    # dentro del asalto
    phase_clips = v.drop_duplicates(["bout_id", "side", "left_score", "right_score"])
    k["thirds"] = phase_clips.groupby("third", observed=True)["won"].agg(["mean", "size"])
    k["phase"] = phase_clips.groupby("phase")["won"].agg(["mean", "size"])
    k["state"] = v.groupby("state")["won"].agg(["mean", "size"]).reindex(["Ventaja", "Empate", "Desventaja"])
    k["state"]["size"] = k["state"]["size"].fillna(0).astype(int)
    k["p_win_after_win"] = facts["p_after_score"]; k["n_after_win"] = facts["n_after_score"]
    k["p_win_after_loss"] = facts["p_after_concede"]; k["n_after_loss"] = facts["n_after_concede"]
    v_t = tt[tt.known & tt.target_score.notna() & tt.statistics_scope.isin(["individual", "relay"])].copy()
    press = v_t[(v_t.op_before >= v_t.target_score - 2) & (v_t.op_before > v_t.my_before)]
    k["pressure_wr"] = _wr(press.own); k["pressure_n"] = int(len(press))
    close = v_t[v_t.my_before >= v_t.target_score - 2]
    k["closing_wr"] = _wr(close.own); k["closing_n"] = int(len(close))
    mp = v_t[v_t.statistics_scope.eq("individual") & (v_t.my_before == v_t.target_score - 1)]
    k["matchpoint_wr"] = _wr(mp.own); k["matchpoint_n"] = int(len(mp))
    omp = v_t[v_t.statistics_scope.eq("individual") & (v_t.op_before == v_t.target_score - 1)]
    k["saved_wr"] = _wr(omp.own); k["saved_n"] = int(len(omp))
    k["comebacks"] = b[b.comeback_eligible & (b["max_deficit"] <= -3) & (b["result"] == "W")].sort_values("max_deficit")
    k["collapses"] = b[b.comeback_eligible & (b["max_lead"] >= 3) & (b["result"] == "L")].sort_values("max_lead", ascending=False)
    k["tight"] = b[b.outcome_known & (b["margin"].abs() <= 2)]
    k["tight_wr"] = _wr(k["tight"]["result"] == "W") if len(k["tight"]) else float("nan")
    k["first_touch_wr"] = facts["first_scorer_pct"]; k["first_touch_n"] = facts["first_scorer_n"]
    if len(scopes) > 1:
        for key in ("p_win_after_win", "p_win_after_loss", "pressure_wr", "closing_wr", "matchpoint_wr", "saved_wr", "tight_wr", "first_touch_wr"):
            k[key] = np.nan
        k["thirds"] = k["thirds"].iloc[:0]; k["phase"] = k["phase"].iloc[:0]
    # rivales
    if len(v):
        r = v.groupby("opponent").agg(touches=("won", "size"), won=("won", "sum"))
        r["lost"] = r["touches"] - r["won"]; r["touch_wr"] = r["won"] / r["touches"]
        rb = dec.groupby("opponent")["result"].agg(bouts="size", bw=lambda s: int((s == "W").sum()))
        r = r.join(rb, how="left").fillna({"bouts": 0, "bw": 0})
        r["bl"] = r["bouts"] - r["bw"]
        r["hand"] = r.index.map(csinfo["opp_hand"]) if csinfo.get("opp_hand") is not None else "n/d"
        k["rivals"] = r.sort_values("touches", ascending=False)
        elig = r[(r["touches"] >= 12) | (r["bouts"] >= 2)]
        k["nemesis"] = elig.sort_values(["touch_wr", "touches"], ascending=[True, False]).head(5)
        k["clients"] = elig.sort_values(["touch_wr", "touches"], ascending=[False, False]).head(5)
    else:
        k["rivals"] = k["nemesis"] = k["clients"] = pd.DataFrame(columns=["touches", "won", "lost", "touch_wr", "bouts", "bw", "bl", "hand"])
    # evolucion
    k["by_year"] = _evo(v, b, "year"); k["by_season"] = _evo(v, b, "season"); k["by_comp"] = _evo(v, b, "comp_type")
    k["by_country"] = _evo(v, b, "country"); k["by_format"] = _evo(v.assign(format=v["bout_id"].map(b.set_index("bout_id")["format"])), b, "format")
    k["by_gender"] = _evo(v, b, "gender")
    scope_rows = []
    for scope, group in b.groupby(SCOPE_COLUMNS, dropna=False, sort=True):
        clips = v[scope_mask(v, scope)]
        agg = FS.aggregate(group)
        scope_rows.append({**dict(zip(SCOPE_COLUMNS, scope)), "groups": len(group), "n_evaluable": agg["n_bouts_decided"],
                           "bout_win_rate": agg["bout_win_pct"], "observed_points": agg["touches"], "point_share": agg["touch_win_pct"],
                           "n_clips_labeled": len(clips), "touch_clip_rate": _wr(clips.won), "n_comeback_evaluable": agg["n_bouts_comeback_eligible"],
                           "n_phase_evaluable": agg["n_bouts_phase"]})
    k["by_scope"] = pd.DataFrame(scope_rows)
    S["scope_note"] = "Observaciones de muestra; etiquetas de clips, puntos del intervalo y resultados finales son unidades distintas."
    # como gana/pierde (opcionales)
    k["types"] = _types_table(c)
    k["hand"] = csinfo["hand"]
    k["vs_hand"] = v.groupby("opp_hand")["won"].agg(["mean", "size"]) if "opp_hand" in v.columns and v["opp_hand"].notna().any() else pd.DataFrame()
    k["vs_height"] = v.groupby("opp_taller")["won"].agg(["mean", "size"]) if "opp_taller" in v.columns and v["opp_taller"].notna().any() else pd.DataFrame()
    k["zones"] = v.groupby("cs_zone")["won"].agg(["mean", "size"]) if "cs_zone" in v.columns and v["cs_zone"].notna().any() else pd.DataFrame()
    S["k"] = k
    S["summary"] = executive_summary(S)
    return S


def _evo(v: pd.DataFrame, b: pd.DataFrame, col: str) -> pd.DataFrame:
    if v.empty or col not in v.columns:
        return pd.DataFrame()
    by = list(dict.fromkeys([col] + SCOPE_COLUMNS)) if len(v[SCOPE_COLUMNS].drop_duplicates()) > 1 else [col]
    t = v.groupby(by, dropna=False)["won"].agg(touches="size", touch_wr="mean")
    if col in b.columns:
        dec = b[b.outcome_known & b["result"].isin(["W", "L"])]
        bt = dec.groupby(by, dropna=False)["result"].agg(bouts="size", bouts_w=lambda s: int((s == "W").sum()))
        t = t.join(bt, how="left")
    else:
        t["bouts"] = np.nan; t["bouts_w"] = np.nan
    t["bouts"] = t["bouts"].fillna(0).astype(int); t["bouts_w"] = t["bouts_w"].fillna(0).astype(int)
    t["n_evaluable"] = t["bouts"]
    t["bout_wr"] = np.where(t["bouts"] > 0, t["bouts_w"] / t["bouts"].clip(lower=1), np.nan)
    t.index = [" | ".join(str(v) if BF.present(v) else "unknown" for v in item) if isinstance(item, tuple) else str(item) if BF.present(item) else "unknown" for item in t.index]
    return t.sort_index() if col in ("year", "season") else t.sort_values("touches", ascending=False)


def _types_table(c: pd.DataFrame) -> pd.DataFrame:
    """Tipos de tocado ganados/perdidos: taxonomia (cluster_name > rule_label) o clip_stats.action_type."""
    best_n = 0
    for col in ("tx_cluster_name", "tx_rule_label", "cs_action_type"):
        if col in c.columns and c[col].notna().any():
            v = c[c["valid"] & c[col].notna()]
            best_n = max(best_n, len(v))
            if len(v) < MIN_TYPE_TOUCHES:
                continue
            t = v.groupby(col)["won"].agg(n="size", won="sum")
            t["lost"] = t["n"] - t["won"]; t["wr"] = t["won"] / t["n"]
            t.attrs["src"] = col
            return t.sort_values("n", ascending=False).head(12)
    out = pd.DataFrame()
    out.attrs["n_labeled"] = best_n
    return out


# ---------------------------------------------------------------- resumen ejecutivo (5 frases)
def executive_summary(S: dict) -> list[str]:
    k, name = S["k"], S["name"]
    out = []
    y0, y1 = k["years"]
    yr = "n/d" if y0 is None else f"{y0}" if y0 == y1 else f"{y0}-{y1}"
    out.append(f"Observaciones de muestra de {name}: {k['n_clips']} clips, {k['n_bouts']} grupos candidatos, {k['n_tours']} torneos ({yr}) y {k['n_opps']} rivales.")
    out.append(f"Clips con etiqueta left/right: {k['touches_won']} a favor y {k['touches_lost']} en contra; cuota {_fmt_pct(k['touch_clip_rate'])}, n={k['touch_clip_n']}. No es una tasa de victorias finales.")
    if k["n_evaluable"]:
        out.append(f"Resultados finales evaluables: {k['n_evaluable']}; {k['bouts_w']} favorables y {k['bouts_l']} contrarios. Cuota por alcance compatible: {_fmt_pct(k['bout_wr'])}.")
    else:
        out.append("Sin resultados finales evaluables: no se asignan ganadores, derrotas ni formato de poule a partir del maximo observado.")
    out.append(f"Intervalos con puntos atribuibles: {k['n_point_groups']}; puntos observados {k['observed_points']}. Fases evaluables: {k['n_phase_evaluable']}; trayectorias y resultado para remontadas: {k['n_comeback_evaluable']}.")
    out.append("Formatos, armas, generos y alcances se separan en las tablas. Tipos de accion y medidas de video son estimaciones; no certifican fortalezas ni estados psicologicos.")
    return out


# ---------------------------------------------------------------- pista
def draw_piste(ax, width_m: float = 1.5, fencer_relative: bool = True):
    """Esquema de la pista de 14 m (lineas de guardia a +-2 m, centro, zonas de aviso de 2 m en cada fondo, prolongaciones)."""
    L, W = 7.0, width_m / 2
    ax.add_patch(Rectangle((-L, -W), 2 * L, 2 * W, facecolor="#d9dee7", edgecolor=C_DARK, lw=1.4, zorder=1))
    for s in (-1, 1):  # zonas de aviso (ultimos 2 m)
        ax.add_patch(Rectangle((s * 5 if s > 0 else -L, -W), 2, 2 * W, facecolor="#f4c7b8", edgecolor="none", hatch="///", alpha=0.85, zorder=2))
        ax.add_patch(Rectangle((s * L if s > 0 else -L - 1.5, -W), 1.5, 2 * W, facecolor="none", edgecolor=C_DARK, lw=1, ls="--", zorder=2))  # prolongacion 1.5 m
        ax.plot([s * 2, s * 2], [-W, W], color=C_DARK, lw=1.6, zorder=3)  # lineas de puesta en guardia
        ax.plot([s * 5, s * 5], [-W, W], color="#b5451b", lw=1.2, zorder=3)
        ax.plot([s * L, s * L], [-W, W], color=C_DARK, lw=2.2, zorder=3)
    ax.plot([0, 0], [-W, W], color=C_DARK, lw=1.2, ls=":", zorder=3)
    ax.text(0, -W - 0.22, "centro", ha="center", va="top", fontsize=7, color=C_DARK)
    for s in (-1, 1):
        ax.text(s * 2, -W - 0.22, "guardia (2 m)", ha="center", va="top", fontsize=7, color=C_DARK)
        ax.text(s * 6, -W - 0.22, "aviso (2 m)", ha="center", va="top", fontsize=7, color="#b5451b")
        ax.text(s * (L + 0.75), -W - 0.22, "prolong.", ha="center", va="top", fontsize=6.5, color=C_DARK)
    la, lb = ("MI FONDO", "FONDO RIVAL") if fencer_relative else ("IZQUIERDA\n(arbitro)", "DERECHA\n(arbitro)")
    ax.text(-L - 0.75, W + 0.22, la, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_DARK)
    ax.text(L + 0.75, W + 0.22, lb, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_DARK)
    ax.set_xlim(-L - 1.9, L + 1.9); ax.set_ylim(-W - 0.7, W + 0.7)
    ax.set_aspect("equal"); ax.axis("off")


def _x_to_meters(x: pd.Series, unit: str | None = None) -> pd.Series:
    """Convierte sólo unidades declaradas; coordenadas de imagen o sin unidad no son metros de pista."""
    x = pd.to_numeric(x, errors="coerce")
    if unit == "m":
        return x
    if unit == "piste_fraction_0_1":  # fraccion declarada de la pista completa, no coordenada normalizada de imagen
        return (x - 0.5) * 14
    if unit == "piste_fraction_minus1_1":
        return x * 7
    return pd.Series(np.nan, index=x.index, dtype=float)


# ---------------------------------------------------------------- helpers de dibujo
def _new_page(title: str, subtitle: str, page_no: int, name: str):
    fig = plt.figure(figsize=PAGE)
    fig.patches.append(Rectangle((0, 0.915), 1, 0.085, transform=fig.transFigure, color=C_HEAD, zorder=0))
    fig.text(0.03, 0.955, title, color="white", fontsize=15, fontweight="bold", va="center")
    fig.text(0.03, 0.925, subtitle, color="#cfd8e6", fontsize=8.5, va="center")
    fig.text(0.97, 0.955, name, color="white", fontsize=10, ha="right", va="center")
    fig.text(0.97, 0.925, f"pag. {page_no}", color="#cfd8e6", fontsize=8, ha="right", va="center")
    return fig


def _footer(fig, text: str):
    # hasta 2 lineas de ~210 caracteres (antes se cortaba a 230 con "[...]" y se perdia la explicacion)
    lines = textwrap.wrap(text, 210)
    if len(lines) > 2:
        lines = lines[:1] + [textwrap.shorten(" ".join(lines[1:]), 210)]
    fig.text(0.03, 0.012, "\n".join(lines), fontsize=6.8, color="#555", va="bottom", linespacing=1.35)


def _kpi_box(fig, x, y, w, h, value, label, color=C_DARK):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.01", transform=fig.transFigure,
                                      facecolor=C_LIGHT, edgecolor="#d0d5dd", zorder=0))
    fig.text(x + w / 2, y + h * 0.58, value, ha="center", va="center", fontsize=17, fontweight="bold", color=color)
    fig.text(x + w / 2, y + h * 0.2, label, ha="center", va="center", fontsize=7.5, color="#444")


def _table(ax, df: pd.DataFrame, fontsize=7.2, col_w=None, max_rows=None, title=None, trunc=26):
    ax.axis("off")
    if title:
        ax.set_title(title, loc="left", fontsize=9)
    if df is None or len(df) == 0:
        ax.text(0.02, 0.9, "sin datos", fontsize=8, color="#777", transform=ax.transAxes, va="top")
        return
    d = df.copy()
    if max_rows:
        d = d.head(max_rows)
    cells = [[_short(x, trunc) for x in row] for row in d.itertuples(index=False)]
    if col_w is not None and len(col_w) != d.shape[1]:  # anchos incoherentes (columna opcional): repartir el resto
        col_w = list(col_w[: d.shape[1]]) + [0.12] * max(0, d.shape[1] - len(col_w))
        tot = sum(col_w); col_w = [w / tot for w in col_w]
    tb = ax.table(cellText=cells, colLabels=list(d.columns), loc="upper left", cellLoc="left", colLoc="left", colWidths=col_w)
    tb.auto_set_font_size(False); tb.set_fontsize(fontsize)
    n = len(cells) + 1
    row_h = min(1.0 / max(n, 1), 0.075)
    for (r, cc), cell in tb.get_celld().items():
        cell.set_height(row_h); cell.set_linewidth(0.3); cell.set_edgecolor("#d0d5dd")
        if r == 0:
            cell.set_facecolor(C_HEAD); cell.get_text().set_color("white"); cell.get_text().set_fontweight("bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f6f7f9")


def _scope_label(value):
    parts = str(value).split(" | ")
    if len(parts) == 1:
        return _short(value, 16)
    codes = {"foil": "fl", "epee": "ep", "sabre": "sa", "female": "F", "male": "M", "unknown": "?",
             "individual_5": "5", "individual_15": "15", "team_match": "eq", "team_relay": "rel",
             "cumulative_unknown": "ac?", "individual": "ind", "relay": "rel", "observed_segment": "seg"}
    return _short(parts[0], 12) + "\n" + " ".join(codes.get(part, _short(part, 4)) for part in parts[1:])


def _bar_wr(ax, t: pd.DataFrame, title: str, min_n: int = 1, show_bouts: bool = True, horizontal: bool = False, ref: float | None = None):
    """Barras de % tocados ganados (con n) por categoria; puntos de % asaltos ganados."""
    ax.set_title(title, loc="left")
    if t is None or len(t) == 0:
        ax.text(0.5, 0.5, "sin datos", ha="center", va="center", transform=ax.transAxes, color="#777"); ax.axis("off"); return
    t = t[t["touches"] >= min_n]
    if len(t) == 0:
        ax.text(0.5, 0.5, "sin datos", ha="center", va="center", transform=ax.transAxes, color="#777"); ax.axis("off"); return
    labels = [_scope_label(i) for i in t.index]
    x = np.arange(len(t))
    horizontal = horizontal or len(t) > 8
    if horizontal:
        ax.barh(x, 100 * t["touch_wr"], color=C_WIN, alpha=0.9)
        for i, (wr, n) in enumerate(zip(t["touch_wr"], t["touches"])):
            ax.text(100 * wr + 1, i, f"{100 * wr:.0f}% (n={int(n)})", va="center", fontsize=6 if len(t) > 8 else 7)
        ax.set_yticks(x); ax.set_yticklabels(labels, fontsize=5.8 if len(t) > 8 else 6.5); ax.invert_yaxis(); ax.set_xlim(0, 145); ax.set_xlabel("% clips etiquetados a favor", fontsize=8)
        if ref is not None:
            ax.axvline(100 * ref, color=C_NEU, ls="--", lw=1)
    else:
        ax.bar(x, 100 * t["touch_wr"], color=C_WIN, alpha=0.9, width=0.6, label="% tocados ganados")
        for i, (wr, n) in enumerate(zip(t["touch_wr"], t["touches"])):
            ax.text(i, 100 * wr + 1.5, f"{100 * wr:.0f}%\nn={int(n)}", ha="center", fontsize=6.8, zorder=4,
                    bbox=dict(facecolor="white", alpha=0.75, lw=0, pad=0.6))
        if show_bouts and "bout_wr" in t.columns and t["bouts"].sum() > 0:
            ax.plot(x, 100 * t["bout_wr"], "o-", color=C_DARK, ms=5, lw=1.2, label="% asaltos ganados", zorder=3)
            # el n de asaltos va en la etiqueta del eje (antes solapaba con la etiqueta de la barra)
            labels = [f"{lab}\n{int(nb)} as." if nb > 0 else lab for lab, nb in zip(labels, t["bouts"])]
            ax.legend(fontsize=6.5, loc="upper left", ncol=2, frameon=False, bbox_to_anchor=(0, 1.02))
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5, rotation=0 if len(t) <= 6 else 30, ha="center" if len(t) <= 6 else "right")
        ax.set_ylim(0, 132); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel("%", fontsize=8)
        if ref is not None:
            ax.axhline(100 * ref, color=C_NEU, ls="--", lw=1)
    ax.grid(axis="y" if not horizontal else "x", alpha=0.3)


# ---------------------------------------------------------------- paginas
def _page_cover(pdf, S):
    k, name = S["k"], S["name"]
    fi = S["fie_info"] or {}
    y0, y1 = k["years"]
    sub = f"{k['gender']} | {k['n_tours']} torneos {_fmt_num(y0)}-{_fmt_num(y1)} | manifiesto: {k['n_clips']} clips, {_fmt_pct(k['pct_ok'])} con coherencia interna"
    fig = _new_page(f"DOSSIER  -  {name}", sub, 1, "Portada")
    # KPIs
    kp = [(f"{k['n_valid']}", "clips etiquetados"), (_fmt_pct(k["touch_wr"]), "cuota de clips a favor"), (f"{k['n_bouts']}", "grupos candidatos"),
          (f"{k['bouts_w']}W-{k['bouts_l']}L" if k['n_evaluable'] else "n/d", f"resultados (n={k['n_evaluable']})"), (_fmt_pct(k["bout_wr"]), "cuota final evaluable"), (f"{k['n_opps']}", "rivales distintos"),
          (_fmt_pct(k["pressure_wr"]), f"bajo presion (n={k['pressure_n']})"), (_fmt_pct(k["closing_wr"]), f"cerrando (n={k['closing_n']})"),
          (_fmt_pct(k["p_win_after_loss"]), "gana tras perder tocado")]
    x0, y0b, w, h, gx, gy = 0.03, 0.70, 0.135, 0.10, 0.012, 0.02
    for i, (val, lab) in enumerate(kp):
        r, cc = divmod(i, 3)
        col = C_DARK if i not in (1, 4) else (C_WIN if (k["touch_wr"] if i == 1 else k["bout_wr"]) >= 0.5 else C_LOSS)
        _kpi_box(fig, x0 + cc * (w + gx), y0b - r * (h + gy), w, h, val, lab, col)
    # percentiles
    ax = fig.add_axes([0.64, 0.50, 0.31, 0.33])
    pcts = [("% tocados ganados", k["p_touch_wr"]), ("% asaltos ganados", k["p_bout_wr"]), ("volumen tocados", k["p_touches"]), ("volumen asaltos", k["p_bouts"])]
    yy = np.arange(len(pcts))
    ax.barh(yy, [100] * len(pcts), color="#e6e9ef", height=0.5)
    ax.barh(yy, [np.nan if pd.isna(p) else p for _, p in pcts], color=[C_WIN if (not pd.isna(p) and p >= 50) else C_LOSS for _, p in pcts], height=0.5)
    for i, (_, p) in enumerate(pcts):
        ax.text(101, i, "n/d" if pd.isna(p) else f"P{p:.0f}", va="center", fontsize=8, fontweight="bold")
    ax.set_yticks(yy); ax.set_yticklabels([a for a, _ in pcts], fontsize=8); ax.invert_yaxis(); ax.set_xlim(0, 115)
    ax.set_xticks([0, 25, 50, 75, 100]); ax.tick_params(axis="x", labelsize=7)
    ax.set_title(f"Percentiles vs {k['pop_n']} tiradores (>= {MIN_POP_TOUCHES} tocados)", loc="left", fontsize=9)
    ax.axvline(50, color=C_NEU, ls="--", lw=0.8)
    fie_txt = _fmt_fie(fi)
    if fie_txt:
        fig.text(0.03, 0.885, "Identidad (fuente local / estimaciones): " + _short(fie_txt, 150), fontsize=8.5, color=C_DARK, fontweight="bold")
    # resumen ejecutivo
    fig.text(0.03, 0.40, "Resumen ejecutivo", fontsize=11, fontweight="bold", color=C_DARK)
    yy = 0.365
    for i, s in enumerate(S["summary"], 1):
        lines = textwrap.wrap(f"{i}. {s}", 150)
        for ln in lines:
            fig.text(0.03, yy, ln, fontsize=8.6, va="top"); yy -= 0.028
        yy -= 0.012
    # tabla record por ano (pequena)
    ax2 = fig.add_axes([0.53, 0.86, 0.42, 0.02]); ax2.axis("off")
    _footer(fig, f"Datos: manifiesto (tocados con touch left/right; 'double'={k['n_double']} excluidos del W/L). Percentil = % de tiradores con valor inferior. "
                 f"Torneos: {S['tsrc']}. Posicion/mano/altura: {'clip_stats' if S['csinfo'].get('src') else 'no disponibles (fallback)'}; taxonomia: {'si' if S['txsrc'] else 'no disponible'}.")
    pdf.savefig(fig); plt.close(fig)


def _page_evolution(pdf, S):
    k = S["k"]
    fig = _new_page("Evolucion", "Por ano / temporada, tipo de competicion, pais y formato (poule / directa / equipos)", 2, S["name"])
    gs = fig.add_gridspec(2, 3, left=0.05, right=0.98, top=0.86, bottom=0.10, hspace=0.55, wspace=0.28)
    _bar_wr(fig.add_subplot(gs[0, 0]), k["by_year"], "Por ano", ref=k["pop_touch_wr_median"])
    same = len(k["by_season"]) and list(k["by_season"].index) == list(k["by_year"].index)
    _bar_wr(fig.add_subplot(gs[0, 1]), k["by_season"], "Por temporada" + (" (= ano; sin fecha exacta)" if same else ""), ref=k["pop_touch_wr_median"])
    _bar_wr(fig.add_subplot(gs[0, 2]), k["by_comp"], "Por tipo de competicion", ref=k["pop_touch_wr_median"], min_n=3)
    _bar_wr(fig.add_subplot(gs[1, 0]), k["by_country"].head(8), "Por pais (top 8)", horizontal=True, ref=k["pop_touch_wr_median"])
    _bar_wr(fig.add_subplot(gs[1, 1]), k["by_format"], "Formato declarado / unknown (n >= 3)", ref=k["pop_touch_wr_median"], min_n=3)
    ax = fig.add_subplot(gs[1, 2])
    b = S["bouts"]
    t = k["by_scope"].reindex(columns=SCOPE_COLUMNS + ["groups", "n_evaluable", "n_clips_labeled", "touch_clip_rate"]).copy()
    t["touch_clip_rate"] = t.touch_clip_rate.map(_fmt_pct)
    t["gender"] = t.gender.replace({"female": "F", "male": "M", "unknown": "?"})
    t = t.rename(columns={"weapon": "arma", "gender": "gen.", "bout_format": "formato", "statistics_scope": "alcance", "groups": "gr.", "n_evaluable": "n final", "n_clips_labeled": "clips", "touch_clip_rate": "% clip"})
    _table(ax, t, fontsize=5.8, max_rows=14, title="Estratos y resultados evaluables", col_w=[0.08, 0.06, 0.14, 0.26, 0.07, 0.12, 0.10, 0.13], trunc=24)
    _footer(fig, "Barras: cuota de clips etiquetados; linea: cuota final evaluable. Etiquetas: fl/ep/sa=arma, F/M/?=genero, 5/15/rel=formato, ind/rel/seg/?=alcance. "
                 f"unknown o ? significa evidencia insuficiente, no cero. Formato/finalizacion: bout_formats/fencer_stats. Origen torneos: {S['tsrc']}.")
    pdf.savefig(fig); plt.close(fig)


def _page_how(pdf, S):
    k, v = S["k"], S["valid"]
    fig = _new_page("Como gana y como pierde", "Tipos de tocado, mano, rivales zurdos/diestros, altura relativa, lado del arbitro y situacion de marcador", 3, S["name"])
    gs = fig.add_gridspec(2, 3, left=0.07, right=0.98, top=0.86, bottom=0.10, hspace=0.55, wspace=0.3)
    ax = fig.add_subplot(gs[0, 0:2])
    t = k["types"]
    if len(t):
        src = t.attrs.get("src", "")
        x = np.arange(len(t))
        ax.bar(x, t["won"], color=C_WIN, width=0.6, label="ganados"); ax.bar(x, -t["lost"], color=C_LOSS, width=0.6, label="perdidos")
        for i, (w, l, wr) in enumerate(zip(t["won"], t["lost"], t["wr"])):
            ax.text(i, w + 0.5, f"{100 * wr:.0f}%", ha="center", fontsize=6.8)
        ax.axhline(0, color="k", lw=0.6); ax.set_xticks(x)
        ax.set_xticklabels([_type_label(i) for i in t.index], rotation=20, ha="right", fontsize=6.5)
        ax.legend(fontsize=7, frameon=False, loc="upper right"); ax.set_title(f"Tipos de tocado ({src.replace('tx_', 'taxonomia: ').replace('cs_', 'clip_stats: ')}; n={int(t['n'].sum())})", loc="left")
        ax.set_ylabel("tocados (+ ganados / - perdidos)", fontsize=8)
    else:
        ax.axis("off"); ax.set_title("Tipos de tocado", loc="left")
        nl = t.attrs.get("n_labeled", 0)
        why = (f"Taxonomia disponible pero solo {nl} tocado(s) etiquetado(s) de este tirador (minimo {MIN_TYPE_TOUCHES})."
               if nl else "Sin taxonomia de acciones disponible (taxonomy_npz36.csv / clip_stats.action_type).")
        ax.text(0.02, 0.97, why + "\nFallback: tocados ganados segun la situacion del marcador (abajo) y lado del arbitro (derecha).", fontsize=8, va="top", transform=ax.transAxes)
        st = k["state"][k["state"]["size"] > 0]
        if len(st):
            ax2 = fig.add_axes(ax.get_position().shrunk(1, 0.55).translated(0, -0.02))
            x = np.arange(len(st))
            ax2.bar(x, 100 * st["mean"], color=[C_WIN, C_NEU, C_LOSS], width=0.55)
            for i, (m, n) in enumerate(zip(st["mean"], st["size"])):
                ax2.text(i, 100 * m + 1.5, f"{100 * m:.0f}% (n={int(n)})", ha="center", fontsize=7)
            ax2.set_xticks(x); ax2.set_xticklabels([f"{i}" for i in st.index], fontsize=8); ax2.set_ylim(0, 110); ax2.set_ylabel("% ganados", fontsize=8)
            ax2.set_title("Tocados ganados segun marcador antes del tocado", loc="left", fontsize=9); ax2.grid(axis="y", alpha=0.3)
    # lado del arbitro
    ax = fig.add_subplot(gs[0, 2])
    sw = k["side_wr"]
    ax.set_title("Lado del arbitro", loc="left")
    if len(sw):
        lab = {"left": "Izquierda", "right": "Derecha"}
        x = np.arange(len(sw))
        ax.bar(x, 100 * sw["mean"], color=[C_DARK, C_NEU][:len(sw)], width=0.5)
        for i, (m, n) in enumerate(zip(sw["mean"], sw["size"])):
            ax.text(i, 100 * m + 1.5, f"{100 * m:.0f}%\nn={int(n)}", ha="center", fontsize=7.5)
        ax.set_xticks(x); ax.set_xticklabels([lab.get(i, i) for i in sw.index]); ax.set_ylim(0, 115); ax.set_ylabel("% tocados ganados", fontsize=8); ax.grid(axis="y", alpha=0.3)
    # mano
    ax = fig.add_subplot(gs[1, 0])
    hand_txt = f"Mano del tirador: {k['hand']}"
    if len(k["vs_hand"]):
        t = k["vs_hand"]; x = np.arange(len(t))
        ax.bar(x, 100 * t["mean"], color=C_WIN, width=0.5)
        for i, (m, n) in enumerate(zip(t["mean"], t["size"])):
            ax.text(i, 100 * m + 1.5, f"{100 * m:.0f}%\nn={int(n)}", ha="center", fontsize=7.5)
        ax.set_xticks(x); ax.set_xticklabels([f"vs {i}" for i in t.index], fontsize=8); ax.set_ylim(0, 115); ax.set_ylabel("% tocados ganados", fontsize=8)
        ax.set_title(f"Vs zurdos / diestros (yo: {k['hand']})", loc="left"); ax.grid(axis="y", alpha=0.3)
    else:
        ax.axis("off"); ax.set_title("Vs zurdos / diestros", loc="left")
        ax.text(0.02, 0.85, f"{hand_txt}\nSin mano de los rivales (requiere clip_stats.csv con 'hand' por tirador).", fontsize=8, va="top", transform=ax.transAxes)
    # altura
    ax = fig.add_subplot(gs[1, 1])
    if len(k["vs_height"]):
        t = k["vs_height"].reindex([i for i in ("Rival mas alto", "Altura similar", "Rival mas bajo") if i in k["vs_height"].index]); x = np.arange(len(t))
        ax.bar(x, 100 * t["mean"], color=C_WIN, width=0.5)
        for i, (m, n) in enumerate(zip(t["mean"], t["size"])):
            ax.text(i, 100 * m + 1.5, f"{100 * m:.0f}%\nn={int(n)}", ha="center", fontsize=7.5)
        ax.set_xticks(x); ax.set_xticklabels(list(t.index), fontsize=7.5); ax.set_ylim(0, 115); ax.set_ylabel("% tocados ganados", fontsize=8)
        ax.set_title(f"Vs mas altos / bajos (mi ratio altura {S['csinfo']['height_ratio']:.2f})", loc="left"); ax.grid(axis="y", alpha=0.3)
    else:
        ax.axis("off"); ax.set_title("Vs mas altos / mas bajos", loc="left")
        ax.text(0.02, 0.85, "Sin altura relativa (requiere clip_stats.csv con 'height_ratio').", fontsize=8, va="top", transform=ax.transAxes)
    # primer tocado / genero / zonas
    ax = fig.add_subplot(gs[1, 2])
    if len(k["zones"]):
        t = k["zones"].sort_values("size", ascending=False).head(6); x = np.arange(len(t))
        ax.bar(x, 100 * t["mean"], color=C_WIN, width=0.5)
        for i, (m, n) in enumerate(zip(t["mean"], t["size"])):
            ax.text(i, 100 * m + 1.5, f"{100 * m:.0f}%\nn={int(n)}", ha="center", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels([textwrap.shorten(str(i), 12, placeholder="..") for i in t.index], fontsize=7, rotation=20); ax.set_ylim(0, 115)
        ax.set_title("Por zona de la pista (clip_stats)", loc="left"); ax.grid(axis="y", alpha=0.3)
    else:
        rows = [("Primer tocado del asalto", _fmt_pct(k["first_touch_wr"]), k["first_touch_n"]),
                ("Con ventaja en el marcador", _fmt_pct(k["state"].loc["Ventaja", "mean"]) if len(k["state"]) else "n/d", int(k["state"].loc["Ventaja", "size"]) if len(k["state"]) else 0),
                ("Empatado", _fmt_pct(k["state"].loc["Empate", "mean"]) if len(k["state"]) else "n/d", int(k["state"].loc["Empate", "size"]) if len(k["state"]) else 0),
                ("En desventaja", _fmt_pct(k["state"].loc["Desventaja", "mean"]) if len(k["state"]) else "n/d", int(k["state"].loc["Desventaja", "size"]) if len(k["state"]) else 0),
                ("Punto de asalto a favor (14 / 4)", _fmt_pct(k["matchpoint_wr"]), k["matchpoint_n"]),
                ("Punto de asalto en contra", _fmt_pct(k["saved_wr"]), k["saved_n"])]
        _table(ax, pd.DataFrame(rows, columns=["situacion", "% ganados", "n"]), fontsize=7.5, title="Situaciones clave (manifiesto)", col_w=[0.6, 0.2, 0.2], trunc=40)
    _footer(fig, "Lado del arbitro: 'left'/'right' del manifiesto (fotl/fotr). Mano, altura, zonas y tipos requieren clip_stats.csv / taxonomy_npz36.csv; si no existen se muestran fallbacks basados solo en el marcador. "
                 "'Ventaja/Empate/Desventaja' = diferencia de marcador ANTES del tocado.")
    pdf.savefig(fig); plt.close(fig)


def _page_heatmap(pdf, S):
    k, v = S["k"], S["valid"]
    fig = _new_page("Mapa de calor de la pista", "Donde gana y donde pierde los tocados (coordenadas relativas: mi fondo a la izquierda)", 4, S["name"])
    ax = fig.add_axes([0.04, 0.50, 0.92, 0.38])
    draw_piste(ax)
    xm = pd.Series(np.nan, index=v.index, dtype=float)
    if {"cs_x_touch", "cs_x_touch_unit", "cs_x_touch_origin"} <= set(v.columns):
        for unit in ("m", "piste_fraction_0_1", "piste_fraction_minus1_1"):
            use = v.cs_x_touch_unit.eq(unit) & v.cs_x_touch_origin.eq("piste_center")
            xm.loc[use] = _x_to_meters(v.loc[use, "cs_x_touch"], unit=unit)
    has_x = xm.notna().sum() >= 5
    if has_x:
        d = v[xm.notna()].copy()
        xm = xm.loc[d.index]
        # no se recortan las posiciones: los valores fuera de pista se contabilizan por separado en el pie
        d["x_rel"] = np.where(d["side"] == "right", -xm, xm)
        bins = np.arange(-7, 7.01, 0.5)
        hw, _ = np.histogram(d.loc[d["won"], "x_rel"], bins=bins); hl, _ = np.histogram(d.loc[d["lost"], "x_rel"], bins=bins)
        mx = max(hw.max(), hl.max(), 1)
        centers = (bins[:-1] + bins[1:]) / 2
        W = 0.75
        ax.bar(centers, 1.2 * hw / mx, bottom=W + 0.05, width=0.48, color=C_WIN, alpha=0.85, label=f"ganados (n={int(hw.sum())})")
        ax.bar(centers, -1.2 * hl / mx, bottom=-W - 0.6, width=0.48, color=C_LOSS, alpha=0.85, label=f"perdidos (n={int(hl.sum())})")
        ax.plot([-7, 7], [-W - 0.6, -W - 0.6], color="#999", lw=0.6)
        tot = hw + hl
        with np.errstate(invalid="ignore", divide="ignore"):
            net = np.where(tot > 0, (hw - hl) / np.maximum(tot, 1), np.nan)
        cmap = plt.get_cmap("RdYlGn")
        for cx, nv, n in zip(centers, net, tot):
            if n > 0:
                ax.add_patch(Rectangle((cx - 0.25, -W), 0.5, 2 * W, facecolor=cmap(0.5 + 0.5 * nv), alpha=min(0.25 + n / mx * 0.7, 0.95), edgecolor="none", zorder=2.5))
        ax.set_ylim(-W - 2.4, W + 2.0); ax.legend(loc="upper right", fontsize=7.5, frameon=False)
        ax.text(0, W + 1.6, "arriba: tocados GANADOS por posicion del tocado | abajo: PERDIDOS | color de la pista: balance neto (verde gana, rojo pierde)", ha="center", fontsize=7.5, color="#333")
        note = f"Posiciones con unidad y origen declarados: {len(d)}; fuera de [-7, 7] m: {int((d.x_rel.abs() > 7).sum())}. No se saturan al borde."
    else:
        ax.text(0, 1.45, "Sin suficientes posiciones con unidad y centro de pista verificados.", ha="center", fontsize=9, color=C_LOSS, fontweight="bold")
        ax.text(0, -1.45, "Las coordenadas de imagen no se convierten en metros por su rango; se muestra sólo el esquema.", ha="center", fontsize=7.5, color="#333")
        ax.set_ylim(-1.9, 1.9)
        note = "Sin mapa métrico: faltan unidad, origen o al menos cinco posiciones válidas"
    # abajo: mapa de estados del marcador (real, del manifiesto)
    ax2 = fig.add_axes([0.07, 0.09, 0.40, 0.36])
    map_v = v if len(v[SCOPE_COLUMNS].drop_duplicates()) == 1 else v.iloc[:0]
    observed_max = map_v[["my_before", "opp_before"]].max().max()
    tgt = int(observed_max) + 1 if pd.notna(observed_max) else 1
    piv = map_v.pivot_table(index="opp_before", columns="my_before", values="won", aggfunc="mean")
    cnt = map_v.pivot_table(index="opp_before", columns="my_before", values="won", aggfunc="size")
    rng = list(range(0, tgt))
    piv = piv.reindex(index=rng, columns=rng); cnt = cnt.reindex(index=rng, columns=rng)
    im = ax2.imshow(100 * piv.to_numpy(dtype=float), origin="lower", cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax2.set_xlabel("mi marcador antes del tocado", fontsize=8); ax2.set_ylabel("marcador del rival antes del tocado", fontsize=8)
    ax2.set_xticks(range(0, tgt, 2)); ax2.set_yticks(range(0, tgt, 2)); ax2.tick_params(labelsize=7)
    ax2.set_title("Mapa de estados del marcador: % tocados ganados en cada situacion", loc="left", fontsize=9)
    cb = fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.02); cb.ax.tick_params(labelsize=7); cb.set_label("% ganados", fontsize=7)
    ax2.plot([0, tgt - 1], [0, tgt - 1], color="k", lw=0.6, ls=":")
    ax3 = fig.add_axes([0.55, 0.09, 0.37, 0.36])
    cm = cnt.to_numpy(dtype=float)
    im2 = ax3.imshow(cm, origin="lower", cmap="Blues", aspect="auto")
    ax3.set_xlabel("mi marcador antes del tocado", fontsize=8); ax3.set_ylabel("marcador del rival", fontsize=8)
    ax3.set_xticks(range(0, tgt, 2)); ax3.set_yticks(range(0, tgt, 2)); ax3.tick_params(labelsize=7)
    ax3.set_title("Numero de tocados en cada estado del marcador", loc="left", fontsize=9)
    cb2 = fig.colorbar(im2, ax=ax3, fraction=0.04, pad=0.02); cb2.ax.tick_params(labelsize=7); cb2.set_label("tocados", fontsize=7)
    ax3.plot([0, tgt - 1], [0, tgt - 1], color="k", lw=0.6, ls=":")
    _footer(fig, f"Pista 14 m: lineas de guardia a 2 m del centro, zonas de aviso (2 m) en cada fondo, prolongaciones de 1.5 m. Posiciones: {note}. Mapa de estados: clips observados de un alcance compatible, n={len(map_v)}; "
                 "no presupone objetivo ni resultado final; no se mezclan alcances.")
    pdf.savefig(fig); plt.close(fig)


def _page_inside(pdf, S):
    k, v, b = S["k"], S["valid"], S["bouts"]
    fig = _new_page("Dentro del asalto", "Tercios, arranque / cierre, rachas y momentum, remontadas y derrumbes, presion", 5, S["name"])
    gs = fig.add_gridspec(2, 3, left=0.05, right=0.98, top=0.86, bottom=0.10, hspace=0.5, wspace=0.3)
    ax = fig.add_subplot(gs[0, 0])
    th, ph = k["thirds"], k["phase"]
    rows = []
    for i in th.index:
        rows.append((str(i), th.loc[i, "mean"], th.loc[i, "size"]))
    for i in ("Arranque (3 primeros)", "Cierre (3 ultimos)"):
        if i in ph.index:
            rows.append((i, ph.loc[i, "mean"], ph.loc[i, "size"]))
    ax.set_title("Tercios del asalto y arranque / cierre", loc="left")
    if rows:
        x = np.arange(len(rows))
        ax.bar(x, [100 * r[1] for r in rows], color=[C_WIN] * 3 + [C_DARK] * 2, width=0.55)
        for i, r in enumerate(rows):
            ax.text(i, 100 * r[1] + 1.5, f"{100 * r[1]:.0f}%\nn={int(r[2])}", ha="center", fontsize=7, zorder=4,
                    bbox=dict(facecolor="white", alpha=0.75, lw=0, pad=0.6))
        ax.set_xticks(x); ax.set_xticklabels([textwrap.fill(r[0], 10) for r in rows], fontsize=7); ax.set_ylim(0, 115)
        ax.axhline(100 * k["touch_wr"], color=C_NEU, ls="--", lw=1); ax.set_ylabel("% tocados ganados", fontsize=8); ax.grid(axis="y", alpha=0.3)
    else:
        ax.axis('off'); ax.text(0, 0.9, f"Sin fases agregadas evaluables.\nn_evaluable={k['n_phase_evaluable']} grupos.", transform=ax.transAxes, fontsize=8, va='top')
    # rachas
    ax = fig.add_subplot(gs[0, 1])
    ax.set_title("Rachas maximas por asalto", loc="left")
    runs = b[b.path_metrics_known & b.max_run_won.notna() & b.max_run_lost.notna()]
    if len(runs):
        mxr = max(int(runs["max_run_won"].max()), int(runs["max_run_lost"].max()), 1)
        bins = np.arange(0.5, mxr + 1.5)
        ax.hist(runs["max_run_won"], bins=bins, color=C_WIN, alpha=0.75, label=f"tocados seguidos propios (media {runs['max_run_won'].mean():.1f})")
        ax.hist(runs["max_run_lost"], bins=bins, color=C_LOSS, alpha=0.6, label=f"tocados seguidos rivales (media {runs['max_run_lost'].mean():.1f})")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)  # hueco para la leyenda (antes pisaba las barras mas altas)
        ax.set_xlabel("racha maxima dentro del asalto", fontsize=8); ax.set_ylabel("asaltos", fontsize=8); ax.legend(fontsize=6.5, frameon=False, loc="upper right"); ax.grid(axis="y", alpha=0.3)
    else:
        ax.axis('off'); ax.text(0, 0.9, 'Sin trayectoria suficiente para\nrachas maximas de asalto (n=0).', transform=ax.transAxes, fontsize=8, va='top')
    # momentum
    ax = fig.add_subplot(gs[0, 2])
    ax.set_title("Momentum: tocado siguiente", loc="left")
    vals = [(k["p_win_after_win"], k["n_after_win"], "tras GANAR\nel anterior"), (k["p_win_after_loss"], k["n_after_loss"], "tras PERDER\nel anterior")]
    x = np.arange(2)
    ax.bar(x, [np.nan if pd.isna(a) else 100 * a for a, _, _ in vals], color=[C_WIN, C_LOSS], width=0.5)
    for i, (a, n, _) in enumerate(vals):
        ax.text(i, (0 if pd.isna(a) else 100 * a) + 1.5, f"{_fmt_pct(a)}\nn={n}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([t for _, _, t in vals], fontsize=8); ax.set_ylim(0, 115); ax.set_xlim(-0.6, 1.6)
    ax.axhline(100 * k["touch_wr"], color=C_NEU, ls="--", lw=1, label=f"media {_fmt_pct(k['touch_wr'])}"); ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.set_ylabel("% gana el siguiente tocado", fontsize=8); ax.grid(axis="y", alpha=0.3)
    # remontadas / derrumbes
    ax = fig.add_subplot(gs[1, 0:2])
    cb, cl = k["comebacks"], k["collapses"]
    rows = []
    def _tour(r):  # no repetir el ano si ya va en el id del torneo (evita truncar 'tauberbischofsheimfoil2022')
        tid, yr = str(r["tournament_id"]), _fmt_num(r["year"])
        return tid if yr == "n/d" or yr in tid else f"{tid} {yr}"
    for _, r in cb.head(5).iterrows():
        rows.append(("REMONTADA", _tour(r), r["opponent"], f"-{abs(int(r['max_deficit']))}", r["score"]))
    for _, r in cl.head(5).iterrows():
        rows.append(("DERRUMBE", _tour(r), r["opponent"], f"+{int(r['max_lead'])}", r["score"]))
    df = pd.DataFrame(rows, columns=["tipo", "torneo", "rival", "max dif.", "final"])
    _table(ax, df, fontsize=7, title=f"Remontadas ({len(cb)} asaltos ganados tras ir -3 o peor) y derrumbes ({len(cl)} perdidos tras ir +3 o mejor) - ejemplos",
           col_w=[0.16, 0.3, 0.3, 0.12, 0.12], trunc=30)
    # presion (etiquetas cortas: la primera desbordaba sobre la columna %)
    ax = fig.add_subplot(gs[1, 2])
    rows = [("Bajo presion (rival a <=2 y delante)", _fmt_pct(k["pressure_wr"]), k["pressure_n"]),
            ("Cerrando (yo a <=2 del final)", _fmt_pct(k["closing_wr"]), k["closing_n"]),
            ("Punto de asalto a favor", _fmt_pct(k["matchpoint_wr"]), k["matchpoint_n"]),
            ("Punto de asalto en contra (salvados)", _fmt_pct(k["saved_wr"]), k["saved_n"]),
            ("Asaltos ajustados (<=2) ganados", _fmt_pct(k["tight_wr"]), len(k["tight"])),
            ("Primer tocado del asalto", _fmt_pct(k["first_touch_wr"]), k["first_touch_n"])]
    _table(ax, pd.DataFrame(rows, columns=["situacion", "%", "n"]), fontsize=6.8, title="Presion", col_w=[0.68, 0.15, 0.17], trunc=38)
    _footer(fig, f"Tercios: solo secuencias completas y finalizadas, n_evaluable={k['n_phase_evaluable']}. Rachas/transiciones: eventos simples adyacentes del nucleo; los huecos y dobles interrumpen el orden. "
                 f"Remontadas/cambios de ventaja: trayectoria y resultado respaldados, n_evaluable={k['n_comeback_evaluable']}. Son observaciones de muestra, no indices psicologicos.")
    pdf.savefig(fig); plt.close(fig)


def _page_rivals(pdf, S):
    k = S["k"]
    fig = _new_page("Rivales", "Top 10 por clips etiquetados; cuotas retrospectivas por rival", 6, S["name"])
    gs = fig.add_gridspec(2, 2, left=0.15, right=0.98, top=0.86, bottom=0.10, hspace=0.45, wspace=0.42, height_ratios=[1.1, 1])
    r = k["rivals"]
    ax = fig.add_subplot(gs[0, 0])
    ax.set_title("Top 10 rivales: tocados ganados / perdidos", loc="left")
    if len(r):
        t = r.head(10); y = np.arange(len(t))
        ax.barh(y, t["won"], color=C_WIN, label="ganados"); ax.barh(y, -t["lost"], color=C_LOSS, label="perdidos")
        for i, (w, l, bw, bl) in enumerate(zip(t["won"], t["lost"], t["bw"], t["bl"])):
            record = f"{int(bw)}W-{int(bl)}L" if bw + bl > 0 else "final n/d"
            ax.text(w + 0.5, i, f"{int(w)}  |  {record}", va="center", fontsize=7)
            ax.text(-l - 0.5, i, f"{int(l)}", va="center", ha="right", fontsize=7)
        ax.set_yticks(y); ax.set_yticklabels([textwrap.shorten(str(i), 24, placeholder="..") for i in t.index], fontsize=7.5); ax.invert_yaxis()
        ax.axvline(0, color="k", lw=0.6); ax.legend(fontsize=7, frameon=False, loc="lower right"); ax.set_xlabel("tocados", fontsize=8)
        lim = max(t["won"].max(), t["lost"].max()) * 1.6
        ax.set_xlim(-lim * 0.75, lim)
    ax = fig.add_subplot(gs[0, 1])
    ax.set_title("% tocados ganados por rival (n >= 12 o >= 2 asaltos)", loc="left")
    if len(r):
        e = r[(r["touches"] >= 12) | (r["bouts"] >= 2)].sort_values("touch_wr")
        e = pd.concat([e.head(6), e.tail(6)]).drop_duplicates()
        y = np.arange(len(e))
        ax.barh(y, 100 * e["touch_wr"], color=[C_LOSS if w < 0.5 else C_WIN for w in e["touch_wr"]])
        for i, (w, n) in enumerate(zip(e["touch_wr"], e["touches"])):
            ax.text(100 * w + 1, i, f"{100 * w:.0f}% (n={int(n)})", va="center", fontsize=7)
        ax.set_yticks(y); ax.set_yticklabels([textwrap.shorten(str(i), 24, placeholder="..") for i in e.index], fontsize=7.5); ax.invert_yaxis(); ax.set_xlim(0, 120)
        ax.axvline(50, color=C_NEU, ls="--", lw=0.8); ax.set_xlabel("% tocados ganados (6 peores y 6 mejores)", fontsize=8)
    ax = fig.add_subplot(gs[1, 0])
    _table(ax, _riv_df(k["nemesis"]), fontsize=7.2, title="Rivales con menor cuota observada (peor % de tocados, con muestra)", col_w=[0.42, 0.13, 0.13, 0.16, 0.16], trunc=30)
    ax = fig.add_subplot(gs[1, 1])
    _table(ax, _riv_df(k["clients"]), fontsize=7.2, title="Rivales con mayor cuota observada (mejor % de tocados, con muestra)", col_w=[0.42, 0.13, 0.13, 0.16, 0.16], trunc=30)
    _footer(fig, f"Tocados: etiquetas left/right por clip, no resultados finales. Resultados W-L: solo evidencia suficiente del nucleo, n_evaluable={k['n_evaluable']}. El resto queda desconocido. Mano del rival: estimacion clip_stats si existe.")
    pdf.savefig(fig); plt.close(fig)


def _riv_df(r: pd.DataFrame) -> pd.DataFrame:
    if r is None or len(r) == 0:
        return pd.DataFrame()
    d = pd.DataFrame({"rival": r.index, "toc. G": r["won"].astype(int).values, "toc. P": r["lost"].astype(int).values,
                      "% toc.": (100 * r["touch_wr"]).round(0).astype(int).astype(str).values + "%",
                      "asaltos": [f"{int(a)}W-{int(b)}L (n={int(a + b)})" if a + b > 0 else "n/d (n=0)" for a, b in zip(r["bw"], r["bl"])]})
    if "hand" in r.columns and not (r["hand"].astype(str) == "n/d").all():
        d["mano"] = r["hand"].astype(str).values
    return d


def _page_fencer_stats(pdf, S, man, page_no: int) -> int:
    """Pagina opcional con la figura del agente fencer_stats (plot_profile), si el modulo existe y funciona."""
    from . import fencer_stats as fs
    if fs is None or not hasattr(fs, "fencer_profile") or not hasattr(fs, "plot_profile"):
        return page_no
    try:
        prof = S.get("_fs_profile") or scoped_profile(man, S["name"], n_perm=50)
        S["_fs_profile"] = prof
        fig = _new_page("Anexo C - Evidencia por alcance", prof["scope_note"], page_no, S["name"])
        table = pd.DataFrame(prof["by_scope"])[SCOPE_COLUMNS + ["n_bouts", "n_bouts_decided", "touches", "touch_win_pct", "bout_win_pct", "n_bouts_phase"]]
        table["touch_win_pct"] = table.touch_win_pct.map(_fmt_pct)
        table["bout_win_pct"] = table.bout_win_pct.map(_fmt_pct)
        _table(fig.add_axes([0.02, 0.12, 0.96, 0.7]), table, fontsize=6.4, trunc=22)
        try:  # dejar sitio al pie (antes solapaba con el xlabel 'margen' del histograma)
            fig.text(0.03, 0.07, "n_bouts_decided = resultados evaluables; touches = puntos del intervalo; n_bouts_phase = secuencias completas finalizadas.", fontsize=8)
        except Exception:
            pass
        fig.text(0.01, 0.006, f"Anexo C - fencer_stats con alcances separados | pag. {page_no}", fontsize=7, color="#555")
        pdf.savefig(fig); plt.close(fig)
        return page_no + 1
    except Exception as e:
        print(f"[dossier] fencer_stats.plot_profile fallo: {e!r}")
        plt.close("all")
        return page_no


def _pages_annex(pdf, S, page_no: int, max_clip_rows: int = MAX_CLIP_ROWS) -> int:
    b, c = S["bouts"], S["clips"]
    # asaltos
    cols = ["year", "tournament_id", "opponent", "side", "score", "result", "format", "n_clips", "pct_ok", "max_run_won", "max_deficit"]
    d = b[cols].copy()
    d["pct_ok"] = d["pct_ok"].map(_fmt_pct)
    d = d.rename(columns={"year": "ano", "tournament_id": "torneo", "opponent": "rival", "side": "lado", "score": "marcador", "result": "res.", "format": "formato",
                          "n_clips": "clips", "pct_ok": "% ok", "max_run_won": "racha+", "max_deficit": "dif. min"})
    per = 30
    for i in range(0, max(len(d), 1), per):
        fig = _new_page("Anexo A - Grupos observados", f"{len(b)} grupos; marcador = extremo observado; res. '?' cuando el resultado final no es evaluable", page_no, S["name"]); page_no += 1
        ax = fig.add_axes([0.04, 0.06, 0.92, 0.82])
        _table(ax, d.iloc[i:i + per], fontsize=6.8, col_w=[0.06, 0.2, 0.22, 0.06, 0.08, 0.05, 0.08, 0.06, 0.06, 0.06, 0.07], trunc=30)
        _footer(fig, "lado = lado del arbitro donde tiro el tirador; racha+ = maximo de tocados seguidos ganados; dif. min = peor diferencia de marcador durante el asalto.")
        pdf.savefig(fig); plt.close(fig)
    # clips
    cc = c.sort_values(["year", "tournament_id", "bout_id", "phrase_idx"]).copy()
    cc["res"] = np.select([cc["won"], cc["lost"], cc.touch.eq("double")], ["G", "P", "dbl"], "?")
    cc["marcador"] = [FS._score_text(a, z) for a, z in zip(cc.my_score, cc.opp_score)]
    show = cc[["year", "tournament_id", "opponent", "marcador", "res", "flag", "clip_id", "download_url"]].rename(
        columns={"year": "ano", "tournament_id": "torneo", "opponent": "rival", "clip_id": "clip", "download_url": "URL"})
    if "local_video" in cc.columns and cc["local_video"].any():
        show.insert(6, "local", np.where(cc["local_video"], "si", ""))
    n_total = len(show); show = show.head(max_clip_rows)
    per = 42
    for i in range(0, max(len(show), 1), per):
        fig = _new_page("Anexo B - Clips", f"{n_total} clips del tirador ({'todos' if n_total <= max_clip_rows else f'primeros {max_clip_rows}; lista completa en el CSV adjunto'}), con URL", page_no, S["name"]); page_no += 1
        ax = fig.add_axes([0.03, 0.05, 0.94, 0.84])
        cw = [0.05, 0.13, 0.17, 0.07, 0.04, 0.08, 0.16, 0.30] if "local" not in show.columns else [0.05, 0.12, 0.16, 0.07, 0.04, 0.08, 0.05, 0.14, 0.29]
        _table(ax, show.iloc[i:i + per], fontsize=5.6, col_w=cw, trunc=64)
        _footer(fig, "res: G = tocado ganado, P = perdido, dbl = 'double' (no cuenta en W/L). flag: coherencia del marcador segun manifest.annotate_bouts.")
        pdf.savefig(fig); plt.close(fig)
    return page_no


# ---------------------------------------------------------------- API publica
def build_dossier(name: str, man: pd.DataFrame, out_pdf: str | os.PathLike, clip_stats_df=None, taxonomy_df=None, tournaments_df=None,
                  fie_info=None, videos_dir=None, stats: dict | None = None) -> str:
    """Genera el PDF multipagina del tirador y un CSV con todos sus clips junto al PDF. Devuelve la ruta del PDF."""
    S = stats if stats and stats.get("reporting_schema") == "scopes_v1" and stats.get("manifest_signature") == FS._key(reporting_manifest(man), "reporting")[1].hex() else compute_stats(name, man, clip_stats_df, taxonomy_df, tournaments_df, fie_info, videos_dir)
    out_pdf = Path(out_pdf); out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_pdf) as pdf:
        _page_cover(pdf, S)
        _page_evolution(pdf, S)
        _page_how(pdf, S)
        _page_heatmap(pdf, S)
        _page_inside(pdf, S)
        _page_rivals(pdf, S)
        pn = _pages_annex(pdf, S, 7)
        _page_fencer_stats(pdf, S, man, pn)
        d = pdf.infodict(); d["Title"] = f"Dossier {S['name']}"; d["Author"] = "fencingly dossier.py"
    keep = [k for k in ("clip_id", "bout_id", "tournament_id", "year", "opponent", "side", "my_score", "opp_score", "won", "touch", "flag", "label_ok", "download_url",
                        "touch_scored", "touch_source", "weapon", "gender", "bout_format", "statistics_scope", "format_source", "target_score", "outcome_known",
                        "comeback_eligible", "phase_metrics_known", "sequence_complete") if k in S["clips"].columns]
    S["clips"][keep].to_csv(out_pdf.with_suffix(".clips.csv"), index=False)
    return str(out_pdf)


def _md_table(df: pd.DataFrame, index_name: str | None = None, fmt_pct_cols=()) -> str:
    if df is None or len(df) == 0:
        return "_sin datos_\n"
    d = df.copy()
    if index_name is not None:
        d = d.reset_index().rename(columns={d.index.name or "index": index_name})
    for col in fmt_pct_cols:
        if col in d.columns:
            d[col] = d[col].map(lambda x: _fmt_pct(x))
    for col in d.columns:
        if d[col].dtype.kind == "f":
            d[col] = d[col].round(2)
    lines = ["| " + " | ".join(str(c) for c in d.columns) + " |", "|" + "---|" * len(d.columns)]
    for row in d.itertuples(index=False):
        lines.append("| " + " | ".join("n/d" if not BF.present(x) else str(x) for x in row) + " |")
    return "\n".join(lines) + "\n"


def dossier_markdown(name: str, man: pd.DataFrame, clip_stats_df=None, taxonomy_df=None, tournaments_df=None, fie_info=None, stats: dict | None = None) -> str:
    S = stats if stats and stats.get("reporting_schema") == "scopes_v1" and stats.get("manifest_signature") == FS._key(reporting_manifest(man), "reporting")[1].hex() else compute_stats(name, man, clip_stats_df, taxonomy_df, tournaments_df, fie_info)
    k = S["k"]
    y0, y1 = k["years"]
    md = [f"# Dossier: {S['name']}", "",
          f"{k['gender']} | {k['n_tours']} torneos ({_fmt_num(y0)}-{_fmt_num(y1)}) | {k['n_clips']} clips ({_fmt_pct(k['pct_ok'])} con coherencia interna), {k['n_valid']} etiquetas left/right, {k['n_double']} 'double'", ""]
    if _fmt_fie(fie_info):
        md += ["FIE: " + _fmt_fie(fie_info), ""]
    md += ["## KPIs", "",
           f"- Clips etiquetados: **{k['touches_won']}-{k['touches_lost']}** ({_fmt_pct(k['touch_clip_rate'])}, n={k['touch_clip_n']}; percentil descriptivo {_fmt_num(k['p_touch_wr'])})",
           f"- Resultados finales evaluables: **{k['n_evaluable']}** de {k['n_bouts']} grupos; cuota {_fmt_pct(k['bout_wr'])}, percentil descriptivo {_fmt_num(k['p_bout_wr'])}.",
           f"- Rivales distintos: {k['n_opps']} | Bajo presion: {_fmt_pct(k['pressure_wr'])} (n={k['pressure_n']}) | Cerrando: {_fmt_pct(k['closing_wr'])} (n={k['closing_n']})",
           f"- Momentum: gana el siguiente tras ganar {_fmt_pct(k['p_win_after_win'])} / tras perder {_fmt_pct(k['p_win_after_loss'])}",
           f"- Remontadas/cambios de ventaja: {len(k['comebacks'])}/{len(k['collapses'])} observados con n_evaluable={k['n_comeback_evaluable']}; sin evidencia no equivale a ausencia real. Ajustados: {_fmt_pct(k['tight_wr'])} (n={len(k['tight'])}).", "",
           "## Resumen ejecutivo", ""] + [f"{i}. {s}" for i, s in enumerate(S["summary"], 1)] + [""]
    md += ["## Evolucion", "", "### Por ano", _md_table(k["by_year"], "ano", ("touch_wr", "bout_wr")),
           "### Por tipo de competicion", _md_table(k["by_comp"], "tipo", ("touch_wr", "bout_wr")),
           "### Por pais", _md_table(k["by_country"], "pais", ("touch_wr", "bout_wr")),
           "### Formato declarado / unknown", _md_table(k["by_format"], "formato", ("touch_wr", "bout_wr"))]
    md += ["## Como gana / pierde", ""]
    if len(k["types"]):
        md += [f"### Tipos de tocado ({k['types'].attrs.get('src')})", _md_table(k["types"], "tipo", ("wr",))]
    else:
        md += ["_Sin taxonomia de acciones (taxonomy_npz36.csv / clip_stats.action_type no disponibles)._", ""]
    md += [f"- Mano: {k['hand']}", "", "### Lado del arbitro", _md_table(k["side_wr"].rename(columns={"mean": "touch_wr", "size": "n"}), "lado", ("touch_wr",)),
           "### Segun marcador antes del tocado", _md_table(k["state"].rename(columns={"mean": "touch_wr", "size": "n"}), "situacion", ("touch_wr",))]
    if len(k["vs_hand"]):
        md += ["### Vs zurdos / diestros", _md_table(k["vs_hand"].rename(columns={"mean": "touch_wr", "size": "n"}), "mano rival", ("touch_wr",))]
    if len(k["vs_height"]):
        md += ["### Vs mas altos / bajos", _md_table(k["vs_height"].rename(columns={"mean": "touch_wr", "size": "n"}), "altura rival", ("touch_wr",))]
    md += ["## Dentro del asalto", "", "### Tercios", _md_table(k["thirds"].rename(columns={"mean": "touch_wr", "size": "n"}), "tercio", ("touch_wr",)),
           "### Arranque / cierre", _md_table(k["phase"].rename(columns={"mean": "touch_wr", "size": "n"}), "fase", ("touch_wr",))]
    ex = []
    for _, r in k["comebacks"].head(5).iterrows():
        ex.append(f"- Remontada: {r['tournament_id']} vs {r['opponent']} desde {int(r['max_deficit'])} -> {r['score']}")
    for _, r in k["collapses"].head(5).iterrows():
        ex.append(f"- Derrumbe: {r['tournament_id']} vs {r['opponent']} desde +{int(r['max_lead'])} -> {r['score']}")
    md += ["### Remontadas / derrumbes (ejemplos)"] + (ex or ["_ninguno_"]) + [""]
    md += ["## Rivales", "", "### Top 10", _md_table(k["rivals"].head(10)[["touches", "won", "lost", "touch_wr", "bw", "bl"]], "rival", ("touch_wr",)),
           "### Rivales con menor cuota observada", _md_table(k["nemesis"][["won", "lost", "touch_wr", "bw", "bl"]], "rival", ("touch_wr",)),
           "### Rivales con mayor cuota observada", _md_table(k["clients"][["won", "lost", "touch_wr", "bw", "bl"]], "rival", ("touch_wr",))]
    md += ["## Anexo: asaltos", _md_table(S["bouts"][["year", "tournament_id", "opponent", "side", "score", "result", "format", "n_clips"]])]
    # perfil externo (fencer_stats) si existe
    from . import fencer_stats as fs
    if fs is not None and hasattr(fs, "fencer_profile") and hasattr(fs, "profile_markdown"):
        try:
            prof = S.get("_fs_profile") or scoped_profile(man, S["name"], n_perm=50)
            S["_fs_profile"] = prof
            md += ["", "## Evidencia por formato y alcance (fencer_stats)", "", prof["scope_note"],
                   _md_table(S["k"]["by_scope"], fmt_pct_cols=("bout_win_rate", "point_share", "touch_clip_rate"))]
        except Exception as e:
            md += ["", f"_fencer_stats disponible pero fallo: {e!r}_"]
    md += ["", f"_Origen torneos: {S['tsrc']}. clip_stats: {S['csinfo'].get('src') or 'no'}. taxonomia: {S['txsrc'] or 'no'}._"]
    return "\n".join(md)


if __name__ == "__main__":
    import argparse, time
    ap = argparse.ArgumentParser(description="Dossier de tirador (florete)")
    ap.add_argument("name"); ap.add_argument("--man", default=str(WORK / "manifest_foil.csv"))
    ap.add_argument("--out", default=None); ap.add_argument("--md", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    man = pd.read_csv(a.man, low_memory=False)
    S = compute_stats(a.name, man)
    out = a.out or str(HERE / "out" / f"dossier_{_norm(S['name']).replace(' ', '_')}.pdf")
    p = build_dossier(S["name"], man, out, stats=S)
    if a.md:
        Path(p).with_suffix(".md").write_text(dossier_markdown(S["name"], man, stats=S), encoding="utf-8")
    print(p, f"{time.time() - t0:.1f}s")
