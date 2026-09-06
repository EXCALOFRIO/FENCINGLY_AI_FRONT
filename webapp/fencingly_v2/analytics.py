"""Analitica sin modelo: lo que los datos ya dicen sobre el arbitraje y los tiradores.

  * first_light_stats: P(gana el que toco PRIMERO | dt) global, por ano y por torneo -> como pesa 'tocar antes'.
  * phrase_stats: duracion de la frase (allez -> tocado) y posicion del tocado en el clip.
  * fencer_profiles: por tirador, tocados dados/recibidos, % con una sola luz, % primera luz, dt medio.
  * era_table: las mismas metricas por ano (deriva de criterio).
Entrada: index.csv (salida de dataset.build) fusionado con el manifiesto.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["status"].isin(["ok", "cached"])].copy()
    d["two_lights"] = d["n_valid_lights"] == 2
    d["first_light_wins"] = np.where(d["two_lights"] & d["first_light"].isin(["left", "right"]), d["first_light"] == d["touch"], np.nan)
    d["abs_dt"] = d["dt_ms"].abs()
    d["dt_bin"] = pd.cut(d["abs_dt"], [-1, 33, 100, 200, 300, 1e9], labels=["<=1 frame", "34-100 ms", "101-200 ms", "201-300 ms", ">300 ms"])
    return d


def first_light_stats(df: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    d = _prep(df); d = d[d["two_lights"]]
    keys = ([by] if by else []) + ["dt_bin"]
    g = d.groupby(keys, observed=True)["first_light_wins"].agg(["count", "mean"]).rename(columns={"count": "n", "mean": "p_first_light_wins"})
    return g.reset_index()


def phrase_stats(df: pd.DataFrame) -> pd.DataFrame:
    d = _prep(df)
    def dur(row):
        cr = row.get("clock_running_s")
        if isinstance(cr, str):
            try: cr = eval(cr)  # viene de CSV
            except Exception: cr = None
        if not cr or row.get("t_touch_s") is None:
            return np.nan
        return max(0.0, float(row["t_touch_s"]) - float(cr[0]))
    d["phrase_s"] = d.apply(dur, axis=1)
    return d[["clip_id", "tournament_id", "t_touch_s", "phrase_s", "n_valid_lights", "dt_ms", "first_light", "touch"]]


def fencer_profiles(df: pd.DataFrame, min_touches: int = 5) -> pd.DataFrame:
    d = _prep(df)
    rows = []
    for side, col in (("left", "fotl_name"), ("right", "fotr_name")):
        s = d[d[col].notna()].copy()
        s["fencer"] = s[col]; s["scored"] = s["touch"] == side
        s["first_light_me"] = np.where(s["two_lights"], s["first_light"] == side, np.nan)
        rows.append(s[["fencer", "scored", "two_lights", "first_light_me", "abs_dt", "tournament_id", "year"]])
    a = pd.concat(rows)
    g = a.groupby("fencer").agg(touches=("scored", "size"), scored=("scored", "sum"), pct_two_lights=("two_lights", "mean"),
                                pct_first_light=("first_light_me", "mean"), mean_abs_dt=("abs_dt", "mean"),
                                tournaments=("tournament_id", "nunique"))
    g["win_rate"] = g["scored"] / g["touches"]
    return g[g["touches"] >= min_touches].sort_values("touches", ascending=False).reset_index()


def era_table(df: pd.DataFrame) -> pd.DataFrame:
    d = _prep(df)
    g = d.groupby("year").agg(clips=("clip_id", "size"), pct_two_lights=("two_lights", "mean"),
                              p_first_light_wins=("first_light_wins", "mean"), mean_abs_dt=("abs_dt", "mean"))
    return g.reset_index()


def manifest_only_profiles(man: pd.DataFrame, min_touches: int = 20) -> pd.DataFrame:
    """Perfiles SIN video (solo metadatos): tocados por tirador, % ganados, marcador medio al anotar, por ano."""
    m = man[man["label_ok"]].copy()
    rows = []
    for side, col, other in (("left", "fotl_name", "fotr_name"), ("right", "fotr_name", "fotl_name")):
        s = m[m[col].notna()].copy()
        s["fencer"] = s[col]; s["scored"] = s["touch"] == side; s["opponent"] = s[other]
        s["my_score"] = s["left_score"] if side == "left" else s["right_score"]
        s["opp_score"] = s["right_score"] if side == "left" else s["left_score"]
        s["under_pressure"] = (s["opp_score"] >= 13) & (s["opp_score"] > s["my_score"])
        rows.append(s[["fencer", "opponent", "scored", "under_pressure", "tournament_id", "year"]])
    a = pd.concat(rows)
    g = a.groupby("fencer").agg(touches=("scored", "size"), scored=("scored", "sum"), opponents=("opponent", "nunique"),
                                tournaments=("tournament_id", "nunique"), first_year=("year", "min"), last_year=("year", "max"),
                                pressure_touches=("under_pressure", "sum"))
    g["win_rate"] = g["scored"] / g["touches"]
    return g[g["touches"] >= min_touches].sort_values("touches", ascending=False).reset_index()
