"""Manifiesto limpio a partir de los JSON de fencingdatabase (sin tocar un solo video).

Regla central: dentro de cada asalto (torneo + tirador izq + tirador der), ordenados por marcador,
el clip es COHERENTE si el marcador sube exactamente 1 punto en el lado que dice `touch`.
Todo lo demas (marcador repetido, correcciones, 'double', saltos) se etiqueta para revisarlo o descartarlo.
"""
from __future__ import annotations
import json, re
from pathlib import Path
import numpy as np
import pandas as pd
from .bout_formats import assign_bout_ids, numeric_scores

YEAR_RE = re.compile(r"(20\d\d)")


def load_clips(json_path, weapon: str | None = "foil") -> pd.DataFrame:
    """json_path: ruta a un JSON (lista de clips) o directamente la lista/DataFrame ya cargada (p.ej. de data_source)."""
    if isinstance(json_path, pd.DataFrame):
        df = json_path.copy()
    elif isinstance(json_path, (list, tuple)):
        df = pd.DataFrame(list(json_path))
    else:
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        df = pd.DataFrame(data)
    for c in ("fotl_name", "fotr_name", "gender", "download_url", "left_score", "right_score", "touch", "tournament_id", "weapon"):
        if c not in df.columns:
            df[c] = np.nan
    if weapon:
        df = df[df["weapon"] == weapon].copy()
    df["year"] = df["tournament_id"].astype(str).str.extract(YEAR_RE)[0].astype("Int64")
    if "clip_id" not in df.columns:
        df["clip_id"] = df["gfycat_gfy_id"] if "gfycat_gfy_id" in df.columns else None
    df["has_names"] = df["fotl_name"].notna() & df["fotr_name"].notna()
    df = assign_bout_ids(df)
    for side in ("left_score", "right_score"):
        numeric = numeric_scores(df[side])
        if (df[side].notna() & numeric.isna()).any():
            df[side + "_raw"] = df[side]
        df[side] = numeric
    scores = df[["left_score", "right_score"]]
    df["score_valid"] = scores.notna().all(axis=1) & (scores % 1 == 0).all(axis=1) & (scores >= 0).all(axis=1) & (scores <= 45).all(axis=1)
    df["total"] = (df["left_score"] + df["right_score"]).where(df["score_valid"])
    return df.reset_index(drop=True)


def annotate_bouts(df: pd.DataFrame) -> pd.DataFrame:
    """Anade columnas: d_left, d_right (delta respecto al clip anterior del asalto), label_ok, flag, phrase_idx."""
    df = df.sort_values(["bout_id", "total", "left_score"], kind="stable").copy()
    df["d_left"] = df.groupby("bout_id")["left_score"].diff()
    df["d_right"] = df.groupby("bout_id")["right_score"].diff()
    df["phrase_idx"] = df.groupby("bout_id").cumcount()
    dl, dr, t = df["d_left"], df["d_right"], df["touch"]
    first = dl.isna()
    ok_first = first & (((df["left_score"] == 1) & (df["right_score"] == 0) & (t == "left")) |
                        ((df["left_score"] == 0) & (df["right_score"] == 1) & (t == "right")))
    ok = ((dl == 1) & (dr == 0) & (t == "left")) | ((dl == 0) & (dr == 1) & (t == "right")) | ok_first
    valid = df.get("score_valid", pd.Series(True, index=df.index))
    flag = np.select(
        [df["bout_id"].isna(), ~valid, t == "double", ok, (dl == 0) & (dr == 0), (dl + dr) > 1, ((dl < 0) | (dr < 0)), first],
        ["no_bout", "invalid_score", "double", "ok", "dup_score", "gap", "correction", "first_unknown"], default="inconsistent")
    df["flag"] = flag
    df["label_ok"] = df["flag"] == "ok"
    df["y"] = np.where(df["touch"] == "right", 1, np.where(df["touch"] == "left", 0, -1))
    return df


def make_splits(df: pd.DataFrame, test_tournaments: int = 3, val_tournaments: int = 3, seed: int = 7) -> pd.DataFrame:
    """Split por TORNEO (leave-tournaments-out): nunca el mismo asalto en train y test."""
    rng = np.random.default_rng(seed)
    tours = sorted(df["tournament_id"].dropna().unique().tolist())
    rng.shuffle(tours)
    test, val = set(tours[:test_tournaments]), set(tours[test_tournaments:test_tournaments + val_tournaments])
    df = df.copy()
    df["split"] = np.where(df["tournament_id"].isin(test), "test", np.where(df["tournament_id"].isin(val), "val", "train"))
    return df


def build_manifest(json_path, weapon: str | None = "foil", out_csv: str | Path | None = None, **split_kw) -> pd.DataFrame:
    df = make_splits(annotate_bouts(load_clips(json_path, weapon)), **split_kw)
    cols = ["clip_id", "tournament_id", "year", "gender", "fotl_name", "fotr_name", "left_score", "right_score",
            "touch", "y", "bout_id", "phrase_idx", "d_left", "d_right", "flag", "label_ok", "split", "download_url"]
    cols += [c for c in df.columns if c not in cols and c not in ("has_names", "total")]
    df = df[[c for c in cols if c in df.columns]].reset_index(drop=True)
    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
    return df


def summary(df: pd.DataFrame) -> str:
    lines = [f"clips: {len(df)}  | coherentes (label_ok): {int(df['label_ok'].sum())} ({df['label_ok'].mean():.1%})",
             "flags: " + ", ".join(f"{k}={v}" for k, v in df["flag"].value_counts().items()),
             "splits (solo label_ok): " + ", ".join(f"{k}={v}" for k, v in df[df.label_ok]["split"].value_counts().items()),
             "anos: " + ", ".join(f"{int(k)}={v}" for k, v in df["year"].value_counts().sort_index().items() if pd.notna(k)),
             f"asaltos: {df['bout_id'].nunique()} | torneos: {df['tournament_id'].nunique()}"]
    return "\n".join(lines)
