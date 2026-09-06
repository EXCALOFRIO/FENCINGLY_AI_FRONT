"""Detector de duplicados v2 (propuesta): diferencia media gris 320x180 + prominencia local + bloqueo de fase.

Motivo: el umbral absoluto 0.35 no separa bien: en Belgrado/Bonn/Eurochamps los duplicados llevan ruido de
recodificacion (d ~ 0.2-0.6) y se pierde ~40-50 % de ellos; y en momentos casi estaticos hay frames reales con d ~ 0.4.
Pero los duplicados de una conversion de cadencia (25->30, 50->60, 25->60, 30->60) caen SIEMPRE en las mismas fases
(t mod P), asi que:
  1) semillas = d < thr_abs  o  (d < ratio*min(d[t-1], d[t+1]) y d < cap)      [minimo local prominente]
  2) periodo P in (2, 3, 4, 5, 6, 12) y conjunto de fases S (fases presentes en >= 50 % de los periodos); patron regular
     si >= 85 % de las semillas caen en S y el numero de semillas es coherente con |S| duplicados por periodo.
     fps de la fuente = fps * (P - |S|) / P.
  3) dup[t] = (t mod P in S) y d[t] < max(thr_abs, 0.6 * mediana local de d fuera de fase)   (un frame en fase con
     movimiento real NO se marca: empalme / drop genuino)
     + semillas fuera de fase con d < 0.1 (copias exactas: congelados / freezes)
  4) sin patron regular -> dup = semillas.
Devuelve (mascara, diagnostico).
"""
from __future__ import annotations
import numpy as np
import cv2


def frame_diffs(frames) -> np.ndarray:
    """d[t] = diferencia media |gris 320x180| entre t y t-1 (d[0] = inf). frames: (T,H,W,3) o iterable de frames BGR."""
    d = []; prev = None
    for fr in frames:
        g = cv2.cvtColor(cv2.resize(fr, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.int16)
        d.append(np.inf if prev is None else float(np.abs(g - prev).mean()))
        prev = g
    return np.array(d, np.float64)


def _find_pattern(seeds: np.ndarray, T: int, periods=(2, 3, 4, 5, 6, 12), cover_min=0.85, tol=0.3):
    t = np.arange(T); n = seeds.sum()
    for P in periods:
        h = np.bincount(t[seeds] % P, minlength=P)
        S = [p for p in range(P) if h[p] >= 0.5 * (T / P)]
        if not S or len(S) == P:
            continue
        cover = h[S].sum() / n
        expected = T * len(S) / P
        if cover >= cover_min and abs(n - expected) <= tol * expected:
            return P, S, float(cover)
    return None, None, None


def detect_from_diffs(d: np.ndarray, thr_abs: float = 0.35, ratio: float = 0.5, cap: float = 1.0, win: int = 12,
                      exact: float = 0.1) -> tuple[np.ndarray, dict]:
    T = len(d); t = np.arange(T)
    d = d.astype(np.float64).copy(); d[0] = np.inf
    nb = np.full(T, np.inf); nb[1:-1] = np.minimum(d[:-2], d[2:])
    with np.errstate(invalid="ignore", divide="ignore"):
        seeds = (d < thr_abs) | ((d < ratio * nb) & (d < cap))
    seeds[0] = False
    diag = {"n_seeds": int(seeds.sum()), "period": None, "phases": None, "coverage": None, "mode": "irregular"}
    if seeds.sum() < 4:
        diag["mode"] = "limpio" if seeds.sum() == 0 else "irregular"
        return seeds.copy(), diag
    P, S, cover = _find_pattern(seeds, T)
    if P is None:
        return seeds.copy(), diag
    diag.update({"period": P, "phases": S, "coverage": cover, "mode": "regular", "src_ratio": (P - len(S)) / P})
    inph = np.isin(t % P, S) & (t > 0)
    off = ~inph & (t > 0)
    loc = np.full(T, np.nan)
    for i in np.where(inph)[0]:
        sl = slice(max(1, i - win), i + win + 1)
        w = d[sl][off[sl]]
        loc[i] = np.median(w) if len(w) else np.nan
    lim = np.maximum(thr_abs, 0.6 * np.nan_to_num(loc, nan=thr_abs))
    dup = inph & (d < lim)
    dup |= seeds & ~inph & (d < exact)
    diag["n_inphase"] = int(inph.sum()); diag["n_inphase_rejected"] = int((inph & ~dup).sum())
    diag["n_offphase_exact"] = int((seeds & ~inph & (d < exact)).sum())
    return dup, diag


def duplicate_frames_v2(frames, **kw) -> tuple[np.ndarray, dict]:
    """Sustituto directo de video.duplicate_frames: devuelve ademas el diagnostico (periodo, fases, fps fuente)."""
    return detect_from_diffs(frame_diffs(frames), **kw)


def unique_times(dup: np.ndarray, fps: float, diag: dict) -> np.ndarray:
    """Instantes de captura reales de los frames UNICOS. Si el patron es regular (conversion de cadencia), los frames
    unicos son equiespaciados a fps_fuente = fps*(P-|S|)/P; si es irregular (drops), se usan los timestamps del contenedor."""
    idx = np.where(~dup)[0]
    if diag.get("mode") == "regular":
        src_fps = fps * diag["src_ratio"]
        return idx[0] / fps + np.arange(len(idx)) / src_fps
    return idx / fps
