"""piste_viz.py - Visualizaciones de POSICION EN PISTA por tirador (florete) sobre los npz de fencingly_v2.

Uso:
    from piste_viz import piste_positions, collect_positions, population_reference, fencer_dashboard
    pos = piste_positions(sample, row, video_path=None)          # dict por clip (trayectorias en metros, tocado, ...)
    P = collect_positions(index_csv, npz_dir, rows_df, videos_dir)  # lista de dicts (uno por clip)
    ref = population_reference(rows_df)                          # percentiles de la poblacion (radar)
    fencer_dashboard(rows_df, "Alice Volpi", out_png, positions=P)  # panel resumen (None + aviso si < MIN_CLIPS)

    # posicion ABSOLUTA (piste_abs: centro de la pista anclado en el 'allez' / fondo del asalto)
    A = absolute_positions(npz_dir, index_csv, clips_dir, cache_csv)   # DataFrame clip x lado, cache CSV incremental
    rep = fencer_piste_report("Alice Volpi", A, out_png, positions=P, absolute=True)
    # -> dict con png, mode ('absolute' si >= MIN_ABS_CLIPS clips anclados con conf >= ABS_MIN_CONF; si no 'relative'),
    #    abs_coverage, x_touch_med_m, x_start_med_m, frac_touch_own_half, frac_pushed_back, ...

GEOMETRIA (honesta):
  * x de las poses ya viene compensado de paneo (x_pista = x_img + pan): es posicion RELATIVA A LA CAMARA (fija en el
    centro de la pista pero que gira). NO es posicion absoluta en la pista.
  * Origen por defecto ('mid_start'): punto medio entre los dos tiradores al inicio de la ventana (t_touch - 2.5 s).
    Es RELATIVO. Se convierte en ABSOLUTO (aproximado) cuando: (1) se detecta la linea central por Hough en la banda de
    pista (triplete de lineas transversales a ~2 m: guardia-centro-guardia), o (2) la ventana empieza en el 'allez'
    (reloj arrancando <= ALLEZ_TOL_S antes del inicio de la ventana): los tiradores estan en las lineas de guardia
    (+-2 m) y su punto medio es el centro.
  * Coordenadas 'relativas al tirador' = 'mi fondo a la izquierda': para el tirador R se invierte el eje x.
  * Escala metros/fraccion de anchura: m_per_x de clip_stats (altura media de los dos tiradores en guardia ~ altura
    de referencia por genero). Comprobacion independiente en clips 'allez': distancia inicial ~ 4 m.
Solo numpy/pandas/matplotlib/scipy/cv2 (ya en el entorno).
"""
from __future__ import annotations
import json, math, os, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.gridspec import GridSpec

from . import dataset as D          # noqa: E402
from . import clip_stats as CS      # noqa: E402

HERE = Path(__file__).resolve().parent
L_HIP, R_HIP, L_ANK, R_ANK = 11, 12, 15, 16
SIDES = ("L", "R")
FACING = {"L": +1.0, "R": -1.0}
MIN_CLIPS = 30            # minimo de clips por tirador para las figuras
ALLEZ_TOL_S = 0.7         # la ventana empieza <= 0.7 s tras arrancar el reloj -> 'allez': punto medio = centro
ALLEZ_DIST_M = 4.0        # distancia entre lineas de guardia (escala independiente en clips 'allez')
GUARD_S = 0.5
PISTE_L, PISTE_W = 7.0, 0.75
C_WIN, C_LOSS, C_NEU, C_DARK, C_LIGHT, C_ME, C_OPP = "#2a9d8f", "#e76f51", "#8d99ae", "#1d3557", "#f1f3f6", "#1d3557", "#b5451b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})


# ----------------------------------------------------------------------------------------------- utilidades
def _f(x, nd=3):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if not math.isfinite(v) else round(v, nd)


def _get(row, key, default=None):
    if row is None:
        return default
    v = row.get(key, default) if hasattr(row, "get") else getattr(row, key, default)
    if isinstance(v, float) and math.isnan(v):
        return default
    return v


def _nanmed(a):
    a = np.asarray(a, float)
    return float(np.nanmedian(a)) if np.isfinite(a).any() else float("nan")


def _kde_1d(x: np.ndarray, grid: np.ndarray, bw: float | None = None) -> np.ndarray:
    """KDE gaussiana 1D robusta (scipy si hay >= 3 puntos distintos; si no, kernel fijo). Devuelve densidad en grid."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.zeros_like(grid)
    try:
        from scipy.stats import gaussian_kde
        if len(np.unique(x)) >= 3:
            k = gaussian_kde(x, bw_method=bw)
            return k(grid)
    except Exception:
        pass
    h = bw if bw else 0.4
    return np.exp(-0.5 * ((grid[:, None] - x[None, :]) / h) ** 2).sum(1) / (len(x) * h * math.sqrt(2 * math.pi))


# ----------------------------------------------------------------------------------------------- pista
def draw_piste(ax, width_m: float = 1.5, mode: str = "relative", origin_label: str | None = None, labels: bool = True, equal: bool = True):
    """Esquema de la pista de 14 m: lineas de guardia (+-2 m), centro, zonas de aviso (ultimos 2 m), prolongaciones.
    mode='relative': etiquetas MI FONDO / FONDO RIVAL (eje del tirador). mode='referee': IZQUIERDA / DERECHA del arbitro.
    origin_label: texto bajo el origen (p. ej. 'punto medio inicial'); por defecto 'centro'."""
    Lh, W = PISTE_L, width_m / 2
    ax.add_patch(Rectangle((-Lh, -W), 2 * Lh, 2 * W, facecolor="#d9dee7", edgecolor=C_DARK, lw=1.4, zorder=1))
    for s in (-1, 1):
        ax.add_patch(Rectangle((5 if s > 0 else -Lh, -W), 2, 2 * W, facecolor="#f4c7b8", edgecolor="none", hatch="///", alpha=0.85, zorder=2))
        ax.add_patch(Rectangle((Lh if s > 0 else -Lh - 1.5, -W), 1.5, 2 * W, facecolor="none", edgecolor=C_DARK, lw=1, ls="--", zorder=2))
        ax.plot([s * 2, s * 2], [-W, W], color=C_DARK, lw=1.6, zorder=3)
        ax.plot([s * 5, s * 5], [-W, W], color="#b5451b", lw=1.2, zorder=3)
        ax.plot([s * Lh, s * Lh], [-W, W], color=C_DARK, lw=2.2, zorder=3)
    ax.plot([0, 0], [-W, W], color=C_DARK, lw=1.2, ls=":", zorder=3)
    if labels:
        ax.text(0, -W - 0.22, origin_label or "centro", ha="center", va="top", fontsize=7, color=C_DARK)
        for s in (-1, 1):
            ax.text(s * 2, -W - 0.22, "guardia (2 m)", ha="center", va="top", fontsize=7, color=C_DARK)
            ax.text(s * 6, -W - 0.22, "aviso (2 m)", ha="center", va="top", fontsize=7, color="#b5451b")
            ax.text(s * (Lh + 0.75), -W - 0.22, "prolong.", ha="center", va="top", fontsize=6.5, color=C_DARK)
        la, lb = ("MI FONDO", "FONDO RIVAL") if mode == "relative" else ("IZQUIERDA (arbitro)", "DERECHA (arbitro)")
        ax.text(-Lh - 0.75, W + 0.22, la, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_DARK)
        ax.text(Lh + 0.75, W + 0.22, lb, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_DARK)
    ax.set_xlim(-Lh - 1.9, Lh + 1.9); ax.set_ylim(-W - 0.7, W + 0.7)
    ax.set_aspect("equal" if equal else "auto"); ax.axis("off")


# ----------------------------------------------------------------------------------------------- linea central (Hough)
def detect_piste_lines(frame_bgr: np.ndarray, band: tuple[float, float]) -> list[float]:
    """Candidatos a lineas transversales de la pista (casi verticales en la imagen) dentro de la banda vertical
    band=(y0,y1) (fraccion de H). Devuelve x (fraccion de W) de cada candidato, agrupados a 1 % de W."""
    import cv2
    H, W = frame_bgr.shape[:2]
    y0, y1 = int(H * band[0]), int(H * band[1])
    if y1 - y0 < 12:
        return []
    g = cv2.cvtColor(frame_bgr[y0:y1], cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    # gradiente horizontal fuerte (bordes verticales) -> Canny
    ed = cv2.Canny(g, 60, 160)
    min_len = max(8, int(0.5 * (y1 - y0)))
    lines = cv2.HoughLinesP(ed, 1, np.pi / 180, threshold=max(10, min_len // 2), minLineLength=min_len, maxLineGap=4)
    if lines is None:
        return []
    xs = []
    for x1, ya, x2, yb in np.asarray(lines).reshape(-1, 4):
        dx, dy = abs(int(x2) - int(x1)), abs(int(yb) - int(ya))
        if dy == 0 or dx / dy > 0.35:          # solo casi verticales (perspectiva: hasta ~20 grados)
            continue
        xs.append(((x1 + x2) / 2) / W)
    return _group_x(xs)


def _group_x(xs, tol=0.01):
    if not len(xs):
        return []
    xs = np.sort(np.asarray(xs, float))
    groups, cur = [], [xs[0]]
    for v in xs[1:]:
        if v - cur[-1] <= tol:
            cur.append(v)
        else:
            groups.append(float(np.mean(cur))); cur = [v]
    groups.append(float(np.mean(cur)))
    return groups


def detect_piste_lines_profile(frame_bgr: np.ndarray, band: tuple[float, float], k_mad: float = 5.0) -> list[float]:
    """Alternativa robusta a lineas DISCONTINUAS (las de la pista suelen serlo) y a la perspectiva: energia de borde
    vertical (|gx| - |gy|) sumada por columna en la banda de pista -> picos (mediana + k_mad * MAD) -> x (fraccion W)."""
    import cv2
    H, W = frame_bgr.shape[:2]
    y0, y1 = int(H * band[0]), int(H * band[1])
    if y1 - y0 < 8:
        return []
    g = cv2.cvtColor(frame_bgr[y0:y1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    vert = np.clip(np.abs(gx) - np.abs(gy), 0, None)
    prof = vert.sum(axis=0)
    prof = np.convolve(prof, np.ones(5) / 5, mode="same")
    med = np.median(prof); mad = np.median(np.abs(prof - med)) + 1e-6
    thr = med + k_mad * 1.4826 * mad
    peaks = [i for i in range(2, W - 2) if prof[i] > thr and prof[i] >= prof[i - 1] and prof[i] >= prof[i + 1]
             and prof[i] >= prof[i - 2] and prof[i] >= prof[i + 2]]
    return _group_x([p / W for p in peaks], tol=0.008)


def detect_center_line(video_path: str | Path, sample: dict, m_per_x: float, n_frames: int = 4) -> dict:
    """Busca la LINEA CENTRAL en n_frames de la ventana: candidatos de lineas transversales en la banda de la pista
    (alrededor de los tobillos) y busca un triplete con separacion ~2 m (guardia-centro-guardia; tolerancia 25 %)
    o un par a ~2 m cuyo centro este entre los dos tiradores. Devuelve x_center_piste (fraccion de W, compensada de
    paneo) o None, con diagnostico. Barato: solo n_frames lecturas de video."""
    import cv2
    out = {"center_x_piste": None, "center_conf": 0.0, "n_frames_seen": 0, "n_candidates": 0, "method": None}
    try:
        meta = sample["meta"]; f0, f1 = int(meta["f0"]), int(meta["f1"])
        poses = sample["poses"]; pan = np.asarray(sample.get("pan"), np.float32)
        T = len(poses)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            out["method"] = "no_video"; return out
        idxs = np.linspace(0, T - 1, n_frames + 2)[1:-1].astype(int)
        spacing = 2.0 / m_per_x if (m_per_x and np.isfinite(m_per_x) and m_per_x > 0) else 0.16   # 2 m en fraccion de W
        found = []
        for t in idxs:
            ank = poses[t, :, [L_ANK, R_ANK], :]                     # (2 kp, 2 fencers, 3)
            ay = ank[..., 1][ank[..., 2] >= 0.3]
            if not len(ay):
                continue
            ay = float(np.nanmedian(ay))
            band = (max(0.0, ay - 0.03), min(0.78, ay + 0.09))        # suelo de la pista alrededor de los tobillos (sin overlay)
            cap.set(cv2.CAP_PROP_POS_FRAMES, f0 + t)
            ok, fr = cap.read()
            if not ok:
                continue
            out["n_frames_seen"] += 1
            xs = detect_piste_lines_profile(fr, band) or detect_piste_lines(fr, band)
            # excluir candidatos dentro de las cajas de los tiradores (bordes del cuerpo) o pegados a las caderas
            hips = np.nanmean(poses[t, :, [L_HIP, R_HIP], 0], axis=0)
            boxes = sample.get("boxes")
            excl = []
            if boxes is not None and t < len(boxes):
                for b in np.asarray(boxes[t], float):
                    if np.isfinite(b[[0, 2]]).all() and b[2] > b[0]:
                        excl.append((b[0] - 0.01, b[2] + 0.01))
            xs = [x for x in xs if all(abs(x - h) > 0.035 for h in hips if np.isfinite(h)) and not any(lo <= x <= hi for lo, hi in excl)]
            out["n_candidates"] += len(xs)
            if len(xs) < 2:
                continue
            xs = np.array(xs)
            # triplete con separacion ~spacing
            best = None
            for i in range(len(xs)):
                for j in range(i + 1, len(xs)):
                    d = xs[j] - xs[i]
                    if abs(d - spacing) / spacing <= 0.25:                                 # par a ~2 m
                        c = (xs[i] + xs[j]) / 2
                        third = np.any(np.abs(xs - (xs[j] + d)) < 0.012) or np.any(np.abs(xs - (xs[i] - d)) < 0.012)
                        # centro entre los dos tiradores (o muy cerca)
                        lo, hi = np.nanmin(hips) - 0.05, np.nanmax(hips) + 0.05
                        if third:
                            cand = (2.0, c) if lo <= c <= hi else (1.5, c)
                        elif lo <= c <= hi:
                            cand = (1.0, c)
                        else:
                            continue
                        if best is None or cand[0] > best[0]:
                            best = cand
            if best is not None:
                found.append((best[0], best[1] + float(pan[t]) if t < len(pan) else best[1]))
        cap.release()
        if found:
            w = np.array([f[0] for f in found]); c = np.array([f[1] for f in found])
            out["center_x_piste"] = float(np.average(c, weights=w)); out["center_conf"] = float(min(1.0, w.sum() / (2.0 * n_frames)))
            out["method"] = "hough_pair_or_triplet"; out["center_spread"] = float(np.ptp(c))
    except Exception as e:
        out["method"] = f"error: {e!r}"
    return out


# ----------------------------------------------------------------------------------------------- posiciones por clip
def _scale_m_per_x(poses, meta, row, fps):
    """m_per_x de clip_stats si viene en la fila; si no, la misma formula (altura media en guardia ~ altura de referencia)."""
    v = _get(row, "m_per_x")
    if v is not None and np.isfinite(float(v)) and float(v) > 0:
        return float(v), "clip_stats"
    g0, g1 = 0, max(1, int(round(GUARD_S * fps)))
    H = {s: CS.guard_height(poses[:, i], g0, g1) for i, s in enumerate(SIDES)}
    h_pair = np.nanmean([H["L"]["h_img"], H["R"]["h_img"]])
    h_ref = CS.HEIGHT_M.get(_get(row, "gender"), CS.HEIGHT_M[None])
    W, Hpx = (meta.get("size") or [1280, 720])[:2]
    if np.isfinite(h_pair) and h_pair > 0.05:
        return float(h_ref / h_pair * (W / Hpx)), "own_height"
    return float("nan"), "none"


def piste_positions(sample: dict, row=None, video_path: str | Path | None = None, detect_center: bool = False, scale: str = "allez") -> dict:
    """Posiciones en pista de un clip. Devuelve dict con:
      t (T,) s respecto al tocado; x_cam (T,2) m relativos a la camara (origen = punto medio inicial), y_img (T,2);
      dist_m (T,); por lado: x_rel (T,) m 'mi fondo a la izquierda' (origen = punto medio inicial), x_start_rel,
      x_touch_rel, ground_gained_m, attack_dir (+1 avanza / -1 retrocede / 0 quieto en los 0.5 s previos), v_peak_fwd_ms,
      scored; anchor: 'center_line' | 'allez_midpoint' | 'relative' con x_center_m (m desde el origen al centro real,
      sentido del arbitro) si es absoluto; pan_total_m; m_per_x; dist_start_m (comprobacion de escala en 'allez')."""
    meta = dict(sample.get("meta", {}))
    from . import calibration as CAL, sample_time as STIME
    prepared = D.prepare_sample(sample)
    poses, lights, _a, fps = D.prepare(prepared)
    T = poses.shape[0]
    end = STIME.sample_touch_frame(sample, fps)
    timing = STIME.time_reliability(sample, fps)
    if not T or end is None:
        raise ValueError("La posición al tocar necesita una referencia temporal explícita")
    same_segment = timing["segment_id"] == timing["segment_id"][end]
    g0 = int(np.flatnonzero(same_segment)[0])
    g1 = min(T, g0 + max(1, int(round(GUARD_S * fps))))
    calibration = CAL.clip_scale(sample, row)
    m_per_x, scale_src = calibration.get("m_per_x"), calibration.get("method")
    m_per_x = float(m_per_x) if m_per_x is not None else float("nan")
    hip = np.nanmean(poses[:, :, [L_HIP, R_HIP], :2], axis=2)             # (T, 2, 2) x de pista (camara), y imagen
    observed = timing["pose_observed"] & timing["supported"][:, None] & same_segment[:, None]
    x = np.where(observed, hip[:, :, 0], np.nan)
    x_start = np.array([_nanmed(x[g0:g1, i]) for i in range(2)])
    x_mid0 = float(np.nanmean(x_start))                                   # origen relativo
    pan = prepared.get("pan_applied")
    pan_rs = np.asarray(pan, np.float32) if pan is not None else np.full(T, np.nan, np.float32)
    # el comienzo del reloj es un candidato temporal, no prueba de estar en las líneas de guardia
    # la escala usa calibration y sus estimadores aceptados; no se fuerza una distancia de caderas de cuatro metros
    dist_frac0 = _nanmed(x[g0:g1, 1] - x[g0:g1, 0])
    allez = False
    clock = meta.get("clock_running_s")
    t_win0 = float(meta.get("f0", 0)) / float(meta.get("fps", fps))
    if isinstance(clock, (list, tuple)) and len(clock) >= 1 and clock[0] is not None:
        allez = abs(t_win0 - float(clock[0])) <= ALLEZ_TOL_S and np.isfinite(dist_frac0) and dist_frac0 > 0.05
    m_per_x_height = m_per_x
    m_per_x_allez = calibration.get("m_per_x_allez") if "allez" in calibration.get("accepted_estimators", []) else float("nan")
    ok_scale = np.isfinite(m_per_x)
    sc = m_per_x if ok_scale else float("nan")
    x_cam = (x - x_mid0) * sc                                             # m, + = derecha del arbitro
    dist_m = (x[:, 1] - x[:, 0]) * sc
    t = (np.arange(T) - end) / fps
    touch = _get(row, "touch")
    # anclaje absoluto
    anchor, x_center_cam, center_diag = "relative", None, None
    if detect_center and video_path is not None and ok_scale:
        center_diag = detect_center_line(video_path, sample, m_per_x)
        # la línea central experimental no se presenta como ancla métrica sin verificación explícita
        if center_diag.get("center_x_piste") is not None and center_diag.get("verified") is True:
            anchor, x_center_cam = "center_line", float((center_diag["center_x_piste"] - x_mid0) * sc)
    d = {"clip_id": meta.get("clip_id") or _get(row, "clip_id"), "fps": fps, "T": T, "end": end, "t": t.astype(np.float32),
         "x_cam": x_cam.astype(np.float32), "y_img": hip[:, :, 1].astype(np.float32), "dist_m": dist_m.astype(np.float32),
         "m_per_x": _f(m_per_x), "scale_src": scale_src, "m_per_x_height": _f(m_per_x_height), "m_per_x_allez": _f(m_per_x_allez),
         "pan_total_m": _f((pan_rs[end] - pan_rs[0]) * sc, 2),
         "position_unit": "m", "position_origin": "camera_segment_initial_midpoint", "timing_warnings": timing["flags"],
         "dist_start_m": _f(_nanmed(dist_m[g0:g1]), 2), "dist_touch_m": _f(dist_m[end], 2),
         "dist_min_m": _f(np.nanmin(dist_m[: end + 1]) if np.isfinite(dist_m[: end + 1]).any() else np.nan, 2),
         "anchor": anchor, "x_center_cam_m": _f(x_center_cam, 2), "center_diag": center_diag, "touch": touch,
         "names": {"L": _get(row, "fotl_name"), "R": _get(row, "fotr_name")}, "sides": {}}
    for i, s in enumerate(SIDES):
        sgn = FACING[s]
        xr = sgn * x_cam[:, i]                                            # mi fondo a la izquierda
        xs = _nanmed(xr[g0:g1]); xt = float(xr[end]) if np.isfinite(xr[end]) else np.nan
        v = np.gradient(np.where(np.isfinite(xr), xr, np.nan), 1.0 / fps) if T > 1 else np.full(T, np.nan)
        v[~timing["derivative_valid"]] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v_last = _nanmed(v[max(0, end - int(0.5 * fps)):end + 1])
            v_peak = float(np.nanmax(v[: end + 1])) if np.isfinite(v[: end + 1]).any() else float("nan")
        thr = CS.ADV_V * sc if ok_scale else 0.3
        d["sides"][s] = {"name": d["names"][s], "x_rel": xr.astype(np.float32), "x_start_rel": _f(xs, 2), "x_touch_rel": _f(xt, 2),
                         "ground_gained_m": _f(xt - xs, 2), "attack_dir": (None if not np.isfinite(v_last) else (1 if v_last > thr else (-1 if v_last < -thr else 0))),
                         "v_peak_fwd_ms": _f(v_peak, 2), "scored": (None if touch not in ("left", "right") else bool(touch == ("left" if s == "L" else "right"))),
                         "x_center_rel_m": (None if x_center_cam is None else _f(sgn * (x_center_cam), 2))}
    return d


def collect_positions(index_csv: str | Path, npz_dir: str | Path, videos_dir: str | Path | None = None, detect_center: bool = True,
                      verbose: bool = True, cache: str | Path | None = None) -> list[dict]:
    """piste_positions para todos los clips 'ok' del index. Si videos_dir existe, intenta la linea central (Hough).
    cache: ruta .pkl para no recalcular."""
    import pickle
    if cache and Path(cache).is_file():
        with open(cache, "rb") as f:
            return pickle.load(f)
    idx = pd.read_csv(index_csv)
    npz_dir = Path(npz_dir); out = []
    for _, r in idx.iterrows():
        p = npz_dir / f"{r['clip_id']}.npz"
        if str(r.get("status")) not in ("ok", "cached") or not p.is_file():
            continue
        vp = None
        if videos_dir is not None:
            cand = Path(videos_dir) / f"{r['clip_id']}.mp4"
            vp = cand if cand.is_file() else None
        try:
            out.append(piste_positions(D.load_sample(p), r.to_dict(), video_path=vp, detect_center=detect_center and vp is not None))
        except Exception as e:
            if verbose:
                print("ERROR", r["clip_id"], repr(e))
    if cache:
        with open(cache, "wb") as f:
            pickle.dump(out, f)
    return out


def positions_table(P: list[dict]) -> pd.DataFrame:
    """Una fila por clip y lado (para cruzar con clip_stats por clip_id + side)."""
    rows = []
    for d in P:
        for s in SIDES:
            q = d["sides"][s]
            rows.append({"clip_id": d["clip_id"], "side": s, "fencer_name": q["name"], "x_start_rel": q["x_start_rel"], "x_touch_rel": q["x_touch_rel"],
                         "ground_gained_m": q["ground_gained_m"], "attack_dir": q["attack_dir"], "v_peak_fwd_ms": q["v_peak_fwd_ms"], "scored": q["scored"],
                         "x_center_rel_m": q["x_center_rel_m"], "anchor": d["anchor"], "dist_start_m": d["dist_start_m"], "dist_touch_m": d["dist_touch_m"],
                         "dist_min_m": d["dist_min_m"], "pan_total_m": d["pan_total_m"], "m_per_x": d["m_per_x"], "scale_src": d["scale_src"],
                         "m_per_x_height": d.get("m_per_x_height"), "m_per_x_allez": d.get("m_per_x_allez")})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- poblacion / radar
RADAR_METRICS = [  # (columna clip_stats, etiqueta, sentido: +1 mas es 'mas' del rasgo)
    ("frac_adv", "fraccion avanzando", 1), ("frac_ret", "fraccion retrocediendo", 1), ("v_peak_fwd_ms", "velocidad pico (m/s)", 1),
    ("dist_prep_m", "distancia preparacion (m)", 1), ("dist_touch_m", "distancia en el tocado (m)", 1),
    ("initiative", "iniciativa", 1), ("reaction_s", "reaccion rapida", -1), ("ground_gained_m", "terreno ganado (m)", 1),
    ("scored", "tocados ganados", 1), ("parry", "paradas", 1), ("n_dir_changes", "cambios de sentido", 1)]


def population_reference(rows_df: pd.DataFrame) -> dict:
    """Percentiles (5..95) y distribucion por clip de cada metrica del radar en la poblacion (todas las filas)."""
    ref = {"n_rows": int(len(rows_df)), "n_fencers": int(rows_df["fencer_name"].nunique()) if "fencer_name" in rows_df else 0, "metrics": {}}
    for col, label, sign in RADAR_METRICS:
        if col not in rows_df:
            continue
        v = pd.to_numeric(rows_df[col].map(lambda z: {True: 1.0, False: 0.0}.get(z, z) if isinstance(z, (bool, np.bool_)) else z), errors="coerce").dropna().to_numpy(float)
        if len(v) < 5:
            continue
        ref["metrics"][col] = {"label": label, "sign": sign, "n": int(len(v)), "values": v,
                               "pct": {p: float(np.percentile(v, p)) for p in (5, 10, 25, 50, 75, 90, 95)}}
    return ref


def _pct_rank(values: np.ndarray, x: float, sign: int = 1) -> float:
    """Percentil (0-100) de x dentro de values; sign=-1 invierte (menor = mejor/mas)."""
    if not np.isfinite(x):
        return float("nan")
    r = 100.0 * (np.mean(values < x) + 0.5 * np.mean(values == x))
    return 100.0 - r if sign < 0 else r


def fencer_profile(rows_df: pd.DataFrame, name: str, ref: dict) -> pd.DataFrame:
    """Mediana del tirador por metrica y su percentil en la poblacion (por clip)."""
    d = rows_df[rows_df["fencer_name"] == name]
    out = []
    for col, m in ref["metrics"].items():
        if col not in d:
            continue
        v = pd.to_numeric(d[col].map(lambda z: {True: 1.0, False: 0.0}.get(z, z) if isinstance(z, (bool, np.bool_)) else z), errors="coerce").dropna().to_numpy(float)
        if not len(v):
            continue
        me = float(np.mean(v)) if col in ("initiative", "scored", "parry") else float(np.median(v))
        pop = float(np.mean(m["values"])) if col in ("initiative", "scored", "parry") else m["pct"][50]
        out.append({"metric": col, "label": m["label"], "me": me, "pop": pop, "n": int(len(v)), "pct": _pct_rank(m["values"], me, m["sign"])})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------- figuras por tirador
def _fencer_clips(P: list[dict], name: str) -> list[tuple[dict, str]]:
    out = []
    for d in P:
        for s in SIDES:
            if d["sides"][s]["name"] == name:
                out.append((d, s))
    return out


def _n_note(ax, txt, y=0.98):
    ax.text(0.99, y, txt, transform=ax.transAxes, ha="right", va="top", fontsize=7, color="#555")


def fig_action_heatmap(P, name, ax=None, anchor: str = "mid_start", equal: bool = True):
    """(a) DONDE OCURRE LA ACCION: densidad de posiciones de la cadera durante la ventana (2.5 s antes del tocado),
    ganados (arriba) vs perdidos (abajo), sobre la pista relativa (mi fondo a la izquierda). Origen = punto medio
    inicial entre tiradores (relativo) o centro real si anchor='absolute' (solo clips anclados)."""
    clips = _fencer_clips(P, name)
    if ax is None:
        fig, ax = plt.subplots(figsize=(11, 3.4))
    else:
        fig = ax.figure
    absolute = anchor == "absolute"
    draw_piste(ax, mode="relative", origin_label=("centro (anclado)" if absolute else "punto medio inicial\n(NO es el centro)"), equal=equal)
    grid = np.arange(-8.5, 8.51, 0.1)
    dens = {True: np.zeros_like(grid), False: np.zeros_like(grid)}; n = {True: 0, False: 0}; n_used = 0
    for d, s in clips:
        q = d["sides"][s]
        if q["scored"] is None:
            continue
        off = 0.0
        if absolute:
            if q["x_center_rel_m"] is None:
                continue
            off = -q["x_center_rel_m"]
        xr = q["x_rel"][: d["end"] + 1] + off
        xr = xr[np.isfinite(xr)]
        if len(xr) < 5:
            continue
        dens[q["scored"]] += _kde_1d(xr, grid, bw=0.35) * len(xr) / len(xr)     # cada clip pesa igual
        n[q["scored"]] += 1; n_used += 1
    mx = max(dens[True].max(), dens[False].max(), 1e-9)
    W = PISTE_W
    ax.fill_between(grid, W + 0.05, W + 0.05 + 1.3 * dens[True] / mx, color=C_WIN, alpha=0.8, label=f"ganados (n={n[True]})")
    ax.fill_between(grid, -W - 0.05, -W - 0.05 - 1.3 * dens[False] / mx, color=C_LOSS, alpha=0.8, label=f"perdidos (n={n[False]})")
    # color de la pista: balance neto
    tot = dens[True] + dens[False]
    with np.errstate(invalid="ignore", divide="ignore"):
        net = np.where(tot > 0.05 * mx, (dens[True] - dens[False]) / np.maximum(tot, 1e-9), np.nan)
    cmap = plt.get_cmap("RdYlGn")
    for gx, nv, tv in zip(grid, net, tot):
        if np.isfinite(nv):
            ax.add_patch(Rectangle((gx - 0.05, -W), 0.1, 2 * W, facecolor=cmap(0.5 + 0.5 * nv), alpha=min(0.3 + 0.7 * tv / mx, 0.95), edgecolor="none", zorder=2.5))
    ax.set_ylim(-W - 1.7, W + 1.9)
    ax.legend(loc="upper right", fontsize=7.5, frameon=False, ncol=2)
    ax.set_title(f"(a) Donde ocurre la accion - {name}: densidad de posicion de la cadera en los 2.5 s previos al tocado"
                 + (" [absoluto: centro anclado]" if absolute else " [relativo al punto medio inicial]"), loc="left", fontsize=9)
    ax.text(0, W + 1.75, "arriba: tocados GANADOS | abajo: PERDIDOS | color de pista: balance neto (verde gana / rojo pierde) | eje: mi fondo a la izquierda",
            ha="center", fontsize=7, color="#333")
    return fig


def fig_touch_kde(P, name, ax=None, equal: bool = True):
    """(b) DONDE TOCA y DONDE LE TOCAN: KDE de la posicion de la propia cadera en el instante del tocado (relativa al
    punto medio inicial; mi fondo a la izquierda). Marcas: inicio (guardia) medio de ganados/perdidos."""
    clips = _fencer_clips(P, name)
    if ax is None:
        fig, ax = plt.subplots(figsize=(11, 3.2))
    else:
        fig = ax.figure
    draw_piste(ax, mode="relative", origin_label="punto medio inicial\n(NO es el centro)", equal=equal)
    grid = np.arange(-8.5, 8.51, 0.05)
    xt = {True: [], False: []}; xs = {True: [], False: []}
    for d, s in clips:
        q = d["sides"][s]
        if q["scored"] is None or q["x_touch_rel"] is None:
            continue
        xt[q["scored"]].append(q["x_touch_rel"]); xs[q["scored"]].append(q["x_start_rel"])
    mx = 1e-9; curves = {}
    for k in (True, False):
        c = _kde_1d(np.array(xt[k]), grid, bw=0.35) * len(xt[k]); curves[k] = c; mx = max(mx, c.max() if len(c) else 0)
    W = PISTE_W
    ax.fill_between(grid, W + 0.05, W + 0.05 + 1.3 * curves[True] / mx, color=C_WIN, alpha=0.8, label=f"toco yo (n={len(xt[True])})")
    ax.fill_between(grid, -W - 0.05, -W - 0.05 - 1.3 * curves[False] / mx, color=C_LOSS, alpha=0.8, label=f"me tocan (n={len(xt[False])})")
    rng = np.random.default_rng(0)
    for k, col, yy in ((True, C_WIN, W + 0.02), (False, C_LOSS, -W - 0.02)):
        if xt[k]:
            ax.scatter(xt[k], yy + rng.uniform(-0.02, 0.02, len(xt[k])), s=14, color=col, edgecolor="white", lw=0.4, zorder=5)
            ax.plot([np.median(xs[k]), np.median(xt[k])], [0.35 if k else -0.35] * 2, color=col, lw=2.2, zorder=6, solid_capstyle="round")
            ax.plot(np.median(xs[k]), 0.35 if k else -0.35, "o", color=col, ms=5, zorder=6)
            ax.plot(np.median(xt[k]), 0.35 if k else -0.35, ">", color=col, ms=7, zorder=6)
    ax.set_ylim(-W - 1.7, W + 1.9)
    ax.legend(loc="upper right", fontsize=7.5, frameon=False, ncol=2)
    ax.set_title(f"(b) Donde toca y donde le tocan - {name}: posicion de mi cadera en el instante del tocado (mi fondo a la izquierda)", loc="left", fontsize=9)
    ax.text(0, W + 1.75, "arriba: tocados que GANO | abajo: que PIERDO | puntos = clips | barra con flecha = mediana inicio -> tocado | origen = punto medio inicial (relativo)",
            ha="center", fontsize=7, color="#333")
    return fig


def fig_ground_flow(P, name, ax=None):
    """(c) FLUJO DE TERRENO: una flecha por clip desde mi posicion inicial hasta la del tocado (mi fondo a la izquierda);
    verde = gano el tocado, rojo = lo pierdo; grosor = velocidad pico. Ordenadas por terreno ganado."""
    clips = _fencer_clips(P, name)
    if ax is None:
        fig, ax = plt.subplots(figsize=(11, 4.2))
    else:
        fig = ax.figure
    rows = []
    for d, s in clips:
        q = d["sides"][s]
        if q["x_start_rel"] is None or q["x_touch_rel"] is None:
            continue
        rows.append((q["x_start_rel"], q["x_touch_rel"], q["scored"], q["v_peak_fwd_ms"] or 0.0, q["attack_dir"]))
    rows.sort(key=lambda r: (r[1] - r[0]))
    n = len(rows)
    for i, (x0, x1, sc, vp, ad) in enumerate(rows):
        col = C_NEU if sc is None else (C_WIN if sc else C_LOSS)
        y = i
        ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="-|>", color=col, lw=0.8 + 0.35 * min(vp, 6), shrinkA=0, shrinkB=0, mutation_scale=9))
        ax.plot(x0, y, "o", color=col, ms=3)
    ax.axvline(0, color=C_DARK, ls=":", lw=1)
    ax.set_yticks([]); ax.set_ylim(-1, max(n, 1))
    ax.set_xlabel("posicion de mi cadera (m) - mi fondo a la izquierda, rival a la derecha; 0 = punto medio inicial entre tiradores", fontsize=8)
    ga = [r[1] - r[0] for r in rows]
    adv = sum(1 for g in ga if g > 0.3); ret = sum(1 for g in ga if g < -0.3)
    ax.set_title(f"(c) Flujo de terreno - {name}\ninicio (punto) -> tocado (flecha) por clip; avanza (>0.3 m) en {adv}/{n}, retrocede en {ret}/{n}; "
                 f"terreno mediano {np.median(ga) if ga else float('nan'):+.2f} m", loc="left", fontsize=8.5)
    ax.plot([], [], color=C_WIN, lw=2, label="gano el tocado"); ax.plot([], [], color=C_LOSS, lw=2, label="pierdo el tocado")
    ax.legend(loc="lower right", fontsize=7.5, frameon=False)
    ax.grid(axis="x", alpha=0.3)
    xlim = max(3.5, np.nanmax(np.abs([r[0] for r in rows] + [r[1] for r in rows])) + 0.5) if rows else 4
    ax.set_xlim(-xlim, xlim)
    return fig


def fig_distance(P, name, ax=None, ref_P=None):
    """(d) GESTION DE LA DISTANCIA: distribucion de la distancia entre caderas en la preparacion (inicio de la ventana)
    y en el tocado, ganados vs perdidos; linea gris = poblacion."""
    clips = _fencer_clips(P, name)
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 3.6))
    else:
        fig = ax.figure
    grid = np.arange(0, 6.01, 0.05)
    data = {("prep", True): [], ("prep", False): [], ("touch", True): [], ("touch", False): []}
    for d, s in clips:
        q = d["sides"][s]
        if q["scored"] is None:
            continue
        if d["dist_start_m"] is not None:
            data[("prep", q["scored"])].append(d["dist_start_m"])
        if d["dist_touch_m"] is not None:
            data[("touch", q["scored"])].append(d["dist_touch_m"])
    pop_prep = [d["dist_start_m"] for d in (ref_P or []) if d["dist_start_m"] is not None]
    pop_touch = [d["dist_touch_m"] for d in (ref_P or []) if d["dist_touch_m"] is not None]
    styles = {("prep", True): (C_WIN, "--", "preparacion, gano"), ("prep", False): (C_LOSS, "--", "preparacion, pierdo"),
              ("touch", True): (C_WIN, "-", "tocado, gano"), ("touch", False): (C_LOSS, "-", "tocado, pierdo")}
    for k, v in data.items():
        if len(v) >= 2:
            col, ls, lab = styles[k]
            ax.plot(grid, _kde_1d(np.array(v), grid, bw=0.3), color=col, ls=ls, lw=2, label=f"{lab} (n={len(v)}, med {np.median(v):.2f} m)")
    if len(pop_prep) >= 5:
        ax.plot(grid, _kde_1d(np.array(pop_prep), grid, bw=0.3), color=C_NEU, ls="--", lw=1, label=f"poblacion preparacion (med {np.median(pop_prep):.2f})")
    if len(pop_touch) >= 5:
        ax.plot(grid, _kde_1d(np.array(pop_touch), grid, bw=0.3), color=C_NEU, ls="-", lw=1, label=f"poblacion tocado (med {np.median(pop_touch):.2f})")
    ax.set_xlabel("distancia entre caderas (m)", fontsize=8); ax.set_ylabel("densidad", fontsize=8)
    ax.set_title(f"(d) Gestion de la distancia - {name}", loc="left", fontsize=9)
    ax.legend(fontsize=6.8, frameon=False); ax.grid(alpha=0.3); ax.set_xlim(0, 6)
    return fig


def fig_radar(rows_df, name, ref, ax=None):
    """(e) RADAR de tendencias vs poblacion: percentil (0-100) de la mediana del tirador en la distribucion por clip de
    toda la poblacion; 50 = tipico. 'reaccion rapida' esta invertida (percentil alto = reacciona antes)."""
    prof = fencer_profile(rows_df, name, ref)
    if ax is None:
        fig = plt.figure(figsize=(5.2, 5.2)); ax = fig.add_subplot(111, polar=True)
    else:
        fig = ax.figure
    if not len(prof):
        ax.text(0.5, 0.5, "sin metricas", ha="center", transform=ax.transAxes); return fig
    k = len(prof); ang = np.linspace(0, 2 * np.pi, k, endpoint=False)
    vals = prof["pct"].fillna(50).to_numpy()
    ax.plot(np.r_[ang, ang[0]], np.r_[vals, vals[0]], color=C_DARK, lw=2)
    ax.fill(np.r_[ang, ang[0]], np.r_[vals, vals[0]], color=C_DARK, alpha=0.2)
    ax.plot(np.r_[ang, ang[0]], [50] * (k + 1), color=C_NEU, ls="--", lw=1)
    ax.set_xticks(ang)
    ax.set_xticklabels([f"{r.label}\n{r.me:.2f} (pob {r.pop:.2f})" for r in prof.itertuples()], fontsize=6.6)
    ax.set_yticks([25, 50, 75]); ax.set_yticklabels(["p25", "p50", "p75"], fontsize=6); ax.set_ylim(0, 100)
    ax.set_title(f"(e) Tendencias vs poblacion - {name}\n(percentil de mi mediana entre todos los clips; gris = poblacion tipica)", fontsize=8.5, pad=14)
    return fig


def fencer_dashboard(rows_df: pd.DataFrame, name: str, out_png: str | Path, positions: list[dict] | None = None, ref: dict | None = None,
                     npz_dir: str | Path | None = None, index_csv: str | Path | None = None, videos_dir=None, min_clips: int = MIN_CLIPS) -> str | None:
    """(f) Panel resumen de una pagina (a-e) para la web/dossier. Devuelve la ruta del PNG o None (con aviso) si el
    tirador tiene menos de min_clips clips."""
    if positions is None:
        if index_csv is None or npz_dir is None:
            raise ValueError("positions o (index_csv, npz_dir)")
        positions = collect_positions(index_csv, npz_dir, videos_dir)
    clips = _fencer_clips(positions, name)
    if len(clips) < min_clips:
        print(f"AVISO: {name} tiene {len(clips)} clips con posiciones (< {min_clips}); no se genera el panel.")
        return None
    ref = ref or population_reference(rows_df)
    d = rows_df[rows_df["fencer_name"] == name]
    n_anch = sum(1 for c, s in clips if c["anchor"] != "relative"); n_cl = sum(1 for c, s in clips if c["anchor"] == "center_line")
    fig = plt.figure(figsize=(16, 15.5))
    gs = GridSpec(4, 2, figure=fig, height_ratios=[0.6, 0.6, 1.2, 1.6], hspace=0.5, wspace=0.16, top=0.955, bottom=0.065, left=0.04, right=0.98)
    n_won = int(pd.to_numeric(d["scored"].map({True: 1, False: 0, "True": 1, "False": 0}), errors="coerce").sum()) if "scored" in d else 0
    fig.suptitle(f"{name} - mapa de pista y gestion del terreno ({len(clips)} clips; {n_won} tocados ganados)", fontsize=14, fontweight="bold", y=0.985)
    fig_action_heatmap(positions, name, ax=fig.add_subplot(gs[0, :]), equal=False)
    fig_touch_kde(positions, name, ax=fig.add_subplot(gs[1, :]), equal=False)
    fig_ground_flow(positions, name, ax=fig.add_subplot(gs[2:, 0]))
    fig_distance(positions, name, ax=fig.add_subplot(gs[2, 1]), ref_P=positions)
    fig_radar(rows_df, name, ref, ax=fig.add_subplot(gs[3, 1], polar=True))
    fig.text(0.01, 0.005, f"Coordenadas RELATIVAS: origen = punto medio entre tiradores 2.5 s antes del tocado; eje invertido para el tirador de la derecha "
                          f"(mi fondo a la izquierda). Absoluto disponible en {n_anch}/{len(clips)} clips (linea central por Hough: {n_cl}; ventana desde el 'allez': {n_anch - n_cl}). "
                          f"Escala: m_per_x de clip_stats (altura de referencia por genero). Poblacion del radar: {ref['n_rows']} filas / {ref['n_fencers']} tiradores.",
             fontsize=7, color="#444", wrap=True)
    out_png = Path(out_png); out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110, bbox_inches="tight"); plt.close(fig)
    return str(out_png)


# ----------------------------------------------------------------------------------------------- posicion ABSOLUTA (piste_abs)
# x_abs (piste_abs.PisteAbs.clip): metros desde el CENTRO de la pista, + = derecha de la imagen (del arbitro). Se convierte a la
# coordenada 'del tirador' (x_own) con FACING: para R se refleja (x_own = -x_abs), de modo que el tirador SIEMPRE va de izquierda
# a derecha: su linea de guardia esta en -2 m, su fondo en -7 m (sale de pista) y el rival empieza en +2 m.
ABS_MIN_CONF = 0.5          # confianza minima de piste_abs para tratar el clip como 'anclado' (allez aceptado o bout_bg)
MIN_ABS_CLIPS = 15          # minimo de clips anclados del tirador para dibujar el mapa absoluto (si no: mapa relativo + aviso)
GUARD_M = 2.0               # lineas de guardia a +-2 m del centro
PUSHED_BACK_M = 4.0         # 'empujado': tocado RECIBIDO a mas de 4 m por detras de su linea de guardia (x_own < -6 m)
WARN_M = 5.0                # zona de aviso: ultimos 2 m (|x| >= 5 m); +-7 m = sale de pista
ABS_CACHE_COLS = ["clip_id", "side", "name", "scored", "touch", "bout_id", "method", "confidence", "center_px", "m_per_x", "scale_method",
                  "x_abs_start_m", "x_abs_touch_m", "dist_start_m", "dist_touch_m", "T", "end", "fps", "x_abs_traj"]


def _abs_rows(res: dict, row=None) -> list[dict]:
    """Filas de la cache (una por lado) a partir de la salida de PisteAbs.clip (o de un dict equivalente de clips_stage2.pkl).
    x_abs_traj: trayectoria de la cadera (m, sentido del arbitro) desde el inicio de la ventana hasta el tocado, ';'-separada."""
    touch = res.get("touch", _get(row, "touch"))
    if isinstance(touch, float) and math.isnan(touch):
        touch = None
    names = {"L": res.get("fotl_name", _get(row, "fotl_name")), "R": res.get("fotr_name", _get(row, "fotr_name"))}
    x_abs = res.get("x_abs"); end = int(res.get("end", 0) or 0)
    out = []
    for i, s in enumerate(SIDES):
        traj = ""
        if x_abs is not None and np.ndim(x_abs) == 2 and np.isfinite(np.asarray(x_abs, float)).any():
            v = np.asarray(x_abs, float)[: end + 1, i]
            traj = ";".join("nan" if not np.isfinite(z) else f"{z:.2f}" for z in v)
        out.append({"clip_id": res.get("clip_id", _get(row, "clip_id")), "side": s, "name": names[s],
                    "scored": (None if touch is None else bool(touch == ("left" if s == "L" else "right"))), "touch": touch,
                    "bout_id": res.get("bout_id", _get(row, "bout_id")), "method": res.get("method", "none"), "confidence": _f(res.get("confidence"), 2),
                    "center_px": _f(res.get("center_px"), 4), "m_per_x": _f(res.get("m_per_x")), "scale_method": res.get("scale_method"),
                    "x_abs_start_m": _f(res.get(f"x_abs_start_{s}"), 2), "x_abs_touch_m": _f(res.get(f"x_abs_touch_{s}"), 2),
                    "dist_start_m": _f(res.get("dist_start_m"), 2), "dist_touch_m": _f(res.get("dist_touch_m"), 2),
                    "T": res.get("T"), "end": end, "fps": _f(res.get("fps"), 3), "x_abs_traj": traj})
    return out


def _limit_torch_threads(n):
    """Limita los hilos de torch (CPU compartida). Llamar DESPUES de cargar ultralytics, que fija los suyos al importarse."""
    if not n:
        return
    try:
        import torch
        torch.set_num_threads(int(n))
    except Exception:
        pass
    try:                                   # ultralytics vuelve a poner NUM_THREADS (= cpu_count-1) en select_device al predecir
        import ultralytics.utils as UU, ultralytics.utils.torch_utils as TU
        UU.NUM_THREADS = int(n); TU.NUM_THREADS = int(n)
    except Exception:
        pass


def parse_traj(s) -> np.ndarray:
    """Trayectoria 'x_abs_traj' (cadena ';') -> array float (nan donde falta)."""
    if s is None or (isinstance(s, float) and math.isnan(s)) or not str(s).strip():
        return np.zeros(0, np.float32)
    return np.array([float(z) for z in str(s).split(";")], np.float32)


def absolute_positions(npz_dir: str | Path, index_csv: str | Path, clips_dir: str | Path | None = None, cache_csv: str | Path | None = None,
                       results: dict | None = None, clip_ids=None, save_every: int = 10, torch_threads: int | None = 1,
                       clip_scales: pd.DataFrame | str | Path | None = None, tournament_scales: pd.DataFrame | str | Path | None = None,
                       verbose: bool = True) -> pd.DataFrame:
    """Posicion ABSOLUTA por clip y lado (piste_abs.PisteAbs.clip) con CACHE INCREMENTAL en CSV: los clips ya presentes en
    cache_csv no se recalculan; los nuevos se calculan (YOLO en el frame del 'allez' si hace falta: ~0.5-1.5 s por clip con
    video, ~0 si el allez cae dentro de la ventana) y se guardan cada `save_every` clips (parciales).
      npz_dir/index_csv: npz + index.csv del conjunto (status ok/cached); clips_dir: videos <clip_id>.mp4 (None -> solo allez_npz).
      results: dict clip_id -> salida de PisteAbs.clip ya calculada (p. ej. clips_stage2.pkl) para importar sin recalcular.
      torch_threads: limita los hilos de torch al cargar YOLO (CPU compartida); None = no tocar.
    Devuelve el DataFrame completo de la cache (columnas ABS_CACHE_COLS: x_abs_start_m / x_abs_touch_m en m desde el centro,
    + = derecha del arbitro; 'method', 'confidence' -> anclado si confidence >= ABS_MIN_CONF)."""
    npz_dir = Path(npz_dir)
    cache = None
    if cache_csv and Path(cache_csv).is_file():
        cache = pd.read_csv(cache_csv)
        for c in ABS_CACHE_COLS:
            if c not in cache:
                cache[c] = None
    done = set(cache["clip_id"]) if cache is not None and len(cache) else set()
    idx = pd.read_csv(index_csv) if index_csv is not None and Path(index_csv).is_file() else pd.DataFrame(columns=["clip_id", "status"])
    todo = []
    for _, r in idx.iterrows():
        cid = r["clip_id"]
        if cid in done or (clip_ids is not None and cid not in set(clip_ids)):
            continue
        if str(r.get("status")) not in ("ok", "cached") or not (npz_dir / f"{cid}.npz").is_file():
            continue
        todo.append(r)
    new_rows = []; n_new = 0; pa = None; t0 = time.time()

    def _flush():
        nonlocal cache
        if not new_rows:
            return
        df_new = pd.DataFrame(new_rows)[ABS_CACHE_COLS]
        cache = df_new if cache is None or not len(cache) else pd.concat([cache[ABS_CACHE_COLS], df_new], ignore_index=True)
        if cache_csv:
            Path(cache_csv).parent.mkdir(parents=True, exist_ok=True)
            cache.to_csv(cache_csv, index=False)
        new_rows.clear()

    for r in todo:
        cid = r["clip_id"]; rd = r.to_dict()
        try:
            res = results.get(cid) if results else None
            if res is None or res.get("method") == "error":
                if pa is None:
                    from . import piste_abs as PA
                    cs = pd.read_csv(clip_scales) if isinstance(clip_scales, (str, Path)) else clip_scales
                    ts = pd.read_csv(tournament_scales) if isinstance(tournament_scales, (str, Path)) else tournament_scales
                    pa = PA.PisteAbs(clip_scales=cs, tournament_scale=ts)
                    if clips_dir is not None:
                        try:
                            pa.ext            # carga YOLO ya (ultralytics fija sus propios hilos al importarse)
                        except Exception:
                            pass
                    _limit_torch_threads(torch_threads)
                vp = Path(clips_dir) / f"{cid}.mp4" if clips_dir is not None else None
                sample = D.load_sample(npz_dir / f"{cid}.npz")
                res = pa.clip(sample, rd, vp if (vp is not None and vp.is_file()) else None)
                pa.ref_frames.pop(cid, None)
                _limit_torch_threads(torch_threads)     # por si el primer predict de ultralytics los ha reajustado
            new_rows.extend(_abs_rows(res, rd)); n_new += 1
        except Exception as e:
            if verbose:
                print("ERROR piste_abs", cid, repr(e)[:160])
            new_rows.extend([{**{c: None for c in ABS_CACHE_COLS}, "clip_id": cid, "side": s, "name": rd.get("fotl_name" if s == "L" else "fotr_name"),
                              "method": "error", "confidence": 0.0} for s in SIDES]); n_new += 1
        if n_new % max(1, save_every) == 0:
            _flush()
            if verbose:
                print(f"  piste_abs {n_new}/{len(todo)} nuevos ({time.time() - t0:.0f}s)", flush=True)
    _flush()
    if cache is None:
        cache = pd.DataFrame(columns=ABS_CACHE_COLS)
    if verbose and len(todo):
        print(f"absolute_positions: {n_new} clips nuevos, {len(done)} en cache ({time.time() - t0:.0f}s)")
    return cache


def abs_fencer_table(abs_df: pd.DataFrame, name: str, min_conf: float = ABS_MIN_CONF) -> pd.DataFrame:
    """Filas del tirador con la coordenada 'del tirador' (x_own_*: reflejada para R -> siempre va de izquierda a derecha;
    su guardia en -2 m). Columna 'anchored' = confidence >= min_conf y x_abs_touch_m finito."""
    d = abs_df[abs_df["name"] == name].copy()
    if not len(d):
        d["anchored"] = []; d["x_own_touch"] = []; d["x_own_start"] = []; return d
    sgn = d["side"].map(FACING).astype(float)
    d["confidence"] = pd.to_numeric(d["confidence"], errors="coerce").fillna(0.0)
    d["x_own_touch"] = pd.to_numeric(d["x_abs_touch_m"], errors="coerce") * sgn
    d["x_own_start"] = pd.to_numeric(d["x_abs_start_m"], errors="coerce") * sgn
    d["anchored"] = (d["confidence"] >= min_conf) & d["x_own_touch"].notna()
    d["scored"] = d["scored"].map(lambda z: {True: True, False: False, "True": True, "False": False}.get(z, None))
    return d


def abs_metrics(d: pd.DataFrame, n_total: int | None = None) -> dict:
    """Metricas absolutas de un tirador a partir de abs_fencer_table (solo filas ancladas):
      abs_coverage = anclados / total de clips del tirador; conf_mean; x_touch_med_m / x_start_med_m (mediana, coordenada del
      tirador: <0 = su mitad); frac_touch_own_half (tocados, dados y recibidos, con su cadera en su mitad = retrocediendo);
      frac_pushed_back (tocados RECIBIDOS a > PUSHED_BACK_M m por detras de su guardia: x_own < -6 m); ademas
      frac_touch_warning (|x| en la zona de aviso, x_own <= -5) y medianas por ganados/perdidos."""
    a = d[d["anchored"]] if "anchored" in d else d.iloc[0:0]
    n_total = int(n_total if n_total is not None else d["clip_id"].nunique())
    n_abs = int(a["clip_id"].nunique())
    m = {"n_total": n_total, "n_abs": n_abs, "abs_coverage": _f(n_abs / n_total, 3) if n_total else None,
         "conf_mean": _f(a["confidence"].mean(), 2) if n_abs else None, "x_touch_med_m": None, "x_start_med_m": None,
         "frac_touch_own_half": None, "frac_pushed_back": None, "frac_touch_warning": None,
         "x_touch_med_won_m": None, "x_touch_med_lost_m": None, "n_won": 0, "n_lost": 0}
    if not n_abs:
        return m
    xt = a["x_own_touch"].to_numpy(float); xs = a["x_own_start"].to_numpy(float)
    m["x_touch_med_m"] = _f(np.nanmedian(xt), 2); m["x_start_med_m"] = _f(np.nanmedian(xs), 2) if np.isfinite(xs).any() else None
    m["frac_touch_own_half"] = _f(np.mean(xt < 0), 3)
    m["frac_touch_warning"] = _f(np.mean(xt <= -WARN_M), 3)
    won = a[a["scored"] == True]["x_own_touch"].to_numpy(float); lost = a[a["scored"] == False]["x_own_touch"].to_numpy(float)   # noqa: E712
    m["n_won"], m["n_lost"] = int(len(won)), int(len(lost))
    m["x_touch_med_won_m"] = _f(np.median(won), 2) if len(won) else None
    m["x_touch_med_lost_m"] = _f(np.median(lost), 2) if len(lost) else None
    m["frac_pushed_back"] = _f(np.mean(lost < -(GUARD_M + PUSHED_BACK_M)), 3) if len(lost) else None
    m["frac_touch_own_half_won"] = _f(np.mean(won < 0), 3) if len(won) else None
    m["frac_touch_own_half_lost"] = _f(np.mean(lost < 0), 3) if len(lost) else None
    return m


def fig_abs_piste(d: pd.DataFrame, name: str, axes=None, equal: bool = False) -> "plt.Figure":
    """Mapa ABSOLUTO del tirador (filas ancladas de abs_fencer_table) sobre el esquema de pista de 14 m, tirador de izquierda a
    derecha (su guardia en -2 m, su fondo/'sale de pista' en -7 m):
      (a) donde EMPIEZA sus acciones (cadera al inicio de la ventana; KDE + puntos) y densidad de la cadera durante la ventana
          (color de la pista: verde gana / rojo pierde, como fig_action_heatmap);
      (b) donde TOCA (arriba, verde) y donde LE TOCAN (abajo, rojo): cadera en el instante del tocado; flecha = mediana inicio->tocado."""
    a = d[d["anchored"]]
    if axes is None:
        fig, axes = plt.subplots(2, 1, figsize=(12, 6.6))
    else:
        fig = axes[0].figure
    W = PISTE_W; grid = np.arange(-8.5, 8.51, 0.05)
    # ---------------------------------------------------------------- (a) inicio + densidad de la accion
    ax = axes[0]
    draw_piste(ax, mode="relative", origin_label="centro de la pista\n(anclado)", equal=equal)
    dens = {True: np.zeros_like(grid), False: np.zeros_like(grid)}; n_traj = {True: 0, False: 0}
    for r in a.itertuples():
        tr = parse_traj(getattr(r, "x_abs_traj", None)) * FACING[r.side]
        tr = tr[np.isfinite(tr)]
        if len(tr) >= 5 and r.scored is not None:
            dens[r.scored] += _kde_1d(tr, grid, bw=0.35); n_traj[r.scored] += 1
    tot = dens[True] + dens[False]; mx = max(tot.max(), 1e-9)
    with np.errstate(invalid="ignore", divide="ignore"):
        net = np.where(tot > 0.05 * mx, (dens[True] - dens[False]) / np.maximum(tot, 1e-9), np.nan)
    cmap = plt.get_cmap("RdYlGn")
    for gx, nv, tv in zip(grid, net, tot):
        if np.isfinite(nv):
            ax.add_patch(Rectangle((gx - 0.025, -W), 0.05, 2 * W, facecolor=cmap(0.5 + 0.5 * nv), alpha=min(0.3 + 0.7 * tv / mx, 0.95), edgecolor="none", zorder=2.5))
    xs = a["x_own_start"].to_numpy(float); xs = xs[np.isfinite(xs)]
    if len(xs):
        c = _kde_1d(xs, grid, bw=0.3); c = c / max(c.max(), 1e-9)
        ax.fill_between(grid, W + 0.05, W + 0.05 + 1.2 * c, color=C_DARK, alpha=0.75, label=f"inicio de la ventana (n={len(xs)}, med {np.median(xs):+.1f} m)")
        rng = np.random.default_rng(0)
        ax.scatter(xs, W + 0.02 + rng.uniform(-0.02, 0.02, len(xs)), s=12, color=C_DARK, edgecolor="white", lw=0.4, zorder=5)
    ax.axvline(-GUARD_M, color=C_DARK, lw=0.8, ls="--", alpha=0.5, zorder=4)
    ax.set_ylim(-W - 0.9, W + 1.8)
    ax.legend(loc="upper left", fontsize=7.5, frameon=False)
    ax.set_title(f"(a) Posición al INICIO DE LA VENTANA - {name} [centro estimado] - color de la pista: densidad de la cadera "
                 f"en la ventana (verde gana / rojo pierde; {n_traj[True]}+{n_traj[False]} clips)", loc="left", fontsize=8.8)
    ax.text(0, W + 1.65, "el tirador SIEMPRE va de izquierda a derecha: su guardia en -2 m, su fondo en -7 m ('sale de pista'); el rival empieza en +2 m",
            ha="center", fontsize=7, color="#333")
    # ---------------------------------------------------------------- (b) tocados
    ax = axes[1]
    draw_piste(ax, mode="relative", origin_label="centro de la pista\n(anclado)", equal=equal)
    xt = {k: a[a["scored"] == k]["x_own_touch"].to_numpy(float) for k in (True, False)}
    x0 = {k: a[a["scored"] == k]["x_own_start"].to_numpy(float) for k in (True, False)}
    mxk = 1e-9; curves = {}
    for k in (True, False):
        v = xt[k][np.isfinite(xt[k])]
        curves[k] = _kde_1d(v, grid, bw=0.35) * len(v) if len(v) else np.zeros_like(grid)
        mxk = max(mxk, curves[k].max())
    ax.fill_between(grid, W + 0.05, W + 0.05 + 1.2 * curves[True] / mxk, color=C_WIN, alpha=0.8, label=f"toco yo (n={np.isfinite(xt[True]).sum()})")
    ax.fill_between(grid, -W - 0.05, -W - 0.05 - 1.2 * curves[False] / mxk, color=C_LOSS, alpha=0.8, label=f"me tocan (n={np.isfinite(xt[False]).sum()})")
    rng = np.random.default_rng(1)
    for k, col, yy, yb in ((True, C_WIN, W + 0.02, 0.3), (False, C_LOSS, -W - 0.02, -0.3)):
        v = xt[k][np.isfinite(xt[k])]; v0 = x0[k][np.isfinite(x0[k])]
        if len(v):
            ax.scatter(v, yy + rng.uniform(-0.02, 0.02, len(v)), s=14, color=col, edgecolor="white", lw=0.4, zorder=5)
            if len(v0):
                ax.plot([np.median(v0), np.median(v)], [yb, yb], color=col, lw=2.2, zorder=6, solid_capstyle="round")
                ax.plot(np.median(v0), yb, "o", color=col, ms=5, zorder=6)
            ax.plot(np.median(v), yb, ">", color=col, ms=7, zorder=6)
    # zona 'empujado' (tocado recibido a > 4 m detras de su guardia)
    ax.add_patch(Rectangle((-PISTE_L, -W - 0.05), PISTE_L - GUARD_M - PUSHED_BACK_M, 0.05, facecolor=C_LOSS, alpha=0.9, zorder=4))
    ax.text(-(GUARD_M + PUSHED_BACK_M + PISTE_L) / 2, -W - 0.78, "'empujado'\n(< -6 m)", ha="center", va="top", fontsize=6.5, color=C_LOSS)
    ax.set_ylim(-W - 1.7, W + 1.8)
    ax.legend(loc="upper right", fontsize=7.5, frameon=False, ncol=2)
    ax.set_title(f"(b) Donde TOCA y donde LE TOCAN - {name} [ABSOLUTO]: cadera en el instante del tocado; barra con flecha = mediana inicio -> tocado",
                 loc="left", fontsize=8.8)
    ax.text(0, W + 1.65, "arriba: tocados que GANO | abajo: que PIERDO | x < 0 = en MI mitad (no indica retroceso) | x < -6 m = cerca de mi fondo",
            ha="center", fontsize=7, color="#333")
    return fig


def fencer_piste_report(name: str, abs_df: pd.DataFrame | str | Path | None = None, out_png: str | Path | None = None, positions: list[dict] | None = None,
                        absolute: bool = True, min_abs_clips: int = MIN_ABS_CLIPS, min_conf: float = ABS_MIN_CONF,
                        npz_dir=None, index_csv=None, clips_dir=None, cache_csv=None, verbose: bool = True) -> dict:
    """Ficha de PISTA de un tirador. Si absolute=True y el tirador tiene >= min_abs_clips clips anclados (confidence >= min_conf en
    abs_df = salida de absolute_positions o su CSV), dibuja el mapa ABSOLUTO (fig_abs_piste) con una fila de texto 'n anclados /
    total, confianza media'; si no, mantiene el mapa RELATIVO actual (fig_action_heatmap + fig_touch_kde sobre `positions` de
    collect_positions) con aviso. Si abs_df es None y se dan npz_dir/index_csv, llama a absolute_positions(...).
    Devuelve dict: png, mode ('absolute'|'relative'), warning, n_total, n_abs, abs_coverage, conf_mean, x_touch_med_m,
    x_start_med_m, frac_touch_own_half, frac_pushed_back (+ frac_touch_warning, medianas ganados/perdidos, n_won/n_lost)."""
    if abs_df is None and npz_dir is not None and index_csv is not None:
        abs_df = absolute_positions(npz_dir, index_csv, clips_dir, cache_csv, verbose=verbose)
    if isinstance(abs_df, (str, Path)):
        abs_df = pd.read_csv(abs_df) if Path(abs_df).is_file() else None
    d = abs_fencer_table(abs_df, name, min_conf) if abs_df is not None and len(abs_df) else pd.DataFrame(columns=ABS_CACHE_COLS + ["anchored", "x_own_touch", "x_own_start"])
    n_total = int(d["clip_id"].nunique()) if len(d) else (len(_fencer_clips(positions, name)) if positions else 0)
    rep = {"name": name, "png": None, "mode": "relative", "warning": None, **abs_metrics(d, n_total)}
    rep["methods"] = d[d["anchored"]]["method"].value_counts().to_dict() if len(d) else {}
    use_abs = absolute and rep["n_abs"] >= min_abs_clips
    if use_abs:
        rep["mode"] = "absolute"
        fig, axes = plt.subplots(2, 1, figsize=(12, 6.8), gridspec_kw={"height_ratios": [1.0, 1.25]})
        fig_abs_piste(d, name, axes=axes)
        meth = ", ".join(f"{k} {v}" for k, v in rep["methods"].items())
        txt = (f"Clips anclados (posicion absoluta, confianza >= {min_conf:.1f}): {rep['n_abs']} / {rep['n_total']} ({100 * rep['abs_coverage']:.0f} %) | "
               f"confianza media {rep['conf_mean']:.2f} | metodos: {meth}\n"
               f"mediana cadera en el tocado {rep['x_touch_med_m']:+.2f} m (gano {rep['x_touch_med_won_m'] if rep['x_touch_med_won_m'] is not None else float('nan'):+.2f} / "
               f"pierdo {rep['x_touch_med_lost_m'] if rep['x_touch_med_lost_m'] is not None else float('nan'):+.2f}) | inicio de ventana {rep['x_start_med_m']:+.2f} m | "
               f"tocados en MI mitad {100 * rep['frac_touch_own_half']:.0f} % | empujado (recibidos a < -6 m) "
               f"{(100 * rep['frac_pushed_back']) if rep['frac_pushed_back'] is not None else float('nan'):.0f} % | en zona de aviso {100 * rep['frac_touch_warning']:.0f} %")
        fig.text(0.01, 0.005, txt, fontsize=7.6, color="#222", va="bottom")
        fig.suptitle(f"{name} - posiciones con centro estimado (sin error absoluto validado frente a marcas independientes)",
                     fontsize=11.5, fontweight="bold", y=0.995)
        fig.subplots_adjust(top=0.93, bottom=0.09, left=0.02, right=0.98, hspace=0.3)
    else:
        rep["warning"] = (f"{name}: solo {rep['n_abs']} clips anclados (< {min_abs_clips}) -> mapa RELATIVO (origen = punto medio inicial; NO es el centro)"
                          if absolute else f"{name}: mapa RELATIVO (absolute=False)")
        if verbose:
            print("AVISO:", rep["warning"])
        fig = plt.figure(figsize=(12, 7.4))
        if positions is not None and _fencer_clips(positions, name):
            gs = GridSpec(2, 1, figure=fig, top=0.92, bottom=0.09, left=0.02, right=0.98, hspace=0.45)
            fig_action_heatmap(positions, name, ax=fig.add_subplot(gs[0]), equal=False)
            fig_touch_kde(positions, name, ax=fig.add_subplot(gs[1]), equal=False)
        else:
            fig.text(0.5, 0.5, "sin posiciones relativas (positions=None) y sin anclas suficientes", ha="center", va="center", fontsize=10)
        fig.text(0.01, 0.005, f"AVISO: {rep['warning']}. Anclados {rep['n_abs']} / {rep['n_total']} clips (confianza >= {min_conf:.1f}); "
                              f"las metricas absolutas (x_touch_med_m, frac_touch_own_half, frac_pushed_back) no se muestran.", fontsize=7.6, color="#a33", va="bottom")
        fig.suptitle(f"{name} - mapa de pista RELATIVO (posicion absoluta NO fiable: {rep['n_abs']} anclas)", fontsize=11.5, fontweight="bold", y=0.995)
    if out_png:
        out_png = Path(out_png); out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=110, bbox_inches="tight"); rep["png"] = str(out_png)
    plt.close(fig)
    return rep


# ----------------------------------------------------------------------------------------------- lote
def run(index_csv, npz_dir, out_dir, videos_dir=None, clip_stats_csv=None, fencers=None, min_clips=MIN_CLIPS, detect_center=True):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    P = collect_positions(index_csv, npz_dir, videos_dir, detect_center=detect_center, cache=out_dir / "positions.pkl")
    tab = positions_table(P); tab.to_csv(out_dir / "positions.csv", index=False)
    if clip_stats_csv and Path(clip_stats_csv).is_file():
        rows = pd.read_csv(clip_stats_csv)
    else:
        rows = CS.run_index(index_csv, npz_dir, verbose=False); rows.to_csv(out_dir / "clip_stats_rows.csv", index=False)
    ref = population_reference(rows)
    anch = tab.drop_duplicates("clip_id")["anchor"].value_counts().to_dict()
    print(f"clips={len(P)} anclaje={anch} ({time.time() - t0:.0f}s)")
    counts = tab["fencer_name"].value_counts()
    names = fencers or [n for n, c in counts.items() if c >= min_clips]
    made = []
    for n in names:
        p = fencer_dashboard(rows, n, out_dir / f"dashboard_{str(n).replace(' ', '_')}.png", positions=P, ref=ref, min_clips=min_clips)
        if p:
            made.append(p); print("->", p)
    return {"positions": P, "table": tab, "rows": rows, "ref": ref, "dashboards": made, "anchors": anch}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="work/npz/index.csv")
    ap.add_argument("--npz", default="work/npz")
    ap.add_argument("--videos", default="work/clips")
    ap.add_argument("--clip_stats", default=None)
    ap.add_argument("--out", default=str(HERE / "out_npz36"))
    ap.add_argument("--fencer", nargs="*", default=None)
    ap.add_argument("--min_clips", type=int, default=MIN_CLIPS)
    a = ap.parse_args()
    run(a.index, a.npz, a.out, a.videos, a.clip_stats, a.fencer, a.min_clips)
