"""clip_quality.py -- calidad de clips FIE (fencingdatabase) para entrenar / analizar y como recortarlos.

Entrada: fila del index.csv del pipeline (luces, ventana, poses) + muestra del video (160x90 gris, 1 de cada 3 frames,
1 hilo) + npz opcional (cajas de los tiradores). Salida: flags + score 0-1 + ventana util recomendada.

API:
  sample_video(path, step=3, size=(160, 90)) -> dict          muestra reducida del video
  assess_clip(path, index_row, sample=None, npz_path=None) -> dict
  quality_score(row, sample=None) -> (score, flags)           row = dict/Series con las medidas (o solo el index)
  assess_index(index_csv, npz_dir, clips_dir, ...) -> DataFrame (una fila por clip)
  quality_report(df) -> markdown

Convenciones FIE: luz ROJA = tirador de la IZQUIERDA (fotl), luz VERDE = tirador de la DERECHA (fotr).
Flags BLOQUEANTES (score 0): sin luces/ventana, luz contradice la etiqueta, solo luz blanca, corte/replay o congelado
dentro de la ventana util, sin tiradores. El resto solo pesan (ver WEIGHTS).
"""
from __future__ import annotations
import ast, json, math, sys, time
from pathlib import Path
import numpy as np
import cv2
import pandas as pd
from . import lights as LIGHTS
from .signal_evidence import INVALID_LIGHT_ISSUES, light_metadata

cv2.setNumThreads(1)

STEP = 3                     # 1 de cada 3 frames
SIZE = (160, 90)             # (W, H) de la muestra
OVERLAY_FRAC = 0.78          # banda del overlay FIE (se excluye de las medidas de escena / movimiento)
PRE_S, POST_S = LIGHTS.PRE_S, LIGHTS.POST_S  # política de respaldo; la extracción efectiva prevalece
MOTION_ROWS = (0.20, 0.78)   # filas del frame donde estan los tiradores (excluye publico alto y overlay)
CUT_HIST = 0.30              # distancia de histogramas (L1/2, 0-1) para un corte 'duro'
CUT_HIST_SOFT = 0.18         # corte 'blando' si ademas cambia > 50 % de los pixeles tras compensar el paneo
CUT_PAN_JUMP = 0.20          # salto de paneo entre muestras (fraccion de W) = corte / barrido brusco
REPLAY_GAP_S = 1.5           # un replay repite contenido de al menos 1.5 s antes
REPLAY_THR = 0.015           # fraccion de pixeles distintos (thumbnail 80x35, |d|>15) para 'misma imagen'
REPLAY_MIN_S = 0.8           # duracion minima de la repeticion
FREEZE_MIN_S = 0.3           # congelado: >= 0.3 s de muestras identicas
MOTION_THR = 0.012           # fraccion de pixeles cambiados (|d|>25) para 'accion' (10 Hz)
GAP_S = 0.6                  # huecos de quietud tolerados dentro de la accion (pausa en guardia tras el 'allez')
CLOCK_BIAS_S = 0.5           # lights.clock_running_s[0] = primer tick - 1 s (cota temprana): el 'allez' real esta ~0.5 s despues
MIN_RES = (1280, 720)

# pesos multiplicativos de los flags NO bloqueantes (1 = no penaliza)
WEIGHTS = {
    "label_flag_correction": 0.0, "label_flag_inconsistent": 0.0,     # etiqueta del marcador no fiable -> bloquea
    "label_flag_gap": 0.5, "label_flag_dup_score": 0.5, "label_flag_no_bout": 0.8, "label_flag_first_unknown": 0.7,
    "label_2lights_check": 0.6, "label_double_1light": 0.0, "label_white_only": 0.0, "label_1light_mismatch": 0.0,
    "label_light_count_invalid": 0.0, "label_light_onsets_invalid": 0.0, "label_light_count_mismatch": 0.0,
    "dt_over_block": 0.7,
    "cut_in_window": 0.0, "replay_in_window": 0.0, "freeze_in_window": 0.4, "freeze_before_action": 0.9,
    "cut_before_touch": 0.9, "replay_after_touch": 1.0, "replay_before_touch": 0.8, "other_camera_segments": 0.9,
    "zoom_change": 0.9, "split_screen": 0.7,
    "touch_first_second": 0.5, "window_truncated_start": 0.8,
    "action_truncated": 0.9, "action_short_deadtime": 1.0, "no_action_before_touch": 0.6,
    "low_coverage": 0.5, "very_low_coverage": 0.0, "no_fencers": 0.0,
    "pan_extreme": 0.7, "pan_high": 0.9,
    "dup_high_irregular": 0.6, "freeze_frames": 0.8, "low_res": 0.7, "blurry": 0.8, "low_fps": 0.7,
    "short_clip": 0.8, "long_clip": 0.9, "overlay_partial": 0.7, "boxes_prior": 0.95, "clock_absent": 0.95,
    "fencer_size_small": 0.8, "fencer_size_large": 0.8,
    "no_lights": 0.0, "no_window": 0.0, "video_missing": 0.0, "decode_error": 0.0,
}
BLOCKING = {k for k, v in WEIGHTS.items() if v == 0.0}


# ----------------------------------------------------------------------------------------------------- utilidades
def _parse(v, default=None):
    """Campo del index.csv guardado como repr de Python (dict/list) -> objeto."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return default
    if isinstance(v, (dict, list)):
        return v
    s = str(v).strip()
    if not s or s == "nan":
        return default
    try:
        return ast.literal_eval(s)
    except Exception:
        try:
            return json.loads(s)
        except Exception:
            return default


def _f(v, default=np.nan):
    try:
        x = float(v)
        return default if math.isnan(x) else x
    except Exception:
        return default


def effective_window(row, *, duration_s=None, decoded_n_frames=None, time_s=None) -> dict:
    """Ventana QC en segundos del clip, con final INCLUSIVO (último frame real).

    Precedencia: timestamps del NPZ, f0/longitud realmente decodificada/f1, tiempos
    explícitos y finalmente política lights.window (4s/allez). Una extracción
    declarada inválida nunca se sustituye por una ventana planificada silenciosa.
    """
    r = dict(row)
    out = {"qc_window_valid": False, "qc_window_start_s": None, "qc_window_end_s": None,
           "qc_window_source": None, "qc_window_is_actual": False, "qc_window_reason": None,
           "qc_pre_s": None, "qc_post_s": None, "qc_post_requested_s": None,
           "qc_post_truncated": False, "qc_decode_truncated": False, "qc_window_warnings": [], "window_truncated_start": False}
    def number(value):
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("boolean_not_time")
        value = float(value)
        if not np.isfinite(value):
            raise ValueError("nonfinite_time")
        return value
    def integer(value):
        value = number(value)
        if not value.is_integer() or value < 0:
            raise ValueError("invalid_frame_index")
        return int(value)
    try:
        touch = number(r.get("t_touch_s"))
        if touch < 0:
            raise ValueError("negative_touch_time")
        cfg = _parse(r.get("pipeline_config"), {})
        if not isinstance(cfg, dict):
            raise ValueError("invalid_window_configuration")
        pre = number(cfg.get("pre_s", PRE_S))
        post = number(r.get("post_s_requested") if pd.notna(r.get("post_s_requested")) else cfg.get("post_s", POST_S))
        if pre < 0 or post < 0:
            raise ValueError("negative_window_duration")
        out["qc_post_requested_s"] = post
        fps = number(r["fps"]) if r.get("fps") is not None else None
        if fps is not None and fps <= 0:
            raise ValueError("invalid_fps")
        if duration_s is None:
            duration_s = r.get("duration_s")
            if duration_s is None and fps is not None and pd.notna(r.get("n_frames_clip")):
                duration_s = number(r["n_frames_clip"]) / fps
        duration = number(duration_s) if duration_s is not None else None
        if duration is not None and duration <= 0:
            raise ValueError("empty_video")
        clock = _parse(r.get("clock_running_s"), None)
        use_clock = cfg.get("use_clock", True)
        if type(use_clock) is not bool:
            raise ValueError("invalid_use_clock")
        desired_start = touch - pre
        if use_clock and isinstance(clock, (list, tuple)) and len(clock) == 2:
            start = _f(clock[0], None)
            if start is not None and np.isfinite(start) and start > .05:
                desired_start = max(desired_start, min(start + LIGHTS.CLOCK_BIAS_S, touch - LIGHTS.MIN_PRE_S))
        requested_start = max(0., desired_start)
        actual_stop = None
        if time_s is not None:
            times = np.asarray(time_s, np.float64)
            if (times.ndim != 1 or not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
                    or r.get("time_origin") == "relative" or (decoded_n_frames is not None and len(times) != decoded_n_frames)):
                raise ValueError("invalid_npz_time_axis")
            w0, w1 = float(times[0]), float(times[-1])
            if decoded_n_frames is not None and pd.notna(r.get("f0")):
                actual_stop = integer(r["f0"]) + integer(decoded_n_frames)
            out.update(qc_window_source="npz_time_s", qc_window_is_actual=True)
        elif "f0" in r or "f1" in r:
            if fps is None:
                raise ValueError("actual_window_without_fps")
            f0, f1 = integer(r.get("f0")), integer(r.get("f1"))
            if f1 <= f0:
                raise ValueError("empty_or_reversed_extraction")
            if decoded_n_frames is not None:
                count = integer(decoded_n_frames)
                if count == 0:
                    raise ValueError("empty_extraction")
                if f1 != f0 + count:
                    out["qc_window_warnings"].append("declared_f1_differs_from_npz_length")
                f1 = f0 + count
            w0, w1 = f0 / fps, (f1 - 1) / fps
            actual_stop = f1
            out.update(qc_window_source="npz_decoded_length" if decoded_n_frames is not None else "recorded_frames", qc_window_is_actual=True)
        elif "t_window_start_s" in r or "t_window_end_s" in r:
            w0, w1 = number(r.get("t_window_start_s")), number(r.get("t_window_end_s"))
            out.update(qc_window_source="recorded_times", qc_window_is_actual=True)
        elif fps is not None:
            ft = integer(r.get("f_touch")) if pd.notna(r.get("f_touch")) else int(round(touch * fps))
            n = max(ft + 1, int(np.ceil((touch + post + 1.) * fps))) if duration is None else int(round(duration * fps))
            proposal = {"fps": fps, "n_frames": n, "f_touch": ft, "clock_running_s": clock}
            f0, f1 = LIGHTS.window(proposal, pre_s=pre, post_s=post, use_clock=use_clock)
            w0, w1 = f0 / fps, (f1 - 1) / fps
            out["qc_window_source"] = "planned_" + proposal["window_source"]
        else:
            w0, w1 = requested_start, touch + post
            out["qc_window_source"] = "planned_seconds"
        if duration is not None:
            last_available = max(0., duration - (1. / fps if fps is not None else 0.))
            if w1 > last_available:
                w1 = last_available
                out["qc_window_warnings"].append("limited_by_available_video")
        if w0 < 0 or w1 < w0 or not w0 - .000501 <= touch <= w1 + .000501:
            raise ValueError("touch_outside_effective_window")
        tolerance = 1. / fps + 1e-8 if fps is not None else 1e-8
        decode_truncated = actual_stop is not None and pd.notna(r.get("f1_requested")) and actual_stop < integer(r["f1_requested"])
        out.update(qc_window_valid=True, qc_window_start_s=float(w0), qc_window_end_s=float(w1),
                   qc_pre_s=max(0., touch - w0), qc_post_s=max(0., w1 - touch), qc_decode_truncated=bool(decode_truncated),
                   qc_post_truncated=bool(decode_truncated or w1 < touch + post - tolerance),
                   window_truncated_start=desired_start < 0 or w0 > requested_start + tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        out["qc_window_reason"] = str(exc)
    return out


# ----------------------------------------------------------------------------------------------------- muestreo
def sample_video(path: str | Path, step: int = STEP, size=SIZE) -> dict:
    """Lee el video secuencialmente y guarda 1 de cada `step` frames en gris `size` (160x90). Un solo hilo."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    gray, idx, meanbgr = [], [], []
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, fr = cap.retrieve()
            if not ok:
                break
            small = cv2.resize(fr, size, interpolation=cv2.INTER_AREA)
            gray.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)); idx.append(i)
            meanbgr.append(small[: int(size[1] * OVERLAY_FRAC)].reshape(-1, 3).mean(0))
        i += 1
    cap.release()
    g = np.stack(gray) if gray else np.zeros((0, size[1], size[0]), np.uint8)
    return {"path": str(path), "fps": float(fps), "n": int(i), "n_hdr": n, "w": w, "h": h, "step": step,
            "idx": np.array(idx, np.int32), "gray": g, "mean_bgr": np.array(meanbgr, np.float32)}


# ----------------------------------------------------------------------------------------------------- medidas de video
def _hist(g: np.ndarray, bins: int = 32) -> np.ndarray:
    h = cv2.calcHist([g], [0], None, [bins], [0, 256]).ravel()
    return h / max(1.0, h.sum())


def _phase_shift(a: np.ndarray, b: np.ndarray, win):
    (sx, sy), resp = cv2.phaseCorrelate(a, b, win)
    return float(sx), float(sy), float(resp)


def _shift(img: np.ndarray, dx: int, dy: int) -> tuple[np.ndarray, np.ndarray]:
    """Desplaza img (dx,dy) enteros; devuelve (img desplazada, mascara valida)."""
    H, W = img.shape
    out = np.zeros_like(img); m = np.zeros((H, W), bool)
    xs0, xs1 = max(0, dx), min(W, W + dx); ys0, ys1 = max(0, dy), min(H, H + dy)
    if xs1 <= xs0 or ys1 <= ys0:
        return out, m
    out[ys0:ys1, xs0:xs1] = img[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
    m[ys0:ys1, xs0:xs1] = True
    return out, m


def video_measures(sample: dict, t_touch: float | None = None) -> dict:
    """Series a ~fps/step Hz y eventos: cortes, replays, congelados, energia de movimiento, paneo, zoom, pantalla partida."""
    g = sample["gray"]; N = len(g); fps = sample["fps"]; step = sample["step"]
    Hs, Ws = g.shape[1:] if N else SIZE[::-1]
    t = sample["idx"] / fps if N else np.zeros(0)
    dt = step / fps
    out = {"n_samples": N, "dt_sample_s": dt, "duration_s": sample["n"] / fps if fps else np.nan}
    if N < 4:
        out["error"] = "muestra vacia"; return out
    top = int(Hs * OVERLAY_FRAC)                       # filas sin overlay
    r0, r1 = int(Hs * MOTION_ROWS[0]), int(Hs * MOTION_ROWS[1])
    win = cv2.createHanningWindow((Ws, top), cv2.CV_32F)
    hist_d = np.zeros(N, np.float32); pan = np.zeros(N, np.float32); pan_resp = np.ones(N, np.float32)
    motion = np.zeros(N, np.float32); rawdiff = np.zeros(N, np.float32); blob_h = np.full(N, np.nan, np.float32)
    blob_cx = np.full(N, np.nan, np.float32); blob_w = np.full(N, np.nan, np.float32)
    prev_h = _hist(g[0, :top]); prev_f = g[0, :top].astype(np.float32)
    for k in range(1, N):
        cur = g[k, :top]; cur_f = cur.astype(np.float32)
        h = _hist(cur); hist_d[k] = 0.5 * np.abs(h - prev_h).sum(); prev_h = h
        sx, sy, resp = _phase_shift(prev_f, cur_f, win)
        pan_resp[k] = resp
        if resp < 0.03 or abs(sx) > 0.5 * Ws:
            sx, sy = 0.0, 0.0
        pan[k] = pan[k - 1] + sx
        dx, dy = int(round(sx)), int(round(sy))
        shifted, m = _shift(g[k - 1, :top], dx, dy)
        d = np.abs(cur.astype(np.int16) - shifted.astype(np.int16))
        d[~m] = 0
        rawdiff[k] = float(np.abs(cur_f - prev_f).mean())
        mov = (d[r0:r1] > 25)
        motion[k] = float(mov.mean())
        # blob de movimiento (tamano de los tiradores): componentes conexas del movimiento, union de las 2 mayores
        mm = cv2.morphologyEx(mov.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        nlab, lab, stats, cents = cv2.connectedComponentsWithStats(mm)
        if nlab > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]; order = np.argsort(areas)[::-1][:2] + 1
            keep = [i for i in order if stats[i, cv2.CC_STAT_AREA] >= 6]
            if keep:
                y0 = min(stats[i, cv2.CC_STAT_TOP] for i in keep); y1 = max(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] for i in keep)
                x0 = min(stats[i, cv2.CC_STAT_LEFT] for i in keep); x1 = max(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] for i in keep)
                blob_h[k] = (y1 - y0) / Hs; blob_w[k] = (x1 - x0) / Ws; blob_cx[k] = 0.5 * (x0 + x1) / Ws
        prev_f = cur_f
    pan_jump = np.abs(np.diff(pan, prepend=pan[0])) / Ws
    # ---- cortes: histograma + cambio masivo de pixeles tras compensar paneo + salto de paneo / respuesta nula
    cut = (hist_d > CUT_HIST) | ((hist_d > CUT_HIST_SOFT) & (motion > 0.5)) | ((pan_resp < 0.03) & (hist_d > 0.12) & (motion > 0.35))
    cut[0] = False
    # cortes LENTOS (fundidos / barridos de ~0.5 s): histograma a 6 muestras (~0.6 s) > 0.35 y > 60 % de pixeles
    # distintos tras alinear por correlacion de fase (un paneo rapido alinea; un fundido a otra camara no)
    hists = [_hist(g[k, :top]) for k in range(N)]
    slow = np.zeros(N, bool)
    for k in range(6, N):
        hd = 0.5 * np.abs(hists[k] - hists[k - 6]).sum()
        if hd > 0.35 and not cut[k - 6:k + 1].any():
            a32, b32 = g[k - 6, :top].astype(np.float32), g[k, :top].astype(np.float32)
            (sx, sy), resp = cv2.phaseCorrelate(a32, b32, win)
            if resp < 0.03 or abs(sx) > 0.5 * Ws:
                sx, sy = 0.0, 0.0
            sh, mk = _shift(g[k - 6, :top], int(round(sx)), int(round(sy)))
            dd = np.abs(g[k, :top].astype(np.int16) - sh.astype(np.int16))[mk]
            if dd.size and (dd > 25).mean() > 0.6:
                slow[k - 3] = True
    for k in np.where(slow)[0]:
        if not cut[max(0, k - 6):k + 7].any():
            cut[k] = True
    cuts_idx = np.where(cut)[0]
    # ---- congelados: muestras consecutivas IDENTICAS (todo el frame): media < 0.15 y < 0.3 % de pixeles con |d| > 4
    # (una escena quieta con camara fija da media ~0.3-0.5 y decenas de pixeles cambiados en los tiradores: no cuenta)
    frozen = np.zeros(N, bool)
    for k in range(1, N):
        dd = np.abs(g[k].astype(np.int16) - g[k - 1].astype(np.int16))
        if dd.mean() < 0.15 and (dd > 4).mean() < 0.003:
            frozen[k] = True
    freeze_runs = _runs(frozen, int(round(FREEZE_MIN_S / dt)))
    # ---- replays: repeticion de contenido de >= REPLAY_GAP_S antes (thumbnail 80x35, incluye camara lenta)
    thumbs = np.stack([cv2.resize(g[k, :top], (80, 35), interpolation=cv2.INTER_AREA) for k in range(N)]).astype(np.int16)
    G = max(2, int(round(REPLAY_GAP_S / dt)))
    best_j = np.full(N, -1, np.int32); best_d = np.ones(N, np.float32)
    for k in range(G, N):
        d = (np.abs(thumbs[:k - G + 1] - thumbs[k]) > 15).reshape(k - G + 1, -1).mean(1)
        j = int(np.argmin(d)); best_j[k] = j; best_d[k] = d[j]
    matched = best_d < REPLAY_THR
    replay_runs = []
    for a, b in _runs(matched, int(round(REPLAY_MIN_S / dt))):
        js = best_j[a:b]
        mono = np.mean(np.diff(js) >= -1) >= 0.8 if len(js) > 1 else True
        src_motion = float((np.abs(thumbs[js.min()] - thumbs[js.max()]) > 15).mean()) if js.max() > js.min() else 0.0
        tgt_motion = float((np.abs(thumbs[a] - thumbs[b - 1]) > 15).mean())
        # la fuente debe contener ACCION (energia de movimiento > 3x umbral en algun momento): una escena quieta al final
        # del clip (tiradores parados) que 'coincide' con 1.5 s antes NO es un replay (falso positivo RigidWildFrogmouth)
        src_energy = float(np.nanmax(motion[js.min():js.max() + 1])) if js.max() > js.min() else 0.0
        if mono and (src_motion > REPLAY_THR or tgt_motion > REPLAY_THR) and src_energy > 3 * MOTION_THR:
            speed = (js.max() - js.min()) / max(1, b - 1 - a)          # <1 = camara lenta
            replay_runs.append({"t0": float(t[a]), "t1": float(t[b - 1] + dt), "src_t0": float(t[js.min()]), "src_t1": float(t[js.max()]),
                                "speed": round(float(speed), 2)})
    # ---- segmentos entre cortes; camara principal = la del tocado (o el segmento mas largo)
    bounds = [0] + cuts_idx.tolist() + [N]
    segs = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        med = np.median(g[a:b, :top], axis=0).astype(np.int16)
        bh = np.nanmedian(blob_h[a + 1:b]) if b - a > 1 and np.isfinite(blob_h[a + 1:b]).any() else np.nan
        segs.append({"a": int(a), "b": int(b), "t0": float(t[a]), "t1": float(t[b - 1] + dt), "med": med, "blob_h": float(bh) if np.isfinite(bh) else np.nan})
    k_touch = None
    if t_touch is not None and np.isfinite(t_touch):
        k_touch = int(np.clip(np.searchsorted(t, t_touch), 0, N - 1))
    main = None
    for s in segs:
        if k_touch is not None and s["a"] <= k_touch < s["b"]:
            main = s; break
    if main is None:
        main = max(segs, key=lambda s: s["b"] - s["a"])
    main_med = main["med"].copy(); main_bh = main["blob_h"]
    for s in segs:
        # misma camara si la mediana del segmento, alineada por paneo (correlacion de fase), coincide con la principal
        a32, b32 = main_med.astype(np.float32), s["med"].astype(np.float32)
        (sx, sy), resp = cv2.phaseCorrelate(a32, b32, win)
        if resp < 0.03 or abs(sx) > 0.5 * Ws:
            sx, sy = 0.0, 0.0
        sh, mk = _shift(s["med"].astype(np.uint8), -int(round(sx)), -int(round(sy)))
        diff = np.abs(sh.astype(np.int16) - main_med)[mk]
        s["same_cam"] = bool(diff.size == 0 or (diff > 20).mean() < 0.25)
        s["pan_vs_main"] = round(float(sx) / Ws, 3)
        s["zoomed"] = bool(np.isfinite(s["blob_h"]) and np.isfinite(main_bh) and s["blob_h"] > max(1.6 * main_bh, main_bh + 0.15))
        s.pop("med", None)
    # ---- pantalla partida: linea vertical persistente cerca del centro (gradiente horizontal alto en >= 70 % de frames)
    gx = np.abs(np.diff(g[:, :top].astype(np.int16), axis=2)).mean(1)          # (N, W-1) gradiente medio por columna
    c0, c1 = int(0.44 * Ws), int(0.56 * Ws)
    center_edge = (gx[:, c0:c1].max(1) > 4 * np.median(gx, axis=1) + 25).mean()
    half_diff = np.abs(g[:, :top, : Ws // 2].mean((1, 2)) - g[:, :top, Ws // 2:].mean((1, 2))).mean()
    split_screen = bool(center_edge > 0.7 and half_diff > 15)
    # ---- energia de movimiento -> inicio/fin de la accion
    ms = _medfilt(motion, 3)
    onset = None; halte = None; action_truncated = False
    thr = MOTION_THR
    if k_touch is not None:
        pre = ms[max(1, k_touch - int(6 / dt)):k_touch + 1]
        if len(pre) >= 4:
            # umbral = 1.6 x suelo de quietud (p20 de los 6 s previos), acotado; el suelo depende del ruido de compresion
            thr = float(np.clip(1.6 * np.percentile(pre, 20), 0.012, 0.03))
        active = ms > thr
        gap = int(round(GAP_S / dt))
        k = k_touch
        # retroceder mientras haya actividad en alguna de las `gap` muestras anteriores
        while k > 0 and active[max(0, k - gap):k].any():
            k -= 1
        onset_k = k
        # si el tramo entre onset y touch es demasiado quieto en conjunto -> no hay accion antes del tocado
        onset = float(t[onset_k]); action_truncated = onset_k <= 1
        # halte: primera muestra tras el tocado con >= 3 muestras seguidas quietas
        for k in range(k_touch + 1, N - 2):
            if not active[k:k + 3].any():
                halte = float(t[k]); break
        if halte is None:
            halte = float(t[-1] + dt)
    out.update({
        "t": t, "hist_d": hist_d, "pan": pan, "pan_resp": pan_resp, "motion": motion, "motion_s": ms, "rawdiff": rawdiff,
        "blob_h": blob_h, "blob_w": blob_w, "blob_cx": blob_cx, "frozen": frozen, "matched": matched, "best_d": best_d,
        "cuts_t": [float(t[k]) for k in cuts_idx], "n_cuts": int(len(cuts_idx)),
        "freeze_runs": [(float(t[a]), float(t[b - 1] + dt)) for a, b in freeze_runs],
        "replay_runs": replay_runs, "segments": segs, "main_seg": (main["t0"], main["t1"]) if main else None,
        "main_blob_h": main["blob_h"] if main else np.nan, "n_other_cam_segs": int(sum(1 for s in segs if not s["same_cam"])),
        "n_zoomed_segs": int(sum(1 for s in segs if s["zoomed"])), "split_screen": split_screen, "center_edge_frac": float(center_edge),
        "pan_range_frac": float(pan.max() - pan.min()) / Ws, "pan_jump_max": float(pan_jump.max()),
        "motion_thr": thr, "t_onset": onset, "t_halte": halte, "action_truncated": bool(action_truncated),
        "k_touch": k_touch, "sharpness": float(np.median([cv2.Laplacian(g[k, :top], cv2.CV_32F).var() for k in range(0, N, max(1, N // 20))])),
        "mean_brightness": float(g[:, :top].mean()),
    })
    return out


def _runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    runs = []; a = None
    for k, v in enumerate(mask.tolist() + [False]):
        if v and a is None:
            a = k
        elif not v and a is not None:
            if k - a >= max(1, min_len):
                runs.append((a, k))
            a = None
    return runs


def _medfilt(x: np.ndarray, k: int = 3) -> np.ndarray:
    if len(x) < k:
        return x.copy()
    p = k // 2; xp = np.pad(x, p, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(xp, k), axis=1).astype(x.dtype)


# ----------------------------------------------------------------------------------------------------- etiquetas
def label_checks(row) -> dict:
    """Coherencia luces <-> etiqueta `touch` y flag del marcador. Devuelve dict con label_* y motivo."""
    touch = str(row.get("touch", "")).strip().lower()
    evidence = light_metadata(row)
    tl = evidence["onsets"]
    red = tl.get("red_L") is not None; green = tl.get("green_R") is not None
    wl = tl.get("white_L") is not None; wr = tl.get("white_R") is not None
    processed = row.get("status") in ("ok", "cached")
    n_valid = evidence["count"] if processed else None
    weapon = str(row.get("weapon", "")).lower()
    flag = str(row.get("flag", "ok"))
    res = {"lit_side": ("both" if red and green else "left" if red else "right" if green else "none"),
           "white_L": wl, "white_R": wr, "n_valid_lights": n_valid, "label_issue": "",
           "light_metadata_issues": evidence["issues"]}
    invalid = ["label_" + issue for issue in evidence["issues"] if issue in INVALID_LIGHT_ISSUES] if processed else []
    issues = invalid.copy()
    if processed and flag in ("correction", "inconsistent", "gap", "dup_score", "no_bout", "first_unknown"):
        issues.append(f"label_flag_{flag}")
    if invalid:
        res["label_issue"] = "Metadatos de luces invalidos o contradictorios; no se infiere un lado"
        res["label_issues"] = issues
        return res
    if n_valid is None or not evidence["onset_metadata_available"]:
        res["label_issues"] = issues
        return res
    if n_valid == 1:
        lit = "left" if red else "right"
        if touch in ("left", "right") and lit != touch:
            issues.append("label_1light_mismatch")
            res["label_issue"] = f"1 luz {lit} pero touch={touch} (JSON erroneo / overlay espejado / tocado anulado)"
        elif touch == "double":
            issues.append("label_double_1light"); res["label_issue"] = "1 luz pero touch=double"
    elif n_valid == 2:
        if touch in ("left", "right"):
            if weapon == "epee":
                issues.append("label_2lights_check"); res["label_issue"] = f"2 luces en espada pero touch={touch} (uno anulado?)"
            elif str(row.get("first_light")) in ("left", "right") and abs(_f(row.get("dt_ms"), 0)) > 350:
                issues.append("dt_over_block"); res["label_issue"] = f"dt={row.get('dt_ms')} ms supera el bloqueo"
        elif touch == "double" and weapon != "epee":
            issues.append("label_2lights_check"); res["label_issue"] = f"touch=double en {weapon} (sin punto?)"
    elif n_valid == 0 and (wl or wr):
        issues.append("label_white_only"); res["label_issue"] = "solo luz blanca (no valido) pero el clip puntua"
    res["label_issues"] = issues
    return res


# ----------------------------------------------------------------------------------------------------- score
def quality_score(row, sample: dict | None = None) -> tuple[float, list[str]]:
    """row: dict/Series con las columnas del index y (opcionalmente) las medidas de `assess_clip`. Si se pasa `sample`
    (dict de sample_video) y faltan medidas de video, se calculan. Devuelve (score 0-1, flags)."""
    r = dict(row) if not isinstance(row, dict) else dict(row)
    stale_window_flags = any(key in r for key in ("cut_in_window", "replay_in_window", "freeze_in_window")) and "qc_window_source" not in r
    if sample is not None and ("n_cuts" not in r or stale_window_flags):
        vm = video_measures(sample, _f(r.get("t_touch_s"), None) if r.get("status") in ("ok", "cached") else None)
        r.update(_flatten_vm(vm, _f(r.get("t_touch_s"), None), row=r))
    if "qc_window_valid" not in r:
        r.update(effective_window(r))
    if sample is None and stale_window_flags:
        r.update(qc_window_valid=False, qc_window_reason="legacy_window_flags_need_recomputation")
    flags = []
    status = str(r.get("status", ""))
    if status not in ("ok", "cached"):
        flags.append("no_lights" if status == "no_lights" else "no_window")
    elif not r["qc_window_valid"]:
        flags.append("no_window")
    if r.get("video_missing"):
        flags.append("video_missing")
    if r.get("decode_error"):
        flags.append("decode_error")
    li = r.get("label_issues")
    if li is None or (isinstance(li, float) and math.isnan(li)):
        li = _parse(r.get("label_issues_str"), []) if r.get("label_issues_str") is not None else []
    elif isinstance(li, str):
        li = _parse(li, []) or []
    if not li and r.get("touch_lights") is not None and "label_issues" not in r and "label_issues_str" not in r:
        li = label_checks(r).get("label_issues", [])        # fila cruda del index: calcular las etiquetas aqui
    flags += [str(x) for x in li]
    lf = _parse(r.get("light_flags"), []) or []
    if "overlay_parcial_replay" in lf:
        flags.append("overlay_partial")
    if "cajas_por_geometria_prior" in lf:
        flags.append("boxes_prior")
    if "tocado_en_el_primer_segundo" in lf:
        flags.append("touch_first_second")
    if any(str(x).startswith("dt_") for x in lf) and "dt_over_block" not in flags:
        flags.append("dt_over_block")
    t_touch = _f(r.get("t_touch_s"), None)
    if status in ("ok", "cached") and r.get("window_truncated_start") and "touch_first_second" not in flags:
        flags.append("window_truncated_start")
    # poses
    cov = min(_f(r.get("coverage_L"), 1.0), _f(r.get("coverage_R"), 1.0))
    if status in ("ok", "cached"):
        if cov < 0.3:
            flags.append("no_fencers" if cov <= 0.05 else "very_low_coverage")
        elif cov < 0.8:
            flags.append("low_coverage")
    # paneo (pipeline: px en la ventana; video: fraccion de W en todo el clip)
    pr = _parse(r.get("pan_px_range"), None); W = (_parse(r.get("size"), [1280, 720]) or [1280, 720])[0]
    pan_frac = (pr[1] - pr[0]) / W if pr else _f(r.get("pan_range_frac"), 0.0)
    if pan_frac > 0.5:
        flags.append("pan_extreme")
    elif pan_frac > 0.25:
        flags.append("pan_high")
    dup = _f(r.get("dup_rate"), 0.0)
    if dup > 0.4 and str(r.get("dup_mode")) != "regular":
        flags.append("dup_high_irregular")
    # video
    if r.get("cut_in_window"):
        flags.append("cut_in_window")
    if r.get("replay_in_window"):
        flags.append("replay_in_window")
    if r.get("freeze_in_action") or (r.get("freeze_in_window") and "freeze_in_action" not in r):
        flags.append("freeze_in_window")          # congelado dentro de la accion (o de la ventana fija si no hay onset)
    elif r.get("freeze_in_window"):
        flags.append("freeze_before_action")      # guardia quieta / congelado antes del inicio de la accion: solo aviso
    if _f(r.get("n_cuts_before"), 0) > 0 and "cut_in_window" not in flags:
        flags.append("cut_before_touch")
    if _f(r.get("n_replays_before"), 0) > 0 and "replay_in_window" not in flags:
        flags.append("replay_before_touch")
    if _f(r.get("n_replays_after"), 0) > 0:
        flags.append("replay_after_touch")
    if _f(r.get("n_other_cam_segs"), 0) > 0:
        flags.append("other_camera_segments")
    if _f(r.get("n_zoomed_segs"), 0) > 0:
        flags.append("zoom_change")
    if r.get("split_screen"):
        flags.append("split_screen")
    if _f(r.get("n_freezes"), 0) > 0 and "freeze_in_window" not in flags:
        flags.append("freeze_frames")
    if r.get("action_truncated"):
        flags.append("action_truncated")
    dead = _f(r.get("dead_time_s"), 0.0)
    if dead > 1.0:
        flags.append("action_short_deadtime")
    if status in ("ok", "cached") and r.get("t_onset") is not None and _f(r.get("action_dur_s"), 1.0) < 0.25:
        flags.append("no_action_before_touch")
    dur = _f(r.get("duration_s"), _f(r.get("n_frames_clip"), 0) / max(_f(r.get("fps"), 30), 1))
    if dur and dur < 5:
        flags.append("short_clip")
    if dur and dur > 20:
        flags.append("long_clip")
    sz = _parse(r.get("size"), None) or [_f(r.get("w"), 0), _f(r.get("h"), 0)]
    if sz and sz[1] and sz[1] < MIN_RES[1]:
        flags.append("low_res")
    fps = _f(r.get("fps"), _f(r.get("video_fps"), 30))
    if fps and fps < 23:
        flags.append("low_fps")
    if r.get("blurry"):
        flags.append("blurry")
    bh = _f(r.get("main_blob_h"), None)
    if bh is not None and status in ("ok", "cached"):
        if bh < 0.15:
            flags.append("fencer_size_small")
        elif bh > 0.60:
            flags.append("fencer_size_large")
    flags = list(dict.fromkeys(flags))
    score = 1.0
    for f in flags:
        score *= WEIGHTS.get(f, 0.9)
    return float(round(score, 3)), flags


def _flatten_vm(vm: dict, t_touch: float | None, post_s: float = POST_S, *, window=None, row=None) -> dict:
    """Medidas de vídeo respecto a la ventana efectiva, no a una duración fija independiente."""
    if "error" in vm:
        return {"decode_error": True, "n_cuts": 0}
    cuts = vm["cuts_t"]; reps = vm["replay_runs"]; frz = vm["freeze_runs"]
    d = {"duration_s": vm["duration_s"], "n_samples": vm["n_samples"], "n_cuts": vm["n_cuts"], "cuts_t": [round(c, 2) for c in cuts],
         "n_replays": len(reps), "replays": [(round(x["t0"], 2), round(x["t1"], 2), round(x["src_t0"], 2), x["speed"]) for x in reps],
         "n_freezes": len(frz), "freezes": [(round(a, 2), round(b, 2)) for a, b in frz],
         "n_segments": len(vm["segments"]), "n_other_cam_segs": vm["n_other_cam_segs"], "n_zoomed_segs": vm["n_zoomed_segs"],
         "main_seg_t0": vm["main_seg"][0] if vm["main_seg"] else np.nan, "main_seg_t1": vm["main_seg"][1] if vm["main_seg"] else np.nan,
         "main_blob_h": vm["main_blob_h"], "split_screen": vm["split_screen"], "center_edge_frac": round(vm["center_edge_frac"], 3),
         "pan_range_frac": round(vm["pan_range_frac"], 3), "pan_jump_max": round(vm["pan_jump_max"], 3),
         "motion_thr": round(vm["motion_thr"], 4), "t_onset": vm["t_onset"], "t_halte": vm["t_halte"], "action_truncated": vm["action_truncated"],
         "sharpness": round(vm["sharpness"], 1), "mean_brightness": round(vm["mean_brightness"], 1),
         "motion_mean": round(float(np.mean(vm["motion"])), 4)}
    window_row = row if row is not None else {"t_touch_s": t_touch, "post_s_requested": post_s}
    window = effective_window(window_row, duration_s=vm["duration_s"]) if window is None else window
    d.update(window)
    if window["qc_window_valid"] and t_touch is not None and np.isfinite(t_touch):
        w0, w1 = window["qc_window_start_s"], window["qc_window_end_s"]
        d["n_cuts_before"] = sum(1 for c in cuts if c < t_touch); d["n_cuts_after"] = sum(1 for c in cuts if c >= t_touch)
        d["cut_in_window"] = any(w0 < c <= w1 for c in cuts)
        d["n_replays_before"] = sum(1 for x in reps if x["t0"] < t_touch); d["n_replays_after"] = sum(1 for x in reps if x["t0"] >= t_touch)
        d["replay_in_window"] = any(x["t0"] <= w1 and x["t1"] > w0 for x in reps)
        d["freeze_in_window"] = any(a <= w1 and b > w0 for a, b in frz)
        # congelado dentro de la acción y de la ventana realmente disponible
        a0 = max(w0, vm["t_onset"]) if vm["t_onset"] is not None else w0
        d["freeze_in_action"] = any(a <= w1 and b > a0 for a, b in frz)
        d["halte_delay_s"] = round(vm["t_halte"] - t_touch, 2) if vm["t_halte"] is not None else np.nan
        m0, m1 = vm["main_seg"] if vm["main_seg"] else (0.0, vm["duration_s"])
        d.update(_window_fields(t_touch, vm["t_onset"], m0, m1, vm["duration_s"], post_s, window=window))
    return d


def _window_fields(t_touch: float, t_onset: float | None, m0, m1, duration, post_s: float = POST_S, *, window=None) -> dict:
    """Duración y recorte frente a límites efectivos; la recomendación nunca rebasa lo extraído."""
    window = effective_window({"t_touch_s": t_touch, "post_s_requested": post_s}, duration_s=duration) if window is None else window
    d = dict(window)
    if not window["qc_window_valid"]:
        d.update(dead_time_s=None, truncated_s=None, win_rec_t0=None, win_rec_t1=None, win_rec_len_s=None)
        return d
    w0, w1 = window["qc_window_start_s"], window["qc_window_end_s"]
    onset = _f(t_onset, None)
    if onset is not None and np.isfinite(onset) and onset <= t_touch:
        d["action_dur_s"] = round(t_touch - onset, 2)
        d["dead_time_s"] = round(max(0.0, min(onset, t_touch) - w0), 2)
        d["truncated_s"] = round(max(0.0, w0 - onset), 2)
    else:
        onset = None
        d.update(action_dur_s=None, dead_time_s=None, truncated_s=None)
    m0 = w0 if not np.isfinite(_f(m0)) else float(m0)
    m1 = w1 if not np.isfinite(_f(m1)) else float(m1)
    u0 = max(w0, m0, onset if onset is not None else w0)
    u1 = min(w1, m1)
    if u1 < u0:
        d.update(win_rec_t0=None, win_rec_t1=None, win_rec_len_s=0.0)
    else:
        d["win_rec_t0"] = float(u0); d["win_rec_t1"] = float(u1); d["win_rec_len_s"] = float(u1 - u0)
    return d


# ----------------------------------------------------------------------------------------------------- clip / index
def assess_clip(path: str | Path | None, index_row, sample: dict | None = None, npz_path: str | Path | None = None,
                keep_series: bool = False) -> dict:
    """Evalua un clip: etiquetas (index), video (muestra), poses (npz). Devuelve dict plano con flags y score."""
    row = dict(index_row) if not isinstance(index_row, dict) else dict(index_row)
    window_row = dict(row)
    npz_stats, decoded_n, times = {}, None, None
    window_keys = ("fps", "f0", "f1", "f1_requested", "t_touch_s", "f_touch", "pipeline_config", "post_s_requested",
                   "t_window_start_s", "t_window_end_s", "clock_running_s", "time_origin", "time_source")
    if npz_path is not None and Path(npz_path).is_file():
        try:
            with np.load(npz_path, allow_pickle=False) as z:
                metadata = json.loads(z["meta_json"].item()) if "meta_json" in z else {}
                window_row.update({key: metadata[key] for key in window_keys if key in metadata})
                decoded_n = len(z["poses"]) if "poses" in z else len(z["boxes"])
                times = np.array(z["time_s"], copy=True) if "time_s" in z else None
                if "boxes" in z:
                    bx = z["boxes"].astype(np.float32)
                    hh = bx[..., 3] - bx[..., 1]
                    npz_stats["box_h_med"] = round(float(np.nanmedian(hh)), 3)
                    npz_stats["box_h_range"] = round(float(np.nanpercentile(hh, 95) - np.nanpercentile(hh, 5)), 3)
                    cx = .5 * (bx[..., 0] + bx[..., 2])
                    npz_stats["fencer_sep_med"] = round(float(np.nanmedian(np.abs(cx[:, 1] - cx[:, 0]))), 3)
                if "dup" in z:
                    npz_stats["npz_dup_rate"] = round(float(z["dup"].mean()), 3)
        except Exception as e:
            npz_stats["npz_error"] = repr(e)
    out = {k: row.get(k) for k in ("clip_id", "status", "tournament_id", "weapon", "touch", "flag", "label_ok", "split", "fps",
                                   "n_frames_clip", "size", "t_touch_s", "n_valid_lights", "dt_ms", "first_light", "clock_running_s",
                                   "light_flags", "coverage_L", "coverage_R", "dup_rate", "dup_mode", "src_fps", "pan_px_range",
                                   "fotl_name", "fotr_name", "left_score", "right_score", "folder")}
    out.update({key: window_row[key] for key in window_keys if key in window_row})
    out.update(npz_stats)
    out.update(label_checks(row))
    t_touch = _f(window_row.get("t_touch_s"), None) if row.get("status") in ("ok", "cached") else None
    if sample is None and path is not None and Path(path).is_file():
        try:
            sample = sample_video(path)
        except Exception as e:
            out["decode_error"] = True; out["error_video"] = repr(e)
    if sample is None and (path is None or not Path(path).is_file()):
        out["video_missing"] = True
    duration = sample["n"] / sample["fps"] if sample is not None and sample["fps"] > 0 else None
    window = effective_window(window_row, duration_s=duration, decoded_n_frames=decoded_n, time_s=times)
    if npz_stats.get("npz_error"):
        window.update(qc_window_valid=False, qc_window_reason="npz_evidence_unreadable")
    out.update(window)
    if sample is not None:
        out["video_fps"] = sample["fps"]; out["w"] = sample["w"]; out["h"] = sample["h"]; out["n_frames_video"] = sample["n"]
        vm = video_measures(sample, t_touch)
        out.update(_flatten_vm(vm, t_touch, window=window))
        if keep_series:
            out["_vm"] = vm
        # reloj (lights.py): [inicio, fin] del reloj corriendo = allez / halte del arbitro (inicio = cota temprana)
        clk = _parse(window_row.get("clock_running_s"), None)
        out["t_onset_motion"] = out.get("t_onset")
        clock_start = _f(clk[0], None) if isinstance(clk, (list, tuple)) and len(clk) == 2 else None
        if clock_start is not None and np.isfinite(clock_start) and t_touch is not None:
            out["clock_start_s"], out["clock_end_s"] = clk[0], clk[1]
            t_clk = min(clock_start + CLOCK_BIAS_S, t_touch)
            out["t_onset_clock"] = round(t_clk, 2)
            out["clock_action_dur_s"] = round(t_touch - t_clk, 2)
            if out.get("t_onset_motion") is not None:
                out["onset_clock_minus_motion_s"] = round(t_clk - out["t_onset_motion"], 2)
            # mejor estimacion: reloj si existe y es plausible (empieza antes del tocado, < 30 s)
            if 0 <= t_clk < t_touch and t_touch - t_clk < 30:
                out["t_onset"] = round(t_clk, 2); out["onset_source"] = "clock"
                out["action_truncated"] = bool(float(clk[0]) <= 0.05)
                out.update(_window_fields(t_touch, out["t_onset"], out.get("main_seg_t0"), out.get("main_seg_t1"), out.get("duration_s"), window=window))
            else:
                out["onset_source"] = "motion"
        else:
            out["onset_source"] = "motion" if out.get("t_onset") is not None else None
    score, flags = quality_score(out)
    out["score"] = score; out["flags"] = flags; out["n_flags"] = len(flags)
    out["blocking"] = [f for f in flags if f in BLOCKING]
    out["valid"] = score > 0
    out["label_issues_str"] = str(out.get("label_issues", []))
    return out


def assess_index(index_csv: str | Path, npz_dir: str | Path | None, clips_dir: str | Path | None, max_clips: int | None = None,
                 log=print, series_out: str | Path | None = None, folder: str | None = None) -> pd.DataFrame:
    """Una fila por clip del index con flags y score. Muestrea el video (1/3 frames, 160x90) si existe en clips_dir."""
    df = pd.read_csv(index_csv)
    if folder:
        df["folder"] = folder
    rows = []; t0 = time.time(); series = {}
    for i, (_, r) in enumerate(df.iterrows()):
        if max_clips is not None and i >= max_clips:
            break
        cid = r["clip_id"]
        path = Path(clips_dir) / f"{cid}.mp4" if clips_dir else None
        npz = Path(npz_dir) / f"{cid}.npz" if npz_dir else None
        try:
            res = assess_clip(path, r, npz_path=npz, keep_series=series_out is not None)
        except Exception as e:
            res = {"clip_id": cid, "status": r.get("status"), "error_assess": repr(e), "score": 0.0, "flags": ["decode_error"], "valid": False}
        vm = res.pop("_vm", None)
        if vm is not None:
            series[cid] = {k: vm[k] for k in ("t", "hist_d", "pan", "motion_s", "blob_h", "frozen", "matched") if k in vm}
        rows.append(res)
        if (i + 1) % 25 == 0:
            log(f"  {index_csv}: {i + 1}/{len(df)} clips, {time.time() - t0:.0f} s")
    out = pd.DataFrame(rows)
    if series_out is not None and series:
        np.savez_compressed(series_out, **{f"{cid}__{k}": v for cid, d in series.items() for k, v in d.items()})
    return out


# ----------------------------------------------------------------------------------------------------- informe
def _pct(x, n):
    return f"{100.0 * x / n:.0f} %" if n else "-"


def quality_report(df: pd.DataFrame) -> str:
    """Markdown: resumen global, tabla por torneo/arma de % validos y motivos, etiquetas sospechosas, ventanas."""
    L = []
    n = len(df); ok = df["status"].isin(("ok", "cached")).sum() if "status" in df else 0
    valid = df["valid"].sum() if "valid" in df else 0
    L.append(f"# Informe de calidad de clips\n\nClips: **{n}** | con luces (status ok/cached): **{ok}** ({_pct(ok, n)}) | pasan la heurística QC (no valida etiquetas ni independencia) "
             f"(score > 0): **{valid}** ({_pct(valid, n)}) | score medio (validos): {df.loc[df['valid'], 'score'].mean():.2f}\n")
    # flags
    fl = df["flags"].apply(lambda x: x if isinstance(x, list) else _parse(x, []))
    cnt = pd.Series([f for fs in fl for f in fs]).value_counts()
    L.append("## Frecuencia de flags\n\n| flag | clips | % | peso | bloquea |\n|---|---|---|---|---|")
    for k, v in cnt.items():
        L.append(f"| {k} | {v} | {_pct(v, n)} | {WEIGHTS.get(k, 0.9)} | {'SI' if k in BLOCKING else ''} |")
    # por torneo / arma
    L.append("\n## Por torneo / arma\n\n| torneo | arma | clips | ok luces | validos | % validos | score medio | motivos de bloqueo mas frecuentes |\n|---|---|---|---|---|---|---|---|")
    g = df.groupby(["tournament_id", "weapon"], dropna=False)
    for (tid, wp), sub in sorted(g, key=lambda kv: -len(kv[1])):
        bl = pd.Series([f for fs in sub["blocking"].apply(lambda x: x if isinstance(x, list) else _parse(x, [])) for f in fs]).value_counts()
        motivos = ", ".join(f"{k} ({v})" for k, v in bl.head(3).items())
        L.append(f"| {tid} | {wp} | {len(sub)} | {sub['status'].isin(('ok', 'cached')).sum()} | {sub['valid'].sum()} | {_pct(sub['valid'].sum(), len(sub))} | "
                 f"{sub.loc[sub['valid'], 'score'].mean() if sub['valid'].any() else float('nan'):.2f} | {motivos} |")
    L.append("\n## Por arma\n\n| arma | clips | ok luces | validos | % validos |\n|---|---|---|---|---|")
    for wp, sub in df.groupby("weapon"):
        L.append(f"| {wp} | {len(sub)} | {sub['status'].isin(('ok', 'cached')).sum()} | {sub['valid'].sum()} | {_pct(sub['valid'].sum(), len(sub))} |")
    # etiquetas
    li = df[df["label_issue"].fillna("").ne("")] if "label_issue" in df else df.iloc[0:0]
    L.append(f"\n## Etiquetas sospechosas ({len(li)} clips)\n\n| clip | torneo | arma | touch | luz encendida | flag marcador | motivo |\n|---|---|---|---|---|---|---|")
    for _, r in li.iterrows():
        L.append(f"| {r['clip_id']} | {r['tournament_id']} | {r['weapon']} | {r['touch']} | {r.get('lit_side')} | {r.get('flag')} | {r['label_issue']} |")
    # ventanas
    if "action_dur_s" in df:
        a = df["action_dur_s"].dropna()
        L.append(f"\n## Ventana efectiva\n\nDuracion de la frase (inicio estimado -> tocado), n={len(a)}: mediana {a.median():.2f} s, "
                 f"p10 {a.quantile(.1):.2f}, p90 {a.quantile(.9):.2f}. Los recortes se comparan con la extracción efectiva, "
                 "o con el respaldo planificado explícito de lights.window cuando no hay extracción.")
        if {"qc_window_valid", "qc_window_start_s", "qc_window_end_s", "truncated_s", "dead_time_s"} <= set(df):
            known = df[df["qc_window_valid"].eq(True) & df["truncated_s"].notna()]
            for wp, sub in known.groupby("weapon"):
                L.append(f"- {wp}: n={len(sub)}, acción recortada: {_pct((sub['truncated_s'] > 0).sum(), len(sub))}, "
                         f"tiempo muerto > 1 s: {_pct((sub['dead_time_s'] > 1).sum(), len(sub))}")
            if "qc_post_truncated" in known:
                L.append(f"- Ventana post-tocado incompleta: {int(known['qc_post_truncated'].eq(True).sum())}/{len(known)}.")
        else:
            L.append("- QC legacy sin límites efectivos: recalcular antes de interpretar los recortes.")
    return "\n".join(L)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True); ap.add_argument("--npz", default=None); ap.add_argument("--clips", default=None)
    ap.add_argument("--out", required=True); ap.add_argument("--max", type=int, default=None); ap.add_argument("--series", default=None)
    ap.add_argument("--folder", default=None)
    a = ap.parse_args()
    d = assess_index(a.index, a.npz, a.clips, a.max, series_out=a.series, folder=a.folder)
    d.to_csv(a.out, index=False)
    print(quality_report(d))
