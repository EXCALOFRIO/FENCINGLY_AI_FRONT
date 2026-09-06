"""rules_fie.py - Arbitro por REGLAS fiel al Reglamento Tecnico FIE de florete (t.82-t.89), explicable.

Modulo autonomo (solo importa `fencingly_v2` en modo lectura para cargar muestras y rasgos). Entrada: X (T, F) y
`names` tal y como los devuelve `fencingly_v2.dataset.to_features`, mas fps y, opcionalmente, metadatos de luces.

Idea general
------------
1. Limpieza de senales: filtro de mediana anti-'swap' de keypoints sobre POSICIONES + media movil corta, y las
   velocidades se RE-derivan de las posiciones filtradas. Motivo: features.py deriva sobre poses crudas, y cuando
   YOLO intercambia muneca/tobillo izquierdo<->derecho durante 1-2 frames aparecen picos falsos de velocidad que
   contaminan wrist_v*, front_ank_vx y sobre todo `contact_proxy` (producto de aceleraciones de ambas munecas).
2. Detectores de EVENTOS por tirador (umbrales en PARAMS, calibracion en REPORT.md):
     avance sostenido / retroceso, fondo o flecha (pico de velocidad de cadera, inicio refinado con el pie
     delantero), inicio de extension (arranque de la ultima subida de arm_ext que deja el brazo extendido),
     brazo extendido (umbral relativo al maximo robusto del tirador, acotado en [0.80, 1.00] torsos), punta que
     amenaza (antebrazo cerca de la horizontal), preparacion (avance con brazo doblado), pasos cruzados,
     punta en linea, parada (pico lateral de muneca cerca de un contacto de hojas) y respuesta inmediata,
     contraataque (extension posterior al inicio del ataque rival sin parada).
3. Juicio de la frase (judge_phrase) siguiendo el orden del reglamento: quien inicia la accion ofensiva (t.83.1)
   -> correccion del ataque (t.83.2a/c/d) -> punta en linea (t.84.1, t.89.5a) -> parada-respuesta (t.86,
   t.89.4c) -> contraataque (t.88, t.89.4a) -> accion simultanea (t.89.2) -> imposible de juzgar (t.89.6).
   Con UNA sola luz valida decide el aparato (la frase se analiza igualmente para explicar).
4. Salida: decision (left/right/simultaneo/indeterminado), confianza cualitativa (alta/media/baja), explicacion
   en espanol con los articulos aplicados, eventos con tiempos y 'tokens de accion' por tirador.

Convencion temporal: t = 0 es el frame del tocado (primera luz), t < 0 antes. Frame del tocado
end = T - 1 - round(0.3 * fps) porque la ventana termina 0.3 s despues del tocado.
Unidades: hip_vx en fraccion de anchura de imagen / s (paneo ya compensado); arm_ext y wrist_* en 'torsos'
(distancia hombro-cadera mediana del tirador) y torsos/s; angulos en grados (0 = antebrazo horizontal hacia el
rival, +90 = apuntando al suelo).
"""
from __future__ import annotations
import os, sys, json, math, argparse
import numpy as np

# --------------------------------------------------------------------------------------------------------------
# Parametros (todos documentados; calibracion y sensibilidad en REPORT.md)
# --------------------------------------------------------------------------------------------------------------
PARAMS: dict = dict(
    # --- limpieza de senales
    med_win_s=0.17,        # mediana sobre POSICIONES (5 frames a 30 fps): elimina swaps de keypoints de 1-2 frames
    smooth_s=0.10,         # media movil (3 frames a 30 fps) sobre las velocidades re-derivadas
    # --- avance / retroceso (hip_vx en fraccion de imagen / s)
    adv_v=0.06,            # |hip_vx| > 0.06 = se desplaza (un paso lento ~0.5 m/s son ~0.07 con ~7 m de pista en imagen)
    adv_min_s=0.20,        # duracion minima de un avance 'sostenido'
    adv_gap_s=0.17,        # huecos tolerados entre pasos dentro de un mismo avance
    # --- fondo / flecha
    lunge_v=0.18,          # pico de hip_vx para llamarlo fondo/flecha (un fondo son ~2.5-3.5 m/s ~ 0.35-0.5 img/s)
    lunge_search_s=0.9,    # el pico del fondo se busca en [tocado - 0.9 s, tocado + 0.1 s]
    lunge_base_s=0.7,      # la velocidad 'base' previa se toma en los 0.7 s anteriores al pico
    foot_v=3.0,            # pico de front_ank_vx (torsos/s) para usar el pie delantero como refinador del inicio
    foot_max_lead_s=0.25,  # el pie puede adelantar al inicio de cadera como maximo 0.25 s
    onset_frac=0.20,       # inicio de un movimiento = ultimo cruce del 20 % de la subida (base -> pico) antes del pico
    # --- extension del brazo (arm_ext en torsos)
    ext_rel=0.75, ext_abs_lo=0.80, ext_abs_hi=1.00,   # 'extendido' si arm_ext >= clip(0.75 * p95(arm_ext), 0.80, 1.00)
    ext_hyst=0.08,         # histeresis para salir de 'extendido'
    ext_rise_min=0.20,     # amplitud minima (torsos) de una extension real
    ext_trough_lookback_s=1.5,
    ext_recent_s=1.0,      # una extension que se retrajo cuenta si termino dentro del ultimo segundo antes del tocado
    ext_v_min=1.0,         # velocidad de extension (torsos/s) que consideramos 'extendiendo'
    # --- punta que amenaza el blanco (aproximacion): antebrazo no apuntando al suelo O muneca claramente alta
    fore_ang_max_deg=70.0,  # mediana de |angulo del antebrazo| en el tramo extendido (0 = horizontal, 90 = al suelo)
    wrist_high_thr=0.5,     # o muneca >= 0.5 torsos por encima de la cadera (brazo hacia el pecho del rival)
    # --- punta en linea
    line_min_s=0.40,       # extendido de forma sostenida >= 0.4 s ANTES de que el rival inicie su avance/ataque
    line_dip_frames=2,     # caidas breves toleradas dentro de la linea
    # --- contacto de hojas y parada (accion sobre el hierro)
    contact_rel=3.0, contact_abs=40.0,   # pico de contacto: cp >= max(40, 3 * mediana(cp))
    parry_vy_abs=4.0, parry_vy_rel=2.5,  # pico de |wrist_vy| del que para (torsos/s) >= max(4.0, 2.5 * mediana)
    parry_att_drop=0.20,   # o el brazo del ATACANTE se desvia: arm_ext cae >= 0.2 torsos en los 0.2 s tras el contacto
    parry_att_vy=3.0,      # o la muneca del atacante da un latigazo lateral >= 3 torsos/s junto al contacto
    parry_contact_s=0.17,  # ventana alrededor del pico de contacto para buscar esos indicios
    parry_min_cues=1,      # indicios minimos (a, b, c) para aceptar la parada; con 2 hay menos falsos positivos pero se pierden paradas
    parry_min_before_hit_s=0.15,  # la parada debe preceder al tocado del que responde en >= 0.15 s (la respuesta tarda)
    parry_max_before_hit_s=0.80,  # y no mas de 0.8 s antes (una parada anterior pertenece a un intercambio previo de la frase)
    riposte_max_s=0.40,    # respuesta 'inmediata' (t.86): extension que empieza <= 0.4 s tras la parada
    riposte_rise_min=0.15,
    riposte_hit_max_s=0.60,  # o el tocado del defensor llega <= 0.6 s tras la parada (el tocado evidencia la respuesta)
    # --- decision
    tol_s=0.067,           # tolerancia de simultaneidad / jitter de deteccion (2 frames a 30 fps, 4 a 60 fps)
    bent_tol_s=0.10,       # el brazo va 'doblado' si la extension empieza > 0.1 s DESPUES del inicio del fondo
    close_dist=0.12,       # cuerpo a cuerpo: distancia entre caderas < 0.12 de imagen -> poses poco fiables
    min_coverage=0.8,
)

SIDE_ES = {"L": "izquierda", "R": "derecha"}
DECISION_OF = {"L": "left", "R": "right"}


# --------------------------------------------------------------------------------------------------------------
# Utilidades de senal
# --------------------------------------------------------------------------------------------------------------
def _resolve_timing(T, fps, meta=None, end_frame=None, touch_frame=None):
    meta = {} if meta is None else dict(meta)
    warnings = list(meta.get("timing_warnings") or [])
    end = None
    source = None
    candidates = [("touch_frame", touch_frame), ("end_frame", end_frame)]
    candidates += [(k, meta.get(k)) for k in ("touch_frame", "end_frame", "analysis_touch_frame")]
    for key, value in candidates:
        if value is None:
            continue
        try:
            v = float(value)
            if isinstance(value, (bool, np.bool_)) or not np.isfinite(v) or not v.is_integer() or not 0 <= v < T:
                raise ValueError(value)
            end = int(v)
            source = key
            break
        except (TypeError, ValueError, OverflowError):
            warnings.append("invalid_" + key)
    if end is None:
        end = max(0, T - 1 - int(round(0.3 * fps)))
        source = "legacy_post_window_assumed"
        warnings.append("touch_frame_assumed")
    elif touch_frame is None and end_frame is None:
        source = meta.get("touch_time_source") or source
    eligible = source != "legacy_post_window_assumed" and T > 0
    if touch_frame is None and end_frame is None:
        eligible = eligible and bool(meta.get("timing_eligible", True))
    return {"end": end, "end_frame": end, "touch_time_source": source,
            "touch_time_s": meta.get("touch_time_s") if eligible else None,
            "timing_warnings": sorted(set(warnings)), "timing_eligible": eligible}


def _sample_timing(sample, T=None, fps=30.0):
    from . import sample_time as ST
    times = ST.prepared_time_axis(sample, fps)
    rel = ST.time_reliability(sample, fps)
    touch = ST.sample_touch_frame(sample, fps)
    if T is not None and len(times) != T:
        raise ValueError("analysis timeline length does not match prepared poses")
    meta = sample.get("meta") or {}
    info = {"timing_warnings": rel["flags"]}
    if touch is not None:
        info.update(end_frame=touch, touch_time_source="sample_time", timing_eligible=rel["touch_in_support"])
    elif meta.get("analysis_touch_frame") is not None:
        info["analysis_touch_frame"] = meta["analysis_touch_frame"]
    timing = _resolve_timing(len(times), fps, info)
    end = timing["end"]
    if touch is not None and rel["absolute_time"]:
        timing["touch_time_s"] = float(times[touch])
    timing.update(time_s=times, t=times - times[end] if len(times) else times.copy(), time_reliability=rel,
                  segment_id=rel["segment_id"], supported=rel["supported"])
    if len(times) and not rel["supported"][end]:
        timing["timing_eligible"] = False
        timing["timing_warnings"] = sorted(set(timing["timing_warnings"] + ["touch_outside_support"]))
    return timing


def _timing_fields(timing):
    return {k: timing.get(k) for k in ("end", "end_frame", "touch_time_source", "touch_time_s", "timing_warnings", "timing_eligible")}


def _joint_masks(poses, reliability=None):
    p = np.asarray(poses)
    ok = np.isfinite(p).all(-1) & (p[..., 2] >= 0.3)
    masks = {"hips": ok[..., [11, 12]].all(-1), "torso": ok[..., [5, 6, 11, 12]].all(-1),
             "wrists": ok[..., [9, 10]].all(-1), "feet": ok[..., [13, 14, 15, 16]].all(-1)}
    masks["arm"] = masks["wrists"] & masks["torso"]
    masks["phase"] = masks["feet"] & masks["torso"]
    observed = np.ones(ok.shape[:2], bool) if reliability is None else np.asarray(reliability["pose_observed"], bool)
    masks["observed"] = observed
    return masks


def _measurement_reason(timing, masks, kind, frame, side=None):
    if not timing.get("timing_eligible", True):
        return "touch_time_unreliable"
    valid = masks[kind][frame] if side is None else masks[kind][frame, side]
    if not np.all(valid):
        return "missing_or_low_confidence_" + kind
    observed = masks["observed"][frame] if side is None else masks["observed"][frame, side]
    if not np.all(observed):
        return "pose_not_observed"
    return None


def _segments(T, segment_id=None, valid=None):
    ids = np.zeros(T, int) if segment_id is None else np.asarray(segment_id)
    ok = np.ones(T, bool) if valid is None else np.asarray(valid, bool)
    if ids.shape != (T,) or ok.shape != (T,):
        raise ValueError("segment/valid length does not match series")
    a = 0
    while a < T:
        if not ok[a]:
            a += 1
            continue
        b = a + 1
        while b < T and ok[b] and ids[b] == ids[a]:
            b += 1
        yield a, b
        a = b


def _segment_apply(values, fn, segment_id=None, valid=None):
    values = np.asarray(values, np.float64)
    out = np.full(values.shape, np.nan)
    for a, b in _segments(len(values), segment_id, valid):
        out[a:b] = fn(values[a:b])
    return out


def _gradient(values, fps, segment_id=None, valid=None):
    return _segment_apply(values, lambda x: np.gradient(x, 1.0 / fps, axis=0) if len(x) > 1 else np.full_like(x, np.nan), segment_id, valid)


def _segmented_clean(X, names, fps, P, meta, cleaner):
    if meta is None or (meta.get("segment_id") is None and meta.get("supported") is None):
        return None
    T = len(X)
    ranges = list(_segments(T, meta.get("segment_id"), meta.get("supported")))
    if ranges == [(0, T)]:
        return None
    template = cleaner(X[:min(2, T)], names, fps, P)
    out = {"T": T, "fps": fps}
    for key, value in template.items():
        if isinstance(value, dict):
            out[key] = {k: np.full(T, np.nan) for k in value}
        elif isinstance(value, np.ndarray):
            out[key] = np.full(T, np.nan)
    for a, b in ranges:
        part = cleaner(X[a:b], names, fps, P)
        for key, value in part.items():
            if isinstance(value, dict):
                for k, v in value.items():
                    out[key][k][a:b] = v
            elif isinstance(value, np.ndarray):
                out[key][a:b] = value
    return out


def _referee_measurements(result, meta, end):
    meta = {} if meta is None else dict(meta)
    masks = meta.get("measurement_masks")
    result["measurement_eligible"] = bool(result.get("timing_eligible") and masks is not None)
    result["measurement_source"] = "pose_confidence_and_provenance" if masks is not None else "features_unverified"
    if masks is None:
        result["measurement_warnings"] = ["joint_observations_unavailable"]
        return result
    reasons = {}
    for i, side in enumerate(("L", "R")):
        ev = result.get("events", {}).get(side)
        reasons[side] = {kind: _measurement_reason(result, masks, kind, end, i) for kind in ("arm", "phase", "torso")}
        if ev is None:
            continue
        ev["extension_reason"] = reasons[side]["arm"]
        ev["phase_reason"] = reasons[side]["phase"]
        if reasons[side]["arm"]:
            for k in ("ext_at_hit", "full_at_hit", "bent_arm_lunge"):
                if k in ev:
                    ev[k + "_legacy"] = ev[k]
                    ev[k] = None
        ev["measurement_eligible"] = not any(reasons[side].values())
    result["measurement_reasons"] = reasons
    result["measurement_eligible"] &= not any(v for r in reasons.values() for v in r.values())
    return result


def _odd(k: int) -> int:
    k = max(1, int(k))
    return k if k % 2 == 1 else k + 1


def medfilt(x: np.ndarray, k: int) -> np.ndarray:
    k = _odd(k)
    if k <= 1 or len(x) < k:
        return x.astype(np.float64).copy()
    pad = k // 2
    xp = np.pad(x.astype(np.float64), pad, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(xp, k)
    return np.median(win, axis=1)


def smooth(x: np.ndarray, k: int) -> np.ndarray:
    k = _odd(k)
    if k <= 1 or len(x) < k:
        return x.astype(np.float64).copy()
    pad = k // 2
    xp = np.pad(x.astype(np.float64), pad, mode="edge")
    return np.convolve(xp, np.ones(k) / k, mode="valid")


def runs_of(mask: np.ndarray) -> list[tuple[int, int]]:
    """Tramos [a, b) donde mask es True."""
    out = []
    T = len(mask)
    t = 0
    while t < T:
        if mask[t]:
            a = t
            while t < T and mask[t]:
                t += 1
            out.append((a, t))
        else:
            t += 1
    return out


def merge_runs(runs: list[tuple[int, int]], max_gap: int) -> list[tuple[int, int]]:
    if not runs:
        return []
    out = [list(runs[0])]
    for a, b in runs[1:]:
        if a - out[-1][1] <= max_gap:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [tuple(r) for r in out]


def local_maxima(y: np.ndarray, lo: int, hi: int) -> list[int]:
    lo = max(1, lo); hi = min(len(y) - 2, hi)
    return [i for i in range(lo, hi + 1) if y[i] >= y[i - 1] and y[i] > y[i + 1]]


def onset_before_peak(y: np.ndarray, peak: int, base_lo: int, frac: float, base_floor: float | None = None) -> int:
    """Inicio de la subida que culmina en `peak`: frame siguiente al ultimo en que y <= base + frac*(y[peak]-base),
    con base = min(y[base_lo:peak]) (acotada por abajo con base_floor)."""
    base_lo = max(0, base_lo)
    if peak <= base_lo:
        return peak
    base = float(np.min(y[base_lo:peak + 1]))
    if base_floor is not None:
        base = max(base, base_floor)
    level = base + frac * (y[peak] - base)
    f = peak
    while f > base_lo and y[f - 1] > level:
        f -= 1
    return int(f)


def tol_frames(P: dict, fps: float) -> int:
    return max(1, int(round(P["tol_s"] * fps)))


def fmt_t(f: int | None, end: int, fps: float) -> str:
    return "t=?" if f is None else f"t={(f - end) / fps:+.2f} s"


# --------------------------------------------------------------------------------------------------------------
# Senales limpias
# --------------------------------------------------------------------------------------------------------------
def clean_signals(X: np.ndarray, names: list[str], fps: float, P: dict = PARAMS, meta=None) -> dict:
    """Series limpias por lado ('L','R') y del par. Posiciones -> mediana; velocidades re-derivadas + media movil."""
    segmented = _segmented_clean(X, names, fps, P, meta, clean_signals)
    if segmented is not None:
        return segmented
    idx = {n: i for i, n in enumerate(names)}
    T = X.shape[0]
    km = _odd(round(P["med_win_s"] * fps)); ks = _odd(round(P["smooth_s"] * fps))
    dt = 1.0 / fps
    S = {"T": T, "fps": fps}
    for s in ("L", "R"):
        ae = medfilt(X[:, idx[f"{s}_arm_ext"]], km)
        hx = medfilt(X[:, idx[f"{s}_hip_x_abs"]], km)
        wx = medfilt(X[:, idx[f"{s}_wrist_x"]], km); wy = medfilt(X[:, idx[f"{s}_wrist_y"]], km)
        fa = medfilt(X[:, idx[f"{s}_front_ank_x"]], km)
        sw = medfilt(X[:, idx[f"{s}_stance_width"]], km)
        ang = medfilt(np.degrees(X[:, idx[f"{s}_forearm_ang"]]), km)
        wvx = _gradient(wx, fps); wvy = _gradient(wy, fps)
        wacc = np.sqrt(_gradient(wvx, fps) ** 2 + _gradient(wvy, fps) ** 2)
        S[s] = {"ae": smooth(ae, ks), "aev": smooth(_gradient(ae, fps), ks), "hv": smooth(_gradient(hx, fps), ks),
                "fv": smooth(_gradient(fa, fps), ks), "wvy_abs": smooth(np.abs(wvy), ks), "wvx": smooth(wvx, ks),
                "wacc": wacc, "sw": sw, "ang": ang, "wx": wx, "wy": wy}
    S["cp"] = np.sqrt(np.clip(S["L"]["wacc"], 0, None) * np.clip(S["R"]["wacc"], 0, None))   # contacto de hojas limpio
    S["dist"] = medfilt(X[:, idx["dist"]], km)
    S["lights"] = {k: X[:, idx[k]] for k in ("light_red_L", "light_green_R", "light_white_L", "light_white_R") if k in idx}
    return S


# --------------------------------------------------------------------------------------------------------------
# Detectores por tirador
# --------------------------------------------------------------------------------------------------------------
def detect_fencer(S: dict, side: str, end: int, P: dict = PARAMS) -> dict:
    fps = S["fps"]; T = S["T"]
    sg = S[side]
    ae, aev, hv, fv, sw = sg["ae"], sg["aev"], sg["hv"], sg["fv"], sg["sw"]
    ev: dict = {"side": side}
    n_tol = tol_frames(P, fps)
    last = min(T - 1, end + int(round(0.1 * fps)))          # ultimo frame util (justo despues del tocado)

    # ---- 1) avance sostenido / retroceso ---------------------------------------------------------------------
    gap = int(round(P["adv_gap_s"] * fps)); min_len = int(round(P["adv_min_s"] * fps))
    adv_runs = [r for r in merge_runs(runs_of(hv[:last + 1] > P["adv_v"]), gap) if r[1] - r[0] >= min_len]
    ret_runs = [r for r in merge_runs(runs_of(hv[:last + 1] < -P["adv_v"]), gap) if r[1] - r[0] >= min_len]
    ev["adv_runs"] = adv_runs; ev["ret_runs"] = ret_runs

    # ---- 2) fondo / flecha: pico de hip_vx en la ventana final; inicio = cruce del 20 % de la subida ----------
    lo = max(0, end - int(round(P["lunge_search_s"] * fps)))
    pk = lo + int(np.argmax(hv[lo:last + 1]))
    ev["lunge_start"] = ev["lunge_peak"] = None; ev["lunge_v"] = float(hv[pk]); ev["lunge_kind"] = None
    ev["legs_cross"] = False
    if hv[pk] >= P["lunge_v"]:
        on_h = onset_before_peak(hv, pk, pk - int(round(P["lunge_base_s"] * fps)), P["onset_frac"], base_floor=0.0)
        start = on_h
        flo = max(0, pk - int(round(0.4 * fps))); fhi = min(last, pk + int(round(0.15 * fps)))
        if fhi > flo:                                          # refinamiento: la pierna delantera sale antes que la cadera
            fpk = flo + int(np.argmax(fv[flo:fhi + 1]))
            if fv[fpk] >= P["foot_v"]:
                on_f = onset_before_peak(fv, fpk, fpk - int(round(0.5 * fps)), P["onset_frac"], base_floor=0.0)
                if 0 <= on_h - on_f <= int(round(P["foot_max_lead_s"] * fps)):
                    start = on_f
                ev["foot_peak"] = int(fpk); ev["foot_v"] = float(fv[fpk])
        ev["lunge_start"] = int(start); ev["lunge_peak"] = int(pk)
        # pasos cruzados (flecha / carrera): anchura de paso negativa sostenida durante el avance final (hasta el tocado)
        cross = (sw[max(0, start - int(0.3 * fps)):end + 1] < -0.1)
        ev["legs_cross"] = bool(any(b - a >= int(round(0.2 * fps)) for a, b in runs_of(cross)))
        ev["lunge_kind"] = "flecha" if ev["legs_cross"] else "fondo"

    # ---- 3) avance que precede a la accion final / ultimo retroceso -------------------------------------------
    ref = ev["lunge_start"] if ev["lunge_start"] is not None else end
    cand = [r for r in adv_runs if r[0] <= ref + n_tol]
    ev["adv_start"], ev["adv_end"] = (cand[-1][0], cand[-1][1]) if cand else (None, None)
    candr = [r for r in ret_runs if r[0] <= end]
    ev["ret_start"], ev["ret_end"] = (candr[-1][0], candr[-1][1]) if candr else (None, None)
    ev["forward"] = ev["lunge_start"] is not None or ev["adv_start"] is not None

    # ---- 4) brazo extendido y extension -----------------------------------------------------------------------
    ae_hi = float(np.percentile(ae[:last + 1], 95))
    thr = float(np.clip(P["ext_rel"] * ae_hi, P["ext_abs_lo"], P["ext_abs_hi"]))
    ev["ext_thr"] = thr; ev["ae_hi"] = ae_hi
    ext = np.zeros(T, bool); on = False
    for t in range(T):                              # 'extendido' con histeresis
        on = (ae[t] >= thr) if not on else (ae[t] >= thr - P["ext_hyst"])
        ext[t] = on
    ev["extended"] = ext
    ext_runs = runs_of(ext)
    for k in ("ext_start", "ext_since", "ext_end", "ext_peak", "ext_trough", "ext_nothreat", "remise_start"):
        ev[k] = None
    ev["ext_at_hit"] = bool(ext[max(0, end - n_tol):min(T, end + 2)].any())
    ev["ext_retracted"] = False; ev["ext_amp"] = 0.0; ev["ext_from_window_start"] = False
    ev["ext_v_max"] = 0.0; ev["threat"] = False; ev["fore_ang_med"] = float("nan"); ev["wrist_h_med"] = float("nan")
    # -- episodios de extension: cada tramo 'extendido' con su arranque (valle previo), amplitud y amenaza --
    episodes = []
    for a, b in ext_runs:
        if b < end - int(round(P["ext_recent_s"] * fps)) or a > end + 1:
            continue                                  # extension vieja (fuera de la frase final) o posterior al tocado
        seg_hi = max(a + 1, min(b, last + 1))
        peak = a + int(np.argmax(ae[a:seg_hi]))
        look = max(0, a - int(round(P["ext_trough_lookback_s"] * fps)))
        trough = None                                 # ultimo valle 'doblado' antes del tramo: arranque real de la extension
        for f in range(a - 1, look, -1):
            if ae[f] <= ae[f - 1] and ae[f] <= ae[f + 1] and ae[f] < thr - P["ext_hyst"] and ae[peak] - ae[f] >= P["ext_rise_min"]:
                trough = f; break
        if trough is None and a > 0:
            m = look + int(np.argmin(ae[look:a]))
            if ae[m] < thr - P["ext_hyst"] and ae[peak] - ae[m] >= P["ext_rise_min"]:
                trough = m
        if trough is not None:
            level = ae[trough] + P["onset_frac"] * (ae[peak] - ae[trough])
            f = trough
            while f < a and ae[f] < level:
                f += 1
            start, amp, from0 = int(f), float(ae[peak] - ae[trough]), False
        else:
            start, amp, from0 = int(a), float(ae[peak] - ae[max(0, a - 1)]), (a == 0)
        ang = sg["ang"][a:seg_hi]
        ang_med = float(np.median(np.abs(((ang + 180) % 360) - 180)))
        wh = float(np.median(sg["wy"][a:seg_hi]))     # altura de la muneca respecto a la cadera (negativo = arriba)
        # 'punta amenazando el blanco' (aprox.): antebrazo no muy inclinado hacia el suelo o muneca claramente alta
        threat = (ang_med <= P["fore_ang_max_deg"]) or (wh <= -P["wrist_high_thr"])
        episodes.append({"since": int(a), "end": int(b), "peak": int(peak), "start": start, "trough": trough, "amp": amp,
                         "from_window_start": from0, "ang_med": ang_med, "wrist_h_med": wh, "threat": bool(threat),
                         "v_max": float(np.max(aev[start:max(start + 1, peak + 1)]))})
    ev["episodes"] = episodes
    good = [e for e in episodes if e["threat"]]
    if good:                                          # el PRIMER episodio amenazante de la frase es el ataque; los demas, remises
        e = good[0]
        ev.update({"ext_start": e["start"], "ext_since": e["since"], "ext_end": e["end"], "ext_peak": e["peak"], "ext_trough": e["trough"],
                   "ext_amp": e["amp"], "ext_from_window_start": e["from_window_start"], "ext_v_max": e["v_max"],
                   "fore_ang_med": e["ang_med"], "wrist_h_med": e["wrist_h_med"], "threat": True})
        ev["ext_retracted"] = e["end"] < end - n_tol
        later = [x for x in good[1:] if x["start"] > e["end"]]
        if later:
            ev["remise_start"] = later[0]["start"]
    elif episodes:                                    # brazo extendido pero sin amenazar el blanco: no es un ataque (t.83.2a)
        e = episodes[0]
        ev["ext_nothreat"] = e["start"]; ev["fore_ang_med"] = e["ang_med"]; ev["wrist_h_med"] = e["wrist_h_med"]

    # ---- 5) correccion del ataque (t.83.2a): extension antes del inicio del fondo -----------------------------
    ev["bent_arm_lunge"] = None
    if ev["lunge_start"] is not None:
        ev["bent_arm_lunge"] = True if ev["ext_start"] is None else (ev["ext_start"] > ev["lunge_start"] + int(round(P["bent_tol_s"] * fps)))
    # ---- 6) preparacion: avance con el brazo doblado (t.83.2d) ------------------------------------------------
    ev["preparation"] = False
    if ev["adv_start"] is not None:
        stop = min(ev["ext_start"] if ev["ext_start"] is not None else ev["adv_end"], ev["adv_end"])
        if stop > ev["adv_start"]:
            ev["preparation"] = bool(ext[ev["adv_start"]:stop].mean() < 0.5)
    # ---- 7) inicio de la accion ofensiva para la prioridad ----------------------------------------------------
    #  en florete la extension define el ataque (t.83.2a/d); sin extension amenazante, un fondo con brazo doblado
    #  es una accion ofensiva incorrecta (preparacion) y, en ultimo termino, el avance.
    if ev["ext_start"] is not None:
        ev["t_init"], ev["init_kind"] = ev["ext_start"], "extension"
    elif ev["lunge_start"] is not None:
        ev["t_init"], ev["init_kind"] = ev["lunge_start"], "fondo con brazo doblado"
    elif ev["adv_start"] is not None:
        ev["t_init"], ev["init_kind"] = ev["adv_start"], "avance con brazo doblado"
    else:
        ev["t_init"], ev["init_kind"] = None, None
    ev["has_phrase"] = ev["ext_start"] is not None or ev["lunge_start"] is not None
    return ev


# --------------------------------------------------------------------------------------------------------------
# Detectores que dependen del rival: contactos, parada/respuesta, punta en linea
# --------------------------------------------------------------------------------------------------------------
def contact_peaks(S: dict, end: int, P: dict = PARAMS) -> list[int]:
    cp = S["cp"]; fps = S["fps"]
    last = min(len(cp) - 1, end + int(round(0.1 * fps)))
    thr = max(P["contact_abs"], P["contact_rel"] * float(np.median(cp[:last + 1])))
    return [i for i in local_maxima(cp, 0, last) if cp[i] >= thr]


def detect_parry(S: dict, side: str, ev_self: dict, ev_att: dict, f_from: int, f_to: int, contacts: list[int], P: dict = PARAMS) -> dict | None:
    """Parada de `side` (defensor) frente al atacante `ev_att` en [f_from, f_to]: un pico de CONTACTO de hojas con
    algun indicio de que el hierro del atacante ha sido desviado o de que el defensor ha movido la mano:
      (a) |wrist_vy| del defensor tiene un pico >= max(parry_vy_abs, parry_vy_rel*mediana) a <= parry_contact_s del contacto, o
      (b) arm_ext del atacante cae >= parry_att_drop en los 0.2 s posteriores al contacto, o
      (c) |wrist_vy| del atacante tiene un latigazo >= parry_att_vy junto al contacto.
    Ademas el defensor NO debe estar ya extendido antes del contacto (si lo esta, el contacto es del atacante sobre
    su hierro: batimiento / toma de hierro, no una parada)."""
    fps = S["fps"]; sg = S[side]; sa = S[ev_att["side"]]
    wv = sg["wvy_abs"]; T = len(wv)
    f_from = max(1, f_from); f_to = min(T - 2, f_to)
    if f_to <= f_from:
        return None
    thr_def = max(P["parry_vy_abs"], P["parry_vy_rel"] * float(np.median(wv[:f_to + 1])))
    win = int(round(P["parry_contact_s"] * fps)); post = int(round(0.2 * fps))
    ext_def = ev_self["extended"]
    best = None
    for c in contacts:
        if c < f_from or c > f_to:
            continue
        if ext_def[max(0, c - 2):c + 1].all():
            continue                                       # defensor ya extendido: contacto sobre SU hierro, no parada
        lo, hi = max(0, c - win), min(T - 1, c + win)
        d_peak = float(wv[lo:hi + 1].max())
        a_drop = float(sa["ae"][max(0, c - 3):c + 1].max() - sa["ae"][c:min(T, c + post + 1)].min())
        a_vy = float(sa["wvy_abs"][lo:hi + 1].max())
        cues = []
        if d_peak >= thr_def:
            cues.append("mano del defensor")
        if a_drop >= P["parry_att_drop"]:
            cues.append("hierro del atacante desviado")
        if a_vy >= P["parry_att_vy"]:
            cues.append("latigazo en la muneca del atacante")
        if len(cues) < P["parry_min_cues"]:
            continue
        score = len(cues) + d_peak / 10 + a_drop
        if best is None or score > best["score"]:
            best = {"frame": int(c), "contact": int(c), "strength": d_peak, "att_drop": a_drop, "cues": cues, "score": score}
    return best


def detect_riposte(S: dict, side: str, parry_f: int, ev_self: dict, P: dict = PARAMS) -> dict | None:
    fps = S["fps"]; ae, aev = S[side]["ae"], S[side]["aev"]
    hi = min(len(ae) - 1, parry_f + int(round(P["riposte_max_s"] * fps)))
    for e in ev_self.get("episodes", []):              # una extension (episodio) que arranca justo tras la parada
        if parry_f - tol_frames(P, fps) <= e["start"] <= hi:
            return {"start": int(e["start"]), "delay_s": (e["start"] - parry_f) / fps, "kind": "extension"}
    seg = ae[parry_f:hi + 1]
    if len(seg) > 2 and (seg.max() - ae[parry_f]) >= P["riposte_rise_min"] and aev[parry_f:hi + 1].max() >= P["ext_v_min"]:
        st = parry_f + int(np.argmax(aev[parry_f:hi + 1] >= P["ext_v_min"]))
        return {"start": int(st), "delay_s": (st - parry_f) / fps, "kind": "re-extension"}
    return None


def detect_line(ev: dict, f_opp_init: int | None, end: int, fps: float, P: dict = PARAMS) -> dict | None:
    """Punta en linea de `ev` frente a un rival que inicia en f_opp_init: brazo extendido (y amenazante) de forma
    sostenida (caidas <= line_dip_frames) desde >= line_min_s antes de f_opp_init, mantenido al menos hasta ese
    instante (idealmente hasta el tocado)."""
    if f_opp_init is None or ev.get("ext_since") is None or not ev.get("threat"):
        return None
    need = int(round(P["line_min_s"] * fps))
    since, until = ev["ext_since"], ev["ext_end"]          # episodio de extension AMENAZANTE (con histeresis)
    if until < f_opp_init:                                  # el brazo ya no estaba extendido cuando el rival inicia
        return None
    if since > f_opp_init - need and not (since == 0 and f_opp_init >= need // 2):
        return None                                         # no llevaba >= line_min_s extendido (o casi toda la ventana)
    ext = ev["extended"]
    return {"since": int(since), "held_to_hit": bool(ext[f_opp_init:end + 1].mean() >= 0.8), "from_window_start": since == 0}


def hit_frames(S: dict, end: int, meta: dict | None) -> dict:
    """Frame del tocado de cada lado a partir de los canales de luz de X (transicion 0->1 cerca del tocado) o, si
    faltan, de dt_ms / touch_lights de los metadatos. Devuelve {'L','R','n_lights','dt_ms'} (dt>0: izquierda antes)."""
    fps = S["fps"]; T = S["T"]
    out = {"L": None, "R": None}
    for side, key in (("L", "light_red_L"), ("R", "light_green_R")):
        ch = S["lights"].get(key)
        if ch is None:
            continue
        lo = max(1, end - int(round(0.15 * fps)))
        ons = [t for t in range(lo, T) if ch[t] > 0.5 and ch[t - 1] <= 0.5]
        if ons:
            out[side] = int(ons[0])
        elif ch[max(0, end - 1):end + 2].max() > 0.5 and ch[:max(1, lo)].max() <= 0.5:
            out[side] = int(end)
    n = sum(v is not None for v in out.values())
    dt_ms = 1000.0 * (out["R"] - out["L"]) / fps if (out["L"] is not None and out["R"] is not None) else None
    if meta:
        nl = meta.get("n_valid_lights")
        if nl is not None and not (isinstance(nl, float) and math.isnan(nl)):
            n = int(nl)
        d = meta.get("dt_ms")
        if d is not None and not (isinstance(d, float) and math.isnan(d)):
            dt_ms = float(d)
            if out["L"] is None or out["R"] is None:
                first = "L" if dt_ms > 0 else "R"
                out[first] = end; out["R" if first == "L" else "L"] = end + int(round(abs(dt_ms) / 1000 * fps))
        tl = meta.get("touch_lights")
        if isinstance(tl, str):
            try:
                tl = eval(tl, {"None": None})
            except Exception:
                tl = None
        if isinstance(tl, dict) and n == 1:
            side = "L" if tl.get("red_L") is not None else ("R" if tl.get("green_R") is not None else None)
            if side:
                out = {"L": end if side == "L" else None, "R": end if side == "R" else None}
    out["n_lights"] = n; out["dt_ms"] = dt_ms
    return out


# --------------------------------------------------------------------------------------------------------------
# Descripcion de la frase por tirador (tokens de accion)
# --------------------------------------------------------------------------------------------------------------
def describe_fencer(ev: dict, end: int, fps: float) -> tuple[str, list[str]]:
    s = SIDE_ES[ev["side"]]
    parts, tokens = [], []
    if ev.get("ret_start") is not None and (ev.get("adv_start") is None or ev["ret_start"] < ev["adv_start"]):
        parts.append(f"retrocede ({fmt_t(ev['ret_start'], end, fps)})"); tokens.append("retroceso")
    if ev.get("adv_start") is not None:
        if ev.get("preparation"):
            parts.append(f"avanza con el brazo doblado desde {fmt_t(ev['adv_start'], end, fps)} (preparacion, t.83.2d)")
            tokens += ["avance", "preparacion"]
        else:
            parts.append(f"avanza desde {fmt_t(ev['adv_start'], end, fps)}"); tokens.append("avance")
        if ev.get("legs_cross"):
            parts.append("con pasos cruzados (t.84.3)"); tokens.append("pasos_cruzados")
    if ev.get("ext_start") is not None:
        if ev.get("ext_from_window_start"):
            parts.append("brazo ya extendido desde el inicio de la ventana")
        else:
            parts.append(f"extiende el brazo en {fmt_t(ev['ext_start'], end, fps)}")
        tokens.append("extension")
        if ev.get("ext_retracted"):
            parts.append(f"(el brazo se dobla/desvia en {fmt_t(ev['ext_end'], end, fps)})"); tokens.append("retraccion")
        if ev.get("remise_start") is not None:
            parts.append(f"vuelve a extender en {fmt_t(ev['remise_start'], end, fps)} (remise/redoblamiento)"); tokens.append("remise")
    elif ev.get("ext_nothreat") is not None:
        parts.append(f"extiende el brazo ({fmt_t(ev['ext_nothreat'], end, fps)}) pero sin amenazar el blanco (antebrazo a {ev['fore_ang_med']:.0f} deg, muneca {-ev['wrist_h_med']:+.2f} torsos sobre la cadera)")
        tokens.append("extension_sin_amenaza")
    if ev.get("lunge_start") is not None:
        kind = ev.get("lunge_kind") or "fondo"
        parts.append(f"{kind} en {fmt_t(ev['lunge_start'], end, fps)}"); tokens.append(kind)
        if ev.get("bent_arm_lunge"):
            parts.append("iniciado con el brazo doblado (t.83.2a incumplido)"); tokens.append("brazo_doblado")
        elif ev.get("ext_start") is not None:
            tokens.append("ataque_correcto")
    if ev.get("parry"):
        parts.append(f"parada en {fmt_t(ev['parry']['frame'], end, fps)}"); tokens.append("parada")
        if ev.get("riposte"):
            parts.append(f"y respuesta en {fmt_t(ev['riposte']['start'], end, fps)}"); tokens.append("respuesta")
    if not parts:
        parts.append("sin accion ofensiva detectada"); tokens.append("sin_accion")
    return f"la {s} " + ", ".join(parts), tokens


# --------------------------------------------------------------------------------------------------------------
# Juicio de la frase (dos tocados) segun t.82-t.89
# --------------------------------------------------------------------------------------------------------------
def judge_phrase(ev: dict, S: dict, hits: dict, contacts: list[int], end: int, fps: float, P: dict = PARAMS) -> dict:
    tol = tol_frames(P, fps)
    evL, evR = ev["L"], ev["R"]
    articles: list[str] = []; parts: list[str] = []; pen = 0
    tokens = {"L": [], "R": []}
    tt = lambda f: fmt_t(f, end, fps)

    if not evL["has_phrase"] and not evR["has_phrase"]:
        return {"winner": None, "articles": ["t.89.6"], "pen": 3, "tokens": tokens,
                "parts": ["no se aprecia frase de armas (ningun fondo ni extension que amenace el blanco): el arbitro no puede juzgar y repondria en guardia (t.89.6); posible ventana sin accion (p.ej. prueba de armas)"]}
    tiL, tiR = evL["t_init"], evR["t_init"]
    if tiL is None and tiR is None:
        return {"winner": None, "articles": ["t.89.6"], "pen": 3, "tokens": tokens, "parts": ["no se detecta accion ofensiva de ninguno (t.89.6)"]}
    if tiL is None:
        I, O = "R", "L"
    elif tiR is None:
        I, O = "L", "R"
    else:
        I, O = ("L", "R") if tiL <= tiR else ("R", "L")
    eI, eO = ev[I], ev[O]
    margin = None if (tiL is None or tiR is None) else abs(tiL - tiR)
    winner = None

    # ---- accion de quien inicia (I) ----------------------------------------------------------------------------
    I_ext = eI["ext_start"] is not None
    I_correct = I_ext and (eI["lunge_start"] is None or not eI["bent_arm_lunge"])
    f_opp_init = min([x for x in (eO["adv_start"], eO["lunge_start"], eO["ext_start"]) if x is not None], default=None)
    line = detect_line(eI, f_opp_init, end, fps, P) if I_ext else None
    if line and eI["lunge_start"] is not None and f_opp_init is not None and eI["lunge_start"] <= f_opp_init:
        line = None                                    # I se lanza antes de que O haga nada: es un ataque, no una linea
    O_adv_bent_at_I = False
    if I_ext:
        f = eI["ext_start"]
        o_moving = (eO["adv_start"] is not None and eO["adv_start"] <= f <= (eO["adv_end"] if eO["adv_end"] is not None else f)) or \
                   (eO["lunge_start"] is not None and eO["lunge_start"] <= f)
        O_adv_bent_at_I = bool(o_moving and S[O]["ae"][f] < eO["ext_thr"] - 0.1)

    if line:
        since = "desde el inicio de la ventana" if line["from_window_start"] else f"desde {tt(line['since'])}"
        parts.append(f"punta en linea de la {SIDE_ES[I]} (brazo extendido y amenazante {since}, >= {P['line_min_s']:.1f} s antes de que la {SIDE_ES[O]} inicie en {tt(f_opp_init)}; t.84.1)")
        articles.append("t.84.1"); I_kind = "linea"; tokens[I].append("linea")
    elif I_ext and eI["forward"]:
        if I_correct:
            if eI["lunge_start"] is not None:
                if eI["ext_start"] <= eI["lunge_start"]:
                    rel = f"antes del {eI['lunge_kind']} {tt(eI['lunge_start'])}"
                else:
                    rel = f"junto con el {eI['lunge_kind']} {tt(eI['lunge_start'])} ({(eI['ext_start'] - eI['lunge_start']) / fps * 1000:.0f} ms despues, dentro de la tolerancia de {P['bent_tol_s'] * 1000:.0f} ms)"
                parts.append(f"ataque correcto de la {SIDE_ES[I]} (extension {tt(eI['ext_start'])} {rel}; t.83.2a)")
                articles.append("t.83.2a")
            else:
                parts.append(f"ataque de la {SIDE_ES[I]} en marcha (extension {tt(eI['ext_start'])} durante el avance; t.83.2c)")
                articles.append("t.83.2c")
            I_kind = "ataque"; tokens[I].append("ataque")
        else:
            parts.append(f"la {SIDE_ES[I]} inicia el {eI['lunge_kind']} {tt(eI['lunge_start'])} con el brazo doblado y solo extiende en {tt(eI['ext_start'])}: preparacion hasta la extension (t.83.2d)")
            articles.append("t.83.2d"); I_kind = "ataque_brazo_doblado"; tokens[I].append("ataque_brazo_doblado"); pen += 1
    elif I_ext:                                        # extiende primero sin desplazarse hacia delante
        if O_adv_bent_at_I:
            parts.append(f"la {SIDE_ES[O]} avanza con el brazo doblado (preparacion) y la {SIDE_ES[I]} extiende en {tt(eI['ext_start'])} sobre esa preparacion (t.83.2d)")
            articles.append("t.83.2d"); I_kind = "ataque_en_preparacion"; tokens[I].append("ataque_en_preparacion")
        else:
            parts.append(f"la {SIDE_ES[I]} extiende primero ({tt(eI['ext_start'])}) sin desplazarse hacia delante")
            I_kind = "extension_primero"; tokens[I].append("extension_primero"); pen += 1
    else:                                              # I sin extension amenazante
        parts.append(f"la {SIDE_ES[I]} inicia primero ({eI['init_kind']} {tt(eI['t_init'])}) sin extension amenazante del brazo: preparacion (t.83.2d)")
        articles.append("t.83.2d"); I_kind = "preparacion_sin_extension"; tokens[I].append("preparacion"); pen += 1

    # ---- respuesta del otro (O) ------------------------------------------------------------------------------
    parry, riposte = eO.get("parry"), eO.get("riposte")
    O_ext_after = eO["ext_start"] is not None and eO["ext_start"] > (eI["t_init"] or 0) + tol
    simultaneous = margin is not None and margin <= tol and eI["ext_start"] is not None and eO["ext_start"] is not None
    O_correct = eO["lunge_start"] is None or not eO["bent_arm_lunge"]

    if parry and riposte:
        parts.append(f"parada de la {SIDE_ES[O]} en {tt(parry['frame'])} (contacto de hojas {tt(parry['contact'])}) y respuesta inmediata ({tt(riposte['start'])}, {riposte['delay_s'] * 1000:.0f} ms despues; t.86)")
        articles.append("t.86"); winner = O; tokens[O] += ["parada", "respuesta"]
    elif parry and not riposte:
        parts.append(f"parada de la {SIDE_ES[O]} en {tt(parry['frame'])} sin respuesta inmediata: la {SIDE_ES[I]} renueva el ataque y conserva la razon (t.89.4c)")
        articles.append("t.89.4c"); winner = I; tokens[O] += ["parada", "pausa"]; tokens[I].append("remise"); pen += 1
    elif simultaneous:
        if eI["forward"] and eO["forward"] and I_correct and O_correct:
            parts.append(f"ambos extienden y atacan a la vez ({tt(eI['ext_start'])} vs {tt(eO['ext_start'])}, diferencia <= {tol} frames): accion simultanea, se anulan (t.89.2)")
            articles.append("t.89.2"); winner = "SIM"; tokens["L"].append("simultaneo"); tokens["R"].append("simultaneo")
        elif eI["forward"] and eO["forward"] and I_correct != O_correct:
            w = I if I_correct else O
            parts.append(f"extensiones casi simultaneas, pero solo la {SIDE_ES[w]} ejecuta el ataque correctamente (brazo antes del fondo, t.83.2a) frente a un fondo con brazo doblado (t.83.2d)")
            articles += ["t.83.2a", "t.83.2d"]; winner = w; pen += 1
        elif eI["forward"] != eO["forward"]:
            w = I if eI["forward"] else O; l = O if w == I else I
            parts.append(f"extensiones casi simultaneas: ataca la {SIDE_ES[w]} (se desplaza hacia delante) y la {SIDE_ES[l]} contraataca sin tiempo de esgrima (t.89.4a)")
            articles.append("t.89.4a"); winner = w; tokens[l].append("contraataque"); pen += 1
        else:
            parts.append("extensiones casi simultaneas sin desplazamiento claro de ninguno: imposible de juzgar (t.89.6)")
            articles.append("t.89.6"); winner = None
    elif I_kind == "linea":
        # desvio de la hoja en linea: contacto de hojas tras el inicio de O con caida clara de arm_ext del que esta en linea
        aeI = S[I]["ae"]; post = int(round(0.2 * fps))
        deflect = [c for c in contacts if f_opp_init <= c <= end - 1 and (aeI[max(0, c - 3):c + 1].max() - aeI[c:c + post + 1].min()) >= P["parry_att_drop"]]
        touch_only = [c for c in contacts if f_opp_init <= c <= end - 1 and c not in deflect]
        if deflect:
            parts.append(f"la {SIDE_ES[O]} ataca ({tt(eO['t_init'])}) y hay contacto de hojas en {tt(deflect[0])} tras el cual el brazo en linea se desvia: se considera que desvia la hoja (t.84.1) -> prioridad del ataque de la {SIDE_ES[O]}")
            articles.append("t.84.1"); winner = O; tokens[O] += ["ataque_sobre_linea", "batimiento"]; pen += 2
        else:
            parts.append(f"la {SIDE_ES[O]} ataca ({tt(eO['t_init'])}) sobre la linea sin que se aprecie que desvie la hoja: tocado de la linea (t.89.5a)")
            if touch_only:
                parts.append(f"(hay contacto de hojas en {tt(touch_only[0])} sin desvio apreciable: 'un simple contacto no basta', t.84.1)"); pen += 1
            articles.append("t.89.5a"); winner = I; tokens[O].append("ataque_sobre_linea"); pen += 1
    elif O_ext_after:
        if I_kind in ("ataque", "ataque_brazo_doblado", "extension_primero"):
            parts.append(f"contraataque de la {SIDE_ES[O]} (extiende en {tt(eO['ext_start'])}, despues de iniciarse el ataque) sin tiempo de esgrima -dos luces- (t.88, t.89.4a)")
            articles += ["t.88", "t.89.4a"]; winner = I; tokens[O].append("contraataque")
            if I_kind == "ataque_brazo_doblado":
                parts.append(f"(la extension de la {SIDE_ES[I]}, aunque tardia, precede a la de la {SIDE_ES[O]})")
        elif I_kind == "ataque_en_preparacion":
            parts.append(f"la extension posterior de la {SIDE_ES[O]} ({tt(eO['ext_start'])}) llega tras el ataque en preparacion (t.83.2d, t.84.3)")
            articles.append("t.84.3"); winner = I
        else:   # I inicio sin extension (fondo/avance con brazo doblado) y O extiende despues
            parts.append(f"la {SIDE_ES[O]} extiende ({tt(eO['ext_start'])}) sobre una accion de la {SIDE_ES[I]} sin extension: ataque simple sobre preparacion, prioridad {SIDE_ES[O]} (t.83.2d, t.84.3)")
            articles += ["t.83.2d", "t.84.3"]; winner = O; tokens[O].append("ataque_en_preparacion")
    elif eO["ext_start"] is None:
        if I_kind == "preparacion_sin_extension":
            parts.append(f"ninguno extiende el brazo de forma detectable; inicia antes la {SIDE_ES[I]} ({tt(eI['t_init'])} vs {tt(eO['t_init'])})")
            winner = I; pen += 2
        else:
            parts.append(f"la {SIDE_ES[O]} no extiende el brazo de forma amenazante (toca con el brazo doblado / remise): prioridad del ataque de la {SIDE_ES[I]}")
            winner = I; tokens[O].append("sin_extension")
    else:   # O extiende antes o a la vez que el inicio de I, pero I inicio (fondo/avance) sin extension
        parts.append(f"la {SIDE_ES[O]} extiende ({tt(eO['ext_start'])}) antes de que la {SIDE_ES[I]} extienda: la accion de la {SIDE_ES[I]} es preparacion (t.83.2d) -> prioridad {SIDE_ES[O]}")
        articles.append("t.83.2d"); winner = O; tokens[O].append("ataque_en_preparacion")

    # ---- confianza ----------------------------------------------------------------------------------------------
    if margin is not None and margin <= 2 * tol and winner not in ("SIM", None):
        pen += 1
    if winner in ("L", "R") and (ev[winner].get("ext_retracted") or not ev[winner].get("ext_at_hit", False)):
        pen += 1
    return {"winner": winner, "I": I, "O": O, "articles": articles, "parts": parts, "pen": pen, "tokens": tokens, "margin": margin}


# --------------------------------------------------------------------------------------------------------------
# Arbitro
# --------------------------------------------------------------------------------------------------------------
def referee(X: np.ndarray, names: list[str], fps: float, meta: dict | None = None, P: dict = PARAMS, end_frame=None, touch_frame=None) -> dict:
    """Arbitro por reglas. `meta` (opcional): n_valid_lights, dt_ms, touch_lights, coverage_L/R (del index.csv)."""
    T = X.shape[0]
    meta = {} if meta is None else dict(meta)
    timing = _resolve_timing(T, fps, meta, end_frame, touch_frame)
    end = timing["end"]
    if end < 3:
        return {"decision": "indeterminado", "confidence": "baja", "explanation": "ventana demasiado corta", "events": {}, "tokens": {}, "articles": [], **timing}
    S = clean_signals(X, names, fps, P, meta=meta)
    ev = {"L": detect_fencer(S, "L", end, P), "R": detect_fencer(S, "R", end, P)}
    hits = hit_frames(S, end, meta)
    contacts = contact_peaks(S, end, P)
    # parada / respuesta de cada lado frente al inicio del rival
    for s, o in (("L", "R"), ("R", "L")):
        ev[s]["parry"] = ev[s]["riposte"] = None
        if ev[o]["t_init"] is not None:
            f_hit = hits[s] if hits.get(s) is not None else end
            # la parada que decide la frase debe estar en la ventana [t_init rival, tocado del defensor - 0.15 s] y no
            # mas de parry_max_before_hit_s antes de ese tocado (una parada mas antigua pertenece a un intercambio previo)
            f_from = max(ev[o]["t_init"] - tol_frames(P, fps), int(f_hit - round(P["parry_max_before_hit_s"] * fps)))
            p = detect_parry(S, s, ev[s], ev[o], f_from, int(f_hit - round(P["parry_min_before_hit_s"] * fps)), contacts, P)
            if p:
                rip = detect_riposte(S, s, p["frame"], ev[s], P)
                if rip is None and hits.get(s) is not None and 0 < hits[s] - p["frame"] <= int(round(P["riposte_hit_max_s"] * fps)):
                    # el propio tocado del defensor llega justo tras la parada: ese tocado ES la respuesta (aunque la
                    # extension no sea visible en la pose)
                    rip = {"start": int(p["frame"] + 1), "delay_s": (hits[s] - p["frame"]) / fps, "kind": "tocado tras la parada"}
                ev[s]["parry"] = p; ev[s]["riposte"] = rip
    notes: list[str] = []; pen = 0
    close = bool(S["dist"][max(0, end - 2):end + 1].min() < P["close_dist"])
    if close:
        notes.append("distancia muy corta al tocar (cuerpo a cuerpo): poses poco fiables"); pen += 2
    if meta:
        for s in ("L", "R"):
            c = meta.get(f"coverage_{s}")
            if c is not None and not (isinstance(c, float) and math.isnan(c)) and float(c) < P["min_coverage"]:
                notes.append(f"cobertura de pose baja para la {SIDE_ES[s]} ({float(c):.2f})"); pen += 1
    descL, tokL = describe_fencer(ev["L"], end, fps); descR, tokR = describe_fencer(ev["R"], end, fps)
    phrase = judge_phrase(ev, S, hits, contacts, end, fps, P)
    tokens = {"L": tokL + [t for t in phrase["tokens"]["L"] if t not in tokL], "R": tokR + [t for t in phrase["tokens"]["R"] if t not in tokR]}
    w = phrase["winner"]
    prio = "simultaneo" if w == "SIM" else ("indeterminado" if w is None else DECISION_OF[w])
    pen_total = pen + phrase["pen"]
    conf_phrase = "alta" if pen_total == 0 else ("media" if pen_total <= 2 else "baja")
    dt_txt = ""
    if hits.get("dt_ms") is not None and hits["n_lights"] == 2:
        first = "izquierda" if hits["dt_ms"] > 0 else "derecha"
        dt_txt = f" (la {first} toco {abs(hits['dt_ms']):.0f} ms antes; dos luces = sin tiempo de esgrima entre ambos tocados)"
    res_txt = {"simultaneo": "accion simultanea, no hay tocado", "indeterminado": "indeterminado"}.get(prio, f"tocado {SIDE_ES.get(w, '')}")
    phrase_txt = "; ".join(phrase["parts"]) + f" -> {res_txt}"

    if hits["n_lights"] == 1:
        side = "L" if hits["L"] is not None else "R"
        lamp = "roja" if side == "L" else "verde"
        expl = (f"una sola luz valida ({lamp}): decide el aparato -> tocado {SIDE_ES[side]}. "
                f"Analisis de la frase (solo explicativo; prioridad estimada: {prio}): {phrase_txt}. Frase: {descL}; {descR}.")
        decision, conf = DECISION_OF[side], "alta"
        if notes:
            expl += f" Notas: {'; '.join(notes)}."
    else:
        decision, conf = prio, (conf_phrase if prio in ("left", "right") else ("media" if prio == "simultaneo" and pen_total <= 1 else "baja"))
        expl = phrase_txt + dt_txt + "." + (f" Notas: {'; '.join(notes)}." if notes else "")
    result = {"decision": decision, "confidence": conf, "explanation": expl, "articles": sorted(set(phrase["articles"])) + (["aparato (1 luz)"] if hits["n_lights"] == 1 else []),
            "priority_decision": prio, "priority_confidence": conf_phrase, "initiator": phrase.get("I"),
            "events": _events_out(ev, hits, contacts, end, fps), "tokens": tokens, "notes": notes, **timing,
            "phrase": {"L": descL, "R": descR}, "n_lights": hits["n_lights"]}
    result["segment_id"] = np.asarray(meta["segment_id"]).tolist() if meta.get("segment_id") is not None else None
    result["supported"] = np.asarray(meta["supported"]).tolist() if meta.get("supported") is not None else None
    return _referee_measurements(result, meta, end)


def _events_out(ev: dict, hits: dict, contacts: list[int], end: int, fps: float) -> dict:
    keep = ("adv_start", "adv_end", "ret_start", "lunge_start", "lunge_peak", "lunge_v", "lunge_kind", "legs_cross", "ext_thr", "ae_hi",
            "ext_start", "ext_since", "ext_end", "ext_peak", "ext_trough", "ext_amp", "ext_at_hit", "ext_retracted", "ext_v_max", "threat",
            "fore_ang_med", "wrist_h_med", "ext_nothreat", "remise_start", "bent_arm_lunge", "preparation", "forward", "t_init", "init_kind",
            "parry", "riposte", "foot_peak", "has_phrase")
    out = {}
    for s in ("L", "R"):
        d = {k: ev[s].get(k) for k in keep}
        d["times_s"] = {k: round((ev[s][k] - end) / fps, 3) for k in ("adv_start", "lunge_start", "ext_start", "ext_since", "t_init") if ev[s].get(k) is not None}
        out[s] = d
    out["hits"] = hits; out["contacts"] = contacts; out["end"] = end
    return out


# --------------------------------------------------------------------------------------------------------------
# Figuras
# --------------------------------------------------------------------------------------------------------------
def plot_clip(X: np.ndarray, names: list[str], fps: float, res: dict, title: str, path: str, P: dict = PARAMS):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import textwrap
    S = clean_signals(X, names, fps, P)
    end = res["end"]; T = X.shape[0]
    t = (np.arange(T) - end) / fps
    fig, axs = plt.subplots(5, 1, figsize=(12, 13.5), sharex=True)
    cols = {"L": "tab:red", "R": "tab:green"}
    idx = {n: i for i, n in enumerate(names)}
    for s in ("L", "R"):
        e = res["events"][s]; c = cols[s]
        axs[0].plot(t, X[:, idx[f"{s}_arm_ext"]], c, alpha=.25, lw=1)
        axs[0].plot(t, S[s]["ae"], c, lw=1.8, label=f"{s} arm_ext (limpio)")
        axs[0].axhline(e["ext_thr"], color=c, ls=":", lw=.8)
        axs[1].plot(t, X[:, idx[f"{s}_hip_vx"]], c, alpha=.25, lw=1)
        axs[1].plot(t, S[s]["hv"], c, lw=1.8, label=f"{s} hip_vx")
        axs[2].plot(t, S[s]["fv"], c, lw=1.2, label=f"{s} front_ank_vx")
        axs[3].plot(t, X[:, idx[f"{s}_wrist_vy"]], c, alpha=.25, lw=1)
        axs[3].plot(t, S[s]["wvy_abs"], c, lw=1.5, label=f"{s} |wrist_vy| (limpio)")
        for key, mk, lab, ax, sig in (("adv_start", "^", "inicio avance", axs[1], S[s]["hv"]), ("ext_start", "o", "inicio extension", axs[0], S[s]["ae"]),
                                      ("ext_nothreat", "x", "extension sin amenaza", axs[0], S[s]["ae"]), ("lunge_start", "s", "inicio fondo/flecha", axs[1], S[s]["hv"])):
            f = e.get(key)
            if f is not None:
                ax.plot(t[f], sig[f], mk, color=c, ms=10, mec="k", label=f"{s} {lab}")
        if e.get("parry"):
            p = e["parry"]["frame"]; axs[3].plot(t[p], S[s]["wvy_abs"][p], "P", color=c, ms=12, mec="k", label=f"{s} parada")
        if e.get("riposte"):
            r = e["riposte"]["start"]; axs[0].plot(t[r], S[s]["ae"][r], "*", color=c, ms=14, mec="k", label=f"{s} respuesta")
    axs[4].plot(t, X[:, idx["contact_proxy"]], "k", alpha=.25, lw=1, label="contact_proxy (crudo)")
    axs[4].plot(t, S["cp"], "k", lw=1.5, label="contacto (limpio)")
    for cf in res["events"]["contacts"]:
        axs[4].plot(t[cf], S["cp"][cf], "v", color="tab:orange", ms=9, mec="k")
    axs[4].plot(t, 200 * S["dist"], "tab:purple", lw=1, label="200*dist (caderas)")
    for k in ("L", "R"):
        f = res["events"]["hits"].get(k)
        if f is not None and f < T:
            for a in axs:
                a.axvline(t[f], color=cols[k], ls="--", lw=1)
    for a in axs:
        a.axvline(0, color="k", ls="--", lw=.8); a.grid(alpha=.3); a.legend(fontsize=7, loc="upper left", ncol=3)
    axs[0].set_ylabel("arm_ext (torsos)"); axs[1].set_ylabel("hip_vx (img/s)"); axs[2].set_ylabel("pie delantero (torsos/s)")
    axs[3].set_ylabel("|wrist_vy| (torsos/s)"); axs[4].set_ylabel("contacto de hojas"); axs[-1].set_xlabel("t (s) respecto al tocado (0 = primera luz; lineas discontinuas = luces roja/verde)")
    axs[0].set_title(title, fontsize=10)
    fig.text(0.01, 0.005, "\n".join(textwrap.wrap(res["explanation"], 175)[:5]), fontsize=7.5, va="bottom")
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(path, dpi=90); plt.close(fig)


# --------------------------------------------------------------------------------------------------------------
# Carga de muestras (independiente de dataset.to_features, cuya firma cambia; solo usa features.pair_features)
# --------------------------------------------------------------------------------------------------------------
def load_sample(npz_path: str) -> dict:
    from . import dataset as D
    return D.load_sample(npz_path)


def _load_sample_legacy(npz_path: str) -> dict:
    d = np.load(npz_path, allow_pickle=False)
    meta = json.loads(d["meta_json"].item())
    n = len(d["lights"])
    return {"poses": d["poses"].astype(np.float32), "lights": d["lights"].astype(np.float32),
            "pan": (d["pan"].astype(np.float32) if "pan" in d.files else np.zeros(n, np.float32)),
            "dup": (d["dup"].astype(bool) if "dup" in d.files else np.zeros(n, bool)), "meta": meta}


def sample_features(sample: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """X (T, F), valid, names para el arbitro por reglas: usa dataset.prepare (paneo, duplicados con base de tiempos
    real, remuestreo a 30 fps) y features.pair_features SIN el bloque de contexto (las reglas leen los bits light_*)."""
    from . import dataset as D, sample_time as ST
    data = D.to_feature_data(sample, context=False)
    X = np.where(data["feature_mask"], data["X"], np.nan).astype(np.float32)
    lights = D.prepare(sample)[1]
    observed_lights = ST.time_reliability(sample)["light_observed"]
    X[:, -4:] = np.where(observed_lights, lights, np.nan)
    return X, data["valid"], data["names"]


# --------------------------------------------------------------------------------------------------------------
# Evaluacion sobre un index.csv
# --------------------------------------------------------------------------------------------------------------
def run_index(index_csv: str, npz_dir: str, P: dict = PARAMS, with_baseline: bool = True) -> list[dict]:
    import pandas as pd
    from . import heuristics as H
    df = pd.read_csv(index_csv)
    df = df[df["status"].isin(["ok", "cached"])].copy()
    rows = []
    for _, r in df.iterrows():
        cid = r["clip_id"]; p = os.path.join(npz_dir, f"{cid}.npz")
        if not os.path.exists(p):
            continue
        s = load_sample(p)
        X, valid, names = sample_features(s)
        from . import dataset as D
        poses, _, _, fps = D.prepare(s)
        timing = _sample_timing(s, len(X), fps)
        meta = {k: r.get(k) for k in ("n_valid_lights", "dt_ms", "touch_lights", "coverage_L", "coverage_R")}
        meta.update(timing, measurement_masks=_joint_masks(poses, timing["time_reliability"]))
        res = referee(X, names, fps, meta, P)
        base_dec = None
        if with_baseline:
            try:
                tl = r.get("touch_lights"); tl = eval(tl, {"None": None}) if isinstance(tl, str) else None
                nl = int(r["n_valid_lights"]) if not pd.isna(r["n_valid_lights"]) else None
                base_dec = H.rule_referee(X, names, fps, n_lights=nl, touch_lights=tl).get("decision")
            except Exception:
                base_dec = None
        nl = int(r["n_valid_lights"]) if not pd.isna(r["n_valid_lights"]) else None
        rows.append({"clip_id": cid, "real": r.get("touch"), "n_lights": nl, "dt_ms": r.get("dt_ms"),
                     "decision": res["decision"], "confidence": res["confidence"], "correct": res["decision"] == r.get("touch"),
                     "priority": res["priority_decision"], "priority_correct": res["priority_decision"] == r.get("touch"),
                     "priority_confidence": res["priority_confidence"],
                     "baseline": base_dec, "baseline_correct": base_dec == r.get("touch"),
                     "articles": ",".join(res.get("articles", [])), "explanation": res["explanation"],
                     "tokens_L": " ".join(res["tokens"].get("L", [])), "tokens_R": " ".join(res["tokens"].get("R", [])),
                     "coverage_L": r.get("coverage_L"), "coverage_R": r.get("coverage_R"), "t_touch_s": r.get("t_touch_s"),
                     "_res": res, "_X": X, "_names": names, "_fps": fps})
    return rows


def metrics(out) -> dict:
    def acc(mask, col="correct"):
        n = int(mask.sum())
        return {"n": n, "correct": int(out.loc[mask, col].sum()) if n else 0, "acc": (round(float(out.loc[mask, col].mean()), 4) if n else None)}
    m = {"all": acc(out["n_lights"].notna()), "one_light": acc(out["n_lights"] == 1), "two_lights": acc(out["n_lights"] == 2),
         "two_lights_decided": acc((out["n_lights"] == 2) & out["decision"].isin(["left", "right"])),
         "two_lights_abstained": int(((out["n_lights"] == 2) & ~out["decision"].isin(["left", "right"])).sum()),
         "baseline_all": acc(out["n_lights"].notna(), "baseline_correct"), "baseline_two_lights": acc(out["n_lights"] == 2, "baseline_correct"),
         "priority_vs_label_one_light": acc(out["n_lights"] == 1, "priority_correct"),
         "priority_vs_label_all": acc(out["n_lights"].notna(), "priority_correct")}
    two = out[out["n_lights"] == 2]
    if len(two):
        fl = two["dt_ms"].apply(lambda d: "left" if d > 0 else "right")
        m["first_light_rule_two_lights"] = {"n": int(len(two)), "correct": int((fl == two["real"]).sum()), "acc": round(float((fl == two["real"]).mean()), 4)}
    for c in ("alta", "media", "baja"):
        m[f"two_lights_conf_{c}"] = acc((out["n_lights"] == 2) & (out["confidence"] == c))
    return m


def evaluate(index_csv: str, npz_dir: str, out_dir: str, figs_for: list[str] | None = None, max_figs: int = 6, P: dict = PARAMS) -> dict:
    import pandas as pd
    os.makedirs(out_dir, exist_ok=True); os.makedirs(os.path.join(out_dir, "figs"), exist_ok=True)
    rows = run_index(index_csv, npz_dir, P)
    out = pd.DataFrame(rows)
    if len(out) == 0:
        return {"n": 0}
    chosen = []
    if figs_for:
        chosen = [c for c in figs_for if c in set(out["clip_id"])]
    else:
        fails2 = out[(~out["correct"]) & (out["n_lights"] == 2)]["clip_id"].tolist()
        ok2 = out[(out["correct"]) & (out["n_lights"] == 2)]["clip_id"].tolist()
        fails1 = out[(~out["priority_correct"]) & (out["n_lights"] == 1)]["clip_id"].tolist()
        for c in fails2 + ok2 + fails1:
            if c not in chosen and len(chosen) < max_figs:
                chosen.append(c)
    for _, r in out[out["clip_id"].isin(chosen)].iterrows():
        title = f"{r['clip_id']}  real={r['real']}  decision={r['decision']} ({r['confidence']})  prioridad={r['priority']}  luces={r['n_lights']} dt={r['dt_ms']}"
        plot_clip(r["_X"], r["_names"], r["_fps"], r["_res"], title, os.path.join(out_dir, "figs", f"{r['clip_id']}.png"), P)
    res_cols = [c for c in out.columns if not c.startswith("_")]
    out[res_cols].to_csv(os.path.join(out_dir, "per_clip.csv"), index=False)
    with open(os.path.join(out_dir, "events.json"), "w", encoding="utf-8") as fh:
        json.dump({r["clip_id"]: _jsonable(r["_res"]) for _, r in out.iterrows()}, fh, ensure_ascii=False, indent=1)
    m = metrics(out)
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(m, fh, ensure_ascii=False, indent=1)
    m["table"] = out[res_cols]; m["figs"] = chosen
    return m


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items() if not isinstance(v, np.ndarray)}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if np.isnan(o) else float(o)
    if isinstance(o, float) and math.isnan(o):
        return None
    if isinstance(o, np.bool_):
        return bool(o)
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Arbitro por reglas FIE (florete) sobre un index.csv de muestras NPZ")
    ap.add_argument("--index", required=True); ap.add_argument("--npz", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--figs", nargs="*", default=None, help="clip_ids para figuras (por defecto: fallos + aciertos de 2 luces)")
    ap.add_argument("--max-figs", type=int, default=6)
    a = ap.parse_args()
    m = evaluate(a.index, a.npz, a.out, a.figs, a.max_figs)
    import pandas as pd
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    print(json.dumps({k: v for k, v in m.items() if k not in ("table", "figs")}, indent=1, ensure_ascii=False))
    print(m["table"][["clip_id", "real", "n_lights", "dt_ms", "decision", "confidence", "correct", "priority", "baseline", "articles"]].to_string())
