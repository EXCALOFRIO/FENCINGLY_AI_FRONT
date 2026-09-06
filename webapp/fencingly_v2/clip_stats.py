"""clip_stats.py - Estadisticas por clip y tirador (mano armada, altura relativa, posicion en pista, estilo/tempo)
y agregados por tirador (nombre) y por asalto (bout_id, tendencias de fatiga).

Uso:
    from clip_stats import clip_stats, aggregate_fencer, aggregate_bout, run_index
    rows = clip_stats(sample, index_row)            # 2 dicts (uno por tirador: side 'L' y 'R')
    df = run_index(index_csv, npz_dir)              # todos los clips 'ok' -> DataFrame (fila por clip y tirador)
    aggregate_fencer(df, "Lee Kiefer"); aggregate_bout(df, bout_id)

Convenciones (heredadas de fencingly_v2): poses (T, 2, 17, 3) [x/W, y/H, conf] con NaN, x en coordenadas de PISTA
(x_img + pan) a 30 fps; tirador 0 = izquierda de la imagen (L, mira a +x), 1 = derecha (R, mira a -x). El tocado
(primera luz) esta en end = T - 1 - round(0.3 * fps). Rasgos X/names de dataset.to_features(context=False): para el
tirador R ya estan en vista canonica (hip_vx > 0 = avanza hacia el rival).
COCO-17: 5/6 hombros, 7/8 codos, 9/10 munecas, 11/12 caderas, 15/16 tobillos (impar = izquierdo del cuerpo).
"""
from __future__ import annotations
import sys, math, json
from pathlib import Path
import numpy as np
import pandas as pd

from . import dataset as D, rules_fie as RF  # noqa: E402

NOSE, L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI, L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
SIDES = ("L", "R")
FACING = {"L": +1.0, "R": -1.0}            # sentido 'hacia el rival' en x de imagen
CONF_MIN = 0.30                            # confianza minima de un keypoint para usarlo
GUARD_S = 0.5                              # primeros 0.5 s de la ventana = 'en guardia / preparacion'
HORIZON_Y = 0.40                           # y (fraccion de H) del horizonte de la camara (broadcast, ligeramente picada)
HEIGHT_M = {"female": 1.68, "male": 1.80, None: 1.74}   # altura media supuesta para pasar de fraccion de imagen a metros
ADV_V = RF.PARAMS["adv_v"]                 # |hip_vx| > 0.06 img/s = se desplaza (mismo umbral que el arbitro)
V_MAX_MS = 12.0                            # velocidad fisicamente imposible (> sprint mundial): salto de la cadera por cambio de identidad
                                           # del tracker -> v_peak_fwd_ms = None (v_peak_fwd en img/s se conserva para diagnostico)


# ----------------------------------------------------------------------------------------------- utilidades
def _f(x, nd=4):
    """float redondeado o None (para CSV/JSON limpios)."""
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


def _zone(x_img: float | None) -> str | None:
    """Tercio del encuadre en el que esta el tirador (izq / centro / der)."""
    if x_img is None or not math.isfinite(x_img):
        return None
    return "izq" if x_img < 1 / 3 else ("centro" if x_img < 2 / 3 else "der")


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    return RF.runs_of(mask)


# ----------------------------------------------------------------------------------------------- 1) mano armada
def dominant_hand(P: np.ndarray, side: str, end: int, fps: float) -> dict:
    """P: (T, 17, 3) del tirador (x de pista). Dos indicios: (a) muneca mas ADELANTADA hacia el rival (mediana de x)
    y (b) muneca que mas se EXTIENDE (distancia muneca-hombro en torsos) en los 0.6 s antes del tocado.
    Devuelve mano ('diestro'/'zurdo'), muneca armada (9/10), confianza [0.5, 1] y detalles."""
    P = P.copy()
    P[~np.isfinite(P).all(-1) | ~(P[..., 2] >= CONF_MIN)] = np.nan
    sgn = FACING[side]
    ok = (P[:, L_WRI, 2] >= CONF_MIN) & (P[:, R_WRI, 2] >= CONF_MIN) & np.isfinite(P[:, L_WRI, 0]) & np.isfinite(P[:, R_WRI, 0])
    fwd = sgn * (P[:, R_WRI, 0] - P[:, L_WRI, 0])            # > 0: muneca derecha (10) mas cerca del rival
    fwd = fwd[ok]
    n = int(len(fwd))
    frac_right_fwd = float((fwd > 0).mean()) if n else float("nan")
    med_fwd = float(np.median(fwd)) if n else float("nan")
    # (b) extension antes del tocado: la mano armada es la que se aleja del hombro
    hip = np.nanmean(P[:, [L_HIP, R_HIP], :2], axis=1); sho = np.nanmean(P[:, [L_SHO, R_SHO], :2], axis=1)
    torso = np.nanmedian(np.linalg.norm(sho - hip, axis=1))
    torso = torso if (np.isfinite(torso) and torso > 1e-3) else 0.1
    lo = max(0, end - int(round(0.6 * fps))); hi = min(P.shape[0], end + 2)
    extL = np.linalg.norm(P[lo:hi, L_WRI, :2] - P[lo:hi, L_SHO, :2], axis=1) / torso
    extR = np.linalg.norm(P[lo:hi, R_WRI, :2] - P[lo:hi, R_SHO, :2], axis=1) / torso
    eL = np.nanmax(extL) if np.isfinite(extL).any() else np.nan
    eR = np.nanmax(extR) if np.isfinite(extR).any() else np.nan
    ext_right = (eR - eL) if (np.isfinite(eL) and np.isfinite(eR)) else np.nan
    # voto: adelantamiento (peso 0.7) + extension (0.3)
    score = 0.0; w = 0.0
    if n:
        score += 0.7 * (2 * frac_right_fwd - 1); w += 0.7
    if np.isfinite(ext_right):
        score += 0.3 * float(np.clip(ext_right / 0.3, -1, 1)); w += 0.3
    if w == 0:
        return {"hand": None, "armed_wrist": None, "hand_conf": None, "hand_frac_fwd": None, "hand_med_fwd": None, "hand_ext_diff": None, "hand_n_frames": 0}
    score /= w
    right = score >= 0
    conf = 0.5 + 0.5 * abs(score)
    agree = (np.isnan(ext_right)) or ((ext_right >= 0) == right)
    if not agree:
        conf = min(conf, 0.75)
    return {"hand": "diestro" if right else "zurdo", "armed_wrist": R_WRI if right else L_WRI, "hand_conf": _f(conf, 3),
            "hand_frac_fwd": _f(frac_right_fwd if right else 1 - frac_right_fwd, 3), "hand_med_fwd": _f(abs(med_fwd), 4),
            "hand_ext_diff": _f(ext_right if right else -ext_right, 3), "hand_n_frames": n}


# ----------------------------------------------------------------------------------------------- 2) altura
def guard_height(P: np.ndarray, g0: int, g1: int) -> dict:
    """Altura aparente cabeza(nariz)-tobillos en guardia (fraccion de H) + y de tobillos (profundidad) + torso."""
    P = P.copy()
    P[~np.isfinite(P).all(-1) | ~(P[..., 2] >= CONF_MIN)] = np.nan
    nose = P[g0:g1, NOSE]; ank = P[g0:g1, [L_ANK, R_ANK]]
    okn = nose[:, 2] >= CONF_MIN
    anky = np.where(ank[..., 2] >= CONF_MIN, ank[..., 1], np.nan)
    anky = np.nanmean(anky, axis=1)
    h = np.where(okn & np.isfinite(anky), anky - nose[:, 1], np.nan)
    hip = np.nanmean(P[g0:g1, [L_HIP, R_HIP], :2], axis=1); sho = np.nanmean(P[g0:g1, [L_SHO, R_SHO], :2], axis=1)
    torso = np.nanmedian(np.linalg.norm(sho - hip, axis=1))
    return {"h_img": float(np.nanmedian(h)) if np.isfinite(h).any() else float("nan"),
            "ank_y": float(np.nanmedian(anky)) if np.isfinite(anky).any() else float("nan"),
            "torso_img": float(torso) if np.isfinite(torso) else float("nan"),
            "n_frames": int(np.isfinite(h).sum())}


def depth_corrected(h_img: float, ank_y: float) -> float:
    """Camara con horizonte en HORIZON_Y: tamano aparente ~ altura_real * (ank_y - y_h) / H_camara. Corrige la
    profundidad (un tirador mas lejos tiene los tobillos mas altos en la imagen y parece mas bajo)."""
    d = max(ank_y - HORIZON_Y, 0.08)
    return h_img / d


# ----------------------------------------------------------------------------------------------- 3-4) tempo por tirador
def tempo_stats(X: np.ndarray, names: list[str], side: str, end: int, fps: float, meta=None) -> dict:
    idx = {n: i for i, n in enumerate(names)}
    meta = {} if meta is None else meta
    ids = meta.get("segment_id")
    supported = np.ones(len(X), bool) if meta.get("supported") is None else np.asarray(meta["supported"], bool)
    km = RF._odd(round(RF.PARAMS["med_win_s"] * fps)); ks = RF._odd(round(RF.PARAMS["smooth_s"] * fps))
    raw_hx = X[:, idx[f"{side}_hip_x_abs"]]
    usable_hip = supported & np.isfinite(raw_hx)
    hx = RF._segment_apply(raw_hx, lambda a: RF.medfilt(a, km), ids, usable_hip)
    gradient = RF._gradient(hx, fps, ids, usable_hip)
    if meta.get("derivative_valid") is not None:
        gradient[~np.asarray(meta["derivative_valid"], bool)] = np.nan
    hv = RF._segment_apply(gradient, lambda a: RF.smooth(a, ks), ids, usable_hip & np.isfinite(gradient))[: end + 1]          # img/s, > 0 = hacia el rival
    valid = np.isfinite(hv)
    adv = valid & (hv > ADV_V); ret = valid & (hv < -ADV_V); still = valid & ~adv & ~ret
    n = int(valid.sum())
    # cambios de direccion: secuencia de estados no-quietos, contar alternancias avance<->retroceso
    state = np.where(adv, 1, np.where(ret, -1, 0))
    n_changes = n_adv_runs = n_ret_runs = 0
    for a, b in RF._segments(len(hv), None if ids is None else np.asarray(ids)[:len(hv)], valid):
        nz = state[a:b][state[a:b] != 0]
        n_changes += int((np.diff(nz) != 0).sum()) if len(nz) > 1 else 0
        for mask, kind in ((adv[a:b], "advance"), (ret[a:b], "retreat")):
            count = sum(r[1] - r[0] >= int(round(RF.PARAMS["adv_min_s"] * fps)) for r in RF.merge_runs(_runs(mask), int(round(RF.PARAMS["adv_gap_s"] * fps))))
            if kind == "advance":
                n_adv_runs += count
            else:
                n_ret_runs += count
    raw_ae = X[:, idx[f"{side}_arm_ext"]]
    ae = RF._segment_apply(raw_ae, lambda a: RF.medfilt(a, km), ids, supported & np.isfinite(raw_ae))
    guard = ae[: int(round(GUARD_S * fps))]
    pre = ae[: end + 1]
    ws = X[: end + 1, idx[f"{side}_wrist_speed"]]
    return {"frac_adv": _f(adv.sum() / n if n else None, 3), "frac_ret": _f(ret.sum() / n if n else None, 3), "frac_still": _f(still.sum() / n if n else None, 3),
            "motion_evaluable_frames": n, "motion_total_frames": len(hv), "motion_unknown_frames": int((~valid).sum()),
            "motion_fraction_denominator": "finite_supported_velocity_frames", "motion_fraction_version": 2,
            "v_peak_fwd": _f(hv[valid].max() if n else None, 3), "v_peak_back": _f(-hv[valid].min() if n else None, 3), "v_mean_signed": _f(hv[valid].mean() if n else None, 4),
            "n_dir_changes": n_changes if n else None, "n_adv_runs": n_adv_runs if n else None, "n_ret_runs": n_ret_runs if n else None,
            "arm_ext_guard": _f(np.nanmedian(guard) if np.isfinite(guard).any() else None, 3), "arm_ext_touch": _f(ae[end], 3) if 0 <= end < len(ae) else None,
            "arm_ext_max": _f(np.nanmax(pre) if np.isfinite(pre).any() else None, 3), "wrist_speed_p95": _f(np.nanpercentile(ws, 95) if np.isfinite(ws).any() else None, 3)}


def _tok_action(ev: dict, tokens: list[str]) -> str:
    """Tipo de accion (resumen) a partir de los eventos/tokens del arbitro."""
    if ev.get("riposte"):
        return "parada-respuesta"
    if ev.get("parry"):
        return "parada"
    if "contraataque" in tokens:
        return "contraataque"
    if "linea" in tokens or "punta_en_linea" in tokens:
        return "punta en linea"
    if ev.get("ext_start") is not None and ev.get("lunge_start") is not None:
        return f"ataque ({ev.get('lunge_kind') or 'fondo'})"
    if ev.get("ext_start") is not None:
        return "ataque (extension)" if ev.get("adv_start") is not None else "extension parado"
    if ev.get("lunge_start") is not None:
        return f"{ev.get('lunge_kind') or 'fondo'} brazo doblado"
    if ev.get("adv_start") is not None:
        return "avance"
    if ev.get("ret_start") is not None:
        return "retroceso"
    return "sin accion"


# ----------------------------------------------------------------------------------------------- principal
def clip_stats(sample: dict, index_row=None) -> list[dict]:
    """Fila por tirador (2 dicts) con mano armada, altura relativa, posicion en pista, estilo/tempo y contexto del
    arbitro por reglas (rules_fie.referee)."""
    meta = dict(sample.get("meta", {}))
    row = index_row if index_row is not None else {}
    poses, lights, _audio, fps = D.prepare(sample)
    X, valid, names = RF.sample_features(sample)
    T = poses.shape[0]
    timing = RF._sample_timing(sample, T, fps)
    end = timing["end"]
    masks = RF._joint_masks(poses, timing["time_reliability"])
    raw_pan = sample.get("pan")
    if raw_pan is None:
        raw_pan = sample.get("pan_applied")
    pan = np.asarray(raw_pan if raw_pan is not None else np.zeros(len(sample["poses"]), np.float32), np.float32)
    # pan remuestreado a la rejilla de prepare (misma logica: frames unicos -> 30 fps); aproximacion por indice relativo
    pan_rs = np.interp(np.linspace(0, len(pan) - 1, T), np.arange(len(pan)), pan) if len(pan) > 1 else np.zeros(T, np.float32)
    ref_meta = {k: _get(row, k) for k in ("n_valid_lights", "dt_ms", "touch_lights", "coverage_L", "coverage_R")}
    ref_meta.update(timing, measurement_masks=masks)
    try:
        res = RF.referee(X, names, fps, ref_meta)
    except Exception as e:  # el arbitro no debe tumbar las estadisticas
        res = {"decision": "error", "confidence": None, "initiator": None, "events": {"L": {}, "R": {}, "hits": {}}, "tokens": {"L": [], "R": []}, "explanation": repr(e)}
    ev = res.get("events", {})
    hits = ev.get("hits", {}) if isinstance(ev, dict) else {}
    g0, g1 = 0, max(1, int(round(GUARD_S * fps)))
    idx = {n: i for i, n in enumerate(names)}
    dist = X[:, idx["dist"]]
    touch = _get(row, "touch")                              # 'left' / 'right' (ground truth de la anotacion)
    gender = _get(row, "gender")
    h_ref_m = HEIGHT_M.get(gender, HEIGHT_M[None])
    names_by_side = {"L": _get(row, "fotl_name"), "R": _get(row, "fotr_name")}
    white = {"L": bool(np.nanmax(lights[:, 2]) > 0.5) if lights.shape[1] > 2 else False,
             "R": bool(np.nanmax(lights[:, 3]) > 0.5) if lights.shape[1] > 3 else False}
    colored = {"L": bool(np.nanmax(lights[:, 0]) > 0.5), "R": bool(np.nanmax(lights[:, 1]) > 0.5)}
    # alturas (ambos primero, para el ratio)
    H = {s: guard_height(poses[:, i], g0, g1) for i, s in enumerate(SIDES)}
    Hc = {s: depth_corrected(H[s]["h_img"], H[s]["ank_y"]) if np.isfinite(H[s]["h_img"]) and np.isfinite(H[s]["ank_y"]) else float("nan") for s in SIDES}
    # escala metros/imagen: altura media de los dos tiradores en guardia ~ altura de referencia por genero
    h_pair = np.nanmean([H["L"]["h_img"], H["R"]["h_img"]])
    m_per_img = (h_ref_m / h_pair) if (np.isfinite(h_pair) and h_pair > 0.05) else float("nan")   # metros por fraccion de anchura (~aspect 16:9 -> corregir)
    W, Hpx = (meta.get("size") or [1280, 720])[:2]
    m_per_x = m_per_img * (W / Hpx) if np.isfinite(m_per_img) else float("nan")                    # x esta en fraccion de W, la altura en fraccion de H
    # escala CALIBRADA (calibration.clip_scale: segmentos rigidos hombro-cadera+femur+tibia, agregada por asalto/torneo si
    # index_row trae 'tournament_scale'); la altura visible en guardia tiene un sesgo x1.32 (agents/calibration). Se guarda la
    # legacy en m_per_x_legacy y se usa la calibrada para todo lo que esta en metros.
    m_per_x_legacy = m_per_x
    try:
        from . import calibration as CAL
        _sc = CAL.clip_scale(sample, index_row if isinstance(index_row, dict) else None,
                             tournament_scale=(index_row or {}).get("tournament_scale") if isinstance(index_row, dict) else None)
        if _sc and _sc.get("m_per_x") and np.isfinite(_sc["m_per_x"]):
            m_per_x = float(_sc["m_per_x"]); scale_method = _sc.get("method"); scale_conf = _sc.get("confidence")
        else:
            scale_method, scale_conf = "legacy_height", 0.2
    except Exception:
        scale_method, scale_conf = "legacy_height", 0.2
    out = []
    for i, s in enumerate(SIDES):
        o = SIDES[1 - i]
        P = poses[:, i]
        e = ev.get(s, {}) if isinstance(ev, dict) else {}
        eo = ev.get(o, {}) if isinstance(ev, dict) else {}
        tokens = res.get("tokens", {}).get(s, [])
        hand = dominant_hand(P, s, end, fps)
        tempo = tempo_stats(X, names, s, end, fps, meta=timing)
        extension_reason = RF._measurement_reason(timing, masks, "arm", end, i)
        distance_reason = RF._measurement_reason(timing, masks, "hips", end)
        position_reason = RF._measurement_reason(timing, masks, "hips", end, i)
        tempo["arm_ext_touch_legacy"] = tempo["arm_ext_touch"]
        if extension_reason:
            tempo["arm_ext_touch"] = None
        # posicion: hip x de pista (canonica en X para R -> usar poses directamente)
        hipx = np.nanmean(np.where((P[:, [L_HIP, R_HIP], 2] >= CONF_MIN), P[:, [L_HIP, R_HIP], 0], np.nan), axis=1)
        x_start = float(np.nanmedian(hipx[g0:g1])) if np.isfinite(hipx[g0:g1]).any() else float("nan")
        x_touch = float(hipx[end]) if not position_reason and np.isfinite(hipx[end]) else float("nan")
        x_img_start = x_start - float(np.median(pan_rs[g0:g1])); x_img_touch = x_touch - float(pan_rs[end])
        gained = FACING[s] * (x_touch - x_start)                 # > 0: gano terreno hacia el rival
        d_prep = float(np.nanmedian(dist[g0:g1])); d_touch = float(dist[end]) if not distance_reason else float("nan")
        d_min = float(np.nanmin(dist[: end + 1]))
        # tiempos del arbitro (s respecto al tocado)
        def ts(k):
            v = e.get(k)
            return _f((v - end) / fps, 3) if isinstance(v, (int, np.integer)) else None
        t_init = ts("t_init"); t_init_o = None
        vo = eo.get("t_init")
        if isinstance(vo, (int, np.integer)):
            t_init_o = (vo - end) / fps
        # reaccion: primer evento propio (extension / fondo / parada) posterior al inicio del rival
        own = [e.get(k) for k in ("ext_start", "lunge_start")] + [e["parry"]["frame"] if isinstance(e.get("parry"), dict) else None]
        own = [v for v in own if isinstance(v, (int, np.integer)) and vo is not None and v >= vo]
        reaction = _f((min(own) - vo) / fps, 3) if (own and vo is not None) else None
        ext_dur = None
        if isinstance(e.get("ext_start"), (int, np.integer)) and isinstance(e.get("ext_peak"), (int, np.integer)):
            ext_dur = _f((e["ext_peak"] - e["ext_start"]) / fps, 3)
        init = res.get("initiator")
        hit_f = hits.get(s)
        d = {"clip_id": meta.get("clip_id") or _get(row, "clip_id"), "side": s, "fencer_name": names_by_side[s], "opponent_name": names_by_side[o],
             "tournament_id": _get(row, "tournament_id"), "bout_id": _get(row, "bout_id"), "phrase_idx": _get(row, "phrase_idx"), "gender": gender,
             "score_own": _get(row, "left_score" if s == "L" else "right_score"), "score_opp": _get(row, "right_score" if s == "L" else "left_score"),
             "scored": (None if touch is None else bool(touch == ("left" if s == "L" else "right"))),
             "lamp_on": colored[s], "white_light": white[s], "n_valid_lights": _get(row, "n_valid_lights"), "dt_ms": _get(row, "dt_ms"),
             "hit_frame_rel_s": _f((hit_f - end) / fps, 3) if isinstance(hit_f, (int, np.integer)) else None,
             "coverage": _get(row, f"coverage_{s}"), "fps": fps, "T": T, **RF._timing_fields(timing),
             "extension_reason": extension_reason, "distance_reason": distance_reason, "position_reason": position_reason,
             "dist_touch_legacy": _f(dist[end]), "measurement_eligible": not any((extension_reason, distance_reason, position_reason)),
             # 1) mano (VER REPORT: las etiquetas izq/der de YOLO en perfil siguen un 'prior frontal' y son ~azar; si la
             #    muneca armada coincide con ese prior (L->9, R->10) la etiqueta NO aporta informacion sobre la mano)
             **hand, "hand_frontal_prior": (hand["armed_wrist"] == (L_WRI if s == "L" else R_WRI)) if hand["armed_wrist"] is not None else None,
             # 2) altura
             "height_img": _f(H[s]["h_img"]), "ankle_y_guard": _f(H[s]["ank_y"]), "torso_img": _f(H[s]["torso_img"]),
             "height_img_corr": _f(Hc[s]), "height_ratio_raw": _f(H[s]["h_img"] / H[o]["h_img"]) if (np.isfinite(H[o]["h_img"]) and H[o]["h_img"] > 0) else None,
             "height_ratio": _f(Hc[s] / Hc[o]) if (np.isfinite(Hc[o]) and Hc[o] > 0 and np.isfinite(Hc[s])) else None,
             "height_est_m": _f(h_ref_m * (2 * Hc[s] / (Hc[s] + Hc[o])), 3) if (np.isfinite(Hc[s]) and np.isfinite(Hc[o])) else None,
             # 3) posicion
             "x_piste_start": _f(x_start), "x_piste_touch": _f(x_touch), "x_img_start": _f(x_img_start), "x_img_touch": _f(x_img_touch),
             "zone_start": _zone(x_img_start), "zone_touch": _zone(x_img_touch), "pan_total": _f(pan_rs[end] - pan_rs[0]),
             "ground_gained": _f(gained), "ground_gained_m": _f(gained * m_per_x, 2) if np.isfinite(m_per_x) else None,
             "dist_prep": _f(d_prep), "dist_touch": _f(d_touch), "dist_min": _f(d_min),
             "dist_prep_m": _f(d_prep * m_per_x, 2) if np.isfinite(m_per_x) else None, "dist_touch_m": _f(d_touch * m_per_x, 2) if np.isfinite(m_per_x) else None,
             "m_per_x": _f(m_per_x, 3), "m_per_x_legacy": _f(m_per_x_legacy, 3), "scale_method": scale_method, "scale_confidence": _f(scale_conf, 2),
             # 4) estilo / tempo
             **tempo,
             "v_peak_fwd_ms": _f(tempo["v_peak_fwd"] * m_per_x, 2) if (tempo["v_peak_fwd"] is not None and np.isfinite(m_per_x)
                                                                   and abs(tempo["v_peak_fwd"] * m_per_x) <= V_MAX_MS) else None,
             "t_adv_start": ts("adv_start"), "t_lunge_start": ts("lunge_start"), "t_ext_start": ts("ext_start"), "t_ext_peak": ts("ext_peak"), "t_init": t_init,
             "ext_duration_s": ext_dur, "ext_amp": _f(e.get("ext_amp"), 3), "ext_v_max": _f(e.get("ext_v_max"), 3), "ext_at_hit": e.get("ext_at_hit"),
             "init_kind": e.get("init_kind"), "lunge_kind": e.get("lunge_kind"), "lunge_v": _f(e.get("lunge_v"), 3), "preparation": e.get("preparation"),
             "bent_arm_lunge": e.get("bent_arm_lunge"), "parry": bool(e.get("parry")), "riposte": bool(e.get("riposte")),
             "initiative": (None if init is None else bool(init == s)), "initiator": init, "action_type": _tok_action(e, tokens), "tokens": "|".join(tokens),
             "reaction_s": reaction, "t_init_opp": _f(t_init_o, 3),
             "ref_decision": res.get("decision"), "ref_confidence": res.get("confidence"), "ref_priority": res.get("priority_decision"),
             "ref_correct": (None if (touch is None or res.get("decision") not in ("left", "right")) else bool(res.get("decision") == touch)),
             "valid_frac": _f(np.mean(valid), 3)}
        out.append(d)
    return out


# ----------------------------------------------------------------------------------------------- agregados
def _vote_hand(df: pd.DataFrame) -> tuple[str | None, float | None, float | None]:
    d = df.dropna(subset=["hand"])
    if not len(d):
        return None, None, None
    w = d["hand_conf"].fillna(0.5).astype(float)
    sc = float(((d["hand"] == "diestro").astype(float) * 2 - 1).mul(w).sum() / max(w.sum(), 1e-9))
    hand = "diestro" if sc >= 0 else "zurdo"
    agree = float((d["hand"] == hand).mean())
    return hand, round(agree, 3), round(0.5 + 0.5 * abs(sc), 3)


def aggregate_fencer(rows_df: pd.DataFrame, name: str) -> dict:
    """Agregado por nombre de tirador (todas las filas con fencer_name == name)."""
    d = rows_df[rows_df["fencer_name"] == name]
    if not len(d):
        return {"name": name, "n_clips": 0}
    hand, agree, conf = _vote_hand(d)
    num = lambda c: _f(pd.to_numeric(d[c], errors="coerce").mean(), 3) if c in d else None
    return {"name": name, "n_clips": int(len(d)), "sides": "".join(sorted(set(d["side"]))), "tournaments": ";".join(sorted(set(map(str, d["tournament_id"].dropna())))),
            "hand": hand, "hand_agreement": agree, "hand_conf": conf, "n_hand_votes": int(d["hand"].notna().sum()),
            "height_ratio_mean": num("height_ratio"), "height_est_m": num("height_est_m"),
            "scored_rate": _f(d["scored"].astype(float).mean(), 3) if d["scored"].notna().any() else None,
            "initiative_rate": _f(d["initiative"].astype(float).mean(), 3) if d["initiative"].notna().any() else None,
            "frac_adv": num("frac_adv"), "frac_ret": num("frac_ret"), "frac_still": num("frac_still"), "v_peak_fwd": num("v_peak_fwd"), "v_peak_fwd_ms": num("v_peak_fwd_ms"),
            "n_dir_changes": num("n_dir_changes"), "ground_gained": num("ground_gained"), "ground_gained_m": num("ground_gained_m"),
            "dist_prep": num("dist_prep"), "dist_touch": num("dist_touch"), "ext_duration_s": num("ext_duration_s"), "reaction_s": num("reaction_s"),
            "lunge_rate": _f(d["lunge_kind"].notna().mean(), 3), "flecha_rate": _f((d["lunge_kind"] == "flecha").mean(), 3),
            "parry_rate": _f(d["parry"].astype(float).mean(), 3), "white_light_rate": _f(d["white_light"].astype(float).mean(), 3),
            "actions": ";".join(f"{k}:{v}" for k, v in d["action_type"].value_counts().items())}


def _slope(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0:
        return None
    return float(np.polyfit(x[ok], y[ok], 1)[0])


def _trend_norm(x, y):
    """Pendiente normalizada: cambio relativo (respecto a la media) por fase. None si < 3 puntos."""
    s = _slope(x, y)
    if s is None:
        return None
    m = float(np.nanmean(np.asarray(y, float)))
    return _f(s / m, 4) if (np.isfinite(m) and abs(m) > 1e-9) else _f(s, 4)


def aggregate_bout(rows_df: pd.DataFrame, bout_id: str) -> dict:
    """Agregado por asalto: para cada tirador (lado), tendencias con phrase_idx de velocidad pico, fraccion avanzando,
    tiempo de extension, reaccion y terreno ganado; indice de fatiga (>0 = se apaga: menos velocidad / mas quieto /
    mas lento en reaccionar) e indice de precision (tocados propios / fases, luces blancas, arbitro le da la prioridad)."""
    d = rows_df[rows_df["bout_id"] == bout_id].copy()
    if not len(d):
        return {"bout_id": bout_id, "n_phrases": 0}
    d["phrase_idx"] = pd.to_numeric(d["phrase_idx"], errors="coerce")
    d = d.sort_values("phrase_idx")
    out = {"bout_id": bout_id, "n_phrases": int(d["clip_id"].nunique()), "phrase_range": [_f(d["phrase_idx"].min(), 0), _f(d["phrase_idx"].max(), 0)]}
    for s in SIDES:
        ds = d[d["side"] == s]
        if not len(ds):
            continue
        x = ds["phrase_idx"].values
        tr = {k: _trend_norm(x, pd.to_numeric(ds[k], errors="coerce").values) for k in ("v_peak_fwd", "frac_adv", "frac_still", "ext_duration_s", "reaction_s", "ground_gained", "wrist_speed_p95")}
        # fatiga: media de los componentes disponibles con signo 'cansancio' (+)
        comp = [-tr["v_peak_fwd"] if tr["v_peak_fwd"] is not None else None, -tr["frac_adv"] if tr["frac_adv"] is not None else None,
                tr["frac_still"], tr["reaction_s"], tr["ext_duration_s"], -tr["wrist_speed_p95"] if tr["wrist_speed_p95"] is not None else None]
        comp = [c for c in comp if c is not None]
        fatigue = _f(np.mean(comp), 4) if comp else None
        # precision: tasa de tocado propio, tasa de arbitro a favor, penalizacion por luz blanca
        scored = pd.to_numeric(ds["scored"], errors="coerce")
        prio = (ds["ref_priority"] == ("left" if s == "L" else "right")).astype(float)
        white = ds["white_light"].astype(float)
        precision = _f(0.6 * scored.mean() + 0.3 * prio.mean() + 0.1 * (1 - white.mean()), 3) if scored.notna().any() else None
        # precision por mitades (tendencia)
        half = None
        if len(ds) >= 4:
            n = len(ds) // 2
            half = _f(scored.iloc[n:].mean() - scored.iloc[:n].mean(), 3)
        first_row = ds.iloc[0]
        out[s] = {"name": first_row["fencer_name"], "n": int(len(ds)), "hand": _vote_hand(ds)[0], "trend": tr, "fatigue_index": fatigue,
                  "precision_index": precision, "scored_rate": _f(scored.mean(), 3), "scored_2nd_minus_1st_half": half,
                  "white_light_rate": _f(white.mean(), 3), "v_peak_fwd_mean": _f(pd.to_numeric(ds["v_peak_fwd"], errors="coerce").mean(), 3),
                  "reaction_s_mean": _f(pd.to_numeric(ds["reaction_s"], errors="coerce").mean(), 3)}
    return out


# ----------------------------------------------------------------------------------------------- lote
def run_index(index_csv: str | Path, npz_dir: str | Path, verbose: bool = True) -> pd.DataFrame:
    idx = pd.read_csv(index_csv)
    npz_dir = Path(npz_dir)
    rows = []
    for _, r in idx.iterrows():
        p = npz_dir / f"{r['clip_id']}.npz"
        if str(r.get("status")) not in ("ok", "cached") or not p.is_file():
            continue
        try:
            rows.extend(clip_stats(D.load_sample(p), r.to_dict()))
        except Exception as e:
            if verbose:
                print("ERROR", r["clip_id"], repr(e))
            rows.append({"clip_id": r["clip_id"], "side": "L", "error": repr(e)}); rows.append({"clip_id": r["clip_id"], "side": "R", "error": repr(e)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=r"C:\Users\x518636\AppData\Local\Temp\fencingly_review\work\npz36_v3\index.csv")
    ap.add_argument("--npz", default=r"C:\Users\x518636\AppData\Local\Temp\fencingly_review\work\npz36_v3")
    ap.add_argument("--out", default=str(Path(__file__).with_name("clip_stats.csv")))
    a = ap.parse_args()
    df = run_index(a.index, a.npz)
    df.to_csv(a.out, index=False)
    print(df.shape, "->", a.out)
    print(df[["clip_id", "side", "fencer_name", "hand", "hand_conf", "height_ratio", "ground_gained", "frac_adv", "v_peak_fwd", "action_type", "scored", "ref_decision"]].to_string())
