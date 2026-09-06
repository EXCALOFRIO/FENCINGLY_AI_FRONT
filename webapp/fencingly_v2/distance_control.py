"""distance_control.py -- la DISTANCIA como corazon tactico (florete FIE; clips de fencingdatabase).

Por clip (npz de fencingly_v2.dataset) y por tirador:
  * distance_frames(sample)            -> series por frame (30 fps, tocado = frame `end`): distancia entre caderas
                                          normalizada por la altura media de la pareja (alturas, invariante al zoom),
                                          en metros si hay escala, 'punta virtual' (muneca armada adelantada vs torso
                                          del rival), velocidades v_L / v_R con signo hacia el rival, quien mueve la
                                          distancia, episodios (presion, rompe, tempo, encerrona, cuerpo a cuerpo).
  * distance_stats(sample, row)        -> 2 filas (una por tirador) con las metricas de distancia y de control, incluida la
                                          categoria humana `dist_touch_cat` (corta / media / larga) con `dist_touch_cat_conf`.
  * plot_distance(sample, row, out_png)-> figura anotada (serie de distancia + contribuciones + patrones).

Unidades: 'h' = alturas de tirador (altura media nariz-tobillo de la pareja en guardia). 1.3 h ~ distancia de fondo.
Convenciones: L mira a +x, R mira a -x. v_X > 0 = X avanza hacia el rival. dist_v = -(v_L + v_R) (aprox).
"""
from __future__ import annotations
import sys, json, math
import os
from pathlib import Path
import numpy as np
import pandas as pd

from . import dataset as D  # noqa: E402
from . import rules_fie as RF  # noqa: E402

NOSE, L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI, L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
SIDES = ("L", "R")
FACING = {"L": +1.0, "R": -1.0}
CONF_MIN = 0.30
HEIGHT_M = {"female": 1.68, "male": 1.80, None: 1.74}
BLADE_M = {"foil": 0.90, "epee": 0.90, "sabre": 0.88}     # hoja + cazoleta aprox (punta virtual = muneca + hoja)
GUARD_NOSE_ANKLE = 0.80                                  # altura aparente nariz-tobillo en guardia / estatura
V_MAX_MS = 12.0                                          # velocidad fisicamente imposible (> sprint mundial): salto de cadera por cambio
                                                         # de identidad del tracker -> la velocidad en m/s se deja en None (la de alturas/s se conserva)


def _v_ms(v_units, m):
    """Velocidad en m/s o None si no es fisicamente plausible (|v| > V_MAX_MS)."""
    v = _f(v_units * m, 2) if (v_units is not None and m is not None) else None
    return None if (v is not None and abs(v) > V_MAX_MS) else v

PARAMS = dict(
    guard_s=0.5,          # primeros 0.5 s de la ventana = guardia / preparacion
    v_thr=0.30,           # |v| > 0.30 alturas/s (~0.5 m/s) = se desplaza (equivale al adv_v=0.06 img/s del arbitro)
    v_fast=0.60,          # retroceso 'rapido' para 'rompe la distancia'
    gap_s=0.17, min_run_s=0.20,
    pressure_min_s=0.40,  # A avanza y B retrocede durante >= 0.4 s
    crit_h=1.30,          # distancia critica (de fondo) en alturas
    crit_hyst=0.05,
    cq_h=0.45,            # cuerpo a cuerpo: caderas a < 0.45 alturas (~0.8 m)
    edge_img=0.10,        # 'encerrona': cadera a < 0.10 W del borde de la imagen por su lado o paneo acumulado > 0.15 W
    pan_corner=0.15,      #   hacia su lado (la camara sigue al que se acerca a su fondo). HEURISTICO (ventana de 2.8 s)
    tempo_win_s=0.30,     # 'entrada en tempo': A arranca <= 0.3 s despues de que B pare/de la vuelta
    turn_lean_h=-0.10,    # giro: hombros por detras de la cadera (hacia el propio fondo) >= 3 frames
    fall_drop_h=0.40,     # caida: la cadera baja >= 0.40 alturas nariz-tobillo (~55 cm) respecto a la guardia, o caja achatada
    # categoria de distancia en el tocado (dist_touch_cat) calibrada contra el gold humano (79 clips, agents/distance_v3):
    # caderas (mediana +-cat_win frames alrededor de la luz) < cat_corta_h -> 'corta' (cuerpo a cuerpo / < 1 paso),
    # < cat_larga_h -> 'media', si no 'larga' (fondo completo / flecha). Acuerdo 68 % (antes 35 % con 1.0 / 1.4);
    # 'corta' se separa bien (AUC 0.94), 'media' vs 'larga' casi no (AUC 0.53): la banda 'media' es estrecha a proposito.
    cat_corta_h=0.84,     # ~1.45 m cadera-cadera
    cat_larga_h=1.00,     # ~1.72 m cadera-cadera
    cat_win=3,            # frames a cada lado de la luz para la mediana
    cat_margin_h=0.10,    # la confianza satura a 1 cuando la distancia esta >= 0.10 h de un umbral
)


# ----------------------------------------------------------------------------------------------- utilidades
def _f(x, nd=4):
    try:
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return None
        return round(float(x), nd)
    except Exception:
        return None


def _get(row, key, default=None):
    if row is None:
        return default
    try:
        v = row[key] if key in row else default
    except Exception:
        v = getattr(row, key, default)
    if v is None:
        return default
    try:
        if isinstance(v, float) and math.isnan(v):
            return default
    except Exception:
        pass
    return v


def _runs(mask):
    return RF.runs_of(np.asarray(mask, bool))


def _kp(P, k):
    """(T,2) del keypoint k con NaN si la confianza es baja."""
    xy = P[:, k, :2].copy()
    bad = ~(P[:, k, 2] >= CONF_MIN) | ~np.isfinite(P[:, k]).all(1)
    xy[bad] = np.nan
    return xy


def _nanmean_pts(P, ks):
    return np.nanmean(np.stack([_kp(P, k) for k in ks], axis=1), axis=1)


def _interp(x):
    x = np.asarray(x, np.float64).copy()
    ok = np.isfinite(x)
    if ok.sum() == 0:
        return x
    if ok.sum() < len(x):
        t = np.arange(len(x))
        x[~ok] = np.interp(t[~ok], t[ok], x[ok])
    return x


def _clean(x, fps, segment_id=None, supported=None):
    """Interpola NaN, mediana 5 frames (swaps de keypoints), como el arbitro."""
    km = RF._odd(round(RF.PARAMS["med_win_s"] * fps))
    return RF._segment_apply(x, lambda a: RF.medfilt(_interp(a), km), segment_id, supported)


def _vel(x, fps, segment_id=None, supported=None):
    ks = RF._odd(round(RF.PARAMS["smooth_s"] * fps))
    return RF._segment_apply(RF._gradient(x, fps, segment_id, supported), lambda a: RF.smooth(a, ks), segment_id, supported)


def _pan_resampled(sample, T):
    pan = sample.get("pan")
    if pan is None:
        pan = sample.get("pan_applied")
    pan = np.asarray(pan if pan is not None else np.zeros(len(sample["poses"]), np.float32), np.float32)
    if len(pan) < 2:
        return np.zeros(T, np.float32)
    return np.interp(np.linspace(0, len(pan) - 1, T), np.arange(len(pan)), pan)


def _boxes_resampled(sample, T):
    b = np.asarray(sample["boxes"], np.float32)               # (T0, 2, 4) x0,y0,x1,y1 fraccion de imagen
    if b.shape[0] == T:
        return b
    idx = np.clip(np.round(np.linspace(0, b.shape[0] - 1, T)).astype(int), 0, b.shape[0] - 1)
    return b[idx]


# ----------------------------------------------------------------------------------------------- 1) series
def distance_frames(sample: dict, row=None, P: dict = PARAMS) -> dict:
    """Series por frame sobre la rejilla de dataset.prepare (30 fps; ultimo frame = tocado + 0.3 s).

    Devuelve dict con arrays (T,) y escalares:
      t (s respecto al tocado), end (indice del tocado), fps, h_pair_img (altura media de la pareja, fraccion de H),
      h_x (altura en fraccion de W = unidad 'alturas' para x), m_per_h (metros por altura o NaN),
      xL, xR (x de pista, W), xL_img, xR_img (x de imagen), dist_img (W), dist_h (alturas), dist_m,
      tipL_h / tipR_h (muneca adelantada de L / R vs torso del rival, alturas), reachL_h / reachR_h (idem menos hoja),
      vL, vR (alturas/s, + hacia el rival), dist_v (alturas/s), mover (0 nadie, +1 L, -1 R, 2 ambos),
      stateL/stateR (+1 acorta, 0 mantiene, -1 huye), leanL/leanR (hombros-cadera hacia el rival, alturas),
      hipyL/hipyR (fraccion de H), overlap (cajas solapadas), crossed (xL > xR), boxes (T,2,4).
    """
    poses, lights, _audio, fps = D.prepare(sample)
    T = poses.shape[0]
    timing = RF._sample_timing(sample, T, fps)
    end = timing["end"]
    masks = RF._joint_masks(poses, timing["time_reliability"])
    ids, supported = timing["segment_id"], timing["supported"]
    def clean(x):
        return _clean(x, fps, ids, supported)
    def velocity(x):
        return _vel(x, fps, ids, supported)
    pan = _pan_resampled(sample, T)
    boxes = _boxes_resampled(sample, T)
    meta = sample.get("meta", {})
    W, H = (meta.get("size") or [1280, 720])[:2]
    aspect = W / H
    g1 = max(2, int(round(P["guard_s"] * fps)))
    PL, PR = poses[:, 0], poses[:, 1]
    hipL, hipR = _nanmean_pts(PL, [L_HIP, R_HIP]), _nanmean_pts(PR, [L_HIP, R_HIP])
    shoL, shoR = _nanmean_pts(PL, [L_SHO, R_SHO]), _nanmean_pts(PR, [L_SHO, R_SHO])
    # altura aparente nariz-tobillos por tirador (fraccion de H); fallback: 4.2 torsos; fallback: caja
    def height(Pk, hip, sho, box):
        nose = _kp(Pk, NOSE); ank = np.nanmean(np.stack([_kp(Pk, L_ANK), _kp(Pk, R_ANK)], 1), 1)
        h = ank[:, 1] - nose[:, 1]
        h = np.where(np.isfinite(h) & (h > 0.03), h, np.nan)
        hg = np.nanmedian(h[:g1]) if np.isfinite(h[:g1]).any() else np.nanmedian(h)
        if not np.isfinite(hg):
            torso = np.linalg.norm(sho - hip, axis=1)
            tg = np.nanmedian(torso[:g1]) if np.isfinite(torso[:g1]).any() else np.nanmedian(torso)
            hg = 4.2 * tg if np.isfinite(tg) else np.nan
        if not np.isfinite(hg):
            bh = box[:, 3] - box[:, 1]
            hg = float(np.nanmedian(bh[:g1])) if np.isfinite(bh[:g1]).any() else np.nan
        return h, float(hg)
    hL, hgL = height(PL, hipL, shoL, boxes[:, 0]); hR, hgR = height(PR, hipR, shoR, boxes[:, 1])
    h_pair = np.nanmean([hgL, hgR]) if (np.isfinite(hgL) or np.isfinite(hgR)) else np.nan
    h_fallback = False
    if not np.isfinite(h_pair) or h_pair < 0.05:
        h_pair = 0.35                                            # ultimo recurso: valor tipico de broadcast
        h_fallback = True
    # nariz-tobillo en guardia ~ 0.80 de la estatura (nariz a 0.93 h, tobillo a 0.04 h, flexion de la guardia ~-10 %):
    # la unidad 'altura' es la ESTATURA estimada, asi 1.3 alturas ~ distancia de fondo y metros = alturas * estatura media
    h_x = (h_pair / GUARD_NOSE_ANKLE) / aspect                   # una 'altura' (estatura) medida en fraccion de W
    gender = _get(row, "gender")
    h_ref_m = HEIGHT_M.get(gender, HEIGHT_M[None])
    m_per_h = h_ref_m                                            # metros por altura (por definicion de la escala)
    weapon = _get(row, "weapon", "foil")
    blade_h = BLADE_M.get(weapon, 0.9) / h_ref_m
    # posiciones limpias
    xL = clean(hipL[:, 0]); xR = clean(hipR[:, 0])
    okL = masks["hips"][:, 0] & masks["observed"][:, 0]; okR = masks["hips"][:, 1] & masks["observed"][:, 1]
    dist_img = xR - xL
    dist_h = dist_img / h_x
    # punta virtual: muneca mas adelantada (hacia el rival) de cada uno vs torso (media hombros+caderas) del rival
    wL = np.stack([_kp(PL, L_WRI), _kp(PL, R_WRI)], 1); wR = np.stack([_kp(PR, L_WRI), _kp(PR, R_WRI)], 1)
    wLx = np.nanmax(wL[:, :, 0], axis=1); wRx = np.nanmin(wR[:, :, 0], axis=1)
    torsoL = np.nanmean(np.stack([hipL[:, 0], shoL[:, 0]], 1), 1); torsoR = np.nanmean(np.stack([hipR[:, 0], shoR[:, 0]], 1), 1)
    tipL_h = clean(torsoR - wLx) / h_x                     # distancia muneca L -> torso R
    tipR_h = clean(wRx - torsoL) / h_x
    vL = velocity(xL) / h_x                                     # + = L avanza (hacia +x)
    vR = -velocity(xR) / h_x                                    # + = R avanza (hacia -x)
    dist_v = velocity(dist_h)
    thr = P["v_thr"]
    stateL = np.where(vL > thr, 1, np.where(vL < -thr, -1, 0)); stateR = np.where(vR > thr, 1, np.where(vR < -thr, -1, 0))
    moving = np.abs(dist_v) > thr
    mover = np.zeros(T, int)
    both = (np.abs(vL) > thr) & (np.abs(vR) > thr)
    mover[moving & (np.abs(vL) >= np.abs(vR))] = 1; mover[moving & (np.abs(vL) < np.abs(vR))] = -1
    mover[moving & both & (np.abs(np.abs(vL) - np.abs(vR)) < 0.5 * thr)] = 2
    leanL = clean(shoL[:, 0] - hipL[:, 0]) / h_x           # + = hombros por delante (hacia rival)
    leanR = -clean(shoR[:, 0] - hipR[:, 0]) / h_x
    hipyL = clean(hipL[:, 1]); hipyR = clean(hipR[:, 1])
    bL, bR = boxes[:, 0], boxes[:, 1]
    overlap = (np.minimum(bL[:, 2], bR[:, 2]) - np.maximum(bL[:, 0], bR[:, 0])) > 0
    overlap &= np.isfinite(bL[:, 0]) & np.isfinite(bR[:, 0])
    crossed = (xL > xR)
    reason = RF._measurement_reason(timing, masks, "hips", end)
    dist_touch_legacy = _f(dist_h[end])
    if reason:
        dist_h[end] = dist_img[end] = np.nan
    tip_reasons = {}
    for i, (side, tip) in enumerate((("L", tipL_h), ("R", tipR_h))):
        tip_reasons[side] = (RF._measurement_reason(timing, masks, "wrists", end, i)
                             or RF._measurement_reason(timing, masks, "torso", end, 1 - i))
        if tip_reasons[side]:
            tip[end] = np.nan
    return dict(**timing, fps=fps, T=T, h_pair_img=float(h_pair), h_x=float(h_x), distance_reason=reason,
                tip_reasons=tip_reasons, dist_touch_h_legacy=dist_touch_legacy,
                m_per_h=float(m_per_h), blade_h=float(blade_h), hL_img=hgL, hR_img=hgR, aspect=aspect, h_fallback=h_fallback,
                xL=xL, xR=xR, xL_img=xL - pan, xR_img=xR - pan, pan=pan, okL=okL, okR=okR,
                dist_img=dist_img, dist_h=dist_h, dist_m=dist_h * m_per_h, tipL_h=tipL_h, tipR_h=tipR_h,
                reachL_h=tipL_h - blade_h, reachR_h=tipR_h - blade_h, vL=vL, vR=vR, dist_v=dist_v, mover=mover,
                stateL=stateL, stateR=stateR, leanL=leanL, leanR=leanR, hipyL=hipyL, hipyR=hipyR,
                overlap=overlap, crossed=crossed, boxes=boxes, lights=lights)


# ----------------------------------------------------------------------------------------------- 2) episodios
def _merged_runs(mask, fps, min_s, gap_s=None, P: dict = PARAMS):
    gap = int(round((P["gap_s"] if gap_s is None else gap_s) * fps)); mn = int(round(min_s * fps))
    return [tuple(r) for r in RF.merge_runs(_runs(mask), gap) if r[1] - r[0] >= mn]


def _onset_final_action(fr, P: dict = PARAMS):
    """Inicio de la accion final: ultimo cruce del 20 % de la subida de la velocidad de cierre antes de su pico
    en [tocado - 0.9 s, tocado]. None si no hay cierre claro."""
    end, fps = fr["end"], fr["fps"]
    a = max(0, end - int(round(0.9 * fps)))
    close = -fr["dist_v"][a:end + 1]
    if len(close) < 3 or not np.isfinite(close).any() or np.nanmax(close) < P["v_thr"]:
        return None                                              # (caderas nunca detectadas -> serie toda NaN)
    pk = int(np.nanargmax(close))
    base = float(np.nanmin(close[:pk + 1])) if pk > 0 else 0.0
    lvl = base + RF.PARAMS["onset_frac"] * (close[pk] - base)
    i = pk
    while i > 0 and close[i] > lvl:
        i -= 1
    return a + i


def episodes(fr: dict, P: dict = PARAMS) -> dict:
    """Patrones tacticos a partir de las series. Devuelve dict con listas de episodios (a, b) en frames <= end."""
    fps, end = fr["fps"], fr["end"]
    n = end + 1
    vL, vR = fr["vL"][:n], fr["vR"][:n]
    dist_h = fr["dist_h"][:n]
    thr = P["v_thr"]
    adv = {"L": vL > thr, "R": vR > thr}
    ret = {"L": vL < -thr, "R": vR < -thr}
    fast_ret = {"L": vL < -P["v_fast"], "R": vR < -P["v_fast"]}
    still = {"L": np.abs(vL) <= thr, "R": np.abs(vR) <= thr}
    out = {"pressure": {"L": [], "R": []}, "break": {"L": [], "R": []}, "tempo": {"L": [], "R": []},
           "adv_runs": {}, "ret_runs": {}, "cornered": {"L": [], "R": []}}
    for A in SIDES:
        B = "R" if A == "L" else "L"
        out["adv_runs"][A] = _merged_runs(adv[A], fps, P["min_run_s"])
        out["ret_runs"][A] = _merged_runs(ret[A], fps, P["min_run_s"])
        # PRESION: A avanza y B retrocede a la vez >= 0.4 s (huecos de 0.17 s tolerados)
        out["pressure"][A] = _merged_runs(adv[A] & ret[B], fps, P["pressure_min_s"])
    for A in SIDES:
        B = "R" if A == "L" else "L"
        # ROMPE LA DISTANCIA (por B): B retrocede rapido y la distancia SE ABRE (net) tras un avance de A que empezo
        # <= 0.5 s antes del inicio del retroceso de B
        for (a, b) in _merged_runs(fast_ret[B] & (fr["dist_v"][:n] > 0), fps, P["min_run_s"]):
            prev_adv = [r for r in out["adv_runs"][A] if r[0] <= a + 2 and a - r[0] <= 0.5 * fps and r[1] >= a - int(0.2 * fps)]
            if prev_adv and dist_h[min(b, n - 1)] - dist_h[a] > 0.05:
                out["break"][B].append((a, b))
        # ENTRADA EN TEMPO (por A): el avance de A arranca <= 0.3 s despues de que B PARE o DE LA VUELTA
        # (B venia avanzando y pasa a quieto/retroceso)
        w = int(round(P["tempo_win_s"] * fps))
        stopB = np.where((adv[B][:-1]) & (~adv[B][1:]))[0] + 1           # frames donde B deja de avanzar
        for (a, b) in out["adv_runs"][A]:
            if any((a - w) <= s <= a + 2 for s in stopB):
                out["tempo"][A].append((a, b))
        # ENCERRONA (B): B cerca del borde de la imagen por su lado (o paneo acumulado hacia su lado) >= 0.2 s
        # (borde de imagen + camara siguiendo hacia su lado, o paneo grande solo; el borde solo dispara en planos abiertos)
        xb = fr[f"x{B}_img"][:n]
        near = (xb < P["edge_img"]) if B == "L" else (xb > 1 - P["edge_img"])
        pan_rel = (fr["pan"][:n] - fr["pan"][0]) * (-1 if B == "L" else 1)
        pan_to_B = pan_rel > P["pan_corner"]
        out["cornered"][B] = _merged_runs((near & (pan_rel > P["pan_corner"] / 3)) | pan_to_B, fps, P["min_run_s"])
    # CUERPO A CUERPO / pasadas / giros / caidas
    cq_mask = (dist_h < P["cq_h"]) | fr["overlap"][:n]
    out["close_quarters"] = _merged_runs(cq_mask, fps, 2.0 / fps, gap_s=0.1)
    out["crossed"] = _merged_runs(fr["crossed"][:n], fps, 2.0 / fps, gap_s=0.05)
    out["turn"], out["fall"] = {}, {}
    g1 = max(2, int(round(P["guard_s"] * fps)))
    for s in SIDES:
        lean = fr[f"lean{s}"][:n]
        base = np.nanmedian(lean[:g1])
        turned = (lean < P["turn_lean_h"]) & (base > 0)               # hombros pasan por detras de la cadera
        out["turn"][s] = _merged_runs(turned, fps, 3.0 / fps, gap_s=0.05)
        hy = fr[f"hipy{s}"][:n]
        drop = (hy - np.nanmedian(hy[:g1])) / max(fr["h_pair_img"], 0.05)        # en alturas nariz-tobillo
        bx = fr["boxes"][:n, 0 if s == "L" else 1]
        bh = bx[:, 3] - bx[:, 1]; bw = bx[:, 2] - bx[:, 0]
        bh0 = np.nanmedian(bh[:g1]) if np.isfinite(bh[:g1]).any() else np.nan
        squat = (bh < 0.55 * bh0) if np.isfinite(bh0) else np.zeros(n, bool)      # caja muy achatada: caido / rodilla al suelo
        wide = (bw * fr["aspect"] > 1.6 * bh)                                      # caja MUY mas ancha que alta (tumbado; un fondo llega a ~1.2)
        fallen = (drop > P["fall_drop_h"]) | squat | wide
        out["fall"][s] = _merged_runs(np.nan_to_num(fallen, nan=False), fps, 4.0 / fps, gap_s=0.05)
    out["touch_cq"] = bool(cq_mask[end]) if end < len(cq_mask) else False
    out["t_action"] = _onset_final_action(fr, P)
    # cronologia de patrones (para 'ultimo patron antes del tocado')
    chron = []
    for kind in ("pressure", "break", "tempo"):
        for s in SIDES:
            for (a, b) in out[kind][s]:
                chron.append((a, b, kind, s))
    chron.sort()
    out["chronology"] = chron
    return out


# ----------------------------------------------------------------------------------------------- 3) filas
def touch_category(fr: dict, P: dict = PARAMS) -> dict:
    """Categoria humana de la distancia en el tocado (corta / media / larga) y su confianza [0-1].

    Variable: distancia cadera-cadera en alturas, MEDIANA de los frames [luz - cat_win, luz + cat_win] (robusta a un
    frame malo en la luz). Umbrales `cat_corta_h` / `cat_larga_h` ajustados al gold humano de 79 clips (lotes 1-3 para
    ajustar, 4-6 para comprobar; ver agents/distance_v3/REPORT.md): 'corta' se separa muy bien (AUC 0.94); 'media' y
    'larga' se solapan casi por completo (AUC 0.53) -> la banda 'media' es estrecha y su confianza queda acotada.
    Confianza = min(1, |d - umbral mas cercano| / cat_margin_h) x calidad (1.0 si ambas caderas detectadas en >= 4 de
    los 2*cat_win+1 frames, 0.6 si en 1-3, 0.3 si en ninguno / serie interpolada; x0.5 si la altura de la pareja tuvo que
    caer al valor por defecto). Devuelve dist_touch_h_med (float o None), dist_touch_cat (str o None), dist_touch_cat_conf,
    hips_ok_touch (fraccion de frames de la ventana con ambas caderas detectadas)."""
    end, T = fr["end"], fr["T"]
    w = int(P.get("cat_win", 3))
    a, b = max(0, end - w), min(T, end + w + 1)
    d = fr["dist_h"][a:b]
    ids = fr.get("segment_id", np.zeros(T, int))
    okw = (fr["okL"][a:b] & fr["okR"][a:b]) & (ids[a:b] == ids[end])
    d = d[np.isfinite(d) & okw]
    hips_ok = float(np.mean(okw)) if len(okw) else 0.0
    reason = fr.get("distance_reason")
    if not reason and not (fr["okL"][end] and fr["okR"][end]):
        reason = "hips_not_observed_at_touch"
    if not reason and not fr.get("timing_eligible", True):
        reason = "touch_time_unreliable"
    if len(d) == 0 or reason:
        return {"dist_touch_h_med": None, "dist_touch_cat": None, "dist_touch_cat_conf": 0.0, "hips_ok_touch": _f(hips_ok, 3),
                "distance_reason": reason or "distance_not_observed"}
    dm = float(np.median(d))
    lo, hi = P["cat_corta_h"], P["cat_larga_h"]
    cat = "corta" if dm < lo else ("media" if dm < hi else "larga")
    margin = min(abs(dm - lo), abs(dm - hi))
    conf = min(1.0, margin / max(P.get("cat_margin_h", 0.10), 1e-6))
    n_ok = int(okw.sum())
    conf *= 1.0 if n_ok >= 4 else (0.6 if n_ok >= 1 else 0.3)
    if fr.get("h_fallback"):
        conf *= 0.5
    return {"dist_touch_h_med": _f(dm), "dist_touch_cat": cat, "dist_touch_cat_conf": _f(conf, 2), "hips_ok_touch": _f(hips_ok, 3), "distance_reason": None}


def distance_stats(sample: dict, row=None, P: dict = PARAMS) -> list[dict]:
    """2 filas (L, R) con metricas de distancia (compartidas) y de control (por tirador)."""
    fr = distance_frames(sample, row, P)
    ep = episodes(fr, P)
    fps, end, T = fr["fps"], fr["end"], fr["T"]
    n = end + 1
    g1 = max(2, int(round(P["guard_s"] * fps)))
    dist_h = fr["dist_h"]; dist_v = fr["dist_v"]
    any_d = bool(np.isfinite(dist_h[:n]).any())                  # caderas nunca detectadas -> sin distancia (no excepcion)
    touch = _get(row, "touch")
    meta = sample.get("meta", {})
    clip_id = meta.get("clip_id") or _get(row, "clip_id")
    names = {"L": _get(row, "fotl_name"), "R": _get(row, "fotr_name")}
    t_act = ep["t_action"]
    # cruces de la distancia critica (con histeresis)
    above = None; ncross = 0; n_in = 0
    for i in range(n):
        d = dist_h[i]
        if not np.isfinite(d):
            continue
        if above is None:
            above = d > P["crit_h"]
        elif above and d < P["crit_h"] - P["crit_hyst"]:
            above = False; ncross += 1; n_in += 1
        elif (not above) and d > P["crit_h"] + P["crit_hyst"]:
            above = True; ncross += 1
    m = fr["m_per_h"]
    shared = {
        "clip_id": clip_id, "tournament_id": _get(row, "tournament_id"), "weapon": _get(row, "weapon"), "gender": _get(row, "gender"),
        "touch": touch, "n_valid_lights": _get(row, "n_valid_lights"), "bout_id": _get(row, "bout_id"), "phrase_idx": _get(row, "phrase_idx"),
        "fps": fps, "T": T, **RF._timing_fields(fr), "distance_reason": fr.get("distance_reason"),
        "dist_touch_h_legacy": fr.get("dist_touch_h_legacy"), "valid_frac": _f(np.mean(fr["okL"][:n] & fr["okR"][:n]), 3),
        "h_pair_img": _f(fr["h_pair_img"]), "m_per_h": _f(m, 3),
        "dist_guard_h": _f(np.nanmedian(dist_h[:g1])), "dist_min_h": _f(np.nanmin(dist_h[:n])), "dist_touch_h": _f(dist_h[end]),
        "dist_action_h": _f(dist_h[t_act]) if t_act is not None else None, "t_action_s": _f((t_act - end) / fps, 3) if t_act is not None else None,
        "dist_guard_m": _f(np.nanmedian(dist_h[:g1]) * m, 2), "dist_min_m": _f(np.nanmin(dist_h[:n]) * m, 2), "dist_touch_m": _f(dist_h[end] * m, 2),
        "dist_action_m": _f(dist_h[t_act] * m, 2) if t_act is not None else None,
        "t_min_s": _f((int(np.nanargmin(dist_h[:n])) - end) / fps, 3) if any_d else None,
        "crit_crossings": ncross, "crit_entries": n_in, "frac_inside_crit": _f(np.mean(dist_h[:n] < P["crit_h"]), 3),
        "v_close_max": _f(np.nanmax(-dist_v[:n])), "v_open_max": _f(np.nanmax(dist_v[:n])),
        "v_close_max_ms": _v_ms(np.nanmax(-dist_v[:n]), m), "v_open_max_ms": _v_ms(np.nanmax(dist_v[:n]), m),
        "close_quarters": bool(ep["close_quarters"]), "cq_dur_s": _f(sum(b - a for a, b in ep["close_quarters"]) / fps, 3),
        "pass_crossing": bool(ep["crossed"]), "touch_in_cq": ep["touch_cq"], "overlap_touch": bool(fr["overlap"][end]),
        "n_pressure": len(ep["pressure"]["L"]) + len(ep["pressure"]["R"]),
    }
    # categoria humana de la distancia en el tocado (corta / media / larga) + confianza (ver touch_category)
    shared.update(touch_category(fr, P))
    chron = ep["chronology"]
    last = chron[-1] if chron else None
    shared["last_pattern"] = f"{last[2]}_{last[3]}" if last else None
    # contribucion al cierre de la accion final
    a0 = t_act if t_act is not None else max(0, end - int(round(0.5 * fps)))
    cL = float(np.nansum(np.clip(fr["vL"][a0:n], 0, None))); cR = float(np.nansum(np.clip(fr["vR"][a0:n], 0, None)))
    out = []
    for s in SIDES:
        o = "R" if s == "L" else "L"
        v = fr[f"v{s}"][:n]; st = fr[f"state{s}"][:n]
        mover = fr["mover"][:n]
        moving = mover != 0
        my_mover = (mover == (1 if s == "L" else -1)) | (mover == 2)
        tip = fr[f"tip{s}_h"]
        scored = None if touch is None else bool(touch == ("left" if s == "L" else "right"))
        pr, prr = ep["pressure"][s], ep["pressure"][o]
        br, brr = ep["break"][s], ep["break"][o]
        tp, tpr = ep["tempo"][s], ep["tempo"][o]
        d = dict(shared)
        d.update({
            "side": s, "fencer_name": names[s], "opponent_name": names[o], "scored": scored,
            "tip_reason": fr.get("tip_reasons", {}).get(s),
            "score_own": _get(row, "left_score" if s == "L" else "right_score"), "score_opp": _get(row, "right_score" if s == "L" else "left_score"),
            # punta virtual propia (muneca adelantada -> torso rival), alturas y metros; 'reach' = menos la hoja
            "tip_guard_h": _f(np.nanmedian(tip[:g1])), "tip_min_h": _f(np.nanmin(tip[:n])), "tip_touch_h": _f(tip[end]),
            "tip_action_h": _f(tip[t_act]) if t_act is not None else None,
            "tip_touch_m": _f(tip[end] * m, 2), "reach_touch_h": _f(tip[end] - fr["blade_h"]),
            "tip_adv_touch_h": _f(fr[f"tip{o}_h"][end] - tip[end]),        # >0: mi punta esta mas cerca de su torso que la suya del mio
            # movimiento propio con signo hacia el rival
            "v_mean": _f(np.nanmean(v)), "v_fwd_max": _f(np.nanmax(v)), "v_back_max": _f(-np.nanmin(v)),
            "frac_close": _f(np.mean(st == 1), 3), "frac_hold": _f(np.mean(st == 0), 3), "frac_flee": _f(np.mean(st == -1), 3),
            "control_frac": _f(np.mean(my_mover), 3),                           # % del tiempo en que la distancia cambia por MI movimiento
            "control_share": _f(my_mover.sum() / max(1, moving.sum()), 3),       # de los frames en que la distancia cambia, fraccion mia
            "dist_change_frac": _f(np.mean(moving), 3),
            "final_close_share": _f((cL if s == "L" else cR) / max(1e-6, cL + cR), 3),
            "n_adv_runs": len(ep["adv_runs"][s]), "n_ret_runs": len(ep["ret_runs"][s]),
            # patrones ejercidos / recibidos
            "pressure_n": len(pr), "pressure_dur_s": _f(sum(b - a for a, b in pr) / fps, 3),
            "pressure_recv_n": len(prr), "pressure_recv_dur_s": _f(sum(b - a for a, b in prr) / fps, 3),
            "break_n": len(br), "break_recv_n": len(brr), "tempo_n": len(tp), "tempo_recv_n": len(tpr),
            "cornered": bool(ep["cornered"][s]), "cornered_opp": bool(ep["cornered"][o]),
            "turned": bool(ep["turn"][s]), "fell": bool(ep["fall"][s]),
            "last_pattern_mine": (last is not None and last[3] == s and last[2] in ("pressure", "tempo")) or (last is not None and last[2] == "break" and last[3] == s),
            "t_last_pattern_s": _f((last[1] - end) / fps, 3) if last else None,
        })
        out.append(d)
    return out


# ----------------------------------------------------------------------------------------------- 4) figura
def plot_distance(sample: dict, row=None, out_png=None, P: dict = PARAMS, title_extra: str = ""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fr = distance_frames(sample, row, P); ep = episodes(fr, P)
    t = fr["t"]; end = fr["end"]; fps = fr["fps"]; n = end + 1
    touch = _get(row, "touch")
    names = {"L": _get(row, "fotl_name", "L"), "R": _get(row, "fotr_name", "R")}
    fig, ax = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.4, 0.9]})
    a0 = ax[0]
    a0.plot(t, fr["dist_h"], "k-", lw=2, label="caderas (alturas)")
    a0.plot(t, fr["tipL_h"], color="tab:red", lw=1.2, ls="--", label=f"punta virtual L->torso R")
    a0.plot(t, fr["tipR_h"], color="tab:green", lw=1.2, ls="--", label=f"punta virtual R->torso L")
    a0.axhline(P["crit_h"], color="gray", ls=":", lw=1); a0.text(t[0], P["crit_h"] + 0.03, "distancia critica (fondo) 1.3 h", fontsize=8, color="gray")
    a0.axhline(P["cq_h"], color="purple", ls=":", lw=1); a0.text(t[0], P["cq_h"] + 0.03, "cuerpo a cuerpo", fontsize=8, color="purple")
    a0.axvline(0, color="orange", lw=2, alpha=.7); a0.text(0.02, a0.get_ylim()[1] * 0.95, "TOCADO", color="orange", fontsize=9, va="top")
    if ep["t_action"] is not None:
        a0.axvline(t[ep["t_action"]], color="tab:blue", ls="--", lw=1); a0.text(t[ep["t_action"]], a0.get_ylim()[1] * 0.9, " inicio accion final", color="tab:blue", fontsize=8, va="top")
    a0.set_ylabel("distancia (alturas)")
    m = fr["m_per_h"]
    sec = a0.secondary_yaxis("right", functions=(lambda x: x * m, lambda x: x / m)); sec.set_ylabel("metros (aprox)")
    a0.legend(loc="upper right", fontsize=8)
    who = f"L={names['L']}  |  R={names['R']}  |  tocado: {touch}  |  luces: {_get(row, 'n_valid_lights')}"
    a0.set_title(f"{sample.get('meta', {}).get('clip_id', '')}  {who} {title_extra}", fontsize=10)
    a1 = ax[1]
    a1.plot(t, fr["vL"], color="tab:red", label="v_L (+ hacia el rival)"); a1.plot(t, fr["vR"], color="tab:green", label="v_R (+ hacia el rival)")
    a1.plot(t, -fr["dist_v"], color="k", lw=1, alpha=.6, label="cierre = -d(dist)/dt")
    a1.axhline(P["v_thr"], color="gray", ls=":", lw=.8); a1.axhline(-P["v_thr"], color="gray", ls=":", lw=.8); a1.axhline(0, color="gray", lw=.5)
    a1.axvline(0, color="orange", lw=2, alpha=.7)
    a1.set_ylabel("alturas/s"); a1.legend(loc="upper left", fontsize=8)
    a2 = ax[2]
    lanes = {"pressure": 2, "break": 1, "tempo": 0}
    colors = {"L": "tab:red", "R": "tab:green"}
    for kind, y in lanes.items():
        for s in SIDES:
            for (a, b) in ep[kind][s]:
                a2.barh(y, t[min(b, n - 1)] - t[a], left=t[a], height=0.8, color=colors[s], alpha=.6)
                a2.text(t[a], y, f" {kind} {s}", fontsize=7, va="center")
    for (a, b) in ep["close_quarters"]:
        a2.barh(3, t[min(b, n - 1)] - t[a], left=t[a], height=0.8, color="purple", alpha=.5); a2.text(t[a], 3, " cuerpo a cuerpo", fontsize=7, va="center")
    for s in SIDES:
        for (a, b) in ep["cornered"][s]:
            a2.barh(4, t[min(b, n - 1)] - t[a], left=t[a], height=0.8, color=colors[s], alpha=.3, hatch="//"); a2.text(t[a], 4, f" encerrona {s}", fontsize=7, va="center")
    a2.set_yticks([0, 1, 2, 3, 4]); a2.set_yticklabels(["tempo", "rompe", "presion", "c. a c.", "encerrona"], fontsize=8)
    a2.set_ylim(-0.6, 4.6); a2.axvline(0, color="orange", lw=2, alpha=.7); a2.set_xlabel("t (s respecto al tocado)")
    a2.set_xlim(t[0], t[-1])
    fig.tight_layout()
    if out_png:
        fig.savefig(out_png, dpi=110); plt.close(fig)
    return fig


# ----------------------------------------------------------------------------------------------- 5) lote
def run_folder(folder: Path, verbose=False) -> pd.DataFrame:
    idx = pd.read_csv(folder / "index.csv")
    idx = idx[idx["status"].isin(["ok", "cached"])]
    rows = []
    for _, r in idx.iterrows():
        p = folder / f"{r.clip_id}.npz"
        if not p.is_file():
            continue
        try:
            s = D.load_sample(p)
            for d in distance_stats(s, r):
                d["folder"] = folder.name
                rows.append(d)
        except Exception as e:
            if verbose:
                print("ERR", r.clip_id, repr(e))
            rows.append({"clip_id": r.clip_id, "folder": folder.name, "error": repr(e)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ROOT = Path(os.environ.get("FENCINGLY_WORK", "work")) / "npz_media"
    OUT = Path(__file__).parent
    dfs = [run_folder(ROOT / f, verbose=True) for f in ["foil", "foil_Alice_Volpi", "sabre", "epee", "fencer_Yannick_Borel"]]
    df = pd.concat(dfs, ignore_index=True)
    # los npz de foil y foil_Alice_Volpi pueden repetir clip -> quitar duplicados por (clip_id, side)
    df = df.drop_duplicates(subset=["clip_id", "side"], keep="first")
    df.to_csv(OUT / "distance_stats.csv", index=False)
    print(df.shape, "errores:", df["error"].notna().sum() if "error" in df else 0)
