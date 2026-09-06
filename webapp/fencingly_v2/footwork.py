"""footwork.py - Lo que un entrenador mira en los PIES y el CUERPO: fases de pies por frame (guardia, paso adelante /
atras, fondo, recuperacion, flecha, balestra, cruce), geometria de la guardia, calidad del fondo y ritmo; por
frame (footwork_frames), por clip y tirador (footwork_stats) y figura (plot_footwork).

Convenciones (heredadas de fencingly_v2): poses (T, 2, 17, 3) [x/W, y/H, conf] con NaN a 30 fps tras
dataset.prepare (x en coordenadas de pista); tirador 0 = L (izquierda de la imagen, mira a +x), 1 = R (mira a -x).
El tocado (primera luz) esta en end = T - 1 - round(0.3 * fps).

Unidades internas (vista CANONICA, el tirador mira a +x, coordenadas ISOTROPAS en fraccion de la altura H de la
imagen, x_iso = x * W / H): longitudes en 'L' = longitud de pierna (cadera-rodilla + rodilla-tobillo, mediana del
clip), velocidades en L/s, angulos en grados.

Metodo de fases: los tobillos se re-asignan por CONTINUIDAD (YOLO intercambia izq/der en perfil casi al azar) ->
pie delantero = tobillo mas adelantado en guardia -> un pie esta 'en vuelo' cuando su tobillo se mueve (histeresis
sobre la velocidad) y 'en apoyo' cuando esta quieto -> cada vuelo se clasifica por su desplazamiento neto, el pie
que lo hace, lo que hace el otro pie (apoyo / vuelo simultaneo = salto) y si las piernas se cruzan; reglas
explicitas + suavizado de etiquetas cortas. La lista de eventos agrupa paso+fondo (paso-fondo) y salto+fondo
(balestra).
"""
from __future__ import annotations
import sys, json, math
from pathlib import Path
import numpy as np
import pandas as pd

from . import dataset as D  # noqa: E402
from . import rules_fie as RF

NOSE, L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI, L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
SIDES = ("L", "R")
FACING = {"L": 1.0, "R": -1.0}
CONF_MIN = 0.30
PHASES = ["guardia", "paso_adelante", "paso_atras", "fondo", "recuperacion", "flecha", "balestra", "cruce", "carrera", "cuerpo_a_cuerpo", "nd"]
PHASE_COLOR = {"guardia": "#d9d9d9", "paso_adelante": "#4daf4a", "paso_atras": "#377eb8", "fondo": "#e41a1c",
               "recuperacion": "#ff7f00", "flecha": "#984ea3", "balestra": "#f781bf", "cruce": "#a65628", "carrera": "#999933",
               "cuerpo_a_cuerpo": "#66c2a5", "nd": "#ffffff"}
# v3: prioridad para desempatar el voto de la fase en la ventana alrededor de la luz
PHASE_PRIORITY = ["fondo", "recuperacion", "paso_adelante", "paso_atras", "balestra", "carrera", "flecha", "cruce", "cuerpo_a_cuerpo", "guardia", "nd"]

PARAMS = dict(
    med_win=5,            # mediana sobre posiciones (frames) anti-swap residual
    smooth=3,             # media movil sobre velocidades
    v_fly_on=1.3,         # L/s: el tobillo 'despega' (velocidad plana) -> pie en vuelo
    v_fly_off=0.6,        # L/s: histeresis para 'aterrizar'
    min_flight_disp=0.10, # L: desplazamiento neto minimo de un vuelo para contar como paso (si no, ruido/ajuste)
    lunge_disp=0.40,      # L: desplazamiento del pie delantero >= -> candidato a fondo
    lunge_width=1.05,     # L: anchura de pies al aterrizar >= -> fondo (un paso largo deja ~0.8-0.95)
    lunge_hip_v=0.9,      # L/s: velocidad de cadera pico durante el vuelo del pie delantero (fondo real: > 1.5)
    long_step_disp=0.30,  # L: paso largo + anchura + cadera rapida = fondo corto
    back_move_frac=0.35,  # si el pie trasero avanza > 35 % de lo que avanza el delantero durante su vuelo, es carrera/paso, no fondo
    hold_min_s=0.17,      # s: tras aterrizar el pie delantero, si el trasero despega hacia delante antes de esto era un PASO largo, no un fondo
    follow_disp=0.25,     # L: desplazamiento del pie trasero que 'sigue' al delantero para considerarlo paso
    max_flight_disp=2.5,  # L: un vuelo con mas desplazamiento es un fallo de tracking -> 'nd'
    fleche_hip_v=1.6,     # L/s: cruce con cadera rapida y sostenida = flecha
    cross_margin=0.08,    # L: pie trasero por delante del delantero en >= -> cruce
    cross_min_frames=2,
    jump_overlap=3,       # frames con AMBOS pies en vuelo -> salto (balestra) si ademas suben (v3: 2 -> 3, evidencia fuerte)
    jump_rise=0.08,       # L: subida minima de ambos tobillos respecto a su apoyo (v3: 0.04 -> 0.08: el pie trasero que arrastra en un fondo no es un salto)
    jump_max_s=0.45,      # s: duracion maxima (union de ambos vuelos) de un salto; mas largo = carrera, no salto
    jump_max_dx=0.9,      # L: desplazamiento maximo de cada pie en un salto
    recov_window_s=1.2,   # s tras el aterrizaje del fondo en los que un movimiento que cierra la guardia es recuperacion
    hold_width=0.95,      # L: el 'fondo' se mantiene mientras la anchura siga >= (si no, ya esta recuperado)
    min_label_frames=2,   # suavizado: tramos de etiqueta mas cortos se funden con el vecino
    guard_s=0.5,          # primeros 0.5 s = guardia de referencia
    compound_gap_s=0.30,  # paso -> fondo con hueco <= -> paso-fondo
    dir_v=0.35,           # L/s: velocidad de cadera para 'se desplaza' (cambios de sentido)
    accel_thr=2.5,        # L/s^2: aceleracion de cadera para contar un 'cambio de ritmo'
    prep_s=0.4,           # s antes del inicio del fondo para 'preparacion en movimiento'
    prep_v=0.35,          # L/s
    late_s=0.10, early_s=-0.40,  # aterrizaje del fondo respecto al tocado: tardio si > 0.10 s, temprano si < -0.40 s
    # --- v2: fondo por GEOMETRIA (postura de fondo mantenida >= pose_min_frames aunque el pie trasero haya avanzado)
    pose_width=1.05,      # L: anchura de pies >= (OBLIGATORIO)
    pose_hip_ratio=0.97,  # altura de cadera <= ratio x referencia (guardia) (v3: VOTO, 0.90 -> 0.97, ajustado en lotes 1-3 del gold)
    pose_knee_front=145,  # grados: rodilla delantera flexionada <          (voto 1) (v3: 135 -> 145, la rodilla 2D es ruidosa)
    pose_knee_back=150,   # grados: pierna trasera casi recta >=            (voto 2)
    pose_trunk=8.0,       # grados: tronco hacia delante >=                 (voto 3) (v3: 3 -> 8; fondo gold mediana 21, guardia 11)
    pose_min_votes=3,     # v3: 3 de 4 votos (rodilla del., pierna tras., tronco, cadera); v2: 2 de 3 con la cadera obligatoria
    pose_min_frames=3,
    pose_link_s=0.35,     # s: el vuelo del pie delantero que acaba como mucho esto antes del inicio de la postura es 'el fondo'
    # --- v2: tobillos estimados desde la rodilla (tibia mediana, direccion del frame valido mas cercano)
    est_tibia_max=1.6,    # tobillo a mas de 1.6 x tibia mediana de su rodilla = tracking del rival -> se estima
    # --- v2: flecha = cruce + cadera rapida + desplazamiento sostenido + tronco adelantado; si no, carrera / cruce
    fleche_disp=1.0,      # L: desplazamiento de cadera en fleche_win_s
    fleche_win_s=0.4,
    fleche_trunk=8.0,     # grados: tronco adelantado (mediana durante el cruce)
    # --- v3 (ajustado en el gold, lotes 1-3): la fase al tocar se VOTA en una ventana de frames alrededor de la luz
    touch_win=3,          # frames a cada lado de la luz: phase_at_touch = etiqueta mas frecuente en [-3, +3]
    # v3: en la postura de fondo la cadera es un VOTO mas (no obligatoria): en la mitad de los fondos del gold la cadera no
    # baja un 10 % (fondos cortos, camara alta/lejana, guardia ya baja); votos = rodilla del., pierna tras., tronco, cadera
    pose_hip_vote=True,
    pose_override=("paso_adelante", "guardia", "cruce", "carrera", "balestra", "paso_atras", "recuperacion"),  # etiquetas que la postura mantenida sobreescribe
    pose_static_hip_disp=0.0,   # L: postura sin vuelo detectado -> solo es fondo si la cadera NO retrocedio en los 0.5 s previos (0.25 empeoraba en lotes 1-3)
    recov_dw=0.15,        # L: la recuperacion debe cerrar la anchura al menos esto (y la postura de fondo debe haberse perdido)
    recov_keep_open=True, # los frames de la recuperacion con los pies aun abiertos (>= hold_width) siguen siendo fondo
    pose_hip_back_v=None, # L/s: cadera retrocediendo mas rapido que esto = retirada -> veto a la postura de fondo y fin del hold (None = sin veto)
    pose_link_min_dx=0.0, # L: desplazamiento minimo del vuelo del pie delantero para 'ser' el fondo de una postura mantenida
    cq_h=0.45,            # alturas (estatura): caderas de los dos tiradores a menos de esto = cuerpo a cuerpo
)


# ----------------------------------------------------------------------------------------------- utilidades
def _f(x, nd=4):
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


def _odd(k):
    k = max(1, int(k))
    return k if k % 2 else k + 1


def medfilt(x, k):
    k = _odd(k)
    if k <= 1 or len(x) < k:
        return np.asarray(x, np.float64).copy()
    xp = np.pad(np.asarray(x, np.float64), k // 2, mode="edge")
    return np.nanmedian(np.lib.stride_tricks.sliding_window_view(xp, k), axis=1)


def smooth(x, k):
    k = _odd(k)
    if k <= 1 or len(x) < k:
        return np.asarray(x, np.float64).copy()
    xp = np.pad(np.asarray(x, np.float64), k // 2, mode="edge")
    return np.convolve(xp, np.ones(k) / k, mode="valid")


def interp_nan(a):
    """Interpola NaN en el tiempo (eje 0), extremos con el vecino mas cercano. Devuelve copia y mascara original."""
    a = np.asarray(a, np.float64).copy()
    T = a.shape[0]
    flat = a.reshape(T, -1)
    t = np.arange(T)
    for j in range(flat.shape[1]):
        col = flat[:, j]; ok = np.isfinite(col)
        if 0 < ok.sum() < T:
            col[~ok] = np.interp(t[~ok], t[ok], col[ok])
        flat[:, j] = col
    return flat.reshape(a.shape)


def runs_of(mask):
    out = []; T = len(mask); t = 0
    while t < T:
        if mask[t]:
            a = t
            while t < T and mask[t]:
                t += 1
            out.append((a, t))
        else:
            t += 1
    return out


def angle_deg(a, b, c):
    """Angulo en b (grados) del triangulo a-b-c; arrays (..., 2)."""
    v1 = a - b; v2 = c - b
    cosang = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cosang, -1, 1)))


# ----------------------------------------------------------------------------------------------- senales
def fencer_signals(P: np.ndarray, side: str, fps: float, size, prm: dict = PARAMS, segment_id=None, supported=None) -> dict:
    """P (T, 17, 3) de un tirador (x de pista). Devuelve senales canonicas e isotropas en unidades de pierna."""
    T = P.shape[0]
    W, H = (size or [1280, 720])[:2]
    Q = P[:, :, :2].astype(np.float64).copy()
    Q[~(P[:, :, 2] >= CONF_MIN) | ~np.isfinite(Q).all(-1)] = np.nan
    Q[..., 0] = FACING[side] * Q[..., 0] * (W / H)          # canonica (+x = hacia el rival), isotropa (fraccion de H)
    valid_real = np.isfinite(Q[:, [L_ANK, R_ANK]]).all((1, 2)) & np.isfinite(Q[:, [L_HIP, R_HIP]]).all((1, 2))
    bounds = list(RF._segments(T, segment_id, supported))
    starts = {a for a, b in bounds}
    # --- v2: tobillos que faltan (conf < 0.3, cuerpo a cuerpo) o que saltan al rival -> estimados desde la rodilla
    ankle_est = np.zeros((T, 2), bool)
    for a, b in bounds:
        Q[a:b], ankle_est[a:b] = estimate_ankles(Q[a:b], prm)
    valid = np.isfinite(Q[:, [L_ANK, R_ANK], 0]).all(1) & np.isfinite(Q[:, [L_HIP, R_HIP], 0]).any(1)
    # --- re-asignacion izq/der de las piernas por continuidad (los labels de YOLO en perfil son ~azar)
    legs = np.stack([Q[:, [L_HIP, L_KNE, L_ANK]], Q[:, [R_HIP, R_KNE, R_ANK]]], axis=1)   # (T, 2, 3, 2)
    prev = None; swapped = np.zeros(T, bool)
    for t in range(T):
        if t in starts:
            prev = None
        cur = legs[t]
        if prev is not None and np.isfinite(cur[:, 1:, :]).all() and np.isfinite(prev[:, 1:, :]).all():
            c0 = np.linalg.norm(cur[:, 1:] - prev[:, 1:], axis=-1).sum()
            c1 = np.linalg.norm(cur[::-1, 1:] - prev[:, 1:], axis=-1).sum()
            if c1 < c0 * 0.8:
                legs[t] = cur[::-1]; swapped[t] = True
        if np.isfinite(legs[t][:, 1:, :]).all():
            prev = legs[t]
    hip = np.nanmean(legs[:, :, 0, :], axis=1)              # (T, 2) centro de caderas
    kne = legs[:, :, 1, :]; ank = legs[:, :, 2, :]           # (T, 2, 2) pista A / pista B
    sho = np.nanmean(Q[:, [L_SHO, R_SHO]], axis=1)
    # --- longitud de pierna
    leg = np.linalg.norm(legs[:, :, 0] - legs[:, :, 1], axis=-1) + np.linalg.norm(legs[:, :, 1] - legs[:, :, 2], axis=-1)
    Lleg = float(np.nanmedian(leg))
    torso = float(np.nanmedian(np.linalg.norm(sho - hip, axis=1)))
    if not (np.isfinite(Lleg) and Lleg > 0.02):
        Lleg = 1.9 * torso if np.isfinite(torso) and torso > 0.01 else 0.25
    # --- interpolar y filtrar
    def filtered(x):
        return RF._segment_apply(x, lambda a: medfilt_nd(interp_nan(a), prm["med_win"]), segment_id, supported)
    hipf = filtered(hip); ankf = filtered(ank)
    knef = filtered(kne); shof = filtered(sho)
    nosef = filtered(Q[:, NOSE])
    # --- pie delantero = pista mas adelantada en guardia (primeros 0.5 s), si no en todo el clip
    g1 = max(2, int(round(prm["guard_s"] * fps)))
    # v2: pie delantero = pista mas adelantada la MAYOR parte del clip (en florete el cruce de piernas hacia delante es
    # ilegal y muy raro); la v1 usaba solo los primeros 0.5 s y fallaba si el clip empieza en plena accion -> 'flechas' falsas
    dxg = np.nanmedian(ankf[:, 0, 0] - ankf[:, 1, 0])
    if not np.isfinite(dxg):
        dxg = np.nanmedian(ankf[:g1, 0, 0] - ankf[:g1, 1, 0])
    fi, bi = (0, 1) if (np.isnan(dxg) or dxg >= 0) else (1, 0)
    dt = 1.0 / fps
    def vel(x):
        return RF._segment_apply(RF._gradient(x, fps, segment_id, supported), lambda a: smooth(a, prm["smooth"]), segment_id, supported) / Lleg
    fa, ba = ankf[:, fi], ankf[:, bi]
    fk, bk = knef[:, fi], knef[:, bi]
    S = dict(T=T, fps=fps, Lleg=Lleg, torso=torso, valid=valid, valid_real=valid_real, ankle_est=ankle_est.any(1), swapped=swapped, side=side,
             hip=hipf, sho=shof, nose=nosef, fa=fa, ba=ba, fk=fk, bk=bk,
             hip_vx=vel(hipf[:, 0]), hip_vy=vel(hipf[:, 1]),
             fa_vx=vel(fa[:, 0]), fa_vy=vel(fa[:, 1]), ba_vx=vel(ba[:, 0]), ba_vy=vel(ba[:, 1]))
    S["fa_speed"] = np.hypot(S["fa_vx"], S["fa_vy"]); S["ba_speed"] = np.hypot(S["ba_vx"], S["ba_vy"])
    S["width"] = (fa[:, 0] - ba[:, 0]) / Lleg                                 # anchura de pies (L), < 0 = cruzados
    S["knee_front"] = angle_deg(hipf, fk, fa); S["knee_back"] = angle_deg(hipf, bk, ba)
    S["shin_front"] = (fk[:, 0] - fa[:, 0]) / Lleg      # v2: rodilla delantera respecto al tobillo (L); >= -0.12 = tibia vertical/adelantada (rodilla flexionada)
    S["shin_back"] = (bk[:, 0] - ba[:, 0]) / Lleg
    anky = 0.5 * (fa[:, 1] + ba[:, 1])
    S["hip_height"] = (anky - hipf[:, 1]) / Lleg                                # altura de cadera sobre tobillos (L)
    S["trunk_lean"] = np.degrees(np.arctan2(shof[:, 0] - hipf[:, 0], hipf[:, 1] - shof[:, 1]))   # + = hacia el rival
    S["head_lean"] = (nosef[:, 0] - hipf[:, 0]) / Lleg
    span = np.where(np.abs(fa[:, 0] - ba[:, 0]) > 0.05 * Lleg, fa[:, 0] - ba[:, 0], np.nan)
    S["weight"] = (hipf[:, 0] - ba[:, 0]) / span                                # 0 = sobre el pie trasero, 1 = delantero
    # v2: altura de cadera de referencia (guardia) para la postura de fondo: mediana de los primeros 0.5 s validos, o el
    # percentil 60 del clip si el tirador ya empieza abierto (evita usar un fondo como referencia)
    hh = S["hip_height"]
    h0 = hh[:g1][valid[:g1]]; w0 = S["width"][:g1][valid[:g1]]
    h_first = float(np.nanmedian(h0)) if len(h0) >= 3 else np.nan
    h_all = float(np.nanpercentile(hh[valid], 60)) if valid.sum() >= 3 else np.nan
    open0 = len(w0) >= 3 and float(np.nanmedian(w0)) >= prm["pose_width"]
    S["hip_ref"] = h_first if (np.isfinite(h_first) and not open0) else (h_all if np.isfinite(h_all) else h_first)
    S["hip_ref_src"] = "guardia" if (np.isfinite(h_first) and not open0) else "p60"
    return S


def medfilt_nd(a, k):
    a = np.asarray(a, np.float64)
    out = a.copy()
    flat = out.reshape(a.shape[0], -1)
    for j in range(flat.shape[1]):
        flat[:, j] = medfilt(flat[:, j], k)
    return flat.reshape(a.shape)


def estimate_ankles(Q: np.ndarray, prm: dict = PARAMS) -> tuple[np.ndarray, np.ndarray]:
    """v2. Para cada pierna, si el tobillo falta (conf < CONF_MIN) o esta a mas de est_tibia_max x tibia mediana de su
    rodilla (tobillo del rival en cuerpo a cuerpo), se estima como rodilla + tibia_mediana * direccion del frame valido
    mas cercano. Q (T, 17, 2) canonica (NaN = no valido). Devuelve Q modificada y mascara (T, 2) de tobillos estimados."""
    T = Q.shape[0]
    est = np.zeros((T, 2), bool)
    for j, (k_i, a_i) in enumerate(((L_KNE, L_ANK), (R_KNE, R_ANK))):
        kne, ank = Q[:, k_i], Q[:, a_i]
        v = ank - kne
        ok = np.isfinite(v).all(1)
        if ok.sum() < 3:
            continue
        tib = float(np.nanmedian(np.linalg.norm(v[ok], axis=1)))
        if not (np.isfinite(tib) and tib > 1e-3):
            continue
        bad = ok & (np.linalg.norm(np.where(ok[:, None], v, 0.0), axis=1) > prm["est_tibia_max"] * tib)
        good = ok & ~bad
        need = np.isfinite(kne).all(1) & (~np.isfinite(ank).all(1) | bad)
        if not need.any() or good.sum() < 2:
            continue
        gi = np.where(good)[0]
        u = v[gi] / np.maximum(np.linalg.norm(v[gi], axis=1, keepdims=True), 1e-9)
        max_gap = int(round(prm.get("est_max_gap_s", 0.5) * 30))
        for t in np.where(need)[0]:
            n = gi[np.abs(gi - t).argmin()]                     # frame valido mas cercano -> direccion de la tibia
            if abs(int(n) - int(t)) > max_gap:
                Q[t, a_i] = np.nan                              # pies fuera de plano mucho tiempo: no inventar -> nd
                continue
            Q[t, a_i] = kne[t] + tib * u[gi.searchsorted(n)]
            est[t, j] = True
    return Q, est


# ----------------------------------------------------------------------------------------------- vuelos y fases
def flights(speed: np.ndarray, pos_x: np.ndarray, valid: np.ndarray, prm: dict) -> list[dict]:
    """Tramos en los que el tobillo esta en vuelo (histeresis sobre la velocidad). Devuelve dicts (a, b, dx, peak)."""
    T = len(speed); on = False; fly = np.zeros(T, bool)
    for t in range(T):
        on = (speed[t] >= prm["v_fly_on"]) if not on else (speed[t] >= prm["v_fly_off"])
        fly[t] = on and valid[t]
    out = []
    for a, b in runs_of(fly):
        a0 = max(0, a - 1); b0 = min(T - 1, b)                       # posicion justo antes de despegar / al aterrizar
        dx = pos_x[b0] - pos_x[a0]
        out.append(dict(a=a, b=b, dx=dx, peak=float(speed[a:b].max()), path=float(np.abs(np.diff(pos_x[a0:b0 + 1])).sum())))
    return out


def cross_type(S: dict, a: int, b: int, dx: float, prm: dict = PARAMS) -> tuple[str, float, float]:
    """v2. Tipo de un vuelo [a, b) con CRUCE de piernas: 'flecha' si la cadera va rapida (pico >= fleche_hip_v L/s), se
    desplaza >= fleche_disp L en fleche_win_s alrededor del cruce y el tronco va adelantado (mediana >= fleche_trunk);
    'carrera' si la cadera va rapida hacia delante pero no cumple lo demas; 'cruce' (pas croise) en otro caso.
    Devuelve (tipo, pico de v cadera, desplazamiento maximo de cadera en la ventana)."""
    T, fps, L = S["T"], S["fps"], S["Lleg"]
    seg = slice(a, max(a + 1, b))
    hv_peak = float(np.max(S["hip_vx"][seg]))
    win = max(1, int(round(prm["fleche_win_s"] * fps)))
    hx = S["hip"][:, 0] / L
    disp = 0.0
    for t0 in range(max(0, a - win), min(T - 1, max(a + 1, b))):
        disp = max(disp, hx[min(T - 1, t0 + win)] - hx[t0])
    if dx <= 0 or hv_peak < prm["fleche_hip_v"]:
        return ("cruce", hv_peak, disp)
    trunk = float(np.nanmedian(S["trunk_lean"][seg]))
    if disp >= prm["fleche_disp"] and trunk >= prm["fleche_trunk"]:
        return ("flecha", hv_peak, disp)
    return ("carrera", hv_peak, disp)


def lunge_pose_mask(S: dict, prm: dict = PARAMS) -> np.ndarray:
    """v2. Postura de FONDO por geometria en cada frame: anchura >= pose_width L, rodilla delantera < pose_knee_front,
    pierna trasera > pose_knee_back, cadera <= pose_hip_ratio x referencia de guardia, tronco >= pose_trunk."""
    with np.errstate(invalid="ignore"):
        m = (S["width"] >= prm["pose_width"]) & S["valid"]
        hip_ok = np.ones(len(m), bool)
        if np.isfinite(S.get("hip_ref", np.nan)):
            hip_ok = S["hip_height"] <= prm["pose_hip_ratio"] * S["hip_ref"]
        votes = ((S["knee_front"] < prm["pose_knee_front"]).astype(int) + (S["knee_back"] >= prm["pose_knee_back"]).astype(int)
                 + (S["trunk_lean"] >= prm["pose_trunk"]).astype(int))
        if prm.get("pose_hip_vote", False):
            votes = votes + hip_ok.astype(int)                  # v3: la cadera es un voto mas (4 votos posibles)
        else:
            m &= hip_ok                                         # v2: cadera obligatoria
        m &= votes >= prm["pose_min_votes"]
        vback = prm.get("pose_hip_back_v")
        if vback:                                               # v3: cadera retrocediendo = retirada, no fondo (veto)
            m &= ~(smooth(S["hip_vx"], 5) < -float(vback))
    return np.asarray(m, bool)


def label_fencer(S: dict, end: int, prm: dict = PARAMS) -> tuple[np.ndarray, list[dict]]:
    """Etiqueta de fase por frame y lista de eventos (inicio, fin, tipo, amplitud) para un tirador."""
    T, fps, L = S["T"], S["fps"], S["Lleg"]
    lab = np.array(["guardia"] * T, dtype=object)
    lab[~S["valid"]] = "nd"
    ev = []
    F_f = flights(S["fa_speed"], S["fa"][:, 0] / L, S["valid"], prm)
    F_b = flights(S["ba_speed"], S["ba"][:, 0] / L, S["valid"], prm)
    width = S["width"]; hv = S["hip_vx"]
    fa_y, ba_y = S["fa"][:, 1] / L, S["ba"][:, 1] / L
    # --- 1) saltos (balestra): ambos pies en vuelo a la vez (breve, ambos hacia delante y cortos) y ambos tobillos suben
    used_f, used_b = set(), set()
    max_jump = int(round(prm["jump_max_s"] * fps)); hold = int(round(prm["hold_min_s"] * fps))
    for i, f in enumerate(F_f):
        for j, g in enumerate(F_b):
            a, b = max(f["a"], g["a"]), min(f["b"], g["b"])
            union = max(f["b"], g["b"]) - min(f["a"], g["a"])
            if b - a >= prm["jump_overlap"] and union <= max_jump and 0 <= f["dx"] <= prm["jump_max_dx"] and 0 <= g["dx"] <= prm["jump_max_dx"]:
                a0 = max(0, min(f["a"], g["a"]) - 1)
                rise_f = fa_y[a0] - fa_y[a:b].min(); rise_b = ba_y[a0] - ba_y[a:b].min()
                if rise_f >= prm["jump_rise"] and rise_b >= prm["jump_rise"]:
                    a1, b1 = min(f["a"], g["a"]), max(f["b"], g["b"])
                    lab[a1:b1] = "balestra"
                    ev.append(dict(start=a1, end=b1, type="balestra", amp=float(max(f["dx"], g["dx"])), foot="ambos"))
                    used_f.add(i); used_b.add(j)
    # --- 2) vuelos del pie delantero
    lunges = []
    for i, f in enumerate(F_f):
        if i in used_f or abs(f["dx"]) < prm["min_flight_disp"] and f["path"] < 2 * prm["min_flight_disp"]:
            continue
        a, b = f["a"], f["b"]; b0 = min(T - 1, b)
        seg = slice(a, max(a + 1, b))
        cross = width[seg] < -prm["cross_margin"]
        crossed = any(bb - aa >= prm["cross_min_frames"] for aa, bb in runs_of(cross))
        hv_peak = float(np.max(hv[seg]))
        a0 = max(0, a - 1)
        dx_back = (S["ba"][b0, 0] - S["ba"][a0, 0]) / L               # el pie trasero tambien avanza durante el vuelo? (carrera)
        back_moving = f["dx"] > 0 and dx_back > prm["back_move_frac"] * f["dx"]
        w_land = float(np.nanmedian(width[b0:min(T, b0 + 3)]))
        if abs(f["dx"]) > prm["max_flight_disp"]:
            lab[a:b] = "nd"; continue                                # salto de tracking (tobillo del rival / fuera de plano)
        if f["dx"] > 0 and back_moving and w_land >= prm["lunge_width"]:
            # paso-fondo lanzado: el pie trasero da su paso mientras el delantero ya vuela; el tramo del vuelo delantero
            # posterior al aterrizaje del trasero es el fondo si por si solo tiene longitud de fondo
            over = [g for g in F_b if g["a"] < b and g["b"] > a and g["dx"] > 0]
            if over:
                bl = max(g["b"] for g in over)
                dx_rest = (S["fa"][b0, 0] - S["fa"][min(b0, bl), 0]) / L
                if a + 2 <= bl <= b0 - 2 and dx_rest >= prm["lunge_disp"]:
                    lab[a:bl] = "paso_adelante"
                    ev.append(dict(start=a, end=bl, type="paso_adelante", amp=float(f["dx"] - dx_rest), foot="delantero", v_peak_hip=hv_peak))
                    lab[bl:b] = "fondo"
                    e = dict(start=bl, end=b, type="fondo", amp=float(dx_rest), foot="delantero", v_peak_foot=f["peak"], v_peak_hip=hv_peak, width_land=w_land)
                    ev.append(e); lunges.append(e)
                    continue
        if f["dx"] > 0:
            is_lunge = (not back_moving) and ((f["dx"] >= prm["lunge_disp"] and (w_land >= prm["lunge_width"] or hv_peak >= prm["lunge_hip_v"]))
                                              or (f["dx"] >= prm["long_step_disp"] and w_land >= prm["lunge_width"] and hv_peak >= prm["lunge_hip_v"]))
            if is_lunge:
                # el pie trasero despega hacia delante justo tras aterrizar -> era un paso largo (avance), no un fondo
                h1 = min(T, b0 + 1 + hold)
                follow = [g for g in F_b if b0 - 1 <= g["a"] < h1 and g["dx"] >= prm["follow_disp"]]
                if follow and h1 < T:
                    is_lunge = False
            if is_lunge:
                lab[a:b] = "fondo"
                e = dict(start=a, end=b, type="fondo", amp=float(f["dx"]), foot="delantero", v_peak_foot=f["peak"], v_peak_hip=hv_peak, width_land=w_land)
                ev.append(e); lunges.append(e)
            elif crossed:
                typ, hv_peak, disp = cross_type(S, a, b, f["dx"], prm)
                lab[a:b] = typ
                ev.append(dict(start=a, end=b, type=typ, amp=float(f["dx"]), foot="delantero", v_peak_hip=hv_peak, hip_disp=disp))
            elif abs(f["dx"]) >= prm["min_flight_disp"]:
                lab[a:b] = "paso_adelante"
                ev.append(dict(start=a, end=b, type="paso_adelante", amp=float(f["dx"]), foot="delantero", v_peak_hip=hv_peak))
        else:
            if crossed:
                lab[a:b] = "cruce"
                ev.append(dict(start=a, end=b, type="cruce", amp=float(f["dx"]), foot="delantero", v_peak_hip=hv_peak))
            elif abs(f["dx"]) >= prm["min_flight_disp"]:
                lab[a:b] = "paso_atras"
                ev.append(dict(start=a, end=b, type="paso_atras", amp=float(f["dx"]), foot="delantero", v_peak_hip=hv_peak))
    # --- 3) vuelos del pie trasero
    for j, g in enumerate(F_b):
        if j in used_b or (abs(g["dx"]) < prm["min_flight_disp"] and g["path"] < 2 * prm["min_flight_disp"]):
            continue
        a, b = g["a"], g["b"]
        seg = slice(a, max(a + 1, b))
        cross = width[seg] < -prm["cross_margin"]
        crossed = any(bb - aa >= prm["cross_min_frames"] for aa, bb in runs_of(cross))
        hv_peak = float(np.max(hv[seg])) if g["dx"] > 0 else float(np.min(hv[seg]))
        if lab[a:b].tolist().count("fondo") > (b - a) // 2:
            continue                                            # ya etiquetado por el pie delantero (fondo)
        disp = None
        if crossed:
            typ, hv_peak, disp = cross_type(S, a, b, g["dx"], prm)
        elif g["dx"] > 0:
            typ = "paso_adelante"
        else:
            typ = "paso_atras"
        free = lab[a:b] == "guardia"
        lab[a:b][free] = typ
        ev.append(dict(start=a, end=b, type=typ, amp=float(g["dx"]), foot="trasero", v_peak_hip=hv_peak, hip_disp=disp))
    # --- 3b) v2: FONDO por GEOMETRIA: postura de fondo mantenida >= pose_min_frames aunque el pie trasero haya avanzado
    #        (paso-fondo lanzado / fondo en carrera). El vuelo del pie delantero que aterriza justo antes es 'el fondo'.
    pose = lunge_pose_mask(S, prm)
    S["lunge_pose"] = pose
    link = int(round(prm["pose_link_s"] * fps))
    carrera_flights = set()
    for a, b in runs_of(pose):
        if b - a < prm["pose_min_frames"]:
            continue
        if any(e["start"] <= b and e["end"] >= a - link for e in lunges):
            continue                                            # ya lo vio el detector por vuelo
        if (lab[a:b] == "fondo").mean() > 0.5:
            continue                                            # fondo anterior aun mantenido
        cands = [f for i, f in enumerate(F_f) if i not in used_f and f["dx"] >= max(1e-9, prm.get("pose_link_min_dx", 0.0)) and a - link <= f["b"] <= b and f["a"] <= a and abs(f["dx"]) <= prm["max_flight_disp"]]
        jumps = [x for x in ev if x["type"] == "balestra" and a - link <= x["end"] <= b and x["start"] <= a]
        f = max(cands, key=lambda f: f["b"]) if cands else None
        if f is not None:
            start, land, amp, vpk = f["a"], f["b"], float(f["dx"]), f["peak"]
        elif jumps:                                             # salto que aterriza en postura de fondo = balestra-fondo fundido
            j = jumps[-1]
            start = land = j["end"]; amp = float(j["amp"]); vpk = float(np.nanmax(S["fa_speed"][j["start"]:max(j["start"] + 1, j["end"])]))
        else:                                                   # postura sin vuelo detectado (nd / inicio del clip): sin longitud
            a0 = max(0, a - link)
            # v3: sin vuelo, la postura solo es fondo si la cadera AVANZO antes (si no, es una guardia ancha y baja)
            h0 = max(0, a - int(round(0.5 * fps)))
            hip_adv = (S["hip"][a, 0] - S["hip"][h0, 0]) / L if a > 0 else float("inf")
            if a > 0 and hip_adv < prm.get("pose_static_hip_disp", 0.0):
                continue
            start, land = a, a
            amp = float("nan"); vpk = float(np.nanmax(S["fa_speed"][a0:a + 1]))
        land = min(T - 1, land)
        hv_peak = float(np.max(hv[max(0, start - 1):max(start + 1, land)]))
        back_adv = [g for j, g in enumerate(F_b) if j not in used_b and g["dx"] >= prm["follow_disp"] and g["a"] < land + hold and g["b"] > start - 1]
        over = tuple(prm.get("pose_override", ("paso_adelante", "guardia", "cruce", "carrera")))
        for t in range(start, b):
            if lab[t] in over or (lab[t] == "nd" and S["valid"][t]):
                lab[t] = "fondo"
        ev[:] = [x for x in ev if not (x["foot"] == "delantero" and x["type"] in ("paso_adelante", "cruce", "carrera") and x["start"] == start)]
        e = dict(start=start, end=land, type="fondo", amp=amp, foot="delantero", v_peak_foot=vpk, v_peak_hip=hv_peak,
                 width_land=float(np.nanmedian(width[land:min(T, land + 3)])), geom=True, pose_start=a, pose_end=b)
        if back_adv:
            e["compound_hint"] = "carrera"
            for g in back_adv:
                carrera_flights.add((g["a"], g["b"]))
        ev.append(e); lunges.append(e)
    # --- 4) fondo: mantener la posicion hasta que empiece la recuperacion; recuperacion = primer movimiento que
    #        cierra la guardia dentro de recov_window_s tras el aterrizaje
    ev.sort(key=lambda e: e["start"])
    for e in lunges:
        land = e["end"]; lim = min(T, land + int(round(prm["recov_window_s"] * fps)))
        carrera = e.get("compound_hint") == "carrera"
        in_carrera_flight = np.zeros(T, bool)
        if carrera:
            for ga, gb in carrera_flights:
                in_carrera_flight[ga:gb] = True
        # v2: primero hasta donde se MANTIENE la postura (pies abiertos, sin otro movimiento); la recuperacion debe empezar
        #     mientras el fondo aun se mantiene (antes, un paso atras 0.7 s despues se llamaba 'recuperacion')
        t = land
        over = tuple(prm.get("pose_override", ()))
        vback = prm.get("pose_hip_back_v")
        hvs = smooth(hv, 5) if vback else None
        while t < lim:
            if vback and t > land and hvs[t] < -float(vback) and lab[t] != "nd":
                break                                           # v3: la cadera retrocede -> el fondo ha terminado
            if lab[t] in ("fondo", "nd"):
                t += 1
            elif lab[t] == "guardia" and width[t] >= prm["hold_width"]:
                lab[t] = "fondo"; t += 1
            elif carrera and lab[t] == "paso_adelante" and in_carrera_flight[t] and width[t] >= prm["hold_width"]:
                lab[t] = "fondo"; t += 1                        # el pie trasero sigue (carrera) pero los pies siguen abiertos
            elif pose[t] and lab[t] in over:
                lab[t] = "fondo"; t += 1                        # v3: la postura de fondo se mantiene aunque un pie se ajuste
            else:
                break
        hold_end = t
        rec = None
        for x in ev:
            if x is e or x["start"] < land - 1 or x["start"] >= lim or x["start"] > hold_end + 1 or x["type"] in ("fondo", "balestra", "flecha", "carrera"):
                continue
            if x["foot"] == "trasero" and (x["start"], x["end"]) in carrera_flights:
                continue                                        # el pie trasero que sigue en el fondo en carrera no es recuperacion
            if (x["foot"] == "delantero" and x["amp"] < 0) or (x["foot"] == "trasero" and x["amp"] > 0):
                # v3: solo es recuperacion si de verdad CIERRA la guardia (anchura baja >= recov_dw) y la postura se pierde
                xa, xb = max(0, x["start"] - 1), min(T - 1, x["end"])
                dw = width[xb] - width[xa]
                if dw > -prm.get("recov_dw", 0.0) or pose[xb]:
                    continue
                rec = x; break
        if rec:
            rec["type"] = "recuperacion"; rec["dir"] = "atras" if rec["foot"] == "delantero" else "adelante"
            r0 = rec["start"]
            if prm.get("recov_keep_open", False):
                # v3: mientras los pies sigan abiertos (>= hold_width) la postura sigue siendo fondo; la recuperacion empieza
                #     cuando la guardia se cierra de verdad
                while r0 < rec["end"] and width[r0] >= prm["hold_width"]:
                    lab[r0] = "fondo" if lab[r0] != "nd" else lab[r0]; r0 += 1
            lab[r0:rec["end"]][lab[r0:rec["end"]] != "nd"] = "recuperacion"
            e["recovery_start"] = rec["start"]; e["recovery_end"] = rec["end"]; e["recovery_dir"] = rec["dir"]
        e["land"] = land
    # --- 5) suavizado de tramos cortos
    lab = smooth_labels(lab, prm["min_label_frames"])
    # --- 6) eventos compuestos: paso -> fondo (paso-fondo), balestra -> fondo
    gap = int(round(prm["compound_gap_s"] * fps))
    for e in lunges:
        prev = [x for x in ev if x["end"] <= e["start"] + 1 and x["start"] < e["start"] and e["start"] - x["end"] <= gap and x["type"] in ("paso_adelante", "balestra")]
        if e.get("compound_hint") == "carrera":
            e["compound"] = "carrera"                           # v2: fondo en carrera (el pie trasero avanza durante / justo tras el vuelo)
        elif prev:
            e["compound"] = "balestra_fondo" if prev[-1]["type"] == "balestra" else "paso_fondo"
        else:
            e["compound"] = "fondo"
    return lab, ev


def smooth_labels(lab: np.ndarray, min_len: int) -> np.ndarray:
    lab = lab.copy(); T = len(lab)
    changed = True
    while changed:
        changed = False
        t = 0
        while t < T:
            a = t
            while t < T and lab[t] == lab[a]:
                t += 1
            if t - a < min_len and lab[a] not in ("nd",):
                left = lab[a - 1] if a > 0 else None; right = lab[t] if t < T else None
                new = left if left is not None else right
                if new is not None and new != lab[a]:
                    lab[a:t] = new; changed = True
    return lab


# ----------------------------------------------------------------------------------------------- API
LEG_L = [L_HIP, L_KNE, L_ANK]; LEG_R = [R_HIP, R_KNE, R_ANK]


def fix_leg_swaps_raw(sample: dict, ratio: float = 0.8) -> tuple[dict, np.ndarray]:
    """Re-asigna izq/der de las PIERNAS (cadera, rodilla, tobillo) por continuidad sobre las poses CRUDAS (antes de
    dataset.prepare, que interpola sobre los frames duplicados y convertiria un swap en un 'cruce' suave). Devuelve
    una copia de la muestra y la mascara (T0, 2) de frames intercambiados."""
    poses = np.asarray(sample["poses"], np.float32).copy()
    W, H = (sample.get("meta", {}).get("size") or [1280, 720])[:2]
    T0 = poses.shape[0]
    swapped = np.zeros((T0, 2), bool)
    meta = sample.get("meta") or {}
    cuts = set(meta.get("prepared_cuts" if sample.get("prepared") else "cuts") or [])
    for a, b in meta.get("nd_segments") or []:
        cuts.update((a, b))
    for i in range(2):
        prev = None
        for t in range(T0):
            if t in cuts:
                prev = None
            cur = poses[t, i]
            ok = (cur[[L_KNE, L_ANK, R_KNE, R_ANK], 2] >= CONF_MIN).all() and np.isfinite(cur[[L_KNE, L_ANK, R_KNE, R_ANK], 0]).all()
            if not ok:
                continue
            a = cur[[L_KNE, L_ANK], :2] * [W / H, 1.0]; b = cur[[R_KNE, R_ANK], :2] * [W / H, 1.0]
            if prev is not None:
                pa, pb = prev
                c0 = np.linalg.norm(a - pa, axis=1).sum() + np.linalg.norm(b - pb, axis=1).sum()
                c1 = np.linalg.norm(b - pa, axis=1).sum() + np.linalg.norm(a - pb, axis=1).sum()
                if c1 < ratio * c0:
                    poses[t, i, LEG_L + LEG_R] = cur[LEG_R + LEG_L]
                    swapped[t, i] = True
                    a, b = b, a
            prev = (a, b)
    out = dict(sample); out["poses"] = poses
    return out, swapped


def analyze(sample: dict, prm: dict = PARAMS) -> dict:
    sample, raw_swapped = fix_leg_swaps_raw(sample)
    poses, lights, _a, fps = D.prepare(sample)
    T = poses.shape[0]
    timing = RF._sample_timing(sample, T, fps)
    end = timing["end"]
    size = sample.get("meta", {}).get("size") or [1280, 720]
    masks = RF._joint_masks(poses, timing["time_reliability"])
    out = {"T": T, "fps": fps, **timing, "sides": {}, "raw_swapped": raw_swapped, "measurement_masks": masks}
    for i, s in enumerate(SIDES):
        S = fencer_signals(poses[:, i], s, fps, size, prm, segment_id=timing["segment_id"], supported=timing["supported"])
        lab = np.full(T, "nd", dtype=object); ev = []
        S["lunge_pose"] = np.zeros(T, bool)
        for a, b in RF._segments(T, timing["segment_id"], timing["supported"]):
            part = {k: v[a:b].copy() if isinstance(v, np.ndarray) and len(v) == T else v for k, v in S.items()}
            part["T"] = b - a
            labels, events = label_fencer(part, int(np.clip(end - a, 0, b - a - 1)), prm)
            lab[a:b] = labels
            S["lunge_pose"][a:b] = part["lunge_pose"]
            for e in events:
                for key in ("start", "end", "land", "pose_start", "pose_end", "recovery_start", "recovery_end"):
                    if key in e:
                        e[key] += a
                ev.append(e)
        S["label_raw"] = lab.copy()
        S["phase_valid"] = masks["phase"][:, i] & S["valid_real"] & ~S["ankle_est"]
        S["phase_observed"] = S["phase_valid"] & masks["observed"][:, i]
        lab[~S["phase_valid"]] = "nd"
        S["label"] = lab; S["events"] = ev; S["raw_swap_frac"] = float(raw_swapped[:, i].mean())
        out["sides"][s] = S
    # v3: cuerpo a cuerpo = caderas de los dos a menos de cq_h alturas (estatura ~ nariz-tobillo en guardia / 0.80, como
    #     distance_control); sobreescribe la fase por frame salvo fondo / nd
    out["cq"] = body_contact_mask(poses, fps, size, prm)
    for s in SIDES:
        lab = out["sides"][s]["label"]
        m = out["cq"] & ~np.isin(lab, ["fondo", "nd"])
        lab[m] = "cuerpo_a_cuerpo"
        raw = out["sides"][s]["label_raw"]
        raw[out["cq"] & ~np.isin(raw, ["fondo", "nd"])] = "cuerpo_a_cuerpo"
        i = SIDES.index(s)
        reason = RF._measurement_reason(timing, masks, "phase", end, i)
        if reason or not out["sides"][s]["phase_observed"][end]:
            lab[end] = "nd"
    return out


def body_contact_mask(poses: np.ndarray, fps: float, size, prm: dict = PARAMS) -> np.ndarray:
    """v3. Frames en los que la distancia horizontal entre las caderas de L y R es < cq_h alturas (estatura)."""
    T = poses.shape[0]
    W, H = (size or [1280, 720])[:2]
    g1 = max(2, int(round(prm["guard_s"] * fps)))
    hips, hs = [], []
    for i in range(2):
        P = poses[:, i]
        ok = P[:, :, 2] >= CONF_MIN
        hip = np.where(ok[:, [L_HIP, R_HIP], None], P[:, [L_HIP, R_HIP], :2], np.nan)
        hx = np.nanmean(hip[:, :, 0], axis=1) * (W / H)
        hips.append(medfilt(interp_nan(hx), prm["med_win"]) if np.isfinite(hx).any() else np.full(T, np.nan))
        nose = np.where(ok[:, NOSE, None], P[:, NOSE, :2], np.nan)
        ank = np.where(ok[:, [L_ANK, R_ANK], None], P[:, [L_ANK, R_ANK], :2], np.nan)
        h = np.nanmean(ank[:, :, 1], axis=1) - nose[:, 1]
        h = np.where(np.isfinite(h) & (h > 0.03), h, np.nan)
        hg = np.nanmedian(h[:g1]) if np.isfinite(h[:g1]).any() else (np.nanmedian(h) if np.isfinite(h).any() else np.nan)
        hs.append(hg)
    h_pair = float(np.nanmean(hs)) if np.isfinite(hs).any() else np.nan
    if not (np.isfinite(h_pair) and h_pair > 0.05):
        return np.zeros(T, bool)
    stature = h_pair / 0.80
    with np.errstate(invalid="ignore"):
        d = np.abs(hips[1] - hips[0]) / stature
        return np.asarray(np.isfinite(d) & (d < prm.get("cq_h", 0.45)), bool)


def vote_phase(lab: np.ndarray, end: int, win: int) -> tuple[str, float, dict]:
    """v3. Fase mas frecuente en [end-win, end+win] (sin 'nd' salvo que todo sea nd); empates: la etiqueta del propio frame
    de la luz, si no la de mayor prioridad (PHASE_PRIORITY). Devuelve (fase, confianza = fraccion de la ventana, recuento)."""
    T = len(lab)
    a, b = max(0, end - win), min(T, end + win + 1)
    seg = [str(x) for x in lab[a:b]]
    cnt = {}
    for x in seg:
        cnt[x] = cnt.get(x, 0) + 1
    cand = {k: v for k, v in cnt.items() if k != "nd"} or cnt
    best = max(cand.values())
    tied = [k for k, v in cand.items() if v == best]
    at = str(lab[end])
    if best < 2 and len(seg) >= 3 and "nd" in cnt:
        return "nd", round(cnt["nd"] / max(1, len(seg)), 3), cnt   # un solo frame valido entre nd no es evidencia de fase
    if len(tied) == 1:
        ph = tied[0]
    elif at in tied:
        ph = at
    else:
        ph = min(tied, key=lambda k: PHASE_PRIORITY.index(k) if k in PHASE_PRIORITY else 99)
    return ph, round(best / max(1, len(seg)), 3), cnt


def footwork_frames(sample: dict, prm: dict = PARAMS) -> pd.DataFrame:
    """DataFrame por frame y tirador: t (s respecto al tocado), side, phase, y senales (unidades de pierna / grados)."""
    A = analyze(sample, prm)
    rows = []
    for s in SIDES:
        S = A["sides"][s]
        t = A["t"]
        df = pd.DataFrame({"frame": np.arange(A["T"]), "t": t.round(3), "side": s, "phase": S["label"], "valid": S["phase_valid"],
                           "phase_raw": S["label_raw"], "phase_observed": S["phase_observed"], "segment_id": A["segment_id"],
                           "end_frame": A["end"], "touch_time_source": A["touch_time_source"], "timing_eligible": A["timing_eligible"],
                           "ankle_est": S["ankle_est"], "lunge_pose": S.get("lunge_pose", np.zeros(A["T"], bool)),
                           "body_contact": A.get("cq", np.zeros(A["T"], bool)),
                           "hip_x_L": S["hip"][:, 0] / S["Lleg"], "hip_vx": S["hip_vx"], "hip_height": S["hip_height"],
                           "front_ank_x_L": S["fa"][:, 0] / S["Lleg"], "back_ank_x_L": S["ba"][:, 0] / S["Lleg"],
                           "front_ank_speed": S["fa_speed"], "back_ank_speed": S["ba_speed"], "stance_width": S["width"],
                           "knee_front": S["knee_front"], "knee_back": S["knee_back"], "trunk_lean": S["trunk_lean"],
                           "weight_fwd": S["weight"], "leg_len_img": S["Lleg"]})
        rows.append(df)
    frames = pd.concat(rows, ignore_index=True)
    frames.attrs.update(RF._timing_fields(A))
    return frames


def _auc_safe(x):
    return x


def fencer_stats(A: dict, s: str, prm: dict = PARAMS) -> dict:
    S = A["sides"][s]; T, fps, end, L = A["T"], A["fps"], A["end"], S["Lleg"]
    lab = S["label"]; ev = S["events"]
    g1 = max(2, int(round(prm["guard_s"] * fps)))
    guard = (lab == "guardia"); guard[end + 1:] = False
    gsel = guard.copy()
    if gsel[:g1].sum() < 3:
        gsel = np.zeros(T, bool); gsel[:g1] = S["valid"][:g1]
    else:
        gsel[g1:] = False
    def med(x, m):
        v = np.asarray(x)[m]; v = v[np.isfinite(v)]
        return float(np.median(v)) if len(v) else float("nan")
    d = {"side": s, "leg_len_img": _f(L, 4), "valid_frac": _f(S["valid"].mean(), 3), "swap_frac": _f(S.get("raw_swap_frac", S["swapped"].mean()), 3),
         # 2) geometria de la guardia (frames de guardia estatica al inicio)
         "g_stance_width": _f(med(S["width"], gsel), 3), "g_knee_front": _f(med(S["knee_front"], gsel), 1), "g_knee_back": _f(med(S["knee_back"], gsel), 1),
         "g_hip_height": _f(med(S["hip_height"], gsel), 3), "g_trunk_lean": _f(med(S["trunk_lean"], gsel), 1), "g_weight_fwd": _f(med(S["weight"], gsel), 3),
         "g_bounce": None, "g_n_frames": int(gsel.sum()),
         # fases: fraccion de tiempo hasta el tocado
         }
    if gsel.sum() >= 4:
        hy = S["hip"][gsel, 1] / L
        d["g_bounce"] = _f(np.std(hy - smooth(hy, 9)) if len(hy) >= 9 else np.std(hy), 4)
    pre = lab[:end + 1]
    for p in PHASES:
        d[f"frac_{p}"] = _f((pre == p).mean(), 3)
    # v3: la fase al tocar se vota en la ventana [-touch_win, +touch_win] (el humano ve la postura, no el frame exacto)
    win = int(prm.get("touch_win", 0))
    raw = S.get("label_raw", lab)
    ids = A.get("segment_id", np.zeros(T, int))
    observed = S.get("phase_observed", S["valid_real"])
    voting = raw.copy()
    voting[(ids != ids[end]) | ~observed] = "nd"
    ph, conf, _cnt = vote_phase(voting, end, win)
    reason = RF._measurement_reason(A, A["measurement_masks"], "phase", end, SIDES.index(s))
    if not reason and not observed[end]:
        reason = "estimated_feet"
    vote_ok = ph != "nd" and _cnt.get(ph, 0) >= min(2, 2 * win + 1)
    frame_ok = reason is None and str(raw[end]) != "nd"
    if not reason and not frame_ok:
        reason = "phase_not_classified"
    d.update(RF._timing_fields(A))
    d["phase_at_touch"] = (ph if vote_ok else str(raw[end])) if frame_ok else "nd"
    d["phase_at_touch_vote"] = ph
    d["phase_at_touch_frame"] = str(raw[end])
    d["phase_at_touch_raw"] = str(raw[end])
    d["phase_frame_reliable"] = frame_ok
    d["phase_vote_reliable"] = bool(vote_ok and A.get("timing_eligible", True))
    d["phase_vote_counts"] = _cnt
    d["phase_vote_reason"] = None if vote_ok else "insufficient_phase_votes"
    d["phase_source"] = "unknown" if not frame_ok else ("vote" if vote_ok else "frame")
    d["phase_reason"] = reason
    d["phase_conf"] = conf if frame_ok and vote_ok else 0.0
    d["phase_before_touch"] = str(lab[max(0, end - int(round(0.3 * fps)))])
    d["ankle_est_at_touch"] = bool(S["ankle_est"][end])                 # v2: tobillo(s) estimado(s) desde la rodilla en el tocado
    d["ankle_est_frac"] = _f(S["ankle_est"][:end + 1].mean(), 3)
    d["valid_real_frac"] = _f(S["valid_real"].mean(), 3)
    d["lunge_pose_at_touch"] = bool(S.get("lunge_pose", np.zeros(T, bool))[end]) if reason is None else None
    d["frac_lunge_pose"] = _f(S.get("lunge_pose", np.zeros(T, bool))[:end + 1].mean(), 3)
    # 3) calidad del fondo: el ultimo fondo que empieza antes del tocado (+2 frames)
    lunges = [e for e in ev if e["type"] == "fondo" and e["start"] <= end + 2]
    d["n_lunges"] = len(lunges)
    d["n_fleches"] = len([e for e in ev if e["type"] == "flecha"])
    d["n_balestra"] = len([e for e in ev if e["type"] == "balestra"])
    d["n_cross"] = len([e for e in ev if e["type"] == "cruce"])
    d["n_carrera"] = len([e for e in ev if e["type"] == "carrera"])
    d["main_action"] = None
    for k in ("lunge_len", "lunge_v_foot", "lunge_v_hip", "lunge_dur_s", "lunge_trunk_land", "lunge_knee_back_land", "lunge_knee_front_land",
              "lunge_hip_drop", "lunge_width_land", "lunge_t_start", "lunge_t_land", "lunge_recov_s", "lunge_recov_dir", "lunge_timing", "lunge_compound",
              "lunge_geom", "lunge_pose_frames"):
        d[k] = None
    if lunges:
        e = lunges[-1]; land = min(T - 1, e["end"])
        d["main_action"] = "fondo_carrera" if e.get("compound") == "carrera" else e.get("compound", "fondo")
        d["lunge_geom"] = bool(e.get("geom", False))
        pose = S.get("lunge_pose", np.zeros(T, bool))
        pr = [(a, b) for a, b in runs_of(pose) if a <= min(T, land + int(round(prm["recov_window_s"] * fps))) and b >= e["start"]]
        d["lunge_pose_frames"] = int(sum(b - a for a, b in pr))
        d.update({"lunge_len": _f(e["amp"], 3), "lunge_v_foot": _f(e["v_peak_foot"], 2), "lunge_v_hip": _f(e["v_peak_hip"], 2),
                  "lunge_dur_s": _f((e["end"] - e["start"]) / fps, 3), "lunge_trunk_land": _f(np.nanmedian(S["trunk_lean"][land:min(T, land + 3)]), 1),
                  "lunge_knee_back_land": _f(np.nanmedian(S["knee_back"][land:min(T, land + 3)]), 1), "lunge_knee_front_land": _f(np.nanmedian(S["knee_front"][land:min(T, land + 3)]), 1),
                  "lunge_hip_drop": _f((d["g_hip_height"] or np.nan) - np.nanmedian(S["hip_height"][land:min(T, land + 3)]), 3),
                  "lunge_width_land": _f(e.get("width_land"), 3), "lunge_t_start": _f((e["start"] - end) / fps, 3), "lunge_t_land": _f((e["end"] - end) / fps, 3),
                  "lunge_recov_s": _f((e["recovery_start"] - e["end"]) / fps, 3) if "recovery_start" in e else None,
                  "lunge_recov_dir": e.get("recovery_dir"), "lunge_compound": e.get("compound")})
        tl = (e["end"] - end) / fps
        d["lunge_timing"] = "tardio" if tl > prm["late_s"] else ("temprano" if tl < prm["early_s"] else "a_tiempo")
    else:
        fl = [e for e in ev if e["type"] == "flecha" and e["start"] <= end + 2]
        ca = [e for e in ev if e["type"] == "carrera" and e["start"] <= end + 2]
        if fl:
            d["main_action"] = "flecha"; d["lunge_t_start"] = _f((fl[-1]["start"] - end) / fps, 3)
        elif ca:
            d["main_action"] = "carrera"; d["lunge_t_start"] = _f((ca[-1]["start"] - end) / fps, 3)
        elif any(e["type"] == "paso_adelante" and e["start"] <= end for e in ev):
            d["main_action"] = "pasos"
        elif any(e["type"] == "paso_atras" and e["start"] <= end for e in ev):
            d["main_action"] = "retroceso"
        else:
            d["main_action"] = "parado"
    # 4) ritmo: pasos antes de la accion final
    ref = lunges[-1]["start"] if lunges else end
    steps = [e for e in ev if e["type"] in ("paso_adelante", "paso_atras") and e["start"] < ref]
    fwd = [e for e in steps if e["type"] == "paso_adelante"]; bwd = [e for e in steps if e["type"] == "paso_atras"]
    d["n_steps_fwd"] = len(fwd); d["n_steps_back"] = len(bwd)
    d["step_len_fwd"] = _f(np.mean([abs(e["amp"]) for e in fwd]), 3) if fwd else None
    d["step_len_back"] = _f(np.mean([abs(e["amp"]) for e in bwd]), 3) if bwd else None
    span_s = max(ref, 1) / fps
    d["cadence"] = _f(len(steps) / span_s, 3)
    if len(steps) >= 3:
        it = np.diff([e["start"] for e in steps]) / fps
        d["step_interval_cv"] = _f(np.std(it) / max(np.mean(it), 1e-6), 3)
    else:
        d["step_interval_cv"] = None
    hv = S["hip_vx"][:ref + 1]
    state = np.where(hv > prm["dir_v"], 1, np.where(hv < -prm["dir_v"], -1, 0))
    nz = state[state != 0]
    d["n_dir_changes"] = int((np.diff(nz) != 0).sum()) if len(nz) > 1 else 0
    acc = np.gradient(smooth(S["hip_vx"], 5), 1.0 / fps)[:end + 1]
    d["n_accel"] = int(len([1 for a, b in runs_of(acc > prm["accel_thr"]) if b - a >= 2]))
    d["hip_v_peak_fwd"] = _f(np.max(S["hip_vx"][:end + 1]), 3); d["hip_v_peak_back"] = _f(-np.min(S["hip_vx"][:end + 1]), 3)
    d["hip_disp_total"] = _f((S["hip"][end, 0] - S["hip"][0, 0]) / L, 3)
    p0 = max(0, ref - int(round(prm["prep_s"] * fps)))
    d["prep_hip_v"] = _f(np.mean(np.abs(S["hip_vx"][p0:ref + 1])), 3) if ref > p0 else None
    d["prep_moving"] = (bool(d["prep_hip_v"] > prm["prep_v"]) if d["prep_hip_v"] is not None else None)
    d["moving_frac"] = _f((np.abs(S["hip_vx"][:end + 1]) > prm["dir_v"]).mean(), 3)
    d["events"] = ";".join(f"{e['type']}[{(e['start'] - end) / fps:+.2f},{(e['end'] - end) / fps:+.2f}]{e['amp']:+.2f}" for e in ev)
    return d


def footwork_stats(sample: dict, row=None, prm: dict = PARAMS) -> list[dict]:
    """2 filas (L/R) con geometria de guardia, calidad del fondo, ritmo y fase en el instante del tocado."""
    A = analyze(sample, prm)
    meta = sample.get("meta", {})
    touch = _get(row, "touch")
    out = []
    per_side = {s: fencer_stats(A, s, prm) for s in SIDES}
    for s in SIDES:
        d = {"clip_id": meta.get("clip_id") or _get(row, "clip_id"), "fencer_name": _get(row, "fotl_name" if s == "L" else "fotr_name"),
             "opponent_name": _get(row, "fotr_name" if s == "L" else "fotl_name"), "tournament_id": _get(row, "tournament_id"),
             "n_valid_lights": _get(row, "n_valid_lights"), "scored": (None if touch is None else bool(touch == ("left" if s == "L" else "right"))),
             "T": A["T"], "fps": A["fps"]}
        d.update(per_side[s])
        o = "R" if s == "L" else "L"
        d["opp_phase_at_touch"] = per_side[o]["phase_at_touch"]
        d["body_contact_at_touch"] = bool(A.get("cq", np.zeros(A["T"], bool))[A["end"]])
        out.append(d)
    return out


# ----------------------------------------------------------------------------------------------- figura
def plot_footwork(sample: dict, row=None, out_png: str | Path = "footwork.png", prm: dict = PARAMS, title: str | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    A = analyze(sample, prm)
    T, fps, end = A["T"], A["fps"], A["end"]
    t = (np.arange(T) - end) / fps
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True, gridspec_kw={"height_ratios": [1.2, 2.2, 1.6, 1.4]})
    ax = axes[0]
    for k, s in enumerate(SIDES):
        lab = A["sides"][s]["label"]
        for a, b in [(a, b) for p in PHASES for a, b in runs_of(lab == p)]:
            ax.barh(1 - k, (b - a) / fps, left=t[a] - 0.5 / fps, height=0.8, color=PHASE_COLOR[str(lab[a])], edgecolor="none")
    ax.set_yticks([1, 0]); ax.set_yticklabels(["L (izq)", "R (der)"]); ax.set_ylim(-0.6, 1.6)
    ax.legend(handles=[Patch(color=PHASE_COLOR[p], label=p) for p in PHASES if p != "nd"], ncol=8, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.45), frameon=False)
    ax = axes[1]
    poses, _l, _a, _fps = D.prepare(sample)
    W, H = (sample.get("meta", {}).get("size") or [1280, 720])[:2]
    for k, s in enumerate(SIDES):
        S = A["sides"][s]; sg = FACING[s] * H / W
        ax.plot(t, S["fa"][:, 0] * sg, color="C%d" % (2 * k), lw=2, label=f"{s} tobillo delantero")
        ax.plot(t, S["ba"][:, 0] * sg, color="C%d" % (2 * k + 1), lw=2, ls="--", label=f"{s} tobillo trasero")
        ax.plot(t, S["hip"][:, 0] * sg, color="C%d" % (2 * k), lw=1, alpha=0.5, label=f"{s} cadera")
    ax.set_ylabel("x pista (fraccion W)"); ax.legend(fontsize=7, ncol=3, loc="best")
    ax = axes[2]
    for k, s in enumerate(SIDES):
        S = A["sides"][s]
        ax.plot(t, S["fa_speed"], color="C%d" % (2 * k), lw=1.2, label=f"{s} v tobillo del.")
        ax.plot(t, S["ba_speed"], color="C%d" % (2 * k + 1), lw=1.2, ls="--", label=f"{s} v tobillo tras.")
    ax.axhline(prm["v_fly_on"], color="k", lw=0.5, ls=":"); ax.axhline(prm["v_fly_off"], color="k", lw=0.5, ls=":")
    ax.set_ylabel("v tobillo (L/s)"); ax.legend(fontsize=7, ncol=4)
    ax = axes[3]
    for k, s in enumerate(SIDES):
        S = A["sides"][s]
        ax.plot(t, S["width"], color="C%d" % (2 * k), lw=1.2, label=f"{s} anchura (L)")
        ax.plot(t, S["hip_vx"], color="C%d" % (2 * k), lw=1, ls="--", alpha=0.7, label=f"{s} v cadera (L/s)")
    ax.axhline(0, color="k", lw=0.5); ax.set_ylabel("anchura / v cadera"); ax.set_xlabel("t (s) respecto al tocado"); ax.legend(fontsize=7, ncol=4)
    for a in axes:
        a.axvline(0, color="red", lw=1.5, alpha=0.8)
        a.grid(alpha=0.2)
    cid = sample.get("meta", {}).get("clip_id", "")
    tt = title or f"{cid}  L={_get(row, 'fotl_name')}  R={_get(row, 'fotr_name')}  touch={_get(row, 'touch')}  luces={_get(row, 'n_valid_lights')}"
    fig.suptitle(tt, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return A


# ----------------------------------------------------------------------------------------------- video <-> rejilla
def grid_to_video_frames(sample: dict) -> np.ndarray:
    """Indice de frame del VIDEO original para cada frame de la rejilla de dataset.prepare (30 fps sin duplicados)."""
    from .armwork import frame_map
    return frame_map(sample)[1]


def load_index(npz_dir: str | Path) -> pd.DataFrame:
    return pd.read_csv(Path(npz_dir) / "index.csv")
