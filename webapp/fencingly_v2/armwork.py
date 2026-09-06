"""armwork.py - Lo que un maestro mira en la MANO ARMADA (sin ver la hoja), a partir de las poses COCO-17.

Entrada: muestra npz de fencingly_v2 (dataset.load_sample) y su fila de index.csv. Reutiliza dataset.prepare (paneo,
duplicados, 30 fps), dataset.to_features (X/names) y rules_fie (limpieza, arbitro, parada/respuesta, fondo).

API
    F = arm_frames(sample)                 # senales por frame y tirador (dict) + eventos
    rows = arm_stats(sample, row)          # 2 dicts (side 'L' y 'R') con metricas de nivel clip/tirador
    plot_arm(sample, row, out_png)         # figura de senales con los eventos marcados
    montage(sample, row, video_path, out_png)   # frames del video con la mano armada y los eventos (validacion a ojo)

Convenciones (canonicas, ambos tiradores 'miran' hacia +x; unidades en TORSOS = distancia hombro-cadera mediana):
    h_sho      altura de la muneca armada respecto al HOMBRO armado (+ = por encima; 0 = brazo horizontal)
    h_hip      altura de la muneca respecto a la CADERA (+ = por encima; ~1 = a la altura del hombro)
    fwd        adelanto horizontal de la muneca respecto al hombro armado (+ = hacia el rival)
    ext        extension del brazo armado |muneca - hombro| (misma definicion que features.arm_ext)
    fore_ang   angulo del antebrazo, grados: 0 = horizontal hacia el rival, + = punta/muneca por ENCIMA del codo
               (OJO: rules_fie usa el signo contrario, +90 = al suelo)
    elbow_ang  angulo del codo (180 = brazo recto)
    dev_line   desviacion vertical de la muneca respecto a la recta hombro -> pecho del rival (+ = por encima).
               Proxy 2D de 'mano fuera de linea' (en 2D la apertura sexta/cuarta solo se ve como desplazamiento vertical)
    speed      velocidad de la muneca (torsos/s); energy = speed^2; still = desviacion tipica movil (0.33 s) de la posicion
Eventos: extension (inicio, pico, fin, amplitud, duracion), retraccion, fintas (ciclos extension-retraccion previos a la
accion final con prominencia >= FEINT_PROM y punta 'casi extendida'), bombeo (oscilaciones menores), parada/respuesta
(rules_fie), brazo doblado en el fondo (t.83.2a), punta en linea sostenida, mano alta/baja al tocar.
t = 0 en el frame del tocado (primera luz) = end = T - 1 - round(0.3 * fps); t < 0 antes.
"""
from __future__ import annotations
import sys, math, json
from pathlib import Path
import numpy as np

from . import dataset as D, rules_fie as RF  # noqa: E402

NOSE, L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI, L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
SIDES = ("L", "R")
FACING = {"L": +1.0, "R": -1.0}
CONF_MIN = 0.30
GUARD_S = 0.5

PARAMS = dict(
    med_win_s=0.17,        # mediana anti-swap sobre posiciones (5 frames a 30 fps)
    smooth_s=0.10,         # media movil sobre velocidades
    still_win_s=0.33,      # ventana de la 'quietud' (desviacion tipica movil de la posicion de la muneca)
    feint_prom=0.15,       # prominencia minima (torsos) de un ciclo extension-retraccion para contarlo como finta
    feint_reach=0.85,      # la finta debe llevar el brazo al menos al 85 % del umbral 'extendido' (~0.68-0.85 torsos)
    feint_h_min=-0.85,     # ... con la mano no mas de 0.85 torsos bajo el hombro (brazo colgando = no es finta; validado a ojo)
    pump_prom=0.07,        # prominencia minima de un 'bombeo' (oscilacion menor sin llegar a finta)
    feint_min_gap_s=0.13,  # separacion minima entre picos
    retract_drop=0.20,     # caida de ext tras el pico que cuenta como retraccion
    line_min_s=0.40,       # punta en linea sostenida
    threat_ang=-70.0,      # antebrazo 'amenaza' si fore_ang >= -70 (no apunta al suelo)  [signo propio]
    high_hand=-0.15,       # mano 'alta' al tocar si h_sho >= -0.15 torsos (tercil superior de los que marcan; camara alta +
    low_hand=-0.65,        # inclinacion del tronco hacen que un tocado al pecho salga en ~-0.4); 'baja' si h_sho < -0.65
    hit_ext_min=0.50,      # la mano al tocar es fiable si la muneca es valida y ext >= 0.5 (si no, keypoint perdido/intercambiado)
    bent_tol_s=0.10,       # brazo doblado en el fondo si ext_start > lunge_start + 0.1 s (como rules_fie)
    energy_final_s=0.5,    # tramo final por defecto (si no hay extension detectada) para la energia
)

# --- v3 (agents/arm_v3): inicio de la extension FINAL (la que llega al tocado), quien extiende primero y fintas v3.
#     Unidades: torsos. Con `aspect=True` la extension se mide en coordenadas isotropicas (x * W/H): features.arm_ext usa
#     fracciones de imagen por eje (16:9) y un brazo horizontal mide ~1.8x menos que uno vertical; con la correccion el
#     brazo recto mide ~1.5 torsos (p98 = 1.49 en el gold) y la guardia ~0.8.
ONSET_PARAMS = dict(
    med_s=0.17, sm_s=0.10,     # limpieza (mediana anti-swap + media movil) cuando se parte de X
    peak_win_s=0.50,           # el pico final se busca SOLO en [luz - 0.5 s, luz] (tras la luz: remise/rebote/pose mala)
    lookback_s=1.50,           # el valle de arranque se busca hasta 1.5 s antes del pico
    drop_min=0.12,             # caida minima (torsos) pico - valle para hablar de extension; se eleva con el ruido
    drop_noise_k=1.5,          # ... drop = max(drop_min, drop_noise_k * noise)
    rebound_min=0.06,          # el valle es 'real' si antes de el la senal estaba >= max(rebound_min, noise) mas alta
    onset_frac=0.20,           # onset = cruce de valle + max(20 % de la amplitud, noise) (como rules_fie.onset_before_peak)
    noise_floor=0.03,          # ruido minimo asumido (torsos); noise = max(floor, 1.4826 * MAD(diff ext) / sqrt 2)
    semi_rel=0.60,             # 'semi-extendido' = >= 0.6 * p98 del clip (rules_fie_v2)
    line_abs=0.80,             # brazo 'ya extendido' (linea) si ademas ext >= 0.8 (1.0 con aspect) sin subida apreciable
    line_abs_iso=1.00,
    line_min_s=0.40,           # tramo extendido previo >= 0.4 s -> 'linea'; menos -> 'extendido_previo'
    line_gap=2,                # huecos tolerados (frames) dentro del tramo extendido
    v_thr=0.8,                 # alternativa por velocidad: ultimo tramo con ext_v > 0.8 torsos/s (huecos <= v_gap) que llega al pico
    v_gap=2,
    tie_s=0.10,                # 'a_la_vez' si |onset_L - onset_R| < 0.1 s
)
FEINT_V3_PARAMS = dict(
    prom_min=0.15,             # prominencia minima absoluta (torsos)
    prom_noise_k=3.0,          # ... y >= 3 sigma del ruido del clip
    reach_rel=0.70,            # el pico debe llegar al 70 % del pico de la extension final (o del p98)
    drop_rel=0.35,             # la retraccion posterior debe deshacer >= 35 % de la subida (ciclo real, no meseta ruidosa)
    min_cycle_s=0.15, max_cycle_s=1.00,   # duracion del ciclo subida+retraccion (una finta es rapida)
    window_s=1.00,             # solo cuentan los picos en el 1.0 s previo al onset final (misma frase; antes = otra accion)
    min_gap_s=0.13,
    not_retreating=True, ret_v=0.06,      # el tirador no retrocede en el pico (hip_vx >= -0.06 img/s): retrocediendo no es finta
    h_min=-0.75, h_max=0.0, ang_min=-70.0,  # mano amenazante: muneca entre 0.75 torsos bajo el hombro y el hombro (por encima =
                                            # parada/floritura; muy baja = brazo caido). Ajustado en lotes 1-3 del gold.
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


def interp_nan(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, np.float64).copy()
    ok = np.isfinite(a)
    if ok.sum() == 0:
        return np.full_like(a, np.nan)
    if ok.sum() < len(a):
        t = np.arange(len(a))
        a[~ok] = np.interp(t[~ok], t[ok], a[ok])
    return a


def rolling_std(x: np.ndarray, k: int) -> np.ndarray:
    k = max(3, int(k) | 1)
    from scipy.ndimage import uniform_filter1d
    m = uniform_filter1d(x, k, mode="nearest"); m2 = uniform_filter1d(x * x, k, mode="nearest")
    return np.sqrt(np.clip(m2 - m * m, 0, None))


def frame_map(sample: dict) -> tuple[np.ndarray, np.ndarray]:
    """Para cada frame remuestreado (rejilla de prepare) -> indice LOCAL del frame fuente (en la ventana del npz) y
    frame ABSOLUTO del video (f0 + local). Replica la base de tiempos de dataset.prepare."""
    from . import sample_time as ST
    meta = sample.get("meta") or {}
    t_raw = ST.raw_time_axis(sample); t_dst = ST.prepared_time_axis(sample)
    if not len(t_raw):
        return np.empty(0, int), np.empty(0, int)
    dup = sample.get("dup") if not sample.get("prepared") else None
    dup = np.asarray(dup, bool).copy() if dup is not None else np.zeros(len(t_raw), bool)
    dup[0] = False
    idx = np.flatnonzero(~dup)
    local = idx[np.abs(t_raw[idx][None, :] - t_dst[:, None]).argmin(axis=1)]
    if not ST.time_reliability(sample)["absolute_time"]:
        absolute = np.full(len(local), -1, int)
    elif not sample.get("prepared") and meta.get("f0") is not None:
        absolute = int(meta["f0"]) + local
    else:
        absolute = np.rint(t_raw[local] * float(meta["fps"])).astype(int)
    return local, absolute


# ----------------------------------------------------------------------------------------------- senales por frame
def _fencer_signals(Pq: np.ndarray, side: str, opp: np.ndarray, fps: float, P: dict, ar: float = 1.0, segment_id=None, supported=None) -> dict:
    """Pq, opp: (T, 17, 3) poses del tirador y del rival (x de pista). Devuelve senales canonicas en torsos.
    `ar` = anchura/altura de la imagen: ademas de `ext` (anisotropica, como features.arm_ext) se devuelve `ext_iso`
    (x escalada por ar -> distancias isotropicas; brazo recto ~1.5 torsos) para el onset v3 y las fintas v3."""
    T = Pq.shape[0]
    sgn = FACING[side]
    x = Pq[..., 0] * sgn; y = Pq[..., 1]; c = Pq[..., 2]
    bad = ~(c >= CONF_MIN) | ~np.isfinite(x) | ~np.isfinite(y)
    x = np.where(bad, np.nan, x); y = np.where(bad, np.nan, y)
    hip = np.stack([np.nanmean(x[:, [L_HIP, R_HIP]], 1), np.nanmean(y[:, [L_HIP, R_HIP]], 1)], 1)
    sho = np.stack([np.nanmean(x[:, [L_SHO, R_SHO]], 1), np.nanmean(y[:, [L_SHO, R_SHO]], 1)], 1)
    torso = np.linalg.norm(sho - hip, axis=1)
    scale = np.nanmedian(torso[np.isfinite(torso) & (torso > 1e-3)]) if np.isfinite(torso).any() else 0.1
    # brazo armado = muneca mas adelantada hacia el rival (mismo criterio que features.py; ver clip_stats: las etiquetas
    # izq/der de YOLO no valen para la lateralidad, el adelantamiento si)
    fwd_lr = np.nanmean(x[:, R_WRI] - x[:, L_WRI])
    right = bool(np.isnan(fwd_lr) or fwd_lr >= 0)
    wri, elb, sho_a = (R_WRI, R_ELB, R_SHO) if right else (L_WRI, L_ELB, L_SHO)
    km = RF._odd(round(P["med_win_s"] * fps)); ks = RF._odd(round(P["smooth_s"] * fps)); dt = 1.0 / fps
    def cleaned(a):
        return RF._segment_apply(a, lambda v: RF.medfilt(interp_nan(v), km), segment_id, supported)
    def smoothed(a):
        return RF._segment_apply(a, lambda v: RF.smooth(v, ks), segment_id, supported)
    def velocity(a):
        return smoothed(RF._gradient(a, fps, segment_id, supported))
    def pos(j):  # (T, 2) en torsos respecto a la cadera, NaN interpolados y mediana anti-swap
        px = cleaned((x[:, j] - hip[:, 0]) / scale)
        py = cleaned((hip[:, 1] - y[:, j]) / scale)      # + = arriba
        return np.stack([px, py], 1)
    W, E, Sa = pos(wri), pos(elb), pos(sho_a)
    ext = np.linalg.norm(W - Sa, axis=1)
    h_sho = W[:, 1] - Sa[:, 1]
    h_hip = W[:, 1]
    fwd = W[:, 0] - Sa[:, 0]
    fore = W - E; upper = Sa - E
    fore_ang = np.degrees(np.arctan2(fore[:, 1], fore[:, 0]))
    cosang = np.sum(fore * upper, 1) / np.maximum(np.linalg.norm(fore, axis=1) * np.linalg.norm(upper, axis=1), 1e-6)
    elbow_ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    # recta hombro -> pecho del rival (centro de hombros y caderas del rival), en el mismo sistema (torsos, cadera propia)
    ox = opp[..., 0] * sgn; oy = opp[..., 1]; oc = opp[..., 2]          # x canonica del rival = sgn * x_rival
    obad = ~(oc >= CONF_MIN) | ~np.isfinite(ox) | ~np.isfinite(oy)
    ox = np.where(obad, np.nan, ox); oy = np.where(obad, np.nan, oy)
    chest_x = np.nanmean(ox[:, [L_SHO, R_SHO, L_HIP, R_HIP]], 1); chest_y = np.nanmean(oy[:, [L_SHO, R_SHO, L_HIP, R_HIP]], 1)
    Cx = cleaned((chest_x - hip[:, 0]) / scale); Cy = cleaned((hip[:, 1] - chest_y) / scale)
    # y de la recta en la x de la muneca: Sa + u * (C - Sa), u = (Wx - Sax) / (Cx - Sax)
    u = (W[:, 0] - Sa[:, 0]) / np.where(np.abs(Cx - Sa[:, 0]) < 1e-3, np.nan, Cx - Sa[:, 0])
    line_y = Sa[:, 1] + np.clip(u, 0, 1.5) * (Cy - Sa[:, 1])
    dev_line = W[:, 1] - line_y
    vx = velocity(W[:, 0]); vy = velocity(W[:, 1])
    speed = np.sqrt(vx ** 2 + vy ** 2)
    still = RF._segment_apply(W[:, 0], lambda v: rolling_std(v, round(P["still_win_s"] * fps)), segment_id, supported)
    still += RF._segment_apply(W[:, 1], lambda v: rolling_std(v, round(P["still_win_s"] * fps)), segment_id, supported)
    ext_v = velocity(ext)
    valid = np.isfinite(Pq[:, wri]).all(1) & (Pq[:, wri, 2] >= CONF_MIN)
    extension_valid = valid & ~bad[:, [sho_a, L_SHO, R_SHO, L_HIP, R_HIP]].any(1)
    # extension isotropica (v3): x en unidades de altura de imagen; escala = torso isotropico
    xi = x * float(ar)
    hip_i = np.stack([np.nanmean(xi[:, [L_HIP, R_HIP]], 1), hip[:, 1]], 1)
    sho_i = np.stack([np.nanmean(xi[:, [L_SHO, R_SHO]], 1), sho[:, 1]], 1)
    torso_i = np.linalg.norm(sho_i - hip_i, axis=1)
    scale_i = np.nanmedian(torso_i[np.isfinite(torso_i) & (torso_i > 1e-3)]) if np.isfinite(torso_i).any() else scale
    wxi = cleaned((xi[:, wri] - hip_i[:, 0]) / scale_i); sxi = cleaned((xi[:, sho_a] - hip_i[:, 0]) / scale_i)
    wyi = cleaned((hip[:, 1] - y[:, wri]) / scale_i); syi = cleaned((hip[:, 1] - y[:, sho_a]) / scale_i)
    ext_iso = smoothed(np.sqrt((wxi - sxi) ** 2 + (wyi - syi) ** 2))
    ext_iso_v = velocity(ext_iso)
    hip_vx = velocity(cleaned(hip[:, 0]))     # fraccion de imagen / s, + hacia el rival
    return {"armed_wrist": int(wri), "armed_is_right_kp": right, "scale": float(scale), "W": W, "E": E, "S": Sa,
            "ext": ext, "ext_v": ext_v, "h_sho": h_sho, "h_hip": h_hip, "fwd": fwd, "fore_ang": fore_ang, "elbow_ang": elbow_ang,
            "dev_line": dev_line, "vx": vx, "vy": vy, "speed": speed, "energy": speed ** 2, "still": still, "wrist_valid": valid,
            "ext_iso": ext_iso, "ext_iso_v": ext_iso_v, "hip_vx": hip_vx, "ar": float(ar), "extension_valid": extension_valid}


def _feints(ext: np.ndarray, fps: float, stop: int, thr: float, P: dict, h_sho: np.ndarray | None = None, fore_ang: np.ndarray | None = None) -> dict:
    """Ciclos extension-retraccion ANTES de `stop` (inicio de la extension final). Finta = pico con prominencia >=
    feint_prom que alcanza >= feint_reach * thr Y con la mano amenazando (h_sho >= feint_h_min y antebrazo no al suelo);
    bombeo = pico amenazante con prominencia en [pump_prom, feint_prom) o sin alcance; arm_down = pico con el brazo
    colgando/apuntando al suelo (validacion visual: brazo bajo al retroceder, no es finta)."""
    from scipy.signal import find_peaks
    seg = ext[: max(2, stop + 1)]
    out = {"feints": [], "pumps": [], "arm_down": []}
    if len(seg) < 5:
        return out
    pk, props = find_peaks(seg, prominence=P["pump_prom"], distance=max(1, int(round(P["feint_min_gap_s"] * fps))))
    prom = props["prominences"]; lb = props["left_bases"]; rb = props["right_bases"]
    for p, pr, a, b in zip(pk, prom, lb, rb):
        rise = float(seg[p] - seg[a]); drop = float(seg[p] - seg[b])
        d = {"peak": int(p), "left": int(a), "right": int(b), "prom": float(pr), "rise": rise, "drop": drop,
             "reach": float(seg[p]), "cycle_s": float((b - a) / fps),
             "h_sho": float(h_sho[p]) if h_sho is not None else float("nan"), "fore_ang": float(fore_ang[p]) if fore_ang is not None else float("nan")}
        threat = True
        if h_sho is not None and np.isfinite(h_sho[p]) and h_sho[p] < P["feint_h_min"]:
            threat = False
        if fore_ang is not None and np.isfinite(fore_ang[p]) and fore_ang[p] < P["threat_ang"]:
            threat = False
        if not threat:
            out["arm_down"].append(d)
        elif pr >= P["feint_prom"] and seg[p] >= P["feint_reach"] * thr:
            out["feints"].append(d)
        else:
            out["pumps"].append(d)
    return out


# ----------------------------------------------------------------------------------------------- v3: extension final
def ext_noise(ext: np.ndarray) -> float:
    """Ruido (torsos) de una serie de extension: sigma robusta de la primera diferencia / sqrt(2) (MAD * 1.4826)."""
    d = np.diff(np.asarray(ext, np.float64))
    d = d[np.isfinite(d)]
    if len(d) < 4:
        return 0.05
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / math.sqrt(2.0))


def _ext_from_X(X: np.ndarray, names: list, side: str, fps: float, P: dict) -> tuple[np.ndarray, np.ndarray]:
    idx = {n: i for i, n in enumerate(names)}
    raw = np.asarray(X[:, idx[f"{side}_arm_ext"]], np.float64)
    ae = RF.smooth(RF.medfilt(raw, RF._odd(round(P["med_s"] * fps))), RF._odd(round(P["sm_s"] * fps)))
    aev = RF.smooth(np.gradient(ae, 1.0 / fps), RF._odd(round(P["sm_s"] * fps)))
    return ae, aev


def final_extension_onset(X: np.ndarray | None, names: list | None, side: str, fps: float, P: dict | None = None,
                          ext: np.ndarray | None = None, ext_v: np.ndarray | None = None, end: int | None = None,
                          hip_vx: np.ndarray | None = None, iso: bool = False, valid=None, segment_id=None, meta=None) -> dict:
    """Inicio de la extension del brazo armado que LLEGA al tocado (frame de la luz `end` = T-1-round(0.3 fps)).

    Algoritmo (hacia atras desde la luz):
      1. pico final = max de ext en [luz - peak_win_s, luz] (nunca despues de la luz).
      2. valle = hacia atras desde el pico, ultimo minimo 'significativo': se sigue el minimo acumulado y se para cuando
         la senal previa vuelve a estar >= max(rebound_min, noise) por encima de ese minimo Y pico - minimo >= drop
         (drop = max(drop_min, drop_noise_k * noise); noise = ruido del clip por percentiles robustos de diff(ext)).
      3. onset = primer frame tras el valle en que ext supera valle + max(onset_frac * amp, noise) sin volver a bajar.
         Alternativa por velocidad (`onset_v`): primer frame del ultimo tramo con ext_v > v_thr (huecos <= v_gap) que
         llega al pico.
      4. Si amp < drop no hay extension apreciable: si el brazo esta semi-extendido en la luz y ext >= line_abs ->
         `already_extended` (kind 'linea' si el tramo >= line_min_s, si no 'extendido_previo'; onset = inicio del tramo);
         si no, kind 'sin_extension' y onset None.
    Se puede pasar `ext` (y `ext_v`) ya calculados (p.ej. extension isotropica de arm_frames) en lugar de X/names.
    Devuelve dict: onset, onset_v, peak, trough, amp, already_extended, kind, noise, drop, level, ae_end, ae_peak, end, t_onset_s...
    """
    P = dict(ONSET_PARAMS, **(P or {}))
    if ext is None:
        ae, aev = _ext_from_X(X, names, side, fps, P)
    else:
        ae = np.asarray(ext, np.float64)
        aev = np.asarray(ext_v, np.float64) if ext_v is not None else RF.smooth(np.gradient(ae, 1.0 / fps), RF._odd(round(P["sm_s"] * fps)))
    T = len(ae)
    timing = RF._resolve_timing(T, fps, meta if meta is not None else ({"end_frame": end} if end is not None else None))
    end = timing["end"]
    ok = np.isfinite(ae) if valid is None else np.asarray(valid, bool) & np.isfinite(ae)
    out = {"side": side, "onset": None, "onset_v": None, "peak": None, "trough": None, "amp": None, "already_extended": False,
           "kind": "nd", "noise": None, "drop": None, "level": None, "ae_end": None, "ae_peak": None, "aemax": None,
           "fps": fps, "t_onset_s": None, "t_onset_v_s": None, **timing}
    if not T or not ok[end] or not timing["timing_eligible"]:
        out["reason"] = "extension_not_observed" if T and not ok[end] else "touch_time_unreliable"
        return out
    ids = np.zeros(T, int) if segment_id is None else np.asarray(segment_id)
    start = end
    while start > 0 and ok[start - 1] and ids[start - 1] == ids[end]:
        start -= 1
    noise = max(P["noise_floor"], ext_noise(ae[start:end + 1]))
    drop = max(P["drop_min"], P["drop_noise_k"] * noise)
    aemax = max(0.30, float(np.percentile(ae[start:end + 1], 98)))
    out.update(kind=None, noise=noise, drop=drop, ae_end=float(ae[end]), aemax=aemax, reason=None)
    p0 = max(start, end - int(round(P["peak_win_s"] * fps)))
    peak = p0 + int(np.argmax(ae[p0: end + 1])); pk = float(ae[peak])
    out["peak"] = int(peak); out["ae_peak"] = pk
    look0 = max(start, peak - int(round(P["lookback_s"] * fps)))
    trough = peak; runmin = pk; f = peak
    reb = max(P["rebound_min"], noise)
    while f > look0:
        f -= 1
        if ae[f] <= runmin:
            runmin = float(ae[f]); trough = f
        elif ae[f] - runmin >= reb and pk - runmin >= drop:
            break
    amp = pk - float(ae[trough])
    out["trough"] = int(trough); out["amp"] = float(amp)
    if amp < drop:
        line_abs = P["line_abs_iso"] if iso else P["line_abs"]
        semi = ae[: end + 1] >= P["semi_rel"] * aemax
        if bool(semi[max(0, end - 1): end + 1].any()) and pk >= line_abs:
            f = end; gap = 0
            while f > start and gap <= P["line_gap"]:
                f -= 1
                gap = gap + 1 if not semi[f] else 0
            start = int(f + gap) if gap > P["line_gap"] else int(f)
            held = (end - start) / fps
            out.update(onset=start, onset_v=start, already_extended=True, held_s=float(held),
                       kind="linea" if held >= P["line_min_s"] else "extendido_previo")
        else:
            out["kind"] = "sin_extension"
    else:
        level = float(ae[trough]) + max(P["onset_frac"] * amp, noise)
        f = peak
        while f > trough and ae[f - 1] > level:
            f -= 1
        onset = int(f)
        fv = peak; gap = 0
        while fv > trough:
            if aev[fv - 1] > P["v_thr"]:
                gap = 0
            else:
                gap += 1
                if gap > P["v_gap"]:
                    break
            fv -= 1
        out.update(onset=onset, onset_v=int(min(peak, fv + gap)), level=level, kind="extension")
    if hip_vx is not None and out["onset"] is not None:
        o = out["onset"]; seg = np.asarray(hip_vx[max(0, o - 3): o + 4], np.float64)
        out["hip_vx_at_onset"] = float(np.nanmean(seg)) if len(seg) else None
    out["t_onset_s"] = None if out["onset"] is None else float((out["onset"] - end) / fps)
    out["t_onset_v_s"] = None if out["onset_v"] is None else float((out["onset_v"] - end) / fps)
    return out


def who_extends_first(X: np.ndarray | None, names: list | None, fps: float, P: dict | None = None,
                      onsets: dict | None = None, **kw) -> dict:
    """Compara los onsets de la extension final de L y R (perspectiva del clip). 'a_la_vez' si difieren < tie_s; si solo
    uno extiende, ese; si ninguno, '?'. `onsets` = {'L': final_extension_onset(...), 'R': ...} ya calculados (opcional)."""
    P = dict(ONSET_PARAMS, **(P or {}))
    if onsets is None:
        onsets = {s: final_extension_onset(X, names, s, fps, P, **kw) for s in SIDES}
    fL, fR = onsets["L"]["onset"], onsets["R"]["onset"]
    dt = None
    unknown = any(onsets[s].get("kind") == "nd" for s in SIDES)
    if unknown:
        who = "?"
    elif fL is None and fR is None:
        who = "?"
    elif fL is None:
        who = "R"
    elif fR is None:
        who = "L"
    else:
        dt = float((fL - fR) / fps)
        who = "a_la_vez" if abs(dt) < P["tie_s"] else ("L" if dt < 0 else "R")
    return {"first": who, "dt_s": dt, "t_L": onsets["L"]["t_onset_s"], "t_R": onsets["R"]["t_onset_s"],
            "kind_L": onsets["L"]["kind"], "kind_R": onsets["R"]["kind"], "onsets": onsets,
            "reason": "extension_comparison_incomplete" if unknown else None}


def feints_v3(ext: np.ndarray, fps: float, onset: dict, hip_vx: np.ndarray | None = None, h_sho: np.ndarray | None = None,
              fore_ang: np.ndarray | None = None, P: dict | None = None) -> list[dict]:
    """Fintas ANTES del onset de la extension final (v3, endurecida frente a _feints):
    pico de ext con prominencia >= max(prom_min, prom_noise_k * noise), que alcanza >= reach_rel * pico final, cuya
    retraccion posterior deshace >= drop_rel de la subida (y va seguida de re-extension: por construccion, la siguiente
    finta o la extension final), ciclo de duracion [min_cycle_s, max_cycle_s], dentro de los window_s previos al onset,
    sin retroceder (hip_vx >= -ret_v) y con la mano amenazante. Devuelve lista de dicts (peak, prom, reach, cycle_s, ...)."""
    from scipy.signal import find_peaks
    P = dict(FEINT_V3_PARAMS, **(P or {}))
    if onset.get("kind") == "nd":
        return []
    ae = np.asarray(ext, np.float64)
    stop = onset.get("trough") if onset.get("kind") == "extension" else onset.get("onset")
    if stop is None:
        stop = max(2, onset["end"] - int(round(0.3 * fps)))
    stop = int(stop)
    w0 = max(0, stop - int(round(P["window_s"] * fps)))
    seg = ae[: stop + 1]
    if len(seg) < 5:
        return []
    noise = float(onset.get("noise", 0.03))
    prom_min = max(P["prom_min"], P["prom_noise_k"] * noise)
    ref = onset.get("ae_peak") or float(np.percentile(ae[: onset["end"] + 1], 98))
    pk, props = find_peaks(seg, prominence=prom_min, distance=max(1, int(round(P["min_gap_s"] * fps))))
    out = []
    for p, pr, a, b in zip(pk, props["prominences"], props["left_bases"], props["right_bases"]):
        if p < w0:
            continue
        rise = float(seg[p] - seg[a]); dropv = float(seg[p] - seg[b]); cyc = (b - a) / fps
        d = {"peak": int(p), "left": int(a), "right": int(b), "prom": float(pr), "rise": rise, "drop": dropv, "reach": float(seg[p]),
             "cycle_s": float(cyc), "h_sho": float(h_sho[p]) if h_sho is not None else None, "fore_ang": float(fore_ang[p]) if fore_ang is not None else None,
             "hip_vx": float(np.nanmean(hip_vx[max(0, p - 3): p + 4])) if hip_vx is not None else None}
        why = []
        if seg[p] < P["reach_rel"] * ref:
            why.append("alcance")
        if rise <= 0 or dropv < P["drop_rel"] * rise:
            why.append("retraccion")
        if cyc < P["min_cycle_s"] or cyc > P["max_cycle_s"]:
            why.append("duracion")
        if P["not_retreating"] and d["hip_vx"] is not None and np.isfinite(d["hip_vx"]) and d["hip_vx"] < -P["ret_v"]:
            why.append("retrocede")
        if h_sho is not None and np.isfinite(h_sho[p]) and h_sho[p] < P["h_min"]:
            why.append("mano_baja")
        if h_sho is not None and np.isfinite(h_sho[p]) and h_sho[p] > P["h_max"]:
            why.append("mano_alta")
        if fore_ang is not None and np.isfinite(fore_ang[p]) and fore_ang[p] < P["ang_min"]:
            why.append("punta_al_suelo")
        d["rejected"] = "|".join(why)
        out.append(d)
    return out


def arm_frames(sample: dict, row=None, P: dict = PARAMS) -> dict:
    """Senales por frame + eventos por tirador. Devuelve dict con 'L', 'R', 't', 'end', 'fps', 'ref' (arbitro)."""
    poses, lights, _a, fps = D.prepare(sample)
    X, valid, names = RF.sample_features(sample)
    T = poses.shape[0]
    timing = RF._sample_timing(sample, T, fps)
    end = timing["end"]
    masks = RF._joint_masks(poses, timing["time_reliability"])
    meta = dict(sample.get("meta", {}))
    ref_meta = {k: _get(row, k) for k in ("n_valid_lights", "dt_ms", "touch_lights", "coverage_L", "coverage_R")} if row is not None else \
        {k: meta.get(k) for k in ("n_valid_lights", "dt_ms", "touch_lights", "coverage_L", "coverage_R")}
    ref_meta.update(timing, measurement_masks=masks)
    try:
        ref = RF.referee(X, names, fps, ref_meta)
    except Exception as e:
        ref = {"decision": "error", "events": {"L": {}, "R": {}, "hits": {}, "contacts": []}, "tokens": {"L": [], "R": []}, "explanation": repr(e)}
    ev = ref.get("events", {})
    hits = ev.get("hits", {}) if isinstance(ev, dict) else {}
    out = {"T": T, "fps": fps, **timing, "lights": lights, "ref": ref, "X": X, "names": names, "valid": valid}
    n_tol = RF.tol_frames(RF.PARAMS, fps)
    size = meta.get("size") or [16, 9]
    ar = float(size[0]) / float(size[1]) if (len(size) >= 2 and size[1]) else 16.0 / 9.0
    for i, s in enumerate(SIDES):
        o = SIDES[1 - i]
        sg = _fencer_signals(poses[:, i], s, poses[:, 1 - i], fps, P, ar=ar, segment_id=timing["segment_id"], supported=timing["supported"])
        sg["extension_observed"] = sg["extension_valid"] & masks["observed"][:, i]
        e = ev.get(s, {}) if isinstance(ev, dict) else {}
        eo = ev.get(o, {}) if isinstance(ev, dict) else {}
        ext = sg["ext"]
        last = min(T - 1, end + int(round(0.1 * fps)))
        # umbral 'extendido' como rules_fie (relativo al p95 propio, acotado)
        ae_hi = float(np.percentile(ext[: last + 1], 95))
        thr = float(np.clip(RF.PARAMS["ext_rel"] * ae_hi, RF.PARAMS["ext_abs_lo"], RF.PARAMS["ext_abs_hi"]))
        extended = np.zeros(T, bool); on = False
        for t in range(T):
            on = (ext[t] >= thr) if not on else (ext[t] >= thr - RF.PARAMS["ext_hyst"])
            extended[t] = on
        threat = extended & (sg["fore_ang"] >= P["threat_ang"])
        ext_start = e.get("ext_start"); ext_peak = e.get("ext_peak"); ext_end = e.get("ext_end")
        lunge_start = e.get("lunge_start")
        # fintas / bombeo antes de la extension final (o antes del tocado - 0.3 s si no hay extension)
        stop = int(ext_start) if isinstance(ext_start, (int, np.integer)) else max(2, end - int(round(0.3 * fps)))
        fz = _feints(ext, fps, stop, thr, P, sg["h_sho"], sg["fore_ang"])
        # retraccion tras el pico final
        retract = None
        if isinstance(ext_peak, (int, np.integer)):
            seg = ext[ext_peak: last + 1]
            below = np.where(seg <= ext[ext_peak] - P["retract_drop"])[0]
            if len(below):
                retract = int(ext_peak + below[0])
        # punta en linea sostenida: tramo mas largo de 'threat' que termina en/tras el inicio del rival (o el tocado)
        opp_init = eo.get("t_init")
        runs = RF.runs_of(threat[: end + 1])
        line_run = max(((b - a) for a, b in runs), default=0)
        line_held = None
        if isinstance(opp_init, (int, np.integer)):
            need = int(round(P["line_min_s"] * fps))
            for a, b in runs:
                if a <= opp_init - need and b >= opp_init - n_tol:
                    line_held = {"since": int(a), "until": int(b), "held_s": float((b - a) / fps)}
        # brazo primero
        arm_first_ms = None; bent = e.get("bent_arm_lunge")
        if isinstance(ext_start, (int, np.integer)) and isinstance(lunge_start, (int, np.integer)):
            arm_first_ms = float((lunge_start - ext_start) / fps * 1000.0)   # > 0: el brazo salio antes que el pie
        # mano al tocar: frame del propio tocado si hay luz propia; si no, el frame del tocado (end)
        hf = hits.get(s) if isinstance(hits, dict) else None
        hit_f = int(np.clip(hf if isinstance(hf, (int, np.integer)) else end, 0, T - 1))
        extension_reason = RF._measurement_reason(timing, masks, "arm", hit_f, i)
        dev_line_reason = extension_reason or RF._measurement_reason(timing, masks, "torso", hit_f, 1 - i)
        if dev_line_reason:
            sg["dev_line"][hit_f] = np.nan
        sg["ext_hit_legacy"] = _f(ext[hit_f])
        sg["ext_iso_hit_legacy"] = _f(sg["ext_iso"][hit_f])
        for frame in {end, hit_f}:
            reason = RF._measurement_reason(timing, masks, "arm", frame, i)
            if reason or not sg["extension_observed"][frame]:
                for key in ("ext", "ext_iso", "h_sho", "h_hip", "fwd", "fore_ang", "elbow_ang", "dev_line"):
                    sg[key][frame] = np.nan
                extended[frame] = threat[frame] = False
        h_hit = float(sg["h_sho"][hit_f])
        hand_hit = "nd" if not np.isfinite(h_hit) else ("alta" if h_hit >= P["high_hand"] else ("baja" if h_hit < P["low_hand"] else "media"))
        hand_hit_ok = bool(extension_reason is None and sg["extension_observed"][hit_f] and ext[hit_f] >= P["hit_ext_min"])
        parry = e.get("parry") if isinstance(e.get("parry"), dict) else None
        parry_dir = None
        if parry:
            pf = int(parry["frame"]); lo, hi = max(0, pf - 2), min(T, pf + 3)
            k = lo + int(np.argmax(np.abs(sg["vy"][lo:hi])))
            parry_dir = "arriba" if sg["vy"][k] > 0 else "abajo"
            parry = dict(parry, vy_peak=float(sg["vy"][k]), dir=parry_dir, h_sho=float(sg["h_sho"][pf]))
        # --- v3: onset de la extension final (sobre la extension isotropica) y fintas v3 antes de ese onset
        try:
            fo = final_extension_onset(None, None, s, fps, ext=sg["ext_iso"], ext_v=sg["ext_iso_v"], end=end, hip_vx=sg["hip_vx"], iso=True,
                                       valid=sg["extension_valid"], segment_id=timing["segment_id"], meta=timing)
            f3 = feints_v3(sg["ext_iso"], fps, fo, hip_vx=sg["hip_vx"], h_sho=sg["h_sho"], fore_ang=sg["fore_ang"])
        except Exception as ex:   # nunca romper arm_frames por el bloque v3
            fo = {"onset": None, "onset_v": None, "peak": None, "trough": None, "amp": 0.0, "already_extended": False, "kind": f"error:{ex!r}",
                  "noise": None, "drop": None, "end": end, "t_onset_s": None, "t_onset_v_s": None, "ae_end": None, "ae_peak": None}
            f3 = []
        out[s] = dict(sg, extension_reason=extension_reason, dev_line_reason=dev_line_reason, thr=thr, extended=extended, threat=threat, ext_start=ext_start, ext_peak=ext_peak, ext_end=ext_end,
                      ext_amp=e.get("ext_amp"), ext_v_max=e.get("ext_v_max"), ext_at_hit=e.get("ext_at_hit"), retract=retract,
                      lunge_start=lunge_start, lunge_peak=e.get("lunge_peak"), lunge_kind=e.get("lunge_kind"), adv_start=e.get("adv_start"),
                      t_init=e.get("t_init"), init_kind=e.get("init_kind"), opp_init=opp_init, bent_arm_lunge=bent, arm_first_ms=arm_first_ms,
                      feints=fz["feints"], pumps=fz["pumps"], arm_down=fz["arm_down"], line_run_s=float(line_run / fps), line_held=line_held,
                      hit_f=hit_f, h_hit=h_hit, hand_hit=hand_hit, hand_hit_ok=hand_hit_ok, parry=parry, riposte=e.get("riposte"), remise_start=e.get("remise_start"),
                      tokens=ref.get("tokens", {}).get(s, []),
                      final_onset=fo, feints_v3=[d for d in f3 if not d["rejected"]], feints_v3_rejected=[d for d in f3 if d["rejected"]])
    out["ext_first"] = who_extends_first(None, None, fps, onsets={s: out[s]["final_onset"] for s in SIDES})
    return out


# ----------------------------------------------------------------------------------------------- nivel clip / tirador
def _action_type(e: dict) -> str:
    tokens = e.get("tokens", [])
    if e.get("riposte"):
        return "parada-respuesta"
    if e.get("parry"):
        return "parada"
    if "contraataque" in tokens:
        return "contraataque"
    if "linea" in tokens or "punta_en_linea" in tokens or e.get("line_held"):
        return "punta en linea"
    if e.get("ext_start") is not None and e.get("lunge_start") is not None:
        return f"ataque ({e.get('lunge_kind') or 'fondo'})"
    if e.get("ext_start") is not None:
        return "ataque (extension)" if e.get("adv_start") is not None else "extension parado"
    if e.get("lunge_start") is not None:
        return f"{e.get('lunge_kind') or 'fondo'} brazo doblado"
    if e.get("adv_start") is not None:
        return "avance"
    return "sin accion"


def arm_stats(sample: dict, row=None, P: dict = PARAMS, F: dict | None = None) -> list[dict]:
    """Dos filas (side L y R) con las metricas de la mano armada a nivel de clip/tirador."""
    F = F or arm_frames(sample, row, P)
    fps, end, T = F["fps"], F["end"], F["T"]
    meta = dict(sample.get("meta", {}))
    touch = _get(row, "touch")
    names_by_side = {"L": _get(row, "fotl_name"), "R": _get(row, "fotr_name")}
    g1 = max(1, int(round(GUARD_S * fps)))
    rows = []
    for i, s in enumerate(SIDES):
        o = SIDES[1 - i]
        e = F[s]
        ext_start = e["ext_start"]; ext_peak = e["ext_peak"]
        has_ext = isinstance(ext_start, (int, np.integer))
        fin0 = int(ext_start) if has_ext else max(0, end - int(round(P["energy_final_s"] * fps)))
        hit_f = e["hit_f"]
        E = e["energy"]; sp = e["speed"]
        e_prep = float(np.mean(E[:fin0])) if fin0 > 0 else float("nan")
        e_final = float(np.mean(E[fin0: hit_f + 1])) if hit_f >= fin0 else float("nan")
        ext_dur = _f((ext_peak - ext_start) / fps, 3) if (has_ext and isinstance(ext_peak, (int, np.integer))) else None
        hold_s = None
        if has_ext and isinstance(e["ext_end"], (int, np.integer)):
            hold_s = _f((min(e["ext_end"], end) - ext_start) / fps, 3)
        ts = lambda v: _f((v - end) / fps, 3) if isinstance(v, (int, np.integer)) else None
        wv = e["wrist_valid"][: end + 1]
        d = {"clip_id": meta.get("clip_id") or _get(row, "clip_id"), "side": s, "fencer_name": names_by_side[s], "opponent_name": names_by_side[o],
             "tournament_id": _get(row, "tournament_id"), "bout_id": _get(row, "bout_id"), "gender": _get(row, "gender"),
             "scored": (None if touch is None else bool(touch == ("left" if s == "L" else "right"))),
             "n_valid_lights": _get(row, "n_valid_lights"), "coverage": _get(row, f"coverage_{s}"), "wrist_valid_frac": _f(np.mean(wv), 3),
             "armed_wrist_kp": e["armed_wrist"], "action_type": _action_type(e), "tokens": "|".join(e.get("tokens", [])),
             "ref_decision": F["ref"].get("decision"), "initiator": F["ref"].get("initiator"),
             # --- altura / linea de la mano
             "h_sho_guard": _f(np.nanmedian(e["h_sho"][:g1]), 3), "h_hip_guard": _f(np.nanmedian(e["h_hip"][:g1]), 3),
             "h_sho_mean": _f(np.nanmean(e["h_sho"][: end + 1]), 3), "h_sho_std": _f(np.nanstd(e["h_sho"][: end + 1]), 3),
             "h_sho_min": _f(np.nanmin(e["h_sho"][: end + 1]), 3), "h_sho_max": _f(np.nanmax(e["h_sho"][: end + 1]), 3),
             "fwd_guard": _f(np.nanmedian(e["fwd"][:g1]), 3), "fwd_mean": _f(np.nanmean(e["fwd"][: end + 1]), 3),
             "fore_ang_guard": _f(np.nanmedian(e["fore_ang"][:g1]), 1), "fore_ang_hit": _f(e["fore_ang"][hit_f], 1),
             "elbow_ang_guard": _f(np.nanmedian(e["elbow_ang"][:g1]), 1), "elbow_ang_hit": _f(e["elbow_ang"][hit_f], 1),
             "elbow_ang_max": _f(np.nanmax(e["elbow_ang"][: end + 1]), 1),
             "dev_line_guard": _f(np.nanmedian(e["dev_line"][:g1]), 3), "dev_line_hit": _f(e["dev_line"][hit_f], 3),
             "dev_line_absmean": _f(np.nanmean(np.abs(e["dev_line"][: end + 1])), 3),
             # --- extension
             "ext_guard": _f(np.nanmedian(e["ext"][:g1]), 3), "ext_hit": _f(e["ext"][hit_f], 3), "ext_max": _f(np.nanmax(e["ext"][: end + 1]), 3),
             "ext_thr": _f(e["thr"], 3), "frac_extended": _f(e["extended"][: end + 1].mean(), 3), "t_extended_s": _f(e["extended"][: end + 1].sum() / fps, 3),
             "frac_threat": _f(e["threat"][: end + 1].mean(), 3), "line_run_s": _f(e["line_run_s"], 3), "line_held": bool(e["line_held"]),
             "has_ext": has_ext, "t_ext_start": ts(ext_start), "t_ext_peak": ts(ext_peak), "ext_dur_s": ext_dur, "ext_hold_s": hold_s,
             "ext_amp": _f(e["ext_amp"], 3), "ext_v_max": _f(e["ext_v_max"], 3), "ext_at_hit": e["ext_at_hit"],
             "retracted": e["retract"] is not None, "t_retract": ts(e["retract"]), "remise": e["remise_start"] is not None,
             # --- v3: extension final (extension isotropica), quien extiende primero (perspectiva del clip) y fintas v3
             "t_final_ext_onset": _f(e["final_onset"].get("t_onset_s"), 3), "t_final_ext_onset_v": _f(e["final_onset"].get("t_onset_v_s"), 3),
             "final_ext_kind": e["final_onset"].get("kind"), "final_ext_amp": _f(e["final_onset"].get("amp"), 3),
             "final_ext_already": bool(e["final_onset"].get("already_extended")), "final_ext_peak": _f(e["final_onset"].get("ae_peak"), 3),
             "final_ext_noise": _f(e["final_onset"].get("noise"), 3), "ext_iso_hit": _f(e["ext_iso"][hit_f], 3),
             "ext_first": F["ext_first"]["first"], "ext_first_dt_s": _f(F["ext_first"]["dt_s"], 3),
             "n_feints_v3": len(e["feints_v3"]), "n_feints_v3_rejected": len(e["feints_v3_rejected"]),
             "t_first_feint_v3": ts(e["feints_v3"][0]["peak"]) if e["feints_v3"] else None,
             # --- fintas / bombeo (v2, se mantienen para comparar)
             "n_feints": len(e["feints"]), "n_pumps": len(e["pumps"]), "n_arm_down": len(e["arm_down"]),
             "feint_amp_mean": _f(np.mean([x["prom"] for x in e["feints"]]), 3) if e["feints"] else None,
             "feint_cycle_s": _f(np.mean([x["cycle_s"] for x in e["feints"]]), 3) if e["feints"] else None,
             "t_first_feint": ts(e["feints"][0]["peak"]) if e["feints"] else None,
             # --- pies / brazo
             "has_lunge": isinstance(e["lunge_start"], (int, np.integer)), "lunge_kind": e["lunge_kind"], "t_lunge_start": ts(e["lunge_start"]),
             "arm_first_ms": _f(e["arm_first_ms"], 0), "bent_arm_lunge": e["bent_arm_lunge"],
             "arm_first": (None if e["bent_arm_lunge"] is None else (not e["bent_arm_lunge"])),
             # --- parada / respuesta
             "parry": e["parry"] is not None, "t_parry": ts(e["parry"]["frame"]) if e["parry"] else None,
             "parry_dir": e["parry"]["dir"] if e["parry"] else None, "parry_vy": _f(e["parry"]["vy_peak"], 2) if e["parry"] else None,
             "parry_cues": "|".join(e["parry"]["cues"]) if e["parry"] else None,
             "riposte": e["riposte"] is not None, "riposte_delay_s": _f(e["riposte"]["delay_s"], 3) if e["riposte"] else None,
             # --- mano al tocar
             "h_sho_hit": _f(e["h_hit"], 3), "hand_hit": e["hand_hit"], "hand_hit_ok": e["hand_hit_ok"], "t_hit_own": ts(hit_f),
             # --- energia / quietud
             "speed_p95": _f(np.nanpercentile(sp[: end + 1], 95), 3), "speed_max": _f(np.nanmax(sp[: end + 1]), 3),
             "energy_prep": _f(e_prep, 3), "energy_final": _f(e_final, 3),
             "energy_ratio": _f(e_final / e_prep, 3) if (np.isfinite(e_prep) and e_prep > 1e-6 and np.isfinite(e_final)) else None,
             "still_guard": _f(np.nanmedian(e["still"][:g1]), 3), "still_prep": _f(np.nanmedian(e["still"][:fin0]), 3) if fin0 > 0 else None,
             "fps": fps, "T": T, **RF._timing_fields(F), "extension_reason": e.get("extension_reason"), "dev_line_reason": e.get("dev_line_reason"),
             "extension_observed": bool(e.get("extension_observed", e["wrist_valid"])[hit_f]),
             "ext_hit_legacy": e.get("ext_hit_legacy"), "ext_iso_hit_legacy": e.get("ext_iso_hit_legacy")}
        rows.append(d)
    return rows


# ----------------------------------------------------------------------------------------------- figuras
def plot_arm(sample: dict, row=None, out_png: str | Path = "arm.png", F: dict | None = None, title: str | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    F = F or arm_frames(sample, row)
    t = F["t"]; end = F["end"]
    fig, axes = plt.subplots(3, 2, figsize=(14, 8.5), sharex=True)
    for j, s in enumerate(SIDES):
        e = F[s]
        nm = _get(row, "fotl_name" if s == "L" else "fotr_name") or s
        ax = axes[0, j]
        ax.plot(t, e["ext"], "k", lw=1.6, label="ext (torsos)")
        ax.axhline(e["thr"], color="gray", ls=":", lw=1, label="umbral extendido")
        ax.fill_between(t, 0, 2.2, where=e["extended"], color="gold", alpha=0.25, label="extendido")
        ax.fill_between(t, 0, 2.2, where=e["threat"], color="orange", alpha=0.25, label="amenaza")
        for fz in e["feints"]:
            ax.plot(t[fz["peak"]], e["ext"][fz["peak"]], "v", color="magenta", ms=10, label="finta" if fz is e["feints"][0] else None)
        for fz in e["pumps"]:
            ax.plot(t[fz["peak"]], e["ext"][fz["peak"]], ".", color="purple", ms=7, label="bombeo" if fz is e["pumps"][0] else None)
        if isinstance(e["ext_start"], (int, np.integer)):
            ax.axvline(t[e["ext_start"]], color="green", lw=1.5, label="inicio ext")
        if isinstance(e["ext_peak"], (int, np.integer)):
            ax.plot(t[e["ext_peak"]], e["ext"][e["ext_peak"]], "o", color="green", ms=8, label="pico ext")
        if e["retract"] is not None:
            ax.axvline(t[e["retract"]], color="brown", ls="--", lw=1, label="retraccion")
        if isinstance(e["lunge_start"], (int, np.integer)):
            ax.axvline(t[e["lunge_start"]], color="blue", ls="--", lw=1.5, label=f"inicio {e['lunge_kind'] or 'fondo'}")
        if e["parry"]:
            ax.axvline(t[e["parry"]["frame"]], color="red", lw=2, label=f"parada ({e['parry']['dir']})")
        if e["riposte"]:
            ax.axvline(t[int(e["riposte"]["start"])], color="darkred", ls=":", lw=2, label="respuesta")
        ax.axvline(0, color="k", ls="-", lw=0.8, alpha=0.5)
        ax.set_ylim(0, 2.2); ax.set_ylabel("extension")
        af = f" | brazo-pie {e['arm_first_ms']:+.0f} ms" if e["arm_first_ms"] is not None else ""
        ax.set_title(f"{s}: {nm} | fintas={len(e['feints'])} bombeos={len(e['pumps'])} | mano al tocar: {e['hand_hit']} (h_sho={e['h_hit']:+.2f}){af}", fontsize=9)
        ax.legend(fontsize=6.5, loc="upper left", ncol=3)
        ax = axes[1, j]
        ax.plot(t, e["h_sho"], color="teal", lw=1.5, label="h_sho (muneca - hombro, torsos)")
        ax.plot(t, e["dev_line"], color="olive", lw=1, ls="--", label="dev_line (fuera de linea al pecho)")
        ax.axhline(0, color="gray", lw=0.8)
        ax2 = ax.twinx(); ax2.plot(t, e["fore_ang"], color="slateblue", lw=1, alpha=0.8, label="fore_ang (deg, + punta arriba)")
        ax2.plot(t, e["elbow_ang"] - 180, color="tan", lw=1, alpha=0.8, label="elbow_ang - 180")
        ax2.set_ylim(-180, 100)
        ax.set_ylim(-1.5, 1.0); ax.set_ylabel("altura mano")
        ax.plot(t[e["hit_f"]], e["h_hit"], "*", color="red", ms=12)
        ax.legend(fontsize=6.5, loc="upper left"); ax2.legend(fontsize=6.5, loc="lower left")
        ax.axvline(0, color="k", lw=0.8, alpha=0.5)
        ax = axes[2, j]
        ax.plot(t, e["speed"], color="crimson", lw=1.2, label="speed muneca (torsos/s)")
        ax.plot(t, e["still"] * 10, color="gray", lw=1, label="quietud x10 (std movil)")
        ax.plot(t, e["vy"], color="navy", lw=0.8, alpha=0.7, label="vy (+ arriba)")
        ax.axvline(0, color="k", lw=0.8, alpha=0.5)
        ax.set_ylim(-8, 12); ax.set_xlabel("t (s) respecto al tocado"); ax.set_ylabel("velocidad")
        ax.legend(fontsize=6.5, loc="upper left")
    ttl = title or f"{sample['meta'].get('clip_id')} | touch={_get(row, 'touch')} luces={_get(row, 'n_valid_lights')} | arbitro: {F['ref'].get('decision')}"
    fig.suptitle(ttl, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110); plt.close(fig)
    return out_png


def _kp_px(pose_raw: np.ndarray, j: int, W: int, H: int):
    p = pose_raw[j]
    if not (np.isfinite(p[0]) and np.isfinite(p[1])) or p[2] < CONF_MIN:
        return None
    return int(round(float(p[0]) * W)), int(round(float(p[1]) * H))


def montage(sample: dict, row=None, video_path: str | Path | None = None, out_png: str | Path = "montage.png", F: dict | None = None,
            max_frames: int = 7, cols: int | None = None):
    """Frames del video en los eventos de la mano (guardia, fintas, inicio/pico de extension, parada, tocado) con la
    muneca armada (circulo), antebrazo (linea) y hombro de cada tirador. L en cian, R en amarillo."""
    import cv2
    F = F or arm_frames(sample, row)
    T, end, fps = F["T"], F["end"], F["fps"]
    local, absf = frame_map(sample)
    events = [(0, "guardia t=%.2f" % F["t"][0])]
    for s in SIDES:
        e = F[s]
        for k, fz in enumerate(e["feints"][:2]):
            events.append((fz["peak"], f"{s} finta{k + 1}"))
        if isinstance(e["ext_start"], (int, np.integer)):
            events.append((int(e["ext_start"]), f"{s} inicio ext"))
        if isinstance(e["lunge_start"], (int, np.integer)):
            events.append((int(e["lunge_start"]), f"{s} inicio {e['lunge_kind'] or 'fondo'}"))
        if e["parry"]:
            events.append((int(e["parry"]["frame"]), f"{s} parada {e['parry']['dir']}"))
        if isinstance(e["ext_peak"], (int, np.integer)):
            events.append((int(e["ext_peak"]), f"{s} pico ext"))
    events.append((end, f"tocado (L:{F['L']['hand_hit']} R:{F['R']['hand_hit']})"))
    # ordenar, fusionar frames iguales, limitar
    events.sort(key=lambda x: x[0])
    merged = []
    for f, lab in events:
        f = int(np.clip(f, 0, T - 1))
        if merged and abs(merged[-1][0] - f) <= 1:
            merged[-1] = (merged[-1][0], merged[-1][1] + " + " + lab)
        else:
            merged.append((f, lab))
    if len(merged) > max_frames:   # conservar guardia, tocado y los mas informativos (fintas/paradas/inicios)
        keep = [merged[0], merged[-1]]
        mid = [m for m in merged[1:-1]]
        pri = lambda m: (("parada" in m[1]) * 3 + ("finta" in m[1]) * 2 + ("inicio ext" in m[1]) * 1)
        mid.sort(key=pri, reverse=True)
        keep += mid[: max_frames - 2]
        merged = sorted(keep, key=lambda x: x[0])
    cap = cv2.VideoCapture(str(video_path)) if video_path else None
    tiles = []
    raw = sample["poses"]
    for f, lab in merged:
        img = None
        if cap is not None and cap.isOpened():
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(absf[f]))
            ok, img = cap.read()
            if not ok:
                img = None
        if img is None:
            img = np.full((360, 640, 3), 40, np.uint8)
        H, W = img.shape[:2]
        pr = raw[local[f]]
        for i, (s, col) in enumerate(zip(SIDES, ((255, 255, 0), (0, 255, 255)))):
            e = F[s]; wri = e["armed_wrist"]; elb = wri - 2; sho = wri - 4
            pw, pe, ps = _kp_px(pr[i], wri, W, H), _kp_px(pr[i], elb, W, H), _kp_px(pr[i], sho, W, H)
            if ps and pe:
                cv2.line(img, ps, pe, col, 2)
            if pe and pw:
                cv2.line(img, pe, pw, col, 3)
            if pw:
                cv2.circle(img, pw, 12, col, 3)
                cv2.putText(img, f"{s} h={e['h_sho'][f]:+.2f} ext={e['ext'][f]:.2f}", (pw[0] - 60, pw[1] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        # recorte alrededor de los dos tiradores (cajas del npz, fracciones) con margen; altura fija 360 px
        bx = sample.get("boxes")
        if bx is not None and np.isfinite(bx[local[f]]).all():
            b = bx[local[f]]
            x0 = int(max(0, (min(b[:, 0]) - 0.04) * W)); x1 = int(min(W, (max(b[:, 2]) + 0.04) * W))
            y0 = int(max(0, (min(b[:, 1]) - 0.10) * H)); y1 = int(min(H, (max(b[:, 3]) + 0.04) * H))
            if x1 - x0 > 50 and y1 - y0 > 50:
                img = img[y0:y1, x0:x1]
        H2, W2 = img.shape[:2]
        img = cv2.resize(img, (int(360 * W2 / H2), 360))
        cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
        cv2.putText(img, f"t={F['t'][f]:+.2f}s f{int(absf[f])} | {lab}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    if cap is not None:
        cap.release()
    n = len(tiles); cols = cols or (4 if n > 4 else n)
    rows_n = int(math.ceil(n / cols))
    h = 360; w = max(tl.shape[1] for tl in tiles)
    canvas = np.zeros((rows_n * h, cols * w, 3), np.uint8)
    for k, tl in enumerate(tiles):
        r, c = divmod(k, cols)
        canvas[r * h:(r + 1) * h, c * w:c * w + tl.shape[1]] = tl
    cv2.imwrite(str(out_png), canvas)
    return out_png


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("npz"); ap.add_argument("--video", default=None); ap.add_argument("--out", default=".")
    a = ap.parse_args()
    smp = D.load_sample(a.npz)
    Fz = arm_frames(smp)
    for r in arm_stats(smp, None, F=Fz):
        print(json.dumps(r, ensure_ascii=False, default=str))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    plot_arm(smp, None, out / f"arm_{smp['meta'].get('clip_id')}.png", F=Fz)
    if a.video:
        montage(smp, None, a.video, out / f"montage_{smp['meta'].get('clip_id')}.png", F=Fz)

