"""attack_continuity.py - Estimación de continuidad y pausas de movimiento desde poses 2D; no adjudica prioridad.

Por tirador y frame: estado ofensivo {avanza_amenaza, avanza_doblado, parado, atras, fondo, nd} y segmentacion del ataque en
EPISODIOS: inicio = primer avance sostenido con extension progresiva del brazo (o brazo ya extendido); fin = tocado / primera luz,
parada > stop_end_s, marcha atras > back_min_s o retraccion del brazo > retract torsos. Dentro de un episodio las paradas cortas
(stop_min_s <= dur <= stop_end_s) son 'dudas' que no rompen el ataque pero se cuentan.

API (misma convencion que footwork / armwork):
    attack_episodes(sample, row=None) -> dict {"L": {...}, "R": {...}, "end", "fps", "T", "params"}
    attack_stats(sample, row=None)    -> list de 2 dict (uno por tirador) para la ficha del entrenador
    fencer_signals(poses, size, fps, fw=None) -> senales por tirador (vel. cadera en longitudes de pierna/s, arm_ext en torsos iso, fases)

Unidades: velocidad de cadera en L/s (L = longitud de pierna mediana del clip, isotropa, canonica: + hacia el rival; la misma senal que
footwork.footwork_frames.hip_vx, invariante a zoom/camara); extension del brazo en torsos isotropos (|muneca adelantada - centro de
hombros| / torso mediano). t = 0 en el frame de la primera luz (end = T - 1 - round(0.3 * fps)).

Umbrales (ver REPORT.md, calibracion en guardia vs paso_adelante de footwork sobre 206 clips):
    v_stop  = 0.30 L/s : |v| < v_stop = 'quieto' (percentil ~60 de |v| en guardia; solo el 8 % de los frames de paso_adelante/fondo quedan debajo)
    stop_min_s = 0.13 s (4 frames): un cruce por cero de la velocidad entre dos pasos dura <= 3 frames; una parada real >= 4
    stop_end_s = 0.20 s, back_min_s = 0.10 s, retract = 0.30 torsos (p99 del ruido de arm_ext en 0.15 s de guardia quieta = 0.32; con 0.15 el
    45 % de los ataques 'doblaban el brazo' por ruido)
"""
from __future__ import annotations
import math
import numpy as np
from . import rules_fie as RF

NOSE, L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI, L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
SIDES = ("L", "R")
FACING = {"L": 1.0, "R": -1.0}
CONF_MIN = 0.30
LUNGE_PHASES = ("fondo", "flecha", "balestra")
STATES = ["avanza_amenaza", "avanza_doblado", "parado", "atras", "fondo", "nd"]

PARAMS = dict(
    v_stop=0.30,        # L/s: |v cadera| < v_stop -> quieto (calibrado: calib_parado.csv / calib_curva.csv)
    stop_min_s=0.13,    # s: quieto sostenido >= -> PARADO (duda); menos = cruce por cero entre pasos / ruido
    stop_end_s=0.20,    # s: umbral heurístico que separa episodios; no equivale a perder prioridad arbitral
    back_min_s=0.10,    # s: v < -v_stop sostenido -> marcha atras (termina el ataque)
    adv_min_s=0.20,     # s: avance sostenido minimo para iniciar un ataque
    adv_gap_s=0.10,     # s: huecos que se funden dentro de un avance
    phrase_s=2.0,       # s: solo cuentan avances que terminan en los ultimos phrase_s antes de la luz
    threat_frac=0.50,   # brazo 'amenaza' si arm_ext >= guardia + threat_frac * (max - guardia)
    bent_frac=0.25,     # brazo 'doblado' si arm_ext < guardia + bent_frac * (max - guardia)
    min_range=0.15,     # torsos: si (max - guardia) < min_range el brazo no cambia -> umbrales absolutos
    threat_abs=1.05,    # torsos iso: brazo extendido absoluto (p50 al tocar del que puntua = 1.2; guardia p50 = 0.75)
    rise_min=0.10,      # torsos: subida minima de arm_ext dentro del avance para llamarlo extension progresiva
    retract=0.30,       # torsos: caida desde el maximo (con el brazo ya en amenaza) que termina el ataque ('dobla el brazo').
                        # La especificacion decia 0.15, pero el ruido de arm_ext en guardia quieta es p90 0.13 / p95 0.18 / p99 0.32 torsos
                        # en 0.15 s (calib2.py): con 0.15 el 45 % de los ataques 'doblaban el brazo' (ruido); 0.30 = p99 del ruido.
    retract_dead_s=0.10,# s antes del tocado en que la caida del brazo es el impacto, no una retraccion
    exploit_s=0.30,     # s: el rival 'aprovecha' la parada si inicia su accion en [inicio parada - exploit_s, fin parada + exploit_s]
    med_win=5, smooth=3,
)


# ----------------------------------------------------------------------------------------------- utilidades
def _odd(k):
    k = max(1, int(k)); return k if k % 2 else k + 1


def medfilt(x, k):
    k = _odd(k); x = np.asarray(x, np.float64)
    if k <= 1 or len(x) < k:
        return x.copy()
    xp = np.pad(x, k // 2, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(xp, k), axis=1)


def smooth(x, k):
    k = _odd(k); x = np.asarray(x, np.float64)
    if k <= 1 or len(x) < k:
        return x.copy()
    xp = np.pad(x, k // 2, mode="edge")
    return np.convolve(xp, np.ones(k) / k, mode="valid")


def interp_nan(a):
    a = np.asarray(a, np.float64).copy(); ok = np.isfinite(a)
    if ok.sum() == 0:
        return a
    if ok.sum() < len(a):
        t = np.arange(len(a)); a[~ok] = np.interp(t[~ok], t[ok], a[ok])
    return a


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


def merge_runs(runs, max_gap):
    if not runs:
        return []
    out = [list(runs[0])]
    for a, b in runs[1:]:
        if a - out[-1][1] <= max_gap:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [tuple(r) for r in out]


def _get(row, key, default=None):
    if row is None:
        return default
    v = row.get(key, default) if hasattr(row, "get") else getattr(row, key, default)
    if isinstance(v, float) and math.isnan(v):
        return default
    return v


def _t(f, end, fps):
    return None if f is None else round((int(f) - end) / fps, 3)


# ----------------------------------------------------------------------------------------------- senales
def _arm_ext_iso(Q: np.ndarray, torso: float, prm: dict, segment_id=None, supported=None) -> np.ndarray:
    """Q (T, 17, 2) canonica e isotropa (+x hacia el rival). Extension = |muneca ADELANTADA - centro de hombros| / torso.
    La muneca armada se elige por frame por geometria (la mas adelantada; las etiquetas izq/der de YOLO en perfil son ~azar),
    con mediana temporal de 7 frames sobre la decision para evitar parpadeo."""
    T = Q.shape[0]
    xl, xr = Q[:, L_WRI, 0], Q[:, R_WRI, 0]
    d = RF._segment_apply(xr - xl, lambda a: medfilt(interp_nan(a), 7), segment_id, supported)
    use_r = d >= 0
    only_r = np.isfinite(xr) & ~np.isfinite(xl); only_l = np.isfinite(xl) & ~np.isfinite(xr)
    use_r[only_r] = True; use_r[only_l] = False
    W = np.where(use_r[:, None], Q[:, R_WRI], Q[:, L_WRI])
    S = np.nanmean(Q[:, [L_SHO, R_SHO]], axis=1)
    ext = np.linalg.norm(W - S, axis=1) / torso
    wrist_valid = np.isfinite(ext)
    ext = RF._segment_apply(ext, lambda a: smooth(medfilt(interp_nan(a), prm["med_win"]), prm["smooth"]), segment_id, supported)
    return ext, wrist_valid


def fencer_signals(poses: np.ndarray, size, fps: float, fw=None, prm: dict = PARAMS, end_frame=None, segment_id=None, supported=None) -> dict:
    """poses (T, 2, 17, 3) preparadas (dataset.prepare: 30 fps, x de pista). fw: dict {'L': DataFrame, 'R': DataFrame} de
    footwork.footwork_frames (se calcula si falta). Devuelve por lado: v_hip_L (L/s), phase, valid, arm_ext (torsos), umbrales."""
    T = poses.shape[0]
    W, H = (size or [1280, 720])[:2]
    if fw is None:
        from . import footwork as FW
        cuts = (np.flatnonzero(np.diff(segment_id) != 0) + 1).tolist() if segment_id is not None else []
        df = FW.footwork_frames({"poses": poses, "lights": np.zeros((T, 4), np.float32),
                                 "meta": {"fps": fps, "size": [W, H], "analysis_touch_frame": end_frame, "prepared_cuts": cuts}, "prepared": True})
        fw = {sd: df[df.side == sd].reset_index(drop=True) for sd in SIDES}
    timing = RF._resolve_timing(T, fps, end_frame=end_frame)
    out = {"T": T, "fps": fps, **timing}
    end = timing["end"]
    ids = np.zeros(T, int) if segment_id is None else np.asarray(segment_id)
    for i, sd in enumerate(SIDES):
        P = poses[:, i]
        Q = P[:, :, :2].astype(np.float64).copy()
        Q[~(P[:, :, 2] >= CONF_MIN) | ~np.isfinite(Q).all(-1)] = np.nan
        Q[..., 0] = FACING[sd] * Q[..., 0] * (W / H)
        hip = np.nanmean(Q[:, [L_HIP, R_HIP]], axis=1); sho = np.nanmean(Q[:, [L_SHO, R_SHO]], axis=1)
        torso = float(np.nanmedian(np.linalg.norm(sho - hip, axis=1)))
        if not (np.isfinite(torso) and torso > 0.01):
            torso = 0.12
        f = fw[sd]
        v = np.asarray(f["hip_vx"].values, np.float64)
        phase = np.asarray(f["phase"].values).astype(str)
        valid = np.asarray(f["valid"].values, bool).copy()
        Lleg = float(f["leg_len_img"].values[0]) if "leg_len_img" in f else 1.9 * torso
        hip_x_L = np.asarray(f["hip_x_L"].values, np.float64) if "hip_x_L" in f else interp_nan(hip[:, 0]) / Lleg
        ext, wrist_valid = _arm_ext_iso(Q, torso, prm, ids, supported)
        wrist_valid &= np.isfinite(Q[:, [L_SHO, R_SHO, L_HIP, R_HIP]]).all((1, 2))
        valid &= wrist_valid & np.isfinite(v)
        if supported is not None:
            valid &= np.asarray(supported, bool)
        ext[~wrist_valid] = np.nan
        # niveles del brazo: guardia (mediana en frames 'guardia' del primer 0.5 s; si no, p20 del clip) y maximo (p98 hasta end+3)
        g1 = int(round(0.5 * fps))
        gsel = np.where((phase[:g1] == "guardia") & np.isfinite(ext[:g1]))[0]
        last = min(T, end + 4)
        ae_g = float(np.median(ext[gsel])) if len(gsel) >= 3 else (float(np.nanpercentile(ext[:last], 20)) if np.isfinite(ext[:last]).any() else np.nan)
        ae_max = float(np.nanpercentile(ext[:last], 98)) if np.isfinite(ext[:last]).any() else np.nan
        if np.isfinite(ae_g) and np.isfinite(ae_max) and ae_max - ae_g >= prm["min_range"]:
            thr_threat = ae_g + prm["threat_frac"] * (ae_max - ae_g); thr_bent = ae_g + prm["bent_frac"] * (ae_max - ae_g); src = "relativo"
        else:
            thr_threat = prm["threat_abs"]; thr_bent = prm["threat_abs"] - 0.25; src = "absoluto"
        aev = RF._segment_apply(RF._gradient(ext, fps, ids, wrist_valid), lambda a: smooth(a, prm["smooth"]), ids, wrist_valid)
        out[sd] = dict(side=sd, v_hip_L=v, phase=phase, valid=valid, segment_id=ids, Lleg=Lleg, torso=torso, hip_x_L=hip_x_L, arm_ext=ext, arm_ext_v=aev,
                       wrist_valid=wrist_valid, ae_guard=ae_g, ae_max=ae_max, thr_threat=float(thr_threat), thr_bent=float(thr_bent), thr_src=src,
                       threat=wrist_valid & (ext >= thr_threat), bent=wrist_valid & (ext < thr_bent),
                       lunge=valid & np.isin(phase, LUNGE_PHASES))
    return out


def offensive_state(S: dict, fps: float, prm: dict = PARAMS) -> np.ndarray:
    """Estado ofensivo por frame de un tirador (S = fencer_signals()[side])."""
    T = len(S["v_hip_L"]); v = S["v_hip_L"]
    st = np.full(T, "nd", dtype=object)
    bounds = list(RF._segments(T, S.get("segment_id"), S["valid"]))
    if bounds != [(0, T)]:
        for a, b in bounds:
            part = {k: val[a:b].copy() if isinstance(val, np.ndarray) and len(val) == T else val for k, val in S.items()}
            part["segment_id"] = np.zeros(b - a, int)
            st[a:b] = offensive_state(part, fps, prm)
        return st.astype(str)
    still = np.abs(v) < prm["v_stop"]
    n_stop = int(round(prm["stop_min_s"] * fps)); n_back = int(round(prm["back_min_s"] * fps))
    stop_mask = np.zeros(T, bool)
    for a, b in runs_of(still & ~S["lunge"]):
        if b - a >= n_stop:
            stop_mask[a:b] = True
    back_mask = np.zeros(T, bool)
    for a, b in runs_of((v <= -prm["v_stop"]) & ~S["lunge"]):
        if b - a >= n_back:
            back_mask[a:b] = True
    adv = v >= prm["v_stop"]
    st[adv & ~S["bent"]] = "avanza_amenaza"; st[adv & S["bent"]] = "avanza_doblado"
    st[~adv & ~still & ~back_mask] = "atras_breve"                    # v < -v_stop pero no sostenido -> se funde despues
    st[still & ~stop_mask] = "quieto_breve"
    st[stop_mask] = "parado"; st[back_mask] = "atras"; st[S["lunge"]] = "fondo"
    # los frames 'breves' (cruces por cero / retrocesos de 1-2 frames) heredan el estado anterior no breve
    prev = "nd"
    for t in range(T):
        if st[t] in ("quieto_breve", "atras_breve"):
            st[t] = prev if prev in ("avanza_amenaza", "avanza_doblado", "fondo") else ("parado" if st[t] == "quieto_breve" else "atras")
        else:
            prev = st[t]
    st[~np.asarray(S["valid"], bool)] = "nd"
    return st.astype(str)


# ----------------------------------------------------------------------------------------------- episodios
def _hit_frames(lights: np.ndarray, end: int, fps: float, row) -> dict:
    """Frame del tocado de cada tirador a partir de los canales de luces (rojo = L, verde = R) y dt_ms de la fila."""
    T = lights.shape[0]
    out = {"L": None, "R": None}
    for sd, k in (("L", 0), ("R", 1)):
        ch = lights[:, k] if lights is not None and lights.shape[1] > k else None
        if ch is None:
            continue
        lo = max(1, end - int(round(0.15 * fps)))
        ons = [t for t in range(lo, T) if ch[t] > 0.5 and ch[t - 1] <= 0.5]
        if ons:
            out[sd] = int(ons[0])
        elif ch[max(0, end - 1):end + 2].max() > 0.5 and ch[:lo].max() <= 0.5:
            out[sd] = int(end)
    nl = _get(row, "n_valid_lights"); dt = _get(row, "dt_ms")
    n = int(nl) if nl is not None else sum(v is not None for v in out.values())
    if n == 2 and dt is not None and (out["L"] is None or out["R"] is None):
        first = "L" if float(dt) > 0 else "R"; other = "R" if first == "L" else "L"
        out[first] = end; out[other] = min(T - 1, end + int(round(abs(float(dt)) / 1000 * fps)))
    if n == 1:
        touch = _get(row, "touch")
        if touch in ("left", "right"):
            out = {"L": end if touch == "left" else None, "R": end if touch == "right" else None}
        elif out["L"] is not None and out["R"] is not None:
            keep = "L" if out["L"] <= out["R"] else "R"; out = {keep: out[keep], ("R" if keep == "L" else "L"): None}
    return {"L": out["L"], "R": out["R"], "n_lights": n, "dt_ms": dt}


def _ext_onset(ae, f, lo, prm):
    """Frame en que arranca la extension que llega a 'amenaza' en f: retrocede desde f hasta el minimo local (tramo no creciente)."""
    m = f
    while m > lo and ae[m - 1] <= ae[m] + 1e-6:
        m -= 1
    trough = m
    # onset = primer frame tras el minimo en que se ha recorrido el 20 % de la subida
    level = ae[trough] + 0.2 * (ae[f] - ae[trough])
    g = trough
    while g < f and ae[g] < level:
        g += 1
    return int(g), int(trough)


def segment_attacks(S: dict, state: np.ndarray, end: int, hit: int | None, fps: float, prm: dict = PARAMS) -> dict:
    """Episodios de ataque de un tirador. Devuelve dict con 'episodes' (lista), 'stops' (todas las paradas en la frase), 'retreats',
    'prep_bent' (avances con el brazo doblado sin extension), 'init_frames' (instantes de inicio para el analisis del rival)."""
    T = len(state); v = S["v_hip_L"]; ae = S["arm_ext"]; threat = S["threat"]; bent = S["bent"]
    stop_end = int(round(prm["stop_end_s"] * fps)); n_stop = int(round(prm["stop_min_s"] * fps))
    last = int(min(T - 1, (hit if hit is not None else end)))          # el ataque no puede seguir tras el propio tocado / la luz
    ids = np.asarray(S.get("segment_id", np.zeros(T, int)))
    valid = np.asarray(S["valid"], bool) & (np.asarray(state) != "nd")
    bounds = list(RF._segments(last + 1, ids[:last + 1], valid[:last + 1]))
    if bounds != [(0, last + 1)]:
        result = {k: [] for k in ("episodes", "stops_all", "retreats_all", "prep_bent", "init_frames", "adv_runs")}
        result["last"] = last
        for a, b in bounds:
            if b < end - int(round(prm["phrase_s"] * fps)):
                continue
            part = {k: val[a:b].copy() if isinstance(val, np.ndarray) and len(val) == T else val for k, val in S.items()}
            part["segment_id"] = np.zeros(b - a, int)
            hit_part = hit - a if hit is not None and a <= hit < b else None
            sg = segment_attacks(part, state[a:b], min(end - a, b - a - 1), hit_part, fps, prm)
            for key in ("episodes", "stops_all", "retreats_all", "prep_bent"):
                for item in sg[key]:
                    item["start"] += a; item["end"] += a
                    for stop in item.get("stops", []):
                        stop["start"] += a; stop["end"] += a
                    if key == "episodes" and b <= last and item["end_reason"] in ("luz", "tocado"):
                        item["end_reason"] = "camera_cut" if ids[b] != ids[b - 1] else "missing_pose"
                        item["continuous"] = False
                    result[key].append(item)
            result["init_frames"].extend(a + f for f in sg["init_frames"])
            result["adv_runs"].extend((a + ra, a + rb) for ra, rb in sg["adv_runs"])
        return result
    adv_like = valid & ((v >= prm["v_stop"]) | S["lunge"])
    gap = int(round(prm["adv_gap_s"] * fps)); mn = int(round(prm["adv_min_s"] * fps))
    adv_runs = [r for r in merge_runs(runs_of(adv_like[:last + 1]), gap) if r[1] - r[0] >= mn]
    stops_all = [(a, b) for a, b in runs_of((state == "parado")[:last + 1]) if b - a >= n_stop]
    retreats_all = runs_of((state == "atras")[:last + 1])
    dead = int(round(prm["retract_dead_s"] * fps))
    episodes = []; prep_bent = []; init_frames = set()
    # inicios de extension (para el rival): primer frame de cada racha de amenaza precedida de no-amenaza
    for a, b in runs_of(threat[:last + 1]):
        if a > 0:
            on, _tr = _ext_onset(ae, a, max(0, a - int(1.2 * fps)), prm); init_frames.add(int(on))
    for a, b in runs_of(S["lunge"][:last + 1]):
        init_frames.add(int(a))
    cursor = 0
    for a, b in adv_runs:
        if b < end - int(round(prm["phrase_s"] * fps)) or a < cursor:
            continue
        a = max(a, cursor); bb = min(b, last + 1)
        if bb - a < 2:
            continue
        start = None; kind = None; prep = None
        if threat[a] or (a >= 2 and threat[a - 2:a + 1].mean() > 0.5):
            start, kind = a, "avance con el brazo extendido"
        else:
            th = np.where(threat[a:bb])[0]
            rise = float(np.nanmax(ae[a:bb]) - ae[a]) if np.isfinite(ae[a:bb]).any() else 0.0
            if len(th) and rise >= prm["rise_min"]:
                f = a + int(th[0]); on, tr = _ext_onset(ae, f, a, prm)
                if bent[a] and on > a + 2:
                    start, kind, prep = on, "extension durante el avance (antes: preparacion con el brazo doblado)", (a, on)
                else:
                    start, kind = a, "avance con extension progresiva"
            else:
                prep_bent.append({"start": int(a), "end": int(bb), "dur_s": round((bb - a) / fps, 3), "ae_mean": float(np.nanmean(ae[a:bb]))})
                continue
        if prep is not None:
            prep_bent.append({"start": int(prep[0]), "end": int(prep[1]), "dur_s": round((prep[1] - prep[0]) / fps, 3), "ae_mean": float(np.nanmean(ae[prep[0]:prep[1]]))})
        # --- recorrer hasta el fin del episodio
        f = start; reason = None; stops = []; ae_run_max = -np.inf; threat_seen = False; end_f = last
        while f <= last:
            stt = state[f]
            if S["threat"][f]:
                threat_seen = True
            if np.isfinite(ae[f]):
                ae_run_max = max(ae_run_max, ae[f])
            if stt == "parado":
                # racha completa de parado desde f
                b2 = f
                while b2 <= last and state[b2] == "parado":
                    b2 += 1
                dur = b2 - f
                if dur > stop_end and b2 <= last:
                    reason, end_f = "parada", f; break
                if dur > stop_end and b2 > last:
                    # parado hasta la luz: el ataque termino en la parada
                    reason, end_f = "parada", f; break
                stops.append({"start": int(f), "end": int(b2), "dur_s": round(dur / fps, 3)})
                f = b2; continue
            if stt == "atras":
                reason, end_f = "marcha_atras", f; break
            if threat_seen and stt != "fondo" and f < last - dead and np.isfinite(ae[f]) and ae_run_max - ae[f] > prm["retract"] and ae[f] < S["thr_threat"]:
                reason, end_f = "dobla_brazo", f; break
            f += 1
        if reason is None:
            end_f = last; reason = "tocado" if (hit is not None and last == hit) else "luz"
        ep = {"start": int(start), "end": int(end_f), "kind": kind, "end_reason": reason, "dur_s": round((end_f - start) / fps, 3),
              "stops": stops, "n_stops": len(stops), "t_stopped_s": round(sum(s["dur_s"] for s in stops), 3),
              "disp_L": float(S["hip_x_L"][min(end_f, T - 1)] - S["hip_x_L"][start]) if np.isfinite(S["hip_x_L"][[start, min(end_f, T - 1)]]).all() else float("nan"),
              "lunge": bool(S["lunge"][start:end_f + 1].any()), "bent_frac": float(bent[start:end_f + 1].mean()) if end_f >= start else 0.0,
              "continuous": len(stops) == 0 and reason in ("tocado", "luz")}
        episodes.append(ep); init_frames.add(int(start))
        cursor = end_f + 1
        if reason in ("tocado", "luz"):
            break
    # reanudacion por FONDO: si el ultimo episodio termino antes de la luz (parada / atras / dobla) y despues hay un fondo (footwork) que
    # llega a la luz, es un ataque final aunque la extension no alcance el nivel de 'amenaza' (impacto / oclusion de la muneca al tocar)
    if (not episodes or episodes[-1]["end_reason"] not in ("tocado", "luz")):
        lr = [(a, b) for a, b in runs_of(S["lunge"][:last + 1]) if a >= cursor and b >= last - int(round(0.4 * fps))]
        if lr:
            a = lr[0][0]
            ep = {"start": int(a), "end": int(last), "kind": "fondo final (reanudacion; amenaza no medible)", "end_reason": "tocado" if (hit is not None and last == hit) else "luz",
                  "dur_s": round((last - a) / fps, 3), "stops": [], "n_stops": 0, "t_stopped_s": 0.0,
                  "disp_L": float(S["hip_x_L"][min(last, T - 1)] - S["hip_x_L"][a]) if np.isfinite(S["hip_x_L"][[a, min(last, T - 1)]]).all() else float("nan"),
                  "lunge": True, "bent_frac": float(bent[a:last + 1].mean()), "continuous": False}
            episodes.append(ep); init_frames.add(int(a))
    return {"episodes": episodes, "stops_all": [{"start": int(a), "end": int(b), "dur_s": round((b - a) / fps, 3)} for a, b in stops_all],
            "retreats_all": [{"start": int(a), "end": int(b), "dur_s": round((b - a) / fps, 3)} for a, b in retreats_all],
            "prep_bent": prep_bent, "init_frames": sorted(init_frames), "adv_runs": [(int(a), int(b)) for a, b in adv_runs], "last": last}


def attack_episodes(sample: dict, row=None, prm: dict = PARAMS, fw=None, sig=None) -> dict:
    """Episodios de ataque por tirador. sample: dataset.load_sample() (o dict con poses preparadas + 'prepared': True)."""
    from . import dataset as D
    poses, lights, _a, fps = D.prepare(sample)
    T = poses.shape[0]
    timing = RF._sample_timing(sample, T, fps)
    end = timing["end"]
    masks = RF._joint_masks(poses, timing["time_reliability"])
    size = sample.get("meta", {}).get("size")
    if sig is None:
        if fw is None:
            from . import footwork as FW
            frames = FW.footwork_frames(sample)
            fw = {sd: frames[frames.side == sd].reset_index(drop=True) for sd in SIDES}
        sig = fencer_signals(poses, size, fps, fw=fw, prm=prm, end_frame=end, segment_id=timing["segment_id"], supported=timing["supported"])
    sig = {sd: {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in sig[sd].items()} for sd in SIDES}
    for i, sd in enumerate(SIDES):
        S = sig[sd]
        S["segment_id"] = timing["segment_id"]
        S["valid"] &= masks["phase"][:, i] & masks["arm"][:, i] & timing["supported"]
        S["state_reason"] = (RF._measurement_reason(timing, masks, "phase", end, i)
                              or RF._measurement_reason(timing, masks, "arm", end, i))
        if S["state_reason"]:
            S["valid"][end] = False
            S["arm_ext"][end] = np.nan
        S["lunge"] &= S["valid"]
    if row is None:
        row = {k: sample.get("meta", {}).get(k) for k in ("n_valid_lights", "dt_ms", "touch")}
    hits = _hit_frames(lights, end, fps, row)
    out = {"T": T, "fps": fps, **RF._timing_fields(timing), "hits": hits, "params": dict(prm), "sides": {},
           "segment_id": timing["segment_id"].tolist()}
    seg = {}
    for sd in SIDES:
        S = sig[sd]; st = offensive_state(S, fps, prm)
        seg[sd] = segment_attacks(S, st, end, hits.get(sd), fps, prm)
        seg[sd]["state"] = st
    for sd in SIDES:
        o = "R" if sd == "L" else "L"
        S = sig[sd]; sg = seg[sd]; eps = sg["episodes"]
        ex = int(round(prm["exploit_s"] * fps))
        stops_in_attack = []
        if eps:
            a0 = eps[0]["start"]; a1 = eps[-1]["end"]
            for s in sg["stops_all"]:
                if s["end"] > a0 and s["start"] <= max(a1, sg["last"]):
                    exploited = [f for f in seg[o]["init_frames"] if s["start"] - ex <= f <= s["end"] + ex]
                    stops_in_attack.append(dict(s, t_start=_t(s["start"], end, fps), t_end=_t(s["end"], end, fps), rival_init_frames=exploited, exploited=bool(exploited)))
        for e in eps:
            e["t_start"] = _t(e["start"], end, fps); e["t_end"] = _t(e["end"], end, fps)
            for s in e["stops"]:
                s["t_start"] = _t(s["start"], end, fps); s["t_end"] = _t(s["end"], end, fps)
        out["sides"][sd] = {"episodes": eps, "stops": stops_in_attack, "retreats": sg["retreats_all"], "prep_bent": sg["prep_bent"],
                            "init_frames": sg["init_frames"], "state": sg["state"].tolist(), "hit": hits.get(sd),
                            "state_reason": S.get("state_reason"), "arm_ext_touch": float(S["arm_ext"][end]) if np.isfinite(S["arm_ext"][end]) else None,
                            "thr": {"v_stop_Ls": prm["v_stop"], "ae_guard": S["ae_guard"], "ae_max": S["ae_max"], "thr_threat": S["thr_threat"], "thr_bent": S["thr_bent"], "src": S["thr_src"], "Lleg_img": S["Lleg"], "torso_img": S["torso"]},
                            "state_frac": {k: float((sg["state"][:end + 1] == k).mean()) for k in STATES}}
    return out


def attack_stats(sample: dict, row=None, prm: dict = PARAMS, fw=None, sig=None, ep=None) -> list[dict]:
    """Dos filas (L, R) para la ficha del entrenador: n_paradas, tiempo parado durante el ataque, ataque continuo si/no, tiempo desde la
    ultima parada al tocado, longitud del ataque (s y longitudes de pierna), rival_aprovecha_parada, marcha atras, dobla el brazo."""
    if ep is None:
        ep = attack_episodes(sample, row, prm, fw=fw, sig=sig)
    fps, end = ep["fps"], ep["end"]
    touch = _get(row, "touch") if row is not None else None
    rows = []
    for sd in SIDES:
        d = ep["sides"][sd]; eps = d["episodes"]; o = "R" if sd == "L" else "L"
        hit = d["hit"]; last = hit if hit is not None else end
        r = {"side": sd, "scored": (None if touch not in ("left", "right") else (touch == ("left" if sd == "L" else "right"))),
             "n_lights": ep["hits"]["n_lights"], "attack": bool(eps), "n_episodes": len(eps),
             "t_attack_start": eps[0]["t_start"] if eps else None, "t_attack_end": eps[-1]["t_end"] if eps else None,
             "attack_kind": eps[0]["kind"] if eps else None, "end_reason": eps[-1]["end_reason"] if eps else None,
             "attack_len_s": round((eps[-1]["end"] - eps[0]["start"]) / fps, 3) if eps else None,
             "attack_disp_L": round(sum(e["disp_L"] for e in eps if np.isfinite(e["disp_L"])), 3) if eps else None,
             "n_paradas": len(d["stops"]), "t_parado_s": round(sum(s["dur_s"] for s in d["stops"]), 3),
             "parada_max_s": round(max([s["dur_s"] for s in d["stops"]], default=0.0), 3),
             "ataque_continuo": bool(eps) and len(eps) == 1 and eps[0]["continuous"] and not d["stops"],
             "t_ultima_parada_a_tocado_s": round((last - d["stops"][-1]["end"]) / fps, 3) if d["stops"] else None,
             "rival_aprovecha_parada": any(s["exploited"] for s in d["stops"]),
             "marcha_atras": any(e["end_reason"] == "marcha_atras" for e in eps) or (bool(eps) and any(rt["start"] >= eps[0]["start"] and rt["start"] <= last for rt in d["retreats"])),
             "dobla_brazo": any(e["end_reason"] == "dobla_brazo" for e in eps),
             "prep_doblado_s": round(sum(p["dur_s"] for p in d["prep_bent"]), 3),
             "bent_frac_attack": round(float(np.mean([e["bent_frac"] for e in eps])), 3) if eps else None,
             "lunge": any(e["lunge"] for e in eps),
             "frac_parado_frase": round(d["state_frac"]["parado"], 3), "frac_atras_frase": round(d["state_frac"]["atras"], 3),
             "frac_avanza_doblado_frase": round(d["state_frac"]["avanza_doblado"], 3),
             "thr_src": d["thr"]["src"], "v_stop_Ls": prm["v_stop"], **RF._timing_fields(ep),
             "state_reason": d.get("state_reason"), "arm_ext_touch": d.get("arm_ext_touch")}
        # ventana final (ultimos 0.6 s antes de la luz): que hacia el tirador cuando llego el tocado
        st = np.asarray(d["state"]); w0 = max(0, end - int(round(0.6 * fps))); fin = st[w0:end + 1]
        for k in ("parado", "atras", "avanza_doblado", "avanza_amenaza", "fondo"):
            r[f"frac_{k}_final"] = round(float((fin == k).mean()), 3) if len(fin) else 0.0
        r["state_at_touch"] = str(st[min(end, len(st) - 1)])
        # 'se para en el ataque' = alguna parada dentro del ataque o el ataque termina por parada
        r["se_para"] = r["n_paradas"] > 0 or r["end_reason"] == "parada"
        rows.append(r)
    return rows


def describe(ep: dict, side: str) -> str:
    """Texto corto (ficha / explicacion) de los episodios de un tirador."""
    d = ep["sides"][side]; fps, end = ep["fps"], ep["end"]
    if not d["episodes"]:
        pb = d["prep_bent"]
        return "sin ataque (avance + amenaza) detectado" + (f"; avanza con el brazo doblado {sum(p['dur_s'] for p in pb):.2f} s (preparacion)" if pb else "")
    bits = []
    for k, e in enumerate(d["episodes"]):
        s = f"ataque {k + 1}: {e['t_start']:+.2f} -> {e['t_end']:+.2f} s ({e['kind']}; fin: {e['end_reason']}"
        if e["stops"]:
            s += "; dudas: " + ", ".join(f"{x['t_start']:+.2f} s ({x['dur_s']:.2f} s)" for x in e["stops"])
        bits.append(s + ")")
    if d["stops"]:
        bits.append("paradas en el ataque: " + ", ".join(f"{x['t_start']:+.2f}..{x['t_end']:+.2f} s" + (" (el rival aprovecha)" if x["exploited"] else "") for x in d["stops"]))
    return "; ".join(bits)
