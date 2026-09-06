"""rules_fie_v2.py - Arbitro por reglas FIE (florete) v2, explicable, a partir de poses 2D.

Misma API que fencingly_v2.rules_fie.referee(X, names, fps, meta) -> dict(decision, confidence, events, explanation, ...).
Cambios respecto a v1 (motivo: v1 regalaba la prioridad con 'paradas' detectadas por cualquier pico de contacto):
  (i)   PARADA estricta: el defensor tiene el brazo (semi)extendido (arm_ext >= parry_ext_rel * max del clip), su muneca
        hace un desplazamiento vertical brusco (>= parry_disp torsos en +-parry_win_s del pico de contacto) mientras el
        atacante tenia una extension en curso; nunca en los ultimos parry_dead_s antes del tocado (impacto).
  (ii)  Inicio del ATAQUE = primer avance sostenido (>= adv_min_s, hip_vx > adv_v) con extension progresiva (arm_ext
        sube >= att_rise torsos y llega a semi-extendido) o brazo ya extendido de forma sostenida (linea >= line_min_s);
        si el avance va con el brazo doblado, el ataque empieza cuando arranca la extension (lo anterior es preparacion).
  (iii) Ataque en preparacion: el rival avanzaba con el brazo doblado (< prep_bent_rel * max) sin extender cuando yo
        empiezo a extender -> gano.
  (iv)  Contraataque: extension sin avance mientras el otro ya avanzaba extendiendo -> pierdo salvo que toque
        >= tempo_ms antes (dt_ms).
  (v)   Desempate: own_share_closing de los ultimos share_win_s y penalizacion por >= 2 fintas (picos de arm_ext con
        prominencia >= feint_prom torsos antes de la extension final).
  (vi)  Confianza numerica calibrada (0.5-0.95; por tipo de regla, ajustada en la mitad de calibracion) y abstencion
        ('indeterminado', 0.5) si la evidencia es debil. Con UNA luz decide el aparato (confianza 0.95).
Convenciones: t = 0 en el frame del tocado (end = T - 1 - round(0.3 * fps)); unidades como features.py (hip_vx en
fraccion de imagen/s con + hacia el rival; arm_ext / wrist en torsos).
"""
from __future__ import annotations
import math
import numpy as np
from . import rules_fie as R1

PARAMS: dict = dict(
    med_win_s=0.17, smooth_s=0.10,
    adv_v=0.06, adv_min_s=0.30, adv_gap_s=0.17,
    semi_rel=0.60,          # semi-extendido: arm_ext >= 0.6 * max(clip)
    full_rel=0.80,          # extendido: arm_ext >= 0.8 * max(clip)
    ae_floor=0.30,          # maximo minimo (evita clips con brazo perdido)
    att_rise=0.15,          # subida de arm_ext dentro del avance para llamarlo 'extension progresiva'
    line_min_s=0.40,
    ext_rise_min=0.20, ext_lookback_s=1.2, onset_frac=0.20, ext_recent_s=0.5,
    prep_bent_rel=0.60,     # (iii) el rival va 'doblado' si arm_ext < 0.7 * max
    prep_aev_max=0.5,       # ... y no esta extendiendo (arm_ext_v <= 0.5 torsos/s)
    tempo_ms=200.0,         # (iv) el contraataque gana solo si toca >= tempo_ms antes
    parry_ext_rel=0.60, parry_disp=0.25, parry_win_s=0.10, parry_dead_s=0.10, parry_max_before_s=0.8,
    contact_rel=3.0, contact_abs=40.0,
    riposte_hit_s=0.60, riposte_ext_s=0.40,
    share_win_s=0.60, share_thr=0.60,
    feint_prom=0.15, feint_reach_rel=0.60, feint_min_gap_s=0.13, n_feints_pen=2,
    tol_s=0.067,
    lunge_v=0.18,
    # --- orden de decision: 'estricto' = tal cual se especifico (i-v); 'empirico' = parada -> ataque en preparacion ->
    #     atacante = quien presiona (frac_adv_prep) -> extiende antes -> desempates (hallazgos de discover: AUC 0.69-0.72)
    mode="empirico",
    parry_rule="off",       # "first" (i: decide antes que nada) | "defender_only" (solo si el que para no presiona) | "off" (solo explicativa)
    prep_rule=False,        # (iii) decisiva (True) o solo explicativa (False): medida 2/4 en los datos
    prep_from_s=1.2, prep_to_s=0.4, prep_frac_diff=0.10,
    parry_def_still=True,   # el que para no avanza en el contacto
    parry_att_semi=True,    # el atacante lleva el brazo (semi)extendido en el contacto
    # confianzas por tipo de regla (se recalibran con calibrate())
    conf=dict(parada_respuesta=0.75, ataque_en_preparacion=0.70, ataque_vs_contraataque=0.70, contraataque_con_tiempo=0.60,
              ataque_primero=0.65, simultaneo_desempate=0.60, fintas=0.70, desempate_share=0.60, abstencion=0.50, aparato=0.95,
              ataque_presion=0.62, extension_primero=0.58, presion_brazo_doblado=0.55, linea=0.60),   # calibradas (Laplace, mitad de ajuste)
)
SIDE_ES = {"L": "izquierda", "R": "derecha"}
DECISION_OF = {"L": "left", "R": "right"}


# ----------------------------------------------------------------------------------------------- utilidades
def _odd(k):
    k = max(1, int(k)); return k if k % 2 else k + 1


def medfilt(x, k):
    k = _odd(k)
    if k <= 1 or len(x) < k:
        return np.asarray(x, np.float64).copy()
    xp = np.pad(np.asarray(x, np.float64), k // 2, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(xp, k), axis=1)


def smooth(x, k):
    k = _odd(k)
    if k <= 1 or len(x) < k:
        return np.asarray(x, np.float64).copy()
    xp = np.pad(np.asarray(x, np.float64), k // 2, mode="edge")
    return np.convolve(xp, np.ones(k) / k, mode="valid")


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


def fmt_t(f, end, fps):
    return "t=?" if f is None else f"t={(f - end) / fps:+.2f} s"


# ----------------------------------------------------------------------------------------------- senales limpias
def clean_signals(X, names, fps, P=PARAMS, meta=None):
    segmented = R1._segmented_clean(X, names, fps, P, meta, clean_signals)
    if segmented is not None:
        return segmented
    idx = {n: i for i, n in enumerate(names)}
    T = X.shape[0]; km = _odd(round(P["med_win_s"] * fps)); ks = _odd(round(P["smooth_s"] * fps)); dt = 1.0 / fps
    S = {"T": T, "fps": fps}
    for s in ("L", "R"):
        ae = medfilt(X[:, idx[f"{s}_arm_ext"]], km); hx = medfilt(X[:, idx[f"{s}_hip_x_abs"]], km)
        wx = medfilt(X[:, idx[f"{s}_wrist_x"]], km); wy = medfilt(X[:, idx[f"{s}_wrist_y"]], km)
        wvx = R1._gradient(wx, fps); wvy = R1._gradient(wy, fps)
        wacc = np.sqrt(R1._gradient(wvx, fps) ** 2 + R1._gradient(wvy, fps) ** 2)
        S[s] = {"ae": smooth(ae, ks), "aev": smooth(R1._gradient(ae, fps), ks), "hv": smooth(R1._gradient(hx, fps), ks),
                "wx": wx, "wy": wy, "wacc": wacc}
    S["cp"] = np.sqrt(np.clip(S["L"]["wacc"], 0, None) * np.clip(S["R"]["wacc"], 0, None))
    S["contact_peak"] = X[:, idx["contact_peak"]] if "contact_peak" in idx else np.zeros(T)
    S["dist"] = medfilt(X[:, idx["dist"]], km)
    S["lights"] = {k: X[:, idx[k]] for k in ("light_red_L", "light_green_R", "light_white_L", "light_white_R") if k in idx}
    return S


# ----------------------------------------------------------------------------------------------- tocados (luces)
def hit_frames(S, end, meta):
    fps, T = S["fps"], S["T"]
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
    if meta is not None and len(meta) > 0:        # dict o pandas.Series (`if meta:` es ambiguo con Series)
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
                tl = eval(tl, {"None": None, "nan": float("nan")})
            except Exception:
                tl = None
        if isinstance(tl, dict) and n == 1:
            side = "L" if tl.get("red_L") is not None else ("R" if tl.get("green_R") is not None else None)
            if side:
                out = {"L": end if side == "L" else None, "R": end if side == "R" else None}
    if n == 1 and out["L"] is None and out["R"] is None:
        # sin canales: usa el signo de dt o la luz que este encendida al final
        for side, key in (("L", "light_red_L"), ("R", "light_green_R")):
            ch = S["lights"].get(key)
            if ch is not None and ch[end:].max() > 0.5:
                out[side] = end
    out["n_lights"] = n; out["dt_ms"] = dt_ms
    return out


# ----------------------------------------------------------------------------------------------- detectores por tirador
def detect_fencer(S, side, end, P=PARAMS):
    from scipy.signal import find_peaks
    fps, T = S["fps"], S["T"]; sg = S[side]
    ae, aev, hv = sg["ae"], sg["aev"], sg["hv"]
    last = min(T - 1, end + int(round(0.1 * fps)))
    tol = max(1, int(round(P["tol_s"] * fps)))
    ev = {"side": side}
    aemax = max(P["ae_floor"], float(np.percentile(ae[:last + 1], 98)))
    ev["aemax"] = aemax
    semi = ae >= P["semi_rel"] * aemax; full = ae >= P["full_rel"] * aemax
    ev["semi"] = semi; ev["full"] = full
    # --- avances / retrocesos sostenidos
    gap = int(round(P["adv_gap_s"] * fps)); mn = int(round(P["adv_min_s"] * fps))
    adv_runs = [r for r in merge_runs(runs_of(hv[:last + 1] > P["adv_v"]), gap) if r[1] - r[0] >= mn]
    ret_runs = [r for r in merge_runs(runs_of(hv[:last + 1] < -P["adv_v"]), gap) if r[1] - r[0] >= mn]
    ev["adv_runs"], ev["ret_runs"] = adv_runs, ret_runs
    # --- extension final: tramo semi-extendido que incluye el tocado o termina <= ext_recent_s antes
    rec = int(round(P["ext_recent_s"] * fps))
    semi_runs = [r for r in runs_of(semi[:last + 1]) if r[1] >= end - rec]
    ev["ext_start"] = ev["ext_since"] = ev["ext_peak"] = ev["ext_end"] = None; ev["ext_amp"] = 0.0
    if semi_runs:
        a, b = semi_runs[0]
        seg_hi = max(a + 1, min(b, last + 1))
        peak = a + int(np.argmax(ae[a:seg_hi]))
        look = max(0, a - int(round(P["ext_lookback_s"] * fps)))
        trough = None
        if a > look:
            m = look + int(np.argmin(ae[look:a + 1]))
            if ae[peak] - ae[m] >= P["ext_rise_min"]:
                trough = m
        if trough is not None:
            level = ae[trough] + P["onset_frac"] * (ae[peak] - ae[trough])
            f = trough
            while f < a and ae[f] < level:
                f += 1
            start = int(f); amp = float(ae[peak] - ae[trough])
        else:
            start = int(a); amp = float(ae[peak] - ae[max(0, a - 1)])
        ev.update({"ext_start": start, "ext_since": int(a), "ext_peak": int(peak), "ext_end": int(b), "ext_amp": amp, "ext_from_window_start": a == 0})
    ev["ext_at_hit"] = bool(semi[max(0, end - tol):min(T, end + 2)].any())
    ev["full_at_hit"] = bool(full[max(0, end - tol):min(T, end + 2)].any())
    # --- linea: extendido (full) de forma sostenida >= line_min_s (tolerando 2 frames de caida)
    need = int(round(P["line_min_s"] * fps))
    full_runs = merge_runs(runs_of(full[:last + 1]), 2)
    ev["line_runs"] = [r for r in full_runs if r[1] - r[0] >= need]
    # --- fondo (pico de hip_vx en los ultimos 0.9 s)
    lo = max(0, end - int(round(0.9 * fps)))
    pk = lo + int(np.argmax(hv[lo:last + 1]))
    ev["lunge_start"] = None; ev["lunge_v"] = float(hv[pk])
    if hv[pk] >= P["lunge_v"]:
        base_lo = max(0, pk - int(round(0.7 * fps)))
        base = max(0.0, float(np.min(hv[base_lo:pk + 1])))
        level = base + P["onset_frac"] * (hv[pk] - base)
        f = pk
        while f > base_lo and hv[f - 1] > level:
            f -= 1
        ev["lunge_start"] = int(f); ev["lunge_peak"] = int(pk)
    # --- (ii) inicio del ataque
    ev["t_attack"] = None; ev["attack_kind"] = None; ev["prep_adv"] = None
    for a, b in adv_runs:
        if b < end - int(round(1.5 * fps)):
            continue                                            # avance antiguo (fuera de la frase final)
        bb = min(b, end + 1)
        rise = float(ae[a:bb].max() - ae[a]) if bb > a else 0.0
        reach = bool(semi[a:bb].any()) if bb > a else False
        line_before = any(ra <= a - need and rb >= a - tol for ra, rb in ev["line_runs"]) or (a >= need and bool(full[a - need:a].mean() > 0.9))
        if line_before or (bool(semi[a]) and bool(semi[a:bb].mean() > 0.8)):
            ev["t_attack"], ev["attack_kind"] = int(a), "avance con el brazo extendido"; break
        if rise >= P["att_rise"] and reach and (ev["ext_start"] is None or ev["ext_start"] <= a + tol or (ev["ext_start"] < bb)):
            if ev["ext_start"] is not None and ev["ext_start"] > a + tol and float(ae[a]) < P["prep_bent_rel"] * aemax:
                # avanza doblado y extiende dentro del avance: ataque desde la extension, antes preparacion
                ev["t_attack"], ev["attack_kind"] = int(ev["ext_start"]), "extension durante el avance (antes: preparacion)"
                ev["prep_adv"] = (int(a), int(ev["ext_start"]))
            else:
                ev["t_attack"], ev["attack_kind"] = int(a), "avance con extension progresiva"
            break
        # avance con el brazo doblado sin extension: preparacion
        if ev["prep_adv"] is None:
            ev["prep_adv"] = (int(a), int(bb))
    if ev["t_attack"] is None and ev["ext_start"] is not None:
        # extension sin avance sostenido: ataque desde parado / contraataque (se decide en la frase)
        moving = any(a <= ev["ext_start"] <= b + tol for a, b in adv_runs) or (ev["lunge_start"] is not None and abs(ev["lunge_start"] - ev["ext_start"]) <= int(round(0.25 * fps)))
        ev["ext_kind"] = "extension con desplazamiento" if moving else "extension sin desplazamiento"
    else:
        ev["ext_kind"] = None
    # --- fintas antes de la extension final
    stop = ev["ext_start"] if ev["ext_start"] is not None else max(2, end - int(round(0.3 * fps)))
    seg = ae[:max(2, stop + 1)]
    ev["feints"] = []
    if len(seg) >= 5:
        pk_, props = find_peaks(seg, prominence=P["feint_prom"], distance=max(1, int(round(P["feint_min_gap_s"] * fps))))
        ev["feints"] = [int(p) for p, pr in zip(pk_, props["prominences"]) if seg[p] >= P["feint_reach_rel"] * aemax]
    ev["n_feints"] = len(ev["feints"])
    # --- cierre de distancia en los ultimos share_win_s
    w0 = max(0, end - int(round(P["share_win_s"] * fps)))
    ev["closing"] = float(np.clip(hv[w0:end + 1], 0, None).sum())
    ev["retreat_last_s"] = float((hv[max(0, end - int(fps)):end + 1] < -P["adv_v"]).mean())
    # --- presion en la preparacion: fraccion de frames avanzando en [-prep_from_s, -prep_to_s]
    p0 = max(0, end - int(round(P["prep_from_s"] * fps))); p1 = max(p0 + 1, end - int(round(P["prep_to_s"] * fps)))
    ev["frac_adv_prep"] = float((hv[p0:p1] > P["adv_v"]).mean())
    ev["aev_last"] = float(np.mean(aev[max(0, end - int(round(0.4 * fps))):end + 1]))
    return ev


# ----------------------------------------------------------------------------------------------- parada estricta (i)
def contact_candidates(S, end, P=PARAMS):
    cp = S["cp"]; fps = S["fps"]
    last = min(len(cp) - 1, end + int(round(0.1 * fps)))
    thr = max(P["contact_abs"], P["contact_rel"] * float(np.median(cp[:last + 1])))
    cands = [i for i in range(1, last) if cp[i] >= cp[i - 1] and cp[i] > cp[i + 1] and cp[i] >= thr]
    # + picos binarios de features.contact_peak
    cpk = S.get("contact_peak")
    if cpk is not None:
        for a, b in runs_of(cpk[:last + 1] > 0.5):
            m = a + int(np.argmax(cp[a:b]))
            if all(abs(m - c) > 2 for c in cands):
                cands.append(int(m))
    return sorted(set(int(c) for c in cands))


def detect_parry(S, dside, ev_d, ev_a, hit_d, contacts, P=PARAMS):
    """Parada del defensor `dside` frente al atacante ev_a: contacto en [inicio del ataque rival, tocado defensor - dead],
    brazo del defensor semi-extendido, muneca del defensor con desplazamiento vertical brusco >= parry_disp en +-parry_win_s,
    y el atacante con la extension en curso (ext_start <= contacto y semi/extendiendo en el contacto)."""
    fps, T = S["fps"], S["T"]
    sgd, sga = S[dside], S[ev_a["side"]]
    att_start = ev_a["t_attack"] if ev_a["t_attack"] is not None else ev_a["ext_start"]
    if att_start is None:
        return None
    tol = max(1, int(round(P["tol_s"] * fps)))
    f_from = max(att_start - tol, hit_d - int(round(P["parry_max_before_s"] * fps)))
    f_to = hit_d - int(round(P["parry_dead_s"] * fps))
    win = int(round(P["parry_win_s"] * fps))
    best = None
    for c in contacts:
        if c < f_from or c > f_to:
            continue
        if sgd["ae"][c] < P["parry_ext_rel"] * ev_d["aemax"]:
            continue
        lo, hi = max(0, c - win), min(T - 1, c + win)
        disp = float(sgd["wy"][lo:hi + 1].max() - sgd["wy"][lo:hi + 1].min())
        if disp < P["parry_disp"]:
            continue
        a_ext_start = ev_a["ext_start"]
        a_in_progress = (a_ext_start is not None and a_ext_start <= c + tol and (bool(ev_a["semi"][c]) or float(sga["aev"][max(0, c - int(0.2 * fps)):c + 1].max()) > 0.5))
        if not a_in_progress:
            continue
        if P.get("parry_att_semi") and not bool(ev_a["semi"][max(0, c - 1):c + 2].any()):
            continue                                            # el 'atacante' no lleva el brazo extendido: no hay hierro que parar
        if P.get("parry_def_still") and float(sgd["hv"][c]) > P["adv_v"]:
            continue                                            # el que 'para' esta avanzando: mas bien batimiento / ataque
        cand = {"frame": int(c), "disp": disp, "def_ae_rel": float(sgd["ae"][c] / ev_d["aemax"])}
        if best is None or disp > best["disp"]:
            best = cand
    return best


def detect_riposte(S, dside, parry_f, ev_d, hit_d, P=PARAMS):
    fps = S["fps"]
    if hit_d is not None and 0 < hit_d - parry_f <= int(round(P["riposte_hit_s"] * fps)):
        return {"start": int(parry_f + 1), "kind": "tocado tras la parada", "delay_s": (hit_d - parry_f) / fps}
    if ev_d["ext_start"] is not None and parry_f - 1 <= ev_d["ext_start"] <= parry_f + int(round(P["riposte_ext_s"] * fps)):
        return {"start": int(ev_d["ext_start"]), "kind": "extension", "delay_s": (ev_d["ext_start"] - parry_f) / fps}
    return None


# ----------------------------------------------------------------------------------------------- juicio de la frase
def judge(ev, S, hits, end, fps, P=PARAMS):
    tol = max(1, int(round(P["tol_s"] * fps)))
    tt = lambda f: fmt_t(f, end, fps)
    parts = []; cues = []
    evL, evR = ev["L"], ev["R"]
    C = P["conf"]
    dt = hits.get("dt_ms")

    def other(s):
        return "R" if s == "L" else "L"

    # (i) parada-respuesta estricta (solo de un lado)
    pr = [s for s in ("L", "R") if ev[s].get("parry") and ev[s].get("riposte")]

    def parry_result(s):
        p = ev[s]["parry"]; r = ev[s]["riposte"]
        parts.append(f"parada de la {SIDE_ES[s]} en {tt(p['frame'])} (contacto de hojas, brazo al {p['def_ae_rel']:.0%} de su extension, muneca se desplaza {p['disp']:.2f} torsos) "
                     f"sobre el ataque de la {SIDE_ES[other(s)]} (inicio {tt(ev[other(s)]['t_attack'] if ev[other(s)]['t_attack'] is not None else ev[other(s)]['ext_start'])}) y respuesta ({r['kind']}, {r['delay_s'] * 1000:.0f} ms despues; t.86)")
        return {"winner": s, "rule": "parada_respuesta", "conf": C["parada_respuesta"], "parts": parts, "articles": ["t.86"]}
    if len(pr) == 1 and P.get("parry_rule", "first") == "first":
        return parry_result(pr[0])

    tA = {s: ev[s]["t_attack"] for s in ("L", "R")}
    tE = {s: ev[s]["ext_start"] for s in ("L", "R")}

    def fencer_txt(s):
        e = ev[s]; bits = []
        if e["prep_adv"] is not None:
            bits.append(f"avanza con el brazo doblado desde {tt(e['prep_adv'][0])} (preparacion)")
        if e["t_attack"] is not None:
            bits.append(f"ataque desde {tt(e['t_attack'])} ({e['attack_kind']})")
        elif e["ext_start"] is not None:
            bits.append(f"extiende en {tt(e['ext_start'])} ({e['ext_kind']})")
        else:
            bits.append("sin extension amenazante")
        if e["lunge_start"] is not None:
            bits.append(f"fondo/flecha en {tt(e['lunge_start'])}")
        if e["n_feints"] >= 1:
            bits.append(f"{e['n_feints']} finta(s) previa(s)")
        return f"la {SIDE_ES[s]}: " + ", ".join(bits)
    parts.append(fencer_txt("L")); parts.append(fencer_txt("R"))

    # (iii) ataque en preparacion: yo empiezo a extender mientras el rival avanza doblado sin extender
    def attack_in_prep(me):
        o = other(me); f = tE[me]
        if f is None:
            return False
        eo = ev[o]; so = S[o]
        moving = any(a <= f <= b for a, b in eo["adv_runs"])
        bent = float(so["ae"][f]) < P["prep_bent_rel"] * eo["aemax"]
        not_ext = float(so["aev"][max(0, f - 2):f + 1].max()) <= P["prep_aev_max"]
        o_att_before = eo["t_attack"] is not None and eo["t_attack"] < f - tol
        return bool(moving and bent and not_ext and not o_att_before)
    aip = {s: attack_in_prep(s) for s in ("L", "R")}
    if P.get("prep_rule", True) is False:
        aip = {"L": False, "R": False}
    if aip["L"] != aip["R"]:
        w = "L" if aip["L"] else "R"; o = other(w)
        parts.append(f"la {SIDE_ES[o]} avanzaba con el brazo doblado y sin extender cuando la {SIDE_ES[w]} inicia su extension ({tt(tE[w])}): ataque sobre la preparacion (t.83.2d)")
        return {"winner": w, "rule": "ataque_en_preparacion", "conf": C["ataque_en_preparacion"], "parts": parts, "articles": ["t.83.2d"]}

    # --- modo empirico: el atacante es quien presiona (avanza) en la preparacion; gana salvo linea del otro
    if P.get("mode") == "empirico":
        faL, faR = ev["L"]["frac_adv_prep"], ev["R"]["frac_adv_prep"]
        if abs(faL - faR) >= P["prep_frac_diff"]:
            I = "L" if faL > faR else "R"; O = other(I)
            if len(pr) == 1 and pr[0] == O and P.get("parry_rule", "first") == "defender_only":
                parts.append(f"la {SIDE_ES[I]} presiona ({faL if I == 'L' else faR:.0%} del tiempo de preparacion avanzando) pero:")
                return parry_result(O)
            f_final = tA[I] if tA[I] is not None else (ev[I]["lunge_start"] if ev[I]["lunge_start"] is not None else (tE[I] if tE[I] is not None else end - int(round(0.4 * fps))))
            line = any(ra <= f_final - int(round(P["line_min_s"] * fps)) and rb >= end - tol for ra, rb in ev[O]["line_runs"]) and ev[O]["retreat_last_s"] < 0.5
            if line and tA[O] is None:
                parts.append(f"la {SIDE_ES[I]} presiona ({faL if I == 'L' else faR:.0%} del tiempo de preparacion avanzando, frente a {faR if I == 'L' else faL:.0%}) pero la {SIDE_ES[O]} tenia la punta en linea desde antes de la accion final ({tt(ev[O]['line_runs'][0][0])}; t.84.1) -> tocado de la linea (t.89.5a)")
                return {"winner": O, "rule": "linea", "conf": C.get("linea", 0.6), "parts": parts, "articles": ["t.84.1", "t.89.5a"]}
            if not ev[I]["ext_at_hit"] and ev[O]["ext_at_hit"] and ev[I]["aev_last"] <= 0:
                parts.append(f"la {SIDE_ES[I]} presiona ({faL if I == 'L' else faR:.0%} avanzando en la preparacion) pero llega al tocado con el brazo doblado y sin extender, mientras la {SIDE_ES[O]} toca con el brazo extendido: ataque mal ejecutado (t.83.2a) -> prioridad {SIDE_ES[O]}")
                return {"winner": O, "rule": "presion_brazo_doblado", "conf": C.get("presion_brazo_doblado", 0.55), "parts": parts, "articles": ["t.83.2a", "t.83.2d"]}
            parts.append(f"la {SIDE_ES[I]} lleva la iniciativa: avanza el {faL if I == 'L' else faR:.0%} del tiempo de preparacion (la {SIDE_ES[O]} el {faR if I == 'L' else faL:.0%}) y la accion final es suya"
                         + (f" (ataque desde {tt(tA[I])})" if tA[I] is not None else (f" (fondo en {tt(ev[I]['lunge_start'])})" if ev[I]["lunge_start"] is not None else ""))
                         + (f"; la {SIDE_ES[O]} contraataca / toca en la preparacion sin tiempo (t.88, t.89.4a)" if tE[O] is not None else f"; la {SIDE_ES[O]} toca sin extension amenazante"))
            return {"winner": I, "rule": "ataque_presion", "conf": C.get("ataque_presion", 0.65), "parts": parts, "articles": ["t.83", "t.89.4a"]}
        # sin presion clara: extiende antes
        if tE["L"] is not None and tE["R"] is not None and abs(tE["L"] - tE["R"]) > tol:
            I = "L" if tE["L"] < tE["R"] else "R"
            parts.append(f"ambos se desplazan de forma parecida; inicia antes la extension la {SIDE_ES[I]} ({tt(tE[I])} vs {tt(tE[other(I)])})")
            return {"winner": I, "rule": "extension_primero", "conf": C.get("extension_primero", 0.58), "parts": parts, "articles": ["t.83.2a"]}
        if (tE["L"] is None) != (tE["R"] is None):
            I = "L" if tE["L"] is not None else "R"
            parts.append(f"solo la {SIDE_ES[I]} extiende el brazo de forma amenazante ({tt(tE[I])})")
            return {"winner": I, "rule": "extension_primero", "conf": C.get("extension_primero", 0.58), "parts": parts, "articles": ["t.83.2a"]}
        parts.append("ambos se desplazan y extienden de forma parecida")
        return tiebreak(ev, S, hits, end, fps, P, parts, "simultaneo_desempate")

    # ataques
    if tA["L"] is not None and tA["R"] is not None:
        if abs(tA["L"] - tA["R"]) <= tol:
            parts.append(f"ambos inician el ataque casi a la vez ({tt(tA['L'])} vs {tt(tA['R'])})")
            return tiebreak(ev, S, hits, end, fps, P, parts, "simultaneo_desempate")
        I = "L" if tA["L"] < tA["R"] else "R"; O = other(I)
        parts.append(f"inicia antes el ataque la {SIDE_ES[I]} ({tt(tA[I])} vs {tt(tA[O])}): el de la {SIDE_ES[O]} es un ataque sobre el ataque / contraataque (t.88, t.89.4a)")
        return {"winner": I, "rule": "ataque_primero", "conf": C["ataque_primero"], "parts": parts, "articles": ["t.83", "t.89.4a"]}
    if (tA["L"] is None) != (tA["R"] is None):
        I = "L" if tA["L"] is not None else "R"; O = other(I)
        if tE[O] is not None:
            # (iv) contraataque
            if tE[O] < tA[I] - tol and ev[O]["ext_kind"] == "extension sin desplazamiento":
                # el que no avanza extiende antes de que el otro inicie: linea/ataque desde parado
                line = any(ra <= tA[I] - int(round(P["line_min_s"] * fps)) and rb >= tA[I] - tol for ra, rb in ev[O]["line_runs"])
                if line:
                    parts.append(f"la {SIDE_ES[O]} tenia la punta en linea (brazo extendido >= {P['line_min_s']:.1f} s antes de que la {SIDE_ES[I]} atacara en {tt(tA[I])}; t.84.1)")
                    return {"winner": O, "rule": "linea", "conf": C["ataque_en_preparacion"], "parts": parts, "articles": ["t.84.1", "t.89.5a"]}
                parts.append(f"la {SIDE_ES[O]} extiende antes ({tt(tE[O])}) sin desplazarse y la {SIDE_ES[I]} ataca despues ({tt(tA[I])})")
                return tiebreak(ev, S, hits, end, fps, P, parts, "simultaneo_desempate")
            first = None
            if dt is not None and dt != 0:
                first = "L" if dt > 0 else "R"
            if first == O and abs(dt) >= P["tempo_ms"]:
                parts.append(f"contraataque de la {SIDE_ES[O]} ({tt(tE[O])}) que toca {abs(dt):.0f} ms antes (>= {P['tempo_ms']:.0f} ms = un tiempo de esgrima) del ataque de la {SIDE_ES[I]} iniciado en {tt(tA[I])} -> contraataque con tiempo (t.89.4a)")
                return {"winner": O, "rule": "contraataque_con_tiempo", "conf": C["contraataque_con_tiempo"], "parts": parts, "articles": ["t.89.4a"]}
            parts.append(f"ataque de la {SIDE_ES[I]} desde {tt(tA[I])}; la {SIDE_ES[O]} contraataca ({tt(tE[O])}) sin tiempo suficiente (dt={dt if dt is not None else '?'} ms) -> prioridad del ataque (t.88, t.89.4a)")
            return {"winner": I, "rule": "ataque_vs_contraataque", "conf": C["ataque_vs_contraataque"], "parts": parts, "articles": ["t.88", "t.89.4a"]}
        parts.append(f"solo la {SIDE_ES[I]} ejecuta un ataque ({tt(tA[I])}); la {SIDE_ES[O]} toca sin extension amenazante (remise / brazo doblado)")
        return {"winner": I, "rule": "ataque_vs_contraataque", "conf": C["ataque_vs_contraataque"], "parts": parts, "articles": ["t.83", "t.89.4a"]}
    # ninguno con ataque (avance+extension) detectado
    if tE["L"] is not None and tE["R"] is not None and abs(tE["L"] - tE["R"]) > tol:
        I = "L" if tE["L"] < tE["R"] else "R"
        parts.append(f"sin avance sostenido de ninguno; extiende antes la {SIDE_ES[I]} ({tt(tE[I])} vs {tt(tE[other(I)])})")
        return tiebreak(ev, S, hits, end, fps, P, parts, "simultaneo_desempate", lean=I)
    parts.append("sin ataque (avance + extension) claro de ninguno")
    return tiebreak(ev, S, hits, end, fps, P, parts, "simultaneo_desempate")


def tiebreak(ev, S, hits, end, fps, P, parts, rule, lean=None):
    C = P["conf"]
    nfL, nfR = ev["L"]["n_feints"], ev["R"]["n_feints"]
    if (nfL >= P["n_feints_pen"]) != (nfR >= P["n_feints_pen"]):
        w = "R" if nfL >= P["n_feints_pen"] else "L"; l = "L" if w == "R" else "R"
        parts.append(f"desempate: la {SIDE_ES[l]} hace {ev[l]['n_feints']} fintas antes de su extension final (pierde el tiempo) -> prioridad {SIDE_ES[w]}")
        return {"winner": w, "rule": "fintas", "conf": C["fintas"], "parts": parts, "articles": ["t.83.2d"]}
    cL, cR = ev["L"]["closing"], ev["R"]["closing"]
    share = cL / (cL + cR + 1e-6)
    if share >= P["share_thr"] or share <= 1 - P["share_thr"]:
        w = "L" if share > 0.5 else "R"
        parts.append(f"desempate: en los ultimos {P['share_win_s']:.1f} s cierra la distancia la {SIDE_ES[w]} (cuota {max(share, 1 - share):.0%})")
        return {"winner": w, "rule": "desempate_share", "conf": C["desempate_share"], "parts": parts, "articles": ["t.89.2"]}
    if lean is not None:
        parts.append(f"desempate debil: extiende antes la {SIDE_ES[lean]}")
        return {"winner": lean, "rule": "abstencion", "conf": C["abstencion"], "parts": parts, "articles": []}
    parts.append("evidencia insuficiente: abstencion (accion simultanea / imposible de juzgar, t.89.2 / t.89.6)")
    return {"winner": None, "rule": "abstencion", "conf": C["abstencion"], "parts": parts, "articles": ["t.89.6"]}


# ----------------------------------------------------------------------------------------------- arbitro
def referee(X, names, fps, meta=None, P=PARAMS, end_frame=None, touch_frame=None):
    T = X.shape[0]
    meta = {} if meta is None else dict(meta)
    timing = R1._resolve_timing(T, fps, meta, end_frame, touch_frame)
    end = timing["end"]
    if end < 3:
        return {"decision": "indeterminado", "confidence": 0.5, "explanation": "ventana demasiado corta", "events": {}, "rule": "abstencion", **timing}
    S = clean_signals(X, names, fps, P, meta=meta)
    ev = {"L": detect_fencer(S, "L", end, P), "R": detect_fencer(S, "R", end, P)}
    hits = hit_frames(S, end, meta)
    contacts = contact_candidates(S, end, P)
    for s, o in (("L", "R"), ("R", "L")):
        ev[s]["parry"] = ev[s]["riposte"] = None
        hit_s = hits.get(s) if hits.get(s) is not None else end
        p = detect_parry(S, s, ev[s], ev[o], int(hit_s), contacts, P)
        if p:
            ev[s]["parry"] = p
            ev[s]["riposte"] = detect_riposte(S, s, p["frame"], ev[s], hits.get(s), P)
    J = judge(ev, S, hits, end, fps, P)
    w = J["winner"]
    prio = "indeterminado" if w is None else DECISION_OF[w]
    conf = float(min(0.95, max(0.5, J["conf"])))
    phrase_txt = "; ".join(J["parts"])
    if hits["n_lights"] == 1:
        side = "L" if hits.get("L") is not None else ("R" if hits.get("R") is not None else None)
        if side is None and hits.get("dt_ms") is not None:
            side = "L" if hits["dt_ms"] > 0 else "R"
        if side is not None:
            decision, conf = DECISION_OF[side], P["conf"]["aparato"]
            expl = f"una sola luz valida ({'roja' if side == 'L' else 'verde'}): decide el aparato -> tocado {SIDE_ES[side]}. Frase (solo explicativa; prioridad estimada: {prio}): {phrase_txt}."
        else:
            decision, expl = prio, phrase_txt
    else:
        decision = prio
        dt_txt = ""
        if hits.get("dt_ms") is not None:
            first = "izquierda" if hits["dt_ms"] > 0 else "derecha"
            dt_txt = f" Dos luces: la {first} toco {abs(hits['dt_ms']):.0f} ms antes." if hits["dt_ms"] != 0 else " Dos luces simultaneas."
        res = "abstencion (indeterminado)" if w is None else f"tocado {SIDE_ES[w]}"
        expl = f"{phrase_txt} -> {res} (regla: {J['rule']}, confianza {conf:.2f}).{dt_txt}"
    result = {"decision": decision, "confidence": conf, "explanation": expl, "rule": J["rule"], "priority_decision": prio,
            "articles": J["articles"] + (["aparato (1 luz)"] if hits["n_lights"] == 1 else []), "n_lights": hits["n_lights"],
            "events": _events_out(ev, hits, contacts, end, fps), **timing}
    result["segment_id"] = np.asarray(meta["segment_id"]).tolist() if meta.get("segment_id") is not None else None
    result["supported"] = np.asarray(meta["supported"]).tolist() if meta.get("supported") is not None else None
    return R1._referee_measurements(result, meta, end)


def _events_out(ev, hits, contacts, end, fps):
    keep = ("aemax", "ext_start", "ext_since", "ext_peak", "ext_end", "ext_amp", "ext_at_hit", "full_at_hit", "t_attack", "attack_kind", "prep_adv",
            "ext_kind", "lunge_start", "lunge_v", "n_feints", "feints", "closing", "retreat_last_s", "frac_adv_prep", "aev_last", "ext_from_window_start", "parry", "riposte", "adv_runs", "ret_runs", "line_runs")
    out = {}
    for s in ("L", "R"):
        d = {k: ev[s].get(k) for k in keep}
        d["times_s"] = {k: round((ev[s][k] - end) / fps, 3) for k in ("ext_start", "t_attack", "lunge_start") if ev[s].get(k) is not None}
        out[s] = d
    out["hits"] = {k: v for k, v in hits.items()}; out["contacts"] = contacts; out["end"] = end
    return out





