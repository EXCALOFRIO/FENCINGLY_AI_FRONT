"""taxonomy_v3.py - COPIA con la MISMA API que fencingly_v2.taxonomy_v2.label_clip; cambia solo el ROL del que puntua (S):
  1. parada-respuesta por 'firma del rival': score logistico (ajustado en el gold lotes 1-3, parada vs ataque) sobre
     [lunge_v_O, desplazamiento de O en los 0.8 s previos, fondo de O (footwork) en los 0.5 s previos, presion S-O];
     la parada en si NO es observable en 2D: lo que se ve es que O ataca con fondo y S toca sin haber presionado.
  2. ataque en preparacion: O avanza con el brazo doblado (< 0.6 max) >= thr_prep_bent de la ventana [-0.9, -0.3] s.
  3. contraataque: S extiende sin desplazarse (disp_S_0.8 <= 0.02) mientras O hace fondo/avanza.
  4. resto -> atacante (v2 sobre-predecia remise / punta en linea / simultaneo: 0/13, 0/3, 0/4 aciertos en el gold).
Etiquetas de pies / brazo / distancia / tempo / perdedor: las de taxonomy_v2 (recompuestas con el rol v3).
"""
from __future__ import annotations
import json, math, os
import numpy as np
from . import taxonomy_v2 as T2
from . import rules_fie_v2 as R2

FPS = 30.0
OTHER = {"L": "R", "R": "L"}
LUNGE_PH = ("fondo", "flecha", "balestra", "carrera")
_HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS_V3 = {"parry_feats": ["lunge_v_O", "disp_O_0.8", "fondo_O_0.5", "prep_diff"],
             "mu": [0.26017, 0.051428, 0.535714, 0.108631], "sd": [0.184853, 0.112682, 0.498723, 0.450052],
             "coef": [0.204469, 0.308809, 0.458594, 0.397396], "intercept": -0.995975, "thr_parry": 0.35, "thr_prep_bent": 0.5,
             "contra_disp_max": 0.02}
try:
    with open(os.path.join(_HERE, "data", "params_v3.json"), encoding="utf-8") as params_file:
        PARAMS_V3.update(json.load(params_file))
    PARAMS_V3["thr_prep_bent"] = 0.5
except Exception:
    pass


def _isint(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def fw_phases(sample):
    """Fases de pies por frame y tirador (footwork_frames); None si falla."""
    try:
        from . import footwork as FW
        fw = FW.footwork_frames(sample)
        return {sd: fw[fw.side == sd].phase.values.astype(str) for sd in ("L", "R")}
    except Exception:
        return None


def v3_features(X, names, res2, S, fps=FPS, phases=None, meta=None, end_frame=None, touch_frame=None):
    """Rasgos v3 desde el punto de vista de S (el que puntua). phases: dict L/R con la fase de pies por frame (opcional)."""
    idx = {n: i for i, n in enumerate(names)}
    T = X.shape[0]; O = OTHER[S]
    meta = dict(res2) if meta is None else dict(meta)
    timing = T2.R1._resolve_timing(T, fps, meta, end_frame, touch_frame)
    end = timing["end"]
    sig = R2.clean_signals(X, names, fps, meta=meta)
    ev = res2["events"]; eS, eO = ev[S], ev[O]
    f = dict(timing)
    def fr(s):
        return int(round(s * fps))
    hxS, hxO = X[:, idx[f"{S}_hip_x_abs"]], X[:, idx[f"{O}_hip_x_abs"]]
    hvS, hvO = sig[S]["hv"], sig[O]["hv"]; aeS, aeO = sig[S]["ae"], sig[O]["ae"]
    aemaxS, aemaxO = float(eS["aemax"]), float(eO["aemax"])
    a = max(0, end - fr(0.8))
    f["disp_S_0.8"] = float(hxS[end] - hxS[a]); f["disp_O_0.8"] = float(hxO[end] - hxO[a])
    f["lunge_v_S"], f["lunge_v_O"] = float(eS["lunge_v"]), float(eO["lunge_v"])
    a5 = max(0, end - fr(0.5))
    if phases is not None:
        f["fondo_O_0.5"] = float(any(x in LUNGE_PH for x in phases[O][a5:end + 1])); f["fondo_S_0.5"] = float(any(x in LUNGE_PH for x in phases[S][a5:end + 1]))
        f["fondo_O_touch"] = float(phases[O][end] in LUNGE_PH); f["fondo_S_touch"] = float(phases[S][end] in LUNGE_PH)
        f["fw_src"] = "footwork"
    else:
        f["fondo_O_0.5"] = float(f["lunge_v_O"] >= R2.PARAMS["lunge_v"]); f["fondo_S_0.5"] = float(f["lunge_v_S"] >= R2.PARAMS["lunge_v"])
        f["fondo_O_touch"] = f["fondo_O_0.5"]; f["fondo_S_touch"] = f["fondo_S_0.5"]; f["fw_src"] = "hip_vx"
    f["frac_adv_prep_S"], f["frac_adv_prep_O"] = float(eS["frac_adv_prep"]), float(eO["frac_adv_prep"])
    f["prep_diff"] = f["frac_adv_prep_S"] - f["frac_adv_prep_O"]
    b0, b1 = max(0, end - fr(0.9)), end - fr(0.3)
    f["O_bent_adv_frac"] = float(((aeO[b0:b1] < 0.6 * aemaxO) & (hvO[b0:b1] > R2.PARAMS["adv_v"])).mean()) if b1 > b0 else 0.0
    f["S_bent_adv_frac"] = float(((aeS[b0:b1] < 0.6 * aemaxS) & (hvS[b0:b1] > R2.PARAMS["adv_v"])).mean()) if b1 > b0 else 0.0
    f["ae_rel_O_end"] = float(aeO[end] / aemaxO); f["ae_rel_S_end"] = float(aeS[end] / aemaxS)
    f["ext_at_hit_S"], f["ext_at_hit_O"] = bool(eS["ext_at_hit"]), bool(eO["ext_at_hit"])
    a12 = max(0, end - fr(1.2))
    f["t_peak_S"] = (a12 + int(np.argmax(aeS[a12:end + 1])) - end) / fps; f["t_peak_O"] = (a12 + int(np.argmax(aeO[a12:end + 1])) - end) / fps
    dt = res2["events"].get("hits", {}).get("dt_ms")
    f["dt_win"] = None if dt is None else (float(dt) if S == "L" else -float(dt))
    # score de parada-respuesta
    P = PARAMS_V3
    z = [(float(f[k]) - m) / s for k, m, s in zip(P["parry_feats"], P["mu"], P["sd"])]
    lin = P["intercept"] + float(np.dot(P["coef"], z))
    f["parry_score"] = float(1.0 / (1.0 + math.exp(-lin)))
    return f


def role_v3(f, v2_role, P=PARAMS_V3):
    """Rol v3 y nota a partir de los rasgos v3 y del rol v2."""
    if f["parry_score"] >= P["thr_parry"]:
        return "parada-respuesta", f"firma de parada-respuesta: O hace fondo (v={f['lunge_v_O']:.2f}, fondo={int(f['fondo_O_0.5'])}) y avanza {f['disp_O_0.8']:+.2f} en 0.8 s; S no presiona ({f['prep_diff']:+.2f}); score {f['parry_score']:.2f}"
    if f["O_bent_adv_frac"] >= P["thr_prep_bent"]:
        return "ataque en preparacion", f"O avanza con el brazo doblado el {f['O_bent_adv_frac']:.0%} de [-0.9,-0.3] s"
    if v2_role == "contraataque" and f["disp_S_0.8"] <= P["contra_disp_max"] and (f["fondo_O_0.5"] == 1 or f["disp_O_0.8"] > 0.03):
        return "contraataque", f"S extiende sin desplazarse ({f['disp_S_0.8']:+.2f}) sobre el fondo/avance de O"
    if v2_role == "ataque en preparacion" and f["O_bent_adv_frac"] >= 0.2:
        return "ataque en preparacion", f"v2 + O avanza doblado el {f['O_bent_adv_frac']:.0%}"
    return "atacante", f"por defecto (v2: {v2_role}; score parada {f['parry_score']:.2f})"


def label_clip(X, names, meta, fps=FPS, res=None, sample=None, aux=None, res_v1=None, row=None, phases=None, end_frame=None, touch_frame=None):
    """Misma API que taxonomy_v2.label_clip (+ `phases` opcional: fases de footwork_frames ya calculadas)."""
    meta = {} if meta is None else (meta.to_dict() if hasattr(meta, "to_dict") else meta)   # dict o pandas.Series -> dict (ver taxonomy_v2)
    meta = T2._analysis_meta(X, fps, meta, sample, end_frame, touch_frame)
    if res is None or res.get("end") != meta["end_frame"] or (sample is not None and res.get("measurement_reasons") is None):
        res = R2.referee(X, names, fps, meta)
    lab = T2.label_clip(X, names, meta, fps=fps, res=res, sample=sample, aux=aux, res_v1=res_v1, row=row)
    if any(lab.get(k) for k in ("extension_reason", "phase_reason", "distance_reason")) or not lab["timing_eligible"]:
        lab["role_v2"] = lab.get("role")
        lab["role"] = "indeterminado"
        lab["notes_v3"] = "evidencia insuficiente; no se aplica el rol por defecto"
        lab["parry_score"] = None
        return lab
    if not res.get("events") or "L" not in res["events"]:
        lab["role_v2"] = lab.get("role"); return lab
    S = lab.get("scorer_side") or T2.scorer_side(meta, res) or "L"
    if phases is None and sample is not None:
        phases = fw_phases(sample)
    f = v3_features(X, names, res, S, fps, phases, meta=meta)
    role, note = role_v3(f, lab["role"])
    lab["role_v2"], lab["label_scorer_v2"], lab["label_loser_v2"] = lab["role"], lab["label_scorer"], lab["label_loser"]
    lab["role"] = role
    end = meta["end_frame"]
    arm_det = {"n_feints": lab.get("n_feints", 0), "o_parry_no_riposte": False, "remise": None}
    arm = lab["arm"] if lab["arm"] != "remise" else "extension directa"
    lab["label_scorer"] = T2._compose_scorer(role, arm, lab["footwork"], arm_det, lab.get("dt_win_ms"))
    eO = res["events"][OTHER[S]]; eS = res["events"][S]
    lab["label_loser"] = T2._loser_label(role, S, res, eO, {}, eS, end, fps, int(res.get("n_lights") or 0))
    lab["parry_score"] = round(f["parry_score"], 3); lab["O_bent_adv_frac"] = round(f["O_bent_adv_frac"], 3)
    lab["disp_S_0.8"] = round(f["disp_S_0.8"], 3); lab["disp_O_0.8"] = round(f["disp_O_0.8"], 3); lab["fondo_O_0.5"] = f["fondo_O_0.5"]
    lab["notes_v3"] = note
    conf = float(lab.get("confidence", 0.5))
    if role == "parada-respuesta":
        conf = 0.45 + 0.5 * min(1.0, (f["parry_score"] - PARAMS_V3["thr_parry"]) / 0.3)
    elif role == "ataque en preparacion":
        conf = 0.55
    lab["confidence"] = round(float(np.clip(conf, 0.2, 0.95)), 2)
    return lab


# el resto del API de taxonomy_v2 se reexporta tal cual
build_taxonomy = T2.build_taxonomy
plot_taxonomy = T2.plot_taxonomy
fit_large = T2.fit_large
transform_new = T2.transform_new
embed_clip = T2.embed_clip
embed_names = T2.embed_names
compute_aux = T2.compute_aux
