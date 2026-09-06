"""taxonomy_v2.py - Taxonomia v2 de tocados de florete (FIE): etiqueta LEGIBLE del que puntua y del que NO puntua,
combinando cuatro fuentes (pies, brazo, rol tactico, distancia/tempo), + plano 2D (PCA) con clusters con nombre.

MISMO API que fencingly_v2.taxonomy (v1):
    label_clip(X, names, meta)      -> dict (label_scorer, label_loser, footwork, arm, role, distance, tempo, confidence, ...)
    build_taxonomy(rows)            -> (df, model)   rows = [{clip_id, X, names, meta, sample (opcional)}]
    plot_taxonomy(df)               -> fig
    fit_large(batches)              -> model por lotes (IncrementalPCA + MiniBatchKMeans) para ~25k clips
    transform_new(model, E_new)     -> (coords 2D, cluster)
Extras: embed_clip / embed_names, bootstrap_stability, compute_aux(sample), v1_to_v2_compatible, rule_compatible.

Fuentes por clip (todas a partir de X = dataset.to_features(sample, context=False), 30 fps, ventana [-2.5 s, +0.3 s]):
  * rules_fie_v2.referee -> eventos por tirador (t_attack, ext_start/peak/end, ext_at_hit, prep_adv (avance con brazo doblado),
    lunge_start (pico hip_vx), n_feints, frac_adv_prep (presion), retreat_last_s, adv_runs, line_runs, parry/riposte ESTRICTOS),
    regla que decide y prioridad estimada.
  * rules_fie (v1).referee -> lunge_kind (flecha), remise_start / ext_retracted, bent_arm_lunge.
  * footwork.footwork_stats(sample) (si se pasa `sample`) -> main_action (fondo / paso_fondo / balestra_fondo / fondo_carrera /
    flecha / carrera / pasos / retroceso / parado), phase_at_touch, lunge_pose_at_touch.
  * distance_control.distance_stats(sample) -> distancia cadera-cadera en ALTURAS (nariz-tobillo) al iniciar la accion final y al tocar.
  Sin `sample` se usa una version X-only (hip_vx, apertura de piernas, dist en fraccion de imagen).

Definiciones (que puntua = S, rival = O):
  footwork : fondo | paso-fondo | balestra-fondo | flecha | en carrera | en marcha | sin desplazamiento | retrocediendo
  arm      : extension directa | con fintas (n) | linea sostenida | brazo doblado hasta el final | remise
             (remise = segunda extension tras la primera sin retroceso de la cadera; brazo doblado = nunca semi-extendido al tocar)
  role     : atacante (presiona y/o extiende antes) | ataque en preparacion (S extiende cuando O avanza con brazo doblado) |
             contraataque (S extiende sin avanzar sobre el ataque de O) | parada-respuesta (SOLO con contacto + muneca + extension
             posterior, parada estricta de rules_fie_v2, y S no presionaba) | punta en linea | remise | simultaneo
  distance : corta < 1.5 alturas | media | larga > 2.0 alturas (cadera-cadera al iniciar la accion final; en X-only 0.25/0.34 img)
  tempo    : rapido (inicio de la accion final -> tocado < 0.4 s) | preparado
  label_scorer : 2-4 palabras ("ataque simple con fondo", "ataque compuesto en carrera", "contraataque en linea",
                 "remise tras parada fallida", "ataque en preparacion", "parada-respuesta con fondo", "punta en linea") 
  label_loser  : que hizo mal el que NO puntua ("ataque con brazo doblado", "retrocede sin parar", "contraataque sin tiempo",
                 "para sin responder", "pierde el tiempo con fintas", "ataque parado", "avanza con brazo doblado", ...)
"""
from __future__ import annotations
import math
import numpy as np
import pandas as pd

from . import rules_fie as R1
from . import rules_fie_v2 as R2

FPS = 30.0
OTHER = {"L": "R", "R": "L"}
# distancia cadera-cadera (alturas nariz-tobillo) al INICIAR la accion final: cuartiles npz_media 1.45 / 1.75 / 2.02
DIST_H_CORTA, DIST_H_LARGA = 1.5, 2.0
DIST_IMG_CORTA, DIST_IMG_LARGA = 0.25, 0.34       # fallback X-only (fraccion de anchura de imagen, como v1)
TEMPO_RAPIDO_S = 0.40
REMISE_DIP = 0.15                                  # caida de arm_ext (torsos) entre dos extensiones para llamarlo remise
RETREAT_FRAC = 0.40                                # O retrocede >= 40 % del ultimo segundo -> 'retrocede'

FOOTWORK_TYPES = ["fondo", "paso-fondo", "balestra-fondo", "fondo en carrera", "flecha", "en carrera", "en marcha", "sin desplazamiento", "retrocediendo"]
ARM_TYPES = ["extension directa", "con fintas", "linea sostenida", "brazo doblado hasta el final", "remise"]
ROLE_TYPES = ["atacante", "ataque en preparacion", "contraataque", "parada-respuesta", "punta en linea", "remise", "simultaneo", "indeterminado"]
FW_ES = {"fondo": "con fondo", "paso-fondo": "con paso-fondo", "balestra-fondo": "con balestra-fondo", "flecha": "en flecha",
         "fondo en carrera": "con fondo en carrera", "en carrera": "en carrera", "en marcha": "en marcha", "sin desplazamiento": "sin desplazamiento", "retrocediendo": "retrocediendo"}
# regla de rules_fie_v2 que dio la prioridad al que puntua -> roles compatibles
RULE_ROLES = {"ataque_presion": {"atacante", "ataque en preparacion", "remise", "simultaneo"},
              "ataque_primero": {"atacante", "ataque en preparacion", "remise", "simultaneo"},
              "ataque_vs_contraataque": {"atacante", "ataque en preparacion", "remise"},
              "extension_primero": {"atacante", "ataque en preparacion", "contraataque", "punta en linea", "simultaneo"},
              "desempate_share": {"atacante", "simultaneo", "remise"}, "fintas": {"atacante", "simultaneo", "contraataque"},
              "simultaneo_desempate": {"atacante", "simultaneo"}, "parada_respuesta": {"parada-respuesta"},
              "ataque_en_preparacion": {"ataque en preparacion", "atacante"}, "linea": {"punta en linea", "contraataque"},
              "contraataque_con_tiempo": {"contraataque", "punta en linea"},
              "presion_brazo_doblado": {"contraataque", "ataque en preparacion", "punta en linea", "parada-respuesta"},
              "abstencion": set(ROLE_TYPES)}
# v1 action_type -> etiquetas v2 (role) compatibles, para la tabla de acuerdo v1/v2
V1_TO_V2 = {"ataque simple": {"atacante"}, "ataque compuesto": {"atacante"}, "flecha": {"atacante"},
            "ataque en preparacion": {"ataque en preparacion", "atacante"}, "parada-respuesta": {"parada-respuesta"},
            "contraataque": {"contraataque"}, "remise": {"remise"}, "punta en linea": {"punta en linea"},
            "simultanea": {"simultaneo"}, "indeterminado": set()}


# ------------------------------------------------------------------------------------------------ utilidades
def _mget(meta, key, default=None):
    if meta is None or len(meta) == 0:      # dict o pandas.Series (su valor de verdad es ambiguo)
        return default
    v = meta.get(key, default)
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return default
    return v


def _end_frame(T, fps, meta=None, end_frame=None, touch_frame=None):
    return R1._resolve_timing(T, fps, meta, end_frame, touch_frame)["end"]


def _analysis_meta(X, fps, meta, sample=None, end_frame=None, touch_frame=None):
    meta = {} if meta is None else dict(meta)
    if sample is not None:
        from . import dataset as D
        poses, _, _, prepared_fps = D.prepare(sample)
        if not np.isclose(fps, prepared_fps):
            raise ValueError("sample taxonomy fps must match prepared features")
        timing = R1._sample_timing(sample, len(X), fps)
        meta.update(timing, measurement_masks=R1._joint_masks(poses, timing["time_reliability"]))
        meta.pop("touch_frame", None)
    else:
        meta.update(R1._resolve_timing(len(X), fps, meta, end_frame, touch_frame))
        meta.pop("touch_frame", None)
    return meta


def _at(a, f, half=1):
    lo, hi = max(0, f - half), min(len(a), f + half + 1)
    v = np.asarray(a[lo:hi], float); v = v[np.isfinite(v)]
    return float(np.mean(v)) if len(v) else float("nan")


def _isint(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def scorer_side(meta, res):
    t = _mget(meta, "touch")
    if isinstance(t, str) and t.lower() in ("left", "right"):
        return "L" if t.lower() == "left" else "R"
    hits = res.get("events", {}).get("hits", {})
    if res.get("n_lights") == 1:
        if hits.get("L") is not None and hits.get("R") is None:
            return "L"
        if hits.get("R") is not None and hits.get("L") is None:
            return "R"
    d = res.get("decision")
    if d in ("left", "right"):
        return "L" if d == "left" else "R"
    return None


# ------------------------------------------------------------------------------------------------ fuentes auxiliares (sample)
def compute_aux(sample, row=None):
    """Pies (footwork_stats) y distancia en alturas (distance_stats) a partir del npz. Tolerante a fallos (devuelve {})."""
    aux = {"fw": {}, "dist": {}}
    try:
        from . import footwork as FW
        for d in FW.footwork_stats(sample, row):
            aux["fw"][d["side"]] = d
    except Exception as e:  # pragma: no cover
        aux["fw_error"] = repr(e)
    try:
        from . import distance_control as DC
        for d in DC.distance_stats(sample, row):
            aux["dist"][d["side"]] = d
    except Exception as e:  # pragma: no cover
        aux["dist_error"] = repr(e)
    return aux


# ------------------------------------------------------------------------------------------------ 1) componentes
def _footwork_label(e2, e1, fw, sig1, end, fps):
    """Accion principal de pies del que puntua. Prioridad: footwork.main_action (geometria de piernas) > eventos del arbitro."""
    if fw and fw.get("phase_reason"):
        return "nd", "footwork_unobserved"
    if e2.get("phase_reason"):
        return "nd", "pose_unobserved"
    ma = (fw or {}).get("main_action")
    valid = float((fw or {}).get("valid_frac") or 0.0)
    src = "footwork"
    if ma and valid >= 0.5:
        if ma in ("fondo", "paso_fondo", "balestra_fondo", "fondo_carrera", "flecha", "carrera"):
            lab = {"fondo": "fondo", "paso_fondo": "paso-fondo", "balestra_fondo": "balestra-fondo", "fondo_carrera": "fondo en carrera",
                   "flecha": "flecha", "carrera": "en carrera"}[ma]
        elif fw.get("lunge_pose_at_touch") or fw.get("phase_at_touch") == "fondo":
            lab = "paso-fondo" if int(fw.get("n_steps_fwd") or 0) >= 1 else "fondo"
        elif ma == "pasos" and e1.get("lunge_kind") == "fondo" and float(e2.get("lunge_v") or 0) >= 0.25 and _isint(e2.get("lunge_start")):
            # footwork no vio el vuelo del pie pero v1 y v2 ven un pico claro de cadera en los ultimos 0.9 s: fondo (validacion a ojo)
            src = "footwork+arbitro"
            ls = e2["lunge_start"]
            long_adv = any(a <= ls - int(round(0.4 * fps)) and b >= ls - int(round(0.15 * fps)) for a, b in (e2.get("adv_runs") or []))
            lab = "paso-fondo" if long_adv else "fondo"
        elif ma == "pasos":
            lab = "en marcha"
        elif ma == "retroceso":
            lab = "retrocediendo"
        else:
            lab = "sin desplazamiento"
        if lab in ("en marcha", "sin desplazamiento") and e1.get("lunge_kind") == "flecha":
            lab = "flecha"
        return lab, src
    # --- X-only: pico de hip_vx (fondo) del arbitro + avance sostenido + retroceso
    src = "arbitro"
    if e1.get("lunge_kind") == "flecha":
        return "flecha", src
    ls = e2.get("lunge_start")
    adv = e2.get("adv_runs") or []
    if _isint(ls) and e2.get("lunge_v", 0) >= R2.PARAMS["lunge_v"]:
        long_adv = any(a <= ls - int(round(0.4 * fps)) and b >= ls - int(round(0.15 * fps)) for a, b in adv)
        if long_adv and e2.get("lunge_v", 0) >= 0.30:
            return "en carrera", src
        return ("paso-fondo" if long_adv else "fondo"), src
    hv = sig1["hv"]
    last = hv[max(0, end - int(round(0.6 * fps))):end + 1]
    if len(last) and np.nanmean(last) > R2.PARAMS["adv_v"]:
        return "en marcha", src
    if len(last) and np.nanmean(last) < -R2.PARAMS["adv_v"]:
        return "retrocediendo", src
    return "sin desplazamiento", src


def _remise(ae, hv, e2, end, fps):
    """Segunda extension tras una primera (semi-extendido) SIN retroceso de la cadera entre ambas, dentro de los ultimos 1.2 s."""
    lo = max(0, end - int(round(1.2 * fps)))
    aemax = float(e2.get("aemax") or 0.0)
    thr = R2.PARAMS["semi_rel"] * aemax; full = R2.PARAMS["full_rel"] * aemax
    if thr <= 0 or not e2.get("ext_at_hit"):
        return None
    seg = ae[lo:end + 2]
    runs = R2.runs_of(seg >= thr)
    if len(runs) < 2:
        return None
    (a0, b0), (a1, b1) = runs[-2], runs[-1]
    if (seg[a0:b0] >= full).sum() < 2:
        return None                                              # la primera extension no fue completa: bombeo / finta, no remise
    if a1 - b0 < 3:
        return None
    dip = float(seg[b0:a1 + 1].min()) if a1 > b0 else thr
    if thr - dip < REMISE_DIP:
        return None
    hv_between = hv[lo + b0:lo + a1 + 1]
    if len(hv_between) and float(np.nanmean(hv_between)) < -R2.PARAMS["adv_v"]:
        return None                                              # se fue atras: es un nuevo ataque, no remise
    if (end - (lo + b1)) > int(round(0.3 * fps)):
        return None                                              # la segunda extension no llega al tocado
    return {"first_end": int(lo + b0), "second_start": int(lo + a1), "dip": float(thr - dip)}


def _line_held(e2, eO2, end, fps):
    """Punta en linea: full-extendido >= 0.4 s antes de la accion final del rival y mantenido hasta el tocado."""
    tol = max(1, int(round(R2.PARAMS["tol_s"] * fps)))
    f_o = eO2.get("t_attack") if _isint(eO2.get("t_attack")) else (eO2.get("lunge_start") if _isint(eO2.get("lunge_start")) else eO2.get("ext_start"))
    ref = int(f_o) if _isint(f_o) else end - int(round(0.4 * fps))
    need = int(round(R2.PARAMS["line_min_s"] * fps))
    for a, b in e2.get("line_runs") or []:
        if a <= ref - need and b >= end - tol:
            return {"since": int(a), "until": int(b), "held_s": (b - a) / fps}
    return None


def _arm_label(e2, e1, eO2, sig2S, end, fps):
    """Accion de brazo del que puntua -> (arm, detalle)."""
    n_f = int(e2.get("n_feints") or 0)
    det = {"n_feints": n_f, "ext_at_hit": bool(e2.get("ext_at_hit")), "full_at_hit": bool(e2.get("full_at_hit")),
           "ext_start": e2.get("ext_start"), "ext_amp": float(e2.get("ext_amp") or 0.0), "remise": None, "line": None}
    if e2.get("extension_reason"):
        det.update(ext_at_hit=None, full_at_hit=None, ext_amp=None, reason=e2["extension_reason"])
        return "nd", det
    rem = _remise(sig2S["ae"], sig2S["hv"], e2, end, fps)
    if rem is None and e1.get("ext_retracted") and _isint(e1.get("remise_start")):
        rem = {"second_start": int(e1["remise_start"]), "src": "v1"}
    det["remise"] = rem
    line = _line_held(e2, eO2, end, fps)
    det["line"] = line
    if not e2.get("ext_at_hit") and not _isint(e2.get("ext_start")):
        return "brazo doblado hasta el final", det
    if rem is not None:
        return "remise", det
    if line is not None:
        return "linea sostenida", det
    if n_f >= 1:
        return "con fintas", det
    if not e2.get("ext_at_hit"):
        det["retracted_at_hit"] = True
        return "brazo doblado hasta el final", det
    return "extension directa", det


def _role(res2, S, e2, eO2, e1, eO1, arm, arm_det, end, fps):
    """Rol tactico del que puntua. Devuelve (role, f_act (inicio de la accion final), notas)."""
    O = OTHER[S]
    tol = max(1, int(round(R2.PARAMS["tol_s"] * fps)))
    notes = []
    fa_S, fa_O = float(e2.get("frac_adv_prep") or 0.0), float(eO2.get("frac_adv_prep") or 0.0)
    tE_S, tE_O = e2.get("ext_start"), eO2.get("ext_start")
    tA_S, tA_O = e2.get("t_attack"), eO2.get("t_attack")
    hits = res2.get("events", {}).get("hits", {})
    dt = hits.get("dt_ms")
    dt_win = None if dt is None else (float(dt) if S == "L" else -float(dt))      # > 0: el que puntua toco antes
    presses = fa_S >= fa_O + R2.PARAMS["prep_frac_diff"]
    pressed = fa_O >= fa_S + R2.PARAMS["prep_frac_diff"]
    S_moving_at_ext = _isint(tE_S) and (any(a - tol <= tE_S <= b + tol for a, b in (e2.get("adv_runs") or []))
                                        or (_isint(e2.get("lunge_start")) and abs(e2["lunge_start"] - tE_S) <= int(round(0.25 * fps))))
    O_attacks = _isint(tA_O) or (_isint(tE_O) and any(a - tol <= tE_O <= b + tol for a, b in (eO2.get("adv_runs") or [])))
    f_att_O = tA_O if _isint(tA_O) else (tE_O if _isint(tE_O) else None)
    # --- parada-respuesta ESTRICTA: contacto + muneca + extension/tocado posterior (rules_fie_v2) y S no presionaba
    p = e2.get("parry"); r = e2.get("riposte")
    if isinstance(p, dict) and isinstance(r, dict) and not presses and O_attacks:
        notes.append(f"parada estricta en t={(p['frame'] - end) / fps:+.2f} s (muneca {p['disp']:.2f} torsos) y respuesta {r['delay_s'] * 1000:.0f} ms despues")
        return "parada-respuesta", int(r.get("start", p["frame"] + 1)), notes
    # --- punta en linea: brazo extendido >= 0.4 s antes de la accion final de O, sin avanzar/presionar
    if arm == "linea sostenida" and not presses and O_attacks and arm_det["line"] is not None:
        notes.append(f"linea mantenida {arm_det['line']['held_s']:.2f} s antes del ataque rival")
        return "punta en linea", int(f_att_O if f_att_O is not None else arm_det["line"]["since"]), notes
    # --- ataque en preparacion: S extiende mientras O avanza con brazo doblado y sin extender
    if _isint(tE_S):
        prep_O = eO2.get("prep_adv")
        moving_O = any(a <= tE_S <= b for a, b in (eO2.get("adv_runs") or []))
        bent_O = (isinstance(prep_O, (tuple, list)) and prep_O[0] <= tE_S <= prep_O[1] + tol) or (moving_O and not (_isint(tE_O) and tE_O <= tE_S + tol))
        o_att_before = _isint(tA_O) and tA_O < tE_S - tol
        if moving_O and bent_O and not o_att_before and not (_isint(tA_S) and tA_S < tE_S - int(round(0.3 * fps))):
            notes.append(f"O avanzaba con el brazo doblado cuando S inicia la extension (t={(tE_S - end) / fps:+.2f} s)")
            return "ataque en preparacion", int(e2["lunge_start"] if _isint(e2.get("lunge_start")) and e2["lunge_start"] < tE_S else tE_S), notes
    # --- remise: segunda extension tras la primera (O paro o esquivo sin responder)
    if arm == "remise" and (presses or _isint(tA_S) or not O_attacks):
        rs = arm_det["remise"].get("second_start")
        notes.append("segunda extension sin retroceso" + (" tras parada de O sin respuesta" if isinstance(eO2.get("parry"), dict) and not eO2.get("riposte") else ""))
        return "remise", int(rs if _isint(rs) else (tE_S if _isint(tE_S) else end - int(round(0.4 * fps)))), notes
    # --- atacante: presiona o inicia antes con desplazamiento
    S_first = (_isint(tE_S) and (not _isint(tE_O) or tE_S < tE_O - tol)) or (_isint(tA_S) and (not _isint(tA_O) or tA_S < tA_O - tol))
    f_S = None
    for c in (e2.get("lunge_start"), tE_S, tA_S):
        if _isint(c):
            f_S = c if f_S is None else min(f_S, c)
    if presses or (_isint(tA_S) and S_first) or (S_moving_at_ext and S_first):
        notes.append(f"S presiona {fa_S:.0%} vs {fa_O:.0%} de la preparacion" if presses else "S inicia antes la accion ofensiva")
        return "atacante", int(f_S if f_S is not None else end - int(round(0.4 * fps))), notes
    # --- contraataque: S extiende SIN avanzar (o retrocediendo) mientras O ya atacaba / presionaba
    if _isint(tE_S) and not S_moving_at_ext and (O_attacks or pressed):
        if f_att_O is not None and tE_S < f_att_O - tol and not pressed:
            notes.append("S extiende antes que O sin desplazarse (ataque desde parado)")
            return "atacante", int(tE_S), notes
        if dt_win is not None and dt_win >= R2.PARAMS["tempo_ms"]:
            notes.append(f"contraataque con tiempo: toca {dt_win:.0f} ms antes")
        else:
            notes.append("extension sin desplazamiento sobre el ataque/presion rival")
        return "contraataque", int(tE_S), notes
    if _isint(tE_S) and S_moving_at_ext and (O_attacks or pressed):
        # ambos atacan; el arbitro real dio el tocado a S -> S atacante (ataque sobre el ataque no puntuaria)
        notes.append("ambos avanzan y extienden; S recibe el tocado (ataque simultaneo resuelto a su favor)")
        return "simultaneo", int(f_S if f_S is not None else tE_S), notes
    if _isint(tE_S) or _isint(e2.get("lunge_start")):
        notes.append("accion ofensiva de S sin presion clara de ninguno")
        return "atacante", int(f_S if f_S is not None else end - int(round(0.4 * fps))), notes
    if e2.get("ext_at_hit"):
        notes.append("S llega extendido al tocado sin inicio de extension detectable (brazo ya extendido)")
        return ("contraataque" if (O_attacks or pressed) else "atacante"), end - int(round(0.4 * fps)), notes
    notes.append("sin extension ni fondo detectables de S")
    return "indeterminado", end - int(round(0.4 * fps)), notes


def _compose_scorer(role, arm, fw, arm_det, dt_win):
    if arm == "nd" or fw == "nd":
        return "tocado con evidencia insuficiente"
    fwx = FW_ES[fw]
    nf = arm_det.get("n_feints", 0)
    if role == "parada-respuesta":
        return "parada-respuesta " + ("con fondo" if fw in ("fondo", "paso-fondo", "balestra-fondo") else ("de pie" if fw in ("sin desplazamiento", "en marcha") else fwx))
    if role == "punta en linea":
        return "punta en linea" + (" retrocediendo" if fw == "retrocediendo" else "")
    if role == "contraataque":
        if arm == "linea sostenida":
            return "contraataque en linea"
        if dt_win is not None and dt_win >= R2.PARAMS["tempo_ms"]:
            return "contraataque con tiempo"
        return "contraataque " + ("con fondo" if fw in ("fondo", "paso-fondo", "balestra-fondo", "flecha") else ("retrocediendo" if fw == "retrocediendo" else "de pie"))
    if role == "remise":
        return "remise tras parada fallida" if arm_det.get("o_parry_no_riposte") else "remise " + fwx
    if role == "ataque en preparacion":
        return "ataque en preparacion " + fwx if fw in ("fondo", "paso-fondo", "balestra-fondo", "flecha", "en carrera") else "ataque en preparacion"
    if role == "indeterminado":
        return "tocado sin accion clara " + fwx
    base = "ataque simultaneo" if role == "simultaneo" else "ataque"
    if arm == "con fintas":
        return f"{base} compuesto {fwx} ({nf} finta{'s' if nf > 1 else ''})"
    if arm == "brazo doblado hasta el final":
        return f"{base} brazo doblado {fwx}"
    if arm == "linea sostenida":
        return f"{base} brazo extendido {fwx}"
    if arm == "remise":
        return f"remise {fwx}"
    return f"{base} simple {fwx}"


def _loser_label(role, S, res2, eO2, eO1, e2, end, fps, n_lights):
    """Que hizo mal el que NO puntua (O)."""
    O = OTHER[S]
    if eO2.get("extension_reason") or eO2.get("phase_reason"):
        return "accion no observable"
    fa_O = float(eO2.get("frac_adv_prep") or 0.0); fa_S = float(e2.get("frac_adv_prep") or 0.0)
    ret = float(eO2.get("retreat_last_s") or 0.0)
    nf = int(eO2.get("n_feints") or 0)
    tE_O, tA_O = eO2.get("ext_start"), eO2.get("t_attack")
    p, r = eO2.get("parry"), eO2.get("riposte")
    prep = eO2.get("prep_adv")
    ext_hit = bool(eO2.get("ext_at_hit"))
    O_moving_at_ext = _isint(tE_O) and any(a - 2 <= tE_O <= b + 2 for a, b in (eO2.get("adv_runs") or []))
    O_attacks = _isint(tA_O) or O_moving_at_ext
    no_touch = " (no toca)" if n_lights == 1 else ""
    if role == "parada-respuesta":
        return "ataque parado" + (" con brazo doblado" if not ext_hit and isinstance(prep, (tuple, list)) else "")
    if role == "punta en linea":
        return "ataca sobre la linea sin desviarla"
    if role == "ataque en preparacion":
        return "avanza con brazo doblado" + (" y fintas" if nf >= 2 else "")
    if role == "contraataque":
        if not ext_hit and isinstance(prep, (tuple, list)):
            return "ataque con brazo doblado"
        if nf >= 2:
            return "ataque compuesto lento (fintas)"
        if O_attacks:
            return "ataque contraatacado" + no_touch
        return "presiona sin extender" if fa_O > fa_S else "sin accion clara"
    if role == "remise":
        if isinstance(p, dict) and not r:
            return "para sin responder"
        return "no responde tras la primera extension" if ret < RETREAT_FRAC else "retrocede sin responder"
    # S atacante / simultaneo / indeterminado
    if isinstance(p, dict) and not r:
        return "para sin responder"
    if isinstance(p, dict) and r:
        return "respuesta tardia"
    if O_attacks and not ext_hit and isinstance(prep, (tuple, list)):
        return "ataque con brazo doblado" + no_touch
    if nf >= 2:
        return "pierde el tiempo con fintas"
    if _isint(tE_O) and not O_moving_at_ext and (fa_S > fa_O or _isint(e2.get("t_attack"))):
        return "contraataque sin tiempo" + no_touch
    if O_attacks:
        return ("ataque sin prioridad" if role == "simultaneo" else "ataque a contratiempo") + no_touch
    if ret >= RETREAT_FRAC:
        return "retrocede sin parar" + no_touch
    if isinstance(prep, (tuple, list)) and not ext_hit:
        return "avanza con brazo doblado" + no_touch
    if not ext_hit and not _isint(tE_O):
        return "no extiende (pasivo)" + no_touch
    if ext_hit and not _isint(tE_O):
        return "brazo extendido sin accion" + no_touch
    return "sin accion clara" + no_touch


def _distance(aux, S, sig1, f_act, end):
    """Distancia al INICIAR la accion final del que puntua: alturas (distance_control) o fraccion de imagen (X-only)."""
    d = (aux or {}).get("dist", {}).get(S) or {}
    if d.get("distance_reason"):
        return None, np.nan, np.nan, "alturas"
    fr = d.get("_frames")
    if fr is not None and "dist_h" in fr:
        dh = fr["dist_h"]
        da, dt = _at(dh, min(f_act, len(dh) - 1)), _at(dh, min(end, len(dh) - 1))
        if np.isfinite(da):
            return ("corta" if da < DIST_H_CORTA else ("larga" if da > DIST_H_LARGA else "media")), da, dt, "alturas"
    if d.get("dist_action_h") is not None and d.get("dist_touch_h") is not None:
        # sin frames: escala el dist de X con la relacion alturas/imagen del propio clip
        di_act = _at(sig1["dist"], f_act); di_end = _at(sig1["dist"], end)
        scale = (float(d["dist_touch_h"]) / di_end) if (np.isfinite(di_end) and di_end > 1e-3) else None
        if scale and np.isfinite(di_act):
            da = di_act * scale
            return ("corta" if da < DIST_H_CORTA else ("larga" if da > DIST_H_LARGA else "media")), da, float(d["dist_touch_h"]), "alturas"
    da, dt = _at(sig1["dist"], f_act), _at(sig1["dist"], end)
    return ("corta" if da < DIST_IMG_CORTA else ("larga" if da > DIST_IMG_LARGA else "media")), da, dt, "imagen"


def label_clip(X, names, meta, fps=FPS, res=None, sample=None, aux=None, res_v1=None, row=None, end_frame=None, touch_frame=None):
    """Etiquetas v2 del tocado. `res`: salida de rules_fie_v2.referee (opcional); `sample`: npz cargado (dataset.load_sample)
    para pies/distancia; `aux`: compute_aux(sample) ya calculado; `res_v1`: rules_fie.referee (opcional)."""
    # fila del index como dict o pandas.Series: se normaliza a dict (una Series no tiene valor de verdad -> `meta or {}` y
    # los `if meta:` de rules_fie(_v2) lanzarian ValueError; con dict los dos arbitros ven exactamente los mismos datos)
    meta = _analysis_meta(X, fps, meta, sample, end_frame, touch_frame)
    T = X.shape[0]; end = meta["end_frame"]
    if res is None or res.get("end") != end or (sample is not None and res.get("measurement_reasons") is None):
        res = R2.referee(X, names, fps, meta)
    base = {"scorer_side": None, "label_scorer": "indeterminado", "label_loser": "indeterminado", "footwork": "nd",
            "arm": "nd", "role": "indeterminado", "distance": None, "tempo": "nd", "confidence": 0.3, **R1._timing_fields(meta)}
    if not res.get("events") or "L" not in res["events"]:
        base.update({"notes": "ventana demasiado corta", "rule_v2": res.get("rule"), "referee_decision": res.get("decision")})
        return base
    if res_v1 is None or res_v1.get("end") != end or (sample is not None and res_v1.get("measurement_reasons") is None):
        try:
            res_v1 = R1.referee(X, names, fps, meta)
        except Exception:
            res_v1 = {"events": {"L": {}, "R": {}}}
    ev1 = res_v1.get("events") or {}
    sig1 = R1.clean_signals(X, names, fps, meta=meta); sig2 = R2.clean_signals(X, names, fps, meta=meta)
    S = scorer_side(meta, res)
    if S is None:
        S = {"left": "L", "right": "R"}.get(res.get("priority_decision"), "L")
    O = OTHER[S]
    e2, eO2 = res["events"][S], res["events"][O]
    e1, eO1 = (ev1.get(S) or {}), (ev1.get(O) or {})
    if aux is None and sample is not None:
        aux = compute_aux(sample, row)
    aux = aux or {}
    fwS = aux.get("fw", {}).get(S); fwO = aux.get("fw", {}).get(O)
    hits = res["events"].get("hits", {}); n_lights = int(res.get("n_lights") or 0); dt = hits.get("dt_ms")
    dt_win = None if dt is None else (float(dt) if S == "L" else -float(dt))
    # --- componentes
    footwork, fw_src = _footwork_label(e2, e1, fwS, sig1[S], end, fps)
    arm, arm_det = _arm_label(e2, e1, eO2, sig2[S], end, fps)
    arm_det["o_parry_no_riposte"] = isinstance(eO2.get("parry"), dict) and not eO2.get("riposte")
    role, f_act, notes = _role(res, S, e2, eO2, e1, eO1, arm, arm_det, end, fps)
    f_act = int(np.clip(f_act, 0, end))
    distance, dist_act, dist_hit, dist_unit = _distance(aux, S, sig1, f_act, end)
    t_final = (end - f_act) / fps
    tempo = "rapido" if t_final < TEMPO_RAPIDO_S else "preparado"
    extension_reason = e2.get("extension_reason")
    phase_reason = (fwS or {}).get("phase_reason") or e2.get("phase_reason")
    distance_reason = (aux.get("dist", {}).get(S) or {}).get("distance_reason")
    if meta.get("measurement_masks") is not None:
        distance_reason = distance_reason or R1._measurement_reason(meta, meta["measurement_masks"], "hips", end)
    if distance_reason:
        distance, dist_act, dist_hit = None, np.nan, np.nan
    if extension_reason or phase_reason or not meta["timing_eligible"]:
        role, tempo, t_final = "indeterminado", "nd", None
        notes.append("medidas al tocado no observables o tiempo supuesto")
    label_scorer = _compose_scorer(role, arm, footwork, arm_det, dt_win)
    label_loser = _loser_label(role, S, res, eO2, eO1, e2, end, fps, n_lights)
    # --- coherencia con la regla que dio la prioridad (rules_fie_v2)
    prio = {"left": "L", "right": "R"}.get(res.get("priority_decision"))
    rule = res.get("rule")
    referee_agrees = None if prio is None else (prio == S)
    compatible = None
    if referee_agrees:
        compatible = role in RULE_ROLES.get(rule, set(ROLE_TYPES))
    # --- confianza: acuerdo del arbitro, fuentes disponibles, evidencia del rol
    conf = 0.45
    conf += 0.20 if referee_agrees else (0.0 if referee_agrees is None else -0.05)
    conf += 0.10 if (fwS and float(fwS.get("valid_frac") or 0) >= 0.7) else 0.0
    conf += 0.10 if _isint(e2.get("ext_start")) else 0.0
    conf += 0.05 if n_lights == 1 else 0.0
    conf += 0.05 if compatible else 0.0
    conf -= 0.15 if role in ("indeterminado", "simultaneo") else 0.0
    conf -= 0.10 if arm == "brazo doblado hasta el final" else 0.0
    conf = float(np.clip(conf, 0.2, 0.95))
    fw_main = (fwS or {}).get("main_action")
    return {"scorer_side": S, "label_scorer": label_scorer, "label_loser": label_loser, "footwork": footwork, "arm": arm, "role": role,
            "distance": distance, "tempo": tempo, "confidence": round(conf, 2), **R1._timing_fields(meta),
            "extension_reason": extension_reason, "phase_reason": phase_reason, "distance_reason": distance_reason,
            "measurement_eligible": bool(meta["timing_eligible"] and meta.get("measurement_masks") is not None and not any((extension_reason, phase_reason, distance_reason))),
            "measurement_source": res.get("measurement_source", "features_unverified"),
            "n_feints": int(arm_det.get("n_feints", 0)), "footwork_src": fw_src, "footwork_main_action": fw_main,
            "dist_at_action": (None if not np.isfinite(dist_act) else round(float(dist_act), 3)),
            "dist_at_hit": (None if not np.isfinite(dist_hit) else round(float(dist_hit), 3)), "dist_unit": dist_unit,
            "t_final_s": round(t_final, 3) if t_final is not None else None, "n_lights": n_lights, "dt_ms": (None if dt is None else float(dt)), "dt_win_ms": dt_win,
            "rule_v2": rule, "priority_v2": res.get("priority_decision"), "referee_agrees": referee_agrees, "rule_compatible": compatible,
            "referee_confidence": res.get("confidence"), "articles": ",".join(res.get("articles", [])),
            "frac_adv_prep_S": round(float(e2.get("frac_adv_prep") or 0), 3), "frac_adv_prep_O": round(float(eO2.get("frac_adv_prep") or 0), 3),
            "retreat_O": round(float(eO2.get("retreat_last_s") or 0), 3), "ext_at_hit_S": e2.get("ext_at_hit"), "ext_at_hit_O": eO2.get("ext_at_hit"),
            "t_ext_S": (None if not _isint(e2.get("ext_start")) else round((e2["ext_start"] - end) / fps, 3)),
            "t_ext_O": (None if not _isint(eO2.get("ext_start")) else round((eO2["ext_start"] - end) / fps, 3)),
            "t_attack_S": (None if not _isint(e2.get("t_attack")) else round((e2["t_attack"] - end) / fps, 3)),
            "t_attack_O": (None if not _isint(eO2.get("t_attack")) else round((eO2["t_attack"] - end) / fps, 3)),
            "n_feints_O": int(eO2.get("n_feints") or 0), "parry_S": isinstance(e2.get("parry"), dict), "parry_O": isinstance(eO2.get("parry"), dict),
            "lunge_v_S": round(float(e2.get("lunge_v") or 0), 3), "lunge_v_O": round(float(eO2.get("lunge_v") or 0), 3),
            "ext_amp_S": round(float(e2.get("ext_amp") or 0), 3), "notes": "; ".join(notes), "explanation": res.get("explanation", "")}


# ------------------------------------------------------------------------------------------------ 2) embedding
_NUM = ["dist_at_action", "dist_at_hit", "t_final_s", "n_feints", "n_feints_O", "frac_adv_prep_S", "frac_adv_prep_O", "retreat_O",
        "ext_at_hit_S", "ext_at_hit_O", "t_ext_S", "t_ext_O", "lunge_v_S", "lunge_v_O", "ext_amp_S", "n_lights", "dt_win_ms", "parry_O"]
FEAT_ES = {"dist_at_action": "distancia al iniciar", "dist_at_hit": "distancia al tocar", "t_final_s": "duracion accion final",
           "n_feints": "fintas del ganador", "n_feints_O": "fintas del perdedor", "frac_adv_prep_S": "presion del ganador",
           "frac_adv_prep_O": "presion del perdedor", "retreat_O": "retroceso del perdedor", "ext_at_hit_S": "ganador extendido al tocar",
           "ext_at_hit_O": "perdedor extendido al tocar", "t_ext_S": "inicio extension ganador", "t_ext_O": "inicio extension perdedor",
           "lunge_v_S": "vel. fondo ganador", "lunge_v_O": "vel. fondo perdedor", "ext_amp_S": "amplitud extension ganador",
           "n_lights": "n luces", "dt_win_ms": "dt luces (ganador primero)", "parry_O": "parada del perdedor"}


def embed_names():
    return [f"fw={f}" for f in FOOTWORK_TYPES] + [f"arm={a}" for a in ARM_TYPES] + [f"role={r}" for r in ROLE_TYPES] + _NUM


EMBED_DIM = len(embed_names())


def embed_clip(label):
    """Vector numerico (EMBED_DIM,) a partir del dict de label_clip (one-hot pies/brazo/rol + numericos)."""
    v = [float(label.get("footwork") == f) for f in FOOTWORK_TYPES] + [float(label.get("arm") == a) for a in ARM_TYPES] + \
        [float(label.get("role") == r) for r in ROLE_TYPES]
    for k in _NUM:
        x = label.get(k)
        if isinstance(x, bool):
            x = float(x)
        v.append(float("nan") if x is None else float(x))
    return np.asarray(v, np.float32)


# ------------------------------------------------------------------------------------------------ 3) taxonomia (PCA + k-means)
def _standardize(E, mean=None, std=None):
    E = np.asarray(E, np.float64)
    if mean is None:
        mean = np.nanmean(E, axis=0); mean = np.where(np.isfinite(mean), mean, 0.0)
        std = np.nanstd(E, axis=0); std = np.where(np.isfinite(std) & (std > 1e-9), std, 1.0)
    Z = (np.where(np.isfinite(E), E, mean) - mean) / std
    return Z, mean, std


def _pca_fit(Z, n=2):
    from sklearn.decomposition import PCA
    p = PCA(n_components=n, random_state=0).fit(Z)
    return {"kind": "sklearn", "obj": p, "components": p.components_, "mean": p.mean_, "evr": p.explained_variance_ratio_}


def _pca_transform(p, Z):
    return (Z - p["mean"]) @ p["components"].T


def _kmeans_fit(P, k, seed=0):
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(P)
    return {"kind": "sklearn", "obj": km, "centers": km.cluster_centers_, "labels": km.labels_}


def _kmeans_predict(km, P):
    return np.argmin(((P[:, None, :] - km["centers"][None]) ** 2).sum(-1), axis=1)


def _silhouette(P, lab):
    from sklearn.metrics import silhouette_score
    return float(silhouette_score(P, lab))


def choose_k(P, ks=range(3, 9), seed=0, min_size=None, tol=0.02):
    n = len(P)
    if min_size is None:
        min_size = max(3, int(round(0.04 * n)))
    scores, ok = {}, {}
    for k in ks:
        if k >= n:
            continue
        km = _kmeans_fit(P, k, seed)
        if len(np.unique(km["labels"])) < 2:
            continue
        scores[k] = _silhouette(P, km["labels"])
        ok[k] = int(np.bincount(km["labels"], minlength=k).min()) >= min_size
    if not scores:
        return min(ks), scores
    cand = [k for k in scores if ok[k]] or list(scores)
    best = max(scores[k] for k in cand)
    return min(k for k in cand if scores[k] >= best - tol), scores


def _majority(s):
    vc = s.value_counts()
    return (str(vc.index[0]), int(vc.iloc[0])) if len(vc) else ("?", 0)


def name_clusters(df, Z, feat_names, top=2):
    out = {}
    for c in sorted(df["cluster"].unique()):
        m = (df["cluster"] == c).values
        role, nr = _majority(df.loc[m, "role"]); fw, _ = _majority(df.loc[m, "footwork"]); arm, _ = _majority(df.loc[m, "arm"])
        lab, nl = _majority(df.loc[m, "label_scorer"]); d, _ = _majority(df.loc[m, "distance"]); tp, _ = _majority(df.loc[m, "tempo"])
        zc = Z[m].mean(0); order = np.argsort(-np.abs(zc))[:top]
        traits = []
        for j in order:
            n = feat_names[j]
            traits.append(f"{FEAT_ES.get(n, n)} {'alto' if zc[j] > 0 else 'bajo'} (z={zc[j]:+.1f})")
        n_ = int(m.sum())
        short = f"C{c}: {role} · {fw} · {arm} ({nr}/{n_})"
        out[int(c)] = {"cluster_name": short, "cluster_desc": short + f" | etiqueta tipica: {lab} ({nl}) · dist {d} · {tp} | " + "; ".join(traits),
                       "n": n_, "role": role, "footwork": fw, "arm": arm, "distance": d, "tempo": tp, "label_scorer": lab, "top_traits": traits}
    return out


def build_taxonomy(rows, fps=FPS, ks=range(3, 9), seed=0, k=None, labels=None):
    """rows = [{clip_id, X, names, meta, sample?, aux?, res?, res_v1?}] -> (df, model). Si `labels` (lista de dicts de label_clip
    ya calculados, con clip_id) se pasa, no se recalcula."""
    if labels is None:
        labels = []
        for r in rows:
            lab = label_clip(r["X"], r["names"], r.get("meta"), fps, res=r.get("res"), sample=r.get("sample"), aux=r.get("aux"), res_v1=r.get("res_v1"))
            lab["clip_id"] = r["clip_id"]
            labels.append(lab)
    E = np.stack([embed_clip(l) for l in labels])
    Z, mean, std = _standardize(E)
    pca = _pca_fit(Z, 2); P = _pca_transform(pca, Z)
    if k is None:
        k, sil = choose_k(P, ks, seed)
    else:
        sil = {k: float("nan")}
    km = _kmeans_fit(P, k, seed)
    df = pd.DataFrame(labels)
    df["x2d"], df["y2d"], df["cluster"] = P[:, 0], P[:, 1], km["labels"].astype(int)
    cn = name_clusters(df, Z, embed_names())
    df["cluster_name"] = df["cluster"].map(lambda c: cn[int(c)]["cluster_name"])
    df["cluster_desc"] = df["cluster"].map(lambda c: cn[int(c)]["cluster_desc"])
    front = ["clip_id", "label_scorer", "label_loser", "footwork", "arm", "role", "distance", "tempo", "cluster", "cluster_name", "confidence",
             "x2d", "y2d", "scorer_side"]
    df = df[[c for c in front if c in df.columns] + [c for c in df.columns if c not in front]]
    model = {"mean": mean, "std": std, "pca": pca, "kmeans": km, "k": k, "silhouette": sil, "feat_names": embed_names(),
             "cluster_names": cn, "E": E, "Z": Z, "P": P, "evr": pca["evr"]}
    return df, model


def transform_new(model, E_new):
    Z, _, _ = _standardize(E_new, model["mean"], model["std"])
    P = _pca_transform(model["pca"], Z)
    return P, _kmeans_predict(model["kmeans"], P)


def plot_taxonomy(df, title="Taxonomia v2 de tocados (PCA 2D + k-means)", annotate=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    markers = {"atacante": "o", "ataque en preparacion": "P", "contraataque": "v", "parada-respuesta": "s", "punta en linea": "h",
               "remise": "X", "simultaneo": "*", "indeterminado": "."}
    fig, ax = plt.subplots(figsize=(13, 8.5))
    cmap = plt.get_cmap("tab10")
    for c in sorted(df["cluster"].unique()):
        d = df[df["cluster"] == c]
        for a, dd in d.groupby("role"):
            ax.scatter(dd["x2d"], dd["y2d"], s=70, color=cmap(int(c) % 10), marker=markers.get(a, "o"), edgecolor="k", linewidth=0.4, alpha=0.85)
        cx, cy = d["x2d"].median(), d["y2d"].median()
        ax.text(cx, cy, d["cluster_name"].iloc[0], fontsize=8, ha="center", va="center", weight="bold",
                bbox=dict(boxstyle="round", fc="white", ec=cmap(int(c) % 10), alpha=0.9))
    if annotate:
        for _, r in df.iterrows():
            ax.annotate(f"{r['clip_id'][:12]}", (r["x2d"], r["y2d"]), fontsize=5, xytext=(3, 3), textcoords="offset points", alpha=0.7)
    for a, mk in markers.items():
        if a in set(df["role"]):
            ax.scatter([], [], marker=mk, color="gray", edgecolor="k", s=60, label=a)
    ax.legend(title="rol del que puntua (forma) · color = cluster", fontsize=8, loc="best")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_title(title); ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def _ari(a, b):
    from sklearn.metrics import adjusted_rand_score
    return float(adjusted_rand_score(a, b))


def bootstrap_stability(model, B=50, ks=range(3, 9), seed=0):
    """Remuestreo de clips con reemplazo -> reajuste (estandarizacion + PCA + k-means, mismo k) -> ARI sobre TODOS los clips."""
    E, ref, k = model["E"], model["kmeans"]["labels"], model["k"]
    rng = np.random.default_rng(seed); aris = []; k_votes = {}
    for b in range(B):
        idx = rng.choice(len(E), len(E), replace=True)
        Zb, mb, sb = _standardize(E[idx]); pb = _pca_fit(Zb, 2)
        Pb_all = _pca_transform(pb, _standardize(E, mb, sb)[0])
        kmb = _kmeans_fit(_pca_transform(pb, Zb), k, seed + b)
        aris.append(_ari(ref, _kmeans_predict(kmb, Pb_all)))
        kb, _ = choose_k(_pca_transform(pb, Zb), ks, seed + b); k_votes[kb] = k_votes.get(kb, 0) + 1
    return {"ari_mean": float(np.mean(aris)), "ari_std": float(np.std(aris)), "ari_min": float(np.min(aris)), "B": B,
            "k_ref": int(k), "k_votes": dict(sorted(k_votes.items()))}


def fit_large(batches, k=None, ks=range(3, 9), n_sil=4000, seed=0):
    """Ajuste por lotes para ~25k clips. `batches`: callable -> iterador de matrices E (n_b, EMBED_DIM) de embed_clip (se recorre
    varias veces). Pasada 1: media/desv.; pasada 2: IncrementalPCA(2); pasada 3: submuestra para k (silhouette); pasada 4:
    MiniBatchKMeans.partial_fit. Coste O(N)."""
    from sklearn.decomposition import IncrementalPCA
    from sklearn.cluster import MiniBatchKMeans
    n = 0; s1 = None; s2 = None
    for E in batches():
        E = np.asarray(E, np.float64); m = np.nanmean(E, 0); m = np.where(np.isfinite(m), m, 0)
        E = np.where(np.isfinite(E), E, m); n += len(E)
        s1 = E.sum(0) if s1 is None else s1 + E.sum(0); s2 = (E ** 2).sum(0) if s2 is None else s2 + (E ** 2).sum(0)
    mean = s1 / max(n, 1); std = np.sqrt(np.maximum(s2 / max(n, 1) - mean ** 2, 0)); std = np.where(std > 1e-9, std, 1.0)
    ipca = IncrementalPCA(n_components=2)
    for E in batches():
        Z, _, _ = _standardize(E, mean, std)
        if len(Z) >= 2:
            ipca.partial_fit(Z)
    pca = {"kind": "sklearn", "obj": ipca, "components": ipca.components_, "mean": ipca.mean_, "evr": ipca.explained_variance_ratio_}
    rng = np.random.default_rng(seed); sub = []
    for E in batches():
        P = _pca_transform(pca, _standardize(E, mean, std)[0]); sub.append(P[rng.random(len(P)) < min(1.0, n_sil / max(n, 1))])
    sub = np.concatenate(sub) if sub else np.zeros((0, 2))
    if k is None:
        k, sil = choose_k(sub, ks, seed) if len(sub) > max(ks) else (min(ks), {})
    else:
        sil = {}
    mbk = MiniBatchKMeans(n_clusters=k, batch_size=1024, random_state=seed, n_init=3)
    for E in batches():
        P = _pca_transform(pca, _standardize(E, mean, std)[0])
        if len(P) >= k:
            mbk.partial_fit(P)
    km = {"kind": "sklearn", "obj": mbk, "centers": mbk.cluster_centers_, "labels": None}
    return {"mean": mean, "std": std, "pca": pca, "kmeans": km, "k": k, "silhouette": sil, "feat_names": embed_names(), "n": n, "evr": pca["evr"]}


# ------------------------------------------------------------------------------------------------ 4) comparaciones
def rule_compatible(rule, role):
    return role in RULE_ROLES.get(rule, set(ROLE_TYPES))


def v1_to_v2_compatible(v1_action, v2_role):
    return v2_role in V1_TO_V2.get(v1_action, set())
