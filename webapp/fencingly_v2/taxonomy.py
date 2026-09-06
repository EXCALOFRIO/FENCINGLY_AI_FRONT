"""taxonomy.py - Taxonomia LEGIBLE de tocados de florete (FIE) + plano 2D (PCA) + clusters con nombre.

Entrada por clip: X (T, F) y `names` tal y como los devuelve fencingly_v2.dataset.to_features(sample, context=False)
(30 fps, ventana [tocado-2.5 s, tocado+0.3 s]) y `meta` (meta del npz + fila de index.csv: n_valid_lights, dt_ms,
touch_lights, touch, coverage_L/R, t_touch_s, fps, ...).

Tres capas, todas sobre el arbitro por reglas (rules_fie.referee: eventos por tirador, tokens, decision):
  1. label_clip(X, names, meta) -> dict con NOMBRES de esgrima para el tirador que PUNTUA (scorer):
        action_type : ataque simple | ataque en preparacion | ataque compuesto | flecha | parada-respuesta |
                      contraataque | remise | punta en linea | simultanea | indeterminado
        footwork    : fondo | paso-fondo | flecha | sin fondo (en marcha) | sin fondo
        distance    : corta | media | larga   (distancia cadera-cadera al iniciar la accion final; ver DIST_*)
        tempo       : rapido (accion final < 0.4 s) | preparado
        lights      : 1 luz (roja izq) | 1 luz (verde der) | 2 luces (izq/der primero, dt ms) | 2 luces simultaneas | blanca
        rule_label  : frase compuesta legible ("ataque simple · paso-fondo · dist media · preparado · 1 luz (der)")
  2. embed_clip(X, names, meta) -> np.ndarray (EMBED_DIM,) resumen numerico en vista GANADOR / PERDEDOR
        (win_* = el que puntua, los_* = el rival), independiente del lado de la pista. embed_names() da los nombres.
  3. build_taxonomy(rows) -> (df, model): estandarizar -> PCA 2D -> k-means (k por silhouette en 3..8) ->
        cluster_name legible (accion mayoritaria + rasgos que mas distinguen al cluster). plot_taxonomy(df) -> fig.
     frame_panel(df, video_dir, out_png) monta un panel de fotogramas (frame del tocado) por cluster.
     bootstrap_stability(E, labels, k) mide la estabilidad (ARI) de los clusters remuestreando clips.
     fit_large(batches) es la version por lotes para ~25k clips (IncrementalPCA + MiniBatchKMeans); transform_new
     asigna clips nuevos a un modelo ya ajustado.

Convenciones: frame del tocado end = T-1-round(0.3*fps); t<0 antes del tocado. hip_vx en fraccion de anchura de
imagen/s (positivo = avanza, para ambos tiradores gracias a la vista canonica de features.py); arm_ext, wrist_* en
'torsos'. `dist` cadera-cadera en fraccion de anchura de imagen (~7 m de pista visibles => 0.1 ~ 0.7 m).
Sin dependencias fuera de numpy/pandas/matplotlib (+ scikit-learn opcional: si falta, PCA/k-means/silhouette en numpy).
"""
from __future__ import annotations
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd

from . import rules_fie as R  # noqa: E402

FPS = 30.0
# distancia cadera-cadera (fraccion de anchura de imagen) al INICIAR la accion final del que puntua
DIST_CORTA = 0.25     # < 0.25 (~1.75 m): se toca con extension / fondo corto
DIST_LARGA = 0.34     # > 0.34 (~2.4 m): hace falta paso-fondo / flecha  (terciles de npz36: 0.27 / 0.36)
TEMPO_RAPIDO_S = 0.40  # accion final (fondo o extension decisiva -> tocado) mas corta que esto = 'rapido'
SIM_DT_MS = 40.0       # dos luces con |dt| < 40 ms = 'simultaneas' en el aparato
PULSE_WIN_S = 1.2      # ventana antes del tocado para contar pulsos de extension (fintas -> ataque compuesto)

ACTION_TYPES = ["ataque simple", "ataque en preparacion", "ataque compuesto", "flecha", "parada-respuesta",
                "contraataque", "remise", "punta en linea", "simultanea", "indeterminado"]
OTHER = {"L": "R", "R": "L"}
SIDE_TXT = {"L": "izq", "R": "der"}


# ------------------------------------------------------------------------------------------------ utilidades
def _mget(meta, key, default=None):
    """meta.get tolerante a NaN de pandas."""
    if not meta:
        return default
    v = meta.get(key, default)
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return default
    return v


def _touch_lights(meta) -> dict:
    tl = _mget(meta, "touch_lights")
    if isinstance(tl, str):
        try:
            tl = eval(tl, {"None": None})
        except Exception:
            tl = None
    return tl if isinstance(tl, dict) else {}


def _end_frame(T: int, fps: float, meta: dict | None = None) -> int:
    if meta is not None and "end_frame" in meta:
        end = meta["end_frame"]
        if end is None or not np.isfinite(end) or end != int(end) or not 0 <= int(end) < T:
            raise ValueError("Instante de acción sin evidencia suficiente")
        return int(end)
    return T - 1 - int(round(0.3 * fps))


def _at(a: np.ndarray, f: int, half: int = 1) -> float:
    lo, hi = max(0, f - half), min(len(a), f + half + 1)
    return float(np.mean(a[lo:hi])) if hi > lo else float("nan")


def _win(a: np.ndarray, end: int, sec: float, fps: float) -> np.ndarray:
    lo = max(0, end - int(round(sec * fps)))
    return a[lo:end + 1]


def scorer_side(meta, res: dict) -> str | None:
    """Lado que PUNTUA: etiqueta real (meta['touch'] = left/right) si existe; si no, la luz unica; si no, el arbitro."""
    t = _mget(meta, "touch")
    if isinstance(t, str) and t.lower() in ("left", "right"):
        return "L" if t.lower() == "left" else "R"
    hits = res.get("events", {}).get("hits", {})
    if res.get("n_lights") == 1:
        return "L" if hits.get("L") is not None else "R"
    d = res.get("decision")
    if d in ("left", "right"):
        return "L" if d == "left" else "R"
    return None


# ------------------------------------------------------------------------------------------------ 1) etiquetas
def _ext_pulses(ae: np.ndarray, thr: float, end: int, fps: float, win_s: float = PULSE_WIN_S) -> int:
    """Numero de 'pulsos' de extension (tramos con arm_ext alto separados por caidas claras) en la ventana final.
    1 = extension unica (ataque simple); >= 2 = finta(s) + final (ataque compuesto) o re-extension."""
    lo = max(0, end - int(round(win_s * fps)))
    seg = ae[lo:end + 2]
    level = thr - 0.08
    runs = R.runs_of(seg >= level)
    if not runs:
        return 0
    n = 1
    for (a0, b0), (a1, b1) in zip(runs[:-1], runs[1:]):
        dip = float(seg[b0:a1 + 1].min()) if a1 > b0 else level
        if level - dip >= 0.12:          # caida real del brazo entre dos tramos extendidos
            n += 1
    return n


def _lights_label(res: dict, meta) -> tuple[str, int, float | None, bool]:
    hits = res.get("events", {}).get("hits", {})
    n = int(res.get("n_lights") or 0)
    dt = hits.get("dt_ms")
    tl = _touch_lights(meta)
    white = bool(tl.get("white_L") is not None or tl.get("white_R") is not None)
    if n == 2:
        if dt is None or abs(dt) < SIM_DT_MS:
            lab = f"2 luces simultaneas (<{SIM_DT_MS:.0f} ms)"
        else:
            lab = f"2 luces ({'izq' if dt > 0 else 'der'} primero, {abs(dt):.0f} ms)"
    elif n == 1:
        side = "L" if hits.get("L") is not None else "R"
        lab = "1 luz (roja izq)" if side == "L" else "1 luz (verde der)"
    else:
        lab = "blanca" if white else "sin luz"
    if white and n >= 1:
        lab += " + blanca"
    return lab, n, (None if dt is None else float(dt)), white


def _footwork(eS: dict, fps: float) -> str:
    lk = eS.get("lunge_kind")
    if lk == "flecha":
        return "flecha"
    if lk == "fondo":
        a, ls = eS.get("adv_start"), eS.get("lunge_start")
        if a is not None and ls is not None and ls - a >= int(round(0.15 * fps)):
            return "paso-fondo"
        return "fondo"
    if eS.get("adv_start") is not None:
        return "sin fondo (en marcha)"
    return "sin fondo"


def _action_type(res: dict, S: str, sig: dict, end: int, fps: float) -> tuple[str, list[str]]:
    """Tipo de accion del que puntua (S) a partir de tokens/eventos del arbitro. Devuelve (tipo, matices)."""
    O = OTHER[S]
    ev = res["events"]; eS, eO = ev[S], ev[O]
    tS = set(res["tokens"].get(S, [])); tO = set(res["tokens"].get(O, []))
    arts = set(res.get("articles", []))
    prio_side = {"left": "L", "right": "R"}.get(res.get("priority_decision"))
    notes: list[str] = []
    if res.get("priority_decision") == "simultaneo":
        return "simultanea", ["ambos extienden a la vez (t.89.2)"]
    # -- 1) el JUICIO del arbitro (articulos aplicados) manda cuando da la prioridad al que puntua. Los tokens
    #       sueltos 'parada'/'respuesta' los emite describe_fencer para cualquier pico de contacto con un indicio
    #       (parry_min_cues=1) y sobre-detectan; el juicio solo usa la parada que decide la frase (t.86).
    if prio_side == S:
        if "t.86" in arts:
            p = eS.get("parry") or {}
            notes.append("parada (" + "/".join(p.get("cues", [])) + ") y respuesta inmediata (t.86)" if p.get("cues") else "parada y respuesta (t.86)")
            return "parada-respuesta", notes
        if "linea" in tS and ("t.89.5a" in arts or "t.84.1" in arts):
            return "punta en linea", ["brazo extendido >= 0.4 s antes del ataque rival (t.84.1 / t.89.5a)"]
        if "t.89.4c" in arts and "remise" in tS:
            return "remise", ["el rival paro sin responder; renueva el ataque (t.89.4c)"]
        if "ataque_en_preparacion" in tS:
            return "ataque en preparacion", ["el rival avanzaba con el brazo doblado (t.83.2d)"]
        if "ataque_sobre_linea" in tS:
            notes.append("ataque sobre punta en linea desviandola (t.84.1)")
    else:
        # -- 2) el arbitro no da la prioridad al que puntua (o no decide): usamos sus propios eventos
        if "contraataque" in tS:
            return "contraataque", ["extiende despues de iniciarse el ataque rival (t.88); el arbitro-reglas daba prioridad al rival"]
        if "parada" in tS and "respuesta" in tS and not eS.get("forward"):
            return "parada-respuesta", ["parada+respuesta detectadas pero el arbitro-reglas no las uso"]
        if "linea" in tS:
            return "punta en linea", ["linea detectada; el arbitro-reglas no se la reconocio"]
    if eS.get("ext_retracted") and eS.get("remise_start") is not None and eS.get("t_init") is not None:
        if "parada" in tO:
            notes.append("el rival paro sin responder (t.89.4c)")
        notes.append("vuelve a extender tras retraer el brazo")
        return "remise", notes
    attacking = ("ataque" in tS or "ataque_correcto" in tS or "ataque_brazo_doblado" in tS
                 or (eS.get("ext_start") is not None and eS.get("forward")))
    if attacking:
        if "brazo_doblado" in tS or eS.get("bent_arm_lunge"):
            notes.append("fondo iniciado con el brazo doblado (t.83.2a)")
        if eS.get("lunge_kind") == "flecha":
            return "flecha", notes
        n_p = _ext_pulses(sig[S]["ae"], float(eS.get("ext_thr") or 0.8), end, fps)
        if n_p >= 2:
            notes.append(f"{n_p} pulsos de extension (finta + final)")
            return "ataque compuesto", notes
        if "extension_primero" in tS:
            notes.append("extiende sin desplazarse")
        return "ataque simple", notes
    if eS.get("ext_start") is not None and not eS.get("forward"):
        if eO.get("t_init") is not None and eO["t_init"] < eS["ext_start"]:
            return "contraataque", ["extension sobre el ataque rival, sin desplazamiento"]
        return "ataque simple", ["extension sin desplazamiento"]
    if eS.get("forward"):
        return "ataque simple", ["extension no detectada (brazo doblado, t.83.2d)"]
    return "indeterminado", ["sin accion ofensiva detectada del que puntua"]


def label_clip(X: np.ndarray, names: list[str], meta: dict | None, fps: float = FPS, res: dict | None = None) -> dict:
    """Etiquetas legibles del tocado. `res` (opcional): salida ya calculada de rules_fie.referee."""
    meta = meta or {}
    T = X.shape[0]; end = _end_frame(T, fps, meta)
    if res is None:
        res = R.referee(X, names, fps, meta)
    if not res.get("events") or "L" not in res["events"]:
        return {"scorer_side": None, "action_type": "indeterminado", "footwork": "sin fondo", "distance": "media",
                "tempo": "preparado", "lights": "sin luz", "rule_label": "indeterminado (ventana demasiado corta)",
                "notes": res.get("explanation", ""), "referee_decision": res.get("decision")}
    sig = R.clean_signals(X, names, fps)
    S = scorer_side(meta, res)
    lights, n_lights, dt_ms, white = _lights_label(res, meta)
    if S is None:
        S = res.get("initiator") or "L"
    O = OTHER[S]
    eS, eO = res["events"][S], res["events"][O]
    action, notes = _action_type(res, S, sig, end, fps)
    footwork = _footwork(eS, fps)
    # --- distancia al iniciar la accion final del que puntua (parada -> tocado para la respuesta; ataque rival para la linea)
    if action == "parada-respuesta" and eS.get("parry"):
        f_act = int(eS["parry"]["frame"])
    elif action == "remise" and eS.get("remise_start") is not None:
        f_act = int(eS["remise_start"])
    elif action == "punta en linea" and eO.get("t_init") is not None:
        f_act = int(eO["t_init"])
    elif action == "contraataque" and eS.get("ext_start") is not None:
        f_act = int(eS["ext_start"])
    else:
        cands = [eS.get("lunge_start"), eS.get("ext_start")]
        cands = [c for c in cands if c is not None]
        f_act = min(cands) if cands else (eS.get("t_init") if eS.get("t_init") is not None else end - int(round(0.4 * fps)))
    f_act = int(np.clip(f_act, 0, end))
    dist_act = _at(sig["dist"], f_act); dist_hit = _at(sig["dist"], end)
    distance = "corta" if dist_act < DIST_CORTA else ("larga" if dist_act > DIST_LARGA else "media")
    # --- tempo: duracion de la accion final (inicio del fondo/extension decisiva -> tocado)
    t_final = (end - f_act) / fps
    tempo = "rapido" if t_final < TEMPO_RAPIDO_S else "preparado"
    first_move = [eS.get(k) for k in ("adv_start", "lunge_start", "ext_start") if eS.get(k) is not None]
    t_phrase = (end - min(first_move)) / fps if first_move else float("nan")
    referee_side = {"left": "L", "right": "R"}.get(res.get("priority_decision"))
    rule_label = f"{action} · {footwork} · dist {distance} · {tempo} · {lights}"
    return {"scorer_side": S, "action_type": action, "footwork": footwork, "distance": distance, "tempo": tempo,
            "lights": lights, "rule_label": rule_label, "notes": "; ".join(notes),
            "n_lights": n_lights, "dt_ms": dt_ms, "white": white,
            "dist_at_action": round(dist_act, 3), "dist_at_hit": round(dist_hit, 3),
            "t_final_s": round(t_final, 3), "t_phrase_s": (None if math.isnan(t_phrase) else round(t_phrase, 3)),
            "referee_decision": res.get("decision"), "referee_confidence": res.get("confidence"),
            "referee_agrees": (None if referee_side is None else referee_side == S),
            "initiator": res.get("initiator"), "scorer_is_initiator": res.get("initiator") == S,
            "articles": ",".join(res.get("articles", [])), "explanation": res.get("explanation", "")}


# ------------------------------------------------------------------------------------------------ 2) embedding
_SIDE_FEATS = ["hv_max_1s", "hv_mean_1s", "hv_at_hit", "hv_min_2s", "ae_at_hit", "ae_max_1s", "ae_min_1s", "ae_amp_15s",
               "aev_max_1s", "wy_at_hit", "wvy_abs_max_1s", "fv_max_1s", "sw_at_hit", "sw_max_1s", "ang_at_hit",
               "lean_at_hit", "knee_at_hit", "t_init_s", "t_lunge_s", "t_ext_s", "t_adv_s", "has_lunge", "is_fleche",
               "has_parry", "has_riposte", "is_line", "is_counter", "n_ext_pulses", "ext_retracted", "preparation", "bent_arm"]
_PAIR_FEATS = ["dist_at_hit", "dist_at_init", "dist_min_1s", "dist_v_05s", "cp_max_1s", "n_contacts", "n_lights",
               "dt_win_ms", "white", "win_is_initiator", "t_final_s"]
FEAT_ES = {  # nombres legibles para describir clusters
    "hv_max_1s": "vel. avance max", "hv_mean_1s": "avance medio ult. 1 s", "hv_at_hit": "avance al tocar", "hv_min_2s": "retroceso max",
    "ae_at_hit": "brazo extendido al tocar", "ae_max_1s": "extension max", "ae_min_1s": "brazo mas doblado", "ae_amp_15s": "amplitud extension",
    "aev_max_1s": "vel. extension", "wy_at_hit": "altura muneca", "wvy_abs_max_1s": "latigazo muneca (parada)", "fv_max_1s": "vel. pie delantero",
    "sw_at_hit": "apertura piernas al tocar", "sw_max_1s": "apertura piernas max", "ang_at_hit": "angulo antebrazo", "lean_at_hit": "inclinacion tronco",
    "knee_at_hit": "rodilla delantera", "t_init_s": "inicio accion (s)", "t_lunge_s": "inicio fondo (s)", "t_ext_s": "inicio extension (s)",
    "t_adv_s": "inicio avance (s)", "has_lunge": "fondo", "is_fleche": "flecha", "has_parry": "parada", "has_riposte": "respuesta",
    "is_line": "linea", "is_counter": "contraataque", "n_ext_pulses": "pulsos de extension", "ext_retracted": "brazo retraido", "preparation": "preparacion",
    "bent_arm": "brazo doblado", "dist_at_hit": "distancia al tocar", "dist_at_init": "distancia al iniciar", "dist_min_1s": "distancia minima",
    "dist_v_05s": "cierre de distancia", "cp_max_1s": "contacto de hojas", "n_contacts": "n contactos", "n_lights": "n luces",
    "dt_win_ms": "dt luces (ganador primero)", "white": "luz blanca", "win_is_initiator": "ganador inicia", "t_final_s": "duracion accion final"}


def embed_names() -> list[str]:
    return [f"win_{f}" for f in _SIDE_FEATS] + [f"los_{f}" for f in _SIDE_FEATS] + _PAIR_FEATS


EMBED_DIM = len(embed_names())
# subconjunto 'core' (37 rasgos) para el plano/clusters: quita rasgos redundantes o ruidosos con pocas muestras
_CORE_SIDE = ["hv_max_1s", "hv_min_2s", "ae_at_hit", "ae_amp_15s", "aev_max_1s", "wvy_abs_max_1s", "sw_at_hit", "t_init_s",
              "t_lunge_s", "t_ext_s", "has_lunge", "is_fleche", "has_parry", "has_riposte", "n_ext_pulses"]
CORE_FEATURES = [f"win_{f}" for f in _CORE_SIDE] + [f"los_{f}" for f in _CORE_SIDE] + \
                ["dist_at_hit", "dist_at_init", "dist_v_05s", "n_contacts", "n_lights", "win_is_initiator", "t_final_s"]


def _side_vector(sig: dict, X: np.ndarray, idx: dict, side: str, ev: dict, tokens: set, end: int, fps: float) -> list[float]:
    sg = sig[side]
    t0 = -end / fps                                                    # 'desde el inicio de la ventana'
    ts = lambda k: (ev[k] - end) / fps if ev.get(k) is not None else t0
    ae15 = _win(sg["ae"], end, 1.5, fps)
    return [float(_win(sg["hv"], end, 1.0, fps).max()), float(_win(sg["hv"], end, 1.0, fps).mean()), _at(sg["hv"], end),
            float(_win(sg["hv"], end, 2.0, fps).min()), _at(sg["ae"], end), float(_win(sg["ae"], end, 1.0, fps).max()),
            float(_win(sg["ae"], end, 1.0, fps).min()), float(ae15.max() - ae15.min()), float(_win(sg["aev"], end, 1.0, fps).max()),
            _at(sg["wy"], end), float(_win(sg["wvy_abs"], end, 1.0, fps).max()), float(_win(sg["fv"], end, 1.0, fps).max()),
            _at(sg["sw"], end), float(_win(sg["sw"], end, 1.0, fps).max()), abs(_at(sg["ang"], end)),
            _at(X[:, idx[f"{side}_lean"]], end), _at(X[:, idx[f"{side}_knee_front_y"]], end),
            ts("t_init"), ts("lunge_start"), ts("ext_start"), ts("adv_start"),
            float(ev.get("lunge_start") is not None), float(ev.get("lunge_kind") == "flecha"),
            float(bool(ev.get("parry"))), float(bool(ev.get("riposte"))), float("linea" in tokens), float("contraataque" in tokens),
            float(_ext_pulses(sg["ae"], float(ev.get("ext_thr") or 0.8), end, fps)), float(bool(ev.get("ext_retracted"))),
            float(bool(ev.get("preparation"))), float(bool(ev.get("bent_arm_lunge")))]


def embed_clip(X: np.ndarray, names: list[str], meta: dict | None, fps: float = FPS, res: dict | None = None,
               label: dict | None = None) -> np.ndarray:
    """Vector (EMBED_DIM,) en vista ganador/perdedor. NaN posibles (se imputan en build_taxonomy)."""
    meta = meta or {}
    T = X.shape[0]; end = _end_frame(T, fps, meta)
    if res is None:
        res = R.referee(X, names, fps, meta)
    if not res.get("events") or "L" not in res["events"]:
        return np.full(EMBED_DIM, np.nan, np.float32)
    if label is None:
        label = label_clip(X, names, meta, fps, res)
    W = label["scorer_side"] or "L"; Lo = OTHER[W]
    sig = R.clean_signals(X, names, fps)
    idx = {n: i for i, n in enumerate(names)}
    ev = res["events"]; tok = res["tokens"]
    v = _side_vector(sig, X, idx, W, ev[W], set(tok.get(W, [])), end, fps)
    v += _side_vector(sig, X, idx, Lo, ev[Lo], set(tok.get(Lo, [])), end, fps)
    f_init = ev[W].get("t_init") if ev[W].get("t_init") is not None else end - int(round(0.5 * fps))
    dist = sig["dist"]; cp = sig["cp"]
    dv = np.gradient(dist, 1.0 / fps)
    dt = label.get("dt_ms")
    dt_win = 0.0 if dt is None else (dt if W == "L" else -dt)       # >0: el ganador encendio primero
    contacts = [c for c in ev.get("contacts", []) if end - int(round(1.0 * fps)) <= c <= end]
    v += [_at(dist, end), _at(dist, int(np.clip(f_init, 0, end))), float(_win(dist, end, 1.0, fps).min()),
          float(_win(dv, end, 0.5, fps).mean()), float(_win(cp, end, 1.0, fps).max()), float(len(contacts)),
          float(label.get("n_lights") or 0), float(dt_win), float(bool(label.get("white"))),
          float(res.get("initiator") == W), float(label.get("t_final_s") or 0.0)]
    return np.asarray(v, np.float32)


# ------------------------------------------------------------------------------------------------ 3) taxonomia
def _standardize(E: np.ndarray, mean=None, std=None):
    E = np.asarray(E, np.float64)
    if mean is None:
        mean = np.nanmean(E, axis=0); mean = np.where(np.isfinite(mean), mean, 0.0)
        std = np.nanstd(E, axis=0); std = np.where(np.isfinite(std) & (std > 1e-9), std, 1.0)
    Z = (np.where(np.isfinite(E), E, mean) - mean) / std
    return Z, mean, std


def _pca_fit(Z: np.ndarray, n: int = 2):
    try:
        from sklearn.decomposition import PCA
        p = PCA(n_components=n, random_state=0).fit(Z)
        return {"kind": "sklearn", "obj": p, "components": p.components_, "mean": p.mean_, "evr": p.explained_variance_ratio_}
    except Exception:
        mu = Z.mean(0); U, s, Vt = np.linalg.svd(Z - mu, full_matrices=False)
        evr = (s ** 2) / (s ** 2).sum()
        return {"kind": "numpy", "obj": None, "components": Vt[:n], "mean": mu, "evr": evr[:n]}


def _pca_transform(p: dict, Z: np.ndarray) -> np.ndarray:
    return (Z - p["mean"]) @ p["components"].T


def _kmeans_fit(P: np.ndarray, k: int, seed: int = 0):
    try:
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(P)
        return {"kind": "sklearn", "obj": km, "centers": km.cluster_centers_, "labels": km.labels_}
    except Exception:
        rng = np.random.default_rng(seed); best = None
        for _ in range(10):
            C = P[rng.choice(len(P), k, replace=False)].copy()
            for _ in range(100):
                lab = np.argmin(((P[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
                Cn = np.stack([P[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
                if np.allclose(Cn, C):
                    break
                C = Cn
            inertia = float(((P - C[lab]) ** 2).sum())
            if best is None or inertia < best[0]:
                best = (inertia, C, lab)
        return {"kind": "numpy", "obj": None, "centers": best[1], "labels": best[2]}


def _kmeans_predict(km: dict, P: np.ndarray) -> np.ndarray:
    return np.argmin(((P[:, None, :] - km["centers"][None]) ** 2).sum(-1), axis=1)


def _silhouette(P: np.ndarray, lab: np.ndarray) -> float:
    try:
        from sklearn.metrics import silhouette_score
        return float(silhouette_score(P, lab))
    except Exception:
        D = np.sqrt(((P[:, None, :] - P[None]) ** 2).sum(-1)); s = []
        for i in range(len(P)):
            same = (lab == lab[i]); same[i] = False
            a = D[i, same].mean() if same.any() else 0.0
            b = min(D[i, lab == j].mean() for j in np.unique(lab) if j != lab[i])
            s.append((b - a) / max(a, b, 1e-9))
        return float(np.mean(s))


def choose_k(P: np.ndarray, ks=range(3, 9), seed: int = 0, min_size: int | None = None, tol: float = 0.02) -> tuple[int, dict]:
    """k por silhouette con dos salvaguardas para muestras pequenas: (a) todos los clusters con >= min_size puntos
    (por defecto max(3, 5 % de n)); (b) entre los k cuya silhouette esta a <= tol del maximo se elige el MENOR
    (parsimonia: con 33 clips la silhouette crece con k al aislar clips sueltos)."""
    n = len(P)
    if min_size is None:
        min_size = max(3, int(round(0.05 * n)))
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
    k_best = min(k for k in cand if scores[k] >= best - tol)
    return k_best, scores


def _majority(s: pd.Series) -> tuple[str, int]:
    vc = s.value_counts()
    return (str(vc.index[0]), int(vc.iloc[0])) if len(vc) else ("?", 0)


def name_clusters(df: pd.DataFrame, Z: np.ndarray, feat_names: list[str], top: int = 2) -> dict[int, dict]:
    """Nombre legible por cluster: accion/footwork/distancia mayoritarias + rasgos con mayor |z| medio."""
    out = {}
    for c in sorted(df["cluster"].unique()):
        m = (df["cluster"] == c).values
        a, na = _majority(df.loc[m, "action_type"]); fw, _ = _majority(df.loc[m, "footwork"])
        d, _ = _majority(df.loc[m, "distance"]); tp, _ = _majority(df.loc[m, "tempo"])
        zc = Z[m].mean(0); order = np.argsort(-np.abs(zc))[:top]
        traits = []
        for j in order:
            n = feat_names[j]; who = "ganador" if n.startswith("win_") else ("perdedor" if n.startswith("los_") else "par")
            base = n.split("_", 1)[1] if who != "par" else n
            traits.append(f"{who}: {FEAT_ES.get(base, base)} {'alto' if zc[j] > 0 else 'bajo'} (z={zc[j]:+.1f})")
        n_ = int(m.sum())
        short = f"C{c}: {a} ({na}/{n_}) · {fw} · dist {d} · {tp}"
        out[int(c)] = {"cluster_name": short, "cluster_desc": short + " | " + "; ".join(traits), "n": n_,
                       "action_type": a, "footwork": fw, "distance": d, "tempo": tp, "top_traits": traits}
    return out


def build_taxonomy(rows: list[dict], fps: float = FPS, ks=range(3, 9), seed: int = 0, k: int | None = None,
                   features: str | list[str] = "core"):
    """rows = [{clip_id, X, names, meta}] -> (df, model). df: clip_id, x2d, y2d, cluster, cluster_name, rule_label,
    action_type, footwork, distance, tempo, lights, scorer_side (+ detalles). model: dict con scaler/pca/kmeans/nombres.
    features: 'core' (37 rasgos, por defecto), 'all' (73) o lista de nombres de embed_names()."""
    labels, embs = [], []
    for r in rows:
        res = R.referee(r["X"], r["names"], fps, r.get("meta") or {})
        lab = label_clip(r["X"], r["names"], r.get("meta"), fps, res)
        lab["clip_id"] = r["clip_id"]
        meta = r.get("meta") or {}
        lab["t_touch_s"] = _mget(meta, "t_touch_s"); lab["video_fps"] = _mget(meta, "fps")
        labels.append(lab)
        embs.append(embed_clip(r["X"], r["names"], meta, fps, res, lab))
    E_all = np.stack(embs)
    all_names = embed_names()
    sel = all_names if features == "all" else (CORE_FEATURES if features == "core" else list(features))
    cols = [all_names.index(f) for f in sel]
    E = E_all[:, cols]
    Z, mean, std = _standardize(E)
    pca = _pca_fit(Z, 2)
    P = _pca_transform(pca, Z)
    if k is None:
        k, sil = choose_k(P, ks, seed)
    else:
        sil = {k: float("nan")}
    km = _kmeans_fit(P, k, seed)
    df = pd.DataFrame(labels)
    df["x2d"], df["y2d"], df["cluster"] = P[:, 0], P[:, 1], km["labels"].astype(int)
    cn = name_clusters(df, Z, sel)
    df["cluster_name"] = df["cluster"].map(lambda c: cn[int(c)]["cluster_name"])
    df["cluster_desc"] = df["cluster"].map(lambda c: cn[int(c)]["cluster_desc"])
    front = ["clip_id", "x2d", "y2d", "cluster", "cluster_name", "rule_label", "action_type", "footwork", "distance",
             "tempo", "lights", "scorer_side"]
    df = df[front + [c for c in df.columns if c not in front]]
    model = {"mean": mean, "std": std, "pca": pca, "kmeans": km, "k": k, "silhouette": sil, "feat_names": sel, "cols": cols,
             "cluster_names": cn, "E": E, "E_all": E_all, "Z": Z, "P": P, "evr": pca["evr"]}
    return df, model


def transform_new(model: dict, E_new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Asigna clips nuevos (embeddings completos de embed_clip) a un modelo ajustado -> (coords 2D, cluster)."""
    if "cols" in model and E_new.shape[1] == EMBED_DIM and len(model["cols"]) != EMBED_DIM:
        E_new = E_new[:, model["cols"]]
    Z, _, _ = _standardize(E_new, model["mean"], model["std"])
    P = _pca_transform(model["pca"], Z)
    return P, _kmeans_predict(model["kmeans"], P)


def plot_taxonomy(df: pd.DataFrame, title: str = "Taxonomia de tocados (PCA 2D + k-means)", annotate: bool = True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    markers = {"ataque simple": "o", "ataque en preparacion": "P", "ataque compuesto": "D", "flecha": ">", "parada-respuesta": "s",
               "contraataque": "v", "remise": "X", "punta en linea": "h", "simultanea": "*", "indeterminado": "."}
    fig, ax = plt.subplots(figsize=(12, 8))
    cmap = plt.get_cmap("tab10")
    for c in sorted(df["cluster"].unique()):
        d = df[df["cluster"] == c]
        for a, dd in d.groupby("action_type"):
            ax.scatter(dd["x2d"], dd["y2d"], s=90, color=cmap(int(c) % 10), marker=markers.get(a, "o"), edgecolor="k", linewidth=0.5,
                       label=None)
        cx, cy = d["x2d"].mean(), d["y2d"].mean()
        ax.text(cx, cy, d["cluster_name"].iloc[0], fontsize=8, ha="center", va="center", weight="bold",
                bbox=dict(boxstyle="round", fc="white", ec=cmap(int(c) % 10), alpha=0.85))
    if annotate:
        for _, r in df.iterrows():
            ax.annotate(f"{r['clip_id'][:14]}\n{r['action_type']} ({r['scorer_side']})", (r["x2d"], r["y2d"]), fontsize=6,
                        xytext=(4, 4), textcoords="offset points", alpha=0.8)
    for a, mk in markers.items():
        if a in set(df["action_type"]):
            ax.scatter([], [], marker=mk, color="gray", edgecolor="k", s=70, label=a)
    ax.legend(title="action_type (forma) · color = cluster", fontsize=8, loc="best")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_title(title); ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------------ 4) panel / estabilidad / escala
def _grab_frame(video: Path, t_s: float, width: int = 320):
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(t_s * fps))))
    ok, fr = cap.read(); cap.release()
    if not ok:
        return None
    h, w = fr.shape[:2]
    return cv2.resize(fr, (width, int(round(h * width / w))))


def frame_panel(df: pd.DataFrame, video_dir: str | Path, out_png: str | Path, per_cluster: int = 4, width: int = 320,
                offsets_s=(-0.5, 0.0)) -> str | None:
    """Panel: una fila por cluster; por clip, fotogramas a `offsets_s` del tocado (por defecto -0.5 s y el tocado)."""
    import cv2
    video_dir = Path(video_dir); rows_img = []
    for c in sorted(df["cluster"].unique()):
        d = df[df["cluster"] == c].copy()
        cx, cy = d["x2d"].mean(), d["y2d"].mean()
        d["_r"] = np.hypot(d["x2d"] - cx, d["y2d"] - cy)
        tiles = []
        for _, r in d.sort_values("_r").head(per_cluster).iterrows():
            t_touch, vid = r.get("t_touch_s"), video_dir / f"{r['clip_id']}.mp4"
            if t_touch is None or (isinstance(t_touch, float) and math.isnan(t_touch)) or not vid.is_file():
                continue
            frs = [_grab_frame(vid, float(t_touch) + o, width) for o in offsets_s]
            frs = [f for f in frs if f is not None]
            if not frs:
                continue
            h = min(f.shape[0] for f in frs)
            tile = np.concatenate([f[:h] for f in frs], axis=1)
            bar = np.zeros((34, tile.shape[1], 3), np.uint8)
            cv2.putText(bar, f"{r['clip_id'][:26]} [{r['scorer_side']}]", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            cv2.putText(bar, f"{r['action_type']} | {r['footwork']} | {r['distance']} | {r['tempo']}", (4, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 255, 200), 1)
            tiles.append(np.concatenate([bar, tile], axis=0))
        if not tiles:
            continue
        h = max(t.shape[0] for t in tiles)
        tiles = [np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0))) for t in tiles]
        row = np.concatenate(tiles, axis=1)
        head = np.zeros((28, row.shape[1], 3), np.uint8)
        cv2.putText(head, df.loc[df["cluster"] == c, "cluster_name"].iloc[0], (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        rows_img.append(np.concatenate([head, row], axis=0))
    if not rows_img:
        return None
    W = max(r.shape[1] for r in rows_img)
    panel = np.concatenate([np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0))) for r in rows_img], axis=0)
    cv2.imwrite(str(out_png), panel)
    return str(out_png)


def _ari(a: np.ndarray, b: np.ndarray) -> float:
    try:
        from sklearn.metrics import adjusted_rand_score
        return float(adjusted_rand_score(a, b))
    except Exception:
        from math import comb
        ct = pd.crosstab(a, b).values
        s_ij = sum(comb(int(n), 2) for n in ct.ravel()); s_a = sum(comb(int(n), 2) for n in ct.sum(1)); s_b = sum(comb(int(n), 2) for n in ct.sum(0))
        n = comb(len(a), 2); exp = s_a * s_b / n if n else 0.0; mx = 0.5 * (s_a + s_b)
        return float((s_ij - exp) / (mx - exp)) if mx != exp else 1.0


def bootstrap_stability(model: dict, B: int = 50, ks=range(3, 9), seed: int = 0) -> dict:
    """Remuestrea clips con reemplazo, reajusta estandarizacion+PCA+k-means (mismo k) y asigna TODOS los clips:
    ARI frente a la particion de referencia. Tambien cuenta que k elegiria silhouette en cada remuestra."""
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


def fit_large(batches, k: int | None = None, ks=range(3, 9), n_sil: int = 4000, seed: int = 0) -> dict:
    """Ajuste por lotes para ~25k clips. `batches`: callable que devuelve un iterador de matrices E (n_b, EMBED_DIM)
    (se recorre dos veces). Pasada 1: media/desv. + IncrementalPCA; pasada 2: MiniBatchKMeans (k por silhouette
    sobre una submuestra de n_sil puntos 2D). Coste O(N): ~25k x 73 floats = 7 MB; segundos en CPU."""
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
