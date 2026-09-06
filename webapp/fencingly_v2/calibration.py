"""calibration.py - Escala metrica (m por fraccion de anchura de imagen) por clip y por torneo, y metricas fisicas.

Uso:
    from calibration import clip_scale, tournament_scales, to_meters, displacement_metrics
    sc = clip_scale(sample, row, fie_heights={"Lee Kiefer": 1.63})      # dict(m_per_x, method, confidence, ...)
    tab = tournament_scales(index_csv, npz_dir, fie_heights=...)          # DataFrame por torneo (y por asalto)
    sc = clip_scale(sample, row, fie_heights, tournament_scale=tab)        # usa la escala robusta del torneo/asalto
    M = to_meters(sample, sc)                                              # trayectorias, velocidades, cadencia (SI)
    d = displacement_metrics(sample, sc)                                   # dict plano de metricas fisicas

Estimadores de escala (todos en m por fraccion de W; x de las poses ya compensada de paneo):
  * body   : longitud de SEGMENTOS RIGIDOS (hombro-cadera + cadera-rodilla + rodilla-tobillo, percentil 75 en el tiempo,
             corrigiendo el aspecto W/H) = R_ALL * estatura (Drillis & Contini: 0.288 + 0.245 + 0.246 = 0.779). Es
             independiente de la flexion de rodillas / inclinacion del tronco (la altura visible nariz-tobillo en guardia
             NO lo es: sesgo x1.3-1.9 medido). Estatura: FIE real si se conoce (body_fie), si no media por genero (body_gender).
  * allez  : la ventana empieza <= ALLEZ_TOL_S del arranque del reloj -> tiradores en guardia en las lineas de guardia:
             distancia entre CADERAS = ALLEZ_HIP_M (4 m entre lineas + ~0.5 m de linea a cadera por tirador).
             La sola tolerancia temporal NO basta: medido contra 3.075 alturas publicadas (FIE + Wikidata) sobre 129
             clips con ambas alturas conocidas, la separacion real entre caderas en ese instante tenia mediana 3.78 m
             (no 5.0) y el 57 % de los clips estaba por DEBAJO de los 4 m que separan las lineas de guardia, es decir
             la frase ya habia empezado. Por eso allez_scale exige ademas (a) que el arranque del reloj sea visible
             (clock_running_s[0] > ALLEZ_CLOCK_MIN_S, la misma condicion que lights.allez_frame ya aplicaba y que aqui
             faltaba) y (b) una compuerta de guardia: separacion entre caderas >= ALLEZ_REL_MAX del maximo del clip y
             tiradores casi quietos. Con esas dos condiciones la separacion medida pasa a 4.9-5.1 m (ALLEZ_HIP_M = 5.0
             queda confirmada) y la dispersion baja de 25 % a 20 %, a costa de aceptar ~1/4 de los clips 'allez'.
             Incertidumbre: ~ +-20 % de dispersion por clip medida, no el +-8 % que se suponia.
  * tournament/bout : mediana robusta (en log) de las escalas 'body' (y 'allez') de todos los clips del mismo asalto o
             torneo; la camara de un asalto es la misma; en un torneo puede cambiar (pistas / zoom): se reporta la MAD.
Convenciones: poses (T,2,17,3) de dataset.prepare (30 fps, x = x_img + pan), tirador 0 = L (mira a +x), 1 = R.
"""
from __future__ import annotations
import math, re, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd

from . import dataset as D

NOSE, L_SHO, R_SHO, L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = 0, 5, 6, 11, 12, 13, 14, 15, 16
SIDES = ("L", "R"); FACING = {"L": 1.0, "R": -1.0}
CONF = 0.30
R_TORSO, R_FEMUR, R_TIBIA = 0.288, 0.245, 0.246
R_ALL = R_TORSO + R_FEMUR + R_TIBIA                      # 0.779 de la estatura
HEIGHT_M = {"female": 1.68, "male": 1.80, None: 1.74}
ALLEZ_TOL_S = 0.7
ALLEZ_HIP_M = 5.0                                          # distancia cadera-cadera en guardia (ver cabecera)
GUARD_S = 0.5
# compuerta de guardia de allez_scale (ver cabecera; calibrada contra alturas publicadas)
ALLEZ_CLOCK_MIN_S = 0.05     # clock_running_s[0] <= esto: el reloj ya corria al empezar el clip -> no hay 'allez'
ALLEZ_REL_MAX = 0.95         # separacion entre caderas en guardia / maximo del clip; en guardia es el maximo
ALLEZ_MAX_HIP_SPEED = 0.6    # velocidad de las caderas en los frames de guardia, en separaciones cadera-cadera por s
W_BODY_FIE, W_BODY_GENDER, W_ALLEZ = 1.0, 0.5, 0.8         # pesos (en log) al combinar estimadores de un clip
ZOOM_MAD_FLAG = 0.15                                        # MAD relativa por torneo > 15 % -> camara/zoom variable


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


def norm_name(s) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return " ".join(sorted(re.sub(r"[^a-z ]", " ", s.lower()).split()))


EXCLUDE_LABEL_QUALITY = ("conflicting",)
# Se excluyen por defecto las etiquetas 'conflicting' (dos fuentes que difieren > 3 cm). Medido en
# height_study sobre 333 atletas con altura publicada: el error retenido de esos atletas es 16,3 cm frente a
# 7,8 cm en los de fuente unica, es decir el desacuerdo es error de ETIQUETA. Una altura equivocada entra
# directamente en la escala metrica y es peor que caer a la media por sexo, que al menos no esta sesgada.


def default_heights() -> dict:
    """Tabla de alturas publicadas embebida (data/athlete_heights.json). {} si no esta disponible.
    Import perezoso: athlete_heights importa norm_name de este modulo."""
    try:
        from . import athlete_heights
        return athlete_heights.load(exclude_quality=EXCLUDE_LABEL_QUALITY)
    except Exception:
        return {}


def fie_height_lookup(fie_heights, name) -> float | None:
    """fie_heights: dict nombre -> altura (m o cm) o DataFrame con columnas name/height (cm). Devuelve metros o None.
    Con fie_heights=None se consulta la tabla embebida en vez de caer directamente a la media por sexo; una tabla
    explicita sigue teniendo prioridad."""
    if not isinstance(name, str):
        return None
    if fie_heights is None:
        fie_heights = default_heights()
        if not fie_heights:
            return None
    if isinstance(fie_heights, pd.DataFrame):
        h = pd.to_numeric(fie_heights["height"], errors="coerce")
        d = {norm_name(n): float(v) for n, v in zip(fie_heights["name"], h) if np.isfinite(v) and 140 < v < 215}
    else:
        d = {norm_name(k): float(v) for k, v in fie_heights.items() if v is not None}
    v = d.get(norm_name(name))
    if v is None:
        return None
    return v / 100.0 if v > 3 else v


def _seg_len(P, a, b, aspect):
    ok = (P[:, a, 2] >= CONF) & (P[:, b, 2] >= CONF)
    L = np.hypot((P[:, a, 0] - P[:, b, 0]) * aspect, P[:, a, 1] - P[:, b, 1])
    return np.where(ok, L, np.nan)


def body_segments(P: np.ndarray, aspect: float) -> dict:
    """P (T,17,3) de un tirador. Suma de segmentos rigidos en fraccion de H (torso mediana; femur/tibia p75 contra el
    escorzo) y numero de frames validos."""
    torso = np.nanmean(np.stack([_seg_len(P, L_SHO, L_HIP, aspect), _seg_len(P, R_SHO, R_HIP, aspect)]), axis=0)
    femur = np.nanmean(np.stack([_seg_len(P, L_HIP, L_KNE, aspect), _seg_len(P, R_HIP, R_KNE, aspect)]), axis=0)
    tibia = np.nanmean(np.stack([_seg_len(P, L_KNE, L_ANK, aspect), _seg_len(P, R_KNE, R_ANK, aspect)]), axis=0)
    def q(a, p):
        a = a[np.isfinite(a)]
        return float(np.percentile(a, p)) if len(a) >= 3 else float("nan")
    t, fe, ti = q(torso, 50), q(femur, 75), q(tibia, 75)
    return {"torso": t, "femur": fe, "tibia": ti, "seg_sum": t + fe + ti, "n_ok": int(np.isfinite(torso).sum())}


# ----------------------------------------------------------------------------------------------- estimadores
def body_scale(poses: np.ndarray, aspect: float, heights_m: dict) -> dict:
    """Escala por tirador y combinada. heights_m: {'L': (m, 'fie'|'gender'), 'R': ...}."""
    per = {}
    for i, s in enumerate(SIDES):
        B = body_segments(poses[:, i], aspect)
        h, src = heights_m[s]
        per[s] = {**B, "height_m": h, "height_src": src,
                  "m_per_x": (h * R_ALL / B["seg_sum"] * aspect) if (np.isfinite(B["seg_sum"]) and B["seg_sum"] > 0.05) else float("nan")}
    vals = np.array([per[s]["m_per_x"] for s in SIDES]); w = np.array([1.0 if per[s]["height_src"] == "fie" else 0.5 for s in SIDES])
    ok = np.isfinite(vals) & (vals > 0)
    if not ok.any():
        return {"m_per_x": float("nan"), "method": None, "per_side": per, "agreement": None}
    m = float(np.exp(np.average(np.log(vals[ok]), weights=w[ok])))
    agree = float(abs(np.log(vals[0] / vals[1]))) if ok.all() else None      # |log ratio| entre tiradores (0 = perfecto)
    method = "body_fie" if any(per[s]["height_src"] == "fie" and np.isfinite(per[s]["m_per_x"]) for s in SIDES) else "body_gender"
    return {"m_per_x": m, "method": method, "per_side": per, "agreement": agree}


def allez_scale(sample: dict, poses: np.ndarray, fps: float) -> dict:
    """Escala 'allez' (ALLEZ_HIP_M / distancia entre caderas en guardia).

    Tres condiciones, todas libres de altura (ver cabecera para las medidas que las justifican):
      1. la ventana empieza a <= ALLEZ_TOL_S del arranque del reloj (tolerancia temporal, ya estaba);
      2. el arranque del reloj es VISIBLE en el clip (clock_running_s[0] > ALLEZ_CLOCK_MIN_S). Si el reloj ya corria
         en el primer frame, el 'allez' ocurrio antes del clip y los tiradores pueden estar en cualquier sitio;
      3. compuerta de guardia: en los frames de guardia la separacion entre caderas es >= ALLEZ_REL_MAX del maximo
         del clip y las caderas se mueven a < ALLEZ_MAX_HIP_SPEED separaciones/s. En guardia los tiradores estan
         quietos y a la distancia MAXIMA del intercambio; si la frase ya ha empezado, no.
    Devuelve siempre las claves m_per_x / lag_s / d_hip0 (NaN o None si se rechaza) mas el diagnostico de la
    compuerta (en_garde_rel, hip_speed, reject) para poder auditar por que se descarto un clip."""
    out = {"m_per_x": float("nan"), "lag_s": None, "d_hip0": None,
           "en_garde_rel": None, "hip_speed": None, "reject": None}
    meta = sample.get("meta", {})
    clock = meta.get("clock_running_s")
    t_win0 = float(meta.get("f0", 0)) / float(meta.get("fps", fps))
    lag, clock0 = float("nan"), None
    if isinstance(clock, (list, tuple)) and len(clock) >= 1 and clock[0] is not None:
        clock0 = float(clock[0])
        lag = t_win0 - clock0
    out["lag_s"] = _f(lag)
    if not (np.isfinite(lag) and abs(lag) <= ALLEZ_TOL_S):
        out["reject"] = "window_not_at_clock_start"
        return out
    if not (clock0 is not None and clock0 > ALLEZ_CLOCK_MIN_S):
        out["reject"] = "clock_already_running_at_clip_start"     # el 'allez' no esta en el clip
        return out
    # frames de guardia: si la ventana empieza antes del reloj, hasta el arranque; si no, los primeros 0.5 s
    n_guard = int(round((-lag if lag < 0 else GUARD_S) * fps))
    g1 = int(np.clip(max(n_guard, 3), 1, poses.shape[0]))
    hipx_all = np.nanmean(poses[:, :, [L_HIP, R_HIP], 0], axis=2)          # (T, 2) cadera media de cada tirador
    sep = hipx_all[:, 1] - hipx_all[:, 0]
    d0 = float(np.nanmedian(sep[:g1])) if np.isfinite(sep[:g1]).any() else float("nan")
    if not (np.isfinite(d0) and d0 > 0.05):
        out["reject"] = "no_hip_separation"
        return out
    out["d_hip0"] = _f(d0)
    sep_max = float(np.nanmax(sep)) if np.isfinite(sep).any() else float("nan")
    rel = d0 / sep_max if np.isfinite(sep_max) and sep_max > 0 else float("nan")
    step = np.abs(np.diff(hipx_all[:min(g1 + 2, len(hipx_all))], axis=0))
    speed = float(np.nanmax(np.nanmedian(step, axis=0))) * float(fps) / d0 if len(step) else float("nan")
    out["en_garde_rel"], out["hip_speed"] = _f(rel, 3), _f(speed, 3)
    if not (np.isfinite(rel) and rel >= ALLEZ_REL_MAX):
        out["reject"] = "not_at_maximum_separation_phrase_already_started"
        return out
    if np.isfinite(speed) and speed > ALLEZ_MAX_HIP_SPEED:
        out["reject"] = "fencers_moving_at_guard_frames"
        return out
    out["m_per_x"] = ALLEZ_HIP_M / d0
    return out


def clip_scale(sample: dict, row=None, fie_heights=None, tournament_scale: pd.DataFrame | dict | None = None) -> dict:
    """Escala del clip. Devuelve dict(m_per_x, method, confidence[0-1], m_per_x_body, m_per_x_allez, m_per_x_height_legacy,
    m_per_x_group, per_side...). Si `tournament_scale` (salida de tournament_scales o dict clave->m_per_x) contiene el
    bout_id o el tournament_id del clip, se usa esa escala robusta (method 'bout' / 'tournament'); si no, la
    combinacion geometrica ponderada de body (FIE o genero) y allez."""
    meta = dict(sample.get("meta", {}))
    poses, _l, _a, fps = D.prepare(sample)
    W, H = (meta.get("size") or [1280, 720])[:2]
    aspect = W / H
    gender = _get(row, "gender")
    names = {"L": _get(row, "fotl_name"), "R": _get(row, "fotr_name")}
    heights = {}
    for s in SIDES:
        h = fie_height_lookup(fie_heights, names[s])
        heights[s] = (h, "fie") if h else (HEIGHT_M.get(gender, HEIGHT_M[None]), "gender")
    body = body_scale(poses, aspect, heights)
    al = allez_scale(sample, poses, fps)
    # escala 'legacy' (altura visible en guardia) para comparar
    g1 = max(1, int(round(GUARD_S * fps)))
    hv = []
    for i in range(2):
        P = poses[:g1, i]
        anky = np.where(P[:, [L_ANK, R_ANK], 2] >= CONF, P[:, [L_ANK, R_ANK], 1], np.nan)
        h = np.where(P[:, NOSE, 2] >= CONF, np.nanmean(anky, axis=1) - P[:, NOSE, 1], np.nan)
        hv.append(np.nanmedian(h) if np.isfinite(h).any() else np.nan)
    hv = np.nanmean(hv)
    legacy = (HEIGHT_M.get(gender, HEIGHT_M[None]) / hv * aspect) if (np.isfinite(hv) and hv > 0.05) else float("nan")
    # combinacion por clip
    ests, ws, accepted = [], [], []
    body_valid = np.isfinite(body["m_per_x"]) and body["m_per_x"] > 0
    if body_valid:
        ests.append(body["m_per_x"]); ws.append(W_BODY_FIE if body["method"] == "body_fie" else W_BODY_GENDER)
        accepted.append(body["method"])
    # allez: en ~30 % de los clips 'allez' los tiradores ya no estan en las lineas (ratio vs body > x1.4): se descarta si
    # discrepa mas de un 35 % (log) del estimador corporal
    if np.isfinite(al["m_per_x"]) and al["m_per_x"] > 0 and not (body_valid and abs(math.log(al["m_per_x"] / body["m_per_x"])) > 0.35):
        ests.append(al["m_per_x"]); ws.append(W_ALLEZ)
        accepted.append("allez")
    if ests:
        m_clip = float(np.exp(np.average(np.log(ests), weights=ws)))
        method = "+".join(accepted)
        spread = float(abs(np.log(ests[0] / ests[-1]))) if len(ests) > 1 else None
    else:
        m_clip, method, spread = float("nan"), None, None
    # escala de grupo (asalto / torneo)
    m_group, group_kind, group_n, group_mad = float("nan"), None, 0, None
    if tournament_scale is not None:
        for key_col, kind in (("bout_id", "bout"), ("tournament_id", "tournament")):
            key = _get(row, key_col)
            if key is None:
                continue
            if isinstance(tournament_scale, pd.DataFrame):
                sel = tournament_scale[(tournament_scale.get("level") == kind) & (tournament_scale["key"] == key)] if "level" in tournament_scale else tournament_scale[tournament_scale.index == key]
                if len(sel):
                    r0 = sel.iloc[0]
                    if int(r0.get("n", 0)) >= (2 if kind == "bout" else 3) and np.isfinite(float(r0["m_per_x"])):
                        m_group, group_kind, group_n, group_mad = float(r0["m_per_x"]), kind, int(r0["n"]), _f(r0.get("mad_rel"))
                        break
            elif isinstance(tournament_scale, dict) and key in tournament_scale:
                m_group, group_kind = float(tournament_scale[key]), kind; break
    # decision
    conf = 0.0
    if np.isfinite(m_group) and (group_mad is None or group_mad <= ZOOM_MAD_FLAG or group_kind == "bout"):
        m, meth = m_group, group_kind
        conf = min(0.95, 0.6 + 0.05 * group_n) * (1.0 if (group_mad is None or group_mad < 0.10) else 0.8)
        if np.isfinite(m_clip) and abs(math.log(m_clip / m)) > 0.35:     # el clip discrepa mucho del grupo: zoom distinto
            m, meth, conf = m_clip, method + "(group_mismatch)", 0.4
    elif np.isfinite(m_clip):
        m, meth = m_clip, method
        conf = {"body_fie": 0.6, "body_gender": 0.45}.get(body["method"], 0.3)
        if "allez" in accepted:
            conf += 0.15
        if spread is not None:
            conf *= float(np.clip(1.2 - spread, 0.4, 1.0))
        conf = min(conf, 0.85)
    else:
        m, meth, conf = legacy, ("height_legacy" if np.isfinite(legacy) else None), (0.2 if np.isfinite(legacy) else 0.0)
    return {"m_per_x": _f(m), "method": meth, "confidence": _f(conf, 2), "accepted_estimators": accepted,
            "confidence_kind": "heuristic_support_not_calibrated_probability", "m_per_x_clip": _f(m_clip), "m_per_x_body": _f(body["m_per_x"]),
            "body_method": body["method"], "body_agreement": _f(body["agreement"], 3), "m_per_x_allez": _f(al["m_per_x"]), "allez_lag_s": al["lag_s"], "allez_reject": al.get("reject"),
            "allez_en_garde_rel": al.get("en_garde_rel"), "allez_hip_speed": al.get("hip_speed"),
            "m_per_x_height_legacy": _f(legacy), "m_per_x_group": _f(m_group), "group_kind": group_kind, "group_n": group_n, "group_mad_rel": group_mad,
            "per_side": {s: {k: (_f(v) if isinstance(v, float) else v) for k, v in body["per_side"][s].items()} for s in SIDES}, "aspect": aspect, "fps": fps}


# ----------------------------------------------------------------------------------------------- por torneo
def _robust(v: np.ndarray) -> tuple[float, float]:
    v = np.asarray(v, float); v = v[np.isfinite(v) & (v > 0)]
    if not len(v):
        return float("nan"), float("nan")
    lv = np.log(v); med = np.median(lv)
    mad = 1.4826 * np.median(np.abs(lv - med)) if len(v) > 1 else 0.0
    return float(np.exp(med)), float(mad)          # mad en log ~ dispersion relativa


def tournament_scales(index_csv, npz_dir, fie_heights=None, verbose: bool = False) -> pd.DataFrame:
    """Escala robusta por asalto (level='bout') y por torneo (level='tournament'). Columnas: level, key, n, n_fie, n_allez,
    m_per_x (mediana geometrica de las escalas por clip: body_fie/body_gender combinadas con allez), mad_rel, m_body, m_allez,
    zoom_flag (mad_rel > ZOOM_MAD_FLAG), m_height_legacy. Tambien devuelve las filas por clip en .attrs['clips']."""
    idx = pd.read_csv(index_csv); npz_dir = Path(npz_dir)
    rows = []
    for _, r in idx.iterrows():
        p = npz_dir / f"{r['clip_id']}.npz"
        if str(r.get("status")) not in ("ok", "cached") or not p.is_file():
            continue
        try:
            sc = clip_scale(D.load_sample(p), r.to_dict(), fie_heights)
        except Exception as e:
            if verbose:
                print("ERR", r["clip_id"], repr(e))
            continue
        rows.append({"clip_id": r["clip_id"], "tournament_id": r.get("tournament_id"), "bout_id": r.get("bout_id"), "m_per_x_clip": sc["m_per_x_clip"],
                     "m_per_x_body": sc["m_per_x_body"], "body_method": sc["body_method"], "m_per_x_allez": sc["m_per_x_allez"], "m_per_x_height_legacy": sc["m_per_x_height_legacy"]})
    c = pd.DataFrame(rows)
    out = []
    for level, col in (("bout", "bout_id"), ("tournament", "tournament_id")):
        if col not in c or not len(c):
            continue
        for key, g in c.dropna(subset=[col]).groupby(col):
            m, mad = _robust(g.m_per_x_clip.values)
            mb, _ = _robust(g.m_per_x_body.values); ma, _ = _robust(g.m_per_x_allez.values); mh, _ = _robust(g.m_per_x_height_legacy.values)
            out.append({"level": level, "key": key, "n": int(len(g)), "n_fie": int((g.body_method == "body_fie").sum()), "n_allez": int(g.m_per_x_allez.notna().sum()),
                        "m_per_x": m, "mad_rel": mad, "m_body": mb, "m_allez": ma, "m_height_legacy": mh, "zoom_flag": bool(mad > ZOOM_MAD_FLAG)})
    tab = pd.DataFrame(out)
    tab.attrs["clips"] = c
    return tab


# ----------------------------------------------------------------------------------------------- metros
def _smooth(x, k):
    k = int(max(1, k)) | 1
    if k <= 1 or len(x) < k:
        return x
    xf = pd.Series(x).interpolate(limit_direction="both").to_numpy()
    return np.convolve(np.pad(xf, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")


def to_meters(sample: dict, scale: dict | float) -> dict:
    """Trayectorias en unidades fisicas. Devuelve dict: t (T,) s respecto al tocado; x_m (T,2) posicion de la cadera en m
    (eje de la camara, + = derecha del arbitro, origen = punto medio inicial); v_m (T,2) m/s hacia el rival (+ = avanza);
    a_m (T,2) m/s^2; dist_m (T,); ank_sep_m (T,2) separacion entre tobillos (m); steps: por lado lista de frames de paso;
    cadence_hz por lado (pasos/s); m_per_x."""
    m = float(scale["m_per_x"]) if isinstance(scale, dict) else float(scale)
    poses, _l, _a, fps = D.prepare(sample)
    T = poses.shape[0]
    end = int(np.clip(T - 1 - round(0.3 * fps), 0, T - 1))
    hip = np.nanmean(poses[:, :, [L_HIP, R_HIP], 0], axis=2)                    # (T, 2) fraccion de W (pista)
    x0 = np.nanmean([np.nanmedian(hip[: max(1, int(GUARD_S * fps)), i]) for i in range(2)])
    x_m = (hip - x0) * m
    ks = int(round(0.17 * fps)) | 1                                              # ~5 frames a 30 fps
    v = np.zeros_like(x_m); a = np.zeros_like(x_m)
    for i, s in enumerate(SIDES):
        xs = _smooth(x_m[:, i], ks)
        v[:, i] = FACING[s] * np.gradient(xs, 1.0 / fps)
        a[:, i] = np.gradient(_smooth(v[:, i], ks), 1.0 / fps)
    dist_m = (hip[:, 1] - hip[:, 0]) * m
    # cadencia: picos de la separacion entre tobillos (cada paso abre y cierra la base)
    ank = poses[:, :, [L_ANK, R_ANK], :]
    sep = np.where((ank[..., 0, 2] >= CONF) & (ank[..., 1, 2] >= CONF), np.abs(ank[..., 0, 0] - ank[..., 1, 0]), np.nan) * m   # (T, 2)
    steps, cadence = {}, {}
    try:
        from scipy.signal import find_peaks
    except Exception:
        find_peaks = None
    for i, s in enumerate(SIDES):
        sp = _smooth(sep[:, i], 3)
        if find_peaks is not None and np.isfinite(sp).sum() > 5:
            pk, _ = find_peaks(np.nan_to_num(sp, nan=0.0), prominence=0.08, distance=max(2, int(0.2 * fps)))   # apertura >= 8 cm
            pk = [int(p) for p in pk if p <= end]
        else:
            pk = []
        steps[s] = pk
        dur = (end + 1) / fps
        cadence[s] = _f(len(pk) / dur, 3) if dur > 0 else None
    return {"t": ((np.arange(T) - end) / fps).astype(np.float32), "end": end, "fps": fps, "m_per_x": m, "x_m": x_m.astype(np.float32),
            "v_m": v.astype(np.float32), "a_m": a.astype(np.float32), "dist_m": dist_m.astype(np.float32), "ank_sep_m": sep.astype(np.float32),
            "steps": steps, "cadence_hz": cadence}


def displacement_metrics(sample: dict, scale: dict | float) -> dict:
    """Metricas fisicas planas (para CSV): por lado (prefijo L_/R_): path_m (recorrido total), net_m (neto hacia el rival),
    v_mean_ms, v_peak_fwd_ms, v_peak_back_ms, a_peak_ms2, n_steps, cadence_hz, frac_moving; pareja: dist_mean_m, dist_min_m,
    dist_max_m, dist_start_m, dist_touch_m, t_under_2m_s, t_under_3m_s, closing_speed_peak_ms; mas m_per_x, method, confidence."""
    M = to_meters(sample, scale)
    end, fps = M["end"], M["fps"]
    out = {"m_per_x": M["m_per_x"], "scale_method": scale.get("method") if isinstance(scale, dict) else "given",
           "scale_confidence": scale.get("confidence") if isinstance(scale, dict) else None}
    for i, s in enumerate(SIDES):
        x = _smooth(M["x_m"][: end + 1, i], 3); v = M["v_m"][: end + 1, i]; a = M["a_m"][: end + 1, i]
        dx = np.diff(x); dx = dx[np.isfinite(dx)]
        out[f"{s}_path_m"] = _f(np.abs(dx).sum(), 3)
        xs = np.nanmedian(x[: max(1, int(GUARD_S * fps))]); xe = x[end] if np.isfinite(x[end]) else np.nanmedian(x[max(0, end - 3): end + 1])
        out[f"{s}_net_m"] = _f(FACING[s] * (xe - xs), 3)
        out[f"{s}_v_mean_ms"] = _f(np.nanmean(np.abs(v)), 3); out[f"{s}_v_peak_fwd_ms"] = _f(np.nanmax(v), 3); out[f"{s}_v_peak_back_ms"] = _f(-np.nanmin(v), 3)
        out[f"{s}_a_peak_ms2"] = _f(np.nanmax(np.abs(a)), 3); out[f"{s}_frac_moving"] = _f(np.nanmean(np.abs(v) > 0.4), 3)
        out[f"{s}_n_steps"] = len(M["steps"][s]); out[f"{s}_cadence_hz"] = M["cadence_hz"][s]
    d = M["dist_m"][: end + 1]
    out.update({"dist_mean_m": _f(np.nanmean(d), 3), "dist_min_m": _f(np.nanmin(d), 3), "dist_max_m": _f(np.nanmax(d), 3),
                "dist_start_m": _f(np.nanmedian(d[: max(1, int(GUARD_S * fps))]), 3), "dist_touch_m": _f(d[end] if np.isfinite(d[end]) else np.nanmedian(d[max(0, end - 3):]), 3),
                "t_under_2m_s": _f(np.nansum(d < 2.0) / fps, 3), "t_under_3m_s": _f(np.nansum(d < 3.0) / fps, 3),
                "closing_speed_peak_ms": _f(np.nanmax(-np.gradient(_smooth(d, 5), 1.0 / fps)), 3)})
    return out
