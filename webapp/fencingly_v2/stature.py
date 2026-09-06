"""stature.py - Estatura y antropometria EN METROS invirtiendo la escala metrica de calibration.py.

calibration.body_scale va estatura -> escala; aqui vamos escala -> estatura:

    m_per_x = estatura * R_ALL / seg_sum * aspect          (calibration.body_scale)
    estatura = seg_sum * m_per_x / (aspect * R_ALL)        (stature.stature_from_segments)

seg_sum es la suma de segmentos RIGIDOS (hombro-cadera + femur + tibia, R_ALL = 0.779 de la estatura) en fraccion de
la ALTURA de la imagen -- calibration._seg_len multiplica el delta x por aspect = W/H y la y ya esta en fraccion de H,
asi que la longitud es isotropa en unidades de H --, mientras que m_per_x son metros por fraccion de la ANCHURA; por
eso hay que dividir por aspect. Verificado por round-trip contra body_scale en tests/test_stature.py.

CIRCULARIDAD (lo unico que decide si el numero significa algo):
  * escala 'body_fie' / 'body_gender': la escala YA se fijo con una estatura supuesta, y la inversion devuelve
    EXACTAMENTE esa estatura. No es una medida del tirador: no se publica ESTATURA (solo circular_check). Pierna y
    torso si se publican, porque ahi la proporcion del segmento esta medida y solo el tamano global es condicional.
  * escala 'allez' (calibration.allez_scale): la ventana empieza con el reloj, las caderas estan en las lineas de
    guardia y su separacion es ALLEZ_HIP_M = 5.0 m. Es geometria de pista, NO usa ninguna altura -> si se publica.
  * escala 'group_allez': mediana robusta (en log) de las escalas allez del mismo asalto/torneo (misma camara).
    Sigue siendo libre de altura y multiplica la cobertura, porque solo una parte de los clips empieza en 'allez'.
Las estimaciones libres de altura llevan reference_ids = (PISTE_REFERENCE_ID,) y por tanto PUEDEN compararse contra
una referencia externa (Volpi, Borel) con calibration_reference.compare_reference. Las condicionadas por altura
llevan el id de la referencia de altura usada y compare_reference las rechaza
('reference_reused_for_calibration_not_validation'). Esa distincion es el motivo de este modulo.

Incertidumbre: dispersion entre clips (MAD en log de robust_positive) + sensibilidad a supuestos medida por barrido
sintetico (R_ALL interindividual, +-8 % de ALLEZ_HIP_M, escorzo fuera de plano, ruido de pose). Nunca un intervalo de
confianza: los frames de un clip y los clips de un asalto estan correlacionados, no son replicas independientes.

Constantes: R_ALL y ALLEZ_HIP_M son valores de literatura / medidos a ojo, pero se leen de un artefacto OPCIONAL
(data/stature_calibration.json, schema 'fencingly.stature-calibration.v1', o la ruta de FENCINGLY_STATURE_CALIBRATION)
con constantes ajustadas empiricamente contra alturas publicadas por la FIE y su error retenido (K-fold agrupado POR
ATLETA). Si el artefacto no esta, o no valida, se usan los valores de literatura y se anota el motivo. Un error
retenido si es exactitud medida; la envolvente de supuestos no lo es.

Nota de cobertura: la FIE publica altura para ~13 % de los atletas (26/200 en una pagina real de ranking), asi que
para la gran mayoria la estatura estimada aqui es la unica que la aplicacion puede mostrar.

API
    a = clip_anthropometry(sample, row)                    # por clip: {'L': {...}, 'R': {...}, 'scale': {...}}
    attach_anthropometry(rows, sample, row)                # anade columnas an_* a las filas de coach_panel._one_clip
    est = fencer_anthropometrics(records)                  # agrega por tirador -> Estimate por magnitud + cobertura
    cmp = reference_comparison(est['stature_m'], ref)      # validacion independiente vs. reutilizacion circular
    tab = height_free_scales(index_csv, npz_dir)           # escala allez robusta por asalto / torneo (para Colab)
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import calibration as CAL
from .calibration_reference import Estimate, compare_reference, robust_positive

SIDES = CAL.SIDES
SOURCE_VERSION = "stature_v1"
PISTE_REFERENCE_ID = "piste_geometry:fie_guard_lines_allez_hip_5m"
GENDER_PRIOR_ID = "assumed_stature:calibration.HEIGHT_M_gender_mean"
FIE_PRIOR_ID = "assumed_stature:fie_declared_height"
CLIP_ALLEZ = "allez_piste_geometry"
GROUP_ALLEZ = "group_allez_piste_geometry"
HEIGHT_FREE_SOURCES = (CLIP_ALLEZ, GROUP_ALLEZ)
STATURE_RANGE_M = (1.40, 2.20)              # rango fisiologico explicito; rechazar 3.4 m no es sobreafirmar nada
MIN_SEG_FRAMES = 5                          # frames con cadena rigida completa para aceptar seg_sum de un clip
MIN_CLIPS = 3                               # min_n de robust_positive: por debajo no se publica valor

# Sensibilidad a supuestos MEDIDA (tools/stature_accuracy_report.py --sensitivity, poses sinteticas de estatura
# conocida). Factores multiplicativos sobre la estatura estimada; se combinan como cotas independientes (envolvente
# deliberadamente conservadora), NUNCA como una desviacion tipica.
SENSITIVITY = {          # valores de literatura; el artefacto de calibracion puede sustituir cualquier termino
    # R_ALL = 0.779; variacion interindividual de las fracciones de Drillis & Contini (mismas cotas que
    # calibration_reference.anthropometric_scale): 0.70-0.86 -> estatura x 0.779/R_ALL
    "r_all_interindividual": {"assumption": "R_ALL", "range": [0.70, 0.86], "factor": [0.906, 1.113]},
    # +-8 % sistematico de ALLEZ_HIP_M (cabecera de calibration.py); solo aplica a escalas libres de altura
    "allez_hip_m_systematic": {"assumption": "ALLEZ_HIP_M", "range": [4.60, 5.40], "factor": [0.920, 1.080]},
    # escorzo fuera de plano: camara fuera del plano sagital (yaw <= 30 deg) y elevada (<= 15 deg) -> -4.5 %; el
    # percentil 75 temporal de femur/tibia lo compensa en parte, el sesgo residual es siempre NEGATIVO
    "out_of_plane_foreshortening": {"assumption": "yaw<=30deg_and_elevation<=15deg", "range": [0.0, 30.0], "factor": [0.955, 1.000]},
    # ruido de keypoints: el percentil 75 temporal es un estadistico de orden y sesga al ALZA (+0.6 % a sigma = 2 px,
    # +1.3 % a sigma = 4 px sobre 1920x1080)
    "pose_noise_p75_bias": {"assumption": "keypoint_sigma<=4px", "range": [0.0, 4.0], "factor": [1.000, 1.013]},
}
_HEIGHT_FREE_TERMS = ("r_all_interindividual", "allez_hip_m_systematic", "out_of_plane_foreshortening", "pose_noise_p75_bias")

# ------------------------------------------------------------------------ constantes: literatura o ajuste empirico
# R_ALL y ALLEZ_HIP_M son valores de literatura / medidos a ojo. Si existe un artefacto de calibracion ajustado
# empiricamente (alturas publicadas por la FIE, K-fold agrupado POR ATLETA) se usan sus constantes y su error
# retenido en lugar de la envolvente de supuestos. El artefacto es OPCIONAL: sin el, todo sigue como antes.
CALIBRATION_SCHEMA = "fencingly.stature-calibration.v1"
CALIBRATION_ENV = "FENCINGLY_STATURE_CALIBRATION"
CALIBRATION_PATH = Path(__file__).resolve().parents[1] / "data" / "stature_calibration.json"
LITERATURE = {"r_all": CAL.R_ALL, "allez_hip_m": CAL.ALLEZ_HIP_M,
              "source": "drillis_contini_fractions_and_fie_guard_line_geometry", "status": "literature_default",
              "fitted": False, "validation": None, "sensitivity": None}
_CALIBRATION_CACHE: dict = {}


def calibration_path() -> Path:
    override = os.environ.get(CALIBRATION_ENV)
    return Path(override) if override else CALIBRATION_PATH


def calibration_constants(path=None) -> dict:
    """Constantes efectivas. Lee el artefacto de calibracion si existe; si no, devuelve los valores de literatura.

    Contrato del artefacto (JSON, schema 'fencingly.stature-calibration.v1'):
        {"schema": ..., "fit": {"r_all": 0.771, "allez_hip_m": 5.12},
         "sensitivity": {"<termino>": {"range": [lo, hi], "factor": [lo, hi]}, ...},        # opcional
         "validation": {"reference": "fie_published_height", "n_athletes": .., "n_clips": ..,
                        "grouping": "grouped_k_fold_by_athlete", "folds": .., "held_out_mae_m": ..,
                        "held_out_median_abs_error_m": .., "held_out_bias_m": ..,
                        "independently_verified": true, "reference_ids": [...]},            # opcional
         "provenance": {...}}                                                                # opcional
    Un artefacto ilegible o fuera de rango NO se aplica en silencio: se ignora y se anota el motivo."""
    target = Path(path) if path else calibration_path()
    try:
        stamp = (str(target), target.stat().st_mtime_ns, target.stat().st_size)
    except OSError:
        return {**LITERATURE, "path": str(target), "present": False}
    if _CALIBRATION_CACHE.get("stamp") == stamp:
        return dict(_CALIBRATION_CACHE["value"])
    result = {**LITERATURE, "path": str(target), "present": True}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema") != CALIBRATION_SCHEMA:
            raise ValueError("unsupported_calibration_schema")
        fit = data.get("fit") or {}
        r_all = _positive(fit.get("r_all")) or CAL.R_ALL
        hip = _positive(fit.get("allez_hip_m")) or CAL.ALLEZ_HIP_M
        if not 0.60 <= r_all <= 0.95 or not 3.0 <= hip <= 7.0:
            raise ValueError("calibration_constants_out_of_plausible_range")
        sensitivity = data.get("sensitivity") if isinstance(data.get("sensitivity"), dict) else None
        validation = data.get("validation") if isinstance(data.get("validation"), dict) else None
        result.update(r_all=r_all, allez_hip_m=hip, fitted=True, sensitivity=sensitivity, validation=validation,
                      status="empirically_fitted", source=str((data.get("provenance") or {}).get("source") or "stature_calibration_artifact"),
                      fitted_utc=data.get("fitted_utc"), provenance=data.get("provenance"))
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        result.update(status="literature_default_calibration_artifact_ignored", ignored_reason=repr(exc)[:200])
    _CALIBRATION_CACHE.update(stamp=stamp, value=result)
    return dict(result)


# ----------------------------------------------------------------------------------------------- algebra
def metres_per_height_fraction(m_per_x, aspect):
    """Metros por unidad de fraccion de la ALTURA de la imagen. m_per_x es por fraccion de ANCHURA: dividir por W/H."""
    m, a = _positive(m_per_x), _positive(aspect)
    return None if (m is None or a is None) else m / a


def stature_from_segments(seg_sum, aspect, m_per_x, r_all: float | None = None):
    """Inversa exacta de calibration.body_scale. seg_sum en fraccion de H, m_per_x en m por fraccion de W.

    r_all por defecto: la constante efectiva (ajuste empirico si hay artefacto, si no Drillis & Contini)."""
    r_all = calibration_constants()["r_all"] if r_all is None else r_all
    per_h = metres_per_height_fraction(m_per_x, aspect)
    s = _positive(seg_sum)
    return None if (per_h is None or s is None or not r_all > 0) else s * per_h / r_all


def length_metres(value_height_fraction, aspect, m_per_x):
    """Longitud isotropa en fraccion de H -> metros (misma conversion que la estatura, sin dividir por R_ALL)."""
    per_h = metres_per_height_fraction(m_per_x, aspect)
    v = _finite(value_height_fraction)
    return None if (per_h is None or v is None) else v * per_h


def _finite(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _positive(value):
    v = _finite(value)
    return v if (v is not None and v > 0) else None


def _round(value, nd=4):
    v = _finite(value)
    return None if v is None else round(v, nd)


def _get(row, key, default=None):
    if row is None:
        return default
    value = row.get(key, default) if hasattr(row, "get") else getattr(row, key, default)
    return default if isinstance(value, float) and math.isnan(value) else value


# ----------------------------------------------------------------------------------------------- escala libre de altura
def height_free_scale(scale: dict, row=None, group_allez=None) -> dict:
    """Escala geometrica sin altura del clip. Prioridad: allez propio -> allez agregado del asalto -> del torneo.

    group_allez: mapping clave (bout_id / tournament_id) -> m_per_x allez robusta (height_free_scales). No se mezcla
    con las escalas 'body': una media ponderada con un estimador que ya usa una estatura supuesta deja de ser libre
    de altura. calibration.allez_scale usa ALLEZ_HIP_M de literatura; si hay un ALLEZ_HIP_M ajustado, la escala se
    reescala proporcionalmente (es lineal en esa distancia) sin tocar calibration.py."""
    factor = calibration_constants()["allez_hip_m"] / CAL.ALLEZ_HIP_M
    own = _positive(scale.get("m_per_x_allez"))
    if own is not None:
        return {"m_per_x": own * factor, "source": CLIP_ALLEZ, "group_key": None, "group_kind": None}
    if isinstance(group_allez, dict):
        for key_col, kind in (("bout_id", "bout"), ("tournament_id", "tournament")):
            key = _get(row, key_col)
            value = _positive(group_allez.get(key)) if key is not None else None
            if value is not None:
                return {"m_per_x": value * factor, "source": GROUP_ALLEZ, "group_key": str(key), "group_kind": kind}
    return {"m_per_x": None, "source": None, "group_key": None, "group_kind": None}


def conditioned_scale(scale: dict, height_reference_ids=None) -> dict:
    """Escala del clip cuando no hay ninguna libre de altura: util para METROS de desplazamientos (condicionales),
    nunca para publicar una estatura (seria la estatura supuesta devuelta tal cual)."""
    method = scale.get("method") or scale.get("body_method")
    per_side = scale.get("per_side") or {}
    ids = []
    for s in SIDES:
        src = (per_side.get(s) or {}).get("height_src")
        if src == "fie":
            # La estatura declarada que fijo la escala ENTRA en el linaje: si viene de la misma observacion con la que
            # luego se quiere validar, compare_reference debe rechazarla como reutilizacion, no aceptarla como acierto.
            ids.append(str((height_reference_ids or {}).get(s) or FIE_PRIOR_ID))
        elif src:
            ids.append(GENDER_PRIOR_ID)
    prior_ids = tuple(dict.fromkeys(ids)) or (GENDER_PRIOR_ID,)
    return {"m_per_x": _positive(scale.get("m_per_x")), "source": method or "unavailable", "prior_ids": prior_ids}


def height_free_scales(index_csv, npz_dir, *, fie_heights=None, verbose: bool = False) -> pd.DataFrame:
    """Escala allez robusta por asalto y por torneo (columnas level, key, n_allez, n_clips, m_per_x, mad_rel).

    Solo agrega el estimador allez: es la unica escala del corpus que no depende de ninguna estatura supuesta."""
    tab = CAL.tournament_scales(index_csv, npz_dir, fie_heights=fie_heights, verbose=verbose)
    clips = tab.attrs.get("clips", pd.DataFrame())
    rows = []
    for level, col in (("bout", "bout_id"), ("tournament", "tournament_id")):
        if col not in clips or not len(clips):
            continue
        for key, group in clips.dropna(subset=[col]).groupby(col):
            values = pd.to_numeric(group.get("m_per_x_allez"), errors="coerce").to_numpy(float)
            median, mad = CAL._robust(values)
            rows.append({"level": level, "key": key, "n_clips": int(len(group)),
                         "n_allez": int(np.isfinite(values).sum()), "m_per_x": median, "mad_rel": mad,
                         "source": GROUP_ALLEZ, "height_free": True})
    out = pd.DataFrame(rows, columns=["level", "key", "n_clips", "n_allez", "m_per_x", "mad_rel", "source", "height_free"])
    out.attrs["clips"] = clips
    return out


def group_allez_map(table: pd.DataFrame, *, min_allez: int = 2, max_mad_rel: float = CAL.ZOOM_MAD_FLAG) -> dict:
    """height_free_scales -> {clave: m_per_x} con soporte suficiente y sin bandera de zoom variable."""
    out = {}
    if table is None or not len(table):
        return out
    for level in ("tournament", "bout"):                       # el asalto (misma camara) pisa al torneo
        for _, r in table[table.level.eq(level)].iterrows():
            mad = _finite(r.get("mad_rel"))
            if int(r.get("n_allez", 0)) >= min_allez and _positive(r.get("m_per_x")) and (mad is None or mad <= max_mad_rel):
                out[r["key"]] = float(r["m_per_x"])
    return out


# ----------------------------------------------------------------------------------------------- por clip
def clip_anthropometry(sample: dict, row=None, *, scale: dict | None = None, group_allez=None,
                       fie_heights=None, tournament_scale=None, height_reference_ids=None) -> dict:
    """Antropometria en metros de los dos tiradores de un clip.

    Devuelve {'L': lado, 'R': lado, 'scale': {...}}, mas m_per_y para convertir a metros lo que los modulos entregan
    normalizado por pierna o torso.

    stature_m solo se rellena con escala libre de altura: invertir una escala fijada con una estatura supuesta
    devuelve EXACTAMENTE esa estatura (tautologia) y se guarda aparte como circular_stature_m.
    leg_length_m / torso_length_m si se rellenan con cualquier escala: ahi la PROPORCION del segmento respecto a la
    cadena rigida esta medida de verdad y solo el tamano global es condicional, igual que cualquier otra distancia en
    metros de la aplicacion. Su procedencia viaja en scale_source / height_free / reference_ids."""
    sc = scale if scale is not None else CAL.clip_scale(sample, row, fie_heights, tournament_scale)
    aspect = _positive(sc.get("aspect")) or 16.0 / 9.0
    free = height_free_scale(sc, row, group_allez)
    cond = conditioned_scale(sc, height_reference_ids)
    used = free["m_per_x"] if free["m_per_x"] is not None else cond["m_per_x"]
    height_free = free["m_per_x"] is not None
    source = free["source"] if height_free else cond["source"]
    out = {"scale": {"m_per_x": _round(used, 5), "m_per_y": _round(metres_per_height_fraction(used, aspect), 5),
                     "aspect": _round(aspect, 5), "source": source, "height_free": height_free,
                     "m_per_x_allez": _round(free["m_per_x"] if free["source"] == CLIP_ALLEZ else sc.get("m_per_x_allez"), 5),
                     "m_per_x_conditioned": _round(cond["m_per_x"], 5), "conditioned_method": cond["source"],
                     "group_key": free["group_key"], "group_kind": free["group_kind"],
                     "allez_lag_s": _finite(sc.get("allez_lag_s")), "clip_method": sc.get("method"),
                     "clip_confidence": _finite(sc.get("confidence")),
                     "constants": {k: calibration_constants()[k] for k in ("r_all", "allez_hip_m", "status", "fitted")},
                     "reference_ids": (PISTE_REFERENCE_ID,) if height_free else cond["prior_ids"]}}
    for s in SIDES:
        seg = (sc.get("per_side") or {}).get(s) or {}
        n_ok = int(_finite(seg.get("n_ok")) or 0)
        seg_sum, femur, tibia, torso = (seg.get("seg_sum"), seg.get("femur"), seg.get("tibia"), seg.get("torso"))
        leg_sum = None if (_positive(femur) is None or _positive(tibia) is None) else float(femur) + float(tibia)
        enough = n_ok >= MIN_SEG_FRAMES and _positive(seg_sum) is not None
        stature = stature_from_segments(seg_sum, aspect, used) if enough else None
        plausible = stature is not None and STATURE_RANGE_M[0] <= stature <= STATURE_RANGE_M[1]
        item = {"side": s, "seg_sum_h": _round(seg_sum), "seg_frames": n_ok,
                "seg_valid_frac": _round(n_ok / max(1, len(sample.get("poses", ()))), 3),
                "height_free": height_free, "scale_source": source,
                "m_per_y": out["scale"]["m_per_y"], "m_per_x": out["scale"]["m_per_x"], "aspect": out["scale"]["aspect"],
                "stature_m": None, "leg_length_m": None, "torso_length_m": None,
                "circular_stature_m": None, "implausible": bool(stature is not None and not plausible),
                "reference_ids": out["scale"]["reference_ids"]}
        if enough and plausible:
            item.update(leg_length_m=_round(length_metres(leg_sum, aspect, used), 3),
                        torso_length_m=_round(length_metres(torso, aspect, used), 3))
            if height_free:
                item["stature_m"] = _round(stature, 3)
            else:
                # Diagnostico: reproduce la estatura supuesta que fijo la escala. No es una medida del tirador.
                item["circular_stature_m"] = _round(stature, 3)
        out[s] = item
    return out


def anthropometry_columns(item: dict, scale: dict) -> dict:
    """Un lado de clip_anthropometry -> columnas planas an_* (numericas o texto corto) para las filas de medidas."""
    return {"an_stature_m": item["stature_m"], "an_leg_length_m": item["leg_length_m"],
            "an_torso_length_m": item["torso_length_m"], "an_circular_stature_m": item["circular_stature_m"],
            "an_m_per_y": item["m_per_y"], "an_m_per_x": item["m_per_x"], "an_aspect": item["aspect"],
            "an_seg_sum_h": item["seg_sum_h"], "an_seg_frames": item["seg_frames"], "an_valid_frac": item["seg_valid_frac"],
            "an_scale_source": item["scale_source"], "an_scale_height_free": bool(item["height_free"]),
            "an_scale_group_key": scale["group_key"], "an_scale_group_kind": scale["group_kind"],
            "an_allez_lag_s": scale["allez_lag_s"], "an_clip_scale_method": scale["clip_method"],
            "an_implausible": bool(item["implausible"]),
            "an_calibration_status": scale["constants"]["status"], "an_r_all": scale["constants"]["r_all"],
            "an_allez_hip_m": scale["constants"]["allez_hip_m"],
            "an_reference_ids": "|".join(item["reference_ids"]), "an_source_version": SOURCE_VERSION}


def attach_anthropometry(rows, sample: dict, row=None, **kwargs) -> list:
    """Anade in situ las columnas an_* (y err_an) a las filas L/R de coach_panel._one_clip. Nunca lanza."""
    try:
        data = clip_anthropometry(sample, row, **kwargs)
    except Exception as exc:                                                        # noqa: BLE001
        for item in rows:
            item.update({"err_an": repr(exc)[:200], "an_source_version": SOURCE_VERSION})
        return rows
    for item in rows:
        side = item.get("side")
        if side in data:
            item.update(anthropometry_columns(data[side], data["scale"]))
        item["err_an"] = None
    return rows


# ----------------------------------------------------------------------------------------------- agregacion por tirador
def sensitivity_terms(height_free: bool) -> dict:
    """Terminos de sensibilidad efectivos: los de literatura, sustituidos por los del ajuste empirico si existen."""
    fitted = calibration_constants().get("sensitivity") or {}
    terms = {}
    for key in _HEIGHT_FREE_TERMS:
        if not height_free and key == "allez_hip_m_systematic":
            continue
        term = dict(SENSITIVITY[key])
        override = fitted.get(key)
        if isinstance(override, dict) and isinstance(override.get("factor"), (list, tuple)) and len(override["factor"]) == 2:
            term.update({k: v for k, v in override.items() if k in ("range", "factor")}, fitted=True)
        terms[key] = term
    return terms


def assumption_sensitivity(value, *, height_free: bool) -> dict:
    """Sensibilidad multiplicativa a los supuestos dominantes (medida, no ajustada). No es un intervalo de confianza.

    Si el artefacto de calibracion trae un error retenido (K-fold agrupado por atleta contra alturas publicadas por
    la FIE), se adjunta como 'held_out_validation': ESO si es exactitud medida, a diferencia de esta envolvente."""
    constants = calibration_constants()
    terms = sensitivity_terms(height_free)
    low = float(np.prod([t["factor"][0] for t in terms.values()])) if terms else 1.0
    high = float(np.prod([t["factor"][1] for t in terms.values()])) if terms else 1.0
    v = _positive(value)
    validation = constants.get("validation") if constants.get("fitted") else None
    return {"terms": terms, "combined_factor": [round(low, 4), round(high, 4)],
            "bounds": None if v is None else [round(v * low, 3), round(v * high, 3)],
            "combination": "independent_worst_case_product_deliberately_conservative",
            "constants": {"r_all": constants["r_all"], "allez_hip_m": constants["allez_hip_m"],
                          "status": constants["status"], "fitted": bool(constants.get("fitted"))},
            "held_out_validation": validation,
            "omitted": ["camera_lens_distortion", "pose_detector_systematic_bias", "shoe_and_posture", "athlete_identity"]}


def aggregate(values, *, unit, source, reference_ids, height_free, denominator=None, min_n=MIN_CLIPS) -> Estimate:
    """robust_positive sobre los valores por clip + linaje de referencias + sensibilidad a supuestos.

    Los clips de un asalto comparten camara y tirador: NO son replicas independientes. Por eso la incertidumbre se
    reporta como dispersion entre clips y sensibilidad, jamas como un intervalo de confianza."""
    array = np.asarray([_finite(v) for v in values], dtype=float) if len(values) else np.zeros(0)
    estimate, _ = robust_positive(array, unit=unit, source=source, min_n=min_n)
    sensitivity = assumption_sensitivity(estimate.value, height_free=height_free)
    uncertainty = {**estimate.uncertainty, "kind": "between_clip_dispersion_and_assumption_sensitivity_not_CI",
                   "between_clip_log_mad": estimate.uncertainty.get("log_mad"),
                   "replicates": "clips_of_one_fencer_share_camera_and_subject_not_independent",
                   "assumption_sensitivity": sensitivity, "bounds": sensitivity["bounds"]}
    status = estimate.status
    if estimate.value is not None:
        status = "conditional_height_free_piste_geometry" if height_free else "conditional_on_assumed_stature"
    return replace(estimate, status=status, uncertainty=uncertainty, reference_ids=tuple(reference_ids),
                   denominator=int(denominator) if denominator else estimate.denominator)


def fencer_anthropometrics(records, *, denominator=None) -> dict:
    """Agrega los clips de UN tirador (dicts con an_*/claves de clip_anthropometry) en Estimates por magnitud.

    ESTATURA: solo clips con escala libre de altura; los demas devolverian la estatura supuesta (circular_check).
    PIERNA / TORSO: todos los clips con valor, porque la proporcion del segmento si esta medida; su linaje de
    referencias es la union del de los clips que contribuyen, asi que una estimacion que mezcle escalas condicionadas
    por una altura declarada no podra validarse contra esa misma altura."""
    items = [r for r in records if isinstance(r, dict)]
    key = lambda r, name: r.get(name, r.get("an_" + name))                                              # noqa: E731
    free = [r for r in items if bool(key(r, "scale_height_free") or r.get("height_free"))]
    total = int(denominator or len(items)) or 1
    sources = sorted({str(key(r, "scale_source")) for r in free if key(r, "scale_source")})
    source = "+".join(sources) if sources else "no_height_free_scale"
    out = {"stature_m": aggregate([_finite(key(r, "stature_m")) for r in free], unit="m", source=source,
                                  reference_ids=(PISTE_REFERENCE_ID,) if free else (), height_free=bool(free),
                                  denominator=total)}
    for name in ("leg_length_m", "torso_length_m"):
        contributing = [r for r in items if _finite(key(r, name)) is not None]
        all_free = bool(contributing) and all(r in free for r in contributing)
        lineage = ((PISTE_REFERENCE_ID,) if all_free else
                   tuple(dict.fromkeys(i for r in contributing for i in _reference_ids(key(r, "reference_ids")))))
        mixed = sorted({str(key(r, "scale_source")) for r in contributing if key(r, "scale_source")})
        out[name] = aggregate([_finite(key(r, name)) for r in contributing], unit="m",
                              source="+".join(mixed) if mixed else "no_scale", reference_ids=lineage,
                              height_free=all_free, denominator=total)
    conditioned = [r for r in items if r not in free]
    circular = [_finite(key(r, "circular_stature_m")) for r in conditioned]
    prior_ids = tuple(dict.fromkeys(i for r in conditioned for i in _reference_ids(key(r, "reference_ids"))))
    out["coverage"] = {"clips": len(items), "clips_height_free": len(free),
                       "fraction_height_free": round(len(free) / total, 4) if total else 0.0,
                       "scale_sources": sources, "denominator": total,
                       "clips_implausible": sum(1 for r in free if r.get("an_implausible") or r.get("implausible"))}
    # El estimador circular se agrega con el MISMO Estimate y con el linaje del prior de altura, para que
    # compare_reference lo rechace por reutilizacion en lugar de dejarlo pasar como una comprobacion exitosa.
    out["circular_estimate"] = aggregate(circular, unit="m", source="inverted_stature_conditioned_scale",
                                         reference_ids=prior_ids, height_free=False, denominator=total, min_n=1)
    out["circular_check"] = {**out["circular_estimate"].as_dict(),
                             "meaning": "reproduces_the_assumed_stature_not_a_measurement",
                             "note": "Median stature recovered from a body_fie/body_gender scale. That scale was fixed "
                                     "with an assumed stature, so this is that assumption times the side's share of the "
                                     "clip's combined rigid chain, not a measurement. Reported only to keep the "
                                     "circularity visible and auditable."}
    return out


def _reference_ids(value) -> tuple:
    if isinstance(value, (list, tuple)):
        return tuple(str(v) for v in value if v)
    if isinstance(value, str) and value.strip():
        return tuple(part for part in value.split("|") if part)
    return ()


def reference_comparison(estimate: Estimate, reference) -> dict | None:
    """compare_reference contra una altura de referencia declarada (reference_heights.json).

    Devuelve el veredicto tal cual lo emite calibration_reference: 'independent_reference_comparison' solo si la
    referencia esta verificada independientemente Y no forma parte del linaje de calibracion del estimador."""
    if not isinstance(reference, dict) or not isinstance(estimate, Estimate):
        return None
    value = _positive(reference.get("height_m"))
    name = reference.get("name")
    if value is None or not name:
        return None
    result = compare_reference(estimate, value, reference_id=f"reference_heights:{name}", unit="m",
                              independently_verified=bool(reference.get("independently_verified_here")))
    ratio = None if estimate.value is None else round(estimate.value / value, 4)
    return {**result, "reference_value": value, "reference_name": str(name),
            "reference_source_kind": reference.get("source_kind"), "ratio": ratio,
            "interpretation": "A single unverified user-supplied height is not a validation sample; with n = 1 "
                              "reference no accuracy, bias or dispersion of the estimator is established."}
