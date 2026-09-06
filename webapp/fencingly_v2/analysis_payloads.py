"""Pure, evidence-preserving payloads for the native web UI and PDF consumers.

Callers own loading, cache validation, URL resolution and persistence. No builder
loads a file, requests a video, trains a model, or modifies its input. The public
schemas are defined in audits/20260905_deep/contracts.json. References are
intentionally null: a supplied collection of clips is not a validated population.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from datetime import date, datetime
import importlib
import math
from pathlib import Path
import warnings as _warnings

import numpy as np
import pandas as pd

from . import bout_formats as BF, fencer_stats as FS
from .psychology import SCOPE_COLUMNS, reporting_manifest, scope_frame

SOURCE_VERSION = "analysis_payloads_v1"
PROFILE_MIN_UNIQUE_CLIPS = 30
LANGUAGE = {"web_default": "en", "web_options": ["en", "es"], "pdf_default": "es"}
GROUP_LABELS = {
    "anthropometry": {"en": "Body (estimated metres)", "es": "Cuerpo (metros estimados)"},
    "footwork": {"en": "Footwork", "es": "Pies"},
    "hand": {"en": "Hand and arm", "es": "Mano y brazo"},
    "distance": {"en": "Distance", "es": "Distancia"},
    "speed": {"en": "Speed and timing", "es": "Velocidad y tiempos"},
}
"""Metres/degrees are shown first inside each group: a coach reads physical units. The dimensionless body-unit
variants stay available because they are scale-free and therefore more robust, not because they are interpretable.
METRE_CONVERSIONS maps a derived metre column to (body-unit column, its normalising length column, factor):
value_in_leg_lengths * fw_leg_len_img (fraction of image height) * an_m_per_y (metres per that unit) = metres."""
METRIC_UNITS = ("m", "m/s")
BODY_UNITS = ("leg_length", "leg_length/s", "torso_length", "torso_length/s")
METRE_CONVERSIONS = {
    "fw_g_stance_width_m": ("fw_g_stance_width", "fw_leg_len_img", 1.0),
    "fw_g_hip_height_m": ("fw_g_hip_height", "fw_leg_len_img", 1.0),
    "fw_g_bounce_m": ("fw_g_bounce", "fw_leg_len_img", 1.0),
    "fw_step_len_fwd_m": ("fw_step_len_fwd", "fw_leg_len_img", 1.0),
    "fw_lunge_len_m_est": ("fw_lunge_len", "fw_leg_len_img", 1.0),
    "fw_lunge_v_foot_ms": ("fw_lunge_v_foot", "fw_leg_len_img", 1.0),
}
COCO_LINKS = [[15, 13], [13, 11], [16, 14], [14, 12], [11, 12], [5, 11], [6, 12],
              [5, 6], [5, 7], [6, 8], [7, 9], [8, 10], [1, 2], [0, 1], [0, 2],
              [1, 3], [2, 4], [3, 5], [4, 6]]
COCO_KEYPOINTS = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
                  "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
                  "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]


def localized(en, es):
    return {"en": en, "es": es}


def json_safe(value):
    """Return JSON primitives recursively; missing/nonfinite numbers become null.

    Shared by web/PDF adapters. Unsupported objects fail rather than silently
    being serialized to a misleading measurement or implementation repr.
    """
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (date, datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported JSON payload type: {type(value).__name__}")


def _number(value):
    if isinstance(value, (bool, np.bool_)) or value is pd.NA:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _text(value):
    if not BF.present(value):
        return None
    return str(value).strip()


def _frame(value):
    return value.copy(deep=True) if isinstance(value, pd.DataFrame) else pd.DataFrame([] if value is None else value)


def _warning(code, en, es):
    return {"code": code, "message": localized(en, es)}


def _provenance(extra=None, **fields):
    result = {"kind": "retrospective", "source_version": SOURCE_VERSION, "generated_at": None,
              "cache_validation": "delegated_to_caller", **(extra or {}), **fields}
    return result


def _spec(key, group, column, unit, kind, en, es, den, des):
    """primary: physical unit shown first; scale_dependency: what an unverified metric scale would move."""
    return {"key": key, "group": group, "column": column, "unit": unit, "aggregation": kind,
            "label": localized(en, es), "definition": localized(den, des), "source": "pose_estimate",
            "primary": unit not in BODY_UNITS,
            "scale_dependency": ("metric_scale_estimate" if unit in METRIC_UNITS else
                                 "body_unit_normalisation_scale_free" if unit in BODY_UNITS else "scale_free")}


_METRICS = [
    _spec("an_stature_m", "anthropometry", "an_stature_m", "m", "median", "Estimated stature", "Estatura estimada", "Estimated standing stature in metres, recovered from the rigid shoulder-hip-knee-ankle chain and a height-free piste-geometry scale (hips on the guard lines at 'allez'). An estimate, not a measured height, and unavailable when no clip supports a height-free scale.", "Estatura estimada en metros, recuperada de la cadena rígida hombro-cadera-rodilla-tobillo y de una escala geométrica de pista libre de altura (caderas en las líneas de guardia al 'allez'). Es una estimación, no una altura medida, y no está disponible si ningún clip soporta una escala libre de altura."),
    _spec("an_leg_length_m", "anthropometry", "an_leg_length_m", "m", "median", "Estimated leg length", "Longitud de pierna estimada", "Estimated hip-knee-ankle length in metres: the measured share of the rigid body chain scaled by the clip metric scale. A projected 2D chain, not a tape measurement, and conditional on an assumed stature where no height-free scale exists.", "Longitud estimada cadera-rodilla-tobillo en metros: la proporción medida de la cadena rígida corporal escalada con la escala métrica del clip. Cadena 2D proyectada, no una medida con cinta, y condicionada a una estatura supuesta si no hay escala libre de altura."),
    _spec("an_torso_length_m", "anthropometry", "an_torso_length_m", "m", "median", "Estimated torso length", "Longitud de torso estimada", "Estimated shoulder-hip length in metres: the measured share of the rigid body chain scaled by the clip metric scale. A projected 2D segment, not a tape measurement, and conditional on an assumed stature where no height-free scale exists.", "Longitud estimada hombro-cadera en metros: la proporción medida de la cadena rígida corporal escalada con la escala métrica del clip. Segmento 2D proyectado, no una medida con cinta, y condicionado a una estatura supuesta si no hay escala libre de altura."),
    _spec("lunge_length", "footwork", "fw_lunge_len_m", "m", "median", "Lunge length (source metres)", "Longitud del fondo (metros de la fuente)", "Lunge displacement only when an explicit metre-valued source is supplied; leg lengths are not metres.", "Desplazamiento del fondo sólo con una fuente explícita en metros; longitudes de pierna no son metros."),
    _spec("fw_lunge_len_m", "footwork", "fw_lunge_len_m_est", "m", "median", "Lunge length (estimated metres)", "Longitud del fondo (metros estimados)", "Estimated lunge displacement in metres: the module's leg-length value times its own leg length converted with the clip metric scale. Conditional on that scale; when no height-free scale exists it is conditional on an assumed stature.", "Desplazamiento estimado del fondo en metros: el valor en longitudes de pierna del módulo por su propia longitud de pierna convertida con la escala métrica del clip. Condicional a esa escala; sin escala libre de altura queda condicionado a una estatura supuesta."),
    _spec("fw_step_len_fwd_m", "footwork", "fw_step_len_fwd_m", "m", "median", "Forward step length (estimated metres)", "Longitud del paso adelante (metros estimados)", "Estimated forward-step displacement in metres, converted from leg lengths with the clip metric scale.", "Desplazamiento estimado del paso adelante en metros, convertido desde longitudes de pierna con la escala métrica del clip."),
    _spec("fw_g_stance_width_m", "footwork", "fw_g_stance_width_m", "m", "median", "Guard width (estimated metres)", "Anchura de guardia (metros estimados)", "Estimated ankle-to-ankle guard separation in metres, converted from leg lengths with the clip metric scale.", "Separación estimada entre tobillos en guardia en metros, convertida desde longitudes de pierna con la escala métrica del clip."),
    _spec("fw_g_hip_height_m", "footwork", "fw_g_hip_height_m", "m", "median", "Guard hip height (estimated metres)", "Altura de cadera en guardia (metros estimados)", "Estimated hip height above the ankles in guard, in metres; the depth of the guard, not the athlete's stature.", "Altura estimada de la cadera sobre los tobillos en guardia, en metros; profundidad de la guardia, no la estatura del tirador."),
    _spec("fw_g_bounce_m", "footwork", "fw_g_bounce_m", "m", "median", "Guard bounce (estimated metres)", "Bote en guardia (metros estimados)", "Estimated vertical hip variation during guard in metres, converted from leg lengths with the clip metric scale.", "Variación vertical estimada de la cadera en guardia en metros, convertida desde longitudes de pierna con la escala métrica del clip."),
    _spec("fw_g_stance_width", "footwork", "fw_g_stance_width", "leg_length", "median", "Guard width", "Anchura de guardia", "Guard ankle separation in the footwork module's estimated leg lengths.", "Separación de tobillos en guardia en longitudes de pierna estimadas por el módulo de pies."),
    _spec("fw_g_hip_height", "footwork", "fw_g_hip_height", "leg_length", "median", "Guard hip height", "Altura de cadera en guardia", "Hip height above ankles during estimated guard frames, divided by leg length.", "Altura de cadera sobre tobillos en frames de guardia estimada, dividida por la longitud de pierna."),
    _spec("fw_g_knee_front", "footwork", "fw_g_knee_front", "deg", "median", "Front knee in guard", "Rodilla delantera en guardia", "Estimated 2D hip-knee-ankle angle; 180 degrees is straight.", "Ángulo 2D estimado cadera-rodilla-tobillo; 180 grados indica extensión."),
    _spec("fw_g_knee_back", "footwork", "fw_g_knee_back", "deg", "median", "Back knee in guard", "Rodilla trasera en guardia", "Estimated 2D hip-knee-ankle angle of the rear leg in guard; 180 degrees is straight. Angles need no metric scale.", "Ángulo 2D estimado cadera-rodilla-tobillo de la pierna trasera en guardia; 180 grados indica extensión. Los ángulos no necesitan escala métrica."),
    _spec("fw_g_trunk_lean", "footwork", "fw_g_trunk_lean", "deg", "median", "Trunk lean in guard", "Inclinación del tronco en guardia", "Estimated hip-shoulder inclination from vertical in guard; positive leans toward the opponent. A 2D projection, not the true 3D trunk angle.", "Inclinación estimada cadera-hombro respecto a la vertical en guardia; positivo hacia el rival. Proyección 2D, no el ángulo real 3D del tronco."),
    _spec("fw_lunge_knee_front_land", "footwork", "fw_lunge_knee_front_land", "deg", "median", "Front knee at lunge landing", "Rodilla delantera al aterrizar el fondo", "Estimated 2D front-knee angle in the frames after the detected lunge landing; 180 degrees is straight.", "Ángulo 2D estimado de la rodilla delantera en los frames posteriores al aterrizaje del fondo detectado; 180 grados indica extensión."),
    _spec("fw_lunge_knee_back_land", "footwork", "fw_lunge_knee_back_land", "deg", "median", "Back knee at lunge landing", "Rodilla trasera al aterrizar el fondo", "Estimated 2D rear-knee angle at the detected lunge landing; a straight rear leg reads near 180 degrees.", "Ángulo 2D estimado de la rodilla trasera al aterrizar el fondo detectado; una pierna trasera recta se acerca a 180 grados."),
    _spec("fw_lunge_trunk_land", "footwork", "fw_lunge_trunk_land", "deg", "median", "Trunk lean at lunge landing", "Inclinación del tronco al aterrizar el fondo", "Estimated trunk inclination from vertical at the detected lunge landing; positive leans toward the opponent.", "Inclinación estimada del tronco respecto a la vertical al aterrizar el fondo detectado; positivo hacia el rival."),
    _spec("fw_g_bounce", "footwork", "fw_g_bounce", "leg_length", "median", "Guard bounce", "Bote en guardia", "Estimated vertical hip variation during guard, in leg lengths.", "Variación vertical estimada de la cadera en guardia, en longitudes de pierna."),
    _spec("fw_step_len_fwd", "footwork", "fw_step_len_fwd_n", "leg_length", "median", "Forward step length", "Longitud del paso adelante", "Estimated forward-step displacement, normalized by leg length.", "Desplazamiento estimado del paso adelante, normalizado por longitud de pierna."),
    _spec("fw_cadence", "footwork", "fw_cadence", "steps/s", "median", "Step cadence", "Cadencia de pasos", "Detected steps per second of the analysed clip window, not of the full bout.", "Pasos detectados por segundo de la ventana analizada, no del asalto completo."),
    _spec("fw_n_accel", "footwork", "fw_n_accel", "count/clip", "mean", "Acceleration candidates", "Candidatos de aceleración", "Heuristic acceleration-episode count per evaluable clip.", "Número heurístico de episodios de aceleración por clip evaluable."),
    _spec("fw_lunge_len", "footwork", "fw_lunge_len", "leg_length", "median", "Lunge length", "Longitud del fondo", "Displacement of the module-selected lunge in estimated leg lengths; not calibrated metres.", "Desplazamiento del fondo seleccionado por el módulo en longitudes de pierna estimadas; no metros calibrados."),
    _spec("fw_lunge_v_foot_ms", "speed", "fw_lunge_v_foot_ms", "m/s", "median", "Lunge foot speed (estimated m/s)", "Velocidad del pie en el fondo (m/s estimados)", "Peak estimated front-foot speed during the selected lunge, converted from leg lengths per second with the clip metric scale; conditional on that scale.", "Velocidad pico estimada del pie delantero en el fondo seleccionado, convertida desde longitudes de pierna por segundo con la escala métrica del clip; condicional a esa escala."),
    _spec("fw_lunge_v_foot", "speed", "fw_lunge_v_foot", "leg_length/s", "median", "Lunge foot speed", "Velocidad del pie en el fondo", "Peak estimated foot speed for the selected lunge in leg lengths per second.", "Velocidad pico estimada del pie en el fondo seleccionado en longitudes de pierna por segundo."),
    _spec("fw_lunge_recov_s", "footwork", "fw_lunge_recov_s", "s", "median", "Lunge recovery interval", "Intervalo de recuperación del fondo", "Heuristic time from the selected lunge to detected recovery, if visible in the window.", "Tiempo heurístico del fondo seleccionado a la recuperación detectada, si es visible en la ventana."),
    _spec("fw_is_carrera", "footwork", "fw_is_carrera", "fraction", "mean", "Running-action share", "Cuota de acciones en carrera", "Fraction of clips with a known footwork label classified as running; unknowns excluded.", "Fracción de clips con etiqueta de pies conocida clasificada como carrera; excluye desconocidos."),
    _spec("fw_is_paso_fondo", "footwork", "fw_is_paso_fondo", "fraction", "mean", "Step-lunge share", "Cuota de paso-fondo", "Fraction of known main footwork labels classified as step-lunge.", "Fracción de etiquetas principales de pies conocidas clasificadas como paso-fondo."),
    _spec("fw_is_balestra", "footwork", "fw_is_balestra", "fraction", "mean", "Balestra share", "Cuota de balestra", "Fraction of known main footwork labels containing a balestra candidate.", "Fracción de etiquetas principales de pies conocidas con un candidato a balestra."),
    _spec("aw_elbow_ang_guard", "hand", "aw_elbow_ang_guard", "deg", "median", "Elbow angle in guard", "Ángulo del codo en guardia", "Estimated 2D shoulder-elbow-wrist angle of the armed arm during guard; 180 degrees is a straight arm. Angles are dimensionless ratios of image distances and need no metric scale, but a 2D projection of a 3D angle is still an estimate.", "Ángulo 2D estimado hombro-codo-muñeca del brazo armado en guardia; 180 grados es brazo recto. Los ángulos son cocientes de distancias en imagen y no necesitan escala métrica, pero la proyección 2D de un ángulo 3D sigue siendo una estimación."),
    _spec("aw_elbow_ang_hit", "hand", "aw_elbow_ang_hit", "deg", "median", "Elbow angle at the declared anchor", "Ángulo del codo en el ancla declarada", "Estimated 2D elbow angle at the declared event/light anchor, not at exact physical contact; 180 degrees is a straight arm.", "Ángulo 2D estimado del codo en el ancla declarada del evento/luz, no en el contacto físico exacto; 180 grados es brazo recto."),
    _spec("aw_elbow_ang_max", "hand", "aw_elbow_ang_max", "deg", "median", "Maximum elbow extension", "Extensión máxima del codo", "Per-clip maximum estimated 2D elbow angle up to the declared anchor, then median across clips; 180 degrees is a straight arm.", "Máximo por clip del ángulo 2D estimado del codo hasta el ancla declarada, y luego mediana entre clips; 180 grados es brazo recto."),
    _spec("aw_fore_ang_guard", "hand", "aw_fore_ang_guard", "deg", "median", "Forearm angle in guard", "Ángulo del antebrazo en guardia", "Estimated forearm inclination in guard; 0 degrees is horizontal toward the opponent and positive means the wrist is above the elbow. The blade is not measured.", "Inclinación estimada del antebrazo en guardia; 0 grados es horizontal hacia el rival y positivo indica la muñeca por encima del codo. No se mide la hoja."),
    _spec("aw_fore_ang_hit", "hand", "aw_fore_ang_hit", "deg", "median", "Forearm angle at the declared anchor", "Ángulo del antebrazo en el ancla declarada", "Estimated forearm inclination at the declared event/light anchor; 0 degrees is horizontal toward the opponent. The blade is not measured.", "Inclinación estimada del antebrazo en el ancla declarada del evento/luz; 0 grados es horizontal hacia el rival. No se mide la hoja."),
    _spec("aw_h_sho_guard", "hand", "aw_h_sho_guard", "torso_length", "median", "Guard hand height", "Altura de mano en guardia", "Estimated hand height relative to shoulder in the armwork module's torso units; not metres.", "Altura estimada de la mano respecto al hombro en unidades de torso del módulo de brazo; no metros."),
    _spec("aw_still_guard", "hand", "aw_still_guard_n", "torso_length", "median", "Guard hand variation", "Variación de mano en guardia", "Estimated variation of hand position during guard; not a measure of technical quality.", "Variación estimada de posición de la mano en guardia; no mide calidad técnica."),
    _spec("aw_n_feints", "hand", "aw_n_feints_use", "count/clip", "mean", "Feint candidates", "Candidatos de finta", "Heuristic feint candidates per evaluable clip, not independently verified blade actions.", "Candidatos heurísticos de finta por clip evaluable, no acciones de hoja verificadas independientemente."),
    _spec("aw_n_pumps", "hand", "aw_n_pumps", "count/clip", "mean", "Arm pumping candidates", "Candidatos de bombeo del brazo", "Estimated extension-retraction oscillations per evaluable clip.", "Oscilaciones de extensión-retracción estimadas por clip evaluable."),
    _spec("aw_arm_first", "hand", "aw_arm_first_b", "fraction", "mean", "Arm-before-foot share", "Cuota de brazo antes que pie", "Fraction of evaluable heuristic arm/foot comparisons with the arm first; not FIE priority.", "Fracción de comparaciones heurísticas brazo/pie evaluables con brazo primero; no prioridad FIE."),
    _spec("aw_frac_threat", "hand", "aw_frac_threat", "fraction", "median", "Estimated threatening-arm time", "Tiempo estimado de brazo amenazante", "Window fraction satisfying a pose-based threatening-arm heuristic; blade tip is not measured.", "Fracción de ventana que cumple una heurística de brazo amenazante; no se mide la punta de la hoja."),
    _spec("aw_speed_max", "speed", "aw_speed_max", "torso_length/s", "median", "Maximum hand speed", "Velocidad máxima de mano", "Maximum hand speed estimated by the armwork module, in its torso units per second.", "Velocidad máxima de mano estimada por el módulo de brazo, en sus unidades de torso por segundo."),
    _spec("aw_ext_hold_s", "hand", "aw_ext_hold_s", "s", "median", "Extension hold", "Mantenimiento de extensión", "Duration of the module-detected arm-extension hold within the window.", "Duración de la extensión mantenida detectada por el módulo dentro de la ventana."),
    _spec("aw_parry", "hand", "aw_parry_b", "fraction", "mean", "Parry-candidate share", "Cuota de candidatos a parada", "Clips with a heuristic parry candidate divided by clips with an evaluable parry field.", "Clips con candidato heurístico a parada divididos por clips con campo de parada evaluable."),
    _spec("cs_is_attack", "hand", "cs_is_attack", "fraction", "mean", "Attack-label share", "Cuota de etiquetas de ataque", "Fraction of known own-action labels classified as attack; not referee validation.", "Fracción de etiquetas de acción propia conocidas clasificadas como ataque; no validación arbitral."),
    _spec("ac_continuo", "footwork", "ac_continuo_b", "fraction", "mean", "Continuous-attack share", "Cuota de ataques continuos", "Estimated continuous attacks among evaluable detected attacks, not among all clips.", "Ataques continuos estimados entre ataques detectados evaluables, no entre todos los clips."),
    _spec("ac_se_para", "footwork", "ac_se_para_b", "fraction", "mean", "Attack-pause share", "Cuota de pausas en ataque", "Detected attacks with a displacement pause; a pause does not automatically decide priority.", "Ataques detectados con pausa de desplazamiento; una pausa no decide automáticamente la prioridad."),
    _spec("ac_attack_len", "footwork", "ac_attack_len_s_n", "s", "median", "Detected attack duration", "Duración del ataque detectado", "Duration of the detected attack interval in evaluable attack clips.", "Duración del intervalo de ataque detectado en clips de ataque evaluables."),
    _spec("dc_dist_guard_m", "distance", "dc_dist_guard_m", "m", "median", "Guard distance", "Distancia de guardia", "Estimated hip-to-hip guard distance from distance_control; body-scale metres are not independently calibrated.", "Distancia cadera-cadera estimada en guardia por distance_control; metros de escala corporal sin calibración independiente."),
    _spec("dc_dist_action_m", "distance", "dc_dist_action_m", "m", "median", "Distance at final-action onset", "Distancia al inicio de acción final", "Estimated hip separation at the heuristic final-action onset.", "Separación estimada de caderas al inicio heurístico de la acción final."),
    _spec("dc_dist_touch_m", "distance", "dc_dist_touch_m", "m", "median", "Distance at declared event anchor", "Distancia en el ancla declarada del evento", "Estimated hip separation at the declared event/light anchor, not the exact physical contact time. Apparatus and overlay delays remain unknown and uncorrected.", "Separación estimada de caderas en el ancla declarada del evento/luz, no en el instante exacto de contacto físico. Los retardos del aparato y del marcador permanecen desconocidos y sin corregir."),
    _spec("dc_control_share", "distance", "dc_control_share", "fraction", "median", "Distance-contribution share", "Cuota de contribución a la distancia", "Heuristic share of motion contributing to distance change; not tactical dominance or causality.", "Cuota heurística de movimiento que contribuye al cambio de distancia; no dominio táctico ni causalidad."),
    _spec("dc_final_close_share", "distance", "dc_final_close_share", "fraction", "median", "Final-closing share", "Cuota del cierre final", "Estimated contribution to closing distance during the detected final action.", "Contribución estimada al cierre de distancia durante la acción final detectada."),
    _spec("dc_pressure_dur_s", "distance", "dc_pressure_dur_s", "s/clip", "mean", "Pressure-candidate duration", "Duración de presión candidata", "Seconds per clip satisfying the advance/retreat pressure heuristic.", "Segundos por clip que cumplen la heurística de presión avance/retroceso."),
    _spec("dc_pressure_recv_dur_s", "distance", "dc_pressure_recv_dur_s", "s/clip", "mean", "Received-pressure duration", "Duración de presión recibida", "Seconds per clip satisfying the opposite-side pressure heuristic.", "Segundos por clip que cumplen la heurística de presión del rival."),
    _spec("dc_break_n", "distance", "dc_break_b", "fraction", "mean", "Distance-break share", "Cuota de rupturas de distancia", "Evaluable clips containing at least one heuristic distance-break episode.", "Clips evaluables con al menos un episodio heurístico de ruptura de distancia."),
    _spec("dc_tempo_n", "distance", "dc_tempo_b", "fraction", "mean", "Tempo-entry share", "Cuota de entradas en tempo", "Evaluable clips containing a heuristic entry following an opponent movement change.", "Clips evaluables con entrada heurística tras un cambio de movimiento del rival."),
    _spec("dc_tempo_recv_n", "distance", "dc_tempo_recv_b", "fraction", "mean", "Opponent tempo-entry share", "Cuota de entradas del rival en tempo", "Evaluable clips containing the opponent's heuristic tempo entry.", "Clips evaluables con entrada heurística del rival en tempo."),
    _spec("dc_touch_in_cq", "distance", "dc_touch_in_cq_b", "fraction", "mean", "Close-contact label share", "Cuota de etiquetas de cuerpo a cuerpo", "Fraction of evaluable clips classified as very close at the declared touch.", "Fracción de clips evaluables clasificados como muy próximos en el tocado declarado."),
    _spec("dc_v_close_max_ms", "speed", "dc_v_close_max_ms", "m/s", "median", "Maximum closing speed", "Velocidad máxima de cierre", "Peak closing speed estimated with the distance module's unverified body scale.", "Velocidad pico de cierre estimada con la escala corporal no verificada del módulo de distancia."),
    _spec("cs_dist_prep_m", "distance", "cs_dist_prep_m", "m", "median", "Preparation distance (clip stats)", "Distancia de preparación (clip stats)", "Median hip separation in the first 0.5 seconds, with the clip_stats scale; distinct from distance_control.", "Separación mediana de caderas en los primeros 0,5 segundos, con escala de clip_stats; distinta de distance_control."),
    _spec("cs_dist_touch_m", "distance", "cs_dist_touch_m", "m", "median", "Declared-anchor distance (clip stats)", "Distancia en el ancla declarada (clip stats)", "Hip separation at the declared event/light anchor with the clip_stats scale; not distance at exact physical contact. Apparatus and overlay delays remain unknown and uncorrected.", "Separación de caderas en el ancla declarada del evento/luz con escala de clip_stats; no distancia en el contacto físico exacto. Los retardos del aparato y del marcador permanecen desconocidos y sin corregir."),
    _spec("cs_ground_gained_m", "distance", "cs_ground_gained_m", "m", "median", "Ground gained", "Terreno ganado", "Estimated pan-compensated hip displacement toward the opponent from guard to the anchor.", "Desplazamiento estimado de cadera hacia el rival desde guardia al ancla, compensando paneo."),
    _spec("cs_arm_ext_touch", "hand", "cs_arm_ext_touch", "torso_length", "median", "Arm extension at declared anchor", "Extensión de brazo en el ancla declarada", "2D shoulder-wrist distance of the geometrically selected forward arm, normalized by torso length, at the declared event/light anchor rather than exact physical contact.", "Distancia 2D hombro-muñeca del brazo adelantado seleccionado geométricamente, normalizada por torso, en el ancla declarada del evento/luz y no en el contacto físico exacto."),
    _spec("cs_wrist_speed_p95", "speed", "cs_wrist_speed_p95", "torso_length/s", "median", "Hand-speed 95th percentile", "Percentil 95 de velocidad de mano", "Within-clip 95th percentile of body-relative hand speed, then median across clips; not a population percentile.", "Percentil 95 intraclíp de velocidad de mano relativa al cuerpo, luego mediana entre clips; no percentil poblacional."),
    _spec("cs_v_peak_fwd_ms", "speed", "cs_v_peak_fwd_ms", "m/s", "median", "Peak forward hip speed", "Velocidad pico de cadera hacia delante", "Pan-compensated peak hip speed toward the opponent using an unverified metre scale.", "Velocidad pico de cadera hacia el rival compensada por paneo usando escala métrica no verificada."),
    _spec("cs_reaction_s", "speed", "cs_reaction_s", "s", "median", "Detected event-to-event lag", "Desfase entre eventos detectados", "Lag from the opponent's heuristic initiation to a later own event; not physiological reaction time or a causal estimate.", "Desfase desde el inicio heurístico del rival a un evento propio posterior; no tiempo de reacción fisiológica ni estimación causal."),
    _spec("cs_frac_adv", "footwork", "cs_frac_adv", "fraction", "median", "Estimated advancing fraction", "Fracción estimada avanzando", "Per-clip fraction of evaluable frames above the forward-hip velocity threshold, excluding missing velocities, unsupported gaps and camera-boundary derivatives; not a fraction of total duration or a continuous movement episode.", "Fracción por clip de frames evaluables sobre el umbral de velocidad de avance de cadera, excluyendo velocidades ausentes, huecos sin soporte y derivadas entre cámaras; no es fracción de la duración total ni un episodio continuo de movimiento."),
    _spec("cs_frac_ret", "footwork", "cs_frac_ret", "fraction", "median", "Estimated retreating fraction", "Fracción estimada retrocediendo", "Per-clip fraction of evaluable frames below the retreat-velocity threshold, excluding missing velocities, unsupported gaps and camera-boundary derivatives; not a fraction of total duration or a continuous movement episode.", "Fracción por clip de frames evaluables bajo el umbral de velocidad de retroceso, excluyendo velocidades ausentes, huecos sin soporte y derivadas entre cámaras; no es fracción de la duración total ni un episodio continuo de movimiento."),
    _spec("cs_frac_still", "footwork", "cs_frac_still", "fraction", "median", "Estimated stationary fraction", "Fracción estimada quieto", "Per-clip fraction of evaluable frames within the stationary-velocity thresholds, excluding missing velocities, unsupported gaps and camera-boundary derivatives. Unknown frames are not stationary; this is not a fraction of total duration or a continuous pause.", "Fracción por clip de frames evaluables entre los umbrales de velocidad de quietud, excluyendo velocidades ausentes, huecos sin soporte y derivadas entre cámaras. Los frames desconocidos no son quietud; no es fracción de la duración total ni una pausa continua."),
]


def metric_catalog():
    """Fresh versioned EN/ES metric definitions reusable by HTML and PDF."""
    return deepcopy(_METRICS)


def _coalesce(frame, keys):
    """Count a clip once; conflicting duplicate values are unknown, not first-wins."""
    if frame.empty:
        return frame.copy()
    output = []
    for _, group in frame.groupby(keys, sort=False, dropna=False):
        if len(group) == 1:
            item = group.iloc[0].to_dict()
            item.setdefault("_conflicts", [])
        else:
            item, conflicts = {}, []
            for col in frame.columns:
                if col == "_conflicts":
                    continue
                values = [v for v in group[col] if BF.present(v)]
                tokens = {BF.token(v) for v in values}
                item[col] = values[0] if len(tokens) == 1 else None
                if len(tokens) > 1:
                    conflicts.append(col)
            item["_conflicts"] = conflicts
        output.append(item)
    return pd.DataFrame(output)


def _manifest(man, name):
    raw = _frame(man)
    for col in ("fotl_name", "fotr_name", "clip_id", "bout_id", "tournament_id", "weapon", "gender"):
        if col not in raw:
            raw[col] = None
    raw = raw[raw.fotl_name.eq(name) | raw.fotr_name.eq(name)].copy().reset_index(drop=True)
    if raw.empty:
        for col in ("year", "touch", "phrase_idx", "left_score", "right_score"):
            raw[col] = None
        return raw
    original = raw.copy()
    clean = reporting_manifest(raw)
    for col in ("bout_id", "identity_source", "identity_confidence"):
        if col in original:
            mask = original[col].map(BF.present).astype(bool)
            clean.loc[mask, col] = original.loc[mask, col]
    if "status" in clean:
        terminal = clean.status.astype(str).str.lower().isin([
            "complete", "completed", "finished", "final", "partial", "in_progress", "ongoing", "incomplete"])
        clean["status"] = clean.status.where(terminal)
    clean = clean[clean.clip_id.map(BF.present).astype(bool)].copy()
    clean["clip_id"] = clean.clip_id.map(BF.token)
    clean["bout_id"] = clean.bout_id.map(lambda x: BF.token(x) if BF.present(x) else None)
    return _coalesce(clean, ["clip_id"])


def _identity_issue(group):
    return any(group[col].map(lambda v: BF.token(v) if BF.present(v) else "unknown").nunique() != 1
               for col in ("tournament_id", "fotl_name", "fotr_name", "weapon"))


def _context(group, name):
    fmt = BF.classify_bout(group)
    ambiguous = _identity_issue(group)
    if ambiguous:
        fmt.update(is_complete=False, winner_side=None, statistics_scope="unknown", score_valid=False,
                   completion_source="conflicting_identity", metadata_issues="ambiguous_bout_id")
    row = group.iloc[0]
    side = "left" if row.fotl_name == name else "right"
    other = "right" if side == "left" else "left"
    rec = FS.reconstruct_sequence(group.left_score.to_numpy(), group.right_score.to_numpy(), group.touch.to_numpy(), row.weapon,
                                  start_left=fmt["start_left"], start_right=fmt["start_right"],
                                  end_left=fmt["end_left"], end_right=fmt["end_right"])
    known = bool(not ambiguous and fmt["is_complete"] and fmt["winner_side"] in ("left", "right")
                 and fmt["statistics_scope"] not in ("relay", "team_match")
                 and fmt["bout_format"] not in ("team_relay", "cumulative_unknown", "team_match"))
    return {"format": fmt, "rec": rec, "side": side, "other": other, "outcome_known": known,
            "result": ("won" if fmt["winner_side"] == side else "lost") if known else None,
            "ambiguous": ambiguous, "opponent": None if ambiguous else _text(row.fotr_name if side == "left" else row.fotl_name),
            "tournament_id": None if ambiguous else _text(row.tournament_id), "year": BF.integer(row.get("year"), 0, 9999)}


def _contexts(man, name):
    contexts = {}
    for bid, group in man.groupby("bout_id", sort=False, dropna=True):
        contexts[bid] = _context(group, name)
    return contexts


def _with_scopes(man, contexts):
    out = man.copy()
    for col in ("bout_format", "statistics_scope"):
        out[col] = out.bout_id.map(lambda bid: contexts.get(bid, {}).get("format", {}).get(col, "unknown"))
    return scope_frame(out)


_ID_COLS = {"clip_id", "side", "fencer_name", "opponent_name", "tournament_id", "bout_id", "year", "phrase_idx",
            "gender", "weapon", "bout_format", "statistics_scope", "format_source", "touch", "scored", "n_valid_lights",
            "folder", "extraction_provenance", "metric_origin", "reporting_version", "cache_source_hash", "cache_key",
            "confidence_kind", "error", "status", "_conflicts"}


def _stats(clip_stats_df, video_stats_df, man):
    """Join by exact clip and image side, never by a fencer-name population."""
    from . import coach_panel as CP
    manifest = {r["clip_id"]: r for r in man.to_dict("records")}
    combined = {}
    for data in (clip_stats_df, video_stats_df):
        frame = _frame(data)
        if "clip_id" not in frame or frame.empty:
            continue
        frame = frame[frame.clip_id.astype(str).isin(manifest)].copy()
        normalized = []
        for r in frame.to_dict("records"):
            cid = BF.token(r["clip_id"])
            mr = manifest[cid]
            if BF.present(r.get("err_load")) or BF.present(r.get("error")):
                continue
            name = _text(r.get("fencer_name", r.get("cs_fencer_name")))
            side = {"left": "L", "right": "R", "L": "L", "R": "R"}.get(_text(r.get("side")))
            if side is None:
                side = "L" if name == mr.get("fotl_name") else "R" if name == mr.get("fotr_name") else None
            if side is None:
                continue
            expected = mr.get("fotl_name" if side == "L" else "fotr_name")
            if name is not None and name != expected:
                continue
            if any(_text(r.get(col)) not in (None, "unknown", str(mr.get(col))) and _text(mr.get(col)) not in (None, "unknown")
                   for col in ("weapon", "gender")):
                continue
            nr = {}
            for k, v in r.items():
                target = k if k in _ID_COLS or k.startswith(("cs_", "fw_", "aw_", "dc_", "ac_", "an_", "err_", "cache_")) else "cs_" + k
                nr[target] = v
            nr.update(clip_id=cid, side=side, fencer_name=expected,
                      opponent_name=mr.get("fotr_name" if side == "L" else "fotl_name"),
                      touch=mr.get("touch"), bout_id=mr.get("bout_id"), tournament_id=mr.get("tournament_id"))
            for col in SCOPE_COLUMNS:
                nr[col] = mr.get(col, "unknown")
            normalized.append(nr)
        if normalized:
            for r in _coalesce(pd.DataFrame(normalized), ["clip_id", "side"]).to_dict("records"):
                key = r["clip_id"], r["side"]
                combined.setdefault(key, {}).update(r)
    result = pd.DataFrame(list(combined.values()))
    for col in _ID_COLS:
        if col not in result:
            result[col] = pd.Series(None, index=result.index, dtype=object)
    return _metre_columns(CP.add_derived(result))


def _metre_columns(frame):
    """Derive the metre/metre-per-second variants of the body-unit footwork columns, exactly and per clip.

    A footwork value normalised by leg length is returned to metres with the SAME denominator that normalised it
    (fw_leg_len_img, an isotropic fraction of the image height) times an_m_per_y, the metres per that unit implied by
    the clip metric scale. No population constant, no default aspect ratio and no imputed scale are used: a clip with
    no scale keeps a missing value, which is not a zero.
    """
    if frame.empty:
        for target in METRE_CONVERSIONS:
            if target not in frame:
                frame[target] = pd.Series(dtype=float)
        return frame
    per_h = pd.to_numeric(frame.get("an_m_per_y"), errors="coerce") if "an_m_per_y" in frame else pd.Series(np.nan, index=frame.index)
    for target, (source, denominator, factor) in METRE_CONVERSIONS.items():
        if source not in frame or denominator not in frame:
            frame[target] = pd.Series(np.nan, index=frame.index)
            continue
        value = pd.to_numeric(frame[source], errors="coerce")
        legs = pd.to_numeric(frame[denominator], errors="coerce")
        frame[target] = (value * legs.where(legs > 0) * per_h.where(per_h > 0) * factor).astype(float)
    return frame


def _value(row, spec):
    col, key = spec["column"], spec["key"]
    module = col.split("_", 1)[0]
    if BF.present(row.get("err_" + module)):
        return None, "module_error"
    conflicts = row.get("_conflicts")
    if isinstance(conflicts, (list, tuple)) and col in conflicts:
        return None, "conflicting_duplicate_measurement"
    support = _number(row.get(module + "_valid_frac"))
    if support is not None and support <= 0:
        return None, "no_valid_measurement_frames"
    if key in ("cs_frac_adv", "cs_frac_ret", "cs_frac_still"):
        frames = _number(row.get("cs_motion_evaluable_frames"))
        if frames is None or frames <= 0:
            return None, "motion_frame_denominator_unavailable"
    if key in ("cs_dist_touch_m", "dc_dist_touch_m", "cs_arm_ext_touch", "cs_ground_gained_m", "cs_reaction_s"):
        if BF.truth(row.get(module + "_timing_eligible")) is False:
            return None, "touch_time_unreliable"
        reason_key = {"cs_dist_touch_m": "cs_distance_reason", "dc_dist_touch_m": "dc_distance_reason",
                      "cs_arm_ext_touch": "cs_extension_reason", "cs_ground_gained_m": "cs_position_reason"}.get(key)
        if reason_key and BF.present(row.get(reason_key)):
            return None, str(row[reason_key])
    value = _number(row.get(col))
    if value is None:
        return None, "missing_feature" if col not in row else "no_evaluable_measurement"
    if spec["unit"] == "fraction" and not 0 <= value <= 1:
        return None, "fraction_out_of_range"
    return value, None


def _dispersion(values):
    """Between-clip spread of the contributing clips. Dispersion, never a confidence interval: clips of one fencer
    share camera, opponent pool and subject, so they are not independent replicates."""
    array = np.asarray(values, float)
    array = array[np.isfinite(array)]
    if len(array) < 3:
        return None
    median = float(np.median(array))
    mad = float(np.median(np.abs(array - median)))
    log_mad = None
    if (array > 0).all():
        logs = np.log(array)
        log_mad = float(1.4826 * np.median(np.abs(logs - np.median(logs))))
    return {"kind": "between_clip_dispersion_not_accuracy_or_CI", "n": int(len(array)), "median": round(median, 6),
            "mad": round(1.4826 * mad, 6), "log_mad": None if log_mad is None else round(log_mad, 6),
            "p25": round(float(np.percentile(array, 25)), 6), "p75": round(float(np.percentile(array, 75)), 6)}


def _scale_provenance(spec, rows_used):
    """Which metric scale produced the metres, and how much of it is free of an assumed stature."""
    if spec["unit"] not in METRIC_UNITS or not rows_used:
        return None
    sources = Counter(_text(r.get("an_scale_source")) or _text(r.get("cs_scale_method")) or "unknown" for r in rows_used)
    free = sum(1 for r in rows_used if BF.truth(r.get("an_scale_height_free")) is True)
    return {"sources": dict(sources), "clips": len(rows_used), "clips_height_free": free,
            "height_free": free == len(rows_used) and bool(rows_used),
            "status": "height_free_piste_geometry" if (rows_used and free == len(rows_used))
                      else "mixed_scale_support" if free else "conditional_on_assumed_stature",
            "meaning": "Metres are conditional on the clip metric scale. Where that scale is not height-free the "
                       "magnitude is proportional to an assumed stature and is not independently calibrated."}


def _metric_groups(own, registered_n, min_clips, mixed=False):
    """Aggregate every catalog metric over the supplied clip rows, keeping each metric's own denominator.

    Within a group the physical-unit metrics (metres, metres per second, degrees) are listed first by a stable sort
    on the spec's primary flag; the dimensionless body-unit variants remain available immediately after them.
    """
    profile_minimum = max(PROFILE_MIN_UNIQUE_CLIPS, min_clips)
    rows = own.to_dict("records")
    groups = {k: {"id": k, "label": deepcopy(label), "metrics": []} for k, label in GROUP_LABELS.items()}
    for spec in _METRICS:
        values, reasons, used = [], Counter(), []
        for row in rows:
            value, reason = _value(row, spec)
            if value is not None:
                values.append(value)
                used.append(row)
            else:
                reasons[reason] += 1
        n = len(values)
        value = float(np.median(values) if spec["aggregation"] == "median" else np.mean(values)) if n and not mixed else None
        reason = "mixed_scopes" if mixed else None if n else (reasons.most_common(1)[0][0] if reasons else "no_processed_clips")
        m = {k: deepcopy(v) for k, v in spec.items() if k not in ("group", "column")}
        m.update(value=value, n=n, reference_value=None, percentile=None, reference_n=0,
                 status="estimated" if value is not None else "unavailable", reason=reason,
                 interval=None, interval_kind=None, registered_n=registered_n, missing_n=max(0, registered_n - n),
                 denominator="unique_clip_fencer_with_evaluable_measurement", profile_eligible=n >= profile_minimum and not mixed,
                 minimum_unique_clips=profile_minimum, requested_min_clips=min_clips,
                 profile_eligibility_kind="sample_count_only_not_validation",
                 comparison_eligible=False, reference_reason="no_validated_reference_supplied",
                 missing_reasons=dict(reasons), dispersion=None if mixed else _dispersion(values),
                 scale_provenance=None if mixed else _scale_provenance(spec, used),
                 provenance={"column": spec["column"], "scale_status": "unverified" if spec["unit"] in METRIC_UNITS else "native_module_units"})
        groups[spec["group"]]["metrics"].append(m)
    for group in groups.values():
        group["metrics"].sort(key=lambda item: not item.get("primary", True))
    return list(groups.values())


def _stature_block(own, registered_n, reference_height=None):
    """Algorithm-estimated stature and body segments in metres, with coverage, dispersion and an explicit verdict on
    whether a supplied reference height can validate them or merely repeats the calibration input.

    A user-supplied reference is never the answer to 'how tall is this athlete' here: it is provenance. When no clip
    supports a height-free scale the value stays null with a reason, because inverting a stature-conditioned scale
    returns the assumed stature, not a measurement.
    """
    from . import stature as SA
    rows = own.to_dict("records") if isinstance(own, pd.DataFrame) else [dict(r) for r in (own or [])]
    result = SA.fencer_anthropometrics(rows, denominator=registered_n or len(rows) or None)
    estimate = result["stature_m"]
    coverage = result["coverage"]
    reason = None if estimate.value is not None else (
        "no_height_free_scale_support" if not coverage["clips_height_free"] else "insufficient_height_free_clips")
    block = {"schema": "fencingly.stature.v1", "source_version": SA.SOURCE_VERSION, "key": "an_stature_m",
             "value": estimate.value, "unit": estimate.unit, "n": estimate.n, "denominator": estimate.denominator,
             "coverage": estimate.coverage, "status": estimate.status, "source": estimate.source,
             "value_kind": "estimated", "reason": reason, "reference_ids": list(estimate.reference_ids),
             "uncertainty": estimate.uncertainty, "clip_coverage": coverage, "circular_check": result["circular_check"],
             "assumption_sensitivity": deepcopy(SA.sensitivity_terms(True)), "minimum_clips": SA.MIN_CLIPS,
             "calibration": {key: value for key, value in SA.calibration_constants().items() if key != "path"},
             "stature_m": estimate.as_dict(), "leg_length_m": result["leg_length_m"].as_dict(),
             "torso_length_m": result["torso_length_m"].as_dict(),
             "label": localized("Estimated stature", "Estatura estimada"),
             "definition": localized(
                 "Standing stature estimated by the algorithm from the rigid shoulder-hip-knee-ankle chain and a "
                 "height-free piste-geometry scale. Never a height typed in by a user.",
                 "Estatura estimada por el algoritmo a partir de la cadena rígida hombro-cadera-rodilla-tobillo y de "
                 "una escala geométrica de pista libre de altura. Nunca una altura introducida por un usuario."),
             "method": localized(
                 "stature = rigid segment sum / image aspect x metres per image width / 0.779, inverting the body "
                 "scale of calibration.py. Only clips whose scale comes from the 'allez' guard-line geometry are "
                 "used, because inverting a stature-conditioned scale returns the assumed stature.",
                 "estatura = suma de segmentos rígidos / aspecto de imagen x metros por anchura de imagen / 0,779, "
                 "invirtiendo la escala corporal de calibration.py. Sólo se usan clips cuya escala procede de la "
                 "geometría 'allez' de las líneas de guardia, porque invertir una escala condicionada por una "
                 "estatura devuelve esa estatura supuesta."),
             "reference": None, "reference_comparison": None}
    if isinstance(reference_height, Mapping) and _number(reference_height.get("height_m")) is not None:
        block["reference"] = {**{str(k): json_safe(v) for k, v in reference_height.items()},
                              "used_to_validate_own_estimate": False,
                              "presentation": "provenance_diagnostic_not_the_athlete_height",
                              "role": "fixes the metric scale on clips without allez support and is the yardstick of "
                                      "the accuracy report; it is not a measurement of this athlete made here."}
        block["reference_comparison"] = SA.reference_comparison(estimate, dict(reference_height))
        block["circular_check"]["reference_comparison"] = SA.reference_comparison(result["circular_estimate"], dict(reference_height))
    return block


_ACTIONS = {
    "attack": localized("Attack candidate", "Candidato de ataque"),
    "parry_riposte": localized("Parry-riposte candidate", "Candidato de parada-respuesta"),
    "parry": localized("Parry candidate", "Candidato de parada"),
    "counterattack": localized("Counterattack candidate", "Candidato de contraataque"),
    "point_in_line": localized("Point-in-line candidate", "Candidato de punta en línea"),
    "advance": localized("Advance", "Avance"), "retreat": localized("Retreat", "Retroceso"),
    "extension": localized("Stationary extension candidate", "Candidato de extensión parado"),
    "lunge_bent_arm": localized("Bent-arm lunge candidate", "Candidato de fondo con brazo doblado"),
    "none": localized("No classified action", "Sin acción clasificada"),
    "unknown": localized("Unknown", "Desconocida"),
}


def _action_key(value):
    text = (_text(value) or "").lower().replace("_", " ")
    if "parada-respuesta" in text or "riposte" in text:
        return "parry_riposte"
    if text.startswith(("parada", "parry")):
        return "parry"
    if "contraata" in text or "counterattack" in text:
        return "counterattack"
    if "linea" in text or "línea" in text or "point in line" in text:
        return "point_in_line"
    if "brazo doblado" in text:
        return "lunge_bent_arm"
    if text.startswith(("ataque", "attack")):
        return "attack"
    return {"avance": "advance", "advance": "advance", "retroceso": "retreat", "retreat": "retreat",
            "extension parado": "extension", "sin accion": "none"}.get(text, "unknown")


def _actions(man, stats, name, taxonomy_df=None):
    actions = {key: {"key": key, "label": deepcopy(label), "for_count": 0, "against_count": 0, "unknown_count": 0, "n": 0,
                     "source": "scorer_action_estimate", "status": "estimated"} for key, label in _ACTIONS.items()}
    rows = {(r["clip_id"], r["side"]): r for r in stats.to_dict("records")}
    tx = _frame(taxonomy_df)
    tx_rows = {r["clip_id"]: r for r in _coalesce(tx, ["clip_id"]).to_dict("records")} if "clip_id" in tx else {}
    for r in man.to_dict("records"):
        touch = _text(r.get("touch"))
        own = "L" if r["fotl_name"] == name else "R"
        scorer = {"left": "L", "right": "R"}.get(touch)
        direction, key = "unknown_count", "unknown"
        if scorer:
            direction = "for_count" if scorer == own else "against_count"
            t = tx_rows.get(r["clip_id"], {})
            if t.get("scorer_side") == scorer:
                key = _action_key(t.get("action_type"))
            else:
                sr = rows.get((r["clip_id"], scorer), {})
                if not BF.present(sr.get("err_cs")) and _number(sr.get("cs_valid_frac")) != 0:
                    key = _action_key(sr.get("cs_action_type"))
        actions[key][direction] += 1
        actions[key]["n"] += 1
    return [v for k, v in actions.items() if v["n"] or k == "unknown"]


def _bout_summary(bid, group, ctx, processed):
    fmt, side, other = ctx["format"], ctx["side"], ctx["other"]
    return {"id": bid, "opponent": ctx["opponent"], "tournament_id": ctx["tournament_id"], "year": ctx["year"],
            "format": fmt["bout_format"], "complete": bool(fmt["is_complete"]), "outcome_known": ctx["outcome_known"],
            "result": ctx["result"], "start_for": fmt["start_" + side], "start_against": fmt["start_" + other],
            "end_for": fmt["end_" + side], "end_against": fmt["end_" + other], "end_is_final": bool(fmt["is_complete"]),
            "clip_count": int(group.clip_id.nunique()), "processed_count": int(group.clip_id.isin(processed).sum()),
            "statistics_scope": fmt["statistics_scope"], "format_source": fmt["format_source"],
            "completion_source": fmt["completion_source"], "winner_source": fmt["winner_source"],
            "identity_source": fmt["identity_source"], "identity_confidence": fmt["identity_confidence"],
            "score_valid": fmt["score_valid"], "selectable": not ctx["ambiguous"],
            "reason": "ambiguous_bout_id" if ctx["ambiguous"] else None,
            "video_coverage": "fragments", "metadata_issues": fmt["metadata_issues"] or None}


def _outcomes(contexts, mixed=False):
    ctxs = list(contexts.values())
    won = sum(c["result"] == "won" for c in ctxs)
    lost = sum(c["result"] == "lost" for c in ctxs)
    totals = []
    for c in ctxs:
        fmt, rec, side, other = c["format"], c["rec"], c["side"], c["other"]
        if not fmt["score_valid"] or fmt["statistics_scope"] not in ("individual", "relay", "observed_segment"):
            continue
        a, b = rec["anchor_" + side], rec["anchor_" + other]
        end_a, end_b = fmt["end_" + side], fmt["end_" + other]
        if None not in (a, b, end_a, end_b) and end_a >= a and end_b >= b:
            totals.append((end_a - a, end_b - b))
    return {"known": won + lost, "unknown": len(ctxs) - won - lost, "won": won, "lost": lost,
            "touches_for": sum(a for a, _ in totals) if totals and not mixed else None,
            "touches_against": sum(b for _, b in totals) if totals and not mixed else None,
            "touches_known_groups": len(totals), "touches_unknown_groups": len(ctxs) - len(totals),
            "touches_scope": "attributable_score_deltas_not_clip_labels", "reason": "mixed_scopes" if mixed else None}


def build_profile_analysis(name, man, clip_stats_df=None, video_stats_df=None, filters=None, *,
                           taxonomy_df=None, min_clips=30, provenance=None, reference_height=None):
    """Build a filtered coach/profile payload from already obtained data tables.

    Available measurements remain descriptive estimates with explicit n, even
    when min_clips=1. Profile count eligibility retains a floor of 30 unique
    evaluable clips and never establishes stability or validation. Different
    weapon/gender/format/scope strata are returned separately in by_scope;
    selection_filters can be sent back unchanged, including literal unknowns.
    """
    min_clips = BF.integer(min_clips, 1, 1000000)
    if min_clips is None:
        raise ValueError("min_clips must be a positive integer")
    profile_minimum = max(PROFILE_MIN_UNIQUE_CLIPS, min_clips)
    chosen = {k: None for k in ("tournament_id", "opponent", "bout_id")}
    chosen.update({k: _text(v) for k, v in (filters or {}).items() if k in set(chosen) | set(SCOPE_COLUMNS)})
    data = _manifest(man, name)
    contexts = _contexts(data, name)
    data = _with_scopes(data, contexts)
    data["opponent"] = np.where(data.fotl_name.eq(name), data.fotr_name, data.fotl_name)
    options = {col: sorted({str(v) for v in data[col] if BF.present(v)}) for col in ("tournament_id", "opponent", "bout_id")}
    for col, value in chosen.items():
        if value is not None:
            data = data[data[col].map(lambda v: BF.token(v) if BF.present(v) else "unknown").eq(value)].copy()
    contexts = {bid: ctx for bid, ctx in contexts.items() if bid in set(data.bout_id)}
    stats = _stats(clip_stats_df, video_stats_df, data)
    own = stats[stats.fencer_name.eq(name)].copy()
    processed = set(own.clip_id)
    scopes = data[SCOPE_COLUMNS].drop_duplicates()
    metric_scopes = own[SCOPE_COLUMNS].drop_duplicates()
    mixed = len(scopes) > 1
    mixed_metrics = len(metric_scopes) > 1
    metric_scope = metric_scopes.iloc[0].to_dict() if len(metric_scopes) == 1 else None
    bouts = [_bout_summary(bid, group, contexts[bid], processed) for bid, group in data.groupby("bout_id", sort=False)]
    by_scope = []
    for scope, group in data.groupby(SCOPE_COLUMNS, sort=True, dropna=False):
        ids = set(group.clip_id)
        subset = own[own.clip_id.isin(ids)]
        scope_fields = dict(zip(SCOPE_COLUMNS, scope))
        scoped_metrics = _metric_groups(subset, len(ids), min_clips)
        available = sum(m["value"] is not None for g in scoped_metrics for m in g["metrics"])
        by_scope.append({"scope": scope_fields, "selection_filters": dict(scope_fields),
                         "stature": _stature_block(subset, len(ids), reference_height),
                         "registered_clips": len(ids), "processed_clips": int(subset.clip_id.nunique()),
                         "available_metric_count": available, "selectable": available > 0,
                         "selection_reason": None if available else "no_evaluable_measurements",
                         "metric_groups": scoped_metrics,
                         "outcomes": _outcomes({bid: ctx for bid, ctx in contexts.items() if bid in set(group.bout_id)})})
    warnings = [_warning("sample", "Retrospective selected clips, not full-career or full-bout video coverage; measurements/actions are estimates.",
                         "Clips seleccionados retrospectivamente, no cobertura de carrera ni vídeo completo de asaltos; medidas y acciones estimadas."),
                _warning("reference_unavailable", "No validated reference population is supplied. All reference values and percentiles are unavailable.",
                         "No se aporta población de referencia validada. Valores de referencia y percentiles no disponibles."),
                _warning("cache_validation_delegated", "The caller must validate cache/extraction provenance. Recomputing a legacy NPZ does not revalidate its extraction.",
                         "El llamador debe validar caché y procedencia. Recalcular un NPZ legacy no revalida su extracción.")]
    if len(processed) < profile_minimum:
        warnings.append(_warning("small_sample", f"Only {len(processed)} unique processed clips (< {profile_minimum}). These are descriptive measurements with their own evaluable n, not an established stable profile.",
                                 f"Sólo {len(processed)} clips procesados únicos (< {profile_minimum}). Son medidas descriptivas con su n evaluable, no un perfil estable acreditado."))
    if mixed:
        warnings.append(_warning("mixed_scopes", "Different scopes are not averaged. Select a scope or use by_scope.", "No se promedian alcances distintos. Seleccione un alcance o consulte by_scope."))
    payload = {"schema": "fencingly.analysis.v1", "name": name, "filters": chosen, "language": deepcopy(LANGUAGE),
               "coverage": {"registered_clips": int(data.clip_id.nunique()), "processed_clips": len(processed), "bout_groups": len(bouts),
                            "complete_bouts": sum(b["complete"] for b in bouts), "video_coverage": "fragments",
                            "unassigned_bout_clips": int(data.bout_id.isna().sum())},
               "metric_groups": _metric_groups(own, int(data.clip_id.nunique()), min_clips, mixed_metrics), "metric_scope": metric_scope,
               "stature": _stature_block(own, int(data.clip_id.nunique()), reference_height),
               "actions": _actions(data, stats, name, taxonomy_df), "bouts": bouts, "outcomes": _outcomes(contexts, mixed),
               "by_scope": by_scope, "filter_options": options, "warnings": warnings,
               "provenance": _provenance(provenance, denominator_policy="unique_clips_per_metric", reference_policy="unavailable_without_validated_reference",
                                         requested_min_clips=min_clips, profile_count_minimum=profile_minimum,
                                         profile_stability="not_established_by_descriptive_sample",
                                         unit_conventions={"fraction": "0..1", "%": "0..100_percentage_points", "percentile": "0..100_descriptive_rank"})}
    stature = payload["stature"]
    if stature.get("reference") is not None:
        payload["reference_height"] = deepcopy(stature["reference"])
        payload["provenance"]["reference_height"] = deepcopy(stature["reference"])
        warnings.append(_warning("reference_height_is_not_the_athlete_height",
                                 "A supplied reference height is calibration provenance, not this athlete's measured height. Only the algorithm-estimated stature is reported as a height, and only from a height-free piste-geometry scale.",
                                 "Una altura de referencia aportada es procedencia de calibración, no la altura medida de este tirador. Sólo se informa como altura la estatura estimada por el algoritmo, y sólo desde una escala geométrica de pista libre de altura."))
    if stature.get("value") is None:
        warnings.append(_warning("stature_unavailable",
                                 "No estimated stature is reported for this sample: no clip supports a height-free piste-geometry scale. Inverting a stature-conditioned scale would return the assumed height, not a measurement."
                                 if stature.get("reason") == "no_height_free_scale_support" else
                                 "No estimated stature is reported for this sample: too few clips support a height-free piste-geometry scale.",
                                 "No se informa estatura estimada para esta muestra: ningún clip soporta una escala geométrica de pista libre de altura. Invertir una escala condicionada por una estatura devolvería esa altura supuesta, no una medida."
                                 if stature.get("reason") == "no_height_free_scale_support" else
                                 "No se informa estatura estimada para esta muestra: hay demasiado pocos clips con una escala geométrica de pista libre de altura."))
    return json_safe(payload)


_BOUT_SERIES = [("distance_m", "cs_dist_touch_m"), ("preparation_distance_m", "cs_dist_prep_m"),
                ("arm_extension", "cs_arm_ext_touch"), ("hand_speed", "cs_wrist_speed_p95"),
                ("hip_speed_m_s", "cs_v_peak_fwd_ms"), ("step_length", "fw_step_len_fwd"),
                ("lunge_length", "fw_lunge_len"), ("closing_speed_m_s", "dc_v_close_max_ms")]


def _score_timeline(group, ctx):
    fmt, rec, side, other = ctx["format"], ctx["rec"], ctx["side"], ctx["other"]
    rows = group.to_dict("records")
    pairs = {r["clip_id"]: (BF.integer(r.get("left_score")), BF.integer(r.get("right_score"))) for r in rows}
    points, lookup = [], {}

    def append(left, right, kind, known, reason=None, source="manifest_score"):
        pair = left, right
        ids = [cid for cid, p in pairs.items() if None not in p and p == pair]
        i = len(points)
        point = {"index": i, "for": left if side == "left" else right, "against": right if side == "left" else left,
                 "known": bool(known), "kind": kind, "clip_id": ids[0] if len(ids) == 1 else None, "clip_ids": ids,
                 "score_known": None not in pair, "connect_previous": bool(known and kind in ("single", "double")),
                 "source": source, "reason": reason}
        points.append(point)
        if None not in pair:
            lookup[pair] = i
        return i

    if rec["events"] and not ctx["ambiguous"]:
        append(rec["anchor_left"], rec["anchor_right"], "start" if rec["start_known"] else "observed_start", False,
               source=fmt["start_source"] if rec["start_known"] else "first_observed_score")
        for e in rec["events"]:
            i = append(e["end_left"], e["end_right"], e["kind"], e["known"], "unobserved_score_increments" if e["kind"] == "gap" else None)
            points[i].update(delta_for=e[side + "_delta"], delta_against=e[other + "_delta"])
    elif rows and not ctx["ambiguous"]:
        for r in rows:
            pair = pairs[r["clip_id"]]
            if None not in pair and pair not in lookup:
                append(*pair, "observed_start" if len(rows) == 1 and not rec["ambiguous"] and not rec["n_invalid"] else "gap", False,
                       "score_order_unresolved" if rec["ambiguous"] or rec["n_invalid"] else "start_not_observed")
    clip_indices = {}
    for r in rows:
        cid, pair = r["clip_id"], pairs[r["clip_id"]]
        if None not in pair and pair in lookup:
            clip_indices[cid] = lookup[pair]
        else:
            i = append(*pair, "gap", False, "missing_or_conflicting_score")
            points[i].update(clip_id=cid, clip_ids=[cid])
            clip_indices[cid] = i
    return points, clip_indices


def build_bout_analysis(bout_id, fencer, man, clip_stats_df=None, video_urls=None, *, video_stats_df=None, provenance=None):
    """Exact-ID bout view. The axis is ordinal, never concatenated clip time."""
    source = _frame(man)
    if "bout_id" in source and source.bout_id.map(BF.present).all():
        source = source[source.bout_id.map(BF.token).eq(str(bout_id))].copy()
    data = _manifest(source, fencer)
    data = data[data.bout_id.eq(str(bout_id))].copy()
    warnings = [_warning("fragments", "Selected video fragments do not establish full-bout video coverage.", "Los fragmentos seleccionados no acreditan cobertura de vídeo del asalto completo.")]
    payload = {"schema": "fencingly.bout.v1", "bout_id": bout_id, "fencer": fencer, "opponent": None, "format": "unknown",
               "complete": False, "outcome_known": False, "result": None, "video_coverage": "fragments", "axis": "observed_event_index",
               "score_points": [], "clips": [], "series": [], "warnings": warnings,
               "provenance": _provenance(provenance, score_source="manifest_after_touch_scores", ordering="ordinal_score_evidence_not_clip_seconds")}
    if data.empty:
        payload.update(status="unavailable", reason="bout_not_found")
        return json_safe(payload)
    ctx = _context(data, fencer)
    if ctx["ambiguous"]:
        payload.update(status="unavailable", reason="ambiguous_bout_id")
        warnings.append(_warning("ambiguous_bout_id", "This exact ID has conflicting tournament, opponent, side or weapon identities.", "Este ID exacto tiene identidades contradictorias de torneo, rival, lado o arma."))
        return json_safe(payload)
    data = _with_scopes(data, {bout_id: ctx})
    stats = _stats(clip_stats_df, video_stats_df, data)
    own = stats[stats.fencer_name.eq(fencer)]
    processed = set(own.clip_id)
    summary = _bout_summary(bout_id, data, ctx, processed)
    payload.update({k: v for k, v in summary.items() if k != "id"})
    payload.update(status="available", reason=None, score_points=[])
    score_points, indices = _score_timeline(data, ctx)
    payload["score_points"] = score_points
    clips = [{"clip_id": r["clip_id"], "index": indices[r["clip_id"]], "video_url": (video_urls or {}).get(r["clip_id"]),
              "touch": _text(r.get("touch")), "processed": r["clip_id"] in processed, "source": "manifest_clip",
              "motion_url": "/api/clips/" + str(r["clip_id"]) + "/motion"} for r in data.to_dict("records")]
    clips.sort(key=lambda c: (c["index"], c["clip_id"]))
    payload["clips"] = clips
    by_clip = {r["clip_id"]: r for r in own.to_dict("records")}
    specs = {s["key"]: s for s in _METRICS}
    for key, metric_key in _BOUT_SERIES:
        spec = specs[metric_key]
        points = []
        for c in clips:
            value, reason = _value(by_clip.get(c["clip_id"], {}), spec)
            points.append({"index": c["index"], "value": value, "clip_id": c["clip_id"], "n": int(value is not None),
                           "segment": c["clip_id"], "connect_previous": False, "reason": reason})
        present = any(p["value"] is not None for p in points)
        payload["series"].append({"key": key, "metric_key": metric_key, "label": deepcopy(spec["label"]), "definition": deepcopy(spec["definition"]),
                                  "unit": spec["unit"], "status": "estimated" if present else "unavailable", "points": points,
                                  "source": spec["source"], "reason": None if present else "no_evaluable_measurements",
                                  "provenance": {"column": spec["column"], "denominator": "unique_clip_fencer", "render": "discrete_points"}})
    payload["outcomes"] = _outcomes({bout_id: ctx})
    if ctx["rec"]["n_gaps"] or ctx["rec"]["ambiguous"] or ctx["rec"]["n_invalid"]:
        warnings.append(_warning("score_gaps", "Unknown score intervals are not expanded into invented ordered touches.", "Los intervalos de marcador desconocidos no se expanden en tocados con orden inventado."))
    return json_safe(payload)


def _image_size(meta):
    size = meta.get("size")
    if isinstance(size, (list, tuple, np.ndarray)) and len(size) >= 2:
        w, h = _number(size[0]), _number(size[1])
        if w and h and w > 0 and h > 0:
            return w, h, w / h
    return None, None, None


def _motion_scale(prepared, row, aspect):
    """Existing CAL body estimator, separately per supported camera segment.

    No group/camera assumption, numeric-range heuristic, clipping, height lookup,
    or claim of independent calibration. Supplied scales also remain estimates.
    """
    from . import calibration as CAL
    poses = np.asarray(prepared["poses"], float).copy()
    rel = prepared["time_reliability"]
    poses[~np.asarray(rel["joint_supported"], bool)] = np.nan
    ids = np.asarray(rel["segment_id"])
    values = np.full(len(poses), np.nan)
    provenance = []
    per_segment = row.get("scale_by_segment")
    per_segment = per_segment if isinstance(per_segment, Mapping) else {}
    scalar = _number(row.get("m_per_x", row.get("cs_m_per_x")))
    gender = {"F": "female", "M": "male"}.get(row.get("gender"), row.get("gender"))
    height = CAL.HEIGHT_M.get(gender, CAL.HEIGHT_M[None])
    for seg in np.unique(ids):
        mask = ids == seg
        supplied = per_segment.get(str(int(seg)), per_segment.get(int(seg)))
        if isinstance(supplied, Mapping):
            scale = _number(supplied.get("m_per_x"))
            method = _text(supplied.get("method")) or "supplied_unverified"
        else:
            scale = _number(supplied)
            method = "supplied_unverified"
        if scale is None and len(np.unique(ids)) == 1 and scalar is not None:
            scale, method = scalar, _text(row.get("scale_method", row.get("cs_scale_method"))) or "supplied_unverified"
        if scale is None and aspect is not None and mask.any():
            with _warnings.catch_warnings():
                _warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning,
                                         module=r"fencingly_v2\.calibration")
                result = CAL.body_scale(poses[mask], aspect, {s: (height, "gender") for s in ("L", "R")})
            scale, method = _number(result.get("m_per_x")), result.get("method")
        if scale is not None and scale <= 0:
            scale = None
        if scale is not None:
            values[mask] = scale
        provenance.append({"segment": int(seg), "m_per_image_width": scale, "method": method,
                           "status": "estimated" if scale is not None else "unavailable",
                           "reason": "independent_scale_validation_unavailable" if scale is not None else "no_usable_scale",
                           "assumed_height_m": height if method == "body_gender" else None,
                           "height_source": "gender_mean" if gender in ("female", "male") else "unspecified_gender_mean"})
    return values, provenance


def _graph_segments(source_segments, usable):
    """Gap identity survives downsampling even when a null point is omitted."""
    ids = np.asarray(source_segments)
    ok = np.asarray(usable, bool)
    breaks = np.ones(len(ids), bool)
    if len(ids) > 1:
        breaks[1:] = (ids[1:] != ids[:-1]) | ~ok[1:] | ~ok[:-1]
    return np.cumsum(breaks).astype(int) - 1


def _sample_indices(n, limit, touch, segments, masks):
    if n <= limit:
        return np.arange(n, dtype=int)
    required = {0, n - 1}
    if touch is not None:
        required.add(int(touch))
    edges = set()
    for mask in [np.asarray(segments)] + [np.asarray(m, dtype=int) for m in masks]:
        changes = np.flatnonzero(mask[1:] != mask[:-1]) + 1
        edges.update(changes.tolist())
        edges.update((changes - 1).tolist())
    edges -= required
    budget = limit - len(required)
    ordered = sorted(edges)
    if len(ordered) > budget:
        edges = {ordered[i] for i in np.linspace(0, len(ordered) - 1, budget, dtype=int)}
    selected = required | edges
    remaining = [i for i in range(n) if i not in selected]
    budget = limit - len(selected)
    if budget > 0:
        selected.update(remaining[i] for i in np.linspace(0, len(remaining) - 1, budget, dtype=int))
    return np.asarray(sorted(selected), dtype=int)


def _motion_definitions():
    definitions = [
        ("distance_m", "dist", "m", "scale", False, localized("Hip separation (estimated)", "Separación de caderas (estimada)"),
         localized("Horizontal right-minus-left hip separation using a per-camera unverified body scale. Not blade-tip or contact distance.", "Separación horizontal de caderas derecha-menos-izquierda con escala corporal no verificada por cámara. No distancia de punta ni contacto.")),
        ("distance_image_width", "dist", "image_width", None, False, localized("Hip separation (image widths)", "Separación de caderas (anchos de imagen)"),
         localized("Signed horizontal right-minus-left hip separation in image-width fractions. A negative value may indicate crossing or identity error.", "Separación horizontal con signo derecha-menos-izquierda en fracciones del ancho de imagen. Un valor negativo puede indicar cruce o error de identidad.")),
    ]
    for side in ("L", "R"):
        definitions.extend([
            (f"{side}_arm_extension", f"{side}_arm_ext", "torso_length", None, True, localized(f"{side} arm extension", f"{side} extensión de brazo"),
             localized("Isotropic shoulder-wrist distance of the geometrically selected forward arm, divided by segment torso scale; not verified handedness.", "Distancia isótropa hombro-muñeca del brazo adelantado seleccionado geométricamente dividida por escala de torso del segmento; no lateralidad verificada.")),
            (f"{side}_hand_speed", f"{side}_wrist_speed", "torso_length/s", None, True, localized(f"{side} hand speed", f"{side} velocidad de mano"),
             localized("Magnitude of finite-difference hand velocity relative to the hip in torso units, not absolute blade-tip speed.", "Módulo de velocidad de mano relativa a cadera por diferencias finitas en unidades de torso; no velocidad absoluta de punta.")),
            (f"{side}_hand_height", f"{side}_wrist_y", "torso_length", "negate", True, localized(f"{side} hand height", f"{side} altura de mano"),
             localized("Forward wrist height relative to the hip; positive upward, in torso lengths.", "Altura de la muñeca adelantada respecto a cadera; positiva hacia arriba, en longitudes de torso.")),
            (f"{side}_hip_velocity", f"{side}_hip_vx", "image_width/s", None, False, localized(f"{side} hip velocity", f"{side} velocidad de cadera"),
             localized("Signed horizontal hip velocity, pan-compensated only where supplied; positive toward the opponent, not image-right for both sides.", "Velocidad horizontal de cadera con signo, compensada por paneo sólo si se aporta; positiva hacia el rival, no a la derecha de imagen para ambos lados.")),
            (f"{side}_hip_velocity_m_s", f"{side}_hip_vx", "m/s", "scale", False, localized(f"{side} hip velocity (estimated m/s)", f"{side} velocidad de cadera (m/s estimados)"),
             localized("Hip velocity toward the opponent times an unverified per-camera metre scale; camera compensation is disclosed separately.", "Velocidad de cadera hacia el rival por escala métrica no verificada por cámara; la compensación de cámara se declara por separado.")),
            (f"{side}_front_foot_velocity", f"{side}_front_ank_vx", "torso_length/s", None, True, localized(f"{side} front-foot velocity", f"{side} velocidad de pie delantero"),
             localized("Geometrically selected forward ankle velocity relative to the hip, in torso lengths per second; not speed along the piste.", "Velocidad del tobillo adelantado seleccionado geométricamente respecto a cadera, en torsos por segundo; no velocidad sobre la pista.")),
            (f"{side}_foot_separation", f"{side}_stance_width", "torso_length", None, True, localized(f"{side} foot separation", f"{side} separación de pies"),
             localized("Horizontal front-minus-back ankle separation in torso units; different normalization from footwork's leg units.", "Separación horizontal tobillo delantero-menos-trasero en torsos; normalización distinta a las unidades de pierna de footwork.")),
            (f"{side}_light", "light_red_L" if side == "L" else "light_green_R", "binary", "light", False, localized(f"{side} coloured light", f"{side} luz de color"),
             localized("Recorded coloured-overlay channel. Only independently observed light samples are shown; it is not a contact timestamp.", "Canal de color del marcador registrado. Sólo se muestran muestras de luz observadas independientemente; no es tiempo de contacto.")),
            (f"{side}_white_light", f"light_white_{side}", "binary", "light", False, localized(f"{side} white light", f"{side} luz blanca"),
             localized("Recorded white-overlay channel with its own observation mask, independent of pose availability.", "Canal blanco del marcador registrado con su máscara de observación propia, independiente de la disponibilidad de pose.")),
        ])
    return definitions


def _native_light_series(series, sample, origin, limit):
    """Keep native lamp observations at their own timestamps, not pose cadence.

    Unlike pose, lights must not lose genuine observations to duplicate removal
    or an incommensurate 30-Hz grid. Consumers align all curves by t, not by index.
    Prepared-only samples retain their existing conservative observation masks.
    """
    if sample.get("prepared") or sample.get("light_observed") is None:
        return
    from . import sample_time as ST
    plan = ST._time_plan(sample)
    times = plan["raw_time_s"]
    lights = np.asarray(sample["lights"], float)
    observed = np.asarray(sample["light_observed"], bool)
    if lights.shape != (len(times), 4) or observed.shape != lights.shape:
        raise ValueError("native lights and observation mask must align with source timestamps")
    segments = np.asarray(plan["segments"], int)
    if len(times):
        segments = np.cumsum(np.r_[0, (segments[1:] != segments[:-1]) | (np.diff(times) > ST.MAX_INTERP_GAP_S + 1e-9)])
    source = (sample.get("meta") or {}).get("light_channels_source")
    inferred = source == "touch_onset_latched"
    channels = {"L_light": 0, "R_light": 1, "L_white_light": 2, "R_white_light": 3}
    for signal in series:
        if signal["key"] not in channels:
            continue
        ch = channels[signal["key"]]
        values = lights[:, ch]
        usable = observed[:, ch] & np.isfinite(values) & np.isin(values, (0, 1)) & (not inferred)
        graph_ids = _graph_segments(segments, usable)
        ids = _sample_indices(len(times), limit, None, segments, [usable, np.where(usable, values, -1)])
        signal["points"] = [{"t": round(float(times[i] - origin), 6), "value": float(values[i]) if usable[i] else None,
                             "observed": bool(usable[i]), "supported": bool(usable[i]), "segment": int(graph_ids[i]),
                             "break_before": j == 0 or graph_ids[i] != graph_ids[ids[j - 1]]} for j, i in enumerate(ids)]
        signal["status"] = "observed" if usable.any() else "unavailable"
        signal["reason"] = None if usable.any() else "inferred_light_channel_not_observed" if inferred else "no_observed_light_samples"
        signal["provenance"].update(measurement_path="sample.lights_with_light_observed", time_grid="source_observations",
                                    n_total=len(times), n_observed=int(usable.sum()), n_supported=int(usable.sum()),
                                    n_missing=int((~usable).sum()), channel_source=source,
                                    observed_definition="native_recorded_light_sample_not_pose_mask", interpolation_added=False)


def _raw_motion_timing(sample, origin, aspect, row):
    """Optional raw-only adapter to the independent timing helper.

    A threshold-crossing bracket is an approximate physical signal event, not
    attack onset or a referee decision. No densified sample is called observed.
    """
    try:
        timing_module = importlib.import_module(".motion_timing", __package__)
    except ImportError:
        return {"status": "unavailable", "reason": "motion_timing_module_unavailable", "events": []}
    if sample.get("prepared") or aspect is None:
        return {"status": "unavailable", "reason": "raw_samples_and_aspect_required", "events": []}
    from . import features as F, sample_time as ST
    if not callable(getattr(timing_module, "onset_intervals", None)) or not callable(getattr(timing_module, "compare_onsets", None)):
        return {"status": "unavailable", "reason": "motion_timing_api_unavailable", "events": []}
    plan = ST._time_plan(sample)
    times = plan["raw_time_s"]
    p = F.sanitize_poses(sample["poses"])
    raw_source = sample.get("source")
    if raw_source is None or np.shape(raw_source) != (len(times), 2):
        return {"status": "unavailable", "reason": "raw_pose_provenance_required", "events": []}
    genuine = np.isin(np.asarray(raw_source), (0, 1, 4)) & plan["raw_valid"][:, None]
    dup = np.asarray(sample.get("dup") if sample.get("dup") is not None else np.zeros(len(times)), bool).copy()
    if len(dup):
        dup[0] = False
    genuine &= ~dup[:, None]
    meta = sample.get("meta") or {}
    fps = _number(meta.get("fps"))
    source_fps = _number(meta.get("src_fps"))
    if fps is None or fps <= 0:
        return {"status": "unavailable", "reason": "raw_cadence_required", "events": []}
    cadence = max(1 / fps, 1 / source_fps if source_fps and source_fps > 0 else 0)
    jitter = _number(row.get("timestamp_jitter_s"))
    if jitter is not None and jitter < 0:
        raise ValueError("timestamp_jitter_s must be nonnegative")
    threshold = _number(row.get("motion_extension_threshold"))
    threshold = 1.0 if threshold is None else threshold
    selected, intervals, events = {}, {}, []
    for i, side in enumerate(("L", "R")):
        coords = p[:, i, :, :2].astype(float) * [aspect, 1.0]
        torso = np.linalg.norm(np.mean(coords[:, [5, 6]], axis=1) - np.mean(coords[:, [11, 12]], axis=1), axis=1)
        facing = 1 if side == "L" else -1
        wrist = np.where(facing * (coords[:, 10, 0] - coords[:, 9, 0]) >= 0, 10, 9)
        shoulder = np.where(wrist == 10, 6, 5)
        n = np.arange(len(times))
        distance = np.linalg.norm(coords[n, wrist] - coords[n, shoulder], axis=1)
        signal = np.divide(distance, torso, out=np.full(len(times), np.nan), where=np.isfinite(torso) & (torso > .001))
        usable = genuine[:, i] & F.keypoint_mask(p)[:, i, [5, 6, 9, 10, 11, 12]].all(axis=1) & np.isfinite(signal)
        ids = np.asarray(plan["segments"], int)
        result = timing_module.onset_intervals(times, signal, threshold, valid=usable, observed=usable, segment_id=ids,
                                              identity_id=wrist, raw_cadence_s=cadence, clock_id="clip_source_clock",
                                              timestamp_jitter_s=jitter or 0., event_key="arm_extension_threshold")
        selected[side] = result[0] if result else None
        intervals[side] = []
        for onset in result[:32]:
            info = onset.to_dict()
            for field in ("lower_s", "upper_s", "available_at_s"):
                if info[field] is not None:
                    info[field] -= origin
            info["evidence_times_s"] = [t - origin for t in info["evidence_times_s"]]
            intervals[side].append(info)
            if onset.status == "bounded":
                events.append({"key": "arm_extension", "side": side, "start": info["lower_s"], "end": info["upper_s"],
                               "label": localized("Estimated arm-extension threshold crossing", "Cruce estimado del umbral de extensión de brazo"),
                               "status": "estimated", "source": "raw_pose_threshold_bracket", "reason": onset.reason,
                               "interval_kind": onset.interval_kind, "available_at_s": info["available_at_s"],
                               "raw_resolution_s": cadence})
    comparison = timing_module.compare_onsets(selected["L"], selected["R"])
    return {"status": "estimated", "reason": "unvalidated_pose_threshold_not_anatomical_or_referee_onset", "events": events,
            "onsets": intervals, "comparison": comparison,
            "provenance": {"threshold": threshold, "threshold_unit": "instantaneous_torso_length", "default_threshold": threshold == 1.,
                           "selection": "first_observed_candidate_in_window_including_censored", "preprocessing": "raw_per_frame_ratio_no_smoothing",
                           "raw_resolution_s": cadence, "timestamp_jitter_s": jitter, "unmodelled_timing_error": jitter is None,
                           "identity_id_kind": "geometrically_selected_coco_wrist_index_not_fencer_identity",
                           "identity_validation": "unavailable", "fie_priority": None}}


def _injected_timing(value):
    """Validate caller-enriched intervals, without manufacturing fallback onsets."""
    if not isinstance(value, Mapping):
        raise ValueError("motion_timing must be a mapping in the payload's relative time axis")
    result = deepcopy(dict(value))
    events = []
    for item in result.get("events", []):
        lo, hi = _number(item.get("start")), _number(item.get("end"))
        if lo is None or hi is None or hi < lo or item.get("side") not in ("L", "R"):
            continue
        event = dict(item)
        event.update(start=lo, end=hi, status="estimated")
        event.setdefault("label", localized("Estimated motion onset", "Inicio estimado de movimiento"))
        event.setdefault("source", "caller_supplied_onset_interval")
        events.append(event)
    result["events"] = events
    return result


def _anchor_semantics(time_origin):
    declared = time_origin == "touch"
    label = localized("Declared event/light anchor (t = 0)", "Ancla declarada del evento/luz (t = 0)") if declared else localized("Window start (no declared event anchor)", "Inicio de ventana (sin ancla declarada del evento)")
    description = localized(
        "Zero is the declared event/light anchor, using an observed light timestamp when available, not the exact physical contact time. Apparatus and overlay delays are unknown; no constant-delay correction is applied.",
        "El cero es el ancla declarada del evento/luz, con el tiempo de luz observado cuando existe, no el instante exacto de contacto físico. Los retardos del aparato y del marcador son desconocidos; no se aplica una corrección constante.") if declared else localized(
        "Zero is the start of the prepared window because no usable declared event anchor is available, not an exact physical contact time. Apparatus and overlay delays are unknown; no constant-delay correction is applied.",
        "El cero es el inicio de la ventana preparada porque no hay ancla declarada del evento utilizable, no un instante exacto de contacto físico. Los retardos del aparato y del marcador son desconocidos; no se aplica una corrección constante.")
    return label, {"kind": "declared_event_or_light_anchor" if declared else "window_start", "description": description,
                   "physical_contact_time_known": False, "physical_contact_time_s": None,
                   "apparatus_delay_s": None, "overlay_delay_s": None, "delay_correction_applied": False,
                   "constant_offset_applied_s": None}


def build_clip_motion(sample, row=None, video_url=None, *, max_frames=180, motion_timing=None, provenance=None):
    """Compact 2D pose replay and gapped measurement series on the prepared axis.

    ``fps`` describes the prepared grid, ``source_fps`` the container. Timestamps
    remain physical seconds after decimation. ``observed`` and ``supported`` are
    separate provenance masks; estimated frames are not promoted to observations.
    Only D.prepare_sample's existing short, supported interpolation is used. The
    builder and renderer must not interpolate extra frames or bridge segments.
    """
    from . import dataset as D, rules_fie as RF, sample_time as ST
    limit = BF.integer(max_frames, 3, 10000000)
    if limit is None:
        raise ValueError("max_frames must be an integer >= 3")
    limit = min(limit, 300)
    row = {} if row is None else dict(row)
    meta = dict(sample.get("meta") or {})
    prepared = D.prepare_sample(sample)
    times = np.asarray(prepared["time_s"], float)
    rel = prepared["time_reliability"]
    n = len(times)
    width, height, aspect = _image_size(meta)
    fps = float(prepared["prepared_fps"])
    touch = prepared.get("touch_frame")
    if touch is None:
        explicit = BF.integer(meta.get("analysis_touch_frame"), 0, max(0, n - 1))
        touch = explicit if explicit is not None and n else None
    origin = float(times[touch]) if touch is not None else float(times[0]) if n else 0.
    relative = times - origin
    time_origin = "touch" if touch is not None else "window_start"
    time_origin_label, anchor_semantics = _anchor_semantics(time_origin)
    source_segments = np.asarray(rel["segment_id"], int)
    warnings = [_warning("pose_2d_estimate", "2D detector keypoints, not 3D simulation or independently validated anatomy. No replay interpolation is added.",
                         "Keypoints 2D del detector, no simulación 3D ni anatomía validada independientemente. No se añade interpolación al replay."),
                _warning("timing_not_priority", "Physical signal-onset brackets and overlapping intervals do not determine FIE simultaneity or priority.",
                         "Los intervalos de inicio de señales físicas y sus solapamientos no determinan simultaneidad ni prioridad FIE."),
                {"code": "anchor_not_contact", "message": deepcopy(anchor_semantics["description"])}]
    if touch is None:
        warnings.append(_warning("window_relative", "No usable declared touch anchor; times are relative to the window start.", "Sin ancla declarada utilizable de tocado; tiempos relativos al inicio de ventana."))
    if aspect is None:
        warnings.append(_warning("image_size_missing", "Image dimensions are missing; aspect-dependent geometry and body-scale metres are unavailable.", "Faltan dimensiones de imagen; no hay geometría dependiente del aspecto ni metros por escala corporal."))
    if n:
        X, _valid, names = RF.sample_features(sample)
        mask_data = D.to_feature_data(sample, context=False)
        if len(X) != n or names != mask_data["names"]:
            raise ValueError("measurement features and prepared timeline are not aligned")
        observed_mask = np.asarray(mask_data["observed_mask"], bool)
    else:
        names, X, observed_mask = [], np.empty((0, 0)), np.empty((0, 0), bool)
    positions = {name: i for i, name in enumerate(names)}
    scales, scale_info = _motion_scale(prepared, row, aspect)
    signals = []
    for key, feature, unit, transform, needs_aspect, label, definition in _motion_definitions():
        j = positions.get(feature)
        values = np.array(X[:, j], float, copy=True) if j is not None else np.full(n, np.nan)
        observed = observed_mask[:, j].copy() if j is not None else np.zeros(n, bool)
        light = transform == "light"
        reason = None
        if light:
            ch = {"light_red_L": 0, "light_green_R": 1, "light_white_L": 2, "light_white_R": 3}[feature]
            observed = np.asarray(rel["light_observed"][:, ch], bool).copy()
            if meta.get("light_channels_source") == "touch_onset_latched":
                values[:] = np.nan
                observed[:] = False
                reason = "inferred_light_channel_not_observed"
        elif transform == "scale":
            values *= scales
        elif transform == "negate":
            values = -values
        if needs_aspect and aspect is None:
            values[:] = np.nan
            reason = "image_aspect_unavailable"
        usable = np.isfinite(values)
        observed &= usable
        graph_ids = _graph_segments(source_segments, usable)
        if not usable.any() and reason is None:
            reason = "no_observed_light_samples" if light else "no_usable_scale" if transform == "scale" and not np.isfinite(scales).any() else "no_supported_feature_samples"
        status = "observed" if light and usable.any() else "estimated" if usable.any() else "unavailable"
        signal_provenance = {"feature": feature, "measurement_path": "rules_fie.sample_features", "observed_definition": "feature_support_from_genuine_observations",
                             "supported_definition": "finite_measurement_with_original_short_gap_support", "interpolation_added": False,
                             "segment_definition": "camera_boundary_or_unsupported_signal_gap", "time_grid": "prepared_measurements", "n_total": n,
                             "coordinate_space": prepared["meta"].get("pose_coordinate_space"),
                             "camera_compensation": "supplied_estimate" if prepared["meta"].get("pose_coordinate_space") == "pan_compensated" else "unavailable",
                             "n_observed": int(observed.sum()), "n_supported": int(usable.sum()), "n_missing": int((~usable).sum())}
        if transform == "scale":
            signal_provenance.update(independent_scale_validation=False, scales=scale_info)
        if light:
            signal_provenance.update(channel_source=meta.get("light_channels_source"), independent_of_pose_mask=True)
        signals.append({"key": key, "label": label, "definition": definition, "unit": unit, "status": status,
                        "source": "recorded_light_channel" if light else "pose_estimate", "reason": reason, "provenance": signal_provenance,
                        "_values": values, "_observed": observed, "_usable": usable, "_segments": graph_ids})
    image = prepared.get("poses_image")
    image_source = "prepared.poses_image"
    if sample.get("prepared") and image is None and meta.get("pose_coordinate_space") == "image_normalized":
        image = prepared["poses"]
        image_source = "prepared.poses_declared_image_space"
    if not sample.get("prepared") and meta.get("pose_coordinate_space", "image_normalized") not in ("image_normalized", "image"):
        image = None
    image_available = image is not None and np.shape(image) == (n, 2, 17, 3)
    if not image_available:
        warnings.append(_warning("image_coordinates_unavailable", "Only non-image-space poses are available; no image-space replay is fabricated.", "Sólo hay poses fuera del espacio de imagen; no se fabrica un replay en coordenadas de imagen."))
        image = np.full((n, 2, 17, 3), np.nan)
    else:
        image = np.array(image, float, copy=True)
    joint_supported = np.asarray(rel["joint_supported"], bool) & np.isfinite(image).all(axis=-1)
    joint_observed = np.asarray(rel["joint_observed"], bool) & joint_supported
    image[~joint_supported, :2] = np.nan
    image[..., 2] = np.where(joint_supported, image[..., 2], 0.)
    pose_ok = joint_supported.any(axis=(1, 2))
    pose_segments = _graph_segments(source_segments, pose_ok)
    indices = _sample_indices(n, limit, touch, source_segments, [s["_usable"] for s in signals] + [pose_ok])
    series = []
    for signal in signals:
        values, observed, usable, graph_ids = (signal.pop(k) for k in ("_values", "_observed", "_usable", "_segments"))
        signal["points"] = [{"t": round(float(relative[i]), 6), "value": round(float(values[i]), 6) if usable[i] else None,
                             "observed": bool(observed[i]), "supported": bool(usable[i]), "segment": int(graph_ids[i]),
                             "break_before": j == 0 or graph_ids[i] != graph_ids[indices[j - 1]]}
                            for j, i in enumerate(indices)]
        series.append(signal)
    _native_light_series(series, sample, origin, limit)
    frames = [{"t": round(float(relative[i]), 6), "left": np.round(image[i, 0], 5).tolist(), "right": np.round(image[i, 1], 5).tolist(),
               "observed": joint_observed[i].any(axis=1).tolist(), "supported": joint_supported[i].any(axis=1).tolist(),
               "joint_observed": joint_observed[i].tolist(), "joint_supported": joint_supported[i].tolist(),
               "segment": int(pose_segments[i]), "camera_segment": int(source_segments[i]), "frame_index": int(i)} for i in indices]
    timing = _injected_timing(motion_timing) if motion_timing is not None else _raw_motion_timing(sample, origin, aspect, row)
    if timing.get("status") == "unavailable":
        warnings.append(_warning("motion_onsets_unavailable", "Motion-onset intervals are unavailable; no zero-time onset is substituted.", "Intervalos de inicio de movimiento no disponibles; no se sustituyen por un inicio en cero."))
    if "camera_cuts" in rel["flags"] or "long_gap" in rel["flags"]:
        warnings.append(_warning("discontinuous_sample", "Camera boundaries and unsupported gaps break every plotted line and replay segment.", "Los cambios de cámara y huecos sin soporte cortan las líneas y segmentos de replay."))
    source_fps = _number(meta.get("fps"))
    payload = {"schema": "fencingly.motion.v1", "clip_id": _text(meta.get("clip_id")) or _text(row.get("clip_id")), "video_url": video_url,
               "time_unit": "s", "time_origin": time_origin, "time_origin_label": time_origin_label, "fps": fps, "source_fps": source_fps,
               "series": series, "pose": {"space": "image_normalized", "width": width, "height": height, "aspect": aspect,
                                          "status": "estimated" if image_available and pose_ok.any() else "unavailable",
                                          "reason": None if image_available and pose_ok.any() else "image_coordinates_or_supported_keypoints_unavailable",
                                          "links": deepcopy(COCO_LINKS), "keypoints": list(COCO_KEYPOINTS), "frames": frames,
                                          "orientation": {"x_positive": "image_right", "y_positive": "image_down", "mirrored": False,
                                                          "canonicalized": False, "side_indices": {"L": 0, "R": 1}, "handedness_verified": False},
                                          "interpolate": False, "confidence_min": .3},
               "events": timing.get("events", []), "motion_timing": timing, "warnings": warnings,
               "provenance": _provenance(provenance, time_source=rel["time_source"], time_flags=list(rel["flags"]), anchor_semantics=anchor_semantics,
                                         touch_time_s=origin if touch is not None and rel["absolute_time"] else None,
                                         window_start_time_s=float(times[0]) if n and rel["absolute_time"] else None,
                                         window_end_time_s=float(times[-1]) if n and rel["absolute_time"] else None,
                                         source_fps_kind="container_fps", estimated_source_cadence_fps=_number(meta.get("src_fps")),
                                         temporal_version=meta.get("temporal_version"), prepared_temporal_version=ST.TEMPORAL_VERSION,
                                         pose_support_policy=ST.POSE_SUPPORT_POLICY, interpolation_added=False,
                                         preparation_resampling="existing_D_prepare_short_supported_linear_policy",
                                         interpolation_added_after_preparation=False,
                                         touch_anchor_source="declared_sample_time" if prepared.get("touch_frame") is not None else "analysis_touch_frame" if touch is not None else None,
                                         touch_anchor_validation="not_independently_validated" if touch is not None else "unavailable",
                                         extraction_validation="not_revalidated_by_builder", source_frame_count=len(sample["poses"]),
                                         prepared_frame_count=n, returned_frame_count=len(indices), max_frames=limit,
                                         sampling="original_prepared_timestamps_boundary_aware_subset", image_source=image_source if image_available else None)}
    return json_safe(payload)
