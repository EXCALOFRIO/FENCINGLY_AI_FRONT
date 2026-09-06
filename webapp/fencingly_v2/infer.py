"""Inferencia sobre un clip nuevo: luces -> ventana -> poses -> rasgos -> modelo (TTA por simetria) + reglas FIE.
Devuelve la decision, como se tomo (aparato / modelo), la explicacion por reglas, la atencion temporal y un frame con
los esqueletos en el tocado (para la web)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from . import lights as L, pose as P, video as V, audio as AU, dataset as D, dupdetect as DD, rules_fie as RF
from . import lights_generic as LG, feature_contract as FC, pipeline as PL, sample_time as ST
from .augment import SKELETON


def process_new_clip(path: str | Path, extractor, wav_dir: str | Path | None = None) -> dict | None:
    """Ejecuta el pipeline de datos sobre un clip suelto y devuelve un `sample` (como load_sample) + luces + frames."""
    r = LG.analyze_any(path, clock=True)
    if r.get("f_touch") is None:
        return {"error": "sin luces detectadas (replay / revision de video / overlay desconocido)", "lights": r}
    f0, f1 = L.window(r)
    out = P.extract_clip(extractor, path, f0, f1)
    if "error" in out["meta"]:
        return {"error": out["meta"]["error"], "lights": r}
    frames = out["_frames"]
    n = PL.validate_output(out, frames)
    if n == 0:
        return {"error": "ventana decodificada vacia", "lights": r}
    f1_requested = f1; f1 = f0 + n
    channels, observed, channel_source = PL.light_channels(r, f0, f1)
    pan = PL.estimate_pan_segmented(frames, out["meta"].get("cuts")) / r["size"][0]
    dup, dd = DD.duplicate_frames_v2(frames)
    audio = None
    if wav_dir is not None:
        try:
            audio = AU.clip_audio_features(path, wav_dir, r["fps"], f0, f1)
        except Exception:
            audio = None
    sample = {"poses": out["poses"], "boxes": out["boxes"], "source": out["source"], "lights": channels, "pan": pan, "dup": dup,
              "time_s": (f0 + np.arange(n, dtype=np.float64)) / r["fps"], "light_observed": observed,
              "audio": audio, "meta": {"fps": r["fps"], "f0": f0, "f1": f1, "clip_id": Path(path).stem, "size": r["size"],
                                       "src_fps": (r["fps"] * dd["src_ratio"] if dd.get("mode") == "regular" else None), "t_touch_s": r["t_touch_s"],
                                       "f_touch": r.get("f_touch"), "f_allez": r.get("f_allez"), "window_source": r.get("window_source"),
                                       "pre_s_eff": (r["f_touch"] - f0) / r["fps"], "dup_mode": dd.get("mode"), "dup_period": dd.get("period")}}
    sample["meta"].update(PL.temporal_metadata(r, f0, f1, out, PL.pipeline_config(), f1_requested))
    sample["meta"]["light_channels_source"] = channel_source
    return {"sample": sample, "lights": r, "frames": frames, "coverage": out["meta"]["coverage"]}


@torch.no_grad()
def model_probs(model, sample: dict, T_max: int | None = None, *, allow_legacy: bool = False,
                legacy_contract: dict | None = None) -> tuple[np.ndarray | None, np.ndarray | None, list[str]]:
    """TTA con mascaras reales; (None,None,names) si no hay observaciones utilizables, sin llamar a la red."""
    c = FC.resolve_contract(model, T_max, allow_legacy=allow_legacy, legacy_contract=legacy_contract)
    T_max = c["temporal"]["T_max"]
    temperature = FC.resolve_temperature(model)
    if FC.model_training_skipped(model):
        return None, None, c["feature_names"]
    FC.validate_sample(sample)
    views = [D.to_feature_data(sample, flip=flip) for flip in (False, True)]
    names = views[0]["names"]
    norm = getattr(model, "normalizer", None); dev = next(model.parameters()).device; model.eval()
    from .portable_contract import validate_prediction_request
    validate_prediction_request(model, dev, norm, temperature)
    batches = []
    for data in views:
        FC.validate_features(data["X"], data["names"], c)
        Xp, Mk = D.pad_batch([D.normalize_feature_data(data, norm)], T_max, masks=[data["valid"]])
        if not bool(Mk.any()):
            return None, None, names
        batches.append((Xp, Mk))
    probs, att = [], None
    for Xp, Mk in batches:
        lg, w = model(torch.from_numpy(Xp).to(dev), torch.from_numpy(Mk).to(dev))
        if lg.shape != (1, 2) or w.shape != Mk.shape or not bool(torch.isfinite(lg).all()) or not bool(torch.isfinite(w).all()):
            raise FC.ContractError("Salida del modelo invalida")
        probs.append(torch.softmax(lg.float(), -1)[0].cpu().numpy())
        if att is None:
            att = w[0].float().cpu().numpy()[-min(len(views[0]["X"]), T_max):]
    return FC.scale_probabilities((probs[0] + probs[1][::-1]) / 2, temperature), att, names


def _foil_rules(sample, r):
    touch = ST.sample_touch_frame(sample)
    reliability = ST.time_reliability(sample)
    if touch is None or not reliability["touch_in_support"]:
        raise FC.ContractError("Reglas sin anclaje observado y soportado; no se asume el final de ventana")
    data = D.to_feature_data(sample, context=False)
    Xr, nm, observed_valid = data["X"], data["names"], data["observed_valid"]
    if touch >= len(observed_valid) or not observed_valid[touch]:
        raise FC.ContractError("Reglas sin ambos torsos observados en el anclaje")
    meta_r = {"n_valid_lights": r.get("n_valid_lights"), "touch_lights": r.get("touch_lights"), "dt_ms": r.get("dt_ms_green_minus_red"),
              "touch_frame": touch, "timing_eligible": True, "touch_time_source": "sample_time_observed_anchor",
              "measurement_masks": RF._joint_masks(D.prepare(sample)[0], reliability), "time_reliability": reliability,
              "supported": reliability["supported"], "segment_id": reliability["segment_id"]}
    try:                                            # v3 (v2 + parada-respuesta/ataque en preparacion por pies y tiempos; gold humano) con respaldo v2 -> v1
        from . import rules_fie_v3 as RF3
        return RF3.referee(Xr, nm, 30.0, meta_r)
    except Exception:
        try:
            from . import rules_fie_v2 as RF2
            return RF2.referee(Xr, nm, 30.0, meta_r)
        except Exception:
            return RF.referee(Xr, nm, 30.0, meta_r)


def judge(path: str | Path, model, extractor, wav_dir=None, T_max: int | None = None, *, weapon: str | None = None,
          min_coverage: float = 0.6, min_confidence: float = 0.5, allow_legacy: bool = False,
          legacy_contract: dict | None = None) -> dict:
    if not np.isfinite(min_coverage) or not 0 <= min_coverage <= 1 or not np.isfinite(min_confidence) or not .5 <= min_confidence <= 1:
        raise ValueError("Umbrales de cobertura/confianza invalidos")
    diagnostics = {"flags": [], "model_available": model is not None, "model_status": "not_used", "abstained": True,
                   "rules_status": "not_run", "apparatus_outcome": None, "confidence_semantics": "model_probability_not_proof",
                   "decision_source": None, "rules_signal_disagreement": None, "audio_present": None}
    flags = diagnostics["flags"]
    if model is None:
        flags.append("model_unavailable")
    try:
        pr = process_new_clip(path, extractor, wav_dir)
    except Exception as error:
        flags.append("processing_error")
        return {"decision": None, "p_right": None, "error": str(error), "diagnostics": diagnostics, "avisos": flags}
    if pr is None or "error" in pr:
        flags.append("no_usable_clip")
        r = (pr or {}).get("lights", {})
        if r.get("f_touch") is None:
            flags.append("no_touch_detected")
        return {"decision": None, "p_right": None, "error": pr.get("error") if pr else "error", "diagnostics": diagnostics,
                "avisos": list(r.get("quality_flags") or []) + flags, "lights_res": r}
    sample, r = pr["sample"], pr["lights"]
    diagnostics["audio_present"] = sample.get("audio") is not None
    meta = sample.get("meta") or {}
    weapon = FC.normalize_weapon(weapon if weapon is not None else meta.get("weapon"))
    diagnostics["weapon"] = weapon
    if weapon is None:
        flags.append("weapon_unspecified_or_unknown")
    if weapon != "foil":
        flags.append("foil_rules_disabled")
    if meta.get("size") is None:
        flags.append("aspect_default_16_9_used")
    temporal_ok = True
    try:
        reliability = ST.time_reliability(sample)
        diagnostics["temporal_flags"] = reliability["flags"]
        diagnostics["temporal_supported_fraction"] = float(np.mean(reliability["supported"])) if len(reliability["supported"]) else 0.0
        temporal_ok = not any(flag in reliability["flags"] for flag in
                              ("camera_cuts", "long_gap", "frame_count_mismatch", "touch_outside_window", "unsupported_time_points", "empty_sample"))
        if not temporal_ok:
            flags.append("temporal_evidence_unreliable")
    except Exception as error:
        temporal_ok = False; flags.append("temporal_metadata_invalid"); diagnostics["temporal_error"] = str(error)
    try:
        coverage = np.asarray(pr.get("coverage") if pr.get("coverage") is not None else [np.nan, np.nan], float)
    except (ValueError, TypeError):
        coverage = np.array([np.nan, np.nan])
    coverage_ok = coverage.shape == (2,) and bool(np.isfinite(coverage).all()) and bool(((coverage >= 0) & (coverage <= 1)).all())
    if not coverage_ok:
        flags.append("pose_coverage_unknown")
    elif bool((coverage < min_coverage).any()):
        coverage_ok = False; flags.append("low_pose_coverage")
    n = r.get("n_valid_lights")
    lights = r.get("touch_lights")
    light_count_ok = isinstance(n, (int, np.integer)) and not isinstance(n, (bool, np.bool_)) and 0 <= n <= 2
    if not light_count_ok:
        flags.append("invalid_light_count")
    if not isinstance(lights, dict):
        lights = {}; light_count_ok = False; flags.append("lights_metadata_missing")
    lit = [side for side in ("red_L", "green_R") if lights.get(side) is not None]
    for side in lit:
        value = lights[side]
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value) or value < 0):
            light_count_ok = False; flags.append("invalid_light_onset")
            break
    if light_count_ok and len(lit) != n:
        light_count_ok = False; flags.append("lights_count_mismatch")
    dec, how, p, att, names = None, "abstencion: evidencia insuficiente", None, None, None
    rules = {}
    if not light_count_ok:
        how = "abstencion: metadatos de luces inconsistentes"
    elif n == 0:
        flags.append("no_valid_lights")
        diagnostics["apparatus_outcome"] = "no_valid_signal"
        how = "sin luz valida detectada; no se infiere un tocado"
    elif n == 1:
        diagnostics["apparatus_outcome"] = "left_signal" if lit[0] == "red_L" else "right_signal"
        dec = "izquierda" if lit[0] == "red_L" else "derecha"
        diagnostics["decision_source"] = "detected_single_valid_light"
        how = "aparato detectado: una sola luz valida; sujeto a anulacion/revision humana"
    elif weapon == "epee":
        diagnostics["apparatus_outcome"] = "double_signal"
        flags.append("epee_no_binary_priority")
        how = "espada: dos senales; no hay prioridad binaria (doble/anulacion requiere contexto arbitral)"
    elif weapon is None:
        how = "abstencion: especifique el arma del clip"
    elif not coverage_ok:
        how = "abstencion: cobertura de pose insuficiente o desconocida"
    elif not temporal_ok:
        how = "abstencion: evidencia temporal no fiable"
    elif model is None:
        how = "abstencion: dos luces sin modelo compatible"
    else:
        try:
            c = FC.resolve_contract(model, T_max, allow_legacy=allow_legacy, legacy_contract=legacy_contract)
            if c["weapon"] != weapon:
                raise FC.ContractError("Arma del bundle no coincide con el clip")
            p, att, names = model_probs(model, sample, T_max, allow_legacy=allow_legacy, legacy_contract=legacy_contract)
            diagnostics.update(model_status="legacy_unverified" if getattr(model, "legacy_unverified", False) else "evaluated",
                               T_max=c["temporal"]["T_max"], feature_schema_version=c["feature_schema_version"],
                               training_intent=c["training_intent"], temperature=FC.resolve_temperature(model),
                               attention_frames=len(att) if att is not None else 0, mask_policy=FC.FEATURE_MASK_POLICY,
                               calibration_status="not_established_by_temperature_alone")
            if p is None:
                diagnostics["model_status"] = "skipped_no_usable_observations"
                flags.append("model_skipped_no_usable_observations")
                how = "abstencion: no hay frames utilizables de ambos tiradores o no hubo entrenamiento valido"
            elif np.isclose(float(p[0]), float(p[1]), atol=1e-7, rtol=0) or float(p.max()) < min_confidence:
                flags.append("model_tie_or_low_confidence"); how = "abstencion: empate o confianza bajo umbral"
            else:
                dec = "derecha" if p[1] > p[0] else "izquierda"
                diagnostics["decision_source"] = "two_light_model_hypothesis"
                how = f"hipotesis del modelo: p(derecha) = {p[1]:.2f}; no es decision arbitral oficial"
        except Exception as error:
            flags.append("model_rejected"); diagnostics.update(model_status="rejected", model_error=str(error))
            p, att, names = None, None, None
            how = "abstencion: modelo/contrato no compatible"
    if weapon == "foil" and light_count_ok and n > 0 and coverage_ok and temporal_ok:
        try:
            rules = _foil_rules(sample, r)
            diagnostics["rules_status"] = "experimental_detector_hypothesis_not_gold"
            rule_side = {"left": "izquierda", "right": "derecha", "izquierda": "izquierda", "derecha": "derecha"}.get(rules.get("decision"))
            if n == 1 and rule_side is not None:
                diagnostics["rules_signal_disagreement"] = rule_side != dec
                if rule_side != dec:
                    flags.append("rules_disagree_with_single_light")
        except Exception as error:
            flags.append("rules_unavailable"); diagnostics["rules_error"] = str(error)
    diagnostics["abstained"] = dec is None
    avisos = r.get("quality_flags") or []
    if isinstance(avisos, str):
        avisos = [avisos]
    return {"decision": dec, "como": how, "p_right": (float(p[1]) if p is not None else None), "luces": n,
            "dt_ms": r.get("dt_ms_green_minus_red"), "primera_luz": r.get("first_light"), "t_touch_s": r.get("t_touch_s"),
            "avisos": list(avisos) + flags, "cobertura": pr.get("coverage"), "diagnostics": diagnostics,
            "reglas": rules.get("decision"), "reglas_confianza": rules.get("confidence"), "explicacion_reglas": rules.get("explanation"),
            "attention": att, "feature_names": names, "sample": sample, "frames": pr.get("frames"), "lights_res": r}


def render_touch_frame(res: dict, offset: int = -2) -> np.ndarray | None:
    """Frame RGB con los esqueletos (verde izq, rojo der) `offset` frames antes del tocado."""
    import cv2
    s, frames, r = res.get("sample"), res.get("frames"), res.get("lights_res")
    if s is None or frames is None:
        return None
    ft = int(round(r["t_touch_s"] * r["fps"])); t = int(np.clip(ft + offset - s["meta"]["f0"], 0, len(frames) - 1))
    fr = frames[t].copy(); H, W = fr.shape[:2]
    for side, col in ((0, (0, 255, 0)), (1, (0, 0, 255))):
        b = s["boxes"][t, side]
        if np.isfinite(b).all():
            cv2.rectangle(fr, (int(b[0] * W), int(b[1] * H)), (int(b[2] * W), int(b[3] * H)), col, 2)
        for a_, b_ in SKELETON:
            pa, pb = s["poses"][t, side, a_], s["poses"][t, side, b_]
            if np.isfinite(pa[:2]).all() and np.isfinite(pb[:2]).all():
                cv2.line(fr, (int(pa[0] * W), int(pa[1] * H)), (int(pb[0] * W), int(pb[1] * H)), col, 2)
    return cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
