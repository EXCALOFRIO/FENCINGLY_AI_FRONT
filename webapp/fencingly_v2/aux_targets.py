"""Etiquetas DEBILES por clip (detectores interpretables) como objetivos AUXILIARES del modelo (multi-tarea).

Principio anti-fuga: TODO se calcula sobre una muestra "ciega": luces a cero y fila SIN touch / y / n_valid_lights / dt_ms /
touch_lights / first_light. Ningun objetivo auxiliar usa la etiqueta principal ni las luces (el rol de taxonomy_v3 se
calcula dos veces forzando S=L y S=R -> `role_L`, `role_R` = "que accion hace cada tirador", no "que hizo el que puntuo").

Salida de `compute_aux(npz_path, row)`: dict {name: codigo int (-1 = no disponible)}, {"conf_"+name: confianza [0,1]} y
"aux_error" (texto o None). `build_aux(index_csv, npz_dir, out_csv)` exporta a una ruta nueva con version y procedencia.
`flip_aux(aux)` transforma las etiquetas bajo el espejo L<->R (igual que la etiqueta principal): los pares *_L / *_R se
intercambian y las etiquetas con valor de lado (ext_first, control_side, ref_decision) invierten su codigo.

Marco: TODAS las etiquetas por tirador se expresan en el marco L/R del clip (no en S/O), asi el flip es una permutacion fija.
Esquema experimental: las salidas son hipotesis de detectores, no gold ni probabilidades calibradas.
Extender primero no equivale al iniciador condicionado al ganador; accuracy mayoritaria no valida fintas raras.
Los pesos y conf_* son heuristicas de optimizacion, sin precision gold atribuida ni ganancia de entrenamiento demostrada.
"""
from __future__ import annotations
import json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd

AUX_VERSION = 5
MISSING = -1
BLIND_KEYS = ("touch", "y", "n_valid_lights", "dt_ms", "touch_lights", "first_light", "light_flags", "left_score", "right_score",
              "d_left", "d_right", "label_ok", "t_touch_s", "clock_running_s")
BLIND_SAMPLE_KEYS = ("poses", "boxes", "source", "pan", "dup", "prepared", "prepared_fps", "time_s", "poses_image", "pan_applied")
BLIND_META_KEYS = ("fps", "src_fps", "size", "f0", "f1", "dup_mode", "dup_period", "prepared_fps", "prepared_time_start_s",
                   "time_source", "time_origin", "cuts", "prepared_cuts", "nd_segments", "analysis_touch_frame",
                   "prepared_temporal_version", "temporal_version", "pose_coordinate_space", "box_coordinate_space")
BLIND_TIME_KEYS = ("absolute_time", "supported", "observed", "pose_observed", "pose_supported", "joint_observed", "joint_supported",
                   "pose_support_policy", "segment_id", "derivative_valid", "max_interp_gap_s")

ROLES = ["ataque", "parada_respuesta", "ataque_en_preparacion", "contraataque", "remise", "punta_en_linea", "simultaneo", "otro"]
DIST = ["corta", "media", "larga"]
PHASES = ["guardia", "paso_adelante", "paso_atras", "fondo", "recuperacion", "flecha", "balestra", "cruce", "carrera", "cuerpo_a_cuerpo", "nd"]
ACTIONS = ["fondo", "fondo_carrera", "flecha", "carrera", "pasos", "retroceso", "parado", "balestra", "otro"]
FEINTS = ["0", "1", "2+"]
SIDES = ["L", "R"]
BOOL = ["no", "si"]
RULES = ["ataque_presion", "ataque_simple", "parada_respuesta", "contraataque", "ataque_en_preparacion", "remise", "punta_en_linea",
         "simultaneo", "sin_regla", "otro"]


def _spec(name, classes, weight, acc_gold, kind, source, pair=None, side_valued=False, desc=""):
    return {"name": name, "type": kind, "classes": list(classes), "n_classes": len(classes), "weight": float(weight),
            "acc_gold": None, "source": source, "pair": pair, "side_valued": side_valued, "desc": desc,
            "status": "experimental", "confidence_semantics": "heuristic_weight_not_probability", "temporal_sensitive": True,
            "validation": "no_verified_out_of_sample_gain", "augmentation_policy": "mask_unless_identity_or_complete_lr_flip"}


def _per_side(base, classes, weight, acc_gold, kind, source, desc):
    return [_spec(f"{base}_L", classes, weight, acc_gold, kind, source, pair=f"{base}_R", desc=desc + " (tirador izquierdo)"),
            _spec(f"{base}_R", classes, weight, acc_gold, kind, source, pair=f"{base}_L", desc=desc + " (tirador derecho)")]


AUX_SCHEMA: list[dict] = (
    _per_side("role", ROLES, 1.0, None, "categorical", "taxonomy_v3.label_clip (S forzado)", "hipotesis de rol por tirador")
    + [_spec("ext_first", SIDES, 1.0, None, "categorical", "armwork.arm_stats", side_valued=True, desc="hipotesis de primera extension final; no es iniciador condicionado al ganador"),
       _spec("dist_touch_cat", DIST, 1.0, None, "categorical", "distance_control.distance_stats", desc="hipotesis de distancia en el anclaje ciego"),
       _spec("control_side", SIDES, 0.5, None, "categorical", "distance_control.distance_stats", side_valued=True, desc="mayor control_share entre L/R; empate/ausencia no disponible")]
    + _per_side("n_feints", FEINTS, 1.0, None, "categorical", "armwork.arm_stats", "hipotesis de fintas (0 / 1 / 2+), sin PPV/calibracion establecidos")
    + _per_side("se_para", BOOL, 0.5, None, "binary", "attack_continuity.attack_stats", "se para en el ataque")
    + _per_side("marcha_atras", BOOL, 0.5, None, "binary", "attack_continuity.attack_stats", "marcha atras en el ataque")
    + _per_side("dobla_brazo", BOOL, 0.5, None, "binary", "attack_continuity.attack_stats", "dobla el brazo en el ataque")
    + _per_side("ataque_continuo", BOOL, 0.5, None, "binary", "attack_continuity.attack_stats", "ataque continuo")
    + _per_side("phase_at_touch", PHASES, 0.3, None, "categorical", "footwork.footwork_stats", "hipotesis de fase de pies en el anclaje ciego")
    + _per_side("main_action", ACTIONS, 0.3, None, "categorical", "footwork.footwork_stats", "accion principal de pies")
    + [_spec("ref_decision", SIDES, 0.5, None, "categorical", "rules_fie_v3.referee (ciego)", side_valued=True, desc="decision del arbitro de reglas SIN luces"),
       _spec("ref_rule", RULES, 0.3, None, "categorical", "rules_fie_v3.referee (ciego)", desc="regla aplicada por el arbitro ciego")]
)
AUX_NAMES = [s["name"] for s in AUX_SCHEMA]
SCHEMA_BY_NAME = {s["name"]: s for s in AUX_SCHEMA}


def source_provenance():
    from . import feature_contract as FC
    p = FC.source_provenance()
    root = Path(__file__).parent
    detector_files = ("armwork.py", "footwork.py", "distance_control.py", "attack_continuity.py", "taxonomy_v2.py",
                      "taxonomy_v3.py", "rules_fie.py", "rules_fie_v2.py", "rules_fie_v3.py", "data/params_v3.json")
    p["detector_sha256"] = {name: FC.file_sha256(root / name) for name in detector_files}
    p["confidence_semantics"] = "heuristic_weight_not_probability"
    return p


def schema_table() -> pd.DataFrame:
    return pd.DataFrame([{k: (",".join(s[k]) if k == "classes" else s[k]) for k in ("name", "type", "n_classes", "weight", "acc_gold", "source", "pair", "side_valued", "classes", "status", "confidence_semantics", "temporal_sensitive", "validation")}
                         for s in AUX_SCHEMA])


# ------------------------------------------------------------------------------------------------ codificacion
def _norm_txt(v) -> str | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip().lower().replace("-", "_").replace(" ", "_")
    return {"atacante": "ataque", "parada_respuesta": "parada_respuesta", "ataque_en_preparacion": "ataque_en_preparacion"}.get(s, s)


def encode(name: str, value) -> int:
    """Codigo entero de un valor (texto/bool/numero) segun AUX_SCHEMA; -1 si no disponible o desconocido sin clase 'otro'."""
    spec = SCHEMA_BY_NAME[name]; cls = spec["classes"]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return MISSING
    if cls == BOOL:
        if isinstance(value, str):
            return {"true": 1, "si": 1, "1": 1, "false": 0, "no": 0, "0": 0}.get(value.strip().lower(), MISSING)
        return int(bool(value)) if value in (0, 1, False, True) else MISSING
    if cls == FEINTS:
        n = int(value); return 0 if n <= 0 else (1 if n == 1 else 2)
    if cls == SIDES:
        s = str(value).strip().upper()
        s = {"LEFT": "L", "RIGHT": "R"}.get(s, s)
        return cls.index(s) if s in cls else MISSING
    s = _norm_txt(value)
    if s in cls:
        return cls.index(s)
    return cls.index("otro") if "otro" in cls else MISSING


def decode(name: str, code: int) -> str | None:
    if code is None or int(code) < 0:
        return None
    return SCHEMA_BY_NAME[name]["classes"][int(code)]


# ------------------------------------------------------------------------------------------------ muestra ciega
def neutral_analysis_frame(sample, fps=30.0, n_frames=None):
    from . import sample_time as ST
    value = (sample.get("meta") or {}).get("analysis_touch_frame")
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    if not np.isfinite(value) or not float(value).is_integer():
        return None
    if n_frames is None:
        n_frames = len(ST.prepared_time_axis(sample, fps))
    return int(value) if 0 <= value < n_frames else None


def blind_sample(sample: dict, row=None) -> tuple[dict, dict]:
    """Allowlist de geometria/tiempo, sin identidades, etiquetas, resultados, audio ni cache de objetivos; luces a CERO."""
    import copy
    s = {k: copy.deepcopy(sample[k]) for k in BLIND_SAMPLE_KEYS if k in sample}
    n = len(s["poses"])
    s["lights"] = np.zeros((n, 4), np.float32)
    s["audio"] = None
    if s.get("pan") is None:
        s["pan"] = np.zeros(n, np.float32)
    if s.get("dup") is None:
        s["dup"] = np.zeros(n, bool)
    s["meta"] = {k: copy.deepcopy(v) for k, v in (sample.get("meta") or {}).items() if k in BLIND_META_KEYS}
    timing = sample.get("time_reliability") or {}
    if timing:
        s["time_reliability"] = {k: copy.deepcopy(timing[k]) for k in BLIND_TIME_KEYS if k in timing}
    visible = np.isfinite(np.asarray(s["poses"])[..., :2]).all(-1).any(-1)
    r = {f"coverage_{side}": float(visible[:, k].mean()) if n else 0.0 for k, side in enumerate(SIDES)}
    s["row"] = dict(r)
    anchor = neutral_analysis_frame(s)
    if anchor is None:
        s["meta"].pop("analysis_touch_frame", None)
    else:
        s["meta"]["analysis_touch_frame"] = anchor
    return s, r


def compute_aux_from_sample(sample: dict, row=None, fps: float = 30.0) -> dict:
    """Objetivos experimentales alineados a analysis_touch_frame NEUTRO explicito; sin ese anclaje se enmascaran."""
    from . import dataset as D, sample_time as ST, feature_contract as FC
    out = {n: MISSING for n in AUX_NAMES}; conf = {n: 0.0 for n in AUX_NAMES}; errs = []
    out.update({f"conf_{n}": 0.0 for n in AUX_NAMES})
    out.update(aux_version=AUX_VERSION, aux_status="experimental", aux_temporal_valid=False, aux_analysis_touch_frame=None,
               aux_n_frames=0, aux_input_sha256=None, aux_time_sha256=None, aux_anchor="unavailable")
    try:
        if fps != D.TARGET_FPS:
            raise ValueError("aux fps debe coincidir con la rejilla de features")
        s, r = blind_sample(sample, row)
        times = ST.prepared_time_axis(s, fps)
        timing = ST.time_reliability(s, fps)
        anchor = neutral_analysis_frame(s, fps, len(times))
        out.update(aux_n_frames=len(times), aux_input_sha256=FC.sample_digest([s])["sha256"],
                   aux_time_sha256=FC.array_sha256(times), aux_analysis_touch_frame=anchor)
        if anchor is None:
            out["aux_error"] = "neutral_analysis_anchor_missing_or_invalid"
            return out
        temporal_valid = len(times) >= 2 and bool(np.asarray(timing["supported"]).all())
        temporal_valid = temporal_valid and not any(flag in timing["flags"] for flag in ("camera_cuts", "long_gap", "frame_count_mismatch", "temporal_version_mismatch"))
        if not temporal_valid:
            out["aux_error"] = "neutral_temporal_evidence_invalid"
            return out
        data = D.to_feature_data(s, context=False)
        X, names = data["X"], data["names"]
        if len(X) != len(times):
            raise ValueError("features y rejilla neutral no alineadas")
        if not data["observed_valid"][anchor]:
            out["aux_error"] = "neutral_anchor_without_observed_pair"
            return out
    except Exception as e:
        out["aux_error"] = f"neutral_features: {e!r}"
        return out
    from . import rules_fie as RF
    neutral_meta = {"analysis_touch_frame": anchor, "timing_eligible": True, "touch_time_source": "explicit_neutral_analysis_frame",
                    "measurement_masks": RF._joint_masks(D.prepare(s)[0], timing), "time_reliability": timing,
                    "supported": timing["supported"], "segment_id": timing["segment_id"]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # --- pies
        try:
            from . import footwork as FW
            for d in FW.footwork_stats(s, r):
                sd = d.get("side")
                if sd in SIDES:
                    c = float(d.get("valid_frac") or 0.0)
                    out[f"phase_at_touch_{sd}"] = encode(f"phase_at_touch_{sd}", d.get("phase_at_touch")); conf[f"phase_at_touch_{sd}"] = c
                    out[f"main_action_{sd}"] = encode(f"main_action_{sd}", d.get("main_action")); conf[f"main_action_{sd}"] = c
        except Exception as e:
            errs.append(f"footwork: {e!r}")
        # --- distancia
        try:
            from . import distance_control as DC
            rows_d = DC.distance_stats(s, r)
            for d in rows_d:
                if d.get("side") == "L":
                    out["dist_touch_cat"] = encode("dist_touch_cat", d.get("dist_touch_cat")); conf["dist_touch_cat"] = float(d.get("dist_touch_cat_conf") or 0.0)
            shares = {d.get("side"): d.get("control_share") for d in rows_d}
            if all(shares.get(sd) is not None and np.isfinite(float(shares[sd])) and 0 <= float(shares[sd]) <= 1 for sd in SIDES):
                delta = float(shares["L"]) - float(shares["R"])
                if abs(delta) > 1e-6:
                    out["control_side"] = 0 if delta > 0 else 1; conf["control_side"] = abs(delta)
        except Exception as e:
            errs.append(f"distance: {e!r}")
        # --- brazo
        try:
            from . import armwork as AW
            arm_rows = AW.arm_stats(s, r)
            wrist_weight = min((float(d.get("wrist_valid_frac") or 0.0) for d in arm_rows), default=0.0)
            for d in arm_rows:
                sd = d.get("side")
                if sd in SIDES:
                    out[f"n_feints_{sd}"] = encode(f"n_feints_{sd}", d.get("n_feints_v3")); conf[f"n_feints_{sd}"] = float(d.get("wrist_valid_frac") or 0.0)
                    if out["ext_first"] < 0 and d.get("ext_first") in SIDES:
                        out["ext_first"] = encode("ext_first", d.get("ext_first"))
                        conf["ext_first"] = wrist_weight
        except Exception as e:
            errs.append(f"armwork: {e!r}")
        # --- continuidad del ataque
        try:
            from . import attack_continuity as AC
            for d in AC.attack_stats(s, r):
                sd = d.get("side")
                if sd in SIDES:
                    c = (0.7 if d.get("attack") else 0.4) * min(r.values(), default=0.0)   # sin ataque detectado, 'no' es informativo pero menos fiable
                    for k in ("se_para", "marcha_atras", "dobla_brazo", "ataque_continuo"):
                        out[f"{k}_{sd}"] = encode(f"{k}_{sd}", d.get(k)); conf[f"{k}_{sd}"] = c
        except Exception as e:
            errs.append(f"attack_continuity: {e!r}")
        # --- rol por tirador (taxonomy_v3 con S forzado) y arbitro ciego
        try:
            from . import taxonomy_v3 as T3
            cov = {k: r.get(k) for k in ("coverage_L", "coverage_R") if k in r}
            for sd, t in (("L", "left"), ("R", "right")):
                lab = T3.label_clip(X, names, {**neutral_meta, "touch": t, **cov}, fps=fps, sample=s, row={**r, "touch": t})
                out[f"role_{sd}"] = encode(f"role_{sd}", lab.get("role")); conf[f"role_{sd}"] = float(lab.get("confidence") or 0.0)
        except Exception as e:
            errs.append(f"taxonomy_v3: {e!r}")
        try:
            from . import rules_fie_v3 as R3
            ref = R3.referee(X, names, fps, dict(neutral_meta))
            dec = ref.get("decision")
            if dec in ("left", "right"):
                out["ref_decision"] = encode("ref_decision", dec); conf["ref_decision"] = float(ref.get("confidence") or 0.0)
                out["ref_rule"] = encode("ref_rule", ref.get("rule")); conf["ref_rule"] = conf["ref_decision"]
        except Exception as e:
            errs.append(f"rules_fie_v3: {e!r}")
    for n in AUX_NAMES:
        if out[n] < 0 or not np.isfinite(conf[n]):
            conf[n] = 0.0
        out[f"conf_{n}"] = round(float(np.clip(conf[n], 0.0, 1.0)), 3)
    out.update(aux_temporal_valid=True, aux_anchor="explicit_neutral_analysis_frame")
    out["aux_error"] = "; ".join(errs) if errs else None
    return out


def compute_aux(npz_path: str | Path, row=None) -> dict:
    """Etiquetas debiles de un clip a partir de su npz (+ fila del indice, de la que se eliminan etiqueta y luces)."""
    from . import dataset as D
    s = D.load_sample(npz_path)
    return compute_aux_from_sample(s, row)


# ------------------------------------------------------------------------------------------------ construccion con cache
def build_aux(index_csv: str | Path, npz_dir: str | Path, out_csv: str | Path, progress: bool = True, save_every: int = 25,
              only_ok: bool = True, log=print) -> pd.DataFrame:
    """Calcula una exportacion experimental en una ruta NUEVA, con procedencia y version; nunca reemplaza caches antiguos.
    Los puntos de control se anexan al archivo creado en esta llamada; save_every no sobreescribe contenido previo."""
    from . import feature_contract as FC
    index_csv, npz_dir, out_csv = Path(index_csv), Path(npz_dir), Path(out_csv)
    provenance_path = out_csv.with_suffix(out_csv.suffix + ".provenance.json")
    for path in (out_csv, provenance_path):
        if path.exists():
            raise FileExistsError(f"Elija una ruta nueva para auxiliares: {path}")
    df = pd.read_csv(index_csv, low_memory=False)
    if only_ok and "status" in df.columns:
        df = df[df["status"].isin(("ok", "cached"))]
    if df["clip_id"].duplicated().any():
        raise ValueError("clip_id duplicado en el indice auxiliar")
    df = df.reset_index(drop=True)
    cache = pd.DataFrame()
    todo = [i for i in range(len(df)) if (npz_dir / f"{df.clip_id.iloc[i]}.npz").is_file()]
    log(f"build_aux: {len(df)} clips en el indice | {len(todo)} por calcular | experimental, no gold")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    source = source_provenance()
    source.update(aux_version=AUX_VERSION, schema=AUX_SCHEMA, index_sha256=FC.file_sha256(index_csv))
    with provenance_path.open("x", encoding="utf-8") as stream:
        json.dump(source, stream, ensure_ascii=False, allow_nan=False)
    it = todo
    if progress and todo:
        try:
            from tqdm.auto import tqdm
            it = tqdm(todo, desc="aux", unit="clip")
        except Exception:
            pass
    new_rows, t_last = [], time.time()
    written = False
    for k, i in enumerate(it):
        r = df.iloc[i]; cid = str(r["clip_id"]); t0 = time.time()
        try:
            a = compute_aux(npz_dir / f"{cid}.npz", r)
        except Exception as e:
            a = {n: MISSING for n in AUX_NAMES}; a.update({f"conf_{n}": 0.0 for n in AUX_NAMES}); a["aux_error"] = f"compute_aux: {e!r}"
        rec = {"clip_id": cid, "aux_version": AUX_VERSION, "aux_status": "experimental", "aux_anchor": a.get("aux_anchor"),
               "aux_temporal_valid": a.get("aux_temporal_valid", False), "aux_n_frames": a.get("aux_n_frames", 0),
               "aux_analysis_touch_frame": a.get("aux_analysis_touch_frame"),
               "aux_input_sha256": a.get("aux_input_sha256"), "aux_time_sha256": a.get("aux_time_sha256"),
               "input_npz_sha256": FC.file_sha256(npz_dir / f"{cid}.npz")}
        rec.update({f"aux_{n}": int(a[n]) for n in AUX_NAMES}); rec.update({f"conf_{n}": float(a[f"conf_{n}"]) for n in AUX_NAMES})
        rec["aux_error"] = a.get("aux_error"); rec["sec"] = round(time.time() - t0, 2)
        new_rows.append(rec)
        if save_every and (k + 1) % save_every == 0:
            part = pd.DataFrame(new_rows)
            part.to_csv(out_csv, mode="a" if written else "x", header=not written, index=False)
            written = True; cache = pd.concat([cache, part], ignore_index=True); new_rows = []
    if new_rows or not written:
        part = pd.DataFrame(new_rows)
        if part.empty:
            part = pd.DataFrame(columns=["clip_id", "aux_version", "aux_temporal_valid"] + [f"aux_{n}" for n in AUX_NAMES] + [f"conf_{n}" for n in AUX_NAMES])
        part.to_csv(out_csv, mode="a" if written else "x", header=not written, index=False)
        cache = pd.concat([cache, part], ignore_index=True)
    return cache


def aux_arrays(aux_df: pd.DataFrame, clip_ids, names: list[str] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Alinea solo objetivos versionados/validos: codes int16 (N,K), mask uint8 (N,K), pesos heuristicos float32 (N,K), names."""
    names = list(AUX_NAMES if names is None else names)
    if len(names) != len(set(names)) or any(n not in SCHEMA_BY_NAME for n in names):
        raise ValueError("aux_names invalidos o duplicados")
    d = aux_df.drop_duplicates().copy()
    d["clip_id"] = d["clip_id"].astype(str)
    if d["clip_id"].duplicated().any():
        raise ValueError("Etiquetas contradictorias para el mismo clip_id")
    d = d.set_index("clip_id")
    N, K = len(clip_ids), len(names)
    codes = np.full((N, K), MISSING, np.int16); conf = np.zeros((N, K), np.float32)
    for i, cid in enumerate(clip_ids):
        cid = str(cid)
        if cid in d.index:
            row = d.loc[cid]
            if row.get("aux_version") != AUX_VERSION or str(row.get("aux_temporal_valid", False)).strip().lower() not in ("true", "1"):
                continue
            length = row.get("aux_n_frames", 0)
            if not isinstance(length, (int, float, np.integer, np.floating)) or not np.isfinite(length) or not float(length).is_integer() or length < 2:
                continue
            if neutral_analysis_frame({"meta": {"analysis_touch_frame": row.get("aux_analysis_touch_frame")}}, n_frames=int(length)) is None:
                continue
            for k, n in enumerate(names):
                try:
                    v = float(row.get(f"aux_{n}", MISSING)); c = float(row.get(f"conf_{n}", 0.0))
                except (ValueError, TypeError):
                    continue
                if np.isfinite(v) and v.is_integer() and 0 <= v < SCHEMA_BY_NAME[n]["n_classes"] and np.isfinite(c) and 0 < c <= 1:
                    codes[i, k] = int(v); conf[i, k] = c
    mask = (codes >= 0).astype(np.uint8); conf[mask == 0] = 0
    return codes, mask, conf, names


# ------------------------------------------------------------------------------------------------ espejo
def flip_permutation(names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(perm, invert): codes_flipped[k] = codes[perm[k]] y, si invert[k], el codigo 0<->1 (etiquetas con valor de lado)."""
    if len(names) != len(set(names)) or any(n not in SCHEMA_BY_NAME for n in names):
        raise ValueError("aux_names invalidos o duplicados")
    idx = {n: i for i, n in enumerate(names)}
    perm = np.arange(len(names)); inv = np.zeros(len(names), bool)
    for k, n in enumerate(names):
        spec = SCHEMA_BY_NAME[n]
        if spec.get("pair"):
            if spec["pair"] not in idx:
                raise ValueError(f"El espejo necesita el par completo: {n}, {spec['pair']}")
            perm[k] = idx[spec["pair"]]
        if spec.get("side_valued"):
            inv[k] = True
    return perm, inv


def flip_aux_arrays(codes: np.ndarray, conf: np.ndarray | None, names: list[str]):
    """Version vectorial de flip_aux sobre (K,) o (N,K)."""
    perm, inv = flip_permutation(names)
    codes = np.asarray(codes)
    if codes.ndim not in (1, 2) or codes.shape[-1] != len(names) or (conf is not None and np.shape(conf) != codes.shape):
        raise ValueError("Arrays auxiliares no alineados")
    c = codes[..., perm].copy()
    invm = inv & (c >= 0)
    c[invm] = 1 - c[invm]
    cf = None if conf is None else np.asarray(conf)[..., perm].copy()
    return c, cf


def flip_aux(aux: dict) -> dict:
    """Transforma un dict de etiquetas auxiliares (codigos y/o valores) bajo el espejo L<->R.
    Claves: <name> (codigo o texto) y opcionalmente conf_<name>; el resto se copia tal cual."""
    out = dict(aux)
    flip_permutation([n for n in AUX_NAMES if n in aux])
    for n in AUX_NAMES:
        if n not in aux:
            continue
        spec = SCHEMA_BY_NAME[n]; src = spec["pair"] if spec.get("pair") and spec["pair"] in aux else n
        v = aux[src]
        if spec.get("side_valued") and v is not None:
            if isinstance(v, str):
                v = {"L": "R", "R": "L", "left": "right", "right": "left"}.get(v, v)
            elif int(v) >= 0:
                v = 1 - int(v)
        out[n] = v
        if f"conf_{src}" in aux:
            out[f"conf_{n}"] = aux[f"conf_{src}"]
    return out
