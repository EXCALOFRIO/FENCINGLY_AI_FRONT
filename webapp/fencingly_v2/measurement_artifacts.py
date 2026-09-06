"""Portable materialized coaching rows and native motion payloads.

A hit is producer-materialized evidence, never a claim of current recomputation.
Readers inspect bounded JSON and NPZ bytes only. They do not run coaching,
features, pose, source discovery, video decoding or network requests.
"""
from __future__ import annotations

import ast
from collections.abc import Mapping
from copy import deepcopy
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import tempfile
import unicodedata

import numpy as np
import pandas as pd

from . import artifact_bundle as AB

SCHEMA = "fencingly.measurements.v1"
MOTION_SCHEMA = "fencingly.motion.v1"
MOTION_BINDING_SCHEMA = "fencingly.motion_materialization.v1"
PRODUCER_SCHEMA = "fencingly.measurement_producer.v1"
ROW_SCHEMA = "fencingly.measurement_row_binding.v1"
MAX_JSON_BYTES = 4 * 1024 ** 2
MAX_NPZ_BYTES = 128 * 1024 ** 2
MAX_NODES = 250000
MODULES = ("cs", "fw", "aw", "dc", "ac")
MISSING = {"", "none", "null", "nan", "unknown", "nd", "?", "n/a", "<na>", "nat"}
SOURCE_ROOT = Path(__file__).resolve().parent
MEASUREMENT_SOURCES = ("coach_panel.py", "clip_stats.py", "footwork.py", "armwork.py", "distance_control.py",
                       "attack_continuity.py", "calibration.py", "calibration_reference.py", "stature.py",
                       "rules_fie.py", "dataset.py", "features.py", "sample_time.py",
                       "context.py", "augment.py", "bout_formats.py", "psychology.py", "fencer_stats.py", "analysis_payloads.py",
                       "measurement_artifacts.py")
MOTION_SOURCES = ("analysis_payloads.py", "motion_timing.py", "calibration.py", "rules_fie.py", "dataset.py", "features.py",
                  "sample_time.py", "context.py", "augment.py", "bout_formats.py", "measurement_artifacts.py")
NUMERIC_FIELDS = ("left_score", "right_score", "phrase_idx", "n_valid_lights", "dt_ms", "coverage_L", "coverage_R",
                  "target_score", "bout_to", "touch_limit", "relay_index", "relay_idx", "start_left", "start_right", "end_left", "end_right",
                  "observed_start_left", "observed_start_right", "m_per_x", "cs_m_per_x", "height_L", "height_R",
                  "height_cm_L", "height_cm_R", "fotl_height", "fotr_height", "fie_id_L", "fie_id_R", "fotl_fie_id", "fotr_fie_id")
BOOL_FIELDS = ("is_team", "is_complete", "identity_ambiguous", "score_valid", "score_conflict")
TEXT_FIELDS = ("clip_id", "fotl_name", "fotr_name", "fencer_name", "opponent_name", "side", "gender", "weapon", "touch",
               "tournament_id", "bout_id", "source_bout_id", "event_id", "competition_id", "match_id", "team_match_id",
               "round_id", "round", "phase", "stage", "pool_id", "bout_format", "event_format", "event_type",
               "statistics_scope", "score_semantics", "scorer_type", "format_source", "format_confidence", "identity_source",
               "identity_confidence", "winner_side", "winner_source", "completion_source", "start_source", "end_source",
               "scale_method", "cs_scale_method", "height_source", "handedness_L", "handedness_R", "first_light", "touch_source")
STRUCTURED_FIELDS = ("touch_lights", "tournament_scale", "scale_by_segment", "fie_heights", "calibration_context")
ALIASES = {"clip_id": ("gfycat_gfy_id",), "fotl_name": ("left_name",), "fotr_name": ("right_name",),
           "dt_ms": ("dt_ms_green_minus_red",)}


class MeasurementArtifactError(ValueError):
    pass


def _sha(value):
    return hashlib.sha256(AB._canonical(value)).hexdigest()


def _missing(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, (float, np.floating)):
        return math.isnan(float(value))
    return isinstance(value, str) and value.strip().casefold() in MISSING


def _text(value):
    if _missing(value):
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (str, int, float, np.integer, np.floating)):
        raise MeasurementArtifactError("Semantic text must be a scalar")
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(value):
            raise MeasurementArtifactError("Nonfinite semantic identity")
        value = str(int(value)) if value.is_integer() else str(value)
    value = " ".join(unicodedata.normalize("NFC", str(value)).split())
    if len(value) > 4096 or re.match(r"^[A-Za-z]:[/\\]|^[/\\]", value):
        raise MeasurementArtifactError("Absolute paths/excessive locators are not semantic metadata")
    return value or None


def _number(value):
    if _missing(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        raise MeasurementArtifactError("Boolean supplied for a numeric measurement binding")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise MeasurementArtifactError("Invalid numeric measurement binding") from exc
    if not math.isfinite(number) or abs(number) > 1e12:
        raise MeasurementArtifactError("Nonfinite/out-of-range numeric metadata")
    return int(number) if number.is_integer() else number


def _boolean(value):
    if _missing(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if str(value).strip().casefold() in ("1", "1.0", "true"):
        return True
    if str(value).strip().casefold() in ("0", "0.0", "false"):
        return False
    raise MeasurementArtifactError("Invalid semantic boolean")


def _json_data(value, *, counter=None, depth=0, parse_strings=False):
    counter = [0] if counter is None else counter
    counter[0] += 1
    if depth > 32 or counter[0] > MAX_NODES:
        raise MeasurementArtifactError("Data tree exceeds bounds")
    if value is pd.NA or value is pd.NaT or value is None:
        return None
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject or value.size > 1000000:
            raise MeasurementArtifactError("Object/excessive arrays are not materialized data")
        value = value.tolist()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if not isinstance(key, (str, int)) or isinstance(key, bool):
                raise MeasurementArtifactError("Data object key is not portable")
            key = str(key)
            if len(key) > 256 or key in result:
                raise MeasurementArtifactError("Duplicate/excessive data key")
            result[key] = _json_data(item, counter=counter, depth=depth + 1, parse_strings=parse_strings)
        return result
    if isinstance(value, (list, tuple)):
        return [_json_data(item, counter=counter, depth=depth + 1, parse_strings=parse_strings) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)):
        if isinstance(value, str):
            if len(value) > 65536:
                raise MeasurementArtifactError("Excessive data string")
            if parse_strings and value.lstrip().startswith(("[", "{")):
                try:
                    parsed = json.loads(value, parse_constant=lambda _: None)
                except (ValueError, RecursionError):
                    pass
                else:
                    return _json_data(parsed, counter=counter, depth=depth + 1, parse_strings=True)
            if _missing(value):
                return None
            if re.search(r"(?:^|[\s'\"])[A-Za-z]:[/\\]|(?:^|[\s'\"])/(?:content|home|Users|tmp)/", value):
                raise MeasurementArtifactError("Private filesystem locator in materialized payload")
        elif isinstance(value, int) and value.bit_length() > 128:
            raise MeasurementArtifactError("Data integer exceeds bounds")
        return value
    raise MeasurementArtifactError(f"Non-data object is not serializable: {type(value).__name__}")


def _structured(value):
    if _missing(value):
        return None
    if isinstance(value, pd.DataFrame):
        raise MeasurementArtifactError("Use explicit portable mappings for calibration tables, not a DataFrame object")
    if isinstance(value, str):
        if len(value) > 65536:
            raise MeasurementArtifactError("Structured metadata exceeds bounds")
        try:
            value = AB.strict_json(value)
        except ValueError:
            try:
                value = ast.literal_eval(value)
            except (ValueError, SyntaxError, RecursionError, MemoryError) as exc:
                raise MeasurementArtifactError("Invalid structured metadata") from exc
    return _json_data(value)


def _numeric_tree(value):
    if isinstance(value, dict):
        return {key: _numeric_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_numeric_tree(item) for item in value]
    if _missing(value):
        return None
    if isinstance(value, str):
        try:
            return _number(value)
        except MeasurementArtifactError:
            return _text(value)
    return _json_data(value)


def _clip_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value):
        raise MeasurementArtifactError("Unsafe clip identity")
    AB.safe_relative(value)
    return value


def canonical_row(row, *, clip_id=None):
    if not isinstance(row, (Mapping, pd.Series)):
        raise MeasurementArtifactError("A clip metadata mapping is required")
    row = dict(row)
    result = {}
    for key in TEXT_FIELDS + NUMERIC_FIELDS + BOOL_FIELDS + STRUCTURED_FIELDS:
        values = [row[name] for name in (key, *ALIASES.get(key, ())) if name in row and not _missing(row[name])]
        converted = []
        for value in values or [None]:
            if key in NUMERIC_FIELDS:
                value = _number(value)
            elif key in BOOL_FIELDS:
                value = _boolean(value)
            elif key in STRUCTURED_FIELDS:
                value = _numeric_tree(_structured(value))
            else:
                value = _text(value)
            converted.append(value)
        if any(item != converted[0] for item in converted[1:]):
            raise MeasurementArtifactError(f"Conflicting semantic aliases: {key}")
        result[key] = converted[0]
    for key, mapping in {
        "gender": {"f": "female", "female": "female", "women": "female", "m": "male", "male": "male", "men": "male"},
        "weapon": {"f": "foil", "foil": "foil", "florete": "foil", "e": "epee", "epee": "epee", "épée": "epee", "espada": "epee", "s": "sabre", "sabre": "sabre", "saber": "sabre", "sable": "sabre"},
        "touch": {"l": "left", "left": "left", "r": "right", "right": "right", "both": "double", "double": "double"},
        "side": {"l": "L", "left": "L", "r": "R", "right": "R"},
        "winner_side": {"l": "left", "left": "left", "r": "right", "right": "right"},
    }.items():
        value = result[key]
        if value is not None:
            result[key] = mapping.get(value.casefold(), value)
    if clip_id is not None:
        _clip_id(clip_id)
        if result["clip_id"] is not None and result["clip_id"] != clip_id:
            raise MeasurementArtifactError("Requested clip ID differs from row")
        result["clip_id"] = clip_id
    _clip_id(result["clip_id"])
    lights = result["touch_lights"]
    if lights is not None and not isinstance(lights, dict):
        raise MeasurementArtifactError("touch_lights must be a channel mapping")
    result["touch_lights"] = {key: _number((lights or {}).get(key)) for key in ("red_L", "green_R", "white_L", "white_R")}
    if lights is not None and set(lights) - set(result["touch_lights"]):
        raise MeasurementArtifactError("Unknown light channels cannot be silently ignored")
    for field in ("tournament_scale", "scale_by_segment", "fie_heights", "calibration_context"):
        if result[field] is not None and not isinstance(result[field], dict):
            raise MeasurementArtifactError(f"{field} must be an explicit mapping")
    return result


class _NoDocstrings(ast.NodeTransformer):
    def _visit_body(self, node):
        self.generic_visit(node)
        if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
            node.body = node.body[1:]
        return node
    visit_Module = _visit_body
    visit_FunctionDef = _visit_body
    visit_AsyncFunctionDef = _visit_body
    visit_ClassDef = _visit_body


@lru_cache(maxsize=128)
def _ast_sha(text):
    tree = _NoDocstrings().visit(ast.parse(text))
    def stable(node):
        if isinstance(node, ast.AST):
            return [type(node).__name__, [[key, stable(value)] for key, value in ast.iter_fields(node)
                                          if not (key == "type_params" and not value)]]
        if isinstance(node, list):
            return [stable(value) for value in node]
        if isinstance(node, bytes):
            return {"bytes": node.hex()}
        if isinstance(node, complex):
            return {"complex": [node.real, node.imag]}
        if node is Ellipsis:
            return {"ellipsis": True}
        return node
    return _sha(stable(tree))


def _producer(kind):
    from . import analysis_payloads as AP, coach_panel as CP
    files = MEASUREMENT_SOURCES if kind == "measurements" else MOTION_SOURCES
    sources = {}
    for filename in files:
        path = SOURCE_ROOT / filename
        if not path.is_file() or path.stat().st_size > 2 * 1024 ** 2:
            raise MeasurementArtifactError("Producer source unavailable/excessive")
        sources[filename] = _ast_sha(path.read_text(encoding="utf-8-sig"))
    constants = {}
    for name in ("rules_fie", "clip_stats", "footwork", "armwork", "distance_control", "attack_continuity", "calibration", "stature"):
        module = importlib.import_module("." + name, __package__)
        selected = {}
        for key in ("PARAMS", "ONSET_PARAMS", "FEINT_V3_PARAMS", "HEIGHT_M", "BLADE_M", "ADV_V", "CONF_MIN",
                    "ALLEZ_HIP_M", "R_ALL", "SENSITIVITY", "STATURE_RANGE_M", "MIN_SEG_FRAMES"):
            if hasattr(module, key):
                value = getattr(module, key)
                if isinstance(value, dict):
                    value = {"<none>" if k is None else str(k): v for k, v in value.items()}
                selected[key] = _json_data(value)
        constants[name] = selected
    from . import stature as SA
    # Las constantes efectivas del estimador de estatura (literatura o artefacto ajustado) cambian los valores
    # materializados: entran en la huella del productor para que un artefacto nuevo invalide la cache.
    constants["stature"]["CALIBRATION"] = _json_data({key: value for key, value in SA.calibration_constants().items()
                                                      if key not in ("path",)})
    versions = {}
    for name in ("numpy", "pandas", "scipy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "unavailable"
    columns = {item["column"]: {"unit": item["unit"], "definition": item["definition"], "source": item["source"]} for item in AP.metric_catalog()}
    producer = {"schema": PRODUCER_SCHEMA, "kind": kind,
        "method": "coach_panel._one_clip(cs,fw,aw,dc,ac)" if kind == "measurements" else "analysis_payloads.build_clip_motion",
        "method_version": "materialized_evidence_v1", "source_ast_sha256": sources, "runtime_versions": versions,
        "runtime_parameters": constants, "reporting_version": CP.REPORTING_VERSION,
        "units": {"schema": "fencingly.materialized_units.v1", "columns": columns,
                  "unlisted_columns": "Use the preserved producer module definition; unit is not inferred from magnitude",
                  "fw_length": "leg_length", "aw_length": "torso_length", "ac_displacement": "leg_length",
                  "an_length": "m", "an_scale": "m_per_image_width_fraction_and_m_per_image_height_fraction",
                  "angles": "deg_2d_projection_scale_free",
                  "body_unit_to_metres": "value_in_leg_lengths * fw_leg_len_img * an_m_per_y (no population constant)",
                  "metres": "estimated_only_not_independently_calibrated", "fractions": "0..1_not_percentiles"},
        "policy": {"device": "cpu", "no_added_interpolation": True, "no_population_derivations": True,
                   "binary_scoring": "left_right_only_other_touch_unknown", "fie_heights": "bound_metadata_not_implicitly_applied",
                   "stature": "published_only_from_a_height_free_piste_geometry_scale_never_from_an_assumed_stature",
                   "independent_accuracy_validated": False}}
    producer["producer_sha256"] = _sha(producer)
    return producer


def measurement_producer():
    return _producer("measurements")


def motion_producer():
    return _producer("motion")


def _producer_valid(producer, kind):
    keys = {"schema", "kind", "method", "method_version", "source_ast_sha256", "runtime_versions", "runtime_parameters",
            "reporting_version", "units", "policy", "producer_sha256"}
    if not isinstance(producer, dict) or set(producer) != keys or producer["schema"] != PRODUCER_SCHEMA or producer["kind"] != kind:
        raise MeasurementArtifactError("Invalid producer descriptor")
    sources = producer["source_ast_sha256"]
    expected_files = set(MEASUREMENT_SOURCES if kind == "measurements" else MOTION_SOURCES)
    if not isinstance(sources, dict) or set(sources) != expected_files or any(not re.fullmatch(r"[a-f0-9]{64}", str(value)) for value in sources.values()):
        raise MeasurementArtifactError("Invalid path-independent producer source binding")
    if producer["producer_sha256"] != _sha({key: value for key, value in producer.items() if key != "producer_sha256"}):
        raise MeasurementArtifactError("Producer checksum mismatch")
    if not isinstance(producer["units"], dict) or producer["units"].get("schema") != "fencingly.materialized_units.v1":
        raise MeasurementArtifactError("Missing producer units")
    columns = producer["units"].get("columns")
    if (not isinstance(columns, dict) or len(columns) > 1000
            or any(not isinstance(key, str) or not isinstance(value, dict) or not isinstance(value.get("unit"), str)
                   for key, value in columns.items())
            or any(not isinstance(producer[key], str) for key in ("method", "method_version", "reporting_version"))
            or not isinstance(producer["runtime_versions"], dict) or not isinstance(producer["runtime_parameters"], dict)):
        raise MeasurementArtifactError("Producer method/unit/runtime types are invalid")
    if not isinstance(producer["policy"], dict) or producer["policy"].get("independent_accuracy_validated") is not False:
        raise MeasurementArtifactError("Unsupported measurement certification claim")


def _path(workspace, clip_id, kind):
    _clip_id(clip_id)
    root = AB._no_links(workspace)
    path = root / "analysis" / ("measurements" if kind == "measurements" else "moments") / f"{clip_id}.json"
    AB._no_links(path)
    return path


def _bounded_json(path):
    AB._no_links(path)
    if not 0 < path.stat().st_size <= MAX_JSON_BYTES:
        raise MeasurementArtifactError("Materialized JSON exceeds bounds or is empty")
    try:
        value = AB.strict_json(path.read_bytes())
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise MeasurementArtifactError("Materialized JSON is corrupt") from exc
    stack, nodes = [(value, 0)], 0
    while stack:
        item, depth = stack.pop()
        nodes += 1
        if depth > 40 or nodes > MAX_NODES:
            raise MeasurementArtifactError("Materialized JSON tree exceeds limits")
        if isinstance(item, dict):
            if any(len(key) > 4096 for key in item):
                raise MeasurementArtifactError("Materialized JSON key exceeds bounds")
            stack.extend((child, depth + 1) for child in item.values())
        elif isinstance(item, list):
            stack.extend((child, depth + 1) for child in item)
    return value


def _npz_sha(path):
    path = AB._no_links(path)
    if not path.is_file():
        return None
    if path.suffix.lower() != ".npz" or not 0 < path.stat().st_size <= MAX_NPZ_BYTES:
        raise MeasurementArtifactError("Invalid/excessive NPZ source")
    return AB.sha256_file(path)


def _same_sample(actual, expected):
    for key, value in expected.items():
        if key not in actual:
            return False
        other = actual[key]
        if isinstance(value, np.ndarray):
            if not isinstance(other, np.ndarray) or other.shape != value.shape or other.dtype != value.dtype or not np.array_equal(other, value, equal_nan=True):
                return False
        elif _json_data(other) != _json_data(value):
            return False
    return not bool(actual.get("prepared"))


def _source(sample, row, workspace, npz_path):
    from . import dataset as D, sample_time as ST
    if not isinstance(sample, dict) or not isinstance(sample.get("meta"), dict):
        raise MeasurementArtifactError("A raw NPZ sample with metadata is required")
    clip_id = _clip_id(str(sample["meta"].get("clip_id", "")))
    canonical = canonical_row(row, clip_id=clip_id)
    path = Path(npz_path) if npz_path is not None else Path(workspace) / "npz" / f"{clip_id}.npz"
    digest = _npz_sha(path)
    if digest is None:
        raise MeasurementArtifactError("NPZ source missing")
    with path.open("rb") as stream:
        AB._validate_nested(stream, "npz", AB.BundleLimits(max_nested_bytes=MAX_NPZ_BYTES))
    raw = D.load_sample(path)
    if raw["meta"].get("clip_id") != clip_id or not _same_sample(sample, raw):
        raise MeasurementArtifactError("Provided sample does not match the bound raw NPZ")
    if raw.get("time_s") is None or raw.get("light_observed") is None or raw["meta"].get("temporal_version") != ST.TEMPORAL_VERSION:
        raise MeasurementArtifactError("Legacy NPZ lacks the current temporal lineage; no implicit promotion")
    binding = {"schema": ROW_SCHEMA, "clip_id": clip_id, "input_npz_sha256": digest,
               "semantic_row": canonical, "semantic_row_sha256": _sha(canonical),
               "extraction": {"kind": "declared_temporal_contract", "temporal_version": raw["meta"].get("temporal_version"),
                              "pipeline_version": raw["meta"].get("pipeline_version"), "independently_revalidated": False}}
    return clip_id, canonical, deepcopy(raw), path, binding


def _write_new(path, value):
    payload = AB._canonical(value)
    if len(payload) > MAX_JSON_BYTES:
        raise MeasurementArtifactError("Materialized artifact exceeds size limit")
    path.parent.mkdir(parents=True, exist_ok=True)
    AB._no_links(path)
    fd, name = tempfile.mkstemp(prefix=".materialized-", suffix=".pending", dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        AB._publish_new(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return {"path": str(path), "artifact_sha256": AB.sha256_file(path), "schema": value["schema"], "reused": False}


def _binary_row(canonical):
    result = deepcopy(canonical)
    if result["touch"] not in ("left", "right"):
        result["touch"] = None
    return result


def _rows_valid(rows, canonical, producer, npz_sha):
    if (not isinstance(rows, list) or len(rows) != 2 or any(not isinstance(row, dict) or type(row.get("side")) is not str for row in rows)
            or {row["side"] for row in rows} != {"L", "R"}):
        raise MeasurementArtifactError("Measurements must contain exactly one L and one R row")
    for row in rows:
        if not isinstance(row, dict) or len(row) > 2000:
            raise MeasurementArtifactError("Invalid/excessive measurement row")
        side = row["side"]
        name = canonical["fotl_name" if side == "L" else "fotr_name"]
        opponent = canonical["fotr_name" if side == "L" else "fotl_name"]
        scored = (canonical["touch"] == ("left" if side == "L" else "right")) if canonical["touch"] in ("left", "right") else None
        expected = {"clip_id": canonical["clip_id"], "fencer_name": name, "opponent_name": opponent, "gender": canonical["gender"],
                    "weapon": canonical["weapon"], "tournament_id": canonical["tournament_id"], "bout_id": canonical["bout_id"],
                    "touch": canonical["touch"], "scored": scored, "n_valid_lights": canonical["n_valid_lights"],
                    "bout_format": canonical["bout_format"], "statistics_scope": canonical["statistics_scope"], "format_source": canonical["format_source"],
                    "metric_origin": "producer_materialized", "cache_npz_sha256": npz_sha, "cache_source_hash": producer["producer_sha256"]}
        if any(row.get(key) != value for key, value in expected.items()) or row.get("scored") is not scored:
            raise MeasurementArtifactError("Measurement identity/scoring/provenance differs from its binding")
        for column, definition in producer["units"].get("columns", {}).items():
            if column in row and row[column] is not None:
                value = row[column]
                if type(value) not in (int, float, bool) or isinstance(value, float) and not math.isfinite(value):
                    raise MeasurementArtifactError("Known scalar measurement has a nonnumeric value")
                if type(value) is bool and definition.get("unit") not in ("fraction", "boolean"):
                    raise MeasurementArtifactError("Boolean cannot replace a physical scalar")
        for prefix in MODULES:
            if f"err_{prefix}" not in row or row[f"err_{prefix}"] is not None:
                raise MeasurementArtifactError("Producer module failed; no complete materialization")
            for key, value in (("clip_id", canonical["clip_id"]), ("fencer_name", name), ("opponent_name", opponent), ("gender", canonical["gender"])):
                if prefix + "_" + key in row and row[prefix + "_" + key] != value:
                    raise MeasurementArtifactError("Prefixed measurement identity differs")
            if prefix + "_scored" in row and row[prefix + "_scored"] is not scored:
                raise MeasurementArtifactError("Prefixed scorer cannot be reassigned")


def export_measurements(sample, row, workspace, *, npz_path=None, reviewed=False, producer=None):
    from . import coach_panel as CP, stature as SA
    if type(reviewed) is not bool:
        raise MeasurementArtifactError("reviewed must be an explicit boolean declaration")
    clip_id, canonical, raw, npz, binding = _source(sample, row, workspace, npz_path)
    producer = deepcopy(producer) if producer is not None else measurement_producer()
    _producer_valid(producer, "measurements")
    target = _path(workspace, clip_id, "measurements")
    if target.exists():
        hit = load_measurements(workspace, clip_id, npz, canonical, expected_producer=producer)
        if hit["status"] != "hit" or hit["provenance"]["reviewed"] != reviewed:
            raise MeasurementArtifactError("Existing measurement artifact differs; use a new workspace version, never overwrite history")
        return {"path": str(target), "artifact_sha256": AB.sha256_file(target), "schema": SCHEMA, "reused": True}
    _, functions = CP._modules()
    if tuple(functions) != MODULES:
        raise MeasurementArtifactError("Unexpected native coaching module set")
    calculated = CP._one_clip(raw, _binary_row(canonical), functions)
    SA.attach_anthropometry(calculated, raw, _binary_row(canonical))
    for record in calculated:
        if any(record.get("err_" + prefix) is not None for prefix in MODULES):
            raise MeasurementArtifactError("Native coaching module failed; raw inputs retained, no completed materialization")
    rows = _json_data(calculated, parse_strings=True)
    for item in rows:
        item.update(touch=canonical["touch"], metric_origin="producer_materialized", cache_npz_sha256=binding["input_npz_sha256"],
                    cache_source_hash=producer["producer_sha256"], reporting_version=producer["reporting_version"],
                    extraction_provenance="declared_temporal_contract_not_revalidated", confidence_kind="heuristic_support_not_calibrated")
    _rows_valid(rows, canonical, producer, binding["input_npz_sha256"])
    if _npz_sha(npz) != binding["input_npz_sha256"]:
        raise MeasurementArtifactError("NPZ changed during materialization")
    value = {"schema": SCHEMA, "clip_id": clip_id, "binding": binding, "producer": producer, "reviewed": reviewed,
             "created_utc": datetime.now(timezone.utc).isoformat(), "rows": rows, "payload_sha256": _sha(rows),
             "origin": "producer_materialized", "recomputed_current": False}
    value["artifact_sha256"] = _sha(value)
    return _write_new(target, value)


def _miss(reason, kind, **details):
    return {"status": "miss", "reason": reason, "rows" if kind == "measurements" else "payload": None,
            "provenance": None, **details}


def _binding_valid(binding, clip_id):
    required = {"schema", "clip_id", "input_npz_sha256", "semantic_row", "semantic_row_sha256", "extraction"}
    if not isinstance(binding, dict) or set(binding) != required or binding["schema"] != ROW_SCHEMA or binding["clip_id"] != clip_id:
        raise MeasurementArtifactError("Invalid materialization input binding")
    for key in ("input_npz_sha256", "semantic_row_sha256"):
        if not isinstance(binding[key], str) or not re.fullmatch(r"[a-f0-9]{64}", binding[key]):
            raise MeasurementArtifactError("Invalid binding digest")
    canonical = canonical_row(binding["semantic_row"], clip_id=clip_id)
    if canonical != binding["semantic_row"] or _sha(canonical) != binding["semantic_row_sha256"]:
        raise MeasurementArtifactError("Semantic metadata binding checksum/canonicalization mismatch")
    if not isinstance(binding["extraction"], dict) or binding["extraction"].get("independently_revalidated") is not False:
        raise MeasurementArtifactError("Unsupported extraction validation claim")


def _lookup_binding(binding, producer, reviewed, npz_path, row, clip_id, kind, expected_producer, allow_historical):
    if type(reviewed) is not bool or type(allow_historical) is not bool:
        raise MeasurementArtifactError("Review/history flags must be JSON booleans")
    canonical = canonical_row(row, clip_id=clip_id)
    if canonical != binding["semantic_row"]:
        return _miss("semantic_metadata_changed", kind, changed_fields=[key for key in canonical if canonical[key] != binding["semantic_row"][key]])
    actual_hash = _npz_sha(npz_path)
    if actual_hash is None:
        return _miss("source_npz_missing", kind)
    if actual_hash != binding["input_npz_sha256"]:
        return _miss("source_npz_changed", kind)
    if binding["extraction"].get("kind") != "declared_temporal_contract":
        return _miss("legacy_extraction_not_supported", kind)
    comparison = "not_requested"
    if expected_producer is not None:
        _producer_valid(expected_producer, kind)
        matched = expected_producer["producer_sha256"] == producer["producer_sha256"]
        if not matched and not allow_historical:
            return _miss("producer_method_changed", kind)
        comparison = "matched_descriptor_not_recomputed" if matched else "different_method_explicit_historical_read"
    return {"status": "hit", "reason": None, "provenance": {"origin": "producer_materialized", "recomputed_current": False,
            "producer": deepcopy(producer), "method_comparison": comparison, "reviewed": reviewed,
            "review_semantics": "caller_declaration_not_independent_gold", "input_npz_sha256": actual_hash,
            "semantic_row_sha256": binding["semantic_row_sha256"], "extraction": deepcopy(binding["extraction"]),
            "integrity_is_not_authenticity": True}}


def load_measurements(workspace, clip_id, npz_path, row, *, expected_producer=None, allow_historical=False):
    target = _path(workspace, clip_id, "measurements")
    if not target.is_file():
        return _miss("materialization_missing", "measurements")
    value = _bounded_json(target)
    if not isinstance(value, dict):
        raise MeasurementArtifactError("Measurement artifact must be a JSON object")
    if value.get("schema") != SCHEMA:
        return _miss("legacy_or_unsupported_schema", "measurements")
    required = {"schema", "clip_id", "binding", "producer", "reviewed", "created_utc", "rows", "payload_sha256", "artifact_sha256", "origin", "recomputed_current"}
    if set(value) != required or value["clip_id"] != clip_id or value["origin"] != "producer_materialized" or value["recomputed_current"] is not False:
        raise MeasurementArtifactError("Measurement envelope identity/origin is corrupt")
    if _sha({key: item for key, item in value.items() if key != "artifact_sha256"}) != value["artifact_sha256"] or _sha(value["rows"]) != value["payload_sha256"]:
        raise MeasurementArtifactError("Materialized measurement checksum mismatch")
    _producer_valid(value["producer"], "measurements")
    _binding_valid(value["binding"], clip_id)
    _rows_valid(value["rows"], value["binding"]["semantic_row"], value["producer"], value["binding"]["input_npz_sha256"])
    result = _lookup_binding(value["binding"], value["producer"], value["reviewed"], npz_path, row, clip_id, "measurements", expected_producer, allow_historical)
    if result["status"] == "hit":
        result["rows"] = deepcopy(value["rows"])
        result["provenance"].update(created_utc=value["created_utc"], artifact_sha256=value["artifact_sha256"], payload_sha256=value["payload_sha256"])
    return result


def _motion_base(payload):
    result = deepcopy(payload)
    result["provenance"].pop("materialized_cache", None)
    return result


def _motion_valid(payload, clip_id):
    if (not isinstance(payload, dict) or payload.get("schema") != MOTION_SCHEMA or payload.get("clip_id") != clip_id
            or payload.get("time_unit") != "s" or payload.get("time_origin") not in ("touch", "window_start")
            or not isinstance(payload.get("provenance"), dict) or not isinstance(payload["provenance"].get("anchor_semantics"), dict)):
        raise MeasurementArtifactError("Motion identity/timing/anchor semantics are invalid")
    pose = payload.get("pose")
    if not isinstance(pose, dict) or pose.get("space") != "image_normalized" or pose.get("interpolate") is not False:
        raise MeasurementArtifactError("Motion must preserve native image-space/no-interpolation semantics")
    orientation = pose.get("orientation")
    if (not isinstance(orientation, dict) or orientation.get("side_indices") != {"L": 0, "R": 1}
            or orientation.get("mirrored") is not False or orientation.get("canonicalized") is not False):
        raise MeasurementArtifactError("Motion orientation may not silently reassign actors")
    if payload["provenance"].get("interpolation_added_after_preparation") is not False:
        raise MeasurementArtifactError("Motion declares unsupported interpolation")
    frames = pose.get("frames")
    if not isinstance(frames, list) or len(frames) > 300:
        raise MeasurementArtifactError("Motion frame budget exceeded")
    last = -float("inf")
    for frame in frames:
        if not isinstance(frame, dict) or type(frame.get("t")) not in (int, float) or not math.isfinite(frame["t"]) or frame["t"] < last:
            raise MeasurementArtifactError("Motion frame timeline is invalid")
        last = frame["t"]
        for key in ("left", "right"):
            joints = frame.get(key)
            if not isinstance(joints, list) or len(joints) != 17 or any(not isinstance(joint, list) or len(joint) != 3 for joint in joints):
                raise MeasurementArtifactError("Motion keypoint shape is invalid")
        for key in ("joint_observed", "joint_supported"):
            mask = frame.get(key)
            if not isinstance(mask, list) or len(mask) != 2 or any(not isinstance(side, list) or len(side) != 17 or any(type(flag) is not bool for flag in side) for side in mask):
                raise MeasurementArtifactError("Motion joint masks are invalid")
        if any(a and not b for arow, brow in zip(frame["joint_observed"], frame["joint_supported"]) for a, b in zip(arow, brow)):
            raise MeasurementArtifactError("Observed motion joints lack support")
        for key in ("observed", "supported"):
            flags = frame.get(key)
            if not isinstance(flags, list) or len(flags) != 2 or any(type(flag) is not bool for flag in flags):
                raise MeasurementArtifactError("Motion actor masks are invalid")
            if flags != [any(side) for side in frame["joint_" + key]]:
                raise MeasurementArtifactError("Actor and joint motion masks disagree")
        for key in ("frame_index", "segment", "camera_segment"):
            if type(frame.get(key)) is not int:
                raise MeasurementArtifactError("Motion segment/frame index must be integer")
        for side, key in enumerate(("left", "right")):
            for index, joint in enumerate(frame[key]):
                if any(value is not None and (type(value) not in (int, float) or not math.isfinite(value)) for value in joint):
                    raise MeasurementArtifactError("Motion joint coordinates must be numeric/null")
                if type(joint[2]) not in (int, float) or not 0 <= joint[2] <= 1:
                    raise MeasurementArtifactError("Motion confidence is invalid")
                if frame["joint_supported"][side][index]:
                    if joint[0] is None or joint[1] is None:
                        raise MeasurementArtifactError("Supported joint has missing coordinates")
                elif joint[:2] != [None, None] or joint[2] != 0:
                    raise MeasurementArtifactError("Unsupported joint must remain unknown, not a filled measurement")
    series = payload.get("series")
    if not isinstance(series, list) or len(series) > 128:
        raise MeasurementArtifactError("Motion series budget exceeded")
    for signal in series:
        if not isinstance(signal, dict) or not isinstance(signal.get("points"), list) or len(signal["points"]) > 300:
            raise MeasurementArtifactError("Motion point budget exceeded")
        last = -float("inf")
        for point in signal["points"]:
            if (not isinstance(point, dict) or type(point.get("t")) not in (int, float) or not math.isfinite(point["t"]) or point["t"] < last
                    or any(type(point.get(key)) is not bool for key in ("observed", "supported", "break_before"))
                    or point["observed"] and not point["supported"]):
                raise MeasurementArtifactError("Motion point timeline/masks are invalid")
            last = point["t"]
            if point.get("value") is not None and (type(point["value"]) not in (int, float) or not math.isfinite(point["value"])):
                raise MeasurementArtifactError("Motion value is invalid")


def export_cached_motion(sample, row, workspace, *, npz_path=None, reviewed=False, producer=None):
    from . import analysis_payloads as AP
    if type(reviewed) is not bool:
        raise MeasurementArtifactError("reviewed must be a boolean")
    clip_id, canonical, raw, npz, binding = _source(sample, row, workspace, npz_path)
    producer = deepcopy(producer) if producer is not None else motion_producer()
    _producer_valid(producer, "motion")
    target = _path(workspace, clip_id, "motion")
    if target.exists():
        result = load_cached_motion(workspace, clip_id, npz, canonical, expected_producer=producer)
        if result["status"] != "hit" or result["provenance"]["reviewed"] != reviewed:
            raise MeasurementArtifactError("Existing motion artifact differs; use a new workspace version")
        return {"path": str(target), "artifact_sha256": AB.sha256_file(target), "schema": MOTION_SCHEMA, "reused": True}
    payload = AP.build_clip_motion(raw, row=canonical, provenance={"input_npz_sha256": binding["input_npz_sha256"]})
    _motion_valid(payload, clip_id)
    guard = {"schema": MOTION_BINDING_SCHEMA, "binding": binding, "producer": producer, "reviewed": reviewed,
             "created_utc": datetime.now(timezone.utc).isoformat(), "payload_sha256": _sha(payload)}
    guard["guard_sha256"] = _sha(guard)
    payload["provenance"]["materialized_cache"] = guard
    if _npz_sha(npz) != binding["input_npz_sha256"]:
        raise MeasurementArtifactError("NPZ changed during motion materialization")
    return _write_new(target, payload)


def load_cached_motion(workspace, clip_id, npz_path, row, *, expected_producer=None, allow_historical=False):
    target = _path(workspace, clip_id, "motion")
    if not target.is_file():
        return _miss("materialization_missing", "motion")
    payload = _bounded_json(target)
    if not isinstance(payload, dict):
        raise MeasurementArtifactError("Motion artifact must be an object")
    if payload.get("schema") != MOTION_SCHEMA:
        return _miss("legacy_or_unsupported_schema", "motion")
    guard = (payload.get("provenance") or {}).get("materialized_cache") if isinstance(payload.get("provenance"), dict) else None
    if not isinstance(guard, dict) or guard.get("schema") != MOTION_BINDING_SCHEMA:
        return _miss("legacy_motion_without_semantic_binding", "motion")
    required = {"schema", "binding", "producer", "reviewed", "created_utc", "payload_sha256", "guard_sha256"}
    if set(guard) != required or guard["guard_sha256"] != _sha({key: value for key, value in guard.items() if key != "guard_sha256"}):
        raise MeasurementArtifactError("Motion guard checksum/schema mismatch")
    _binding_valid(guard["binding"], clip_id)
    if _sha(_motion_base(payload)) != guard["payload_sha256"] or payload.get("provenance", {}).get("input_npz_sha256") != guard["binding"].get("input_npz_sha256"):
        raise MeasurementArtifactError("Motion payload/source checksum mismatch")
    _producer_valid(guard["producer"], "motion")
    _motion_valid(payload, clip_id)
    result = _lookup_binding(guard["binding"], guard["producer"], guard["reviewed"], npz_path, row, clip_id, "motion", expected_producer, allow_historical)
    if result["status"] == "hit":
        result["payload"] = deepcopy(payload)
        result["provenance"].update(created_utc=guard["created_utc"], payload_sha256=guard["payload_sha256"])
    return result
