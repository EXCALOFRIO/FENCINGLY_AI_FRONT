from __future__ import annotations

import copy
import hashlib
import json
import math
import platform
import warnings
from pathlib import Path

import numpy as np
from . import sample_time as ST


FEATURE_SCHEMA_VERSION = 4
FEATURE_MASK_POLICY = "supported_real_endpoints_both_torsos_per_family_v1"
ASPECT_CONVENTION = "body_xy_isotropic_torso_units__geometry_x_scaled_W_over_H__absolute_xy_image_fraction"
ASPECT_SOURCE = "meta.size=[width,height]; missing_size_explicit_default=16/9"
TRAINING_INTENT = "post_touch_winner"
TARGET_FPS = 30.0
MAX_FEATURES = 4096
MAX_TIMESTEPS = 256
SOURCE_FILES = ("feature_contract.py", "features.py", "dataset.py", "sample_time.py", "context.py", "augment.py", "normalizer.py",
                "models.py", "models_zoo.py", "train.py", "store.py", "aux_targets.py")
SEMANTIC_SOURCE_FILES = ("feature_contract.py", "features.py", "context.py", "normalizer.py", "sample_time.py", "dataset.py",
                         "augment.py", "models.py", "models_zoo.py")
RUNTIME_COMPATIBILITY_VERSION = 1


class ContractError(ValueError):
    pass


class LegacyContractWarning(UserWarning):
    pass


def normalize_weapon(weapon):
    aliases = {"foil": "foil", "florete": "foil", "epee": "epee", "épée": "epee", "espada": "epee",
               "sabre": "sabre", "saber": "sabre", "sable": "sabre"}
    return aliases.get(str(weapon).strip().lower())


def source_provenance():
    import torch
    root = Path(__file__).parent
    return {"source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in SOURCE_FILES},
            "python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__)}


def _runtime_value(value, depth=0):
    import inspect, types
    if depth > 24:
        raise ContractError("runtime binding demasiado recursivo")
    if isinstance(value, types.CodeType):
        return {"bytecode": value.co_code.hex(), "constants": [_runtime_value(v, depth + 1) for v in value.co_consts],
                "names": list(value.co_names), "varnames": list(value.co_varnames), "freevars": list(value.co_freevars),
                "cellvars": list(value.co_cellvars), "argcount": value.co_argcount, "posonly": value.co_posonlyargcount,
                "kwonly": value.co_kwonlyargcount, "flags": value.co_flags,
                "exceptions": getattr(value, "co_exceptiontable", b"").hex()}
    if inspect.isfunction(value):
        code = value.__code__
        if value.__doc__ is not None and code.co_consts and code.co_consts[0] == value.__doc__:
            code = code.replace(co_consts=(None,) + code.co_consts[1:])
        return {"code": _runtime_value(code, depth + 1), "defaults": _runtime_value(value.__defaults__, depth + 1),
                "kwdefaults": _runtime_value(value.__kwdefaults__, depth + 1),
                "closure": [_runtime_value(cell.cell_contents, depth + 1) for cell in (value.__closure__ or ())]}
    if isinstance(value, np.ndarray):
        return {"array_sha256": array_sha256(value)}
    if isinstance(value, np.generic):
        return _runtime_value(value.item(), depth + 1)
    if isinstance(value, dict):
        return {str(k): _runtime_value(v, depth + 1) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (tuple, list)):
        return {type(value).__name__: [_runtime_value(v, depth + 1) for v in value]}
    if isinstance(value, (set, frozenset)):
        values = [_runtime_value(v, depth + 1) for v in value]
        return {type(value).__name__: sorted(values, key=lambda v: json.dumps(v, sort_keys=True))}
    if isinstance(value, bytes):
        return {"bytes": value.hex()}
    if isinstance(value, complex):
        return {"complex": [value.real, value.imag]}
    if value is None or isinstance(value, (str, int, float, bool)):
        return _json_value(value)
    if inspect.ismodule(value):
        return {"module": value.__name__}
    if isinstance(value, type):
        return {"type": value.__module__ + "." + value.__qualname__}
    return {"symbol_type": type(value).__module__ + "." + type(value).__qualname__}


def _module_bindings_sha256(module):
    import inspect
    bindings = {}
    for name, value in sorted(vars(module).items()):
        if name.startswith("__"):
            continue
        if inspect.isfunction(value):
            bindings[name] = _runtime_value(value)
        elif isinstance(value, type) and value.__module__ == module.__name__:
            methods = {}
            for key, method in sorted(vars(value).items()):
                if isinstance(method, (staticmethod, classmethod)):
                    method = method.__func__
                if inspect.isfunction(method):
                    methods[key] = _runtime_value(method)
            bindings[name] = methods
        elif name.isupper():
            bindings[name] = _runtime_value(value)
    payload = json.dumps(bindings, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def runtime_compatibility():
    import importlib, sys, torch
    sources, bindings = {}, {}
    for name in SEMANTIC_SOURCE_FILES:
        module = importlib.import_module("." + name[:-3], __package__)
        path = Path(module.__file__)
        if path.suffix != ".py":
            raise ContractError(f"Fuente runtime no verificable: {name}")
        sources[name] = file_sha256(path)
        bindings[name] = _module_bindings_sha256(module)
    train = importlib.import_module(".train", __package__)
    tensor_path = {"SeqData.__init__": train.SeqData.__init__, "SeqData.raw": train.SeqData.raw,
                   "SeqData.raw_data": train.SeqData.raw_data, "SeqData.features_with_mask": train.SeqData.features_with_mask,
                   "SeqData.features": train.SeqData.features, "SeqData._record_names": train.SeqData._record_names,
                   "predict": train.predict, "_predict_view": train._predict_view}
    tensor_payload = json.dumps({name: _runtime_value(func) for name, func in tensor_path.items()},
                                sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return {"version": RUNTIME_COMPATIBILITY_VERSION, "policy": "exact_sources_and_loaded_python_bindings_v1",
            "semantic_source_sha256": sources, "runtime_bindings_sha256": bindings,
            "training_tensor_path_sha256": hashlib.sha256(tensor_payload).hexdigest(),
            "raw_provenance_only_files": [name for name in SOURCE_FILES if name not in SEMANTIC_SOURCE_FILES],
            "python_bytecode_format": sys.implementation.cache_tag,
            "numpy_version": np.__version__, "torch_version": str(torch.__version__).split("+")[0]}


def validate_runtime_compatibility(contract):
    provenance = contract.get("provenance")
    if not isinstance(provenance, dict) or not isinstance(provenance.get("source_sha256"), dict):
        raise ContractError("Falta provenance de fuentes para validar compatibility runtime")
    declared = contract.get("compatibility")
    if not isinstance(declared, dict) or type(declared.get("version")) is not int or declared["version"] != RUNTIME_COMPATIBILITY_VERSION:
        raise ContractError("Falta compatibility runtime verificable; no se infiere a partir de F/nombres/provenance")
    for key in ("semantic_source_sha256", "runtime_bindings_sha256"):
        if not isinstance(declared.get(key), dict) or set(declared[key]) != set(SEMANTIC_SOURCE_FILES):
            raise ContractError(f"Mapa de compatibility runtime invalido: {key}")
    runtime = runtime_compatibility()
    for key in ("python_bytecode_format", "numpy_version", "torch_version"):
        if declared.get(key) != runtime[key]:
            raise ContractError(f"Politica runtime estricta NO portable: {key} bundle={declared.get(key)!r}, actual={runtime[key]!r}; equivalencia entre entornos no validada")
    for name in SEMANTIC_SOURCE_FILES:
        actual = runtime["semantic_source_sha256"][name]
        if contract["provenance"]["source_sha256"].get(name) != actual:
            raise ContractError(f"Incompatibilidad runtime estricta en provenance: {name} (bytes/EOL); no se presume equivalencia portable")
        if declared.get("semantic_source_sha256", {}).get(name) != actual:
            raise ContractError(f"Manifiesto runtime incompatible con los bytes de {name}")
        if declared.get("runtime_bindings_sha256", {}).get(name) != runtime["runtime_bindings_sha256"][name]:
            raise ContractError(f"Bindings runtime incompatibles: {name}; reinicie el proceso si hay imports obsoletos")
    if declared.get("training_tensor_path_sha256") != runtime["training_tensor_path_sha256"]:
        raise ContractError("Ruta de tensores de train.py incompatible con el runtime")
    if declared != runtime:
        raise ContractError("Politica o versiones runtime incompatibles")


def select_split_indices(meta, split):
    from .split_contract import SPLITS
    if split is None:
        return np.arange(len(meta))
    if not isinstance(split, str) or split not in SPLITS:
        raise ContractError(f"split desconocido: {split!r}; esperados {SPLITS}")
    if "split" not in meta.columns:
        raise ContractError(f"Falta columna split para la particion solicitada {split!r}; None solo es exploratorio")
    labels = meta["split"]
    if labels.isna().any() or not labels.isin(SPLITS).all():
        raise ContractError("Columna split con etiquetas faltantes o desconocidas")
    indices = np.flatnonzero(labels.to_numpy() == split)
    if not len(indices):
        raise ContractError(f"split solicitado ausente: {split!r}; no se sustituye por otra particion")
    return indices


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _json_value(value):
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite": repr(value)}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Provenance no serializable: {type(value).__name__}")


def sample_digest(samples):
    h = hashlib.sha256()
    for sample in samples:
        for key in sorted(sample):
            value = sample[key]
            h.update(key.encode("utf-8") + b"\0")
            if isinstance(value, np.ndarray):
                a = np.ascontiguousarray(value)
                if a.dtype.hasobject:
                    raise ContractError("Provenance: no se admiten arrays object")
                header = json.dumps([a.dtype.str, list(a.shape)], separators=(",", ":")).encode()
                payload = a.tobytes()
            else:
                header = b"json"
                payload = json.dumps(_json_value(value), sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            h.update(len(header).to_bytes(8, "big") + header)
            h.update(len(payload).to_bytes(8, "big") + payload)
        h.update(b"\0end_sample\0")
    return {"n_samples": len(samples), "sha256": h.hexdigest(), "digest_format": "sorted_sample_keys_length_prefixed_v1"}


def array_sha256(array):
    return sample_digest([{"array": np.asarray(array)}])["sha256"]


def validate_sample(sample):
    meta = sample.get("meta") or {}
    if meta.get("store_legacy_unverified"):
        raise ContractError("Legacy store sin convencion geometrica/temporal verificable: reconstruya desde NPZ")
    version = meta.get("prepared_temporal_version")
    if version is not None and version != ST.TEMPORAL_VERSION:
        raise ContractError("Version temporal de la muestra incompatible")
    size = meta.get("size")
    if size is not None:
        try:
            a = np.asarray(size, float)
        except (ValueError, TypeError) as error:
            raise ContractError("meta.size invalido") from error
        if a.shape != (2,) or not np.isfinite(a).all() or (a <= 0).any():
            raise ContractError("meta.size debe ser [width,height] positivo y finito")


def context_names(names):
    return [name for name in names if name.startswith(("ctx_", "audio_", "light_"))]


def make_contract(names, T_max, training_intent=TRAINING_INTENT, *, weapon="foil", provenance=None):
    p = source_provenance()
    p["training"] = copy.deepcopy(provenance) if provenance is not None else {"origin": "explicit_caller_assertion"}
    contract = {"feature_schema_version": FEATURE_SCHEMA_VERSION, "feature_names": list(names), "n_features": len(names),
                "aspect_convention": ASPECT_CONVENTION, "aspect_source": ASPECT_SOURCE, "mask_policy": FEATURE_MASK_POLICY,
                "context_names": context_names(names),
                "temporal": {"T_max": T_max, "target_fps": TARGET_FPS, "alignment": "right", "truncation": "tail",
                             "preparation_version": ST.TEMPORAL_VERSION},
                "training_intent": training_intent, "weapon": normalize_weapon(weapon), "class_names": ["left", "right"],
                "provenance": p, "compatibility": runtime_compatibility()}
    return validate_contract(contract)


def validate_names(names, n_features=None):
    if not isinstance(names, (list, tuple)) or not names or len(names) > MAX_FEATURES:
        raise ContractError("feature_names debe ser una lista no vacia de tamano acotado")
    if any(not isinstance(n, str) or not n or len(n) > 256 for n in names) or len(set(names)) != len(names):
        raise ContractError("feature_names contiene nombres invalidos o duplicados")
    if n_features is not None and (isinstance(n_features, bool) or n_features != len(names)):
        raise ContractError(f"n_features={n_features} no coincide con {len(names)} nombres")
    return list(names)


def validate_contract_structure(contract):
    """Validate schema/provenance only, NOT permission to execute weights.

    The native gate is validate_contract. Portable bundles additionally require
    the v3 semantic/conformance checks and a process-local receipt from the loader.
    """
    if not isinstance(contract, dict):
        raise ContractError("Falta feature_contract explicito; no se puede adivinar la semantica de los pesos")
    c = copy.deepcopy(contract)
    if type(c.get("feature_schema_version")) is not int or c["feature_schema_version"] != FEATURE_SCHEMA_VERSION:
        raise ContractError("feature_schema_version incompatible: los mismos F/nombres no garantizan las mismas unidades")
    names = validate_names(c.get("feature_names"), c.get("n_features"))
    if c.get("n_features") != len(names):
        raise ContractError("Falta n_features en el contrato")
    if c.get("aspect_convention") != ASPECT_CONVENTION or c.get("aspect_source") != ASPECT_SOURCE:
        raise ContractError("aspect convention incompatible")
    if c.get("mask_policy") != FEATURE_MASK_POLICY:
        raise ContractError("Politica de observacion/mascaras incompatible")
    if c.get("context_names") != context_names(names):
        raise ContractError("context_names u orden incompatibles con feature_names")
    temporal = c.get("temporal")
    if not isinstance(temporal, dict) or type(temporal.get("T_max")) is not int or not 1 <= temporal["T_max"] <= MAX_TIMESTEPS:
        raise ContractError("temporal.T_max debe ser un entero positivo acotado")
    if (temporal.get("target_fps") != TARGET_FPS or temporal.get("alignment") != "right" or temporal.get("truncation") != "tail"
            or temporal.get("preparation_version") != ST.TEMPORAL_VERSION):
        raise ContractError("Contrato temporal incompatible (fps, alineacion o truncado)")
    if c.get("training_intent") != TRAINING_INTENT:
        raise ContractError("training_intent incompatible: este pipeline solo admite clasificacion post-tocado, no anticipacion")
    if c.get("weapon") not in ("foil", "epee", "sabre") or c.get("class_names") != ["left", "right"]:
        raise ContractError("Arma o clases del contrato incompatibles")
    provenance = c.get("provenance")
    if not isinstance(provenance, dict) or not isinstance(provenance.get("training"), dict) or not provenance["training"]:
        raise ContractError("Falta provenance exacta del entrenamiento o declaracion de origen")
    hashes = provenance.get("source_sha256")
    if not isinstance(hashes, dict) or not all(name in hashes for name in SOURCE_FILES):
        raise ContractError("Faltan hashes de fuentes en provenance")
    for name, digest in hashes.items():
        if not isinstance(digest, str) or len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ContractError(f"Hash de procedencia invalido: {name}")
    try:
        c = json.loads(json.dumps(c, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ContractError("Contrato no serializable como JSON estricto") from error
    return c


def validate_contract(contract):
    """Native exact-runtime gate; the default policy is intentionally unchanged."""
    c = validate_contract_structure(contract)
    validate_runtime_compatibility(c)
    return c


def validate_normalizer(normalizer, names):
    if normalizer is None:
        return
    if list(normalizer.names) != list(names):
        raise ContractError("Nombres/orden del normalizer incompatibles con feature_names")
    for key in ("center", "scale", "skip"):
        a = np.asarray(getattr(normalizer, key, None))
        if a.shape != (len(names),) or (key != "skip" and not np.isfinite(a).all()):
            raise ContractError(f"Tamano/valores invalidos del normalizer.{key}")
    if (np.asarray(normalizer.scale) <= 0).any():
        raise ContractError("normalizer.scale debe ser positivo")
    if not math.isfinite(float(normalizer.clip)) or normalizer.clip < 0 or not math.isfinite(float(normalizer.eps)) or normalizer.eps <= 0:
        raise ContractError("normalizer clip/eps invalidos")


def resolve_contract(model, T_max=None, *, allow_legacy=False, legacy_contract=None):
    meta = getattr(model, "meta", {}) or {}
    attribute_contract = getattr(model, "feature_contract", None)
    metadata_contract = meta.get("feature_contract")
    if attribute_contract is not None and metadata_contract is not None and attribute_contract != metadata_contract:
        raise ContractError("Contratos runtime del modelo y metadatos contradictorios")
    contract = attribute_contract or metadata_contract
    if contract is None or getattr(model, "legacy_unverified", False):
        warnings.warn("Legacy model sin contrato verificable: F y nombres no prueban compatibilidad isotropica", LegacyContractWarning, stacklevel=2)
        if not allow_legacy:
            raise ContractError("Legacy model rechazado: requiere allow_legacy=True y legacy_contract explicito, o reentrenamiento")
        contract = legacy_contract or getattr(model, "legacy_contract", None)
        if contract is None:
            raise ContractError("Legacy opt-in requiere legacy_contract explicito; no se adivinan T_max, nombres ni unidades")
    from . import portable_contract as PC
    c = PC.resolve_loaded_contract(model, contract)
    if c is None:
        c = validate_contract(contract)
    if T_max is not None and T_max != c["temporal"]["T_max"]:
        raise ContractError(f"T_max={T_max} no coincide con bundle T_max={c['temporal']['T_max']}")
    names = getattr(model, "feature_names", None)
    if names is not None and list(names) != c["feature_names"]:
        raise ContractError("model.feature_names: nombres/orden no coinciden con el contrato")
    count = getattr(model, "n_features", None)
    if count is not None and count != c["n_features"]:
        raise ContractError("model.n_features no coincide con el contrato")
    if meta.get("feature_names") is not None and meta["feature_names"] != c["feature_names"]:
        raise ContractError("meta.feature_names no coincide con el contrato")
    validate_normalizer(getattr(model, "normalizer", None), c["feature_names"])
    return c


def validate_features(X, names, contract):
    names = validate_names(names)
    if names != contract["feature_names"]:
        raise ContractError("feature_names u orden incompatibles con el bundle; no se reordenan ni adivinan")
    if not isinstance(X, np.ndarray) or X.ndim != 2 or X.shape[1] != contract["n_features"]:
        raise ContractError("Tamano de la matriz de rasgos incompatible con el contrato")
    if not np.isfinite(X).all():
        raise ContractError("Rasgos no finitos")


def model_training_skipped(model):
    info = getattr(model, "train_info", None) or (getattr(model, "meta", {}) or {}).get("train_info") or {}
    return info.get("status") == "skipped_no_valid_training_samples"


def resolve_temperature(model, temperature=None):
    meta = getattr(model, "meta", {}) or {}
    if meta.get("temperature_application", "post_tta_probability_power") != "post_tta_probability_power":
        raise ContractError("temperature_application incompatible")
    value = temperature if temperature is not None else meta.get("temperature", getattr(model, "temperature", 1.0))
    if isinstance(value, bool):
        raise ContractError("temperature debe ser positiva y finita")
    try:
        value = float(value)
    except (TypeError, ValueError) as error:
        raise ContractError("temperature invalida") from error
    if not math.isfinite(value) or value <= 0:
        raise ContractError("temperature debe ser positiva y finita")
    return value


def scale_probabilities(probs, temperature):
    p = np.asarray(probs, np.float32)
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or p.shape[-1] != 2:
        raise ContractError("Probabilidades binarias invalidas")
    if not np.allclose(p.sum(-1), 1., atol=1e-5):
        raise ContractError("Probabilidades no normalizadas")
    if temperature == 1.:
        return p
    z = np.log(np.clip(p, 1e-7, 1)) / temperature
    z -= z.max(-1, keepdims=True)
    p = np.exp(z)
    return (p / p.sum(-1, keepdims=True)).astype(np.float32)
