"""Opt-in v3 portability: a bounded numeric archive plus CPU conformance evidence.

No source from a bundle is executed, no pickle is used by v3, and no author
identity is authenticated. Native v2 contracts remain exact-runtime contracts.
Only the loader can issue a process-local execution receipt after checking the
original training contract, local source/bindings, features AND actual weights.
"""
from __future__ import annotations

import ast
import contextlib
import copy
import datetime
import hashlib
import importlib
import inspect
import io
import json
import math
import platform
import struct
import sys
import types
import weakref
import zipfile
from pathlib import Path

import numpy as np
import torch

from . import feature_contract as FC

FORMAT_VERSION = 3
ATTESTATION_VERSION = 1
PROFILE_ID = "cpu-float32-eval-v1"
ENTRY_LIMITS = {"weights.bin": 64 * 1024 ** 2, "meta.json": 2 * 1024 ** 2,
                "normalizer.json": 2 * 1024 ** 2, "attestation.json": 2 * 1024 ** 2,
                "conformance.json": 16 * 1024 ** 2}
REQUIRED_ENTRIES = ("weights.bin", "meta.json", "attestation.json", "conformance.json")
TOLERANCES = {"features": {"atol": 1e-5, "rtol": 1e-5},
              "normalized": {"atol": 2e-5, "rtol": 1e-5},
              "logits": {"atol": 1e-5, "rtol": 1e-4},
              "probabilities": {"atol": 1e-6, "rtol": 1e-5},
              "attention": {"atol": 1e-6, "rtol": 1e-5},
              "time": {"atol": 1e-10, "rtol": 1e-10}}
CAPABILITIES = {"implementation": "CPython", "python": ">=3.10,<3.15", "numpy": ">=1.24,<3",
                "torch": ">=2.1,<3", "byteorder": "little", "pointer_bits": 64,
                "device": "cpu", "floating_dtype": "float32", "eval": True,
                "reference_threads": 1, "autocast": False,
                "policy": "version_range_is_only_a_capability_gate_spec_and_conformance_must_also_pass"}
# Whole extractor modules (including constants), but only inference tensor paths
# in the training driver. No dependency on an installation's absolute path/EOL.
SEMANTIC_SCOPE = {
    "features.py": None, "sample_time.py": None, "dataset.py": None,
    "context.py": None, "normalizer.py": None, "augment.py": None,
    "models.py": None, "models_zoo.py": None, "feature_contract.py": None,
    "portable_contract.py": None,
    "train.py": ("SeqData.__init__", "SeqData.__len__", "SeqData.raw", "SeqData.raw_data",
                 "SeqData.features_with_mask", "SeqData.features", "SeqData._record_names", "predict", "_predict_view",
                 "_strict_json", "_bundle_entries", "_model_class", "_architecture", "_checked_model",
                 "_normalizer_dict", "_load_normalizer", "save_bundle", "load_bundle"),
    "infer.py": ("model_probs",),
}
DTYPES = {"F32": ("<f4", torch.float32), "I64": ("<i8", torch.int64),
          "I32": ("<i4", torch.int32), "U8": ("u1", torch.uint8), "BOOL": ("?", torch.bool)}
MODEL_CASES = ("base", "missing_cells", "all_missing", "one_frame", "empty", "fps_29_991", "audio_lights", "long_tail")
# In-process authority is deliberately not a serializable model attribute.
_receipts = weakref.WeakKeyDictionary()


def _json_bytes(value):
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as error:
        raise FC.ContractError("Portable: JSON no finito o no serializable") from error


def _sha(payload):
    return hashlib.sha256(payload).hexdigest()


def _digest(value):
    return _sha(_json_bytes(value))


def _plain(value):
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject or not np.isfinite(value).all():
            raise FC.ContractError("Portable: array no numerico/finito")
        return value.tolist()
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if value is None or type(value) in (str, int, float, bool):
        if isinstance(value, float) and not math.isfinite(value):
            raise FC.ContractError("Portable: numero no finito")
        return value
    raise FC.ContractError(f"Portable: valor no numerico/JSON: {type(value).__name__}")


def runtime_environment():
    return {"python": platform.python_version(), "implementation": platform.python_implementation(),
            "python_bytecode_format": sys.implementation.cache_tag, "numpy": str(np.__version__),
            "torch": str(torch.__version__), "platform": platform.platform(),
            "byteorder": sys.byteorder, "pointer_bits": struct.calcsize("P") * 8,
            "reference_device": "cpu", "reference_dtype": "float32", "reference_threads": 1}


def _version(value):
    import re
    match = re.match(r"^(\d+)\.(\d+)(?:\.\d+)?(?:[+a-zA-Z0-9.\-]*)$", str(value))
    if match is None or len(str(value)) > 128:
        raise FC.ContractError(f"Portable: version no interpretable: {value!r}")
    return int(match[1]), int(match[2])


def check_capabilities():
    env = runtime_environment()
    if (env["implementation"] != "CPython" or not (3, 10) <= _version(env["python"]) < (3, 15)
            or not (1, 24) <= _version(env["numpy"]) < (3, 0) or not (2, 1) <= _version(env["torch"]) < (3, 0)
            or env["byteorder"] != "little" or env["pointer_bits"] != 64 or sys.flags.optimize != 0
            or not hasattr(torch.nn.Module, "to_empty")):
        raise FC.ContractError("Portable: runtime fuera de las capacidades v1 (CPython 3.10-3.14 sin -O, NumPy 1.24/2.x, Torch 2.1+, CPU64 little-endian)")
    return env


def profile():
    return {"id": PROFILE_ID, "capabilities": copy.deepcopy(CAPABILITIES), "tolerances": copy.deepcopy(TOLERANCES),
            "mask_schema_and_integer_comparison": "exact", "scope": "post_touch_standard_78_features_cpu_eval",
            "authenticity": "not_authenticated", "gpu_conformance": "not_claimed"}


def _ast_value(node):
    """Versioned AST encoding: no positions/comments/docstrings, empty type_params normalized.

    Annotations remain significant (notably dataclass fields). There is no
    ast.unparse/compiler-bytecode hash in the cross-runtime fingerprint.
    """
    if isinstance(node, ast.AST):
        fields = []
        for name, value in ast.iter_fields(node):
            if name in ("type_comment", "type_ignores") or (name == "type_params" and not value):
                continue
            if name == "body" and isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if value and isinstance(value[0], ast.Expr) and isinstance(value[0].value, ast.Constant) and isinstance(value[0].value.value, str):
                    value = value[1:]
            fields.append([name, _ast_value(value)])
        return [type(node).__name__, fields]
    if isinstance(node, list):
        return [_ast_value(v) for v in node]
    if node is Ellipsis:
        return {"literal": "ellipsis"}
    if isinstance(node, bytes):
        return {"bytes": node.hex()}
    if isinstance(node, complex):
        return {"complex": [node.real, node.imag]}
    return node


def canonical_ast_sha256(source):
    return _digest(_ast_value(ast.parse(source)))


def _binding_value(value):
    if inspect.ismodule(value):
        return {"module": value.__name__}
    if inspect.isfunction(value) or isinstance(value, type) or inspect.isbuiltin(value):
        return {"symbol": value.__module__ + "." + value.__qualname__}
    if isinstance(value, np.dtype):
        return {"dtype": value.str}
    if isinstance(value, torch.dtype):
        return {"torch_dtype": str(value)}
    if isinstance(value, (tuple, list)):
        return {type(value).__name__: [_binding_value(v) for v in value]}
    if isinstance(value, dict):
        return {str(k): _binding_value(v) for k, v in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (set, frozenset)):
        return {type(value).__name__: sorted((_binding_value(v) for v in value), key=lambda v: _json_bytes(v))}
    if isinstance(value, bytes):
        return {"bytes": value.hex()}
    if value is Ellipsis:
        return {"literal": "ellipsis"}
    return _plain(value)


def _code_for(parent, name):
    candidates = [v for v in parent.co_consts if isinstance(v, types.CodeType) and v.co_name == name]
    if len(candidates) != 1:
        raise FC.ContractError(f"Portable: codigo local ambiguo: {name}")
    return candidates[0]


def _function_binding(func, code, node, label, globals_dict):
    if isinstance(func, (staticmethod, classmethod)):
        func = func.__func__
    if not inspect.isfunction(func):
        raise FC.ContractError(f"Portable: binding no verificable: {label}")
    original = inspect.unwrap(func)
    if original.__globals__ is not globals_dict:
        raise FC.ContractError(f"Portable: binding con globals ajenos al source verificado: {label}")
    # Only known decorators are admitted; a fake __wrapped__ cannot hide a new wrapper.
    decorators = [ast.unparse(d) for d in node.decorator_list if not (isinstance(d, ast.Name) and d.id in ("staticmethod", "classmethod"))]
    if decorators:
        factories = {"torch.no_grad()": torch.no_grad(), "contextlib.contextmanager": contextlib.contextmanager}
        if len(decorators) != 1 or decorators[0] not in factories:
            raise FC.ContractError(f"Portable: decorador no verificado: {label}")
        expected = factories[decorators[0]](original)
        if func is original or func.__code__ != expected.__code__:
            raise FC.ContractError(f"Portable: wrapper runtime alterado: {label}")
        closures = dict(zip(func.__code__.co_freevars, [c.cell_contents for c in func.__closure__ or ()]))
        if closures.get("func") is not original:
            raise FC.ContractError(f"Portable: closure runtime alterado: {label}")
        if "ctx_factory" in closures and type(getattr(closures["ctx_factory"], "__self__", None)) is not torch.no_grad:
            raise FC.ContractError(f"Portable: contexto no_grad alterado: {label}")
    elif func is not original:
        raise FC.ContractError(f"Portable: wrapper inesperado: {label}")
    def without_doc(c):
        if c.co_consts and isinstance(c.co_consts[0], str):
            c = c.replace(co_consts=(None,) + c.co_consts[1:])
        return FC._runtime_value(c)
    if without_doc(original.__code__) != without_doc(code):
        raise FC.ContractError(f"Portable: binding no coincide con source local: {label}; reinicie imports obsoletos/retire monkey-patches")
    return {"defaults": _binding_value(original.__defaults__), "kwdefaults": _binding_value(original.__kwdefaults__)}


def _validate_import_bindings(module, tree):
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                expected = importlib.import_module(alias.name if alias.asname else alias.name.split(".")[0])
                if vars(module).get(name) is not expected:
                    raise FC.ContractError(f"Portable: import binding alterado: {module.__name__}.{name}")
        elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
            module_name = "." * node.level + (node.module or "")
            owner = importlib.import_module(module_name, module.__package__)
            for alias in node.names:
                name = alias.asname or alias.name
                if alias.name == "*" or vars(module).get(name) is not getattr(owner, alias.name, None):
                    raise FC.ContractError(f"Portable: alias/import binding alterado: {module.__name__}.{name}")


def semantic_manifest():
    """AST + live constants/defaults, with local-only source-to-bytecode checks.

    Local compilation is inspection of trusted installed source, never of bundle
    contents. Bytecode is compared ONLY within this interpreter, not transported
    as the equivalence criterion. Raw training hashes remain in the original c.
    """
    sources, bindings = {}, {}
    for filename, selection in SEMANTIC_SCOPE.items():
        module = importlib.import_module("." + filename[:-3], __package__)
        path = Path(module.__file__)
        if path.suffix != ".py":
            raise FC.ContractError(f"Portable: source local requerido: {filename}")
        source = path.read_text(encoding="utf-8-sig")
        tree = ast.parse(source)
        _validate_import_bindings(module, tree)
        compiled = compile(source, "<local-portable-source>", "exec", dont_inherit=True, optimize=0)
        members = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                members[node.name] = (node, vars(module).get(node.name), _code_for(compiled, node.name))
            elif isinstance(node, ast.ClassDef):
                cls = vars(module).get(node.name)
                if not isinstance(cls, type) or cls.__module__ != module.__name__:
                    raise FC.ContractError(f"Portable: clase runtime alterada: {filename}:{node.name}")
                class_code = _code_for(compiled, node.name)
                for method in node.body:
                    if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        key = node.name + "." + method.name
                        members[key] = (method, vars(cls).get(method.name), _code_for(class_code, method.name))
        chosen = sorted(members) if selection is None else list(selection)
        if any(name not in members for name in chosen):
            raise FC.ContractError(f"Portable: ruta de tensores ausente: {filename}")
        used_tree = tree if selection is None else ast.Module(body=[members[n][0] for n in chosen], type_ignores=[])
        sources[filename] = _digest(_ast_value(used_tree))
        values = {"functions": {name: _function_binding(members[name][1], members[name][2], members[name][0], filename + ":" + name, vars(module))
                                for name in chosen},
                  "constants": {name: _binding_value(value) for name, value in sorted(vars(module).items())
                                if name.isupper() and not name.startswith("_")}}
        # Dataclass fields are executable configuration, not documentation.
        import dataclasses
        values["dataclass_defaults"] = {name: {f.name: _binding_value(f.default) for f in dataclasses.fields(cls)}
                                        for name, cls in vars(module).items() if isinstance(cls, type)
                                        and cls.__module__ == module.__name__ and dataclasses.is_dataclass(cls)}
        # Aliases of project functions must still point at their verified owner.
        for name, value in vars(module).items():
            if inspect.isfunction(value) and value.__module__.startswith(__package__ + ".") and value.__module__ != module.__name__:
                owner = importlib.import_module(value.__module__)
                if getattr(owner, value.__name__, None) is not value:
                    raise FC.ContractError(f"Portable: alias runtime obsoleto: {filename}:{name}")
        bindings[filename] = _digest(values)
    payload = {"encoding": "canonical_ast_v1_live_defaults_constants_local_binding_check",
               "source_ast_sha256": sources, "configuration_sha256": bindings,
               "scope": {name: list(v) if v is not None else "whole_module" for name, v in SEMANTIC_SCOPE.items()}}
    return {**payload, "sha256": _digest(payload)}


def _units(names):
    body = {"hip_x_abs": "image_width_fraction_canonical", "hip_y_abs": "image_height_fraction",
            "torso_scale": "ratio_to_segment_median_torso", "hip_vx": "image_width_fraction_per_s_canonical",
            "hip_vy": "image_height_fraction_per_s", "arm_ext": "isotropic_torso", "arm_ext_v": "isotropic_torso_per_s",
            "wrist_x": "isotropic_torso", "wrist_y": "isotropic_torso", "wrist_vx": "isotropic_torso_per_s",
            "wrist_vy": "isotropic_torso_per_s", "wrist_speed": "isotropic_torso_per_s", "wrist_acc": "isotropic_torso_per_s2",
            "forearm_ang": "radian", "front_ank_x": "isotropic_torso", "back_ank_x": "isotropic_torso",
            "stance_width": "isotropic_torso", "front_ank_vx": "isotropic_torso_per_s", "knee_front_y": "isotropic_torso",
            "head_y": "isotropic_torso", "lean": "isotropic_torso", "hand_motion": "isotropic_torso",
            "knee_front_ang": "degree", "hip_height": "isotropic_torso", "pressing": "bit", "pressed": "bit",
            "closing_share": "fraction", "t_since_opp_adv": "second"}
    extra = {"dist": "image_width_fraction", "dist_v": "image_width_fraction_per_s",
             "min_wrist_dist": "isotropic_image_height_fraction", "contact_proxy": "isotropic_torso_per_s2",
             "contact_peak": "bit", "ctx_t_to_touch": "signed_saturated_fraction_of_0.5s", "ctx_has_audio": "bit",
             "audio_hf_db": "dB_relative_clip_median", "audio_lf_db": "dB_relative_clip_median",
             "audio_mid_db": "dB_relative_clip_median", "audio_flux_max": "log1p_relative_hf_flux",
             "audio_centroid_khz": "kHz", "audio_onset": "bit", "audio_n_onsets_10": "count_last_10_frames"}
    result = []
    for name in names:
        if name.startswith(("L_", "R_")):
            unit = body.get(name[2:])
        elif name.startswith("ctx_light_"):
            unit = "bit"
        elif name.startswith("ctx_tsince_"):
            unit = "saturated_fraction_of_0.5s"
        else:
            unit = extra.get(name)
        if unit is None:
            raise FC.ContractError(f"Portable: feature sin unidad conocida: {name}")
        result.append({"name": name, "unit": unit})
    return result


def specification(contract):
    from . import features as F, context as C, sample_time as ST
    c = FC.validate_contract_structure(contract)
    expected_keys = {"feature_schema_version", "feature_names", "n_features", "aspect_convention", "aspect_source",
                     "mask_policy", "context_names", "temporal", "training_intent", "weapon", "class_names", "provenance", "compatibility"}
    if set(c) != expected_keys:
        raise FC.ContractError("Portable: campos de contrato desconocidos o incompletos")
    names = list(F.PAIR_NAMES[:-4]) + C.encode_context(np.zeros((0, 4), np.float32), None, 30.)[1]
    if len(names) != 78 or c["feature_names"] != names:
        raise FC.ContractError("Portable v1 requiere los 78 feature_names estandar en su orden, no custom F ni columnas reordenadas")
    declared = c["compatibility"]
    keys = {"version", "policy", "semantic_source_sha256", "runtime_bindings_sha256", "training_tensor_path_sha256",
            "raw_provenance_only_files", "python_bytecode_format", "numpy_version", "torch_version"}
    if (not isinstance(declared, dict) or set(declared) != keys or type(declared.get("version")) is not int
            or declared["version"] != FC.RUNTIME_COMPATIBILITY_VERSION
            or declared["policy"] != "exact_sources_and_loaded_python_bindings_v1"):
        raise FC.ContractError("Portable: falta el contrato runtime original verificable; legacy no se certifica")
    for key in ("semantic_source_sha256", "runtime_bindings_sha256"):
        hashes = declared[key]
        if not isinstance(hashes, dict) or set(hashes) != set(FC.SEMANTIC_SOURCE_FILES):
            raise FC.ContractError("Portable: mapa runtime original incompleto")
        for name, value in hashes.items():
            if not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
                raise FC.ContractError("Portable: hash runtime original invalido")
            if key == "semantic_source_sha256" and c["provenance"]["source_sha256"].get(name) != value:
                raise FC.ContractError("Portable: provenance y runtime originales contradictorios")
    tensor_hash = declared["training_tensor_path_sha256"]
    if not isinstance(tensor_hash, str) or len(tensor_hash) != 64 or any(ch not in "0123456789abcdef" for ch in tensor_hash):
        raise FC.ContractError("Portable: ruta de tensores original invalida")
    for value in (declared["numpy_version"], declared["torch_version"], c["provenance"].get("python"),
                  c["provenance"].get("numpy"), c["provenance"].get("torch")):
        _version(value)
    py = _version(c["provenance"]["python"])
    if (declared["numpy_version"] != c["provenance"]["numpy"]
            or declared["torch_version"] != c["provenance"]["torch"].split("+")[0]
            or declared["python_bytecode_format"] != f"cpython-{py[0]}{py[1]}"
            or declared["raw_provenance_only_files"] != [n for n in FC.SOURCE_FILES if n not in FC.SEMANTIC_SOURCE_FILES]):
        raise FC.ContractError("Portable: versiones/alcance runtime originales contradicen provenance")
    return {"version": 1, "contract_semantics": {k: copy.deepcopy(v) for k, v in c.items() if k not in ("provenance", "compatibility")},
            "features_with_units": _units(names), "pose_support_policy": ST.POSE_SUPPORT_POLICY,
            "max_interpolation_gap_s": ST.MAX_INTERP_GAP_S, "min_keypoint_confidence": F.MIN_KEYPOINT_CONFIDENCE,
            "imputation": "zero_unsupported_after_normalization", "context": True,
            "model_input": "B,T,F_float32_left_zero_padding_tail_truncation",
            "mask_semantics": {"valid": "both_torsos_real_or_short_endpoint_supported",
                               "observed_mask": "genuine_observation_subset_of_feature_mask",
                               "feature_mask": "per_feature_supported_finite_and_valid",
                               "estimated_mask": "feature_mask_AND_NOT_observed_mask",
                               "empty": "abstain_without_network_call"},
            "temperature_application": "post_tta_probability_power"}


def _synthetic_sample(n=23, fps=30.):
    # Dyadic coordinates/nonlinear integer trajectories: no random generator,
    # trig library, data file, installation path, or model-dependent inputs.
    xy = np.array([[0, -280], [-10, -280], [10, -280], [-20, -270], [20, -270],
                   [-25, -180], [25, -180], [-40, -120], [75, -150], [-40, -80],
                   [140, -150], [-20, 0], [20, 0], [-40, 130], [70, 130], [-60, 270], [120, 270]], np.float32) / 1024
    p = np.zeros((n, 2, 17, 3), np.float32)
    p[..., 2] = .875
    t = np.arange(n, dtype=np.int64)
    for side in range(2):
        direction = 1 if side == 0 else -1
        p[:, side, :, :2] = xy * [direction, 1] + [.25 if side == 0 else .75, .5]
        p[:, side, :, 0] += (direction * (t * (3 - side) + (t % 7) ** 2) / 8192)[:, None]
        p[:, side, 9:11, 1] += ((t % 5) / 1024)[:, None]
    lights = np.zeros((n, 4), np.float32)
    lights[max(0, n - 8):, 0] = 1
    lights[max(0, n - 5):, 1] = 1
    lights[1:min(n, 4), 2] = 1
    return {"poses": p, "lights": lights, "pan": (t % 4).astype(np.float32) / 8192,
            "source": np.zeros((n, 2), np.uint8), "light_observed": np.ones((n, 4), bool),
            "dup": np.zeros(n, bool), "audio": None, "time_s": np.arange(n, dtype=np.float64) / fps, "y": 0,
            "meta": {"fps": fps, "size": [1280, 720], "f0": 0, "f1": n, "time_source": "explicit",
                     "time_origin": "clip_start", "temporal_version": "sample_time_v1", "t_touch_s": max(0, n - 8) / fps}}


def conformance_samples():
    from . import sample_time as ST
    base = _synthetic_sample()
    cases = {"base": base, "one_frame": _synthetic_sample(1), "empty": _synthetic_sample(0)}
    cells = copy.deepcopy(base)
    cells["poses"][4:9, 0, 9:11, 2] = 0
    cells["poses"][12:16, 1, 15:17, 2] = 0
    cells["poses"][6, 1, 5:7, 2] = 0
    cases["missing_cells"] = cells
    altered = copy.deepcopy(cells)
    absent = altered["poses"][..., 2] == 0
    altered["poses"][..., :2][absent] = 1024
    cases["missing_cells_extreme_xy"] = altered
    empty = copy.deepcopy(base); empty["poses"][..., 2] = 0
    cases["all_missing"] = empty
    source = copy.deepcopy(base); source["source"][3:8, 0] = 2; source["source"][12:16, 1] = 3
    source["source"][18:, :] = 4
    cases["source_provenance"] = source
    cut = copy.deepcopy(base); cut["meta"]["cuts"] = [11]; cut["poses"][11:, ..., 0] += .125
    cases["camera_cut"] = cut
    for label, size in (("aspect_4_3", [640, 480]), ("aspect_portrait", [720, 1280]), ("aspect_default", None)):
        aspect = copy.deepcopy(base)
        if size is None:
            aspect["meta"].pop("size")
        else:
            aspect["meta"]["size"] = size
        cases[label] = aspect
    for label, fps, n in (("fps_25", 25., 23), ("fps_29_991", 29.991, 23), ("fps_30_02", 30.02, 23),
                          ("fps_60_007", 60.007, 35), ("fps_5", 5., 5)):
        cases[label] = _synthetic_sample(n, fps)
    gap = _synthetic_sample(33); gap["dup"][3:5] = True; gap["dup"][16:25] = True
    gap["time_s"][9:] += .5; gap["meta"]["t_touch_s"] = float(gap["time_s"][-8])
    cases["short_long_gaps"] = gap
    audio = copy.deepcopy(base)
    a = np.arange(len(audio["poses"]) * 7, dtype=np.float32).reshape(-1, 7)
    audio["audio"] = ((a % 19) - 9) / 8
    onsets = (np.arange(len(a)) % 4 == 0).astype(np.float32)
    cumulative = np.r_[0., np.cumsum(onsets)]
    audio["audio"][:, 5] = onsets
    audio["audio"][:, 6] = cumulative[1:] - cumulative[np.maximum(np.arange(len(a)) - 9, 0)]
    audio["light_observed"][3:7, 0] = False; audio["light_observed"][12:15, 3] = False
    cases["audio_lights"] = audio
    prepared = copy.deepcopy(base); n = len(prepared["poses"])
    observed = np.ones(n, bool); observed[3::3] = False
    joint = np.ones((n, 2, 17), bool); joint[5:8, 1, 9:11] = False
    prepared.update(prepared=True, prepared_fps=30., pan=None, dup=None)
    prepared["meta"].update(prepared_temporal_version=ST.TEMPORAL_VERSION, prepared_fps=30.)
    prepared["time_reliability"] = {"pose_support_policy": ST.POSE_SUPPORT_POLICY,
                                    "observed": observed, "supported": np.ones(n, bool),
                                    "pose_observed": np.repeat(observed[:, None], 2, axis=1),
                                    "pose_supported": np.ones((n, 2), bool), "joint_supported": joint,
                                    "joint_observed": joint & observed[:, None, None],
                                    "light_observed": prepared["light_observed"], "segment_id": np.zeros(n, np.int32)}
    cases["prepared_supported"] = prepared
    cases["long_tail"] = _synthetic_sample(263)
    return cases


def _feature_vectors(samples):
    from . import dataset as D, sample_time as ST
    out, arrays = {}, {}
    for key, sample in samples.items():
        FC.validate_sample(sample)
        views, raw = {}, {}
        for flip in (False, True):
            data = D.to_feature_data(sample, flip=flip, y=sample["y"])
            X, mask, observed = data["X"], data["feature_mask"], data["observed_mask"]
            if (X.dtype != np.float32 or X.shape != mask.shape or mask.dtype != bool or observed.dtype != bool
                    or not np.isfinite(X).all() or (observed & ~mask).any() or (mask & ~data["valid"][:, None]).any()
                    or not np.array_equal(data["estimated_mask"], mask & ~observed) or (X[~mask] != 0).any()):
                raise FC.ContractError("Portable: extractor viola las invariantes de mascaras/imputacion")
            view = "flip" if flip else "original"
            views[view] = _plain(data); raw[view] = data
        out[key] = {"views": views, "time_s": _plain(ST.prepared_time_axis(sample)), "reliability": _plain(ST.time_reliability(sample))}
        arrays[key] = raw
    for view in ("original", "flip"):
        if out["missing_cells"]["views"][view] != out["missing_cells_extreme_xy"]["views"][view]:
            raise FC.ContractError("Portable: coordenadas sin confianza contaminan features")
    return out, arrays


def _compare(reference, actual, group, path="conformance", maxima=None):
    """Compare persisted export values to freshly computed target values, never to themselves."""
    maxima = {} if maxima is None else maxima
    if isinstance(actual, dict):
        if not isinstance(reference, dict) or set(reference) != set(actual):
            raise FC.ContractError(f"Portable: schema de conformidad distinto en {path}")
        for key in actual:
            child_group = {"Xp": "normalized", "logits": "logits", "probs": "probabilities",
                           "tta_probs": "probabilities", "attention": "attention", "time_s": "time"}.get(key, group)
            _compare(reference[key], actual[key], child_group, path + "." + key, maxima)
    elif isinstance(actual, list):
        if not isinstance(reference, list) or len(reference) != len(actual):
            raise FC.ContractError(f"Portable: dimensiones de conformidad distintas en {path}")
        if actual and all(type(v) in (float, int, bool) for v in actual):
            if any(type(v) not in (float, int, bool) for v in reference):
                raise FC.ContractError(f"Portable: valor de vector invalido en {path}")
            if type(actual[0]) is bool or type(actual[0]) is int:
                if any(type(a) is not type(b) or a != b for a, b in zip(reference, actual)):
                    raise FC.ContractError(f"Portable: mascara/entero no conforme en {path}")
            else:
                if any(type(v) is bool for v in reference):
                    raise FC.ContractError(f"Portable: booleano usado como numero en {path}")
                a, b = np.asarray(reference, np.float64), np.asarray(actual, np.float64)
                tolerance = TOLERANCES[group]
                if not np.isfinite(a).all() or not np.isfinite(b).all() or not np.allclose(a, b, **tolerance):
                    raise FC.ContractError(f"Portable: conformidad numerica fallida en {path} ({group}, {tolerance})")
                maxima[group] = max(maxima.get(group, 0.), float(np.max(np.abs(a - b))))
        else:
            for i, (ref, value) in enumerate(zip(reference, actual)):
                _compare(ref, value, group, path + f"[{i}]", maxima)
    elif type(actual) is float:
        if type(reference) not in (int, float) or not math.isfinite(reference) or not math.isclose(reference, actual, abs_tol=TOLERANCES[group]["atol"], rel_tol=TOLERANCES[group]["rtol"]):
            raise FC.ContractError(f"Portable: valor numerico no conforme en {path}")
        maxima[group] = max(maxima.get(group, 0.), abs(reference - actual))
    elif type(reference) is not type(actual) or reference != actual:
        raise FC.ContractError(f"Portable: semantica/schema no conforme en {path}")
    return maxima


@contextlib.contextmanager
def _cpu_reference():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.no_grad(), torch.autocast(device_type="cpu", enabled=False):
            yield
    finally:
        torch.set_num_threads(threads)


def _normalizer_payload(norm, names):
    from . import train as TR
    from .normalizer import FeatureNormalizer
    FC.validate_normalizer(norm, names)
    if norm is None:
        return None
    if type(norm) is not FeatureNormalizer or "transform" in vars(norm) or "__call__" in vars(norm):
        raise FC.ContractError("Portable: normalizer custom/alterado no permitido")
    if any(not isinstance(getattr(norm, key), np.ndarray) or getattr(norm, key).dtype != dtype
           for key, dtype in (("center", np.dtype("float32")), ("scale", np.dtype("float32")), ("skip", np.dtype("bool")))):
        raise FC.ContractError("Portable: normalizer requiere center/scale float32 y skip bool sin conversion silenciosa")
    payload = _json_bytes(TR._normalizer_dict(norm))
    # The very same strict parser is applied before export and on import.
    TR._load_normalizer(payload, names)
    return payload


def _module_signature(model):
    config_keys = ("in_features", "out_features", "normalized_shape", "eps", "elementwise_affine", "p", "inplace",
                   "in_channels", "out_channels", "kernel_size", "stride", "padding", "dilation", "groups", "padding_mode",
                   "embed_dim", "num_heads", "dropout", "batch_first", "add_zero_attn", "kdim", "vdim", "norm_first",
                   "num_layers", "input_size", "hidden_size", "bidirectional", "bias", "num_groups", "num_channels",
                   "approximate", "dim", "pad", "k", "causal", "share", "aux_heads", "activation")
    out = {}
    for name, module in model.named_modules():
        if (any(vars(module).get(k) for k in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks"))
                or vars(module).get("_compiled_call_impl") is not None
                or any(callable(v) for k, v in vars(module).items() if not k.startswith("_") and k not in ("normalizer", "activation"))):
            raise FC.ContractError("Portable: hooks/wrappers/metodos de instancia no certificados")
        attrs = {}
        for key in config_keys:
            if hasattr(module, key):
                value = getattr(module, key)
                if isinstance(value, torch.Tensor):
                    attrs[key] = "tensor_present"
                elif isinstance(value, torch.nn.Module):
                    attrs[key] = {"submodule": type(value).__module__ + "." + type(value).__qualname__}
                elif key == "activation" and value in (torch.nn.functional.gelu, torch.nn.functional.relu, torch.nn.functional.silu):
                    attrs[key] = _binding_value(value)
                else:
                    attrs[key] = _plain(value)
        out[name] = {"class": type(module).__module__ + "." + type(module).__qualname__, "config": attrs}
    return out


def _encode_tensors(state):
    from . import train as TR
    if not isinstance(state, dict) or not state or len(state) > 2048:
        raise FC.ContractError("Portable: state_dict vacio/excesivo")
    parts, descriptors, offset = [], [], 0
    for name, value in sorted(state.items()):
        if not isinstance(name, str) or len(name) > 256 or type(value) is not torch.Tensor or value.layout != torch.strided:
            raise FC.ContractError("Portable: tensor no ordinario/strided")
        dtype = next((key for key, (_, tdtype) in DTYPES.items() if value.dtype == tdtype), None)
        if dtype is None or value.ndim > 8 or value.numel() > TR.MAX_MODEL_PARAMETERS or value.device.type == "meta":
            raise FC.ContractError("Portable: dtype/shape/perfil de tensor no permitido (parametros float32)")
        nbytes = value.numel() * value.element_size()
        if offset + nbytes > ENTRY_LIMITS["weights.bin"]:
            raise FC.ContractError("Portable: pesos exceden el limite")
        array = value.detach().cpu().contiguous().numpy()
        if not np.isfinite(array).all():
            raise FC.ContractError("Portable: pesos no finitos")
        payload = array.astype(np.dtype(DTYPES[dtype][0]), copy=False).tobytes(order="C")
        descriptors.append({"name": name, "dtype": dtype, "shape": list(value.shape), "offset": offset,
                            "nbytes": nbytes, "sha256": _sha(payload)})
        parts.append(payload); offset += nbytes
    return b"".join(parts), descriptors


def _decode_tensors(payload, descriptors):
    from . import train as TR
    if not isinstance(descriptors, list) or not 1 <= len(descriptors) <= 2048 or len(payload) > ENTRY_LIMITS["weights.bin"]:
        raise FC.ContractError("Portable: tabla de tensores excesiva/invalida")
    names, offset, checked = [], 0, []
    for item in descriptors:
        if not isinstance(item, dict) or set(item) != {"name", "dtype", "shape", "offset", "nbytes", "sha256"}:
            raise FC.ContractError("Portable: descriptor de tensor invalido")
        name, dtype, shape = item["name"], item["dtype"], item["shape"]
        if not isinstance(name, str) or not name or len(name) > 256 or not isinstance(dtype, str) or dtype not in DTYPES:
            raise FC.ContractError("Portable: nombre/dtype de tensor invalido")
        if not isinstance(shape, list) or len(shape) > 8 or any(type(n) is not int or not 0 <= n <= TR.MAX_MODEL_PARAMETERS for n in shape):
            raise FC.ContractError("Portable: shape de tensor fuera de limites")
        count = math.prod(shape)
        expected = count * np.dtype(DTYPES[dtype][0]).itemsize
        if (count > TR.MAX_MODEL_PARAMETERS or type(item["nbytes"]) is not int or item["nbytes"] != expected
                or type(item["offset"]) is not int or item["offset"] != offset or offset + expected > len(payload)):
            raise FC.ContractError("Portable: tensor excede limite/offset/tamano")
        part = memoryview(payload)[offset:offset + expected]
        if _sha(part) != item["sha256"]:
            raise FC.ContractError("Portable: checksum de tensor incorrecto")
        array = np.frombuffer(part, dtype=DTYPES[dtype][0])
        if not np.isfinite(array).all() or (dtype == "BOOL" and any(v not in (0, 1) for v in part)):
            raise FC.ContractError("Portable: tensor no finito/booleano invalido")
        checked.append((name, array, shape)); names.append(name); offset += expected
    if offset != len(payload) or names != sorted(set(names)):
        raise FC.ContractError("Portable: pesos sobrantes/tensores duplicados o reordenados")
    # Allocation only follows all bounds, descriptors, checksums and finite checks.
    return {name: torch.from_numpy(array.copy().reshape(shape)) for name, array, shape in checked}


def _validate_structural_buffers(arch, names, state):
    # Column maps are architecture, not learned weights. Constant-logit models
    # cannot expose a reordered map through finite output probes alone.
    if arch == "two_stream":
        from .models_zoo import split_columns
        for key, indices in zip(("idx_L", "idx_R", "idx_P"), split_columns(names)):
            value = state.get(key)
            expected = torch.tensor(indices, dtype=torch.int64, device="cpu")
            if (type(value) is not torch.Tensor or value.device.type != "cpu" or value.dtype != expected.dtype
                    or not torch.equal(value, expected)):
                raise FC.ContractError(f"Portable: indices estructurales de columnas reordenados/incompatibles: {key}")


def _model_vectors(model, arrays, contract):
    from . import dataset as D
    out = {}
    Tmax = contract["temporal"]["T_max"]
    temperature = FC.resolve_temperature(model)
    with _cpu_reference():
        for name in MODEL_CASES:
            views, probs = {}, []
            for view in ("original", "flip"):
                data = arrays[name][view]
                FC.validate_features(data["X"], data["names"], contract)
                Xp, M = D.pad_batch([D.normalize_feature_data(data, getattr(model, "normalizer", None))], Tmax, masks=[data["valid"]])
                if not np.isfinite(Xp).all():
                    raise FC.ContractError("Portable: normalizacion no finita")
                Fp, _ = D.pad_batch([data["feature_mask"].astype(np.float32)], Tmax, masks=[data["valid"]])
                values = {"Xp": _plain(Xp), "mask": _plain(M.astype(bool)), "feature_mask": _plain(Fp.astype(bool)),
                          "abstained": not bool(M.any()), "logits": None, "probs": None, "attention": None}
                if M.any():
                    lg, att = model(torch.from_numpy(Xp), torch.from_numpy(M))
                    if lg.shape != (1, 2) or att.shape != M.shape or lg.dtype != torch.float32 or not torch.isfinite(lg).all() or not torch.isfinite(att).all():
                        raise FC.ContractError("Portable: salida CPU del modelo no conforme")
                    p = lg.float().softmax(-1).cpu().numpy()[0]
                    values.update(logits=_plain(lg.cpu().numpy()), probs=_plain(p), attention=_plain(att.cpu().numpy()))
                    probs.append(p)
                views[view] = values
            p = FC.scale_probabilities((probs[0] + probs[1][::-1]) / 2, temperature) if len(probs) == 2 else None
            out[name] = {"views": views, "tta_probs": _plain(p), "temperature": temperature}
    return out


def _reference_mask_invariants(records, *, normalized=False):
    # Numerical tolerance never licenses non-zero imputation or fractional bits.
    # Called only AFTER exact schemas/shapes/masks have been compared to local output.
    for record in records.values():
        for values in record["views"].values():
            X = np.asarray(values["Xp" if normalized else "X"], np.float64)
            mask = np.asarray(values["feature_mask"], bool)
            if (X[~mask] != 0).any():
                raise FC.ContractError("Portable: referencia viola imputacion cero de celdas sin mascara")
            if not normalized and X.size:
                bits = [i for i, item in enumerate(_units(values["names"])) if item["unit"] == "bit"]
                if not np.isin(X[:, bits], (0., 1.)).all():
                    raise FC.ContractError("Portable: referencia contiene bits de feature no exactos")


def _metadata_without_hashes(meta):
    return {k: v for k, v in meta.items() if k != "artifact_sha256"}


def _check_metadata_lineage(meta):
    if (meta.get("legacy_unverified", False) is not False
            or any(key in meta for key in ("legacy_contract", "portable_attestation", "portable_verification", "execution_contract"))):
        raise FC.ContractError("Portable: metadatos legacy/recibos de ejecucion no pueden ser rebautizados")


def export_portable_bundle(path_zip, model, meta=None, *, feature_contract=None):
    """New export only. Never upgrades/relabels a legacy or reissues a loaded receipt.

    The existing training contract must pass the native gate on the exporter.
    The actual model is copied to CPU eval for reference forwards; it is neither
    trained nor moved/mutated in place. Reference values are persisted once.
    """
    from . import train as TR
    path = Path(path_zip)
    if path.exists():
        raise FileExistsError(path)
    if getattr(model, "legacy_unverified", False) or model in _receipts or hasattr(model, "portable_attestation"):
        raise FC.ContractError("Portable: no se recertifican legacy/importaciones; conserve los bytes del bundle original")
    environment = check_capabilities()
    meta = copy.deepcopy(meta or {})
    _check_metadata_lineage(meta)
    _check_metadata_lineage(getattr(model, "meta", {}) or {})
    contracts = [c for c in (feature_contract, getattr(model, "feature_contract", None), meta.get("feature_contract"),
                            (getattr(model, "meta", {}) or {}).get("feature_contract")) if c is not None]
    c = FC.validate_contract(contracts[0] if contracts else None)
    if any(FC.validate_contract(other) != c for other in contracts[1:]):
        raise FC.ContractError("Portable: contratos contradictorios")
    spec = specification(c)
    semantic = semantic_manifest()
    for names in (getattr(model, "feature_names", None), meta.get("feature_names")):
        if names is not None and list(names) != c["feature_names"]:
            raise FC.ContractError("Portable: nombres/orden incompatibles")
    if getattr(model, "n_features", c["n_features"]) != c["n_features"] or FC.model_training_skipped(model):
        raise FC.ContractError("Portable: dimension incompatible o entrenamiento omitido sin muestras validas")
    arch, kw = TR._architecture(model)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    _validate_structural_buffers(arch, c["feature_names"], state)
    reconstructed = TR._checked_model(arch, c["n_features"], kw, c["feature_names"], state)
    signature = _module_signature(model)
    if signature != _module_signature(reconstructed):
        raise FC.ContractError("Portable: configuracion real de arquitectura no reconstruible desde model_kw")
    normalizer = _normalizer_payload(getattr(model, "normalizer", None), c["feature_names"])
    reserved = {"bundle_format_version": FORMAT_VERSION, "arch": arch, "model_kw": kw, "n_features": c["n_features"],
                "d": kw["d"], "feature_schema_version": c["feature_schema_version"], "feature_names": c["feature_names"],
                "feature_contract": c, "portable_profile": PROFILE_ID,
                "params": sum(p.numel() for p in model.parameters()), "aux_heads": dict(getattr(model, "aux_heads", {}) or {}),
                "temperature_application": "post_tta_probability_power"}
    if "feature_names" in meta:
        meta["feature_names"] = list(meta["feature_names"])
    for key, value in reserved.items():
        if key in meta and meta[key] != value:
            raise FC.ContractError(f"Portable: metadato contradictorio: {key}")
    if "artifact_sha256" in meta or "portable_verification" in meta:
        raise FC.ContractError("Portable: metadatos de un artefacto previo no se reutilizan")
    meta.update(reserved)
    meta.setdefault("created", datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
    meta.setdefault("train_info", getattr(model, "train_info", None))
    meta.setdefault("temperature", FC.resolve_temperature(model))
    FC.resolve_temperature(model, meta["temperature"])
    if isinstance(meta.get("train_info"), dict) and meta["train_info"].get("status") == "skipped_no_valid_training_samples":
        raise FC.ContractError("Portable: modelo sin entrenamiento utilizable")
    # Deep copy the actual exporter, not a regenerated or in-memory golden target.
    reference_model = copy.deepcopy(model).to("cpu").eval()
    reference_model.meta = copy.deepcopy(meta)
    reference_model.temperature = meta["temperature"]
    samples = conformance_samples()
    feature_values, arrays = _feature_vectors(samples)
    model_values = _model_vectors(reference_model, arrays, c)
    _reference_mask_invariants(feature_values)
    _reference_mask_invariants(model_values, normalized=True)
    weights, descriptors = _encode_tensors(state)
    vectors = {"version": 1, "input_sha256": FC.sample_digest(list(samples.values()))["sha256"],
               "case_order": list(samples), "model_case_order": list(MODEL_CASES),
               "extractor": feature_values, "model": model_values}
    payloads = {"weights.bin": weights, "conformance.json": _json_bytes(vectors)}
    if normalizer is not None:
        payloads["normalizer.json"] = normalizer
    attestation = {"attestation_version": ATTESTATION_VERSION, "bundle_format_version": FORMAT_VERSION, "profile": profile(),
                   "semantic": semantic, "specification": spec, "training_contract_sha256": _digest(c),
                   "training_runtime": copy.deepcopy(c["compatibility"]), "export_runtime": environment,
                   "metadata_sha256": _digest(meta), "artifacts": {name: _sha(data) for name, data in payloads.items()},
                   "tensor_schema": descriptors, "module_signature": signature}
    payloads["attestation.json"] = _json_bytes(attestation)
    meta["artifact_sha256"] = {name: _sha(data) for name, data in payloads.items()}
    payloads["meta.json"] = _json_bytes(meta)
    if any(not data or len(data) > ENTRY_LIMITS[name] for name, data in payloads.items()):
        raise FC.ContractError("Portable: bundle excede limites de tamano")
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in payloads.items():
            # Bounded uncompressed weights also support legitimate all-zero state
            # without creating a high expansion-ratio archive that our loader rejects.
            z.writestr(name, data, compress_type=zipfile.ZIP_STORED if name == "weights.bin" else zipfile.ZIP_DEFLATED)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(archive.getvalue())
    return path


def _binding_identities():
    """Process-local identities only: never exported as a portable fingerprint."""
    result = {}
    for filename, selection in SEMANTIC_SCOPE.items():
        module = importlib.import_module("." + filename[:-3], __package__)
        functions = {}
        if selection is not None:
            for name in selection:
                value = module
                for part in name.split("."):
                    value = vars(value)[part]
                functions[name] = value
        else:
            for name, value in vars(module).items():
                if inspect.isfunction(value):
                    functions[name] = value
                elif isinstance(value, type) and value.__module__ == module.__name__:
                    for key, method in vars(value).items():
                        if inspect.isfunction(method) or isinstance(method, (staticmethod, classmethod)):
                            functions[name + "." + key] = method
        identities = {"import:" + name: id(value) for name, value in vars(module).items() if inspect.ismodule(value)}
        for name, value in functions.items():
            if isinstance(value, (staticmethod, classmethod)):
                value = value.__func__
            original = inspect.unwrap(value)
            identities[name] = [id(value), id(original), id(original.__globals__)]
        result[filename] = identities
    return result


def _local_execution_snapshot(model):
    from . import infer as I
    torch_methods = {name: {method: id(inspect.getattr_static(type(module), method)) for method in ("forward", "_call_impl")}
                     for name, module in model.named_modules()}
    return {"native_runtime": FC.runtime_compatibility(), "portable_source_sha256": FC.file_sha256(__file__),
            "portable_bindings_sha256": FC._module_bindings_sha256(sys.modules[__name__]),
            "inference_bindings_sha256": _digest(FC._runtime_value(I.model_probs)),
            "process_local_identities": _binding_identities(), "process_local_torch_methods": torch_methods}


def load_portable_bundle(payloads, meta, *, device=None, expected_contract=None):
    """Validate BEFORE allocation; v3 never calls torch.load, even weights_only.

    weights.bin contains only bounded, checksummed, little-endian dense tensors.
    All executable architecture code comes from the installed allowlisted models.
    """
    from . import train as TR
    if device is not None and torch.device(device).type != "cpu":
        raise FC.ContractError("Portable: perfil verificado solo CPU float32 eval; CUDA/GPU no certificado")
    environment = check_capabilities()
    _check_metadata_lineage(meta)
    if not set(REQUIRED_ENTRIES) <= set(payloads) or set(payloads) - set(ENTRY_LIMITS):
        raise FC.ContractError("Portable: entradas ZIP incompletas o desconocidas")
    if type(meta.get("bundle_format_version")) is not int or meta["bundle_format_version"] != FORMAT_VERSION or meta.get("portable_profile") != PROFILE_ID:
        raise FC.ContractError("Portable: version/perfil de bundle no admitido")
    c = FC.validate_contract_structure(meta.get("feature_contract"))
    spec = specification(c)
    if (meta.get("feature_names") != c["feature_names"] or meta.get("n_features") != c["n_features"]
            or meta.get("feature_schema_version") != c["feature_schema_version"]
            or meta.get("temperature_application") != "post_tta_probability_power"):
        raise FC.ContractError("Portable: metadatos y contrato contradictorios")
    hashes = meta.get("artifact_sha256")
    if not isinstance(hashes, dict) or set(hashes) != set(payloads) - {"meta.json"} or any(_sha(payloads[name]) != digest for name, digest in hashes.items()):
        raise FC.ContractError("Portable: checksum de artefactos incorrecto")
    attestation = TR._strict_json(payloads["attestation.json"])
    required = {"attestation_version", "bundle_format_version", "profile", "semantic", "specification", "training_contract_sha256",
                "training_runtime", "export_runtime", "metadata_sha256", "artifacts", "tensor_schema", "module_signature"}
    if (set(attestation) != required or type(attestation["attestation_version"]) is not int or attestation["attestation_version"] != ATTESTATION_VERSION
            or type(attestation["bundle_format_version"]) is not int or attestation["bundle_format_version"] != FORMAT_VERSION
            or _json_bytes(attestation["profile"]) != _json_bytes(profile())):
        raise FC.ContractError("Portable: attestation/version/perfil/tolerancias no admitidos")
    if (attestation["specification"] != spec or attestation["training_contract_sha256"] != _digest(c)
            or attestation["training_runtime"] != c["compatibility"]
            or attestation["metadata_sha256"] != _digest(_metadata_without_hashes(meta))):
        raise FC.ContractError("Portable: contrato/spec/provenance o metadatos no corresponden a la attestation")
    artefacts = {name: _sha(value) for name, value in payloads.items() if name not in ("meta.json", "attestation.json")}
    if attestation["artifacts"] != artefacts:
        raise FC.ContractError("Portable: attestation no corresponde a los artefactos")
    exported = attestation["export_runtime"]
    if (not isinstance(exported, dict) or set(exported) != set(environment)
            or any(type(exported[key]) is not type(environment[key]) for key in environment)
            or exported["implementation"] != "CPython" or exported["byteorder"] != "little" or exported["pointer_bits"] != 64
            or not (3, 10) <= _version(exported["python"]) < (3, 15)
            or not (1, 24) <= _version(exported["numpy"]) < (3, 0) or not (2, 1) <= _version(exported["torch"]) < (3, 0)
            or exported.get("numpy") != c["provenance"].get("numpy") or exported.get("torch") != c["provenance"].get("torch")
            or exported.get("python") != c["provenance"].get("python")
            or exported.get("python_bytecode_format") != c["compatibility"]["python_bytecode_format"]
            or exported.get("reference_device") != "cpu" or exported.get("reference_dtype") != "float32" or exported.get("reference_threads") != 1):
        raise FC.ContractError("Portable: runtime original/exportador contradictorio")
    if expected_contract is not None and specification(expected_contract) != spec:
        raise FC.ContractError("Portable: expected_contract no coincide con la especificacion; F por si solo no basta")
    semantic = semantic_manifest()
    if attestation["semantic"] != semantic:
        raise FC.ContractError("Portable: semantica AST/configuracion no conforme; mismos F/nombres no permiten cargar")
    vectors = TR._strict_json(payloads["conformance.json"])
    samples = conformance_samples()
    if (set(vectors) != {"version", "input_sha256", "case_order", "model_case_order", "extractor", "model"}
            or type(vectors["version"]) is not int or vectors["version"] != 1 or vectors["case_order"] != list(samples)
            or vectors["model_case_order"] != list(MODEL_CASES)
            or vectors["input_sha256"] != FC.sample_digest(list(samples.values()))["sha256"]):
        raise FC.ContractError("Portable: definicion de vectores de conformidad incompatible")
    features, arrays = _feature_vectors(samples)
    maxima = _compare(vectors["extractor"], features, "features")
    _reference_mask_invariants(vectors["extractor"])
    normalizer = TR._load_normalizer(payloads["normalizer.json"], c["feature_names"]) if "normalizer.json" in payloads else None
    _normalizer_payload(normalizer, c["feature_names"])
    state = _decode_tensors(payloads["weights.bin"], attestation["tensor_schema"])
    _validate_structural_buffers(meta.get("arch"), c["feature_names"], state)
    kw = meta.get("model_kw")
    if not isinstance(kw, dict) or kw.get("d") != meta.get("d"):
        raise FC.ContractError("Portable: d/model_kw contradictorios")
    model = TR._checked_model(meta.get("arch"), c["n_features"], kw, c["feature_names"], state).eval()
    signature = _module_signature(model)
    if (signature != attestation["module_signature"] or meta.get("params") != sum(p.numel() for p in model.parameters())
            or meta.get("aux_heads") != dict(getattr(model, "aux_heads", {}) or {})):
        raise FC.ContractError("Portable: arquitectura/configuracion/parametros no conformes")
    model.normalizer = normalizer; model.feature_names = c["feature_names"]; model.feature_contract = copy.deepcopy(c)
    model.meta = copy.deepcopy(meta); model.temperature = FC.resolve_temperature(model); model.legacy_unverified = False
    if FC.model_training_skipped(model):
        raise FC.ContractError("Portable: referencia no certifica entrenamiento omitido")
    actual_model_values = _model_vectors(model, arrays, c)
    _compare(vectors["model"], actual_model_values, "logits", maxima=maxima)
    _reference_mask_invariants(vectors["model"], normalized=True)
    execution = _local_execution_snapshot(model)
    public = {"status": "passed_local_cpu_conformance", "attestation_version": ATTESTATION_VERSION, "profile": PROFILE_ID,
              "training_contract_sha256": _digest(c), "attestation_sha256": _sha(payloads["attestation.json"]),
              "export_runtime": copy.deepcopy(exported), "execution_runtime": environment,
              "semantic_sha256": semantic["sha256"], "extractor_cases": len(samples), "model_cases": len(MODEL_CASES),
              "max_abs_errors": maxima, "tolerances": copy.deepcopy(TOLERANCES), "authenticity": "not_authenticated",
              "gpu_conformance": "not_claimed", "training_contract_preserved": True}
    model.portable_attestation = copy.deepcopy(attestation)
    model.portable_verification = copy.deepcopy(public)
    _receipts[model] = {"contract": copy.deepcopy(c), "meta_sha256": _digest(model.meta), "execution": execution,
                        "normalizer_sha256": _sha(payloads["normalizer.json"]) if normalizer is not None else None,
                        "tensor_schema": copy.deepcopy(attestation["tensor_schema"]), "signature": signature,
                        "attestation": copy.deepcopy(attestation), "public": copy.deepcopy(public)}
    FC.resolve_contract(model)
    return model, model.meta


def resolve_loaded_contract(model, contract):
    receipt = _receipts.get(model)
    marked = hasattr(model, "portable_attestation") or hasattr(model, "portable_verification")
    if receipt is None:
        if marked:
            raise FC.ContractError("Portable: falta recibo local; cargue el bundle v3 con load_bundle, no copie atributos")
        return None
    if (contract != receipt["contract"] or _digest(getattr(model, "meta", {})) != receipt["meta_sha256"]
            or getattr(model, "portable_attestation", None) != receipt["attestation"]
            or getattr(model, "portable_verification", None) != receipt["public"]):
        raise FC.ContractError("Portable: contrato/metadatos/attestation cambiaron tras la validacion")
    if _local_execution_snapshot(model) != receipt["execution"]:
        raise FC.ContractError("Portable: runtime/bindings cambiaron tras validar; recargue y repita conformidad")
    if (model.training or any(p.device.type != "cpu" for p in model.parameters())
            or any(b.device.type != "cpu" for b in model.buffers())):
        raise FC.ContractError("Portable: recibo solo autoriza CPU eval; perfil de ejecucion cambiado")
    if _module_signature(model) != receipt["signature"]:
        raise FC.ContractError("Portable: configuracion de arquitectura alterada tras validar")
    _, descriptors = _encode_tensors(model.state_dict())
    norm = _normalizer_payload(getattr(model, "normalizer", None), contract["feature_names"])
    if descriptors != receipt["tensor_schema"] or (_sha(norm) if norm is not None else None) != receipt["normalizer_sha256"]:
        raise FC.ContractError("Portable: pesos/normalizer cambiaron tras la validacion")
    if getattr(model, "temperature", None) != FC.resolve_temperature(model):
        raise FC.ContractError("Portable: temperatura contradictoria tras la validacion")
    return FC.validate_contract_structure(contract)


def validate_prediction_request(model, device, normalizer, temperature):
    if model not in _receipts:
        return
    try:
        autocast = torch.is_autocast_enabled("cpu")
    except TypeError:
        autocast = torch.is_autocast_cpu_enabled()
    if torch.device(device).type != "cpu" or autocast:
        raise FC.ContractError("Portable: prediccion requiere CPU float32 sin autocast")
    norm = _normalizer_payload(normalizer, model.feature_names)
    if (_sha(norm) if norm is not None else None) != _receipts[model]["normalizer_sha256"]:
        raise FC.ContractError("Portable: normalizer de prediccion distinto al certificado")
    if temperature != FC.resolve_temperature(model):
        raise FC.ContractError("Portable: temperatura de prediccion distinta a la del bundle")
