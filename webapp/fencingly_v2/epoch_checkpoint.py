"""Numeric, bounded epoch-boundary checkpoints; never pickle or executable input.

Optimizer continuation is stricter than portable inference: data, selection, code,
configuration, epoch plan and execution environment must match. CPU equivalence
is tested with num_workers=0. CUDA continuation is explicitly experimental.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import tempfile
from uuid import uuid4
import zipfile

import numpy as np
import torch

from . import artifact_bundle as AB, feature_contract as FC

SCHEMA = "fencingly.epoch_checkpoint.v1"
ENTRY_LIMITS = {"checkpoint.json": 8 * 1024 ** 2, "tensors.bin": 64 * 1024 ** 2}
MAX_NODES = 200000
TERMINAL = {"complete", "early_stopped", "no_valid_training"}


class CheckpointError(ValueError):
    pass


def digest(value):
    return hashlib.sha256(AB._canonical(value)).hexdigest()


def runtime_signature(device):
    from . import train as TR, portable_contract as PC
    import scipy
    import sys
    cuda = str(device).startswith("cuda")
    if torch.get_default_dtype() != torch.float32 or not torch.is_grad_enabled():
        raise CheckpointError("Epoch checkpoints require FP32 parameters and enabled gradients")
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        raise CheckpointError("Outer autocast is not part of the checkpoint profile; use train_model amp")
    if cuda and not torch.cuda.is_available():
        raise CheckpointError("CUDA requested but unavailable")
    result = {"python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
              "scipy": scipy.__version__, "system": platform.system(), "machine": platform.machine(),
              "processor": platform.processor(), "device": str(device), "dtype": str(torch.get_default_dtype()),
              "torch_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
              "deterministic": torch.are_deterministic_algorithms_enabled(),
              "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
              "matmul_precision": torch.get_float32_matmul_precision(), "mkldnn": torch.backends.mkldnn.enabled,
              "source_sha256": {**FC.source_provenance()["source_sha256"], "epoch_checkpoint.py": AB.sha256_file(__file__),
                                "portable_contract.py": AB.sha256_file(PC.__file__)},
              "codec_binding": digest({"encode": FC._runtime_value(PC._encode_tensors), "decode": FC._runtime_value(PC._decode_tensors),
                                       "dtypes": FC._runtime_value(PC.DTYPES)}),
              "loaded_training_binding": digest({name: FC._runtime_value(getattr(TR, name)) for name in
                                                 ("train_model", "evaluate", "fit_normalizer", "aux_loss")}),
              "loaded_item_binding": digest(FC._runtime_value(TR.SeqData.__getitem__)),
              "checkpoint_binding": FC._module_bindings_sha256(sys.modules[__name__]),
              "feature_runtime": FC.runtime_compatibility(), "cuda": None}
    if cuda:
        result["cuda"] = {"version": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                          "benchmark": torch.backends.cudnn.benchmark, "deterministic": torch.backends.cudnn.deterministic,
                          "cudnn_tf32": torch.backends.cudnn.allow_tf32, "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                          "devices": [{"name": torch.cuda.get_device_name(i), "capability": list(torch.cuda.get_device_capability(i))}
                                      for i in range(torch.cuda.device_count())]}
    return result


def capture_rng(train_data, val_data=None, *, cuda=False):
    numpy_state = np.random.get_state()
    return {"torch_cpu": torch.get_rng_state().clone(),
            "torch_cuda": [state.clone() for state in torch.cuda.get_rng_state_all()] if cuda else [],
            "numpy": {"name": numpy_state[0], "keys": [int(value) for value in numpy_state[1]],
                      "position": int(numpy_state[2]), "has_gauss": int(numpy_state[3]), "cached_gaussian": float(numpy_state[4])},
            "python": random.getstate(), "seq_train": train_data.rng.bit_generator.state,
            "seq_val": val_data.rng.bit_generator.state if val_data is not None else None}


def _generator_state(value):
    if not isinstance(value, dict) or set(value) != {"bit_generator", "state", "has_uint32", "uinteger"} or value["bit_generator"] != "PCG64":
        raise CheckpointError("Unknown SeqData RNG schema")
    inner = value["state"]
    if (not isinstance(inner, dict) or set(inner) != {"state", "inc"}
            or any(type(number) is not int or not 0 <= number < 2 ** 128 for number in inner.values())
            or inner["inc"] % 2 != 1 or type(value["has_uint32"]) is not int or value["has_uint32"] not in (0, 1)
            or type(value["uinteger"]) is not int or not 0 <= value["uinteger"] < 2 ** 32):
        raise CheckpointError("Invalid SeqData RNG state")


def validate_rng(value, train_data, val_data=None, *, cuda=False):
    if not isinstance(value, dict) or set(value) != {"torch_cpu", "torch_cuda", "numpy", "python", "seq_train", "seq_val"}:
        raise CheckpointError("Incomplete RNG checkpoint")
    cpu = value["torch_cpu"]
    if type(cpu) is not torch.Tensor or cpu.dtype != torch.uint8 or cpu.shape != torch.get_rng_state().shape:
        raise CheckpointError("Torch CPU RNG state has incompatible shape/dtype")
    gpu_states = value["torch_cuda"]
    expected_gpu = torch.cuda.get_rng_state_all() if cuda else []
    if not isinstance(gpu_states, list) or len(gpu_states) != len(expected_gpu):
        raise CheckpointError("CUDA RNG device count differs")
    for actual, expected in zip(gpu_states, expected_gpu):
        if type(actual) is not torch.Tensor or actual.dtype != torch.uint8 or actual.shape != expected.shape:
            raise CheckpointError("CUDA RNG state shape/dtype mismatch")
    state = value["numpy"]
    if (not isinstance(state, dict) or set(state) != {"name", "keys", "position", "has_gauss", "cached_gaussian"}
            or state["name"] != "MT19937" or not isinstance(state["keys"], list) or len(state["keys"]) != 624
            or any(type(number) is not int or not 0 <= number < 2 ** 32 for number in state["keys"])
            or type(state["position"]) is not int or not 0 <= state["position"] <= 624
            or type(state["has_gauss"]) is not int or state["has_gauss"] not in (0, 1)
            or type(state["cached_gaussian"]) not in (int, float) or not math.isfinite(state["cached_gaussian"])):
        raise CheckpointError("Invalid NumPy global RNG state")
    python = value["python"]
    if (not isinstance(python, tuple) or len(python) != 3 or python[0] != 3 or not isinstance(python[1], tuple)
            or len(python[1]) != 625 or any(type(number) is not int or not 0 <= number < 2 ** 32 for number in python[1][:-1])
            or type(python[1][-1]) is not int or not 0 <= python[1][-1] <= 624
            or python[2] is not None and (type(python[2]) not in (int, float) or not math.isfinite(python[2]))):
        raise CheckpointError("Invalid Python RNG state")
    _generator_state(value["seq_train"])
    if (val_data is None) != (value["seq_val"] is None):
        raise CheckpointError("Validation RNG availability differs")
    if val_data is not None:
        _generator_state(value["seq_val"])


def restore_rng(value, train_data, val_data=None, *, cuda=False):
    validate_rng(value, train_data, val_data, cuda=cuda)
    state = value["numpy"]
    np.random.set_state((state["name"], np.asarray(state["keys"], dtype=np.uint32), state["position"], state["has_gauss"], state["cached_gaussian"]))
    random.setstate(value["python"])
    train_data.rng.bit_generator.state = value["seq_train"]
    if val_data is not None:
        val_data.rng.bit_generator.state = value["seq_val"]
    torch.set_rng_state(value["torch_cpu"])
    if cuda:
        torch.cuda.set_rng_state_all(value["torch_cuda"])


def _pack(value, tensors, counter, depth=0):
    counter[0] += 1
    if depth > 32 or counter[0] > MAX_NODES:
        raise CheckpointError("Checkpoint tree budget exceeded")
    if type(value) is torch.Tensor:
        name = f"t{len(tensors):06d}"
        tensors[name] = value
        return {"type": "tensor", "value": name}
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, dict):
        if any(type(key) not in (str, int) for key in value):
            raise CheckpointError("Checkpoint dictionary keys must be strings or integers")
        return {"type": "dict", "value": [[_pack(key, tensors, counter, depth + 1), _pack(item, tensors, counter, depth + 1)] for key, item in value.items()]}
    if isinstance(value, (tuple, list)):
        return {"type": "tuple" if isinstance(value, tuple) else "list", "value": [_pack(item, tensors, counter, depth + 1) for item in value]}
    if type(value) is int and len(str(abs(value))) > 19:
        if value.bit_length() > 256:
            raise CheckpointError("Checkpoint integer exceeds bounds")
        return {"type": "bigint", "value": str(value)}
    if value is None or type(value) in (str, int, float, bool):
        if isinstance(value, str) and len(value) > 16384 or isinstance(value, float) and not math.isfinite(value):
            raise CheckpointError("Nonfinite/excessive checkpoint scalar")
        return {"type": "scalar", "value": value}
    raise CheckpointError(f"Executable/object checkpoint content is forbidden: {type(value).__name__}")


def _unpack(node, tensors, used, counter, depth=0):
    counter[0] += 1
    if depth > 32 or counter[0] > MAX_NODES or not isinstance(node, dict) or set(node) != {"type", "value"}:
        raise CheckpointError("Invalid/excessive checkpoint tree")
    kind, value = node["type"], node["value"]
    if kind == "tensor":
        if not isinstance(value, str) or value not in tensors or value in used:
            raise CheckpointError("Unknown or repeated checkpoint tensor reference")
        used.add(value)
        return tensors[value]
    if kind == "scalar":
        if value is not None and type(value) not in (str, int, float, bool):
            raise CheckpointError("Invalid checkpoint scalar")
        if isinstance(value, str) and len(value) > 16384:
            raise CheckpointError("Checkpoint string too long")
        return value
    if kind == "bigint":
        if not isinstance(value, str) or not re.fullmatch(r"-?[0-9]{1,78}", value) or int(value).bit_length() > 256:
            raise CheckpointError("Invalid bounded RNG integer")
        return int(value)
    if kind in ("list", "tuple"):
        if not isinstance(value, list):
            raise CheckpointError("Invalid checkpoint sequence")
        values = [_unpack(item, tensors, used, counter, depth + 1) for item in value]
        return tuple(values) if kind == "tuple" else values
    if kind == "dict":
        if not isinstance(value, list):
            raise CheckpointError("Invalid checkpoint mapping")
        result = {}
        for pair in value:
            if not isinstance(pair, list) or len(pair) != 2:
                raise CheckpointError("Invalid checkpoint key/value pair")
            key = _unpack(pair[0], tensors, used, counter, depth + 1)
            if type(key) not in (str, int) or key in result:
                raise CheckpointError("Unknown or duplicate checkpoint key")
            result[key] = _unpack(pair[1], tensors, used, counter, depth + 1)
        return result
    raise CheckpointError("Unknown checkpoint node type")


def save(directory, binding, state):
    from . import portable_contract as PC
    directory = AB._no_links(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tensors = {}
    tree = _pack(state, tensors, [0])
    binary, descriptors = PC._encode_tensors(tensors)
    manifest = {"schema": SCHEMA, "binding": binding,
                "progress": {key: state[key] for key in ("next_epoch", "stop_reason", "optimizer_updates")},
                "state": tree, "tensors": descriptors, "tensors_sha256": hashlib.sha256(binary).hexdigest()}
    manifest["content_sha256"] = digest(manifest)
    payload = AB._canonical(manifest)
    if len(payload) > ENTRY_LIMITS["checkpoint.json"]:
        raise CheckpointError("Checkpoint metadata exceeds budget")
    target = directory / f"epoch_{state['next_epoch']:06d}_{uuid4().hex}.epoch.zip"
    fd, name = tempfile.mkstemp(prefix=".epoch-", suffix=".pending", dir=directory)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w+b") as output:
            with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
                archive.writestr("checkpoint.json", payload)
                archive.writestr("tensors.bin", binary)
            output.flush()
            os.fsync(output.fileno())
        load(temporary, expected_binding=binding)
        try:
            os.link(temporary, target)
        except OSError as exc:
            raise CheckpointError("Atomic no-overwrite checkpoint publish failed; use local work storage and snapshot it to Drive") from exc
    finally:
        temporary.unlink(missing_ok=True)
    return target


def load(path, *, expected_binding=None, metadata_only=False):
    from . import train as TR, portable_contract as PC
    path = AB._no_links(path)
    maximum = sum(ENTRY_LIMITS.values()) + 65536
    if path.stat().st_size > maximum:
        raise CheckpointError("Epoch checkpoint exceeds file budget")
    limits = AB.BundleLimits(max_archive_bytes=maximum, max_total_bytes=sum(ENTRY_LIMITS.values()), max_members=2,
                             max_member_bytes=max(ENTRY_LIMITS.values()))
    try:
        with path.open("rb") as source:
            AB._preflight_zip(source, limits, max_entries=2)
            with zipfile.ZipFile(source) as archive:
                entries, _ = AB._scan(archive, limits)
                if set(entries) != set(ENTRY_LIMITS):
                    raise CheckpointError("Epoch checkpoint has missing/unknown entries")
                if any(info.file_size > ENTRY_LIMITS[name] or info.file_size < 1 for name, info in entries.items()):
                    raise CheckpointError("Epoch checkpoint member exceeds budget")
                manifest = TR._strict_json(archive.read("checkpoint.json"))
                required = {"schema", "binding", "progress", "state", "tensors", "tensors_sha256", "content_sha256"}
                if set(manifest) != required or manifest["schema"] != SCHEMA:
                    raise CheckpointError("Unknown checkpoint schema")
                if digest({key: value for key, value in manifest.items() if key != "content_sha256"}) != manifest["content_sha256"]:
                    raise CheckpointError("Epoch checkpoint manifest checksum mismatch")
                if expected_binding is not None and manifest["binding"] != expected_binding:
                    raise CheckpointError("Exact resume rejected: data/selection/configuration/batch/epoch plan/code/runtime differ; not a warm start")
                if metadata_only:
                    return manifest
                binary = archive.read("tensors.bin")
                if hashlib.sha256(binary).hexdigest() != manifest["tensors_sha256"]:
                    raise CheckpointError("Epoch tensor payload checksum mismatch")
                tensors = PC._decode_tensors(binary, manifest["tensors"])
                used = set()
                state = _unpack(manifest["state"], tensors, used, [0])
                if used != set(tensors) or not isinstance(state, dict):
                    raise CheckpointError("Unused tensors or invalid state root")
                if manifest["progress"] != {key: state.get(key) for key in ("next_epoch", "stop_reason", "optimizer_updates")}:
                    raise CheckpointError("Checkpoint progress disagrees with state")
                return {"binding": manifest["binding"], "state": state, "manifest": manifest}
    except (zipfile.BadZipFile, EOFError, RuntimeError) as exc:
        raise CheckpointError("Unreadable epoch checkpoint") from exc


def latest_checkpoint(directory):
    directory = Path(directory)
    if not directory.exists():
        return None
    paths = sorted(directory.glob("*.epoch.zip"))
    if len(paths) > 10000 or any(not re.fullmatch(r"epoch_[0-9]{6}_[a-f0-9]{32}\.epoch\.zip", path.name) for path in paths):
        raise CheckpointError("Ambiguous/excessive checkpoint filenames")
    if not paths:
        return None
    latest = paths[-1]
    if len(paths) > 1 and paths[-2].name[:12] == latest.name[:12]:
        raise CheckpointError("Multiple checkpoints at the same epoch; choose one explicitly in a new directory")
    metadata = load(latest, metadata_only=True)
    if metadata["progress"]["next_epoch"] != int(latest.name.split("_")[1]):
        raise CheckpointError("Checkpoint filename/progress mismatch")
    return latest


def _weights(actual, expected):
    if not isinstance(actual, dict) or set(actual) != set(expected):
        raise CheckpointError("Checkpoint model keys differ")
    for name, prototype in expected.items():
        value = actual[name]
        if type(value) is not torch.Tensor or value.shape != prototype.shape or value.dtype != prototype.dtype:
            raise CheckpointError("Checkpoint tensor shape/dtype differs from native model")


def validate_state(state, binding, model, optimizer, scheduler, scaler, train_data, val_data=None):
    required = {"current", "best_state", "best_loss", "best_epoch", "bad", "history", "next_epoch", "optimizer_updates",
                "skipped_samples", "amp_skipped_updates", "optimizer", "scheduler", "scaler", "rng", "stop_reason", "elapsed_seconds", "model_training"}
    if not isinstance(state, dict) or set(state) != required:
        raise CheckpointError("Incomplete epoch state")
    cfg = binding["configuration"]
    epoch, updates = state["next_epoch"], state["optimizer_updates"]
    if (type(epoch) is not int or not 0 <= epoch <= cfg["epochs"] or type(updates) is not int
            or not 0 <= updates <= epoch * cfg["batches_per_epoch"] or state["stop_reason"] not in TERMINAL | {"running"}
            or type(state["model_training"]) is not bool or type(state["elapsed_seconds"]) not in (int, float)
            or not math.isfinite(state["elapsed_seconds"]) or state["elapsed_seconds"] < 0):
        raise CheckpointError("Invalid epoch progress")
    for name in ("skipped_samples", "amp_skipped_updates", "bad"):
        if type(state[name]) is not int or state[name] < 0:
            raise CheckpointError("Invalid training counters")
    if (state["skipped_samples"] > epoch * binding["data"]["train"]["n_samples"]
            or updates + state["amp_skipped_updates"] > epoch * cfg["batches_per_epoch"]):
        raise CheckpointError("Training counters exceed completed epoch budget")
    if state["stop_reason"] == "running" and (epoch == cfg["epochs"] or state["bad"] >= cfg["patience"]):
        raise CheckpointError("Checkpoint should already be terminal")
    history = state["history"]
    if not isinstance(history, list) or len(history) != epoch:
        raise CheckpointError("History and next epoch disagree")
    best, best_epoch, bad = None, None, 0
    for i, record in enumerate(history):
        if (not isinstance(record, dict) or type(record.get("epoch")) is not int or record["epoch"] != i
                or type(record.get("optimizer_updates")) is not int or not 0 <= record["optimizer_updates"] <= (i + 1) * cfg["batches_per_epoch"]
                or record.get("n_presented") != binding["data"]["train"]["n_samples"]
                or not isinstance(record.get("sample_order_sha256"), str) or not re.fullmatch(r"[a-f0-9]{64}", record["sample_order_sha256"])):
            raise CheckpointError("Malformed epoch history")
        loss = record.get("val_loss")
        if loss is not None:
            if type(loss) not in (int, float) or not math.isfinite(loss):
                raise CheckpointError("Invalid validation history")
            if best is None or loss < best - 1e-4:
                best, best_epoch, bad = loss, i, 0
            else:
                bad += 1
    if history and (history[-1]["optimizer_updates"] != updates or history[-1].get("skipped_samples") != state["skipped_samples"]):
        raise CheckpointError("History/update counts disagree")
    if (state["best_loss"], state["best_epoch"], state["bad"]) != (best, best_epoch, bad):
        raise CheckpointError("Best/patience state disagrees with history")
    if state["stop_reason"] == "complete" and epoch != cfg["epochs"] or state["stop_reason"] == "early_stopped" and bad < cfg["patience"]:
        raise CheckpointError("False terminal checkpoint")
    if state["stop_reason"] == "no_valid_training" and (epoch or updates or best is not None
            or binding["normalizer"]["stats"].get("n_frames") != 0 or cfg["normalizer_fit"] != "train_only"):
        raise CheckpointError("Invalid empty-training checkpoint")
    if (best is None) != (state["best_state"] is None):
        raise CheckpointError("Missing/extra best weights")
    _weights(state["current"], model.state_dict())
    if state["best_state"] is not None:
        _weights(state["best_state"], model.state_dict())
    saved, fresh = state["optimizer"], optimizer.state_dict()
    if not isinstance(saved, dict) or set(saved) != {"state", "param_groups"} or not isinstance(saved["state"], dict):
        raise CheckpointError("Invalid AdamW state")
    if not isinstance(saved["param_groups"], list) or len(saved["param_groups"]) != len(fresh["param_groups"]):
        raise CheckpointError("Optimizer parameter groups differ")
    mutable = {"lr", "betas"}
    for actual, expected in zip(saved["param_groups"], fresh["param_groups"]):
        if not isinstance(actual, dict) or set(actual) != set(expected) or any(actual[key] != expected[key] for key in expected if key not in mutable):
            raise CheckpointError("Optimizer configuration or parameter order differs")
        if type(actual["lr"]) not in (int, float) or not 0 <= actual["lr"] <= cfg["lr"] * 2:
            raise CheckpointError("Optimizer learning rate outside planned bounds")
        if (not isinstance(actual["betas"], (tuple, list)) or len(actual["betas"]) != 2
                or any(type(v) not in (int, float) or not 0 <= v < 1 for v in actual["betas"])
                or actual["betas"][1] != expected["betas"][1]
                or not actual["base_momentum"] <= actual["betas"][0] <= actual["max_momentum"]
                or any(type(value) is not int for value in actual["params"])):
            raise CheckpointError("Invalid optimizer momentum or parameter identity")
    parameters = list(model.parameters())
    for key, value in saved["state"].items():
        if type(key) is not int or not 0 <= key < len(parameters) or not isinstance(value, dict) or set(value) != {"step", "exp_avg", "exp_avg_sq"}:
            raise CheckpointError("Unknown AdamW parameter state")
        for name in ("exp_avg", "exp_avg_sq"):
            tensor = value[name]
            if type(tensor) is not torch.Tensor or tensor.shape != parameters[key].shape or tensor.dtype != parameters[key].dtype:
                raise CheckpointError("Optimizer moment shape/dtype mismatch")
        if bool((value["exp_avg_sq"] < 0).any()):
            raise CheckpointError("Negative AdamW second moment")
        step = value["step"]
        if (type(step) is not torch.Tensor or step.dtype != torch.float32 or step.ndim != 0
                or not float(step.item()).is_integer() or not 0 <= step.item() <= updates):
            raise CheckpointError("Invalid optimizer step")
    fresh_schedule = scheduler.state_dict()
    schedule = state["scheduler"]
    dynamic = {"last_epoch", "_step_count", "_last_lr"}
    if (not isinstance(schedule, dict) or set(schedule) != set(fresh_schedule)
            or type(schedule.get("last_epoch")) is not int or type(schedule.get("_step_count")) is not int
            or any(schedule[key] != fresh_schedule[key] for key in fresh_schedule if key not in dynamic)
            or schedule["last_epoch"] != fresh_schedule["last_epoch"] + updates
            or schedule.get("_step_count") != fresh_schedule.get("_step_count", 0) + updates
            or schedule.get("_last_lr") != [group["lr"] for group in saved["param_groups"]]):
        raise CheckpointError("OneCycle schedule/epoch plan/update count mismatch")
    scale = state["scaler"]
    if not isinstance(scale, dict) or set(scale) != set(scaler.state_dict()):
        raise CheckpointError("AMP scaler profile mismatch")
    if scale:
        base_scale = scaler.state_dict()
        if any(scale[key] != base_scale[key] for key in ("growth_factor", "backoff_factor", "growth_interval")):
            raise CheckpointError("AMP scaler configuration differs")
        if type(scale["scale"]) not in (int, float) or not math.isfinite(scale["scale"]) or scale["scale"] <= 0 or type(scale["_growth_tracker"]) is not int or not 0 <= scale["_growth_tracker"] < scale["growth_interval"]:
            raise CheckpointError("Invalid AMP scaler state")
    validate_rng(state["rng"], train_data, val_data, cuda=cfg["amp"] or str(cfg["device"]).startswith("cuda"))


def restore_training(state, binding, model, optimizer, scheduler, scaler, train_data, val_data=None):
    validate_state(state, binding, model, optimizer, scheduler, scaler, train_data, val_data)
    model.load_state_dict(state["current"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    model.train(state["model_training"])
    restore_rng(state["rng"], train_data, val_data, cuda=str(binding["configuration"]["device"]).startswith("cuda"))
