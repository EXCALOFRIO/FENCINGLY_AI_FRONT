"""Bounded, data-only workspace transport and explicit trusted-release bootstrap.

Workspace restore never imports Python, unpickles weights, installs dependencies or
adopts a split registry. SHA-256 proves transport integrity, not scientific validity
or publisher identity. Model and Store compatibility remain separate core gates.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import struct
import tempfile
import unicodedata
import zipfile

SCHEMA = "fencingly.workspace.v1"
MANIFEST = "workspace_manifest.json"
CHUNK = 1024 * 1024
DATA_DIRS = {"npz", "store", "analysis", "fie_cache", "fie_tournaments_cache", "checkpoints", "provenance", "training"}
ROOT_DATA = {"index.csv", "index.jsonl", "dataset_version.json", "run_config.json", "workspace_config.json",
             "selection_manifest.json", "source_provenance.json", "processed_index.csv", "quality.csv",
             "clip_stats.csv", "video_stats.csv", "taxonomy.csv", "fie_attributes.csv"}
RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
STRICT_MODEL_LIMITS = {"model.pt": 64 * 1024 ** 2, "meta.json": 2 * 1024 ** 2, "normalizer.json": 2 * 1024 ** 2}
PORTABLE_MODEL_LIMITS = {"weights.bin": 64 * 1024 ** 2, "meta.json": 2 * 1024 ** 2,
                         "normalizer.json": 2 * 1024 ** 2, "attestation.json": 2 * 1024 ** 2,
                         "conformance.json": 16 * 1024 ** 2}


class ArtifactError(ValueError):
    pass


@dataclass(frozen=True)
class BundleLimits:
    max_archive_bytes: int = 4 * 1024 ** 3
    max_total_bytes: int = 8 * 1024 ** 3
    max_member_bytes: int = 1024 ** 3
    max_members: int = 30000
    max_ratio: int = 1000
    max_manifest_bytes: int = 8 * 1024 ** 2
    max_nested_bytes: int = 256 * 1024 ** 2
    reserve_disk_bytes: int = 256 * 1024 ** 2

    def __post_init__(self):
        for key, value in asdict(self).items():
            if type(value) is not int or value < (0 if key == "reserve_disk_bytes" else 1):
                raise ArtifactError(f"Invalid positive limit: {key}")


def _limits(value):
    if value is None:
        return BundleLimits()
    if not isinstance(value, BundleLimits):
        raise TypeError("limits must be BundleLimits")
    return value


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def strict_json(payload):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ArtifactError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid(value):
        raise ArtifactError(f"Nonfinite JSON value: {value}")

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            raise ArtifactError("JSON float overflow")
        return number

    try:
        return json.loads(payload, object_pairs_hook=pairs, parse_constant=invalid, parse_float=finite_float)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ArtifactError(f"Invalid bounded JSON: {exc}") from exc


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_relative(name, *, directory=False):
    if not isinstance(name, str) or not name or len(name) > 240:
        raise ArtifactError("Empty or excessive archive path")
    if "\\" in name or ":" in name or name.startswith("/") or "\x00" in name or unicodedata.normalize("NFC", name) != name:
        raise ArtifactError(f"Nonportable archive path: {name!r}")
    text = name[:-1] if directory and name.endswith("/") else name
    parts = text.split("/")
    for part in parts:
        if (part in ("", ".", "..") or part.endswith((" ", ".")) or part.split(".")[0].casefold() in RESERVED
                or any(ord(ch) < 32 or ch in '<>"|?*' for ch in part)):
            raise ArtifactError(f"Unsafe archive path: {name!r}")
    if PurePosixPath(text).is_absolute():
        raise ArtifactError("Absolute archive path")
    return text


def _no_links(path):
    path = Path(path).absolute()
    for item in (path, *path.parents):
        if item.is_symlink() or getattr(item, "is_junction", lambda: False)():
            raise ArtifactError(f"Links/junctions are not permitted: {item}")
    return path


def _preflight_zip(stream, limits, *, max_entries=None):
    initial = stream.tell()
    try:
        stream.seek(0)
        if stream.read(4) not in (b"PK\x03\x04", b"PK\x05\x06"):
            raise ArtifactError("Only ordinary ZIP files, not prepended executables, are accepted")
        end = zipfile._EndRecData(stream)
        if end is None:
            raise ArtifactError("ZIP end record is missing")
        count = end[zipfile._ECD_ENTRIES_TOTAL]
        directory_size, offset = end[zipfile._ECD_SIZE], end[zipfile._ECD_OFFSET]
        maximum = limits.max_members if max_entries is None else min(max_entries, limits.max_members)
        if (count > maximum or directory_size > min(64 * CHUNK, maximum * 4096)
                or end[zipfile._ECD_DISK_NUMBER] != 0 or end[zipfile._ECD_DISK_START] != 0
                or end[zipfile._ECD_ENTRIES_THIS_DISK] != count):
            raise ArtifactError("ZIP central-directory metadata budget or single-disk contract exceeded")
        stop = offset + directory_size
        if offset < 0 or directory_size < 0 or end[zipfile._ECD_LOCATION] - stop not in (0, 76):
            raise ArtifactError("ZIP directory offsets do not describe an ordinary bounded archive")
        stream.seek(offset)
        actual = 0
        while stream.tell() < stop:
            header = stream.read(46)
            if len(header) != 46 or header[:4] != b"PK\x01\x02":
                raise ArtifactError("Malformed ZIP central directory")
            name_size, extra_size, comment_size = struct.unpack("<HHH", header[28:34])
            if name_size > 960 or extra_size > 1024 or comment_size > 1024:
                raise ArtifactError("ZIP member metadata exceeds portable bounds")
            actual += 1
            if actual > maximum or stream.tell() + name_size + extra_size + comment_size > stop:
                raise ArtifactError("ZIP directory contains excessive or misdeclared entries")
            stream.seek(name_size + extra_size + comment_size, 1)
        if actual != count or stream.tell() != stop:
            raise ArtifactError("ZIP entry count/central-directory size mismatch")
    except (zipfile.BadZipFile, OSError, struct.error) as exc:
        raise ArtifactError("Invalid bounded ZIP metadata") from exc
    finally:
        stream.seek(initial)


def _preflight_path(path, limits):
    with Path(path).open("rb") as stream:
        _preflight_zip(stream, limits)


def _scan(z, limits, *, directories=False, total_limit=None):
    infos = z.infolist()
    if len(infos) > limits.max_members:
        raise ArtifactError("Too many ZIP entries")
    seen, file_keys, directory_keys = set(), set(), set()
    result, total = {}, 0
    for info in infos:
        if info.orig_filename != info.filename:
            raise ArtifactError("NUL-truncated ZIP name")
        name = safe_relative(info.filename, directory=info.is_dir())
        key = name.casefold()
        mode = stat.S_IFMT(info.external_attr >> 16)
        expected_modes = (0, stat.S_IFDIR) if info.is_dir() else (0, stat.S_IFREG)
        if mode not in expected_modes or info.flag_bits & 1:
            raise ArtifactError("Link, special file or encrypted ZIP entry")
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise ArtifactError("Unsupported ZIP compression")
        if key in seen:
            raise ArtifactError("Duplicate or case-colliding ZIP names")
        seen.add(key)
        parents = {str(p).casefold() for p in PurePosixPath(name).parents if str(p) != "."}
        if parents & file_keys or (not info.is_dir() and key in directory_keys):
            raise ArtifactError("File/directory ZIP collision")
        directory_keys.update(parents)
        if info.is_dir():
            if not directories or info.file_size != 0:
                raise ArtifactError("Unexpected directory entry")
            directory_keys.add(key)
            continue
        file_keys.add(key)
        total += info.file_size
        if (info.file_size < 0 or info.file_size > limits.max_member_bytes
                or info.file_size > max(1, info.compress_size) * limits.max_ratio
                or total > (total_limit if total_limit is not None else limits.max_total_bytes)):
            raise ArtifactError("ZIP size/expansion budget exceeded")
        result[name] = info
    return result, total


def _role(name):
    path = PurePosixPath(safe_relative(name))
    parts, ext = path.parts, path.suffix.lower()
    if len(parts) == 1:
        if name == "model_bundle.zip":
            return "model"
        if name in ROOT_DATA or re.fullmatch(r"manifest_[a-z_]+\.csv", name):
            return "dataset_manifest"
        return None
    root = parts[0]
    if root == "npz" and len(parts) == 2 and (ext == ".npz" or path.name in {"index.csv", "overlay_ocr.csv"}):
        return "raw_extraction"
    if root == "store" and len(parts) == 2 and (ext in {".npy", ".json", ".jsonl", ".csv"} or path.name == "build.lock"):
        return "derived_store"
    if root == "analysis" and ext in {".json", ".jsonl", ".csv", ".npz", ".npy", ".png", ".pdf"}:
        return "web_analysis"
    if root in {"fie_cache", "fie_tournaments_cache"}:
        if len(parts) == 3 and parts[1] == "objects" and re.fullmatch(r"[a-f0-9]{64}\.bin", parts[2]):
            return "fie_response"
        if ext == ".json":
            return "fie_provenance"
    if root == "training" and len(parts) == 3 and parts[1] == "epochs" and path.name.endswith(".epoch.zip"):
        return "epoch_checkpoint"
    if root in {"checkpoints", "provenance", "training"} and ext in {".json", ".jsonl", ".csv"}:
        return root
    return None


def _read_bounded(stream, size):
    payload = stream.read(size + 1)
    if len(payload) > size:
        raise ArtifactError("Bounded payload exceeded")
    return payload


def _numpy_header(stream, declared_size):
    magic = stream.read(8)
    if len(magic) != 8 or magic[:6] != b"\x93NUMPY" or magic[6:] not in (b"\x01\x00", b"\x02\x00", b"\x03\x00"):
        raise ArtifactError("Invalid NPY header")
    nbytes = 2 if magic[6] == 1 else 4
    length_bytes = stream.read(nbytes)
    if len(length_bytes) != nbytes:
        raise ArtifactError("Truncated NPY header")
    length = struct.unpack("<H" if nbytes == 2 else "<I", length_bytes)[0]
    if not 1 <= length <= 65536:
        raise ArtifactError("NPY header budget exceeded")
    raw = stream.read(length)
    try:
        header = ast.literal_eval(raw.decode("utf-8" if magic[6] == 3 else "latin1").strip())
    except (ValueError, SyntaxError, UnicodeError, RecursionError, MemoryError) as exc:
        raise ArtifactError("Malformed NPY header") from exc
    if not isinstance(header, dict) or set(header) != {"descr", "fortran_order", "shape"}:
        raise ArtifactError("Unexpected NPY header fields")
    dtype, shape = header["descr"], header["shape"]
    match = re.fullmatch(r"[<>=|]([biufcSU?])(\d+)", dtype) if isinstance(dtype, str) else None
    if not match or type(header["fortran_order"]) is not bool or not isinstance(shape, tuple) or len(shape) > 8:
        raise ArtifactError("Object/structured/unsupported NPY dtype or dimensions")
    if any(type(value) is not int or value < 0 or value > 2 ** 32 for value in shape):
        raise ArtifactError("Invalid NPY shape")
    itemsize = int(match[2]) * (4 if match[1] == "U" else 1)
    if itemsize < 1 or len(raw) != length or 8 + nbytes + length + math.prod(shape) * itemsize != declared_size:
        raise ArtifactError("NPY declared payload size differs from ZIP bytes")


def _drain(stream):
    while stream.read(CHUNK):
        pass


def _validate_nested(fileobj, kind, limits):
    try:
        _preflight_zip(fileobj, limits, max_entries=256 if kind == "npz" else 8)
        with zipfile.ZipFile(fileobj) as nested:
            entries, total = _scan(nested, limits, total_limit=limits.max_nested_bytes)
            if kind == "npz":
                if not entries or len(entries) > 256:
                    raise ArtifactError("Invalid NPZ array count")
                for name, info in entries.items():
                    if "/" in name or not name.endswith(".npy"):
                        raise ArtifactError("NPZ contains non-array content")
                    with nested.open(info) as stream:
                        _numpy_header(stream, info.file_size)
                        _drain(stream)
            elif kind == "epoch":
                checkpoint_limits = {"checkpoint.json": 8 * CHUNK, "tensors.bin": 64 * CHUNK}
                if set(entries) != set(checkpoint_limits):
                    raise ArtifactError("Unknown/missing epoch checkpoint entries")
                for name, info in entries.items():
                    if not 0 < info.file_size <= checkpoint_limits[name]:
                        raise ArtifactError("Epoch checkpoint member exceeds budget")
                with nested.open(entries["checkpoint.json"]) as stream:
                    value = strict_json(_read_bounded(stream, checkpoint_limits["checkpoint.json"]))
                if not isinstance(value, dict) or value.get("schema") != "fencingly.epoch_checkpoint.v1":
                    raise ArtifactError("Invalid epoch checkpoint schema")
                signed = {key: item for key, item in value.items() if key != "content_sha256"}
                if hashlib.sha256(_canonical(signed)).hexdigest() != value.get("content_sha256"):
                    raise ArtifactError("Epoch checkpoint metadata checksum mismatch")
                tensor_hash = hashlib.sha256()
                with nested.open(entries["tensors.bin"]) as stream:
                    for block in iter(lambda: stream.read(CHUNK), b""):
                        tensor_hash.update(block)
                if tensor_hash.hexdigest() != value.get("tensors_sha256"):
                    raise ArtifactError("Epoch checkpoint tensor checksum mismatch")
            else:
                portable = "weights.bin" in entries
                model_limits = PORTABLE_MODEL_LIMITS if portable else STRICT_MODEL_LIMITS
                required = {"weights.bin", "meta.json", "attestation.json", "conformance.json"} if portable else {"model.pt", "meta.json"}
                if not required <= set(entries) or set(entries) - set(model_limits):
                    raise ArtifactError("Unknown or missing model bundle entries")
                for name, info in entries.items():
                    if not 0 < info.file_size <= model_limits[name]:
                        raise ArtifactError("Model member exceeds its contract budget")
                    with nested.open(info) as stream:
                        if name.endswith(".json"):
                            if not isinstance(strict_json(_read_bounded(stream, model_limits[name])), dict):
                                raise ArtifactError("Model metadata must be JSON object")
                        else:
                            _drain(stream)
            return total
    except (zipfile.BadZipFile, EOFError, RuntimeError) as exc:
        raise ArtifactError("Corrupt nested data archive") from exc


def _hash_entry(z, info, limits, *, validate_data=True, expansion_budget=None):
    digest, size = hashlib.sha256(), 0
    nested = validate_data and info.filename.endswith((".npz", ".zip"))
    if nested and info.file_size > limits.max_nested_bytes:
        raise ArtifactError("Nested archive exceeds budget")
    with z.open(info) as stream, tempfile.SpooledTemporaryFile(max_size=8 * CHUNK) as spool:
        if validate_data and info.filename.endswith(".npy"):
            with z.open(info) as header_stream:
                _numpy_header(header_stream, info.file_size)
        for block in iter(lambda: stream.read(CHUNK), b""):
            size += len(block)
            if size > info.file_size or size > limits.max_member_bytes:
                raise ArtifactError("Stream exceeded declared member size")
            digest.update(block)
            if nested:
                spool.write(block)
        if nested:
            spool.seek(0)
            kind = "npz" if info.filename.endswith(".npz") else "epoch" if info.filename.endswith(".epoch.zip") else "model"
            expanded = _validate_nested(spool, kind, limits)
            if expansion_budget is not None:
                expansion_budget["used"] += expanded
                if expansion_budget["used"] > limits.max_total_bytes:
                    raise ArtifactError("Cumulative nested ZIP expansion budget exceeded")
    if size != info.file_size:
        raise ArtifactError("Truncated ZIP entry")
    return digest.hexdigest()


def _inspect_open(z, limits, verify_hashes):
    entries, total = _scan(z, limits)
    if MANIFEST not in entries or entries[MANIFEST].file_size > limits.max_manifest_bytes:
        raise ArtifactError("Missing or excessive workspace manifest")
    with z.open(entries[MANIFEST]) as stream:
        manifest = strict_json(_read_bounded(stream, limits.max_manifest_bytes))
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA or not isinstance(manifest.get("entries"), list):
        raise ArtifactError("Unsupported workspace schema")
    if not isinstance(manifest.get("metadata"), dict) or not isinstance(manifest.get("created_utc"), str):
        raise ArtifactError("Missing manifest provenance")
    unsigned = {key: value for key, value in manifest.items() if key != "content_sha256"}
    if hashlib.sha256(_canonical(unsigned)).hexdigest() != manifest.get("content_sha256"):
        raise ArtifactError("Workspace manifest digest mismatch")
    indexed = {}
    for item in manifest["entries"]:
        if not isinstance(item, dict) or set(item) != {"path", "size", "sha256", "role"}:
            raise ArtifactError("Invalid manifest entry")
        name = safe_relative(item["path"])
        role = _role(name)
        if name in indexed or role is None or item["role"] != role or type(item["size"]) is not int:
            raise ArtifactError("Duplicate, non-data or incorrect-role manifest entry")
        if not isinstance(item["sha256"], str) or not re.fullmatch(r"[a-f0-9]{64}", item["sha256"]):
            raise ArtifactError("Invalid manifest SHA-256")
        indexed[name] = item
    if set(indexed) != set(entries) - {MANIFEST}:
        raise ArtifactError("Manifest and archive file lists differ")
    expansion_budget = {"used": total}
    for name, item in indexed.items():
        if item["size"] != entries[name].file_size:
            raise ArtifactError("Manifest member size mismatch")
        if item["role"] in {"fie_response", "fie_provenance"} and item["size"] > 5_000_000:
            raise ArtifactError("FIE cache object exceeds bounded response budget")
        if name.endswith((".json", ".jsonl", ".csv")) and item["size"] > 128 * 1024 ** 2:
            raise ArtifactError("Data metadata/table exceeds byte budget")
        if verify_hashes and _hash_entry(z, entries[name], limits, expansion_budget=expansion_budget) != item["sha256"]:
            raise ArtifactError(f"SHA-256 mismatch: {name}")
    return {"manifest": manifest, "files": len(indexed), "total_bytes": total,
            "hashes_verified": bool(verify_hashes), "compatibility_checked": False,
            "warnings": ["Integrity is not authenticity or dataset eligibility.",
                         "Model and Store runtime contracts must be checked separately.",
                         "The registry snapshot is evidence, not an installed global authority."]}


def inspect_workspace(zip_path, *, limits=None, verify_hashes=True):
    limits = _limits(limits)
    path = Path(zip_path)
    _no_links(path)
    if path.stat().st_size > limits.max_archive_bytes:
        raise ArtifactError("Archive file exceeds byte budget")
    if type(verify_hashes) is not bool:
        raise ArtifactError("verify_hashes requires an explicit boolean")
    _preflight_path(path, limits)
    try:
        with zipfile.ZipFile(path) as z:
            return _inspect_open(z, limits, verify_hashes)
    except (zipfile.BadZipFile, RuntimeError, EOFError) as exc:
        raise ArtifactError("Corrupt workspace ZIP") from exc


def _candidate_files(root):
    for path in sorted(root.iterdir()):
        if path.name in DATA_DIRS and path.is_dir():
            _no_links(path)
            for directory, dirs, names in os.walk(path, followlinks=False):
                for name in dirs:
                    _no_links(Path(directory) / name)
                for name in sorted(names):
                    candidate = Path(directory) / name
                    relative = candidate.relative_to(root).as_posix()
                    if _role(relative):
                        _no_links(candidate)
                        yield relative, candidate
        elif path.is_file() and _role(path.name) and path.name != "model_bundle.zip":
            _no_links(path)
            yield path.name, path


def _publish_new(temp, destination):
    try:
        os.link(temp, destination)
    except FileExistsError:
        raise
    except OSError:
        created = False
        try:
            with Path(destination).open("xb") as target, Path(temp).open("rb") as source:
                created = True
                shutil.copyfileobj(source, target, CHUNK)
                target.flush()
                os.fsync(target.fileno())
        except BaseException:
            if created:
                Path(destination).unlink(missing_ok=True)
            raise


def export_workspace(workspace_dir, out_zip, *, model_bundle=None, split_registry=None, metadata=None, limits=None):
    limits = _limits(limits)
    root, target = Path(workspace_dir).resolve(), Path(out_zip).absolute()
    _no_links(workspace_dir)
    _no_links(target)
    if not root.is_dir() or not target.parent.is_dir():
        raise ArtifactError("Workspace and output parent must exist")
    if target.exists():
        raise FileExistsError(target)
    candidates = list(_candidate_files(root))
    if model_bundle is None and (root / "model_bundle.zip").is_file():
        model_bundle = root / "model_bundle.zip"
    if model_bundle is not None:
        candidates.append(("model_bundle.zip", _no_links(model_bundle)))
    if split_registry is not None:
        candidates = [(name, path) for name, path in candidates if name != "provenance/split_registry_snapshot.json"]
        candidates.append(("provenance/split_registry_snapshot.json", _no_links(split_registry)))
    if not candidates:
        raise ArtifactError("No allowlisted data in workspace")
    if len(candidates) + 1 > limits.max_members:
        raise ArtifactError("Workspace file count budget exceeded")
    keys = [name.casefold() for name, _ in candidates]
    if len(keys) != len(set(keys)):
        raise ArtifactError("Case-colliding workspace paths")
    total = sum(path.stat().st_size for _, path in candidates)
    if total > limits.max_total_bytes or shutil.disk_usage(target.parent).free < total + limits.reserve_disk_bytes:
        raise ArtifactError("Export byte/disk budget exceeded")
    descriptor, temporary = tempfile.mkstemp(prefix=".workspace-", suffix=".zip", dir=target.parent)
    os.close(descriptor)
    temporary = Path(temporary)
    try:
        inventory = []
        with zipfile.ZipFile(temporary, "w", allowZip64=True) as z:
            for name, path in sorted(candidates):
                safe_relative(name)
                before = path.stat()
                if not path.is_file() or before.st_size > limits.max_member_bytes:
                    raise ArtifactError(f"Missing/excessive data file: {path}")
                digest, size = hashlib.sha256(), 0
                info = zipfile.ZipInfo(name)
                info.compress_type = zipfile.ZIP_STORED
                info.external_attr = (stat.S_IFREG | 0o600) << 16
                with path.open("rb") as source, z.open(info, "w", force_zip64=True) as output:
                    for block in iter(lambda: source.read(CHUNK), b""):
                        size += len(block)
                        if size > limits.max_member_bytes:
                            raise ArtifactError("Growing source exceeded export budget")
                        digest.update(block)
                        output.write(block)
                after = path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or size != before.st_size:
                    raise ArtifactError("Source changed during export; retry from a stable checkpoint")
                inventory.append({"path": name, "size": size, "sha256": digest.hexdigest(), "role": _role(name)})
            manifest = {"schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(),
                        "metadata": dict(metadata or {}), "entries": inventory}
            manifest["content_sha256"] = hashlib.sha256(_canonical(manifest)).hexdigest()
            payload = _canonical(manifest)
            if len(payload) > limits.max_manifest_bytes:
                raise ArtifactError("Manifest exceeds byte budget")
            z.writestr(MANIFEST, payload)
        report = inspect_workspace(temporary, limits=limits)
        _publish_new(temporary, target)
        return {"path": str(target), "sha256": sha256_file(target), **report}
    finally:
        temporary.unlink(missing_ok=True)


def _extract_new(z, entries, destination, *, hashes=None):
    destination.mkdir(exist_ok=False)
    for name, info in entries.items():
        relative = safe_relative(name)
        target = destination.joinpath(*PurePosixPath(relative).parts)
        _no_links(target)
        if not target.resolve().is_relative_to(destination.resolve()):
            raise ArtifactError("Extraction path escaped destination")
        target.parent.mkdir(parents=True, exist_ok=True)
        digest, count = hashlib.sha256(), 0
        with target.open("xb") as output, z.open(info) as source:
            for block in iter(lambda: source.read(CHUNK), b""):
                count += len(block)
                if count > info.file_size:
                    raise ArtifactError("Extraction exceeded declared bytes")
                digest.update(block)
                output.write(block)
        if count != info.file_size or hashes is not None and digest.hexdigest() != hashes[relative]:
            raise ArtifactError("Extraction integrity failure; partial NEW directory retained, never reused")


def restore_to_new_directory(zip_path, destination, *, limits=None):
    limits = _limits(limits)
    destination = _no_links(destination)
    source = _no_links(zip_path)
    if destination.exists():
        raise FileExistsError(f"Restore requires a NEW directory, even empty directories are refused: {destination}")
    if not destination.parent.is_dir() or source.stat().st_size > limits.max_archive_bytes:
        raise ArtifactError("Missing restore parent or excessive archive")
    _preflight_path(source, limits)
    try:
        with zipfile.ZipFile(source) as z:
            report = _inspect_open(z, limits, True)
            if shutil.disk_usage(destination.parent).free < report["total_bytes"] + limits.reserve_disk_bytes:
                raise ArtifactError("Insufficient disk budget before extraction")
            entries, _ = _scan(z, limits)
            hashes = {item["path"]: item["sha256"] for item in report["manifest"]["entries"]}
            hashes[MANIFEST] = _hash_entry(z, entries[MANIFEST], limits, validate_data=False)
            _extract_new(z, entries, destination, hashes=hashes)
    except (zipfile.BadZipFile, RuntimeError, EOFError) as exc:
        raise ArtifactError("Corrupt workspace ZIP; no existing workspace overwritten") from exc
    model = destination / "model_bundle.zip"
    registry = destination / "provenance" / "split_registry_snapshot.json"
    return {"destination": str(destination), "manifest": report["manifest"], "files_restored": report["files"],
            "total_bytes": report["total_bytes"], "model_bundle": str(model) if model.is_file() else None,
            "split_registry_snapshot": str(registry) if registry.is_file() else None}


def inspect_release(zip_path, *, expected_sha256=None, limits=None):
    limits = _limits(limits)
    path = _no_links(zip_path)
    if path.stat().st_size > limits.max_archive_bytes:
        raise ArtifactError("Release archive exceeds byte budget")
    actual = sha256_file(path)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ArtifactError("Release SHA-256 differs from the supplied trusted checksum")
    _preflight_path(path, limits)
    required = ("fencingly_v2/__init__.py", "fencingly_v2/artifact_bundle.py", "fencingly_v2/colab_workflow.py",
                "fencingly_v2/training_recipe.py", "fencingly_v2/epoch_checkpoint.py", "fencingly_v2/measurement_artifacts.py",
                "webapp_react/server.py", "webapp_react/frontend/dist/index.html")
    try:
        with zipfile.ZipFile(path) as z:
            entries, total = _scan(z, limits, directories=True)
            prefixes = [prefix for prefix in ("FENCINGLY/webapp/", "webapp/", "") if all(prefix + name in entries for name in required)]
            if len(prefixes) != 1:
                raise ArtifactError("Release must contain exactly one complete webapp root, including the SAME React dist")
            for name, info in entries.items():
                parts = {part.casefold() for part in PurePosixPath(name).parts}
                if parts & {".git", "node_modules", "site-packages", ".venv", "__pycache__"}:
                    raise ArtifactError("Release contains dependencies or repository internals")
                if PurePosixPath(name).suffix.lower() in {".exe", ".dll", ".so", ".pyd", ".whl", ".mp4", ".mov", ".pkl", ".pickle"}:
                    raise ArtifactError("Release contains unexpected executable dependency, pickle or original video")
                _hash_entry(z, info, limits, validate_data=False)
            prefix = prefixes[0]
            selected = {name[len(prefix):]: info for name, info in entries.items() if name.startswith(prefix)}
            return {"sha256": actual, "webapp_prefix": prefix, "files": len(selected),
                    "total_bytes": sum(info.file_size for info in selected.values()), "archive_total_bytes": total,
                    "authenticity": "supplied_checksum_matched" if expected_sha256 else "user_must_trust_release_source"}
    except (zipfile.BadZipFile, RuntimeError, EOFError) as exc:
        raise ArtifactError("Corrupt release ZIP") from exc


def extract_release_to_new_directory(zip_path, destination, *, expected_sha256=None, limits=None):
    limits = _limits(limits)
    destination = _no_links(destination)
    if destination.exists():
        raise FileExistsError(destination)
    if not destination.parent.is_dir():
        raise ArtifactError("Release destination parent must exist")
    report = inspect_release(zip_path, expected_sha256=expected_sha256, limits=limits)
    if shutil.disk_usage(destination.parent).free < report["total_bytes"] + limits.reserve_disk_bytes:
        raise ArtifactError("Insufficient disk for release")
    with zipfile.ZipFile(zip_path) as z:
        entries, _ = _scan(z, limits, directories=True)
        prefix = report["webapp_prefix"]
        selected = {name[len(prefix):]: info for name, info in entries.items() if name.startswith(prefix)}
        _extract_new(z, selected, destination)
    return {"root": str(destination), **report}
