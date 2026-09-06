"""Portable orchestration around the native data, split and analysis contracts.

No network or accelerator initialization occurs on import. Downloads, dependency
installation, deletion and serving are explicit calls. The download queue contains
paths, never decoded videos; exactly one caller runs the native GPU stages.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlsplit
import urllib.request
from uuid import uuid4

from . import artifact_bundle as AB

WORKFLOW_VERSION = "colab_workflow.v1"
MANIFEST_CONTEXT_VERSION = "full_manifest_web_context.v1"
DEPENDENCIES = {
    "data": {"numpy": "numpy", "pandas": "pandas", "torch": "torch", "cv2": "opencv-python-headless",
             "ultralytics": "ultralytics", "imageio_ffmpeg": "imageio-ffmpeg", "scipy": "scipy", "psutil": "psutil"},
    "train": {"numpy": "numpy", "pandas": "pandas", "torch": "torch", "scipy": "scipy", "psutil": "psutil"},
    "web": {"numpy": "numpy", "pandas": "pandas", "torch": "torch", "cv2": "opencv-python-headless",
            "fastapi": "fastapi", "uvicorn": "uvicorn", "multipart": "python-multipart", "matplotlib": "matplotlib",
            "scipy": "scipy", "requests": "requests", "PIL": "Pillow"},
}


DECODE_COPY_FACTOR = 2
"""Resident copies of the decoded window to plan for, per byte of BGR pixel data.

The window is held once as uint8 BGR and then read by five passes (detect_window,
score_tracks, assemble, fill_gaps, pan/duplicate detection). Measured peak RSS for a
1920x1080@50 clip (265-frame window, one BGR copy = 1.54 GiB) was 1.66 GiB, i.e. 1.08x
one copy. A factor of 2 keeps roughly 85% headroom over that measurement. The previous
value of 3 planned for 4.61 GiB and rejected every 1080p50 clip on a standard Colab
runtime even though the real cost fits, which biased the corpus by resolution.
"""


class WorkflowError(ValueError):
    pass


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _json_safe(value):
    from .analysis_payloads import json_safe
    return json_safe(value)


def write_json(path, value, *, overwrite=False):
    path = Path(path)
    AB._no_links(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(_json_safe(value), ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")
    fd, temporary = tempfile.mkstemp(prefix=".checkpoint-", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        if overwrite:
            os.replace(temporary, path)
        else:
            AB._publish_new(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return str(path)


def read_json(path, *, max_bytes=16 * 1024 ** 2):
    path = Path(path)
    AB._no_links(path)
    if path.stat().st_size > max_bytes:
        raise WorkflowError("JSON byte budget exceeded")
    return AB.strict_json(path.read_bytes())


def dependency_report(stage="data", *, include_search=False):
    if stage not in DEPENDENCIES:
        raise WorkflowError("Unknown dependency stage")
    requested = dict(DEPENDENCIES[stage])
    if include_search:
        requested["optuna"] = "optuna"
    packages, missing = {}, []
    for module, distribution in requested.items():
        try:
            available = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            available = False
        try:
            version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            version = None
        packages[module] = {"installed": available, "distribution": distribution, "version": version}
        if not available:
            missing.append(distribution)
    return {"stage": stage, "python": sys.version, "packages": packages, "missing": missing,
            "torch_policy": "Keep the runtime's verified torch/CUDA build; never auto-install a GPU stack."}


def install_missing(stage="data", *, approved=False, include_search=False):
    if approved is not True:
        raise WorkflowError("Dependency installation requires approved=True")
    report = dependency_report(stage, include_search=include_search)
    if "torch" in report["missing"]:
        raise WorkflowError("Choose/install the appropriate official torch runtime explicitly, then rerun the check")
    if report["missing"]:
        subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade-strategy", "only-if-needed", *report["missing"]], check=True)
    after = dependency_report(stage, include_search=include_search)
    if after["missing"]:
        raise WorkflowError(f"Dependencies still missing: {after['missing']}")
    return after


def environment_report(workspace, *, stage="data", require_cuda=False, include_search=False):
    from . import resources as RS
    directory = Path(workspace)
    if not directory.is_dir():
        raise WorkflowError("Create/select the workspace directory before checking resources")
    report = {"dependencies": dependency_report(stage, include_search=include_search), "resources": RS.report(str(directory)),
              "checked_at": datetime.now(timezone.utc).isoformat(), "platform": sys.platform, "workflow_version": WORKFLOW_VERSION}
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None and importlib.util.find_spec("imageio_ffmpeg") is not None:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    report["ffmpeg"] = {"path": ffmpeg, "available": False}
    if ffmpeg:
        try:
            probe = subprocess.run([ffmpeg, "-version"], capture_output=True, text=True, timeout=10, check=True)
            report["ffmpeg"].update(available=True, version=probe.stdout.splitlines()[0])
        except (OSError, subprocess.SubprocessError) as exc:
            report["ffmpeg"]["error"] = str(exc)
    if require_cuda and not report["resources"]["gpu"].get("available"):
        raise WorkflowError("CUDA requested but unavailable; select GPU in Colab or use the explicit small CPU mode")
    return report


@dataclass(frozen=True)
class RunBudget:
    download_workers: int = 2
    queue_size: int = 2
    max_download_bytes: int = 64 * 1024 ** 2
    max_download_total_bytes: int = 2 * 1024 ** 3
    min_free_disk_bytes: int = 512 * 1024 ** 2
    max_decoded_bytes: int = 1024 ** 3
    max_video_seconds: float = 90.0
    max_video_pixels: int = 3840 * 2160
    cpu_clip_limit: int = 6
    checkpoint_every: int = 5

    def __post_init__(self):
        for key, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise WorkflowError(f"Invalid budget: {key}")
        for key in ("download_workers", "queue_size", "max_download_bytes", "max_download_total_bytes", "min_free_disk_bytes",
                    "max_decoded_bytes", "max_video_pixels", "cpu_clip_limit", "checkpoint_every"):
            if type(getattr(self, key)) is not int:
                raise WorkflowError(f"Budget {key} must be an integer")
        if self.download_workers > 4 or self.queue_size > 8 or self.download_workers > self.queue_size:
            raise WorkflowError("Use 1-4 download workers, bounded by a queue of at most 8")


def resource_plan(report, *, pose_profile="balanced960", torch_threads=1, clips=None, mean_clip_bytes=3.4 * 1024 ** 2):
    profiles = {"balanced960": 960, "fast640": 640}
    if pose_profile not in profiles or type(torch_threads) is not int or not 1 <= torch_threads <= 4:
        raise WorkflowError("Choose explicit balanced960/fast640 and a Torch thread budget of 1-4")
    resources = report.get("resources", report)
    cuda = bool(resources["gpu"].get("available"))
    ram = resources["ram"].get("free_gb")
    if ram is None or not math.isfinite(float(ram)) or ram < 1:
        raise WorkflowError("At least 1 GiB of known available RAM is needed for the small mode")
    vram = float(resources["gpu"].get("free_gb", 0) or 0)
    if cuda and vram < 1:
        raise WorkflowError("CUDA exists but has less than 1 GiB free; release memory or choose CPU")
    cores = int(resources.get("cpu", {}).get("cores") or 1)
    parallel = max(1, min(4, cores - 1 if cores > 1 else 1)) if ram >= 3 else 1
    cpu_workers = max(1, min(8, cores - 1 if cores > 1 else 1))
    download_total = RunBudget.max_download_total_bytes
    if clips is not None:
        if type(clips) is not int or clips < 1:
            raise WorkflowError("The planned clip count must be a positive integer")
        download_total = max(download_total, int(clips * float(mean_clip_bytes) * 1.5))
    budget = RunBudget(download_workers=parallel, queue_size=parallel,
                       max_download_total_bytes=download_total, cpu_clip_limit=RunBudget.cpu_clip_limit,
                       max_decoded_bytes=int(min(6.0 if cuda else 3.0, float(ram) * .35) * 1024 ** 3))
    return {"device": "cuda" if cuda else "cpu", "half": cuda, "amp": cuda,
            "pose_batch": max(1, min(16, int(vram * 2))) if cuda else 2,
            "pose_imgsz": profiles[pose_profile], "pose_profile": pose_profile, "torch_threads": torch_threads,
            "train_batch": max(1, min(64, int(vram * 4))) if cuda else 4,
            "train_workers": 0, "decoded_queue": 1, "cpu_workers": cpu_workers, "cores": cores,
            "planned_clips": clips, "budget": asdict(budget),
            "notes": "Conservative starting budget, not a measured throughput or peak-RAM guarantee."}


def download_url(url, destination, *, max_bytes=512 * 1024 ** 2, allowed_hosts=("clips.fencingdatabase.com", "github.com", "objects.githubusercontent.com")):
    """Fetch a declared public asset to a new file, printing where it came from."""
    parsed = urlsplit(str(url))
    if parsed.scheme != "https" or parsed.hostname not in set(allowed_hosts):
        raise WorkflowError(f"Only approved public HTTPS hosts are fetched, not {parsed.hostname!r}")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return {"path": str(destination), "reused": True, "url": str(url), "bytes": destination.stat().st_size}
    part = destination.with_suffix(destination.suffix + ".part")
    part.unlink(missing_ok=True)
    request = urllib.request.Request(str(url), headers={"User-Agent": "FencinglyPortable/1.0"})
    size = 0
    with urllib.request.urlopen(request, timeout=120) as response, part.open("xb") as output:
        for block in iter(lambda: response.read(1024 * 1024), b""):
            size += len(block)
            if size > max_bytes:
                part.unlink(missing_ok=True)
                raise WorkflowError(f"Download exceeds the {max_bytes} byte budget: {url}")
            output.write(block)
        output.flush()
        os.fsync(output.fileno())
    part.replace(destination)
    return {"path": str(destination), "reused": False, "url": str(url), "bytes": size,
            "sha256": AB.sha256_file(destination)}


def eligible_population(source_json, *, weapon="foil", only_label_ok=True):
    """How many clips the sampler can actually choose from, before any percentage is applied."""
    from . import manifest as M
    frame = M.annotate_bouts(M.load_clips(source_json, weapon))
    frame = frame[frame["clip_id"].notna() & frame["tournament_id"].notna()]
    if only_label_ok:
        frame = frame[frame["label_ok"]]
    return int(len(frame))


def checkpoint_interval(clips):
    """Snapshot often enough to survive a disconnect, rarely enough not to drown Drive in ZIPs."""
    if type(clips) is not int or clips < 1:
        raise WorkflowError("The clip count must be a positive integer")
    return max(5, min(500, int(math.ceil(clips / 20.0))))


def training_shape(workspace, report, plan):
    """Derive epochs/patience/d_model/batch_size from the Store size and the detected runtime."""
    resources = report.get("resources", report)
    info = read_json(Path(workspace) / "store" / "store.json", max_bytes=1024 ** 2)
    samples = int(info.get("N") or 0)
    if samples < 1:
        raise WorkflowError("The Store reports no samples; rebuild it in notebook 01")
    cuda = bool(resources["gpu"].get("available"))
    vram = float(resources["gpu"].get("free_gb", 0) or 0)
    ram = float(resources["ram"].get("free_gb") or 0)
    if samples < 64:
        epochs, patience, d_model = 8, 3, 32
    elif samples < 512:
        epochs, patience, d_model = 24, 6, 48
    elif samples < 4096:
        epochs, patience, d_model = 40, 8, 64
    else:
        epochs, patience, d_model = 60, 10, 96
    if not cuda:
        epochs, patience, d_model = min(epochs, 2), min(patience, 2), min(d_model, 32)
    ceiling = plan.get("train_batch", 4)
    batch = max(1, min(ceiling, 64 if cuda else 4, max(1, samples // 8)))
    if ram < 4:
        batch = max(1, min(batch, 8))
    return {"samples": samples, "epochs": epochs, "patience": patience, "d_model": d_model,
            "batch_size": int(batch), "device": "cuda" if cuda else "cpu", "vram_free_gb": vram,
            "basis": "Store sample count and detected VRAM/RAM; conservative caps, not a tuned optimum."}


def runtime_verdict(report, *, clips, seconds_per_clip_cpu=10.0, seconds_per_clip_gpu=1.4):
    """Judge up front whether this runtime can finish `clips`, instead of failing per clip hours later."""
    resources = report.get("resources", report)
    cuda = bool(resources["gpu"].get("available"))
    cores = int(resources.get("cpu", {}).get("cores") or 1)
    ram = float(resources["ram"].get("free_gb") or 0)
    parallel = max(1, cores - 1 if cores > 1 else 1)
    per_clip = max(seconds_per_clip_gpu if cuda else seconds_per_clip_cpu * 2, seconds_per_clip_cpu / parallel)
    hours = clips * per_clip / 3600.0
    blocking, warnings = [], []
    if not cuda and clips > RunBudget.cpu_clip_limit:
        blocking.append("No CUDA device is visible. In Colab choose Runtime > Change runtime type > GPU. "
                        f"On CPU this run is capped at {RunBudget.cpu_clip_limit} clips, you asked for {clips}, "
                        f"and finishing them on CPU would take about {clips * seconds_per_clip_cpu * 2 / 3600.0:.1f} h.")
    if ram < 1:
        blocking.append(f"Only {ram:.1f} GiB of RAM is free; at least 1 GiB is required to plan a decoded window.")
    if not cuda and clips <= RunBudget.cpu_clip_limit:
        warnings.append(f"No GPU: running {clips} clips on CPU at roughly {seconds_per_clip_cpu * 2:.0f} s each. "
                        "Fine for a rehearsal, far too slow for the corpus.")
    if ram < 3:
        warnings.append(f"Only {ram:.1f} GiB of RAM is free; downloads and the decoded-window queue drop to 1.")
    if cuda and cores <= 2:
        warnings.append(f"Only {cores} vCPU visible. The pose stage runs on the GPU but the overlay/light scan, "
                        "decode, pan and duplicate detection are CPU-bound and will be the bottleneck.")
    if 1 <= ram < 8.8:
        warnings.append(f"{ram:.1f} GiB free RAM caps the decoded-window planner below the 3.1 GiB a 1920x1080@50 "
                        "window needs; the largest clips may be refused. A High-RAM runtime removes that limit.")
    return {"device": "cuda" if cuda else "cpu", "cores": cores, "ram_free_gb": ram, "clips": clips,
            "estimated_seconds_per_clip": round(per_clip, 2), "estimated_hours": round(hours, 2),
            "blocking": blocking, "warnings": warnings, "ok": not blocking,
            "basis": "Measured CPU stage totals on a 24-core desktop; the GPU term is extrapolated, not measured."}


def ensure_workspace(workspace, registry):
    workspace, registry = Path(workspace).absolute(), Path(registry).absolute()
    AB._no_links(workspace)
    AB._no_links(registry)
    if registry.resolve().is_relative_to(workspace.resolve()):
        raise WorkflowError("The GLOBAL registry must be outside the workspace and Store")
    workspace.mkdir(parents=True, exist_ok=True)
    for name in ("npz", "analysis", "checkpoints", "provenance", "training"):
        (workspace / name).mkdir(exist_ok=True)
    return workspace, registry


def _clip_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value):
        raise WorkflowError(f"Invalid clip identifier: {value!r}")
    AB.safe_relative(value)
    return value


def local_video_map(directories, *, recursive=False):
    result = {}
    for directory in directories:
        directory = AB._no_links(directory)
        if not directory.is_dir():
            raise WorkflowError(f"Local clips directory is missing: {directory}")
        paths = directory.rglob("*.mp4") if recursive else directory.glob("*.mp4")
        for path in sorted(paths):
            AB._no_links(path)
            key = _clip_id(path.stem)
            if key in result and result[key].resolve() != path.resolve():
                raise WorkflowError(f"Ambiguous local clip {key}: supply an explicit local_paths mapping after reviewing the duplicates")
            result[key] = path
    return result


def _round_robin(frame, limit, seed):
    groups = []
    for tournament, part in frame.groupby("tournament_id", sort=True):
        ids = sorted(part.index, key=lambda i: hashlib.sha256(f"{seed}|{frame.loc[i, 'clip_id']}".encode()).hexdigest())
        groups.append((hashlib.sha256(f"{seed}|{tournament}".encode()).hexdigest(), deque(ids)))
    groups.sort(key=lambda pair: pair[0])
    chosen = []
    while len(chosen) < min(limit, len(frame)):
        for _, group in groups:
            if group and len(chosen) < limit:
                chosen.append(group.popleft())
    return frame.loc[chosen].reset_index(drop=True)


def _digest_order(seed, values):
    return sorted(values, key=lambda value: hashlib.sha256(f"{seed}|{value}".encode("utf-8")).hexdigest())


def stratified_percent_sample(frame, percent, *, seed=7, stratum="tournament_id", spread="bout_id"):
    """Deterministic proportional sample of `percent` of `frame`, stratified by tournament.

    Why proportional-by-tournament: splits are frozen per tournament, so keeping each
    tournament's share of the sample equal to its share of the corpus keeps the
    train/val/test proportions of a 1% rehearsal the same as the 100% run. Inside a
    tournament the pick round-robins over bouts (ordered by SHA-256 of "seed|key"), so
    one long bout cannot dominate and fencer coverage stays broad. Largest-remainder
    allocation makes the per-stratum counts sum exactly to the requested total.
    Same seed and same source frame always yield the same clip set; a larger percent is
    a superset of a smaller one only within each bout's ordering, not globally.
    """
    import pandas as pd
    if isinstance(percent, bool) or not isinstance(percent, (int, float)) or not math.isfinite(float(percent)):
        raise WorkflowError("The percentage must be a finite number")
    percent = float(percent)
    if not 0 < percent <= 100:
        raise WorkflowError("Choose a percentage greater than 0 and at most 100")
    if stratum not in frame.columns:
        raise WorkflowError(f"Cannot stratify without the {stratum} column")
    total = len(frame)
    if not total:
        raise WorkflowError("No eligible clips to sample from")
    wanted = max(1, min(total, int(math.ceil(total * percent / 100.0))))
    if percent == 100:
        wanted = total
    groups = {key: part for key, part in frame.groupby(frame[stratum].astype(str), sort=True)}
    exact = {key: len(part) * wanted / total for key, part in groups.items()}
    counts = {key: min(len(groups[key]), int(math.floor(value))) for key, value in exact.items()}
    remaining = wanted - sum(counts.values())
    order = sorted(exact, key=lambda key: (-(exact[key] - math.floor(exact[key])),
                                           hashlib.sha256(f"{seed}|{key}".encode("utf-8")).hexdigest()))
    cursor = 0
    while remaining > 0 and cursor < len(order) * 4:
        key = order[cursor % len(order)]
        if counts[key] < len(groups[key]):
            counts[key] += 1
            remaining -= 1
        cursor += 1
    chosen = []
    for key in sorted(groups):
        part, take = groups[key], counts[key]
        if not take:
            continue
        if spread in part.columns:
            buckets = {name: deque(_digest_order(seed, sub.index.tolist()))
                       for name, sub in part.groupby(part[spread].astype(str), sort=True)}
            queue = [buckets[name] for name in _digest_order(seed, list(buckets))]
        else:
            queue = [deque(_digest_order(seed, part.index.tolist()))]
        picked = []
        while len(picked) < take:
            progressed = False
            for bucket in queue:
                if bucket and len(picked) < take:
                    picked.append(bucket.popleft())
                    progressed = True
            if not progressed:
                break
        chosen.extend(picked)
    result = frame.loc[chosen].reset_index(drop=True)
    diagnostics = {"requested_percent": percent, "population": total, "selected": len(result),
                   "achieved_percent": round(100.0 * len(result) / total, 4), "seed": seed,
                   "stratum": stratum, "spread": spread,
                   "strata_in_population": int(frame[stratum].nunique()),
                   "strata_in_sample": int(result[stratum].nunique()) if len(result) else 0,
                   "method": "proportional_largest_remainder_by_tournament_then_round_robin_by_bout"}
    return result, diagnostics


def contextualize_data_manifest(frame):
    """Seal the COMPLETE weapon manifest's reporting context before selection.

    Uses the same core calls as Store.manifest/contextual_manifest, not a
    clip-local format guess. Canonical CSV fields must be a fixed point for both
    web consumers (profile contextualizes again; motion overlays master/index).
    Reanchoring explicit format provenance to the new CSV's bout_format is
    recorded separately. Losing conflicting/weak evidence is never allowed.
    """
    from . import bout_formats as BF, fencer_stats as FS
    from .psychology import reporting_manifest, scope_frame
    data = reporting_manifest(frame)
    original = FS.bouts_table(data).set_index("bout_id")
    out = data.copy()
    for column in ("bout_format", "statistics_scope", "format_source"):
        out[column] = out.bout_id.map(original[column]).fillna("unknown")
    out = scope_frame(out)
    repeated = FS.bouts_table(reporting_manifest(out)).set_index("bout_id")
    fields = [column for column in BF.FORMAT_COLUMNS if column != "format_source"]
    before = _json_safe(original[fields].sort_index().to_dict("index"))
    after = _json_safe(repeated[fields].sort_index().to_dict("index"))
    if before != after:
        raise WorkflowError("Full-manifest context is not stable when persisted (conflicting/weak evidence would change); "
                            "source and historical workspaces are unchanged. Resolve the source explicitly, not the cache binding")
    first_source = original.format_source
    next_source = repeated.format_source.reindex(original.index)
    changed = first_source.ne(next_source)
    explicit_reanchor = first_source.str.startswith("metadata:") & next_source.eq("metadata:bout_format")
    if (changed & ~explicit_reanchor).any():
        raise WorkflowError("Full-manifest format provenance is not stable; no inference may be promoted to explicit metadata")
    out["analysis_context_format_basis"] = out["format_source"]
    out["analysis_context_input_format_source"] = data["format_source"] if "format_source" in data else None
    out["format_source"] = out.bout_id.map(next_source).fillna("unknown")
    out["analysis_context_version"] = MANIFEST_CONTEXT_VERSION
    keys = ["clip_id", "bout_id", "weapon", "gender", "bout_format", "statistics_scope", "format_source",
            "analysis_context_format_basis", "analysis_context_input_format_source"]
    binding = _json_safe(out[keys].sort_values("clip_id").to_dict("records"))
    context = {"version": MANIFEST_CONTEXT_VERSION, "scope": "complete_weapon_manifest_before_selection",
               "rows": len(out), "bouts": len(original), "explicit_source_reanchors": int(changed.sum()),
               "semantic_context_sha256": hashlib.sha256(AB._canonical(binding)).hexdigest(),
               "method": "psychology.reporting_manifest + fencer_stats.bouts_table + psychology.scope_frame",
               "stable_csv_context": True, "independent_metadata_validation": False}
    return out, context


def prepare_data_manifest(source_json, workspace, split_registry, *, weapon="foil", max_clips=4, clip_ids=None,
                          local_paths=None, download_missing=False, previous_manifest=None, allow_new_registry=False,
                          only_label_ok=True, seed=7, percent=None):
    import pandas as pd
    from . import manifest as M, dataset_update as DU, split_contract as SC
    from .psychology import reporting_manifest
    if weapon not in ("foil", "epee", "sabre"):
        raise WorkflowError("Select one explicit weapon")
    if percent is None and (type(max_clips) is not int or max_clips < 1):
        raise WorkflowError("Select a positive clip limit, or pass an explicit percent")
    if percent is not None and clip_ids is not None:
        raise WorkflowError("Choose either an explicit clip list or a percentage, not both")
    if any(type(value) is not bool for value in (download_missing, allow_new_registry, only_label_ok)):
        raise WorkflowError("Use explicit boolean switches")
    work, registry = ensure_workspace(workspace, split_registry)
    if not registry.is_file() and not allow_new_registry:
        raise WorkflowError("Missing GLOBAL registry: supply its historical file, or explicitly approve a new registry for genuinely new data")
    records = read_json(source_json, max_bytes=128 * 1024 ** 2)
    if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
        raise WorkflowError("The source JSON must be a list of clip metadata objects")
    frame = M.annotate_bouts(reporting_manifest(M.load_clips(records, weapon)))
    missing_identity = frame["clip_id"].isna() | frame["tournament_id"].isna() | frame["tournament_id"].astype(str).str.strip().eq("")
    excluded_identity = int(missing_identity.sum())
    frame = frame[~missing_identity].reset_index(drop=True)
    for value in frame["clip_id"]:
        _clip_id(value)
    if frame["clip_id"].duplicated().any():
        raise WorkflowError("Duplicate clip IDs in source; resolve provenance rather than taking the first row")
    manifest_path = work / f"manifest_{weapon}.csv"
    source_digest = AB.sha256_file(source_json)
    previous_provenance = None
    if manifest_path.exists():
        previous_provenance = read_json(work / "source_provenance.json")
        if (previous_provenance.get("source_json_sha256") != source_digest or previous_provenance.get("weapon") != weapon
                or previous_provenance.get("manifest_sha256") != AB.sha256_file(manifest_path)):
            raise WorkflowError("Existing manifest/source binding differs: choose a NEW workspace; existing data are unchanged")
        if previous_provenance.get("analysis_context", {}).get("version") != MANIFEST_CONTEXT_VERSION:
            raise WorkflowError("Existing manifest uses a different/unversioned reporting context: choose a NEW workspace; history is never migrated in place")
    frame, analysis_context = contextualize_data_manifest(frame)
    if previous_provenance is not None and previous_provenance.get("analysis_context") != analysis_context:
        raise WorkflowError("Full-manifest reporting context changed: choose a NEW workspace; existing data are unchanged")
    previous = previous_manifest if previous_manifest is not None else (manifest_path if manifest_path.exists() else None)
    assigned = DU.prepare_manifest(frame, weapon=weapon, split_registry=registry, previous=previous, write=False)
    local = {_clip_id(str(key)): Path(path) for key, path in (local_paths or {}).items()}
    candidates = assigned.copy()
    if only_label_ok:
        candidates = candidates[candidates["label_ok"].astype(str).str.lower().eq("true")]
    if not download_missing:
        present = set(key for key, path in local.items() if path.is_file())
        present.update(path.stem for path in (work / "npz").glob("*.npz"))
        candidates = candidates[candidates["clip_id"].isin(present)]
    if clip_ids is not None:
        requested = [_clip_id(value) for value in clip_ids]
        if len(set(requested)) != len(requested) or len(requested) > max_clips:
            raise WorkflowError("Explicit clip selection must be unique and fit max_clips")
        missing = set(requested) - set(candidates["clip_id"])
        if missing:
            raise WorkflowError(f"Explicit clips absent/ineligible/unavailable: {sorted(missing)}")
        selected = candidates.set_index("clip_id").loc[requested].reset_index()
        sampling = {"method": "explicit_ids", "selected": len(selected)}
    elif percent is not None:
        selected, sampling = stratified_percent_sample(candidates, percent, seed=seed)
    else:
        selected = _round_robin(candidates, max_clips, seed)
        sampling = {"method": "seeded_round_robin_tournaments", "selected": len(selected)}
    if selected.empty:
        raise WorkflowError("No locally available eligible clips. Configure local_paths or explicitly enable authorized downloads")
    selected_ids = selected["clip_id"].tolist()
    assigned = DU.prepare_manifest(frame, weapon=weapon, split_registry=registry, previous=previous)
    selected = assigned.set_index("clip_id").loc[selected_ids].reset_index()
    if not manifest_path.exists():
        with manifest_path.open("xb") as output:
            output.write(assigned.to_csv(index=False).encode("utf-8"))
    selection = {"workflow_version": WORKFLOW_VERSION, "weapon": weapon, "clip_ids": selected["clip_id"].tolist(),
                 "analysis_context": analysis_context,
                 "source_json_sha256": source_digest, "source_records": len(records), "manifest_sha256": AB.sha256_file(manifest_path),
                 "weapon_records": len(assigned), "excluded_missing_identity": excluded_identity,
                 "locally_mapped_files": sum(path.is_file() for path in local.values()), "selected": len(selected),
                 "split_registry": SC.registry_snapshot(registry), "independence": "not_established",
                 "selection_method": sampling["method"], "sampling": sampling, "requested_percent": percent,
                 "download_missing": download_missing, "only_label_ok": only_label_ok}
    write_json(work / "selection_manifest.json", selection, overwrite=True)
    write_json(work / "source_provenance.json", {key: value for key, value in selection.items() if key != "split_registry"}, overwrite=True)
    return selected, selection


def validate_current_npz(path, *, expected_clip_id=None, expected_config=None):
    import numpy as np
    from . import pipeline as PL, sample_time as ST
    path = Path(path)
    AB._no_links(path)
    if not path.is_file() or not 0 < path.stat().st_size <= 128 * 1024 ** 2:
        raise WorkflowError("Missing or excessive NPZ")
    with path.open("rb") as stream:
        AB._validate_nested(stream, "npz", AB.BundleLimits(max_nested_bytes=128 * 1024 ** 2))
    with np.load(path, allow_pickle=False) as data:
        required = {"poses", "boxes", "source", "lights", "pan", "dup", "time_s", "light_observed", "meta_json"}
        if not required <= set(data.files):
            raise WorkflowError("Legacy/incomplete NPZ: current temporal evidence is required; re-extract to a new version")
        meta = AB.strict_json(str(data["meta_json"].item()))
        if not isinstance(meta, dict) or meta.get("pipeline_version") != PL.PIPELINE_VERSION or meta.get("temporal_version") != ST.TEMPORAL_VERSION:
            raise WorkflowError("NPZ pipeline/temporal version mismatch")
        if expected_config is not None and meta.get("pipeline_config") != expected_config:
            raise WorkflowError("NPZ extraction configuration mismatch")
        clip_id = _clip_id(str(meta.get("clip_id", "")))
        if expected_clip_id is not None and clip_id != expected_clip_id or path.stem != clip_id:
            raise WorkflowError("NPZ clip identity mismatch")
        times = np.asarray(data["time_s"])
        n = len(times)
        if not 1 <= n <= 12000 or times.shape != (n,) or not np.isfinite(times).all() or n > 1 and not (np.diff(times) > 0).all():
            raise WorkflowError("Invalid NPZ physical time axis")
        shapes = {"poses": (n, 2, 17, 3), "boxes": (n, 2, 4), "source": (n, 2), "lights": (n, 4),
                  "pan": (n,), "dup": (n,), "light_observed": (n, 4)}
        if "audio" in data.files:
            from .audio import N_AUDIO_FEATS
            shapes["audio"] = (n, N_AUDIO_FEATS)
        for name, shape in shapes.items():
            if data[name].shape != shape:
                raise WorkflowError(f"NPZ shape mismatch: {name}")
        for name in data.files:
            if data[name].dtype.hasobject:
                raise WorkflowError("Object arrays are forbidden")
    return {"path": str(path), "size": path.stat().st_size, "sha256": AB.sha256_file(path), "meta": meta,
            "n_frames": n, "status": "current_structurally_valid", "accuracy_validated": False}


class ClipLedger:
    def __init__(self, workspace, *, config=None):
        self.root = Path(workspace).resolve()
        self.directory = self.root / "checkpoints" / "clips"
        AB._no_links(self.directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.config = config

    def path(self, clip_id):
        return self.directory / (_clip_id(clip_id) + ".json")

    def verified(self, clip_id, *, input_path=None):
        path = self.path(clip_id)
        if not path.is_file():
            return None
        record = read_json(path)
        if record.get("schema") != "fencingly.clip_checkpoint.v1" or record.get("clip_id") != clip_id or record.get("state") != "validated":
            raise WorkflowError("Invalid checkpoint state/identity")
        unsigned = {key: value for key, value in record.items() if key != "checkpoint_sha256"}
        if hashlib.sha256(AB._canonical(unsigned)).hexdigest() != record.get("checkpoint_sha256"):
            raise WorkflowError("Checkpoint checksum mismatch")
        data = validate_current_npz(self.root / "npz" / f"{clip_id}.npz", expected_clip_id=clip_id, expected_config=self.config)
        if data["sha256"] != record.get("npz_sha256"):
            raise WorkflowError("Checkpoint NPZ checksum mismatch")
        for item in record.get("evidence", []):
            relative = AB.safe_relative(item["path"])
            if not relative.startswith("analysis/"):
                raise WorkflowError("Checkpoint evidence outside analysis/")
            evidence = self.root.joinpath(*relative.split("/"))
            AB._no_links(evidence)
            if AB.sha256_file(evidence) != item["sha256"]:
                raise WorkflowError("Checkpoint evidence checksum mismatch")
        if input_path is not None and Path(input_path).is_file() and record.get("video_sha256") != AB.sha256_file(input_path):
            raise WorkflowError("Source video changed; do not reuse this extraction")
        return record

    def commit(self, clip_id, row, *, input_sha256, run_id, evidence=()):
        data = validate_current_npz(self.root / "npz" / f"{clip_id}.npz", expected_clip_id=clip_id, expected_config=self.config)
        if row.get("status") not in ("ok", "cached"):
            raise WorkflowError("A failed clip cannot be checkpointed as validated")
        artifacts = []
        for path in evidence:
            path = Path(path).resolve()
            if not path.is_relative_to(self.root / "analysis"):
                raise WorkflowError("Evidence must be in this workspace's analysis directory")
            artifacts.append({"path": path.relative_to(self.root).as_posix(), "sha256": AB.sha256_file(path)})
        record = {"schema": "fencingly.clip_checkpoint.v1", "state": "validated", "clip_id": clip_id,
                  "npz_sha256": data["sha256"], "video_sha256": input_sha256, "run_id": run_id,
                  "validated_at": datetime.now(timezone.utc).isoformat(), "row": _json_safe(row), "evidence": artifacts}
        record["checkpoint_sha256"] = hashlib.sha256(AB._canonical(record)).hexdigest()
        if self.path(clip_id).exists():
            raise WorkflowError("An existing checkpoint is immutable; verify/reuse it or choose a new workspace")
        write_json(self.path(clip_id), record)
        return self.verified(clip_id)


def probe_video(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise WorkflowError("Video cannot be opened")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if not math.isfinite(fps) or fps <= 0 or frames <= 0 or width <= 0 or height <= 0:
        raise WorkflowError("Missing video dimensions/cadence; cannot budget decoding safely")
    return {"fps": fps, "frames": frames, "width": width, "height": height, "duration_s": frames / fps}


def decoded_window_frames(probe, *, pre_s=4.0, post_s=.3):
    return int(min(probe["frames"], math.ceil((pre_s + post_s + 1.0) * probe["fps"])))


def check_decode_budget(probe, budget, *, pre_s=4.0, post_s=.3):
    values = [probe.get(key) for key in ("fps", "frames", "width", "height", "duration_s")]
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0 for value in values):
        raise WorkflowError("Invalid video probe")
    if probe["duration_s"] > budget.max_video_seconds or probe["width"] * probe["height"] > budget.max_video_pixels:
        raise WorkflowError("Video duration/resolution exceeds approved budget")
    frames = decoded_window_frames(probe, pre_s=pre_s, post_s=post_s)
    estimated = int(frames * probe["width"] * probe["height"] * 3 * DECODE_COPY_FACTOR)
    if estimated > budget.max_decoded_bytes:
        raise WorkflowError(f"Decoded-window planning budget exceeded: {estimated} > {budget.max_decoded_bytes}; no pixels were resized or interpolated")
    return estimated


def _enforce_torch_threads(diagnostics, phase):
    import torch
    requested = diagnostics["requested"]
    observed = torch.get_num_threads()
    if observed != requested:
        torch.set_num_threads(requested)
    effective = torch.get_num_threads()
    event = {"phase": phase, "observed": observed, "effective_after": effective, "corrected": observed != requested}
    diagnostics["checks"] += 1
    diagnostics["drift_events"] += int(observed != requested)
    diagnostics["max_observed"] = max(diagnostics["max_observed"], observed)
    diagnostics["last"] = event
    diagnostics.setdefault(phase, event)
    if effective != requested:
        raise WorkflowError("The requested Torch thread budget could not be restored")
    return event


class _ThreadBudgetPredictor:
    def __init__(self, model, diagnostics):
        self._model = model
        self._diagnostics = diagnostics

    def __getattr__(self, name):
        return getattr(self._model, name)

    def predict(self, *args, **kwargs):
        _enforce_torch_threads(self._diagnostics, "before_predict")
        try:
            return self._model.predict(*args, **kwargs)
        finally:
            _enforce_torch_threads(self._diagnostics, "after_predict")


def create_extractor(weights, plan):
    path = Path(weights)
    if not path.is_file():
        raise WorkflowError("Supply an existing authorized YOLO pose weight file; automatic weight download is disabled")
    from . import pose as P
    import torch
    device = plan["device"]
    cuda = str(device).startswith("cuda")
    if cuda and not torch.cuda.is_available():
        raise WorkflowError("CUDA plan no longer matches this runtime")
    if device != "cpu" and not cuda:
        raise WorkflowError("This recipe supports CPU or CUDA, not an implicit accelerator fallback")
    requested = plan.get("torch_threads", 1)
    if type(requested) is not int or not 1 <= requested <= 4 or plan["pose_imgsz"] not in (640, 960):
        raise WorkflowError("Explicit 640/960 pose size and bounded thread budget required")
    diagnostics = {"requested": requested, "checks": 0, "drift_events": 0, "max_observed": 0,
                   "continuously_verified_inside_library": False,
                   "scope": "Boundary observations/corrections, not proof that library internals never changed threads"}
    _enforce_torch_threads(diagnostics, "before_initialization")
    try:
        extractor = P.PoseExtractor(str(path), imgsz=int(plan["pose_imgsz"]), batch=int(plan["pose_batch"]),
                                    device=device, half=cuda, fallback=None)
    finally:
        _enforce_torch_threads(diagnostics, "after_initialization")
    extractor.model = _ThreadBudgetPredictor(extractor.model, diagnostics)
    extractor.thread_budget_diagnostics = diagnostics
    extractor.pose_profile = plan.get("pose_profile", "balanced960" if plan["pose_imgsz"] == 960 else "fast640")
    return extractor


class NativeProcessor:
    def __init__(self, extractor, *, pre_s=4.0, post_s=.3, use_clock=True, audio=True, qc=True, web_moments=True, measurements=True):
        if any(type(value) is not bool for value in (use_clock, audio, qc, web_moments, measurements)):
            raise WorkflowError("Native extraction options require explicit booleans")
        self.extractor = extractor
        self.pre_s, self.post_s, self.use_clock = pre_s, post_s, use_clock
        self.audio, self.qc, self.web_moments, self.measurements = audio, qc, web_moments, measurements
        self._measurement_producer = None
        self._motion_producer = None
        from .pipeline import pipeline_config
        self.config = pipeline_config(pre_s, post_s, use_clock)
        self.device = str(extractor.device)

    def __call__(self, path, workspace, input_row, budget):
        from . import pipeline as PL, resources as RS
        path, work = Path(path), Path(workspace)
        estimated = check_decode_budget(probe_video(path), budget, pre_s=self.pre_s, post_s=self.post_s)
        wav = work / "_audio_tmp" if self.audio else None
        if wav is not None:
            wav.mkdir(exist_ok=True)
        started = time.time()
        prep = PL.stage_prepare(path, self.pre_s, self.post_s, wav, self.use_clock)
        if prep["status"] != "prepared":
            return {"clip_id": path.stem, "status": prep["status"], "error": prep.get("error")}, []
        def gpu(batch):
            self.extractor.batch = batch
            return PL.stage_gpu(prep, self.extractor)
        if self.device.startswith("cuda"):
            out, batch = RS.auto_batch(gpu, start=self.extractor.batch)
        else:
            out, batch = gpu(self.extractor.batch), self.extractor.batch
        row = PL.stage_save(path, prep, out, work / "npz" / f"{path.stem}.npz", started)
        del prep, out
        gc.collect()
        evidence = []
        if row["status"] not in ("ok", "cached"):
            return row, evidence
        row.update(decoded_budget_estimate=estimated, pose_batch_used=batch,
                   pose_profile=getattr(self.extractor, "pose_profile", None), pose_imgsz=getattr(self.extractor, "imgsz", None),
                   thread_budget=_json_safe(getattr(self.extractor, "thread_budget_diagnostics", None)))
        combined = {**input_row, **row}
        if self.qc:
            from . import clip_quality as CQ
            quality = CQ.assess_clip(path, combined, npz_path=work / "npz" / f"{path.stem}.npz")
            row.update(qc_blocking=quality["blocking"], qc_score=quality["score"], qc_valid=quality["valid"])
            target = work / "analysis" / "qc" / f"{path.stem}.json"
            write_json(target, quality)
            evidence.append(target)
        if self.web_moments or self.measurements:
            from . import dataset as D, measurement_artifacts as MA
            npz_path = work / "npz" / f"{path.stem}.npz"
            raw = D.load_sample(npz_path)
            bound_row = MA.canonical_row(combined, clip_id=path.stem)
            row.update({key: value for key, value in bound_row.items() if key in combined or key == "clip_id"})
            if self.measurements:
                if self._measurement_producer is None:
                    self._measurement_producer = MA.measurement_producer()
                receipt = MA.export_measurements(raw, combined, work, npz_path=npz_path, producer=self._measurement_producer)
                evidence.append(Path(receipt["path"]))
            if self.web_moments:
                if self._motion_producer is None:
                    self._motion_producer = MA.motion_producer()
                receipt = MA.export_cached_motion(raw, combined, work, npz_path=npz_path, producer=self._motion_producer)
                evidence.append(Path(receipt["path"]))
        row["deletion_artifacts_complete"] = bool(self.qc and self.web_moments and self.measurements and len(evidence) == 3)
        return row, evidence


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise WorkflowError("Download redirect refused; verify and explicitly approve the final source host")


def download_mp4(url, destination, budget, *, allowed_hosts=("clips.fencingdatabase.com",)):
    parsed = urlsplit(str(url))
    try:
        allowed = (parsed.scheme == "https" and parsed.hostname in set(allowed_hosts) and parsed.port in (None, 443)
                   and not parsed.username and not parsed.password and not parsed.fragment)
    except ValueError:
        allowed = False
    if not allowed:
        raise WorkflowError("Only explicitly approved public HTTPS clip hosts are accepted")
    destination = AB._no_links(destination)
    if destination.exists():
        raise FileExistsError(destination)
    part = destination.with_suffix(".mp4.part")
    request = urllib.request.Request(str(url), headers={"User-Agent": "FencinglyPortable/1.0", "Referer": "https://fencingdatabase.com/", "Accept": "video/mp4"})
    opener = urllib.request.build_opener(_NoRedirect())
    with opener.open(request, timeout=30) as response, part.open("xb") as output:
        if getattr(response, "status", 200) != 200:
            raise WorkflowError("Download HTTP status is not 200")
        declared = response.headers.get("Content-Length")
        if declared is not None and (not declared.isdigit() or int(declared) > budget.max_download_bytes):
            raise WorkflowError("Download content length exceeds approved budget")
        size = 0
        for block in iter(lambda: response.read(1024 * 1024), b""):
            size += len(block)
            if size > budget.max_download_bytes or shutil.disk_usage(destination.parent).free < budget.min_free_disk_bytes + len(block):
                raise WorkflowError("Download byte/disk budget exhausted; partial file retained")
            output.write(block)
        output.flush()
        os.fsync(output.fileno())
    if size < 12 or declared is not None and size != int(declared):
        raise WorkflowError("Truncated/empty download; original/partial files retained")
    with part.open("rb") as stream:
        header = stream.read(64)
    if b"ftyp" not in header:
        raise WorkflowError("Downloaded content is not an MP4 header; retained for explicit review")
    AB._publish_new(part, destination)
    part.unlink()
    return destination


def delete_owned_download(path, *, owned_downloads, run_id, ledger, clip_id):
    path = Path(path).absolute()
    receipt = owned_downloads.get(str(path))
    if not receipt or receipt.get("run_id") != run_id or receipt.get("clip_id") != clip_id:
        return False
    AB._no_links(path)
    root = Path(receipt["run_download_root"]).resolve()
    if path.suffix.lower() != ".mp4" or not path.resolve().is_relative_to(root) or not path.is_file():
        return False
    checkpoint = ledger.verified(clip_id, input_path=path)
    if (checkpoint is None or checkpoint["run_id"] != run_id or checkpoint["row"].get("status") != "ok"
            or checkpoint["row"].get("deletion_artifacts_complete") is not True
            or AB.sha256_file(path) != receipt["sha256"]):
        return False
    required = {f"analysis/{folder}/{clip_id}.json" for folder in ("qc", "moments", "measurements")}
    if not required <= {item["path"] for item in checkpoint.get("evidence", [])}:
        return False
    path.unlink()
    owned_downloads.pop(str(path), None)
    return True


def _append_index(work, row):
    path = work / "index.jsonl"
    AB._no_links(path)
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(_json_safe(row), ensure_ascii=False, allow_nan=False) + "\n")
        output.flush()
        os.fsync(output.fileno())


def run_data(selected, workspace, processor, *, local_paths=None, download_missing=False, delete_downloads=False,
             budget=None, allowed_hosts=("clips.fencingdatabase.com",), on_checkpoint=None, download_fn=None):
    if type(download_missing) is not bool or type(delete_downloads) is not bool:
        raise WorkflowError("Download/deletion switches must be booleans")
    budget = budget or RunBudget()
    work = AB._no_links(workspace).resolve()
    if not work.is_dir():
        raise WorkflowError("Workspace must already exist")
    rows = selected.to_dict("records") if hasattr(selected, "to_dict") else list(selected)
    ids = [_clip_id(row["clip_id"]) for row in rows]
    if len(set(ids)) != len(ids):
        raise WorkflowError("Duplicate selected clip IDs")
    if not str(getattr(processor, "device", "cpu")).startswith("cuda") and len(rows) > budget.cpu_clip_limit:
        raise WorkflowError(
            f"No GPU detected, so this run is capped at {budget.cpu_clip_limit} clips and you asked for {len(rows)}. "
            "In Colab choose Runtime > Change runtime type > GPU and re-run this cell. "
            "Measured CPU cost is about 30 s per clip, so a full-corpus CPU run is not viable. "
            "To force a CPU run anyway, pass an explicit RunBudget(cpu_clip_limit=...).")
    for name in ("npz", "analysis", "checkpoints"):
        (work / name).mkdir(exist_ok=True)
    ledger = ClipLedger(work, config=getattr(processor, "config", None))
    run_id = uuid4().hex
    run_root = work / "_downloads" / run_id
    local = {_clip_id(str(key)): Path(path).absolute() for key, path in (local_paths or {}).items()}
    owned, result, pending = {}, [], []
    for row in rows:
        clip_id = row["clip_id"]
        source = local.get(clip_id)
        if source is not None:
            AB._no_links(source)
            if source.stem != clip_id or source.suffix.lower() != ".mp4":
                raise WorkflowError("Local video name must agree with clip_id; local originals are never renamed")
        checkpoint = ledger.verified(clip_id, input_path=source)
        if checkpoint is not None:
            result.append({**checkpoint["row"], "resumed": True})
        elif (work / "npz" / f"{clip_id}.npz").exists():
            raise WorkflowError(f"{clip_id}: NPZ exists without a validated checkpoint; inspect/recover explicitly or use a NEW workspace")
        else:
            pending.append(row)
    lock = threading.Lock()
    downloaded_total = 0
    downloader = download_fn or (lambda url, destination, b: download_mp4(url, destination, b, allowed_hosts=allowed_hosts))

    def obtain(row):
        nonlocal downloaded_total
        source = local.get(row["clip_id"])
        if source is not None and source.is_file():
            return source
        if not download_missing:
            raise WorkflowError("Missing local MP4 and downloads disabled")
        with lock:
            if downloaded_total + budget.max_download_bytes > budget.max_download_total_bytes:
                raise WorkflowError("Per-run download budget exhausted")
            downloaded_total += budget.max_download_bytes
        run_root.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(work).free < budget.min_free_disk_bytes + budget.queue_size * budget.max_download_bytes:
            raise WorkflowError("Insufficient free disk before queuing download")
        target = run_root / f"{row['clip_id']}.mp4"
        if target.exists():
            raise WorkflowError("Download target unexpectedly preexists; it is not owned by this transfer")
        output = Path(downloader(row.get("download_url"), target, budget)).absolute()
        if output != target.absolute() or not output.is_file() or output.stat().st_size > budget.max_download_bytes:
            raise WorkflowError("Downloader did not create the prescribed bounded new file")
        AB._no_links(output)
        with lock:
            downloaded_total -= budget.max_download_bytes - output.stat().st_size
            owned[str(output)] = {"run_id": run_id, "clip_id": row["clip_id"], "run_download_root": str(run_root),
                                  "sha256": AB.sha256_file(output)}
        return output

    write_json(work / "checkpoints" / f"run_{run_id}.json", {"state": "started", "run_id": run_id, "selected": ids,
               "budget": asdict(budget), "download_missing": download_missing, "delete_downloads": delete_downloads})
    futures = deque()
    iterator = iter(pending)
    completed = 0
    cleanup_pending = []

    def clean_validated_downloads():
        for source, clip_id, combined in cleanup_pending:
            combined["temporary_download_deleted"] = delete_owned_download(source, owned_downloads=owned,
                                                       run_id=run_id, ledger=ledger, clip_id=clip_id)
        cleanup_pending.clear()

    with ThreadPoolExecutor(max_workers=budget.download_workers, thread_name_prefix="clip-download") as pool:
        def submit():
            row = next(iterator, None)
            if row is not None:
                futures.append((row, pool.submit(obtain, row)))
        for _ in range(min(budget.queue_size, len(pending))):
            submit()
        while futures:
            original, future = futures.popleft()
            source = None
            try:
                source = future.result()
                if shutil.disk_usage(work).free < budget.min_free_disk_bytes:
                    raise WorkflowError("Disk reserve reached before extraction")
                input_hash = AB.sha256_file(source)
                process_row, evidence = processor(source, work, original, budget)
                if process_row.get("clip_id") != original["clip_id"]:
                    raise WorkflowError("Processor returned a different clip ID")
            except Exception as exc:
                process_row, evidence = {"clip_id": original["clip_id"], "status": "error", "error": repr(exc)}, []
            combined = {**process_row, **{key: value for key, value in original.items() if key in
                       ("tournament_id", "weapon", "bout_id", "split", "label_ok", "y", "touch", "fotl_name", "fotr_name", "duplicate_group_id")}}
            if process_row.get("status") in ("ok", "cached"):
                combined["video_sha256"] = input_hash
                combined["input_npz_sha256"] = validate_current_npz(work / "npz" / f"{original['clip_id']}.npz",
                                                                  expected_clip_id=original["clip_id"], expected_config=ledger.config)["sha256"]
                _append_index(work, combined)
                ledger.commit(original["clip_id"], combined, input_sha256=input_hash, run_id=run_id, evidence=evidence)
                if delete_downloads:
                    cleanup_pending.append((source, original["clip_id"], combined))
            else:
                _append_index(work, combined)
            result.append(combined)
            completed += 1
            write_json(work / "checkpoints" / f"run_{run_id}_status.json", {"state": "running", "completed": completed,
                       "last_clip_id": combined["clip_id"], "last_status": combined["status"], "run_id": run_id}, overwrite=True)
            if on_checkpoint is not None and completed % budget.checkpoint_every == 0:
                on_checkpoint(work, run_id, completed)
                clean_validated_downloads()
            elif on_checkpoint is None:
                clean_validated_downloads()
            submit()
    failures = [row for row in result if row.get("status") not in ("ok", "cached")]
    reasons = {}
    for row in failures:
        text = str(row.get("error") or row.get("status") or "unknown")
        key = ("decoded_window_planning_budget" if "planning budget exceeded" in text else
               "video_duration_or_resolution" if "duration/resolution" in text else
               "download_budget_exhausted" if "download budget exhausted" in text else
               "no_lights_detected" if "no_lights" in text else
               "pose_failed" if "pose_fail" in text else str(row.get("status") or "error"))
        entry = reasons.setdefault(key, {"n": 0, "clip_ids": [], "example": text[:200]})
        entry["n"] += 1
        if len(entry["clip_ids"]) < 20:
            entry["clip_ids"].append(row.get("clip_id"))
    report = {"run_id": run_id, "state": "completed", "processed": completed, "resumed": len(rows) - len(pending),
              "n_ok": sum(row.get("status") in ("ok", "cached") for row in result),
              "n_failed": len(failures), "failure_reasons": reasons, "rows": result,
              "download_bytes_reserved_or_written": downloaded_total, "one_gpu_consumer": True}
    if failures:
        summary = ", ".join(f"{key}={value['n']}" for key, value in sorted(reasons.items()))
        report["failure_summary"] = (
            f"{len(failures)} of {len(rows)} clips did not produce evidence ({summary}). "
            "These are recorded, not hidden: read run_report['failure_reasons'] before using this corpus. "
            "A resolution-correlated failure count means the selection is biased by resolution.")
        print("ATTENTION:", report["failure_summary"], flush=True)
    write_json(work / "checkpoints" / f"run_{run_id}_status.json", report, overwrite=True)
    if on_checkpoint is not None:
        on_checkpoint(work, run_id, completed)
    clean_validated_downloads()
    write_json(work / "checkpoints" / f"run_{run_id}_status.json", report, overwrite=True)
    return report


def finalize_data_index(workspace, split_registry, *, weapon="foil"):
    from . import dataset_update as DU
    work, registry = ensure_workspace(workspace, split_registry)
    ledger = ClipLedger(work)
    for path in (work / "npz").glob("*.npz"):
        if ledger.verified(path.stem) is None:
            raise WorkflowError("An uncheckpointed NPZ cannot enter the finalized dataset")
    return DU.merge_after_processing(work, weapon=weapon, split_registry=registry)


def build_current_store(workspace, split_registry, *, weapon="foil", min_coverage=.6):
    import pandas as pd
    from . import split_contract as SC, store as ST
    work = Path(workspace)
    index = finalize_data_index(work, split_registry, weapon=weapon)
    eligible = index[index["status"].isin(("ok", "cached")) & index["label_ok"].astype(str).str.lower().eq("true")].copy()
    if "qc_blocking" in eligible:
        blocked = eligible["qc_blocking"].map(lambda value: bool(value) if isinstance(value, list) else str(value) not in ("[]", "", "nan", "None"))
        eligible = eligible[~blocked]
    eligible = eligible[(pd.to_numeric(eligible["coverage_L"], errors="coerce") >= min_coverage)
                        & (pd.to_numeric(eligible["coverage_R"], errors="coerce") >= min_coverage)]
    eligible = eligible[eligible["y"].isin((0, 1))]
    columns = list(dict.fromkeys(["status", *ST.META_COLS, "flag", "touch_lights", "video_sha256", "duplicate_group_id",
                                  "qc_blocking", "qc_score", "qc_valid"]))
    eligible = eligible[[column for column in columns if column in eligible]].copy()
    diagnostics = SC.validate_splits(eligible)
    target = work / "training" / "eligible_index.csv"
    payload = eligible.to_csv(index=False).encode("utf-8")
    if target.exists() and target.read_bytes() != payload:
        raise WorkflowError("Training selection changed; create a new workspace/Store version")
    if not target.exists():
        with target.open("xb") as output:
            output.write(payload)
    store_dir = work / "store"
    if store_dir.exists():
        with ST.Store(store_dir) as store:
            if store.info["index_sha256"] != AB.sha256_file(target):
                raise WorkflowError("Existing Store is bound to another index; never rewrite Store metadata")
            return {"store": str(store_dir), "n": len(store), "reused": True, "splits": diagnostics}
    meta = ST.build_store(target, work / "npz", store_dir, min_coverage=min_coverage, progress=False)
    with ST.Store(store_dir) as store:
        SC.validate_splits(store.meta)
    return {"store": str(store_dir), "n": len(meta), "reused": False, "splits": diagnostics}


class FIEGlobalRateGate:
    _lock = threading.Lock()
    _last = 0.0

    @classmethod
    def call(cls, function, *args, min_delay=.65, clock=time.monotonic, sleep=time.sleep, **kwargs):
        if not math.isfinite(min_delay) or min_delay < .65:
            raise WorkflowError("FIE global interval must be at least 0.65 seconds")
        with cls._lock:
            wait = min_delay - (clock() - cls._last)
            if wait > 0:
                sleep(wait)
            try:
                return function(*args, **kwargs)
            finally:
                cls._last = clock()


def fie_client(cache_dir, *, online=False, max_requests=40, session=None):
    from .fie_tournaments import FIETournamentClient
    if type(online) is not bool:
        raise WorkflowError("FIE online must be an explicit boolean")
    if session is None:
        import requests
        session = requests.Session()
    original = session.get
    session.get = lambda *args, **kwargs: FIEGlobalRateGate.call(original, *args, **kwargs)
    return FIETournamentClient(cache_dir, offline=not online, min_delay=.65, max_requests=max_requests,
                               max_documents=0, max_response_bytes=3_000_000, session=session)


def seed_fie_cache(source_dir, destination_dir):
    source, destination = AB._no_links(source_dir), AB._no_links(destination_dir)
    if source.resolve() == destination.resolve() or destination.resolve().is_relative_to(source.resolve()):
        raise WorkflowError("Seed cache into a separate workspace, never into the historical source")
    client = fie_client(destination, online=False, max_requests=0)
    snapshots = sorted((source / "responses").glob("*/*.json"))
    if len(snapshots) > 2000:
        raise WorkflowError("Explicit seed cache budget exceeded")
    imported = []
    for path in snapshots:
        record = read_json(path)
        digest = record.get("sha256", "")
        if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise WorkflowError("Invalid FIE response object digest")
        raw_path = source / "objects" / f"{digest}.bin"
        AB._no_links(raw_path)
        if raw_path.stat().st_size > 5_000_000:
            raise WorkflowError("FIE seed response exceeds byte budget")
        raw = raw_path.read_bytes()
        imported.append(client.import_response(raw, record))
    return {"snapshots_imported": len(imported), "source": str(source), "destination": str(destination), "network_requests": 0}


def top_fencer_ids(manifest, verified_name_to_id, *, limit=8):
    if type(limit) is not int or not 0 <= limit <= 20:
        raise WorkflowError("Top-fencer budget must be 0-20")
    from collections import Counter
    rows = manifest.to_dict("records") if hasattr(manifest, "to_dict") else list(manifest)
    counts = Counter(row.get(side) for row in rows for side in ("fotl_name", "fotr_name") if row.get(side))
    ids = []
    for name, _ in counts.most_common():
        value = verified_name_to_id.get(name)
        if value is not None:
            if type(value) is not int or value < 1:
                raise WorkflowError("Explicit FIE identity must be a positive integer")
            if value not in ids:
                ids.append(value)
        if len(ids) >= limit:
            break
    return ids[:limit]


def prefetch_fie(workspace, *, events=(), fencer_ids=(), online=False, max_requests=40, max_pages=4, client=None):
    if len(events) > 8 or len(fencer_ids) > 20 or type(max_pages) is not int or not 1 <= max_pages <= 10:
        raise WorkflowError("FIE event/fencer/page budget exceeded")
    work = Path(workspace)
    client = client or fie_client(work / "fie_tournaments_cache", online=online, max_requests=max_requests)
    if online is False and not getattr(client, "offline", False):
        raise WorkflowError("An online client cannot be injected into an offline prefetch")
    report = {"schema": "fencingly.fie_prefetch.v1", "online_approved": online, "items": [], "errors": [],
              "coverage_semantics": "Only explicitly requested published endpoint records; not a complete career or as-of ranking"}
    jobs = [("event", dict(event)) for event in events] + [("fencer", value) for value in dict.fromkeys(fencer_ids)]
    for kind, identity in jobs:
        try:
            if kind == "event":
                payload = client.event(identity["season"], identity["tournament_id"], identity["competition_id"],
                                       page_size=100, max_pages=max_pages)
                key = f"event_{identity['season']}_{identity['competition_id']}"
            else:
                if type(identity) is not int or identity < 1:
                    raise WorkflowError("FIE fencer ID must be a positive integer")
                payload = client.athlete_profile(identity)
                key = f"fencer_{identity}"
            path = work / "analysis" / "fie" / f"{key}_{stamp()}.json"
            write_json(path, {"identity": identity, "kind": kind, "data": payload, "sources": client.sources})
            report["items"].append({"kind": kind, "identity": identity, "path": path.relative_to(work).as_posix()})
        except Exception as exc:
            report["errors"].append({"kind": kind, "identity": identity, "error": str(exc), "missing_is_not_zero": True})
        report.update(requests=client.n_requests, sources=client.sources)
        write_json(work / "checkpoints" / "fie_prefetch.json", report, overwrite=True)
    report.setdefault("requests", client.n_requests)
    report.setdefault("sources", client.sources)
    return report


def publish_workspace(workspace, output_dir, *, model_bundle=None, split_registry=None, drive_dir=None,
                      browser_download=False, metadata=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"fencingly_workspace_{stamp()}.zip"
    result = AB.export_workspace(workspace, target, model_bundle=model_bundle, split_registry=split_registry, metadata=metadata)
    if drive_dir is not None:
        drive = AB._no_links(drive_dir)
        if not drive.is_dir():
            raise WorkflowError("Drive destination missing/unmounted; local ZIP retained, no false publish success")
        destination = drive / target.name
        AB._publish_new(target, destination)
        if AB.sha256_file(destination) != result["sha256"]:
            raise WorkflowError("Drive copy checksum mismatch; retain the local original")
        result["drive_path"] = str(destination)
    if browser_download:
        if target.stat().st_size > 512 * 1024 ** 2:
            raise WorkflowError("Use Drive for ZIPs over 512 MiB; files.download buffers them in browser memory")
        from google.colab import files
        files.download(str(target))
        result["browser_download_requested_not_confirmed"] = True
    return result


def shared_web_command(release_root, workspace, *, port=8000, bundle=None, manifest=None, clips_dirs=(), fie_online=False):
    root, work = Path(release_root).resolve(), Path(workspace).resolve()
    server = root / "webapp_react" / "server.py"
    dist = root / "webapp_react" / "frontend" / "dist"
    if not server.is_file() or not (dist / "index.html").is_file() or not (root / "fencingly_v2").is_dir():
        raise WorkflowError("This release lacks the native React server/dist; do not replace it with another frontend")
    if type(port) is not int or not 1024 <= port <= 65535 or not work.is_dir():
        raise WorkflowError("Invalid local server port/workspace")
    command = [sys.executable, str(server), "--repo", str(root), "--work-dir", str(work), "--dist", str(dist),
               "--host", "127.0.0.1", "--port", str(port)]
    if bundle is not None:
        if not Path(bundle).is_file():
            raise WorkflowError("Bundle is missing")
        command += ["--bundle", str(Path(bundle).resolve())]
    if manifest is not None:
        if not Path(manifest).is_file():
            raise WorkflowError("Manifest is missing")
        command += ["--manifest", str(Path(manifest).resolve())]
    for directory in clips_dirs:
        if not Path(directory).is_dir():
            raise WorkflowError("Local clips directory is missing")
        command += ["--clips-dir", str(Path(directory).resolve())]
    if not fie_online:
        command.append("--no-fie")
    return command


def start_shared_web(release_root, workspace, *, port=8000, startup_timeout=60, **kwargs):
    import socket
    command = shared_web_command(release_root, workspace, port=port, **kwargs)
    if isinstance(startup_timeout, bool) or not math.isfinite(startup_timeout) or not 1 <= startup_timeout <= 300:
        raise WorkflowError("Startup timeout must be 1-300 seconds")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", port))
    except OSError as exc:
        raise WorkflowError("Requested port is already occupied/unavailable; no existing server is reused or stopped") from exc
    index = Path(release_root) / "webapp_react" / "frontend" / "dist" / "index.html"
    if index.stat().st_size > 2 * 1024 ** 2:
        raise WorkflowError("Release frontend index exceeds startup verification budget")
    expected_html = index.read_bytes()
    log = Path(workspace) / "checkpoints" / f"shared_web_{stamp()}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, FENCINGLY_ALLOW_REMOTE_VIDEO="0", FENCINGLY_TORCH_THREADS="1")
    with log.open("x", encoding="utf-8") as output:
        process = subprocess.Popen(command, cwd=str(Path(release_root).resolve()), env=environment,
                                   stdout=output, stderr=subprocess.STDOUT)
    end = time.monotonic() + startup_timeout
    while time.monotonic() < end:
        if process.poll() is not None:
            raise WorkflowError(f"Native server exited; inspect {log}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as response:
                if response.status == 200 and response.read(len(expected_html) + 1) == expected_html and process.poll() is None:
                    return {"process": process, "port": port, "url": f"http://127.0.0.1:{port}", "log": str(log), "command": command,
                            "frontend_index_sha256": hashlib.sha256(expected_html).hexdigest()}
        except (OSError, ValueError):
            pass
        time.sleep(.25)
    process.terminate()
    process.wait(timeout=10)
    raise WorkflowError(f"Native server did not become ready; inspect {log}")


def show_colab_web(port, *, output_module=None):
    if output_module is None:
        from google.colab import output as output_module
    for name in ("serve_kernel_port_as_window", "serve_kernel_port_as_iframe"):
        function = getattr(output_module, name, None)
        if callable(function):
            return function(port)
    raise WorkflowError("This Colab runtime has no supported kernel-port viewer; use the recommended local PC webapp")
