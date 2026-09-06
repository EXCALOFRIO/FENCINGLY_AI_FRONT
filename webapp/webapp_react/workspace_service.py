import json
from pathlib import Path
import shutil
import zipfile

import numpy as np


def validate_pose_archive(path):
    total = 0
    seen = set()
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            if member.filename in seen or "/" in member.filename or "\\" in member.filename or not member.filename.endswith(".npy"):
                raise ValueError("Unexpected or duplicate NPZ entry")
            seen.add(member.filename)
            total += member.file_size
            if member.file_size > 32 * 1024 ** 2 or total > 64 * 1024 ** 2 or len(seen) > 32:
                raise ValueError("Pose archive exceeds the supported data budget")
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=65536)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(stream, max_header_size=65536)
                else:
                    raise ValueError("Unsupported NPY header version")
                count = 1
                for dimension in shape:
                    if type(dimension) is not int or dimension < 0 or dimension > 100000:
                        raise ValueError("Invalid pose-array dimension")
                    count *= dimension
                    if count * dtype.itemsize > 32 * 1024 ** 2:
                        raise ValueError("Pose array exceeds its data budget")
                if dtype.hasobject or stream.tell() + count * dtype.itemsize != member.file_size:
                    raise ValueError("Unsafe or inconsistent NPY payload")
                if member.filename == "poses.npy" and (dtype.kind != "f" or len(shape) != 4 or shape[1:] != (2, 17, 3) or not 1 <= shape[0] <= 4096):
                    raise ValueError("Unsupported pose layout")
    if not {"poses.npy", "lights.npy", "meta_json.npy"} <= seen:
        raise ValueError("Missing mandatory pose arrays")
    with np.load(path, allow_pickle=False) as sample:
        if sample["meta_json"].nbytes > 1024 ** 2 or sample["meta_json"].shape != ():
            raise ValueError("Invalid pose metadata size")
        metadata = json.loads(str(sample["meta_json"].item()))
        fps = metadata.get("fps")
        if type(fps) not in (int, float) or not np.isfinite(fps) or not 1 <= fps <= 1000:
            raise ValueError("Unsupported source frame rate")
        frames = sample["poses"].shape[0]
        if frames / fps > 600 or sample["lights"].shape != (frames, 4):
            raise ValueError("Unsupported pose duration or light layout")
        if "time_s" in sample.files:
            times = sample["time_s"]
            if times.shape != (frames,) or not np.isfinite(times).all() or (frames > 1 and (np.any(np.diff(times) <= 0) or times[-1] - times[0] > 600)):
                raise ValueError("Invalid or excessive pose time span")


def choose_manifest(directory, manifest):
    configured = (manifest.get("metadata") or {}).get("primary_manifest")
    if configured is not None:
        if not isinstance(configured, str) or Path(configured).name != configured or not configured.startswith("manifest_") or not configured.endswith(".csv"):
            raise ValueError("Invalid primary manifest")
        path = directory / configured
        if not path.is_file():
            raise ValueError("Declared primary manifest is missing")
        return path
    candidates = sorted(directory.glob("manifest_*.csv"))
    if len(candidates) != 1:
        raise ValueError("Workspace must declare one unambiguous primary manifest")
    return candidates[0]


def prepare_workspace(archive_path, destination, previous, store_factory):
    from fencingly_v2 import artifact_bundle as AB, feature_contract as FC, train as TR
    archive_path, destination = Path(archive_path), Path(destination)
    inspected = AB.inspect_workspace(archive_path, verify_hashes=True)
    free = shutil.disk_usage(destination.parent).free
    required = inspected["total_bytes"]
    if free < required + 256 * 1024 ** 2:
        raise ValueError("Insufficient free disk space for a verified import")
    restored = AB.restore_to_new_directory(archive_path, destination)
    manifest = restored["manifest"]
    primary = choose_manifest(destination, manifest)
    candidate = store_factory(str(destination), restored.get("model_bundle"), [str(path) for path in previous.clips_dirs],
                              previous.pose_weights, previous.pose_imgsz, use_fie=previous.use_fie,
                              frontend_dist=str(previous.frontend_dist), manifest_path=str(primary))
    frame = candidate.manifest()
    required_columns = {"clip_id", "fotl_name", "fotr_name", "tournament_id", "bout_id"}
    if not required_columns <= set(frame) or frame.clip_id.isna().any() or frame.clip_id.duplicated().any():
        raise ValueError("Invalid or ambiguous workspace clip catalogue")
    index = candidate.index()
    if not {"clip_id", "status"} <= set(index) or not set(index.clip_id.dropna()) <= set(frame.clip_id):
        raise ValueError("Extraction index does not match the workspace catalogue")
    successful = index[index.status.isin(["ok", "cached"])].drop_duplicates("clip_id")
    repository = candidate.analysis_repository()
    catalog = repository.index().set_index("clip_id")
    for clip_id in successful.clip_id:
        if not repository.valid_id(clip_id) or clip_id not in catalog.index:
            raise ValueError("Invalid indexed pose identifier")
        path = Path(catalog.loc[clip_id, "_npz_path"])
        if not path.is_file() or path.resolve().parent not in repository.npz_dirs:
            raise ValueError("Indexed pose file is unavailable")
        validate_pose_archive(path)
    model = None
    if restored.get("model_bundle"):
        with candidate._judge_lock:
            model, metadata = TR.load_bundle(restored["model_bundle"], device="cpu")
            FC.resolve_contract(model)
            candidate._c["model"] = (model, metadata)
    summary = {"schema": "fencingly.workspace-import.v1", "records": len(frame), "processed_clips": len(successful),
               "model_verified": model is not None, "model_format": (candidate._c.get("model", (None, {}))[1]).get("bundle_format_version"),
               "primary_manifest": primary.name, "content_sha256": manifest.get("content_sha256"),
               "scope": "verified_integrity_and_contract_not_detector_accuracy"}
    (destination / "import_validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return candidate, summary
