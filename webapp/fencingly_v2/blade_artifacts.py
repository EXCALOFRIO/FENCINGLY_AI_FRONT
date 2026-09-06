from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

from . import blade_evidence as B

SCHEMA = "fencingly.blade-review.v1"
MAX_BYTES = 8 * 1024 ** 2
MAX_IMAGE_BYTES = 12 * 1024 ** 2
ID = re.compile(r"[A-Za-z0-9_-]{1,120}\Z")
HASH = re.compile(r"[0-9a-f]{64}\Z")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _number(value, minimum=0., maximum=None):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value >= minimum and (maximum is None or value <= maximum)


def validate(value, clip_id=None):
    if not isinstance(value, dict) or value.get("schema") != SCHEMA or value.get("status") != "experimental_unvalidated" or value.get("human_verified") is not False:
        raise ValueError("Blade review is not a supported experimental artifact")
    identity = value.get("clip_id")
    if not isinstance(identity, str) or not ID.fullmatch(identity) or clip_id is not None and identity != clip_id:
        raise ValueError("Blade review clip identity mismatch")
    source = value.get("source")
    if not isinstance(source, dict) or not isinstance(source.get("video_sha256"), str) or not HASH.fullmatch(source["video_sha256"]):
        raise ValueError("Blade review lacks its source video fingerprint")
    if not _number(source.get("fps"), 1, 240) or type(source.get("video_frames")) is not int or not 1 <= source["video_frames"] <= 1000000:
        raise ValueError("Invalid blade source timing")
    size = value.get("image_size")
    if not isinstance(size, list) or len(size) != 2 or any(type(dimension) is not int or not 8 <= dimension <= 8192 for dimension in size) or size[0] * size[1] > 3686400:
        raise ValueError("Invalid bounded blade image size")
    if value.get("priority_status") != "not_inferred" or value.get("contact_status") != "not_verified":
        raise ValueError("An image candidate artifact cannot certify priority or contact")
    frames = value.get("frames")
    if not isinstance(frames, list) or not 1 <= len(frames) <= 300:
        raise ValueError("Blade review requires a bounded nonempty frame window")
    previous = None
    for frame in frames:
        if not isinstance(frame, dict) or type(frame.get("frame_index")) is not int or not 0 <= frame["frame_index"] < source["video_frames"] or not _number(frame.get("time_s")):
            raise ValueError("Invalid blade frame identity")
        if previous is not None and (frame["frame_index"] <= previous["frame_index"] or frame["time_s"] <= previous["time_s"]):
            raise ValueError("Blade frame ordering is not monotonic")
        previous = frame
        if abs(frame["time_s"] - frame["frame_index"] / source["fps"]) > .5 / source["fps"] or type(frame.get("segment_id")) is not int or frame["segment_id"] < 0:
            raise ValueError("Blade frame time/segment does not match its declared source")
        if not isinstance(frame.get("image_sha256"), str) or not HASH.fullmatch(frame["image_sha256"]):
            raise ValueError("Missing blade frame fingerprint")
        if frame.get("priority") is not None or frame.get("confirmed_contact") is not None:
            raise ValueError("Unverified blade geometry cannot supply a referee state")
        selected = frame.get("selected")
        reasons = frame.get("reasons")
        if not isinstance(selected, list) or len(selected) != 2 or not isinstance(reasons, list) or len(reasons) != 2:
            raise ValueError("Blade review must preserve both actor slots")
        for item, reason in zip(selected, reasons):
            if reason is not None and (not isinstance(reason, str) or len(reason) > 200):
                raise ValueError("Invalid blade availability reason")
            if item is None:
                continue
            if not isinstance(item, dict) or item.get("tip_verified") is not False or item.get("status") != "image_supported_candidate_not_verified_blade":
                raise ValueError("Unsupported blade measurement status")
            points = B.candidate_points(item)
            if (points < 0).any() or (points[:, 0] >= size[0]).any() or (points[:, 1] >= size[1]).any():
                raise ValueError("Blade points outside the declared image")
            if not _number(item.get("score"), 0, 100) or not _number(item.get("length"), 0, 10000) or not _number(item.get("support"), 0, 1):
                raise ValueError("Invalid blade candidate measures")
            length = sum(float(np.linalg.norm(np.asarray(b) - a)) for a, b in item["segments"])
            if not math.isclose(item["length"], length, rel_tol=1e-5, abs_tol=.05):
                raise ValueError("Blade length does not match the visible segments")
            anchor = item.get("anchor")
            if not isinstance(anchor, list) or len(anchor) != 2 or not _number(anchor[0], 0, size[0] - 1) or not _number(anchor[1], 0, size[1] - 1):
                raise ValueError("Invalid blade anchor")
    return value


def _pairs(items):
    value = {}
    for key, item in items:
        if key in value:
            raise ValueError("Duplicate blade JSON key")
        value[key] = item
    return value


def _bad_constant(value):
    raise ValueError("Nonfinite blade JSON value")


def read(root, clip_id):
    if not isinstance(clip_id, str) or not ID.fullmatch(clip_id):
        raise ValueError("Invalid blade clip ID")
    base = Path(root).resolve()
    path = base / clip_id / "evidence.json"
    if not path.resolve().is_relative_to(base):
        raise ValueError("Blade artifact path escapes its root")
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Blade artifact exceeds size limit")
    raw = path.read_bytes()
    value = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_bad_constant)
    validate(value, clip_id)
    result = dict(value)
    result["summary"] = B.summarize(value["frames"])
    result["artifact_sha256"] = hashlib.sha256(raw).hexdigest()
    return result, path.parent


def frame_path(root, clip_id, frame_index, revision=None):
    data, folder = read(root, clip_id)
    if revision is not None and revision != data["artifact_sha256"]:
        raise ValueError("Blade artifact changed; reload the review")
    if type(frame_index) is not int or frame_index < 0:
        raise ValueError("Invalid requested blade frame")
    row = next((row for row in data["frames"] if row["frame_index"] == frame_index), None)
    if row is None:
        raise FileNotFoundError("Frame is not part of this blade review")
    path = folder / f"frame_{frame_index}.jpg"
    if not path.resolve().is_relative_to(folder.resolve()) or path.stat().st_size > MAX_IMAGE_BYTES:
        raise ValueError("Invalid bounded blade preview image")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["image_sha256"]:
        raise ValueError("Blade preview fingerprint mismatch")
    if not raw.startswith(b"\xff\xd8\xff"):
        raise ValueError("Blade preview is not JPEG data")
    return path


def write_new(root, value, images):
    validate(value)
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")
    if len(raw) > MAX_BYTES:
        raise ValueError("Blade artifact exceeds size limit")
    expected = {frame["frame_index"]: frame["image_sha256"] for frame in value["frames"]}
    if set(images) != set(expected):
        raise ValueError("Blade images do not match the declared frames")
    for index, data in images.items():
        if not isinstance(data, bytes) or not data.startswith(b"\xff\xd8\xff") or len(data) > MAX_IMAGE_BYTES or hashlib.sha256(data).hexdigest() != expected[index]:
            raise ValueError("Blade preview bytes do not match the declaration")
    folder = Path(root) / value["clip_id"]
    folder.mkdir(parents=True, exist_ok=False)
    for index, data in images.items():
        with (folder / f"frame_{index}.jpg").open("xb") as stream:
            stream.write(data)
    with (folder / "evidence.json").open("xb") as stream:
        stream.write(raw)
    return folder
