from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

VERSION = "blade_image_candidates_v2"


@dataclass(frozen=True)
class BladeConfig:
    min_joint_confidence: float = .35
    score_threshold: float = .45
    tracking_floor: float = .25
    max_pixels: int = 3686400
    max_candidates: int = 8
    max_segments: int = 500
    max_time_gap_s: float = .1
    shared_pixel_threshold: float = .45

    def __post_init__(self):
        for name in ("min_joint_confidence", "score_threshold", "tracking_floor", "max_time_gap_s", "shared_pixel_threshold"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid blade configuration: {name}")
        if self.min_joint_confidence > 1 or self.shared_pixel_threshold > 1 or self.tracking_floor > self.score_threshold:
            raise ValueError("Invalid blade evidence thresholds")
        for name, maximum in (("max_pixels", 16777216), ("max_candidates", 32), ("max_segments", 1000)):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f"Invalid bounded blade configuration: {name}")


def _image(image, config):
    value = np.asarray(image)
    if value.dtype != np.uint8 or value.ndim != 3 or value.shape[2] != 3 or min(value.shape[:2]) < 8 or value.shape[0] * value.shape[1] > config.max_pixels:
        raise ValueError("Blade evidence requires a bounded nonempty native uint8 BGR frame")
    return value


def _actor(actor):
    points = np.asarray(actor.get("keypoints"), float)
    confidence = np.asarray(actor.get("confidence"), float)
    box = np.asarray(actor.get("box"), float)
    if points.shape != (17, 2) or confidence.shape != (17,) or box.shape != (4,):
        raise ValueError("Blade actor requires 17 image-pixel keypoints, confidence and a box")
    if not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1] or not np.isfinite(confidence).all() or ((confidence < 0) | (confidence > 1)).any():
        raise ValueError("Invalid blade actor box/confidence")
    torso_points = points[[5, 6, 11, 12]]
    torso = float(np.linalg.norm(torso_points[:2].mean(0) - torso_points[2:].mean(0))) if np.isfinite(torso_points).all() else None
    return points, confidence, box, torso


def _sample(image, points):
    points = np.asarray(points, np.float32)
    return cv2.remap(image, points[..., 0], points[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))


def _ridge_profile(gray, a, b):
    delta = np.asarray(b, float) - a
    length = float(np.linalg.norm(delta))
    direction = delta / max(length, 1e-6)
    normal = np.array([-direction[1], direction[0]])
    base = np.asarray(a)[None] + np.linspace(0, length, max(2, int(length) + 1))[:, None] * direction
    best = None
    for offset in np.arange(-2, 2.01, .5):
        points = base + offset * normal
        centre = _sample(gray, points[None])[0]
        for width in (1.5, 2.5, 3.5):
            left = _sample(gray, (points + normal * width)[None])[0]
            right = _sample(gray, (points - normal * width)[None])[0]
            strength = np.maximum(np.minimum(centre - left, centre - right), np.minimum(left - centre, right - centre))
            strength = np.where(np.isfinite(strength), strength, 0.)
            score = float(np.mean(np.clip(strength, 0, 30)) * np.mean(strength >= 2.5))
            if best is None or score > best[0]:
                best = (score, strength, points, width)
    return best


def _step_fraction(gray, curve, contrast):
    direction = curve[-1] - curve[0]
    direction /= max(1e-6, np.linalg.norm(direction))
    normal = np.array([-direction[1], direction[0]])
    left = np.mean([_sample(gray, (curve + normal * distance)[None])[0] for distance in (8., 12., 18.)], axis=0)
    right = np.mean([_sample(gray, (curve - normal * distance)[None])[0] for distance in (8., 12., 18.)], axis=0)
    return float(np.mean(~np.isfinite(left + right) | (np.abs(left - right) > max(22., 2 * contrast))))


def estimate_weapon_hands(frames):
    votes = [[], []]
    for row in frames:
        actors = row.get("actors") or []
        size = np.asarray(row.get("size"), float)
        if len(actors) != 2 or size.shape != (2,) or not np.isfinite(size).all() or min(size) <= 0:
            continue
        for side, actor in enumerate(actors):
            points, confidence, _, _ = _actor(actor)
            if min(confidence[9], confidence[10]) < .65 or not np.isfinite(points[[9, 10]]).all():
                continue
            difference = (points[10, 0] - points[9, 0]) * (1 if side == 0 else -1)
            if abs(difference) > .02 * size[0]:
                votes[side].append(10 if difference > 0 else 9)
    result = []
    for values in votes:
        wrist = 10 if values.count(10) >= values.count(9) else 9
        agreement = values.count(wrist) / len(values) if values else None
        result.append({"wrist": wrist if len(values) >= 3 and agreement >= .75 else None,
                       "n": len(values), "agreement": agreement, "verified": False,
                       "source": "offline_forward_hand_pose_consensus_not_verified_handedness"})
    return result


def background_lines(image, actors, config=None):
    config = config or BladeConfig()
    image = _image(image, config)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.full(gray.shape, 255, np.uint8)
    mask[:int(.12 * len(gray))] = 0
    mask[int(.82 * len(gray)):] = 0
    for actor in actors:
        points, confidence, box, torso = _actor(actor)
        if torso is None or torso < 10:
            continue
        x0, y0, x1, y1 = np.rint(box).astype(int)
        cv2.rectangle(mask, (max(0, x0 - 15), max(0, y0 - 15)), (min(gray.shape[1] - 1, x1 + 15), min(gray.shape[0] - 1, y1 + 15)), 0, -1)
        for wrist in (9, 10):
            if confidence[wrist] >= .3 and np.isfinite(points[wrist]).all():
                cv2.circle(mask, tuple(np.rint(points[wrist]).astype(int)), int(2 * max(30., torso)), 0, -1)
    edges = cv2.Canny(gray, 25, 70)
    edges[mask == 0] = 0
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, threshold=60, minLineLength=.09 * gray.shape[1], maxLineGap=20)
    return np.empty((0, 2, 2), float) if lines is None else lines.reshape(-1, 2, 2).astype(float)


def _background_overlap(a, b, lines, tolerance):
    direction = b - a
    direction /= max(1e-6, np.linalg.norm(direction))
    for ends in lines:
        vector = ends[1] - ends[0]
        vector /= max(1e-6, np.linalg.norm(vector))
        if abs(np.dot(direction, vector)) >= .995:
            normal = np.array([-vector[1], vector[0]])
            if max(abs(np.dot(a - ends[0], normal)), abs(np.dot(b - ends[0], normal))) < tolerance:
                return True
    return False


def estimate_background_motion(previous, image, actors, config=None):
    config = config or BladeConfig()
    previous, image = _image(previous, config), _image(image, config)
    if previous.shape != image.shape:
        return None, {"available": False, "reason": "image_size_changed"}
    pgray, gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY), cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.full(gray.shape, 255, np.uint8)
    mask[:int(.12 * len(gray))] = 0
    mask[int(.83 * len(gray)):] = 0
    for actor in actors:
        _, _, box, _ = _actor(actor)
        x0, y0, x1, y1 = np.rint(box).astype(int)
        cv2.rectangle(mask, (max(0, x0 - 65), max(0, y0 - 65)), (min(gray.shape[1] - 1, x1 + 65), min(gray.shape[0] - 1, y1 + 65)), 0, -1)
    start = cv2.goodFeaturesToTrack(pgray, 500, .01, 12, mask=mask)
    if start is None or len(start) < 12:
        return None, {"available": False, "reason": "insufficient_background_features"}
    end, status, _ = cv2.calcOpticalFlowPyrLK(pgray, gray, start, None, winSize=(31, 31), maxLevel=3)
    back, status_back, _ = cv2.calcOpticalFlowPyrLK(gray, pgray, end, None, winSize=(31, 31), maxLevel=3)
    valid = status[:, 0].astype(bool) & status_back[:, 0].astype(bool) & (np.linalg.norm((start - back)[:, 0], axis=1) < 1.5)
    if valid.sum() < 12:
        return None, {"available": False, "reason": "flow_inconsistent"}
    transform, inliers = cv2.estimateAffinePartial2D(start[valid], end[valid], method=cv2.RANSAC, ransacReprojThreshold=2.)
    if transform is None or float(inliers.mean()) < .5:
        return None, {"available": False, "reason": "registration_unreliable"}
    registered = cv2.warpAffine(pgray, transform, (gray.shape[1], gray.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    error = float(np.median(cv2.absdiff(gray, registered)[mask > 0]))
    if error > 30:
        return None, {"available": False, "reason": "scene_change_or_bad_registration", "background_error": error}
    return registered.astype(np.float32), {"available": True, "inlier_fraction": float(inliers.mean()), "background_error": error, "transform": transform.tolist()}


def detect_candidates(image, actor, config=None, *, previous_gray=None, background=()):
    config = config or BladeConfig()
    image = _image(image, config)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    points, confidence, _, scale = _actor(actor)
    wrist = actor.get("weapon_wrist")
    if wrist not in (9, 10) or isinstance(wrist, bool) or scale is None or scale < 10 or confidence[wrist] < config.min_joint_confidence or not np.isfinite(points[wrist]).all():
        return []
    if min(confidence[[5, 6, 11, 12]]) < config.min_joint_confidence:
        return []
    anchor = points[wrist]
    if not 0 <= anchor[0] < gray.shape[1] or not 0 <= anchor[1] < gray.shape[0]:
        return []
    background = np.asarray(background, float)
    if background.size and (background.ndim != 3 or background.shape[1:] != (2, 2) or not np.isfinite(background).all()):
        raise ValueError("Invalid background line evidence")
    if previous_gray is not None:
        previous_gray = np.asarray(previous_gray, np.float32)
        if previous_gray.shape != gray.shape or not np.isfinite(previous_gray).all():
            raise ValueError("Registered background must align with the current image")
    torso = max(30., scale)
    radius = 3.2 * torso
    x0, y0 = np.floor(np.maximum([0, 0], anchor - radius)).astype(int)
    x1, y1 = np.ceil(np.minimum([gray.shape[1], gray.shape[0]], anchor + radius)).astype(int)
    roi = gray[y0:y1, x0:x1].astype(np.uint8)
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD, 1., .6, .5).detect(roi)[0]
    if lines is None:
        return []
    raw = []
    for line in lines.reshape(-1, 4):
        a, b = line.reshape(2, 2) + [x0, y0]
        if np.linalg.norm(b - anchor) < np.linalg.norm(a - anchor):
            a, b = b, a
        length = float(np.linalg.norm(b - a))
        if 8 <= length <= 3.1 * torso and np.linalg.norm(a - anchor) <= 2.8 * torso:
            raw.append((a, b, length))
    raw.sort(key=lambda item: np.linalg.norm(item[0] - anchor))
    segments = []
    for a, b, length in raw[:config.max_segments]:
        if _background_overlap(a, b, background, max(6., .08 * torso)):
            continue
        _, strength, curve, width = _ridge_profile(gray, a, b)
        contrast = float(np.mean(np.clip(strength, 0, 30)))
        support = float(np.mean(strength >= 1.5))
        if support < .4 or contrast < 1.8 or _step_fraction(gray, curve, contrast) > .55:
            continue
        a, b = curve[0], curve[-1]
        if (curve < 0).any() or (curve[:, 0] >= gray.shape[1]).any() or (curve[:, 1] >= gray.shape[0]).any():
            continue
        midpoint = (a + b) / 2
        direction = (b - a) / length
        if any(abs(np.dot(direction, item["direction"])) > .99 and np.linalg.norm(midpoint - item["midpoint"]) < 5 for item in segments):
            continue
        novelty = .5
        if previous_gray is not None:
            _, old_strength, _, _ = _ridge_profile(previous_gray, a, b)
            novelty = float(np.clip(1 - float(np.mean(np.clip(old_strength, 0, 30))) / max(contrast, 1), 0, 1))
        segments.append({"a": a, "b": b, "length": length, "direction": direction, "midpoint": midpoint,
                         "contrast": contrast, "support": support, "novelty": novelty, "distance": float(np.linalg.norm(a - anchor))})
    segments.sort(key=lambda item: item["distance"])
    ends = np.array([item["b"] for item in segments])
    paths = []
    for index, current in enumerate(segments):
        length = current["length"]
        quality = np.log1p(current["contrast"]) * current["support"] * (.3 + .7 * current["novelty"])
        radial = current["a"] - anchor
        normal = np.array([-current["direction"][1], current["direction"][0]])
        axis_offset = abs(float(np.dot(radial, normal)))
        seed_ok = current["distance"] < max(25., .65 * torso) and axis_offset <= max(8., .12 * torso) and np.dot(radial, current["direction"]) >= -2
        best = {"indices": [index], "length": length, "gap": 0., "root_gap": current["distance"], "axis_offset": axis_offset, "reward": quality * length} if seed_ok else None
        if index:
            distances = np.linalg.norm(ends[:index] - current["a"], axis=1)
            for parent in np.flatnonzero(distances < max(10., .16 * torso)):
                prior = paths[parent]
                if prior is None or np.dot(segments[parent]["direction"], current["direction"]) < .85 or prior["length"] + length > 3.1 * torso:
                    continue
                if np.dot(current["a"] - segments[parent]["b"], segments[parent]["direction"]) < -2:
                    continue
                gap = float(distances[parent])
                reward = prior["reward"] + quality * length - gap * 1.5
                if best is None or reward > best["reward"]:
                    best = {**prior, "indices": prior["indices"] + [index], "length": prior["length"] + length, "gap": prior["gap"] + gap, "reward": reward}
        paths.append(best)
    found = []
    for path in paths:
        if path is None or path["length"] < .25 * torso:
            continue
        members = [segments[i] for i in path["indices"]]
        last = members[-1]
        score = path["reward"] / path["length"] * np.sqrt(path["length"] / torso) * np.exp(-path["root_gap"] / (.5 * torso)) * path["length"] / (path["length"] + path["gap"])
        if confidence[wrist - 2] >= config.min_joint_confidence and np.isfinite(points[wrist - 2]).all():
            arm = anchor - points[wrist - 2]
            arm /= max(1e-6, np.linalg.norm(arm))
            forward = (last["b"] - anchor) / max(1e-6, np.linalg.norm(last["b"] - anchor))
            score *= .45 + .55 * max(0., float(np.dot(arm, forward)))
        _, strength, _, _ = _ridge_profile(gray, last["b"] + last["direction"] * (.6 * torso), last["b"] + last["direction"] * (1.6 * torso))
        continuation = float(np.mean(strength > 2.5))
        score *= max(.08, 1 - continuation)
        if not math.isfinite(score) or score <= 0:
            continue
        found.append({"wrist": int(wrist), "anchor": anchor.tolist(), "segments": [[item["a"].tolist(), item["b"].tolist()] for item in members],
                      "length": float(path["length"]), "root_gap": float(path["root_gap"]), "root_axis_offset_px": float(path["axis_offset"]), "gaps_px": float(path["gap"]), "score": float(score),
                      "support": float(np.mean([item["support"] for item in members])), "contrast": float(np.mean([item["contrast"] for item in members])),
                      "temporal_novelty": float(np.average([item["novelty"] for item in members], weights=[item["length"] for item in members])),
                      "tip_verified": False, "status": "image_supported_candidate_not_verified_blade", "coordinate_space": "native_image_pixels"})
    found.sort(key=lambda item: item["score"], reverse=True)
    output = []
    for item in found:
        endpoint = np.asarray(item["segments"][-1][1])
        if not any(np.linalg.norm(endpoint - np.asarray(old["segments"][-1][1])) < 12 for old in output):
            output.append(item)
        if len(output) == config.max_candidates:
            break
    return output


def candidate_points(candidate, spacing=3.):
    if isinstance(spacing, bool) or not isinstance(spacing, (int, float)) or not math.isfinite(spacing) or spacing <= 0:
        raise ValueError("Positive finite point spacing is required")
    segments = np.asarray(candidate.get("segments"), float)
    if segments.ndim != 3 or segments.shape[1:] != (2, 2) or not len(segments) or len(segments) > 128 or not np.isfinite(segments).all() or (np.abs(segments) > 1000000).any():
        raise ValueError("Invalid blade candidate segments")
    points = []
    for a, b in segments:
        count = min(2048, max(2, int(np.linalg.norm(b - a) / spacing) + 1))
        points.append(a[None] + np.linspace(0, 1, count)[:, None] * (b - a))
    return np.concatenate(points)


def shared_pixel_fraction(a, b):
    aa, bb = candidate_points(a), candidate_points(b)
    aa, bb = aa[::max(1, len(aa) // 256)], bb[::max(1, len(bb) // 256)]
    distance = np.linalg.norm(aa[:, None] - bb[None], axis=2)
    return float(max(np.mean(distance.min(1) < 4), np.mean(distance.min(0) < 4)))


def _transition(a, b):
    if a is None or b is None:
        return .1 if (a is None) != (b is None) else 0.
    aa = np.asarray(a["segments"][-1][1]) - a["anchor"]
    bb = np.asarray(b["segments"][-1][1]) - b["anchor"]
    scale = max(30., (np.linalg.norm(aa) + np.linalg.norm(bb)) / 2)
    angle = np.arccos(np.clip(np.dot(aa, bb) / max(1e-6, np.linalg.norm(aa) * np.linalg.norm(bb)), -1, 1))
    return float(.35 * angle + .6 * np.linalg.norm(aa - bb) / scale)


def _track_chunk(frames, side, config):
    values, back, states = [], [], []
    for row in frames:
        current = [None] + [item for item in row["candidates"][side][:config.max_candidates] if item["score"] >= config.tracking_floor]
        emission = np.array([0.] + [item["score"] - config.score_threshold for item in current[1:]])
        if not states:
            values.append(emission)
            back.append(np.zeros(len(current), int))
        else:
            transitions = np.array([[_transition(a, b) for b in current] for a in states[-1]])
            scores = values[-1][:, None] - transitions
            back.append(scores.argmax(0))
            values.append(scores.max(0) + emission)
        states.append(current)
    position = int(values[-1].argmax())
    selected = [None] * len(frames)
    for index in range(len(frames) - 1, -1, -1):
        selected[index] = states[index][position]
        position = int(back[index][position])
    return selected


def stabilize(frames, config=None):
    config = config or BladeConfig()
    if not frames:
        return []
    if len(frames) > 10000:
        raise ValueError("Blade sequence exceeds bounded analysis window")
    starts = [0]
    for index, row in enumerate(frames):
        if type(row.get("segment_id")) is not int or row["segment_id"] < 0:
            raise ValueError("A known nonnegative temporal segment is required")
        if type(row.get("frame_index")) is not int or row["frame_index"] < 0 or isinstance(row.get("time_s"), bool) or not isinstance(row.get("time_s"), (int, float)) or not math.isfinite(row["time_s"]) or row["time_s"] < 0:
            raise ValueError("Invalid blade frame/time identity")
        if not isinstance(row.get("candidates"), list) or len(row["candidates"]) != 2:
            raise ValueError("Exactly two actor candidate lists are required")
        for candidates in row["candidates"]:
            for item in candidates[:config.max_candidates]:
                candidate_points(item)
                for name in ("score", "length"):
                    value = item.get(name)
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                        raise ValueError(f"Invalid blade candidate {name}")
                if item["score"] > 100 or np.shape(item.get("anchor")) != (2,) or not np.isfinite(item["anchor"]).all():
                    raise ValueError("Invalid blade candidate score/anchor")
        if index:
            previous = frames[index - 1]
            delta = row["time_s"] - previous["time_s"]
            if row["frame_index"] <= previous["frame_index"] or delta <= 0:
                raise ValueError("Blade frame/time identities must strictly increase")
            if row.get("segment_id") != previous.get("segment_id") or row["frame_index"] != previous["frame_index"] + 1 or delta > config.max_time_gap_s or row.get("identity_uncertain") or previous.get("identity_uncertain"):
                starts.append(index)
    result = []
    ends = starts[1:] + [len(frames)]
    for start, end in zip(starts, ends):
        chunk = frames[start:end]
        tracks = [_track_chunk(chunk, side, config) for side in (0, 1)]
        for index, row in enumerate(chunk):
            selected, reasons = [], []
            for side in (0, 1):
                item = tracks[side][index]
                reason = "identity_uncertain" if row.get("identity_uncertain") else "no_image_support" if not row["candidates"][side] else "low_or_ambiguous_support" if item is None or item["score"] < config.score_threshold else None
                selected.append(item if reason is None else None)
                reasons.append(reason)
            ambiguous = [item is not None and any(rival["score"] >= config.tracking_floor and shared_pixel_fraction(item, rival) > config.shared_pixel_threshold
                                                  for rival in row["candidates"][1 - side][:config.max_candidates]) for side, item in enumerate(selected)]
            for side, conflict in enumerate(ambiguous):
                if conflict:
                    selected[side], reasons[side] = None, "ambiguous_shared_pixels"
            result.append({"frame_index": row["frame_index"], "time_s": row["time_s"], "segment_id": row.get("segment_id"),
                           "selected": selected, "reasons": reasons, "track_reset": index == 0, "priority": None,
                           "confirmed_contact": None, "status": "experimental_offline_candidate_selection"})
    return result


def summarize(frames):
    actors = []
    for side in (0, 1):
        selected = [row["selected"][side] for row in frames if row["selected"][side] is not None]
        angles = [math.degrees(math.atan2((end := np.asarray(item["segments"][-1][1]) - item["anchor"])[1], end[0])) for item in selected]
        actors.append({"candidate_frames": len(selected), "analysed_frames": len(frames), "coverage": len(selected) / len(frames) if frames else None,
                       "median_visible_length_px": float(np.median([item["length"] for item in selected])) if selected else None,
                       "image_angles_deg_clockwise_from_right": angles, "identity_verified": False})
    return {"n_frames": len(frames), "actors": actors, "priority_status": "not_inferred", "contact_status": "not_verified",
            "scope": "analysed_frame_window_not_full_bout_or_career", "measurement_kind": "image_supported_candidates_not_verified_weapon_measurements"}
