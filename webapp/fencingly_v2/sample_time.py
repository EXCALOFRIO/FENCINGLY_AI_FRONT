from __future__ import annotations

import numpy as np


TARGET_FPS = 30.0
TEMPORAL_VERSION = "sample_time_v1"
MAX_INTERP_GAP_S = 6 / TARGET_FPS
POSE_SUPPORT_POLICY = "short_real_endpoints_same_segment_v1"


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _rate(value):
    value = _number(value)
    if value is None or value <= 0:
        raise ValueError("fps must be finite and positive")
    return value


def _input_axis(sample):
    meta = sample.get("meta") or {}
    prepared = bool(sample.get("prepared"))
    fps = _rate(sample.get("prepared_fps", meta.get("prepared_fps", meta.get("fps", TARGET_FPS)))
                if prepared else meta.get("fps"))
    n = len(sample["poses"])
    flags = list(meta.get("time_flags") or [])
    temporal_version = meta.get("prepared_temporal_version" if prepared else "temporal_version")
    if temporal_version != TEMPORAL_VERSION:
        flags.append("temporal_provenance_missing" if temporal_version is None else "temporal_version_mismatch")
    prior = (sample.get("time_reliability") or {}) if prepared else {}
    if sample.get("time_s") is not None:
        times = np.asarray(sample["time_s"], np.float64).copy()
        if times.shape != (n,) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError("time_s must have one finite, strictly increasing timestamp per frame")
        source = meta.get("time_source", "explicit")
        absolute = bool(prior.get("absolute_time", meta.get("time_origin", "clip_start") != "relative"))
    else:
        f0 = _number(meta.get("f0"))
        start = _number(meta.get("prepared_time_start_s")) if prepared else None
        absolute = (start is not None or f0 is not None) and meta.get("time_origin") != "relative"
        if start is None:
            start = f0 / _rate(meta.get("fps")) if f0 is not None else 0.0
        times = start + np.arange(n, dtype=np.float64) / fps
        source = "prepared_fps" if prepared else "container_fps"
    if source in ("container_fps", "prepared_fps"):
        flags.append("container_fps_assumed")
    if not absolute:
        flags.append("missing_time_origin")
    if not prepared:
        f0, f1 = _number(meta.get("f0")), _number(meta.get("f1"))
        if f0 is not None and f1 is not None and f1 - f0 != n:
            flags.append("frame_count_mismatch")
        src_fps = _number(meta.get("src_fps"))
        if meta.get("dup_mode") == "regular" or (src_fps is not None and not np.isclose(src_fps, fps)):
            flags.append("source_cadence_estimated")
    flags.extend(prior.get("flags", []))
    return times, fps, source, absolute, flags


def raw_time_axis(sample: dict) -> np.ndarray:
    return _input_axis(sample)[0]


def _brackets(t_src, t_dst):
    t_src, t_dst = np.asarray(t_src, np.float64), np.asarray(t_dst, np.float64)
    if not len(t_src):
        z = np.zeros(len(t_dst), np.int64)
        return z, z.copy(), z.copy(), np.zeros(len(t_dst), bool), np.zeros(len(t_dst), bool)
    right = np.searchsorted(t_src, t_dst, side="left")
    i0 = np.clip(right - 1, 0, len(t_src) - 1)
    i1 = np.clip(right, 0, len(t_src) - 1)
    near = np.where(np.abs(t_dst - t_src[i0]) <= np.abs(t_src[i1] - t_dst) + 1e-12, i0, i1)
    exact = np.abs(t_dst - t_src[near]) <= 1e-9
    i0, i1 = np.where(exact, near, i0), np.where(exact, near, i1)
    inside = (t_dst >= t_src[0] - 1e-9) & (t_dst <= t_src[-1] + 1e-9)
    return i0, i1, near, exact, inside


def _touch_time(sample, source, absolute):
    if not absolute:
        return None
    meta = sample.get("meta") or {}
    touch = _number(meta.get("t_touch_s"))
    raw_fps = _number(meta.get("fps"))
    if touch is not None and source in ("container_fps", "prepared_fps") and raw_fps is not None and raw_fps > 0:
        frame_time = round(touch * raw_fps) / raw_fps
        if abs(frame_time - touch) <= 0.000501:
            touch = frame_time
    return touch


def _time_plan(sample: dict, target_fps: float = TARGET_FPS) -> dict:
    target_fps = _rate(target_fps)
    raw, fps, source, absolute, flags = _input_axis(sample)
    n = len(raw)
    meta = sample.get("meta") or {}
    prepared = bool(sample.get("prepared"))
    prior = (sample.get("time_reliability") or {}) if prepared else {}
    segments = np.zeros(n, np.int32)
    raw_valid = np.ones(n, bool)
    cuts = meta.get("prepared_cuts" if prepared else "cuts")
    cuts = [] if cuts is None else [int(c) for c in cuts if 0 < int(c) < n]
    nd = [] if prepared else (meta.get("nd_segments") or [])
    for a, b in nd:
        a, b = max(0, int(a)), min(n, int(b))
        raw_valid[a:b] = False
        cuts.extend(c for c in (a, b) if 0 < c < n)
    cuts = sorted(set(cuts))
    for c in cuts:
        segments[c:] += 1
    if prior.get("segment_id") is not None:
        segments = np.asarray(prior["segment_id"], np.int32).copy()
        if segments.shape != (n,):
            raise ValueError("prepared segment_id length does not match poses")
    if prior.get("supported") is not None:
        previous_valid = np.asarray(prior["supported"], bool)
        if previous_valid.shape != (n,):
            raise ValueError("prepared supported length does not match poses")
        raw_valid &= previous_valid
    if cuts or (n > 1 and np.any(np.diff(segments) != 0)):
        flags.append("camera_cuts")
    dup = sample.get("dup") if not prepared else None
    dup = np.array(dup, dtype=bool, copy=True) if dup is not None else np.zeros(n, bool)
    if dup.shape != (n,):
        raise ValueError("dup length does not match poses")
    if n:
        dup[0] = False
        dup[cuts] = False
    keep = np.flatnonzero(~dup)
    src = raw[keep]
    touch = _touch_time(sample, source, absolute)
    touch_in_window = touch is not None and n > 0 and raw[0] - 1e-9 <= touch <= raw[-1] + 1e-9
    if _number(meta.get("t_touch_s")) is None:
        flags.append("missing_touch_time")
    elif absolute and not touch_in_window:
        flags.append("touch_outside_window")
    if n == 0:
        dst = raw.copy()
        flags.append("empty_sample")
    elif n == 1 or (prepared and np.isclose(fps, target_fps, rtol=0, atol=1e-9)):
        dst = raw.copy()
    else:
        anchor = touch if touch_in_window else raw[0]
        lo = int(np.ceil((raw[0] - anchor) * target_fps - 1e-8))
        hi = int(np.floor((raw[-1] - anchor) * target_fps + 1e-8))
        dst = anchor + np.arange(lo, hi + 1, dtype=np.float64) / target_fps
    i0, i1, near, exact, inside = _brackets(src, dst)
    if len(src):
        gap = src[i1] - src[i0]
        supported = inside & (exact | (gap <= MAX_INTERP_GAP_S + 1e-9))
        supported &= (segments[keep[i0]] == segments[keep[i1]]) & raw_valid[keep[i0]] & raw_valid[keep[i1]]
        dst_segments = segments[keep[near]].copy()
        if np.any(np.diff(src) > MAX_INTERP_GAP_S + 1e-9) or raw[-1] - src[-1] > MAX_INTERP_GAP_S + 1e-9:
            flags.append("long_gap")
    else:
        supported = np.zeros(len(dst), bool)
        dst_segments = np.full(len(dst), -1, np.int32)
    ft = int(np.argmin(np.abs(dst - touch))) if touch_in_window and len(dst) else None
    if touch_in_window:
        config = meta.get("pipeline_config") or {}
        post_s = _number(meta.get("post_s_requested", config.get("post_s", 0.3)))
        if post_s is not None and raw[-1] - touch < post_s - 1 / fps - 1e-9:
            flags.append("post_window_truncated")
    if np.any(~supported):
        flags.append("unsupported_time_points")
    return {"raw_time_s": raw, "source_time_s": src, "time_s": dst, "keep": keep, "fps": target_fps,
            "input_fps": fps, "source": source, "absolute": absolute, "flags": sorted(set(flags)),
            "segments": segments, "raw_valid": raw_valid, "segment_id": dst_segments,
            "supported": supported, "i0": i0, "i1": i1, "near": near, "exact": exact,
            "touch_frame": ft, "touch_time_s": touch}


def prepared_time_axis(sample: dict, target_fps: float = TARGET_FPS) -> np.ndarray:
    return _time_plan(sample, target_fps)["time_s"]


def sample_touch_frame(sample: dict, target_fps: float = TARGET_FPS) -> int | None:
    return _time_plan(sample, target_fps)["touch_frame"]


def _pose_support_masks(sample, plan, raw_observed, observed):
    from .features import keypoint_mask
    n, m = len(plan["raw_time_s"]), len(plan["time_s"])
    joints = keypoint_mask(sample["poses"])
    real = np.zeros((n, 2), bool) if raw_observed is None else np.asarray(raw_observed, bool)
    if joints.shape != (n, 2, 17) or real.shape != (n, 2):
        raise ValueError("pose support inputs must match (T,2,17)")
    genuine = joints & real[:, :, None] & plan["raw_valid"][:, None, None]
    joint_observed = np.zeros((m, 2, 17), bool)
    joint_supported = np.zeros_like(joint_observed)
    if n and m and len(plan["keep"]):
        left, right = plan["keep"][plan["i0"]], plan["keep"][plan["i1"]]
        nearest = plan["keep"][plan["near"]]
        joint_observed = genuine[nearest] & observed[:, None, None]
        joint_supported = genuine[left] & genuine[right] & plan["supported"][:, None, None]
        prior = (sample.get("time_reliability") or {}) if sample.get("prepared") else {}
        if prior.get("pose_support_policy") == POSE_SUPPORT_POLICY:
            inherited = np.asarray(prior.get("joint_supported"))
            inherited_pose = np.asarray(prior.get("pose_supported"))
            inherited_observed = np.asarray(prior.get("joint_observed"))
            if (inherited.shape != (n, 2, 17) or inherited_observed.shape != (n, 2, 17)
                    or inherited_pose.shape != (n, 2) or not np.isin(inherited, (0, 1)).all()
                    or not np.isin(inherited_observed, (0, 1)).all() or not np.isin(inherited_pose, (0, 1)).all()):
                raise ValueError("prepared pose-support lineage is missing or malformed")
            exact = plan["exact"] & plan["supported"]
            supported_exact = (inherited[nearest].astype(bool) & inherited_pose[nearest, :, None].astype(bool)
                               & joints[nearest] & plan["supported"][:, None, None])
            joint_supported[exact] = supported_exact[exact]
            joint_observed &= inherited_observed[nearest].astype(bool)
    return joint_observed, joint_supported


def time_reliability(sample: dict, target_fps: float = TARGET_FPS) -> dict:
    plan = _time_plan(sample, target_fps)
    n, m = len(plan["raw_time_s"]), len(plan["time_s"])
    flags = list(plan["flags"])
    prior = (sample.get("time_reliability") or {}) if sample.get("prepared") else {}
    observed = plan["exact"] & plan["supported"]
    if prior.get("observed") is not None:
        previous_observed = np.asarray(prior["observed"], bool)
        if previous_observed.shape != (n,):
            raise ValueError("prepared observed length does not match poses")
        if n and m:
            observed &= previous_observed[plan["keep"][plan["near"]]]
    pose_observed = np.zeros((m, 2), bool)
    raw_observed = prior.get("pose_observed")
    if raw_observed is None and sample.get("source") is not None:
        raw_source = np.asarray(sample["source"])
        if raw_source.shape != (n, 2):
            raise ValueError("source must have shape (T, 2)")
        raw_observed = np.isin(raw_source, (0, 1, 4))
    if raw_observed is not None:
        raw_observed = np.asarray(raw_observed, bool)
        if raw_observed.shape != (n, 2):
            raise ValueError("pose_observed must have shape (T, 2)")
        raw_observed = raw_observed & np.isfinite(np.asarray(sample["poses"])[..., :2]).all(-1).any(-1)
        if n and m:
            pose_observed = raw_observed[plan["keep"][plan["near"]]] & observed[:, None]
    else:
        flags.append("pose_provenance_missing")
    light_observed = np.zeros((m, 4), bool)
    raw_light = prior.get("light_observed", sample.get("light_observed"))
    if raw_light is not None:
        raw_light = np.asarray(raw_light, bool)
        if raw_light.shape != (n, 4):
            raise ValueError("light_observed must have shape (T, 4)")
        _, _, light_near, light_exact, light_inside = _brackets(plan["raw_time_s"], plan["time_s"])
        if n and m:
            light_observed = raw_light[light_near] & (light_exact & light_inside)[:, None]
    else:
        flags.append("light_provenance_missing")
    if (sample.get("meta") or {}).get("light_channels_source") == "touch_onset_latched":
        flags.append("light_channels_inferred")
    derivative_valid = np.zeros(m, bool)
    derivative_valid[1:] = (plan["supported"][1:] & plan["supported"][:-1]
                            & (plan["segment_id"][1:] == plan["segment_id"][:-1]))
    joint_observed, joint_supported = _pose_support_masks(sample, plan, raw_observed, observed)
    pose_supported = joint_supported.any(axis=-1)
    ft = plan["touch_frame"]
    return {"flags": sorted(set(flags)), "time_source": plan["source"], "absolute_time": plan["absolute"],
            "supported": plan["supported"], "observed": observed, "pose_observed": pose_observed,
            "pose_supported": pose_supported, "joint_observed": joint_observed, "joint_supported": joint_supported,
            "pose_interpolated_supported": pose_supported & ~pose_observed, "pose_support_policy": POSE_SUPPORT_POLICY,
            "light_observed": light_observed, "segment_id": plan["segment_id"], "derivative_valid": derivative_valid,
            "touch_frame": ft, "touch_in_support": bool(ft is not None and plan["supported"][ft]),
            "max_interp_gap_s": MAX_INTERP_GAP_S}
