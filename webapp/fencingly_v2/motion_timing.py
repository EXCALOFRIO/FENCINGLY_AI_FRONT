"""Independent, conservative timing of *observed scalar signal* transitions.

These are observation brackets, not confidence intervals, anatomical ground truth,
contact times, attack-priority decisions or FIE simultaneous-action judgments.
Only callers holding genuine raw observations may set ``observed=True``. A denser
pose grid must never be passed as new observations. No production consumer imports
this module. It deliberately does not import the scorer, dataset or pose pipeline.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Literal

import numpy as np

TIMING_POLICY_VERSION = "raw_observation_brackets_v1"
MAX_GAP_S = 0.2
Relation = Literal["left-before", "right-before", "overlap-unresolved", "unknown"]


def _finite(value, name, *, minimum=None, positive=False):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(value) or (minimum is not None and value < minimum) or (positive and value <= 0):
        raise ValueError(f"{name} must be finite" + (" and positive" if positive else " and within range"))
    return value


@dataclass(frozen=True)
class OnsetInterval:
    """Closed bracket in a declared common clock; ``unknown`` has null bounds.

    ``raw_resolution_s`` is a lower bound supplied from acquisition cadence, not
    target-grid spacing. ``available_at_s`` is when all evidence/confirmation is
    available, not the estimated onset. ``jitter_s`` is an explicit timestamp-error
    bound; it does not silently include detector error or unknown A/V latency.
    """

    lower_s: float | None = None
    upper_s: float | None = None
    status: str = "unknown"
    reason: str = "no_observed_transition"
    raw_resolution_s: float | None = None
    jitter_s: float = 0.0
    available_at_s: float | None = None
    clock_id: str | None = None
    segment_id: str | None = None
    identity_id: str | None = None
    evidence_times_s: tuple[float, ...] = ()
    masked_count: int = 0
    event_key: str = "signal_threshold_crossing"
    interval_kind: str = "observation_bracket_not_statistical_ci"

    def __post_init__(self):
        object.__setattr__(self, "jitter_s", _finite(self.jitter_s, "jitter_s", minimum=0))
        if self.status not in ("bounded", "unknown"):
            raise ValueError("status must be bounded or unknown")
        if not isinstance(self.masked_count, (int, np.integer)) or self.masked_count < 0:
            raise ValueError("masked_count must be a nonnegative integer")
        object.__setattr__(self, "masked_count", int(self.masked_count))
        for key in ("clock_id", "segment_id", "identity_id"):
            value = getattr(self, key)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"{key} must be a nonempty string or None")
        for key in ("event_key", "reason", "interval_kind"):
            if not isinstance(getattr(self, key), str):
                raise ValueError(f"{key} must be a string")
        if self.raw_resolution_s is not None:
            object.__setattr__(self, "raw_resolution_s", _finite(self.raw_resolution_s, "raw_resolution_s", positive=True))
        if self.available_at_s is not None:
            object.__setattr__(self, "available_at_s", _finite(self.available_at_s, "available_at_s"))
        object.__setattr__(self, "evidence_times_s", tuple(_finite(t, "evidence_times_s") for t in self.evidence_times_s))
        if self.evidence_times_s and self.available_at_s is not None and self.available_at_s < max(self.evidence_times_s):
            raise ValueError("availability cannot precede its evidence")
        if self.status == "unknown":
            if self.lower_s is not None or self.upper_s is not None:
                raise ValueError("unknown intervals must have null bounds")
            return
        if any(v is None for v in (self.lower_s, self.upper_s, self.raw_resolution_s, self.available_at_s)):
            raise ValueError("bounded intervals require bounds, raw resolution and availability")
        lo, hi = _finite(self.lower_s, "lower_s"), _finite(self.upper_s, "upper_s")
        object.__setattr__(self, "lower_s", lo)
        object.__setattr__(self, "upper_s", hi)
        if hi - lo + 1e-12 < self.raw_resolution_s + 2 * self.jitter_s:
            raise ValueError("interval cannot be narrower than raw cadence plus timestamp jitter")
        if not self.clock_id or self.segment_id is None:
            raise ValueError("bounded intervals require a clock and segment")

    def to_dict(self):
        result = asdict(self)
        result["evidence_times_s"] = list(self.evidence_times_s)
        return result


def _mask(value, n, name):
    a = np.asarray(value)
    if a.shape != (n,) or not np.isin(a, (0, 1)).all():
        raise ValueError(f"{name} must be a boolean/binary vector of length T")
    return a.astype(bool)


def _ids(value, n, name):
    a = np.asarray(value)
    if a.shape != (n,):
        raise ValueError(f"{name} must have length T")
    if any(v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)) for v in a):
        raise ValueError(f"{name} must not contain missing IDs; mask or split those samples explicitly")
    return a.astype(str)


def onset_intervals(time_s, signal, threshold, *, valid, observed, segment_id,
                    raw_cadence_s, clock_id, identity_id=None, timestamp_jitter_s=0.0,
                    value_error=0.0, min_active_s=0.0, max_gap_s=MAX_GAP_S,
                    available_at_s=None, event_key="signal_threshold_crossing") -> list[OnsetInterval]:
    """Bracket observed inactive-to-active crossings without interpolating poses.

    Inactive evidence: ``signal + value_error < threshold``. Active evidence:
    ``signal - value_error >= threshold``. Ambiguous/invalid/unobserved samples
    widen the bracket (cadence floor and jitter included, at most ``max_gap_s``),
    never certify a transition. A bound
    on scalar-value error is optional and *not* inferred from keypoint confidence.
    Camera/identity boundaries reset evidence even when the boundary is masked.
    Active at a boundary or after a >0.2 s gap is returned as unknown/censored.

    ``min_active_s`` requires uninterrupted valid observed active confirmation,
    with the two endpoint jitter bounds subtracted from elapsed duration;
    failed confirmation is unknown, not a positive event. It delays availability,
    not onset bounds. This can be used online by checking ``available_at_s`` at
    decision time. Offline signal preprocessing may itself be noncausal: the caller
    must pass its real availability timestamps and describe that preprocessing.
    Empty output means no candidate observed, not proof of no action.
    """
    t = np.asarray(time_s, float)
    x = np.asarray(signal, float)
    if t.ndim != 1 or x.shape != t.shape or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("time_s must be finite, strictly increasing and aligned with scalar signal")
    n = len(t)
    cadence = _finite(raw_cadence_s, "raw_cadence_s", positive=True)
    jitter = _finite(timestamp_jitter_s, "timestamp_jitter_s", minimum=0)
    hold = _finite(min_active_s, "min_active_s", minimum=0)
    confirmation_span = hold + (2 * jitter if hold > 0 else 0.0)
    gap_limit = _finite(max_gap_s, "max_gap_s", positive=True)
    if gap_limit > MAX_GAP_S:
        raise ValueError("max_gap_s cannot exceed 0.2 s")
    level = _finite(threshold, "threshold")
    if not isinstance(clock_id, str) or not clock_id:
        raise ValueError("clock_id must be a nonempty explicit shared time reference")
    v, o = _mask(valid, n, "valid"), _mask(observed, n, "observed")
    seg = _ids(segment_id, n, "segment_id")
    ids = np.full(n, "unverified") if identity_id is None else _ids(identity_id, n, "identity_id")
    err = np.asarray(value_error, float)
    if err.ndim == 0:
        err = np.full(n, float(err))
    if err.shape != (n,) or not np.isfinite(err).all() or np.any(err < 0):
        raise ValueError("value_error must be finite, nonnegative, scalar or length T")
    ready = t.copy() if available_at_s is None else np.asarray(available_at_s, float)
    if ready.shape != (n,) or not np.isfinite(ready).all() or np.any(ready < t):
        raise ValueError("available_at_s must be finite, aligned and not precede capture timestamps")
    usable = v & o & np.isfinite(x)
    off = usable & (x + err < level)
    on = usable & (x - err >= level)
    events = []
    previous = None
    was_active = False
    boundary_reason = "left_censored_or_no_inactive_observation"
    for i in range(n):
        if i and (seg[i] != seg[i - 1] or ids[i] != ids[i - 1]):
            previous, was_active = None, False
            boundary_reason = "camera_or_identity_boundary"
        if not (off[i] or on[i]):
            continue
        if previous is not None and max(cadence, t[i] - t[previous]) + 2 * jitter > gap_limit + 1e-12:
            previous, was_active = None, False
            boundary_reason = "gap_exceeds_limit"
        if off[i]:
            previous, was_active = i, False
            continue
        if was_active:
            previous = i
            continue
        common = dict(raw_resolution_s=cadence, jitter_s=jitter, clock_id=clock_id,
                      segment_id=str(seg[i]), identity_id=None if identity_id is None else str(ids[i]), event_key=event_key)
        if previous is None:
            events.append(OnsetInterval(reason=boundary_reason, available_at_s=float(ready[i]),
                                        evidence_times_s=(float(t[i]),), **common))
            previous, was_active = i, True
            continue
        j = i
        while j + 1 < n and t[j] - t[i] + 1e-12 < confirmation_span:
            k = j + 1
            if not on[k] or seg[k] != seg[i] or ids[k] != ids[i] or t[k] - t[j] + 2 * jitter > gap_limit + 1e-12:
                break
            j = k
        evidence = (float(t[previous]), float(t[i])) if j == i else (float(t[previous]), float(t[i]), float(t[j]))
        available = float(max(np.max(ready[i:j + 1]), ready[previous]))
        missing = int(np.sum(~(off | on)[previous + 1:i]))
        if t[j] - t[i] + 1e-12 < confirmation_span:
            events.append(OnsetInterval(reason="insufficient_uninterrupted_active_confirmation", available_at_s=available,
                                        evidence_times_s=evidence, masked_count=missing, **common))
        else:
            floor_padding = max(0.0, cadence - (t[i] - t[previous])) / 2
            lo = float(t[previous] - floor_padding - jitter)
            hi = float(t[i] + floor_padding + jitter)
            events.append(OnsetInterval(lo, hi, "bounded", "masked_observation_bracket" if missing else "observed_bracket",
                                        available_at_s=available, evidence_times_s=evidence, masked_count=missing, **common))
        previous, was_active = i, True
    return events


def _comparable(first, second, as_of_s=None):
    if not isinstance(first, OnsetInterval) or not isinstance(second, OnsetInterval):
        return "missing_interval"
    if first.status != "bounded" or second.status != "bounded":
        return "unbounded_or_unknown_onset"
    if first.clock_id != second.clock_id:
        return "different_clocks"
    if first.segment_id != second.segment_id:
        return "different_camera_segments"
    if as_of_s is not None:
        cutoff = _finite(as_of_s, "as_of_s")
        if first.available_at_s > cutoff or second.available_at_s > cutoff:
            return "evidence_not_yet_available"
    return None


def compare_onsets(left: OnsetInterval | None, right: OnsetInterval | None, *, as_of_s=None) -> dict:
    """Compare motion-signal intervals; delta is right minus left in seconds.

    Intersecting or just-touching bounds are ``overlap-unresolved``. This is never
    a ``simultaneous`` FIE label. One missing side stays unknown, not the other
    side's victory. No scorer or touch/result label participates.
    """
    reason = _comparable(left, right, as_of_s)
    out = {"relation": "unknown", "delta_lower_s": None, "delta_upper_s": None,
           "reason": reason, "unit": "s", "fie_simultaneous": None}
    if reason:
        return out
    dlo, dhi = right.lower_s - left.upper_s, right.upper_s - left.lower_s
    relation: Relation = "left-before" if dlo > 1e-12 else "right-before" if dhi < -1e-12 else "overlap-unresolved"
    out.update(relation=relation, delta_lower_s=dlo, delta_upper_s=dhi,
               reason="observed_motion_order_only" if relation != "overlap-unresolved" else "intervals_overlap_or_touch")
    return out


def observable_delay(reference: OnsetInterval | None, delayed: OnsetInterval | None, *, same_event_confirmed=False) -> dict:
    """Difference of two independently timed *observable* events (delayed-reference).

    The caller must independently establish association with the same episode.
    A tone near an overlay time is insufficient. Even an accepted offset cannot
    identify hidden blade/body contact, electrical registration, or attack onset.
    """
    reason = _comparable(reference, delayed)
    if not same_event_confirmed:
        reason = "same_event_association_not_established"
    out = {"status": "unknown", "lower_s": None, "upper_s": None, "unit": "s",
           "reason": reason, "hidden_contact_time_identified": False}
    if reason:
        return out
    out.update(status="estimated_observable_offset", lower_s=delayed.lower_s - reference.upper_s,
               upper_s=delayed.upper_s - reference.lower_s, reason="conditional_on_event_association_and_clock")
    return out
