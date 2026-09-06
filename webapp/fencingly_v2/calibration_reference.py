"""Opt-in reference geometry diagnostics, not a replacement for calibration.py.

A projected articulated chain is NOT standing stature. User-supplied stature gives
only a conditional local scale. A ground homography cannot measure a head/hip's
height, and background registration by itself supplies no metric scale. Callers
must identify marks and camera scope; clock starts never create ground anchors.
All uncertainty below is dispersion/assumption sensitivity, not a calibrated CI.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Estimate:
    value: float | None
    unit: str
    source: str
    status: str
    n: int
    denominator: int
    uncertainty: dict[str, Any] = field(default_factory=dict)
    reference_ids: tuple[str, ...] = ()

    @property
    def coverage(self) -> float:
        return self.n / self.denominator if self.denominator else 0.0

    def as_dict(self) -> dict:
        return {**asdict(self), "coverage": self.coverage}


def _bool_mask(mask, shape, name):
    a = np.asarray(mask)
    if a.shape != shape or not np.isin(a, (0, 1)).all():
        raise ValueError(f"{name} must be a boolean mask of shape {shape}")
    return a.astype(bool)


def projected_chain(poses, image_size, *, observed, confidence=0.5) -> dict:
    """Same-frame, complete ipsilateral shoulder-hip-knee-ankle chains in px.

    poses: (T,17,3), raw image [x/W,y/H,confidence]; observed: (T,17).
    No interpolation, temporal mixing of segments, or confidence-as-observation.
    The bilateral mean uses complete sides only; missing lengths stay NaN.
    Image translation/reflection and in-plane rotation preserve chain length;
    out-of-plane rotation does NOT. Input arrays are never modified.
    """
    p = np.asarray(poses, dtype=float)
    size = np.asarray(image_size, dtype=float)
    if p.ndim != 3 or p.shape[1:] != (17, 3):
        raise ValueError("poses must have shape (T,17,3)")
    if size.shape != (2,) or not np.isfinite(size).all() or (size <= 0).any():
        raise ValueError("image_size must be positive (width,height)")
    if not np.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("confidence must lie in [0,1]")
    seen = _bool_mask(observed, p.shape[:2], "observed")
    good = seen & np.isfinite(p).all(-1) & (p[..., 2] >= confidence)
    xy = p[..., :2] * size
    sides = np.full((len(p), 2), np.nan)
    for i, joints in enumerate(((5, 11, 13, 15), (6, 12, 14, 16))):
        lengths = np.linalg.norm(np.diff(xy[:, joints], axis=1), axis=-1)
        valid = good[:, joints].all(-1) & (lengths > 0).all(-1)
        sides[valid, i] = lengths[valid].sum(-1)
    count = np.isfinite(sides).sum(1)
    chain = np.divide(np.nansum(sides, axis=1), count,
                      out=np.full(len(p), np.nan), where=count > 0)
    return {"values": chain, "sides": sides, "valid": count > 0,
            "complete_sides": count, "unit": "px", "source": "observed_projected_chain",
            "status": "projected_not_stature", "n": int((count > 0).sum()),
            "denominator": len(p), "coverage": float((count > 0).mean()) if len(p) else 0.0}


def robust_positive(values, *, unit, source, min_n=3, z=3.5, log_floor=0.01):
    """Log-median and scaled MAD, rejecting outliers rather than clipping them.

    Returns (Estimate, accepted_mask). Frames are correlated, not independent
    statistical replicates. A zero MAD still rejects gross isolated outliers.
    """
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or min_n < 1 or not unit or not source:
        raise ValueError("one-dimensional values, provenance and min_n>=1 required")
    if not np.isfinite([z, log_floor]).all() or z <= 0 or log_floor <= 0:
        raise ValueError("z and log_floor must be finite and positive")
    good = np.isfinite(a) & (a > 0)
    keep = np.zeros(len(a), bool)
    mad = None
    if good.any():
        logs = np.log(a[good])
        med = np.median(logs)
        mad0 = 1.4826 * np.median(abs(logs - med))
        keep[good] = abs(logs - med) <= z * max(float(mad0), log_floor)
        if keep.any():
            med = float(np.median(np.log(a[keep])))
            mad = float(1.4826 * np.median(abs(np.log(a[keep]) - med)))
    n = int(keep.sum())
    value = float(np.exp(np.median(np.log(a[keep])))) if n >= min_n else None
    estimate = Estimate(value, unit, source, "conditional" if value is not None else "insufficient_support",
                        n, len(a), {"kind": "within_clip_dispersion_not_accuracy_or_CI",
                                    "log_mad": mad, "finite_positive": int(good.sum()),
                                    "rejected_outliers": int(good.sum()) - n,
                                    "invalid_or_missing": int((~good).sum())})
    return estimate, keep


def anthropometric_scale(chain: Estimate, height_m: float, *, reference_id: str,
                         reference_source: str, chain_fraction=0.779,
                         fraction_bounds=(0.70, 0.86), projection_bounds=(0.75, 1.0)) -> Estimate:
    """Conditional m/px; not a ground-plane calibration or independent recovery.

    For projected length Lpx = fraction * stature * projection_factor / scale,
    scale = fraction * stature * projection_factor / Lpx. Point estimate assumes
    factor=1. Bounds vary model assumptions only (not height/pose/lens errors).
    """
    bounds = np.asarray([*fraction_bounds, *projection_bounds], float)
    if (chain.unit != "px" or not np.isfinite(height_m) or height_m <= 0
            or not reference_id or not reference_source or bounds.shape != (4,)
            or not np.isfinite(bounds).all() or not 0 < fraction_bounds[0] <= chain_fraction <= fraction_bounds[1] <= 1
            or not 0 < projection_bounds[0] <= projection_bounds[1] <= 1):
        raise ValueError("pixel chain, positive stature, reference provenance and valid model bounds required")
    valid = chain.value is not None and np.isfinite(chain.value) and chain.value > 0
    scale = height_m * chain_fraction / chain.value if valid else None
    sensitivity = ([height_m * fraction_bounds[0] * projection_bounds[0] / chain.value,
                    height_m * fraction_bounds[1] * projection_bounds[1] / chain.value] if valid else None)
    return Estimate(scale, "m/px", reference_source + "+anthropometric_assumption",
                    "reference_conditioned_local_scale" if valid else "insufficient_support",
                    chain.n, chain.denominator,
                    {"kind": "assumption_sensitivity_not_CI", "bounds": sensitivity,
                     "chain_fraction": chain_fraction, "fraction_bounds": list(fraction_bounds),
                     "projection_bounds": list(projection_bounds),
                     "omitted": ["reference_height_error", "systematic_pose_error", "lens_distortion", "depth_transfer"],
                     "chain_log_mad": chain.uncertainty.get("log_mad")},
                    tuple(dict.fromkeys((*chain.reference_ids, reference_id))))


def compare_reference(estimate: Estimate, reference_value: float, *, reference_id: str,
                      unit: str, independently_verified: bool) -> dict:
    """Separate numerical consistency from error against an independent reference.

    Calibration lineage must propagate in Estimate.reference_ids. An observation
    used to set scale cannot also validate it, even if evaluated on another frame.
    """
    if not reference_id or not np.isfinite(reference_value) or unit != estimate.unit:
        raise ValueError("reference id, finite reference and matching units required")
    out = {"unit": unit, "source": estimate.source, "n": estimate.n,
           "coverage": estimate.coverage, "reference_id": reference_id,
           "signed_deviation": None, "absolute_error": None, "status": "unavailable"}
    if reference_id in estimate.reference_ids:
        out["status"] = "reference_reused_for_calibration_not_validation"
    elif estimate.value is not None and np.isfinite(estimate.value):
        out["signed_deviation"] = estimate.value - reference_value
        if independently_verified:
            out.update(status="independent_reference_comparison",
                       absolute_error=abs(out["signed_deviation"]))
        else:
            out["status"] = "consistency_only_unverified_reference"
    return out


def fit_ground_map(image_xy, plane_xy, *, reference_ids, source, camera_id,
                   marks_identified=False, transverse_unit="width_fraction",
                   reprojection_threshold_px=3.0) -> dict:
    """Image -> ground [longitudinal metres, transverse unit] from identified marks.

    For unknown piste width, four intersections of two identified transverse
    marks with two parallel longitudinal guides define metres along the piste
    and a transverse *fraction*, NOT 2D metric distance. Use (X,0)/(X,1) for the
    guides. At least four noncollinear point correspondences are necessary; a
    clock, body prior or an unidentified floor seam is not a correspondence.

    Fits inverse mapping with RANSAC so its residual threshold is in image px.
    The caller must scope camera_id to a registered frame/unchanged camera.
    Residuals at fitted anchors are fitting residuals, not independent accuracy.
    """
    import cv2

    xy, world = np.asarray(image_xy, float), np.asarray(plane_xy, float)
    if xy.shape != world.shape or xy.ndim != 2 or xy.shape[1:] != (2,):
        raise ValueError("corresponding arrays must have shape (N,2)")
    if transverse_unit not in ("m", "width_fraction"):
        raise ValueError("transverse_unit must explicitly be m or width_fraction")
    if not np.isfinite(reprojection_threshold_px) or reprojection_threshold_px <= 0:
        raise ValueError("positive pixel residual threshold required")
    n = len(xy)
    out = {"matrix": None, "image_hull": None, "unit": ["m", transverse_unit],
           "source": source, "camera_id": camera_id, "reference_ids": list(reference_ids),
           "status": "not_identifiable", "n": 0, "denominator": n, "coverage": 0.0,
           "uncertainty": {"kind": "unavailable_without_identified_ground_anchors"}}
    if (not marks_identified or not source or not camera_id or len(reference_ids) != n
            or not all(reference_ids) or len(set(reference_ids)) != n or n < 4):
        out["reason"] = "at_least_four_identified_distinct_ground_correspondences_required"
        return out
    if (not np.isfinite(xy).all() or not np.isfinite(world).all()
            or np.linalg.matrix_rank(xy - xy.mean(0)) < 2
            or np.linalg.matrix_rank(world - world.mean(0)) < 2):
        out["reason"] = "nonfinite_or_degenerate_anchors"
        return out
    inverse, inliers = cv2.findHomography(world, xy, cv2.RANSAC,
                                        reprojection_threshold_px, maxIters=2000, confidence=0.995)
    if inverse is None or inliers is None or not np.isfinite(inverse).all() or np.linalg.cond(inverse) > 1e12:
        out["reason"] = "singular_or_ill_conditioned_mapping"
        return out
    keep = inliers.ravel().astype(bool)
    if keep.sum() < 4:
        out["reason"] = "insufficient_inliers"
        return out
    homogeneous = np.column_stack((world, np.ones(n))) @ inverse.T
    predicted = homogeneous[:, :2] / homogeneous[:, 2:3]
    residual = np.linalg.norm(predicted - xy, axis=1)
    matrix = np.linalg.inv(inverse)
    hull = cv2.convexHull(xy[keep].astype(np.float32)).reshape(-1, 2)
    out.update(matrix=matrix, image_hull=hull, inliers=keep, residual_px=residual,
               status="conditional_identified_ground_reference", n=int(keep.sum()),
               coverage=float(keep.mean()),
               uncertainty={"kind": "anchor_fit_residual_not_accuracy_or_CI",
                            "rms_px": float(np.sqrt(np.mean(residual[keep] ** 2))),
                            "rejected_anchors": int((~keep).sum()),
                            "unmodelled": ["mark_identity", "manual_pick_error", "lens_distortion", "nonplanarity"]})
    return out


def project_ground(points_px, mapping, *, point_kind, camera_id) -> dict:
    """Project only declared ground contacts inside the inlier anchor hull.

    No extrapolation, no silent transfer to another camera, no clipping. Head,
    hip and anatomical ankle coordinates are not ground contacts. A caller may
    annotate an actual sole contact instead, with explicit picking uncertainty.
    """
    points = np.asarray(points_px, float)
    if points.ndim != 2 or points.shape[1:] != (2,):
        raise ValueError("points_px must have shape (N,2)")
    values = np.full_like(points, np.nan)
    valid = np.zeros(len(points), bool)
    out = {"values": values, "valid": valid, "unit": mapping["unit"],
           "source": mapping["source"], "status": "not_identifiable", "n": 0,
           "denominator": len(points), "coverage": 0.0, "uncertainty": mapping["uncertainty"]}
    if (point_kind != "ground_contact" or camera_id != mapping.get("camera_id")
            or mapping.get("matrix") is None):
        out["reason"] = "ground_contacts_and_registered_camera_and_mapping_required"
        return out
    hull = mapping["image_hull"]
    edges = np.roll(hull, -1, axis=0) - hull
    delta = points[:, None] - hull[None]
    cross = edges[None, :, 0] * delta[..., 1] - edges[None, :, 1] * delta[..., 0]
    inside = (cross >= -1e-4).all(1) | (cross <= 1e-4).all(1)
    hp = np.column_stack((points, np.ones(len(points)))) @ mapping["matrix"].T
    # Homogeneous denominator tolerance must be invariant to H's arbitrary scale.
    row_norm = np.linalg.norm(mapping["matrix"][2])
    point_norm = np.linalg.norm(np.column_stack((points, np.ones(len(points)))), axis=1)
    valid[:] = inside & np.isfinite(hp).all(1) & (abs(hp[:, 2]) > 1e-12 * row_norm * point_norm)
    values[valid] = hp[valid, :2] / hp[valid, 2:3]
    out.update(status="conditional_ground_projection", n=int(valid.sum()),
               coverage=float(valid.mean()) if len(valid) else 0.0)
    return out


def interval_velocity(time_s, position, *, valid, segment_id, position_unit,
                      source, max_gap_s=0.2) -> dict:
    """Adjacent-interval finite differences, never bridging gaps/cuts or filling.

    Position may be (T,) or (T,D). Output is length T-1; no fake endpoint speed.
    For unregistered cameras px/s is apparent image motion, not athlete speed.
    Metres/s retain the scale/reference assumptions of the supplied positions.
    """
    t, x = np.asarray(time_s, float), np.asarray(position, float)
    ids = np.asarray(segment_id)
    if (t.ndim != 1 or x.ndim not in (1, 2) or len(x) != len(t) or ids.shape != t.shape
            or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)):
        raise ValueError("matching arrays and finite strictly increasing timestamps required")
    if position_unit not in ("m", "px", "image_width_fraction") or not source:
        raise ValueError("explicit supported position unit and source required")
    if not np.isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError("max_gap_s must be positive")
    seen = _bool_mask(valid, t.shape, "valid")
    finite = np.isfinite(x) if x.ndim == 1 else np.isfinite(x).all(1)
    good = seen & finite & np.isfinite(ids) & (ids >= 0)
    dt = np.diff(t)
    keep = good[:-1] & good[1:] & (ids[:-1] == ids[1:]) & (dt <= max_gap_s + 1e-9)
    result = np.full_like(np.diff(x, axis=0), np.nan)
    dx = np.diff(x, axis=0)
    result[keep] = dx[keep] / (dt[keep] if x.ndim == 1 else dt[keep, None])
    return {"values": result, "valid": keep, "time_mid_s": (t[:-1] + t[1:]) / 2,
            "unit": position_unit + "/s", "source": source,
            "status": "conditional_interval_velocity", "n": int(keep.sum()),
            "denominator": len(keep), "coverage": float(keep.mean()) if len(keep) else 0.0,
            "uncertainty": {"kind": "not_estimated", "gaps_and_cuts_bridged": False,
                            "note": "pose, camera and scale errors remain; no speed clipping"}}
