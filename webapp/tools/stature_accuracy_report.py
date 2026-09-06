"""Accuracy report for the algorithm-estimated stature (fencingly_v2.stature).

Two independent modes, both self-contained:

  --sensitivity            No corpus needed. Builds poses at a KNOWN scale and a KNOWN stature and measures how much
                           each assumption moves the answer (R_ALL, ALLEZ_HIP_M, out-of-plane projection, keypoint
                           noise) plus the exact round trip against calibration.body_scale. These are the numbers
                           baked into stature.SENSITIVITY; run it to reproduce or refresh them.

  --index/--npz            The real corpus (Colab). Estimates the stature of every fencer from height-free piste
                           geometry only, and compares it with the declared reference heights, stating for each
                           comparison whether it is independent validation or circular reuse of the calibration input
                           (calibration_reference.compare_reference decides, not this script).

What the corpus run CAN establish: coverage (what fraction of clips start on the guard lines), the between-clip,
between-bout and between-tournament dispersion of the estimator, its left/right internal agreement, and agreement
with whatever independent heights exist. What it CANNOT establish on its own: accuracy against a measured stature.

Two reference classes, kept apart on purpose:
  * user_declared  (data/reference_heights.json) - typed in, unverified, and ALSO used to fix the metric scale on
                   clips without allez support. compare_reference() therefore refuses it: it cannot validate what it
                   calibrated. Two athletes is not a validation sample either.
  * fie_published  (data/fie_reference.json, consumed only if present) - a documented federation record, never fed
                   back as a scale prior, so it is outside the calibration lineage and can validate. FIE publishes a
                   height for only about 13 % of athletes, so this set is small and is not a random sample of the
                   corpus; "independent" here means "outside the calibration lineage", not "measured under control".

Constants come from stature.calibration_constants(): the literature defaults, or an empirically fitted
data/stature_calibration.json if one has been dropped in. The report echoes which was used.

Usage
    python -B tools/stature_accuracy_report.py --sensitivity
    python -B tools/stature_accuracy_report.py --index data/npz/index.csv --npz data/npz \
        --references data/reference_heights.json --fie-reference data/fie_reference.json \
        --output stature_accuracy.json
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fencingly_v2 import calibration as CAL, dataset as D, stature as SA  # noqa: E402
from fencingly_v2.calibration_reference import Estimate  # noqa: E402

WIDTH, HEIGHT = 1920, 1080
ASPECT = WIDTH / HEIGHT
M_PER_X = 6.0
STATURE = 1.77


# ----------------------------------------------------------------------------------------------- synthetic geometry
def _chain(stature=STATURE, crouch_deg=35.0):
    torso, femur, tibia = CAL.R_TORSO * stature, CAL.R_FEMUR * stature, CAL.R_TIBIA * stature
    theta = math.radians(crouch_deg)
    ankle = np.zeros(3)
    knee = ankle + [-math.sin(theta) * tibia, math.cos(theta) * tibia, 0.0]
    hip = knee + [math.sin(theta) * femur, math.cos(theta) * femur, 0.0]
    shoulder = hip + [math.sin(math.radians(12)) * torso, math.cos(math.radians(12)) * torso, 0.0]
    return np.stack([shoulder, hip, knee, ankle])


def _project(points, yaw_deg=0.0, pitch_deg=0.0):
    yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
    ry = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]])
    rx = np.array([[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]])
    return (points @ ry.T @ rx.T)[:, :2]


def _pose(chain, x0, facing, frames, jitter_px=0.0, seed=0):
    poses = np.full((frames, 17, 3), np.nan, np.float32)
    poses[..., 2] = 0.9
    x = x0 + facing * chain[:, 0] / M_PER_X
    y = 0.85 - chain[:, 1] / (M_PER_X / ASPECT)
    for joints, index in (((5, 6), 0), ((11, 12), 1), ((13, 14), 2), ((15, 16), 3)):
        for joint in joints:
            poses[:, joint, 0], poses[:, joint, 1] = x[index], y[index]
    poses[:, 0, 0], poses[:, 0, 1] = x[0], y[0] - 0.05
    if jitter_px:
        rng = np.random.default_rng(seed)
        poses[:, :, 0] += rng.normal(0, jitter_px / WIDTH, poses[:, :, 0].shape)
        poses[:, :, 1] += rng.normal(0, jitter_px / HEIGHT, poses[:, :, 1].shape)
    return poses


def _recover(chain, jitter_px=0.0, seed=0, frames=40, m_per_x=M_PER_X):
    poses = _pose(chain, .35, +1, frames, jitter_px, seed)
    return SA.stature_from_segments(CAL.body_segments(poses, ASPECT)["seg_sum"], ASPECT, m_per_x)


def sensitivity_report(seed=7, repeats=200) -> dict:
    """Every number here is measured, not assumed. Bias is relative to a KNOWN synthetic stature."""
    base = _chain()
    exact = _recover(base)
    # Exact inverse of calibration.body_scale on the same poses.
    poses = np.stack([_pose(base, .35, +1, 40), _pose(base, .65, -1, 40)], axis=1)
    forward = CAL.body_scale(poses, ASPECT, {s: (STATURE, "fie") for s in CAL.SIDES})["m_per_x"]
    round_trip = SA.stature_from_segments(CAL.body_segments(poses[:, 0], ASPECT)["seg_sum"], ASPECT, forward)
    report = {"schema": "fencingly.stature-sensitivity.v1", "true_stature_m": STATURE, "m_per_x": M_PER_X,
              "image_size": [WIDTH, HEIGHT],
              "round_trip": {"body_scale_m_per_x": round(float(forward), 6), "recovered_stature_m": round(float(round_trip), 6),
                             "relative_error": round(float(round_trip / STATURE - 1), 8),
                             "meaning": "exact algebraic inverse; a nonzero value here is a bug, not a measurement error"},
              "in_plane_no_noise": {"recovered_stature_m": round(float(exact), 6),
                                    "relative_error": round(float(exact / STATURE - 1), 8)},
              "terms": {}}
    report["terms"]["r_all_interindividual"] = {
        "assumption": "R_ALL (Drillis & Contini rigid-segment fraction of stature)", "nominal": CAL.R_ALL,
        "sweep": [{"r_all": value, "factor": round(CAL.R_ALL / value, 6), "stature_m": round(STATURE * CAL.R_ALL / value, 4)}
                  for value in (0.70, 0.74, CAL.R_ALL, 0.82, 0.86)],
        "note": "stature is inversely proportional to R_ALL; this term does not shrink with more clips"}
    report["terms"]["allez_hip_m_systematic"] = {
        "assumption": "ALLEZ_HIP_M (hip-to-hip distance on the guard lines)", "nominal": CAL.ALLEZ_HIP_M,
        "sweep": [{"hip_m": round(CAL.ALLEZ_HIP_M * k, 3), "factor": k, "stature_m": round(STATURE * k, 4)}
                  for k in (0.92, 1.0, 1.08)],
        "note": "the height-free scale is exactly proportional to this length; +-8 % is the documented systematic"}
    report["terms"]["out_of_plane_foreshortening"] = {
        "assumption": "camera off the sagittal plane (yaw) and above the piste (elevation)",
        "sweep": [{"yaw_deg": yaw, "pitch_deg": pitch,
                   "stature_m": round(float(_recover(_project(_chain(), yaw, pitch))), 4),
                   "relative_bias": round(float(_recover(_project(_chain(), yaw, pitch)) / STATURE - 1), 4)}
                  for yaw, pitch in ((0, 0), (10, 5), (20, 10), (30, 15), (40, 20))],
        "note": "one-sided NEGATIVE bias; the p75 over time recovers the most in-plane frames but not all of it"}
    noise = []
    for sigma in (0.0, 1.0, 2.0, 4.0, 8.0):
        values = np.array([_recover(base, sigma, seed + i) for i in range(repeats)])
        noise.append({"sigma_px": sigma, "median_stature_m": round(float(np.median(values)), 4),
                      "relative_bias": round(float(np.median(values) / STATURE - 1), 4),
                      "relative_sd": round(float(values.std() / STATURE), 4)})
    report["terms"]["pose_noise_p75_bias"] = {
        "assumption": "isotropic keypoint noise", "sweep": noise, "repeats": repeats,
        "note": "the p75 of femur/tibia over time is an order statistic, so noise biases the answer UPWARD"}
    report["published_sensitivity"] = SA.SENSITIVITY
    report["combined_envelope"] = SA.assumption_sensitivity(STATURE, height_free=True)
    report["claim"] = ("The synthetic round trip proves the algebra and the aspect handling. The sweeps quantify "
                       "assumption sensitivity. Neither establishes accuracy on real video: no measured athlete "
                       "stature is involved anywhere in this mode.")
    return report


# ----------------------------------------------------------------------------------------------- corpus evaluation
def _references(path) -> dict:
    """User-declared heights. These also FIX THE SCALE on clips without allez support, so they are calibration input:
    comparing an estimate against them is circular and compare_reference must refuse it."""
    if path is None:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != "fencingly.reference-heights.v1":
        raise ValueError("Unsupported reference schema; refuse to guess its semantics")
    return {str(item["name"]): {**item, "reference_class": "user_declared", "used_as_scale_prior": True}
            for item in data.get("observations", []) if item.get("name")}


def _height_m(value):
    try:
        height = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(height):
        return None
    height = height / 100.0 if height > 3 else height
    return height if 1.30 <= height <= 2.30 else None


def _fie_heights(names, path=None, *, verified=True, weapon="foil") -> tuple[dict, dict]:
    """Heights published by FIE for the given corpus names: an INDEPENDENT set, never fed back as a scale prior.

    Consumes fencingly_v2.fie_reference if it is installed; the module and data/fie_reference.json are optional and
    the run simply has no independent validation set without them. fie_reference.by_name refuses homonyms rather
    than picking the first match, so an ambiguous name yields no reference instead of a wrong one.
    """
    coverage = {"available": False, "reason": "fie_reference_module_unavailable", "queried_names": len(set(names)),
                "matched_athletes": 0, "with_height": 0, "weapon_filter": weapon}
    try:
        from fencingly_v2 import fie_reference as FR                                     # optional, late import
    except Exception as exc:                                                             # noqa: BLE001
        coverage["reason"] = repr(exc)[:160]
        return {}, coverage
    try:
        reference = FR.load_reference(path)
    except Exception as exc:                                                             # noqa: BLE001
        coverage["reason"] = repr(exc)[:160]
        return {}, coverage
    if not getattr(reference, "available", False):
        coverage["reason"] = getattr(reference, "reason", "reference_unavailable")
        return {}, coverage
    coverage.update(available=True, reason=None, embedded=reference.coverage())
    out = {}
    for name in sorted({str(value) for value in names if isinstance(value, str) and value.strip()}):
        record = reference.by_name(name, weapon=weapon) or reference.by_name(name)
        if record is None:
            continue
        coverage["matched_athletes"] += 1
        height = _height_m(record.get("height"))
        if height is None:
            continue
        coverage["with_height"] += 1
        out[name] = {"name": name, "height_m": height, "source_kind": "fie_published",
                     "independently_verified_here": bool(verified), "reference_class": "fie_published",
                     "used_as_scale_prior": False, "fie_id": record.get("fie_id"), "fie_name": record.get("name"),
                     "verification_meaning": "documented federation record outside this estimator's calibration "
                                             "lineage; self-reported to FIE, not a height measured here"}
    return out, coverage


def _estimate_dict(estimate: Estimate) -> dict:
    return {**asdict(estimate), "coverage": estimate.coverage, "reference_ids": list(estimate.reference_ids)}


def corpus_report(index_csv, npz_dir, *, references=None, fie_reference=None, fie_verified=True,
                  limit=None, min_clips=SA.MIN_CLIPS, verbose=True) -> dict:
    """Per-clip height-free stature over the corpus, aggregated per fencer, then compared with two reference classes.

    user_declared (reference_heights.json) also fixes the scale, so it is calibration input and cannot validate.
    fie_published (data/fie_reference.json, ~13 % of athletes) is never used as a prior, so it can.
    """
    index_csv, npz_dir = Path(index_csv), Path(npz_dir)
    index = pd.read_csv(index_csv, low_memory=False)
    reference_map = _references(references)
    # Only the user-declared heights become scale priors; their provenance travels into the estimate's lineage so a
    # reference that fixed the scale cannot later validate it. The FIE set is deliberately kept out of the priors.
    fie_heights = {name: item["height_m"] for name, item in reference_map.items() if item.get("height_m")}
    height_ids = {name: f"reference_heights:{name}" for name in reference_map}
    if verbose:
        print(f"[1/3] pooling height-free (allez) scales per bout/tournament over {len(index)} index rows", flush=True)
    groups = SA.group_allez_map(SA.height_free_scales(index_csv, npz_dir, fie_heights=fie_heights, verbose=False))
    rows, failures = [], []
    usable = index[index.get("status").astype(str).isin(["ok", "cached"])] if "status" in index else index
    if limit:
        usable = usable.head(int(limit))
    if verbose:
        print(f"[2/3] estimating stature on {len(usable)} clips ({len(groups)} pooled height-free groups)", flush=True)
    for _, record in usable.iterrows():
        path = npz_dir / f"{record['clip_id']}.npz"
        if not path.is_file():
            continue
        row = record.to_dict()
        try:
            sample = D.load_sample(path)
            scale = CAL.clip_scale(sample, row, fie_heights)
            names = {"L": row.get("fotl_name"), "R": row.get("fotr_name")}
            ids = {side: height_ids.get(str(names[side])) for side in CAL.SIDES}
            result = SA.clip_anthropometry(sample, row, scale=scale, group_allez=groups,
                                           height_reference_ids={k: v for k, v in ids.items() if v})
        except Exception as exc:                                                        # noqa: BLE001
            failures.append({"clip_id": row.get("clip_id"), "error": repr(exc)[:200]})
            continue
        for side in CAL.SIDES:
            item = result[side]
            rows.append({"clip_id": row.get("clip_id"), "bout_id": row.get("bout_id"), "tournament_id": row.get("tournament_id"),
                         "side": side, "fencer_name": names[side], "gender": row.get("gender"), "weapon": row.get("weapon"),
                         **{key: item[key] for key in ("stature_m", "leg_length_m", "torso_length_m", "circular_stature_m",
                                                       "height_free", "scale_source", "seg_frames", "implausible")},
                         "an_scale_height_free": item["height_free"], "an_stature_m": item["stature_m"],
                         "an_leg_length_m": item["leg_length_m"], "an_torso_length_m": item["torso_length_m"],
                         "an_circular_stature_m": item["circular_stature_m"], "an_scale_source": item["scale_source"],
                         "an_reference_ids": "|".join(item["reference_ids"]),
                         "allez_lag_s": result["scale"]["allez_lag_s"], "group_kind": result["scale"]["group_kind"]})
    clips = pd.DataFrame(rows)
    corpus_names = sorted({str(value) for value in clips.get("fencer_name", pd.Series(dtype=object)).dropna()})
    published, fie_coverage = _fie_heights(corpus_names, fie_reference, verified=fie_verified)
    if verbose:
        print(f"[3/3] aggregating {len(clips)} clip-fencer records; {len(published)} FIE-published heights matched",
              flush=True)
    fencers, comparisons = [], []
    for name, group in clips.dropna(subset=["fencer_name"]).groupby("fencer_name"):
        records = group.to_dict("records")
        aggregated = SA.fencer_anthropometrics(records, denominator=len(records))
        entry = {"fencer_name": name, "clips": len(records),
                 **{key: _estimate_dict(aggregated[key]) for key in ("stature_m", "leg_length_m", "torso_length_m")},
                 "coverage": aggregated["coverage"], "circular_check": aggregated["circular_check"],
                 "bouts": int(group.bout_id.nunique()), "tournaments": int(group.tournament_id.nunique()),
                 "between_bout_log_mad": _between(group, "bout_id"),
                 "between_tournament_log_mad": _between(group, "tournament_id"),
                 "side_agreement_log": _side_agreement(group)}
        fencers.append(entry)
        for reference in (published.get(str(name)), reference_map.get(str(name))):
            if reference is None:
                continue
            for label, estimate in (("height_free_estimate", aggregated["stature_m"]),
                                    ("stature_conditioned_estimate", aggregated["circular_estimate"])):
                verdict = SA.reference_comparison(estimate, reference)
                if verdict is None:
                    continue
                comparisons.append({"fencer_name": name, "estimator": label,
                                    "reference_class": reference.get("reference_class", "unknown"),
                                    "used_as_scale_prior": bool(reference.get("used_as_scale_prior")), **verdict,
                                    "independent_validation": verdict["status"] == "independent_reference_comparison",
                                    "n_clips": estimate.n, "coverage": estimate.coverage})
    total = len(clips)
    free = int(clips.height_free.sum()) if total else 0
    report = {"schema": "fencingly.stature-accuracy.v1", "source_version": SA.SOURCE_VERSION,
              "inputs": {"index_csv": index_csv.name, "npz_dir": npz_dir.name, "clips_indexed": int(len(usable)),
                         "clip_fencer_records": total, "load_failures": len(failures),
                         "user_declared_references": sorted(reference_map),
                         "fie_published_heights": len(published), "fie_reference_coverage": fie_coverage,
                         "fie_published_matched": sorted(published),
                         "fie_treated_as_verified": bool(fie_verified),
                         "reference_policy": "user-declared heights fix the scale and therefore cannot validate it; "
                                             "FIE-published heights are never used as priors and are the validation set"},
              "calibration_constants": {k: v for k, v in SA.calibration_constants().items() if k != "path"},
              "coverage": {"clip_fencer_records_height_free": free,
                           "fraction_height_free": round(free / total, 4) if total else 0.0,
                           "own_allez": int((clips.scale_source == SA.CLIP_ALLEZ).sum()) if total else 0,
                           "pooled_group_allez": int((clips.scale_source == SA.GROUP_ALLEZ).sum()) if total else 0,
                           "implausible_rejected": int(clips.implausible.sum()) if total else 0,
                           "fencers": len(fencers),
                           "fencers_with_a_value": sum(1 for f in fencers if f["stature_m"]["value"] is not None)},
              "fencers": sorted(fencers, key=lambda item: -item["clips"])[:200],
              "reference_comparisons": comparisons,
              "assumption_sensitivity": SA.SENSITIVITY,
              "failures": failures[:50]}
    report["claim"] = _claim(report)
    return report


def _between(group, column) -> float | None:
    values = group.dropna(subset=["stature_m"]).groupby(column).stature_m.median().to_numpy(float)
    if len(values) < 3 or not (values > 0).all():
        return None
    logs = np.log(values)
    return round(float(1.4826 * np.median(np.abs(logs - np.median(logs)))), 6)


def _side_agreement(group) -> float | None:
    """|log ratio| between the two image sides of the same fencer; a camera/scale artefact indicator, not accuracy."""
    pivot = group.dropna(subset=["stature_m"]).pivot_table(index="clip_id", columns="side", values="stature_m")
    if not {"L", "R"} <= set(pivot.columns) or len(pivot.dropna()) < 3:
        return None
    ratio = np.log(pivot.dropna()["L"] / pivot.dropna()["R"]).abs()
    return round(float(np.median(ratio)), 6)


def _claim(report: dict) -> str:
    comparisons = report["reference_comparisons"]
    independent = [c for c in comparisons if c["independent_validation"]]
    circular = [c for c in comparisons if c["status"] == "reference_reused_for_calibration_not_validation"]
    consistency = [c for c in comparisons if c["status"] == "consistency_only_unverified_reference"]
    errors = [abs(c["absolute_error"]) for c in independent if c.get("absolute_error") is not None]
    accuracy = ""
    if errors:
        athletes = len({c["fencer_name"] for c in independent})
        accuracy = (f" Independent set (FIE-published heights, never used as priors): n = {athletes} athletes, "
                    f"median |deviation| {float(np.median(errors)):.3f} m, mean {float(np.mean(errors)):.3f} m, "
                    f"max {max(errors):.3f} m. That is agreement with a self-reported federation record, not with a "
                    f"measured stature, and FIE publishes a height for only about 13 % of athletes, so it is not a "
                    f"random sample of the corpus.")
    return (f"Coverage: {report['coverage']['fraction_height_free']:.1%} of clip-fencer records have a height-free "
            f"piste-geometry scale ({report['coverage']['own_allez']} own allez, "
            f"{report['coverage']['pooled_group_allez']} pooled). Reference comparisons: {len(independent)} independent, "
            f"{len(consistency)} numerical-consistency-only against an unverified reference, {len(circular)} refused as "
            f"circular reuse of the calibration input.{accuracy} Without an independent reference set this run "
            f"establishes coverage, dispersion and internal agreement, NOT accuracy; a deviation from an unverified "
            f"user-supplied height is a deviation from that claim, not a measured error of the estimator.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sensitivity", action="store_true", help="synthetic sensitivity sweep; no corpus required")
    parser.add_argument("--index", help="index.csv of the pose corpus")
    parser.add_argument("--npz", help="directory with the <clip_id>.npz extractions")
    parser.add_argument("--references", help="reference_heights.json (user-declared; also used as scale priors)")
    parser.add_argument("--fie-reference", help="data/fie_reference.json (FIE-published heights; validation set)")
    parser.add_argument("--fie-unverified", action="store_true",
                        help="treat FIE-published heights as unverified, so deviations are consistency only")
    parser.add_argument("--limit", type=int, help="evaluate only the first N indexed clips")
    parser.add_argument("--output", type=Path, help="write the JSON report here (never overwrites)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if not args.sensitivity and not (args.index and args.npz):
        parser.error("choose --sensitivity or supply both --index and --npz")
    report = (sensitivity_report() if args.sensitivity
              else corpus_report(args.index, args.npz, references=args.references, fie_reference=args.fie_reference,
                                 fie_verified=not args.fie_unverified, limit=args.limit, verbose=not args.quiet))
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
