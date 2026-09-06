"""Automatic piste-geometry calibration: painted FIE marks -> identified ground anchors.

Supplies `calibration_reference.fit_ground_map` with correspondences that were
found automatically, and keeps that module's refusal semantics. Nothing here
invents an anchor: a detected floor seam, a piste-section join or an unmatched
bar is NOT a correspondence, and the identifier abstains instead of guessing.

Geometry used (FIE Technical Rules, Book 1, edition August 2026; the verbatim
clauses and the source URL are in `FIE_PISTE_GEOMETRY`):
  t.18.2 piste length 14 m, with a total tolerance of 4 cm on the whole length;
  t.19.1 centre line, drawn BROKEN, across the whole width;
  t.19.2 on-guard lines at 2 m each side of centre, across the whole width;
  t.19.3 rear limit lines at 7 m from centre, across the whole width;
  t.19.4 the last 2 m before each rear limit is merely DISTINGUISHED, preferably
         by colour, so no painted line at +-5 m may be assumed;
  t.18.1 combat area 1.50 m wide. Width is deliberately never used as a ruler:
         the visible strip edge is usually the conductive piste including the
         safety borders that t.18.3 excludes, and the widely quoted 1.50-2.00 m
         is either the pre-2021 width rule or the run-back extension (m.57.4).
The only ruler taken from the rules is the 4.00 m between the on-guard lines,
plus 7 m to a rear limit when one is visible.

Method. The two longitudinal piste boundaries are parallel on the ground, so a
homography mapping them to two parallel horizontal lines sends the longitudinal
vanishing point to infinity; the longitudinal coordinate in that rectified strip
is therefore AFFINE in metres, and equal metres become equal rectified pixels.
Transverse marks are found as ridge (bar) responses, scored by the fraction of
strip rows they cover, because t.19 requires every rule line to cross the whole
width -- that single rule-derived test removes shoes, cables and shadows. The
broken centre line is told from the solid ones by its run structure. Candidate
assignments of marks to rule positions are then fitted with two parameters and
must survive a residual test, a legal-length test and an ambiguity test.

Three tiers come out, each with its own status, and the weaker ones survive when
the stronger abstain:
  calibrated        identified marks -> `fit_ground_map` -> metres;
  vanishing line    piste band (plus any UNIDENTIFIED transverse marks) -> the
                    ground vanishing line -> a relative depth correction with no
                    absolute scale at all;
  abstain           neither.

What this does not do. It does not measure the piste, it assumes the rulebook
installation is correct to within its own tolerance. It does not certify that a
detected bar is paint. It returns no 2D metric distance: transverse position
stays a fraction between the detected guides. Agreement with another estimator
is agreement, not accuracy.
"""
from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from .calibration_reference import Estimate, fit_ground_map

FIE_PISTE_GEOMETRY: dict[str, Any] = {
    "source": {
        "document": "FIE Technical Rules, Book 1 (Rules for competitions)",
        "edition": "August 2026 (current at time of writing)",
        "url": "https://static.fie.org/uploads/40/204138-Technical%20rules%20August%202026%20ang.pdf",
        "index": "https://fie.org/fie/documents/rules",
        "retrieved": "2026-09-06",
        "also_checked": {
            "material_rules": ("Book m, August 2026, "
                               "https://static.fie.org/uploads/40/204157-book%20material%20August%202026%20ang.pdf"),
            "french_edition": ("Reglement technique, Decembre 2025 (newest French; no material or "
                               "numerical difference in t.18/t.19)"),
        },
    },
    "length_m": 14.0,                    # t.18.2
    "length_tolerance_m": 0.04,          # t.18.2, total over the whole length; new since Nov 2023
    "combat_width_m": 1.50,              # t.18.1  (NOT used as a ruler here)
    "centre_line_m": 0.0,                # t.19.1  broken line, full width
    "on_guard_line_m": 2.0,              # t.19.2  each side of centre
    "rear_limit_line_m": 7.0,            # t.19.3  each side of centre
    "warning_zone_start_m": 5.0,         # t.19.4  colour/visual distinction, NOT a required line
    "run_back_extension_m": (1.50, 2.00),  # m.57.4 Material Rules: per end, conductive piste 17-18 m
    "clauses": {
        "t.18.1": "The combat area of the piste is 1.50 meters wide.",
        "t.18.2": ("The piste is 14 metres long, with a total tolerance on the whole length of 4 cm, "
                   "so that each competitor, being placed at 2 metres from the centre line, has at "
                   "his disposal for retreating a total distance of 5 metres without it being "
                   "necessary for him to cross the rear limit of the piste with both feet."),
        "t.18.3": ("The conductive safety borders, indicated in Fig. 1, the diagram of the pistes for "
                   "poules, DE, finals and semi-finals, including the pistes already having safety "
                   "borders, do not form part of the piste."),
        "t.19": ("Five lines should be drawn very clearly on the piste at right angles to its length, "
                 "as follows: 1 one centre line which must be drawn as a broken line across the whole "
                 "width of the piste; 2 two on-guard lines at 2 metres on each side of the centre "
                 "line. These must be drawn across the whole width of the piste; 3 two lines at the "
                 "rear limits of the piste, which must be drawn across the whole width of the piste, "
                 "at a distance of 7 metres from the centre line. 4 In addition, the last 2 metres of "
                 "the piste before these rear limit lines must be clearly distinguished - if possible "
                 "by a different colour of piste - to make it easy for the fencers to be aware of "
                 "their position on the piste (see Figures 1 and 2)."),
        "m.57.4": ("Because the amount of wire which the spools can carry is limited, the conductive "
                   "piste is designed for use on a piste 14 m long; an extension of 1.50-2 m is added "
                   "at each end of the piste to allow the fencer crossing the rear limits of the piste "
                   "to retire on an even and unvarying surface. The conductive piste must therefore "
                   "have a length of 17-18 m."),
    },
    "notes": [
        "Only five transverse lines are required; a sixth transverse feature is a seam, a join, a "
        "shadow or a colour-zone boundary until proven otherwise.",
        "No painted line is required at +-5 m: t.19.4 mandates only that the last 2 m be clearly "
        "distinguished, preferably by colour. A detector keying on a mark there fails on compliant "
        "pistes, so +-5 m is deliberately absent from RULE_POSITIONS_M.",
        "The often-quoted 1.50-2.00 m piste WIDTH is the pre-2021 rule (t.13.1 Feb 2016, t.18.1 up to "
        "the Dec 2019 edition, superseded on 1 January 2021). In the rules in force, 1.50-2 m is the "
        "run-back EXTENSION per end (m.57.4), not a width.",
        "The visible strip edge is often the conductive piste including safety borders (Figure 1 shows "
        "0.25-0.50 m per side, figure only), i.e. 2.00-2.50 m total, not the 1.50 m combat area. That "
        "is why transverse position is reported as a fraction between the detected guides, never in "
        "metres, and why width is never used as a ruler.",
        "No FIE book specifies the width of the painted lines themselves.",
        "Wheelchair fencing is governed by IWAS/World Para Fencing on fixed frames and is out of scope.",
    ],
}

# World longitudinal positions (m from centre) a transverse mark may legitimately occupy.
RULE_POSITIONS_M: tuple[float, ...] = (-7.0, -2.0, 0.0, 2.0, 7.0)
ON_GUARD_SEPARATION_M = 2 * FIE_PISTE_GEOMETRY["on_guard_line_m"]     # 4.00 m, the actual ruler

# --- detector defaults -------------------------------------------------------------------------
RECT_W, RECT_H = 1200, 160          # rectified strip size (px); H small keeps the shear model valid
MIN_BAND_FRAC, MAX_BAND_FRAC = 0.045, 0.45     # piste band height as a fraction of image height
SYMMETRY_TOL = 0.06                # |dL-dR| / mean(dL,dR) allowed for an on-guard pair
RULE_TOL_M = 0.45                  # a further mark must land this close to a rule position
MIN_MARK_SEP_FRAC = 0.02           # merge mark peaks closer than this (fraction of rectified width)


def _f(x, nd=4):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if not math.isfinite(v) else round(v, nd)


# ------------------------------------------------------------------------------- clip -> clean plate
def read_frames(path, *, max_frames=600):
    """Decode up to `max_frames` BGR frames plus the container fps."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames, float(fps if fps and 5 < fps < 130 else 30.0)


def shot_segments(frames, *, thr=0.55):
    """Split on hard cuts (broadcast replays) using normalised small-frame correlation."""
    import cv2

    small = [cv2.cvtColor(cv2.resize(f, (64, 36)), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
    z = [(s - s.mean()) / (s.std() + 1e-6) for s in small]
    corr = np.array([1.0] + [float((z[i - 1] * z[i]).mean()) for i in range(1, len(z))])
    bounds = [0] + [int(i) for i in np.where(corr < thr)[0]] + [len(frames)]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)], corr


def _global_motion(ref, cur, *, band=(0.25, 0.92), min_resp=0.08, nx=4, ny=2):
    """Similarity ref->cur from tiled phase correlation; None when unreliable (cut, zoom, blur)."""
    import cv2

    h, w = ref.shape[:2]
    y0, y1 = int(band[0] * h), int(band[1] * h)
    src, dst = [], []
    for j in range(ny):
        for i in range(nx):
            a, b = y0 + (y1 - y0) * j // ny, y0 + (y1 - y0) * (j + 1) // ny
            c, d = w * i // nx, w * (i + 1) // nx
            if d - c < 32 or b - a < 32:
                continue
            g0 = cv2.cvtColor(ref[a:b, c:d], cv2.COLOR_BGR2GRAY).astype(np.float32)
            g1 = cv2.cvtColor(cur[a:b, c:d], cv2.COLOR_BGR2GRAY).astype(np.float32)
            (sx, sy), resp = cv2.phaseCorrelate(g0, g1, cv2.createHanningWindow(
                (g0.shape[1], g0.shape[0]), cv2.CV_32F))
            if resp < min_resp:
                continue
            src.append(((c + d) / 2, (a + b) / 2))
            dst.append(((c + d) / 2 + sx, (a + b) / 2 + sy))
    if len(src) < 4:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(np.float32(src), np.float32(dst),
                                                  method=cv2.RANSAC, ransacReprojThreshold=2.0, maxIters=2000)
    if matrix is None or inliers is None or int(inliers.sum()) < 4:
        return None
    scale = float(np.hypot(matrix[0, 0], matrix[0, 1]))
    if not 0.8 < scale < 1.25:
        return None
    return {"matrix": matrix, "scale": scale, "n_inliers": int(inliers.sum())}


def build_plate(frames, centre, half, *, max_n=25) -> tuple[Any, dict]:
    """Fencer-free plate: register a window onto frames[centre] and take the temporal median.

    The camera is largely static within a clip, the fencers are not, so a
    registered median removes the athletes and exposes the paint. Frames that
    cannot be registered are dropped, never blended: a blurred plate would
    fabricate marks. Also returns the motion mask used to locate the floor.
    """
    import cv2

    a, b = max(0, centre - half), min(len(frames), centre + half + 1)
    idx = sorted(set(np.unique(np.linspace(a, b - 1, min(max_n, max(b - a, 1))).astype(int)).tolist() + [centre]))
    ref = frames[centre]
    h, w = ref.shape[:2]
    stack, used, scales = [ref], [centre], [1.0]
    for i in idx:
        if i == centre:
            continue
        motion = _global_motion(ref, frames[i])
        if motion is None:
            continue
        stack.append(cv2.warpAffine(frames[i], cv2.invertAffineTransform(motion["matrix"]), (w, h),
                                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        used.append(i)
        scales.append(motion["scale"])
    if len(stack) < 6:
        return None, {"reason": "registration_failed", "n_used": len(stack), "n_requested": len(idx)}
    cube = np.stack(stack)
    plate = np.median(cube, axis=0).astype(np.uint8)
    diff = np.abs(cube.astype(np.int16) - plate.astype(np.int16)).max(0).max(-1).astype(np.uint8)
    # Residual scale drift the similarity model did NOT remove, measured at the image
    # edge (it is zero at the centre by construction). Past a few pixels the plate
    # smears the very feature being measured, and a smeared plate yields confident
    # nonsense rather than an abstention. Default gate 5 px; 3 px costs ~2x coverage.
    shear_px = float((max(scales) - min(scales)) * w / 2.0)
    return plate, {"n_used": len(stack), "n_requested": len(idx), "centre": int(centre),
                   "zoom_range": float(max(scales) - min(scales)), "edge_shear_px": shear_px,
                   "motion": diff}


def floor_contacts(motion, *, thr=28, min_cols=12):
    """Per-column lowest row of a moving person: where feet meet the floor.

    Returns (columns, rows). The referee walks nearer the camera than the
    athletes and the crowd moves behind them, so no single row is trustworthy;
    what IS informative is that the two fencers' contacts span the width of the
    piste, which the surrounding floor's contacts do not.
    """
    import cv2

    mask = (cv2.medianBlur(motion, 5) > thr).astype(np.uint8)
    h, w = mask.shape
    mask[int(0.80 * h):] = 0                  # broadcast score bar and its ticking clock
    mask[:int(0.15 * h)] = 0                  # crowd, banners, overhead graphics
    n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    people = np.zeros_like(mask, bool)
    for i in range(1, n_lab):
        if (stats[i, cv2.CC_STAT_AREA] > 0.0006 * h * w
                and stats[i, cv2.CC_STAT_HEIGHT] > 0.05 * h
                and stats[i, cv2.CC_STAT_WIDTH] < 0.6 * w):
            people |= labels == i
    cols = np.where(people.any(0))[0]
    if len(cols) < min_cols:
        return np.zeros(0, int), np.zeros(0, float)
    rows = np.array([np.where(people[:, c])[0].max() for c in cols], float)
    return cols, rows


def floor_rows(motion, *, thr=28, min_cols=12, quantiles=(0.25, 0.5, 0.75)):
    """Candidate image rows where moving people meet the floor.

    Several quantiles, not one number: the referee walks nearer the camera than
    the athletes, so the lowest motion row is often NOT on the piste. Downstream
    this is a set of seeds to try, not an answer to trust.
    """
    import cv2

    cols, rows = floor_contacts(motion, thr=thr, min_cols=min_cols)
    if not len(cols):
        return []
    return [float(v) for v in np.quantile(rows, quantiles)]


# ------------------------------------------------------------------------------- longitudinal band
def _lsd_lines(bgr, *, min_len_frac=0.05, max_tilt_deg=32.0, merge_px=6.0, merge_deg=2.5):
    """Long near-horizontal image lines as dicts {m,b,len,xa,xb,n}: y = m*x + b."""
    import cv2

    h, w = bgr.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    segments = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD, 0.8, 0.6, 2.0).detect(gray)[0]
    if segments is None:
        return []
    segments = np.asarray(segments, float).reshape(-1, 4)
    dx = segments[:, 2] - segments[:, 0]
    dy = segments[:, 3] - segments[:, 1]
    length = np.hypot(dx, dy)
    tilt = np.abs(((np.degrees(np.arctan2(dy, np.where(np.abs(dx) < 1e-6, 1e-6, dx))) + 90) % 180) - 90)
    segments = segments[(length > min_len_frac * w) & (tilt < max_tilt_deg)]
    out: list[dict] = []
    order = np.argsort(-np.hypot(segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1]))
    for x1, y1, x2, y2 in segments[order]:
        if x2 < x1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        slope = (y2 - y1) / max(x2 - x1, 1e-6)
        intercept = y1 - slope * x1
        length_i = float(np.hypot(x2 - x1, y2 - y1))
        merged = None
        for line in out:
            if (abs(line["b"] - intercept) < merge_px and abs((line["m"] - slope) * w) < merge_px * 2
                    and abs(math.degrees(math.atan(line["m"]) - math.atan(slope))) < merge_deg):
                merged = line
                break
        if merged is None:
            out.append({"m": slope, "b": intercept, "len": length_i, "xa": float(x1), "xb": float(x2), "n": 1})
        else:
            weight = merged["len"] / (merged["len"] + length_i)
            merged["m"] = weight * merged["m"] + (1 - weight) * slope
            merged["b"] = weight * merged["b"] + (1 - weight) * intercept
            merged["len"] += length_i
            merged["xa"] = min(merged["xa"], float(x1))
            merged["xb"] = max(merged["xb"], float(x2))
            merged["n"] += 1
    return sorted(out, key=lambda line: -line["len"])


def _lab(bgr):
    """Blurred CIELAB once per frame: the band search calls this dozens of times."""
    import cv2

    return cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)


def _line_y(line, x):
    return line["m"] * np.asarray(x, float) + line["b"]


def _band_score(bgr, top, bottom, *, feet_row=None, lab=None):
    """Score a (top,bottom) line pair as the piste: uniform inside, contrasting outside, in view."""
    import cv2

    h, w = bgr.shape[:2]
    xs = np.linspace(0.06 * w, 0.94 * w, 24)
    y_top, y_bot = _line_y(top, xs), _line_y(bottom, xs)
    gap = y_bot - y_top
    if np.any(gap < MIN_BAND_FRAC * h) or np.any(gap > MAX_BAND_FRAC * h):
        return None
    if np.median(y_top) < 0.02 * h or np.median(y_bot) > 0.995 * h:
        return None
    if 0.5 * (np.median(y_top) + np.median(y_bot)) > 0.86 * h:
        return None                   # inside the broadcast overlay, not on the floor
    if lab is None:
        lab = _lab(bgr)
    inside, above, below = [], [], []
    for x, ya, yb in zip(xs.astype(int), y_top, y_bot):
        g = yb - ya
        a0, a1 = int(ya + 0.22 * g), int(yb - 0.22 * g)
        if a1 - a0 < 2:
            continue
        inside.append(lab[a0:a1, x])
        o0, o1 = int(ya - 0.9 * g), int(ya - 0.15 * g)
        if o1 > o0 >= 0:
            above.append(lab[o0:o1, x])
        u0, u1 = int(yb + 0.15 * g), int(yb + 0.9 * g)
        if h > u1 > u0:
            below.append(lab[u0:u1, x])
    if len(inside) < 12 or not above or not below:
        return None
    ins = np.concatenate(inside)
    mu = ins.mean(0)
    uniformity = float(np.mean(np.std(ins, axis=0)))
    contrast = min(float(np.linalg.norm(np.concatenate(above).mean(0) - mu)),
                   float(np.linalg.norm(np.concatenate(below).mean(0) - mu)))
    covered = float(np.mean((xs > min(top["xa"], bottom["xa"]) - 0.05 * w)
                            & (xs < max(top["xb"], bottom["xb"]) + 0.05 * w)))
    support = min(1.0, (top["len"] + bottom["len"]) / (1.6 * w))
    score = (contrast / (uniformity + 4.0)) * (0.4 + 0.6 * covered) * support
    if feet_row is not None:
        mid = 0.5 * (np.median(y_top) + np.median(y_bot))
        if not (np.median(y_top) - 0.25 * np.median(gap) <= feet_row <= np.median(y_bot) + 0.25 * np.median(gap)):
            return None
        score *= float(np.clip(1.4 - abs(feet_row - mid) / max(np.median(gap), 1.0), 0.4, 1.0))
    return {"top": top, "bottom": bottom, "score": float(score), "uniformity": uniformity,
            "contrast": contrast, "covered": covered, "gap_px": float(np.median(gap))}


def _fit_boundary(xs, ys, *, width, thr=3.0, iters=60, seed=0):
    """RANSAC line fit y = m*x + b over per-column boundary samples."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if len(xs) < 12:
        return None
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        i, j = rng.choice(len(xs), 2, replace=False)
        if abs(xs[i] - xs[j]) < 0.25 * width:
            continue
        m = (ys[j] - ys[i]) / (xs[j] - xs[i])
        b = ys[i] - m * xs[i]
        inl = np.abs(ys - (m * xs + b)) < thr
        if best is None or inl.sum() > best[0]:
            best = (int(inl.sum()), inl)
    if best is None or best[0] < max(12, 0.35 * len(xs)):
        return None
    inl = best[1]
    m, b = np.polyfit(xs[inl], ys[inl], 1)
    return {"m": float(m), "b": float(b), "len": float(np.ptp(xs[inl])), "xa": float(xs[inl].min()),
            "xb": float(xs[inl].max()), "n": int(inl.sum()), "inlier_frac": float(inl.mean())}


def detect_piste_band_colour(bgr, feet_row, *, tol=16.0, min_span=0.45, lab=None) -> dict:
    """Piste boundaries from the colour region that carries the fencers' feet.

    Seeds on the floor colour at the athletes' contact row, keeps the connected
    component that contains it, and RANSAC-fits its upper and lower envelopes.
    Robust to floor seams and banners, which the pure line search is not.
    """
    import cv2

    h, w = bgr.shape[:2]
    row = int(np.clip(feet_row, 0.05 * h, 0.93 * h))
    if lab is None:
        lab = _lab(bgr)
    band = lab[max(0, row - int(0.012 * h)):row + int(0.012 * h) + 1]
    if band.size == 0:
        return {"status": "no_band", "reason": "empty_seed_row"}
    seed = np.median(band.reshape(-1, 3), axis=0)
    mask = (np.linalg.norm(lab - seed, axis=2) < tol).astype(np.uint8)
    mask[int(0.84 * h):] = 0          # broadcast score bar: never the piste, always uniform
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 15), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 9), np.uint8))
    n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    hit = [i for i in range(1, n_lab)
           if stats[i, cv2.CC_STAT_TOP] <= row < stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT]
           and stats[i, cv2.CC_STAT_WIDTH] > min_span * w]
    if not hit:
        return {"status": "no_band", "reason": "no_wide_floor_region_at_contact_row",
                "seed_lab": [float(v) for v in seed]}
    comp = max(hit, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    region = labels == comp
    xs, tops, bots = [], [], []
    for x in range(0, w, max(1, w // 240)):
        col = np.where(region[:, x])[0]
        if len(col) < max(4, MIN_BAND_FRAC * h * 0.5):
            continue
        # longest contiguous run through the component in this column
        splits = np.where(np.diff(col) > 3)[0]
        runs = np.split(col, splits + 1)
        run = max(runs, key=len)
        if len(run) < max(4, MIN_BAND_FRAC * h * 0.5):
            continue
        xs.append(x)
        tops.append(run[0])
        bots.append(run[-1])
    top = _fit_boundary(xs, tops, width=w, seed=1)
    bottom = _fit_boundary(xs, bots, width=w, seed=2)
    if top is None or bottom is None:
        return {"status": "no_band", "reason": "boundaries_not_linear", "n_cols": len(xs)}
    if np.median(_line_y(top, [0, w])) > np.median(_line_y(bottom, [0, w])):
        top, bottom = bottom, top
    scored = _band_score(bgr, top, bottom, feet_row=feet_row, lab=lab)
    if scored is None:
        return {"status": "no_band", "reason": "band_geometry_rejected",
                "gap_px": float(np.median(_line_y(bottom, [0, w]) - _line_y(top, [0, w])))}
    return {"status": "band", "method": "colour_region", "n_cols": len(xs),
            "inlier_frac": min(top["inlier_frac"], bottom["inlier_frac"]), **scored}


def band_candidates(bgr, *, feet_rows=(), contacts=None, n_scan=9, tols=(14.0, 21.0, 28.0),
                    max_lines=12, max_candidates=24, lab=None, min_contact_frac=0.35) -> list[dict]:
    """Several plausible piste bands, to be arbitrated later by the mark identifier.

    Picking one band greedily is how a detector ends up confidently calibrating
    the floor beside the piste. Instead every plausible strip is carried forward
    and only an identifiable set of FIE marks resolves the choice.
    """
    h, w = bgr.shape[:2]
    if lab is None:
        lab = _lab(bgr)
    anchors = [float(r) for r in feet_rows if np.isfinite(r)]
    rows = anchors + list(np.linspace(0.42 * h, 0.88 * h, n_scan))
    out: list[dict] = []
    seen: list[tuple[float, float]] = []

    try:
        cols, rows = (np.asarray(contacts[0], int), np.asarray(contacts[1], float))
    except (TypeError, IndexError, KeyError):
        cols, rows = np.zeros(0, int), np.zeros(0, float)

    def _contact_fraction(cand):
        """Share of observed athlete foot contacts that fall inside this strip.

        The piste is the strip the ATHLETES stand on, spanning its width. A band
        holding few contacts, or contacts from only one side of the frame, is a
        neighbouring piste, a barrier or the floor next to the piste -- which is
        exactly how a detector ends up confidently calibrating the wrong surface.
        """
        if not len(cols):
            return None
        top_y = _line_y(cand["top"], cols)
        bottom_y = _line_y(cand["bottom"], cols)
        slack = 0.20 * np.maximum(bottom_y - top_y, 1.0)
        inside = (rows >= top_y - slack) & (rows <= bottom_y + slack)
        if not inside.any():
            return 0.0
        hit = cols[inside]
        mid = bgr.shape[1] / 2.0
        both_sides = bool((hit < mid).any() and (hit >= mid).any())
        return float(inside.mean()) if both_sides else 0.0

    def _on_the_floor(cand):
        frac = _contact_fraction(cand)
        if frac is not None:
            cand["contact_frac"] = frac
            cand["score"] *= 0.4 + 1.2 * min(frac, 1.0)
            return frac >= min_contact_frac
        if not anchors:
            return True
        top = float(_line_y(cand["top"], w / 2))
        bottom = float(_line_y(cand["bottom"], w / 2))
        gap = 0.35 * max(bottom - top, 1.0)
        return any(top - gap <= a <= bottom + gap for a in anchors)

    def _add(cand):
        if cand.get("status") != "band" or not _on_the_floor(cand):
            return
        key = (float(_line_y(cand["top"], w / 2)), float(_line_y(cand["bottom"], w / 2)))
        if any(abs(key[0] - s[0]) < 6 and abs(key[1] - s[1]) < 6 for s in seen):
            return
        seen.append(key)
        out.append(cand)

    for row in rows:
        for tol in tols:
            if len(out) >= max_candidates:
                break
            cand = detect_piste_band_colour(bgr, row, tol=tol, lab=lab)
            if cand.get("status") == "band":
                cand["colour_tol"] = tol
                cand["seed_row"] = float(row)
            _add(cand)
    lines = _lsd_lines(bgr)[:max_lines]
    pairs = []
    for i, first in enumerate(lines):
        for second in lines[i + 1:]:
            a, b = ((first, second) if np.median(_line_y(first, [0, w])) < np.median(_line_y(second, [0, w]))
                    else (second, first))
            scored = _band_score(bgr, a, b, lab=lab)
            if scored is not None:
                pairs.append({"status": "band", "method": "line_pair", **scored})
    for cand in sorted(pairs, key=lambda c: -c["score"])[:8]:
        if len(out) >= max_candidates:
            break
        _add(cand)
    return sorted(out, key=lambda c: -c["score"])[:max_candidates]


def detect_piste_band(bgr, *, feet_row=None, max_lines=16) -> dict:
    """Two longitudinal piste boundaries. `feet_row`: image row where fencers touch the floor."""
    if feet_row is not None:
        for tol in (14.0, 20.0, 27.0):
            got = detect_piste_band_colour(bgr, feet_row, tol=tol)
            if got["status"] == "band":
                got["colour_tol"] = tol
                return got
    lines = _lsd_lines(bgr)[:max_lines]
    best, n_pairs = None, 0
    for i, top in enumerate(lines):
        for bottom in lines[i + 1:]:
            a, b = (top, bottom) if np.median(_line_y(top, [0, bgr.shape[1]])) < np.median(
                _line_y(bottom, [0, bgr.shape[1]])) else (bottom, top)
            cand = _band_score(bgr, a, b, feet_row=feet_row)
            if cand is None:
                continue
            n_pairs += 1
            if best is None or cand["score"] > best["score"]:
                best = cand
    if best is None:
        return {"status": "no_band", "reason": "no_line_pair_bounds_a_uniform_strip",
                "n_lines": len(lines), "n_pairs": 0}
    return {"status": "band", "method": "line_pair", "n_lines": len(lines), "n_pairs": n_pairs, **best}


def rectify_band(bgr, band, *, out_w=RECT_W, out_h=RECT_H, pad=0.10):
    """Map the band to a rectangle, which sends the longitudinal vanishing point to infinity.

    Consequence (this is the whole point): along the strip, world metres become
    AFFINE in rectified x. `pad` keeps a margin of the surround for context.
    Returns (rectified BGR, H_image_to_rect, H_rect_to_image).
    """
    import cv2

    w = bgr.shape[1]
    x0, x1 = 0.0, float(w)
    src = np.float32([[x0, _line_y(band["top"], x0)], [x1, _line_y(band["top"], x1)],
                      [x1, _line_y(band["bottom"], x1)], [x0, _line_y(band["bottom"], x0)]])
    dy = pad * out_h
    dst = np.float32([[0, dy], [out_w, dy], [out_w, out_h - dy], [0, out_h - dy]])
    forward = cv2.getPerspectiveTransform(src, dst)
    rect = cv2.warpPerspective(bgr, forward, (out_w, out_h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
    return rect, forward, np.linalg.inv(forward)


# ------------------------------------------------------------------------------- transverse marks
def _bar_field(gray, half_width):
    """2-D ridge field: centre minus the mean of both flanks, per pixel.

    A painted line is a bar and gives a strong signed ridge; a step edge (a seam,
    a shadow boundary, the start of a colour zone) largely cancels. This is the
    difference between measuring paint and measuring the floor.
    """
    k = int(max(2, half_width))
    field = gray - 0.5 * (np.roll(gray, k, axis=1) + np.roll(gray, -k, axis=1))
    field[:, :2 * k] = 0.0
    field[:, -2 * k:] = 0.0
    return field


def detect_transverse_marks(rect, *, bar_half_px=(3, 5, 8, 12), slopes=None, pad=0.10,
                            noise_k=2.5, min_solid_coverage=0.62, broken_coverage=(0.20, 0.88),
                            broken_min_runs=3, min_peak_coverage=0.22, partial_coverage=0.45) -> dict:
    """Painted transverse marks in the rectified strip, with a solid/broken verdict.

    t.19 requires every transverse line to be drawn ACROSS THE WHOLE WIDTH of
    the piste, so a candidate is scored by the FRACTION OF STRIP ROWS carrying a
    same-signed ridge crest, not by contrast. That single rule-derived choice
    removes shoes, cables, shadows and residual athlete ghosts, which are locally
    strong but cover only part of the width.

    Marks are found by a small Hough over (position, tilt) on the crest points,
    because the transverse vanishing point is finite: each mark has its OWN tilt
    and a single global shear smears the far ones. Each accepted line is then
    walked row by row, and its run structure separates the rule-mandated BROKEN
    centre line (t.19.1) from the solid on-guard and rear-limit lines.
    """
    import cv2

    if slopes is None:
        slopes = np.linspace(-0.55, 0.55, 45)
    slopes = np.asarray(slopes, float)
    h, w = rect.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
    y0, y1 = int((pad + 0.05) * h), int(round((1.0 - pad - 0.05) * h))
    core = gray[y0:y1]
    n_rows = core.shape[0]
    if n_rows < 12:
        return {"status": "no_marks", "reason": "strip_too_thin", "marks": [], "n": 0,
                "n_rejected_partial": 0, "rejected": []}
    widths = [int(k) for k in np.atleast_1d(bar_half_px)]
    fields = []
    for k in widths:
        field = _bar_field(core, k)
        noise = 1.4826 * float(np.median(np.abs(field - np.median(field)))) + 1e-6
        fields.append(field / noise)
    stack = np.stack(fields)
    signed = np.take_along_axis(stack, np.abs(stack).argmax(0)[None], 0)[0]
    magnitude = np.abs(signed)
    crest = magnitude >= cv2.dilate(magnitude, np.ones((1, 9), np.uint8)) - 1e-6
    margin = 2 * max(widths) + 2
    valid = np.zeros_like(crest)
    valid[:, margin:w - margin] = True
    pos = (signed > noise_k) & crest & valid
    neg = (signed < -noise_k) & crest & valid

    mid = (n_rows - 1) / 2.0
    rows = np.arange(n_rows) - mid
    acc = {}
    for name, mask in (("bright", pos), ("dark", neg)):
        a = np.zeros((len(slopes), w), np.float32)
        ys, xs = np.nonzero(mask)
        if len(xs):
            for si, slope in enumerate(slopes):
                bins = np.rint(xs - slope * rows[ys]).astype(int)
                keep = (bins >= 0) & (bins < w)
                np.add.at(a[si], bins[keep], 1.0)
            a = cv2.GaussianBlur(a, (3, 3), 0)
        acc[name] = a

    gap = int(max(4, MIN_MARK_SEP_FRAC * w))
    cands = []
    for name in ("bright", "dark"):
        a = acc[name]
        peak = a.max(axis=0)
        arg = a.argmax(axis=0)
        for x in range(margin, w - margin):
            if peak[x] < min_peak_coverage * n_rows:
                continue
            lo, hi = max(0, x - gap), min(w, x + gap + 1)
            if peak[x] < peak[lo:hi].max() - 1e-9:
                continue
            if cands and cands[-1]["polarity"] == name and x - cands[-1]["x0"] < gap:
                if peak[x] <= peak[cands[-1]["x0"]]:
                    continue
                cands.pop()
            cands.append({"polarity": name, "x0": x, "slope": float(slopes[arg[x]]),
                          "votes": float(peak[x])})
    # A bright bar makes negative side lobes at +-k (and vice versa): drop the weaker twin.
    cands.sort(key=lambda c: -c["votes"])
    kept: list[dict] = []
    for c in cands:
        twin = any(abs(c["x0"] - k["x0"]) <= margin and abs(c["slope"] - k["slope"]) < 0.12 for k in kept)
        if not twin:
            kept.append(c)

    marks, rejected = [], []
    for c in kept:
        cols = np.rint(c["x0"] + c["slope"] * rows).astype(int)
        inside = (cols >= 0) & (cols < w)
        if inside.sum() < 0.7 * n_rows:
            continue
        vals = signed[np.arange(n_rows)[inside], cols[inside]]
        on = (vals > noise_k) if c["polarity"] == "bright" else (vals < -noise_k)
        coverage = float(on.mean())
        runs = int(np.sum(np.diff(on.astype(int)) == 1) + (1 if on[0] else 0))
        solid = coverage >= min_solid_coverage and runs <= 2
        broken = broken_coverage[0] <= coverage <= broken_coverage[1] and runs >= broken_min_runs
        # A rule line that a residual athlete ghost or the scoring apparatus clips is
        # still a rule line. It may serve as an on-guard or rear-limit anchor, but it
        # can never be read as the BROKEN centre: its run structure is not evidence.
        partial = (not solid and not broken and runs <= 2
                   and partial_coverage <= coverage < min_solid_coverage)
        item = {"x_rect": float(c["x0"]), "slope": c["slope"], "coverage": coverage, "runs": runs,
                "score": float(np.median(np.abs(vals[on]))) if on.any() else 0.0,
                "polarity": c["polarity"], "solid": bool(solid), "broken": bool(broken and not solid),
                "partial": bool(partial)}
        (marks if (solid or broken or partial) else rejected).append(item)
    marks.sort(key=lambda m: m["x_rect"])
    return {"status": "marks" if marks else "no_marks", "marks": marks, "n": len(marks),
            "n_rejected_partial": len(rejected), "rejected": rejected,
            "n_crest_points": int(pos.sum() + neg.sum())}


# ------------------------------------------------------------------------------- identification
def identify_marks(marks, *, symmetry_tol=SYMMETRY_TOL, rule_tol_m=RULE_TOL_M,
                   require_broken_centre=True, rect_width=RECT_W, strong_frac=0.35,
                   ambiguity_tol=0.05, fit_tol_m=0.12, strong_cap=12.0) -> dict:
    """Assign world metres to rectified marks, or abstain. Never guesses.

    Because the rectified longitudinal coordinate is AFFINE in metres (the
    rectification sent the longitudinal vanishing point to infinity), a candidate
    assignment is testable with a two-parameter least-squares fit
    x_rect = a * X_metres + b, using no scale knowledge whatsoever. Every
    order-preserving assignment of the detected marks onto the FIE rule positions
    (t.19: -7, -2, 0, +2, +7 m) is enumerated, and each must survive, in order:

    * at least three assigned marks, so the fit has a residual to test at all;
    * an RMS fit residual below `fit_tol_m` metres, taken over the DEGREES OF
      FREEDOM, so a three-mark fit is judged on its single testable residual;
    * an implied visible strip no longer than a legal piste plus its run-backs
      (t.18.2 14 m, m.57.4 1.50-2 m per end). This is what rules out reading the
      on-guard pair as the rear-limit pair and getting a 3.5x wrong scale;
    * rule identity: either the mark at 0 m really is drawn BROKEN (t.19.1), or
      the fit is over-determined by four or more marks;
    * every remaining STRONG mark explained by a rule position. The +-5 m colour
      boundary (t.19.4) may EXPLAIN a mark but is never an anchor, because the
      rules require a colour change there, not a line.

    Two surviving assignments whose scales differ by more than `ambiguity_tol`
    abstain. Weak clutter is tolerated and counted, never silently dropped.
    """
    out = {"status": "abstain", "assignment": None, "reason": None, "n_marks": len(marks),
           "candidates": 0, "px_per_m_rect": None, "residual_m": None}
    if len(marks) < 3:
        out["reason"] = "fewer_than_three_transverse_marks"
        return out
    # keep the combinatorics bounded: only the strongest marks can carry a rule line
    if len(marks) > 9:
        marks = sorted(marks, key=lambda m: -float(m.get("score", 0.0)))[:9]
    items = sorted(marks, key=lambda m: float(m["x_rect"]))
    xs = np.array([float(m["x_rect"]) for m in items])
    scores = np.array([float(m.get("score", 0.0)) for m in items])
    # "Strong" must mean unambiguously real, not merely as bright as the brightest
    # thing in the frame: a single very high-contrast mark should not demote genuine
    # fainter rule lines out of the fit.
    cut = float(np.clip(strong_frac * float(scores.max()), 4.0, strong_cap))
    strong = np.array([bool(s >= cut and items[i]["coverage"] >= 0.45) for i, s in enumerate(scores)])
    anchors = np.array(sorted(RULE_POSITIONS_M), float)
    explainable = (-7.0, -5.0, -2.0, 0.0, 2.0, 5.0, 7.0)
    max_extent = FIE_PISTE_GEOMETRY["rear_limit_line_m"] + max(FIE_PISTE_GEOMETRY["run_back_extension_m"])
    n, hypotheses = len(xs), []
    for size in range(min(n, len(anchors)), 2, -1):
        for mark_idx in itertools.combinations(range(n), size):
            picked = xs[list(mark_idx)]
            for pos_idx in itertools.combinations(range(len(anchors)), size):
                world = anchors[list(pos_idx)]
                # closed-form two-parameter least squares; np.polyfit here would
                # dominate the runtime for no numerical benefit
                wm, pm = world.mean(), picked.mean()
                dw = world - wm
                denom = float(dw @ dw)
                if denom <= 1e-9:
                    continue
                slope = float(dw @ (picked - pm) / denom)
                if slope <= 1e-6:
                    continue
                intercept = float(pm - slope * wm)
                resid_m = (picked - (slope * world + intercept)) / slope
                # degrees of freedom, not point count: a 3-mark fit has ONE testable
                # residual, and dividing by 3 would flatter it into looking exact.
                rms = float(np.sqrt(np.sum(resid_m ** 2) / max(1, size - 2)))
                if rms > fit_tol_m:
                    continue
                span = (np.array([0.0, float(rect_width)]) - intercept) / slope
                if span[0] < -max_extent - 1.0 or span[1] > max_extent + 1.0:
                    continue
                zero = np.where(world == 0.0)[0]
                broken_centre = bool(zero.size and items[mark_idx[int(zero[0])]]["broken"])
                if require_broken_centre and not (broken_centre or size >= 4):
                    continue
                weak_bad = strong_bad = 0
                extras, used = [], set(world.tolist())
                for t in range(n):
                    if t in mark_idx:
                        continue
                    value = (xs[t] - intercept) / slope
                    nearest = min(explainable, key=lambda q: abs(q - value))
                    # A second mark landing on a position the fit already uses is a
                    # CONTRADICTION -- t.19 draws each line once -- so it counts against
                    # the hypothesis. Letting it through would also hand fit_ground_map
                    # two anchors with the same world coordinate.
                    if abs(nearest - value) <= rule_tol_m and nearest not in used:
                        used.add(nearest)
                        extras.append({"x_rect": float(xs[t]), "world_m": float(value),
                                       "assigned_m": float(nearest),
                                       "residual_m": float(value - nearest)})
                    elif strong[t]:
                        strong_bad += 1
                    else:
                        weak_bad += 1
                strength = float(scores[list(mark_idx)].sum())
                n_strong = int(strong[list(mark_idx)].sum())
                hypotheses.append({
                    "mark_idx": mark_idx, "world": world, "slope": float(slope),
                    "intercept": float(intercept), "rms_m": rms, "size": size,
                    "broken_centre": broken_centre, "extras": extras,
                    "strong_bad": strong_bad, "weak_bad": weak_bad, "strength": strength,
                    "n_strong": n_strong,
                    "quality": (8.0 * size + 4.0 * n_strong + 4.0 * broken_centre + strength / 4.0
                                - 20.0 * rms / fit_tol_m - 12.0 * strong_bad - 0.4 * weak_bad)})
    out["candidates"] = len(hypotheses)
    if not hypotheses:
        out["reason"] = ("no_rule_position_fit_with_identity_evidence" if require_broken_centre
                         else "no_rule_position_fit")
        return out
    hypotheses.sort(key=lambda hyp: -hyp["quality"])
    best = hypotheses[0]
    rivals = [h for h in hypotheses[1:]
              if h["quality"] > best["quality"] - 3.0
              and abs(h["slope"] / best["slope"] - 1.0) > ambiguity_tol]
    if rivals:
        out.update(reason="ambiguous_competing_assignments",
                   rival_scale_ratio=_f(rivals[0]["slope"] / best["slope"], 3))
        return out
    if best["strong_bad"]:
        out["reason"] = "unexplained_strong_transverse_features_%d" % best["strong_bad"]
        return out
    if best["n_strong"] < 3:
        out["reason"] = "fewer_than_three_strong_marks_in_the_fit"
        return out
    assignment = {float(xs[i]): float(w) for i, w in zip(best["mark_idx"], best["world"])}
    confirmations = [e for e in best["extras"] if e["assigned_m"] in RULE_POSITIONS_M]
    for extra in confirmations:
        assignment[extra["x_rect"]] = extra["assigned_m"]
    guard = FIE_PISTE_GEOMETRY["on_guard_line_m"]
    asym = 0.0
    if {-guard, 0.0, guard} <= set(assignment.values()):
        left = next(x for x, w in assignment.items() if w == -guard)
        mid = next(x for x, w in assignment.items() if w == 0.0)
        right = next(x for x, w in assignment.items() if w == guard)
        asym = abs((mid - left) - (right - mid)) / (0.5 * abs(right - left))
    evidence = []
    if best["broken_centre"]:
        evidence.append("broken_centre_t19_1")
    if best["size"] >= 4:
        evidence.append("overdetermined_fit_%d_marks" % best["size"])
    if confirmations:
        evidence.append("rule_position_confirmations_%d" % len(confirmations))
    out.update(status="identified", assignment=assignment, px_per_m_rect=best["slope"],
               asymmetry=asym, n_rule_confirmations=len(confirmations),
               unexplained_weak=best["weak_bad"], unexplained_strong=best["strong_bad"],
               residual_m=max([best["rms_m"]] + [abs(e["residual_m"]) for e in confirmations]),
               fit_rms_m=best["rms_m"], n_fitted_marks=best["size"], held_out=confirmations,
               triplet_score=best["strength"], broken_centre=best["broken_centre"],
               identity_evidence="+".join(evidence), reason=None)
    return out


# ------------------------------------------------------------------------------- vanishing geometry
def _homogeneous(line):
    """y = m x + b  ->  homogeneous line (m, -1, b), normalised."""
    v = np.array([line["m"], -1.0, line["b"]], float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _meet(line_a, line_b):
    """Homogeneous intersection of two image lines; the third coordinate may be ~0 (at infinity)."""
    p = np.cross(_homogeneous(line_a), _homogeneous(line_b))
    n = float(np.linalg.norm(p))
    return None if n < 1e-12 else p / n


def _finite(point, *, scale):
    """Euclidean point if the homogeneous point is comfortably finite, else None."""
    if point is None or abs(point[2]) < 1e-9:
        return None
    xy = point[:2] / point[2]
    return None if not np.isfinite(xy).all() or np.abs(xy).max() > 60.0 * scale else xy


def vanishing_geometry(band, marks=None, rect_to_image=None, image_size=None,
                       rect_shape=None, min_tilt_spread=0.06) -> dict:
    """Ground-plane vanishing line, WITHOUT needing to know which mark is which.

    This is deliberately a separate, weaker product than a metric calibration.
    It carries no scale, but it does carry the depth dependence: on the ground
    plane, apparent size falls off linearly with the image distance to the
    vanishing line, which is the dominant perspective bias in oblique broadcast
    views. It is available on every clip where the piste band is found.

    * `v_longitudinal` comes from the two piste boundaries alone (world-parallel).
    * `v_transverse` comes from >=2 detected transverse marks with DIFFERENT tilts.
      Their identity is irrelevant; even seams work, as long as they are parallel
      on the ground, so this survives when identification abstains.
    * With both, the vanishing line is the line through them, properly recovered.
      With only the longitudinal one, the horizontal line through it is returned
      and flagged `assumes_zero_camera_roll`, which is an assumption, not a
      measurement.
    """
    out = {"status": "unavailable", "v_longitudinal": None, "v_transverse": None,
           "vanishing_line": None, "assumes_zero_camera_roll": None, "n_marks_used": 0,
           "source": "piste_band_and_transverse_marks"}
    if not band or band.get("status") != "band":
        out["reason"] = "no_piste_band"
        return out
    scale = float(max(image_size)) if image_size else 1280.0
    v_long_h = _meet(band["top"], band["bottom"])
    v_long = _finite(v_long_h, scale=scale)
    out["v_longitudinal"] = None if v_long is None else [float(v_long[0]), float(v_long[1])]
    out["longitudinal_at_infinity"] = bool(v_long_h is not None and v_long is None)
    v_trans = None
    if marks and rect_to_image is not None and rect_shape is not None:
        h_rect = rect_shape[0]
        image_lines = []
        for mark in marks:
            pts = []
            for y in (0.15 * h_rect, 0.85 * h_rect):
                p = rect_to_image @ np.array([mark["x_rect"] + mark.get("slope", 0.0) * (y - h_rect / 2.0),
                                              y, 1.0])
                if not np.isfinite(p).all() or abs(p[2]) < 1e-12:
                    pts = []
                    break
                pts.append(p[:2] / p[2])
            if len(pts) == 2 and abs(pts[1][1] - pts[0][1]) > 1e-6:
                slope_x = (pts[1][0] - pts[0][0]) / (pts[1][1] - pts[0][1])   # dx/dy
                image_lines.append({"m": 1.0 / slope_x if abs(slope_x) > 1e-9 else 1e9,
                                    "b": pts[0][1] - (1.0 / slope_x if abs(slope_x) > 1e-9 else 1e9) * pts[0][0],
                                    "dxdy": slope_x, "p": pts[0]})
        tilts = [line["dxdy"] for line in image_lines]
        if len(image_lines) >= 2 and (max(tilts) - min(tilts)) > min_tilt_spread:
            crossings = []
            for i in range(len(image_lines)):
                for j in range(i + 1, len(image_lines)):
                    if abs(image_lines[i]["dxdy"] - image_lines[j]["dxdy"]) < min_tilt_spread / 2:
                        continue
                    p = _finite(_meet(image_lines[i], image_lines[j]), scale=scale)
                    if p is not None:
                        crossings.append(p)
            if crossings:
                v_trans = np.median(np.asarray(crossings), axis=0)
                out["v_transverse"] = [float(v_trans[0]), float(v_trans[1])]
                out["n_marks_used"] = len(image_lines)
                out["transverse_crossing_spread_px"] = float(
                    np.median(np.linalg.norm(np.asarray(crossings) - v_trans, axis=1)))
    if v_long_h is None and v_trans is None:
        out["reason"] = "no_vanishing_point_recoverable"
        return out
    if v_long_h is not None and v_trans is not None:
        # The horizon joins the two ground vanishing points. Using homogeneous
        # coordinates keeps this correct in the common side-on case, where the
        # piste edges are parallel in the image and their meet is at infinity.
        line = np.cross(v_long_h, np.array([v_trans[0], v_trans[1], 1.0]))
        norm = float(np.hypot(line[0], line[1]))
        if norm > 1e-9:
            out.update(status="measured", assumes_zero_camera_roll=False,
                       vanishing_line=[float(line[0] / norm), float(line[1] / norm), float(line[2] / norm)])
            return out
    if v_long is not None:
        out.update(status="assumed_horizontal", assumes_zero_camera_roll=True,
                   vanishing_line=[0.0, 1.0, float(-v_long[1])])
        return out
    # Parallel piste edges alone fix the horizon's DIRECTION but not its height:
    # inventing one would silently fabricate a depth gradient.
    out["reason"] = ("longitudinal_vanishing_point_at_infinity_and_no_transverse_marks"
                     if v_trans is None else "degenerate_vanishing_line")
    return out


def ground_depth_factor(points_px, vanishing, *, image_size) -> dict:
    """Relative ground scale at each image point: metres per pixel UP TO ONE CONSTANT.

    On a plane, apparent size is proportional to the signed image distance from
    the vanishing line, so metres-per-pixel goes as 1/distance. This corrects the
    depth-dependent bias (a fencer further along an oblique piste subtends fewer
    pixels) WITHOUT supplying any absolute scale. Values are normalised to 1.0 at
    the image centre so they can only ever be used as a ratio, never as metres.
    """
    points = np.asarray(points_px, float)
    out = {"values": np.full(len(points), np.nan), "valid": np.zeros(len(points), bool),
           "unit": "relative_ground_scale_no_absolute_metres",
           "source": vanishing.get("source", "vanishing_line"), "status": "not_identifiable",
           "n": 0, "denominator": len(points), "coverage": 0.0,
           "uncertainty": {"kind": "depth_correction_only_never_a_metric_scale",
                           "assumes_zero_camera_roll": vanishing.get("assumes_zero_camera_roll")}}
    line = vanishing.get("vanishing_line")
    if line is None or points.ndim != 2 or points.shape[1] != 2:
        out["reason"] = "no_vanishing_line"
        return out
    a, b, c = (float(v) for v in line)
    norm = math.hypot(a, b)
    if norm < 1e-9:
        out["reason"] = "degenerate_vanishing_line"
        return out
    centre = np.array([image_size[0] / 2.0, image_size[1] / 2.0])
    d_centre = (a * centre[0] + b * centre[1] + c) / norm
    d = (a * points[:, 0] + b * points[:, 1] + c) / norm
    good = np.isfinite(d) & (np.abs(d) > 1e-6) & (np.sign(d) == np.sign(d_centre)) & (abs(d_centre) > 1e-6)
    out["values"][good] = abs(d_centre) / np.abs(d[good])
    out["valid"] = good
    out.update(status="conditional_relative_depth_correction", n=int(good.sum()),
               coverage=float(good.mean()) if len(good) else 0.0)
    return out


# ------------------------------------------------------------------------------- ground map
_MARK_NAME = {0.0: "fie_t19_1_centre_line", 2.0: "fie_t19_2_on_guard_line",
              -2.0: "fie_t19_2_on_guard_line", 7.0: "fie_t19_3_rear_limit_line",
              -7.0: "fie_t19_3_rear_limit_line"}


def ground_map_from_marks(identity, rect_to_image, *, camera_id, source,
                          rect_shape, guide_pad=0.20, reprojection_threshold_px=3.0) -> dict:
    """Hand identified marks to `fit_ground_map` as (metres, width_fraction) anchors.

    Each identified transverse mark contributes its two intersections with two
    longitudinal guides, i.e. (X,0) and (X,1). The transverse unit is a FRACTION
    between those guides and is never claimed to be metres: the visible strip
    edge may include the safety borders that t.18.3 excludes, and the guides are
    deliberately inset from it anyway.

    `guide_pad` is that inset. The residual error in each mark's estimated TILT
    displaces its two anchors in opposite directions along the piste, and that
    displacement grows with the lever arm, so anchoring at the very edge of the
    strip is worse than anchoring inside it. Measured on synthetic renders, an
    inset of 0.20 roughly halves the scale error at 8-10 degrees of camera yaw
    (1.98% -> 0.93% at 8 degrees) and costs nothing when the camera is side-on.
    """
    if identity.get("status") != "identified":
        return {"matrix": None, "status": "not_identifiable", "reason": identity.get("reason"),
                "unit": ["m", "width_fraction"], "source": source, "camera_id": camera_id,
                "reference_ids": [], "n": 0, "denominator": 0, "coverage": 0.0,
                "uncertainty": {"kind": "unavailable_without_identified_ground_anchors"}}
    out_h = rect_shape[0]
    y_guides = (guide_pad * out_h, out_h - guide_pad * out_h)
    image_xy, plane_xy, ids = [], [], []
    seen_world: set[float] = set()
    for x_rect, world_m in sorted(identity["assignment"].items()):
        if world_m in seen_world:            # defensive: fit_ground_map requires distinct anchors
            continue
        seen_world.add(world_m)
        for guide, y in enumerate(y_guides):
            p = rect_to_image @ np.array([x_rect, y, 1.0])
            if not np.isfinite(p).all() or abs(p[2]) < 1e-12:
                continue
            image_xy.append([p[0] / p[2], p[1] / p[2]])
            plane_xy.append([world_m, float(guide)])
            ids.append(f"{_MARK_NAME.get(world_m, 'fie_t19_mark')}:{world_m:+.2f}m@guide{guide}")
    if len(image_xy) < 4:
        return {"matrix": None, "status": "not_identifiable", "reason": "degenerate_anchor_projection",
                "unit": ["m", "width_fraction"], "source": source, "camera_id": camera_id,
                "reference_ids": ids, "n": 0, "denominator": len(image_xy), "coverage": 0.0,
                "uncertainty": {"kind": "unavailable_without_identified_ground_anchors"}}
    mapping = fit_ground_map(np.asarray(image_xy), np.asarray(plane_xy), reference_ids=tuple(ids),
                             source=source, camera_id=camera_id, marks_identified=True,
                             transverse_unit="width_fraction",
                             reprojection_threshold_px=reprojection_threshold_px)
    mapping["marks_m"] = sorted(set(identity["assignment"].values()))
    return mapping


def longitudinal_scale(mapping, image_size, *, at_xy=None, delta_px=8.0) -> Estimate:
    """Local metres per unit of image-x expressed as a FRACTION OF IMAGE WIDTH.

    Matches the unit of `calibration.clip_scale`'s `m_per_x` so the two can be
    compared. It is a LOCAL derivative of a projective map: it is only valid
    near `at_xy` and on the ground plane, and it changes across the image by
    construction. `uncertainty['local_variation']` reports how much.
    """
    width, height = float(image_size[0]), float(image_size[1])
    unavailable = Estimate(None, "m/image_width_fraction", mapping.get("source", "piste_marks"),
                           "insufficient_support", 0, max(int(mapping.get("denominator", 0)), 1),
                           {"kind": "unavailable_without_identified_ground_anchors",
                            "reason": mapping.get("reason")},
                           tuple(mapping.get("reference_ids", ())))
    if mapping.get("matrix") is None:
        return unavailable
    hull = np.asarray(mapping["image_hull"], float)
    at = np.asarray(at_xy if at_xy is not None else hull.mean(0), float)
    matrix = np.asarray(mapping["matrix"], float)

    def to_world(pts):
        h = np.column_stack((pts, np.ones(len(pts)))) @ matrix.T
        with np.errstate(invalid="ignore", divide="ignore"):
            return h[:, :2] / h[:, 2:3]

    probes = np.array([[at[0] - delta_px, at[1]], [at[0] + delta_px, at[1]]])
    world = to_world(probes)
    if not np.isfinite(world).all():
        return unavailable
    m_per_px = abs(world[1, 0] - world[0, 0]) / (2 * delta_px)
    if not (np.isfinite(m_per_px) and m_per_px > 0):
        return unavailable
    spread = []
    for frac in (0.2, 0.5, 0.8):
        x = hull[:, 0].min() + frac * (hull[:, 0].max() - hull[:, 0].min())
        w2 = to_world(np.array([[x - delta_px, at[1]], [x + delta_px, at[1]]]))
        if np.isfinite(w2).all():
            spread.append(abs(w2[1, 0] - w2[0, 0]) / (2 * delta_px))
    variation = (max(spread) / min(spread) - 1.0) if len(spread) == 3 and min(spread) > 0 else None
    return Estimate(float(m_per_px * width), "m/image_width_fraction", mapping["source"],
                    "conditional_identified_piste_marks", int(mapping.get("n", 0)),
                    max(int(mapping.get("denominator", 0)), 1),
                    {"kind": "local_projective_derivative_not_accuracy_or_CI",
                     "at_px": [float(at[0]), float(at[1])], "m_per_px": float(m_per_px),
                     "local_variation_across_hull": _f(variation, 3),
                     "anchor_rms_px": mapping.get("uncertainty", {}).get("rms_px"),
                     "image_size": [width, height],
                     "omitted": ["mark_identity", "installation_tolerance", "lens_distortion",
                                 "plate_registration", "elevation_of_non_ground_points"]},
                    tuple(mapping.get("reference_ids", ())))


# ------------------------------------------------------------------------------- frame entry point
def _camera_motion(frames, idx, ref):
    """Total registered displacement of `idx` relative to `ref`, in px; inf when unregistrable."""
    total = 0.0
    for i in idx:
        if i == ref:
            continue
        motion = _global_motion(frames[ref], frames[i])
        if motion is None:
            return float("inf")
        total += float(abs(motion["matrix"][0, 2]) + abs(motion["matrix"][1, 2])) + 400 * abs(motion["scale"] - 1)
    return total / max(1, len(idx) - 1)


def calibrate_clip(video_path, *, clip_id, n_windows=3, half_s=0.8, max_frames=600,
                   source="auto_piste_marks", require_broken_centre=True,
                   agreement_tol=0.06, max_edge_shear_px=5.0) -> dict:
    """Per-clip metric scale from the painted piste, with explicit provenance and coverage.

    Several independent plate windows are calibrated inside the longest
    uninterrupted shot. Windows are only combined when they agree: a scale that
    moves between windows of a static camera is a detector artefact, not a
    measurement, so disagreement abstains rather than averaging.

    Returns the clip verdict plus the per-window `Estimate`s and the reasons for
    every window that abstained, so failure can be characterised, not hidden.

    Measured on 492 broadcast clips this abstains on most of them, and it is
    meant to. The weaker `out["vanishing"]` tier is filled in far more often and
    is reported separately, because a depth correction without a scale is a
    different and lesser claim than metres.
    """
    out = {"clip_id": clip_id, "status": "abstain", "reason": None, "m_per_x": None,
           "unit": "m/image_width_fraction", "source": source, "windows": [],
           "n_windows": 0, "n_calibrated": 0, "coverage": 0.0, "fps": None, "size": None}
    frames, fps = read_frames(video_path, max_frames=max_frames)
    out["fps"] = fps
    if len(frames) < 24:
        out["reason"] = "clip_too_short_or_unreadable"
        return out
    out["size"] = [int(frames[0].shape[1]), int(frames[0].shape[0])]
    segments, _ = shot_segments(frames)
    usable = [s for s in segments if s[1] - s[0] >= max(16, int(0.7 * fps))]
    if not usable:
        out["reason"] = "no_uninterrupted_shot"
        return out
    a, b = max(usable, key=lambda s: s[1] - s[0])
    out["shot"] = [int(a), int(b)]
    half = int(round(half_s * fps))
    centres = np.unique(np.linspace(a + half, b - 1 - half, n_windows).astype(int))
    centres = [int(c) for c in centres if a <= c < b]
    if not centres:
        centres = [int((a + b) // 2)]
    values, reasons = [], []
    for centre in centres:
        plate, info = build_plate(frames, centre, half)
        if plate is None:
            out["windows"].append({"centre": centre, "status": "abstain", "reason": info["reason"]})
            reasons.append(info["reason"])
            continue
        if info["edge_shear_px"] > max_edge_shear_px:
            out["windows"].append({"centre": centre, "status": "abstain",
                                   "reason": "plate_smeared_by_unmodelled_camera_motion",
                                   "edge_shear_px": _f(info["edge_shear_px"], 2)})
            reasons.append("plate_smeared_by_unmodelled_camera_motion")
            continue
        result = calibrate_frame(plate, camera_id=f"{clip_id}:window{centre}", source=source,
                                 feet_rows=floor_rows(info["motion"]),
                                 contacts=floor_contacts(info["motion"]),
                                 require_broken_centre=require_broken_centre)
        window = {"centre": centre, "status": result["status"], "reason": result["reason"],
                  "n_band_candidates": result["n_band_candidates"], "zoom_range": _f(info["zoom_range"], 5),
                  "edge_shear_px": _f(info["edge_shear_px"], 2),
                  "n_plate_frames": info["n_used"], "vanishing": result.get("vanishing")}
        if result["status"] == "calibrated":
            scale = result["scale"]
            identity = result["identity"]
            window.update(m_per_x=_f(scale.value), estimate=scale.as_dict(),
                          marks_m=result["mapping"]["marks_m"], asymmetry=_f(identity["asymmetry"], 4),
                          n_rule_confirmations=identity["n_rule_confirmations"],
                          held_out_residual_m=_f(identity["residual_m"], 3),
                          anchor_rms_px=_f(result["mapping"]["uncertainty"].get("rms_px"), 2))
            values.append(scale.value)
        else:
            reasons.append(result["reason"])
        out["windows"].append(window)
    out["n_windows"] = len(centres)
    out["n_calibrated"] = len(values)
    out["coverage"] = len(values) / max(1, len(centres))
    # The depth-correction tier is reported separately and on purpose: it survives
    # when the metric tier abstains, and it is a weaker claim, not a fallback scale.
    lines = [w["vanishing"] for w in out["windows"]
             if (w.get("vanishing") or {}).get("status") in ("measured", "assumed_horizontal")]
    out["vanishing"] = (sorted(lines, key=lambda v: v["status"] != "measured")[0] if lines
                        else {"status": "unavailable"})
    out["n_vanishing_windows"] = len(lines)
    if not values:
        counts: dict[str, int] = {}
        for r in reasons:
            counts[r] = counts.get(r, 0) + 1
        out["reason"] = max(counts, key=counts.get) if counts else "no_window_calibrated"
        out["reason_counts"] = counts
        return out
    arr = np.array(values, float)
    spread = float(arr.max() / arr.min() - 1.0) if len(arr) > 1 else 0.0
    out["window_spread"] = _f(spread, 4)
    if len(arr) > 1 and spread > agreement_tol:
        out.update(status="abstain", reason="windows_disagree_on_scale",
                   m_per_x=None, window_values=[_f(v) for v in arr])
        return out
    out.update(status="calibrated", m_per_x=_f(float(np.exp(np.median(np.log(arr))))),
               window_values=[_f(v) for v in arr])
    return out


def calibrate_frame(bgr, *, camera_id, source="auto_piste_marks", feet_rows=(), contacts=None,
                    require_broken_centre=True, disagreement_tol=0.05, debug=None) -> dict:
    """Full per-frame pipeline over every plausible band: only an identified set wins.

    Each candidate strip is rectified, searched for painted transverse marks and
    put to the FIE identification test. Zero survivors abstain. Two survivors
    that disagree on the resulting scale by more than `disagreement_tol` also
    abstain: two mutually inconsistent confident answers are not evidence.

    A weaker product is returned SEPARATELY and survives abstention: the ground
    vanishing line, recovered from the piste band (and, when available, from
    unidentified transverse marks). It gives no metres but does give the
    depth-dependent correction, so `status == "abstain"` with
    `vanishing["status"] != "unavailable"` is still a usable result.
    """
    height, width = bgr.shape[:2]
    result = {"camera_id": camera_id, "source": source, "status": "abstain", "reason": None,
              "band": None, "marks": None, "identity": None, "mapping": None, "scale": None,
              "vanishing": {"status": "unavailable"}, "n_band_candidates": 0, "n_identified": 0}
    bands = band_candidates(bgr, feet_rows=feet_rows, contacts=contacts, lab=_lab(bgr))
    result["n_band_candidates"] = len(bands)
    if not bands:
        result["reason"] = "no_piste_band_candidate"
        return result
    reasons: list[str] = []
    solutions, vanishings = [], []
    for band in bands:
        rect, forward, inverse = rectify_band(bgr, band)
        marks = detect_transverse_marks(rect)
        vanish = vanishing_geometry(band, marks.get("marks"), inverse, (width, height), rect.shape)
        if vanish["status"] != "unavailable":
            vanishings.append((band["score"], vanish))
        if marks["status"] != "marks":
            reasons.append("no_transverse_marks")
            continue
        identity = identify_marks(marks["marks"], require_broken_centre=require_broken_centre,
                                  rect_width=rect.shape[1])
        if identity["status"] != "identified":
            reasons.append(identity["reason"] or "unidentified")
            continue
        mapping = ground_map_from_marks(identity, inverse, camera_id=camera_id, source=source,
                                        rect_shape=rect.shape)
        if mapping.get("matrix") is None:
            reasons.append(mapping.get("reason", "ground_map_refused"))
            continue
        scale = longitudinal_scale(mapping, (width, height))
        if scale.value is None:
            reasons.append("scale_not_identifiable")
            continue
        solutions.append({"band": band, "rect": rect, "forward": forward, "inverse": inverse,
                          "marks": marks, "identity": identity, "mapping": mapping, "scale": scale,
                          "rank": (identity["n_rule_confirmations"], -identity["asymmetry"],
                                   band["score"])})
    result["n_identified"] = len(solutions)
    if vanishings:
        vanishings.sort(key=lambda v: (v[1]["status"] == "measured", v[0]), reverse=True)
        result["vanishing"] = vanishings[0][1]
        result["n_vanishing_candidates"] = len(vanishings)
    if not solutions:
        counts: dict[str, int] = {}
        for r in reasons:
            counts[r] = counts.get(r, 0) + 1
        result["reason"] = max(counts, key=counts.get) if counts else "no_transverse_marks"
        result["reason_counts"] = counts
        return result
    solutions.sort(key=lambda s: s["rank"], reverse=True)
    best = solutions[0]
    values = np.array([s["scale"].value for s in solutions], float)
    spread = float(values.max() / values.min() - 1.0) if len(values) > 1 else 0.0
    if spread > disagreement_tol:
        # keep the group that agrees with the best solution; abstain if it is not a clear majority
        agree = np.abs(values / best["scale"].value - 1.0) <= disagreement_tol
        if agree.sum() <= len(values) / 2:
            result.update(reason="band_candidates_disagree_on_scale",
                          disagreement={"spread": _f(spread, 3), "values": [_f(v) for v in values]})
            return result
    band = best["band"]
    if debug is not None:
        debug.update(rect=best["rect"], forward=best["forward"], inverse=best["inverse"],
                     band_lines=(band["top"], band["bottom"]),
                     all_scales=[float(v) for v in values])
    result["band"] = {k: v for k, v in band.items() if k not in ("top", "bottom")}
    result["marks"] = best["marks"]
    result["identity"] = best["identity"]
    result["mapping"] = best["mapping"]
    result["scale"] = best["scale"]
    result["scale_spread_across_bands"] = _f(spread, 3)
    # the winning band's own vanishing geometry is the one consistent with the metric map
    chosen = vanishing_geometry(band, best["marks"].get("marks"), best["inverse"],
                                (width, height), best["rect"].shape)
    if chosen["status"] != "unavailable":
        result["vanishing"] = chosen
    result["status"] = "calibrated"
    return result
