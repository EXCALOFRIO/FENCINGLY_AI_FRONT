"""piste_abs.py - posicion ABSOLUTA en la pista (m desde el centro, + hacia la derecha de la imagen/arbitro).

Idea: en el 'allez' los dos tiradores estan en las lineas de guardia (+-2 m). Leemos el video en ese instante
(clock_running_s[0] + 0.5 s), sacamos las dos poses (YOLO-pose, 3 frames) y fijamos el centro de la pista = punto medio
de los tobillos delanteros (o de las caderas). Se propaga al resto del clip con el paneo acumulado (fondo estatico:
correlacion de fase; en la ventana ya viene en el npz). Los clips SIN allez legible se anclan alineando el fondo
estatico (ORB + similitud RANSAC) con un clip anclado del MISMO asalto (misma camara).

Convenciones: poses del npz normalizadas [x/W, y/H, conf]; x_pista = x_img + pan (fraccion de W). Salida por tirador y
frame (base de tiempos de dataset.prepare): x_abs_m = (x_pista - center_px) * m_per_x.
Uso:  from piste_abs import PisteAbs; pa = PisteAbs(); r = pa.clip(sample, row)   (ver run_all.py)
"""
from __future__ import annotations
import math, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import cv2

import ast, os
WORK = Path(os.environ.get("FENCINGLY_WORK", "work"))


def parse_list(v):
    if isinstance(v, (list, tuple)):
        return list(v)
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    try:
        out = ast.literal_eval(str(v))
        return list(out) if isinstance(out, (list, tuple)) else None
    except Exception:
        return None
from . import dataset as D, video as V, calibration as C

NOSE, L_SHO, R_SHO, L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = 0, 5, 6, 11, 12, 13, 14, 15, 16
CONF = 0.30
CLOCK_BIAS_S = 0.5              # allez real ~ clock_running_s[0] + 0.5 s (lights.CLOCK_BIAS_S)
GUARD_LINE_M = 2.0              # lineas de guardia a +-2 m del centro
ANKLE_BEHIND_M = 0.15           # el tobillo delantero queda ~15 cm detras de la linea -> tobillos a +-2.15 m (4.3 m)
HIP_ALLEZ_M = 5.0               # caderas a ~+-2.5 m (calibration: 5.0-5.4 m)
YOLO_WEIGHTS = os.environ.get("POSE_WEIGHTS", "yolo11s-pose.pt")   # pesos de pose para leer el frame del allez
BG_BAND = (0.03, 0.42)          # banda del fondo estatico (por encima de la pista) para ORB / correlacion de fase
PISTE_HALF_M = 7.0


def _f(x, nd=3):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if not math.isfinite(v) else round(v, nd)


def _get(row, key, default=None):
    if row is None:
        return default
    v = row.get(key, default) if hasattr(row, "get") else getattr(row, key, default)
    if isinstance(v, float) and math.isnan(v):
        return default
    return v


def _nanmed(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return float(np.median(a)) if len(a) else float("nan")


# ----------------------------------------------------------------------------------------------- video
def read_frames(video_path, idx_list) -> dict:
    """Frames BGR en los indices pedidos (lectura secuencial con grab; los indices se ordenan)."""
    idx_list = sorted(set(int(i) for i in idx_list))
    out = {}
    if not idx_list:
        return out
    clip = V.Clip(video_path)
    cap = cv2.VideoCapture(clip.path)
    start = max(0, idx_list[0])
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    i = start; want = set(idx_list); last = idx_list[-1]
    while i <= last:
        if i in want:
            ok, fr = cap.read()
            if not ok:
                break
            out[i] = fr
        elif not cap.grab():
            break
        i += 1
    cap.release()
    return out


def pan_segment(video_path, f_from: int, f_to: int, step: int = 3) -> dict:
    """Paneo acumulado (fraccion de W) del fondo entre el frame f_from y f_to (f_to incluido exactamente), muestreando
    1 de cada `step` frames. Devuelve pan_frac (x_pista(f_to) = x_img(f_to) + pan_frac si el origen es f_from), n frames
    y la fraccion de pasos con respuesta de correlacion baja (paneo no fiable)."""
    if f_to == f_from:
        return {"pan_frac": 0.0, "n": 1, "low_resp": 0.0, "px": 0.0}
    sgn = 1 if f_to > f_from else -1
    idx = sorted(set([f_from] + list(range(f_to, f_from, -sgn * step))))
    fr = read_frames(video_path, idx)
    idx = [i for i in idx if i in fr]
    if len(idx) < 2:
        return {"pan_frac": float("nan"), "n": len(idx), "low_resp": 1.0, "px": float("nan")}
    frames = np.stack([fr[i] for i in idx])
    if sgn < 0:                       # de f_from (posterior) hacia atras: invertimos el orden temporal
        frames = frames[::-1]
    H, W = frames.shape[1:3]
    y0, y1 = int(H * BG_BAND[0]), int(H * BG_BAND[1])
    prev = None; dx = 0.0; low = 0; win = None
    for t in range(len(frames)):
        g = cv2.cvtColor(frames[t, y0:y1], cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, None, fx=0.5, fy=0.5).astype(np.float32)
        if win is None:
            win = cv2.createHanningWindow((g.shape[1], g.shape[0]), cv2.CV_32F)
        if prev is not None:
            (sx, sy), resp = cv2.phaseCorrelate(prev, g, win)
            if resp > 0.05:
                dx += -sx / 0.5
            else:
                low += 1
        prev = g
    return {"pan_frac": float(dx / W), "n": len(idx), "low_resp": low / max(1, len(idx) - 1), "px": float(dx)}


# ----------------------------------------------------------------------------------------------- fondo (ORB)
def bg_align(frame_a: np.ndarray, frame_b: np.ndarray, band=BG_BAND, n_feat: int = 1500) -> dict:
    """Similitud (escala s, traslacion tx) del fondo estatico entre dos frames de la misma camara:
    x_b = s * x_a + tx (px). ORB + ratio test + estimateAffinePartial2D (RANSAC). Devuelve s, tx, ty, n_inliers, n_matches."""
    H, W = frame_a.shape[:2]
    y0, y1 = int(H * band[0]), int(H * band[1])
    ga = cv2.cvtColor(frame_a[y0:y1], cv2.COLOR_BGR2GRAY); gb = cv2.cvtColor(frame_b[y0:y1], cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=n_feat, fastThreshold=10)
    ka, da = orb.detectAndCompute(ga, None); kb, db = orb.detectAndCompute(gb, None)
    out = {"s": float("nan"), "tx": float("nan"), "ty": float("nan"), "n_inliers": 0, "n_matches": 0, "n_kp": (len(ka or []), len(kb or []))}
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return out
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    knn = bf.knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < 0.8 * n.distance]
    out["n_matches"] = len(good)
    if len(good) < 8:
        return out
    pa = np.float32([ka[m.queryIdx].pt for m in good]); pb = np.float32([kb[m.trainIdx].pt for m in good])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=3000, confidence=0.995)
    if M is None or inl is None:
        return out
    n_in = int(inl.sum())
    s = float(math.hypot(M[0, 0], M[0, 1]))
    # con la escala fijada, la traslacion en x se estima de forma robusta sobre los inliers (mediana)
    ii = inl.ravel().astype(bool)
    tx = float(np.median(pb[ii, 0] - s * pa[ii, 0])) if n_in >= 4 else float("nan")
    ty = float(np.median(pb[ii, 1] - s * pa[ii, 1])) if n_in >= 4 else float("nan")
    out.update({"s": s, "tx": tx, "ty": ty, "n_inliers": n_in})
    return out


# ----------------------------------------------------------------------------------------------- ancla allez
def anchor_from_poses(P: np.ndarray, aspect: float) -> dict:
    """P (n,2,17,3) normalizadas (x en fraccion de W, y de H) de n frames en el allez. Centro (fraccion de W) por
    tobillos delanteros y por caderas; distancias; validez."""
    hip = np.nanmean(np.where(P[:, :, [L_HIP, R_HIP], 2:3] >= CONF, P[:, :, [L_HIP, R_HIP], :2], np.nan), axis=2)  # (n,2,2)
    ank = np.where(P[:, :, [L_ANK, R_ANK], 2:3] >= CONF, P[:, :, [L_ANK, R_ANK], :2], np.nan)                    # (n,2,2,2)
    # tobillo delantero: L (izquierda, mira a +x) -> el de mayor x; R -> el de menor x
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fL = np.nanmax(ank[:, 0, :, 0], axis=1); fR = np.nanmin(ank[:, 1, :, 0], axis=1)
        ank_y = np.nanmean(ank[..., 1], axis=(1, 2))
    hx = hip[:, :, 0]
    d = {"c_hip": _nanmed(np.nanmean(hx, axis=1)), "d_hip": _nanmed(hx[:, 1] - hx[:, 0]),
         "c_ank": _nanmed((fL + fR) / 2), "d_ank": _nanmed(fR - fL), "ank_y": _nanmed(ank_y),
         "hip_y": _nanmed(np.nanmean(hip[:, :, 1], axis=1)),
         "xL_hip": _nanmed(hx[:, 0]), "xR_hip": _nanmed(hx[:, 1]), "xL_ank": _nanmed(fL), "xR_ank": _nanmed(fR),
         "n_ok_hip": int(np.isfinite(hx).all(axis=1).sum()), "n_ok_ank": int((np.isfinite(fL) & np.isfinite(fR)).sum())}
    # asimetria: un tirador claramente mas adelantado que el otro respecto al punto medio de caderas
    if np.isfinite(d["c_ank"]) and np.isfinite(d["c_hip"]):
        d["ank_minus_hip_center"] = d["c_ank"] - d["c_hip"]
    else:
        d["ank_minus_hip_center"] = float("nan")
    return d


class PisteAbs:
    def __init__(self, weights=YOLO_WEIGHTS, imgsz: int = 640, clip_scales: pd.DataFrame | None = None,
                 tournament_scale: pd.DataFrame | None = None, verbose: bool = False):
        self._ext = None; self.weights, self.imgsz = weights, imgsz
        self.clip_scales = clip_scales; self.tournament_scale = tournament_scale
        self.verbose = verbose
        self.ref_frames: dict[str, dict] = {}      # clip_id -> {'frame': BGR, 'f': idx, 'kind': 'allez'|'win0'}

    @property
    def ext(self):
        if self._ext is None:
            from . import pose as P
            self._ext = P.PoseExtractor(str(self.weights), imgsz=self.imgsz, device="cpu", batch=4)
        return self._ext

    # ------------------------------------------------------------------ escala
    def scale(self, sample, row) -> dict:
        cid = _get(row, "clip_id") or sample["meta"].get("clip_id")
        if self.clip_scales is not None and cid in set(self.clip_scales["clip_id"]):
            r = self.clip_scales[self.clip_scales["clip_id"] == cid].iloc[0]
            return {"m_per_x": float(r["m_per_x"]), "method": str(r["method"]), "confidence": float(r["confidence"]),
                    "m_per_x_body": _f(r.get("m_per_x_body"))}
        sc = C.clip_scale(sample, row, tournament_scale=self.tournament_scale)
        return {"m_per_x": sc["m_per_x"], "method": sc["method"], "confidence": sc["confidence"], "m_per_x_body": sc["m_per_x_body"]}

    # ------------------------------------------------------------------ allez
    def allez_anchor(self, sample: dict, row, video_path, n_frames: int = 3) -> dict:
        """Centro de pista (fraccion de W, en el sistema 'x_pista' de la ventana: x_img + pan del npz) desde el allez.
        Si el allez cae dentro de la ventana usa las poses del npz; si no, lee el video (YOLO-pose en n_frames) y
        estima el paneo allez -> inicio de ventana."""
        meta = sample["meta"]; fps = float(meta["fps"]); f0 = int(meta["f0"]); W, H = meta.get("size") or [1280, 720]
        clk = parse_list(_get(row, "clock_running_s")) or meta.get("clock_running_s")
        out = {"anchor": None, "reason": None}
        if not clk or len(clk) != 2 or clk[0] is None or not np.isfinite(float(clk[0])):
            out["reason"] = "no_clock"; return out
        if float(clk[0]) <= 0.05:
            out["reason"] = "allez_censored"; return out
        t_allez = float(clk[0]) + CLOCK_BIAS_S
        t_touch = float(meta.get("t_touch_s", _get(row, "t_touch_s", np.nan)))
        if np.isfinite(t_touch) and t_allez > t_touch - 0.4:
            out["reason"] = "allez_after_touch"; return out
        f_allez = int(round(t_allez * fps))
        Traw = len(sample["poses"])
        pan_npz = np.asarray(sample["pan"], np.float32)
        aspect = W / H
        t0 = time.time()
        if f0 <= f_allez < f0 + Traw - n_frames:          # dentro de la ventana: poses del npz
            k = f_allez - f0
            P = sample["poses"][k:k + n_frames].astype(np.float32)
            A = anchor_from_poses(P, aspect)
            pan_a2w = float(pan_npz[k])                   # x_pista(win) = x_img(k) + pan_npz[k] (poses crudas = coords de imagen)
            src = "npz"; pan_diag = {"n": 0, "low_resp": 0.0}
            frs = read_frames(video_path, [f_allez])
            fr_allez = frs.get(f_allez)
        else:
            from . import pose as PO
            try:
                o = PO.extract_clip(self.ext, video_path, f_allez, f_allez + n_frames)
            except Exception as e:
                out["reason"] = f"pose_error:{type(e).__name__}"; return out
            if "error" in o["meta"]:
                out["reason"] = "pose_fail:" + str(o["meta"]["error"])[:40]; return out
            P = o["poses"].astype(np.float32)
            A = anchor_from_poses(P, aspect)
            fr_allez = o["_frames"][0]
            pd_ = pan_segment(video_path, f_allez, f0, step=3)
            if not np.isfinite(pd_["pan_frac"]):
                out["reason"] = "pan_fail"; return out
            # x_pista(ventana) = x_img(t) + pan_npz(t)   (origen: fondo en f0)
            # x_pista(allez)   = x_img(allez) - pan_frac(allez->f0)   (llevado al mismo origen f0)
            pan_a2w = -pd_["pan_frac"]
            src = "video"; pan_diag = {"n": pd_["n"], "low_resp": pd_["low_resp"]}
        if fr_allez is not None:
            self.ref_frames[meta["clip_id"]] = {"frame": fr_allez, "f": f_allez, "kind": "allez"}
        # centro: tobillos delanteros si ambos validos; si no caderas
        if A["n_ok_ank"] >= 1 and np.isfinite(A["c_ank"]):
            c_img, c_src = A["c_ank"], "front_ankles"
        elif A["n_ok_hip"] >= 1 and np.isfinite(A["c_hip"]):
            c_img, c_src = A["c_hip"], "hips"
        else:
            out["reason"] = "no_poses_at_allez"; return out
        out.update({"anchor": "allez", "src": src, "f_allez": f_allez, "t_allez": round(t_allez, 2), "gap_s": round(f0 / fps - t_allez, 2),
                    "center_img_allez": c_img, "center_src": c_src, "pan_a2w": pan_a2w, "center_px_win": c_img + pan_a2w,
                    "pan_low_resp": pan_diag["low_resp"], "pan_n": pan_diag["n"], "secs": round(time.time() - t0, 1), **A})
        return out

    # ------------------------------------------------------------------ clip completo
    def clip(self, sample: dict, row, video_path, external_anchor: dict | None = None, allez_res: dict | None = None,
             max_log_ratio: float = 0.25) -> dict:
        """Posicion absoluta por frame. external_anchor: {'center_px_win', 'm_per_x', 'method', 'confidence', ...}
        (propagado desde otro clip del asalto) usado si no hay allez propio ACEPTADO (|log(d_tobillos*m/4.3)| <=
        max_log_ratio: tiradores realmente en las lineas). allez_res: resultado previo de allez_anchor (evita repetir YOLO)."""
        meta = sample["meta"]; W, H = meta.get("size") or [1280, 720]
        poses, lights, _a, fps = D.prepare(sample)
        T = poses.shape[0]
        from .sample_time import sample_touch_frame, time_reliability
        event_frame = sample_touch_frame(sample, fps)
        timing = time_reliability(sample, fps)
        if not T or event_frame is None or "camera_cuts" in timing["flags"]:
            return {"clip_id": meta.get("clip_id"), "T": T, "fps": fps, "end": event_frame, "method": "none", "confidence": 0.0,
                    "center_px": None, "m_per_x": None, "x_abs": np.full((T, 2), np.nan), "t": np.full(T, np.nan),
                    "reason": "camera_frames_not_registered" if "camera_cuts" in timing["flags"] else "missing_touch_time",
                    "timing_warnings": timing["flags"]}
        end = event_frame
        g1 = max(1, int(round(0.5 * fps)))
        hip = np.nanmean(np.where(poses[:, :, [L_HIP, R_HIP], 2:3] >= CONF, poses[:, :, [L_HIP, R_HIP], :2], np.nan), axis=2)  # (T,2,2)
        x = hip[:, :, 0]
        sc = self.scale(sample, row)
        m_per_x = float(sc["m_per_x"]) if sc["m_per_x"] is not None else float("nan")
        res = {"clip_id": meta["clip_id"], "T": T, "fps": fps, "end": end, "m_per_x_calib": _f(m_per_x), "scale_method": sc["method"],
               "scale_conf": sc["confidence"], "method": "none", "confidence": 0.0, "center_px": None}
        A = allez_res if allez_res is not None else self.allez_anchor(sample, row, video_path)
        res["allez"] = {k: (_f(v, 4) if isinstance(v, float) else v) for k, v in A.items() if k != "frame"}
        center = None; conf = 0.0; method = "none"; m_use = m_per_x
        accepted = False
        if A.get("anchor") == "allez":
            center = A["center_px_win"]; method = "allez_" + A["src"]
            # escala por pista (4.3 m entre tobillos delanteros / 5.0 m entre caderas) como comprobacion
            m_ank = (2 * (GUARD_LINE_M + ANKLE_BEHIND_M)) / A["d_ank"] if (np.isfinite(A["d_ank"]) and A["d_ank"] > 0.05) else float("nan")
            m_hip = HIP_ALLEZ_M / A["d_hip"] if (np.isfinite(A["d_hip"]) and A["d_hip"] > 0.05) else float("nan")
            res["m_per_x_allez_ank"], res["m_per_x_allez_hip"] = _f(m_ank), _f(m_hip)
            if not np.isfinite(m_use):
                m_use = m_ank if np.isfinite(m_ank) else m_hip
                res["scale_method"] = "allez_piste"
            ratio = (m_ank / m_use) if (np.isfinite(m_ank) and np.isfinite(m_use)) else float("nan")
            if not np.isfinite(ratio) and np.isfinite(m_hip) and np.isfinite(m_use):
                ratio = m_hip / m_use
            res["scale_ratio_ank_vs_calib"] = _f(ratio)
            # confianza: poses validas, coherencia de escala (tiradores realmente en las lineas), paneo fiable
            accepted = bool(np.isfinite(ratio) and ratio > 0 and np.isfinite(m_use) and m_use > 0)
            conf = 0.5 if accepted else 0.0
            if not accepted:
                method += "(unverified_scale)"
            if np.isfinite(ratio) and ratio > 0:
                conf += 0.3 * float(np.clip(1 - abs(math.log(ratio)) / max_log_ratio, 0, 1))
                if abs(math.log(ratio)) > max_log_ratio:
                    method += "(not_on_lines?)"; accepted = False; conf = 0.2
            conf += 0.1 * (A["center_src"] == "front_ankles") + 0.1 * (A.get("pan_low_resp", 0) < 0.2)
            if A["src"] == "video" and A.get("pan_low_resp", 0) > 0.5:
                conf *= 0.6
        res["allez_accepted"] = accepted
        if not accepted and external_anchor is not None and external_anchor.get("center_px_win") is not None:
            center = external_anchor["center_px_win"]; method = external_anchor.get("method", "bout_bg")
            conf = float(external_anchor.get("confidence", 0.3))
            if external_anchor.get("m_per_x") is not None and np.isfinite(external_anchor["m_per_x"]):
                m_use = float(external_anchor["m_per_x"])
            accepted = bool(np.isfinite(center) and np.isfinite(m_use) and m_use > 0 and conf >= 0.5)
        res.update({"method": method, "confidence": _f(conf, 2), "confidence_kind": "heuristic_support_not_position_accuracy",
                    "center_px": _f(center, 4), "m_per_x": _f(m_use), "position_unit": "m", "position_origin": "estimated_piste_center",
                    "timing_warnings": timing["flags"], "absolute_position_eligible": accepted})
        x_abs = (x - center) * m_use if accepted else np.full_like(x, np.nan)
        x_abs = np.where(timing["pose_observed"] & timing["supported"][:, None], x_abs, np.nan)
        res["x_abs"] = x_abs.astype(np.float32)
        res["t"] = ((np.arange(T) - end) / fps).astype(np.float32)
        distance_observed = timing["pose_observed"].all(axis=1) & timing["supported"]
        res["dist_m"] = np.where(distance_observed, (x[:, 1] - x[:, 0]) * m_use, np.nan).astype(np.float32) if np.isfinite(m_use) else np.full(T, np.nan, np.float32)
        for i, s in enumerate(("L", "R")):
            xs = _nanmed(x_abs[:g1, i]); xt = float(x_abs[end, i]) if np.isfinite(x_abs[end, i]) else np.nan
            res[f"x_abs_start_{s}"] = _f(xs, 2); res[f"x_abs_touch_{s}"] = _f(xt, 2)
        res["dist_start_m"] = _f(_nanmed(res["dist_m"][:g1]), 2)
        res["dist_touch_m"] = _f(res["dist_m"][end], 2)
        if A.get("anchor") == "allez" and np.isfinite(m_use):
            res["dist_allez_hip_m"] = _f(A["d_hip"] * m_use, 2); res["dist_allez_ank_m"] = _f(A["d_ank"] * m_use, 2)
        return res

    # ------------------------------------------------------------------ propagacion por asalto
    def win0_frame(self, sample, video_path):
        meta = sample["meta"]; cid = meta["clip_id"]
        if cid in self.ref_frames and self.ref_frames[cid]["kind"] == "win0":
            return self.ref_frames[cid]
        f0 = int(meta["f0"])
        fr = read_frames(video_path, [f0]).get(f0)
        d = {"frame": fr, "f": f0, "kind": "win0"}
        if fr is not None:
            self.ref_frames[cid + "|win0"] = d
        return d

    def propagate(self, src_res: dict, src_ref: dict, dst_sample: dict, dst_video) -> dict | None:
        """Ancla el clip destino alineando el fondo del frame de referencia del clip anclado (allez, centro conocido en
        px de IMAGEN) con el primer frame de la ventana del destino. x_b = s*x_a + tx -> centro_b = s*c_a + tx (px),
        escala_b = escala_a / s."""
        if src_ref is None or src_ref.get("frame") is None:
            return None
        dst_ref = self.win0_frame(dst_sample, dst_video)
        if dst_ref.get("frame") is None:
            return None
        W = src_ref["frame"].shape[1]
        al = bg_align(src_ref["frame"], dst_ref["frame"])
        if al["n_inliers"] < 25 or not np.isfinite(al["tx"]) or not (0.6 < al["s"] < 1.7):
            return {"ok": False, **al}
        c_a_img = src_res["allez"]["center_img_allez"]           # fraccion de W en el frame del allez del clip fuente
        c_b_img = (al["s"] * c_a_img * W + al["tx"]) / W          # fraccion de W en el frame f0 del destino (pan_npz=0 en f0)
        m_b = src_res["m_per_x"] / al["s"] if src_res.get("m_per_x") else None
        conf = 0.25 + 0.25 * min(1.0, al["n_inliers"] / 60) + 0.2 * float(src_res.get("confidence") or 0)
        return {"ok": True, "center_px_win": c_b_img, "m_per_x": m_b, "method": "bout_bg", "confidence": round(conf, 2),
                "src_clip": src_res["clip_id"], **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in al.items()}}
