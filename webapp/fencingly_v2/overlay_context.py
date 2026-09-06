"""overlay_context: contexto del asalto a partir del overlay (tipo de overlay, ronda/fase, competicion, extras).

API
    overlay_type(path)  -> dict(has_overlay, style in {fie_std, olympic, other, none}, band_y, confidence, ...)
    read_round(path)    -> dict(round in {poule,T64,T32,T16,QF,SF,F,bronze,unknown}, raw, where, conf, competition, ...)
    read_context(path)  -> dict con todo (overlay_type + read_round + extras: keywords PRIORITE/VIDEO/CARD, P-cards...)

Barato en CPU: 3 frames por clip (10 %, 50 %, 90 %), OCR (rapidocr det+rec, 1 hilo) SOLO sobre la banda superior
(0..12 % H) y la banda inferior (78 % H..H) de 2 frames. Sin excepciones hacia fuera: si algo falla -> style 'none' /
round 'unknown' y campo 'error'.

Hallazgos (ver REPORT.md): la RONDA solo aparece como texto en (a) el overlay FIE 'Tissot' 2014-2020: rotulo top-left
'Tableau 64/32/16/08' (a veces con 'Grand Prix Turin 2020' encima), intermitente; (b) overlays no FIE: Kazan 2020
'TABLE 64' (top-left), Paris 2022 'Tableau 64' (bajo el marcador), Vancouver 2022 "Men's Epee - T64" (top-centro),
Kazan 2021 'Men tableau of 32 - Match 8' (top-left). En el overlay FIE 2021-2023 (sin Tissot) NO se muestra la ronda.
'1st Round'/'2nd Round' (Argel 2022) es el PERIODO de sable (mitades), no la ronda: se ignora.
"""
from __future__ import annotations
import os, re, sys, time, unicodedata
from pathlib import Path
import numpy as np
import cv2

os.environ.setdefault("OMP_NUM_THREADS", "1")

# geometria canonica FIE (fraccion de W,H) -- identica a fencingly_v2/lights.py
PRIOR_L = (0.120, 0.852, 0.470, 0.910)
PRIOR_R = (0.530, 0.852, 0.880, 0.910)
BAND_FRAC = 0.78
TOP_FRAC = 0.12
FRACS = (0.10, 0.50, 0.90)      # frames muestreados
OCR_FRAMES = (1, 2)             # indices de FRACS sobre los que se hace OCR (50 %, 90 %)

_ENGINE = None


# ------------------------------------------------------------------------------------------------------ OCR
def _ocr():
    """RapidOCR con 1 hilo (la version instalada no expone intra_op_num_threads: se parchea SessionOptions)."""
    global _ENGINE
    if _ENGINE is None:
        import onnxruntime as ort
        import rapidocr_onnxruntime.utils as ru
        _orig = ort.SessionOptions

        def _so():
            o = _orig(); o.intra_op_num_threads = 1; o.inter_op_num_threads = 1
            return o
        ru.SessionOptions = _so
        from rapidocr_onnxruntime import RapidOCR
        eng = RapidOCR()
        # bandas anchas y finas: no saltar la deteccion por relacion de aspecto ni reescalar el lado MENOR a 736
        eng.width_height_ratio = -1
        eng.min_height = 12
        eng.use_angle_cls = False
        try:
            op = eng.text_detector.preprocess_op[0]
            op.limit_type = "max"; op.limit_side_len = 1280; op.resize_type = 0
        except Exception:
            pass
        _ENGINE = eng
    return _ENGINE


def ocr_lines(img: np.ndarray, scale: float = 1.0, min_score: float = 0.5):
    """Deteccion + reconocimiento sobre un recorte. Devuelve [(texto, conf, [x0,y0,x1,y1] en coords del recorte)]."""
    if img is None or img.size == 0 or min(img.shape[:2]) < 8:
        return []
    im = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1.0 else img
    try:
        res, _ = _ocr()(im)
    except Exception:
        return []
    out = []
    for box, txt, conf in (res or []):
        conf = float(conf)
        if conf < min_score or not txt.strip():
            continue
        xs = [p[0] / scale for p in box]; ys = [p[1] / scale for p in box]
        out.append((txt.strip(), round(conf, 3), [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]))
    return out


# --------------------------------------------------------------------------------------------------- frames
def sample_frames(path, fracs=FRACS):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    for f in fracs:
        if n <= 0:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(n - 1, int(n * f))))
        ok, fr = cap.read()
        if ok and fr is not None:
            frames.append(fr)
    cap.release()
    return frames, {"n_frames": n, "fps": round(fps, 3)}


def _blue(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return (hsv[..., 0] > 95) & (hsv[..., 0] < 130) & (hsv[..., 1] > 60) & (hsv[..., 2] > 40)


def _static_mask(frames, thr=10):
    g = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.int16) for f in frames]
    if len(g) < 2:
        return np.ones(g[0].shape, bool)
    d = np.zeros(g[0].shape, np.int16)
    for i in range(len(g) - 1):
        d = np.maximum(d, np.abs(g[i + 1] - g[i]))
    return d < thr


def _flat_mask(bgr, thr=6.0):
    """Zonas de color casi uniforme (relleno de cajas graficas): std local 5x5 < thr."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    m = cv2.blur(g, (5, 5)); m2 = cv2.blur(g * g, (5, 5))
    return np.sqrt(np.maximum(m2 - m * m, 0)) < thr


def _rect_components(mask, W, H, min_w=0.10, min_h=0.02, max_w=0.9, max_h=0.6, fill=0.6):
    """Componentes rectangulares (relleno alto) de una mascara binaria de la banda -> [x0,y0,x1,y1]."""
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    out = []
    bh = mask.shape[0]
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if w < min_w * W or h < min_h * H or w > max_w * W or h > max_h * bh:
            continue
        if a < fill * w * h:
            continue
        out.append([x, y, x + w, y + h])
    return out


# ------------------------------------------------------------------------------------------------ overlay_type
def overlay_type(path, frames=None, ocr_hits=None) -> dict:
    """Clasificador barato del overlay. frames: lista de frames ya muestreados (opcional).
    ocr_hits: lista de textos OCR de la banda inferior (opcional; refuerza 'other')."""
    t0 = time.time()
    out = {"has_overlay": False, "style": "none", "band_y": None, "confidence": 0.0, "top_graphic": False,
           "notes": []}
    try:
        if frames is None:
            frames, _ = sample_frames(path)
        if not frames:
            out["notes"].append("sin frames"); out["t_s"] = round(time.time() - t0, 2); return out
        H, W = frames[0].shape[:2]
        y0 = int(BAND_FRAC * H)
        band = [f[y0:] for f in frames]
        static = _static_mask(band)
        mean = np.mean(np.stack(band).astype(np.float32), 0).astype(np.uint8)
        blue = _blue(mean) & static
        # pista azul estatica (Tokio 2020, El Cairo 2022): quitar componentes 'gigantes' (w > 85 % W o h > 50 % banda)
        bh = blue.shape[0]
        n_c, lab_c, st_c, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(blue.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 15), np.uint8)))
        giant = np.zeros_like(blue)
        for i in range(1, n_c):
            if st_c[i][2] > 0.85 * W or st_c[i][3] > 0.5 * bh:
                giant |= (lab_c == i)
        blue_all = blue.copy()
        if giant.any():
            blue &= ~giant; out["notes"].append("componente azul gigante (pista) excluido")
        # (1) FIE estandar: cajas azules estaticas en la geometria canonica
        def frac(p, m=None):
            m = blue if m is None else m
            bx = [int(p[0] * W), int(p[1] * H) - y0, int(p[2] * W), int(p[3] * H) - y0]
            sub = m[max(0, bx[1]):bx[3], bx[0]:bx[2]]
            return float(sub.mean()) if sub.size else 0.0
        fl, fr_ = frac(PRIOR_L), frac(PRIOR_R)
        if min(fl, fr_) <= 0.30 and giant.any():
            # las cajas pudieron fundirse con una pista azul: aceptar si dentro hay texto blanco (3-35 %) y el hueco
            # central del reloj no es azul
            hsv_b = cv2.cvtColor(mean, cv2.COLOR_BGR2HSV)
            white = (hsv_b[..., 1] < 50) & (hsv_b[..., 2] > 190)
            wl, wr = frac(PRIOR_L, white), frac(PRIOR_R, white)
            fl2, fr2 = frac(PRIOR_L, blue_all), frac(PRIOR_R, blue_all)
            out["white_frac_LR"] = [round(wl, 3), round(wr, 3)]
            if min(fl2, fr2) > 0.30 and 0.03 <= wl <= 0.35 and 0.03 <= wr <= 0.35 and frac((0.478, 0.862, 0.522, 0.900), blue_all) < 0.5:
                fl, fr_ = fl2, fr2; blue = blue_all; out["notes"].append("cajas azules fundidas con la pista: validadas por texto blanco")
        # hueco central (reloj blanco en el FIE estandar; barra azul CONTINUA en el estilo ruso Kazan/S.Petersburgo/Sochi)
        fc = frac((0.478, 0.862, 0.522, 0.900))
        out["blue_frac_LR"] = [round(fl, 3), round(fr_, 3)]; out["blue_frac_center"] = round(fc, 3)
        if min(fl, fr_) > 0.30:
            if fc > 0.5:
                out.update(has_overlay=True, style="other", band_y=int(PRIOR_L[1] * H), confidence=0.7)
                out["notes"].append("barra azul continua bajo el centro (estilo ruso), no FIE estandar")
            else:
                out.update(has_overlay=True, style="fie_std", band_y=int(PRIOR_L[1] * H), confidence=round(min(1.0, min(fl, fr_) / 0.6), 3))
            out["t_s"] = round(time.time() - t0, 2); return out
        # cajas azules anchas detectadas (geometria distinta: overlays FIE antiguos / reescalados)
        bl_boxes = _rect_components(blue, W, H, min_w=0.12, min_h=0.02)
        left = [b for b in bl_boxes if (b[0] + b[2]) / 2 < W / 2]; right = [b for b in bl_boxes if (b[0] + b[2]) / 2 >= W / 2]
        if left and right:
            out.update(has_overlay=True, style="fie_std", band_y=y0 + min(b[1] for b in bl_boxes), confidence=0.5)
            out["notes"].append("cajas azules fuera de la geometria canonica"); out["fie_boxes"] = [[b[0], b[1] + y0, b[2], b[3] + y0] for b in bl_boxes]
            out["t_s"] = round(time.time() - t0, 2); return out
        # (2) cajas graficas genericas: estaticas + color plano + rectangulares (cualquier color)
        flat = _flat_mask(mean) & static
        hsv = cv2.cvtColor(mean, cv2.COLOR_BGR2HSV)
        boxes = _rect_components(flat, W, H, min_w=0.10, min_h=0.02, max_w=0.9, max_h=0.7, fill=0.55)
        boxes = [b for b in boxes if b[3] - b[1] < 0.12 * H]      # una caja de overlay no mide mas de 12 % H
        out["graphic_boxes"] = [[b[0], b[1] + y0, b[2], b[3] + y0] for b in boxes]
        # olimpico (Tokio 2020): cajas grises claras (S<50, V 140-235) L y R a la misma altura
        grey = []
        for b in boxes:
            sub = hsv[b[1]:b[3], b[0]:b[2]]
            s, v = float(np.median(sub[..., 1])), float(np.median(sub[..., 2]))
            if s < 50 and 140 < v < 235:
                grey.append(b)
        gl = [b for b in grey if (b[0] + b[2]) / 2 < W / 2]; gr = [b for b in grey if (b[0] + b[2]) / 2 >= W / 2]
        n_text = len(ocr_hits) if ocr_hits is not None else None
        if gl and gr and abs(gl[0][1] - gr[0][1]) < 0.02 * H:
            # cajas grises L/R a la misma altura: Tokio 2020 (OBS) pero tambien Madrid 2022 -> 'other' con nota; read_context
            # lo sube a 'olympic' si el OCR lee EUROSPORT / TOKYO 2020
            out.update(has_overlay=True, style="other", band_y=y0 + min(gl[0][1], gr[0][1]), confidence=0.6)
            out["notes"].append("grey_boxes_LR (candidato olympic)")
        elif boxes:
            conf = 0.35 + 0.15 * min(len(boxes), 2)
            if n_text is not None:
                conf = min(0.95, conf + 0.1 * min(n_text, 3)) if n_text else conf * 0.6
            out.update(has_overlay=conf >= 0.4, style="other" if conf >= 0.4 else "none",
                       band_y=y0 + min(b[1] for b in boxes), confidence=round(conf, 3))
        elif n_text:
            out.update(has_overlay=True, style="other", band_y=y0, confidence=0.4)
            out["notes"].append("solo texto OCR en la banda inferior, sin cajas planas")
        # (3) grafico en la banda superior (rotulo top-left 'Tableau', marcador Kazan 2021, Vancouver)
        top = [f[: int(TOP_FRAC * H)] for f in frames]
        tstatic = _static_mask(top); tmean = np.mean(np.stack(top).astype(np.float32), 0).astype(np.uint8)
        tboxes = _rect_components(_flat_mask(tmean) & tstatic, W, H, min_w=0.06, min_h=0.02, max_w=0.6, max_h=0.9, fill=0.6)
        out["top_graphic"] = bool(tboxes); out["top_boxes"] = tboxes
    except Exception as e:                                   # robustez: nunca propagar
        out["error"] = repr(e)
    out["t_s"] = round(time.time() - t0, 2)
    return out


# --------------------------------------------------------------------------------------------------- ronda
def _strip(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


_ROUND_PATTERNS = [
    # (regex sobre texto normalizado en mayusculas sin acentos, valor)
    (r"\bTABLEAU\s*(?:DE|OF)?\s*0?(64|32|16)\b", "T"),
    (r"\bTABLE\s*(?:OF)?\s*0?(64|32|16)\b", "T"),
    (r"\bROUND\s*OF\s*0?(64|32|16)\b", "T"),
    (r"\bT\s?(64|32|16)\b", "T"),
    (r"\b1/(64|32|16)\b", "T"),
    (r"\bTABLEAU\s*(?:DE|OF)?\s*0?8\b|\bTABLE\s*(?:OF)?\s*0?8\b|\bT0?8\b|\bQUARTER|\bQUART|\b1/4\b|\bQF\b", "QF"),
    (r"\bTABLEAU\s*(?:DE|OF)?\s*0?4\b|\bTABLE\s*(?:OF)?\s*0?4\b|\bT0?4\b|\bSEMI|\bDEMI|\b1/2\s*FINAL|\bSF\b", "SF"),
    (r"\bBRONZE|\b3RD\s*PLACE|\bTHIRD\s*PLACE|\b3EME?\s*PLACE", "bronze"),
    (r"\bGOLD\s*MEDAL|\bFINALE?\b(?!\s*(?:S|D|DE|OF)\b)", "F"),
    (r"\bPOULE|\bPOOL\b|\bPOULES", "poule"),
]
_OCR_FIX = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "|": "1", "S": "5", "B": "8", "Z": "2"})


def normalize_round(txt: str):
    """Texto OCR -> (round, match) o (None, None). Ignora '1st/2nd Round' (periodo de sable en Argel 2022)."""
    t = _strip(txt).upper()
    t = re.sub(r"\s+", " ", t)
    if re.search(r"\b(1ST|2ND|3RD|FIRST|SECOND|THIRD)\s*ROUND\b", t):
        return None, None
    for pat, val in _ROUND_PATTERNS:
        m = re.search(pat, t)
        if m:
            if val == "T":
                return f"T{m.group(1)}", m.group(0)
            return val, m.group(0)
    # 'TABLEAU 6A' / 'TABLEAU 3Z' -> corregir confusiones de digitos y reintentar
    m = re.search(r"\b(TABLEAU|TABLE)\s*(?:DE|OF)?\s*([0-9OoIlSBZ|]{1,2})\b", t)
    if m:
        d = m.group(2).translate(_OCR_FIX)
        if d in ("64", "32", "16"):
            return f"T{d}", m.group(0)
        if d in ("8", "08"):
            return "QF", m.group(0)
        if d in ("4", "04"):
            return "SF", m.group(0)
        if d in ("2", "02"):
            return "F", m.group(0)
    return None, None


_COMP_RE = re.compile(r"(WORLD CUP|COUPE DU MONDE|GRAND PRIX|CHAMPIONSHIPS?|CHAMPIONNATS?|CHAMPS|OLYMPIC|CUP\b|TROFEO|TROPHY|"
                      r"SATELLITE|CIP\b|COPPA|COPA|POKAL|CHALLENGE|MEMORIAL|MASTERS|VILLA DE|CIUDAD DE|GRAND-PRIX|OPEN\b)")
_WEAPON_RE = re.compile(r"(FLEURET|FOIL|EPEE|ESPADA|SABRE|SABER|SABLE|SPADA|FIORETTO|SCIABOLA)")
_GENDER_RE = re.compile(r"(MEN'?S|WOMEN'?S|WOMEN|MEN\b|MASCULIN[OA]?|FEMININ[EOA]?|FEMENIN[AO]|FEMMES|HOMMES|DAMES|HERREN|DAMEN|MALE|FEMALE)")
_KEYWORDS = {"priority": r"PRIORIT[EY]|PRIORITE|PRIORITY", "video": r"\bVIDEO\b|\bREVIEW\b|\bVAR\b",
             "card": r"\bCARD\b|\bPCARD\b|\bP-CARD\b|\bCARTON", "piste": r"\bPISTE\b|\bPISTA\b", "match": r"\bMATCH\s*\d+|\bBOUT\s*\d+"}


def read_round(path, frames=None, hits=None) -> dict:
    """Ronda y competicion por OCR de las bandas superior e inferior (2 frames). hits: lista OCR ya calculada
    [(txt, conf, box_full, where)] (opcional)."""
    t0 = time.time()
    out = {"round": "unknown", "round_raw": None, "round_where": None, "round_conf": 0.0, "competition": None,
           "weapon_txt": None, "gender_txt": None, "texts": [], "keywords": {}}
    try:
        if hits is None:
            if frames is None:
                frames, _ = sample_frames(path)
            hits = ocr_bands(frames)
        votes = {}
        for (txt, conf, box, where) in hits:
            out["texts"].append({"txt": txt, "conf": conf, "box": box, "where": where})
            r, raw = normalize_round(txt)
            if r:
                v = votes.setdefault(r, {"conf": 0.0, "raw": raw, "where": where, "n": 0})
                v["conf"] += conf; v["n"] += 1
            T = _strip(txt).upper()
            if _COMP_RE.search(T) and (out["competition"] is None or len(txt) > len(out["competition"])):
                out["competition"] = txt
            mw = _WEAPON_RE.search(T)
            if mw and not out["weapon_txt"]:
                out["weapon_txt"] = mw.group(1)
            mg = _GENDER_RE.search(T)
            if mg and not out["gender_txt"]:
                out["gender_txt"] = mg.group(1)
            for k, pat in _KEYWORDS.items():
                if re.search(pat, T):
                    out["keywords"].setdefault(k, []).append(txt)
        if votes:
            best = max(votes.items(), key=lambda kv: kv[1]["conf"])
            out["round"] = best[0]; out["round_raw"] = best[1]["raw"]; out["round_where"] = best[1]["where"]
            out["round_conf"] = round(best[1]["conf"] / best[1]["n"], 3)
            if len(votes) > 1:
                out["round_alternatives"] = {k: round(v["conf"] / v["n"], 3) for k, v in votes.items()}
    except Exception as e:
        out["error"] = repr(e)
    out["t_s"] = round(time.time() - t0, 2)
    return out


def ocr_bands(frames, plan=(("top", 1), ("top", 2), ("bottom", 1)), seen=None):
    """OCR de la banda superior (0..12 % H, x1.5: el rotulo 'Tableau' es pequeno) y/o la inferior (78 % H..H) segun
    plan = [(where, idx_frame)]. Devuelve [(txt, conf, [x0,y0,x1,y1] en coords del frame, where)] deduplicado."""
    hits = []
    seen = set() if seen is None else seen
    if not frames:
        return hits
    H, W = frames[0].shape[:2]
    yb = int(BAND_FRAC * H); yt = int(TOP_FRAC * H)
    s = 720.0 / H if H > 720 else 1.0        # 1080p: reducir a 720p equivalente (el OCR no necesita mas)
    for where, i in plan:
        if i >= len(frames):
            continue
        f = frames[i]
        crop, oy, sc = (f[:yt], 0, 1.5) if where == "top" else (f[yb:], yb, 1.0)
        if s != 1.0:
            crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        for txt, conf, box in ocr_lines(crop, scale=sc):
            key = (where, re.sub(r"\W", "", txt).upper())
            if key in seen:
                continue
            seen.add(key)
            bx = [int(box[0] / s), int(box[1] / s) + oy, int(box[2] / s), int(box[3] / s) + oy]
            hits.append((txt, conf, bx, where))
    return hits


# ---------------------------------------------------------------------------------------------- P-cards / extras
def detect_pcards(frames, band_y0):
    """Cuadraditos amarillos/rojos ESTATICOS en la banda del overlay (tarjetas P/amarilla/roja): blobs saturados
    pequenos (0.006-0.035 W) presentes en todos los frames muestreados. Devuelve lista de dict(color, box)."""
    out = []
    if not frames:
        return out
    H, W = frames[0].shape[:2]
    band = np.stack([f[band_y0:] for f in frames])
    hsv = cv2.cvtColor(band.reshape(-1, band.shape[2], 3), cv2.COLOR_BGR2HSV).reshape(band.shape)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    masks = {"yellow": (h >= 18) & (h <= 38) & (s > 140) & (v > 150), "red": ((h <= 8) | (h >= 172)) & (s > 150) & (v > 140)}
    for col, m in masks.items():
        st_ = m.all(0).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(st_)
        for i in range(1, n):
            x, y, w, hh, a = (int(t) for t in st[i])
            if 0.006 * W <= w <= 0.035 * W and 0.012 * H <= hh <= 0.06 * H and a >= 0.6 * w * hh and 0.4 <= w / max(hh, 1) <= 2.5:
                out.append({"color": col, "box": [x, band_y0 + y, x + w, band_y0 + y + hh]})
    return out


def read_context(path) -> dict:
    """Todo el contexto del overlay de un clip. Nunca lanza: errores en 'error'."""
    t0 = time.time()
    path = Path(path)
    out = {"clip": path.stem, "path": str(path)}
    try:
        frames, meta = sample_frames(path)
        out.update(meta)
        if not frames:
            out.update({"overlay": {"has_overlay": False, "style": "none", "band_y": None, "confidence": 0.0},
                        "round": "unknown", "error": "sin frames"})
            out["t_s"] = round(time.time() - t0, 2); return out
        seen = set()
        hits = ocr_bands(frames, plan=(("top", 1), ("top", 2), ("bottom", 1)), seen=seen)
        bottom_hits = [h for h in hits if h[3] == "bottom"]
        ot = overlay_type(path, frames=frames, ocr_hits=bottom_hits)
        if ot.get("style") != "fie_std":      # overlays no FIE: la ronda puede estar bajo el marcador -> 2o frame inferior
            hits += ocr_bands(frames, plan=(("bottom", 2),), seen=seen)
        rd = read_round(path, frames=frames, hits=hits)
        out["overlay"] = ot
        out["round"] = rd["round"]; out["round_raw"] = rd["round_raw"]; out["round_where"] = rd["round_where"]
        out["round_conf"] = rd["round_conf"]; out["competition"] = rd["competition"]
        out["weapon_txt"] = rd["weapon_txt"]; out["gender_txt"] = rd["gender_txt"]; out["keywords"] = rd["keywords"]
        out["texts"] = rd["texts"]
        # tarjetas / P-cards solo si hay overlay
        if ot.get("has_overlay") and ot.get("band_y") is not None:
            H = frames[0].shape[0]
            out["pcards"] = detect_pcards(frames, int(BAND_FRAC * H))
        else:
            out["pcards"] = []
        # 'olympic' tambien por texto (EUROSPORT / TOKYO 2020 en las bandas)
        alltxt = " ".join(_strip(h[0]).upper() for h in hits)
        if ot.get("has_overlay") and ot.get("style") != "fie_std" and re.search(r"EUROSPORT|TOKYO ?2020|OLYMPIC", alltxt):
            ot["style"] = "olympic"; ot["confidence"] = max(ot.get("confidence", 0), 0.7); ot.setdefault("notes", []).append("texto olimpico/Eurosport")
    except Exception as e:
        out["error"] = repr(e)
        out.setdefault("overlay", {"has_overlay": False, "style": "none", "band_y": None, "confidence": 0.0})
        out.setdefault("round", "unknown")
    out["t_s"] = round(time.time() - t0, 2)
    return out


if __name__ == "__main__":
    import json
    for p in sys.argv[1:]:
        r = read_context(p)
        print(json.dumps(r, ensure_ascii=False, indent=1, default=str))
