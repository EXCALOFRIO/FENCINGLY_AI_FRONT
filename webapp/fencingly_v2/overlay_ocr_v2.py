"""overlay_ocr_v2 -- lectura del overlay (reloj / periodo / marcador / nombres) para los estilos NO-FIE.

API (misma que fencingly_v2.overlay_ocr.read_overlay):
    read_overlay_any(path, lights_res=None, save_crops=None, t_touch_s=None) -> dict con
        clip, style, clock_at_touch, clock_s_at_touch, period, score_before, score_after, names_L, names_R,
        confidences, notes, ... (+ los campos de la v1 cuando el estilo es fie_std: se delega en la v1 sin cambios)

Estilos: fie_std | olympic (Tokio 2020, grafico OBS) | russian (Kazan 2020 / San Petersburgo 2019) |
         incheon (feed A, cajas azul oscuro altas) | incheon_b (feed B, barra blanca) | paris (KABCOM 854x480) |
         tokyo22 (barra gris oscuro) | none.
Geometria por estilo en STYLES (fracciones de W/H). Cada estilo lleva regiones ANCLA (color esperado) para
detect_style y ROIs para OCR. El OCR usa rapidocr (1 hilo) solo-reconocimiento sobre recortes escalados x3 (x4 en 480p).
"""
from __future__ import annotations
import os, re, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import cv2


_ENGINE = None


def _engine():
    """RapidOCR con 1 hilo (parche de SessionOptions) y detector apto para recortes anchos."""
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
        eng.width_height_ratio = -1
        eng.min_height = 12
        eng.use_angle_cls = False
        try:
            op = eng.text_detector.preprocess_op[0]
            op.limit_type = "max"; op.limit_side_len = 1280; op.resize_type = 0
        except Exception:
            pass
        _ENGINE = eng
        # la v1 comparte el motor (solo usa text_recognizer): mismo modelo, 1 hilo
        try:
            from . import overlay_ocr as v1
            if v1._ENGINE is None:
                v1._ENGINE = eng
        except Exception:
            pass
    return _ENGINE


def rec(img: np.ndarray, scale: float = 3.0) -> tuple[str, float]:
    """Reconocimiento (sin deteccion) de un recorte de UNA linea -> (texto, conf)."""
    if img is None or img.size == 0 or min(img.shape[:2]) < 4:
        return "", 0.0
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    res, _ = _engine().text_recognizer([img])
    if not res:
        return "", 0.0
    return res[0][0].strip(), float(res[0][1])


def det_rec(img: np.ndarray, scale: float = 3.0):
    """Deteccion + reconocimiento -> [(texto, conf, [x0,y0,x1,y1] en coords del recorte)] ordenados por x."""
    if img is None or img.size == 0 or min(img.shape[:2]) < 8:
        return []
    im = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1.0 else img
    try:
        res, _ = _engine()(im)
    except Exception:
        return []
    out = []
    for box, txt, conf in (res or []):
        xs = [p[0] / scale for p in box]; ys = [p[1] / scale for p in box]
        out.append((txt.strip(), float(conf), [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]))
    return sorted(out, key=lambda r: r[2][0])


# ------------------------------------------------------------------------------------------------ parseo
_DIG = str.maketrans({"O": "0", "o": "0", "Q": "0", "D": "0", "U": "0", "l": "1", "I": "1", "i": "1", "|": "1", "!": "1",
                      "Z": "2", "z": "2", "S": "5", "s": "5", "B": "8", "g": "9", "q": "9", "A": "4", "T": "7",
                      ";": ":", ".": ":", ",": ":"})
_CLOCK_RE = re.compile(r"(\d)\s*:?\s*(\d{2})(?!\d)")


def nfkc(txt: str) -> str:
    import unicodedata
    return unicodedata.normalize("NFKC", txt or "")


def digits_only(txt: str) -> str:
    """Filtra a [0-9:] con las confusiones habituales del OCR (y digitos de ancho completo -> ASCII)."""
    return re.sub(r"[^0-9:]", "", nfkc(txt).translate(_DIG))


def _clock_ok(mm, ss):
    return ss < 60 and (mm < 3 or (mm == 3 and ss == 0))


def parse_clock(txt: str):
    """'2:52' / '2.52' / '252' / '0:13' / '252 4' (ruido) -> segundos (<= 3:00) o None."""
    t = digits_only(txt)
    m = re.search(r"(\d)\s*:\s*([0-5]\d)", t)
    if m and _clock_ok(int(m.group(1)), int(m.group(2))):
        return int(m.group(1)) * 60 + int(m.group(2))
    d = t.replace(":", "")
    # sin separador: los 3 primeros digitos (m ss); si no vale, los 3 siguientes (ruido delante)
    for i in range(0, max(1, len(d) - 2)):
        if i + 3 <= len(d):
            mm, ss = int(d[i]), int(d[i + 1:i + 3])
            if _clock_ok(mm, ss):
                return mm * 60 + ss
    return None


def fmt_clock(s):
    return None if s is None else f"{int(s) // 60}:{int(s) % 60:02d}"


def parse_score1(txt: str):
    """Un marcador 0-15 en un recorte pequeno."""
    t = digits_only(txt).replace(":", "")
    if not t:
        if re.fullmatch("[\u3002.o\u25cb\u3007\u25ef\u2022\u00b7]+", nfkc(txt).strip()):
            return 0
        return None
    v = int(t[:2]) if len(t) >= 2 and int(t[:2]) <= 15 else int(t[0])
    return v if 0 <= v <= 15 else None


def parse_score_pair(txt: str):
    """'7 : 8' / '13:12' / '0-0' / 'VOLPI A. 7 8 KREISS' -> (L, R) o None (marcador centrado de una linea).
    Solo se normalizan separadores y letras aisladas O/I (no las letras de los nombres)."""
    t = nfkc(txt).replace(";", ":").replace(".", ":").replace(",", ":")
    t = re.sub(r"(?<![A-Za-z])[Oo](?![A-Za-z])", "0", t)
    t = re.sub(r"(?<![A-Za-z])[Il|](?![A-Za-z])", "1", t)
    m = re.search(r"(?<!\d)(\d{1,2})\s*[:\-]\s*(\d{1,2})(?!\d)", t)
    if not m:
        m = re.search(r"(?<!\d)(\d{1,2})\s+(\d{1,2})(?!\d)", t)
        if not m:
            return None
    a, b = int(m.group(1)), int(m.group(2))
    if 0 <= a <= 15 and 0 <= b <= 15:
        return a, b
    return None


def parse_paris_box(txt: str):
    """Cajita KABCOM 'GAGANIDZE GEO 9 2 12 USA MEINHARDT' -> (L, periodo|None, R) o None. Los digitos pueden venir
    pegados ('GEO92 12USA'): se prueban las particiones L(1-2) P(0-1) R(1-2) con L,R<=15 y P en 1..3."""
    t = nfkc(txt)
    toks = re.findall(r"\d+", t)
    if not toks:
        return None
    d = "".join(toks)
    if len(d) < 2 or len(d) > 5:
        return None
    if len(toks) == 3 and all(len(x) <= 2 for x in toks) and len(toks[1]) == 1 and toks[1] in "123":
        L, P, R = int(toks[0]), int(toks[1]), int(toks[2])
        if L <= 15 and R <= 15:
            return L, P, R
    if len(toks) == 2 and int(toks[0]) <= 15 and int(toks[1]) <= 15:
        return int(toks[0]), None, int(toks[1])
    cands = []
    for lL in (1, 2):
        for lP in (0, 1):
            lR = len(d) - lL - lP
            if lR not in (1, 2):
                continue
            L, P, R = int(d[:lL]), (int(d[lL:lL + lP]) if lP else None), int(d[lL + lP:])
            if L <= 15 and R <= 15 and (P is None or 1 <= P <= 3):
                cands.append((L, P, R))
    if not cands:
        return None
    # preferir con periodo y respetando el limite del primer token
    cands.sort(key=lambda c: (c[1] is None, abs(len(str(c[0])) - len(toks[0]))))
    return cands[0]


def parse_period(txt: str):
    """'2/3' / '1/3' / 'R2' / '2' -> 1..3 o None."""
    t = nfkc(txt)
    m = re.search(r"([123])\s*[/1I|l]\s*3", t.translate(_DIG)) or re.search(r"R\s*([123])", t, re.I) or re.search(r"(?<!\d)([123])(?!\d)", t)
    return int(m.group(1)) if m else None


def parse_name(txt: str):
    try:
        from .overlay_ocr import parse_name as _pn
        return _pn(txt)
    except Exception:
        return txt.strip(), ""


# ------------------------------------------------------------------------------------------------ colores
def _hsv(fr):
    return cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)


def _crop(fr, box):
    H, W = fr.shape[:2]
    x0, y0, x1, y1 = box
    return fr[max(0, int(y0 * H)):min(H, int(y1 * H)), max(0, int(x0 * W)):min(W, int(x1 * W))]


COLOR_MASKS = {
    # HSV OpenCV (H 0-180)
    "light_gray": lambda h, s, v: (s < 60) & (v >= 130) & (v <= 245),
    "white": lambda h, s, v: (s < 60) & (v > 190),
    "dark": lambda h, s, v: (v < 80),
    "dark_gray": lambda h, s, v: (s < 80) & (v < 120),
    "blue": lambda h, s, v: (h >= 95) & (h <= 130) & (s >= 110) & (v >= 80),
    "navy": lambda h, s, v: (h >= 95) & (h <= 135) & (s >= 90) & (v >= 40) & (v <= 200),
    "dark_green": lambda h, s, v: (h >= 45) & (h <= 100) & (s >= 60) & (v >= 40) & (v <= 170),
    "video": lambda h, s, v: np.ones_like(v, bool),
}


def color_frac(hsv, box, color):
    """Fraccion de pixeles del color en la caja (fracciones de W/H)."""
    c = _crop(hsv, box)
    if c.size == 0:
        return 0.0
    return float(COLOR_MASKS[color](c[..., 0], c[..., 1], c[..., 2]).mean())


# ------------------------------------------------------------------------------------------------ estilos
# anchors: [(box, color, min_frac)] todas deben cumplirse; rois: cajas de OCR (fracciones de W/H)
STYLES = {
    "olympic": {
        "anchors": [((0.14, 0.912, 0.38, 0.940), "light_gray", 0.45), ((0.62, 0.912, 0.86, 0.940), "light_gray", 0.45),
                    ((0.474, 0.868, 0.526, 0.900), "white", 0.40), ((0.480, 0.912, 0.520, 0.940), "dark_green", 0.40)],
        "rois": {"clock": (0.462, 0.860, 0.538, 0.908), "period": (0.474, 0.906, 0.526, 0.946),
                 "scoreL": (0.400, 0.906, 0.452, 0.946), "scoreR": (0.548, 0.906, 0.600, 0.946),
                 "nameL": (0.150, 0.906, 0.402, 0.946), "nameR": (0.598, 0.906, 0.850, 0.946)}},
    "russian": {
        "anchors": [((0.15, 0.850, 0.85, 0.872), "blue", 0.40), ((0.47, 0.900, 0.53, 0.950), "white", 0.45),
                    ((0.47, 0.850, 0.53, 0.872), "blue", 0.40)],
        "neg": [((0.47, 0.860, 0.53, 0.895), "white", 0.6)],       # FIE: reloj blanco en el centro de la fila
        "rois": {"bar": (0.15, 0.840, 0.85, 0.880), "score": (0.445, 0.840, 0.555, 0.880),
                 "period": (0.470, 0.882, 0.530, 0.908), "clock": (0.470, 0.908, 0.530, 0.956)}},
    "incheon": {
        "anchors": [((0.14, 0.800, 0.36, 0.826), "navy", 0.40), ((0.64, 0.800, 0.86, 0.826), "navy", 0.40),
                    ((0.46, 0.800, 0.54, 0.826), "navy", 0.30)],
        "rois": {"clock": (0.455, 0.790, 0.545, 0.824), "period": (0.470, 0.824, 0.530, 0.846),
                 "scoreL": (0.384, 0.792, 0.432, 0.836), "scoreR": (0.568, 0.792, 0.616, 0.836),
                 "nameL": (0.160, 0.792, 0.384, 0.836), "nameR": (0.616, 0.792, 0.840, 0.836)}},
    "incheon_b": {
        "anchors": [((0.20, 0.848, 0.40, 0.872), "white", 0.35), ((0.60, 0.848, 0.80, 0.872), "white", 0.35),
                    ((0.47, 0.848, 0.53, 0.872), "navy", 0.30)],
        "rois": {"clock": (0.455, 0.842, 0.545, 0.880), "period": (0.470, 0.802, 0.530, 0.838),
                 "scoreL": (0.405, 0.842, 0.455, 0.880), "scoreR": (0.545, 0.842, 0.595, 0.880),
                 "nameL": (0.175, 0.842, 0.405, 0.880), "nameR": (0.595, 0.842, 0.825, 0.880)}},
    "paris": {
        "anchors": [((0.33, 0.908, 0.47, 0.932), "navy", 0.30), ((0.57, 0.908, 0.71, 0.932), "navy", 0.30),
                    ((0.44, 0.948, 0.60, 0.972), "navy", 0.30)],
        "rois": {"clock": (0.455, 0.862, 0.545, 0.904), "mid": (0.470, 0.903, 0.580, 0.938),
                 "box": (0.31, 0.903, 0.73, 0.938), "nameL": (0.330, 0.905, 0.440, 0.937), "nameR": (0.585, 0.905, 0.725, 0.937)}},
    "tokyo22": {
        "anchors": [((0.14, 0.862, 0.38, 0.898), "dark_gray", 0.40), ((0.62, 0.862, 0.86, 0.898), "dark_gray", 0.40),
                    ((0.46, 0.862, 0.54, 0.898), "dark", 0.30)],
        "rois": {"clock": (0.452, 0.852, 0.548, 0.908), "period": (0.462, 0.785, 0.538, 0.835),
                 "scoreL": (0.398, 0.852, 0.452, 0.908), "scoreR": (0.548, 0.852, 0.602, 0.908),
                 "nameL": (0.135, 0.852, 0.398, 0.908), "nameR": (0.602, 0.852, 0.865, 0.908)}},
}
# FIE estandar (prior de lights.py): cajas azules L/R en y 0.852-0.910 y reloj blanco entre ellas
FIE_ANCHORS = [((0.15, 0.860, 0.44, 0.900), "blue", 0.40), ((0.56, 0.860, 0.85, 0.900), "blue", 0.40),
               ((0.475, 0.862, 0.525, 0.900), "white", 0.30)]


def style_scores(fr) -> dict:
    """Puntuacion (min de las fracciones normalizadas por su umbral) de cada estilo en un frame."""
    hsv = _hsv(fr)
    out = {}
    for name, sty in list(STYLES.items()) + [("fie_std", {"anchors": FIE_ANCHORS})]:
        vals = [color_frac(hsv, box, col) / thr for (box, col, thr) in sty["anchors"]]
        # anclas negativas: la fraccion debe quedar por DEBAJO de max_frac (si no, puntuacion 0)
        for (box, col, mx) in sty.get("neg", []):
            if color_frac(hsv, box, col) > mx:
                vals.append(0.0)
        out[name] = round(min(vals), 3)
    if fr.shape[1] > 900:      # KABCOM solo se ha visto a 854x480
        out["paris"] = min(out["paris"], 0.5)
    return out


def detect_style(frames) -> tuple[str, dict]:
    """frames: lista de frames BGR (2). Estilo = el que supera 1.0 en la MEDIA de los frames (mejor puntuado);
    empates: fie_std tiene prioridad (la v1 lo resuelve)."""
    per = [style_scores(f) for f in frames if f is not None]
    if not per:
        return "none", {}
    mean = {k: round(float(np.mean([p[k] for p in per])), 3) for k in per[0]}
    best = max(mean, key=mean.get)
    # prioridad: olympic (4 anclas muy especificas; el banner azul de Tokio tambien satisface 'incheon'), paris (480p)
    # 'incheon' (azul oscuro L/centro/R) lo satisface cualquier fondo azul uniforme (pista de Kazan, banner de Tokio):
    # va el ultimo. fie_std antes que incheon (la v1 decide con lights.analyze).
    for pri in ("olympic", "paris", "russian", "tokyo22", "fie_std", "incheon_b", "incheon"):
        if mean.get(pri, 0) >= 1.0:
            return pri, mean
    # tolerancia: un solo frame claro (el otro puede ser un plano sin overlay)
    for p in per:
        b = max(p, key=p.get)
        if p[b] >= 1.2:
            return b, mean
    return "none", mean


# ------------------------------------------------------------------------------------------------ lectura
def _grab(path, times_s):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for t in times_s:
        f = int(round(t * fps)) if t is not None else n - 2
        f = max(0, min(n - 1, f))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, fr = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, f - 6)); fr = None
            for _ in range(7):
                ok, g = cap.read()
                if not ok:
                    break
                fr = g
        out.append((f, fr))
    cap.release()
    return out, fps, n


def _vote(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return Counter(vals).most_common(1)[0][0]


def read_style_frame(fr, style, scale=None, save=None):
    """OCR de todas las ROIs del estilo en UN frame -> dict de lecturas crudas y parseadas."""
    H, W = fr.shape[:2]
    if scale is None:
        scale = 4.0 if W < 1000 else 3.0
    rois = STYLES[style]["rois"]
    r = {"raw": {}, "conf": {}}

    def crop(k):
        c = _crop(fr, rois[k])
        if save is not None:
            save[k] = c
        return c
    if style == "russian":
        # marcador centrado '7 : 8' (solo reconocimiento) y la barra entera (deteccion+reconocimiento) para los nombres
        st, sc = rec(crop("score"), scale); r["raw"]["score"] = st; r["conf"]["score"] = round(sc, 3)
        pair = parse_score_pair(st)
        lines = det_rec(crop("bar"), scale)
        txt = " ".join(t for t, c, b in lines)
        r["raw"]["bar"] = txt; r["conf"]["bar"] = round(float(np.mean([c for _, c, _ in lines])), 3) if lines else 0.0
        if pair is None:
            pair = parse_score_pair(txt)
        r["scoreL"], r["scoreR"] = pair if pair else (None, None)
        # nombres: texto a la izquierda / derecha del marcador
        bw = crop("bar").shape[1]
        left = [t for t, c, b in lines if b[2] < 0.47 * bw]; right = [t for t, c, b in lines if b[0] > 0.53 * bw]
        r["nameL"] = " ".join(left); r["nameR"] = " ".join(right)
        pt, pc = rec(crop("period"), scale + 2); r["raw"]["period"] = pt; r["conf"]["period"] = round(pc, 3)
        r["period"] = parse_period(pt)
        if r["period"] is None:
            lines = det_rec(_crop(fr, (0.455, 0.878, 0.545, 0.960)), scale + 1)
            top = [t for t, c, b in sorted(lines, key=lambda l: l[2][1])]
            if len(top) >= 2:
                r["raw"]["period"] = top[0]; r["period"] = parse_period(top[0]) if parse_clock(top[0]) is None else None
        ct, cc = rec(crop("clock"), scale); r["raw"]["clock"] = ct; r["conf"]["clock"] = round(cc, 3)
        r["clock"] = parse_clock(ct)
        return r
    if style == "paris":
        ct, cc = rec(crop("clock"), scale); r["raw"]["clock"] = ct; r["conf"]["clock"] = round(cc, 3); r["clock"] = parse_clock(ct)
        # principal: la cajita entera 'BIANCHI ITA 8 2 11 USA EMMER' (los digitos sueltos son demasiado pequenos a 480p)
        bt, bc = rec(crop("box"), scale); r["raw"]["box"] = bt; r["conf"]["box"] = round(bc, 3)
        trip = parse_paris_box(bt)
        r["scoreL"], r["period"], r["scoreR"] = trip if trip else (None, None, None)
        # respaldo: el bloque central de marcador+periodo
        mt, mc = rec(crop("mid"), scale + 1); r["raw"]["mid"] = mt; r["conf"]["mid"] = round(mc, 3)
        if r["scoreL"] is None or r["scoreR"] is None:
            trip = parse_paris_box(mt)
            if trip:
                r["scoreL"], r["period"], r["scoreR"] = trip
        for k in ("nameL", "nameR"):
            t, c = rec(crop(k), scale); r["raw"][k] = t; r["conf"][k] = round(c, 3); r[k] = t
        return r
    # olympic / incheon / incheon_b / tokyo22: recortes de una linea
    for k in ("clock", "period", "scoreL", "scoreR", "nameL", "nameR"):
        t, c = rec(crop(k), scale); r["raw"][k] = t; r["conf"][k] = round(c, 3)
    r["clock"] = parse_clock(r["raw"]["clock"]); r["period"] = parse_period(r["raw"]["period"])
    r["scoreL"] = parse_score1(r["raw"]["scoreL"]); r["scoreR"] = parse_score1(r["raw"]["scoreR"])
    r["nameL"], r["nameR"] = r["raw"]["nameL"], r["raw"]["nameR"]
    return r


def read_overlay_any(path, lights_res: dict | None = None, save_crops: Path | None = None, t_touch_s: float | None = None,
                     use_lights: bool = True) -> dict:
    """Misma API que la v1. Si el overlay es FIE estandar delega en fencingly_v2.overlay_ocr.read_overlay.
    t_touch_s: instante del tocado (si None: lights_res['f_touch']/fps, o lights_generic.analyze_any si use_lights,
    o el 85 % del clip)."""
    t0 = time.time()
    path = Path(path)
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    notes = []
    if t_touch_s is None and lights_res is not None and lights_res.get("f_touch") is not None:
        t_touch_s = lights_res["f_touch"] / fps
    t_probe = t_touch_s if t_touch_s is not None else max(0.0, (n - 2) / fps - 1.0)
    (f1, fr_a), (f2, fr_b) = _grab(path, [max(0.0, t_probe - 0.6), t_probe])[0]
    style, scores = detect_style([fr_a, fr_b])
    out = {"clip": path.stem, "style": style, "style_scores": scores, "clock_s_at_touch": None, "clock_at_touch": None,
           "period": None, "score_before": None, "score_after": None, "score_after_shown": False, "names_L": None,
           "names_R": None, "cards_L": [], "cards_R": [], "confidences": {}, "notes": notes, "t_touch_s_used": t_touch_s}
    def _v1():
        from . import overlay_ocr as v1
        _engine()
        res = v1.read_overlay(path, lights_res=lights_res, save_crops=save_crops)
        res["style"] = "fie_std"; res["style_scores"] = scores
        res["t_ocr_s"] = round(time.time() - t0, 2)
        return res, not any("sin cajas" in nn for nn in res.get("notes", []))

    if style == "fie_std" or (style == "none" and scores.get("fie_std", 0) >= 0.6):
        res, ok = _v1()
        if ok:
            return res
        notes.append("v1 (FIE) sin cajas del overlay")
        alt = max(STYLES, key=lambda k: scores.get(k, 0))
        style = alt if scores.get(alt, 0) >= 0.8 else "none"
        out["style"] = style
    if style == "none":
        notes.append("estilo de overlay no reconocido"); out["t_ocr_s"] = round(time.time() - t0, 2)
        return out
    if t_touch_s is None and use_lights:
        try:
            from . import lights_generic
            lr = lights_generic.analyze_any(str(path))
            if lr.get("f_touch") is not None:
                t_touch_s = lr["f_touch"] / fps; out["t_touch_s_used"] = t_touch_s
                (f1, fr_a), (f2, fr_b) = _grab(path, [max(0.0, t_touch_s - 0.6), t_touch_s])[0]
        except Exception as e:
            notes.append(f"lights_generic no disponible: {e}")
    if t_touch_s is None:
        notes.append("sin t_touch: se lee ~1 s antes del final")
    # ultimo frame para el marcador despues
    (f3, fr_c) = _grab(path, [None])[0][0]
    crops = {} if save_crops is not None else None
    reads = [read_style_frame(f, style, save=(crops if i == 1 else None)) for i, f in enumerate((fr_a, fr_b)) if f is not None]
    if not reads:
        notes.append("no se pudieron leer frames"); return out
    rt = reads[-1]        # frame del tocado
    if all(r["clock"] is None and r["scoreL"] is None and r["scoreR"] is None for r in reads):
        # nada legible con este estilo: si el FIE es plausible, que decida la v1 (lights.analyze localiza las cajas)
        if scores.get("fie_std", 0) >= 0.4 and style != "fie_std":
            res, ok = _v1()
            if ok:
                res["notes"].append(f"estilo {style} sin lecturas: resuelto por la v1"); return res
        notes.append(f"estilo {style}: ninguna lectura valida (reloj/marcador)"); out["style"] = "none"
    # reloj: frame del tocado; si no es legible, el anterior (esta 0-1 s por encima: se anota)
    clk = rt["clock"]
    if clk is None and len(reads) > 1 and reads[0]["clock"] is not None:
        clk = reads[0]["clock"]; notes.append("reloj leido 0.6 s antes del tocado")
    out["clock_s_at_touch"] = clk; out["clock_at_touch"] = fmt_clock(clk)
    out["clock_ocr_raw"] = rt["raw"].get("clock"); out["confidences"]["clock_ocr"] = rt["conf"].get("clock")
    # periodo y marcador: voto entre los frames previos al tocado
    out["period"] = _vote([r["period"] for r in reads]); out["period_raw"] = rt["raw"].get("period")
    out["confidences"]["period"] = rt["conf"].get("period")
    sL = _vote([r["scoreL"] for r in reads]); sR = _vote([r["scoreR"] for r in reads])
    out["score_before"] = [sL, sR]
    out["score_raw_before"] = [rt["raw"].get("scoreL", rt["raw"].get("bar")), rt["raw"].get("scoreR", rt["raw"].get("score"))]
    out["confidences"]["score_before"] = [rt["conf"].get("scoreL", rt["conf"].get("bar")), rt["conf"].get("scoreR", rt["conf"].get("bar"))]
    # marcador al final del clip
    if fr_c is not None:
        re_ = read_style_frame(fr_c, style)
        out["score_at_end"] = [re_["scoreL"], re_["scoreR"]]
        out["clock_at_end"] = fmt_clock(re_["clock"])
        if None not in out["score_at_end"] and out["score_at_end"] != out["score_before"] and None not in out["score_before"]:
            d = (out["score_at_end"][0] - sL, out["score_at_end"][1] - sR)
            if d in ((1, 0), (0, 1), (1, 1)):
                out["score_after"] = out["score_at_end"]; out["score_after_shown"] = True
            else:
                notes.append(f"marcador final incoherente con el previo: {out['score_at_end']} vs {out['score_before']}")
        if out["score_after"] is None:
            notes.append("el marcador no cambia dentro del clip (score_after no visible)")
    # nombres (frame del tocado)
    for side in ("L", "R"):
        raw = rt.get(f"name{side}") or ""
        sur, first = parse_name(raw)
        out[f"names_{side}"] = {"surname": sur, "first": first, "raw": raw, "country": ""}
        out["confidences"][f"name_{side}"] = rt["conf"].get(f"name{side}")
    out["raw_touch_frame"] = rt["raw"]
    out["frames_used"] = [int(f1), int(f2), int(f3)]
    if save_crops is not None and crops:
        save_crops = Path(save_crops); save_crops.mkdir(parents=True, exist_ok=True)
        for k, c in crops.items():
            if c.size:
                cv2.imwrite(str(save_crops / f"{path.stem}_{k}.png"), cv2.resize(c, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))
    out["t_ocr_s"] = round(time.time() - t0, 2)
    return out


def to_json(res: dict) -> dict:
    return {k: v for k, v in res.items() if not k.startswith("_")}


if __name__ == "__main__":
    import json
    for p in sys.argv[1:]:
        print(json.dumps(to_json(read_overlay_any(p)), ensure_ascii=False, indent=1, default=str))
