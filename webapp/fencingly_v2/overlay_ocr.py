"""OCR del overlay FIE (florete): reloj en el tocado, periodo, marcador antes/despues, nombres y tarjetas.

read_overlay(path, lights_res=None) -> dict(clock_s_at_touch, period, score_before, score_after, names_L, names_R,
                                            cards_L, cards_R, confidences, ...)

Geometria (identica en los 8 torneos 2018-2023, ver lights.py): cajas de nombre azules L/R; entre ellas el RELOJ
(m:ss, digitos oscuros sobre blanco) a la altura de las cajas; encima del reloj la pestana del PERIODO ('1/3');
el MARCADOR (blanco sobre azul) en el extremo interior de cada caja; codigo de pais (3 letras) en el extremo exterior;
banderas fuera de las cajas; barra de luz roja/verde DEBAJO de la caja (excluida del detector de tarjetas).

Reloj: (1) segmentacion temporal en tramos de display constante (un 'tick' = cambio del ROI del reloj); (2) lectura
rapidocr (rec-only) del tramo; (3) coherencia monotona: el reloj baja exactamente 1 s por tick, asi que
valor(tramo_i) = C - i; C = moda de (lectura_i + i) -> lecturas coherentes aunque falle algun OCR;
(4) plantillas AUTO-SUPERVISADAS: los glifos del reloj de cada tramo reciben la etiqueta coherente (las unidades
ciclan 9..0 -> etiquetas gratis), se promedian por digito (banco por clip + banco global en templates/) y se relee
todo por correlacion (NCC) como comprobacion independiente (clock_tpl vs clock_ocr).
"""
from __future__ import annotations
import re, sys, time, unicodedata
from collections import Counter
from pathlib import Path
import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
from . import lights          # noqa: E402
from .video import Clip      # noqa: E402

TPL_SIZE = (20, 32)                      # (w, h) de los glifos normalizados
BANK_PATH = HERE / "templates" / "digits_bank.npz"
_ENGINE = None


def _ocr():
    global _ENGINE
    if _ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR
        _ENGINE = RapidOCR()
    return _ENGINE


def rec_text(img: np.ndarray, scale: float = 3.0) -> tuple[str, float]:
    """Reconocimiento (sin deteccion) de un recorte de UNA linea. Devuelve (texto, confianza)."""
    if img is None or img.size == 0:
        return "", 0.0
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    res, _ = _ocr().text_recognizer([img])
    if not res:
        return "", 0.0
    txt, conf = res[0][0], float(res[0][1])
    return txt.strip(), conf


# ----------------------------------------------------------------------------------------------------- reloj
_CLOCK_RE = re.compile(r"(\d{1,2})\s*[:;.,]\s*(\d{2})")


def parse_clock(txt: str):
    """'0:54' -> 54.0 ; '1:53' -> 113 ; tolera ':;.,' y confusiones O->0, l/I->1."""
    t = txt.replace("O", "0").replace("o", "0").replace("Q", "0").replace("D", "0").replace("l", "1").replace("I", "1").replace(" ", "")
    m = _CLOCK_RE.search(t)
    if not m:
        return None
    mm, ss = int(m.group(1)), int(m.group(2))
    if ss >= 60 or mm > 9:
        return None
    return mm * 60 + ss


def fmt_clock(s):
    return None if s is None else f"{int(s) // 60}:{int(s) % 60:02d}"


def clock_segments(clk_gray: np.ndarray, fps: float):
    """Tramos [f0, f1) de display constante del reloj. clk_gray: (T, h, w) uint8. Un tick = salto de la diferencia
    media entre frames consecutivos (>= max(4, 6*mediana)), con refractario de 0.5 s (el reloj no cambia mas rapido)."""
    T = len(clk_gray)
    if T < 2:
        return [(0, T)], []
    d = np.abs(np.diff(clk_gray.astype(np.int16), axis=0)).mean((1, 2))
    thr = max(4.0, 6 * float(np.median(d)))
    ticks, last = [], -10 ** 9
    for t in range(len(d)):
        if d[t] > thr and t + 1 - last >= int(0.5 * fps):
            ticks.append(t + 1); last = t + 1
    bounds = [0] + ticks + [T]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)], ticks


def glyphs(clk_bgr: np.ndarray):
    """Glifos oscuros del reloj (digitos) ordenados por x: lista de (x, y, w, h, img_bin). Excluye los dos puntos
    (altura < 0.55 del maximo) y ruido."""
    g = cv2.cvtColor(clk_bgr, cv2.COLOR_BGR2GRAY)
    white = (g > 150)
    # zona blanca del reloj = columnas con >= 40 % de blanco (fuera quedan los bordes diagonales azules/negros)
    cols = np.where(white.mean(0) >= 0.4)[0]
    if len(cols) < 5:
        return []
    cx0, cx1 = int(cols.min()), int(cols.max()) + 1
    g = g[:, cx0:cx1]; white = white[:, cx0:cx1]
    dark = ((g < 110) & (cv2.dilate(white.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark)
    Hh, Ww = dark.shape
    comps = [tuple(int(v) for v in st[i][:4]) for i in range(1, n) if st[i][4] >= 6]
    # sin componentes que tocan el borde superior/inferior o lateral del ROI (lineas del marco, no digitos)
    comps = [c for c in comps if c[1] > 0 and c[1] + c[3] < Hh and c[0] > 0 and c[0] + c[2] < Ww]
    if not comps:
        return []
    hmax = max(c[3] for c in comps)
    out = []
    for (x, y, w, h) in sorted(comps):
        if h >= 0.55 * hmax and w >= 0.15 * hmax:
            out.append((cx0 + x, y, w, h, dark[y:y + h, x:x + w] * 255))
    return out


def norm_glyph(img: np.ndarray) -> np.ndarray:
    """Glifo binario -> TPL_SIZE con margen conservando la proporcion (el '1' es estrecho)."""
    h, w = img.shape[:2]
    s = (TPL_SIZE[1] - 4) / max(h, 1)
    nw = max(1, min(TPL_SIZE[0] - 2, int(round(w * s))))
    r = cv2.resize(img, (nw, TPL_SIZE[1] - 4), interpolation=cv2.INTER_AREA)
    out = np.zeros((TPL_SIZE[1], TPL_SIZE[0]), np.float32)
    x0 = (TPL_SIZE[0] - nw) // 2
    out[2:2 + TPL_SIZE[1] - 4, x0:x0 + nw] = r.astype(np.float32) / 255.0
    return out


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean(); b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0


def load_bank() -> dict:
    if BANK_PATH.is_file():
        z = np.load(BANK_PATH)
        return {int(k): z[k] for k in z.files}
    return {}


def save_bank(bank: dict, counts: dict):
    BANK_PATH.parent.mkdir(exist_ok=True)
    np.savez(BANK_PATH, **{str(k): v for k, v in bank.items()})
    # imagen de las plantillas para el informe
    tiles = [cv2.resize((bank[d] * 255).astype(np.uint8), (TPL_SIZE[0] * 3, TPL_SIZE[1] * 3), interpolation=cv2.INTER_NEAREST)
             if d in bank else np.zeros((TPL_SIZE[1] * 3, TPL_SIZE[0] * 3), np.uint8) for d in range(10)]
    cv2.imwrite(str(BANK_PATH.parent / "digits_bank.png"), np.hstack(tiles))


def read_with_templates(gl, bank: dict):
    """Lee los glifos de un tramo con el banco de plantillas -> (segundos, conf_min) o (None, 0)."""
    if not bank or len(gl) < 3:
        return None, 0.0
    digs, confs = [], []
    for (_, _, _, _, im) in gl:
        v = norm_glyph(im)
        sc = {d: ncc(v, t) for d, t in bank.items()}
        d = max(sc, key=sc.get); digs.append(d); confs.append(sc[d])
    if len(digs) == 3:
        val = digs[0] * 60 + digs[1] * 10 + digs[2]
    elif len(digs) == 4:
        val = (digs[0] * 10 + digs[1]) * 60 + digs[2] * 10 + digs[3]
    else:
        return None, 0.0
    return (val if digs[-2] < 6 else None), float(min(confs))


def analyze_clock(clk_bgr: np.ndarray, fps: float, f_touch, bank_global: dict | None = None):
    """clk_bgr: (T, h, w, 3) ROI del reloj por frame. Devuelve dict con lectura coherente por tramo y en el tocado."""
    T = len(clk_bgr)
    gray = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in clk_bgr]) if T else np.zeros((0, 1, 1), np.uint8)
    segs, ticks = clock_segments(gray, fps)
    reads = []
    for (f0, f1) in segs:
        fm = (f0 + f1) // 2
        txt, conf = rec_text(clk_bgr[fm])
        reads.append({"f0": f0, "f1": f1, "txt": txt, "conf": round(conf, 3), "val": parse_clock(txt), "fm": fm})
    # coherencia monotona: val_i = C - i (un tick = -1 s). Moda de (val_i + i) ponderada por confianza.
    votes = Counter()
    for i, r in enumerate(reads):
        if r["val"] is not None:
            votes[r["val"] + i] += r["conf"]
    C = votes.most_common(1)[0][0] if votes else None
    n_agree = sum(1 for i, r in enumerate(reads) if r["val"] is not None and r["val"] + i == C)
    n_read = sum(1 for r in reads if r["val"] is not None)
    for i, r in enumerate(reads):
        r["coh"] = (C - i) if C is not None and C - i >= 0 else None
    # plantillas auto-supervisadas: glifos de cada tramo etiquetados con la lectura coherente (m, s10, s1)
    acc = {d: [] for d in range(10)}
    for r in reads:
        if r["coh"] is None:
            continue
        gl = glyphs(clk_bgr[r["fm"]])
        lab = f"{r['coh'] // 60}{r['coh'] % 60:02d}"
        if len(gl) == len(lab):
            for (_, _, _, _, im), ch in zip(gl, lab):
                acc[int(ch)].append(norm_glyph(im))
        r["n_glyphs"] = len(gl)
    bank_clip = {d: np.mean(v, 0) for d, v in acc.items() if v}
    bank = dict(bank_global or {}); bank.update(bank_clip)   # el banco del clip manda; el global rellena huecos
    for r in reads:
        r["tpl"], r["tpl_conf"] = read_with_templates(glyphs(clk_bgr[r["fm"]]), bank)
        r["tpl_conf"] = round(r["tpl_conf"], 3)
    n_tpl_ok = sum(1 for r in reads if r["tpl"] is not None and r["coh"] is not None and r["tpl"] == r["coh"])
    n_tpl = sum(1 for r in reads if r["tpl"] is not None and r["coh"] is not None)
    # tramo del tocado
    at_touch = None
    if f_touch is not None and reads:
        at_touch = next((r for r in reads if r["f0"] <= f_touch < r["f1"]), reads[-1])
    running = [round(t / fps, 2) for t in ticks]
    return {"segments": reads, "ticks_s": running, "C": C, "n_read": n_read, "n_agree": n_agree,
            "n_tpl": n_tpl, "n_tpl_ok": n_tpl_ok, "at_touch": at_touch, "bank_clip": bank_clip,
            "bank_counts": {d: len(v) for d, v in acc.items() if v}}


# --------------------------------------------------------------------------------------------- marcador / nombres
def parse_score(txt: str, side: str = "L"):
    """Marcador 0-15. El digito del marcador esta en el extremo interior: en L es el ULTIMO grupo de digitos, en R el
    PRIMERO; si el grupo tiene 2 cifras y > 15 se ha pegado una letra del nombre -> se toma la cifra interior."""
    t = txt.replace("O", "0").replace("o", "0").replace("Q", "0").replace("D", "0").replace("l", "1").replace("I", "1")
    groups = re.findall(r"\d{1,2}", t)
    if not groups:
        return None
    g = groups[-1] if side == "L" else groups[0]
    v = int(g)
    if v > 15:
        v = int(g[-1]) if side == "L" else int(g[0])
    return v


def score_roi(box, side, W):
    """Extremo interior de la caja (marcador): ~16 % del ancho, sin el borde diagonal (ancho ~ altura de la caja)."""
    x0, y0, x1, y1 = box; w = x1 - x0; h = y1 - y0
    # margen interior 0.35*h: la linea oscura del borde diagonal entraba en el ROI y se leia como '1' (SIESS 0 -> '1 10')
    if side == "L":
        return [x1 - int(0.16 * w), y0, x1 - int(0.35 * h), y1]
    return [x0 + int(0.35 * h), y0, x0 + int(0.16 * w), y1]


def name_roi(box, side):
    """Zona del nombre: sin el codigo de pais (exterior ~16 %) y sin el marcador (interior ~16 %)."""
    x0, y0, x1, y1 = box; w = x1 - x0
    if side == "L":
        return [x0 + int(0.16 * w), y0, x1 - int(0.16 * w), y1]
    return [x0 + int(0.16 * w), y0, x1 - int(0.16 * w), y1]


def code_roi(box, side):
    x0, y0, x1, y1 = box; w = x1 - x0
    return [x0, y0, x0 + int(0.14 * w), y1] if side == "L" else [x1 - int(0.14 * w), y0, x1, y1]


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def parse_name(txt: str):
    """'DOSADaniel' / 'DOSA Daniel' / 'CHAMLEY-WATSON Miles' -> (apellido, nombre). Apellido = mayusculas iniciales."""
    t = re.sub(r"[^A-Za-z\- '.]", " ", strip_accents(txt)).strip()
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"^[A-Z]{1,2}\s+", "", t)          # resto del codigo de pais ('N DOSA Daniel' -> 'DOSA Daniel')
    t = re.sub(r"\s+[A-Z]{1,2}$", "", t)
    m = re.match(r"^([A-Z][A-Z\-' .]*?)\s*([A-Z][a-z].*)?$", t)
    if not m:
        return t.strip(), ""
    sur = m.group(1).strip(" .")
    first = (m.group(2) or "").strip()
    # 'DOSADaniel': la primera mayuscula del nombre quedo pegada al apellido -> ya separada por la regex perezosa
    return sur, first


def norm_tokens(s: str):
    return sorted(t for t in re.split(r"[\s\-]+", strip_accents(s).upper()) if t)


def name_match(sur: str, first: str, truth: str) -> tuple[bool, float]:
    """Compara 'APELLIDO Nombre' del overlay con 'Nombre Apellido' del manifiesto (tokens sin orden, sin acentos)."""
    import difflib
    if not truth:
        return False, 0.0
    a = " ".join(norm_tokens(f"{sur} {first}")); b = " ".join(norm_tokens(truth))
    r = difflib.SequenceMatcher(None, a, b).ratio()
    tt = norm_tokens(truth)
    sur_ok = norm_tokens(sur) and all(t in tt for t in norm_tokens(sur))
    # formato Bonn 2022 'Luperi E.' / lecturas truncadas 'CHAMLEY-U': el token mas largo (>= 4) coincide con la verdad
    toks = [t for t in norm_tokens(f"{sur} {first}") if len(t) >= 4]
    long_ok = bool(toks) and max(toks, key=len) in tt
    return bool(r >= 0.8 or sur_ok or long_ok), round(r, 3)


# ----------------------------------------------------------------------------------------------------- tarjetas
def detect_cards(frames_band: np.ndarray, boxes: dict, y_off: int, W: int, H: int):
    """Tarjetas amarillas/rojas junto a las cajas de nombre: blobs saturados, pequenos (0.006-0.035 W) y ESTATICOS
    (presentes en >= 60 % de los frames muestreados), en las filas de la caja (+ 3 % H por encima) y dentro del
    intervalo x de las cajas (excluye banderas, fuera de las cajas). Excluye la barra de luz (debajo de la caja).
    frames_band: (N, hb, W, 3) muestras de la banda del overlay; y_off = fila del frame donde empieza la banda."""
    out = {"L": [], "R": []}
    N = len(frames_band)
    if N == 0:
        return out, {}
    ymin = max(0, min(boxes["L"][1], boxes["R"][1]) - int(0.03 * H) - y_off)
    ymax = max(boxes["L"][3], boxes["R"][3]) - y_off           # sin la franja de la barra (y >= y1)
    xmin, xmax = boxes["L"][0], boxes["R"][2]
    roi = frames_band[:, ymin:ymax, xmin:xmax]
    hsv = cv2.cvtColor(roi.reshape(-1, roi.shape[2], 3), cv2.COLOR_BGR2HSV).reshape(roi.shape)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    masks = {"yellow": (h >= 18) & (h <= 38) & (s > 140) & (v > 150),
             "red": ((h <= 8) | (h >= 172)) & (s > 150) & (v > 140)}
    stats = {}
    for col, m in masks.items():
        static = m.mean(0)                                 # fraccion de frames con el color en cada pixel
        sm = (static >= 0.6).astype(np.uint8)
        n, lab, st, cen = cv2.connectedComponentsWithStats(sm)
        stats[col] = round(float(static.max()), 3) if static.size else 0.0
        for i in range(1, n):
            x, y, w, hh, a = (int(t) for t in st[i])
            if 0.006 * W <= w <= 0.035 * W and 0.012 * H <= hh <= 0.06 * H and a >= 0.6 * w * hh and 0.4 <= w / max(hh, 1) <= 2.5:
                cx = xmin + x + w / 2
                side = "L" if cx < W / 2 else "R"
                out[side].append({"color": col, "box": [xmin + x, y_off + ymin + y, xmin + x + w, y_off + ymin + y + hh],
                                  "static_frac": round(float(static[y:y + hh, x:x + w].mean()), 2)})
    return out, stats


# ----------------------------------------------------------------------------------------------------- principal
def read_overlay(path: str | Path, lights_res: dict | None = None, save_crops: Path | None = None) -> dict:
    t0 = time.time()
    path = Path(path)
    if lights_res is None:
        lights_res = lights.analyze(path, clock=True)
    out = {"clip": path.stem, "clock_s_at_touch": None, "clock_at_touch": None, "period": None, "score_before": None,
           "score_after": None, "score_after_shown": False, "names_L": None, "names_R": None, "cards_L": [], "cards_R": [],
           "confidences": {}, "notes": []}
    boxes = lights_res.get("boxes")
    if not boxes:
        out["notes"].append("sin cajas del overlay"); out["t_ocr_s"] = round(time.time() - t0, 2)
        return out
    clip = Clip(path); fps = clip.fps; W, H = clip.w, clip.h
    f_touch = lights_res.get("f_touch")
    bl, br = boxes["L"], boxes["R"]
    y0 = min(bl[1], br[1]); y1 = max(bl[3], br[3])
    cx0, cx1 = bl[2], br[0]
    clk_box = [cx0, y0, cx1, y1]
    per_box = [cx0 + int(0.12 * (cx1 - cx0)), max(0, y0 - int(0.075 * H)), cx1 - int(0.12 * (cx1 - cx0)), y0 - int(0.004 * H)]
    sL, sR = score_roi(bl, "L", W), score_roi(br, "R", W)
    band_y0 = int(0.78 * H)

    clk, scL, scR, band_samples, touch_frame, last_frame = [], [], [], [], None, None
    for i, fr in clip.frames():
        clk.append(fr[clk_box[1]:clk_box[3], clk_box[0]:clk_box[2]].copy())
        scL.append(cv2.cvtColor(fr[sL[1]:sL[3], sL[0]:sL[2]], cv2.COLOR_BGR2GRAY))
        scR.append(cv2.cvtColor(fr[sR[1]:sR[3], sR[0]:sR[2]], cv2.COLOR_BGR2GRAY))
        if i % 3 == 0:
            band_samples.append(fr[band_y0:].copy())
        if f_touch is not None and i == f_touch:
            touch_frame = fr.copy()
        last_frame = fr
    T = len(clk)
    if T == 0:
        out["notes"].append("clip vacio"); return out
    if touch_frame is None:
        touch_frame = last_frame; out["notes"].append("sin f_touch: se usa el ultimo frame")
        f_touch_eff = T - 1
    else:
        f_touch_eff = f_touch
    clk = np.stack(clk)

    # ---- reloj
    ck = analyze_clock(clk, fps, f_touch_eff, load_bank())
    at = ck["at_touch"]
    if at is not None:
        val = at["coh"] if at["coh"] is not None else (at["val"] if at["val"] is not None else at["tpl"])
        out["clock_s_at_touch"] = val; out["clock_at_touch"] = fmt_clock(val)
        out["confidences"]["clock_ocr"] = at["conf"]; out["clock_ocr_raw"] = at["txt"]
        out["clock_tpl_at_touch"] = fmt_clock(at["tpl"]); out["confidences"]["clock_tpl"] = at["tpl_conf"]
    out["clock_segments"] = [{k: r[k] for k in ("f0", "f1", "txt", "val", "coh", "tpl", "conf")} for r in ck["segments"]]
    out["clock_ticks_s"] = ck["ticks_s"]
    out["clock_coherence"] = {"n_segments": len(ck["segments"]), "n_read": ck["n_read"], "n_agree": ck["n_agree"],
                              "n_tpl": ck["n_tpl"], "n_tpl_ok": ck["n_tpl_ok"]}
    out["clock_running_s"] = lights_res.get("clock_running_s")
    out["_bank_clip"] = ck["bank_clip"]; out["_bank_counts"] = ck["bank_counts"]
    if ck["n_read"] and ck["n_agree"] < ck["n_read"]:
        out["notes"].append(f"reloj: {ck['n_read'] - ck['n_agree']} lecturas OCR incoherentes corregidas por monotonia")

    # ---- periodo (pestana encima del reloj, en el tocado)
    ptxt, pconf = rec_text(touch_frame[per_box[1]:per_box[3], per_box[0]:per_box[2]])
    m = re.search(r"(\d)\s*[/l1I|]\s*(\d)", ptxt.replace(" ", ""))
    if m and 1 <= int(m.group(1)) <= 3:
        out["period"] = int(m.group(1))
    else:
        m2 = re.search(r"([123])", ptxt)
        out["period"] = int(m2.group(1)) if m2 else None
        if out["period"] is not None:
            out["notes"].append(f"periodo leido parcialmente: {ptxt!r}")
    out["period_raw"] = ptxt; out["confidences"]["period"] = round(pconf, 3)

    # ---- marcador: antes (en el tocado) y despues (ultimo frame, si cambio dentro del clip)
    def read_score(frame, roi, side):
        txt, conf = rec_text(frame[roi[1]:roi[3], roi[0]:roi[2]], scale=4.0)
        return parse_score(txt, side), txt, conf
    bL, rawL, cL = read_score(touch_frame, sL, "L"); bR, rawR, cR = read_score(touch_frame, sR, "R")
    out["score_before"] = [bL, bR]; out["score_raw_before"] = [rawL, rawR]
    out["confidences"]["score_before"] = [round(cL, 3), round(cR, 3)]
    # cambio del marcador tras el tocado: diferencia del ROI respecto al frame del tocado
    def change_after(seq):
        ref = seq[f_touch_eff].astype(np.int16)
        d = np.array([np.abs(s.astype(np.int16) - ref).mean() for s in seq[f_touch_eff:]])
        idx = np.where(d > max(6.0, 4 * np.median(d[:max(2, len(d) // 4)]) + 4))[0]
        return int(f_touch_eff + idx[0]) if len(idx) else None
    chL, chR = change_after(scL), change_after(scR)
    out["score_change_frame"] = [chL, chR]
    aL, rawAL, cAL = read_score(last_frame, sL, "L"); aR, rawAR, cAR = read_score(last_frame, sR, "R")
    out["score_at_end"] = [aL, aR]; out["score_raw_end"] = [rawAL, rawAR]
    out["confidences"]["score_end"] = [round(cAL, 3), round(cAR, 3)]
    if (chL is not None or chR is not None) and [aL, aR] != [bL, bR]:
        out["score_after"] = [aL, aR]; out["score_after_shown"] = True
        out["score_change_s"] = round(min(c for c in (chL, chR) if c is not None) / fps, 2)
    else:
        out["score_after"] = None
        out["notes"].append("el marcador no cambia dentro del clip (score_after no visible)")

    # ---- nombres y codigos de pais (estaticos: frame del tocado)
    for side, b in (("L", bl), ("R", br)):
        nr = name_roi(b, side); cr = code_roi(b, side)
        ntxt, nconf = rec_text(touch_frame[nr[1]:nr[3], nr[0]:nr[2]])
        ctxt, cconf = rec_text(touch_frame[cr[1]:cr[3], cr[0]:cr[2]])
        sur, first = parse_name(ntxt)
        code = re.sub(r"[^A-Z]", "", ctxt.upper())[:3]
        out[f"names_{side}"] = {"surname": sur, "first": first, "raw": ntxt, "country": code}
        out["confidences"][f"name_{side}"] = round(nconf, 3); out["confidences"][f"code_{side}"] = round(cconf, 3)

    # ---- tarjetas
    cards, cstats = detect_cards(np.stack(band_samples), boxes, band_y0, W, H)
    out["cards_L"], out["cards_R"] = cards["L"], cards["R"]; out["cards_color_max_static"] = cstats

    if save_crops is not None:
        save_crops.mkdir(parents=True, exist_ok=True)
        cid = path.stem
        def x3(im): return cv2.resize(im, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(save_crops / f"{cid}_clock.png"), x3(touch_frame[clk_box[1]:clk_box[3], clk_box[0]:clk_box[2]]))
        cv2.imwrite(str(save_crops / f"{cid}_period.png"), x3(touch_frame[per_box[1]:per_box[3], per_box[0]:per_box[2]]))
        cv2.imwrite(str(save_crops / f"{cid}_scoreL.png"), x3(touch_frame[sL[1]:sL[3], sL[0]:sL[2]]))
        cv2.imwrite(str(save_crops / f"{cid}_scoreR_end.png"), x3(last_frame[sR[1]:sR[3], sR[0]:sR[2]]))
        nl = name_roi(bl, "L"); cv2.imwrite(str(save_crops / f"{cid}_nameL.png"), x3(touch_frame[nl[1]:nl[3], nl[0]:nl[2]]))
        vis = touch_frame[band_y0:].copy()
        for bx, col in ((clk_box, (0, 255, 255)), (per_box, (255, 0, 255)), (sL, (0, 255, 0)), (sR, (0, 255, 0)),
                        (name_roi(bl, "L"), (255, 255, 0)), (name_roi(br, "R"), (255, 255, 0)), (code_roi(bl, "L"), (255, 128, 0)), (code_roi(br, "R"), (255, 128, 0))):
            cv2.rectangle(vis, (bx[0], bx[1] - band_y0), (bx[2], bx[3] - band_y0), col, 1)
        for side in ("L", "R"):
            for c in cards[side]:
                b = c["box"]; cv2.rectangle(vis, (b[0], b[1] - band_y0), (b[2], b[3] - band_y0), (0, 0, 255), 2)
        cv2.imwrite(str(save_crops / f"{cid}_rois.png"), vis)
    out["t_ocr_s"] = round(time.time() - t0, 2)
    return out


def to_json(res: dict) -> dict:
    return {k: v for k, v in res.items() if not k.startswith("_")}


if __name__ == "__main__":
    import json
    for p in sys.argv[1:]:
        r = read_overlay(p, save_crops=HERE / "crops")
        print(json.dumps(to_json(r), ensure_ascii=False, indent=1, default=str))
