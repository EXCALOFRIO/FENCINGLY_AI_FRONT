"""Poses de los dos tiradores en la ventana anclada al tocado: YOLO-pose + ByteTrack + seleccion GEOMETRICA.

Por que no 'las dos personas mas grandes/altas': el arbitro de pie es mas alto que un tirador en fondo, y los
espectadores del borde inferior son grandes. Aqui cada track se puntua por (a) area, (b) persistencia en la ventana,
(c) tobillos sobre la banda de la pista, (d) uniforme blanco. Los dos mejores son los tiradores; L/R por posicion.

Salida: dict con poses (T, 2, 17, 3) normalizadas [x/W, y/H, conf] (NaN si falta), boxes (T, 2, 4), meta.
"""
from __future__ import annotations
import time, warnings
from pathlib import Path
import numpy as np
import cv2
from .video import Clip, overlay_band_y0, detect_cuts

COCO_ANKLES = (15, 16); COCO_HIPS = (11, 12); COCO_SHOULDERS = (5, 6); COCO_WRISTS = (9, 10); COCO_ELBOWS = (7, 8)
COCO_TORSO = (5, 6, 11, 12)

# Fallback opcional (PoseExtractor(fallback='rtmo')): RTMO-m one-stage (rtmlib, ONNX SDK de mmpose, entrada 640x640).
# Medido en agents/pose_bench2: detecta ambos tiradores en 18/18 frames dificiles (flecha/fondo desenfocados) donde
# yolo11s@640 llega a 12/18 y yolo11m@960 a 13/18; coste ~0.8x yolo11m@960 en CPU. Sus scores NO son comparables con
# los de YOLO (conf 0.10 en su NMS). Se usa SOLO en los frames donde YOLO no encuentra al tirador.
RTMO_URL = "https://download.openmmlab.com/mmpose/v1/projects/rtmo/onnx_sdk/rtmo-m_16xb16-600e_body7-640x640-39e78cc4_20231211.zip"
SOURCE_RTMO = 4


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1]); x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def _excluded(b: np.ndarray, exclude_box, exclude_iou: float, last_box: np.ndarray | None = None,
              max_dy_bottom: float = 0.35) -> bool:
    """pose_qc: filtro comun de las re-detecciones. `exclude_box` = caja (4,) o lista de cajas (N,4) en px (el otro
    tirador, tracks 'static_dark' = arbitro/publico): se descarta si IoU > exclude_iou con cualquiera. `last_box` =
    ultima caja del tirador buscado: los pies estan en el suelo de la pista, asi que el borde INFERIOR no puede
    moverse mas de max_dy_bottom * altura entre frames cercanos (el espectador/entrenador del fondo tiene el
    borde inferior mucho mas alto: SolidInsidiousCreature t=75)."""
    if exclude_box is not None:
        ex = np.asarray(exclude_box, np.float32).reshape(-1, 4)
        if any(_iou(b, e) > exclude_iou for e in ex):
            return True
    if last_box is not None and max_dy_bottom is not None:
        h = max(1.0, float(last_box[3] - last_box[1]))
        if abs(float(b[3]) - float(last_box[3])) > max_dy_bottom * h:
            return True
    return False


class SimpleTracker:
    """Tracker minimo por IoU + centroide (asignacion greedy). Suficiente para 2 tiradores + gente quieta, y permite
    detectar por LOTES (en GPU el cuello de botella es el overhead por frame, no la red). Un track sobrevive
    `max_age` frames sin deteccion (oclusiones cortas en el cuerpo a cuerpo)."""
    def __init__(self, iou_thr: float = 0.25, max_age: int = 10, max_dist_frac: float = 0.08):
        self.iou_thr, self.max_age, self.max_dist = iou_thr, max_age, max_dist_frac
        self.tracks: dict[int, dict] = {}; self.next_id = 1

    def update(self, dets: list[dict], W: int, H: int) -> list[dict]:
        cand = []
        for tid, tr in self.tracks.items():
            for j, d in enumerate(dets):
                iou = _iou(tr["box"], d["box"])
                c_t = (tr["box"][:2] + tr["box"][2:]) / 2; c_d = (d["box"][:2] + d["box"][2:]) / 2
                dist = np.linalg.norm((c_t - c_d) / np.array([W, H]))
                if iou >= self.iou_thr or dist <= self.max_dist:
                    cand.append((-(iou + max(0.0, 1 - dist / self.max_dist) * 0.5), tid, j))
        cand.sort()
        used_t, used_d = set(), set()
        for _, tid, j in cand:
            if tid in used_t or j in used_d:
                continue
            used_t.add(tid); used_d.add(j); dets[j]["id"] = tid
            self.tracks[tid] = {"box": dets[j]["box"], "age": 0}
        for j, d in enumerate(dets):
            if j not in used_d:
                d["id"] = self.next_id; self.tracks[self.next_id] = {"box": d["box"], "age": 0}; self.next_id += 1
        for tid in list(self.tracks):
            if tid not in used_t and self.tracks[tid]["age"] >= 0 and tid not in [d["id"] for d in dets]:
                self.tracks[tid]["age"] += 1
                if self.tracks[tid]["age"] > self.max_age:
                    del self.tracks[tid]
        return dets


def _default_rtmo_weights() -> str:
    """ONNX de RTMO-m: si ya esta extraido en la cache de rtmlib (~/.cache/rtmlib/hub/checkpoints/<nombre>.onnx) se usa
    sin red; si no, la URL oficial (rtmlib descarga y extrae el zip en esa cache)."""
    name = RTMO_URL.rsplit("/", 1)[-1].rsplit(".", 1)[0] + ".onnx"
    p = Path.home() / ".cache" / "rtmlib" / "hub" / "checkpoints" / name
    return str(p) if p.is_file() else RTMO_URL


class RtmoDetector:
    """RTMO one-stage (rtmlib + onnxruntime) como detector de RESPALDO. Devuelve las detecciones en el formato de
    PoseExtractor._parse (box xyxy px, 17 kps COCO, kconf, conf; coordenadas del frame completo via y_off) mas
    "model": "rtmo". rtmlib.RTMO.__call__ descarta cajas y scores, por eso se rehace su postproceso (mismo NMS).
    CPU compartida: sesion onnxruntime con intra_op_num_threads=`threads` (por defecto los hilos de torch)."""

    def __init__(self, onnx_model: str | Path | None = None, input_size=(640, 640), conf: float = 0.1,
                 nms_thr: float = 0.45, device: str = "cpu", threads: int | None = None):
        from rtmlib import RTMO                                              # import perezoso (opcional)
        from rtmlib.tools.object_detection.post_processings import multiclass_nms
        import onnxruntime as ort
        dev = "cpu"
        if "cuda" in str(device) and "CUDAExecutionProvider" in ort.get_available_providers():
            dev = str(device)                                                 # rtmlib acepta 'cuda' y 'cuda:N'
        self.m = RTMO(str(onnx_model or _default_rtmo_weights()), model_input_size=tuple(input_size), score_thr=conf,
                      nms_thr=nms_thr, backend="onnxruntime", device=dev)
        if dev == "cpu":
            if threads is None:
                try:
                    import torch
                    threads = torch.get_num_threads()
                except Exception:
                    threads = 1
            so = ort.SessionOptions(); so.intra_op_num_threads = max(1, int(threads)); so.inter_op_num_threads = 1
            self.m.session = ort.InferenceSession(self.m.onnx_model, sess_options=so, providers=["CPUExecutionProvider"])
        self.nms, self.conf, self.device = multiclass_nms, conf, dev
        self.n_infer, self.secs = 0, 0.0                                     # contadores para medir el coste extra

    def __call__(self, img: np.ndarray, y_off: float = 0.0) -> list[dict]:
        t0 = time.perf_counter()
        x, ratio = self.m.preprocess(np.ascontiguousarray(img))
        det_out, pose_out = self.m.inference(x)
        boxes = det_out[0, :, :4] / ratio; scores = det_out[0, :, 4]
        kps = pose_out[0, :, :, :2] / ratio; kc = pose_out[0, :, :, 2]
        _, keep = self.nms(boxes, scores[:, None], nms_thr=self.m.nms_thr, score_thr=self.conf)
        dets = []
        for i in (keep if keep is not None else []):
            b = boxes[i].astype(np.float32).copy(); k = kps[i].astype(np.float32).copy()
            b[[1, 3]] += y_off; k[:, 1] += y_off
            dets.append({"id": -1, "box": b, "kps": k, "kconf": kc[i].astype(np.float32), "conf": float(scores[i]),
                         "model": "rtmo"})
        self.n_infer += 1; self.secs += time.perf_counter() - t0
        return dets


def _pick_nearest(dets: list[dict], center_xy: np.ndarray, size_wh: np.ndarray, exclude_box, exclude_iou: float,
                  last_box: np.ndarray | None, max_dy_bottom: float) -> dict | None:
    """Mismo criterio que redetect_lowres/redetect_roi: tamano coherente (0.45-2.2x el area de referencia), filtro
    pose_qc `_excluded` (otro tirador / static_dark / salto del borde inferior) y la mas cercana al centro esperado
    (a menos de 0.6 * max(w, h))."""
    ref_area = float(size_wh[0] * size_wh[1]); best, bd = None, 1e9
    for d in dets:
        b = d["box"]; area = float((b[2] - b[0]) * (b[3] - b[1]))
        if not (0.45 * ref_area <= area <= 2.2 * ref_area):
            continue
        if _excluded(b, exclude_box, exclude_iou, last_box, max_dy_bottom):
            continue
        dist = np.linalg.norm((b[:2] + b[2:]) / 2 - center_xy)
        if dist < bd:
            bd, best = dist, d
    return best if best is not None and bd < max(size_wh) * 0.6 else None


class PoseExtractor:
    REDETECT_CONF = 0.1      # conf de las re-detecciones (redetect_lowres / redetect_roi)

    def __init__(self, weights: str | Path, imgsz: int = 960, conf: float = 0.15, device: str | None = None,
                 crop: bool = True, batch: int = 8, top_frac: float = 0.15, half: bool = False, max_det: int = 300,
                 reuse_window_dets: bool = True, fallback: str | None = None, fallback_weights: str | Path | None = None,
                 fallback_conf: float = 0.1, fallback_low_kp: int | None = None, fallback_max_misses: int = 10,
                 fallback_threads: int | None = None):
        """perf: `half` (fp16, solo GPU; en CPU se ignora) y `max_det` se pasan a ultralytics. `reuse_window_dets`: la
        pasada por lotes de detect_window se hace con conf=min(conf, 0.1) y las detecciones crudas se guardan por
        frame para que redetect_lowres (misma entrada: recorte de pista a `imgsz`, conf 0.1) no vuelva a ejecutar la
        red cuando su imgsz coincide con el de la ventana. El tracker solo ve las detecciones con conf >= `conf`:
        el NMS de ultralytics es greedy por conf descendente, asi que las cajas >= conf son las mismas que con el
        umbral alto (las de conf baja solo pueden ser suprimidas, nunca suprimir).

        `fallback` (OPCIONAL, apagado por defecto): 'rtmo' = RTMO-m (rtmlib, ONNX) como tercer nivel de re-deteccion
        en fill_gaps, SOLO en los frames donde YOLO (ventana + redetect_lowres + redetect_roi) no encuentra al tirador.
        `fallback_max_misses`: tras N frames seguidos sin exito de RTMO en un sentido se deja de llamarlo en ese hueco
        (tirador fuera de plano: acota el coste, ~0.7 s/frame en CPU). `fallback_low_kp` (None = apagado): ademas
        sustituye las poses POBRES de YOLO (mas de `fallback_low_kp` de los 17 keypoints con conf < 0.3) por la de RTMO
        si tiene mas keypoints validos (medido en agents/rtmo_fallback: caro y de poca ganancia, por eso apagado). Las
        detecciones pasan por las mismas exclusiones (anti-duplicado, tamano, anti-cruce) y se marcan source=4 ('rtmo').
        `fallback_weights`: ruta al .onnx (None: cache de rtmlib o descarga). `fallback_conf`: umbral del NMS de RTMO
        (sus scores no son comparables con YOLO). `fallback_threads`: hilos de onnxruntime en CPU (None: los de torch).
        Carga perezosa: si rtmlib no esta instalado se avisa y se sigue sin fallback. Con fallback=None el
        comportamiento es identico al anterior (verificado bit a bit)."""
        from ultralytics import YOLO  # import perezoso: el resto del paquete no necesita torch
        self.model = YOLO(str(weights))
        self.imgsz, self.conf, self.crop, self.batch, self.top_frac = imgsz, conf, crop, batch, top_frac
        if device is None:
            try:
                import torch
                device = "cuda:0" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        self.device = device
        self.half = bool(half) and str(device) != "cpu"
        self.max_det = max_det
        self.reuse_window_dets = reuse_window_dets
        self._window_dets: dict = {}          # frame t de la ventana -> detecciones crudas (conf >= REDETECT_CONF)
        if fallback is not None and str(fallback).lower() not in ("rtmo",):
            raise ValueError(f"fallback desconocido: {fallback!r} (admitidos: None, 'rtmo')")
        self.fallback = str(fallback).lower() if fallback else None
        self.fallback_weights, self.fallback_conf = fallback_weights, fallback_conf
        self.fallback_low_kp, self.fallback_threads = fallback_low_kp, fallback_threads
        self.fallback_max_misses = int(fallback_max_misses)
        self._fb = None                        # RtmoDetector, cargado en el primer uso

    # ---------------------------------------------------------------- fallback opcional (RTMO) ---------------------
    def fallback_model(self):
        """Carga perezosa del detector de respaldo. None si esta apagado o no se puede cargar (aviso, sin excepcion)."""
        if not self.fallback:
            return None
        if self._fb is None:
            try:
                self._fb = RtmoDetector(self.fallback_weights, conf=self.fallback_conf, device=self.device,
                                        threads=self.fallback_threads)
            except Exception as e:                                      # rtmlib/onnxruntime ausentes, pesos no accesibles...
                warnings.warn(f"pose: fallback '{self.fallback}' desactivado ({type(e).__name__}: {e})")
                self.fallback = None
                return None
        return self._fb

    def fallback_dets(self, frame: np.ndarray, cache: dict | None = None, cache_key=None) -> list[dict]:
        """Detecciones del fallback sobre el recorte de pista del frame (misma banda que detect_window), con cache por
        frame (fill_gaps pasa varias veces por el mismo frame: 2 tiradores x 2 sentidos)."""
        if cache is not None and cache_key in cache:
            return cache[cache_key]
        det = self.fallback_model()
        if det is None:
            return []
        H = frame.shape[0]
        y0 = int(self.top_frac * H) if self.crop else 0; y1 = overlay_band_y0(H) if self.crop else H
        dets = det(frame[y0:y1], y_off=y0)
        if cache is not None:
            cache[cache_key] = dets
        return dets

    def redetect_fallback(self, frame: np.ndarray, center_xy: np.ndarray, size_wh: np.ndarray, exclude_box=None,
                          exclude_iou: float = 0.5, cache: dict | None = None, cache_key=None,
                          last_box: np.ndarray | None = None, max_dy_bottom: float = 0.35) -> dict | None:
        """Fallback 3 (opcional): RTMO sobre la banda de pista cuando redetect_lowres y redetect_roi fallan. Misma
        seleccion que redetect_lowres (tamano, `_excluded`, mas cercana al centro esperado). None si esta apagado."""
        if not self.fallback:
            return None
        return _pick_nearest(self.fallback_dets(frame, cache, cache_key), center_xy, size_wh, exclude_box, exclude_iou,
                             last_box, max_dy_bottom)

    def fallback_stats(self) -> dict | None:
        """Coste del fallback en lo que va de sesion: n frames inferidos y segundos (para medir el extra por clip)."""
        if self._fb is None:
            return None
        return {"model": self.fallback, "device": self._fb.device, "n_infer": self._fb.n_infer, "secs": round(self._fb.secs, 3)}

    def _pred_kw(self, **kw) -> dict:
        d = dict(verbose=False, device=self.device, classes=[0], max_det=self.max_det)
        if self.half:
            d["half"] = True
        d.update(kw)
        return d

    def _parse(self, res, y_off: float) -> list[dict]:
        dets = []
        if res.boxes is not None and len(res.boxes):
            boxes = res.boxes.xyxy.cpu().numpy(); kps = res.keypoints.xy.cpu().numpy(); kc = res.keypoints.conf.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for b, k, c, cf in zip(boxes, kps, kc, confs):
                b = b.astype(np.float32).copy(); k = k.astype(np.float32).copy()
                b[[1, 3]] += y_off; k[:, 1] += y_off
                dets.append({"id": -1, "box": b, "kps": k, "kconf": c.astype(np.float32), "conf": float(cf)})
        return dets

    def detect_window(self, clip: Clip, f0: int, f1: int, frames: np.ndarray | None = None) -> list[list[dict]]:
        """Detecciones con track_id por frame en [f0, f1). Deteccion por lotes sobre el RECORTE de la banda de pista
        (sin techo ni overlay: +recall en el fondo/desenfoque y -tiempo), tracking propio."""
        H, W = clip.h, clip.w
        y0 = int(self.top_frac * H) if self.crop else 0
        y1 = overlay_band_y0(H) if self.crop else H
        if frames is None:
            _, frames = clip.read_all(f0, f1)
        tracker = SimpleTracker()
        dets_per_frame = []
        self._window_dets = {}
        reuse = self.reuse_window_dets and self.REDETECT_CONF < self.conf
        conf = min(self.conf, self.REDETECT_CONF) if reuse else self.conf
        for s in range(0, len(frames), self.batch):
            batch = [fr[y0:y1] for fr in frames[s:s + self.batch]]
            results = self.model.predict(batch, **self._pred_kw(imgsz=self.imgsz, conf=conf))
            for res in results:
                raw = self._parse(res, y0)
                if reuse:
                    self._window_dets[len(dets_per_frame)] = [dict(d) for d in raw]   # copia: el tracker asigna ids
                    raw = [d for d in raw if d["conf"] > self.conf]     # ultralytics filtra conf > umbral (estricto)
                dets = tracker.update(raw, W, H)
                dets_per_frame.append(dets)
        return dets_per_frame

    def window_dets_cache(self, imgsz: int = 640) -> dict:
        """Cache inicial para fill_gaps/redetect_lowres: las detecciones crudas de detect_window si se hicieron con el
        mismo imgsz (misma entrada -> misma salida de la red); si no, vacia."""
        return dict(self._window_dets) if (self.reuse_window_dets and imgsz == self.imgsz and self._window_dets) else {}

    def redetect_lowres(self, frame: np.ndarray, center_xy: np.ndarray, size_wh: np.ndarray, imgsz: int = 640,
                        exclude_box=None, exclude_iou: float = 0.5, cache: dict | None = None, cache_key=None,
                        last_box: np.ndarray | None = None, max_dy_bottom: float = 0.35) -> dict | None:
        """Fallback 1 para frames donde falta un tirador: volver a detectar la banda de pista a MENOR resolucion.
        Medido (agents/pose_bench): con desenfoque de movimiento (fondo, flecha) bajar a 640 'encoge' el desenfoque y
        recupera detecciones que 960 pierde (frame 230 de Anaheim19: lo recuperan n@640 y s@640, no m/l/x@960).
        pose_qc: `exclude_box` (px) = caja del OTRO tirador en ese frame; se descartan candidatos con IoU > exclude_iou
        (antes la re-deteccion elegia al otro tirador cuando el buscado estaba fuera de plano: L == R en 182 frames).
        `cache`/`cache_key`: memoriza las detecciones del frame (fill_gaps pasa hasta 4 veces por el mismo frame)."""
        H, W = frame.shape[:2]
        y0 = int(self.top_frac * H) if self.crop else 0; y1 = overlay_band_y0(H) if self.crop else H
        if cache is not None and cache_key in cache:
            dets = cache[cache_key]
        else:
            res = self.model.predict(frame[y0:y1], **self._pred_kw(imgsz=imgsz, conf=self.REDETECT_CONF))[0]
            dets = self._parse(res, y0)
            if cache is not None:
                cache[cache_key] = dets
        ref_area = float(size_wh[0] * size_wh[1]); best, bd = None, 1e9
        for d in dets:
            b = d["box"]; area = float((b[2] - b[0]) * (b[3] - b[1]))
            if not (0.45 * ref_area <= area <= 2.2 * ref_area):
                continue
            if _excluded(b, exclude_box, exclude_iou, last_box, max_dy_bottom):
                continue
            dist = np.linalg.norm((b[:2] + b[2:]) / 2 - center_xy)
            if dist < bd:
                bd, best = dist, d
        return best if best is not None and bd < max(size_wh) * 0.6 else None

    def redetect_roi(self, frame: np.ndarray, center_xy: np.ndarray, size_wh: np.ndarray, zoom: float = 2.2,
                     exclude_box=None, exclude_iou: float = 0.5, last_box: np.ndarray | None = None,
                     max_dy_bottom: float = 0.35) -> dict | None:
        """Fallback 2: recorte ampliado alrededor de la ultima posicion (ayuda con tiradores pequenos/lejanos, no con
        desenfoque). Devuelve la deteccion mas cercana al centro esperado, en coordenadas del frame completo.
        pose_qc: `exclude_box`/`exclude_iou` como en redetect_lowres (no elegir al otro tirador)."""
        H, W = frame.shape[:2]
        w, h = size_wh * zoom
        x0, y0 = int(max(0, center_xy[0] - w / 2)), int(max(0, center_xy[1] - h / 2))
        x1, y1 = int(min(W, center_xy[0] + w / 2)), int(min(H, center_xy[1] + h / 2))
        if x1 - x0 < 32 or y1 - y0 < 32:
            return None
        crop = frame[y0:y1, x0:x1]
        res = self.model.predict(crop, **self._pred_kw(imgsz=max(320, int(np.ceil(max(crop.shape[:2]) * 1.5 / 32) * 32)),
                                                       conf=self.REDETECT_CONF))[0]
        if res.boxes is None or not len(res.boxes):
            return None
        boxes = res.boxes.xyxy.cpu().numpy(); kps = res.keypoints.xy.cpu().numpy(); kc = res.keypoints.conf.cpu().numpy()
        off = np.array([x0, y0], np.float32)
        best, bd = None, 1e9
        ref_area = float(size_wh[0] * size_wh[1])
        for b, k, c in zip(boxes, kps, kc):
            b = b + np.r_[off, off]; k = k + off
            area = float((b[2] - b[0]) * (b[3] - b[1]))
            if not (0.45 * ref_area <= area <= 2.2 * ref_area):      # tamano coherente con el tirador perdido
                continue
            if _excluded(b, exclude_box, exclude_iou, last_box, max_dy_bottom):
                continue
            d = np.linalg.norm((b[:2] + b[2:]) / 2 - center_xy)
            if d < bd:
                bd, best = d, {"id": -2, "box": b.astype(np.float32), "kps": k.astype(np.float32), "kconf": c.astype(np.float32)}
        return best if bd < max(size_wh) * 0.6 else None


def _whiteness(frame, det):
    """Fraccion de pixeles claros y poco saturados en el torso (hombros-caderas): el uniforme es blanco."""
    k, c = det["kps"], det["kconf"]
    pts = [k[j] for j in (*COCO_SHOULDERS, *COCO_HIPS) if c[j] > 0.3]
    if len(pts) < 3:
        b = det["box"]; x0, y0, x1, y1 = b
        x0, x1 = x0 + 0.25 * (x1 - x0), x1 - 0.25 * (x1 - x0); y0, y1 = y0 + 0.2 * (y1 - y0), y0 + 0.55 * (y1 - y0)
    else:
        pts = np.array(pts); x0, y0 = pts.min(0); x1, y1 = pts.max(0)
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = int(max(0, x0)), int(max(0, y0)), int(min(W, x1)), int(min(H, y1))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return 0.0
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    return float(((hsv[..., 1] < 70) & (hsv[..., 2] > 140)).mean())


def score_tracks(clip: Clip, dets_per_frame, frames_iter=None, band_frac=(0.45, 0.97)) -> dict:
    """Puntua cada track_id en la ventana. Devuelve {id: {score, area, present, ankle_y, white, mean_x}}."""
    H, W = clip.h, clip.w
    y_band = overlay_band_y0(H)
    T = len(dets_per_frame)
    acc = {}
    frames = list(frames_iter) if frames_iter is not None else None
    for t, dets in enumerate(dets_per_frame):
        for d in dets:
            if d["id"] < 0:
                continue
            a = acc.setdefault(d["id"], {"n": 0, "area": [], "ankle": [], "white": [], "x": [], "x_early": [], "bottom": [], "h": [], "box": []})
            b = d["box"]; a["n"] += 1
            a["area"].append((b[2] - b[0]) * (b[3] - b[1]) / (W * H))
            a["x"].append((b[0] + b[2]) / 2 / W); a["bottom"].append(b[3] / H); a["h"].append((b[3] - b[1]) / H)
            a["box"].append(b / np.array([W, H, W, H], np.float32))
            if t < 0.4 * T:                       # posicion al INICIO de la ventana: define izq/der aunque luego se crucen (flecha)
                a["x_early"].append((b[0] + b[2]) / 2 / W)
            ank = [d["kps"][j][1] for j in COCO_ANKLES if d["kconf"][j] > 0.3]
            a["ankle"].append(np.mean(ank) / H if ank else np.nan)
            if frames is not None:
                a["white"].append(_whiteness(frames[t], d))
    out = {}
    if not acc:
        return out
    max_area = max(np.mean(a["area"]) for a in acc.values()) or 1e-6
    for tid, a in acc.items():
        area = float(np.mean(a["area"])); present = a["n"] / T
        ankle = float(np.nanmean(a["ankle"])) if np.isfinite(np.nanmean(a["ankle"])) else np.nan
        white = float(np.mean(a["white"])) if a["white"] else 0.5
        bottom = float(np.mean(a["bottom"]))
        motion = float(np.std(a["x"])) if len(a["x"]) > 1 else 0.0     # pose_qc: desviacion de x (arbitro/publico ~ quietos)
        # persistencia MULTIPLICATIVA: una deteccion gigante de 1 frame (los dos tiradores fusionados en una caja
        # en el cuerpo a cuerpo) no puede ganar a un track presente todo el clip. El blanco pesa poco: la chaquetilla
        # metalica (lame) puede salir gris.
        s = (1.0 * area / max_area + 0.3 * white + 0.4 * present) * min(1.0, present / 0.5)
        if present < 0.25:
            s -= 1.0
        # tobillos visibles y sobre la banda de la pista; los espectadores del borde inferior no tienen tobillos
        if np.isnan(ankle):
            s -= 0.8
        elif not (band_frac[0] <= ankle <= band_frac[1]):
            s -= 0.8
        # persona cuya caja termina dentro de la banda del overlay (cabezas en primer plano) -> penalizar
        if bottom * H > y_band + 0.02 * H and (np.isnan(ankle) or ankle * H > y_band):
            s -= 0.5
        # pose_qc: 'no tirador' estable = persona QUIETA (std x < 1 % W) y OSCURA (poco blanco), presente casi todo el
        # clip: el arbitro (traje) o un espectador/entrenador. Se penaliza y se marca para que assemble lo evite.
        static_dark = bool(present >= 0.5 and motion < 0.01 and white < 0.25)
        if static_dark:
            s -= 0.6
        out[tid] = {"score": round(float(s), 3), "area": round(area, 4), "present": round(present, 2),
                    "ankle_y": None if np.isnan(ankle) else round(ankle, 3), "white": round(white, 2),
                    "mean_x": round(float(np.mean(a["x"])), 3),
                    "early_x": round(float(np.mean(a["x_early"] or a["x"])), 3),
                    "motion_x": round(motion, 4), "static_dark": static_dark,
                    "mean_h": round(float(np.mean(a["h"])), 4) if a.get("h") else None,
                    "mean_box": [round(float(v), 4) for v in np.mean(a["box"], axis=0)] if a.get("box") else None}
    return out


def _clean_kps(d: dict, W: int, H: int, kp_margin: float = 0.08) -> np.ndarray:
    """pose_qc: keypoints con conf < 0.3 o FUERA de la caja (margen kp_margin * lado de la caja) -> NaN. YOLO-pose
    'roba' a veces la cadera/tobillos de la persona que esta delante (arbitro, otro tirador): la caja sigue siendo
    correcta pero el keypoint cae fuera (AnchoredDimwittedGreathornedowl t=72-75: cadera 0.04 H bajo la caja)."""
    k = d["kps"].copy(); k[d["kconf"] < 0.3] = np.nan
    b = d["box"]; mw, mh = kp_margin * (b[2] - b[0]), kp_margin * (b[3] - b[1])
    if kp_margin is not None and kp_margin >= 0:
        out = (k[:, 0] < b[0] - mw) | (k[:, 0] > b[2] + mw) | (k[:, 1] < b[1] - mh) | (k[:, 1] > b[3] + mh)
        k[out] = np.nan
    return k


def _put(poses, boxes, t, s, d, W, H, kp_margin):
    k = _clean_kps(d, W, H, kp_margin)
    poses[t, s, :, 0] = k[:, 0] / W; poses[t, s, :, 1] = k[:, 1] / H; poses[t, s, :, 2] = d["kconf"]
    poses[t, s, ~np.isfinite(k[:, 0]), 2] = 0.0
    boxes[t, s] = d["box"] / np.array([W, H, W, H], np.float32)


def _torso_center(d: dict) -> np.ndarray:
    """Centro del torso (hombros + caderas con conf >= 0.3) en px; si no hay, el centro de la caja."""
    k, c = d["kps"], d["kconf"]
    pts = [k[j] for j in COCO_TORSO if c[j] >= 0.3]
    if len(pts) >= 2:
        return np.mean(np.asarray(pts, np.float32), axis=0)
    b = d["box"]
    return (b[:2] + b[2:]) / 2


def _pick_top2(scores: dict, dets_per_frame, a: int, b: int, same_person_dx: float):
    """Los 2 tracks mejor puntuados en [a, b) (L primero por early_x). El 2o no puede ser un FRAGMENTO del 1o (misma
    persona, ids distintos por corte del tracker: nunca coinciden en un frame y |dx medio| < same_person_dx W); si no
    queda otro, se acepta igual (comportamiento antiguo)."""
    ranked = sorted(scores.items(), key=lambda kv: -kv[1]["score"])
    frames_of = {}
    for t in range(a, b):
        for d in dets_per_frame[t]:
            if d["id"] >= 0:
                frames_of.setdefault(d["id"], set()).add(t)
    top = [ranked[0]]
    for tid, sc in ranked[1:]:
        co = len(frames_of.get(tid, set()) & frames_of.get(ranked[0][0], set()))
        if co == 0 and abs(sc["mean_x"] - ranked[0][1]["mean_x"]) < same_person_dx:
            continue
        top.append((tid, sc)); break
    if len(top) < 2:
        top = ranked[:2]
    return sorted(top, key=lambda kv: kv[1]["early_x"])


def _assign_segment(dets_per_frame, a: int, b: int, ids: list, top: list, static_ids: set, static_px: list,
                    poses, boxes, W: int, H: int, p: dict) -> tuple[int, int, int]:
    """Asignacion CONJUNTA frame a frame en [a, b) con estado nuevo (pose_qc + pose_qc2). Devuelve (n_switch, n_close,
    n_merged). `p` = parametros de assemble. Cuerpo a cuerpo (pose_qc2): cuando las ultimas cajas de L y R solapan
    (IoU > close_iou) o sus centros estan a < close_dx W, el coste de posicion se mide entre el TORSO (hombros+caderas)
    de la deteccion y el torso PREDICHO del tirador (los centros de caja se confunden cuando las cajas se funden; los
    torsos siguen separados), y una deteccion FUSIONADA (su caja contiene los dos torsos predichos y es > merged_w_ratio
    veces mas ancha que la referencia) solo puede ir al tirador cuyo torso esta mas cerca: el otro queda missing (-> nd
    si fill_gaps no lo encuentra) en vez de copiar/duplicar la caja."""
    max_jump, w_size, size_tol, id_bonus = p["max_jump"], p["w_size"], p["size_tol"], p["id_bonus"]
    static_penalty, cross_penalty, cross_margin = p["static_penalty"], p["cross_penalty"], p["cross_margin"]
    pair_size_w, reject_cost, vel_damp, kp_margin = p["pair_size_w"], p["reject_cost"], p["vel_damp"], p["kp_margin"]
    close_iou, close_dx, merged_nd, merged_w_ratio = p["close_iou"], p["close_dx"], p["merged_nd"], p["merged_w_ratio"]
    adopt_after = p.get("adopt_after")
    h_ref = [(sc.get("mean_h") or 0.0) * H or None for _, sc in top]   # altura de referencia (px) por tirador
    w_ref = [None, None]
    last = [None, None]; vel = [np.zeros(2, np.float32), np.zeros(2, np.float32)]; last_t = [-1, -1]
    last_box = [None, None]; last_torso = [None, None]
    # pose_qc2: identidad ADOPTIVA. `cur` = track_id que hoy identifica a cada tirador (empieza en ids[s]); si un
    # tirador lleva adopt_after frames seguidos sobre OTRO track (el tracker le cambio el id: adorableHawkYellowfacedBee
    # L sigue el track 6 desde t~40 mientras 6 sigue siendo el 'propio' de R), ese track pasa a ser el suyo y deja de
    # dar id_bonus al otro (evitaba un intercambio L<->R de 2 frames en el cuerpo a cuerpo). adopt_after=None: apagado.
    cur = list(ids); streak_id = [None, None]; streak = [0, 0]
    n_switch = 0; n_close = 0; n_merged = 0
    for t in range(a, b):
        dets = dets_per_frame[t]
        tid_now = cur if adopt_after else ids
        # pose_qc2: regimen de cuerpo a cuerpo segun el ultimo estado de los dos tiradores
        close = False
        if close_dx is not None and last_box[0] is not None and last_box[1] is not None:
            close = (_iou(last_box[0], last_box[1]) > close_iou or abs(float(last[0][0] - last[1][0])) < close_dx * W)
        if close:
            n_close += 1
        pred_torso = [None, None]
        if close:
            for s in range(2):
                gap = max(1, t - last_t[s])
                pred_torso[s] = last_torso[s] + vel[s] * min(gap, 3)
        # coste individual de cada deteccion para cada tirador
        costs = [[], []]
        merged = [False] * len(dets)
        if close and merged_nd:
            wr = [w for w in w_ref if w]
            wref = float(np.mean(wr)) if wr else None
            for j, d in enumerate(dets):
                bx = d["box"]
                inside = all(bx[0] <= pt[0] <= bx[2] and bx[1] <= pt[1] <= bx[3] for pt in pred_torso)
                if inside and wref and (bx[2] - bx[0]) > merged_w_ratio * wref:
                    merged[j] = True; n_merged += 1
        for s, tid in enumerate(tid_now):
            for j, d in enumerate(dets):
                bx = d["box"]; c = (bx[:2] + bx[2:]) / 2; h = float(bx[3] - bx[1])
                own = d["id"] == tid
                if last[s] is None:
                    if own:
                        costs[s].append((0.0, j))
                    continue
                gap = max(1, t - last_t[s])
                if close:
                    c_pos = float(np.linalg.norm((_torso_center(d) - pred_torso[s]) / W)) / max_jump
                else:
                    pred = last[s] + vel[s] * min(gap, 3)
                    c_pos = float(np.linalg.norm((c - pred) / W)) / max_jump
                c_size = (abs(np.log(max(h, 1.0) / max(h_ref[s], 1.0))) / size_tol) * w_size if h_ref[s] else 0.0
                is_static = d["id"] in static_ids or (not own and any(_iou(bx, sb) > 0.5 for sb in static_px))
                cost = c_pos + c_size - (id_bonus if own else 0.0) + (static_penalty if is_static else 0.0)
                if not own and c_pos > 1.0:          # relleno de hueco: solo dentro de max_jump (como antes)
                    continue
                if cost > reject_cost:
                    continue
                costs[s].append((cost, j))
        # asignacion conjunta (pares de detecciones distintas; None permitido)
        best, best_pair = None, (None, None)
        for cL, jL in costs[0] + [(None, None)]:
            for cR, jR in costs[1] + [(None, None)]:
                if jL is not None and jL == jR:
                    continue
                tot = (cL if cL is not None else 0.0) + (cR if cR is not None else 0.0)
                # preferir asignar: una asignacion vale mas que ninguna (coste 'missing' = reject_cost)
                tot += (reject_cost if jL is None else 0.0) + (reject_cost if jR is None else 0.0)
                if jL is not None and jR is not None:
                    bL, bR = dets[jL]["box"], dets[jR]["box"]
                    hL, hR = max(1.0, bL[3] - bL[1]), max(1.0, bR[3] - bR[1])
                    tot += pair_size_w * abs(np.log(hL / hR))
                    xL, xR = (bL[0] + bL[2]) / 2, (bR[0] + bR[2]) / 2
                    both_own = dets[jL]["id"] == tid_now[0] and dets[jR]["id"] == tid_now[1]
                    if xL > xR + cross_margin * W and not both_own:
                        tot += cross_penalty
                    # pose_qc2: en cuerpo a cuerpo una caja fusionada + una caja contenida en ella = la misma persona
                    # partida en dos: se penaliza como un cruce (mejor dejar al otro missing)
                    if close and merged_nd and (merged[jL] or merged[jR]):
                        tot += cross_penalty
                if best is None or tot < best:
                    best, best_pair = tot, (jL, jR)
        for s, j in enumerate(best_pair):
            if j is None:
                continue
            d = dets[j]
            if d["id"] != ids[s]:
                n_switch += 1
            if adopt_after and d["id"] >= 0 and d["id"] != cur[s]:        # racha sobre otro track -> adopcion
                streak[s] = streak[s] + 1 if streak_id[s] == d["id"] else 1; streak_id[s] = d["id"]
                if streak[s] >= adopt_after and d["id"] != cur[1 - s]:
                    cur[s] = d["id"]; streak[s] = 0
            else:
                streak[s] = 0; streak_id[s] = None
            _put(poses, boxes, t, s, d, W, H, kp_margin)
            c = (d["box"][:2] + d["box"][2:]) / 2; h = float(d["box"][3] - d["box"][1]); w = float(d["box"][2] - d["box"][0])
            if last[s] is not None and t - last_t[s] <= 2:
                vel[s] = vel_damp * (c - last[s]) / (t - last_t[s])
            else:
                vel[s] = np.zeros(2, np.float32)
            h_ref[s] = h if not h_ref[s] else 0.8 * h_ref[s] + 0.2 * h
            if not (close and merged[j]):                                # una caja fusionada no actualiza la anchura
                w_ref[s] = w if not w_ref[s] else 0.8 * w_ref[s] + 0.2 * w
            last[s] = c; last_t[s] = t; last_box[s] = d["box"]; last_torso[s] = _torso_center(d)
    return n_switch, n_close, n_merged


def assemble(clip: Clip, dets_per_frame, scores: dict, max_jump: float = 0.12, w_size: float = 1.0,
             size_tol: float = 0.4, id_bonus: float = 0.5, static_penalty: float = 2.0, cross_penalty: float = 1.5,
             cross_margin: float = 0.03, pair_size_w: float = 0.5, reject_cost: float = 3.0, vel_damp: float = 0.6,
             kp_margin: float = 0.08, same_person_dx: float = 0.10, frames: np.ndarray | None = None, cuts=None,
             cut_max_h: float = 0.6, cut_min_seg: int = 3, cut_min_present: float = 0.5, close_iou: float = 0.5,
             close_dx: float | None = 0.06, merged_nd: bool = True, merged_w_ratio: float = 1.5,
             adopt_after: int | None = 5) -> dict:
    """Elige los 2 tracks mejor puntuados (L/R por x medio al inicio) y asigna en cada frame la deteccion de coste
    minimo por tirador de forma CONJUNTA (una deteccion no puede ser los dos tiradores).

    Coste por candidato (pose_qc, todo parametrizado):
      posicion  : distancia (en W) entre el centro y la posicion PREDICHA (ultima + velocidad amortiguada), / max_jump
      tamano    : |log(h / h_ref)| / size_tol, con h_ref = EMA de la altura de caja del tirador (prior de tamano estable)
      identidad : -id_bonus si la deteccion lleva el track_id elegido para ese tirador (continuidad del tracker)
      no-tirador: +static_penalty si el track es 'static_dark' (arbitro/publico quieto y oscuro, ver score_tracks)
    Coste conjunto: suma + pair_size_w * |log(hL/hR)| (los dos tiradores tienen altura parecida) + cross_penalty si
    el centro de L queda a la derecha del de R (+cross_margin W), salvo que AMBOS sean sus propios track_ids
    (pasada de flecha explicita: la identidad se mantiene a traves del cruce). Un candidato con coste > reject_cost se
    descarta (el frame queda 'missing' y lo intenta fill_gaps). Sin estado previo (primeros frames) solo se acepta
    el propio track_id, como antes. Con max_jump igual y el resto en cero se recupera el comportamiento antiguo.

    pose_qc2 — CORTES de camara: `cuts` = frames (t = primer frame del plano nuevo) o None -> se detectan con
    video.detect_cuts(frames) si se pasan los `frames` (sin frames ni cuts: sin cortes, comportamiento anterior). La
    ventana se parte en segmentos; el segmento PRINCIPAL (el mas largo; con empate el ultimo, donde esta el tocado) usa
    la seleccion global de siempre y el seguimiento se REINICIA en cada segmento (nuevas referencias de posicion/
    tamano/velocidad: el salto del corte no se penaliza ni se arrastra). En los demas segmentos los tracks se puntuan
    SOLO dentro del segmento (score_tracks) y se aceptan si parecen la pista: >= cut_min_seg frames, 2 tracks presentes
    >= cut_min_present del segmento, altura media <= cut_max_h H (un primer plano tras el tocado es > 0.6 H), tobillos
    visibles y no static_dark; si no, el segmento queda `nd` (meta.nd_segments) y fill_gaps no lo rellena. Meta nueva:
    `cuts`, `cut_segments` [[a, b, 'main'|'ok'|'nd'], ...].
    pose_qc2 — CUERPO A CUERPO (`close_iou`, `close_dx`, `merged_nd`, `merged_w_ratio`; close_dx=None lo apaga): ver
    _assign_segment. Meta nueva: `n_close_frames`, `n_merged`."""
    T = len(dets_per_frame); H, W = clip.h, clip.w
    poses = np.full((T, 2, 17, 3), np.nan, np.float32); boxes = np.full((T, 2, 4), np.nan, np.float32)
    if len(scores) < 2:
        return {"poses": poses, "boxes": boxes, "meta": {"error": "menos de 2 tracks", "scores": scores}}
    p = dict(max_jump=max_jump, w_size=w_size, size_tol=size_tol, id_bonus=id_bonus, static_penalty=static_penalty,
             cross_penalty=cross_penalty, cross_margin=cross_margin, pair_size_w=pair_size_w, reject_cost=reject_cost,
             vel_damp=vel_damp, kp_margin=kp_margin, close_iou=close_iou, close_dx=close_dx, merged_nd=merged_nd,
             merged_w_ratio=merged_w_ratio, adopt_after=adopt_after)
    # ---- cortes -> segmentos
    if cuts is None:
        cuts = detect_cuts(frames) if frames is not None and len(frames) == T else np.zeros(0, np.int64)
    cuts = sorted({int(c) for c in np.asarray(cuts).ravel() if 0 < int(c) < T})
    bounds = [0] + cuts + [T]
    segs = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1) if bounds[i + 1] > bounds[i]]
    main_i = max(range(len(segs)), key=lambda i: (segs[i][1] - segs[i][0], i))
    static_ids = {tid for tid, sc in scores.items() if sc.get("static_dark")}
    static_px = [np.asarray(scores[i]["mean_box"], np.float32) * np.array([W, H, W, H], np.float32)
                 for i in static_ids if scores[i].get("mean_box")]       # cajas medias de arbitro/publico (px)
    top = _pick_top2(scores, dets_per_frame, 0, T, same_person_dx)
    ids = [tid for tid, _ in top]
    n_switch = 0; n_close = 0; n_merged = 0; seg_info = []; nd_segments = []; seg_scores = {}
    for i, (a, b) in enumerate(segs):
        if i == main_i:
            # el segmento principal usa la seleccion GLOBAL (score_tracks sobre toda la ventana, como antes): los
            # segmentos cortos de otro plano apenas pesan en 'present' y re-puntuar solo el segmento cambiaba la
            # eleccion en KindheartedJointHermitcrab (persona grande en primer plano ganaba por area)
            ns, nc, nm = _assign_segment(dets_per_frame, a, b, ids, top, static_ids, static_px, poses, boxes, W, H, p)
            n_switch += ns; n_close += nc; n_merged += nm
            seg_info.append([a, b, "main"]); continue
        ok = (b - a) >= cut_min_seg
        sc_seg = score_tracks(clip, dets_per_frame[a:b], frames_iter=(frames[a:b] if frames is not None else None)) if ok else {}
        seg_scores[f"{a}-{b}"] = sc_seg
        ok = ok and len(sc_seg) >= 2
        if ok:
            top_s = _pick_top2(sc_seg, dets_per_frame, a, b, same_person_dx)
            for _, sc in top_s:
                # (no se exige 'not static_dark': en un segmento corto tras el tocado los tiradores estan quietos y
                # la lame gris sale oscura -> KindheartedJointHermitcrab quedaba nd con los dos tiradores en plano)
                if sc["present"] < cut_min_present or (sc.get("mean_h") or 1.0) > cut_max_h or sc.get("ankle_y") is None:
                    ok = False
        if not ok:
            nd_segments.append([a, b]); seg_info.append([a, b, "nd"]); continue
        ids_s = [tid for tid, _ in top_s]
        st_ids = {tid for tid, sc in sc_seg.items() if sc.get("static_dark")}
        st_px = [np.asarray(sc_seg[i]["mean_box"], np.float32) * np.array([W, H, W, H], np.float32) for i in st_ids if sc_seg[i].get("mean_box")]
        ns, nc, nm = _assign_segment(dets_per_frame, a, b, ids_s, top_s, st_ids, st_px, poses, boxes, W, H, p)
        n_switch += ns; n_close += nc; n_merged += nm
        seg_info.append([a, b, "ok"])
    source = np.where(np.isfinite(boxes[:, :, 0]), 0, 3).astype(np.int8)   # 0 tracked, 1 roi, 2 interp, 3 missing
    coverage = [float(np.isfinite(boxes[:, s, 0]).mean()) for s in range(2)]
    xc = (boxes[:, :, 0] + boxes[:, :, 2]) / 2
    cross_frames = int(np.sum(np.isfinite(xc).all(1) & (xc[:, 0] > xc[:, 1] + cross_margin)))
    meta = {"track_ids": ids, "coverage": coverage, "scores": scores, "n_tracks": len(scores),
            "n_gapfill": n_switch, "cross_frames": cross_frames, "static_dark_ids": sorted(static_ids),
            "static_boxes": [scores[i]["mean_box"] for i in sorted(static_ids) if scores[i].get("mean_box")],
            "cuts": cuts, "cut_segments": seg_info, "nd_segments": nd_segments,
            "n_close_frames": n_close, "n_merged": n_merged}
    if seg_scores:
        meta["segment_scores"] = seg_scores
    return {"poses": poses, "boxes": boxes, "source": source, "meta": meta}


SOURCE_NAMES = {0: "tracked", 1: "roi_redetect", 2: "interpolated", 3: "missing", SOURCE_RTMO: "rtmo"}


def _fallback_poor_poses(out: dict, extractor: PoseExtractor, frames: np.ndarray, s: int, static_px: list, cache: dict,
                         exclude_iou: float, cross_margin: float, kp_margin: float, max_dy_bottom: float) -> int:
    """Fallback opcional: sustituye la pose de YOLO del tirador `s` en los frames donde es POBRE (mas de
    extractor.fallback_low_kp de los 17 keypoints con conf < 0.3 o fuera de caja) por la deteccion del fallback que
    corresponde a la MISMA persona (misma seleccion que redetect_*: tamano coherente con la caja actual, centro a menos
    de 0.6 max(w,h), sin solapar al otro tirador/static_dark, borde inferior estable, anti-cruce) y SOLO si tiene
    estrictamente mas keypoints validos. Los frames con pose buena de YOLO no se tocan. Devuelve n sustituciones."""
    low_kp = extractor.fallback_low_kp
    if low_kp is None or low_kp >= 17:
        return 0
    poses, boxes, src = out["poses"], out["boxes"], out["source"]
    T, H, W = poses.shape[0], frames.shape[1], frames.shape[2]
    scale = np.array([W, H, W, H], np.float32); o = 1 - s; n_rep = 0
    for t in range(T):
        if not np.isfinite(boxes[t, s, 0]) or src[t, s] not in (0, 1):
            continue
        n_good = int(np.sum(poses[t, s, :, 2] >= 0.3))
        if 17 - n_good <= low_kp:
            continue
        cur = boxes[t, s] * scale
        other = boxes[t, o] * scale if np.isfinite(boxes[t, o, 0]) else None
        excl = ([other] if other is not None else []) + static_px
        excl = np.stack(excl) if excl else None
        d = _pick_nearest(extractor.fallback_dets(frames[t], cache, t), (cur[:2] + cur[2:]) / 2, cur[2:] - cur[:2],
                          excl, exclude_iou, cur, max_dy_bottom)
        if d is None:
            continue
        if other is not None:                                              # anti-cruce: L a la izquierda de R
            xs = (d["box"][0] + d["box"][2]) / 2; xo = (other[0] + other[2]) / 2
            if (s == 0 and xs > xo + cross_margin * W) or (s == 1 and xs < xo - cross_margin * W):
                continue
        k = _clean_kps(d, W, H, kp_margin)
        if int(np.sum(np.isfinite(k[:, 0]) & (d["kconf"] >= 0.3))) <= n_good:
            continue
        _put(poses, boxes, t, s, d, W, H, kp_margin); src[t, s] = SOURCE_RTMO; n_rep += 1
    return n_rep


def fill_gaps(out: dict, extractor: PoseExtractor | None, frames: np.ndarray, max_interp: int = 6,
              exclude_iou: float = 0.5, cross_margin: float = 0.03, kp_margin: float = 0.08,
              max_dy_bottom: float = 0.35, max_gap_redetect: int = 25) -> dict:
    """1) re-deteccion en ROI ampliada donde falta un tirador (hacia delante y hacia atras desde el ultimo frame
    bueno); 2) interpolacion lineal de huecos cortos (<= max_interp frames). Actualiza poses/boxes/source.
    pose_qc: la re-deteccion NO puede elegir la caja del otro tirador ni la de un track 'static_dark' (arbitro/publico,
    meta.static_boxes) (IoU > exclude_iou), ni una caja que cruce al otro (centro de L a la derecha del de R +
    cross_margin W), ni una cuyo borde inferior salte mas de max_dy_bottom * altura (los pies estan en el suelo);
    keypoints fuera de caja -> NaN (kp_margin). Tras max_gap_redetect frames seguidos sin exito se deja de re-detectar
    en esa direccion (tirador fuera de plano: acota el coste, antes 2 redes x frame x 2 sentidos).
    Fallback OPCIONAL (extractor.fallback == 'rtmo'): 3er nivel de re-deteccion (RTMO) en los frames donde los dos
    anteriores fallan, y sustitucion de poses pobres de YOLO (_fallback_poor_poses); se marcan source=4 ('rtmo') y
    meta.fallback resume el coste. Con fallback=None (por defecto) nada de esto se ejecuta.
    pose_qc2: si meta.cuts / meta.nd_segments existen (assemble con frames o cuts), la re-deteccion no cruza un corte
    de camara ni entra en un segmento 'nd', y la interpolacion no une dos planos distintos."""
    poses, boxes, src = out["poses"], out["boxes"], out["source"]
    T, H, W = poses.shape[0], frames.shape[1], frames.shape[2]
    scale = np.array([W, H, W, H], np.float32)
    static_px = [np.asarray(b, np.float32) * scale for b in (out.get("meta", {}).get("static_boxes") or [])]
    # pose_qc2: segmentos entre cortes (meta.cuts de assemble) y segmentos 'nd' (plano que no es la pista): la
    # re-deteccion no cruza un corte (la referencia de posicion/tamano del otro plano no vale) ni entra en un segmento
    # nd; la interpolacion no une dos planos distintos. Sin cortes: seg_of constante -> comportamiento anterior.
    cuts_ = [int(c) for c in (out.get("meta", {}).get("cuts") or []) if 0 < int(c) < T]
    seg_of = np.zeros(T, np.int32)
    for c in cuts_:
        seg_of[c:] += 1
    nd_mask = np.zeros(T, bool)
    for a, b in (out.get("meta", {}).get("nd_segments") or []):
        nd_mask[int(a):int(b)] = True
    # pose_qc: detecciones a 640 por frame (evita repetir la red 4 veces); perf: precargada con las detecciones crudas de
    # detect_window cuando la ventana ya se detecto a 640 (misma entrada -> sin volver a ejecutar la red)
    lowres_cache: dict = extractor.window_dets_cache(640) if extractor is not None and hasattr(extractor, "window_dets_cache") else {}
    fb_on = bool(getattr(extractor, "fallback", None)); fb_cache: dict = {}; n_fb_fill = 0; n_fb_rep = 0
    fb_secs0 = (extractor.fallback_stats() or {}).get("secs", 0.0) if fb_on else 0.0
    for s in range(2):
        o = 1 - s
        if extractor is not None:
            for direction in (1, -1):
                rng = range(T) if direction == 1 else range(T - 1, -1, -1)
                last = None; misses = 0; fb_misses = 0; last_seg = -1
                for t in rng:
                    if seg_of[t] != last_seg:                      # pose_qc2: otro plano -> sin referencia
                        last = None; misses = 0; fb_misses = 0; last_seg = int(seg_of[t])
                    if np.isfinite(boxes[t, s, 0]):
                        last = boxes[t, s] * scale; misses = 0; fb_misses = 0; continue
                    if last is None or misses >= max_gap_redetect or nd_mask[t]:
                        continue
                    c = (last[:2] + last[2:]) / 2; wh = last[2:] - last[:2]
                    other = boxes[t, o] * scale if np.isfinite(boxes[t, o, 0]) else None
                    excl = ([other] if other is not None else []) + static_px
                    excl = np.stack(excl) if excl else None
                    d = (extractor.redetect_lowres(frames[t], c, wh, exclude_box=excl, exclude_iou=exclude_iou,
                                                   cache=lowres_cache, cache_key=t, last_box=last, max_dy_bottom=max_dy_bottom) or
                         extractor.redetect_roi(frames[t], c, wh, exclude_box=excl, exclude_iou=exclude_iou,
                                                last_box=last, max_dy_bottom=max_dy_bottom))
                    if d is None and fb_on and fb_misses < extractor.fallback_max_misses:   # fallback opcional (RTMO)
                        d = extractor.redetect_fallback(frames[t], c, wh, exclude_box=excl, exclude_iou=exclude_iou,
                                                        cache=fb_cache, cache_key=t, last_box=last, max_dy_bottom=max_dy_bottom)
                        fb_misses = fb_misses + 1 if d is None else 0
                    if d is not None and other is not None:       # anti-cruce: L a la izquierda de R
                        xs = (d["box"][0] + d["box"][2]) / 2; xo = (other[0] + other[2]) / 2
                        if (s == 0 and xs > xo + cross_margin * W) or (s == 1 and xs < xo - cross_margin * W):
                            d = None
                    if d is not None:
                        _put(poses, boxes, t, s, d, W, H, kp_margin)
                        if d.get("model") == "rtmo":
                            src[t, s] = SOURCE_RTMO; n_fb_fill += 1
                        else:
                            src[t, s] = 1
                        last = d["box"]; misses = 0; fb_misses = 0
                    else:
                        misses += 1
            if fb_on and extractor.fallback:                       # (fallback puede haberse apagado si no cargo)
                n_fb_rep += _fallback_poor_poses(out, extractor, frames, s, static_px, fb_cache, exclude_iou,
                                                 cross_margin, kp_margin, max_dy_bottom)
        # interpolacion de huecos cortos (solo entre dos frames validos)
        valid = np.isfinite(boxes[:, s, 0])
        t = 0
        while t < T:
            if valid[t]:
                t += 1; continue
            t1 = t
            while t1 < T and not valid[t1]:
                t1 += 1
            gap = t1 - t
            if 0 < t and t1 < T and gap <= max_interp and seg_of[t - 1] == seg_of[t1] and not nd_mask[t:t1].any():
                a, b = t - 1, t1
                for tt in range(t, t1):
                    w = (tt - a) / (b - a)
                    poses[tt, s] = (1 - w) * poses[a, s] + w * poses[b, s]
                    boxes[tt, s] = (1 - w) * boxes[a, s] + w * boxes[b, s]
                    src[tt, s] = 2
            t = t1
    out["meta"]["coverage"] = [float(np.isfinite(boxes[:, s, 0]).mean()) for s in range(2)]
    names = dict(SOURCE_NAMES)
    if not fb_on:
        names.pop(SOURCE_RTMO)                                     # sin fallback: mismo dict que antes (4 claves)
    out["meta"]["source_counts"] = {names[k]: int((src == k).sum()) for k in names}
    if fb_on:                                                      # coste del fallback EN ESTE CLIP
        st = extractor.fallback_stats()
        out["meta"]["fallback"] = {"model": extractor.fallback, "device": (st or {}).get("device"), "n_filled": n_fb_fill,
                                   "n_replaced": n_fb_rep, "n_infer": len(fb_cache),
                                   "secs": round((st or {}).get("secs", 0.0) - fb_secs0, 3)}
    return out


def extract_clip(extractor: PoseExtractor, path: str | Path, f0: int, f1: int, fill: bool = True) -> dict:
    clip = Clip(path)
    idx, frames = clip.read_all(f0, f1)
    dets = extractor.detect_window(clip, f0, f1, frames=frames)
    scores = score_tracks(clip, dets, frames_iter=frames)
    out = assemble(clip, dets, scores, frames=frames)          # pose_qc2: frames -> deteccion de cortes de camara
    if fill and "error" not in out["meta"]:
        out = fill_gaps(out, extractor, frames)
    out["meta"].update({"f0": f0, "f1": f1, "fps": clip.fps, "size": [clip.w, clip.h]})
    out["_frames"] = frames
    return out


def render_check(out: dict, t: int, path_png: str | Path):
    """Imagen de control: las dos poses elegidas (verde=izq, rojo=der) sobre el frame t de la ventana."""
    fr = out["_frames"][t].copy(); H, W = fr.shape[:2]
    for s, col in ((0, (0, 255, 0)), (1, (0, 0, 255))):
        b = out["boxes"][t, s]
        if np.isfinite(b).all():
            cv2.rectangle(fr, (int(b[0] * W), int(b[1] * H)), (int(b[2] * W), int(b[3] * H)), col, 2)
        for j in range(17):
            p = out["poses"][t, s, j]
            if np.isfinite(p[:2]).all():
                cv2.circle(fr, (int(p[0] * W), int(p[1] * H)), 3, col, -1)
    cv2.putText(fr, f"t={t} cov={out['meta'].get('coverage')}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.imwrite(str(path_png), cv2.resize(fr, (1280, 720)) if W > 1280 else fr, [cv2.IMWRITE_JPEG_QUALITY, 85])
