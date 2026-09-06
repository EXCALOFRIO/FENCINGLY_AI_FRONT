"""Aumentaciones a nivel de POSE (antes de calcular rasgos) para secuencias de esgrima (florete).

Entrada: poses (T, 2, 17, 3) = [x/W, y/H, conf] con NaN donde falta el keypoint, ya 'limpias' (paneo compensado y
frames duplicados -> NaN, como hace dataset.to_features), lights (T, 4) 0/1 [rojo_L, verde_R, blanco_L, blanco_R],
etiqueta y (0 = tocado para la izquierda, 1 = derecha) y fps. Salida: (poses', lights', y', info).

Por que a nivel de pose y no de rasgos:
  * los rasgos son body-centric (origen en la cadera, escala = torso): un zoom o una traslacion global de la camara
    NO cambia los rasgos relativos (wrist_x, arm_ext, forearm_ang, stance_width...), pero SI los absolutos
    (hip_x_abs, hip_y_abs, hip_vx/vy, dist, dist_v, min_wrist_dist). Aplicar la transformacion a la pose garantiza
    que TODOS los rasgos derivados cambian de forma fisicamente coherente (velocidades = derivadas de posiciones,
    etc.). Anadir ruido a los rasgos ya calculados (train.py: N(0, 0.02) a angulos en rad, velocidades en torso/s y
    bits de luces por igual) no respeta las unidades de cada rasgo.
  * el espejo es la unica aumentacion que cambia la etiqueta (intercambia tiradores): se reutiliza flip_pair.
  * los errores del detector de pose (keypoints perdidos, jitter) ocurren en el espacio de la pose.

Que cambia la etiqueta y que no (invariancias):
  - espejo (flip)                : y -> 1 - y   (unico caso)
  - zoom, desplazamiento, rotacion (globales, iguales para ambos tiradores): y invariante (camara)
  - time-warp UNIFORME (misma velocidad para ambos): y invariante (el orden relativo de las acciones no cambia).
    Un time-warp distinto por tirador SI cambiaria quien inicia el ataque -> PROHIBIDO.
  - dropout / jitter de keypoints: y invariante (ruido del detector)
  - recorte del inicio / jitter del final: y invariante (el tocado y su preambulo se mantienen)
  - mixup temporal: NO se implementa (ver REPORT.md): la prioridad es una decision relacional/temporal entre los dos
    tiradores de la MISMA frase; mezclar dos frases da poses fisicamente imposibles y una etiqueta sin significado.

Todas las aumentaciones tienen probabilidad y magnitud configurables (AugmentConfig) y usan un np.random.Generator.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict, field
import numpy as np
from . import features as F  # flip_pair, indices COCO

L_SHO, R_SHO, L_HIP, R_HIP = F.L_SHO, F.R_SHO, F.L_HIP, F.R_HIP
# aristas del esqueleto COCO-17 (para dibujar)
SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16)]


@dataclass
class AugmentConfig:
    """Probabilidades (p_*) y magnitudes de cada aumentacion. Cada una se sortea independientemente."""
    # (f) espejo: intercambia tiradores, refleja x, intercambia luces L<->R y INVIERTE la etiqueta
    p_flip: float = 0.5
    # (a) camara: zoom global (sobre el centro de la imagen) + desplazamiento. Simula distintos encuadres entre
    #     torneos. Solo cambia los rasgos absolutos (hip_*_abs, hip_v*, dist, dist_v, min_wrist_dist).
    p_camera: float = 0.5
    zoom_range: tuple[float, float] = (0.90, 1.10)     # factor de escala
    shift_x: float = 0.05                               # desplazamiento max |dx| en fraccion de anchura
    shift_y: float = 0.03                               # desplazamiento max |dy| en fraccion de altura
    # (e) rotacion global pequena (camara inclinada), en grados, alrededor del centro de la imagen y respetando
    #     la relacion de aspecto (se rota en 'pixeles', no en coordenadas normalizadas)
    p_rotate: float = 0.3
    rot_max_deg: float = 5.0
    # (b) time-warp uniforme: remuestreo temporal con factor de velocidad s (s>1 = mas rapido = menos frames),
    #     manteniendo FIJO el ultimo frame (tocado). Velocidades (derivadas) escalan con s.
    p_timewarp: float = 0.5
    speed_range: tuple[float, float] = (0.85, 1.15)
    timewarp_interp: str = "linear"                     # 'linear' | 'nearest'
    # (h) recorte aleatorio del inicio de la ventana (empezar 0..max s mas tarde) manteniendo el final
    p_crop_start: float = 0.5
    crop_start_max_s: float = 0.5
    # (c) dropout de keypoints: fraccion de puntos (T*2*17) -> NaN + rafagas de 1-3 frames (un keypoint o el
    #     tirador entero) para simular oclusiones/perdidas del tracker
    p_dropout: float = 0.5
    dropout_frac: tuple[float, float] = (0.05, 0.15)
    n_bursts: tuple[int, int] = (1, 3)
    burst_len: tuple[int, int] = (1, 3)
    p_burst_whole_fencer: float = 0.3
    # (d) jitter gaussiano por keypoint, sigma = jitter_torso_frac * longitud del torso del tirador
    p_jitter: float = 0.5
    jitter_torso_frac: float = 0.02
    jitter_kp_weights: str | None = "default"           # 'default' = perfil medido por keypoint; None = uniforme
    # extra: incertidumbre en el anclaje al tocado (sustituye al np.roll con wrap-around de train.py): quita los
    #     ultimos 0..n frames. Desactivado por defecto (la ventana ya tiene 0.3 s tras el tocado).
    p_end_jitter: float = 0.0
    end_jitter_max_frames: int = 2
    # orden de aplicacion (temporal primero, luego geometria, luego ruido)
    order: tuple[str, ...] = field(default=("crop_start", "timewarp", "end_jitter", "flip", "rotate", "camera", "jitter", "dropout"))

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def none() -> "AugmentConfig":
        """Configuracion sin aumentaciones (todas las probabilidades a 0)."""
        return AugmentConfig(p_flip=0, p_camera=0, p_rotate=0, p_timewarp=0, p_crop_start=0, p_dropout=0, p_jitter=0, p_end_jitter=0)


# ----------------------------------------------------------------------------------------------------------------
# primitivas (deterministas: reciben los parametros ya sorteados)
# ----------------------------------------------------------------------------------------------------------------
def flip(poses: np.ndarray, lights: np.ndarray, y: int | None):
    """(f) espejo + intercambio de tiradores + intercambio de luces: la etiqueta se invierte."""
    p, l = F.flip_pair(poses, lights)
    return p, l, (None if y is None else 1 - int(y))


def camera(poses: np.ndarray, zoom: float, dx: float, dy: float, center=(0.5, 0.5)) -> np.ndarray:
    """(a) zoom global sobre `center` + desplazamiento (dx, dy) en fraccion de imagen. NaN se conservan.
    En coordenadas normalizadas un zoom optico isotropo es x' = cx + (x-cx)*z, y' = cy + (y-cy)*z."""
    p = poses.copy()
    p[..., 0] = center[0] + (p[..., 0] - center[0]) * zoom + dx
    p[..., 1] = center[1] + (p[..., 1] - center[1]) * zoom + dy
    return p


def rotate(poses: np.ndarray, deg: float, aspect: float = 16 / 9, center=(0.5, 0.5)) -> np.ndarray:
    """(e) rotacion global de la camara (roll) de `deg` grados alrededor del centro. Se rota en el espacio de
    pixeles (u = (x-cx)*aspect, v = y-cy) para que sea una rotacion rigida real y no una cizalla."""
    th = np.deg2rad(deg); c, s = np.cos(th), np.sin(th)
    p = poses.copy()
    u = (p[..., 0] - center[0]) * aspect; v = p[..., 1] - center[1]
    p[..., 0] = (c * u - s * v) / aspect + center[0]
    p[..., 1] = (s * u + c * v) + center[1]
    return p


def time_warp_index(T: int, speed: float) -> np.ndarray:
    """Tiempos (en frames originales, float) de los T' frames remuestreados con velocidad `speed`, manteniendo el
    ULTIMO frame fijo: tau_k = (T-1) - (T'-1-k)*speed, T' = round((T-1)/speed)+1."""
    T2 = int(round((T - 1) / speed)) + 1
    k = np.arange(T2)
    tau = (T - 1) - (T2 - 1 - k) * speed
    return np.clip(tau, 0, T - 1)


def resample_linear_nan(a: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Interpolacion lineal a lo largo del eje 0 en tiempos fraccionarios `tau`, NaN-aware.
    Validez = la del vecino MAS CERCANO (asi la tasa de keypoints perdidos se conserva y el time-warp no 'cura' ni
    'inventa' huecos); valor = interpolacion lineal si ambos vecinos son validos, si no el vecino valido."""
    T = a.shape[0]
    i0 = np.floor(tau).astype(int); i1 = np.minimum(i0 + 1, T - 1); w = (tau - i0).astype(a.dtype)
    A, B = a[i0], a[i1]
    w = w.reshape((-1,) + (1,) * (a.ndim - 1))
    out = (1 - w) * A + w * B
    okA, okB = np.isfinite(A), np.isfinite(B)
    out = np.where(okA & ~okB, A, out)
    out = np.where(~okA & okB, B, out)
    nearest_ok = np.where(w < 0.5, okA, okB)
    return np.where(nearest_ok, out, np.nan)


def resample_nearest(a: np.ndarray, tau: np.ndarray) -> np.ndarray:
    return a[np.clip(np.rint(tau).astype(int), 0, a.shape[0] - 1)]


def time_warp(poses: np.ndarray, lights: np.ndarray, speed: float, frame_arrays: dict | None = None, interp: str = "linear"):
    """(b) time-warp uniforme (ambos tiradores) manteniendo fijo el ultimo frame. Poses: interpolacion lineal
    NaN-aware (interp='linear'; suaviza ~10-15 % el ruido de alta frecuencia de las velocidades) o vecino mas
    cercano (interp='nearest'; conserva el ruido pero duplica/salta frames enteros). Luces y otros arrays por frame
    (audio, dup...): vecino mas cercano (no se difuminan los bits)."""
    tau = time_warp_index(poses.shape[0], speed)
    p = resample_linear_nan(poses, tau) if interp == "linear" else resample_nearest(poses, tau)
    l = resample_nearest(lights, tau)
    fa = {k: (resample_nearest(v, tau) if v.dtype.kind in "biu" else resample_linear_nan(v, tau)) for k, v in (frame_arrays or {}).items()}
    return p, l, fa, tau


def crop_start(poses, lights, n: int, frame_arrays: dict | None = None):
    """(h) descarta los primeros n frames (el final, con el tocado, se mantiene)."""
    n = int(max(0, min(n, poses.shape[0] - 2)))
    fa = {k: v[n:] for k, v in (frame_arrays or {}).items()}
    return poses[n:], lights[n:], fa


def crop_end(poses, lights, n: int, frame_arrays: dict | None = None):
    """extra: descarta los ultimos n frames (incertidumbre del anclaje al tocado)."""
    n = int(max(0, min(n, poses.shape[0] - 2)))
    if n == 0:
        return poses, lights, dict(frame_arrays or {})
    fa = {k: v[:-n] for k, v in (frame_arrays or {}).items()}
    return poses[:-n], lights[:-n], fa


def torso_length(poses: np.ndarray) -> np.ndarray:
    """(2,) longitud mediana del torso (hombros-caderas) de cada tirador en unidades normalizadas."""
    hip = np.nanmean(poses[:, :, [L_HIP, R_HIP], :2], axis=2); sho = np.nanmean(poses[:, :, [L_SHO, R_SHO], :2], axis=2)
    t = np.linalg.norm(sho - hip, axis=-1)                    # (T, 2)
    med = np.nanmedian(t, axis=0)
    return np.where(np.isfinite(med) & (med > 1e-3), med, 0.1)


# perfil relativo del ruido del detector por keypoint (medido en npz36 con la 2a diferencia temporal, ver scan_jitter.py:
# mediana global 0.027 torso; munecas ~1.5x, codos/nariz ~1.2x, caderas ~0.3x). Indices COCO-17.
KP_NOISE_PROFILE = np.array([1.2, 1.1, 1.1, 1.0, 0.9, 0.9, 0.9, 1.3, 1.2, 1.6, 1.5, 0.3, 0.3, 0.9, 0.9, 1.1, 1.1], np.float32)


def jitter(poses: np.ndarray, torso_frac: float, rng: np.random.Generator, kp_weights="default") -> np.ndarray:
    """(d) ruido gaussiano independiente por keypoint y frame (como el ruido de un detector), sigma proporcional al
    torso de CADA tirador (invariante al zoom) y, opcionalmente, con un perfil por keypoint (kp_weights='default'
    = KP_NOISE_PROFILE medido: las munecas son ~5x mas ruidosas que las caderas; None = igual para todos).
    Solo x, y; los NaN siguen siendo NaN."""
    p = poses.copy()
    sig = torso_frac * torso_length(poses)                    # (2,)
    w = KP_NOISE_PROFILE if isinstance(kp_weights, str) else (np.ones(17, np.float32) if kp_weights is None else np.asarray(kp_weights, np.float32))
    noise = rng.normal(0, 1, p[..., :2].shape) * sig[None, :, None, None] * w[None, None, :, None]
    p[..., :2] = p[..., :2] + noise.astype(p.dtype)
    return p


def dropout(poses: np.ndarray, frac: float, n_bursts: int, burst_len_range: tuple[int, int], p_whole: float,
            rng: np.random.Generator) -> np.ndarray:
    """(c) keypoints -> NaN: (1) una fraccion `frac` de los (T, 2, 17) puntos al azar; (2) `n_bursts` rafagas de
    1-3 frames consecutivos sobre un keypoint (oclusion) o sobre el tirador entero (perdida del tracker)."""
    p = poses.copy(); T = p.shape[0]
    m = rng.random((T, 2, 17)) < frac
    for _ in range(n_bursts):
        s = int(rng.integers(0, 2)); L = int(rng.integers(burst_len_range[0], burst_len_range[1] + 1))
        t0 = int(rng.integers(0, max(1, T - L)))
        if rng.random() < p_whole:
            m[t0:t0 + L, s, :] = True
        else:
            m[t0:t0 + L, s, int(rng.integers(0, 17))] = True
    p[m, :2] = np.nan
    return p


# ----------------------------------------------------------------------------------------------------------------
# pipeline aleatorio
# ----------------------------------------------------------------------------------------------------------------
def augment(poses: np.ndarray, lights: np.ndarray, y: int | None, fps: float, cfg: AugmentConfig,
            rng: np.random.Generator | None = None, aspect: float = 16 / 9, frame_arrays: dict | None = None):
    """Aplica las aumentaciones de `cfg` (cada una con su probabilidad) en el orden cfg.order.
    frame_arrays: dict opcional de arrays por frame (T, ...) (p.ej. audio (T,4)) que se recortan/remuestrean igual
    que las poses para mantener la alineacion temporal. Devuelve (poses, lights, y, info) o, si se pasan
    frame_arrays, (poses, lights, y, info, frame_arrays)."""
    rng = rng or np.random.default_rng()
    p = np.asarray(poses, np.float32).copy(); l = np.asarray(lights, np.float32).copy()
    fa = {k: np.asarray(v) for k, v in (frame_arrays or {}).items()}
    info: dict = {}
    for step in cfg.order:
        if step == "crop_start" and rng.random() < cfg.p_crop_start:
            n = int(rng.integers(0, int(round(cfg.crop_start_max_s * fps)) + 1))
            if n > 0:
                p, l, fa = crop_start(p, l, n, fa); info["crop_start_frames"] = n
        elif step == "timewarp" and rng.random() < cfg.p_timewarp:
            s = float(rng.uniform(*cfg.speed_range))
            p, l, fa, _ = time_warp(p, l, s, fa, cfg.timewarp_interp); info["speed"] = round(s, 4)
        elif step == "end_jitter" and rng.random() < cfg.p_end_jitter:
            n = int(rng.integers(0, cfg.end_jitter_max_frames + 1))
            if n > 0:
                p, l, fa = crop_end(p, l, n, fa); info["end_crop_frames"] = n
        elif step == "flip" and rng.random() < cfg.p_flip:
            p, l, y = flip(p, l, y); info["flip"] = True
        elif step == "rotate" and rng.random() < cfg.p_rotate:
            d = float(rng.uniform(-cfg.rot_max_deg, cfg.rot_max_deg))
            p = rotate(p, d, aspect); info["rot_deg"] = round(d, 3)
        elif step == "camera" and rng.random() < cfg.p_camera:
            z = float(rng.uniform(*cfg.zoom_range)); dx = float(rng.uniform(-cfg.shift_x, cfg.shift_x)); dy = float(rng.uniform(-cfg.shift_y, cfg.shift_y))
            p = camera(p, z, dx, dy); info.update({"zoom": round(z, 4), "dx": round(dx, 4), "dy": round(dy, 4)})
        elif step == "jitter" and rng.random() < cfg.p_jitter:
            p = jitter(p, cfg.jitter_torso_frac, rng, cfg.jitter_kp_weights); info["jitter_torso_frac"] = cfg.jitter_torso_frac
        elif step == "dropout" and rng.random() < cfg.p_dropout:
            fr = float(rng.uniform(*cfg.dropout_frac)); nb = int(rng.integers(cfg.n_bursts[0], cfg.n_bursts[1] + 1))
            p = dropout(p, fr, nb, cfg.burst_len, cfg.p_burst_whole_fencer, rng); info.update({"dropout_frac": round(fr, 4), "n_bursts": nb})
    if frame_arrays is not None:
        return p, l, y, info, fa
    return p, l, y, info


def apply_named(name: str, poses, lights, y, fps, rng: np.random.Generator, cfg: AugmentConfig | None = None, aspect=16 / 9):
    """Aplica UNA aumentacion (con probabilidad 1 y magnitud tipica/aleatoria de cfg). Util para los chequeos."""
    cfg = cfg or AugmentConfig()
    if name == "flip":
        p, l, y = flip(poses, lights, y); return p, l, y, {"flip": True}
    if name == "camera":
        z = float(rng.uniform(*cfg.zoom_range)); dx = float(rng.uniform(-cfg.shift_x, cfg.shift_x)); dy = float(rng.uniform(-cfg.shift_y, cfg.shift_y))
        return camera(poses, z, dx, dy), lights, y, {"zoom": z, "dx": dx, "dy": dy}
    if name == "rotate":
        d = float(rng.uniform(-cfg.rot_max_deg, cfg.rot_max_deg)); return rotate(poses, d, aspect), lights, y, {"rot_deg": d}
    if name == "timewarp":
        s = float(rng.uniform(*cfg.speed_range)); p, l, _, _ = time_warp(poses, lights, s, None, cfg.timewarp_interp); return p, l, y, {"speed": s}
    if name == "crop_start":
        n = int(rng.integers(1, int(round(cfg.crop_start_max_s * fps)) + 1)); p, l, _ = crop_start(poses, lights, n); return p, l, y, {"crop_start_frames": n}
    if name == "jitter":
        return jitter(poses, cfg.jitter_torso_frac, rng, cfg.jitter_kp_weights), lights, y, {"jitter_torso_frac": cfg.jitter_torso_frac}
    if name == "dropout":
        fr = float(rng.uniform(*cfg.dropout_frac)); nb = int(rng.integers(cfg.n_bursts[0], cfg.n_bursts[1] + 1))
        return dropout(poses, fr, nb, cfg.burst_len, cfg.p_burst_whole_fencer, rng), lights, y, {"dropout_frac": fr, "n_bursts": nb}
    if name == "end_jitter":
        n = int(rng.integers(1, cfg.end_jitter_max_frames + 1)); p, l, _ = crop_end(poses, lights, n); return p, l, y, {"end_crop_frames": n}
    if name == "all":
        return augment(poses, lights, y, fps, cfg, rng, aspect)
    raise ValueError(name)


ALL_NAMES = ("flip", "camera", "rotate", "timewarp", "crop_start", "jitter", "dropout", "end_jitter")
