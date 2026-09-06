"""Codificacion 'en bits' del contexto no cinematico por frame: luces del aparato + tiempo relativo a los eventos
+ rasgos de audio. Multidimensional en el tiempo: cada frame lleva el ESTADO instantaneo (bits) y su POSICION
temporal respecto a los eventos (tiempo desde el encendido, tiempo hasta el tocado), de modo que una TCN con campo
receptivo limitado sabe 'a que distancia del tocado' esta sin tener que verlo.

Canales por frame (K = 14):
  0-3   ctx_light_{red_L, green_R, white_L, white_R}   bits 0/1 (rojo = tocado valido izq, verde = valido der,
                                                        blancos = no valido izq/der)
  4-7   ctx_tsince_{...}                                frames desde el ultimo flanco de subida (0->1) de ese canal,
                                                        saturado a sat_s (0.5 s) y escalado a [0,1]; 0 mientras la
                                                        luz esta apagada; una luz ya encendida en t=0 (tocado
                                                        anterior / falso positivo del detector) vale 1 (saturada)
  8     ctx_t_to_touch                                  (t - t_tocado) / sat, recortado a [-1, 1]: negativo antes del
                                                        tocado, 0 en el tocado, positivo despues
  9-12  audio_hf_db, audio_lf_db, audio_flux, audio_ratio  4 floats por frame (audio.frame_features); 0 si no hay
  13    ctx_has_audio                                   bit: el clip tiene pista de audio (solo 2022+)

`t_tocado`: offline se conoce (ventana anclada al tocado: primer encendido de rojo/verde dentro de la ventana o
meta f_touch - f0). En directo: el arbitro decide DESPUES de que se enciendan las luces, y el modelo se ejecuta
entonces sobre los ~2.5 s anteriores: en ese momento t_tocado = instante en que el aparato encendio la luz, que si
se conoce (senal del aparato o deteccion del overlay) -> el canal es utilizable en directo con latencia de ~1 frame.
Lo que NO seria posible es evaluar ANTES de que haya luz (prediccion anticipada): para ese uso hay que entrenar con
el canal enmascarado (mask_t_to_touch=True -> canal a -1 = 'lejos antes del tocado').

Coste en memoria (float16): 14 canales x 2 bytes = 28 B/frame; T = 90 -> 2.5 KB/clip; 25k clips -> 63 MB.
Empaquetado (bits en un nibble uint8, tiempos en uint8/int8, audio float16): ~1.3 KB/clip -> 32 MB. Ver memory_cost().
"""
from __future__ import annotations
import numpy as np

LIGHT_NAMES = ["red_L", "green_R", "white_L", "white_R"]
from .audio import AUDIO_FEAT_NAMES as AUDIO_NAMES, N_AUDIO_FEATS as N_AUDIO   # 7 rasgos por frame (audio.frame_features)


def rising_edges(lights: np.ndarray) -> list[list[int]]:
    """Flancos de subida (0->1) de cada canal dentro de la ventana. Una luz ya encendida en t=0 NO cuenta como
    encendido (es del tocado anterior o un falso positivo del detector; lights.py hace lo mismo)."""
    on = np.asarray(lights) > 0.5
    return [[int(i) for i in (np.flatnonzero(on[1:, c] & ~on[:-1, c]) + 1)] for c in range(on.shape[1])]


def time_since_on(lights: np.ndarray, sat: float) -> np.ndarray:
    """(T, 4) frames transcurridos desde el ultimo flanco de subida de cada canal, saturados a `sat` y escalados a
    [0, 1]; 0 mientras la luz esta apagada; una luz encendida desde t=0 vale 1 (saturada: 'lleva mucho encendida'),
    lo que permite al modelo distinguir una luz nueva (rampa) de una heredada del tocado anterior."""
    on = np.asarray(lights) > 0.5; T = on.shape[0]
    out = np.zeros((T, on.shape[1]), np.float32)
    for c in range(on.shape[1]):
        run = 0.0                                 # frames consecutivos encendida (0 = apagada)
        for t in range(T):
            if not on[t, c]:
                run = 0.0
            elif t == 0:
                run = sat                         # encendida desde antes de la ventana: saturada
            elif on[t - 1, c]:
                run += 1.0
            else:
                run = 1.0                         # flanco de subida en t
            out[t, c] = min(run, sat) / sat
    return out


def touch_index(lights: np.ndarray, fallback: int | None = None) -> int:
    """Frame del tocado dentro de la ventana = el menor de los ULTIMOS flancos de subida de las luces VALIDAS
    (rojo/verde), igual que lights.analyze (f_touch = min(last onsets)); si no hay, el de las blancas; si tampoco,
    `fallback` (o el ultimo frame)."""
    edges = rising_edges(lights)
    valid = [e[-1] for e in edges[:2] if e]
    if valid:
        return min(valid)
    white = [e[-1] for e in edges[2:] if e]
    if white:
        return min(white)
    return int(fallback if fallback is not None else lights.shape[0] - 1)


def encode_context(lights: np.ndarray, audio_feats: np.ndarray | None, fps: float, sat_s: float = 0.5,
                   t_touch: int | None = None, mask_t_to_touch: bool = False, dtype=np.float32):
    """Devuelve (C (T, 14), names, bounded) donde bounded[k]=True si el canal ya esta acotado (no se normaliza)."""
    L = np.asarray(lights, np.float32); T = L.shape[0]
    sat = max(1.0, sat_s * fps)
    t = np.arange(T, dtype=np.float32)
    bits = (L > 0.5).astype(dtype)
    tsince = time_since_on(L, sat).astype(dtype)
    tt = touch_index(L, fallback=t_touch) if t_touch is None else int(t_touch)
    t_to = np.clip((t - tt) / sat, -1, 1).astype(dtype)[:, None]
    if mask_t_to_touch:
        t_to[:] = -1.0
    n_audio = N_AUDIO if audio_feats is None else int(np.asarray(audio_feats).shape[1])
    if audio_feats is None:
        A = np.zeros((T, n_audio), dtype); has = np.zeros((T, 1), dtype)
    else:
        A = np.asarray(audio_feats, dtype); assert A.shape[0] == T, (A.shape, T)
        A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0); has = np.ones((T, 1), dtype)
    C = np.concatenate([bits, tsince, t_to, A, has], axis=1).astype(dtype)
    audio_names = AUDIO_NAMES if n_audio == len(AUDIO_NAMES) else [f"audio_{k}" for k in range(n_audio)]
    names = [f"ctx_light_{n}" for n in LIGHT_NAMES] + [f"ctx_tsince_{n}" for n in LIGHT_NAMES] + ["ctx_t_to_touch"] + audio_names + ["ctx_has_audio"]
    bounded = [n.startswith("ctx_") for n in names]
    return C, names, bounded


# -------------------------------------------------------------------------------------------- almacenamiento
def pack_light_bits(lights: np.ndarray) -> np.ndarray:
    """(T,4) 0/1 -> (T,) uint8 con los 4 bits en el nibble bajo (b0 = rojo_L ... b3 = blanco_R)."""
    b = (np.asarray(lights) > 0.5).astype(np.uint8)
    return (b[:, 0] | (b[:, 1] << 1) | (b[:, 2] << 2) | (b[:, 3] << 3)).astype(np.uint8)


def unpack_light_bits(packed: np.ndarray) -> np.ndarray:
    p = np.asarray(packed, np.uint8)
    return np.stack([(p >> k) & 1 for k in range(4)], axis=1).astype(np.float32)


def memory_cost(T: int = 90, n_clips: int = 25_000) -> dict:
    """Estimación de payload, no RSS/end-to-end: contexto f16 y un esquema compacto hipotético.
    El compacto cuenta bits de luces, cuatro tiempos, t_to y N_AUDIO floats; no implementa un codec.
    has_audio se considera metadato por clip, fuera del payload temporal estimado."""
    k = 9 + N_AUDIO + 1
    f16 = T * k * 2
    packed = T * (1 + 4 + 1 + N_AUDIO * 2)    # nibble luces + 4 tsince + t_to + N_AUDIO valores float16
    feats50 = T * 50 * 2                       # rasgos cinematicos float16 (21*2 + 4 inter + 4 luces)
    poses = T * 2 * 17 * 3 * 2                 # poses crudas float16
    return {"T": T, "n_clips": n_clips, "context_float16_per_clip_B": f16, "context_float16_total_MB": round(f16 * n_clips / 2**20, 1),
            "context_packed_per_clip_B": packed, "context_packed_total_MB": round(packed * n_clips / 2**20, 1),
            "features_float16_per_clip_B": feats50, "features_float16_total_MB": round(feats50 * n_clips / 2**20, 1),
            "poses_float16_per_clip_B": poses, "poses_float16_total_MB": round(poses * n_clips / 2**20, 1)}
