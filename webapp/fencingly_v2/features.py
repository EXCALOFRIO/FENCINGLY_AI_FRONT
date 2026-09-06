"""Rasgos cinematicos por frame a partir de poses (T, 2, 17, 3) normalizadas + canales de luces (T, 4).

Diseno:
  * body-centric: cada tirador en coordenadas relativas a su cadera y escaladas por su torso (invariante a zoom
    y posicion en la imagen), MAS su posicion absoluta en pista y la distancia entre tiradores (que si importan).
  * vista canonica: el tirador de la DERECHA se refleja (x -> -x) para que ambos 'miren' hacia +x; asi el mismo
    bloque de rasgos significa lo mismo para los dos y el modelo aprende el doble de rapido.
  * velocidades (diferencias finitas) de cadera, muneca armada y pie delantero; extension del brazo armado.
  * evento de contacto de hoja aproximado: pico simultaneo de aceleracion de las dos munecas.
  * simetria: flip() invierte la secuencia (intercambia tiradores, refleja, intercambia luces) y la etiqueta.
Salida: X (T, F) float32 con NaN -> 0 y mascara de validez.
"""
from __future__ import annotations
import warnings
import numpy as np

ASPECT_DEFAULT = 16.0 / 9.0     # todos los clips de retransmision son 16:9 (1280x720, 1920x1080, 854x480); se sobreescribe con meta.size

warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="All-NaN slice encountered")

NOSE, L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI, L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
FEATURE_NAMES: list[str] = []
MIN_KEYPOINT_CONFIDENCE = 0.3
KEYPOINT_FLIP = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15)
FENCER_NAMES = ("hip_x_abs", "hip_y_abs", "torso_scale", "hip_vx", "hip_vy", "arm_ext", "arm_ext_v", "wrist_x", "wrist_y",
                "wrist_vx", "wrist_vy", "wrist_speed", "wrist_acc", "forearm_ang", "front_ank_x", "back_ank_x", "stance_width",
                "front_ank_vx", "knee_front_y", "head_y", "lean", "hand_motion", "knee_front_ang", "hip_height",
                "pressing", "pressed", "closing_share", "t_since_opp_adv")
PAIR_NAMES = [f"{side}_{name}" for side in ("L", "R") for name in FENCER_NAMES] + [
    "dist", "dist_v", "min_wrist_dist", "contact_proxy", "contact_peak", "light_red_L", "light_green_R", "light_white_L", "light_white_R"]


def keypoint_mask(poses):
    p = np.asarray(poses)
    if p.shape[-1] != 3:
        raise ValueError("poses requieren x,y,conf")
    return np.isfinite(p).all(-1) & (p[..., 2] >= MIN_KEYPOINT_CONFIDENCE) & (p[..., 2] <= 1)


def sanitize_poses(poses):
    p = np.asarray(poses, np.float32).copy()
    valid = keypoint_mask(p)
    p[..., :2] = np.where(valid[..., None], p[..., :2], np.nan)
    p[..., 2] = np.where(valid, p[..., 2], 0.)
    return p


def safe_derivative(values, fps):
    x = np.asarray(values, np.float32)
    out = np.full_like(x, np.nan)
    if len(x) > 1:
        valid = np.isfinite(x[1:]) & np.isfinite(x[:-1])
        out[1:] = np.where(valid, (x[1:] - x[:-1]) * float(fps), np.nan)
    return out


def temporal_slices(supported, segment_id, derivative_valid):
    supported = np.asarray(supported, bool)
    segment_id = np.asarray(segment_id)
    derivative_valid = np.asarray(derivative_valid, bool)
    if segment_id.shape != supported.shape or derivative_valid.shape != supported.shape or supported.ndim != 1:
        raise ValueError("mascaras temporales no alineadas")
    boundaries = ((segment_id[1:] != segment_id[:-1]) | ~derivative_valid[1:] | ~supported[1:] | ~supported[:-1])
    edges = [0] + (np.flatnonzero(boundaries) + 1).tolist() + [len(supported)]
    return [(a, b) for a, b in zip(edges, edges[1:]) if b > a]


def _nanfill_interp(a: np.ndarray) -> np.ndarray:
    """Compatibilidad de nombre: conserva NaN, sin inventar mediciones sobre huecos. La imputacion final requiere mascara."""
    return np.asarray(a).copy()


def _rolling_std(a: np.ndarray, k: int) -> np.ndarray:
    """Desviacion tipica movil (ventana k, centrada) de la norma de un vector (T, d) -> (T,)."""
    T = a.shape[0]; k = max(1, k | 1); pad = k // 2
    ap = np.pad(a, ((pad, pad), (0, 0)), mode="edge")
    out = np.empty(T, np.float32)
    for t in range(T):
        w = ap[t:t + k]
        out[t] = float(np.sqrt(np.mean(np.var(w, axis=0)))) if np.isfinite(w).all() else np.nan
    return out


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angulo en b (grados) del triangulo a-b-c, por frame; 180 = recto."""
    v1, v2 = a - b, c - b
    cosang = np.sum(v1 * v2, axis=1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-6)
    return np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))


def _rolling_sum(a: np.ndarray, k: int) -> np.ndarray:
    """Suma movil causal (ventana k hacia atras)."""
    c = np.cumsum(np.insert(np.nan_to_num(a, nan=0.0), 0, 0.0))
    idx = np.arange(len(a)) + 1
    total = c[idx] - c[np.maximum(idx - k, 0)]
    missing = np.cumsum(np.r_[0, ~np.isfinite(a)])
    return np.where(missing[idx] == missing[np.maximum(idx - k, 0)], total, np.nan)


def _first_sustained(cond: np.ndarray, min_len: int) -> int | None:
    """Primer frame en que `cond` es True durante >= min_len frames seguidos."""
    run = 0
    for t, c in enumerate(cond):
        run = run + 1 if c else 0
        if run >= min_len:
            return t - min_len + 1
    return None


def _choose_forward(P: np.ndarray, idx_l: int, idx_r: int, smooth: int = 7) -> np.ndarray:
    """(T,) True si la extremidad 'derecha' (indice COCO idx_r) es la MAS ADELANTADA hacia +x en cada frame.
    Decision por geometria, suavizada con mediana temporal (evita parpadeo cuando ambas estan casi a la misma x) y
    tolerante a NaN: si solo una es visible, se usa la visible; si ninguna, se mantiene la ultima decision."""
    T = P.shape[0]
    xl, xr = P[:, idx_l, 0], P[:, idx_r, 0]
    d = xr - xl
    ok = np.isfinite(d)
    if ok.sum() == 0:
        return np.ones(T, bool)
    d_f = _nanfill_interp(d[:, None])[:, 0]
    k = max(1, smooth | 1); pad = k // 2
    dp = np.pad(d_f, pad, mode="edge")
    d_s = np.array([np.nanmedian(dp[t:t + k]) if np.isfinite(dp[t:t + k]).any() else np.nan for t in range(T)])
    use_r = d_s >= 0
    only_r = np.isfinite(xr) & ~np.isfinite(xl); only_l = np.isfinite(xl) & ~np.isfinite(xr)
    use_r[only_r] = True; use_r[only_l] = False
    return use_r


def fencer_features(P: np.ndarray, facing: int, fps: float, aspect: float = ASPECT_DEFAULT) -> tuple[np.ndarray, list[str]]:
    """P: (T, 17, 2) coords normalizadas [0,1] de UN tirador. facing=+1 si mira a +x (izq), -1 si mira a -x (der)."""
    T = P.shape[0]
    P = sanitize_poses(P)[..., :2] if P.shape[-1] == 3 else P.copy()
    if facing < 0:
        P[..., 0] = 1.0 - P[..., 0]          # vista canonica: siempre 'mirando' hacia +x
    hip = np.mean(P[:, [L_HIP, R_HIP]], axis=1)             # (T, 2) en fracciones de imagen (para posicion/velocidad de pista)
    # Geometria corporal en coordenadas ISOTROPICAS (x * W/H): con fracciones por eje en 16:9 un brazo horizontal medía ~1.8x
    # menos que uno vertical y 'levantar el brazo' subia arm_ext mas que extenderlo (hallazgo agents/arm_v3).
    P_iso = P.copy(); P_iso[..., 0] *= aspect
    hip_iso = np.mean(P_iso[:, [L_HIP, R_HIP]], axis=1); sho_iso = np.mean(P_iso[:, [L_SHO, R_SHO]], axis=1)
    torso = np.linalg.norm(sho_iso - hip_iso, axis=1)          # escala (torsos isotropicos)
    torso = np.where(np.isfinite(torso) & (torso > 1e-3), torso, np.nan)
    scale = np.nanmedian(torso) if np.isfinite(torso).any() else 0.1
    rel = (P_iso - hip_iso[:, None, :]) / scale                # (T, 17, 2) body-centric, isotropico
    # Mano armada y pie delantero elegidos POR FRAME y por GEOMETRIA (la extremidad mas adelantada hacia el rival),
    # no por la etiqueta izq/der de la pose: en perfil YOLO asigna izq/der con un 'prior frontal' y las etiquetas se
    # intercambian entre frames (medido: mano dominante por etiqueta = azar). Con la eleccion por indice fijo, en esos
    # frames arm_ext/wrist_* describian el brazo TRASERO. Decision suavizada (mediana 7 frames) para evitar parpadeo.
    use_r_arm = _choose_forward(P, L_WRI, R_WRI)
    use_r_leg = _choose_forward(P, L_ANK, R_ANK)
    def pick(a_l, a_r, use_r):
        return np.where(use_r[:, None], rel[:, a_r], rel[:, a_l])
    W_a, E_a, S_a = pick(L_WRI, R_WRI, use_r_arm), pick(L_ELB, R_ELB, use_r_arm), pick(L_SHO, R_SHO, use_r_arm)
    arms_known = np.isfinite(P[:, [L_WRI, R_WRI]]).all(axis=(1, 2))
    W_a = np.where(arms_known[:, None], W_a, np.nan)
    A_f, A_b = pick(L_ANK, R_ANK, use_r_leg), pick(R_ANK, L_ANK, use_r_leg)
    feet_known = np.isfinite(P[:, [L_ANK, R_ANK]]).all(axis=(1, 2))
    A_f = np.where(feet_known[:, None], A_f, np.nan); A_b = np.where(feet_known[:, None], A_b, np.nan)
    dt = 1.0 / fps
    def vel(x):  # derivada temporal con NaN-safe
        v = safe_derivative(x, fps)
        return v
    feats = {
        "hip_x_abs": P[:, L_HIP, 0] * 0 + hip[:, 0],            # posicion absoluta en pista (ya canonica)
        "hip_y_abs": hip[:, 1],
        "torso_scale": torso / scale,
        "hip_vx": vel(hip[:, :1])[:, 0], "hip_vy": vel(hip[:, 1:2])[:, 0],
        "arm_ext": np.linalg.norm(W_a - S_a, axis=1),                                   # extension brazo armado
        "arm_ext_v": vel(np.linalg.norm(W_a - S_a, axis=1)[:, None])[:, 0],
        "wrist_x": W_a[:, 0], "wrist_y": W_a[:, 1],
        "wrist_vx": vel(W_a[:, :1])[:, 0], "wrist_vy": vel(W_a[:, 1:2])[:, 0],
        "wrist_speed": np.linalg.norm(vel(W_a), axis=1),
        "wrist_acc": np.linalg.norm(vel(vel(W_a)), axis=1),        # para 'contacto de hoja'
        "forearm_ang": np.arctan2(W_a[:, 1] - E_a[:, 1], W_a[:, 0] - E_a[:, 0]),
        "front_ank_x": A_f[:, 0], "back_ank_x": A_b[:, 0],
        "stance_width": A_f[:, 0] - A_b[:, 0],
        "front_ank_vx": vel(A_f[:, :1])[:, 0],
        "knee_front_y": np.where(feet_known, pick(L_KNE, R_KNE, use_r_leg)[:, 1], np.nan),
        "head_y": rel[:, NOSE, 1],
        "lean": rel[:, NOSE, 0] - 0.0,                                                    # inclinacion del tronco
        "hand_motion": _rolling_std(_nanfill_interp(W_a), max(3, int(round(0.33 * fps)))),   # 'nerviosismo' de la mano (armwork)
        "knee_front_ang": _angle(pick(L_HIP, R_HIP, use_r_leg), pick(L_KNE, R_KNE, use_r_leg), A_f),   # flexion rodilla delantera (footwork)
        "hip_height": (A_f[:, 1] + A_b[:, 1]) / 2.0,                                       # altura de cadera sobre tobillos (profundidad de guardia / fondo)
    }
    names = list(feats.keys())
    X = np.stack([np.asarray(feats[k], np.float32) for k in names], axis=1)
    return X, names


def _pair_features_segment(poses: np.ndarray, lights: np.ndarray, fps: float, aspect: float = ASPECT_DEFAULT) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """poses (T, 2, 17, 3) normalizadas (NaN si falta), lights (T, 4). Devuelve X (T, F), mask (T,), nombres."""
    T = poses.shape[0]
    XL, names = fencer_features(poses[:, 0, :, :2], +1, fps, aspect)
    XR, _ = fencer_features(poses[:, 1, :, :2], -1, fps, aspect)
    hipL = np.mean(poses[:, 0, [L_HIP, R_HIP], :2], axis=1); hipR = np.mean(poses[:, 1, [L_HIP, R_HIP], :2], axis=1)
    dist = hipR[:, 0] - hipL[:, 0]                                    # distancia entre tiradores (fraccion de imagen)
    wL = poses[:, 0, [L_WRI, R_WRI], :2] * np.array([aspect, 1.0], np.float32); wR = poses[:, 1, [L_WRI, R_WRI], :2] * np.array([aspect, 1.0], np.float32)
    # distancia minima entre munecas de ambos (proxy de contacto / distancia de hoja)
    distances = np.linalg.norm(wL[:, :, None, :] - wR[:, None, :, :], axis=-1).reshape(T, -1)
    dw = np.min(np.where(np.isfinite(distances), distances, np.inf), axis=1)
    dw = np.where(np.isfinite(wL).all(axis=(1, 2)) & np.isfinite(wR).all(axis=(1, 2)), dw, np.nan)
    dist_v = safe_derivative(dist[:, None], fps)[:, 0]
    # evento 'contacto': ambas munecas aceleran a la vez
    accL = XL[:, names.index("wrist_acc")]; accR = XR[:, names.index("wrist_acc")]
    contact = np.sqrt(np.clip(accL, 0, None) * np.clip(accR, 0, None))
    # pico de contacto binario (robusto por clip: mediana + 3 MAD), para 'accion sobre el hierro'
    med = np.nanmedian(contact) if np.isfinite(contact).any() else np.nan
    mad = np.nanmedian(np.abs(contact - med)) + 1e-6 if np.isfinite(contact).any() else np.nan
    contact_peak = np.where(np.isfinite(contact), (contact > med + 3.0 * mad).astype(np.float32), np.nan)
    # PRESION y control de la distancia (hallazgos de discover / distance_control: con 2 luces puntua el que avanza y cierra;
    # con 1 luz el presionado): velocidades de cadera en vista canonica (+ hacia el rival) de cada tirador
    vL = XL[:, names.index("hip_vx")]; vR = XR[:, names.index("hip_vx")]
    thr = 0.06                                                        # fraccion de imagen / s (umbral de avance de rules_fie)
    known_v = np.isfinite(vL) & np.isfinite(vR)
    press_L = np.where(known_v, ((vL > thr) & (vR < -thr)).astype(np.float32), np.nan)
    press_R = np.where(known_v, ((vR > thr) & (vL < -thr)).astype(np.float32), np.nan)
    k = max(3, int(round(0.5 * fps)))
    closeL, closeR = _rolling_sum(np.clip(vL, 0, None), k), _rolling_sum(np.clip(vR, 0, None), k)
    share_L = closeL / (closeL + closeR + 1e-6); share_R = closeR / (closeL + closeR + 1e-6)
    n_sus = max(2, int(round(0.2 * fps))); t_ax = np.arange(T) / fps
    fL, fR = _first_sustained(vL > thr, n_sus), _first_sustained(vR > thr, n_sus)
    since_opp_L = np.where(np.arange(T) >= fR, t_ax - (fR / fps), 0.0) if fR is not None else np.zeros(T)   # L: tiempo desde el primer avance de R
    since_opp_R = np.where(np.arange(T) >= fL, t_ax - (fL / fps), 0.0) if fL is not None else np.zeros(T)
    history_known = np.r_[False, np.logical_and.accumulate(known_v[1:])]
    since_opp_L = np.where(history_known, since_opp_L, np.nan); since_opp_R = np.where(history_known, since_opp_R, np.nan)
    XL = np.concatenate([XL, np.stack([press_L, press_R, share_L, since_opp_L], axis=1).astype(np.float32)], axis=1)
    XR = np.concatenate([XR, np.stack([press_R, press_L, share_R, since_opp_R], axis=1).astype(np.float32)], axis=1)
    names = names + ["pressing", "pressed", "closing_share", "t_since_opp_adv"]
    inter = np.stack([dist, dist_v, dw, contact, contact_peak], axis=1).astype(np.float32)
    inter_names = ["dist", "dist_v", "min_wrist_dist", "contact_proxy", "contact_peak"]
    valid = keypoint_mask(poses)[:, :, [L_SHO, R_SHO, L_HIP, R_HIP]].all(axis=(1, 2))
    X = np.concatenate([XL, XR, inter, lights.astype(np.float32)], axis=1)
    all_names = [f"L_{n}" for n in names] + [f"R_{n}" for n in names] + inter_names + ["light_red_L", "light_green_R", "light_white_L", "light_white_R"]
    X = _nanfill_interp(X)
    return X.astype(np.float32), valid, all_names


def pair_features_masked(poses, lights, fps, aspect=ASPECT_DEFAULT, *, supported=None, segment_id=None,
                         derivative_valid=None, pose_observed=None, pose_supported=None, joint_supported=None):
    p = sanitize_poses(poses)
    T = len(p)
    if p.shape != (T, 2, 17, 3) or np.shape(lights) != (T, 4):
        raise ValueError("formas de poses/luces invalidas")
    supported = np.ones(T, bool) if supported is None else np.asarray(supported, bool)
    segment_id = np.zeros(T, np.int32) if segment_id is None else np.asarray(segment_id)
    derivative_valid = np.ones(T, bool) if derivative_valid is None else np.asarray(derivative_valid, bool)
    observed = np.ones((T, 2), bool) if pose_observed is None else np.asarray(pose_observed, bool)
    usable = observed if pose_supported is None else np.asarray(pose_supported, bool)
    if supported.shape != (T,) or observed.shape != (T, 2) or usable.shape != (T, 2):
        raise ValueError("mascaras de observacion/soporte no alineadas")
    if joint_supported is not None:
        joints = np.asarray(joint_supported, bool)
        if joints.shape != (T, 2, 17):
            raise ValueError("mascara articular de soporte no alineada")
        p[..., :2] = np.where(joints[..., None], p[..., :2], np.nan)
        p[..., 2] = np.where(joints, p[..., 2], 0.)
    if not np.isfinite(fps) or fps <= 0 or not np.isfinite(aspect) or aspect <= 0:
        raise ValueError("fps/aspect invalidos")
    core = keypoint_mask(p)[:, :, [L_SHO, R_SHO, L_HIP, R_HIP]].all(axis=2)
    delta = np.mean(p[:, :, [L_SHO, R_SHO], :2], axis=2) - np.mean(p[:, :, [L_HIP, R_HIP], :2], axis=2)
    torso = np.linalg.norm(delta * np.array([aspect, 1.0]), axis=-1)
    core &= np.isfinite(torso) & (torso > 1e-3)
    valid = supported & (core & usable).all(axis=1)
    p[~valid, :, :, :2] = np.nan; p[~valid, :, :, 2] = 0
    X = np.zeros((T, len(PAIR_NAMES)), np.float32)
    mask = np.zeros_like(X, bool)
    for a, b in temporal_slices(supported, segment_id, derivative_valid):
        if not valid[a:b].any():
            continue
        values, _, names = _pair_features_segment(p[a:b], np.asarray(lights)[a:b], fps, aspect)
        if names != PAIR_NAMES:
            raise ValueError("layout de features no coincide con la version declarada")
        known = np.isfinite(values) & valid[a:b, None]
        X[a:b] = np.where(known, values, 0.)
        mask[a:b] = known
    return X, valid, list(PAIR_NAMES), mask


def pair_features(poses: np.ndarray, lights: np.ndarray, fps: float, aspect: float = ASPECT_DEFAULT, **kwargs):
    X, valid, names, _ = pair_features_masked(poses, lights, fps, aspect, **kwargs)
    return X, valid, names


def flip_pair(poses: np.ndarray, lights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Aumentacion por simetria: espejo horizontal + intercambio de tiradores + intercambio de luces L<->R."""
    p = poses[:, ::-1].copy()
    p[..., 0] = 1.0 - p[..., 0]
    # tras el espejo, izquierda/derecha del cuerpo (keypoints pares) tambien se intercambian
    swap = KEYPOINT_FLIP
    p = p[:, :, swap]
    l = lights[:, [1, 0, 3, 2]].copy()
    return p, l


def summarize(X: np.ndarray, names: list[str]) -> dict:
    """Resumen rapido por clip (para analitica): quien inicia, extension maxima, velocidad de avance, contacto."""
    idx = {n: i for i, n in enumerate(names)}
    T = X.shape[0]
    def first_forward(side):
        v = X[:, idx[f"{side}_hip_vx"]]
        adv = np.where(v > 0.35)[0]      # avance neto claro (unidades: fraccion de imagen / s)
        return int(adv[0]) if len(adv) else None
    return {"first_advance_frame": {"L": first_forward("L"), "R": first_forward("R")},
            "max_arm_ext": {"L": float(X[:, idx["L_arm_ext"]].max()), "R": float(X[:, idx["R_arm_ext"]].max())},
            "mean_dist": float(X[:, idx["dist"]].mean()), "min_dist": float(X[:, idx["dist"]].min()),
            "contact_peaks": int((X[:, idx["contact_proxy"]] > np.percentile(X[:, idx["contact_proxy"]], 97)).sum())}
