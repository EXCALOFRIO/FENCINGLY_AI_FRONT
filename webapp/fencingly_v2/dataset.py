"""Construccion del dataset y preparacion de muestras para el modelo.

Por clip (process_clip):  luces -> ventana [max(allez, t_touch-4.0 s), t_touch+0.3 s] -> poses (YOLO + tracker + seleccion) ->
                          paneo de camara -> frames duplicados (bloqueo de fase) -> audio (si hay) -> NPZ (~30 KB).
Por muestra (to_features): limpiar (paneo, duplicados) -> eje temporal y máscaras de soporte -> remuestreo a
                          30 fps uniformes con el tocado fijo -> [aumentacion a nivel de pose] -> rasgos body-centric ->
                          contexto (luces en bits + tiempos + audio) -> X (T, F).

El remuestreo usa timestamps explícitos o segundos del contenedor y ancla el evento declarado. Una cadencia fuente
estimada o un patrón de duplicados no demuestra que todos los clips procedan de 25 fps. Los huecos y cortes no se
comprimen ni se convierten en observaciones. Se distinguen detecciones originales, interpolaciones cortas respaldadas
y celdas sin soporte; los porcentajes de cobertura no son precisión de detección.
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
from . import lights as L, pose as P, features as F, video as V, audio as AU, dupdetect as DD
from .context import encode_context
from . import sample_time as ST, pipeline as PL, lights_generic as LG

TARGET_FPS = ST.TARGET_FPS
N_LIGHT_COLS = 4


# ----------------------------------------------------------------------------------------------- construccion
def process_clip(path: str | Path, extractor, out_dir: str | Path, pre_s=L.PRE_S, post_s=L.POST_S, overwrite=False,
                 wav_dir: str | Path | None = None, use_clock: bool = True) -> dict:
    """Pipeline por clip. Devuelve la fila de metadatos (dict); guarda <clip_id>.npz."""
    path = Path(path); out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    clip_id = path.stem
    npz = out_dir / f"{clip_id}.npz"
    row = {"clip_id": clip_id, "status": "ok"}
    config = PL.pipeline_config(pre_s, post_s, use_clock)
    if npz.is_file() and not overwrite:
        return PL.cached_row(npz, config)
    t0 = time.time()
    lr = LG.analyze_any(path, clock=True)
    if lr.get("f_touch") is None:
        row.update({"status": "no_lights", "error": lr.get("error") or lr.get("fie_error"),
                    "light_flags": lr.get("quality_flags")}); return row
    row["light_flags"] = lr.get("quality_flags")
    f0, f1 = L.window(lr, pre_s, post_s, use_clock=use_clock)
    f1_requested = f1
    out = P.extract_clip(extractor, path, f0, f1)
    if "error" in out["meta"]:
        row.update({"status": "pose_fail", "error": out["meta"]["error"]}); return row
    frames = out["_frames"]
    n = PL.validate_output(out, frames)
    if not n:
        row.update({"status": "pose_fail", "error": "empty decoded window"}); return row
    f1 = f0 + n
    ch, observed, channel_source = PL.light_channels(lr, f0, f1)
    pan = PL.estimate_pan_segmented(frames, out["meta"].get("cuts")) / lr["size"][0]                   # paneo en fraccion de anchura (x_pista = x + pan)
    dup, ddiag = DD.duplicate_frames_v2(frames)                    # duplicados con bloqueo de fase
    audio = None
    if wav_dir is not None:
        try:
            audio = AU.clip_audio_features(path, wav_dir, lr["fps"], f0, f1)
        except Exception:
            audio = None
    if audio is not None and len(audio) != n:
        raise ValueError("audio length does not match decoded frames")
    row.update(PL.temporal_metadata(lr, f0, f1, out, config, f1_requested))
    row["light_channels_source"] = channel_source
    row.update({"f0": f0, "f1": f1, "fps": lr["fps"], "n_frames_clip": lr["n_frames"], "size": lr["size"],
                "pan_px_range": [round(float(pan.min() * lr["size"][0])), round(float(pan.max() * lr["size"][0]))],
                "dup_rate": round(float(dup.mean()), 3), "dup_mode": ddiag.get("mode"), "dup_period": ddiag.get("period"),
                "src_fps": round(lr["fps"] * ddiag["src_ratio"], 2) if ddiag.get("mode") == "regular" else None,
                "t_touch_s": lr["t_touch_s"], "n_valid_lights": lr["n_valid_lights"], "dt_ms": lr["dt_ms_green_minus_red"],
                "first_light": lr["first_light"], "clock_running_s": lr.get("clock_running_s"),
                "touch_lights": lr["touch_lights"], "coverage_L": out["meta"]["coverage"][0], "coverage_R": out["meta"]["coverage"][1],
                "source_counts": out["meta"].get("source_counts"), "has_audio": audio is not None,
                "seconds": round(time.time() - t0, 1)})
    arrays = dict(poses=out["poses"].astype(np.float16), boxes=out["boxes"].astype(np.float16), source=out["source"],
                  lights=ch.astype(np.uint8), pan=pan.astype(np.float32), dup=dup, light_observed=observed,
                  time_s=(f0 + np.arange(n, dtype=np.float64)) / lr["fps"], meta_json=json.dumps(row, ensure_ascii=False))
    if audio is not None:
        arrays["audio"] = audio.astype(np.float16)
    if not PL.save_npz(npz, arrays, overwrite=overwrite):
        return PL.cached_row(npz, config)
    return row


def build(paths, extractor, out_dir, manifest: pd.DataFrame | None = None, log_every: int = 10, wav_dir=None,
          progress: bool = True) -> pd.DataFrame:
    """Procesa una lista de clips (reanudable: los npz existentes se saltan). Devuelve/actualiza index.csv."""
    rows = []
    it = paths
    if progress:
        try:
            from tqdm.auto import tqdm
            it = tqdm(paths, desc="clips", unit="clip")
        except Exception:
            pass
    for i, p in enumerate(it):
        try:
            rows.append(process_clip(p, extractor, out_dir, wav_dir=wav_dir))
        except Exception as e:
            rows.append({"clip_id": Path(p).stem, "status": "error", "error": repr(e)})
        if log_every and not progress and (i + 1) % log_every == 0:
            print(f"[{i + 1}/{len(paths)}] ok={sum(r['status'] in ('ok', 'cached') for r in rows)}")
    df = pd.DataFrame(rows)
    if manifest is not None:
        df = df.merge(manifest, on="clip_id", how="left")
    df.to_csv(Path(out_dir) / "index.csv", index=False)
    return df


# ----------------------------------------------------------------------------------------------- carga
def load_sample(npz_path: str | Path) -> dict:
    with np.load(npz_path, allow_pickle=False) as d:
        meta = json.loads(d["meta_json"].item())
        T = len(d["lights"])
        sample = {"poses": d["poses"].astype(np.float32), "boxes": d["boxes"].astype(np.float32), "source": d["source"],
                  "lights": d["lights"].astype(np.float32),
                  "pan": (d["pan"] if "pan" in d.files else np.zeros(T, np.float32)),
                  "dup": (d["dup"] if "dup" in d.files else np.zeros(T, bool)),
                  "audio": (d["audio"].astype(np.float32) if "audio" in d.files else None), "meta": meta}
        for key in ("time_s", "light_observed"):
            if key in d.files:
                sample[key] = d[key]
    return sample


# ----------------------------------------------------------------------------------------------- preparacion
def _resample_to_grid(a: np.ndarray, t_src: np.ndarray, t_dst: np.ndarray, kind: str = "linear",
                      max_gap_s: float = ST.MAX_INTERP_GAP_S, segments=None) -> np.ndarray:
    """Remuestrea a lo largo del eje 0 desde tiempos irregulares t_src a t_dst. 'linear' NaN-aware (validez por el
    vecino mas cercano, como augment.resample_linear_nan); 'nearest' para bits/enteros."""
    a = np.asarray(a)
    t_src, t_dst = np.asarray(t_src, np.float64), np.asarray(t_dst, np.float64)
    if t_src.shape != (len(a),) or not np.isfinite(t_src).all() or np.any(np.diff(t_src) <= 0):
        raise ValueError("source timestamps must be finite, strictly increasing and match the array")
    if t_dst.ndim != 1 or not np.isfinite(t_dst).all():
        raise ValueError("destination timestamps must be finite and one-dimensional")
    if kind not in ("linear", "nearest"):
        raise ValueError("kind must be linear or nearest")
    if not len(a):
        return np.full((len(t_dst),) + a.shape[1:], np.nan, np.float32)
    i0, i1, near, exact, inside = ST._brackets(t_src, t_dst)
    gap = t_src[i1] - t_src[i0]
    supported = inside & (exact | (gap <= max_gap_s + 1e-9))
    if segments is not None:
        segments = np.asarray(segments)
        if segments.shape != (len(a),):
            raise ValueError("segments length does not match the array")
        supported &= segments[i0] == segments[i1]
    if kind == "nearest" or len(a) == 1:
        out = a[near].astype(np.float32, copy=True)
    else:
        w = ((t_dst - t_src[i0]) / np.maximum(gap, 1e-9)).astype(np.float32)
        w = np.clip(w, 0, 1).reshape((-1,) + (1,) * (a.ndim - 1))
        out = ((1 - w) * a[i0] + w * a[i1]).astype(np.float32)
        out[exact] = a[near[exact]]
    out[~supported] = np.nan
    return out


def prepare(sample: dict, target_fps: float = TARGET_FPS) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, float]:
    """Prepara poses sobre el eje de sample_time, conservando duración, cortes y huecos no soportados.
    Luces y audio no pierden muestras por duplicados de pose. El evento declarado ancla la rejilla, no su final.
    Devuelve poses (T',2,17,3), lights (T',4), audio (T',k) o None, fps; prepare_sample añade procedencia."""
    poses = F.sanitize_poses(sample["poses"])
    lights = np.asarray(sample["lights"], np.float32)
    pan, audio = sample.get("pan"), sample.get("audio")
    if sample.get("prepared"):      # muestra del Store: ya limpia y a 30 fps
        pan = None
    plan = ST._time_plan(sample, target_fps)
    T = poses.shape[0]
    if poses.shape != (T, 2, 17, 3) or lights.shape != (T, 4):
        raise ValueError("poses/lights must have shapes (T, 2, 17, 3) and (T, 4)")
    if pan is not None:
        pan = np.asarray(pan, np.float32)
        if pan.shape != (T,):
            raise ValueError("pan length does not match poses")
        poses[..., 0] += pan[:, None, None]
    idx = plan["keep"]
    # tiempos reales de captura: uniformes a la tasa fuente si hay patron regular; si no, los del contenedor
    t_src, t_dst = plan["source_time_s"], plan["time_s"]
    poses = _resample_to_grid(poses[idx], t_src, t_dst, segments=plan["segments"][idx])
    poses[~plan["supported"]] = np.nan
    lights = _resample_to_grid(lights, plan["raw_time_s"], t_dst, "nearest")
    if audio is not None:
        audio = np.asarray(audio, np.float32)
        if audio.ndim != 2 or len(audio) != T:
            raise ValueError("audio length does not match poses")
        audio = _resample_to_grid(audio, plan["raw_time_s"], t_dst)
    poses = F.sanitize_poses(poses)
    poses[~np.isfinite(poses[..., :2]).any(axis=-1)] = np.nan
    return poses, np.nan_to_num(lights), (None if audio is None else np.nan_to_num(audio)), float(target_fps)


def prepare_sample(sample: dict, target_fps: float = TARGET_FPS) -> dict:
    plan = ST._time_plan(sample, target_fps)
    poses, lights, audio, fps = prepare(sample, target_fps)
    reliability = ST.time_reliability(sample, target_fps)
    out = dict(sample)
    meta = dict(sample.get("meta") or {})
    idx, src, dst = plan["keep"], plan["source_time_s"], plan["time_s"]

    def aligned(array):
        array = np.asarray(array, np.float32)
        if len(array) != len(plan["raw_time_s"]):
            raise ValueError("frame array length does not match poses")
        result = _resample_to_grid(array[idx], src, dst, segments=plan["segments"][idx])
        result[~plan["supported"]] = np.nan
        return result

    if not sample.get("prepared"):
        out["poses_image"] = F.sanitize_poses(aligned(F.sanitize_poses(sample["poses"])))
        pan = sample.get("pan")
        out["pan_applied"] = aligned(pan) if pan is not None else np.zeros(len(dst), np.float32)
        space = "pan_compensated" if pan is not None else "image_normalized"
    else:
        for key in ("poses_image", "pan_applied"):
            if sample.get(key) is not None:
                out[key] = F.sanitize_poses(aligned(F.sanitize_poses(sample[key]))) if key == "poses_image" else aligned(sample[key])
        space = meta.get("pose_coordinate_space", "pan_compensated")
    if sample.get("boxes") is not None:
        out["boxes"] = aligned(sample["boxes"])
    if sample.get("source") is not None:
        source = np.full((len(dst), 2), 3, np.uint8)
        if len(idx) and len(dst):
            source[:] = np.asarray(sample["source"])[idx[plan["near"]]]
            source[~plan["exact"]] = 2
            source[~plan["supported"]] = 3
        out["source"] = source
    meta.update({"prepared_fps": fps, "prepared_time_start_s": float(dst[0]) if len(dst) else None,
                 "prepared_n_frames": len(dst), "prepared_temporal_version": ST.TEMPORAL_VERSION,
                 "pose_coordinate_space": space, "box_coordinate_space": "image_normalized",
                 "image_coordinates_available": out.get("poses_image") is not None,
                 "time_source": plan["source"], "time_origin": "clip_start" if plan["absolute"] else "relative",
                 "prepared_cuts": (np.flatnonzero(np.diff(plan["segment_id"]) != 0) + 1).tolist()})
    out.update({"poses": poses, "lights": lights, "audio": audio, "pan": None, "dup": None,
                "prepared": True, "prepared_fps": fps, "time_s": dst, "touch_frame": plan["touch_frame"],
                "time_reliability": reliability, "light_observed": reliability["light_observed"], "meta": meta})
    return out


def _context_data(lights, audio, fps, supported, segment_id, derivative_valid, light_observed, time_observed):
    T = len(lights)
    _, names, _ = encode_context(np.zeros((0, 4), np.float32), None, fps)
    X = np.zeros((T, len(names)), np.float32); mask = np.zeros_like(X, bool)
    if audio is not None and np.shape(audio) != (T, AU.N_AUDIO_FEATS):
        raise ValueError("audio incompatible con el esquema de contexto")
    for a, b in F.temporal_slices(supported, segment_id, derivative_valid):
        obs = np.asarray(light_observed[a:b], bool)
        l = np.where(obs, lights[a:b], 0.)
        known_edges = (l[1:] > .5) & (l[:-1] <= .5) & obs[1:] & obs[:-1]
        touch = [int(v[-1]) + 1 for c in range(2) if len(v := np.flatnonzero(known_edges[:, c]))]
        if not touch:
            touch = [int(v[-1]) + 1 for c in range(2, 4) if len(v := np.flatnonzero(known_edges[:, c]))]
        values, cn, _ = encode_context(l, None if audio is None else audio[a:b], fps, t_touch=min(touch) if touch else None)
        if cn != names:
            raise ValueError("nombres de contexto incompatibles")
        known = np.ones_like(values, bool)
        known[:, :4] = obs
        known[:, 4:8] = np.logical_and.accumulate(obs, axis=0)
        known[:, 8] = bool(touch)
        known[:, 9:-1] = False if audio is None else np.isfinite(audio[a:b]) & time_observed[a:b, None]
        known &= supported[a:b, None] & np.isfinite(values)
        X[a:b] = np.where(known, values, 0.); mask[a:b] = known
    return X, names, mask


def to_feature_data(sample: dict, flip: bool = False, cfg=None, rng: np.random.Generator | None = None, y: int | None = None,
                    context: bool = True):
    poses, lights, audio, fps = prepare(sample)
    reliability = ST.time_reliability(sample, fps)
    T = len(poses)
    base_derivative = np.asarray(reliability["derivative_valid"], bool).copy()
    prior = (sample.get("time_reliability") or {}).get("derivative_valid")
    if sample.get("prepared") and prior is not None:
        if np.shape(prior) != (T,):
            raise ValueError("derivative_valid no alineado")
        base_derivative &= np.asarray(prior, bool)
    fa = {key: np.asarray(reliability[key]).copy() for key in ("supported", "segment_id", "pose_observed", "pose_supported",
                                                            "joint_observed", "joint_supported", "light_observed", "observed")}
    fa["original_index"] = np.arange(T, dtype=np.float64)
    if audio is not None:
        fa["audio"] = audio
    size = (sample.get("meta") or {}).get("size")
    aspect = float(size[0]) / float(size[1]) if size is not None else F.ASPECT_DEFAULT
    info = {}
    if cfg is not None and T:
        from .augment import augment
        poses, lights, y, info, fa = augment(poses, lights, y, fps, cfg, rng, aspect=aspect, frame_arrays=fa)
    elif flip:
        poses, lights = F.flip_pair(poses, lights)
        y = None if y is None else 1 - int(y)
        info["flip"] = True
    if info.get("flip"):
        for key in ("pose_observed", "pose_supported"):
            fa[key] = fa[key][:, ::-1].copy()
        for key in ("joint_observed", "joint_supported"):
            fa[key] = fa[key][:, ::-1, F.KEYPOINT_FLIP].copy()
        fa["light_observed"] = fa["light_observed"][:, [1, 0, 3, 2]].copy()
    index = np.asarray(fa["original_index"], float)
    exact = np.isclose(index, np.rint(index), atol=1e-7, rtol=0)
    observed = np.asarray(fa["pose_observed"], bool) & exact[:, None]
    pose_supported = np.asarray(fa["pose_supported"], bool) & exact[:, None]
    joint_observed = np.asarray(fa["joint_observed"], bool) & exact[:, None, None]
    joint_supported = np.asarray(fa["joint_supported"], bool) & exact[:, None, None]
    supported = np.asarray(fa["supported"], bool)
    segments = np.asarray(fa["segment_id"], np.int32)
    derivative = np.zeros(len(index), bool)
    for t in range(1, len(index)):
        lo, hi = int(np.floor(index[t - 1])), int(np.ceil(index[t]))
        derivative[t] = (hi > lo and segments[t] == segments[t - 1] and supported[t] and supported[t - 1]
                         and bool(base_derivative[max(0, lo + 1):min(T, hi + 1)].all()))
    X, valid, names, feature_mask = F.pair_features_masked(poses, lights, fps, aspect=aspect, supported=supported,
                                                         segment_id=segments, derivative_valid=derivative, pose_observed=observed,
                                                         pose_supported=pose_supported, joint_supported=joint_supported)
    _, observed_valid, _, observed_mask = F.pair_features_masked(poses, lights, fps, aspect=aspect, supported=supported,
                                                                segment_id=segments, derivative_valid=derivative,
                                                                pose_observed=observed, joint_supported=joint_observed)
    light_obs = np.asarray(fa["light_observed"], bool) & exact[:, None]
    if context:
        X = X[:, :-N_LIGHT_COLS]; names = names[:-N_LIGHT_COLS]; feature_mask = feature_mask[:, :-N_LIGHT_COLS]
        observed_mask = observed_mask[:, :-N_LIGHT_COLS]
        C, cn, cm = _context_data(lights, fa.get("audio"), fps, supported, segments, derivative, light_obs,
                                  np.asarray(fa["observed"], bool) & exact)
        X = np.concatenate([X, C], axis=1).astype(np.float32); names = names + cn
        feature_mask = np.concatenate([feature_mask, cm], axis=1)
        observed_mask = np.concatenate([observed_mask, cm], axis=1)
    else:
        feature_mask[:, -N_LIGHT_COLS:] &= light_obs
        observed_mask[:, -N_LIGHT_COLS:] = light_obs & supported[:, None]
    feature_mask &= valid[:, None]
    observed_mask &= feature_mask
    X = np.where(feature_mask, X, 0.).astype(np.float32)
    return {"X": X, "y": y, "names": names, "valid": valid, "feature_mask": feature_mask,
            "observed_valid": observed_valid, "observed_mask": observed_mask, "estimated_mask": feature_mask & ~observed_mask,
            "pose_observed": observed, "pose_supported": pose_supported, "joint_observed": joint_observed,
            "joint_supported": joint_supported, "supported": supported, "derivative_valid": derivative, "segment_id": segments,
            "source_frame_index": index, "augmentation": info, "observation_flags": list(reliability["flags"]),
            "pose_support_policy": ST.POSE_SUPPORT_POLICY, "imputation": "zero_unsupported_after_normalization", "fps": fps}


def normalize_feature_data(data, normalizer=None):
    X = normalizer.transform(data["X"]) if normalizer is not None else data["X"]
    return np.where(data["feature_mask"] & data["valid"][:, None], X, 0.).astype(np.float32)


def to_features(sample: dict, flip: bool = False, cfg=None, rng: np.random.Generator | None = None, y: int | None = None,
                context: bool = True):
    """Rasgos (T,F) y mascara ML: ambos torsos soportados por detecciones reales, incluidas estimaciones temporales cortas.
    to_feature_data separa celdas observadas/estimadas/invalidas; solo las invalidas se imputan a cero."""
    data = to_feature_data(sample, flip=flip, cfg=cfg, rng=rng, y=y, context=context)
    return data["X"], data["y"], data["names"], data["valid"]


def pad_batch(Xs: list[np.ndarray], T_max: int | None = None, masks: list[np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Padding izquierdo con mascaras reales opcionales; filas invalidas a cero. Nunca se fabrica un frame valido.
    Una muestra totalmente invalida conserva M=0 y debe saltarse antes de llamar al modelo."""
    if not Xs:
        raise ValueError("pad_batch requiere al menos una matriz con dimension F conocida")
    T_max = max(1, max(x.shape[0] for x in Xs)) if T_max is None else T_max
    if type(T_max) is not int or T_max < 1 or (masks is not None and len(masks) != len(Xs)):
        raise ValueError("T_max o mascaras invalidos")
    F_ = Xs[0].shape[1]
    X = np.zeros((len(Xs), T_max, F_), np.float32); M = np.zeros((len(Xs), T_max), np.float32)
    for i, x in enumerate(Xs):
        x = np.asarray(x, np.float32)
        m = np.ones(len(x), bool) if masks is None else np.asarray(masks[i])
        if x.ndim != 2 or x.shape[1] != F_ or m.shape != (len(x),) or not np.isin(m, (0, 1)).all():
            raise ValueError("features/mascaras no alineados")
        m = m.astype(bool) & np.isfinite(x).all(axis=1)
        t = min(T_max, len(x))
        if t:
            X[i, -t:] = np.where(m[-t:, None], x[-t:], 0.)
            M[i, -t:] = m[-t:]
    return X, M
