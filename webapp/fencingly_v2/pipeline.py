"""Procesado masivo con solapamiento CPU/GPU, reanudable y con puntos de control.

Cada clip pasa por 3 etapas:
  A (CPU, hilos)  : luces del overlay -> ventana -> decodificar los frames de la ventana -> rasgos de audio
  B (GPU, 1 hilo) : deteccion de poses por lotes + tracker + seleccion de tiradores + relleno de huecos
  C (CPU, hilos)  : paneo de camara, frames duplicados, guardar npz
Mientras la GPU hace B de un clip, varios hilos preparan (A) los siguientes y guardan (C) los anteriores. En Colab
(2 nucleos, T4) esto pasa de ~4 s/clip secuencial a ~1.5-2 s/clip; en maquinas con mas nucleos escala mas.
La memoria se controla con `prefetch` (clips decodificados en cola: ~0.3-0.7 GB cada uno en 1080p) y liberando cada
lote. Los npz existentes se saltan (reanudacion) y, si se pide, los videos ya procesados se borran.
"""
from __future__ import annotations
import json, time, threading, traceback
import os, shutil, tempfile, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from . import lights as L, pose as P, video as V, audio as AU, dupdetect as DD
from . import lights_generic as LG, sample_time as ST

OK = ("ok", "cached")
PIPELINE_VERSION = "2026-09-05.time1"


def pipeline_config(pre_s=L.PRE_S, post_s=L.POST_S, use_clock=True):
    return {"pre_s": float(pre_s), "post_s": float(post_s), "use_clock": bool(use_clock)}


def cached_row(npz, expected_config=None, warn=True):
    npz = Path(npz)
    reasons = []
    try:
        with np.load(npz, allow_pickle=False) as data:
            row = json.loads(data["meta_json"].item())
            if row.get("pipeline_version") != PIPELINE_VERSION or row.get("temporal_version") != ST.TEMPORAL_VERSION:
                reasons.append("version_mismatch")
            elif not {"time_s", "light_observed"}.issubset(data.files):
                reasons.append("temporal_arrays_missing")
            if expected_config is not None and row.get("pipeline_config") != expected_config:
                reasons.append("config_mismatch")
    except Exception as exc:
        row = {"clip_id": npz.stem, "error": repr(exc)}
        reasons.append("unreadable_cache")
    row.update({"status": "cached_mismatch" if reasons else "cached", "cache_status": reasons[0] if reasons else "current"})
    if reasons:
        row.update({"cache_warnings": reasons, "cache_expected_pipeline_version": PIPELINE_VERSION,
                    "cache_expected_temporal_version": ST.TEMPORAL_VERSION})
        if warn:
            warnings.warn(f"{npz.name}: cache mismatch ({', '.join(reasons)}); unchanged, explicit re-extraction required",
                          RuntimeWarning, stacklevel=2)
    return row


def light_channels(lr, f0, f1):
    n = int(lr["n_frames"])
    result = lr
    observed = np.ones((n, 4), bool)
    source = "observed_overlay"
    if "_on" not in lr:
        result = dict(lr)
        onsets = lr.get("touch_lights") or {}
        result["_on"] = {}
        for key in ("red_L", "green_R", "white_L", "white_R"):
            onset = ST._number(onsets.get(key))
            result["_on"][key] = (np.arange(n) >= round(onset * lr["fps"])) if onset is not None else np.zeros(n, bool)
        observed[:] = False
        source = "touch_onset_latched"
    else:
        present = (lr.get("_series") or {}).get("present")
        if present is not None:
            present = np.asarray(present, bool)
            if present.shape != (n,):
                raise ValueError("overlay presence length does not match n_frames")
            observed &= present[:, None]
    channels = L.channels(result, n_frames=n)[f0:f1]
    if channels.shape != (f1 - f0, 4):
        raise ValueError("light channel length does not match the decoded window")
    return channels, observed[f0:f1], source


def validate_output(out, frames):
    n = len(frames)
    for key, shape in (("poses", (n, 2, 17, 3)), ("boxes", (n, 2, 4)), ("source", (n, 2))):
        if np.shape(out[key]) != shape:
            raise ValueError(f"{key} shape does not match decoded frames: expected {shape}, got {np.shape(out[key])}")
    return n


def estimate_pan_segmented(frames, cuts):
    n = len(frames)
    bounds = [0] + sorted({int(c) for c in (cuts or []) if 0 < int(c) < n}) + [n]
    pan = np.zeros(n, np.float32)
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b > a:
            pan[a:b] = V.estimate_pan(frames[a:b])
    return pan


def temporal_metadata(lr, f0, f1, out, config, f1_requested=None):
    fps = ST._rate(lr["fps"])
    n = f1 - f0
    pose_meta = out["meta"]
    f1_requested = f1 if f1_requested is None else f1_requested
    return {"pipeline_version": PIPELINE_VERSION, "temporal_version": ST.TEMPORAL_VERSION,
            "pipeline_config": dict(config), "time_source": "container_fps", "time_origin": "clip_start", "time_unit": "s",
            "n_frames_window": n, "f1_requested": int(f1_requested), "f_touch": int(lr["f_touch"]),
            "touch_frame_raw": int(lr["f_touch"]) - f0, "post_s_requested": config["post_s"],
            "t_window_start_s": f0 / fps if n else None, "t_window_end_s": (f1 - 1) / fps if n else None,
            "time_flags": ["container_fps_assumed"] + (["decode_truncated"] if f1 < f1_requested else []),
            "light_detector": lr.get("source", "generic" if lr.get("box_method") == "generic" else "fie"),
            "pose_coordinate_space": "image_normalized", "box_coordinate_space": "image_normalized",
            "pan_convention": "x_piste=x_image+pan", "pan_coordinate_scope": "camera_segment",
            "pose_cuts_applied": "cuts" in pose_meta, "cuts": list(pose_meta.get("cuts") or []),
            "cut_segments": list(pose_meta.get("cut_segments") or []), "nd_segments": list(pose_meta.get("nd_segments") or []),
            "f_allez": lr.get("f_allez"), "t_allez_s": None if lr.get("f_allez") is None else round(lr["f_allez"] / fps, 3),
            "window_source": lr.get("window_source"), "pre_s_eff": round((lr["f_touch"] - f0) / fps, 2)}


def save_npz(npz, arrays, overwrite=False):
    npz = Path(npz)
    npz.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{npz.stem}.", suffix=".tmp.npz", dir=npz.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(stream, **arrays)
        if overwrite:
            tmp.replace(npz)
        else:
            try:
                os.link(tmp, npz)
            except FileExistsError:
                return False
            except OSError:
                try:
                    with npz.open("xb") as target, tmp.open("rb") as source:
                        shutil.copyfileobj(source, target)
                except FileExistsError:
                    return False
        return True
    finally:
        tmp.unlink(missing_ok=True)


def stage_prepare(path: Path, pre_s: float, post_s: float, wav_dir, use_clock: bool = True,
                  tail_budget_mb: float = LG.TAIL_BUDGET_MB) -> dict:
    """perf: la pasada de luces ya decodifica el clip entero, asi que se le pide que se quede con los ultimos frames
    completos (`tail_budget_mb` MB por clip); si la ventana de poses cae dentro, NO se decodifica el video otra vez.
    Los frames son byte a byte los de Clip.read_all y, si no caben, se decodifica como siempre (mismo resultado)."""
    tail: dict = {}
    lr = LG.analyze_any(path, clock=True, tail=tail, tail_budget_mb=tail_budget_mb)   # overlay FIE y, si falla, detector generico de luces (Tokio 2020, Kazan, Incheon...)
    if lr.get("f_touch") is None:
        tail.clear()
        return {"status": "no_lights", "error": lr.get("error") or lr.get("fie_error"), "light_flags": lr.get("quality_flags"), "lights": lr}
    f0, f1 = L.window(lr, pre_s, post_s, use_clock=use_clock)   # [max(allez, luz - pre_s), luz + post_s]
    clip = tail.get("clip") or V.Clip(path)                     # perf: el Clip ya abierto por la pasada de luces
    frames = LG.window_frames(tail, f0, f1)
    tail.clear()                                                # libera el buffer completo antes de seguir
    if frames is None:
        indices, frames = clip.read_all(f0, f1)
    else:
        indices = f0 + np.arange(len(frames))
    f1_requested = f1
    if not len(frames):
        return {"status": "pose_fail", "error": "empty decoded window", "lights": lr}
    if not np.array_equal(np.asarray(indices), f0 + np.arange(len(frames))):
        return {"status": "pose_fail", "error": "non-contiguous decoded frame indices", "lights": lr}
    f1 = f0 + len(frames)
    audio = None
    if wav_dir is not None:
        try:
            audio = AU.clip_audio_features(path, wav_dir, lr["fps"], f0, f1)
        except Exception:
            audio = None
    return {"status": "prepared", "lights": lr, "f0": f0, "f1": f1, "f1_requested": f1_requested,
            "pipeline_config": pipeline_config(pre_s, post_s, use_clock), "clip": clip, "frames": frames, "audio": audio}


def stage_gpu(prep: dict, extractor) -> dict:
    clip, frames, f0, f1 = prep["clip"], prep["frames"], prep["f0"], prep["f1"]
    if not len(frames):
        return {"meta": {"error": "empty decoded window"}}
    if f1 - f0 != len(frames):
        return {"meta": {"error": "decoded window length does not match f0/f1"}}
    dets = extractor.detect_window(clip, f0, f1, frames=frames)
    if len(dets) != len(frames):
        return {"meta": {"error": "detection count does not match decoded frames"}}
    scores = P.score_tracks(clip, dets, frames_iter=frames)
    out = P.assemble(clip, dets, scores, frames=frames, cuts=prep.get("cuts"))
    if "error" not in out["meta"]:
        out = P.fill_gaps(out, extractor, frames)
    out["meta"].update({"f0": f0, "f1": f1, "fps": clip.fps, "size": [clip.w, clip.h]})
    return out


def stage_save(path: Path, prep: dict, out: dict, npz: Path, t0: float, overwrite: bool = False) -> dict:
    path, npz = Path(path), Path(npz)
    lr = prep["lights"]; f0, f1 = prep["f0"], prep["f1"]
    config = prep.get("pipeline_config") or pipeline_config()
    if npz.is_file() and not overwrite:
        return cached_row(npz, config)
    row = {"clip_id": path.stem, "status": "ok"}
    if "error" in out["meta"]:
        return {"clip_id": path.stem, "status": "pose_fail", "error": out["meta"]["error"]}
    frames = prep["frames"]
    n = validate_output(out, frames)
    if not n:
        return {"clip_id": path.stem, "status": "pose_fail", "error": "empty decoded window"}
    f1_requested = prep.get("f1_requested", f1)
    f1 = f0 + n
    if prep["audio"] is not None and len(prep["audio"]) != n:
        raise ValueError("audio length does not match decoded frames")
    pan = estimate_pan_segmented(frames, out["meta"].get("cuts")) / lr["size"][0]
    dup, ddiag = DD.duplicate_frames_v2(frames)
    ch, observed, channel_source = light_channels(lr, f0, f1)
    row.update(temporal_metadata(lr, f0, f1, out, config, f1_requested))
    row["light_channels_source"] = channel_source
    row.update({"f0": f0, "f1": f1, "fps": lr["fps"], "n_frames_clip": lr["n_frames"], "size": lr["size"],
                "pan_px_range": [round(float(pan.min() * lr["size"][0])), round(float(pan.max() * lr["size"][0]))],
                "dup_rate": round(float(dup.mean()), 3), "dup_mode": ddiag.get("mode"), "dup_period": ddiag.get("period"),
                "src_fps": round(lr["fps"] * ddiag["src_ratio"], 2) if ddiag.get("mode") == "regular" else None,
                "t_touch_s": lr["t_touch_s"], "n_valid_lights": lr["n_valid_lights"], "dt_ms": lr["dt_ms_green_minus_red"],
                "first_light": lr["first_light"], "clock_running_s": lr.get("clock_running_s"), "touch_lights": lr["touch_lights"],
                "light_flags": lr.get("quality_flags"), "coverage_L": out["meta"]["coverage"][0], "coverage_R": out["meta"]["coverage"][1],
                "source_counts": out["meta"].get("source_counts"), "has_audio": prep["audio"] is not None,
                "seconds": round(time.time() - t0, 1)})
    arrays = dict(poses=out["poses"].astype(np.float16), boxes=out["boxes"].astype(np.float16), source=out["source"],
                  lights=ch.astype(np.uint8), pan=pan.astype(np.float32), dup=dup, light_observed=observed,
                  time_s=(f0 + np.arange(n, dtype=np.float64)) / lr["fps"], meta_json=json.dumps(row, ensure_ascii=False))
    if prep["audio"] is not None:
        arrays["audio"] = prep["audio"].astype(np.float16)
    if not save_npz(npz, arrays, overwrite=overwrite):
        return cached_row(npz, config)
    return row


def process_many(paths, extractor, out_dir, wav_dir=None, cpu_workers: int = 3, prefetch: int = 4, pre_s: float = L.PRE_S,
                 post_s: float = L.POST_S, use_clock: bool = True, ckpt=None, progress: bool = True, delete_videos: bool = False, batch_size: int = 25,
                 on_batch_end=None, max_clips: int | None = None, log=print, cv2_threads: int | None = None,
                 tail_budget_mb: float = LG.TAIL_BUDGET_MB) -> pd.DataFrame:
    """Procesa `paths` con solapamiento CPU/GPU. Devuelve el indice (DataFrame) de esta llamada.
    perf: `cv2_threads` fija cv2.setNumThreads (ultralytics lo pone a 0 = un hilo al importarse; con varios hilos de
    preparacion en 2 nucleos dejarlo asi; en maquinas con mas nucleos, 2-4 acelera cvtColor/resize de las bandas).
    perf: `tail_budget_mb` es la memoria por clip (y por hilo de preparacion, como mucho `cpu_workers` a la vez) que
    la etapa A usa para quedarse con los frames del final decodificados en la pasada de luces y ahorrarse la SEGUNDA
    decodificacion de la ventana de poses; 0 la desactiva (comportamiento anterior). No cambia ningun resultado."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    if cv2_threads is not None:
        try:
            import cv2
            cv2.setNumThreads(int(cv2_threads))
        except Exception:
            pass
    paths = [Path(p) for p in paths]
    todo, cached_rows = [], []
    config = pipeline_config(pre_s, post_s, use_clock)
    for p in paths:
        npz = out_dir / f"{p.stem}.npz"
        if npz.is_file():
            row = cached_row(npz, config, warn=False)
            cached_rows.append(row)
            if row["status"] == "cached_mismatch":
                log(f"{npz.name}: cache mismatch ({', '.join(row['cache_warnings'])}); unchanged, explicit re-extraction required")
        else:
            todo.append(p)
    skipped = len(cached_rows)
    if cached_rows and ckpt is not None:
        try:
            record_many = getattr(ckpt, "record_many", None)
            if callable(record_many):
                record_many(cached_rows)
            else:
                for row in cached_rows:
                    ckpt.record(row)
            ckpt.flush()
        except Exception as exc:
            log(f"cache checkpoint status could not be persisted: {exc!r}")
    if max_clips is not None:
        todo = todo[:max_clips]
    rows: list[dict] = []
    bar = None
    if progress:
        try:
            from tqdm.auto import tqdm
            bar = tqdm(total=len(todo), desc="clips", unit="clip")
        except Exception:
            bar = None
    lock = threading.Lock()
    pool_a = ThreadPoolExecutor(max_workers=max(1, cpu_workers), thread_name_prefix="prep")
    pool_c = ThreadPoolExecutor(max_workers=max(1, min(2, cpu_workers)), thread_name_prefix="save")
    pending_c = []
    t_start = time.time(); stats = {"ok": 0, "fail": 0}

    def finish(row, path):
        with lock:
            rows.append(row); stats["ok" if row["status"] in OK else "fail"] += 1
            if ckpt is not None:
                try: ckpt.record(row)
                except Exception: pass
            if delete_videos and row["status"] in OK and path.is_file() and "/content/drive" not in str(path).replace("\\", "/"):
                try: path.unlink()
                except Exception: pass
            if bar is not None:
                bar.update(1); bar.set_postfix(ok=stats["ok"], fail=stats["fail"], s_clip=f"{(time.time() - t_start) / max(1, len(rows)):.1f}")

    try:
        for start in range(0, len(todo), batch_size):
            batch = todo[start:start + batch_size]
            # cola de prefetch: como maximo `prefetch` clips decodificados a la vez (memoria)
            futures = {}
            it = iter(batch)
            def submit_next():
                p = next(it, None)
                if p is not None:
                    futures[p] = (pool_a.submit(stage_prepare, p, pre_s, post_s, wav_dir, use_clock, tail_budget_mb), time.time())
            for _ in range(min(prefetch, len(batch))):
                submit_next()
            order = list(batch)
            for p in order:
                fut, t0 = futures[p]
                try:
                    prep = fut.result()
                    if prep["status"] != "prepared":
                        finish({"clip_id": p.stem, "status": prep["status"], "error": prep.get("error"), "light_flags": prep.get("light_flags")}, p)
                    else:
                        out = stage_gpu(prep, extractor)                          # GPU (hilo principal)
                        prep.pop("clip", None)
                        pending_c.append((pool_c.submit(stage_save, p, prep, out, out_dir / f"{p.stem}.npz", t0), p))
                except Exception as e:
                    finish({"clip_id": p.stem, "status": "error", "error": repr(e), "trace": traceback.format_exc(limit=2)}, p)
                del futures[p]
                submit_next()
                # recoger guardados terminados
                still = []
                for fc, pc in pending_c:
                    if fc.done():
                        try: finish(fc.result(), pc)
                        except Exception as e: finish({"clip_id": pc.stem, "status": "error", "error": repr(e)}, pc)
                    else:
                        still.append((fc, pc))
                pending_c = still
            for fc, pc in pending_c:
                try: finish(fc.result(), pc)
                except Exception as e: finish({"clip_id": pc.stem, "status": "error", "error": repr(e)}, pc)
            pending_c = []
            if ckpt is not None:
                try: ckpt.flush()
                except Exception: pass
            if on_batch_end is not None:
                try: on_batch_end(start // batch_size)
                except Exception as e: log(f"on_batch_end: {e!r}")
    except KeyboardInterrupt:
        log("interrumpido: lo hecho queda guardado")
    finally:
        pool_a.shutdown(wait=False, cancel_futures=True); pool_c.shutdown(wait=True)
        if bar is not None:
            bar.close()
    df = pd.DataFrame(cached_rows + rows)
    log(f"procesados {len(rows)} (ok {stats['ok']}, fallos {stats['fail']}), saltados {skipped} ya hechos | {time.time() - t_start:.0f} s"
        + (f" | {(time.time() - t_start) / max(1, len(rows)):.1f} s/clip" if rows else ""))
    return df
