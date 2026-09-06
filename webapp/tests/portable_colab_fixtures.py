"""Synthetic fixtures owned by the portable-notebook tests; no historical media."""
from pathlib import Path
import json
import numpy as np
from fencingly_v2 import pipeline as PL, sample_time as ST


def row(clip_id="clipA", *, split="train", tournament=None, y=0):
    return {"clip_id": clip_id, "tournament_id": tournament or f"synthetic_{split}_2023", "bout_id": f"bout_{split}_{clip_id}",
            "split": split, "weapon": "foil", "y": y, "touch": "right" if y else "left", "label_ok": True, "flag": "ok",
            "fotl_name": f"Left {clip_id}", "fotr_name": f"Right {clip_id}", "left_score": 0 if y else 1,
            "right_score": 1 if y else 0, "n_valid_lights": 1, "coverage_L": 1., "coverage_R": 1., "status": "ok",
            "download_url": f"https://clips.fencingdatabase.com/{clip_id}.mp4", "dt_ms": None, "first_light": None,
            "touch_lights": {"red_L": None if y else .4, "green_R": .4 if y else None, "white_L": None, "white_R": None}}


def sample(clip_id="clipA", *, split="train", n=24, y=0):
    xy = np.array([[0, -.27], [-.015, -.27], [.015, -.27], [-.024, -.26], [.024, -.26],
                   [-.035, -.17], [.035, -.17], [-.04, -.12], [.08, -.15], [-.05, -.07], [.14, -.15],
                   [-.025, 0], [.025, 0], [-.045, .13], [.07, .13], [-.07, .27], [.12, .27]], np.float32)
    poses = np.ones((n, 2, 17, 3), np.float32)
    for side, center in enumerate((.3, .7)):
        poses[:, side, :, :2] = xy * [1 if side == 0 else -1, 1] + [center, .5]
        poses[:, side, :, 0] += np.linspace(0, .025 if side == 0 else -.015, n, dtype=np.float32)[:, None]
    lights = np.zeros((n, 4), np.uint8)
    lights[-4:, y] = 1
    metadata = {"clip_id": clip_id, "fps": 30., "size": [1280, 720], "f0": 0, "f1": n, "f1_requested": n,
                "pipeline_version": PL.PIPELINE_VERSION, "temporal_version": ST.TEMPORAL_VERSION,
                "pipeline_config": PL.pipeline_config(), "time_source": "container_fps", "time_origin": "clip_start",
                "time_unit": "s", "t_touch_s": (n - 4) / 30, "f_touch": n - 4, "touch_frame_raw": n - 4,
                "pose_coordinate_space": "image_normalized", "box_coordinate_space": "image_normalized",
                "light_channels_source": "observed_overlay", "pose_cuts_applied": True, "cuts": [], "status": "ok",
                "coverage_L": 1., "coverage_R": 1., "n_valid_lights": 1, "has_audio": False}
    return {"poses": poses, "boxes": np.tile([[.12, .1, .46, .9], [.54, .1, .88, .9]], (n, 1, 1)).astype(np.float32),
            "source": np.zeros((n, 2), np.uint8), "lights": lights, "pan": np.zeros(n, np.float32),
            "dup": np.zeros(n, bool), "time_s": np.arange(n, dtype=np.float64) / 30,
            "light_observed": np.ones((n, 4), bool), "audio": None, "meta": metadata, "y": y,
            "row": row(clip_id, split=split, y=y)}


def npz(path, *, clip_id=None, split="train", y=0, n=24):
    path = Path(path)
    value = sample(clip_id or path.stem, split=split, y=y, n=n)
    arrays = {key: data for key, data in value.items() if key not in ("meta", "y", "row", "audio")}
    arrays["meta_json"] = json.dumps(value["meta"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    return value["row"]
