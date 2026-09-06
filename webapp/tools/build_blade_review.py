from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fencingly_v2 import blade_artifacts as A, blade_evidence as B


def build(video, start, end, output, *, anchors=None, weights=None, labels=None, reference=False):
    video = Path(video).resolve()
    if not video.is_file() or type(start) is not int or type(end) is not int or not 0 <= start < end or end - start > 300:
        raise ValueError("Select an existing local video and a window of at most 300 frames")
    if not A.ID.fullmatch(video.stem):
        raise ValueError("Video stem must be a safe clip ID")
    if (Path(output) / video.stem).exists():
        raise FileExistsError("Use a new artifact directory; existing reviews are preserved")
    config = B.BladeConfig()
    cap = cv2.VideoCapture(str(video))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not cap.isOpened() or not 1 <= fps <= 240 or end > count or width * height > config.max_pixels or (end - start) * width * height * 3 > 512 * 1024 ** 2:
        cap.release()
        raise ValueError("Video timing, resolution or window is outside the bounded analysis contract")
    images = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for frame_index in range(start, end):
        ok, image = cap.read()
        if not ok or image.shape[:2] != (height, width):
            cap.release()
            raise ValueError(f"Decoded frame unavailable or changed size: {frame_index}")
        images.append(image)
    cap.release()
    source = {"video_sha256": A.file_sha256(video), "video_name": video.name, "fps": fps, "video_frames": count,
              "time_source": "container_fps_assumed", "kind": "reference_example" if reference else "local_video_window",
              "actor_labels": labels or ["Left screen slot", "Right screen slot"], "actor_identity_verified": False,
              "audio_required": False, "audio_used": False}
    cuts = set()
    if anchors is not None:
        anchors = Path(anchors)
        if anchors.stat().st_size > 16 * 1024 ** 2:
            raise ValueError("Provided anchor file is too large")
        supplied = json.loads(anchors.read_text(encoding="utf-8"))
        selected_rows = [row for row in supplied["frames"] if row.get("clip") == video.stem]
        lookup = {row["frame"]: row for row in selected_rows}
        if len(lookup) != len(selected_rows) or any(index not in lookup for index in range(start, end)):
            raise ValueError("Provided anchors must uniquely cover every selected frame")
        if any(lookup[index].get("size") != [width, height] for index in range(start, end)):
            raise ValueError("Provided anchor coordinates do not match the source image size")
        rows = [{"size": [width, height], "actors": lookup[index]["actors"]} for index in range(start, end)]
        source["pose_provider"] = "provided_unverified_image_pixel_anchors"
        source["anchor_file_sha256"] = A.file_sha256(anchors)
        source["pose_weights_sha256"] = supplied.get("weights_sha256")
    else:
        if weights is None or not Path(weights).is_file():
            raise ValueError("Existing local pose weights are required; no download is performed")
        import torch
        from fencingly_v2 import pose as P
        torch.set_num_threads(1)
        extractor = P.PoseExtractor(weights, imgsz=1280, device="cpu", batch=1)
        pose = P.extract_clip(extractor, video, start, end, fill=False)
        if pose["meta"].get("error") or len(pose["poses"]) != len(images):
            raise ValueError("Native pose extraction did not provide the complete requested window")
        cuts = {int(value) for value in pose["meta"].get("cuts", [])}
        rows = []
        for index in range(len(images)):
            actors = []
            for side in (0, 1):
                points = pose["poses"][index, side]
                box = pose["boxes"][index, side]
                if not np.isfinite(box).all() or int(pose["source"][index, side]) not in (0, 1):
                    actors = []
                    break
                actors.append({"keypoints": (points[:, :2] * [width, height]).tolist(), "confidence": np.nan_to_num(points[:, 2], nan=0.).tolist(),
                               "box": (box * [width, height, width, height]).tolist()})
            rows.append({"size": [width, height], "actors": actors})
        source["pose_provider"] = "native_pose_extractor_without_gap_filling"
        source["pose_weights_sha256"] = A.file_sha256(weights)
    hands = B.estimate_weapon_hands(rows)
    records = []
    previews = {}
    segment = 0
    for position, (row, image) in enumerate(zip(rows, images)):
        actors = row["actors"]
        if position in cuts:
            segment += 1
        uncertainty = len(actors) != 2
        registered, registration = None, {"available": False, "reason": "no_prior_frame"}
        if not uncertainty and position:
            registered, registration = B.estimate_background_motion(images[max(0, position - 6)], image, actors, config)
            if registration.get("reason") == "scene_change_or_bad_registration":
                segment += 1
        background = B.background_lines(image, actors, config) if not uncertainty else []
        candidates = [[], []]
        if not uncertainty:
            for side, actor in enumerate(actors):
                conditioned = {**actor, "weapon_wrist": hands[side]["wrist"]}
                candidates[side] = B.detect_candidates(image, conditioned, config, previous_gray=registered, background=background)
        index = start + position
        records.append({"frame_index": index, "time_s": index / fps, "segment_id": segment, "identity_uncertain": uncertainty,
                        "candidates": candidates, "registration": registration})
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise ValueError("Preview encoding failed")
        previews[index] = encoded.tobytes()
        print(json.dumps({"frame": index, "candidates": [len(value) for value in candidates]}), flush=True)
    selected = B.stabilize(records, config)
    for row in selected:
        row["image_sha256"] = hashlib.sha256(previews[row["frame_index"]]).hexdigest()
    result = {"schema": A.SCHEMA, "clip_id": video.stem, "status": "experimental_unvalidated", "human_verified": False,
              "source": source, "image_size": [width, height], "hands": hands, "frames": selected,
              "priority_status": "not_inferred", "contact_status": "not_verified",
              "method": {"version": B.VERSION, "source_sha256": A.file_sha256(B.__file__), "config": asdict(config), "opencv": cv2.__version__,
                         "components": ["thin bright/dark ridge support", "linked curved line fragments", "background and broad-edge rejection", "offline hand hypothesis", "temporal candidate selection", "ambiguous ownership rejection"]},
              "summary": B.summarize(selected),
              "limits": ["Image-supported hypotheses, not verified blades or tips.", "No inferred contact, parry, riposte or priority.",
                         "Missing frames are not interpolated as observations.", "Window and screen slots are not full bouts or verified athlete identities."]}
    directory = A.write_new(output, result, previews)
    return {"directory": str(directory), "summary": result["summary"], "status": result["status"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--start-frame", type=int, required=True)
    parser.add_argument("--end-frame", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--anchors")
    parser.add_argument("--weights")
    parser.add_argument("--label-left")
    parser.add_argument("--label-right")
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    labels = [args.label_left, args.label_right] if args.label_left and args.label_right else None
    print(json.dumps(build(args.video, args.start_frame, args.end_frame, args.output, anchors=args.anchors,
                           weights=args.weights, labels=labels, reference=args.reference), ensure_ascii=False, indent=2))
