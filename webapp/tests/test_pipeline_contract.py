import copy
import hashlib
import json
import tempfile
import time
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from fencingly_v2 import dataset as D
from fencingly_v2 import pipeline as PL
from fencingly_v2 import sample_time as ST


AUDIT_DIR = Path(__file__).resolve().parents[1] / "agents" / "audit_time_20260905"


def light_result(generic=True):
    result = {"fps": 30.0, "n_frames": 40, "size": [64, 32], "f_touch": 20, "t_touch_s": 20 / 30,
              "touch_lights": {"red_L": 20 / 30, "green_R": 22 / 30, "white_L": None, "white_R": None},
              "n_valid_lights": 2, "dt_ms_green_minus_red": 67, "first_light": "left",
              "source": "generic" if generic else "fie", "quality_flags": [], "clock_running_s": None}
    if not generic:
        result["_on"] = {key: (np.arange(40) >= round(onset * 30) if onset is not None else np.zeros(40, bool))
                          for key, onset in result["touch_lights"].items()}
    return result


def pose_result(n=30):
    return {"poses": np.ones((n, 2, 17, 3), np.float32), "boxes": np.ones((n, 2, 4), np.float32),
            "source": np.zeros((n, 2), np.uint8), "_frames": np.zeros((n, 32, 64, 3), np.uint8),
            "meta": {"coverage": [1.0, 1.0], "cuts": [12] if n > 12 else [],
                     "nd_segments": [], "cut_segments": [[0, n, "main"]], "source_counts": {"tracked": n * 2}}}


def preparation(lr=None, out=None):
    lr = light_result() if lr is None else lr
    out = pose_result() if out is None else out
    n = len(out["poses"])
    return {"status": "prepared", "lights": lr, "f0": 0, "f1": n, "f1_requested": n,
            "frames": out["_frames"], "audio": None, "pipeline_config": {"pre_s": 4.0, "post_s": 0.3, "use_clock": True}}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PipelineContractTests(unittest.TestCase):
    def setUp(self):
        AUDIT_DIR.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix="unittest_", dir=AUDIT_DIR)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pan = patch.object(PL.V, "estimate_pan", side_effect=lambda frames: np.zeros(len(frames), np.float32))
        self.dup = patch.object(PL.DD, "duplicate_frames_v2",
                                side_effect=lambda frames: (np.zeros(len(frames), bool), {"mode": "limpio", "period": None}))
        self.pan.start()
        self.dup.start()
        self.addCleanup(self.pan.stop)
        self.addCleanup(self.dup.stop)

    def save(self, generic=True, name="clip", out=None):
        lr = light_result(generic)
        out = pose_result() if out is None else out
        prep = preparation(lr, out)
        path = self.root / (name + ".npz")
        row = PL.stage_save(self.root / (name + ".mp4"), prep, out, path, time.time())
        return path, row

    def legacy(self, name="old"):
        path = self.root / (name + ".npz")
        np.savez_compressed(path, meta_json=json.dumps({"clip_id": name, "status": "ok", "fps": 30.0}))
        return path

    def test_stage_gpu_passes_frames_to_assemble(self):
        out = pose_result(5)
        prep = preparation(out=out)
        clip = SimpleNamespace(fps=30.0, w=64, h=32)
        prep["clip"] = clip
        extractor = Mock()
        extractor.detect_window.return_value = [[] for _ in range(5)]
        with patch.object(PL.P, "score_tracks", return_value={1: {}, 2: {}}), \
                patch.object(PL.P, "assemble", return_value=out) as assemble, \
                patch.object(PL.P, "fill_gaps", return_value=out) as fill:
            result = PL.stage_gpu(prep, extractor)
        self.assertIs(assemble.call_args.kwargs.get("frames"), prep["frames"])
        self.assertIs(fill.call_args.args[2], prep["frames"])
        self.assertEqual(result["meta"]["cuts"], [])

    def test_dataset_uses_generic_fallback(self):
        out = pose_result()
        with patch("fencingly_v2.lights_generic.analyze_any", return_value=light_result()) as analyze, \
                patch.object(D.L, "analyze", side_effect=AssertionError("FIE-only path")), \
                patch.object(D.P, "extract_clip", return_value=out):
            row = D.process_clip(self.root / "local.mp4", Mock(), self.root)
        analyze.assert_called_once()
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["light_detector"], "generic")

    def test_generic_channels_have_explicit_inferred_provenance(self):
        path, row = self.save()
        sample = D.load_sample(path)
        self.assertEqual(sample["lights"][20, 0], 1)
        self.assertEqual(sample["lights"][21, 1], 0)
        self.assertEqual(sample["lights"][22, 1], 1)
        self.assertFalse(sample["light_observed"].any())
        self.assertEqual(row["light_channels_source"], "touch_onset_latched")
        self.assertIn("light_channels_inferred", ST.time_reliability(sample)["flags"])

    def test_fie_channels_use_L_channels_without_fabrication(self):
        lr = light_result(False)
        out = pose_result()
        with patch.object(PL.L, "channels", wraps=PL.L.channels) as channels:
            path = self.root / "fie.npz"
            PL.stage_save(Path("fie.mp4"), preparation(lr, out), out, path, time.time())
        channels.assert_called_once()
        sample = D.load_sample(path)
        np.testing.assert_array_equal(sample["lights"], PL.L.channels(lr)[:30])
        self.assertTrue(sample["light_observed"].all())
        self.assertEqual(sample["meta"]["light_channels_source"], "observed_overlay")

    def test_stage_prepare_uses_actual_decoded_stop(self):
        lr = light_result()
        clip = Mock()
        frames = np.zeros((25, 32, 64, 3), np.uint8)
        clip.read_all.return_value = (list(range(25)), frames)
        with patch.object(PL.LG, "analyze_any", return_value=lr), patch.object(PL.V, "Clip", return_value=clip), \
                patch.object(PL.AU, "clip_audio_features", return_value=np.zeros((25, 7), np.float32)) as audio:
            prep = PL.stage_prepare(Path("local.mp4"), 4.0, 0.3, self.root, use_clock=False)
        self.assertEqual(prep["f1"], 25)
        self.assertEqual(prep["f1_requested"], 30)
        self.assertEqual(audio.call_args.args[-2:], (0, 25))
        self.assertFalse(prep["pipeline_config"]["use_clock"])

    def test_stage_prepare_empty_decode_fails_before_inference(self):
        clip = Mock()
        clip.read_all.return_value = ([], np.zeros((0, 32, 64, 3), np.uint8))
        with patch.object(PL.LG, "analyze_any", return_value=light_result()), patch.object(PL.V, "Clip", return_value=clip):
            prep = PL.stage_prepare(Path("local.mp4"), 4.0, 0.3, None)
        self.assertEqual(prep["status"], "pose_fail")

    def test_stage_gpu_empty_input_does_not_call_detector(self):
        prep = preparation(out=pose_result(0))
        prep["clip"] = SimpleNamespace(fps=30.0, w=64, h=32)
        extractor = Mock()
        out = PL.stage_gpu(prep, extractor)
        self.assertIn("error", out["meta"])
        extractor.detect_window.assert_not_called()

    def test_new_npz_has_time_and_version_metadata(self):
        path, row = self.save()
        self.assertEqual(row["pipeline_version"], PL.PIPELINE_VERSION)
        self.assertEqual(row["temporal_version"], ST.TEMPORAL_VERSION)
        self.assertEqual(row["time_source"], "container_fps")
        self.assertEqual(row["time_origin"], "clip_start")
        self.assertEqual(row["pose_coordinate_space"], "image_normalized")
        self.assertEqual(row["cuts"], [12])
        self.assertTrue(row["pose_cuts_applied"])
        sample = D.load_sample(path)
        np.testing.assert_allclose(sample["time_s"], np.arange(30) / 30)
        self.assertEqual(len(sample["poses"]), row["f1"] - row["f0"])
        prepared = D.prepare_sample(sample)
        self.assertEqual(prepared["touch_frame"], 20)

    def test_dataset_cache_mismatch_warns_without_writing_or_extracting(self):
        path = self.legacy()
        before = digest(path)
        with warnings.catch_warnings(record=True) as caught, \
                patch("fencingly_v2.lights_generic.analyze_any") as analyze, patch.object(D.P, "extract_clip") as extract:
            warnings.simplefilter("always")
            row = D.process_clip(self.root / "old.mp4", Mock(), self.root)
        self.assertEqual(row["status"], "cached_mismatch")
        self.assertEqual(row["cache_status"], "version_mismatch")
        self.assertTrue(caught)
        self.assertEqual(digest(path), before)
        analyze.assert_not_called()
        extract.assert_not_called()

    def test_stage_save_will_not_silently_overwrite_old_cache(self):
        path = self.legacy("clip")
        before = digest(path)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            row = PL.stage_save(Path("clip.mp4"), preparation(), pose_result(), path, time.time())
        self.assertEqual(row["status"], "cached_mismatch")
        self.assertEqual(digest(path), before)

    def test_process_many_reports_mismatch_without_reextracting(self):
        path = self.legacy()
        before = digest(path)
        log = Mock()
        with patch.object(PL, "stage_prepare") as prepare, patch.object(PL, "stage_gpu") as gpu:
            rows = PL.process_many([self.root / "old.mp4"], Mock(), self.root, progress=False, log=log)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows.iloc[0]["status"], "cached_mismatch")
        self.assertTrue(any("mismatch" in str(call) for call in log.call_args_list))
        self.assertEqual(digest(path), before)
        prepare.assert_not_called()
        gpu.assert_not_called()

    def test_notebook_checkpoint_keeps_cache_mismatch_after_rebuild(self):
        from fencingly_v2.colab_utils import Checkpointer
        self.legacy()
        ckpt = Checkpointer(self.root / "checkpoint", npz_dir=self.root, verbose=False)
        with patch.object(PL, "stage_prepare") as prepare:
            PL.process_many([self.root / "old.mp4"], Mock(), self.root, ckpt=ckpt, progress=False, log=Mock())
        ckpt.rebuild_index()
        self.assertEqual(ckpt.index().iloc[0]["status"], "cached_mismatch")
        prepare.assert_not_called()

    def test_current_cache_and_config_mismatch_are_distinct(self):
        path, _ = self.save()
        before = digest(path)
        with patch("fencingly_v2.lights_generic.analyze_any") as analyze:
            row = D.process_clip(self.root / "clip.mp4", Mock(), self.root)
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                different = D.process_clip(self.root / "clip.mp4", Mock(), self.root, pre_s=2.0)
        self.assertEqual(row["status"], "cached")
        self.assertEqual(row["cache_status"], "current")
        self.assertEqual(different["status"], "cached_mismatch")
        self.assertEqual(different["cache_status"], "config_mismatch")
        self.assertEqual(digest(path), before)
        analyze.assert_not_called()

    def test_dataset_and_staged_save_have_the_same_contract(self):
        lr = light_result()
        out = pose_result()
        with patch("fencingly_v2.lights_generic.analyze_any", return_value=copy.deepcopy(lr)), \
                patch.object(D.L, "analyze", side_effect=AssertionError("FIE-only path")), \
                patch.object(D.P, "extract_clip", return_value=copy.deepcopy(out)):
            row_d = D.process_clip(self.root / "direct.mp4", Mock(), self.root)
        prep = preparation(copy.deepcopy(lr), out)
        PL.L.window(prep["lights"], 4.0, 0.3)
        row_p = PL.stage_save(Path("staged.mp4"), prep, out, self.root / "staged.npz", time.time())
        direct, staged = D.load_sample(self.root / "direct.npz"), D.load_sample(self.root / "staged.npz")
        for key in ("poses", "boxes", "source", "lights", "pan", "dup", "time_s", "light_observed"):
            np.testing.assert_array_equal(direct[key], staged[key], err_msg=key)
        for key in ("pipeline_version", "temporal_version", "time_source", "pipeline_config", "f0", "f1", "cuts",
                    "nd_segments", "pose_cuts_applied", "light_detector", "light_channels_source", "touch_frame_raw"):
            self.assertEqual(row_d[key], row_p[key], key)

    def test_shape_mismatch_is_not_saved(self):
        out = pose_result()
        out["source"] = out["source"][:-1]
        path = self.root / "bad.npz"
        with self.assertRaises(ValueError):
            PL.stage_save(Path("bad.mp4"), preparation(out=out), out, path, time.time())
        self.assertFalse(path.exists())

    def test_one_frame_save_and_empty_save(self):
        path, row = self.save(out=pose_result(1), name="single")
        self.assertEqual(row["status"], "ok")
        self.assertEqual(D.load_sample(path)["poses"].shape, (1, 2, 17, 3))
        path, row = self.save(out=pose_result(0), name="empty")
        self.assertEqual(row["status"], "pose_fail")
        self.assertFalse(path.exists())

    def test_direct_decode_truncation_is_saved_consistently(self):
        with patch("fencingly_v2.lights_generic.analyze_any", return_value=light_result()), \
                patch.object(D.P, "extract_clip", return_value=pose_result(25)), \
                patch.object(D.AU, "clip_audio_features", return_value=np.zeros((25, 7), np.float32)) as audio:
            row = D.process_clip(self.root / "short.mp4", Mock(), self.root, wav_dir=self.root)
        sample = D.load_sample(self.root / "short.npz")
        self.assertEqual(row["f1"], 25)
        self.assertEqual(row["f1_requested"], 30)
        self.assertIn("decode_truncated", row["time_flags"])
        self.assertEqual(audio.call_args.args[-2:], (0, 25))
        for key in ("poses", "boxes", "source", "lights", "pan", "dup", "audio", "time_s", "light_observed"):
            self.assertEqual(len(sample[key]), 25, key)

    def test_explicit_overwrite_replaces_cache_and_records_new_version(self):
        path = self.legacy("clip")
        before = digest(path)
        with patch("fencingly_v2.lights_generic.analyze_any", return_value=light_result()), \
                patch.object(D.P, "extract_clip", return_value=pose_result()):
            row = D.process_clip(self.root / "clip.mp4", Mock(), self.root, overwrite=True)
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["pipeline_version"], PL.PIPELINE_VERSION)
        self.assertNotEqual(digest(path), before)

    def test_version_change_invalidates_cache_without_reextracting(self):
        path, _ = self.save()
        before = digest(path)
        with patch.object(PL, "PIPELINE_VERSION", "future-test-version"), \
                patch("fencingly_v2.lights_generic.analyze_any") as analyze, warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            row = D.process_clip(self.root / "clip.mp4", Mock(), self.root)
        self.assertEqual(row["status"], "cached_mismatch")
        self.assertEqual(row["cache_status"], "version_mismatch")
        self.assertEqual(digest(path), before)
        analyze.assert_not_called()

    def test_exclusive_save_fallback_preserves_an_existing_file(self):
        path = self.legacy()
        before = digest(path)
        with patch.object(PL.os, "link", side_effect=OSError("hard links unavailable")):
            saved = PL.save_npz(path, {"meta_json": json.dumps({"changed": True})})
        self.assertFalse(saved)
        self.assertEqual(digest(path), before)

    def test_pan_is_reset_per_camera_segment(self):
        frames = np.zeros((10, 32, 64, 3), np.uint8)
        with patch.object(PL.V, "estimate_pan", side_effect=lambda part: np.arange(len(part), dtype=np.float32)):
            pan = PL.estimate_pan_segmented(frames, [4, 7])
        np.testing.assert_array_equal(pan, [0, 1, 2, 3, 0, 1, 2, 0, 1, 2])

    def test_generic_adapter_does_not_mutate_detector_result(self):
        lr = light_result()
        before = copy.deepcopy(lr)
        with patch.object(PL.L, "channels", wraps=PL.L.channels) as channels:
            bits, observed, source = PL.light_channels(lr, 0, 30)
        self.assertEqual(lr, before)
        self.assertEqual(set(channels.call_args.args[0]["_on"]), {"red_L", "green_R", "white_L", "white_R"})
        self.assertEqual(bits.shape, (30, 4))
        self.assertFalse(observed.any())
        self.assertEqual(source, "touch_onset_latched")


if __name__ == "__main__":
    unittest.main()
