"""Contract tests for the perf rewrites in `lights` / `lights_generic` / `pipeline`.

The lights scan produces the touch frame, which is the temporal anchor of every downstream measurement, so the
optimised inner loops are only allowed to be FASTER, never different.  Each test pins the fast path against the
reference formulation it replaced (or against `Clip.read_all`), so a future edit that changes a threshold, a dtype
or a rounding order fails here instead of silently shifting the anchor.
"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from fencingly_v2 import lights as L
from fencingly_v2 import lights_generic as LG
from fencingly_v2 import pipeline as PL
from fencingly_v2.video import Clip


def _band(seed=0, t=24, h=40, w=96):
    """Random BGR block plus saturated red/green/blue/white patches, so every mask branch has pixels."""
    rng = np.random.default_rng(seed)
    band = rng.integers(0, 256, (t, h, w, 3), dtype=np.uint8)
    band[:, 4:12, 5:30] = (40, 40, 230)        # rojo puro
    band[:, 4:12, 60:85] = (40, 230, 40)       # verde puro
    band[:, 20:30, 5:40] = (180, 120, 40)      # azul de las cajas
    band[:, 20:28, 60:80] = (250, 250, 250)    # blanco
    band[:t // 2, 4:12, 5:30] = (10, 10, 10)   # el rojo se "enciende" a mitad de clip
    return band


class MaskEquivalenceTests(unittest.TestCase):
    def test_generic_masks_match_the_numpy_reference(self):
        band = _band(1)
        hsv = cv2.cvtColor(band.reshape(-1, band.shape[2], 3), cv2.COLOR_BGR2HSV).reshape(band.shape)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        sat = (s >= LG.S_MIN) & (v >= LG.V_MIN)
        red_ref = sat & ((h <= 2) | (h >= 172))
        green_ref = sat & (h >= 40) & (h <= 80)
        red, green = LG._masks(band)
        np.testing.assert_array_equal(red, red_ref)
        np.testing.assert_array_equal(green, green_ref)
        self.assertEqual(red.dtype, np.dtype(bool))
        self.assertTrue(red.any() and green.any())

    def test_fie_hsv_masks_match_the_numpy_reference(self):
        band = _band(2)
        for v_min in (L.V_LIGHT, 120):
            hsv = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2HSV) for f in band])
            h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
            red, green, white = L._hsv_masks(band, v_min=v_min)
            np.testing.assert_array_equal(red, ((h < 10) | (h > 170)) & (s > 120) & (v > v_min))
            np.testing.assert_array_equal(green, (h > 40) & (h < 90) & (s > 100) & (v > v_min))
            np.testing.assert_array_equal(white, (s < 40) & (v > 215))

    def test_blue_mask_matches_the_numpy_reference(self):
        frame = _band(3)[0]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        ref = (hsv[..., 0] > L.BLUE_H0) & (hsv[..., 0] < 130) & (hsv[..., 1] > 60) & (hsv[..., 2] > 40)
        np.testing.assert_array_equal(L._blue_mask(frame), ref)

    def test_static_stats_match_the_float32_accumulator_reference(self):
        band = _band(4, t=31)
        for f0, f1 in ((0, None), (0, 12), (7, 25)):
            sub = band[f0:f1:3]
            n = len(sub)
            s1 = np.zeros(sub.shape[1:], np.float32); s2 = np.zeros(sub.shape[1:], np.float32)
            for f in sub:
                f32 = f.astype(np.float32); s1 += f32; s2 += f32 * f32
            mean_ref = np.clip(s1 / max(n, 1), 0, 255).astype(np.uint8)
            std_ref = np.sqrt(np.maximum(s2 / max(n, 1) - (s1 / max(n, 1)) ** 2, 0)).mean(-1)
            mean, std = L._static_stats(band, f0, f1)
            np.testing.assert_array_equal(mean, mean_ref)                 # bit a bit, no "casi igual"
            np.testing.assert_array_equal(std, std_ref)

    def test_white_square_area_prefilter_does_not_lose_the_indicator(self):
        """El atajo por numero de pixeles blancos solo puede saltarse frames SIN blob valido posible."""
        W, Hs = 1280, 720.0
        roi = np.zeros((6, 60, 200, 3), np.uint8)
        roi[3, 10:34, 40:77] = 255                       # 37x24: el cuadradito del indicador (720p)
        roi[4, ::7, ::9] = 255                           # ruido disperso: muchos pixeles, ningun blob valido
        out = L._white_square(roi, W, Hs)
        self.assertEqual(list(out), [0.0, 0.0, 0.0, 1.0, 0.0, 0.0])


class CandidateIdentityTests(unittest.TestCase):
    """Las identidades exactas en las que se apoya el `_candidates` sin `gray` completo en memoria."""

    def test_per_frame_grey_equals_the_whole_stack_grey(self):
        band = _band(5)
        gray = band.mean(-1)
        for t in range(len(band)):
            np.testing.assert_array_equal(band[t].mean(-1), gray[t])

    def test_crop_of_grey_equals_grey_of_crop(self):
        band = _band(6)
        gray = band.mean(-1)
        a, b, y0, y1, x0, x1 = 3, 11, 7, 29, 12, 61
        np.testing.assert_array_equal(band[a:b, y0:y1, x0:x1].mean(-1).std(0),
                                      gray[a:b, y0:y1, x0:x1].std(0))

    def test_streamed_change_mask_equals_np_diff(self):
        band = _band(7)
        gray = band.mean(-1)
        ref = np.abs(np.diff(gray, axis=0)) > 40
        chg_ref = np.concatenate([[1.0], ref.reshape(len(ref), -1).mean(1)])
        got = np.empty_like(ref)
        chg = np.empty(len(band), np.float64); chg[0] = 1.0
        prev = band[0].mean(-1); d = np.empty_like(prev)
        for t in range(1, len(band)):
            cur = band[t].mean(-1)
            np.subtract(cur, prev, out=d); np.abs(d, out=d); np.greater(d, 40, out=got[t - 1])
            chg[t] = got[t - 1].mean()
            prev = cur
        np.testing.assert_array_equal(got, ref)
        np.testing.assert_array_equal(chg, chg_ref)

    def test_in_place_onset_equals_run_and_off_before(self):
        rng = np.random.default_rng(8)
        m = rng.random((30, 9, 11)) > 0.6
        for k in (3, 5, 9):
            run = LG._sustained(m, k)
            off_before = np.ones_like(m); off_before[1:] &= ~m[:-1]; off_before[2:] &= ~m[:-2]
            ref = run & off_before
            ref[:2] = False
            onset = LG._sustained(m, k)
            notm = ~m
            onset[1:] &= notm[:-1]; onset[2:] &= notm[:-2]
            onset[:2] = False
            np.testing.assert_array_equal(onset, ref)

    def test_blob_v_mean_over_the_bbox_equals_the_full_frame(self):
        band = _band(9)
        t = 0
        mask = np.zeros(band.shape[1:3], np.uint8)
        mask[4:12, 5:30] = 1
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
        self.assertEqual(n, 2)
        x, y, w, h = (int(v) for v in stats[1][:4])
        full = float(cv2.cvtColor(band[t], cv2.COLOR_BGR2HSV)[..., 2][lab == 1].mean())
        boxed = float(cv2.cvtColor(band[t, y:y + h, x:x + w], cv2.COLOR_BGR2HSV)[..., 2]
                      [lab[y:y + h, x:x + w] == 1].mean())
        self.assertEqual(full, boxed)


def _write_clip(path: Path, n=60, w=96, h=64, fps=30.0) -> bool:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        return False
    rng = np.random.default_rng(11)
    for i in range(n):
        frame = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        frame[h - 12:h - 4, 8:30] = (30, 30, 220) if i >= n // 2 else (20, 20, 20)
        writer.write(frame)
    writer.release()
    return path.is_file() and path.stat().st_size > 0


class SharedWindowDecodeTests(unittest.TestCase):
    """La ventana de poses sale de la MISMA pasada de decodificacion que las luces, byte a byte."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="lights_equiv_")
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "clip.mp4"
        if not _write_clip(self.path):
            self.skipTest("no hay codec de escritura de video en este entorno")

    def test_buffered_frames_are_byte_identical_to_read_all(self):
        clip = Clip(self.path)
        tail: dict = {}
        LG.decode_bands_once(clip, tail=tail, tail_budget_mb=64)
        self.assertIn("frames", tail)
        for f0, f1 in ((tail["start"], tail["stop"]), (tail["start"] + 3, tail["stop"] - 5)):
            got = LG.window_frames(tail, f0, f1)
            idx, ref = clip.read_all(f0, f1)
            self.assertEqual(list(idx), list(range(f0, f1)))
            np.testing.assert_array_equal(got, ref)

    def test_bands_do_not_depend_on_the_tail_buffer(self):
        clip = Clip(self.path)
        plain = LG.decode_bands_once(clip)
        tail: dict = {}
        buffered = LG.decode_bands_once(clip, tail=tail, tail_budget_mb=64)
        np.testing.assert_array_equal(plain["fie"][0], buffered["fie"][0])
        np.testing.assert_array_equal(plain["bottom"][1], buffered["bottom"][1])
        np.testing.assert_array_equal(plain["top"][1], buffered["top"][1])
        self.assertEqual(LG.analyze_any(str(self.path), clock=True).get("f_touch"),
                         LG.analyze_any(str(self.path), clock=True, tail={}, tail_budget_mb=64).get("f_touch"))

    def test_window_outside_the_buffer_falls_back_to_none(self):
        clip = Clip(self.path)
        tail: dict = {}
        frame_mb = clip.h * clip.w * 3 / 2 ** 20
        LG.decode_bands_once(clip, tail=tail, tail_budget_mb=frame_mb * clip.n * 0.6)   # solo cabe parte del clip
        self.assertGreater(tail["start"], 0)
        self.assertEqual(tail["stop"] - tail["start"], len(tail["frames"]))
        self.assertIsNone(LG.window_frames(tail, 0, tail["stop"]))
        self.assertIsNone(LG.window_frames(tail, tail["start"], tail["stop"] + 1))
        self.assertIsNone(LG.window_frames(None, 0, 5))
        self.assertIsNone(LG.window_frames({}, 0, 5))

    def test_zero_budget_keeps_the_previous_behaviour(self):
        tail: dict = {}
        LG.decode_bands_once(Clip(self.path), tail=tail, tail_budget_mb=0)
        self.assertNotIn("frames", tail)
        self.assertIsNone(LG.window_frames(tail, 0, 5))

    def test_budget_too_small_to_ever_cover_the_window_buffers_nothing(self):
        clip = Clip(self.path)
        frame_mb = clip.h * clip.w * 3 / 2 ** 20
        tail: dict = {}
        LG.decode_bands_once(clip, tail=tail, tail_budget_mb=frame_mb * clip.n * 0.3)
        self.assertNotIn("frames", tail)                      # 30 % del clip: jamas cubriria [f0, f1)
        tail = {}
        LG.decode_bands_once(clip, tail=tail, tail_budget_mb=frame_mb * clip.n * 1.2)
        self.assertEqual(len(tail["frames"]), clip.n)


class StagePrepareWindowSourceTests(unittest.TestCase):
    """stage_prepare usa el buffer compartido cuando existe y decodifica como siempre cuando no."""

    @staticmethod
    def _lights(n=31):
        return {"fps": 30.0, "n_frames": n, "size": [64, 32], "f_touch": 30, "t_touch_s": 1.0,
                "touch_lights": {"red_L": 1.0, "green_R": None, "white_L": None, "white_R": None},
                "n_valid_lights": 1, "dt_ms_green_minus_red": None, "first_light": None,
                "source": "generic", "quality_flags": [], "clock_running_s": None}

    def test_shared_buffer_avoids_the_second_decode(self):
        frames = np.arange(31 * 32 * 64 * 3, dtype=np.uint8).reshape(31, 32, 64, 3)
        clip = Mock(); clip.read_all.return_value = ([], np.zeros((0, 32, 64, 3), np.uint8))

        def fake_analyze(path, clock=True, tail=None, tail_budget_mb=0.0):
            tail.update({"start": 0, "stop": 31, "frames": frames, "clip": clip})
            return self._lights()

        with patch.object(PL.LG, "analyze_any", side_effect=fake_analyze), \
                patch.object(PL.V, "Clip") as ctor:
            prep = PL.stage_prepare(Path("local.mp4"), 4.0, 0.3, None, use_clock=False)
        self.assertEqual(prep["status"], "prepared")
        self.assertEqual(prep["f0"], 0)
        self.assertEqual(prep["f1"], 31)
        np.testing.assert_array_equal(prep["frames"], frames)
        clip.read_all.assert_not_called()
        ctor.assert_not_called()

    def test_missing_buffer_still_decodes_the_window(self):
        clip = Mock()
        clip.read_all.return_value = (list(range(31)), np.zeros((31, 32, 64, 3), np.uint8))
        with patch.object(PL.LG, "analyze_any", return_value=self._lights()), \
                patch.object(PL.V, "Clip", return_value=clip):
            prep = PL.stage_prepare(Path("local.mp4"), 4.0, 0.3, None, use_clock=False)
        self.assertEqual(prep["status"], "prepared")
        clip.read_all.assert_called_once_with(0, 31)


if __name__ == "__main__":
    unittest.main()
