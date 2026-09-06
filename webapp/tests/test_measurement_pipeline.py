from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fencingly_v2 import colab_workflow as C, dataset as D, pipeline as PL, clip_quality as CQ, coach_panel as CP
from fencingly_v2 import measurement_artifacts as M
from portable_colab_fixtures import npz, row
from test_measurement_artifacts import fake_module

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "agents" / "deep_colab_20260905"


class MeasurementPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.measurement_producer = M.measurement_producer()
        cls.motion_producer = M.motion_producer()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="measurement_pipeline_", dir=HERE)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.work, self.registry = C.ensure_workspace(self.root / "work", self.root / "global.json")
        self.processor = C.NativeProcessor(SimpleNamespace(device="cpu", batch=1, imgsz=640), audio=False)
        self.processor._measurement_producer = self.measurement_producer
        self.processor._motion_producer = self.motion_producer
        self.input = row()
        self.input["gender"] = "female"
        self.probe = {"fps": 30., "frames": 150, "width": 16, "height": 16, "duration_s": 5.}
        patches = (
            patch.object(C, "probe_video", return_value=self.probe),
            patch.object(PL, "stage_prepare", return_value={"status": "prepared"}),
            patch.object(PL, "stage_gpu", return_value={"meta": {}}),
            patch.object(PL, "stage_save", side_effect=lambda path, prep, out, target, started: npz(target)),
            patch.object(CQ, "assess_clip", return_value={"blocking": [], "score": 1., "valid": True, "fixture": True}),
            patch.object(CP, "_modules", return_value=(D, {name: fake_module for name in M.MODULES})),
        )
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def download(self, url, destination, budget):
        destination.write_bytes(b"downloaded fixture; no video decoded")
        return destination

    def run_clip(self):
        return C.run_data([self.input], self.work, self.processor, download_missing=True, delete_downloads=True, download_fn=self.download)

    def test_all_materializations_are_committed_before_own_download_deletion(self):
        result = self.run_clip()
        self.assertEqual(result["n_ok"], 1)
        self.assertTrue(result["rows"][0]["temporary_download_deleted"])
        self.assertEqual(list((self.work / "_downloads").rglob("*.mp4")), [])
        checkpoint = C.ClipLedger(self.work).verified("clipA")
        paths = {item["path"] for item in checkpoint["evidence"]}
        self.assertEqual(paths, {"analysis/qc/clipA.json", "analysis/measurements/clipA.json", "analysis/moments/clipA.json"})
        source = self.work / "npz" / "clipA.npz"
        self.assertEqual(M.load_measurements(self.work, "clipA", source, result["rows"][0])["status"], "hit")
        self.assertEqual(M.load_cached_motion(self.work, "clipA", source, result["rows"][0])["status"], "hit")

    def test_measurement_failure_keeps_mp4_and_does_not_commit_success(self):
        with patch.object(M, "export_measurements", side_effect=M.MeasurementArtifactError("module failed")):
            result = self.run_clip()
        self.assertEqual(result["n_failed"], 1)
        self.assertEqual(len(list((self.work / "_downloads").rglob("*.mp4"))), 1)
        self.assertFalse((self.work / "checkpoints" / "clips" / "clipA.json").exists())

    def test_missing_measurement_file_prevents_checkpoint_and_deletion(self):
        export = M.export_measurements
        def remove_after_export(*args, **kwargs):
            result = export(*args, **kwargs)
            Path(result["path"]).unlink()
            return result
        with patch.object(M, "export_measurements", side_effect=remove_after_export), self.assertRaises(FileNotFoundError):
            self.run_clip()
        self.assertEqual(len(list((self.work / "_downloads").rglob("*.mp4"))), 1)
        self.assertFalse((self.work / "checkpoints" / "clips" / "clipA.json").exists())

    def test_disabling_measurements_never_authorizes_deletion(self):
        self.processor.measurements = False
        result = self.run_clip()
        self.assertEqual(result["n_ok"], 1)
        self.assertFalse(result["rows"][0]["temporary_download_deleted"])
        self.assertEqual(len(list((self.work / "_downloads").rglob("*.mp4"))), 1)


if __name__ == "__main__":
    unittest.main()
