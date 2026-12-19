import json
from pathlib import Path
import tempfile
import unittest

from webapp_react.launch import startup_configuration


class LocalLauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.application = Path(self.temp.name) / "moved_application"
        self.state = self.application / "local_state"
        self.work = self.state / "workspaces" / ("a" * 32)
        self.work.mkdir(parents=True)
        (self.work / "manifest_foil.csv").write_text("clip_id,fotl_name,fotr_name\n", encoding="utf-8")
        self.saved = {"schema": "fencingly.active-workspace.v1", "location": {"base": "state", "path": "workspaces/" + "a" * 32},
                      "manifest": "manifest_foil.csv", "bundle": None}
        self.config = self.state / "active_workspace.json"

    def save(self):
        self.config.write_text(json.dumps(self.saved), encoding="utf-8")

    def test_saved_workspace_rehydrates_after_application_is_moved(self):
        (self.work / "models").mkdir()
        (self.work / "models" / "model.zip").write_bytes(b"path fixture only; model contract checked by the server")
        self.saved["bundle"] = "models/model.zip"
        self.save()
        result = startup_configuration(self.application, self.state)
        self.assertEqual(result["work_dir"], self.work)
        self.assertEqual(result["bundle"], self.work / "models" / "model.zip")
        self.assertEqual(result["manifest"], self.work / "manifest_foil.csv")
        self.assertTrue(result["resumed"])

    def test_explicit_workspace_does_not_silently_restore_saved_choice(self):
        self.save()
        before = self.config.read_bytes()
        other = self.application / "other"
        other.mkdir()
        (other / "manifest_all.csv").write_text("clip_id\n", encoding="utf-8")
        result = startup_configuration(self.application, self.state, work_dir=other)
        self.assertEqual(result["work_dir"], other)
        self.assertFalse(result["resumed"])
        self.assertEqual(self.config.read_bytes(), before)

    def test_missing_saved_model_does_not_load_a_different_one(self):
        self.saved["bundle"] = "missing.zip"
        self.save()
        with self.assertRaises(FileNotFoundError):
            startup_configuration(self.application, self.state)

    def test_saved_relative_paths_cannot_escape_their_base(self):
        self.saved["location"]["path"] = "../outside"
        self.save()
        with self.assertRaises(ValueError):
            startup_configuration(self.application, self.state)
        self.saved["location"]["path"] = "workspaces/" + "a" * 32
        self.saved["bundle"] = "../other.zip"
        self.save()
        with self.assertRaises(ValueError):
            startup_configuration(self.application, self.state)

    def test_fresh_start_preserves_previous_selection_and_uses_packaged_data(self):
        self.save()
        before = self.config.read_bytes()
        default = self.application / "data"
        default.mkdir()
        (default / "manifest_all.csv").write_text("clip_id\n", encoding="utf-8")
        result = startup_configuration(self.application, self.state, fresh=True)
        self.assertEqual(result["work_dir"], default)
        self.assertFalse(result["resumed"])
        self.assertEqual(self.config.read_bytes(), before)

    def test_code_only_installation_can_open_reports_but_keeps_workspace_validation(self):
        default = self.application / "data"
        default.mkdir()
        self.assertIsNone(startup_configuration(self.application, self.state)["manifest"])
        self.save()
        self.assertIsNone(startup_configuration(self.application, self.state, fresh=True)["manifest"])
        self.assertEqual(startup_configuration(self.application, self.state)["work_dir"], self.work)
        self.assertEqual(list(default.iterdir()), [])
        with self.assertRaises(ValueError):
            startup_configuration(self.application, self.state, work_dir=default)
        for name in ["manifest_all.csv", "manifest_other.csv"]:
            (default / name).touch()
        with self.assertRaises(ValueError):
            startup_configuration(self.application, self.state, fresh=True)


if __name__ == "__main__":
    unittest.main()
