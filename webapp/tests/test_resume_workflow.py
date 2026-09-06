import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from fencingly_v2 import artifact_bundle as A, colab_workflow as C, training_recipe as R, epoch_checkpoint as E
from portable_colab_fixtures import row
from test_portable_colab_workflow import FixtureProcessor
from test_epoch_resume import SimulatedCut, clean_history, assert_tree_equal

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "agents" / "deep_colab_20260905"


class ResumeWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="resume_workflow_", dir=HERE)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        torch.set_num_threads(1)

    def dataset(self):
        work, registry = C.ensure_workspace(self.root / "work", self.root / "global.json")
        records = [row(f"c{i}", split=("train", "val", "test")[i % 3], y=i % 2) for i in range(6)]
        source = self.root / "source.json"
        source.write_text(json.dumps(records), encoding="utf-8")
        originals = self.root / "originals"
        originals.mkdir()
        paths = {}
        for item in records:
            path = originals / (item["clip_id"] + ".mp4")
            path.write_bytes(b"synthetic_not_decoded_" + item["clip_id"].encode())
            paths[item["clip_id"]] = path
        selected, _ = C.prepare_data_manifest(source, work, registry, max_clips=6, local_paths=paths, allow_new_registry=True)
        C.run_data(selected, work, FixtureProcessor(), local_paths=paths)
        C.build_current_store(work, registry)
        return work, registry

    def test_cut_workspace_zip_preserves_epoch_selection_and_optimizer_resume(self):
        work, registry = self.dataset()
        recipe = R.TrainingRecipe(d=32, T_max=32, epochs=3, patience=3, batch_size=2, portable=True)
        base_hashes = {path.name: A.sha256_file(path) for path in (work / "store").iterdir()}
        def cut(directory, phase):
            state = C.read_json(directory / "training_state.json")
            if phase == "fitting" and state.get("next_epoch") == 1:
                raise SimulatedCut("after committed epoch")
        with R.open_training_inputs(work, split_registry=registry) as inputs:
            selection = inputs["selection_provenance"]
            with self.assertRaises(SimulatedCut):
                R.run_training(inputs["train"], inputs["val"], inputs["test"], work / "training",
                               recipe=recipe, device="cpu", on_checkpoint=cut)
        partial = E.load(E.latest_checkpoint(work / "training" / "epochs"))["state"]
        self.assertEqual(partial["next_epoch"], 1)
        self.assertEqual(partial["optimizer_updates"], 1)
        exported = A.export_workspace(work, self.root / "cut.zip", split_registry=registry)
        restored = A.restore_to_new_directory(exported["path"], self.root / "restored")
        destination = Path(restored["destination"])
        self.assertTrue(any(entry["role"] == "epoch_checkpoint" for entry in exported["manifest"]["entries"]))
        self.assertEqual(base_hashes, {path.name: A.sha256_file(path) for path in (destination / "store").iterdir()})
        with R.open_training_inputs(destination, split_registry=restored["split_registry_snapshot"]) as inputs:
            self.assertEqual(inputs["selection_provenance"], selection)
            result = R.run_training(inputs["train"], inputs["val"], inputs["test"], destination / "training", recipe=recipe, device="cpu")
            final_state = E.load(E.latest_checkpoint(destination / "training" / "epochs"))["state"]
            self.assertEqual(result["state"]["optimizer_updates"], 3)
            self.assertEqual(result["state"]["state"], "completed")
            self.assertIn("epoch_000001_", result["state"]["runtime"]["resumed_epoch_checkpoint"])
            original = self.root / "reference"
            original.mkdir()
            reference = R.run_training(inputs["train"], inputs["val"], inputs["test"], original / "training", recipe=recipe, device="cpu")
            reference_state = E.load(E.latest_checkpoint(original / "training" / "epochs"))["state"]
        assert_tree_equal(self, final_state["current"], reference_state["current"])
        assert_tree_equal(self, final_state["optimizer"], reference_state["optimizer"])
        self.assertEqual(clean_history(final_state["history"]), clean_history(reference_state["history"]))
        assert_tree_equal(self, result["model"].state_dict(), reference["model"].state_dict())
        self.assertEqual(result["meta"]["bundle_format_version"], 3)
        self.integration_report = {"scope": "synthetic_CPU_only", "epoch_cut": 1, "total_epochs": 3,
            "resumed_updates": 3, "same_weights_optimizer_history": True, "selection_digest_preserved_on_move": True,
            "store_bytes_unchanged": True, "portable_v3_reload": True, "real_gpu": False, "real_video_decodes": 0}

    def test_thread_budget_observes_library_drift_without_global_monkeypatch(self):
        from fencingly_v2 import pose as P
        weights = self.root / "fixture.pt"
        weights.write_bytes(b"not_loaded")
        seen = []
        class Predictor:
            def predict(self, *args, **kwargs):
                seen.append(torch.get_num_threads())
                torch.set_num_threads(3)
                return ["unchanged_prediction_fixture"]
        def create(*args, **kwargs):
            torch.set_num_threads(3)
            return SimpleNamespace(model=Predictor(), imgsz=kwargs["imgsz"], device=kwargs["device"])
        plan = {"device": "cpu", "pose_imgsz": 960, "pose_batch": 1, "torch_threads": 1, "pose_profile": "balanced960"}
        with patch.object(P, "PoseExtractor", side_effect=create):
            extractor = C.create_extractor(weights, plan)
        self.assertEqual(torch.get_num_threads(), 1)
        original_class_method = Predictor.predict
        self.assertEqual(extractor.model.predict("frame", conf=.15), ["unchanged_prediction_fixture"])
        self.assertIs(Predictor.predict, original_class_method)
        diagnostics = extractor.thread_budget_diagnostics
        self.assertEqual(diagnostics["after_initialization"]["observed"], 3)
        self.assertEqual(diagnostics["after_predict"]["observed"], 3)
        self.assertEqual(diagnostics["after_predict"]["effective_after"], 1)
        self.assertEqual(diagnostics["max_observed"], 3)
        self.assertFalse(diagnostics["continuously_verified_inside_library"])
        self.assertEqual(seen, [1])
        self.assertEqual(torch.get_num_threads(), 1)

    def test_predict_and_initialization_failures_still_restore_thread_budget(self):
        from fencingly_v2 import pose as P
        weights = self.root / "fixture.pt"
        weights.write_bytes(b"not_loaded")
        def fail(*args, **kwargs):
            torch.set_num_threads(3)
            raise RuntimeError("simulated library failure")
        plan = {"device": "cpu", "pose_imgsz": 640, "pose_batch": 1, "torch_threads": 1}
        with patch.object(P, "PoseExtractor", side_effect=fail), self.assertRaises(RuntimeError):
            C.create_extractor(weights, plan)
        self.assertEqual(torch.get_num_threads(), 1)
        diagnostics = {"requested": 1, "checks": 0, "drift_events": 0, "max_observed": 0}
        wrapped = C._ThreadBudgetPredictor(SimpleNamespace(predict=fail), diagnostics)
        with self.assertRaises(RuntimeError):
            wrapped.predict("frame")
        self.assertEqual(torch.get_num_threads(), 1)
        self.assertEqual(diagnostics["after_predict"]["observed"], 3)

    def test_pose_profiles_are_explicit_not_automatically_tied_to_device(self):
        resources = {"gpu": {"available": False}, "ram": {"free_gb": 8}, "cpu": {"cores": 4}}
        self.assertEqual(C.resource_plan(resources, pose_profile="balanced960")["pose_imgsz"], 960)
        self.assertEqual(C.resource_plan(resources, pose_profile="fast640")["pose_imgsz"], 640)
        resources["gpu"] = {"available": True, "free_gb": 8}
        self.assertEqual(C.resource_plan(resources, pose_profile="fast640")["pose_imgsz"], 640)
        with self.assertRaises(C.WorkflowError):
            C.resource_plan(resources, pose_profile="auto_best_height")

    def test_cuda_capacity_probe_halves_before_committing_plan_mock_only(self):
        from fencingly_v2 import resources as RS
        attempted = []
        def probe(batch):
            attempted.append(batch)
            if batch > 2:
                raise torch.cuda.OutOfMemoryError("mock capacity")
            return {"optimizer_updates": 0, "mock": True}
        with patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "mem_get_info", return_value=(8 * 1024 ** 3, 16 * 1024 ** 3)), patch.object(RS, "free_memory", return_value={}):
            result = R.cuda_preflight(R.TrainingRecipe(batch_size=8), probe_fn=probe)
        self.assertEqual(attempted, [8, 4, 2])
        self.assertEqual(result["batch_size"], 2)
        self.assertTrue(result["probe_is_fixture"])
        with patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "mem_get_info", return_value=(128 * 1024 ** 2, 16 * 1024 ** 3)), self.assertRaises(C.WorkflowError):
            R.cuda_preflight(R.TrainingRecipe(), probe_fn=probe)

    def test_frozen_portable_v3_fixture_still_loads_after_training_loop_only_change(self):
        from fencingly_v2 import train as TR, feature_contract as FC
        path = ROOT / "agents" / "deep_portability_20260905" / "fresh_process_smoke" / "synthetic_standard78_portable_v3.zip"
        before = A.sha256_file(path)
        model, metadata = TR.load_bundle(path, device="cpu")
        self.assertEqual(metadata["bundle_format_version"], 3)
        self.assertEqual(FC.resolve_contract(model)["n_features"], 78)
        self.assertEqual(A.sha256_file(path), before)

    def test_saved_recipe_is_explicit_and_only_cuda_permission_may_change(self):
        saved = R.TrainingRecipe(epochs=10, patience=4, batch_size=8)
        C.write_json(self.root / "training_state.json", {"recipe": R.asdict(saved), "state": "failed", "next_epoch": 2})
        requested = R.TrainingRecipe(epochs=3, patience=3, batch_size=2, experimental_cuda_resume=True)
        restored, info = R.restored_recipe(self.root, requested, use_saved=True)
        self.assertEqual(restored.epochs, 10)
        self.assertEqual(restored.batch_size, 8)
        self.assertTrue(restored.experimental_cuda_resume)
        self.assertEqual(info["next_epoch"], 2)
        current, _ = R.restored_recipe(self.root, requested, use_saved=False)
        self.assertEqual(current, requested)


if __name__ == "__main__":
    unittest.main()
