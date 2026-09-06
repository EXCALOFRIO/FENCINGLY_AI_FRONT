from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from fencingly_v2 import artifact_bundle as A, training_recipe as R, colab_workflow as C
from portable_colab_fixtures import sample, row

try:
    import optuna
except ImportError:  # la busqueda de hiperparametros es opcional; entrenar no la necesita.
    optuna = None


TEST_ROOT = Path(__file__).resolve().parents[1] / "agents" / "deep_colab_20260905"
torch.set_num_threads(1)


class TrainingRecipeTests(unittest.TestCase):
    def setUp(self):
        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="training_fixture_", dir=TEST_ROOT)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.train = [sample("train0", split="train", y=0), sample("train1", split="train", y=1)]
        self.val = [sample("val0", split="val", y=0), sample("val1", split="val", y=1)]
        self.test = [sample("test0", split="test", y=0), sample("test1", split="test", y=1)]

    def test_defaults_are_native_small_conservative_not_claimed_best(self):
        recipe = R.TrainingRecipe()
        augmentation = R.conservative_augmentation()
        self.assertEqual(recipe.d, 64)
        self.assertEqual(recipe.trials, 0)
        self.assertEqual(recipe.aux_weight, 0)
        self.assertEqual(augmentation.p_timewarp, 0)
        self.assertGreater(augmentation.p_flip, 0)
        self.assertGreater(augmentation.p_crop_start, 0)
        self.assertGreater(augmentation.p_camera, 0)
        from fencingly_v2.models import TemporalNet, count_params
        self.assertEqual(count_params(TemporalNet(78, d=64)), 188063)

    def test_no_unsupported_augmentation_aux_or_unbounded_trials(self):
        for kwargs in ({"p_timewarp": .5}, {"aux_weight": .1}, {"trials": 9}, {"trial_epochs": 9},
                       {"search_timeout_seconds": 1801}, {"d": 256}, {"weapon": "epee"}, {"lr": float("nan")},
                       {"portable": "true"}, {"epochs": 1, "patience": 3}):
            with self.subTest(kwargs=kwargs), self.assertRaises(C.WorkflowError):
                R.TrainingRecipe(**kwargs)

    def test_empty_test_wrong_labels_and_crossed_groups_fail(self):
        recipe = R.TrainingRecipe(portable=False)
        with self.assertRaisesRegex(C.WorkflowError, "Missing test"):
            R.validate_training_inputs(self.train, self.val, [], recipe)
        self.test[0]["row"]["split"] = "val"
        with self.assertRaises(C.WorkflowError):
            R.validate_training_inputs(self.train, self.val, self.test, recipe)
        self.test[0]["row"]["split"] = "test"
        self.test[0]["row"]["tournament_id"] = self.train[0]["row"]["tournament_id"]
        with self.assertRaisesRegex(ValueError, "Fuga"):
            R.validate_training_inputs(self.train, self.val, self.test, recipe)

    def test_mixed_unknown_weapons_and_small_ram_fail_before_training(self):
        recipe = R.TrainingRecipe(portable=False)
        self.test[0]["row"]["weapon"] = "sabre"
        with self.assertRaisesRegex(C.WorkflowError, "mixed-weapon"):
            R.validate_training_inputs(self.train, self.val, self.test, recipe)
        self.test[0]["row"]["weapon"] = "foil"
        with self.assertRaisesRegex(C.WorkflowError, "RAM"):
            R.validate_training_inputs(self.train, self.val, self.test, replace(recipe, ram_budget_bytes=128 * 1024 ** 2))

    def test_portability_opt_in_fails_explicitly_if_helper_unavailable(self):
        with patch.object(R, "portability_capability", return_value={"supported": False}):
            with self.assertRaisesRegex(C.WorkflowError, "not yet installed"):
                R.validate_training_inputs(self.train, self.val, self.test, R.TrainingRecipe())
        result = R.validate_training_inputs(self.train, self.val, self.test, R.TrainingRecipe(portable=False))
        self.assertEqual(result["independence"], "not_established")

    def test_cpu_fit_is_fp32_no_amp_single_loader_worker(self):
        calls = []
        def fit(train_s, val_s, **kwargs):
            calls.append(kwargs)
            return "fixture", [], "normalizer"
        result, runtime = R._train_with_budget(self.train, self.val, R.TrainingRecipe(), device="cpu", train_fn=fit)
        self.assertEqual(result[0], "fixture")
        self.assertFalse(calls[0]["amp"])
        self.assertEqual(calls[0]["num_workers"], 0)
        self.assertEqual(calls[0]["cfg"].p_timewarp, 0)
        self.assertEqual(calls[0]["aux_weight"], 0)
        self.assertEqual(runtime["attempted_batches"], [8])

    def test_cuda_amp_and_oom_halving_are_fixture_branches_not_gpu_evidence(self):
        calls = []
        def fit(train_s, val_s, **kwargs):
            calls.append(kwargs)
            if kwargs["bs"] > 2:
                raise torch.cuda.OutOfMemoryError("simulated")
            return "fixture", [], "normalizer"
        from fencingly_v2 import resources as RS
        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(RS, "free_memory", return_value={}):
            result, runtime = R._train_with_budget(self.train, self.val, R.TrainingRecipe(), device="cuda", train_fn=fit)
        self.assertEqual(runtime["attempted_batches"], [8, 4, 2])
        self.assertTrue(all(kwargs["amp"] for kwargs in calls))
        self.assertEqual(result[0], "fixture")
        with patch.object(torch.cuda, "is_available", return_value=False), self.assertRaises(C.WorkflowError):
            R._train_with_budget(self.train, self.val, R.TrainingRecipe(), device="cuda", train_fn=fit)

    def test_metric_denominators_include_abstentions_and_missing_classes(self):
        probabilities = np.array([[.9, .1], [np.nan, np.nan], [.2, .8]])
        result = R._metric_summary(probabilities, [0, 1, 1])
        self.assertEqual(result["n"], 3)
        self.assertEqual(result["n_scored"], 2)
        self.assertEqual(result["n_abstained"], 1)
        self.assertAlmostEqual(result["coverage"], 2 / 3)
        self.assertEqual(result["accuracy"], 1.)
        self.assertAlmostEqual(result["risk_coverage"]["0.9"]["coverage"], 1 / 3)
        missing = R._metric_summary(np.full((2, 2), np.nan), [0, 1])
        self.assertIsNone(missing["accuracy"])
        self.assertIsNone(missing["ece"])
        one = R._metric_summary([[.9, .1]], [0])
        self.assertIsNone(one["balanced_accuracy"])

    def test_invalid_probability_row_is_not_silently_scored(self):
        for probabilities in ([[2., -1.]], [[.2, .2]]):
            with self.subTest(probabilities=probabilities), self.assertRaises(C.WorkflowError):
                R._metric_summary(probabilities, [0])

    def test_grouped_metrics_visit_only_the_rows_in_each_group(self):
        from types import SimpleNamespace
        from fencingly_v2 import train as TR, feature_contract as FC
        count = 120
        probabilities = np.tile([[.75, .25], [.2, .8]], (count // 2, 1))
        probabilities[::17] = np.nan
        samples = [{"y": index % 2} for index in range(count)]
        rows = [{"clip_id": str(index), "split": "test", "tournament_id": str(index // 20),
                 "bout_id": str(index // 5), "n_valid_lights": index % 3 or None} for index in range(count)]
        summary = R._metric_summary
        visited = []
        def measured(values, labels, select=None):
            visited.append(len(values))
            return summary(values, labels, select)
        baselines = {"fixture": np.tile([1., 0.], (count, 1))}
        with patch.object(R, "_rows", return_value=rows), patch.object(FC, "resolve_contract", return_value={"temporal": {"T_max": 8}}), \
             patch.object(TR, "SeqData", return_value=SimpleNamespace(cache={})), patch.object(TR, "predict", return_value=probabilities), \
             patch.object(R, "_baselines", return_value=baselines), patch.object(R, "_metric_summary", side_effect=measured):
            result = R.grouped_evaluation(SimpleNamespace(normalizer=None), samples, train_majority=0)
        self.assertEqual(sum(visited), 9 * count)
        for field in ("tournament_id", "bout_id", "n_valid_lights"):
            values = [str(row[field]) if row[field] is not None else "unknown" for row in rows]
            expected = {value: summary(probabilities, [sample["y"] for sample in samples], np.array([item == value for item in values])) for value in sorted(set(values))}
            self.assertEqual(result["groups"][field], expected)
        self.assertEqual(result["overall"], summary(probabilities, [sample["y"] for sample in samples]))

    def test_grouped_metrics_preserve_empty_and_single_class_groups(self):
        from types import SimpleNamespace
        from fencingly_v2 import train as TR, feature_contract as FC
        for count in (0, 5):
            with self.subTest(count=count):
                samples = [{"y": 0} for _ in range(count)]
                rows = [{"clip_id": str(index)} for index in range(count)]
                probabilities = np.tile([.8, .2], (count, 1))
                with patch.object(R, "_rows", return_value=rows), patch.object(FC, "resolve_contract", return_value={"temporal": {"T_max": 8}}), \
                     patch.object(TR, "SeqData", return_value=SimpleNamespace(cache={})), patch.object(TR, "predict", return_value=probabilities), \
                     patch.object(R, "_baselines", return_value={}):
                    result = R.grouped_evaluation(SimpleNamespace(normalizer=None), samples, train_majority=0)
                self.assertEqual(result["overall"]["n"], count)
                self.assertIsNone(result["overall"]["balanced_accuracy"])
                self.assertEqual(len(result["groups"]["bout_id"]), int(count > 0))

    def test_baselines_keep_independent_availability_and_no_same_frame_winner(self):
        value = sample("x")
        value["row"]["first_light"] = "same_frame"
        results = R._baselines([value], train_majority=1)
        self.assertEqual(results["train_majority"][0].argmax(), 1)
        self.assertEqual(results["one_observed_light"][0].argmax(), 0)
        self.assertTrue(np.isnan(results["first_light_heuristic_not_priority"]).all())
        value["light_observed"][:] = False
        self.assertTrue(np.isnan(R._baselines([value], 0)["one_observed_light"]).all())

    def test_disabled_search_does_not_train_or_invent_best_values(self):
        with patch.object(R, "_train_with_budget", side_effect=AssertionError("No fitting expected")):
            result = R.search_small(self.train, self.val, R.TrainingRecipe(), self.root)
        self.assertEqual(result["status"], "disabled_by_default")
        self.assertEqual(result["selected_parameters"], {})
        self.assertNotIn("val_loss", result)

    @unittest.skipIf(optuna is None, "optuna solo hace falta para la busqueda de hiperparametros")
    def test_optuna_is_bounded_checkpointed_and_resumes_completed_trials_with_fixtures(self):
        recipe = R.TrainingRecipe(trials=2, trial_epochs=1)
        calls = []
        def fit(train_s, val_s, recipe, **kwargs):
            calls.append(recipe)
            return (type("FixtureModel", (), {"train_info": {"optimizer_updates": 0}})(), [{"val_loss": 1.0}], None), {"fixture": True}
        with patch.object(R, "_train_with_budget", side_effect=fit):
            first = R.search_small(self.train, self.val, recipe, self.root)
            second = R.search_small(self.train, self.val, recipe, self.root)
        self.assertEqual(len(calls), 2)
        self.assertEqual(first["n_trials"], 2)
        self.assertEqual(second["n_trials"], 2)
        self.assertEqual(first["selected_parameters"], second["selected_parameters"])
        self.assertTrue((self.root / "optuna_trials.json").is_file())
        self.assertTrue(all(call.p_timewarp == 0 and call.aux_weight == 0 for call in calls))

    def test_light_opt_in_notebooks_native_training_export_restore_and_resume(self):
        import contextlib
        import io
        import json
        import os
        import pandas as pd
        from fencingly_v2 import split_contract as SC, train as TR, feature_contract as FC
        from test_portable_colab_workflow import FixtureProcessor
        from test_portable_notebooks import notebook, source
        repo = Path(__file__).resolve().parents[1]
        records = [row(f"clip{i}", split=("train", "val", "test")[i % 3], y=i % 2) for i in range(6)]
        source_json = self.root / "source.json"
        source_json.write_text(json.dumps(records), encoding="utf-8")
        originals = self.root / "originals"
        originals.mkdir()
        for item in records:
            (originals / (item["clip_id"] + ".mp4")).write_bytes(b"synthetic nondecoded media " + item["clip_id"].encode())
        before = {path.name: A.sha256_file(path) for path in originals.iterdir()}
        registry = self.root / "global.json"
        SC.frozen_splits(pd.DataFrame(records), registry)
        environment = {"FENCINGLY_RELEASE_ROOT": str(repo), "FENCINGLY_RUN_PARENT": str(self.root / "runs"),
                       "FENCINGLY_SOURCE_JSON": str(source_json), "FENCINGLY_SPLIT_REGISTRY": str(registry),
                       "FENCINGLY_N_CLIPS": "6", "FENCINGLY_LOCAL_CLIPS_DIRS": json.dumps([str(originals)]),
                       "FENCINGLY_RUN_DATA": "1", "FENCINGLY_RUN_TRAINING": "1", "FENCINGLY_EPOCHS": "1",
                       "FENCINGLY_PATIENCE": "1", "FENCINGLY_D_MODEL": "32", "FENCINGLY_BATCH_SIZE": "2"}
        report = {"dependencies": {"missing": []}, "resources": {"gpu": {"available": False},
                  "ram": {"free_gb": 2.}, "cpu": {"cores": 1}}, "ffmpeg": {"available": True}, "fixture": True}
        def execute(name):
            namespace = {"display": lambda *args, **kwargs: None}
            for index, cell in enumerate(notebook(name)["cells"]):
                if cell["cell_type"] == "code":
                    exec(compile(source(cell), name + str(index), "exec"), namespace)
            return namespace
        with patch.dict(os.environ, environment, clear=True), patch.object(C, "environment_report", return_value=report), \
             contextlib.redirect_stdout(io.StringIO()):
            with patch.object(C, "create_extractor", return_value=object()), patch.object(C, "NativeProcessor", return_value=FixtureProcessor()):
                data_notebook = execute("01_Data_and_Evidence.ipynb")
            self.assertIsNone(data_notebook["STORE_ERROR"])
            os.environ["FENCINGLY_WORKSPACE_ZIP"] = data_notebook["DATA_EXPORT"]["path"]
            training_notebook = execute("02_Training.ipynb")
        result = training_notebook["TRAINING_RESULT"]
        self.assertGreater(result["state"]["optimizer_updates"], 0)
        self.assertEqual(result["state"]["local_bundle_reload"], "passed_cpu")
        self.assertEqual(result["evaluation"]["test"]["overall"]["n"], 2)
        self.assertFalse(result["state"]["real_cross_runtime_or_gpu_validation"])
        self.assertEqual(before, {path.name: A.sha256_file(path) for path in originals.iterdir()})
        archive = training_notebook["FINAL_EXPORT"]
        restored = A.restore_to_new_directory(archive["path"], self.root / "restored")
        model, meta = TR.load_bundle(restored["model_bundle"], device="cpu")
        self.assertEqual(FC.resolve_contract(model)["n_features"], 78)
        self.assertEqual(meta["bundle_format_version"], 3)
        restored_work = Path(restored["destination"])
        with R.open_training_inputs(restored_work, split_registry=restored["split_registry_snapshot"]) as inputs:
            with patch.object(R, "_train_with_budget", side_effect=AssertionError("Completed phase must not train again")):
                resumed = R.run_training(inputs["train"], inputs["val"], inputs["test"], restored_work / "training",
                                         recipe=training_notebook["TRAIN_CONFIG"], device="cpu")
            self.assertTrue(resumed["resumed_completed_phase"])
            saved = C.read_json(restored_work / "training" / "training_state.json")
            saved["state"] = "failed"
            C.write_json(restored_work / "training" / "training_state.json", saved, overwrite=True)
            with patch.object(R, "_train_with_budget", side_effect=AssertionError("Saved model phase must not train again")):
                resumed_phase = R.run_training(inputs["train"], inputs["val"], inputs["test"], restored_work / "training",
                                               recipe=training_notebook["TRAIN_CONFIG"], device="cpu")
            self.assertTrue(resumed_phase["state"]["resumed_model_phase"])
        self.integration_report = {"kind": "synthetic_contract_only_not_sports_validation", "notebooks": ["01_Data_and_Evidence", "02_Training"],
            "extraction": "injected_fixture_no_video_decode", "environment": "injected_no_cuda_fixture", "training": "native_CPU_FP32",
            "n_train": 2, "n_val": 2, "n_test": 2, "T_max": 135, "n_features": 78, "d": 32, "epochs": 1,
            "optimizer_updates": result["state"]["optimizer_updates"], "portable_format": meta["bundle_format_version"],
            "workspace_sha256": archive["sha256"], "model_reload": "passed_cpu", "completed_resume": True,
            "model_phase_resume": True, "original_fixtures_unchanged": True, "real_CUDA_or_Colab": False}


if __name__ == "__main__":
    unittest.main()
