import copy
import hashlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch
from fencingly_v2 import epoch_checkpoint as E, train as TR, artifact_bundle as A
from fencingly_v2.augment import AugmentConfig
from portable_colab_fixtures import sample

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "agents" / "deep_colab_20260905"
torch.set_num_threads(1)


class SimulatedCut(RuntimeError):
    pass


def fixed_validation(model, data, device=None):
    return {"loss": .75, "acc": .5, "n_scored": len(data), "n_abstained": 0}


def clean_history(history):
    return [{key: value for key, value in row.items() if key != "sec"} for row in history]


def assert_tree_equal(test, first, second):
    if type(first) is torch.Tensor:
        test.assertTrue(torch.equal(first, second))
    elif isinstance(first, dict):
        test.assertEqual(set(first), set(second))
        for key in first:
            assert_tree_equal(test, first[key], second[key])
    elif isinstance(first, (list, tuple)):
        test.assertEqual(type(first), type(second))
        test.assertEqual(len(first), len(second))
        for a, b in zip(first, second):
            assert_tree_equal(test, a, b)
    else:
        test.assertEqual(first, second)


class EpochResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="epoch_fixture_", dir=HERE)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.train = [sample(f"train{i}", split="train", n=20, y=i % 2) for i in range(4)]
        self.val = [sample(f"val{i}", split="val", n=20, y=i % 2) for i in range(2)]
        self.kw = {"epochs": 4, "patience": 4, "bs": 2, "d": 8, "T_max": 24, "device": "cpu", "amp": False,
                   "seed": 13, "dropout": .2, "cfg": AugmentConfig(p_timewarp=0, p_camera=.2, p_crop_start=.3,
                   p_flip=.5, p_jitter=.2, p_dropout=.1), "num_workers": 0, "log": lambda *_: None}

    def fit(self, directory=None, resume=None, callback=None, **changes):
        kwargs = {**self.kw, **changes}
        return TR.train_model(self.train, self.val, checkpoint_dir=directory, resume_from=resume,
                              on_epoch_checkpoint=callback, **kwargs)

    def interrupt(self, directory, boundary=2, **changes):
        def cut(event):
            if event["next_epoch"] == boundary:
                raise SimulatedCut("synthetic epoch-boundary disconnection")
        with self.assertRaises(SimulatedCut):
            self.fit(directory, callback=cut, **changes)
        return E.latest_checkpoint(directory)

    def test_uninterrupted_vs_cut_resume_exact_weights_history_order_and_optimizer(self):
        random.seed(71)
        original_hash = TR.FC.sample_digest(self.train + self.val)
        full_model, full_history, full_norm = self.fit(self.root / "full")
        full_state = E.load(E.latest_checkpoint(self.root / "full"))["state"]
        cut = self.interrupt(self.root / "resumed", boundary=2)
        self.assertEqual(E.load(cut)["state"]["next_epoch"], 2)
        with patch.object(TR, "fit_normalizer", side_effect=AssertionError("resume must reuse the original normalizer")):
            with self.assertRaises(E.CheckpointError):
                self.fit(self.root / "resumed", resume=cut)
        resumed_model, resumed_history, resumed_norm = self.fit(self.root / "resumed", resume=cut)
        resumed_state = E.load(E.latest_checkpoint(self.root / "resumed"))["state"]
        assert_tree_equal(self, full_model.state_dict(), resumed_model.state_dict())
        self.assertEqual(clean_history(full_history), clean_history(resumed_history))
        assert_tree_equal(self, full_state["optimizer"], resumed_state["optimizer"])
        assert_tree_equal(self, full_state["scheduler"], resumed_state["scheduler"])
        assert_tree_equal(self, full_state["scaler"], resumed_state["scaler"])
        assert_tree_equal(self, full_state["rng"], resumed_state["rng"])
        self.assertEqual(TR._normalizer_dict(full_norm), TR._normalizer_dict(resumed_norm))
        self.assertEqual(TR.FC.sample_digest(self.train + self.val), original_hash)
        self.assertEqual(resumed_model.train_info["resumed_from_epoch"], 2)
        self.assertEqual(resumed_model.train_info["optimizer_updates"], 8)

    def test_checkpoint_writing_and_callback_rng_do_not_change_training(self):
        plain, history, _ = self.fit()
        def noisy_callback(event):
            torch.rand(5)
            np.random.random(5)
            random.random()
        checked, checked_history, _ = self.fit(self.root / "with_checkpoints", callback=noisy_callback)
        assert_tree_equal(self, plain.state_dict(), checked.state_dict())
        self.assertEqual(clean_history(history), clean_history(checked_history))

    def test_resume_rejects_data_labels_masks_selection_and_configuration_mismatch(self):
        path = self.interrupt(self.root / "checkpoints", boundary=1)
        for changes in ({"epochs": 5}, {"bs": 1}, {"T_max": 20}, {"lr": .003}, {"patience": 3}, {"seed": 14}, {"eval_every": 2}):
            with self.subTest(changes=changes), self.assertRaises(E.CheckpointError):
                self.fit(resume=path, **changes)
        for mutate in (lambda s: s.update(y=1 - s["y"]), lambda s: s["poses"].__setitem__((0, 0, 0, 0), .99),
                       lambda s: s["light_observed"].__setitem__((0, 0), False),
                       lambda s: s.update(selection={"split_selection_sha256": "different"})):
            before = copy.deepcopy(self.train)
            mutate(self.train[0])
            with self.assertRaises(E.CheckpointError):
                self.fit(resume=path)
            self.train = before

    def test_worker_rng_and_optuna_resume_are_not_claimed(self):
        with self.assertRaisesRegex(E.CheckpointError, "num_workers=0"):
            self.fit(self.root / "workers", num_workers=1)
        with self.assertRaisesRegex(E.CheckpointError, "Optuna"):
            self.fit(self.root / "trial", trial=object())

    def test_early_stop_checkpoint_preserves_best_and_does_not_continue(self):
        with patch.object(TR, "evaluate", fixed_validation):
            full, history, _ = self.fit(self.root / "full", patience=1)
            path = self.interrupt(self.root / "stopped", boundary=2, patience=1)
            state = E.load(path)["state"]
            self.assertEqual(state["stop_reason"], "early_stopped")
            self.assertEqual(state["best_epoch"], 0)
            self.assertTrue(any(not torch.equal(state["current"][key], state["best_state"][key]) for key in state["current"]))
            resumed, resumed_history, _ = self.fit(self.root / "stopped", resume=path, patience=1)
        assert_tree_equal(self, full.state_dict(), resumed.state_dict())
        self.assertEqual(clean_history(history), clean_history(resumed_history))
        self.assertEqual(len(resumed_history), 2)
        self.assertEqual(resumed.train_info["optimizer_updates"], 4)

    def test_no_validation_continues_same_onecycle_plan(self):
        self.val = []
        full, history, _ = self.fit(self.root / "full")
        path = self.interrupt(self.root / "cut", boundary=2)
        resumed, resumed_history, _ = self.fit(self.root / "cut", resume=path)
        assert_tree_equal(self, full.state_dict(), resumed.state_dict())
        self.assertEqual(clean_history(history), clean_history(resumed_history))
        self.assertIsNone(resumed.train_info["best_val_loss"])

    def test_all_invalid_training_commits_terminal_zero_update_state(self):
        for item in self.train:
            item["poses"][..., 2] = 0
        model, history, _ = self.fit(self.root / "invalid")
        path = E.latest_checkpoint(self.root / "invalid")
        self.assertEqual(E.load(path)["state"]["stop_reason"], "no_valid_training")
        resumed, resumed_history, _ = self.fit(self.root / "invalid", resume=path)
        self.assertEqual(history, [])
        self.assertEqual(resumed_history, [])
        self.assertEqual(resumed.train_info["optimizer_updates"], 0)
        assert_tree_equal(self, model.state_dict(), resumed.state_dict())

    def test_all_invalid_validation_does_not_invent_best_or_change_resume(self):
        for item in self.val:
            item["poses"][..., 2] = 0
        full, history, _ = self.fit(self.root / "full")
        path = self.interrupt(self.root / "cut", boundary=2)
        resumed, resumed_history, _ = self.fit(self.root / "cut", resume=path)
        self.assertEqual(clean_history(history), clean_history(resumed_history))
        self.assertTrue(all(row["val_loss"] is None for row in history))
        self.assertIsNone(resumed.train_info["best_val_loss"])
        assert_tree_equal(self, full.state_dict(), resumed.state_dict())

    def test_cuda_resume_requires_explicit_experimental_switch_before_allocation(self):
        with self.assertRaisesRegex(E.CheckpointError, "experimental"):
            self.fit(resume=self.root / "not_loaded.epoch.zip", device="cuda")

    def test_completed_checkpoint_is_read_only_no_additional_epochs(self):
        full, history, _ = self.fit(self.root / "done")
        path = E.latest_checkpoint(self.root / "done")
        before = {item.name: A.sha256_file(item) for item in path.parent.iterdir()}
        again, repeated, _ = self.fit(self.root / "done", resume=path)
        self.assertEqual(before, {item.name: A.sha256_file(item) for item in path.parent.iterdir()})
        self.assertEqual(clean_history(history), clean_history(repeated))
        assert_tree_equal(self, full.state_dict(), again.state_dict())

    def test_atomic_failure_keeps_previous_committed_checkpoint(self):
        path = self.interrupt(self.root / "cut", boundary=1)
        before = A.sha256_file(path)
        with patch.object(E.os, "link", side_effect=OSError("atomic publish unavailable")):
            with self.assertRaisesRegex(E.CheckpointError, "Atomic"):
                self.fit(self.root / "cut", resume=path)
        self.assertEqual(A.sha256_file(path), before)
        self.assertEqual(E.latest_checkpoint(self.root / "cut"), path)

    def test_well_formed_container_with_invalid_optimizer_history_or_rng_is_rejected(self):
        original = self.interrupt(self.root / "cut", boundary=1)
        checkpoint = E.load(original)
        alterations = {
            "negative_moment": lambda s: s["optimizer"]["state"][0]["exp_avg_sq"].fill_(-1),
            "bad_step_type": lambda s: s["optimizer"]["state"][0].update(step=torch.tensor(True)),
            "scheduler_plan": lambda s: s["scheduler"].update(total_steps=999),
            "patience": lambda s: s.update(bad=99),
            "best_missing": lambda s: s.update(best_state=None),
            "history": lambda s: s["history"][0].update(optimizer_updates=99),
            "rng": lambda s: s["rng"]["numpy"].update(position=1000),
        }
        for name, alter in alterations.items():
            state = copy.deepcopy(checkpoint["state"])
            alter(state)
            path = E.save(self.root / name, checkpoint["binding"], state)
            with self.subTest(name=name), self.assertRaises(E.CheckpointError):
                self.fit(resume=path)

    def test_object_payload_is_rejected_without_reducing_it(self):
        class Forbidden:
            def __reduce__(self):
                raise AssertionError("No object pickle may execute")
        with self.assertRaises(E.CheckpointError):
            E._pack({"x": Forbidden()}, {}, [0])

    def test_all_invalid_with_supplied_normalizer_preserves_skips_and_schedule(self):
        normalizer = TR.fit_normalizer(self.train)
        for item in self.train:
            item["poses"][..., 2] = 0
        full, history, _ = self.fit(self.root / "full", normalizer=normalizer)
        path = self.interrupt(self.root / "cut", boundary=2, normalizer=normalizer)
        resumed, resumed_history, _ = self.fit(self.root / "cut", resume=path, normalizer=normalizer)
        self.assertEqual(clean_history(history), clean_history(resumed_history))
        self.assertEqual(resumed.train_info["optimizer_updates"], 0)
        self.assertEqual(resumed.train_info["skipped_samples"], 16)
        assert_tree_equal(self, full.state_dict(), resumed.state_dict())

    def test_corrupt_payload_and_unknown_code_entry_are_rejected_without_pickle(self):
        path = self.interrupt(self.root / "cut", boundary=1)
        with zipfile.ZipFile(path) as archive:
            entries = {name: archive.read(name) for name in archive.namelist()}
        for name in ("corrupt", "code"):
            bad = self.root / f"{name}.epoch.zip"
            data = dict(entries)
            if name == "corrupt":
                data["tensors.bin"] = bytes([entries["tensors.bin"][0] ^ 1]) + entries["tensors.bin"][1:]
            else:
                data["run.py"] = b"raise RuntimeError('must not execute')"
            with zipfile.ZipFile(bad, "w") as archive:
                for member, payload in data.items():
                    archive.writestr(member, payload)
            with patch.object(torch, "load", side_effect=AssertionError("No pickle")), self.assertRaises(ValueError):
                E.load(bad)


if __name__ == "__main__":
    unittest.main()
