import copy
import io
import json
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from fencingly_v2 import dataset as D, infer as I, train as TR
from fencingly_v2.models import TemporalNet
from fencingly_v2.normalizer import FeatureNormalizer


torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)


def sample(n=32):
    p = np.zeros((n, 2, 17, 3), np.float32)
    p[..., 2] = 1
    xy = np.array([[0, -.28], [-.01, -.28], [.01, -.28], [-.02, -.27], [.02, -.27],
                   [-.025, -.18], [.025, -.18], [-.04, -.12], [.075, -.15], [-.04, -.08],
                   [.14, -.15], [-.02, 0], [.02, 0], [-.04, .13], [.07, .13], [-.06, .27], [.12, .27]], np.float32)
    for side in range(2):
        p[:, side, :, :2] = xy * np.array([1 if side == 0 else -1, 1]) + [0.3 if side == 0 else 0.7, .5]
        p[:, side, :, 0] += np.linspace(0, .04 if side == 0 else -.02, n)[:, None]
    lights = np.zeros((n, 4), np.float32)
    lights[-8:, :2] = 1
    return {"poses": p, "lights": lights, "audio": None, "pan": np.zeros(n, np.float32),
            "source": np.zeros((n, 2), np.uint8), "light_observed": np.ones((n, 4), bool),
            "dup": np.zeros(n, bool), "prepared": True, "y": 0,
            "boxes": np.tile(np.array([[.1, .1, .45, .9], [.55, .1, .9, .9]], np.float32), (n, 1, 1)),
            "meta": {"fps": 30., "size": [1280, 720], "clip_id": "synthetic", "f0": 0, "f1": n},
            "row": {"clip_id": "synthetic", "y": 0}}


def contract(names, t=24, weapon="foil"):
    from fencingly_v2.feature_contract import make_contract
    return make_contract(names, t, weapon=weapon, provenance={"origin": "synthetic_test_not_trained"})


def model_with_contract(names=None, t=24, **kwargs):
    names = names or ["L_signal", "R_signal"]
    kw = {"d": 8, "n_heads": 2, "n_tf_layers": 1, "tcn_dilations": (1, 3), "dropout": .37}
    kw.update(kwargs)
    torch.manual_seed(11)
    model = TemporalNet(len(names), **kw).eval()
    model.feature_names = list(names)
    model.feature_contract = contract(names, t)
    return model


def legacy_zip(path, extras=None):
    model = TemporalNet(2, d=8)
    ck = {"state_dict": model.state_dict(), "n_features": 2, "d": 8, "arch": "temporalnet", "model_kw": {}}
    data = io.BytesIO()
    torch.save(ck, data)
    with zipfile.ZipFile(path, "x") as z:
        z.writestr("model.pt", data.getvalue())
        z.writestr("meta.json", json.dumps({"n_features": 2, "d": 8, "feature_names": ["L_signal", "R_signal"]}))
        for name, value in (extras or {}).items():
            z.writestr(name, value)
    return model


class ModelContractTests(unittest.TestCase):
    def test_equivalent_tuple_feature_names_are_canonicalized(self):
        model = model_with_contract()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "tuple_names.zip"
            TR.save_bundle(path, model, {"feature_names": tuple(model.feature_names)})
            _, meta = TR.load_bundle(path, device="cpu")
            self.assertEqual(meta["feature_names"], model.feature_names)

    def test_legacy_bundle_is_not_silently_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "old.zip"
            legacy_zip(path)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with self.assertRaisesRegex(ValueError, "[Ll]egacy|contrato|version"):
                    TR.load_bundle(path, device="cpu")
            self.assertTrue(any("legacy" in str(w.message).lower() for w in caught))

    def test_zip_members_rejected_before_torch_load(self):
        for member in ("../escape.txt", "nested/model.pt", "C:/escape.txt", "unexpected.txt"):
            with self.subTest(member=member), tempfile.TemporaryDirectory() as td:
                path = Path(td) / "bad.zip"
                legacy_zip(path, {member: b"bad"})
                with patch.object(TR.torch, "load", side_effect=AssertionError("unsafe deserialization attempted")):
                    with self.assertRaises(ValueError):
                        TR.load_bundle(path, device="cpu")

    def test_zip_duplicate_members_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "duplicate.zip"
            legacy_zip(path)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with zipfile.ZipFile(path, "a") as z:
                    z.writestr("meta.json", "{}")
            with patch.object(TR.torch, "load", side_effect=AssertionError("unsafe deserialization attempted")):
                with self.assertRaises(ValueError):
                    TR.load_bundle(path, device="cpu")

    def test_roundtrip_preserves_nondefault_architecture_and_probabilities(self):
        model = model_with_contract()
        model.normalizer = FeatureNormalizer().fit([np.array([[1, 2], [3, 8]], np.float32)], model.feature_names)
        x = torch.randn(2, 24, 2)
        mask = torch.ones(2, 24)
        with torch.no_grad():
            before = model(x, mask)[0].softmax(-1)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.zip"
            TR.save_bundle(path, model)
            real_load = torch.load
            with patch.object(TR.torch, "load", wraps=real_load) as loading:
                loaded, meta = TR.load_bundle(path, device="cpu")
            self.assertIs(loading.call_args.kwargs.get("weights_only"), True)
        with torch.no_grad():
            after = loaded(x, mask)[0].softmax(-1)
        torch.testing.assert_close(before, after, rtol=0, atol=0)
        self.assertEqual(len(loaded.tf.layers), 1)
        self.assertEqual(loaded.tf.layers[0].self_attn.num_heads, 2)
        self.assertEqual(loaded.head[0].p, .37)
        self.assertEqual(meta["model_kw"]["tcn_dilations"], [1, 3])
        self.assertEqual(meta["feature_contract"]["temporal"]["T_max"], 24)
        self.assertEqual(loaded.feature_names, model.feature_names)
        np.testing.assert_array_equal(loaded.normalizer.center, model.normalizer.center)

    def test_save_never_overwrites_existing_bundle(self):
        model = model_with_contract()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "keep.zip"
            path.write_bytes(b"do not replace")
            with self.assertRaises(FileExistsError):
                TR.save_bundle(path, model)
            self.assertEqual(path.read_bytes(), b"do not replace")

    def test_save_rejects_unknown_training_contract(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError, "contract|contrato"):
                TR.save_bundle(Path(td) / "unknown.zip", TemporalNet(2, d=8))

    def test_inference_rejects_missing_contract_even_when_feature_count_matches(self):
        s = sample()
        X, _, names, _ = D.to_features(s)
        model = TemporalNet(X.shape[1], d=8).eval()
        model.feature_names = names
        with self.assertRaisesRegex(ValueError, "contract|contrato|legacy|Legacy"):
            I.model_probs(model, s)

    def test_inference_rejects_names_order_and_size_mismatch(self):
        from fencingly_v2 import feature_contract as FC
        for bad_names, width in ((["R_signal", "L_signal"], 2), (["L_signal", "wrong"], 2), (["L_signal", "R_signal"], 3)):
            with self.subTest(names=bad_names, width=width):
                model = model_with_contract()
                with self.assertRaises(ValueError):
                    FC.validate_features(np.ones((8, width), np.float32), bad_names, model.feature_contract)
        s = sample()
        real_names = D.to_features(s)[2]
        model = model_with_contract(list(reversed(real_names)))
        with self.assertRaisesRegex(ValueError, "feature_names|orden"):
            I.model_probs(model, s)

    def test_inference_uses_bundle_window_and_post_tta_temperature(self):
        s = sample(9)
        real_names = D.to_features(s)[2]
        class Recorder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.tensor(0.))
                self.n_features = len(real_names)
                self.feature_names = real_names
                self.feature_contract = contract(self.feature_names, 7)
                self.meta = {"temperature": 2.0}
                self.shapes = []

            def forward(self, x, mask):
                self.shapes.append(tuple(x.shape))
                logits = torch.tensor([[0., 4.]] if len(self.shapes) == 1 else [[2., 0.]], device=x.device)
                return logits, mask / mask.sum(-1, keepdim=True)

        model = Recorder()
        p, att, _ = I.model_probs(model, s)
        raw = (torch.tensor([0., 4.]).softmax(0).numpy() + torch.tensor([0., 2.]).softmax(0).numpy()) / 2
        expected = np.sqrt(raw) / np.sqrt(raw).sum()
        np.testing.assert_allclose(p, expected, atol=1e-7, rtol=0)
        self.assertEqual(model.shapes, [(1, 7, len(real_names)), (1, 7, len(real_names))])
        self.assertEqual(len(att), 7)
        with self.assertRaises(ValueError):
            I.model_probs(model, {}, T_max=135)

    def test_contract_provenance_and_same_width_semantic_mismatch(self):
        from fencingly_v2 import feature_contract as FC
        c = contract(["L_signal", "R_signal"])
        self.assertIn("features.py", c["provenance"]["source_sha256"])
        self.assertEqual(len(c["provenance"]["source_sha256"]["features.py"]), 64)
        for key, value in (("feature_schema_version", "legacy-anisotropic"), ("aspect_convention", "x/W,y/H"),
                           ("context_names", ["invented"]), ("training_intent", "pre_touch_prediction")):
            with self.subTest(key=key):
                broken = copy.deepcopy(c)
                broken[key] = value
                with self.assertRaises(ValueError):
                    FC.validate_contract(broken)

    def test_legacy_opt_in_does_not_guess_or_launder_contract(self):
        from fencingly_v2 import feature_contract as FC
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "legacy.zip"
            legacy_zip(path)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model, _ = TR.load_bundle(path, device="cpu", allow_legacy=True)
                with self.assertRaises(ValueError):
                    FC.resolve_contract(model, allow_legacy=True)
                c = contract(["L_signal", "R_signal"], 8)
                model, _ = TR.load_bundle(path, device="cpu", allow_legacy=True, legacy_contract=c)
                with self.assertRaises(ValueError):
                    FC.resolve_contract(model)
                self.assertEqual(FC.resolve_contract(model, allow_legacy=True)["temporal"]["T_max"], 8)
            with self.assertRaises(ValueError):
                TR.save_bundle(Path(td) / "laundered.zip", model)

    def test_archive_size_limit_and_symlink_rejected_before_deserialization(self):
        import stat
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            legacy_zip(root / "large.zip")
            with patch.dict(TR.BUNDLE_ENTRY_LIMITS, {"model.pt": 256}), patch.object(TR.torch, "load") as load:
                with self.assertRaisesRegex(ValueError, "tamano|grande|Limite"):
                    TR.load_bundle(root / "large.zip", device="cpu")
                load.assert_not_called()
            with zipfile.ZipFile(root / "link.zip", "x") as z:
                z.writestr("meta.json", "{}")
                link = zipfile.ZipInfo("model.pt")
                link.create_system = 3; link.external_attr = (stat.S_IFLNK | 0o777) << 16
                z.writestr(link, "elsewhere")
            with patch.object(TR.torch, "load") as load:
                with self.assertRaises(ValueError):
                    TR.load_bundle(root / "link.zip", device="cpu")
                load.assert_not_called()

    def test_nested_torch_archive_has_uncompressed_budget(self):
        model = model_with_contract()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.zip"
            TR.save_bundle(path, model)
            import hashlib
            with zipfile.ZipFile(path) as z:
                payloads = {n: z.read(n) for n in z.namelist()}
            nested = io.BytesIO()
            with zipfile.ZipFile(nested, "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr("archive/data/0", bytes(300_000))
            payloads["model.pt"] = nested.getvalue()
            meta = json.loads(payloads["meta.json"])
            meta["artifact_sha256"]["model.pt"] = hashlib.sha256(payloads["model.pt"]).hexdigest()
            payloads["meta.json"] = json.dumps(meta).encode()
            bad = Path(td) / "nested.zip"
            with zipfile.ZipFile(bad, "x") as z:
                for name, data in payloads.items():
                    z.writestr(name, data)
            with patch.dict(TR.BUNDLE_ENTRY_LIMITS, {"model.pt": 100_000}), patch.object(TR.torch, "load", side_effect=AssertionError("torch called before nested size validation")):
                with self.assertRaisesRegex(ValueError, "tamano|grande|Limite|limite"):
                    TR.load_bundle(bad, device="cpu")

    def test_normalizer_order_mismatch_rejected_on_save_and_load(self):
        import hashlib
        model = model_with_contract()
        model.normalizer = FeatureNormalizer().fit([np.array([[0, 1], [1, 2]], np.float32)], model.feature_names)
        with tempfile.TemporaryDirectory() as td:
            good = Path(td) / "good.zip"
            TR.save_bundle(good, model)
            model.normalizer.names.reverse()
            with self.assertRaises(ValueError):
                TR.save_bundle(Path(td) / "wrong.zip", model)
            with zipfile.ZipFile(good) as z:
                payloads = {n: z.read(n) for n in z.namelist()}
            norm = json.loads(payloads["normalizer.json"]); norm["names"].reverse()
            payloads["normalizer.json"] = json.dumps(norm).encode()
            meta = json.loads(payloads["meta.json"])
            meta["artifact_sha256"]["normalizer.json"] = hashlib.sha256(payloads["normalizer.json"]).hexdigest()
            payloads["meta.json"] = json.dumps(meta).encode()
            with zipfile.ZipFile(Path(td) / "bad.zip", "x") as z:
                for name, data in payloads.items():
                    z.writestr(name, data)
            with self.assertRaises(ValueError):
                TR.load_bundle(Path(td) / "bad.zip", device="cpu")

    def test_other_existing_architecture_roundtrip(self):
        from fencingly_v2.models_zoo import build_model
        names = ["L_signal", "R_signal"]
        kw = {"d": 8, "n_layers": 1, "dropout": .29}
        model = build_model("gru", 2, names=names, **kw).eval()
        model.arch_name = "gru"; model.model_kw = kw; model.feature_names = names
        model.feature_contract = contract(names, 8)
        x = torch.randn(1, 8, 2); mask = torch.ones(1, 8)
        with torch.no_grad():
            expected = model(x, mask)[0]
        with tempfile.TemporaryDirectory() as td:
            TR.save_bundle(Path(td) / "gru.zip", model)
            loaded, _ = TR.load_bundle(Path(td) / "gru.zip", device="cpu")
        with torch.no_grad():
            actual = loaded(x, mask)[0]
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)

    def test_report_and_inference_share_window_normalizer_and_temperature(self):
        s = sample()
        X, _, names, _ = D.to_features(s)
        model = model_with_contract(names, t=24)
        model.normalizer = FeatureNormalizer().fit([X], names)
        model.meta = {"temperature": 2.5}
        expected = I.model_probs(model, s)[0]
        report = TR.report(model, [s], device="cpu")
        self.assertAlmostEqual(report["per_clip"][0]["p_right"], float(expected[1]), places=7)
        self.assertEqual(report["temperature"], 2.5)
        with self.assertRaises(ValueError):
            TR.report(model, [s], T_max=90, device="cpu")

    def test_legacy_prepared_store_sample_is_rejected_by_current_model(self):
        s = sample()
        s["meta"]["store_legacy_unverified"] = True
        X, _, names, _ = D.to_features(s)
        model = model_with_contract(names)
        with self.assertRaises(ValueError):
            I.model_probs(model, s)


class RuntimeCompatibilityTests(unittest.TestCase):
    def test_forged_semantic_source_digest_is_rejected(self):
        from fencingly_v2 import feature_contract as FC
        for name in ("features.py", "context.py", "normalizer.py", "sample_time.py", "dataset.py"):
            with self.subTest(source=name):
                model = model_with_contract()
                model.feature_contract["provenance"]["source_sha256"][name] = "0" * 64
                with self.assertRaisesRegex(ValueError, "runtime|compatib|semanti"):
                    FC.resolve_contract(model)

    def test_runtime_function_or_constant_change_is_rejected(self):
        from fencingly_v2 import feature_contract as FC, features as F
        model = model_with_contract()
        original = F.pair_features

        def changed(*args, **kwargs):
            X, mask, names = original(*args, **kwargs)
            return X * 2, mask, names

        for name, value in (("pair_features", changed), ("ASPECT_DEFAULT", 1.0)):
            with self.subTest(binding=name), patch.object(F, name, value):
                with self.assertRaisesRegex(ValueError, "runtime|compatib|semanti"):
                    FC.resolve_contract(model)

    def test_runtime_binding_attestation_required(self):
        from fencingly_v2 import feature_contract as FC
        model = model_with_contract()
        model.feature_contract.pop("compatibility", None)
        with self.assertRaisesRegex(ValueError, "runtime|compatib"):
            FC.resolve_contract(model)

    def test_attribute_and_metadata_contracts_cannot_disagree(self):
        from fencingly_v2 import feature_contract as FC
        model = model_with_contract()
        model.meta = {"feature_contract": copy.deepcopy(model.feature_contract)}
        model.meta["feature_contract"]["provenance"]["source_sha256"]["features.py"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "contract|contrato|runtime|compatib"):
            FC.resolve_contract(model)

    def test_training_driver_provenance_is_not_the_inference_gate(self):
        from fencingly_v2 import feature_contract as FC
        model = model_with_contract()
        model.feature_contract["provenance"]["source_sha256"]["train.py"] = "0" * 64
        c = FC.resolve_contract(model)
        self.assertNotIn("train.py", c["compatibility"]["semantic_source_sha256"])
        self.assertIn("train.py", c["provenance"]["source_sha256"])

    def test_training_documentation_can_change_but_tensor_path_cannot(self):
        from fencingly_v2 import feature_contract as FC
        model = model_with_contract()
        with patch.object(TR, "__doc__", "Documentation-only change"):
            FC.resolve_contract(model)
        original = TR.SeqData.features

        def changed(data, i, flip=False):
            X, y = original(data, i, flip)
            return X * 2, y

        with patch.object(TR.SeqData, "features", changed):
            with self.assertRaisesRegex(ValueError, "runtime|compatib"):
                FC.resolve_contract(model)

    def test_tampered_runtime_provenance_rejected_before_deserialization(self):
        model = model_with_contract()
        with tempfile.TemporaryDirectory() as td:
            good = Path(td) / "good.zip"
            TR.save_bundle(good, model)
            with zipfile.ZipFile(good) as z:
                payloads = {name: z.read(name) for name in z.namelist()}
            meta = json.loads(payloads["meta.json"])
            meta["feature_contract"]["provenance"]["source_sha256"]["features.py"] = "0" * 64
            payloads["meta.json"] = json.dumps(meta).encode()
            with zipfile.ZipFile(Path(td) / "tampered.zip", "x") as z:
                for name, data in payloads.items():
                    z.writestr(name, data)
            with patch.object(TR, "_load_weights", side_effect=AssertionError("deserialization preceded runtime validation")):
                with self.assertRaisesRegex(ValueError, "runtime|compatib|semanti"):
                    TR.load_bundle(Path(td) / "tampered.zip", device="cpu")

    def test_unvalidated_cross_environment_contract_is_explicitly_rejected(self):
        from fencingly_v2 import feature_contract as FC
        model = model_with_contract()
        model.feature_contract["compatibility"]["python_bytecode_format"] = "different_unvalidated_runtime"
        with self.assertRaisesRegex(ValueError, "runtime|compatib"):
            FC.resolve_contract(model)

    def test_valid_runtime_contract_roundtrip(self):
        from fencingly_v2 import feature_contract as FC
        model = model_with_contract()
        x = torch.randn(1, 24, 2); mask = torch.ones(1, 24)
        with torch.no_grad():
            before = model(x, mask)[0].softmax(-1)
        with tempfile.TemporaryDirectory() as td:
            TR.save_bundle(Path(td) / "valid.zip", model)
            loaded, meta = TR.load_bundle(Path(td) / "valid.zip", device="cpu")
        self.assertEqual(meta["feature_contract"]["compatibility"], FC.runtime_compatibility())
        with torch.no_grad():
            after = loaded(x, mask)[0].softmax(-1)
        torch.testing.assert_close(before, after, rtol=0, atol=0)


class SplitSelectionTests(unittest.TestCase):
    def test_load_split_missing_unknown_or_unavailable_fails_before_loading(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, index = export_fixture(root)
            frame = pd.read_csv(index)
            for i, (data, requested) in enumerate(((frame.drop(columns="split"), "test"), (frame, "unknown"),
                                                   (frame, "val"), (frame.assign(split="unknown"), "train"),
                                                   (frame.assign(split=None), "train"))):
                with self.subTest(requested=requested, variant=i):
                    path = root / f"index-{i}.csv"; data.to_csv(path, index=False)
                    with patch.object(TR.D, "load_sample", side_effect=AssertionError("sample loaded before split validation")):
                        with self.assertRaisesRegex(ValueError, "split|particion"):
                            TR.load_split(path, root, requested)
            all_path = root / "exploratory.csv"; frame.drop(columns="split").to_csv(all_path, index=False)
            self.assertEqual(len(TR.load_split(all_path, root, None)), 1)
            self.assertEqual(len(TR.load_split(index, root, "train")), 1)

    def test_store_indices_requires_known_present_split(self):
        import pandas as pd
        from fencingly_v2 import store as S
        store = object.__new__(S.Store)
        store.N = 2
        for frame, requested in ((pd.DataFrame({"clip_id": ["a", "b"]}), "test"),
                                 (pd.DataFrame({"split": ["train", "val"]}), "unknown"),
                                 (pd.DataFrame({"split": ["train", "val"]}), "test"),
                                 (pd.DataFrame({"split": ["train", None]}), "train")):
            with self.subTest(requested=requested, columns=list(frame)):
                store.meta = frame
                with self.assertRaisesRegex(ValueError, "split|particion"):
                    store.indices(requested)
                np.testing.assert_array_equal(store.indices(None), [0, 1])
        store.meta = pd.DataFrame({"split": ["train", "val"]})
        np.testing.assert_array_equal(store.indices("val"), [1])

    def test_report_exposes_actual_splits_without_claiming_independence(self):
        s0, s1 = sample(), sample()
        s0["row"] = {"clip_id": "a", "split": "train", "tournament_id": "T1", "y": 0}
        s1["row"] = {"clip_id": "b", "split": "test", "tournament_id": "T2", "y": 0}
        names = D.to_features(s0)[2]
        model = model_with_contract(names)
        result = TR.report(model, [s0, s1], device="cpu")
        diag = result["split_diagnostics"]
        self.assertEqual(diag["counts"], {"train": 1, "test": 1})
        self.assertEqual(diag["independence"], "not_established")
        self.assertEqual(diag["mode"], "exploratory_mixed_splits")
        self.assertEqual([r["split"] for r in result["per_clip"]], ["train", "test"])
        missing = TR.report(model, [sample()], device="cpu")["split_diagnostics"]
        self.assertEqual(missing["unlabeled_count"], 1)
        self.assertEqual(missing["independence"], "not_established")
        empty = TR.report(model, [], device="cpu")["split_diagnostics"]
        self.assertEqual(empty["counts"], {})
        self.assertEqual(empty["independence"], "not_established")

    def test_training_rejects_shared_clip_before_optimizer_or_fit(self):
        s = sample()
        with patch.object(TR, "fit_normalizer", side_effect=AssertionError("training started before overlap validation")):
            with self.assertRaisesRegex(ValueError, "split|compartid|overlap|particion"):
                TR.train_model([s], [s], epochs=1, device="cpu", log=lambda *args: None)


class JudgeTests(unittest.TestCase):
    def prepared(self, n=2, coverage=(1., 1.), red=10, green=11):
        return {"sample": sample(), "coverage": coverage, "frames": [],
                "lights": {"n_valid_lights": n, "touch_lights": {"red_L": red, "green_R": green},
                           "dt_ms_green_minus_red": 33., "first_light": "red_L", "t_touch_s": 1., "quality_flags": []}}

    def run_judge(self, prepared, **kwargs):
        rules = {"decision": "left", "confidence": .9, "explanation": "detector hypothesis"}
        with patch.object(I, "process_new_clip", return_value=prepared), \
             patch.object(I.RF, "sample_features", return_value=(np.ones((12, 2)), np.ones(12), ["a", "b"])), \
             patch("fencingly_v2.rules_fie_v3.referee", return_value=rules):
            return I.judge("synthetic.mp4", None, object(), **kwargs)

    def test_no_model_two_lights_abstains(self):
        result = self.run_judge(self.prepared())
        self.assertIsNone(result["decision"])
        self.assertIsNone(result["p_right"])
        self.assertIn("model_unavailable", result["diagnostics"]["flags"])

    def test_no_lights_does_not_invent_touch(self):
        result = self.run_judge(self.prepared(0, red=None, green=None))
        self.assertIsNone(result["decision"])
        self.assertIsNone(result["p_right"])
        self.assertIn("no_valid_lights", result["diagnostics"]["flags"])

    def test_mismatched_lights_abstains(self):
        result = self.run_judge(self.prepared(1))
        self.assertIsNone(result["decision"])
        self.assertIn("lights_count_mismatch", result["diagnostics"]["flags"])

    def test_one_valid_light_is_apparatus_not_model(self):
        result = self.run_judge(self.prepared(1, green=None))
        self.assertEqual(result["decision"], "izquierda")
        self.assertIsNone(result["p_right"])

    def test_epee_two_lights_is_not_binary_priority(self):
        result = self.run_judge(self.prepared(), weapon="epee")
        self.assertIsNone(result["decision"])
        self.assertEqual(result["diagnostics"]["apparatus_outcome"], "double_signal")
        self.assertIsNone(result["reglas"])

    def test_sabre_does_not_use_foil_rules(self):
        result = self.run_judge(self.prepared(), weapon="sabre")
        self.assertIsNone(result["reglas"])
        self.assertIn("foil_rules_disabled", result["diagnostics"]["flags"])

    def test_rules_use_observed_touch_frame_not_assumed_window_end(self):
        s = sample(40)
        s["meta"]["t_touch_s"] = .5
        result = {"decision": "left", "confidence": .5, "explanation": "hypothesis"}
        with patch("fencingly_v2.rules_fie_v3.referee", return_value=result) as referee:
            I._foil_rules(s, self.prepared()["lights"])
            self.assertEqual(referee.call_args.args[3]["touch_frame"], 15)
        with patch("fencingly_v2.rules_fie_v3.referee", return_value=result):
            with self.assertRaises(ValueError):
                I._foil_rules(sample(40), self.prepared()["lights"])

    def test_low_pose_coverage_reported(self):
        result = self.run_judge(self.prepared(coverage=(.2, .9)))
        self.assertIn("low_pose_coverage", result["diagnostics"]["flags"])

    def test_generic_light_detector_used(self):
        from fencingly_v2 import lights_generic as LG
        with patch.object(LG, "analyze_any", return_value={"f_touch": None}) as generic, \
             patch.object(I.L, "analyze", side_effect=AssertionError("FIE-only detector called")):
            result = I.process_new_clip("synthetic.mp4", object())
        generic.assert_called_once()
        self.assertIn("error", result)

    def test_generic_processing_keeps_actual_window_and_light_provenance(self):
        n = 16
        s = sample(n)
        r = {"f_touch": 4, "t_touch_s": 4 / 30., "fps": 30., "size": [8, 8], "n_frames": 24,
             "n_valid_lights": 2, "touch_lights": {"red_L": 4 / 30., "green_R": 5 / 30.}, "source": "generic"}
        out = {"poses": s["poses"], "boxes": s["boxes"], "source": np.zeros((n, 2), np.uint8),
               "meta": {"coverage": [1., 1.], "cuts": []}, "_frames": [np.zeros((8, 8, 3), np.uint8) for _ in range(n)]}
        with patch.object(I.LG, "analyze_any", return_value=r), patch.object(I.L, "window", return_value=(2, 22)), \
             patch.object(I.P, "extract_clip", return_value=out), patch.object(I.PL, "estimate_pan_segmented", return_value=np.zeros(n)), \
             patch.object(I.DD, "duplicate_frames_v2", return_value=(np.zeros(n, bool), {"mode": "irregular"})):
            result = I.process_new_clip("synthetic.mp4", object())
        actual = result["sample"]
        self.assertEqual(actual["meta"]["f1"], 18)
        self.assertEqual(actual["meta"]["f1_requested"], 22)
        self.assertEqual(actual["meta"]["light_channels_source"], "touch_onset_latched")
        self.assertIn("decode_truncated", actual["meta"]["time_flags"])
        self.assertEqual(actual["lights"].shape, (16, 4))
        np.testing.assert_array_equal(actual["light_observed"], False)
        np.testing.assert_array_equal(actual["time_s"], (2 + np.arange(n)) / 30.)

    def test_invalid_light_onset_cannot_become_touch(self):
        result = self.run_judge(self.prepared(1, red=float("nan"), green=None), weapon="foil")
        self.assertIsNone(result["decision"])
        self.assertIn("invalid_light_onset", result["diagnostics"]["flags"])

    def test_model_tie_abstains_and_foil_hypothesis_is_marked(self):
        model = model_with_contract()
        with patch.object(I, "process_new_clip", return_value=self.prepared()), \
             patch.object(I, "model_probs", return_value=(np.array([.5, .5]), np.ones(4) / 4, model.feature_names)), \
             patch.object(I, "_foil_rules", return_value={"decision": "left", "confidence": .9, "explanation": "hypothesis"}):
            result = I.judge("synthetic.mp4", model, object(), weapon="foil")
        self.assertIsNone(result["decision"])
        self.assertIn("model_tie_or_low_confidence", result["diagnostics"]["flags"])
        self.assertEqual(result["diagnostics"]["rules_status"], "experimental_detector_hypothesis_not_gold")

    def test_incompatible_weapon_or_low_coverage_never_runs_model(self):
        model = model_with_contract()
        for weapon, prepared in (("epee", self.prepared()), ("sabre", self.prepared()), ("foil", self.prepared(coverage=(.1, 1.)))):
            with self.subTest(weapon=weapon), patch.object(I, "process_new_clip", return_value=prepared), \
                 patch.object(I, "model_probs", side_effect=AssertionError("must not classify")) as predict, \
                 patch.object(I, "_foil_rules", return_value={}):
                result = I.judge("synthetic.mp4", model, object(), weapon=weapon)
                self.assertIsNone(result["decision"])
                predict.assert_not_called()


def export_fixture(root, n=32, analysis_touch_frame=None):
    import pandas as pd
    s = sample(n)
    s["prepared"] = False
    s["meta"].update(size=[640, 480], fps=25., f0=10, f1=10 + n, t_touch_s=(10 + n - 8) / 25.)
    if analysis_touch_frame is not None:
        s["meta"]["analysis_touch_frame"] = analysis_touch_frame
    s["source"] = np.zeros((n, 2), np.uint8)
    s["pan"] = np.linspace(0., .02, n, dtype=np.float32)
    s["light_observed"] = np.ones((n, 4), bool)
    path = root / "synthetic.npz"
    np.savez_compressed(path, poses=s["poses"], lights=s["lights"], boxes=s["boxes"], source=s["source"],
                        pan=s["pan"], dup=s["dup"], light_observed=s["light_observed"], meta_json=json.dumps(s["meta"]))
    index = root / "index.csv"
    pd.DataFrame([{"clip_id": "synthetic", "status": "ok", "y": 0, "label_ok": True, "coverage_L": 1., "coverage_R": 1.,
                   "split": "train", "weapon": "foil"}]).to_csv(index, index=False)
    return path, index


class StoreContractTests(unittest.TestCase):
    def test_store_preserves_aspect_time_metadata_and_masks(self):
        from fencingly_v2 import store as S, sample_time as ST, feature_contract as FC
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            npz, index = export_fixture(root)
            original = D.prepare_sample(D.load_sample(npz))
            S.build_store(index, root, root / "store", T_max=48, progress=False)
            with S.Store(root / "store") as store:
                restored = store.sample(0)
                self.assertEqual(restored["meta"]["size"], [640, 480])
                self.assertEqual(restored["meta"]["input_npz_sha256"], FC.file_sha256(npz))
                np.testing.assert_array_equal(restored["time_s"], original["time_s"])
                self.assertEqual(ST.sample_touch_frame(restored), ST.sample_touch_frame(original))
                for key in S.TIME_ARRAY_KEYS:
                    np.testing.assert_array_equal(restored["time_reliability"][key], original["time_reliability"][key])
                quantized = dict(original, poses=original["poses"].astype(np.float16).astype(np.float32))
                a, _, an, _ = D.to_features(quantized)
                b, _, bn, _ = D.to_features(restored)
                self.assertEqual(an, bn)
                np.testing.assert_allclose(a, b, atol=1e-6, rtol=0)
            with self.assertRaises(FileExistsError):
                S.build_store(index, root, root / "store", progress=False)

    def test_legacy_store_rejected_before_arrays_are_loaded(self):
        from fencingly_v2 import store as S
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "store.json").write_text(json.dumps({"N": 1, "T_max": 32, "fps": 30.}))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with self.assertRaisesRegex(ValueError, "Legacy"):
                    S.Store(root)
            self.assertTrue(caught)


class FeatureMaskIntegrityTests(unittest.TestCase):
    def observed(self, n=32):
        from fencingly_v2 import sample_time as ST
        s = sample(n)
        s["source"] = np.zeros((n, 2), np.uint8)
        s["light_observed"] = np.ones((n, 4), bool)
        s["time_s"] = np.arange(n, dtype=np.float64) / 30.
        s["meta"]["prepared_temporal_version"] = ST.TEMPORAL_VERSION
        return s

    def test_confidence_zero_coordinates_do_not_change_features_or_prediction(self):
        a = self.observed()
        a["poses"][8:18, 0, 9:11, 2] = 0
        b = copy.deepcopy(a)
        b["poses"][8:18, 0, 9:11, :2] = 10000
        xa, _, names, va = D.to_features(a)
        xb, _, nb, vb = D.to_features(b)
        self.assertEqual(names, nb)
        np.testing.assert_array_equal(va, vb)
        np.testing.assert_array_equal(xa, xb)
        model = model_with_contract(names, t=32)
        model.normalizer = TR.fit_normalizer([a])
        np.testing.assert_array_equal(I.model_probs(model, a)[0], I.model_probs(model, b)[0])

    def test_resampling_cannot_use_hidden_low_confidence_coordinates(self):
        a = self.observed()
        a["prepared"] = False; a["meta"]["fps"] = 25.; a.pop("time_s")
        a["poses"][5:11, 1, 9:11, 2] = 0
        b = copy.deepcopy(a); b["poses"][5:11, 1, 9:11, :2] = -10000
        pa = D.prepare(a)[0]; pb = D.prepare(b)[0]
        np.testing.assert_array_equal(pa, pb)
        np.testing.assert_array_equal(D.to_features(a)[0], D.to_features(b)[0])

    def test_camera_cut_does_not_create_velocity_or_contact(self):
        s = self.observed(40)
        s["poses"][:, :, :, :2] = s["poses"][0, :, :, :2]
        s["poses"][20:, :, :, 0] += .35
        s["meta"]["prepared_cuts"] = [20]
        data = D.to_feature_data(s)
        for name in ("L_hip_vx", "R_hip_vx", "L_wrist_speed", "R_wrist_speed", "dist_v", "contact_proxy"):
            k = data["names"].index(name)
            np.testing.assert_allclose(data["X"][:, k], 0., atol=1e-5, rtol=0, err_msg=name)
            self.assertFalse(data["feature_mask"][20, k], name)
        self.assertTrue(data["valid"][21])

    def test_missing_fencer_rows_are_not_pooled_or_used_for_scaling(self):
        a = self.observed()
        a["poses"][7:12, 1, [5, 6, 11, 12], 2] = 0
        b = copy.deepcopy(a); b["poses"][7:12, :, :, :2] = 1000
        xa, _, _, valid = D.to_features(a)
        self.assertFalse(valid[7:12].any())
        np.testing.assert_array_equal(xa, D.to_features(b)[0])
        data = TR.SeqData([a], T_max=40)
        _, mask, _, _ = data[0]
        np.testing.assert_array_equal(mask.numpy()[-32:], valid.astype(np.float32))
        na, nb = TR.fit_normalizer([a]), TR.fit_normalizer([b])
        np.testing.assert_array_equal(na.center, nb.center)
        np.testing.assert_array_equal(na.scale, nb.scale)
        self.assertEqual(na.stats["n_frames"], int(valid.sum()))

    def test_arms_are_optional_and_missing_values_have_feature_masks(self):
        s = self.observed()
        s["poses"][:, :, [7, 8, 9, 10], 2] = 0
        data = D.to_feature_data(s)
        self.assertTrue(data["valid"].all())
        self.assertEqual(data["feature_mask"].shape, data["X"].shape)
        self.assertEqual(len(data["names"]), 78)
        for name in ("L_arm_ext", "R_wrist_speed", "L_forearm_ang", "contact_proxy"):
            k = data["names"].index(name)
            self.assertFalse(data["feature_mask"][:, k].any(), name)
            np.testing.assert_array_equal(data["X"][:, k], 0.)
        self.assertTrue(data["feature_mask"][:, data["names"].index("L_stance_width")].all())

    def test_unobserved_filled_pose_is_masked_and_cannot_change_measurements(self):
        a = self.observed(); a["source"][8:12, 0] = 2
        b = copy.deepcopy(a); b["poses"][8:12, :, :, :2] = 1000
        da = D.to_feature_data(a); db = D.to_feature_data(b)
        self.assertFalse(da["valid"][8:12].any())
        self.assertFalse(da["feature_mask"][8:12].any())
        np.testing.assert_array_equal(da["X"], db["X"])

    def test_normalizer_uses_only_observed_cells_and_rezeros_missing_after_transform(self):
        s = self.observed()
        s["poses"][6:18, 0, 9:11, 2] = 0
        data = D.to_feature_data(s)
        norm = TR.fit_normalizer([s])
        k = data["names"].index("L_arm_ext")
        usable = data["feature_mask"][:, k] & data["valid"]
        self.assertEqual(norm.stats["valid_counts"][k], int(usable.sum()))
        self.assertAlmostEqual(float(norm.center[k]), float(np.median(data["X"][usable, k])), places=6)
        seq = TR.SeqData([s], normalizer=norm)
        x, _ = seq.features(0)
        np.testing.assert_array_equal(x[~data["feature_mask"]], 0.)

    def test_padding_preserves_masks_and_does_not_fabricate_last_frame(self):
        x = np.ones((5, 2), np.float32)
        valid = np.array([1, 0, 1, 0, 0], bool)
        xp, mask = D.pad_batch([x], 4, masks=[valid])
        np.testing.assert_array_equal(mask[0], [0, 1, 0, 0])
        np.testing.assert_array_equal(xp[0, mask[0] == 0], 0.)
        _, empty = D.pad_batch([np.empty((0, 2), np.float32)], 4)
        self.assertEqual(float(empty.sum()), 0.)

    def test_all_invalid_inference_abstains_without_calling_network(self):
        s = self.observed(); s["poses"][..., 2] = 0
        names = D.to_features(s)[2]
        model = model_with_contract(names, t=32)
        with patch.object(model, "forward", side_effect=AssertionError("network received empty mask")) as forward:
            p, att, returned = I.model_probs(model, s)
            self.assertIsNone(p); self.assertIsNone(att); self.assertEqual(returned, names)
            probs = TR.predict(model, TR.SeqData([s], T_max=32), device="cpu")
            self.assertTrue(np.isnan(probs).all())
            forward.assert_not_called()
        report = TR.report(model, [s], device="cpu")
        self.assertEqual(report["n_scored"], 0)
        self.assertEqual(report["n_abstained"], 1)
        self.assertIsNone(report["acc"])
        self.assertIsNone(report["per_clip"][0]["p_right"])

    def test_mixed_batches_skip_empty_masks_and_attention_excludes_invalid_rows(self):
        good = self.observed(); bad = copy.deepcopy(good); bad["poses"][..., 2] = 0
        good["poses"][10:14, 1, [5, 6, 11, 12], 2] = 0
        model = model_with_contract(D.to_features(good)[2], t=32)
        seen = []
        original = model.forward

        def checked(x, mask, *args, **kwargs):
            self.assertTrue(bool((mask.sum(1) > 0).all()))
            seen.append(len(x))
            return original(x, mask, *args, **kwargs)

        with patch.object(model, "forward", side_effect=checked):
            p = TR.predict(model, TR.SeqData([bad, good], T_max=32), device="cpu")
            self.assertTrue(np.isnan(p[0]).all()); self.assertTrue(np.isfinite(p[1]).all())
            _, att, _ = I.model_probs(model, good)
        self.assertTrue(seen)
        np.testing.assert_array_equal(att[10:14], 0.)

    def test_augmented_masks_and_values_ignore_confidence_zero_coordinates(self):
        from fencingly_v2.augment import AugmentConfig
        a = self.observed(40); a["poses"][6:18, 0, 9:11, 2] = 0
        b = copy.deepcopy(a); b["poses"][6:18, 0, 9:11, :2] = 10000
        cfg = AugmentConfig.none(); cfg.p_flip = 1.; cfg.p_timewarp = 1.; cfg.speed_range = (1.2, 1.2)
        cfg.p_camera = 1.; cfg.p_crop_start = 1.
        da = D.to_feature_data(a, cfg=cfg, rng=np.random.default_rng(7), y=0)
        db = D.to_feature_data(b, cfg=cfg, rng=np.random.default_rng(7), y=0)
        self.assertTrue(da["valid"].any())
        np.testing.assert_array_equal(da["valid"], db["valid"])
        np.testing.assert_array_equal(da["feature_mask"], db["feature_mask"])
        np.testing.assert_array_equal(da["X"], db["X"])

    def test_derivative_support_is_respected_without_explicit_cut(self):
        s = self.observed(40)
        s["poses"][:, :, :, :2] = s["poses"][0, :, :, :2]
        s["poses"][20:, :, :, 0] += .3
        derivative = np.ones(40, bool); derivative[[0, 20]] = False
        s["time_reliability"] = {"derivative_valid": derivative}
        data = D.to_feature_data(s)
        k = data["names"].index("L_hip_vx")
        self.assertFalse(data["feature_mask"][20, k])
        np.testing.assert_allclose(data["X"][:, k], 0., atol=1e-6)

    def test_empty_clip_has_no_fabricated_observation(self):
        s = self.observed(0)
        data = D.to_feature_data(s)
        self.assertEqual(data["X"].shape, (0, 78))
        self.assertEqual(data["feature_mask"].shape, (0, 78))
        model = model_with_contract(data["names"], t=16)
        with patch.object(model, "forward", side_effect=AssertionError("empty clip reached model")):
            self.assertIsNone(I.model_probs(model, s)[0])

    def test_entire_invalid_training_is_explicitly_skipped(self):
        from fencingly_v2.augment import AugmentConfig
        s = self.observed(); s["poses"][..., 2] = 0
        with patch.object(TR.torch.optim, "AdamW", side_effect=AssertionError("optimizer created for all-invalid training")):
            model, history, norm = TR.train_model([s], [], T_max=32, epochs=1, bs=1, d=8, device="cpu", amp=False,
                                                  cfg=AugmentConfig.none(), log=lambda *args: None)
        self.assertEqual(model.train_info["optimizer_updates"], 0)
        self.assertEqual(model.train_info["status"], "skipped_no_valid_training_samples")
        self.assertEqual(norm.stats["n_frames"], 0)
        self.assertIsNone(I.model_probs(model, self.observed())[0])


class SupportedInterpolationTests(unittest.TestCase):
    def physical_sample(self, fps, duration=3.):
        from fencingly_v2 import sample_time as ST
        n = int(round(fps * duration)) + 1
        s = sample(n)
        t = np.arange(n, dtype=np.float64) / fps
        s["poses"][:, :, :, :2] = s["poses"][0, :, :, :2]
        s["poses"][:, 0, :, 0] += (.07 * t)[:, None]
        s["poses"][:, 1, :, 0] -= (.04 * t)[:, None]
        s["prepared"] = False
        s["source"] = np.tile(np.array([0, 1, 4], np.uint8), (n + 2) // 3)[:n, None].repeat(2, axis=1)
        s["meta"].update(fps=fps, f0=0, f1=n, t_touch_s=int(.73 * n) / fps, temporal_version=ST.TEMPORAL_VERSION)
        return s

    def test_grid_rate_mismatch_keeps_supported_signal_without_promoting_observation(self):
        from fencingly_v2 import sample_time as ST
        for fps in (29.991, 30.02, 49.985, 50., 60., 60.007):
            with self.subTest(fps=fps):
                s = self.physical_sample(fps)
                data = D.to_feature_data(s)
                rel = ST.time_reliability(s)
                self.assertGreaterEqual(int(data["valid"].sum()), int(.95 * len(data["valid"])))
                np.testing.assert_array_equal(rel["observed"], ST._time_plan(s)["exact"] & rel["supported"])
                self.assertTrue(np.all(rel["pose_observed"] <= rel["pose_supported"]))
                self.assertTrue(np.all(data["observed_mask"] <= data["feature_mask"]))
                np.testing.assert_array_equal(data["estimated_mask"], data["feature_mask"] & ~data["observed_mask"])
                k = data["names"].index("L_hip_vx")
                np.testing.assert_allclose(data["X"][data["feature_mask"][:, k], k], .07, atol=3e-5, rtol=0)
                if fps in (29.991, 30.02, 49.985, 60.007):
                    self.assertLess(int(rel["observed"].sum()), 3)
                    self.assertTrue(data["estimated_mask"].any())

    def test_prepared_estimate_lineage_survives_without_becoming_observed(self):
        from fencingly_v2 import sample_time as ST
        s = self.physical_sample(29.991)
        first = D.to_feature_data(s)
        prepared = D.prepare_sample(s)
        self.assertTrue((prepared["source"] == 2).any())
        again = D.to_feature_data(prepared)
        rel = ST.time_reliability(s); rel_again = ST.time_reliability(prepared)
        np.testing.assert_array_equal(rel["pose_observed"], rel_again["pose_observed"])
        np.testing.assert_array_equal(rel["joint_supported"], rel_again["joint_supported"])
        np.testing.assert_array_equal(first["valid"], again["valid"])
        np.testing.assert_allclose(first["X"], again["X"], atol=1e-6, rtol=0)

    def test_detector_interpolated_or_missing_sources_are_not_supported(self):
        from fencingly_v2 import sample_time as ST
        for source in (2, 3):
            with self.subTest(source=source):
                s = self.physical_sample(30.02); s["source"][:] = source
                rel = ST.time_reliability(s)
                self.assertFalse(rel["pose_supported"].any())
                self.assertFalse(D.to_feature_data(s)["valid"].any())
        s = sample(40); s["source"][:] = 2
        self.assertFalse(ST.time_reliability(s)["pose_supported"].any())

    def test_supported_interpolation_requires_each_joint_at_both_real_endpoints(self):
        from fencingly_v2 import sample_time as ST
        a = self.physical_sample(29.991)
        a["poses"][30:40, 0, 9:11, 2] = 0
        b = copy.deepcopy(a); b["poses"][30:40, 0, 9:11, :2] = 10000
        da, db = D.to_feature_data(a), D.to_feature_data(b)
        rel = ST.time_reliability(a); plan = ST._time_plan(a)
        endpoint0, endpoint1 = plan["keep"][plan["i0"]], plan["keep"][plan["i1"]]
        invalid = ((endpoint0 >= 30) & (endpoint0 < 40)) | ((endpoint1 >= 30) & (endpoint1 < 40))
        self.assertTrue(invalid.any())
        self.assertFalse(rel["joint_supported"][invalid, 0, 9:11].any())
        self.assertTrue(da["valid"][invalid].all())
        k = da["names"].index("L_arm_ext")
        self.assertFalse(da["feature_mask"][invalid, k].any())
        np.testing.assert_array_equal(da["X"], db["X"])

    def test_supported_estimate_does_not_become_an_observed_auxiliary_target(self):
        from fencingly_v2 import aux_targets as A
        s = self.physical_sample(29.991)
        s["meta"]["analysis_touch_frame"] = 21
        blind, _ = A.blind_sample(s)
        data = D.to_feature_data(blind)
        self.assertTrue(data["valid"][21])
        self.assertFalse(data["observed_valid"][21])
        targets = A.compute_aux_from_sample(s)
        self.assertFalse(targets["aux_temporal_valid"])
        self.assertEqual(targets["aux_error"], "neutral_anchor_without_observed_pair")
        self.assertTrue(all(targets[name] == -1 for name in A.AUX_NAMES))

    def test_normalizer_distinguishes_supported_and_observed_counts(self):
        s = self.physical_sample(30.02)
        data = D.to_feature_data(s)
        norm = TR.fit_normalizer([s])
        k = data["names"].index("L_hip_x_abs")
        self.assertEqual(norm.stats["n_frames"], int(data["valid"].sum()))
        self.assertLess(norm.stats["n_observed_frames"], 3)
        self.assertEqual(norm.stats["valid_counts"][k], int(data["feature_mask"][:, k].sum()))
        self.assertEqual(norm.stats["observed_counts"][k], int(data["observed_mask"][:, k].sum()))
        self.assertEqual(norm.stats["supported_estimate_counts"][k], int(data["estimated_mask"][:, k].sum()))
        self.assertGreater(norm.stats["supported_estimate_counts"][k], 50)

    def test_long_gaps_and_cross_camera_interpolation_remain_unsupported(self):
        from fencingly_v2 import sample_time as ST
        s = self.physical_sample(50.)
        s["time_s"] = np.arange(len(s["poses"]), dtype=np.float64) / 50.
        s["time_s"][50:] += .4
        gap = (ST.prepared_time_axis(s) > s["time_s"][49]) & (ST.prepared_time_axis(s) < s["time_s"][50])
        self.assertTrue(gap.any())
        rel = ST.time_reliability(s)
        self.assertFalse(rel["pose_supported"][gap].any())
        self.assertFalse(D.to_feature_data(s)["valid"][gap].any())
        s = self.physical_sample(50.); s["meta"]["cuts"] = [47]
        s["poses"][47:, :, :, 0] += .3
        plan = ST._time_plan(s); data = D.to_feature_data(s); rel = ST.time_reliability(s)
        crosses = plan["segments"][plan["keep"][plan["i0"]]] != plan["segments"][plan["keep"][plan["i1"]]]
        self.assertTrue(crosses.any())
        self.assertFalse(rel["joint_supported"][crosses].any())
        k = data["names"].index("L_hip_vx")
        np.testing.assert_allclose(data["X"][data["feature_mask"][:, k], k], .07, atol=5e-5, rtol=0)


class TrainingContractSmokeTest(unittest.TestCase):
    def test_one_epoch_cpu_training_attaches_exact_contract_and_roundtrips(self):
        from fencingly_v2 import feature_contract as FC
        from fencingly_v2.augment import AugmentConfig
        samples = [sample(16), sample(16)]
        samples[1]["y"] = 1; samples[1]["row"] = {"clip_id": "synthetic-right", "y": 1}
        val = sample(16); val["row"] = {"clip_id": "synthetic-val", "y": 0}
        model, history, norm = TR.train_model(samples, [val], T_max=16, epochs=1, bs=2, d=8, dropout=0.,
                                               lr=1e-3, device="cpu", amp=False, num_workers=0, cfg=AugmentConfig.none(),
                                               log=lambda *args: None, provenance={"origin": "unit_test_only"})
        self.assertEqual(len(history), 1)
        self.assertTrue(np.isfinite(history[0]["train_loss"]))
        self.assertEqual(norm.stats["n_frames"], 32)
        self.assertEqual(model.train_info["aux_weight"], 0.)
        self.assertEqual(model.aux_heads, {})
        c = FC.resolve_contract(model)
        self.assertEqual(c["temporal"]["T_max"], 16)
        self.assertEqual(c["provenance"]["training"]["train"], FC.sample_digest(samples))
        expected = I.model_probs(model, val)[0]
        with tempfile.TemporaryDirectory() as td:
            TR.save_bundle(Path(td) / "trained.zip", model)
            restored, _ = TR.load_bundle(Path(td) / "trained.zip", device="cpu")
            actual = I.model_probs(restored, val)[0]
        np.testing.assert_array_equal(expected, actual)


if __name__ == "__main__":
    unittest.main()
