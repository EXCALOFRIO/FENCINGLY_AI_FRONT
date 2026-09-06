"""Portable v3 engineering fixtures; no training, accuracy or cross-platform claim."""
import contextlib
import copy
import hashlib
import io
import json
import platform
import stat
import struct
import sys
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from fencingly_v2 import dataset as D, feature_contract as FC, train as TR, infer as I, features as F
from fencingly_v2 import portable_contract as PC
from fencingly_v2.models import TemporalNet
from fencingly_v2.normalizer import FeatureNormalizer


torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

OUT = Path(__file__).resolve().parents[1] / "agents" / "deep_portability_20260905"


def sample(n=19):
    p = np.zeros((n, 2, 17, 3), np.float32)
    xy = np.array([[0, -.28], [-.01, -.28], [.01, -.28], [-.02, -.27], [.02, -.27],
                   [-.025, -.18], [.025, -.18], [-.04, -.12], [.075, -.15], [-.04, -.08],
                   [.14, -.15], [-.02, 0], [.02, 0], [-.04, .13], [.07, .13], [-.06, .27], [.12, .27]], np.float32)
    p[..., 2] = .9
    for side in range(2):
        p[:, side, :, :2] = xy * [1 if side == 0 else -1, 1] + [.3 if side == 0 else .7, .5]
        p[:, side, :, 0] += np.linspace(0, .025 if side == 0 else -.015, n)[:, None]
    lights = np.zeros((n, 4), np.float32)
    lights[max(0, n - 5):, 0] = 1
    lights[max(0, n - 3):, 1] = 1
    return {"poses": p, "lights": lights, "audio": None, "pan": np.zeros(n, np.float32),
            "source": np.zeros((n, 2), np.uint8), "light_observed": np.ones((n, 4), bool),
            "dup": np.zeros(n, bool), "time_s": np.arange(n, dtype=np.float64) / 30, "y": 0,
            "meta": {"fps": 30., "f0": 0, "f1": n, "size": [1280, 720], "t_touch_s": max(0, n - 5) / 30}}


def fixture(t=24, normalizer=False):
    names = D.to_feature_data(sample())["names"]
    assert len(names) == 78
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(412)
        model = TemporalNet(78, d=8, n_heads=2, n_tf_layers=1, tcn_dilations=(1, 2), dropout=.17).eval()
    model.feature_names = names
    model.feature_contract = FC.make_contract(names, t, provenance={"origin": "synthetic_fixture_not_trained", "optimizer_steps": 0})
    if normalizer:
        norm = FeatureNormalizer(clip=2.25)
        norm.names = list(names)
        norm.skip = np.array([n.startswith(norm.skip_prefixes) for n in names], bool)
        norm.center = ((np.arange(78) % 7) / 8).astype(np.float32)
        norm.scale = (.5 + (np.arange(78) % 11) / 4).astype(np.float32)
        norm.center[norm.skip] = 0; norm.scale[norm.skip] = 1
        norm.stats = {"origin": "synthetic_parameters_not_fitted_to_data"}
        model.normalizer = norm
    return model


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def sha(value):
    return hashlib.sha256(value).hexdigest()


def repack(path, payloads):
    with zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED) as z:
        for name, value in payloads.items():
            z.writestr(name, value)
    return path


def refresh_checksums(payloads, *, metadata=True):
    """Simulate a deliberate editor, not authentication. Leave golden values untouched."""
    meta = json.loads(payloads["meta.json"])
    att = json.loads(payloads["attestation.json"])
    att["artifacts"] = {n: sha(v) for n, v in payloads.items() if n not in ("meta.json", "attestation.json")}
    if metadata:
        att["metadata_sha256"] = PC._digest({k: v for k, v in meta.items() if k != "artifact_sha256"})
    payloads["attestation.json"] = dump(att)
    meta["artifact_sha256"] = {n: sha(v) for n, v in payloads.items() if n != "meta.json"}
    payloads["meta.json"] = dump(meta)
    return payloads


@contextlib.contextmanager
def simulated_versions():
    """Metadata only: the interpreter and numerics are STILL the local CPU runtime."""
    with patch.object(platform, "python_version", return_value="3.11.9"), patch.object(np, "__version__", "1.26.4"), \
            patch.object(torch, "__version__", "2.5.1+cpu"), patch.object(sys.implementation, "cache_tag", "cpython-311"):
        yield


class PortableContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(dir=OUT)
        cls.root = Path(cls.temp.name)
        cls.model = fixture(normalizer=True)
        cls.model.meta = {"temperature": 1.7}
        cls.path = TR.save_bundle(cls.root / "reference.zip", cls.model, portable=True)
        with zipfile.ZipFile(cls.path) as z:
            cls.payloads = {name: z.read(name) for name in z.namelist()}
        cls.original_contract = copy.deepcopy(cls.model.feature_contract)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def load_modified(self, payloads):
        with tempfile.TemporaryDirectory(dir=OUT) as td:
            return TR.load_bundle(repack(Path(td) / "variant.zip", payloads), device="cpu")

    def test_optional_portable_export_and_load(self):
        with patch.object(torch, "load", side_effect=AssertionError("v3 must not deserialize pickle")):
            loaded, meta = TR.load_bundle(self.path, device="cpu")
        self.assertEqual(meta["bundle_format_version"], 3)
        self.assertEqual(meta["feature_contract"], self.original_contract)
        self.assertEqual(FC.resolve_contract(loaded), self.original_contract)
        self.assertFalse(loaded.legacy_unverified)
        self.assertEqual(loaded.portable_verification["status"], "passed_local_cpu_conformance")
        self.assertEqual(loaded.portable_attestation["training_runtime"], self.original_contract["compatibility"])
        self.assertFalse("portable_verification" in meta)
        self.assertEqual(set(self.payloads), set(PC.REQUIRED_ENTRIES) | {"normalizer.json"})

    def test_strict_default_remains_v2_and_custom_F2(self):
        model = TemporalNet(2, d=8).eval()
        model.feature_names = ["custom_left", "custom_right"]
        model.feature_contract = FC.make_contract(model.feature_names, 8, provenance={"origin": "synthetic_F2"})
        with tempfile.TemporaryDirectory(dir=OUT) as td:
            path = TR.save_bundle(Path(td) / "strict.zip", model)
            real_load = torch.load
            with patch.object(torch, "load", wraps=real_load) as loading:
                _, meta = TR.load_bundle(path, device="cpu")
            self.assertTrue(loading.call_args.kwargs["weights_only"])
            self.assertEqual(meta["bundle_format_version"], 2)
            with self.assertRaisesRegex(FC.ContractError, "78|estandar"):
                TR.save_bundle(Path(td) / "not_portable.zip", model, portable=True)

    def test_predict_infer_weights_and_normalizer_match_exporter(self):
        loaded, _ = TR.load_bundle(self.path, device="cpu")
        s = sample(31)
        before = I.model_probs(self.model, s)
        after = I.model_probs(loaded, s)
        np.testing.assert_allclose(before[0], after[0], rtol=0, atol=0)
        np.testing.assert_allclose(before[1], after[1], rtol=0, atol=0)
        np.testing.assert_array_equal(loaded.normalizer.center, self.model.normalizer.center)
        for name in self.model.state_dict():
            torch.testing.assert_close(self.model.state_dict()[name], loaded.state_dict()[name], rtol=0, atol=0)
        prediction = TR.predict(loaded, TR.SeqData([s], T_max=24), device="cpu")
        np.testing.assert_allclose(prediction[0], after[0], atol=1e-7, rtol=0)

    def test_empty_all_missing_and_Tmax_mismatch(self):
        loaded, _ = TR.load_bundle(self.path, device="cpu")
        absent = sample(); absent["poses"][..., 2] = 0
        for s in (absent, sample(0)):
            with self.subTest(n=len(s["poses"])):
                self.assertIsNone(I.model_probs(loaded, s)[0])
                self.assertTrue(np.isnan(TR.predict(loaded, TR.SeqData([s], T_max=24), device="cpu")).all())
        with self.assertRaisesRegex(FC.ContractError, "T_max"):
            I.model_probs(loaded, sample(), T_max=25)

    def test_capabilities_profile_and_CPU_default(self):
        with patch.object(torch.cuda, "is_available", return_value=True):
            loaded, _ = TR.load_bundle(self.path)
        self.assertEqual(next(loaded.parameters()).device.type, "cpu")
        self.assertEqual(loaded.portable_verification["gpu_conformance"], "not_claimed")
        with self.assertRaisesRegex(FC.ContractError, "CPU|GPU"):
            TR.load_bundle(self.path, device="cuda")
        with patch.object(np, "__version__", "0.1"):
            with self.assertRaisesRegex(FC.ContractError, "capacidades"):
                TR.load_bundle(self.path, device="cpu")
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            with self.assertRaisesRegex(FC.ContractError, "autocast"):
                I.model_probs(loaded, sample())

    def test_foreign_version_metadata_passes_mechanism_not_real_cross_platform(self):
        with tempfile.TemporaryDirectory(dir=OUT) as td:
            with simulated_versions():
                original = fixture(normalizer=True)
                p = I.model_probs(original, sample())[0]
                portable = TR.save_bundle(Path(td) / "foreign_meta.zip", original, portable=True)
                strict = TR.save_bundle(Path(td) / "foreign_meta_strict.zip", original)
                original_contract = copy.deepcopy(original.feature_contract)
            expected = fixture().feature_contract
            loaded, meta = TR.load_bundle(portable, device="cpu", expected_contract=expected)
            self.assertEqual(FC.resolve_contract(loaded), original_contract)
            self.assertEqual(meta["feature_contract"]["provenance"]["python"], "3.11.9")
            self.assertNotEqual(loaded.portable_verification["export_runtime"]["python"], loaded.portable_verification["execution_runtime"]["python"])
            np.testing.assert_allclose(I.model_probs(loaded, sample())[0], p, atol=1e-7, rtol=0)
            with self.assertRaisesRegex(FC.ContractError, "estricta|portable|runtime"):
                FC.validate_contract(loaded.feature_contract)
            with self.assertRaisesRegex(FC.ContractError, "estricta|portable|runtime"):
                TR.load_bundle(strict, device="cpu")
            self.assertEqual(PC._digest(meta["feature_contract"]), loaded.portable_verification["training_contract_sha256"])

    def test_crossmetadata_contradictions_not_ignored(self):
        for key, value in (("d", 16), ("arch", "gru"), ("temperature", 4.), ("feature_schema_version", 3), ("portable_profile", "gpu-fp16")):
            with self.subTest(key=key):
                payloads = dict(self.payloads)
                meta = json.loads(payloads["meta.json"]); meta[key] = value; payloads["meta.json"] = dump(meta)
                # Don't update the attestation's binding to metadata.
                with self.assertRaises(FC.ContractError):
                    self.load_modified(payloads)
        payloads = dict(self.payloads)
        att = json.loads(payloads["attestation.json"]); att["training_runtime"]["numpy_version"] = "2.0.0"
        payloads["attestation.json"] = dump(att); refresh_checksums(payloads)
        with self.assertRaisesRegex(FC.ContractError, "contrato|provenance"):
            self.load_modified(payloads)

    def test_reordered_features_even_same_F_are_rejected(self):
        payloads = dict(self.payloads)
        meta = json.loads(payloads["meta.json"])
        names = list(meta["feature_names"]); names[0], names[1] = names[1], names[0]
        meta["feature_names"] = names; meta["feature_contract"]["feature_names"] = names
        payloads["meta.json"] = dump(meta); refresh_checksums(payloads)
        with self.assertRaisesRegex(FC.ContractError, "orden|78"):
            self.load_modified(payloads)

    def test_no_relabel_or_overwrite_or_attribute_forgery(self):
        loaded, _ = TR.load_bundle(self.path, device="cpu")
        with tempfile.TemporaryDirectory(dir=OUT) as td:
            for portable in (False, True):
                with self.subTest(portable=portable), self.assertRaises(FC.ContractError):
                    TR.save_bundle(Path(td) / "reissued.zip", loaded, portable=portable)
            path = Path(td) / "existing.zip"; path.write_bytes(b"historical bytes")
            with self.assertRaises(FileExistsError):
                TR.save_bundle(path, self.model, portable=True)
            self.assertEqual(path.read_bytes(), b"historical bytes")
            with self.assertRaisesRegex(FC.ContractError, "booleano"):
                TR.save_bundle(Path(td) / "not_bool.zip", self.model, portable=1)
        fake = fixture()
        fake.portable_verification = copy.deepcopy(loaded.portable_verification)
        fake.portable_attestation = copy.deepcopy(loaded.portable_attestation)
        with self.assertRaisesRegex(FC.ContractError, "recibo local"):
            FC.resolve_contract(fake)

    def test_legacy_default_stays_blocked_and_cannot_export_portable(self):
        model = fixture()
        buffer = io.BytesIO()
        torch.save({"state_dict": model.state_dict(), "n_features": 78, "d": 8, "arch": "temporalnet",
                    "model_kw": TR._architecture(model)[1]}, buffer)
        with tempfile.TemporaryDirectory(dir=OUT) as td:
            path = repack(Path(td) / "legacy.zip", {"model.pt": buffer.getvalue(), "meta.json": dump({"feature_names": model.feature_names})})
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with self.assertRaisesRegex(FC.ContractError, "[Ll]egacy"):
                    TR.load_bundle(path, device="cpu")
            model.legacy_unverified = True
            with self.assertRaisesRegex(FC.ContractError, "legacy"):
                TR.save_bundle(Path(td) / "launder.zip", model, portable=True)

    def test_AST_ignores_EOL_comments_docs_not_constants(self):
        a = '"""Documentation."""\ndef f(x=1):\n    """Method doc."""\n    return x * 2\n'
        b = '# added comment\r\n"""New documentation."""\r\ndef f(x=1):\r\n    """New doc."""\r\n    return x * 2\r\n'
        self.assertEqual(PC.canonical_ast_sha256(a), PC.canonical_ast_sha256(b))
        self.assertNotEqual(PC.canonical_ast_sha256(a), PC.canonical_ast_sha256(a.replace("x * 2", "x * 3")))
        expected = PC.semantic_manifest()
        real_read = Path.read_text
        def other_eol(path, *args, **kw):
            return real_read(path, *args, **kw).replace("\n", "\r\n") + "\r\n# formatting only\r\n"
        with patch.object(Path, "read_text", other_eol):
            self.assertEqual(PC.semantic_manifest(), expected)

    def test_live_extractor_code_constants_defaults_and_masks_are_guarded(self):
        original = D.to_feature_data
        def altered(*args, **kw):
            value = original(*args, **kw); value["X"] = value["X"] * 2
            return value
        defaults = F.pair_features.__defaults__
        for target, key, value in ((D, "to_feature_data", altered), (F, "ASPECT_DEFAULT", 1.), (F.pair_features, "__defaults__", (1.,))):
            with self.subTest(key=key), patch.object(target, key, value):
                with self.assertRaisesRegex(FC.ContractError, "binding|semantica|configuracion"):
                    TR.load_bundle(self.path, device="cpu")
        self.assertEqual(F.pair_features.__defaults__, defaults)
        # Even a newly asserted native runtime cannot attest patched loaded logic.
        with patch.object(D, "to_feature_data", altered):
            model = fixture()
            with tempfile.TemporaryDirectory(dir=OUT) as td, self.assertRaisesRegex(FC.ContractError, "binding"):
                TR.save_bundle(Path(td) / "fake_current.zip", model, portable=True)

    def test_forged_semantic_fingerprint_and_profile_rejected(self):
        for change in ("semantic", "profile", "tolerance"):
            with self.subTest(change=change):
                payloads = dict(self.payloads); att = json.loads(payloads["attestation.json"])
                if change == "semantic":
                    att["semantic"]["source_ast_sha256"]["features.py"] = "0" * 64
                elif change == "profile":
                    att["profile"]["id"] = "cpu-float64-eval-v1"
                else:
                    att["profile"]["tolerances"]["features"]["atol"] = 100
                payloads["attestation.json"] = dump(att); refresh_checksums(payloads)
                with self.assertRaisesRegex(FC.ContractError, "semantica|perfil|tolerancia"):
                    self.load_modified(payloads)

    def test_persisted_feature_values_masks_and_boolean_types_checked_independently(self):
        for key in ("X", "valid", "feature_mask", "observed_mask", "estimated_mask", "supported", "joint_supported", "mask_type"):
            with self.subTest(key=key):
                payloads = dict(self.payloads); vectors = json.loads(payloads["conformance.json"])
                data = vectors["extractor"]["base"]["views"]["original"]
                if key == "X":
                    data[key][3][0] += .25
                elif key == "joint_supported":
                    data[key][3][0][5] = not data[key][3][0][5]
                elif key == "mask_type":
                    data["valid"][3] = 1
                elif key in ("valid", "supported"):
                    data[key][3] = not data[key][3]
                else:
                    data[key][3][0] = not data[key][3][0]
                payloads["conformance.json"] = dump(vectors); refresh_checksums(payloads)
                with self.assertRaisesRegex(FC.ContractError, "conform|mascara"):
                    self.load_modified(payloads)

    def test_persisted_logits_probs_attention_and_normalized_inputs_checked(self):
        for key in ("logits", "probs", "attention", "Xp"):
            with self.subTest(key=key):
                payloads = dict(self.payloads); vectors = json.loads(payloads["conformance.json"])
                data = vectors["model"]["base"]["views"]["original"]
                if key == "Xp":
                    data[key][0][-1][0] += .5
                elif key == "probs":
                    data[key][0] += .1
                else:
                    data[key][0][-1] += .5
                payloads["conformance.json"] = dump(vectors); refresh_checksums(payloads)
                with self.assertRaisesRegex(FC.ContractError, "numerica"):
                    self.load_modified(payloads)

    def test_declared_tolerance_accepts_tiny_feature_error_not_widening(self):
        payloads = dict(self.payloads); vectors = json.loads(payloads["conformance.json"])
        vectors["extractor"]["base"]["views"]["original"]["X"][3][0] += 1e-7
        payloads["conformance.json"] = dump(vectors); refresh_checksums(payloads)
        loaded, _ = self.load_modified(payloads)
        self.assertGreater(loaded.portable_verification["max_abs_errors"]["features"], 0)

    def test_weights_checksum_nan_and_finite_weight_change(self):
        for kind in ("checksum", "nan", "different_finite_weights"):
            with self.subTest(kind=kind):
                payloads = dict(self.payloads); att = json.loads(payloads["attestation.json"])
                item = next(x for x in att["tensor_schema"] if x["name"] == "head.1.bias")
                weights = bytearray(payloads["weights.bin"])
                offset = item["offset"]
                old = struct.unpack_from("<f", weights, offset)[0]
                struct.pack_into("<f", weights, offset, float("nan") if kind == "nan" else old + 2.)
                payloads["weights.bin"] = bytes(weights)
                if kind != "checksum":
                    item["sha256"] = sha(weights[offset:offset + item["nbytes"]])
                    payloads["attestation.json"] = dump(att); refresh_checksums(payloads)
                with patch.object(torch, "load", side_effect=AssertionError("pickle used")):
                    with self.assertRaisesRegex(FC.ContractError, "checksum|finito|numerica"):
                        self.load_modified(payloads)

    def test_tensor_shape_bomb_and_pickle_bytes_rejected_before_allocation(self):
        for kind in ("shape", "offset", "dtype", "reorder", "pickle"):
            with self.subTest(kind=kind):
                payloads = dict(self.payloads); att = json.loads(payloads["attestation.json"])
                if kind == "shape":
                    att["tensor_schema"][0]["shape"] = [8_000_000, 8_000_000]
                elif kind == "offset":
                    att["tensor_schema"][0]["offset"] = -1
                elif kind == "dtype":
                    att["tensor_schema"][0]["dtype"] = "OBJECT"
                elif kind == "reorder":
                    att["tensor_schema"].reverse()
                else:
                    payloads["weights.bin"] = b"\x80\x04csubprocess\nsystem\n."
                payloads["attestation.json"] = dump(att); refresh_checksums(payloads)
                with patch.object(torch, "from_numpy", side_effect=AssertionError("tensor allocation before bounds")), \
                        patch.object(torch, "load", side_effect=AssertionError("pickle used")):
                    with self.assertRaises(FC.ContractError):
                        self.load_modified(payloads)

    def test_normalizer_order_values_and_numeric_effect_are_guarded(self):
        for key in ("names", "scale", "center", "skip"):
            with self.subTest(key=key):
                payloads = dict(self.payloads); norm = json.loads(payloads["normalizer.json"])
                if key == "names":
                    norm[key].reverse()
                elif key == "scale":
                    norm[key][0] = 0
                elif key == "skip":
                    norm[key][0] = 1
                else:
                    norm[key][0] += 1
                payloads["normalizer.json"] = dump(norm); refresh_checksums(payloads)
                with self.assertRaisesRegex(FC.ContractError, "normalizer|numerica"):
                    self.load_modified(payloads)

    def test_architecture_hyperparameters_not_just_weight_shapes(self):
        payloads = dict(self.payloads); meta = json.loads(payloads["meta.json"])
        meta["model_kw"]["n_heads"] = 4
        payloads["meta.json"] = dump(meta); refresh_checksums(payloads)
        with self.assertRaisesRegex(FC.ContractError, "arquitectura|configuracion"):
            self.load_modified(payloads)
        model = fixture(); model.inp[0].eps = .1
        with tempfile.TemporaryDirectory(dir=OUT) as td, self.assertRaisesRegex(FC.ContractError, "arquitectura"):
            TR.save_bundle(Path(td) / "altered_eps.zip", model, portable=True)

    def test_loaded_receipt_rechecks_state_metadata_normalizer_and_runtime(self):
        for kind in ("weights", "metadata", "normalizer", "layer_eps", "profile"):
            loaded, _ = TR.load_bundle(self.path, device="cpu")
            if kind == "weights":
                with torch.no_grad():
                    loaded.head[1].bias[0] += .1
            elif kind == "metadata":
                loaded.meta["temperature"] = 2
            elif kind == "normalizer":
                loaded.normalizer.center[0] += 1
            elif kind == "layer_eps":
                loaded.inp[0].eps = .3
            else:
                loaded.train()
            with self.subTest(kind=kind), self.assertRaises(FC.ContractError):
                FC.resolve_contract(loaded)
        loaded, _ = TR.load_bundle(self.path, device="cpu")
        with patch.object(F, "MIN_KEYPOINT_CONFIDENCE", .1):
            with self.assertRaisesRegex(FC.ContractError, "runtime|bindings"):
                FC.resolve_contract(loaded)
        other = copy.deepcopy(loaded.normalizer); other.center[0] += .1
        with self.assertRaisesRegex(FC.ContractError, "normalizer"):
            TR.predict(loaded, TR.SeqData([sample()], T_max=24, normalizer=other), device="cpu")

    def test_archive_paths_duplicates_symlinks_extra_sources_and_limits(self):
        for entry in ("../escape", "nested/meta.json", "source.py", "C:/escape"):
            with self.subTest(entry=entry):
                payloads = dict(self.payloads); payloads[entry] = b"not executable"
                with patch.object(torch, "load", side_effect=AssertionError("pickle used")), self.assertRaises(FC.ContractError):
                    self.load_modified(payloads)
        with tempfile.TemporaryDirectory(dir=OUT) as td:
            path = repack(Path(td) / "duplicate.zip", self.payloads)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with zipfile.ZipFile(path, "a") as z:
                    z.writestr("meta.json", self.payloads["meta.json"])
            with self.assertRaises(FC.ContractError):
                TR.load_bundle(path, device="cpu")
            path = Path(td) / "symlink.zip"
            with zipfile.ZipFile(path, "x") as z:
                for name, payload in self.payloads.items():
                    entry = zipfile.ZipInfo(name)
                    if name == "weights.bin":
                        entry.create_system = 3; entry.external_attr = (stat.S_IFLNK | 0o777) << 16
                    z.writestr(entry, payload)
            with self.assertRaises(FC.ContractError):
                TR.load_bundle(path, device="cpu")
        with patch.dict(PC.ENTRY_LIMITS, {"weights.bin": 64}), self.assertRaisesRegex(FC.ContractError, "tamano|Limite"):
            TR.load_bundle(self.path, device="cpu")
        payloads = dict(self.payloads); payloads["weights.bin"] = bytes(2_000_000)
        with self.assertRaisesRegex(FC.ContractError, "expansion|Limite"):
            self.load_modified(payloads)

    def test_corrupt_CRC_and_nonfinite_duplicate_or_deep_JSON(self):
        with tempfile.TemporaryDirectory(dir=OUT) as td:
            path = Path(td) / "crc.zip"
            with zipfile.ZipFile(path, "x", zipfile.ZIP_STORED) as z:
                for name, payload in self.payloads.items():
                    z.writestr(name, payload)
            with zipfile.ZipFile(path) as z:
                item = z.getinfo("weights.bin")
                offset = item.header_offset + 30 + len(item.filename.encode())
            blob = bytearray(path.read_bytes()); blob[offset + 20] ^= 1; path.write_bytes(blob)
            with self.assertRaisesRegex(FC.ContractError, "corrupto"):
                TR.load_bundle(path, device="cpu")
        for body in (b'{"x":NaN}', b'{"x":1e999}', b'{"x":1,"x":2}', b'{"x":' + b'[' * 70 + b'0' + b']' * 70 + b'}'):
            with self.subTest(body=body[:30]):
                payloads = dict(self.payloads); payloads["conformance.json"] = body; refresh_checksums(payloads)
                with self.assertRaisesRegex(FC.ContractError, "JSON"):
                    self.load_modified(payloads)

    def test_vector_diversity_and_reference_not_regenerated_on_load(self):
        vectors = json.loads(self.payloads["conformance.json"])
        self.assertEqual(vectors["case_order"], list(PC.conformance_samples()))
        self.assertEqual(len(vectors["case_order"]), 20)
        missing = vectors["extractor"]["all_missing"]["views"]["original"]
        self.assertFalse(any(missing["valid"]))
        resampled = vectors["extractor"]["fps_29_991"]["views"]["original"]
        self.assertTrue(np.asarray(resampled["estimated_mask"]).any())
        gap = vectors["extractor"]["short_long_gaps"]["reliability"]
        self.assertIn("long_gap", gap["flags"])
        self.assertFalse(all(gap["supported"]))
        self.assertTrue(vectors["model"]["all_missing"]["views"]["original"]["abstained"])
        self.assertIsNone(vectors["model"]["all_missing"]["tta_probs"])
        att = json.loads(self.payloads["attestation.json"])
        self.assertEqual(att["artifacts"]["conformance.json"], sha(self.payloads["conformance.json"]))
        self.assertEqual(len(att["specification"]["features_with_units"]), 78)

    def test_Tmax_1_and_256_and_no_normalizer(self):
        for t in (1, 256):
            with self.subTest(t=t), tempfile.TemporaryDirectory(dir=OUT) as td:
                model = fixture(t=t)
                path = TR.save_bundle(Path(td) / "boundary.zip", model, portable=True)
                loaded, _ = TR.load_bundle(path, device="cpu")
                expected = I.model_probs(model, sample(t + 5))
                actual = I.model_probs(loaded, sample(t + 5))
                np.testing.assert_allclose(actual[0], expected[0], atol=1e-7, rtol=0)
                self.assertEqual(len(actual[1]), t)
                self.assertIsNone(loaded.normalizer)

    def test_hardening_profile_integer_not_boolean(self):
        payloads = dict(self.payloads); att = json.loads(payloads["attestation.json"])
        att["profile"]["capabilities"]["reference_threads"] = True
        payloads["attestation.json"] = dump(att); refresh_checksums(payloads)
        with self.assertRaisesRegex(FC.ContractError, "perfil"):
            self.load_modified(payloads)

    def test_hardening_normalizer_float64_is_not_fp32_profile(self):
        model = fixture(normalizer=True)
        model.normalizer.center = model.normalizer.center.astype(np.float64)
        with tempfile.TemporaryDirectory(dir=OUT) as td, self.assertRaisesRegex(FC.ContractError, "normalizer|float32"):
            TR.save_bundle(Path(td) / "norm64.zip", model, portable=True)

    def test_hardening_function_globals_must_be_owned_by_verified_source(self):
        import types
        original = F.safe_derivative
        foreign_globals = dict(original.__globals__)
        replaced = types.FunctionType(original.__code__, foreign_globals, original.__name__, original.__defaults__, original.__closure__)
        with patch.object(F, "safe_derivative", replaced), self.assertRaisesRegex(FC.ContractError, "binding|globals"):
            TR.load_bundle(self.path, device="cpu")

    def test_hardening_training_runtime_versions_cannot_contradict_provenance(self):
        payloads = dict(self.payloads); meta = json.loads(payloads["meta.json"]); att = json.loads(payloads["attestation.json"])
        c = meta["feature_contract"]; c["compatibility"]["numpy_version"] = "2.0.0"
        att["training_runtime"] = copy.deepcopy(c["compatibility"]); att["training_contract_sha256"] = PC._digest(c)
        payloads["meta.json"] = dump(meta); payloads["attestation.json"] = dump(att); refresh_checksums(payloads)
        with self.assertRaisesRegex(FC.ContractError, "runtime|provenance"):
            self.load_modified(payloads)

    def test_hardening_legacy_metadata_not_laundered(self):
        payloads = dict(self.payloads); meta = json.loads(payloads["meta.json"])
        meta["legacy_unverified"] = True; payloads["meta.json"] = dump(meta); refresh_checksums(payloads)
        with self.assertRaisesRegex(FC.ContractError, "legacy|metadato"):
            self.load_modified(payloads)

    def test_masked_zero_imputation_and_bit_values_are_exact_even_below_tolerance(self):
        for kind in ("feature_zero", "model_zero", "bit"):
            with self.subTest(kind=kind):
                payloads = dict(self.payloads); vectors = json.loads(payloads["conformance.json"])
                if kind == "feature_zero":
                    vectors["extractor"]["all_missing"]["views"]["original"]["X"][0][0] = 1e-8
                elif kind == "model_zero":
                    vectors["model"]["all_missing"]["views"]["original"]["Xp"][0][0][0] = 1e-8
                else:
                    view = vectors["extractor"]["base"]["views"]["original"]
                    column = view["names"].index("ctx_has_audio")
                    view["X"][3][column] = 1e-8
                payloads["conformance.json"] = dump(vectors); refresh_checksums(payloads)
                with self.assertRaisesRegex(FC.ContractError, "imputacion|bits"):
                    self.load_modified(payloads)

    def test_post_load_function_identity_globals_and_torch_method_changes_reject(self):
        import types
        loaded, _ = TR.load_bundle(self.path, device="cpu")
        original = F.safe_derivative
        replaced = types.FunctionType(original.__code__, dict(original.__globals__), original.__name__, original.__defaults__, original.__closure__)
        with patch.object(F, "safe_derivative", replaced), self.assertRaisesRegex(FC.ContractError, "runtime|bindings"):
            FC.resolve_contract(loaded)
        forward = torch.nn.LayerNorm.forward
        def changed(layer, x):
            return forward(layer, x) + .1
        with patch.object(torch.nn.LayerNorm, "forward", changed), self.assertRaisesRegex(FC.ContractError, "runtime|bindings"):
            FC.resolve_contract(loaded)

    def test_export_does_not_mutate_training_mode_weights_or_RNG_and_handles_zero_weights(self):
        model = fixture(t=8); model.train()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        state = {k: v.clone() for k, v in model.state_dict().items()}
        rng = torch.get_rng_state().clone()
        with tempfile.TemporaryDirectory(dir=OUT) as td:
            path = TR.save_bundle(Path(td) / "zero_fixture.zip", model, portable=True)
            self.assertTrue(model.training)
            torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
            for key in state:
                torch.testing.assert_close(state[key], model.state_dict()[key], rtol=0, atol=0)
            loaded, _ = TR.load_bundle(path, device="cpu")
            self.assertFalse(loaded.training)
            np.testing.assert_allclose(I.model_probs(loaded, sample())[0], [.5, .5], atol=0, rtol=0)
            with zipfile.ZipFile(path) as z:
                self.assertEqual(z.getinfo("weights.bin").compress_type, zipfile.ZIP_STORED)

    def test_structural_index_reordering_rejected_even_for_constant_logits(self):
        from fencingly_v2.models_zoo import build_model
        base = fixture(t=8)
        kw = {"d": 8, "d_f": 8, "d_p": 4, "n_heads": 2, "tcn_dilations": (1,), "dropout": .1}
        model = build_model("two_stream", 78, names=base.feature_names, **kw).eval()
        model.arch_name = "two_stream"; model.model_kw = kw; model.feature_names = base.feature_names
        model.feature_contract = base.feature_contract
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        with tempfile.TemporaryDirectory(dir=OUT) as td:
            path = TR.save_bundle(Path(td) / "constant.zip", model, portable=True)
            with zipfile.ZipFile(path) as z:
                payloads = {name: z.read(name) for name in z.namelist()}
            att = json.loads(payloads["attestation.json"])
            item = next(x for x in att["tensor_schema"] if x["name"] == "idx_L")
            weights = bytearray(payloads["weights.bin"]); offset = item["offset"]
            first, second = struct.unpack_from("<qq", weights, offset)
            struct.pack_into("<qq", weights, offset, second, first)
            item["sha256"] = sha(weights[offset:offset + item["nbytes"]])
            payloads["weights.bin"] = bytes(weights); payloads["attestation.json"] = dump(att); refresh_checksums(payloads)
            with self.assertRaisesRegex(FC.ContractError, "indices|estructural"):
                self.load_modified(payloads)
            with torch.no_grad():
                model.idx_L[:2] = model.idx_L[:2].flip(0)
            with self.assertRaisesRegex(FC.ContractError, "indices|estructural"):
                TR.save_bundle(Path(td) / "bad_export.zip", model, portable=True)

    def test_small_zoo_architectures_CPU_roundtrip(self):
        from fencingly_v2.models_zoo import build_model
        options = {"gru": {"n_layers": 1}, "conformer_lite": {"n_blocks": 1, "n_heads": 2},
                   "two_stream": {"d_f": 8, "d_p": 4, "n_heads": 2, "tcn_dilations": (1, 2)},
                   "s4d_lite": {"n_layers": 1, "d_state": 4}, "mamba_min": {"n_layers": 1, "d_state": 4}}
        base = fixture(t=8)
        for arch, kw in options.items():
            with self.subTest(arch=arch), tempfile.TemporaryDirectory(dir=OUT) as td, torch.random.fork_rng(devices=[]):
                torch.manual_seed(93)
                kw = {"d": 8, "dropout": .2, **kw}
                model = build_model(arch, 78, names=base.feature_names, **kw).eval()
                model.arch_name = arch; model.model_kw = kw; model.feature_names = base.feature_names
                model.feature_contract = copy.deepcopy(base.feature_contract)
                path = TR.save_bundle(Path(td) / "zoo.zip", model, portable=True)
                loaded, _ = TR.load_bundle(path, device="cpu")
                np.testing.assert_allclose(I.model_probs(model, sample())[0], I.model_probs(loaded, sample())[0], atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
