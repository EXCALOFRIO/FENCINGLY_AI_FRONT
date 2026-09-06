import hashlib
import io
import json
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings
import zipfile

import numpy as np
from fencingly_v2 import artifact_bundle as A
from portable_colab_fixtures import npz


TEST_ROOT = Path(__file__).resolve().parents[1] / "agents" / "deep_colab_20260905"


class WorkspaceBundleTests(unittest.TestCase):
    def setUp(self):
        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="bundle_fixture_", dir=TEST_ROOT)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.work = self.root / "work"
        self.work.mkdir()
        (self.work / "manifest_foil.csv").write_text("clip_id,split\nclipA,train\n", encoding="utf-8")
        npz(self.work / "npz" / "clipA.npz")

    def export(self, name="data.zip", **kwargs):
        target = self.root / name
        return A.export_workspace(self.work, target, **kwargs)

    def zip(self, entries, name="malicious.zip", compression=zipfile.ZIP_STORED):
        path = self.root / name
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(path, "w", compression=compression) as archive:
                for key, value in entries:
                    archive.writestr(key, value)
        return path

    def mutate(self, path, function):
        with zipfile.ZipFile(path) as source:
            entries = [(item.filename, source.read(item)) for item in source.infolist()]
        return self.zip(function(entries), name="mutated.zip")

    def test_roundtrip_preserves_every_byte_and_original(self):
        before = {path.relative_to(self.work).as_posix(): A.sha256_file(path) for path in self.work.rglob("*") if path.is_file()}
        result = self.export(metadata={"kind": "synthetic_test"})
        restored = A.restore_to_new_directory(result["path"], self.root / "restored")
        self.assertEqual(restored["files_restored"], 2)
        for relative, digest in before.items():
            self.assertEqual(A.sha256_file(self.work / relative), digest)
            self.assertEqual(A.sha256_file(Path(restored["destination"]) / relative), digest)
        self.assertFalse(result["compatibility_checked"])
        self.assertEqual(restored["manifest"]["schema"], A.SCHEMA)

    def test_existing_even_empty_directory_is_never_overwritten(self):
        result = self.export()
        destination = self.root / "exists"
        destination.mkdir()
        with self.assertRaises(FileExistsError):
            A.restore_to_new_directory(result["path"], destination)
        sentinel = destination / "original.bin"
        sentinel.write_bytes(b"original")
        with self.assertRaises(FileExistsError):
            A.restore_to_new_directory(result["path"], destination)
        self.assertEqual(sentinel.read_bytes(), b"original")

    def test_export_refuses_existing_zip(self):
        result = self.export()
        digest = A.sha256_file(result["path"])
        with self.assertRaises(FileExistsError):
            self.export()
        self.assertEqual(A.sha256_file(result["path"]), digest)

    def test_code_original_videos_dependencies_and_nested_user_zip_are_excluded(self):
        (self.work / "original.mp4").write_bytes(b"original")
        (self.work / "script.py").write_text("raise RuntimeError('never execute')", encoding="utf-8")
        analysis = self.work / "analysis"
        analysis.mkdir()
        (analysis / "user.py").write_text("raise RuntimeError('never execute')", encoding="utf-8")
        (analysis / "user.zip").write_bytes(b"not an allowed nested ZIP")
        (analysis / "moments.json").write_text('{"interpolation_added": false}', encoding="utf-8")
        result = self.export()
        names = {entry["path"] for entry in result["manifest"]["entries"]}
        self.assertIn("analysis/moments.json", names)
        self.assertTrue(all(not name.endswith((".mp4", ".py", ".zip")) for name in names))

    def test_portable_path_rejections_precede_extraction(self):
        names = ("../evil.csv", "/tmp/evil.csv", "C:/evil.csv", "C:evil.csv", "analysis\\evil.csv", "analysis/../evil.csv",
                 "analysis/x:stream.csv", "analysis/CON.csv", "analysis/NUL.csv", "analysis/a. /x.json", "analysis//x.json",
                 "analysis/a./x.json", "analysis/\x01x.csv", "analysis/a?b.csv", "analysis/e\u0301.csv")
        for index, name in enumerate(names):
            with self.subTest(name=name):
                archive = self.zip([(name, b"bad")], name=f"bad_{index}.zip")
                destination = self.root / f"dest_{index}"
                with self.assertRaises(A.ArtifactError):
                    A.restore_to_new_directory(archive, destination)
                self.assertFalse(destination.exists())

    def test_symlinks_special_files_and_encryption_rejected(self):
        for mode in (stat.S_IFLNK, stat.S_IFIFO, stat.S_IFSOCK):
            with self.subTest(mode=mode):
                info = zipfile.ZipInfo("analysis/object.json")
                info.create_system = 3
                info.external_attr = (mode | 0o777) << 16
                archive = self.zip([(info, b"target")], name=f"mode_{mode}.zip")
                with self.assertRaises(A.ArtifactError):
                    A.inspect_workspace(archive)
        info = zipfile.ZipInfo("analysis/a.json")
        info.flag_bits = 1
        with self.assertRaises(A.ArtifactError):
            A._scan(SimpleNamespace(infolist=lambda: [info]), A.BundleLimits())

    def test_duplicate_case_and_parent_file_collisions(self):
        pairs = (("index.csv", "index.csv"), ("analysis/A.csv", "analysis/a.csv"), ("analysis/a.csv", "analysis/a.csv/b.json"))
        for index, (a, b) in enumerate(pairs):
            with self.subTest(a=a, b=b):
                archive = self.zip([(a, b"x"), (b, b"y")], name=f"duplicate_{index}.zip")
                with self.assertRaises(A.ArtifactError):
                    A.inspect_workspace(archive)

    def test_member_count_size_total_and_expansion_budgets(self):
        archive = self.zip([("index.csv", b"a" * 10000)], compression=zipfile.ZIP_DEFLATED)
        with self.assertRaises(A.ArtifactError):
            A.inspect_workspace(archive, limits=A.BundleLimits(max_ratio=2))
        result = self.export()
        for limits in (A.BundleLimits(max_archive_bytes=1), A.BundleLimits(max_members=1),
                       A.BundleLimits(max_member_bytes=1), A.BundleLimits(max_total_bytes=10), A.BundleLimits(max_manifest_bytes=1)):
            with self.subTest(limits=limits), self.assertRaises(A.ArtifactError):
                A.inspect_workspace(result["path"], limits=limits)

    def test_hash_mismatch_missing_and_unlisted_entries(self):
        path = self.export()["path"]
        mutations = (
            lambda entries: [(name, b"changed" if name == "manifest_foil.csv" else data) for name, data in entries],
            lambda entries: [(name, data) for name, data in entries if name != "manifest_foil.csv"],
            lambda entries: entries + [("analysis/new.csv", b"not listed")],
        )
        for function in mutations:
            with self.subTest(function=function):
                changed = self.mutate(path, function)
                with self.assertRaises(A.ArtifactError):
                    A.inspect_workspace(changed)

    def test_manifest_internal_digest_and_duplicate_json_keys(self):
        path = self.export()["path"]
        def changed(entries):
            result = []
            for name, data in entries:
                if name == A.MANIFEST:
                    value = json.loads(data)
                    value["metadata"]["invented"] = True
                    data = json.dumps(value).encode()
                result.append((name, data))
            return result
        with self.assertRaises(A.ArtifactError):
            A.inspect_workspace(self.mutate(path, changed))
        with self.assertRaises(A.ArtifactError):
            A.strict_json('{"same": 1, "same": 2}')
        with self.assertRaises(A.ArtifactError):
            A.strict_json('{"value": NaN}')

    def test_object_array_is_not_unpickled_or_exported(self):
        (self.work / "store").mkdir()
        np.save(self.work / "store" / "poses.npy", np.array([{"code": "not numeric"}], dtype=object))
        with patch("pickle.loads", side_effect=AssertionError("unpickle forbidden")), self.assertRaises(A.ArtifactError):
            self.export()
        self.assertFalse((self.root / "data.zip").exists())

    def test_npz_object_and_unknown_inner_content_are_rejected(self):
        for index, kind in enumerate(("object", "code")):
            path = self.work / "npz" / f"bad{index}.npz"
            if kind == "object":
                np.savez(path, value=np.array([None], dtype=object))
            else:
                with zipfile.ZipFile(path, "w") as archive:
                    archive.writestr("evil.py", b"print('no')")
            with self.assertRaises(A.ArtifactError):
                self.export(name=f"nested_{index}.zip")
            path.unlink()

    def test_numpy_header_shape_cannot_request_giant_allocation(self):
        stream = io.BytesIO()
        np.save(stream, np.ones((2,), np.float32), allow_pickle=False)
        payload = stream.getvalue().replace(b"(2,)", b"(9,)")
        with self.assertRaises(A.ArtifactError):
            A._numpy_header(io.BytesIO(payload), len(payload))
        with self.assertRaises(A.ArtifactError):
            A._numpy_header(io.BytesIO(b"not numpy"), 9)

    def test_fie_cache_original_response_and_registry_snapshot_travel(self):
        cache = self.work / "fie_tournaments_cache"
        (cache / "objects").mkdir(parents=True)
        (cache / "responses" / "request").mkdir(parents=True)
        data = b'{"kind":"fixture_not_real_FIE"}'
        digest = hashlib.sha256(data).hexdigest()
        (cache / "objects" / f"{digest}.bin").write_bytes(data)
        (cache / "responses" / "request" / "stamp.json").write_text(json.dumps({"sha256": digest}), encoding="utf-8")
        registry = self.root / "global.json"
        registry.write_text('{"fixture":"external only"}', encoding="utf-8")
        result = self.export(split_registry=registry)
        restore = A.restore_to_new_directory(result["path"], self.root / "new")
        self.assertTrue(Path(restore["split_registry_snapshot"]).is_file())
        self.assertEqual(registry.read_text(), '{"fixture":"external only"}')
        self.assertEqual((Path(restore["destination"]) / "fie_tournaments_cache" / "objects" / f"{digest}.bin").read_bytes(), data)

    def test_both_strict_and_portable_model_envelopes_are_data_only(self):
        for portable in (False, True):
            names = {"weights.bin": b"1234", "meta.json": b"{}", "attestation.json": b"{}", "conformance.json": b"{}"} if portable else {"model.pt": b"opaque fixture", "meta.json": b"{}"}
            model = self.zip(list(names.items()), name=f"model_{portable}.zip")
            result = self.export(name=f"with_model_{portable}.zip", model_bundle=model)
            with patch("numpy.load", side_effect=AssertionError("restore must not load arrays")):
                restored = A.restore_to_new_directory(result["path"], self.root / f"restore_model_{portable}")
            self.assertEqual(A.sha256_file(restored["model_bundle"]), A.sha256_file(model))

    def test_unknown_model_code_payload_and_incomplete_portable_bundle_fail(self):
        for index, entries in enumerate(([("model.pt", b"x"), ("meta.json", b"{}"), ("loader.py", b"evil")],
                                        [("weights.bin", b"x"), ("meta.json", b"{}")])):
            model = self.zip(entries, name=f"model_bad{index}.zip")
            with self.assertRaises(A.ArtifactError):
                self.export(name=f"bad_model{index}.zip", model_bundle=model)

    def test_no_disk_fails_before_creating_restore_directory(self):
        result = self.export()
        with patch.object(A.shutil, "disk_usage", return_value=SimpleNamespace(free=0)):
            with self.assertRaises(A.ArtifactError):
                A.restore_to_new_directory(result["path"], self.root / "no_space")
        self.assertFalse((self.root / "no_space").exists())

    def test_export_disk_error_never_publishes_partial_archive(self):
        with patch.object(A.shutil, "disk_usage", return_value=SimpleNamespace(free=0)), self.assertRaises(A.ArtifactError):
            self.export()
        self.assertFalse((self.root / "data.zip").exists())
        self.assertTrue((self.work / "npz" / "clipA.npz").exists())

    def test_nonboolean_verification_flag_and_bad_limits_fail(self):
        path = self.export()["path"]
        with self.assertRaises(A.ArtifactError):
            A.inspect_workspace(path, verify_hashes="false")
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaises(A.ArtifactError):
                A.BundleLimits(max_members=value)

    def test_cumulative_nested_expansion_is_bounded_separately_from_container_size(self):
        result = self.export()
        with zipfile.ZipFile(result["path"]) as archive:
            outer = sum(item.file_size for item in archive.infolist())
        with zipfile.ZipFile(self.work / "npz" / "clipA.npz") as archive:
            inner = sum(item.file_size for item in archive.infolist())
        with self.assertRaisesRegex(A.ArtifactError, "Cumulative nested"):
            A.inspect_workspace(result["path"], limits=A.BundleLimits(max_total_bytes=outer + inner - 1))

    def test_central_directory_count_is_checked_before_constructing_zip_objects(self):
        result = self.export()
        with patch.object(A.zipfile, "ZipFile", side_effect=AssertionError("Should reject metadata before allocation")):
            with self.assertRaisesRegex(A.ArtifactError, "central-directory"):
                A.inspect_workspace(result["path"], limits=A.BundleLimits(max_members=1))

    def test_float_overflow_and_prepended_executable_archive_fail_closed(self):
        with self.assertRaises(A.ArtifactError):
            A.strict_json('{"value": 1e9999}')
        original = Path(self.export()["path"])
        prepended = self.root / "prepended.zip"
        prepended.write_bytes(b"MZ" + original.read_bytes())
        with self.assertRaisesRegex(A.ArtifactError, "prepended executables"):
            A.inspect_workspace(prepended)

    def test_unverified_inspection_is_explicit_and_restore_always_verifies(self):
        original = self.export()["path"]
        altered = self.mutate(original, lambda entries: [(name, data.replace(b"clipA,train", b"clipB,train") if name == "manifest_foil.csv" else data) for name, data in entries])
        result = A.inspect_workspace(altered, verify_hashes=False)
        self.assertFalse(result["hashes_verified"])
        with self.assertRaises(A.ArtifactError):
            A.restore_to_new_directory(altered, self.root / "still_checked")

    def release(self, *, prefix="FENCINGLY/webapp/", extra=()):
        files = {"fencingly_v2/__init__.py": b"", "fencingly_v2/artifact_bundle.py": b"trusted source fixture",
                 "fencingly_v2/colab_workflow.py": b"trusted source fixture", "fencingly_v2/training_recipe.py": b"trusted source fixture",
                 "fencingly_v2/epoch_checkpoint.py": b"trusted source fixture", "fencingly_v2/measurement_artifacts.py": b"trusted source fixture",
                 "webapp_react/server.py": b"native server fixture", "webapp_react/frontend/dist/index.html": b"<html>same React release</html>"}
        return self.zip([(prefix + name, value) for name, value in files.items()] + list(extra), name="release.zip")

    def test_trusted_release_extracts_only_shared_webapp_root(self):
        path = self.release(extra=[("FENCINGLY/study/es/paper.txt", b"study not copied into webapp")])
        report = A.extract_release_to_new_directory(path, self.root / "release_root", expected_sha256=A.sha256_file(path))
        root = Path(report["root"])
        self.assertTrue((root / "webapp_react" / "frontend" / "dist" / "index.html").is_file())
        self.assertFalse((root / "study").exists())
        self.assertEqual(report["authenticity"], "supplied_checksum_matched")

    def test_release_bad_hash_and_unsafe_unused_entry_rejected(self):
        path = self.release()
        with self.assertRaises(A.ArtifactError):
            A.inspect_release(path, expected_sha256="0" * 64)
        for entry in ("FENCINGLY/study/../escape.txt", "FENCINGLY/webapp/node_modules/package.json", "FENCINGLY/webapp/video.mp4"):
            path = self.release(extra=[(entry, b"x")])
            with self.subTest(entry=entry), self.assertRaises(A.ArtifactError):
                A.inspect_release(path)

    def test_release_missing_react_dist_does_not_fall_back_to_another_ui(self):
        path = self.release()
        missing = self.mutate(path, lambda entries: [(name, value) for name, value in entries if not name.endswith("index.html")])
        with self.assertRaises(A.ArtifactError):
            A.inspect_release(missing)


if __name__ == "__main__":
    unittest.main()
