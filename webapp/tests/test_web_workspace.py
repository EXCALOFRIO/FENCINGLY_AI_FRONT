import asyncio
import importlib
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from webapp_react.application_state import ApplicationState, WorkspaceContextMiddleware
from webapp_react.workspace_service import prepare_workspace, validate_pose_archive


class WebWorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session = tempfile.TemporaryDirectory()
        with patch.dict(os.environ, {"FENCINGLY_WORK": cls.session.name, "FENCINGLY_FIE": "0"}):
            cls.server = importlib.import_module("webapp_react.server")

    @classmethod
    def tearDownClass(cls):
        cls.session.cleanup()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def fixture(self):
        work = self.root / "source"
        (work / "npz").mkdir(parents=True)
        row = dict(clip_id="one", status="ok", fotl_name="A", fotr_name="B", year=2023,
                   tournament_id="event", weapon="foil", gender="female", touch="left", left_score=1, right_score=0)
        pd.DataFrame([row]).to_csv(work / "manifest_foil.csv", index=False)
        pd.DataFrame([row]).to_csv(work / "npz" / "index.csv", index=False)
        self.pose(work / "npz" / "one.npz")
        return work

    def pose(self, path, fps=30., times=None):
        p = np.zeros((4, 2, 17, 3), np.float32)
        np.savez_compressed(path, poses=p, lights=np.zeros((4, 4), np.float32),
                            meta_json=json.dumps({"fps": fps, "f0": 0, "size": [1280, 720]}),
                            time_s=np.arange(4) / 30 if times is None else times)

    def test_inspect_and_prepare_do_not_activate_or_mutate_source(self):
        from fencingly_v2.artifact_bundle import export_workspace
        source = self.fixture()
        before = (source / "manifest_foil.csv").read_bytes()
        archive = self.root / "data.zip"
        export_workspace(source, archive)
        old = self.server.Store(str(self.root / "old"), None, [], None, use_fie=False)
        state = ApplicationState(old)
        candidate, summary = prepare_workspace(archive, self.root / "imported", old, self.server.Store)
        self.assertIs(state.active, old)
        self.assertEqual(summary["records"], 1)
        self.assertEqual(summary["processed_clips"], 1)
        self.assertFalse(summary["model_verified"])
        self.assertEqual(candidate.manifest().clip_id.tolist(), ["one"])
        self.assertEqual((source / "manifest_foil.csv").read_bytes(), before)

    def test_offline_photo_uses_the_cached_file_without_a_profile_request(self):
        store = self.server.Store(str(self.root / "offline"), None, [], None, use_fie=False)
        photo = store.work_dir / "fie_cache" / "photos" / "A_123.jpg"
        photo.parent.mkdir(parents=True)
        photo.write_bytes(b"fixture image bytes")
        with patch.object(store, "fie_info", side_effect=AssertionError("offline profile lookup")):
            self.assertTrue(store.has_photo_cached("A"))
            self.assertEqual(store.photo_path("A"), photo)

    def test_offline_photo_does_not_choose_between_ambiguous_cached_identities(self):
        store = self.server.Store(str(self.root / "offline"), None, [], None, use_fie=False)
        directory = store.work_dir / "fie_cache" / "photos"
        directory.mkdir(parents=True)
        for identifier in (123, 456):
            (directory / f"A_{identifier}.jpg").write_bytes(b"fixture image bytes")
        self.assertFalse(store.has_photo_cached("A"))
        self.assertIsNone(store.photo_path("A"))

    def test_time_budget_prevents_extreme_resampling(self):
        for fps, times in ((1e-12, None), (30., np.array([0., 1., 2., 1e12])), (30., np.array([0., 1., 1., 2.]))):
            with self.subTest(fps=fps, times=times):
                path = self.root / "invalid.npz"
                self.pose(path, fps=fps, times=times)
                with self.assertRaises(ValueError):
                    validate_pose_archive(path)

    def test_invalid_model_import_preserves_existing_model(self):
        from fencingly_v2 import train as TR
        store = self.server.Store(str(self.root / "data"), None, [], None, use_fie=False)
        existing = object()
        store.bundle_zip = self.root / "previous.zip"
        store._c["model"] = (existing, {"old": True})
        with patch.object(TR, "load_bundle", side_effect=ValueError("invalid new bundle")):
            model, _ = store.set_bundle(str(self.root / "bad.zip"))
        self.assertIsNone(model)
        self.assertIs(store.model()[0], existing)
        self.assertEqual(store.bundle_zip.name, "previous.zip")

    def test_request_snapshot_survives_activation(self):
        old = types.SimpleNamespace(value=1)
        new = types.SimpleNamespace(value=2)
        state = ApplicationState(old)
        token = state.bind()
        state.activate(new)
        self.assertEqual(state.proxy.value, 1)
        state.reset(token)
        self.assertEqual(state.proxy.value, 2)

    def test_failed_activation_persistence_preserves_current_workspace(self):
        old = self.server.Store(str(self.root / "old"), None, [], None, use_fie=False)
        new = self.server.Store(str(self.root / "new"), None, [], None, use_fie=False)
        state = ApplicationState(old)
        identifier = "a" * 32
        with patch.object(self.server, "APP_STATE", state), patch.object(self.server, "PREPARED_WORKSPACES", {identifier: (new, {})}), patch.object(self.server, "_persist_workspace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.server.api_workspace_activate(identifier)
        self.assertIs(state.active, old)
        self.assertEqual(state.generation, 0)


class UploadBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_declared_large_body_is_rejected_before_application(self):
        from webapp_react import transfers as T
        called = []
        sent = []
        async def app(scope, receive, send):
            called.append(True)
        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}
        async def send(message):
            sent.append(message)
        scope = {"type": "http", "method": "POST", "path": "/api/workspace", "headers": [(b"content-length", b"100")]}
        with patch.object(T, "MAX_WORKSPACE_UPLOAD", 16):
            await T.UploadLimitMiddleware(app)(scope, receive, send)
        self.assertFalse(called)
        self.assertEqual(sent[0]["status"], 413)

    async def test_chunked_body_is_bounded_without_a_length_header(self):
        from webapp_react import transfers as T
        sent = []
        chunks = iter([b"a" * 10, b"b" * 10])
        async def app(scope, receive, send):
            await receive()
            await receive()
        async def receive():
            return {"type": "http.request", "body": next(chunks), "more_body": True}
        async def send(message):
            sent.append(message)
        scope = {"type": "http", "method": "POST", "path": "/api/workspace", "headers": []}
        with patch.object(T, "MAX_WORKSPACE_UPLOAD", 16):
            await T.UploadLimitMiddleware(app)(scope, receive, send)
        self.assertEqual(sent[0]["status"], 413)

    async def test_model_overflow_removes_only_new_partial_file(self):
        from webapp_react import transfers as T
        with tempfile.TemporaryDirectory() as directory:
            sentinel = Path(directory) / "existing.txt"
            sentinel.write_text("keep", encoding="utf-8")
            class Upload:
                async def read(self, size):
                    return b"a" * 10
            with patch.object(T, "MAX_MODEL_UPLOAD", 8), self.assertRaises(T.HTTPException):
                await T.save_model_upload(Upload(), directory)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
            self.assertEqual(list(Path(directory).glob("*.zip")), [])


if __name__ == "__main__":
    unittest.main()
