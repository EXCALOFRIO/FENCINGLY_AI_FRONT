from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch
from fencingly_v2 import artifact_bundle as A, colab_workflow as C, pipeline as PL
from portable_colab_fixtures import row, npz


TEST_ROOT = Path(__file__).resolve().parents[1] / "agents" / "deep_colab_20260905"


class FixtureProcessor:
    device = "cpu"
    config = PL.pipeline_config()

    def __init__(self, status="ok", fail=False):
        self.calls = []
        self.status, self.fail = status, fail

    def __call__(self, path, work, original, budget):
        self.calls.append((str(path), threading.current_thread().name))
        if self.fail:
            raise RuntimeError("fixture extraction failure")
        if self.status not in ("ok", "cached"):
            return {"clip_id": original["clip_id"], "status": self.status}, []
        value = npz(work / "npz" / f"{original['clip_id']}.npz", split=original["split"], y=original["y"])
        value["status"] = self.status
        value["qc_blocking"] = []
        evidence = work / "analysis" / f"{original['clip_id']}.json"
        C.write_json(evidence, {"fixture": True, "interpolation_added": False})
        files = [evidence]
        for folder in ("qc", "moments", "measurements"):
            target = work / "analysis" / folder / f"{original['clip_id']}.json"
            C.write_json(target, {"fixture": True, "kind": folder, "not_a_real_measurement": True})
            files.append(target)
        value["deletion_artifacts_complete"] = True
        return value, files


class PortableWorkflowTests(unittest.TestCase):
    def setUp(self):
        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="workflow_fixture_", dir=TEST_ROOT)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.work, self.registry = C.ensure_workspace(self.root / "work", self.root / "global.json")
        self.local = self.root / "originals"
        self.local.mkdir()
        self.processor = FixtureProcessor()

    def video(self, clip_id="clipA"):
        path = self.local / f"{clip_id}.mp4"
        path.write_bytes(b"original fixture video " + clip_id.encode())
        return path

    def downloader(self, url, destination, budget):
        destination.write_bytes(b"run downloaded fixture " + str(url).encode())
        return destination

    def run_one(self, **kwargs):
        return C.run_data([row()], self.work, self.processor, **kwargs)

    def test_defaults_never_download_and_report_missing(self):
        download = Mock(side_effect=AssertionError("network forbidden"))
        result = self.run_one(download_fn=download)
        self.assertEqual(result["n_failed"], 1)
        download.assert_not_called()
        self.assertEqual(self.processor.calls, [])

    def test_preexisting_local_import_is_never_deleted_even_when_switch_is_true(self):
        path = self.video()
        digest = A.sha256_file(path)
        result = self.run_one(local_paths={"clipA": path}, delete_downloads=True)
        self.assertEqual(result["n_ok"], 1)
        self.assertTrue(path.exists())
        self.assertEqual(A.sha256_file(path), digest)
        self.assertFalse(result["rows"][0]["temporary_download_deleted"])

    def test_only_this_run_successful_downloaded_mp4_is_deleted(self):
        original = self.video()
        weights = self.root / "model.pt"
        weights.write_bytes(b"weights untouched")
        history = self.work / "history.txt"
        history.write_text("preserve", encoding="utf-8")
        result = self.run_one(download_missing=True, delete_downloads=True, download_fn=self.downloader)
        self.assertEqual(result["n_ok"], 1)
        self.assertTrue(result["rows"][0]["temporary_download_deleted"])
        self.assertEqual(list((self.work / "_downloads").rglob("*.mp4")), [])
        self.assertTrue(original.is_file())
        self.assertEqual(weights.read_bytes(), b"weights untouched")
        self.assertEqual(history.read_text(), "preserve")
        self.assertIsNotNone(C.ClipLedger(self.work).verified("clipA"))

    def test_downloads_are_preserved_by_default(self):
        result = self.run_one(download_missing=True, download_fn=self.downloader)
        self.assertEqual(result["n_ok"], 1)
        self.assertEqual(len(list((self.work / "_downloads").rglob("*.mp4"))), 1)

    def test_extraction_failure_never_deletes_download(self):
        self.processor.fail = True
        result = self.run_one(download_missing=True, delete_downloads=True, download_fn=self.downloader)
        self.assertEqual(result["n_failed"], 1)
        self.assertEqual(len(list((self.work / "_downloads").rglob("*.mp4"))), 1)
        self.assertIsNone(C.ClipLedger(self.work).verified("clipA"))

    def test_cached_status_never_authorizes_deletion(self):
        self.processor.status = "cached"
        result = self.run_one(download_missing=True, delete_downloads=True, download_fn=self.downloader)
        self.assertEqual(result["n_ok"], 1)
        self.assertFalse(result["rows"][0]["temporary_download_deleted"])
        self.assertEqual(len(list((self.work / "_downloads").rglob("*.mp4"))), 1)

    def test_checkpoint_io_failure_is_not_swallowed_or_used_to_delete_video(self):
        with patch.object(C.ClipLedger, "commit", side_effect=OSError("checkpoint disk failure")):
            with self.assertRaisesRegex(OSError, "checkpoint"):
                self.run_one(download_missing=True, delete_downloads=True, download_fn=self.downloader)
        self.assertEqual(len(list((self.work / "_downloads").rglob("*.mp4"))), 1)
        self.assertTrue((self.work / "npz" / "clipA.npz").exists())
        self.assertFalse((self.work / "checkpoints" / "clips" / "clipA.json").exists())

    def test_invalid_npz_result_does_not_mark_success_or_delete(self):
        def invalid(path, work, original, budget):
            (work / "npz" / "clipA.npz").write_bytes(b"broken archive")
            return row(), []
        with self.assertRaises(ValueError):
            C.run_data([row()], self.work, invalid, download_missing=True, delete_downloads=True, download_fn=self.downloader)
        self.assertEqual(len(list((self.work / "_downloads").rglob("*.mp4"))), 1)

    def test_partial_download_failure_is_preserved_and_not_processed(self):
        def fail(url, destination, budget):
            destination.with_suffix(".mp4.part").write_bytes(b"partial")
            raise OSError("fixture transfer failed")
        result = self.run_one(download_missing=True, delete_downloads=True, download_fn=fail)
        self.assertEqual(result["n_failed"], 1)
        self.assertEqual(len(list((self.work / "_downloads").rglob("*.part"))), 1)
        self.assertEqual(self.processor.calls, [])

    def test_malicious_downloader_cannot_return_an_original_as_owned(self):
        original = self.video()
        result = self.run_one(download_missing=True, delete_downloads=True,
                              download_fn=lambda url, destination, budget: original)
        self.assertEqual(result["n_failed"], 1)
        self.assertTrue(original.is_file())
        self.assertEqual(self.processor.calls, [])

    def test_resume_validates_hashes_and_does_not_repeat_processing(self):
        original = self.video()
        self.run_one(local_paths={"clipA": original})
        before = A.sha256_file(self.work / "npz" / "clipA.npz")
        result = self.run_one(local_paths={"clipA": original}, delete_downloads=True)
        self.assertEqual(result["resumed"], 1)
        self.assertEqual(len(self.processor.calls), 1)
        self.assertEqual(A.sha256_file(self.work / "npz" / "clipA.npz"), before)
        self.assertTrue(original.is_file())

    def test_resume_from_data_only_zip_without_originals(self):
        self.run_one(download_missing=True, delete_downloads=True, download_fn=self.downloader)
        archive = A.export_workspace(self.work, self.root / "snapshot.zip")
        restored = A.restore_to_new_directory(archive["path"], self.root / "restored")
        processor = FixtureProcessor()
        result = C.run_data([row()], restored["destination"], processor)
        self.assertEqual(result["resumed"], 1)
        self.assertEqual(processor.calls, [])

    def test_changed_original_and_changed_evidence_block_resume(self):
        path = self.video()
        self.run_one(local_paths={"clipA": path})
        path.write_bytes(b"changed original")
        with self.assertRaisesRegex(C.WorkflowError, "Source video changed"):
            self.run_one(local_paths={"clipA": path})
        evidence = self.work / "analysis" / "clipA.json"
        evidence.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(C.WorkflowError, "evidence checksum"):
            self.run_one()

    def test_existing_npz_without_checkpoint_is_never_overwritten(self):
        npz(self.work / "npz" / "clipA.npz")
        digest = A.sha256_file(self.work / "npz" / "clipA.npz")
        with self.assertRaisesRegex(C.WorkflowError, "without a validated checkpoint"):
            self.run_one(download_missing=True, download_fn=self.downloader)
        self.assertEqual(A.sha256_file(self.work / "npz" / "clipA.npz"), digest)

    def test_wrong_run_or_outside_download_root_never_deletes(self):
        path = self.video()
        self.run_one(local_paths={"clipA": path})
        ledger = C.ClipLedger(self.work)
        checkpoint = ledger.verified("clipA")
        owned = {str(path): {"run_id": "other", "clip_id": "clipA", "run_download_root": str(self.local), "sha256": A.sha256_file(path)}}
        self.assertFalse(C.delete_owned_download(path, owned_downloads=owned, run_id=checkpoint["run_id"], ledger=ledger, clip_id="clipA"))
        owned[str(path)]["run_id"] = checkpoint["run_id"]
        owned[str(path)]["run_download_root"] = str(self.work / "_downloads")
        self.assertFalse(C.delete_owned_download(path, owned_downloads=owned, run_id=checkpoint["run_id"], ledger=ledger, clip_id="clipA"))
        self.assertTrue(path.is_file())

    def test_checkpoint_callback_error_is_explicit_and_prior_clip_is_resumable(self):
        path = self.video()
        callback = Mock(side_effect=OSError("Drive disconnected"))
        with self.assertRaisesRegex(OSError, "Drive disconnected"):
            self.run_one(local_paths={"clipA": path}, budget=replace(C.RunBudget(), checkpoint_every=1), on_checkpoint=callback)
        self.assertIsNotNone(C.ClipLedger(self.work).verified("clipA"))
        self.assertTrue(path.is_file())

    def test_queue_is_bounded_and_processor_has_one_consumer(self):
        active, peak = 0, 0
        lock = threading.Lock()
        def download(url, destination, budget):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(.01)
            result = self.downloader(url, destination, budget)
            with lock:
                active -= 1
            return result
        result = C.run_data([row(f"clip{i}") for i in range(6)], self.work, self.processor, download_missing=True,
                            download_fn=download, budget=C.RunBudget(download_workers=2, queue_size=2))
        self.assertEqual(result["n_ok"], 6)
        self.assertLessEqual(peak, 2)
        self.assertEqual({thread for _, thread in self.processor.calls}, {threading.current_thread().name})

    def test_small_cpu_mode_and_no_disk_fail_before_decoder(self):
        with self.assertRaisesRegex(C.WorkflowError, "No GPU detected") as caught:
            C.run_data([row(f"clip{i}") for i in range(7)], self.work, self.processor)
        message = str(caught.exception)
        self.assertIn(str(C.RunBudget.cpu_clip_limit), message)
        self.assertIn("Runtime > Change runtime type > GPU", message)
        self.assertIn("cpu_clip_limit", message)
        with patch.object(C.shutil, "disk_usage", return_value=SimpleNamespace(free=0)):
            result = self.run_one(local_paths={"clipA": self.video()})
        self.assertEqual(result["n_failed"], 1)
        self.assertEqual(self.processor.calls, [])

    def test_decode_budget_refuses_high_resolution_or_long_video_without_decoding(self):
        budget = C.RunBudget(max_decoded_bytes=10000)
        probe = {"fps": 60., "frames": 600, "width": 1920, "height": 1080, "duration_s": 10.}
        with self.assertRaisesRegex(C.WorkflowError, "planning budget"):
            C.check_decode_budget(probe, budget)
        probe["duration_s"] = 10000
        with self.assertRaisesRegex(C.WorkflowError, "duration/resolution"):
            C.check_decode_budget(probe, C.RunBudget())

    def test_resource_plan_respects_cpu_no_cuda_and_small_ram(self):
        report = {"gpu": {"available": False}, "ram": {"free_gb": 1.1}, "cpu": {"cores": 1}}
        plan = C.resource_plan(report)
        self.assertFalse(plan["half"])
        self.assertFalse(plan["amp"])
        self.assertEqual(plan["budget"]["queue_size"], 1)
        self.assertEqual(plan["decoded_queue"], 1)
        with self.assertRaises(C.WorkflowError):
            C.resource_plan({**report, "ram": {"free_gb": .5}})

    def test_decode_planning_factor_admits_measured_1080p50_windows(self):
        probe = {"fps": 50., "frames": 500, "width": 1920, "height": 1080, "duration_s": 10.}
        frames = C.decoded_window_frames(probe)
        self.assertEqual(frames, 265)
        one_copy = frames * 1920 * 1080 * 3
        standard = C.RunBudget(max_decoded_bytes=int(min(6.0, 12.7 * .35) * 1024 ** 3))
        estimated = C.check_decode_budget(probe, standard)
        self.assertEqual(estimated, one_copy * C.DECODE_COPY_FACTOR)
        self.assertLess(estimated, standard.max_decoded_bytes)
        self.assertGreater(C.DECODE_COPY_FACTOR * one_copy, 1.66 * 1024 ** 3)

    def test_resource_plan_scales_parallelism_and_download_budget(self):
        report = {"gpu": {"available": True, "free_gb": 15}, "ram": {"free_gb": 50}, "cpu": {"cores": 12}}
        plan = C.resource_plan(report, clips=25139)
        self.assertEqual(plan["budget"]["download_workers"], 4)
        self.assertEqual(plan["budget"]["queue_size"], 4)
        self.assertEqual(plan["cpu_workers"], 8)
        self.assertGreater(plan["budget"]["max_download_total_bytes"], 25139 * 3 * 1024 ** 2)
        self.assertEqual(plan["planned_clips"], 25139)
        small = C.resource_plan(report)
        self.assertEqual(small["budget"]["max_download_total_bytes"], C.RunBudget.max_download_total_bytes)

    def test_runtime_verdict_blocks_loudly_before_any_work(self):
        cpu = C.runtime_verdict({"gpu": {"available": False}, "ram": {"free_gb": 12}, "cpu": {"cores": 2}}, clips=25139)
        self.assertFalse(cpu["ok"])
        self.assertTrue(any("Runtime > Change runtime type > GPU" in text for text in cpu["blocking"]))
        good = C.runtime_verdict({"gpu": {"available": True, "free_gb": 15}, "ram": {"free_gb": 50}, "cpu": {"cores": 12}},
                                 clips=25139)
        self.assertTrue(good["ok"])
        self.assertEqual(good["blocking"], [])
        self.assertGreater(good["estimated_hours"], 0)
        thin = C.runtime_verdict({"gpu": {"available": True, "free_gb": 15}, "ram": {"free_gb": 12}, "cpu": {"cores": 2}},
                                 clips=100)
        self.assertTrue(thin["ok"])
        self.assertTrue(any("vCPU" in text for text in thin["warnings"]))
        small = C.runtime_verdict({"gpu": {"available": False}, "ram": {"free_gb": 2.}, "cpu": {"cores": 1}},
                                  clips=C.RunBudget.cpu_clip_limit)
        self.assertTrue(small["ok"])
        self.assertEqual(small["blocking"], [])
        self.assertTrue(any("Fine for a rehearsal" in text for text in small["warnings"]))
        over = C.runtime_verdict({"gpu": {"available": False}, "ram": {"free_gb": 2.}, "cpu": {"cores": 1}},
                                 clips=C.RunBudget.cpu_clip_limit + 1)
        self.assertFalse(over["ok"])

    def test_stratified_percent_sample_is_proportional_deterministic_and_spread(self):
        frame = pd.DataFrame([{"clip_id": f"c{index}", "tournament_id": f"t{index % 5}",
                               "bout_id": f"b{index % 25}"} for index in range(1000)])
        sample, diagnostics = C.stratified_percent_sample(frame, 10)
        self.assertEqual(len(sample), 100)
        self.assertEqual(diagnostics["strata_in_sample"], 5)
        self.assertEqual(sorted(sample["tournament_id"].value_counts().tolist()), [20, 20, 20, 20, 20])
        self.assertEqual(diagnostics["method"],
                         "proportional_largest_remainder_by_tournament_then_round_robin_by_bout")
        again, _ = C.stratified_percent_sample(frame, 10)
        self.assertEqual(sample["clip_id"].tolist(), again["clip_id"].tolist())
        other, _ = C.stratified_percent_sample(frame, 10, seed=99)
        self.assertNotEqual(sample["clip_id"].tolist(), other["clip_id"].tolist())
        everything, _ = C.stratified_percent_sample(frame, 100)
        self.assertEqual(len(everything), 1000)
        tiny, _ = C.stratified_percent_sample(frame, 0.01)
        self.assertEqual(len(tiny), 1)
        for bad in (0, -1, 101, float("nan"), True):
            with self.assertRaises(C.WorkflowError):
                C.stratified_percent_sample(frame, bad)

    def test_stratified_sample_keeps_uneven_tournaments_proportional(self):
        rows = ([{"clip_id": f"a{i}", "tournament_id": "big", "bout_id": f"ab{i % 9}"} for i in range(900)]
                + [{"clip_id": f"b{i}", "tournament_id": "small", "bout_id": f"sb{i % 2}"} for i in range(100)])
        sample, diagnostics = C.stratified_percent_sample(pd.DataFrame(rows), 5)
        counts = sample["tournament_id"].value_counts().to_dict()
        self.assertEqual(counts, {"big": 45, "small": 5})
        self.assertEqual(diagnostics["selected"], 50)
        self.assertGreater(sample[sample["tournament_id"] == "big"]["bout_id"].nunique(), 5)

    def test_gpu_plan_and_half_branch_are_simulated_not_real_cuda(self):
        report = {"gpu": {"available": True, "free_gb": 12}, "ram": {"free_gb": 10}, "cpu": {"cores": 2}}
        plan = C.resource_plan(report)
        C.check_decode_budget({"fps": 30., "frames": 300, "width": 1920, "height": 1080, "duration_s": 10.},
                              C.RunBudget(**plan["budget"]))
        weights = self.root / "weights.pt"
        weights.write_bytes(b"fixture not actual weights")
        from fencingly_v2 import pose as P
        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(P, "PoseExtractor") as extractor:
            C.create_extractor(weights, plan)
            self.assertTrue(extractor.call_args.kwargs["half"])
            self.assertEqual(extractor.call_args.kwargs["device"], "cuda")
        with patch.object(torch.cuda, "is_available", return_value=False), self.assertRaises(C.WorkflowError):
            C.create_extractor(weights, plan)
        plan["device"] = "cpu"
        with patch.object(P, "PoseExtractor") as extractor:
            C.create_extractor(weights, plan)
            self.assertFalse(extractor.call_args.kwargs["half"])

    def test_gpu_oom_batch_halving_uses_native_stages_with_fixture(self):
        from fencingly_v2 import resources as R
        extractor = SimpleNamespace(device="cuda", batch=8)
        processor = C.NativeProcessor(extractor, audio=False, qc=False, web_moments=False)
        batches = []
        def gpu(prep, ext):
            batches.append(ext.batch)
            if ext.batch > 2:
                raise torch.cuda.OutOfMemoryError("simulated only")
            return {"meta": {}}
        probe = {"fps": 30., "frames": 150, "width": 32, "height": 16, "duration_s": 5.}
        with patch.object(C, "probe_video", return_value=probe), patch.object(PL, "stage_prepare", return_value={"status": "prepared"}), \
             patch.object(PL, "stage_gpu", side_effect=gpu), patch.object(PL, "stage_save", return_value={"clip_id": "clipA", "status": "pose_fail"}), \
             patch.object(R, "free_memory", return_value={}):
            result, _ = processor(self.root / "clipA.mp4", self.work, row(), C.RunBudget())
        self.assertEqual(result["status"], "pose_fail")
        self.assertEqual(batches, [8, 4, 2])

    def test_invalid_local_id_or_legacy_npz_is_not_promoted(self):
        path = self.work / "npz" / "old.npz"
        np.savez(path, meta_json=json.dumps({"clip_id": "old"}), poses=np.zeros((2, 2, 17, 3)))
        with self.assertRaises(C.WorkflowError):
            C.validate_current_npz(path)
        for value in ("../clip", "C:clip", "bad/name", "NUL", ""):
            with self.subTest(value=value), self.assertRaises(ValueError):
                C.run_data([row(value)], self.work, self.processor)

    def test_global_registry_must_be_external_and_creation_is_explicit(self):
        with self.assertRaises(C.WorkflowError):
            C.ensure_workspace(self.work, self.work / "store" / "splits.json")
        source = self.root / "source.json"
        source.write_text(json.dumps([row()]), encoding="utf-8")
        with self.assertRaisesRegex(C.WorkflowError, "Missing GLOBAL registry"):
            C.prepare_data_manifest(source, self.work, self.registry)
        self.assertFalse(self.registry.exists())

    def test_manifest_selection_uses_real_local_files_not_source_record_count(self):
        records = [row(f"clip{i}", split=("train", "val", "test")[i % 3]) for i in range(9)]
        source = self.root / "source.json"
        source.write_text(json.dumps(records), encoding="utf-8")
        paths = {f"clip{i}": self.video(f"clip{i}") for i in (0, 1, 2)}
        selected, provenance = C.prepare_data_manifest(source, self.work, self.registry, local_paths=paths,
                               max_clips=2, allow_new_registry=True)
        self.assertEqual(provenance["source_records"], 9)
        self.assertEqual(provenance["locally_mapped_files"], 3)
        self.assertEqual(len(selected), 2)
        self.assertEqual(provenance["independence"], "not_established")

    def test_global_registry_known_split_collision_fails(self):
        records = [row("first", split="train", tournament="same"), row("second", split="test", tournament="same")]
        source = self.root / "source.json"
        source.write_text(json.dumps(records), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "ambiguo|Fuga"):
            C.prepare_data_manifest(source, self.work, self.registry, download_missing=True, allow_new_registry=True)
        self.assertFalse(self.registry.exists())

    def test_offline_fie_miss_never_performs_network(self):
        import requests
        with patch.object(requests.Session, "get", side_effect=AssertionError("No network")) as network:
            report = C.prefetch_fie(self.work, events=[{"season": 2023, "tournament_id": 1, "competition_id": 2}])
        network.assert_not_called()
        self.assertEqual(report["requests"], 0)
        self.assertEqual(len(report["errors"]), 1)
        self.assertTrue(report["errors"][0]["missing_is_not_zero"])

    def test_fie_global_spacing_including_failure_uses_one_gate(self):
        clock = [100.]
        calls = []
        def now():
            return clock[0]
        def sleep(value):
            clock[0] += value
        def request():
            calls.append(now())
        with patch.object(C.FIEGlobalRateGate, "_last", 0.0):
            for _ in range(3):
                C.FIEGlobalRateGate.call(request, clock=now, sleep=sleep)
        self.assertTrue(all(b - a >= .65 - 1e-9 for a, b in zip(calls, calls[1:])))
        with self.assertRaises(C.WorkflowError):
            C.FIEGlobalRateGate.call(request, min_delay=.1)

    def test_fie_prefetch_limits_and_verified_identity_only(self):
        records = [row("x"), row("y"), row("z")]
        records[1]["fotl_name"] = records[0]["fotl_name"]
        ids = C.top_fencer_ids(records, {records[0]["fotl_name"]: 19878}, limit=1)
        self.assertEqual(ids, [19878])
        self.assertEqual(C.top_fencer_ids(records, {}, limit=8), [])
        with self.assertRaises(C.WorkflowError):
            C.prefetch_fie(self.work, events=[{}] * 9)

    def test_seed_fie_cache_preserves_original_bytes_and_fetch_provenance(self):
        source = self.root / "cache_source"
        (source / "responses" / "request").mkdir(parents=True)
        (source / "objects").mkdir()
        raw = b'{"fixture":true}'
        digest = hashlib.sha256(raw).hexdigest()
        path = source / "objects" / f"{digest}.bin"
        path.write_bytes(raw)
        provenance = {"source_url": "https://fie.org/api/fie/fencer/19878", "request_params": {}, "sha256": digest,
                      "fetched_at": datetime.now(timezone.utc).isoformat(), "http_status": 200}
        (source / "responses" / "request" / "snapshot.json").write_text(json.dumps(provenance), encoding="utf-8")
        result = C.seed_fie_cache(source, self.work / "fie_tournaments_cache")
        self.assertEqual(result["network_requests"], 0)
        self.assertEqual(result["snapshots_imported"], 1)
        self.assertEqual(path.read_bytes(), raw)
        client = C.fie_client(self.work / "fie_tournaments_cache", online=False)
        self.assertEqual(client.athlete_profile(19878), {"fixture": True})
        self.assertTrue(client.last_response_metadata["cache_hit"])

    def test_failed_drive_snapshot_keeps_successful_current_run_download(self):
        callback = Mock(side_effect=OSError("Drive snapshot failed"))
        with self.assertRaisesRegex(OSError, "Drive snapshot failed"):
            self.run_one(download_missing=True, delete_downloads=True, download_fn=self.downloader, on_checkpoint=callback)
        self.assertEqual(len(list((self.work / "_downloads").rglob("*.mp4"))), 1)
        self.assertIsNotNone(C.ClipLedger(self.work).verified("clipA"))

    def test_local_duplicate_ids_require_explicit_resolution(self):
        first = self.video()
        second = self.root / "other"
        second.mkdir()
        (second / first.name).write_bytes(first.read_bytes())
        with self.assertRaisesRegex(C.WorkflowError, "Ambiguous local clip"):
            C.local_video_map([self.local, second])

    def test_manifest_resume_after_global_history_growth_and_store_external_selection(self):
        from fencingly_v2 import training_recipe as R
        records = [row(f"c{i}", split=("train", "val", "test")[i % 3], y=i % 2) for i in range(6)]
        source = self.root / "source.json"
        source.write_text(json.dumps(records), encoding="utf-8")
        paths = {record["clip_id"]: self.video(record["clip_id"]) for record in records}
        selected, _ = C.prepare_data_manifest(source, self.work, self.registry, max_clips=6,
                           local_paths=paths, allow_new_registry=True)
        C.run_data(selected, self.work, self.processor, local_paths=paths)
        manifest_hash = A.sha256_file(self.work / "manifest_foil.csv")
        C.finalize_data_index(self.work, self.registry)
        again, _ = C.prepare_data_manifest(source, self.work, self.registry, max_clips=6, local_paths=paths)
        self.assertEqual(len(again), 6)
        self.assertEqual(A.sha256_file(self.work / "manifest_foil.csv"), manifest_hash)
        result = C.build_current_store(self.work, self.registry)
        self.assertEqual(result["n"], 6)
        store_hashes = {path.name: A.sha256_file(path) for path in (self.work / "store").iterdir()}
        with R.open_training_inputs(self.work, split_registry=self.registry) as inputs:
            self.assertEqual([len(inputs[split]) for split in ("train", "val", "test")], [2, 2, 2])
        self.assertEqual(store_hashes, {path.name: A.sha256_file(path) for path in (self.work / "store").iterdir()})
        self.assertTrue(C.build_current_store(self.work, self.registry)["reused"])

    def test_external_video_identity_is_checked_against_view_splits_not_just_base_store(self):
        from fencingly_v2 import training_recipe as R, split_contract as SC, store as ST
        records = [row(f"v{i}", split=("train", "train", "val", "test")[i], tournament=f"t{i}_2023", y=i % 2) for i in range(4)]
        source = self.root / "source.json"
        source.write_text(json.dumps(records), encoding="utf-8")
        paths = {item["clip_id"]: self.video(item["clip_id"]) for item in records}
        paths["v1"].write_bytes(paths["v0"].read_bytes())
        selected, _ = C.prepare_data_manifest(source, self.work, self.registry, max_clips=4, local_paths=paths, allow_new_registry=True)
        C.run_data(selected, self.work, self.processor, local_paths=paths)
        C.build_current_store(self.work, self.registry)
        with ST.Store(self.work / "store") as base:
            alternate = base.meta.copy()
        alternate.loc[alternate["clip_id"] == "v1", "split"] = "val"
        alternate_registry = self.root / "alternate_global.json"
        SC.frozen_splits(alternate, alternate_registry)
        with self.assertRaisesRegex(ValueError, "video_sha256|Fuga"):
            with R.open_training_inputs(self.work, split_registry=alternate_registry):
                self.fail("Known duplicate video crossed view partitions")

    def test_install_requires_explicit_approval_and_never_auto_installs_torch(self):
        with patch.object(C.subprocess, "run") as install:
            with self.assertRaises(C.WorkflowError):
                C.install_missing()
            with patch.object(C, "dependency_report", return_value={"missing": ["torch"]}):
                with self.assertRaises(C.WorkflowError):
                    C.install_missing(approved=True)
        install.assert_not_called()

    def test_shared_web_command_points_to_exact_release_react_dist(self):
        release = self.root / "release"
        (release / "fencingly_v2").mkdir(parents=True)
        (release / "webapp_react" / "frontend" / "dist").mkdir(parents=True)
        (release / "webapp_react" / "server.py").write_text("fixture not executed", encoding="utf-8")
        dist = release / "webapp_react" / "frontend" / "dist"
        (dist / "index.html").write_text("native React fixture", encoding="utf-8")
        command = C.shared_web_command(release, self.work)
        self.assertEqual(command[command.index("--dist") + 1], str(dist.resolve()))
        self.assertIn("--no-fie", command)
        self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
        self.assertFalse(any("gradio" in part.lower() for part in command))

    def web_fixture(self):
        root = self.root / "web_release"
        (root / "fencingly_v2").mkdir(parents=True)
        dist = root / "webapp_react" / "frontend" / "dist"
        dist.mkdir(parents=True)
        (root / "webapp_react" / "server.py").write_text("fixture, never executed", encoding="utf-8")
        (dist / "index.html").write_bytes(b"<html>the exact release fixture</html>")
        return root

    def test_occupied_web_port_is_not_reused_or_stopped(self):
        root = self.web_fixture()
        with patch("socket.socket") as sockets, patch.object(C.subprocess, "Popen") as process:
            sockets.return_value.__enter__.return_value.bind.side_effect = OSError("occupied")
            with self.assertRaisesRegex(C.WorkflowError, "already occupied"):
                C.start_shared_web(root, self.work)
        process.assert_not_called()

    def test_web_readiness_requires_exact_release_html_with_fixture(self):
        import io
        root = self.web_fixture()
        html = (root / "webapp_react" / "frontend" / "dist" / "index.html").read_bytes()
        response = io.BytesIO(html)
        response.status = 200
        process = Mock()
        process.poll.return_value = None
        with patch("socket.socket"), patch.object(C.subprocess, "Popen", return_value=process), \
             patch.object(C.urllib.request, "urlopen", return_value=response):
            result = C.start_shared_web(root, self.work)
        self.assertEqual(result["frontend_index_sha256"], hashlib.sha256(html).hexdigest())
        process.terminate.assert_not_called()

    def test_another_frontend_response_does_not_count_as_ready(self):
        import io
        root = self.web_fixture()
        response = io.BytesIO(b"<html>another application</html>")
        response.status = 200
        process = Mock()
        process.poll.return_value = None
        with patch("socket.socket"), patch.object(C.subprocess, "Popen", return_value=process), \
             patch.object(C.urllib.request, "urlopen", return_value=response), patch.object(C.time, "monotonic", side_effect=[0, 0, 100]), \
             patch.object(C.time, "sleep"):
            with self.assertRaisesRegex(C.WorkflowError, "did not become ready"):
                C.start_shared_web(root, self.work)
        process.terminate.assert_called_once()

    def test_colab_port_viewer_is_optional_with_fixture_not_real_colab(self):
        window = Mock(return_value="window")
        self.assertEqual(C.show_colab_web(8000, output_module=SimpleNamespace(serve_kernel_port_as_window=window)), "window")
        window.assert_called_once_with(8000)
        iframe = Mock(return_value="iframe")
        self.assertEqual(C.show_colab_web(8000, output_module=SimpleNamespace(serve_kernel_port_as_iframe=iframe)), "iframe")
        with self.assertRaises(C.WorkflowError):
            C.show_colab_web(8000, output_module=SimpleNamespace())

    def test_download_rejects_unapproved_urls_before_network(self):
        with patch.object(C.urllib.request, "build_opener") as network:
            for url in ("http://clips.fencingdatabase.com/x.mp4", "file:///original.mp4", "https://evil.test/x.mp4", "https://user:pass@clips.fencingdatabase.com/x.mp4"):
                with self.subTest(url=url), self.assertRaises(C.WorkflowError):
                    C.download_mp4(url, self.work / "x.mp4", C.RunBudget())
        network.assert_not_called()


if __name__ == "__main__":
    unittest.main()
