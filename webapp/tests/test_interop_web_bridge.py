"""Private CPU1 integration: the real NativeProcessor -> ZIP -> Store/service bridge.

Only RGB/GPU/QC stages are controlled fixtures; metric materializers, ledger,
index finalization, safe export/import, Store, repository and web service are real.
No HTTP server, browser, media decoding/download, inference, training or FIE calls.
"""
from __future__ import annotations

from contextlib import ExitStack
from copy import deepcopy
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from fencingly_v2 import artifact_bundle as AB, colab_workflow as CW, measurement_artifacts as MA
from fencingly_v2 import coach_panel as CP, dataset as D, manifest as M
from fencingly_v2 import analysis_payloads as AP, pipeline as PL
from webapp_react import analysis_service as AS
from portable_colab_fixtures import npz as write_fixture_npz


EVIDENCE = []
ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "agents" / "deep_colab_20260905"


def source_rows(kind="context_on_other_clip", gender=None):
    first = dict(clip_id="bridgeA", tournament_id="bridge2023", weapon="foil", gender=gender,
                 fotl_name="Ada Fixture", fotr_name="Bea Fixture", left_score=1, right_score=0,
                 touch="left", download_url="https://example.invalid/bridgeA.mp4")
    second = dict(first, clip_id="bridgeB", left_score=2, download_url="https://example.invalid/bridgeB.mp4")
    if kind == "context_on_other_clip":
        second.update(event_format="individual", target_score=15)
    elif kind == "explicit_alias":
        first.update(event_format="a15")
        second.update(event_format="a15")
    elif kind == "conflicting":
        first.update(bout_format="individual_5", event_format="a15")
        second.update(bout_format="individual_5", event_format="a15")
    elif kind == "score_only_cumulative":
        first.update(left_score=16)
        second.update(left_score=17)
    elif kind != "unknown":
        raise ValueError(kind)
    return [first, second]


def make_inputs(base, kind="context_on_other_clip", gender=None):
    base = Path(base)
    source = base / "source.json"
    source.write_text(json.dumps(source_rows(kind, gender)), encoding="utf-8")
    local = base / "bridgeA.mp4"
    local.write_bytes(b"controlled stage fixture; never decoded or exported")
    return source, local


def prepare(base, kind="context_on_other_clip", gender=None):
    base = Path(base)
    source, local = make_inputs(base, kind, gender)
    work, registry = base / "producer", base / "global_registry.json"
    selected, selection = CW.prepare_data_manifest(source, work, registry, weapon="foil", max_clips=1,
        clip_ids=["bridgeA"], local_paths={"bridgeA": local}, allow_new_registry=True, only_label_ok=False)
    return work, registry, selected, selection, local


def materialize(base, kind="context_on_other_clip", gender=None):
    work, registry, selected, selection, local = prepare(base, kind, gender)

    def save_fixture(path, prep, output, target, started):
        write_fixture_npz(target, clip_id=Path(path).stem)
        # Native save returns extraction metadata, not a second source of names/format/scorer.
        meta = D.load_sample(target)["meta"]
        return dict(meta, status="ok", n_valid_lights=1, dt_ms=None, touch_lights=None)

    native = CW.NativeProcessor(SimpleNamespace(device="cpu", batch=1, imgsz=640), audio=False)
    budget = CW.RunBudget(download_workers=1, queue_size=1, max_download_bytes=1024,
                          max_decoded_bytes=1000000, min_free_disk_bytes=1)
    with ExitStack() as stack:
        stack.enter_context(patch.object(CW, "probe_video", return_value={"fps": 30., "frames": 150, "width": 16, "height": 16, "duration_s": 5.}))
        stack.enter_context(patch.object(PL, "stage_prepare", return_value={"status": "prepared"}))
        stack.enter_context(patch.object(PL, "stage_gpu", return_value={"meta": {}}))
        stack.enter_context(patch.object(PL, "stage_save", side_effect=save_fixture))
        stack.enter_context(patch("fencingly_v2.clip_quality.assess_clip", return_value={"blocking": [], "score": 1., "valid": True, "fixture": True}))
        result = CW.run_data(selected, work, native, local_paths={"bridgeA": local}, budget=budget)
    if result["n_ok"] != 1:
        raise AssertionError(result)
    index = CW.finalize_data_index(work, registry, weapon="foil")
    archive = Path(base) / "workspace.zip"
    exported = AB.export_workspace(work, archive, split_registry=registry, model_bundle=None)
    receiver = Path(base) / "new-consumer-host"
    receiver.mkdir()
    restored = receiver / "restored-workspace"
    imported = AB.restore_to_new_directory(archive, restored)
    return dict(work=work, restored=restored, registry=registry, selected=selected, selection=selection,
                local=local, index=index, exported=exported, imported=imported, result=result, archive=archive)


def real_store(work):
    # Importing the real server constructs a default Store. Confine that incidental Store as well.
    with patch.dict(os.environ, {"FENCINGLY_WORK": str(work), "FENCINGLY_STATE_DIR": str(work / "test_state"),
                                 "FENCINGLY_MANIFEST": str(work / "manifest_foil.csv"), "FENCINGLY_FIE": "0",
                                 "FENCINGLY_CLIPS": "", "FENCINGLY_BUNDLE": "", "FENCINGLY_NPZ_DIRS": "",
                                 "FENCINGLY_POSE_WEIGHTS": "not-loaded-fixture", "FENCINGLY_ALLOW_REMOTE_VIDEO": "0"}):
        server = importlib.import_module("webapp_react.server")
    return server.Store(str(work), None, [], None, use_fie=False, manifest_path=str(work / "manifest_foil.csv"),
                        npz_dirs=[str(work / "npz")])


def fail_recompute():
    stack = ExitStack()
    for target, name in ((CP, "_one_clip"), (CP, "build_video_stats"), (AP, "build_clip_motion"), (D, "load_sample")):
        stack.enter_context(patch.object(target, name, side_effect=AssertionError(f"unexpected recompute: {name}")))
    return stack


class BridgeTests(unittest.TestCase):
    def test_full_manifest_context_before_selection_and_csv(self):
        with tempfile.TemporaryDirectory(prefix="web_bridge_", dir=HERE) as directory:
            work, registry, selected, selection, _ = prepare(directory)
            master = pd.read_csv(work / "manifest_foil.csv", low_memory=False)
            self.assertEqual(len(master), 2)
            self.assertEqual(len(selected), 1)
            full = AS.contextual_manifest(real_store(work).manifest())
            expected = full[full.clip_id.eq("bridgeA")].iloc[0].to_dict()
            self.assertEqual(expected["bout_format"], "individual_15")
            self.assertEqual(expected["statistics_scope"], "individual")
            self.assertEqual(expected["gender"], "unknown")
            # The format cannot be inferred from the selected raw source clip alone.
            isolated = AS.contextual_manifest(M.annotate_bouts(M.load_clips(source_rows()[:1])))
            self.assertEqual(isolated.iloc[0].bout_format, "unknown")
            for key in ("bout_format", "statistics_scope", "format_source", "gender"):
                self.assertEqual(selected.iloc[0].get(key), expected[key], key)
                self.assertEqual(master.iloc[0].get(key), expected[key], "master:" + key)

    def test_real_native_zip_restore_store_profile_and_motion_hit(self):
        with tempfile.TemporaryDirectory(prefix="web_bridge_", dir=HERE) as directory:
            bridge = materialize(directory)
            work = bridge["restored"]
            store = real_store(work)
            self.assertNotEqual(work, bridge["work"])
            self.assertTrue((work / "npz" / "bridgeA.npz").is_file())
            self.assertEqual(AB.sha256_file(work / "npz" / "bridgeA.npz"), AB.sha256_file(bridge["work"] / "npz" / "bridgeA.npz"))
            self.assertFalse((work / "web_cache" / "analysis").exists())
            master = store.manifest()
            contextual = AS.contextual_manifest(master)
            selected = store.analysis_repository().selected_index(contextual, "Ada Fixture")
            reference_rows = json.loads((work / "analysis" / "measurements" / "bridgeA.json").read_text(encoding="utf-8"))["rows"]
            with fail_recompute(), patch.object(MA, "load_measurements", wraps=MA.load_measurements) as measurement_read, \
                    patch.object(MA, "load_cached_motion", wraps=MA.load_cached_motion) as motion_read:
                profile, profile_key = AS.profile_analysis(store, "Ada Fixture")
                motion, motion_key = AS.clip_motion(store, "bridgeA")
                raw, video = AS.measurement_frames(store, selected)
                self.assertEqual(measurement_read.call_count, 1)
                self.assertEqual(motion_read.call_count, 1)
                # A new Store has no in-memory entries and exercises the web's disk payload cache.
                again, again_key = AS.profile_analysis(real_store(work), "Ada Fixture")
                motion_again, motion_again_key = AS.clip_motion(real_store(work), "bridgeA")
                self.assertEqual(measurement_read.call_count, 1)
                self.assertEqual(motion_read.call_count, 1)
            self.assertEqual(video.attrs["measurement_origins"], {"producer_materialized": 1, "recomputed_from_npz": 0, "review_quarantined": 0})
            self.assertEqual(profile["provenance"]["measurement_origins"], {"producer_materialized": 1, "recomputed_from_npz": 0, "review_quarantined": 0})
            self.assertNotIn("cache_source_hash", video.attrs)
            self.assertNotIn("cache_source_hash", raw.attrs)
            self.assertEqual(profile, again)
            self.assertEqual(profile_key, again_key)
            self.assertEqual(motion, motion_again)
            self.assertEqual(motion_key, motion_again_key)
            self.assertEqual(len(video), len(reference_rows))
            expected_video = CP.add_derived(CP.fill_gender(pd.DataFrame(reference_rows)))
            expected_video["measurement_origin"] = "producer_materialized"
            pd.testing.assert_frame_equal(video, expected_video.reindex(columns=video.columns), check_exact=True)
            saved_motion = json.loads((work / "analysis" / "moments" / "bridgeA.json").read_text(encoding="utf-8"))
            for key, value in saved_motion.items():
                if key not in ("provenance", "video_url"):
                    self.assertEqual(motion[key], value, key)
            proof = motion["provenance"]["materialized_read"]
            self.assertFalse(proof["recomputed_current"])
            self.assertEqual(proof["origin"], "producer_materialized")
            self.assertEqual(proof["method_comparison"], "matching_semantics_stored_values_not_recomputed")
            self.assertIsNone(motion["video_url"])
            EVIDENCE.append({"case": "real_native_zip_restore_store", "rows": len(video), "stored_columns": len(reference_rows[0]),
                             "master_rows": len(master), "processed_clips": 1,
                             "origin": profile["provenance"]["measurement_origins"], "profile_key": profile_key,
                             "motion_key": motion_key, "motion_recomputed_current": proof["recomputed_current"],
                             "full_path_relocated": True, "raw_npz_unchanged": True})


def assert_json_parity(test, left, right, path="payload"):
    if isinstance(left, dict):
        test.assertEqual(set(left), set(right), path)
        for key in left:
            assert_json_parity(test, left[key], right[key], path + "." + key)
    elif isinstance(left, list):
        test.assertEqual(len(left), len(right), path)
        for index, (a, b) in enumerate(zip(left, right)):
            assert_json_parity(test, a, b, f"{path}[{index}]")
    elif isinstance(left, float) and isinstance(right, (int, float)):
        # AS's recomputed path goes through pandas.to_json(double_precision=10).
        test.assertAlmostEqual(left, right, delta=1e-8, msg=path)
    else:
        test.assertEqual(left, right, path)


def changed_descriptor(value, field, replacement):
    value = deepcopy(value)
    value[field] = replacement
    value["producer_sha256"] = MA._sha({key: item for key, item in value.items() if key != "producer_sha256"})
    return value


class ContextContractTests(unittest.TestCase):
    def test_context_is_stable_for_unknown_and_explicit_alias_without_losing_basis(self):
        for kind, gender in (("unknown", None), ("explicit_alias", "F"), ("explicit_alias", "M"), ("unknown", "n/d")):
            with self.subTest(kind=kind, gender=gender), tempfile.TemporaryDirectory(prefix="web_bridge_", dir=HERE) as directory:
                work, _, selected, selection, _ = prepare(directory, kind, gender)
                master = pd.read_csv(work / "manifest_foil.csv")
                context = AS.contextual_manifest(real_store(work).manifest())
                for key in ("gender", "bout_format", "statistics_scope", "format_source"):
                    self.assertEqual(selected.iloc[0][key], context.iloc[0][key], key)
                    self.assertEqual(master.iloc[0][key], context.iloc[0][key], key)
                self.assertEqual(selection["analysis_context"]["rows"], 2)
                self.assertEqual(selection["analysis_context"]["version"], CW.MANIFEST_CONTEXT_VERSION)
                self.assertFalse(selection["analysis_context"]["independent_metadata_validation"])
                if kind == "explicit_alias":
                    self.assertEqual(master.iloc[0].analysis_context_format_basis, "metadata:event_format")
                    self.assertEqual(master.iloc[0].format_source, "metadata:bout_format")

    def test_conflicting_or_weak_format_not_silently_promoted_by_persistence(self):
        for kind in ("conflicting", "score_only_cumulative"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory(prefix="web_bridge_", dir=HERE) as directory:
                source, local = make_inputs(directory, kind)
                source_sha = AB.sha256_file(source)
                root = Path(directory)
                with self.assertRaisesRegex(CW.WorkflowError, "context is not stable|provenance is not stable"):
                    CW.prepare_data_manifest(source, root / "producer", root / "registry.json", max_clips=1,
                        clip_ids=["bridgeA"], local_paths={"bridgeA": local}, allow_new_registry=True, only_label_ok=False)
                self.assertEqual(AB.sha256_file(source), source_sha)
                self.assertFalse((root / "producer" / "manifest_foil.csv").exists())
                self.assertFalse((root / "registry.json").exists())

    def test_same_context_reuses_master_without_rewriting_history(self):
        with tempfile.TemporaryDirectory(prefix="web_bridge_", dir=HERE) as directory:
            work, registry, selected, first, local = prepare(directory)
            before = AB.sha256_file(work / "manifest_foil.csv")
            again, second = CW.prepare_data_manifest(Path(directory) / "source.json", work, registry,
                clip_ids=["bridgeA"], max_clips=1, local_paths={"bridgeA": local})
            self.assertEqual(before, AB.sha256_file(work / "manifest_foil.csv"))
            self.assertEqual(first["analysis_context"], second["analysis_context"])
            for key in ("bout_format", "statistics_scope", "format_source", "gender"):
                self.assertEqual(selected.iloc[0][key], again.iloc[0][key])

    def test_old_unversioned_manifest_rejected_without_mutating_any_history(self):
        with tempfile.TemporaryDirectory(prefix="web_bridge_", dir=HERE) as directory:
            work, registry, _, _, local = prepare(directory)
            manifest = work / "manifest_foil.csv"
            data = pd.read_csv(manifest)
            data.drop(columns=[c for c in data if c.startswith("analysis_context_")]).to_csv(manifest, index=False)
            provenance = work / "source_provenance.json"
            value = json.loads(provenance.read_text(encoding="utf-8"))
            value.pop("analysis_context")
            value["manifest_sha256"] = AB.sha256_file(manifest)
            provenance.write_text(json.dumps(value), encoding="utf-8")
            snapshots = {path: AB.sha256_file(path) for path in (manifest, provenance, registry, work / "selection_manifest.json")}
            with self.assertRaisesRegex(CW.WorkflowError, "NEW workspace"):
                CW.prepare_data_manifest(Path(directory) / "source.json", work, registry,
                    clip_ids=["bridgeA"], max_clips=1, local_paths={"bridgeA": local})
            self.assertEqual(snapshots, {path: AB.sha256_file(path) for path in snapshots})


class WebParityTests(unittest.TestCase):
    def test_profile_statistics_equal_real_recompute_and_cached_motion_equal_native(self):
        with tempfile.TemporaryDirectory(prefix="web_bridge_", dir=HERE) as directory:
            bridge = materialize(directory, "explicit_alias", "F")
            baseline_store = real_store(bridge["work"])
            started = time.perf_counter()
            with patch.object(MA, "load_measurements", return_value={"status": "miss", "reason": "controlled_recompute_baseline"}):
                reference, _ = AS.profile_analysis(baseline_store, "Ada Fixture")
            recompute_ms = (time.perf_counter() - started) * 1000
            row = baseline_store.analysis_repository().selected_index(baseline_store.manifest()).iloc[0].to_dict()
            reference_motion = AP.build_clip_motion(D.load_sample(bridge["work"] / "npz" / "bridgeA.npz"), row=MA.canonical_row(row))
            consumer = real_store(bridge["restored"])
            with fail_recompute():
                started = time.perf_counter()
                measured, _ = AS.profile_analysis(consumer, "Ada Fixture")
                materialized_ms = (time.perf_counter() - started) * 1000
                motion, _ = AS.clip_motion(consumer, "bridgeA")
                started = time.perf_counter()
                again, _ = AS.profile_analysis(real_store(bridge["restored"]), "Ada Fixture")
                disk_ms = (time.perf_counter() - started) * 1000
            self.assertEqual(measured, again)
            self.assertEqual(reference["provenance"]["measurement_origins"], {"producer_materialized": 0, "recomputed_from_npz": 1, "review_quarantined": 0})
            self.assertEqual(measured["provenance"]["measurement_origins"], {"producer_materialized": 1, "recomputed_from_npz": 0, "review_quarantined": 0})
            assert_json_parity(self, {k: v for k, v in measured.items() if k != "provenance"},
                               {k: v for k, v in reference.items() if k != "provenance"})
            for key, value in reference_motion.items():
                if key not in ("provenance", "video_url"):
                    self.assertEqual(motion[key], value, key)
            EVIDENCE.append({"case": "web_profile_recompute_parity", "profile_all_nonprovenance_fields_equal": True,
                             "numeric_tolerance_due_to_pandas_json_recompute": 1e-8, "motion_values_masks_times_exact": True,
                             "reference_recompute_service_ms": recompute_ms, "restored_materialized_service_ms": materialized_ms,
                             "fresh_store_disk_payload_hit_ms": disk_ms,
                             "scope": "one controlled 24-frame NPZ; warm imports; service calls, not HTTP/browser, one timing each"})

    def test_runtime_version_difference_allows_stored_values_without_current_claim(self):
        with tempfile.TemporaryDirectory(prefix="web_bridge_", dir=HERE) as directory:
            bridge = materialize(directory, "explicit_alias", "F")
            original_measure = MA.measurement_producer()
            original_motion = MA.motion_producer()
            expected_measure = changed_descriptor(original_measure, "runtime_versions", {"python": "different-consumer-fixture"})
            expected_motion = changed_descriptor(original_motion, "runtime_versions", {"python": "different-consumer-fixture"})
            store = real_store(bridge["restored"])
            with fail_recompute(), patch.object(MA, "measurement_producer", return_value=expected_measure), \
                    patch.object(MA, "motion_producer", return_value=expected_motion):
                profile, _ = AS.profile_analysis(store, "Ada Fixture")
                motion, _ = AS.clip_motion(store, "bridgeA")
            sources = profile["provenance"]["materialized_sources"]
            self.assertEqual(sources[0]["runtime_versions"], original_measure["runtime_versions"])
            self.assertEqual(sources[0]["producer_sha256"], original_measure["producer_sha256"])
            proof = motion["provenance"]["materialized_read"]
            self.assertFalse(proof["runtime_versions_match"])
            self.assertFalse(proof["recomputed_current"])
            self.assertEqual(proof["producer"], original_motion)
            self.assertEqual(proof["origin"], "producer_materialized")

    def test_semantic_method_difference_goes_to_explicit_recompute_not_hit(self):
        with tempfile.TemporaryDirectory(prefix="web_bridge_", dir=HERE) as directory:
            bridge = materialize(directory)
            expected = changed_descriptor(MA.measurement_producer(), "method_version", "incompatible-consumer-fixture")
            with patch.object(MA, "measurement_producer", return_value=expected), \
                    patch.object(CP, "_one_clip", side_effect=AssertionError("explicit recompute")) as compute:
                with self.assertRaisesRegex(AssertionError, "explicit recompute"):
                    AS.profile_analysis(real_store(bridge["restored"]), "Ada Fixture")
            self.assertEqual(compute.call_count, 1)


class ManifestInvalidationTests(unittest.TestCase):
    def test_changed_gender_touch_and_format_reject_stored_measurements_and_motion(self):
        for field in ("gender", "touch", "bout_format"):
            with self.subTest(field=field), tempfile.TemporaryDirectory(prefix="web_bridge_", dir=HERE) as directory:
                bridge = materialize(directory)
                work = bridge["restored"]
                store = real_store(work)
                with fail_recompute():
                    AS.profile_analysis(store, "Ada Fixture")
                    AS.clip_motion(store, "bridgeA")
                manifest = work / "manifest_foil.csv"
                changed = pd.read_csv(manifest)
                if field == "gender":
                    changed["gender"] = "male"
                elif field == "touch":
                    changed.loc[changed.clip_id.eq("bridgeA"), "touch"] = "right"
                    changed.loc[changed.clip_id.eq("bridgeA"), "y"] = 1
                else:
                    changed["bout_format"] = "individual_5"
                    changed["event_format"] = "a5"
                    changed["target_score"] = 5
                changed.to_csv(manifest, index=False)
                reasons = []
                load_measurements, load_motion = MA.load_measurements, MA.load_cached_motion
                def record(loader):
                    def call(*args, **kwargs):
                        value = loader(*args, **kwargs)
                        reasons.append(value)
                        return value
                    return call
                with patch.object(MA, "load_measurements", side_effect=record(load_measurements)), \
                        patch.object(MA, "load_cached_motion", side_effect=record(load_motion)), \
                        patch.object(CP, "_one_clip", side_effect=AssertionError("explicit recompute")), \
                        patch.object(AP, "build_clip_motion", side_effect=AssertionError("explicit recompute")):
                    with self.assertRaisesRegex(AssertionError, "explicit recompute"):
                        AS.profile_analysis(store, "Ada Fixture")
                    with self.assertRaisesRegex(AssertionError, "explicit recompute"):
                        AS.clip_motion(store, "bridgeA")
                self.assertEqual(len(reasons), 2)
                for result in reasons:
                    self.assertEqual(result["reason"], "semantic_metadata_changed")
                    self.assertIn(field, result["changed_fields"])
                EVIDENCE.append({"case": "changed_manifest_rejected", "field": field,
                                 "measurement_changed_fields": reasons[0]["changed_fields"], "motion_changed_fields": reasons[1]["changed_fields"]})


if __name__ == "__main__":
    unittest.main()
