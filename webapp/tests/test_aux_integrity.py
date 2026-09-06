import copy
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from fencingly_v2 import aux_targets as A, train as TR
from fencingly_v2.augment import AugmentConfig
from test_model_contract import sample as base_sample


torch.set_num_threads(1)


def sample(n=32):
    from fencingly_v2 import sample_time as ST
    s = base_sample(n)
    s["source"] = np.zeros((n, 2), np.uint8)
    s["time_s"] = np.arange(n, dtype=np.float64) / 30.
    s["meta"].update(analysis_touch_frame=n // 2, time_origin="relative", time_source="explicit",
                     prepared_temporal_version=ST.TEMPORAL_VERSION)
    return s


class AuxIntegrityTests(unittest.TestCase):
    def test_schema_is_experimental_not_calibrated_accuracy(self):
        self.assertGreaterEqual(A.AUX_VERSION, 3)
        for spec in A.AUX_SCHEMA:
            self.assertIsNone(spec.get("acc_gold"))
            self.assertIsNone(spec.get("estimated_accuracy"))
            self.assertEqual(spec["status"], "experimental")
            self.assertEqual(spec["confidence_semantics"], "heuristic_weight_not_probability")
            self.assertTrue(spec["temporal_sensitive"])

    def test_blind_sample_uses_allowlist_not_label_blacklist(self):
        s = sample()
        s.update(y=1, touch="right", scores={"winner": 1}, aux=np.array([1]), aux_conf=np.array([1.]))
        s["meta"].update(touch="right", fotl_name="winner-name", left_score=15, result={"winner": "R"})
        row = {"touch": "right", "fotl_name": "winner-name", "clip_id": "result-in-name", "coverage_L": .8, "surprise_label": 1}
        blind, br = A.blind_sample(s, row)
        for forbidden in ("y", "touch", "scores", "aux", "aux_conf"):
            self.assertNotIn(forbidden, blind)
        for forbidden in ("touch", "fotl_name", "clip_id", "left_score", "result", "surprise_label"):
            self.assertNotIn(forbidden, br)
            self.assertNotIn(forbidden, blind["meta"])
        np.testing.assert_array_equal(blind["lights"], 0)
        self.assertEqual(blind["meta"]["size"], [1280, 720])
        self.assertEqual(s["y"], 1)
        self.assertEqual(s["lights"].max(), 1)

    def test_targets_invariant_to_adversarial_results_identities_and_lights(self):
        a = sample(40)
        b = copy.deepcopy(a)
        a.update(y=0, touch="left", gold_role="ataque", left_score=15)
        b.update(y=1, touch="right", gold_role="parada_respuesta", left_score=0)
        b["lights"][:] = np.random.default_rng(3).integers(0, 2, b["lights"].shape)
        ra = {"touch": "left", "n_valid_lights": 1, "fotl_name": "ALICE", "fotr_name": "BOB", "left_score": 15,
              "right_score": 0, "winner": "ALICE", "t_touch_s": 0., "dt_ms": -300, "touch_lights": {"red_L": 2}}
        rb = {"touch": "right", "n_valid_lights": 2, "fotl_name": "BOB", "fotr_name": "ALICE", "left_score": 0,
              "right_score": 15, "winner": "BOB", "t_touch_s": 99., "dt_ms": 300, "touch_lights": {"green_R": 20}}
        a["row"] = ra; b["row"] = rb
        a["meta"].update(ra); b["meta"].update(rb)
        aa = A.compute_aux_from_sample(a, ra)
        ab = A.compute_aux_from_sample(b, rb)
        self.assertEqual({k: v for k, v in aa.items() if k != "aux_error"}, {k: v for k, v in ab.items() if k != "aux_error"})
        self.assertTrue(any(aa[n] >= 0 for n in A.AUX_NAMES))

    def test_feature_extractor_never_receives_gold_or_identity(self):
        s = sample()
        s.update(touch="left", label_main=1, winner_id="secret")
        s["meta"].update(winner_id="secret", fotl_name="identity", result={"y": 1})
        from fencingly_v2 import dataset as D
        original = D.to_feature_data
        seen = []

        def checked(blind, *args, **kwargs):
            self.assertNotIn("y", blind)
            self.assertNotIn("touch", blind)
            self.assertNotIn("winner_id", blind)
            self.assertNotIn("winner_id", blind["meta"])
            self.assertNotIn("fotl_name", blind["meta"])
            seen.append(True)
            return original(blind, *args, **kwargs)

        with patch.object(D, "to_feature_data", side_effect=checked):
            out = A.compute_aux_from_sample(s, {"touch": "left", "fotl_name": "identity"})
        self.assertTrue(seen, out.get("aux_error"))

    def test_flip_is_involution_for_arrays_and_dict(self):
        names = list(A.AUX_NAMES)
        codes = np.array([i % A.SCHEMA_BY_NAME[n]["n_classes"] for i, n in enumerate(names)], np.int64)
        codes[2] = -1
        conf = np.linspace(.1, .9, len(names), dtype=np.float32)
        for c, f in ((codes, conf), (np.stack([codes, codes]), np.stack([conf, conf]))):
            fc, ff = A.flip_aux_arrays(c, f, names)
            rc, rf = A.flip_aux_arrays(fc, ff, names)
            np.testing.assert_array_equal(rc, c)
            np.testing.assert_array_equal(rf, f)
        data = {n: int(v) for n, v in zip(names, codes)}
        data.update({"conf_" + n: float(v) for n, v in zip(names, conf)})
        self.assertEqual(A.flip_aux(A.flip_aux(data)), data)

    def test_incomplete_side_pair_is_not_left_unchanged_by_flip(self):
        with self.assertRaises(ValueError):
            A.flip_aux_arrays(np.array([0]), np.array([1.]), ["role_L"])

    def labelled_sample(self):
        s = sample(40)
        s["aux_names"] = ["ext_first", "n_feints_L", "n_feints_R"]
        s["aux"] = np.array([0, 1, 2], np.int64)
        s["aux_conf"] = np.array([.8, .7, .6], np.float32)
        s["aux_version"] = A.AUX_VERSION
        s["aux_temporal_valid"] = True
        s["aux_analysis_touch_frame"] = s["meta"]["analysis_touch_frame"]
        from fencingly_v2 import feature_contract as FC, sample_time as ST
        s["aux_time_sha256"] = FC.array_sha256(ST.prepared_time_axis(s))
        return s

    def test_seqdata_flip_matches_transformed_targets(self):
        s = self.labelled_sample()
        cfg = AugmentConfig.none(); cfg.p_flip = 1
        data = TR.SeqData([s], T_max=48, cfg=cfg, aux_names=s["aux_names"])
        result = data[0]
        expected, conf = A.flip_aux_arrays(s["aux"], s["aux_conf"], s["aux_names"])
        self.assertEqual(result[2].item(), 1)
        np.testing.assert_array_equal(result[4].numpy(), expected)
        np.testing.assert_array_equal(result[5].numpy(), conf)

    def test_seqdata_invalidates_targets_when_augmentation_not_certified(self):
        for augmentation in ("p_timewarp", "p_crop_start", "p_end_jitter", "p_dropout", "p_jitter", "p_rotate", "p_camera"):
            with self.subTest(augmentation=augmentation):
                s = self.labelled_sample()
                cfg = AugmentConfig.none(); setattr(cfg, augmentation, 1.)
                cfg.speed_range = (1.2, 1.2)
                data = TR.SeqData([s], T_max=48, cfg=cfg, aux_names=s["aux_names"])
                result = data[0]
                np.testing.assert_array_equal(result[4].numpy(), -1)
                np.testing.assert_array_equal(result[5].numpy(), 0.)

    def test_seqdata_truncation_and_legacy_aux_are_masked(self):
        for version, max_t in ((A.AUX_VERSION, 16), (0, 48)):
            with self.subTest(version=version, max_t=max_t):
                s = self.labelled_sample(); s["aux_version"] = version
                result = TR.SeqData([s], T_max=max_t, aux_names=s["aux_names"])[0]
                np.testing.assert_array_equal(result[4].numpy(), -1)
                np.testing.assert_array_equal(result[5].numpy(), 0.)

    def test_seqdata_masks_unreliable_time_or_mismatched_cached_time_hash(self):
        for case in ("cut", "different_grid", "missing_anchor", "different_anchor", "missing_time_hash"):
            with self.subTest(case=case):
                s = self.labelled_sample()
                if case == "cut":
                    s["meta"]["prepared_cuts"] = [20]
                elif case == "missing_anchor":
                    s["meta"].pop("analysis_touch_frame")
                elif case == "different_anchor":
                    s["aux_analysis_touch_frame"] += 1
                elif case == "missing_time_hash":
                    s.pop("aux_time_sha256")
                else:
                    s["aux_time_sha256"] = "0" * 64
                result = TR.SeqData([s], T_max=48, aux_names=s["aux_names"])[0]
                np.testing.assert_array_equal(result[4].numpy(), -1)
                np.testing.assert_array_equal(result[5].numpy(), 0.)

    def test_aux_loss_denominator_counts_batch_and_configured_heads(self):
        logits = {"a": torch.zeros(4, 2, requires_grad=True), "b": torch.zeros(4, 2, requires_grad=True)}
        codes = torch.tensor([[0, -1], [-1, -1], [-1, -1], [-1, -1]])
        conf = torch.tensor([[.25, 0], [0, 0], [0, 0], [0, 0]])
        loss = TR.aux_loss(logits, codes, conf, ["a", "b"])
        self.assertAlmostEqual(loss.item(), math.log(2) * .25 / 8, places=7)
        loss.backward()
        self.assertIsNotNone(logits["a"].grad)

    def test_aux_loss_empty_is_differentiable_and_bad_confidence_masked(self):
        logits = {"a": torch.zeros(3, 2, requires_grad=True)}
        codes = torch.tensor([[0], [4], [-1]])
        conf = torch.tensor([[float("nan")], [1.], [1.]])
        loss = TR.aux_loss(logits, codes, conf, ["a"])
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        torch.testing.assert_close(logits["a"].grad, torch.zeros_like(logits["a"]))

    def test_arrays_do_not_trust_old_or_invalid_csv_codes(self):
        frame = pd.DataFrame([{"clip_id": "x", "aux_version": A.AUX_VERSION, "aux_temporal_valid": True, "aux_ext_first": 9, "conf_ext_first": 1.},
                              {"clip_id": "y", "aux_version": 0, "aux_temporal_valid": True, "aux_ext_first": 0, "conf_ext_first": 1.}])
        frame["aux_n_frames"] = 40; frame["aux_analysis_touch_frame"] = 20
        codes, mask, conf, _ = A.aux_arrays(frame, ["x", "y"], ["ext_first"])
        np.testing.assert_array_equal(codes, -1)
        np.testing.assert_array_equal(mask, 0)
        np.testing.assert_array_equal(conf, 0.)

    def test_attach_aux_never_overwrites_existing_arrays(self):
        from fencingly_v2 import store as S
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pd.DataFrame([{"clip_id": "x"}]).to_csv(root / "meta.csv", index=False)
            aux = root / "labels.csv"
            pd.DataFrame([{"clip_id": "x", "aux_version": A.AUX_VERSION, "aux_ext_first": 0, "conf_ext_first": 1.}]).to_csv(aux, index=False)
            np.save(root / "aux.npy", np.array([[73]], np.int16))
            with self.assertRaises(FileExistsError):
                S.attach_aux(root, aux, names=["ext_first"])
            np.testing.assert_array_equal(np.load(root / "aux.npy"), [[73]])

    def test_real_targets_flip_consistent_on_non_degenerate_synthetic_clip(self):
        from fencingly_v2 import features as F
        a = sample(40)
        b = copy.deepcopy(a)
        b["poses"], b["lights"] = F.flip_pair(a["poses"], a["lights"])
        b["boxes"] = a["boxes"][:, ::-1].copy()
        b["boxes"][..., [0, 2]] = 1 - b["boxes"][..., [2, 0]]
        aa = A.compute_aux_from_sample(a)
        bb = A.compute_aux_from_sample(b)
        flipped = A.flip_aux(aa)
        for name in A.AUX_NAMES:
            self.assertEqual(flipped[name], bb[name], name)
            self.assertAlmostEqual(flipped["conf_" + name], bb["conf_" + name], places=3, msg=name)

    def test_store_truncation_masks_attached_aux_and_preserves_times(self):
        from fencingly_v2 import store as S, dataset as D, feature_contract as FC
        from test_model_contract import export_fixture
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            npz, index = export_fixture(root, 40, analysis_touch_frame=21)
            prepared = D.prepare_sample(D.load_sample(npz))
            S.build_store(index, root, root / "store", T_max=16, progress=False)
            aux_csv = root / "aux.csv"
            pd.DataFrame([{"clip_id": "synthetic", "aux_version": A.AUX_VERSION, "aux_temporal_valid": True,
                           "aux_n_frames": len(prepared["poses"]), "aux_analysis_touch_frame": 21, "input_npz_sha256": FC.file_sha256(npz),
                           "aux_time_sha256": FC.array_sha256(prepared["time_s"]), "aux_ext_first": 0, "conf_ext_first": .8}]).to_csv(aux_csv, index=False)
            result = S.attach_aux(root / "store", aux_csv, names=["ext_first"])
            self.assertEqual(result["coverage"]["ext_first"], 0.)
            with S.Store(root / "store") as store:
                s = store.sample(0)
                np.testing.assert_array_equal(s["time_s"], prepared["time_s"][-16:])
                np.testing.assert_array_equal(s["aux"], -1)
                self.assertFalse(s["aux_temporal_valid"])
                self.assertIn("store_start_truncated", s["time_reliability"]["flags"])

    def test_aux_with_same_length_but_different_time_grid_is_masked(self):
        from fencingly_v2 import store as S, dataset as D, feature_contract as FC
        from test_model_contract import export_fixture
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            npz, index = export_fixture(root, analysis_touch_frame=21)
            prepared = D.prepare_sample(D.load_sample(npz))
            S.build_store(index, root, root / "store", T_max=48, progress=False)
            aux_csv = root / "aux.csv"
            pd.DataFrame([{"clip_id": "synthetic", "aux_version": A.AUX_VERSION, "aux_temporal_valid": True,
                           "aux_n_frames": len(prepared["poses"]), "aux_analysis_touch_frame": 21, "input_npz_sha256": FC.file_sha256(npz),
                           "aux_time_sha256": "0" * 64, "aux_ext_first": 0, "conf_ext_first": .8}]).to_csv(aux_csv, index=False)
            result = S.attach_aux(root / "store", aux_csv, names=["ext_first"])
            self.assertEqual(result["coverage"]["ext_first"], 0.)

    def test_matching_aux_provenance_remains_usable_without_augmentation(self):
        from fencingly_v2 import store as S, dataset as D, feature_contract as FC
        from test_model_contract import export_fixture
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            npz, index = export_fixture(root, analysis_touch_frame=22)
            prepared = D.prepare_sample(D.load_sample(npz))
            self.assertTrue(D.to_feature_data(prepared)["valid"][22])
            S.build_store(index, root, root / "store", T_max=48, progress=False)
            aux_csv = root / "aux.csv"
            pd.DataFrame([{"clip_id": "synthetic", "aux_version": A.AUX_VERSION, "aux_temporal_valid": True,
                           "aux_n_frames": len(prepared["poses"]), "aux_analysis_touch_frame": 22, "input_npz_sha256": FC.file_sha256(npz),
                           "aux_time_sha256": FC.array_sha256(prepared["time_s"]), "aux_ext_first": 0, "conf_ext_first": .8}]).to_csv(aux_csv, index=False)
            result = S.attach_aux(root / "store", aux_csv, names=["ext_first"])
            self.assertEqual(result["coverage"]["ext_first"], 1.)
            with S.Store(root / "store") as store:
                s = store.sample(0)
                result = TR.SeqData([s], T_max=48, aux_names=["ext_first"])[0]
                np.testing.assert_array_equal(result[4].numpy(), [0])
                np.testing.assert_allclose(result[5].numpy(), [.8], atol=1e-7, rtol=0)

    def test_build_aux_never_replaces_existing_csv(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "aux.csv"
            path.write_text("keep this exact content", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                A.build_aux(Path(td) / "no-index.csv", td, path, progress=False)
            self.assertEqual(path.read_text(encoding="utf-8"), "keep this exact content")

    def test_aux_weight_defaults_to_zero(self):
        import inspect
        self.assertEqual(inspect.signature(TR.train_model).parameters["aux_weight"].default, 0.)


class NeutralAuxAlignmentTests(unittest.TestCase):
    def observed(self, n=40):
        from fencingly_v2 import sample_time as ST
        s = sample(n)
        s["source"] = np.zeros((n, 2), np.uint8)
        s["time_s"] = np.arange(n, dtype=np.float64) / 30.
        s["meta"].update(analysis_touch_frame=21, time_origin="relative", time_source="explicit",
                         prepared_temporal_version=ST.TEMPORAL_VERSION)
        return s

    def test_blind_sample_preserves_only_declared_neutral_alignment(self):
        from fencingly_v2 import rules_fie as RF
        s = self.observed()
        s["meta"].update(t_touch_s=99., f_touch=99, touch_frame=99)
        s["touch_frame"] = 99
        blind, row = A.blind_sample(s, {"touch": "left", "t_touch_s": 99., "winner": "a"})
        self.assertEqual(blind["meta"].get("analysis_touch_frame"), 21)
        self.assertEqual(RF._sample_timing(blind)["end_frame"], 21)
        self.assertNotIn("t_touch_s", blind["meta"])
        self.assertNotIn("touch_frame", blind)
        self.assertNotIn("touch_frame", blind["meta"])
        self.assertNotIn("f_touch", blind["meta"])
        self.assertNotIn("touch", row)

    def test_explicit_neutral_anchor_remains_useful_and_outcome_blind(self):
        a = self.observed()
        b = copy.deepcopy(a)
        a["meta"].update(touch="left", t_touch_s=0., fotl_name="winner", left_score=15, right_score=0)
        b["meta"].update(touch="right", t_touch_s=200., fotl_name="loser", left_score=0, right_score=15)
        a["y"] = 0; b["y"] = 1; b["lights"][:] = 1 - b["lights"]
        aa = A.compute_aux_from_sample(a, a["meta"])
        bb = A.compute_aux_from_sample(b, b["meta"])
        self.assertTrue(aa["aux_temporal_valid"], aa.get("aux_error"))
        self.assertEqual(aa["aux_analysis_touch_frame"], 21)
        self.assertEqual({n: aa[n] for n in A.AUX_NAMES}, {n: bb[n] for n in A.AUX_NAMES})
        self.assertEqual({n: aa["conf_" + n] for n in A.AUX_NAMES}, {n: bb["conf_" + n] for n in A.AUX_NAMES})
        self.assertGreaterEqual(sum(aa[n] >= 0 and aa["conf_" + n] > 0 for n in A.AUX_NAMES), 4)

    def test_missing_or_invalid_neutral_anchor_masks_temporal_labels(self):
        for anchor in (None, -1, 400, True, "left", float("nan")):
            with self.subTest(anchor=anchor):
                s = self.observed()
                s["meta"].pop("analysis_touch_frame")
                if anchor is not None:
                    s["meta"]["analysis_touch_frame"] = anchor
                s["meta"].update(t_touch_s=.7, f_touch=21, touch_frame=21)
                s["touch_frame"] = 21
                out = A.compute_aux_from_sample(s, {"touch": "left", "t_touch_s": .7})
                self.assertFalse(out["aux_temporal_valid"])
                self.assertIsNone(out["aux_analysis_touch_frame"])
                for name in A.AUX_NAMES:
                    if A.SCHEMA_BY_NAME[name]["temporal_sensitive"]:
                        self.assertEqual(out[name], -1, name)
                        self.assertEqual(out["conf_" + name], 0., name)


if __name__ == "__main__":
    unittest.main()
