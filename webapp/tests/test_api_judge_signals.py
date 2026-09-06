import asyncio
from contextlib import ExitStack
import importlib
import io
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from starlette.datastructures import UploadFile


class JudgeSignalApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        with patch.dict(os.environ, {'FENCINGLY_WORK': cls.temp.name, 'FENCINGLY_FIE': '0'}):
            cls.server = importlib.import_module('webapp_react.server')

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name)
        self.store = SimpleNamespace(upload_dir=self.root, work_dir=self.root, _judge_lock=threading.Lock(),
                                     model=lambda: (None, {}), extractor=lambda: object())
        self.inference = SimpleNamespace(judge=Mock(return_value={'decision': 'derecha', 'p_right': None, 'luces': 1,
                        'diagnostics': {'decision_source': 'detected_single_valid_light', 'audio_present': True},
                        'lights_res': {}, 'sample': {'meta': {}}}), render_touch_frame=Mock(return_value=None))

    def call(self, weapon):
        file = UploadFile(filename='controlled.mp4', file=io.BytesIO(b'controlled upload, not decoded'))
        with patch.object(self.server, 'STORE', self.store), patch.object(self.server, '_instrument_infer', return_value=self.inference):
            return asyncio.run(self.server.api_judge(file, keep=False, weapon=weapon))

    def test_explicit_weapon_and_audio_directory_reach_the_inference_engine(self):
        for weapon in ('foil', 'epee', 'sabre'):
            with self.subTest(weapon=weapon):
                result = self.call(weapon)
                self.assertEqual(self.inference.judge.call_args.kwargs['weapon'], weapon)
                self.assertEqual(self.inference.judge.call_args.kwargs['wav_dir'], str(self.root / 'wav'))
                self.assertEqual(result['weapon'], weapon)
                self.assertEqual(result['diagnostics']['decision_source'], 'detected_single_valid_light')
                self.assertTrue(result['diagnostics']['audio_present'])
        self.assertEqual(list(self.root.glob('*.mp4')), [])

    def test_missing_weapon_is_not_silently_inferred_as_foil(self):
        self.call(None)
        self.assertIsNone(self.inference.judge.call_args.kwargs['weapon'])

    def test_invalid_weapon_rejects_before_processing_or_saving_media(self):
        with self.assertRaises(self.server.HTTPException) as error:
            self.call('unknown_weapon')
        self.assertEqual(error.exception.status_code, 400)
        self.inference.judge.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_timing_instrumentation_preserves_verified_neural_bindings(self):
        from fencingly_v2 import infer as I, portable_contract as P
        from fencingly_v2.models import TemporalNet
        model = TemporalNet(78, d=32)
        before = P._local_execution_snapshot(model)
        with ExitStack() as stack:
            stack.enter_context(patch.object(I, '_web_instrumented', False, create=True))
            for owner, name in ((I.L, 'analyze'), (I.P, 'extract_clip'), (I.AU, 'clip_audio_features'), (I, 'model_probs'), (I.RF, 'referee')):
                stack.enter_context(patch.object(owner, name, getattr(owner, name)))
            self.server._instrument_infer()
            after = P._local_execution_snapshot(model)
        self.assertEqual(before, after)

    def test_failed_reading_keeps_diagnostics_instead_of_losing_the_reason(self):
        self.inference.judge.return_value = {'decision': None, 'error': 'controlled failure', 'diagnostics': {'model_status': 'rejected'}}
        result = self.call('foil')
        self.assertFalse(result['ok'])
        self.assertEqual(result['diagnostics']['model_status'], 'rejected')
        self.assertEqual(result['weapon'], 'foil')


if __name__ == '__main__':
    unittest.main()
