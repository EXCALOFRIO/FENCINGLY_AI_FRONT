import importlib
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fencingly_v2 import blade_artifacts as A
from test_blade_artifacts import review


class BladeReviewApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        with patch.dict(os.environ, {'FENCINGLY_WORK': cls.temp.name, 'FENCINGLY_FIE': '0'}):
            cls.server = importlib.import_module('webapp_react.server')

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.work = self.root / 'work'
        self.repo = self.root / 'repo'
        self.work.mkdir(); self.repo.mkdir()
        self.store_patch = patch.object(self.server, 'STORE', SimpleNamespace(work_dir=self.work))
        self.repo_patch = patch.object(self.server, 'REPO', self.repo)
        self.store_patch.start(); self.repo_patch.start()
        self.addCleanup(self.store_patch.stop); self.addCleanup(self.repo_patch.stop)

    def test_absent_artifact_is_unavailable_not_zero_blade_use(self):
        result = self.server.api_clip_blades('controlled')
        self.assertFalse(result['available'])
        self.assertEqual(result['clip_id'], 'controlled')
        self.assertNotIn('summary', result)

    def test_workspace_precedes_reference_and_frame_url_binds_revision(self):
        value, images = review()
        A.write_new(self.repo / 'data/blade_examples', value, images)
        value['source']['video_sha256'] = 'b' * 64
        A.write_new(self.work / 'analysis/blades', value, images)
        result = self.server.api_clip_blades('controlled')
        self.assertTrue(result['available'])
        self.assertEqual(result['artifact_origin'], 'workspace')
        self.assertEqual(result['source']['video_sha256'], 'b' * 64)
        self.assertIn(result['artifact_sha256'], result['frames'][0]['image_url'])
        image = self.server.api_blade_frame('controlled', 3, revision=result['artifact_sha256'])
        self.assertTrue(Path(image.path).is_file())
        with self.assertRaises(self.server.HTTPException):
            self.server.api_blade_frame('controlled', 3, revision='a' * 64)

    def test_bad_preferred_artifact_does_not_fall_back_to_reference(self):
        value, images = review()
        A.write_new(self.repo / 'data/blade_examples', value, images)
        folder = self.work / 'analysis/blades/controlled'
        folder.mkdir(parents=True)
        (folder / 'evidence.json').write_text('{"bad":true}', encoding='utf-8')
        with self.assertRaises(self.server.HTTPException) as error:
            self.server.api_clip_blades('controlled')
        self.assertEqual(error.exception.status_code, 409)

    def test_reference_origin_and_availability_are_explicit(self):
        value, images = review()
        A.write_new(self.repo / 'data/blade_examples', value, images)
        result = self.server.api_clip_blades('controlled')
        self.assertEqual(result['artifact_origin'], 'reference_example')
        listing = self.server.api_blade_reviews()
        self.assertEqual(listing['reviews'][0]['clip_id'], 'controlled')
        self.assertFalse(listing['reviews'][0]['human_verified'])

    def test_arbitrary_paths_are_rejected(self):
        for identity in ('../escape', 'nested/id', ''):
            with self.subTest(identity=identity), self.assertRaises(self.server.HTTPException):
                self.server.api_clip_blades(identity)


if __name__ == '__main__':
    unittest.main()
