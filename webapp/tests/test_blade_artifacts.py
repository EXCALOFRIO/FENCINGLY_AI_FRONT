from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from fencingly_v2 import blade_artifacts as A, blade_evidence as B
from test_blade_evidence import candidate


def review():
    ok, image = cv2.imencode('.jpg', np.full((240, 320, 3), 120, np.uint8))
    assert ok
    image = image.tobytes()
    item = {**candidate(), 'tip_verified': False, 'status': 'image_supported_candidate_not_verified_blade'}
    frame = {'frame_index': 3, 'time_s': .1, 'segment_id': 0, 'selected': [item, None], 'reasons': [None, 'no_image_support'],
             'priority': None, 'confirmed_contact': None, 'image_sha256': hashlib.sha256(image).hexdigest()}
    value = {'schema': A.SCHEMA, 'clip_id': 'controlled', 'status': 'experimental_unvalidated', 'human_verified': False,
             'source': {'video_sha256': 'a' * 64, 'fps': 30., 'video_frames': 20}, 'image_size': [320, 240], 'frames': [frame],
             'priority_status': 'not_inferred', 'contact_status': 'not_verified'}
    return value, {3: image}


class BladeArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_write_read_and_frame_hash_keep_scope_and_nulls(self):
        value, images = review()
        value['summary'] = {'n_frames': 9000}
        A.write_new(self.root, value, images)
        result, folder = A.read(self.root, 'controlled')
        self.assertEqual(result['summary']['n_frames'], 1)
        self.assertIsNone(result['summary']['actors'][1]['median_visible_length_px'])
        path = A.frame_path(self.root, 'controlled', 3, result['artifact_sha256'])
        self.assertEqual(path.read_bytes(), images[3])
        with self.assertRaises(ValueError):
            A.frame_path(self.root, 'controlled', 3, 'b' * 64)
        with self.assertRaises(FileNotFoundError):
            A.frame_path(self.root, 'controlled', 4)

    def test_existing_artifact_is_never_overwritten(self):
        value, images = review()
        folder = A.write_new(self.root, value, images)
        original = (folder / 'evidence.json').read_bytes()
        with self.assertRaises(FileExistsError):
            A.write_new(self.root, value, images)
        self.assertEqual((folder / 'evidence.json').read_bytes(), original)

    def test_frame_tampering_does_not_render_as_verified_image(self):
        value, images = review()
        folder = A.write_new(self.root, value, images)
        (folder / 'frame_3.jpg').write_bytes(b'changed test-owned file')
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            A.frame_path(self.root, 'controlled', 3)

    def test_no_priority_tip_or_human_verification_can_be_smuggled_in(self):
        for change in ('priority', 'contact', 'human', 'tip'):
            value, _ = review()
            if change == 'priority': value['frames'][0]['priority'] = 'left'
            if change == 'contact': value['frames'][0]['confirmed_contact'] = True
            if change == 'human': value['human_verified'] = True
            if change == 'tip': value['frames'][0]['selected'][0]['tip_verified'] = True
            with self.subTest(change=change), self.assertRaises(ValueError):
                A.validate(value)

    def test_wrong_identity_order_and_coordinates_are_rejected(self):
        value, _ = review()
        with self.assertRaises(ValueError): A.validate(value, 'another')
        for identity in ('../outside', 'a/b', 'a\\b', ''):
            with self.subTest(identity=identity), self.assertRaises(ValueError): A.read(self.root, identity)
        value['frames'].append(deepcopy(value['frames'][0]))
        with self.assertRaises(ValueError): A.validate(value)
        value, _ = review()
        value['frames'][0]['selected'][0]['segments'][0][1][0] = 1000
        with self.assertRaises(ValueError): A.validate(value)

    def test_incorrect_image_bytes_fail_before_artifact_creation(self):
        value, images = review()
        with self.assertRaises(ValueError): A.write_new(self.root, value, {3: b'wrong'})
        self.assertFalse((self.root / 'controlled').exists())

    def test_frame_time_and_reported_length_must_match_their_geometry(self):
        value, _ = review()
        value['frames'][0]['time_s'] = 1000
        with self.assertRaises(ValueError): A.validate(value)
        value, _ = review()
        value['frames'][0]['selected'][0]['length'] = 9999
        with self.assertRaises(ValueError): A.validate(value)

    def test_non_image_bytes_are_not_accepted_even_with_a_matching_digest(self):
        value, _ = review()
        data = b'not an image'
        value['frames'][0]['image_sha256'] = hashlib.sha256(data).hexdigest()
        with self.assertRaises(ValueError): A.write_new(self.root, value, {3: data})
        self.assertFalse((self.root / 'controlled').exists())

    def test_duplicate_and_nonfinite_json_are_not_silently_parsed(self):
        folder = self.root / 'controlled'
        folder.mkdir()
        for raw in ('{"schema":1,"schema":2}', '{"v":NaN}'):
            (folder / 'evidence.json').write_text(raw, encoding='utf-8')
            with self.subTest(raw=raw), self.assertRaises(ValueError): A.read(self.root, 'controlled')


if __name__ == '__main__':
    unittest.main()
