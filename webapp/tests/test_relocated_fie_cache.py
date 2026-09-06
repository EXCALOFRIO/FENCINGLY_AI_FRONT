from datetime import datetime, timezone
import hashlib
from pathlib import Path
import shutil
import tempfile
import unittest

from fencingly_v2.fie_tournaments import FIETournamentClient


class RelocatedFieCacheTests(unittest.TestCase):
    def test_cached_object_path_is_rehydrated_without_changing_fetch_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first"
            second = root / "moved"
            client = FIETournamentClient(first, offline=True, max_requests=0)
            raw = b'{"id":145,"fixture":true}'
            timestamp = datetime.now(timezone.utc).isoformat()
            client.import_response(raw, {"source_url": "https://fie.org/api/fie/competition/2026/145", "request_params": {},
                                         "fetched_at": timestamp, "http_status": 200, "sha256": hashlib.sha256(raw).hexdigest()})
            shutil.copytree(first, second)
            moved = FIETournamentClient(second, offline=True, max_requests=0)
            self.assertEqual(moved.get_json("/competition/2026/145"), {"id": 145, "fixture": True})
            source = moved.last_response_metadata
            self.assertEqual(source["fetched_at"], timestamp)
            self.assertTrue(Path(source["raw_file"]).is_relative_to(second))
            self.assertEqual(Path(source["raw_file"]).read_bytes(), raw)
            self.assertEqual(moved.n_requests, 0)


if __name__ == "__main__":
    unittest.main()
