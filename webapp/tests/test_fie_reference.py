import csv
import json
from pathlib import Path
import tempfile
import unittest

from fencingly_v2.fie_client import FIEClient, norm_name
from fencingly_v2.fie_reference import DEFAULT_PATH, SCHEMA, FIEReference, build_reference, load_reference

EMBEDDED = DEFAULT_PATH.is_file()
ATTRIBUTES = DEFAULT_PATH.parent / "fie_attributes.csv"


def payload(**overrides):
    """Instantanea minima con dos homonimos, un atleta con dos armas y una fuente por bloque."""
    base = {
        "schema": SCHEMA, "created_utc": "2026-09-06T10:00:00+00:00", "season": 2026, "note": "fixture",
        "countries": {"fields": ["ioc", "iso2", "fie_name", "source"],
                      "rows": [["USA", "US", "United States of America", "a:F:F"], ["ITA", "IT", "Italy", "r:F:S:F"]]},
        "athletes": {"fields": ["id", "last", "first", "ioc", "gender", "birth_date", "hand", "height", "photo", "license",
                                "source", "detail_source"],
                     "rows": [[21717, "KIEFER", "Lee", "USA", "F", "1994-06-15", "R", None, "33/x.jpg", None, "a:F:F", "r:F:S:F"],
                              [41862, "FAVARETTO", "Martina", "ITA", "F", "2001-11-15", "R", 170.0, None, None, "r:F:S:F", "r:F:S:F"],
                              [900, "ROSSI", "Mario", "ITA", "M", "1990-01-02", None, None, None, None, "a:F:M", None],
                              [901, "ROSSI", "Mario", "ITA", "M", "1991-03-04", None, None, None, None, "a:F:M", None]]},
        "ranking": {"fields": ["id", "rank", "points"],
                    "by_source": {"r:F:S:F": [[21717, 12, "96.000"], [41862, 1, "232.000"]],
                                  "r:E:S:F": [[41862, 40, "31.000"]]}},
        "aliases": {norm_name("Lee Kiefer jr"): [21717]},
        "sources": {"a:F:F": {"kind": "fie_fencers_all", "source_url": "https://fie.org/api/fie/fencers-all",
                              "request_params": {"weapon": "F", "gender": "F"}, "fetched_at": "2026-09-06T09:00:00+00:00",
                              "sha256": "0" * 64, "metadata_status": "recorded_fetch"},
                    "a:F:M": {"kind": "fie_fencers_all", "source_url": "https://fie.org/api/fie/fencers-all",
                              "request_params": {"weapon": "F", "gender": "M"}, "fetched_at": None,
                              "metadata_status": "legacy_cache"},
                    "r:F:S:F": {"kind": "fie_ranking", "source_url": "https://fie.org/api/fie/fencers/ranking",
                                "request_params": {"weapon": "F", "gender": "F", "category": "S", "season": 2026},
                                "fetched_at": "2026-09-06T09:05:00+00:00", "metadata_status": "recorded_fetch"},
                    "r:E:S:F": {"kind": "fie_ranking", "source_url": "https://fie.org/api/fie/fencers/ranking",
                                "request_params": {"weapon": "E", "gender": "F", "category": "S", "season": 2026},
                                "fetched_at": "2026-09-06T09:06:00+00:00", "metadata_status": "recorded_fetch"}},
    }
    base.update(overrides)
    return base


class RefusingSession:
    """Sesion que falla si alguien sale a la red: los caminos offline no deben tocarla."""

    def __init__(self):
        self.headers = {}
        self.calls = 0

    def get(self, url, **kwargs):
        self.calls += 1
        raise AssertionError(f"network request while offline: {url}")


class StubClient:
    """Cliente FIE de mentira: devuelve paginas fijas y la procedencia que dejaria `FIEClient.get_json`."""

    FETCHED = "2026-09-06T09:00:00+00:00"
    KIEFER = {"id": 21717, "name": "KIEFER Lee", "firstName": "Lee", "lastName": "KIEFER", "countryCode": "USA",
              "country": "United States of America", "flag": "US", "gender": "F", "date": "1994-06-15",
              "licenseNumber": "15061994000", "image": "https://static.fie.org/uploads/33/x.jpg"}
    FAVARETTO = {"id": 41862, "name": "FAVARETTO Martina", "firstName": "Martina", "lastName": "FAVARETTO",
                 "countryCode": "ITA", "country": "Italy", "flag": "IT", "gender": "F", "date": "2001-11-15"}

    def __init__(self):
        self.n_requests = 0
        self.paths = []
        self.last_response_metadata = None

    def get_json(self, path, params=None, use_cache=True):
        self.n_requests += 1
        self.paths.append(path)
        self.last_response_metadata = {"source_url": "https://fie.org/api/fie" + path, "request_params": dict(params or {}),
                                       "fetched_at": self.FETCHED, "sha256": "0" * 64, "metadata_status": "recorded_fetch",
                                       "timestamp_basis": "recorded_http_fetch"}
        if path == "/fencers/ranking":
            return {"totalFound": 2, "pageSize": 1000,
                    "items": [dict(self.KIEFER, rank=12, points="96.000", hand="R", weapon="F", category="S"),
                              dict(self.FAVARETTO, rank=1, points="232.000", hand="R", weapon="F", category="S")]}
        if path == "/fencers-all":
            return {"totalFound": 1, "pageSize": 1000, "items": [dict(self.KIEFER)]}
        if path == "/fencer/21717":
            return dict(self.KIEFER, hand="R")
        if path == "/fencer/41862":
            return dict(self.FAVARETTO, hand="R", height=170)
        raise AssertionError(f"unexpected path {path}")


class FIEReferenceOfflineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.reference = FIEReference(payload(), path=self.root / "fixture.json")

    def client(self, **kwargs):
        session = RefusingSession()
        client = FIEClient(cache_dir=str(self.root / "cache"), min_delay=0, session=session,
                           reference=self.reference, use_reference=True, **kwargs)
        return client, session

    def write(self, name, text):
        target = self.root / name
        target.write_text(text, encoding="utf-8")
        return target

    def test_name_lookup_uses_the_shared_normalisation(self):
        for spelling in ("Lee Kiefer", "KIEFER Lee", "kiefer,  lee", "Lée Kièfer"):
            with self.subTest(spelling=spelling):
                self.assertEqual(self.reference.by_name(spelling)["fie_id"], 21717)
        self.assertEqual(self.reference.by_name("Lee Kiefer jr")["fie_id"], 21717)
        self.assertEqual(self.reference.athlete("21717")["country_iso2"], "US")
        self.assertIsNone(self.reference.by_name("Nobody Here"))

    def test_homonyms_are_ambiguous_and_never_resolved_to_the_first(self):
        self.assertIsNone(self.reference.by_name("Mario Rossi"))
        self.assertEqual(sorted(r["fie_id"] for r in self.reference.candidates("Mario Rossi")), [900, 901])
        self.assertEqual(self.reference.coverage()["ambiguous_name_keys"], 1)

    def test_scope_filters_do_not_invent_a_weapon(self):
        self.assertEqual(self.reference.by_name("Lee Kiefer", gender="F")["fie_id"], 21717)
        self.assertIsNone(self.reference.by_name("Lee Kiefer", gender="M"))
        self.assertIsNone(self.reference.by_name("Mario Rossi", weapon="F"), "an unranked athlete has no weapon scope")

    def test_published_rank_keeps_weapon_category_and_season(self):
        record = self.reference.athlete(41862)
        self.assertEqual([(r["weapon"], r["category"], r["season"], r["rank"]) for r in record["ranking"]],
                         [("E", "S", 2026, 40), ("F", "S", 2026, 1)])
        self.assertTrue(all(r["kind"] == "published_season_snapshot" for r in record["ranking"]))
        profile = self.reference.profile(41862)
        self.assertIsNone(profile["rank"], "two ranked weapons must not collapse into one rank")
        self.assertIsNone(profile["weapon"])
        self.assertEqual(self.reference.profile(41862, weapon="foil")["rank"], 1)
        self.assertEqual(self.reference.profile(21717)["rank"], 12)

    def test_provenance_is_recorded_per_field_and_claims_nothing(self):
        record = self.reference.athlete(21717)
        self.assertEqual(record["provenance"]["birth_date"], "a:F:F")
        self.assertEqual(record["provenance"]["hand"], "r:F:S:F")
        self.assertIsNone(record["provenance"]["height"])
        self.assertEqual(record["provenance"]["license_number"], "derived_from_birth_date")
        self.assertFalse(record["independently_verified_here"])
        marker = self.reference.profile(21717)["_reference"]
        self.assertEqual(marker["source_kind"], "fie_fencers_all")
        self.assertEqual(marker["fetched_at"], "2026-09-06T09:00:00+00:00")
        self.assertFalse(marker["independently_verified_here"])
        self.assertIsNone(self.reference.response_metadata(900)["fetched_at"], "a legacy cache date is not invented")

    def test_country_table_is_embedded_for_both_code_systems(self):
        self.assertEqual(self.reference.country("ITA")["iso2"], "IT")
        self.assertEqual(self.reference.country("it")["ioc"], "ITA")
        self.assertIsNone(self.reference.country("XXX"))
        self.assertIsNone(self.reference.country(None))

    def test_client_resolves_identity_and_profile_without_network(self):
        client, session = self.client()
        found = client.find_athlete("Lee Kiefer", gender="F")
        self.assertEqual(found["id"], 21717)
        self.assertEqual(found["countryCode"], "USA")
        self.assertEqual(found["flag"], "US")
        profile = client.athlete_profile(21717)
        self.assertEqual(profile["hand"], "R")
        self.assertEqual(profile["date"], "1994-06-15")
        self.assertEqual(client.last_response_metadata["metadata_status"], "embedded_reference")
        self.assertEqual(client.last_response_metadata["fetched_at"], "2026-09-06T09:00:00+00:00")
        self.assertEqual(client.n_requests, 0)
        self.assertEqual(session.calls, 0)

    def test_refresh_and_unknown_identities_still_reach_the_network(self):
        client, session = self.client()
        with self.assertRaises(AssertionError):
            client.athlete_profile(21717, refresh=True)
        with self.assertRaises(AssertionError):
            client.athlete_profile(555)
        with self.assertRaises(AssertionError):
            client.find_athlete("Unknown Fencer")
        self.assertEqual(session.calls, 3)

    def test_injected_session_keeps_the_live_transport_by_default(self):
        client = FIEClient(cache_dir=str(self.root / "cache2"), min_delay=0, session=RefusingSession())
        self.assertFalse(client.use_reference)
        self.assertIsNone(client.reference())

    def test_missing_or_broken_reference_degrades_without_raising(self):
        absent = load_reference(self.root / "not_here.json")
        self.assertFalse(absent.available)
        self.assertTrue(absent.reason.startswith("missing_file"))
        self.assertIsNone(absent.athlete(21717))
        self.assertIsNone(absent.by_name("Lee Kiefer"))
        self.assertIsNone(absent.profile(21717))
        self.assertIsNone(absent.country("ITA"))
        self.assertEqual(absent.coverage()["athletes"], 0)
        broken = {"unreadable": self.write("bad.json", "{not json"),
                  "invalid_payload": self.write("schema.json", json.dumps(payload(schema="other.v9"))),
                  "invalid_payload ": self.write("rows.json", json.dumps(payload(athletes={"fields": ["id"], "rows": [[1, 2]]})))}
        for expected, path in broken.items():
            with self.subTest(path=path.name):
                reference = load_reference(path)
                self.assertFalse(reference.available)
                self.assertTrue(reference.reason.startswith(expected.strip()), reference.reason)
                self.assertIsNone(reference.by_name("Lee Kiefer"))

    def test_client_without_reference_file_falls_back_to_the_network(self):
        session = RefusingSession()
        client = FIEClient(cache_dir=str(self.root / "cache3"), min_delay=0, session=session,
                           reference=self.root / "not_here.json", use_reference=True)
        self.assertIsNone(client.reference())
        with self.assertRaises(AssertionError):
            client.find_athlete("Lee Kiefer")

    def test_builder_round_trips_a_snapshot_and_keeps_the_recorded_fetch_date(self):
        client = StubClient()
        target = self.root / "built.json"
        csv_path = self.write("attrs.csv", "dataset_name,fie_id\nLee Kiefer,21717\nMartina Favaretto,41862\n")
        build_reference(client, out_path=target, season=2026, weapons=("F",), categories=("S",),
                        census=(("F", "F"),), attributes_csv=csv_path, max_profiles=2)
        built = load_reference(target)
        self.assertTrue(built.available, built.reason)
        self.assertEqual(built.season, 2026)
        self.assertEqual(built.by_name("Lee Kiefer")["fie_id"], 21717)
        self.assertEqual(built.by_name("Lee Kiefer")["country_iso2"], "US")
        self.assertEqual(built.country("USA")["fie_name"], "United States of America")
        self.assertEqual(built.athlete(21717)["ranking"][0]["season"], 2026)
        self.assertEqual(built.athlete(21717)["provenance"]["hand"], "p:21717", "the individual profile supersedes the roster")
        self.assertIsNone(built.athlete(21717)["height"], "an unpublished stature stays empty")
        self.assertEqual(built.sources["a:F:F"]["fetched_at"], StubClient.FETCHED)
        self.assertEqual(built.athlete(21717)["license_number"], "15061994000", "the derived licence is rebuilt, not stored")
        self.assertEqual(built.athlete(41862)["height"], 170.0, "only the individual profile published a stature")
        self.assertEqual(built.athlete(41862)["provenance"]["height"], "p:41862")


@unittest.skipUnless(EMBEDDED, "data/fie_reference.json is not present in this working copy")
class EmbeddedFIEReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = load_reference()

    def test_packaged_snapshot_loads_and_reports_measured_coverage(self):
        coverage = self.reference.coverage()
        self.assertTrue(self.reference.available, coverage["reason"])
        self.assertEqual(coverage["schema"], SCHEMA)
        self.assertGreater(coverage["athletes"], 10000)
        self.assertGreater(coverage["countries"], 100)
        self.assertEqual(coverage["with_country"], coverage["athletes"])
        self.assertLess(coverage["with_height"], coverage["athletes"], "FIE barely publishes stature; do not claim otherwise")
        self.assertFalse(coverage["independently_verified_here"])

    def test_every_country_row_carries_both_code_systems_and_a_source(self):
        for row in self.reference.countries.values():
            with self.subTest(ioc=row["ioc"]):
                self.assertRegex(row["ioc"], r"^[A-Z]{3}$")
                self.assertRegex(row["iso2"] or "", r"^[A-Z]{2}$")
                self.assertIn(row["source"], self.reference.sources)

    @unittest.skipUnless(ATTRIBUTES.is_file(), "data/fie_attributes.csv is not present")
    def test_dataset_names_resolve_offline(self):
        with ATTRIBUTES.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        resolved = [r for r in rows if self.reference.by_name(r["dataset_name"]) or self._by_id(r["fie_id"])]
        self.assertGreaterEqual(len(resolved), int(.9 * len(rows)), f"{len(resolved)}/{len(rows)} dataset names resolve offline")

    def _by_id(self, value):
        try:
            return self.reference.athlete(int(float(value)))
        except (TypeError, ValueError):
            return None


if __name__ == "__main__":
    unittest.main()
