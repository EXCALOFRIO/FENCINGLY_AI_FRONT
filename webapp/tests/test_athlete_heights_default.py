"""calibration.fie_height_lookup consulta la tabla embebida cuando no se le pasa ninguna.

Contrato: una tabla explicita siempre gana; sin tabla explicita se usa data/athlete_heights.json; si el fichero
no esta, se cae a la media por sexo como antes (devolviendo None aqui) sin lanzar. Las etiquetas 'conflicting'
(dos fuentes que difieren > 3 cm) se excluyen por defecto: medido en height_study, esos atletas tienen 16,3 cm de
error retenido frente a 7,8 cm los de fuente unica, asi que su desacuerdo es error de etiqueta y meterlo en la
escala metrica es peor que no usarlo.
"""
import json
import tempfile
import unittest
from pathlib import Path

from fencingly_v2 import athlete_heights as AH, calibration as CAL


def _write_table(tmp, rows):
    payload = {"schema": AH.SCHEMA, "fields": ["name_key", "height_m", "label_quality"], "rows": rows}
    p = Path(tmp) / "athlete_heights.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    return str(p)


class DefaultTableTests(unittest.TestCase):
    def setUp(self):
        AH._table.cache_clear()

    def tearDown(self):
        AH._table.cache_clear()

    def test_the_embedded_table_is_used_when_no_heights_are_passed(self):
        table = CAL.default_heights()
        if not table:
            self.skipTest("data/athlete_heights.json not present in this checkout")
        name = next(iter(table))
        self.assertAlmostEqual(CAL.fie_height_lookup(None, name), table[name], places=6)

    def test_an_explicit_table_still_wins_over_the_embedded_one(self):
        table = CAL.default_heights()
        if not table:
            self.skipTest("data/athlete_heights.json not present in this checkout")
        name = next(iter(table))
        self.assertAlmostEqual(CAL.fie_height_lookup({name: 205}, name), 2.05, places=6)

    def test_conflicting_labels_are_excluded_by_default(self):
        self.assertIn("conflicting", CAL.EXCLUDE_LABEL_QUALITY)
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_table(tmp, [[CAL.norm_name("Ada Lovelace"), 1.70, "single_source"],
                                      [CAL.norm_name("Grace Hopper"), 1.60, "conflicting"]])
            self.assertEqual(AH.load(path=path), {CAL.norm_name("Ada Lovelace"): 1.70,
                                                  CAL.norm_name("Grace Hopper"): 1.60})
            AH._table.cache_clear()
            AH._table(path)
            kept = AH.load(exclude_quality=("conflicting",), path=path)
            self.assertIn(CAL.norm_name("Ada Lovelace"), kept)
            self.assertNotIn(CAL.norm_name("Grace Hopper"), kept)

    def test_a_missing_file_degrades_to_the_previous_behaviour_without_raising(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = str(Path(tmp) / "does_not_exist.json")
            self.assertEqual(AH.load(path=missing), {})
            self.assertIsNone(AH.height_of("Ada Lovelace", path=missing))

    def test_lookup_of_an_unknown_name_is_none_not_an_exception(self):
        self.assertIsNone(CAL.fie_height_lookup(None, "Definitely Not A Fencer 12345"))
        self.assertIsNone(CAL.fie_height_lookup(None, None))
        self.assertIsNone(CAL.fie_height_lookup(None, 17))

    def test_name_normalisation_matches_the_rest_of_the_codebase(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_table(tmp, [[CAL.norm_name("Yannick Borel"), 1.96, "curated_cited"]])
            AH._table.cache_clear()
            self.assertAlmostEqual(AH.height_of("BOREL Yannick", path=path), 1.96, places=6)
            self.assertAlmostEqual(AH.height_of("borel  yannick", path=path), 1.96, places=6)


if __name__ == "__main__":
    unittest.main()
