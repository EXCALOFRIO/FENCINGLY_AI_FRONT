"""Torneos, formato (poule / directa / equipos) y utilidades por esgrimista para el manifiesto de florete.

Uso (PowerShell):
    python tournaments.py            -> escribe tournaments.csv, bouts_format.csv, team_matches.csv, figuras y stats.json

API principal:
    load_tournaments() / build_tournaments(json_path, manifest_path) -> DataFrame de torneos (3 armas)
    detect_format(df, ...)           -> tabla por asalto (event_format, bout_to, team_match_id, relay_idx)
    annotate(man, tournaments_csv)   -> manifiesto + columnas de torneo y formato
    fencer_by_tournament_type(man, name), fencer_by_country(man, name), format_split(man, name)
    home_advantage(man, tournaments, nationality=None)

Todo lo que se escribe va al directorio de este fichero. No modifica el repo ni la KB.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
import os
WORK = Path(os.environ.get("FENCINGLY_WORK", "work"))
JSON_PATH = WORK / "all_gfy_info.json"
MANIFEST_PATH = WORK / "manifest_foil.csv"
TOURNAMENTS_CSV = HERE / "data" / "tournaments.csv"

# ----------------------------------------------------------------------------------------------------------------------
# 1. Tabla estatica de torneos (conocimiento FIE + comprobaciones web puntuales; ver REPORT.md para los ids dudosos)
#    comp_type: world_cup | grand_prix | zonal_championship | world_championship | olympics | satellite | other
#    month = mes aproximado de celebracion (para asignar la temporada FIE oct-jul). confidence: high/medium/low.
# ----------------------------------------------------------------------------------------------------------------------
_T = [
    # id, nombre legible, ciudad, pais, ISO3, continente, lat, lon, tipo, armas, genero, year, month, confidence, notas
    ("algierssabre2022", "Coupe du Monde de sabre d'Alger", "Algiers", "Algeria", "ALG", "Africa", 36.7538, 3.0588, "world_cup", "sabre", "mixed", 2022, 11, "high", "10-13 nov 2022, hombres y mujeres (indiv.+equipos)"),
    ("anaheimfoil2018", "Anaheim Foil Grand Prix", "Anaheim", "United States", "USA", "North America", 33.8366, -117.9143, "grand_prix", "foil", "mixed", 2018, 3, "high", ""),
    ("anaheimfoil2019", "Anaheim Foil Grand Prix", "Anaheim", "United States", "USA", "North America", 33.8366, -117.9143, "grand_prix", "foil", "mixed", 2019, 3, "high", ""),
    ("barcelona2016", "Ciutat de Barcelona (CdM espada femenina)", "Barcelona", "Spain", "ESP", "Europe", 41.3874, 2.1686, "world_cup", "epee", "female", 2016, 2, "high", ""),
    ("barcelona2018", "Ciutat de Barcelona (CdM espada femenina)", "Barcelona", "Spain", "ESP", "Europe", 41.3874, 2.1686, "world_cup", "epee", "female", 2018, 2, "high", ""),
    ("barcelona2019", "Ciutat de Barcelona (CdM espada femenina)", "Barcelona", "Spain", "ESP", "Europe", 41.3874, 2.1686, "world_cup", "epee", "female", 2019, 2, "high", ""),
    ("barcelona2020", "Ciutat de Barcelona (CdM espada femenina)", "Barcelona", "Spain", "ESP", "Europe", 41.3874, 2.1686, "world_cup", "epee", "female", 2020, 2, "high", ""),
    ("barcelonaepee2023", "Ciutat de Barcelona (CdM espada femenina)", "Barcelona", "Spain", "ESP", "Europe", 41.3874, 2.1686, "world_cup", "epee", "female", 2023, 2, "high", ""),
    ("batumisabre2023", "Batumi Women's Sabre World Cup", "Batumi", "Georgia", "GEO", "Europe", 41.6168, 41.6367, "world_cup", "sabre", "female", 2023, 3, "medium", "mes aproximado"),
    ("belgradefoil2022", "Belgrade Women's Foil World Cup", "Belgrade", "Serbia", "SRB", "Europe", 44.8176, 20.4569, "world_cup", "foil", "female", 2022, 12, "high", "9-11 dic 2022 (gano Volpi); distinto de serbiafoil2022"),
    ("bern2018", "Bern Men's Epee World Cup", "Bern", "Switzerland", "SUI", "Europe", 46.9480, 7.4474, "world_cup", "epee", "male", 2018, 11, "high", ""),
    ("berne2017", "Bern Men's Epee World Cup", "Bern", "Switzerland", "SUI", "Europe", 46.9480, 7.4474, "world_cup", "epee", "male", 2017, 11, "high", ""),
    ("berne2019", "Bern Men's Epee World Cup", "Bern", "Switzerland", "SUI", "Europe", 46.9480, 7.4474, "world_cup", "epee", "male", 2019, 11, "high", ""),
    ("berneepee2021", "Bern Men's Epee World Cup", "Bern", "Switzerland", "SUI", "Europe", 46.9480, 7.4474, "world_cup", "epee", "male", 2021, 11, "high", ""),
    ("bernepee2022", "Bern Men's Epee World Cup", "Bern", "Switzerland", "SUI", "Europe", 46.9480, 7.4474, "world_cup", "epee", "male", 2022, 11, "high", ""),
    ("bonnfoil2019", "Loewe von Bonn (CdM florete masculino)", "Bonn", "Germany", "GER", "Europe", 50.7374, 7.0982, "world_cup", "foil", "male", 2019, 11, "high", ""),
    ("bonnfoil2022", "Loewe von Bonn (CdM florete masculino)", "Bonn", "Germany", "GER", "Europe", 50.7374, 7.0982, "world_cup", "foil", "male", 2022, 11, "medium", "asumido nov 2022 (temporada 2022-23)"),
    ("budapest2019", "Budapest Epee Grand Prix (Westend GP)", "Budapest", "Hungary", "HUN", "Europe", 47.4979, 19.0402, "grand_prix", "epee", "mixed", 2019, 3, "high", ""),
    ("budapest2020", "Budapest Epee Grand Prix (Westend GP)", "Budapest", "Hungary", "HUN", "Europe", 47.4979, 19.0402, "grand_prix", "epee", "mixed", 2020, 3, "high", ""),
    ("budapestepee2022", "Budapest Epee Grand Prix (Westend GP)", "Budapest", "Hungary", "HUN", "Europe", 47.4979, 19.0402, "grand_prix", "epee", "mixed", 2022, 3, "high", ""),
    ("budapestsabre2019", "Budapest Men's Sabre World Cup (Gerevich-Kovacs-Karpati)", "Budapest", "Hungary", "HUN", "Europe", 47.4979, 19.0402, "world_cup", "sabre", "male", 2019, 3, "medium", ""),
    ("budapestsabre2021", "Budapest Sabre Grand Prix", "Budapest", "Hungary", "HUN", "Europe", 47.4979, 19.0402, "grand_prix", "sabre", "mixed", 2021, 3, "medium", "reanudacion post-covid, ambos generos"),
    ("budapestwch2019", "World Championships Budapest 2019", "Budapest", "Hungary", "HUN", "Europe", 47.4979, 19.0402, "world_championship", "epee", "mixed", 2019, 7, "high", "solo clips de espada en el dataset"),
    ("cairoepee2022", "Cairo Epee Grand Prix", "Cairo", "Egypt", "EGY", "Africa", 30.0444, 31.2357, "grand_prix", "epee", "mixed", 2022, 4, "high", "29 abr-1 may 2022; NO es el Mundial (solape de nombres 57/122)"),
    ("cairosabre2019", "Cairo Sabre Grand Prix", "Cairo", "Egypt", "EGY", "Africa", 30.0444, 31.2357, "grand_prix", "sabre", "mixed", 2019, 2, "medium", ""),
    ("cali2018", "Cali Epee Grand Prix", "Cali", "Colombia", "COL", "South America", 3.4516, -76.5320, "grand_prix", "epee", "mixed", 2018, 5, "high", ""),
    ("cali2019", "Cali Epee Grand Prix", "Cali", "Colombia", "COL", "South America", 3.4516, -76.5320, "grand_prix", "epee", "mixed", 2019, 5, "high", ""),
    ("caliepee2023", "Cali Epee Grand Prix", "Cali", "Colombia", "COL", "South America", 3.4516, -76.5320, "grand_prix", "epee", "mixed", 2023, 5, "high", ""),
    ("cancunsabre2017", "Cancun Sabre Grand Prix", "Cancun", "Mexico", "MEX", "North America", 21.1619, -86.8515, "grand_prix", "sabre", "mixed", 2017, 11, "low", "mes dudoso (nov 2017 o abr/may 2017)"),
    ("doha2017", "Doha Epee Grand Prix", "Doha", "Qatar", "QAT", "Asia", 25.2854, 51.5310, "grand_prix", "epee", "mixed", 2017, 1, "high", "1334 clips con marcador -1"),
    ("doha2019", "Doha Epee Grand Prix", "Doha", "Qatar", "QAT", "Asia", 25.2854, 51.5310, "grand_prix", "epee", "mixed", 2019, 1, "high", ""),
    ("dohaepee2023", "Doha Epee Grand Prix", "Doha", "Qatar", "QAT", "Asia", 25.2854, 51.5310, "grand_prix", "epee", "mixed", 2023, 1, "high", ""),
    ("dubai2018", "Dubai Women's Epee World Cup", "Dubai", "United Arab Emirates", "UAE", "Asia", 25.2048, 55.2708, "world_cup", "epee", "female", 2018, 2, "medium", ""),
    ("dubai2019", "Dubai Women's Epee World Cup", "Dubai", "United Arab Emirates", "UAE", "Asia", 25.2048, 55.2708, "world_cup", "epee", "female", 2019, 2, "medium", ""),
    ("eurochamps2022", "European Championships Antalya 2022", "Antalya", "Turkey", "TUR", "Europe", 36.8969, 30.7133, "zonal_championship", "epee,foil,sabre", "mixed", 2022, 6, "high", ""),
    ("eurosepee2023", "European Championships Plovdiv 2023 (espada)", "Plovdiv", "Bulgaria", "BUL", "Europe", 42.1354, 24.7453, "zonal_championship", "epee", "mixed", 2023, 6, "high", ""),
    ("eurosfoil2023", "European Championships Plovdiv 2023 (florete)", "Plovdiv", "Bulgaria", "BUL", "Europe", 42.1354, 24.7453, "zonal_championship", "foil", "mixed", 2023, 6, "high", "65% de clips sin nombres"),
    ("eurossabre2023", "European Championships Plovdiv 2023 (sable)", "Plovdiv", "Bulgaria", "BUL", "Europe", 42.1354, 24.7453, "zonal_championship", "sabre", "mixed", 2023, 6, "high", ""),
    ("fujairahepee2023", "Fujairah Women's Epee World Cup", "Fujairah", "United Arab Emirates", "UAE", "Asia", 25.1288, 56.3265, "world_cup", "epee", "female", 2023, 1, "medium", "mes aproximado"),
    ("heidenheim2017", "Heidenheimer Pokal (CdM espada masculina)", "Heidenheim", "Germany", "GER", "Europe", 48.6767, 10.1516, "world_cup", "epee", "male", 2017, 1, "high", ""),
    ("heidenheim2018", "Heidenheimer Pokal (CdM espada masculina)", "Heidenheim", "Germany", "GER", "Europe", 48.6767, 10.1516, "world_cup", "epee", "male", 2018, 1, "high", ""),
    ("heidenheim2019", "Heidenheimer Pokal (CdM espada masculina)", "Heidenheim", "Germany", "GER", "Europe", 48.6767, 10.1516, "world_cup", "epee", "male", 2019, 1, "high", ""),
    ("heidenheimepee2022", "Heidenheimer Pokal (CdM espada masculina)", "Heidenheim", "Germany", "GER", "Europe", 48.6767, 10.1516, "world_cup", "epee", "male", 2022, 1, "high", ""),
    ("heidenheimepee2023", "Heidenheimer Pokal (CdM espada masculina)", "Heidenheim", "Germany", "GER", "Europe", 48.6767, 10.1516, "world_cup", "epee", "male", 2023, 1, "high", ""),
    ("incheonfoil2022", "Incheon Foil Grand Prix", "Incheon", "South Korea", "KOR", "Asia", 37.4563, 126.7052, "grand_prix", "foil", "mixed", 2022, 5, "high", ""),
    ("katowicefoil2019", "Katowice Women's Foil World Cup", "Katowice", "Poland", "POL", "Europe", 50.2649, 19.0238, "world_cup", "foil", "female", 2019, 12, "medium", "asumido dic 2019 (temporada 2019-20)"),
    ("kazanepee2021", "Kazan Epee World Cup (M+F)", "Kazan", "Russia", "RUS", "Europe", 55.7961, 49.1064, "world_cup", "epee", "mixed", 2021, 3, "high", "reanudacion post-covid, ambos generos"),
    ("kazanfoil2020", "Kazan Women's Foil World Cup", "Kazan", "Russia", "RUS", "Europe", 55.7961, 49.1064, "world_cup", "foil", "female", 2020, 3, "high", ""),
    ("kazanwch2014", "World Championships Kazan 2014", "Kazan", "Russia", "RUS", "Europe", 55.7961, 49.1064, "world_championship", "epee", "mixed", 2014, 7, "high", "solo espada en el dataset"),
    ("madridsabre2022", "Villa de Madrid (CdM sable masculino)", "Madrid", "Spain", "ESP", "Europe", 40.4168, -3.7038, "world_cup", "sabre", "male", 2022, 5, "high", "incluye poules (asaltos a 5) en video"),
    ("montrealsabre2020", "Montreal Men's Sabre World Cup", "Montreal", "Canada", "CAN", "North America", 45.5017, -73.5673, "world_cup", "sabre", "male", 2020, 1, "medium", ""),
    ("moscowsabre2012", "Moscow Sabre Grand Prix", "Moscow", "Russia", "RUS", "Europe", 55.7558, 37.6173, "grand_prix", "sabre", "mixed", 2012, 5, "medium", "mes aproximado"),
    ("moscowwch2015", "World Championships Moscow 2015", "Moscow", "Russia", "RUS", "Europe", 55.7558, 37.6173, "world_championship", "epee,sabre", "mixed", 2015, 7, "high", "sin florete en el dataset"),
    ("orleanssabre2019", "Orleans Women's Sabre World Cup", "Orleans", "France", "FRA", "Europe", 47.9029, 1.9093, "world_cup", "sabre", "female", 2019, 11, "low", "391 clips, nombres femeninos; mes dudoso"),
    ("orleanssabre2021", "Orleans Sabre Grand Prix", "Orleans", "France", "FRA", "Europe", 47.9029, 1.9093, "grand_prix", "sabre", "mixed", 2021, 11, "high", "11-13 nov 2021"),
    ("orleanssabre2022", "Orleans Sabre Grand Prix", "Orleans", "France", "FRA", "Europe", 47.9029, 1.9093, "grand_prix", "sabre", "mixed", 2022, 11, "medium", "asumido nov 2022"),
    ("paduasabre2022", "Padova Sabre Grand Prix (Trofeo Luxardo)", "Padua", "Italy", "ITA", "Europe", 45.4064, 11.8768, "grand_prix", "sabre", "mixed", 2022, 5, "high", "20-22 may 2022, sustituyo a Moscu"),
    ("parisfoil2022", "Challenge International de Paris (CdM florete masculino)", "Paris", "France", "FRA", "Europe", 48.8566, 2.3522, "world_cup", "foil", "male", 2022, 1, "high", ""),
    ("qatar2020", "Doha Epee Grand Prix", "Doha", "Qatar", "QAT", "Asia", 25.2854, 51.5310, "grand_prix", "epee", "mixed", 2020, 1, "high", ""),
    ("qatarfoil2021", "Doha Foil Grand Prix", "Doha", "Qatar", "QAT", "Asia", 25.2854, 51.5310, "grand_prix", "foil", "mixed", 2021, 3, "medium", "reanudacion post-covid; mes aproximado"),
    ("seoulsabre2019", "Seoul Sabre Grand Prix", "Seoul", "South Korea", "KOR", "Asia", 37.5665, 126.9780, "grand_prix", "sabre", "mixed", 2019, 4, "high", ""),
    ("seoulsabre2023", "Seoul Sabre Grand Prix", "Seoul", "South Korea", "KOR", "Asia", 37.5665, 126.9780, "grand_prix", "sabre", "mixed", 2023, 4, "high", ""),
    ("serbiafoil2022", "Belgrade Foil World Cups (M+F)", "Belgrade", "Serbia", "SRB", "Europe", 44.8176, 20.4569, "world_cup", "foil", "mixed", 2022, 4, "high", "abr 2022, hombres y mujeres (ganaron Marini y Sauer); distinto de belgradefoil2022"),
    ("sochiepee2022", "Sochi Men's Epee World Cup", "Sochi", "Russia", "RUS", "Europe", 43.6028, 39.7342, "world_cup", "epee", "male", 2022, 2, "medium", ""),
    ("stpetersburgfoil2019", "Fleuret de Saint-Petersbourg (CdM florete masculino)", "Saint Petersburg", "Russia", "RUS", "Europe", 59.9311, 30.3609, "world_cup", "foil", "male", 2019, 5, "high", ""),
    ("tallinn2019", "Glaive de Tallinn (CdM espada femenina)", "Tallinn", "Estonia", "EST", "Europe", 59.4370, 24.7536, "world_cup", "epee", "female", 2019, 11, "high", ""),
    ("tallinnepee2021", "Glaive de Tallinn (CdM espada femenina)", "Tallinn", "Estonia", "EST", "Europe", 59.4370, 24.7536, "world_cup", "epee", "female", 2021, 11, "high", ""),
    ("tallinnepee2022", "Glaive de Tallinn (CdM espada femenina)", "Tallinn", "Estonia", "EST", "Europe", 59.4370, 24.7536, "world_cup", "epee", "female", 2022, 11, "high", ""),
    ("tauberbischofsheimfoil2022", "Reinhold Wuerth Cup (CdM florete femenino)", "Tauberbischofsheim", "Germany", "GER", "Europe", 49.6225, 9.6626, "world_cup", "foil", "female", 2022, 5, "high", ""),
    ("tbilisiepee2022", "Tbilisi Men's Epee World Cup", "Tbilisi", "Georgia", "GEO", "Europe", 41.7151, 44.8271, "world_cup", "epee", "male", 2022, 3, "medium", "mes aproximado"),
    ("tbilisifoil2023", "Tbilisi Women's Foil World Cup", "Tbilisi", "Georgia", "GEO", "Europe", 41.7151, 44.8271, "world_cup", "foil", "female", 2023, 3, "medium", "84% de clips sin nombres"),
    ("tbilisisabre2022", "Tbilisi Sabre World Cup (M+F)", "Tbilisi", "Georgia", "GEO", "Europe", 41.7151, 44.8271, "world_cup", "sabre", "mixed", 2022, 1, "high", "14-18 ene 2022, indiv.+equipos"),
    ("tokyofoil2022", "Prince Takamado Trophy (CdM florete masculino)", "Tokyo", "Japan", "JPN", "Asia", 35.6762, 139.6503, "world_cup", "foil", "male", 2022, 12, "high", ""),
    ("tokyoolympics2020", "Olympic Games Tokyo 2020", "Tokyo", "Japan", "JPN", "Asia", 35.6762, 139.6503, "olympics", "epee,foil,sabre", "mixed", 2021, 7, "high", "celebrados jul-ago 2021"),
    ("tunisiasabre2022", "Tunisia Women's Sabre World Cup", "Hammamet", "Tunisia", "TUN", "Africa", 36.4000, 10.6167, "world_cup", "sabre", "female", 2022, 5, "low", "id por pais; probablemente Hammamet, primavera 2022"),
    ("tunissabre2017", "Tunis Women's Sabre World Cup", "Tunis", "Tunisia", "TUN", "Africa", 36.8065, 10.1815, "world_cup", "sabre", "female", 2017, 2, "low", "mes dudoso"),
    ("tunissabre2023", "Tunis Sabre Grand Prix", "Tunis", "Tunisia", "TUN", "Africa", 36.8065, 10.1815, "grand_prix", "sabre", "mixed", 2023, 1, "high", "13-15 ene 2023"),
    ("turinfoil2020", "Turin Foil Grand Prix (Trofeo Inalpi)", "Turin", "Italy", "ITA", "Europe", 45.0703, 7.6869, "grand_prix", "foil", "mixed", 2020, 2, "high", ""),
    ("turinfoil2023", "Turin Foil Grand Prix (Trofeo Inalpi)", "Turin", "Italy", "ITA", "Europe", 45.0703, 7.6869, "grand_prix", "foil", "mixed", 2023, 2, "high", ""),
    ("vancouverepee2022", "Peter Bakonyi Epee World Cup", "Vancouver", "Canada", "CAN", "North America", 49.2827, -123.1207, "world_cup", "epee", "mixed", 2022, 2, "medium", "nombres de ambos generos en el dataset"),
    ("worldchamps2022", "World Championships Cairo 2022", "Cairo", "Egypt", "EGY", "Africa", 30.0444, 31.2357, "world_championship", "epee,foil,sabre", "mixed", 2022, 7, "high", ""),
    ("wuxi2018", "World Championships Wuxi 2018", "Wuxi", "China", "CHN", "Asia", 31.4912, 120.3119, "world_championship", "epee", "mixed", 2018, 7, "high", "solo espada en el dataset"),
]
_COLS = ["tournament_id", "tournament_name", "city", "country", "country_code", "continent", "lat", "lon", "comp_type",
         "weapons", "gender_event", "year", "month", "confidence", "notes"]

COMP_TYPE_ES = {"world_cup": "Copa del Mundo", "grand_prix": "Grand Prix", "zonal_championship": "Europeo (zonal)",
                "world_championship": "Mundial", "olympics": "JJOO", "satellite": "Satelite", "other": "Otro"}
LEVEL_RANK = {"satellite": 1, "other": 1, "world_cup": 2, "grand_prix": 3, "zonal_championship": 4,
              "world_championship": 5, "olympics": 6}


def fie_season(year: int, month: int) -> str:
    """Temporada FIE (oct-jul): oct-dic -> year/year+1; ene-sep -> year-1/year."""
    if month >= 10:
        return f"{year}-{(year + 1) % 100:02d}"
    return f"{year - 1}-{year % 100:02d}"


def static_table() -> pd.DataFrame:
    t = pd.DataFrame(_T, columns=_COLS)
    t["season"] = [fie_season(y, m) for y, m in zip(t["year"], t["month"])]
    t["comp_type_es"] = t["comp_type"].map(COMP_TYPE_ES)
    t["level"] = t["comp_type"].map(LEVEL_RANK)
    return t


def load_json(path: Path = JSON_PATH) -> pd.DataFrame:
    return pd.DataFrame(json.loads(Path(path).read_text(encoding="utf-8")))


def load_manifest(path: Path = MANIFEST_PATH) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"fotl_name": str, "fotr_name": str, "bout_id": str}, low_memory=False)


def build_tournaments(json_path: Path = JSON_PATH, manifest_path: Path = MANIFEST_PATH, df: pd.DataFrame | None = None,
                      man: pd.DataFrame | None = None) -> pd.DataFrame:
    """Tabla de torneos + cobertura (clips por arma en el JSON, clips/asaltos de florete en el manifiesto)."""
    t = static_table()
    if df is None:
        df = load_json(json_path)
    cov = df.groupby("tournament_id").agg(n_clips_all=("gfycat_gfy_id", "size"),
                                          weapons_in_data=("weapon", lambda s: ",".join(sorted(set(s.dropna())))),
                                          genders_in_data=("gender", lambda s: ",".join(sorted(set(x for x in s.dropna() if x)))),
                                          pct_named=("fotl_name", lambda s: round(100 * s.notna().mean(), 1)))
    for w in ("foil", "epee", "sabre"):
        cov[f"n_clips_{w}"] = df[df["weapon"] == w].groupby("tournament_id").size()
    cov = cov.fillna({f"n_clips_{w}": 0 for w in ("foil", "epee", "sabre")})
    out = t.merge(cov, left_on="tournament_id", right_index=True, how="outer", indicator=True)
    out["in_static_table"] = out["_merge"] != "right_only"
    out["in_json"] = out["_merge"] != "left_only"
    out = out.drop(columns="_merge")
    if man is None and manifest_path is not None and Path(manifest_path).exists():
        man = load_manifest(manifest_path)
    if man is not None:
        mc = man.groupby("tournament_id").agg(n_clips_manifest=("clip_id", "size"),
                                              n_bouts_manifest=("bout_id", "nunique"),
                                              pct_ok=("flag", lambda s: round(100 * (s == "ok").mean(), 1)))
        out = out.merge(mc, left_on="tournament_id", right_index=True, how="left")
        out[["n_clips_manifest", "n_bouts_manifest"]] = out[["n_clips_manifest", "n_bouts_manifest"]].fillna(0).astype(int)
    for c in ("n_clips_all", "n_clips_foil", "n_clips_epee", "n_clips_sabre"):
        out[c] = out[c].fillna(0).astype(int)
    out["weapons_match"] = out["weapons"] == out["weapons_in_data"]
    return out.sort_values("tournament_id").reset_index(drop=True)


def load_tournaments(path: Path = TOURNAMENTS_CSV) -> pd.DataFrame:
    return pd.read_csv(path)


# ----------------------------------------------------------------------------------------------------------------------
# 2. Formato: poule (a 5) / directa (a 15) / equipos (relevos a 45)
# ----------------------------------------------------------------------------------------------------------------------
def _bout_table(df: pd.DataFrame) -> pd.DataFrame:
    """Un registro por asalto (torneo, izq, der): marcador inicial/final, n clips, arma."""
    d = df[df["fotl_name"].notna() & df["fotr_name"].notna()].copy()
    d = d[(d["left_score"] >= 0) & (d["right_score"] >= 0) & (d["left_score"] <= 45) & (d["right_score"] <= 45)]
    if "bout_id" not in d.columns or d["bout_id"].isna().all():
        d["bout_id"] = d["tournament_id"] + "|" + d["fotl_name"] + "|" + d["fotr_name"]
    d = d[d["bout_id"].notna()]
    d["tot"] = d["left_score"] + d["right_score"]
    d = d.sort_values(["bout_id", "tot", "left_score"])
    agg = dict(tournament_id=("tournament_id", "first"), fotl_name=("fotl_name", "first"), fotr_name=("fotr_name", "first"),
               n_clips=("tot", "size"), start_l=("left_score", "first"), start_r=("right_score", "first"),
               end_l=("left_score", "last"), end_r=("right_score", "last"), max_l=("left_score", "max"), max_r=("right_score", "max"))
    if "weapon" in d.columns:
        agg["weapon"] = ("weapon", "first")
    if "gender" in d.columns:
        agg["gender"] = ("gender", lambda s: next((x for x in s if isinstance(x, str) and x), None))
    d["over5"] = (d[["left_score", "right_score"]].max(axis=1) > 5).astype(int)
    agg["n_over5"] = ("over5", "sum")
    b = d.groupby("bout_id").agg(**agg)
    b["max_score"] = b[["max_l", "max_r"]].max(axis=1)
    b["start_max"] = b[["start_l", "start_r"]].max(axis=1)
    b["end_max"] = b[["end_l", "end_r"]].max(axis=1)
    return b


def _link_relays(b: pd.DataFrame, tol: int = 0) -> list[tuple[str, str]]:
    """Enlaces A->B: B empieza (±tol toques) donde A acaba, A acaba en un multiplo de 5 (fin de relevo), esgrimistas distintos."""
    links = []
    for _, g in b.groupby(["tournament_id"] + (["weapon"] if "weapon" in b.columns else [])):
        ends = {}
        for bid, r in g.iterrows():
            if r.end_max % 5 == 0 and r.end_max >= 5 and r.n_clips >= 2:
                ends.setdefault((int(r.end_l), int(r.end_r)), []).append(bid)
        for bid, r in g.iterrows():
            if r.start_l + r.start_r < 5 or r.n_clips < 2:
                continue
            for dl in range(-tol, tol + 1):
                for dr in range(-tol, tol + 1):
                    for prev in ends.get((int(r.start_l) + dl, int(r.start_r) + dr), []):
                        if prev == bid:
                            continue
                        p = g.loc[prev]
                        if {p.fotl_name, p.fotr_name} & {r.fotl_name, r.fotr_name}:
                            continue  # relevo: cambian los dos tiradores
                        if p.start_l + p.start_r >= r.start_l + r.start_r:
                            continue
                        # relevos consecutivos: B debe acabar dentro del relevo siguiente (5k < end_max <= 5(k+1))
                        if not (p.end_max < r.end_max <= p.end_max + 5):
                            continue
                        if "gender" in g.columns and isinstance(p.gender, str) and isinstance(r.gender, str) and p.gender != r.gender:
                            continue
                        links.append((prev, bid))
    return links


def _confirmed_formats(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    from .bout_formats import assign_bout_ids, classify_bout
    data = assign_bout_ids(df)
    b = _bout_table(data)
    rows = [dict(bout_id=bid, **classify_bout(group)) for bid, group in data.groupby("bout_id", sort=False)]
    if rows:
        evidence = pd.DataFrame(rows).set_index("bout_id")
        b = b.join(evidence)
    else:
        b = b.assign(bout_format=None, target_score=None, format_source=None, format_confidence=None,
                     match_id=None, relay_index=None, is_complete=False, winner_side=None)
    b["event_format"] = b.bout_format.map({"individual_5": "poule", "individual_15": "direct_elimination",
                                           "team_relay": "team", "team_match": "team"})
    b["bout_to"] = b.target_score
    b["team_match_id"] = b.match_id.where(b.bout_format.isin(("team_relay", "team_match")))
    b["relay_idx"] = b.relay_index
    matches = []
    for row in b[b.bout_format.eq("team_match")].itertuples():
        matches.append({"team_match_id": row.match_id, "tournament_id": row.tournament_id, "weapon": getattr(row, "weapon", None),
                        "complete": bool(row.is_complete), "winner": row.winner_side,
                        "final_score": f"{row.end_left}-{row.end_right}", "n_relays": None, "plausible": True})
    return b, pd.DataFrame(matches)


def detect_format(df: pd.DataFrame, poule_min_clips: int = 4, tol: int = 0, *, legacy_inference: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clasifica por metadatos explícitos; el formato desconocido no se infiere del marcador.

    Reglas históricas opcionales (legacy_inference=True, sólo para comparar resultados anteriores):
      * team: asalto que forma parte de una cadena de >= 2 relevos enlazados (marcador continua en multiplos de 5,
        tiradores distintos en cada relevo). bout_to = 45, relay_idx por el marcador maximo al final (ceil(end_max/5)).
      * poule: marcador maximo <= 5, >= poule_min_clips clips y ningun tirador pasa de 5. bout_to = 5.
      * direct_elimination: marcador maximo >= 6 (o exactamente 15). bout_to = 15.
      * NaN: asaltos con <= 5 toques y menos de poule_min_clips clips (truncados; indistinguibles).
    """
    if not legacy_inference:
        return _confirmed_formats(df)
    b = _bout_table(df)
    # DE si el marcador final supera 5 o hay >= 2 clips con marcador > 5 (un unico clip > 5 en un asalto que acaba en 5
    # es un artefacto tipico: la 'V' de victoria en poule leida como 7)
    de = (b["end_max"] >= 6) | (b["n_over5"] >= 2)
    b["event_format"] = np.where(de, "direct_elimination", None)
    poule = ~de & (b["n_clips"] >= poule_min_clips) & (b["end_max"] == 5)
    b.loc[poule, "event_format"] = "poule"
    b["bout_to"] = b["event_format"].map({"direct_elimination": 15, "poule": 5})
    b["team_match_id"] = None
    b["relay_idx"] = np.nan
    b["format_confidence"] = np.where(b["event_format"] == "direct_elimination",
                                      np.where(b["max_score"] == 15, "high", "medium"),
                                      np.where(b["event_format"] == "poule", "medium", "low"))
    # cadenas de relevos
    links = _link_relays(b, tol=tol)
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for a, c in links:
        ra, rc = find(a), find(c)
        if ra != rc:
            parent[ra] = rc
    comps = {}
    for x in list(parent):
        comps.setdefault(find(x), set()).add(x)
    matches = []
    k = 0
    for root, members in comps.items():
        if len(members) < 2:
            continue
        mem = b.loc[sorted(members)]
        mem = mem.assign(start_tot=mem["start_l"] + mem["start_r"]).sort_values("start_tot")
        last = mem.iloc[-1]
        relays = [int(np.ceil(max(r.end_max, 1) / 5)) for _, r in mem.iterrows()]
        # plausible solo si hay >= 3 relevos consecutivos distintos o el marcador supera 15 (imposible en individual)
        plausible = bool(last.end_max > 15 or (len(set(relays)) >= 3 and sorted(set(relays)) == list(range(min(relays), max(relays) + 1))))
        k += 1
        tid = f"{mem['tournament_id'].iloc[0]}|team{k:03d}"
        rel = []
        for (bid, r), ridx in zip(mem.iterrows(), relays):
            if plausible:
                b.loc[bid, ["event_format", "bout_to", "team_match_id", "relay_idx", "format_confidence"]] = ["team", 45, tid, ridx, "low"]
            rel.append(dict(relay=ridx, left=r.fotl_name, right=r.fotr_name, score=f"{int(r.end_l)}-{int(r.end_r)}"))
        matches.append(dict(team_match_id=tid, tournament_id=mem["tournament_id"].iloc[0], weapon=mem.get("weapon", pd.Series([None])).iloc[0],
                            plausible=plausible, n_relays=len(mem), relays_found=",".join(str(x["relay"]) for x in rel),
                            team_left=" / ".join(sorted(set(mem["fotl_name"]))), team_right=" / ".join(sorted(set(mem["fotr_name"]))),
                            relay_scores=" ; ".join(f"R{x['relay']} {x['left']} v {x['right']} {x['score']}" for x in rel),
                            final_score=f"{int(last.end_l)}-{int(last.end_r)}",
                            winner=("left" if last.end_l > last.end_r else "right" if last.end_r > last.end_l else "tie"),
                            complete=bool(len(mem) == 9 and last.end_max == 45)))
    return b, pd.DataFrame(matches)


# ----------------------------------------------------------------------------------------------------------------------
# 3. annotate + utilidades por esgrimista
# ----------------------------------------------------------------------------------------------------------------------
ANNOT_COLS = ["tournament_name", "city", "country", "country_code", "continent", "lat", "lon", "comp_type", "comp_type_es",
              "season", "level"]


def annotate(man: pd.DataFrame, tournaments_csv: Path | str | pd.DataFrame = TOURNAMENTS_CSV,
             bouts: pd.DataFrame | None = None) -> pd.DataFrame:
    """Añade al manifiesto columnas de torneo (nombre, ciudad, pais, continente, lat, lon, tipo, temporada, nivel)
    y de formato (event_format, team_match_id, relay_idx, bout_to). Devuelve una copia."""
    t = tournaments_csv if isinstance(tournaments_csv, pd.DataFrame) else pd.read_csv(tournaments_csv)
    t = t[["tournament_id"] + [c for c in ANNOT_COLS if c in t.columns]].drop_duplicates("tournament_id")
    out = man.drop(columns=[c for c in ANNOT_COLS + ["event_format", "team_match_id", "relay_idx", "bout_to"] if c in man.columns])
    out = out.merge(t, on="tournament_id", how="left")
    if bouts is None:
        bouts, _ = detect_format(man)
    bcols = bouts[["event_format", "team_match_id", "relay_idx", "bout_to"]]
    if "bout_id" in out.columns and out["bout_id"].notna().any():
        out = out.merge(bcols, left_on="bout_id", right_index=True, how="left")
    else:
        key = out["tournament_id"] + "|" + out["fotl_name"].astype(str) + "|" + out["fotr_name"].astype(str)
        out = out.merge(bcols, left_on=key, right_index=True, how="left")
    return out


def _fencer_rows(man: pd.DataFrame, name: str) -> pd.DataFrame:
    m = man[(man["fotl_name"] == name) | (man["fotr_name"] == name)].copy()
    m["side"] = np.where(m["fotl_name"] == name, "left", "right")
    weapon = m.get("weapon", pd.Series(None, index=m.index)).astype(str).str.lower()
    double = m["touch"].eq("double") & weapon.isin(("epee", "épée", "e", "espada"))
    single = m["touch"].isin(("left", "right"))
    m["scored"] = ((m["touch"] == m["side"]) | double).astype("Int64").where(single | double)
    m["received"] = (((m["touch"] != m["side"]) & single) | double).astype("Int64").where(single | double)
    return m


def bout_results(man: pd.DataFrame) -> pd.DataFrame:
    """Resultado final sólo cuando lo permite la evidencia de formato y cierre del asalto."""
    b, _ = _confirmed_formats(man)
    b["winner"] = np.where(b.winner_side.eq("left"), b["fotl_name"], np.where(b.winner_side.eq("right"), b["fotr_name"], None))
    b["loser"] = np.where(b.winner_side.eq("left"), b["fotr_name"], np.where(b.winner_side.eq("right"), b["fotl_name"], None))
    return b


def _fencer_summary(m: pd.DataFrame, by: str, man: pd.DataFrame, name: str) -> pd.DataFrame:
    if m.empty:
        return pd.DataFrame()
    res = bout_results(man[man["tournament_id"].isin(m["tournament_id"].unique())])
    res = res[(res["fotl_name"] == name) | (res["fotr_name"] == name)]
    m = m.copy()
    m["bout_format"] = m.bout_id.map(res.bout_format).fillna("unknown")
    groups = [by] if by == "bout_format" else [by, "bout_format"]
    if by != "bout_format":
        res = res.drop(columns=[by], errors="ignore").merge(m.drop_duplicates("bout_id")[["bout_id", by]], left_index=True, right_on="bout_id", how="left")
    g = m.groupby(groups, dropna=False).agg(n_clips=("clip_id", "size"), n_bouts=("bout_id", "nunique"),
                                        touches_scored=("scored", "sum"), touches_received=("received", "sum"),
                                        n_tournaments=("tournament_id", "nunique"))
    w = res.groupby(groups, dropna=False).agg(bouts_won=("winner", lambda s: int((s == name).sum())),
                                          bouts_decided=("winner", lambda s: int(s.notna().sum())))
    g = g.join(w)
    g["touch_ratio"] = (g["touches_scored"] / (g["touches_scored"] + g["touches_received"]).replace(0, np.nan)).round(3)
    g["win_rate"] = (g["bouts_won"] / g["bouts_decided"].replace(0, np.nan)).round(3)
    return g.sort_values("n_clips", ascending=False)


def fencer_by_tournament_type(man: pd.DataFrame, name: str) -> pd.DataFrame:
    """Clips/asaltos/toques/victorias del esgrimista por tipo de competicion (requiere manifiesto anotado)."""
    return _fencer_summary(_fencer_rows(man, name), "comp_type", man, name)


def fencer_by_country(man: pd.DataFrame, name: str) -> pd.DataFrame:
    """Idem por pais de la sede."""
    return _fencer_summary(_fencer_rows(man, name), "country", man, name)


def format_split(man: pd.DataFrame, name: str) -> pd.DataFrame:
    """Idem por formato (poule / direct_elimination / team)."""
    return _fencer_summary(_fencer_rows(man, name), "event_format", man, name)


def load_nationalities(path: Path | None = None) -> dict[str, str]:
    path = path or HERE / "data" / "fencer_nationality_seed.csv"
    if not Path(path).exists():
        return {}
    s = pd.read_csv(path)
    return dict(zip(s["fencer"], s["country_code"]))


def home_advantage(man: pd.DataFrame, tournaments: pd.DataFrame | Path | str, nationality: dict | pd.DataFrame | None = None,
                   min_bouts: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ventaja de campo: tasa de victoria de cada esgrimista en asaltos en su pais vs fuera.

    nationality: dict {nombre: ISO3} o DataFrame con columnas fencer,country_code. Si None se usa la semilla local
    (fencer_nationality_seed.csv, ~90 floretistas). Devuelve (tabla por esgrimista, resumen agregado)."""
    t = tournaments if isinstance(tournaments, pd.DataFrame) else pd.read_csv(tournaments)
    tcountry = dict(zip(t["tournament_id"], t["country_code"]))
    if nationality is None:
        nationality = load_nationalities()
    elif isinstance(nationality, pd.DataFrame):
        nationality = dict(zip(nationality["fencer"], nationality["country_code"]))
    res = bout_results(man)
    res = res[res["winner"].notna()]
    res["venue"] = res["tournament_id"].map(tcountry)
    rows = []
    for side, other in (("fotl_name", "fotr_name"), ("fotr_name", "fotl_name")):
        r = res[[side, other, "winner", "venue", "tournament_id"]].rename(columns={side: "fencer", other: "opponent"})
        r["won"] = (r["winner"] == r["fencer"]).astype(int)
        rows.append(r)
    r = pd.concat(rows, ignore_index=True)
    r["nat"] = r["fencer"].map(nationality)
    r["opp_nat"] = r["opponent"].map(nationality)
    r = r[r["nat"].notna()]
    r["home"] = r["nat"] == r["venue"]
    # excluir asaltos entre dos tiradores del mismo pais en casa (ambos "en casa")
    r = r[~(r["home"] & (r["opp_nat"] == r["nat"]))]
    per = r.groupby(["fencer", "nat", "home"]).agg(n=("won", "size"), wins=("won", "sum")).reset_index()
    per = per.pivot_table(index=["fencer", "nat"], columns="home", values=["n", "wins"], fill_value=0)
    per.columns = [f"{a}_{'home' if b else 'away'}" for a, b in per.columns]
    for c in ("n_home", "n_away", "wins_home", "wins_away"):
        if c not in per.columns:
            per[c] = 0
    per["win_rate_home"] = (per["wins_home"] / per["n_home"].replace(0, np.nan)).round(3)
    per["win_rate_away"] = (per["wins_away"] / per["n_away"].replace(0, np.nan)).round(3)
    per["diff"] = (per["win_rate_home"] - per["win_rate_away"]).round(3)
    per = per.reset_index().sort_values("n_home", ascending=False)
    both = per[(per["n_home"] >= min_bouts) & (per["n_away"] >= min_bouts)]
    summary = pd.DataFrame([
        dict(scope="all fencers with nationality", n_fencers=len(per), bouts_home=int(per["n_home"].sum()), bouts_away=int(per["n_away"].sum()),
             win_rate_home=round(per["wins_home"].sum() / max(per["n_home"].sum(), 1), 3),
             win_rate_away=round(per["wins_away"].sum() / max(per["n_away"].sum(), 1), 3)),
        dict(scope=f"fencers with >= {min_bouts} bouts home and away", n_fencers=len(both), bouts_home=int(both["n_home"].sum()),
             bouts_away=int(both["n_away"].sum()),
             win_rate_home=round(both["wins_home"].sum() / max(both["n_home"].sum(), 1), 3),
             win_rate_away=round(both["wins_away"].sum() / max(both["n_away"].sum(), 1), 3),
             mean_paired_diff=round(both["diff"].mean(), 3) if len(both) else np.nan),
    ])
    return per, summary


# ----------------------------------------------------------------------------------------------------------------------
# 4. Figuras
# ----------------------------------------------------------------------------------------------------------------------
def make_figures(tour: pd.DataFrame, df: pd.DataFrame, outdir: Path = HERE) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    t = tour[tour["lat"].notna()].copy()
    # --- mapa scatter por sede
    venues = t.groupby(["city", "country_code", "lat", "lon"]).agg(n_all=("n_clips_all", "sum"), n_foil=("n_clips_foil", "sum"),
                                                                 n_epee=("n_clips_epee", "sum"), n_sabre=("n_clips_sabre", "sum"),
                                                                 n_events=("tournament_id", "size")).reset_index()
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_facecolor("#eef3f8")
    ax.axhline(0, color="#c0c8d0", lw=0.8)
    for lon0 in range(-180, 181, 60):
        ax.axvline(lon0, color="#d5dbe2", lw=0.5)
    for lat0 in range(-60, 91, 30):
        ax.axhline(lat0, color="#d5dbe2", lw=0.5)
    s_all = ax.scatter(venues["lon"], venues["lat"], s=venues["n_all"] / 12, c="#9bb0c4", alpha=0.55, edgecolor="k", lw=0.4, label="todas las armas")
    s_f = ax.scatter(venues["lon"], venues["lat"], s=venues["n_foil"] / 12 + 1, c="#d9480f", alpha=0.85, edgecolor="k", lw=0.4, label="florete")
    for _, r in venues.iterrows():
        ax.annotate(f"{r.city} ({int(r.n_events)})", (r.lon, r.lat), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.set_xlim(-140, 160)
    ax.set_ylim(-10, 72)
    ax.set_xlabel("lon")
    ax.set_ylabel("lat")
    ax.set_title("Sedes: clips por ciudad (area ~ clips; gris = 3 armas, naranja = florete; (n) = torneos)")
    ax.legend(loc="lower left")
    p = outdir / "fig_map_venues.png"
    fig.tight_layout()
    fig.savefig(p, dpi=130)
    plt.close(fig)
    paths.append(p)

    # --- barras por tipo y temporada (apiladas por arma)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    cols = ["n_clips_foil", "n_clips_epee", "n_clips_sabre"]
    colors = ["#d9480f", "#1c7ed6", "#2b8a3e"]
    bt = t.groupby("comp_type_es")[cols].sum().sort_values("n_clips_foil", ascending=False)
    bt.plot.bar(stacked=True, ax=axes[0], color=colors, edgecolor="k", lw=0.3)
    axes[0].set_title("Clips por tipo de competicion")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend(["florete", "espada", "sable"])
    bs = t.groupby("season")[cols].sum().sort_index()
    bs.plot.bar(stacked=True, ax=axes[1], color=colors, edgecolor="k", lw=0.3)
    axes[1].set_title("Clips por temporada FIE (oct-jul)")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].legend(["florete", "espada", "sable"])
    for ax in axes:
        ax.set_ylabel("clips")
    p = outdir / "fig_bars_type_season.png"
    fig.tight_layout()
    fig.savefig(p, dpi=130)
    plt.close(fig)
    paths.append(p)
    return paths


# ----------------------------------------------------------------------------------------------------------------------
# 5. main
# ----------------------------------------------------------------------------------------------------------------------
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    df = load_json()
    man = load_manifest()
    tour = build_tournaments(df=df, man=man)
    tour.to_csv(TOURNAMENTS_CSV, index=False, encoding="utf-8")
    print(f"tournaments.csv: {len(tour)} filas; sin fila estatica: {(~tour['in_static_table']).sum()}; sin datos: {(~tour['in_json']).sum()}")
    print("armas no coincidentes:", tour.loc[~tour["weapons_match"], ["tournament_id", "weapons", "weapons_in_data"]].to_dict("records"))

    stats = {}
    # formato en las 3 armas (JSON)
    all_bouts = []
    all_matches = []
    for w in ("foil", "epee", "sabre"):
        b, tm = detect_format(df[df["weapon"] == w])
        b["weapon"] = w
        all_bouts.append(b)
        if len(tm):
            all_matches.append(tm)
        cnt = b["event_format"].fillna("unknown").value_counts().to_dict()
        clips = b.groupby(b["event_format"].fillna("unknown"))["n_clips"].sum().to_dict()
        stats[w] = dict(bouts=int(len(b)), bouts_by_format=cnt, clips_by_format={k: int(v) for k, v in clips.items()},
                        team_matches_plausible=int(tm["plausible"].sum()) if len(tm) else 0,
                        team_candidates_ambiguous=int((~tm["plausible"]).sum()) if len(tm) else 0,
                        max_score=int(b["max_score"].max()),
                        poule_examples=b[b["event_format"] == "poule"].index[:5].tolist(),
                        poule_by_tournament=b[b["event_format"] == "poule"]["tournament_id"].value_counts().to_dict())
        print(w, stats[w])
    bouts_all = pd.concat(all_bouts)
    bouts_all.to_csv(HERE / "bouts_format_all_weapons.csv", encoding="utf-8")
    matches = pd.concat(all_matches, ignore_index=True) if all_matches else pd.DataFrame()
    matches.to_csv(HERE / "team_matches.csv", index=False, encoding="utf-8")

    # manifiesto florete anotado
    fb, ftm = detect_format(man)
    fb.to_csv(HERE / "bouts_format_foil.csv", encoding="utf-8")
    ann = annotate(man, tour, bouts=fb)
    ann.to_csv(HERE / "manifest_foil_annotated.csv", index=False, encoding="utf-8")
    stats["foil_manifest"] = dict(clips=int(len(ann)), clips_with_tournament=int(ann["tournament_name"].notna().sum()),
                                  clips_by_format=ann["event_format"].fillna("unknown").value_counts().to_dict(),
                                  bouts_by_format=fb["event_format"].fillna("unknown").value_counts().to_dict(),
                                  clips_by_comp_type=ann["comp_type"].value_counts().to_dict(),
                                  clips_by_season=ann["season"].value_counts().sort_index().to_dict(),
                                  team_matches=int(len(ftm)))
    print("foil manifest:", stats["foil_manifest"])

    # ejemplos de utilidades
    ex = {}
    for name in ("Alice Volpi", "Lee Kiefer", "Tommaso Marini"):
        ex[name] = dict(by_type=fencer_by_tournament_type(ann, name).reset_index().to_dict("records"),
                        by_country=fencer_by_country(ann, name).reset_index().head(8).to_dict("records"),
                        by_format=format_split(ann, name).reset_index().to_dict("records"))
    per, summ = home_advantage(ann, tour)
    per.to_csv(HERE / "home_advantage_by_fencer.csv", index=False, encoding="utf-8")
    stats["home_advantage"] = summ.to_dict("records")
    stats["examples"] = ex
    print(summ.to_string())
    figs = make_figures(tour, df)
    print("figuras:", [p.name for p in figs])
    (HERE / "stats.json").write_text(json.dumps(stats, indent=1, default=str, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
