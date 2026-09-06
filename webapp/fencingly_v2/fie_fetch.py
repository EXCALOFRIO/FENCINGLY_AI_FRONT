"""fie_fetch.py -- descarga (con cache) los rankings FIE senior de florete 2018-2025 F/M y casa los nombres del manifiesto.

Salidas (en este directorio):
  fie_ranking_foil_2018_2025.csv  : todas las filas de ranking (una por tirador x temporada x genero)
  fie_people.csv                  : una fila por id FIE (mano, nacimiento, altura consolidadas entre temporadas)
  fie_attributes.csv              : una fila por nombre del manifiesto (fie_id, gender, hand, date, age, height, country, match_type)
  fie_coverage.json               : cobertura (n tiradores, con mano, con edad, con altura...)
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("FENCINGLY_WORK", "work"))
from .fie_client import FIEClient, match_names, norm_name, age_from  # noqa: E402

MANIFEST = WORK / "manifest_foil.csv"
CACHE = WORK / "fie_cache"
SEASONS = list(range(2018, 2026))
REF_DATE = None  # edad a fecha de hoy


def consolidate_people(rk: pd.DataFrame) -> pd.DataFrame:
    """Una fila por id FIE: mano (moda), nacimiento (primera no nula), altura (mediana de valores plausibles 140-215)."""
    rows = []
    for fid, g in rk.groupby("id"):
        h = pd.to_numeric(g["height"], errors="coerce")
        h = h[(h >= 140) & (h <= 215)]
        hand = g["hand"].dropna()
        date = g["date"].dropna()
        rows.append(dict(fie_id=int(fid), fie_name=g["name"].iloc[-1], firstName=g["firstName"].iloc[-1], lastName=g["lastName"].iloc[-1],
                         countryCode=g["countryCode"].dropna().iloc[-1] if g["countryCode"].notna().any() else None,
                         gender=g["gender"].iloc[-1], hand=hand.mode().iloc[0] if len(hand) else None,
                         date=date.iloc[0] if len(date) else None, height=float(h.median()) if len(h) else None,
                         best_rank=int(pd.to_numeric(g["rank"], errors="coerce").min()) if g["rank"].notna().any() else None,
                         seasons=";".join(str(s) for s in sorted(set(g["season"]))), n_seasons=int(g["season"].nunique())))
    p = pd.DataFrame(rows)
    p["age"] = [age_from(d) for d in p["date"]]
    return p


def main(fetch_profiles: bool = True, max_find: int = 200):
    t0 = time.time()
    c = FIEClient(cache_dir=str(CACHE), min_delay=0.65, cache_ttl_days=3650)
    frames = []
    for season in SEASONS:
        for g in ("F", "M"):
            try:
                df = c.ranking(season, "F", g)
            except Exception as e:  # noqa: BLE001
                print(f"[warn] ranking {season} {g}: {e!r}")
                continue
            df["gender"] = g
            frames.append(df)
            print(f"ranking {season} {g}: {len(df)} filas  (req={c.n_requests}, {time.time() - t0:.0f}s)", flush=True)
    rk = pd.concat(frames, ignore_index=True)
    rk.to_csv(WORK / "fie_ranking_foil_2018_2025.csv", index=False)
    people = consolidate_people(rk)
    people.to_csv(WORK / "fie_people.csv", index=False)
    print(f"personas unicas: {len(people)}; mano {people.hand.notna().mean():.1%}; nacimiento {people.date.notna().mean():.1%}; altura {people.height.notna().mean():.1%}")

    # ---- casar nombres del manifiesto
    man = pd.read_csv(MANIFEST, low_memory=False)
    man = man[man.bout_id.notna()]
    names = sorted(set(man.fotl_name.dropna()) | set(man.fotr_name.dropna()))
    # genero segun manifiesto (moda de las filas con genero)
    gm = pd.concat([man[["fotl_name", "gender"]].rename(columns={"fotl_name": "n"}), man[["fotr_name", "gender"]].rename(columns={"fotr_name": "n"})])
    gm = gm.dropna()
    gmode = gm.groupby("n")["gender"].agg(lambda s: s.mode().iloc[0] if len(s) else None).to_dict()
    # ranking "persona" con las columnas que espera match_names
    rk_people = people.rename(columns={"fie_id": "id", "fie_name": "name"})
    rk_people["rank"] = rk_people["best_rank"]; rk_people["points"] = None
    # casar por genero cuando se conoce (evita homonimos), si no, contra todos
    out = []
    for gcode, sub in (("F", rk_people[rk_people.gender == "F"]), ("M", rk_people[rk_people.gender == "M"]), (None, rk_people)):
        nm = [n for n in names if (gmode.get(n) == {"F": "female", "M": "male"}.get(gcode) if gcode else n not in gmode)]
        if not nm:
            continue
        m = match_names(nm, sub, fuzzy=False)
        m["manifest_gender"] = [gmode.get(n) for n in nm]
        out.append(m)
    att = pd.concat(out, ignore_index=True)
    # ambiguos: 'lastname_only' con puntuacion 80 -> aceptar (unico apellido) pero marcar
    unmatched = att[att.fie_id.isna()].dataset_name.tolist()
    print(f"casados por ranking: {att.fie_id.notna().sum()}/{len(att)}; sin casar: {len(unmatched)}")
    # ---- segundo intento: buscador fencers-all (1-2 peticiones por nombre)
    found = {}
    for i, n in enumerate(unmatched[:max_find]):
        try:
            it = c.find_athlete(n, weapon="F")
        except Exception as e:  # noqa: BLE001
            print(f"[warn] find {n}: {e!r}"); it = None
        if it:
            found[n] = it
        if i % 20 == 0:
            print(f"  find_athlete {i}/{len(unmatched)} -> {len(found)} encontrados ({time.time() - t0:.0f}s)", flush=True)
    for n, it in found.items():
        i = att.index[att.dataset_name == n][0]
        att.loc[i, ["match_type", "score", "fie_id", "fie_name", "country", "date"]] = ["search", 90, it.get("id"), it.get("name"), it.get("countryCode"), it.get("date")]
        att.loc[i, "age"] = age_from(it.get("date"))
    att["fie_gender"] = att.fie_id.map(people.set_index("fie_id").gender)
    # ---- fichas individuales: completan mano/altura/genero para los casados sin ellas
    if fetch_profiles:
        need = att[att.fie_id.notna() & (att.hand.isna() | att.height.isna() | att.fie_gender.isna())]
        print(f"fichas a descargar: {len(need)}", flush=True)
        for j, (i, r) in enumerate(need.iterrows()):
            try:
                p = c.athlete_profile(int(r.fie_id))
            except Exception as e:  # noqa: BLE001
                print(f"[warn] profile {r.dataset_name}: {e!r}"); continue
            if pd.isna(r.hand) and p.get("hand"):
                att.loc[i, "hand"] = p["hand"]
            h = p.get("height")
            if pd.isna(r.height) and h and 140 <= float(h) <= 215:
                att.loc[i, "height"] = float(h)
            if pd.isna(r.date) and p.get("date"):
                att.loc[i, "date"] = p["date"]; att.loc[i, "age"] = age_from(p["date"])
            if pd.isna(att.loc[i, "fie_gender"]) and p.get("gender"):
                att.loc[i, "fie_gender"] = p["gender"]
            if pd.isna(att.loc[i, "country"]) and p.get("countryCode"):
                att.loc[i, "country"] = p["countryCode"]
            if j % 25 == 0:
                print(f"  fichas {j}/{len(need)} ({time.time() - t0:.0f}s, req={c.n_requests})", flush=True)
    att["gender"] = att["manifest_gender"].map({"female": "F", "male": "M"}).fillna(att["fie_gender"])
    att.to_csv(WORK / "fie_attributes.csv", index=False)
    cov = dict(n_manifest_fencers=len(names), matched=int(att.fie_id.notna().sum()),
               with_hand=int(att.hand.notna().sum()), with_birthdate=int(att.date.notna().sum()), with_height=int(att.height.notna().sum()),
               with_gender=int(att.gender.notna().sum()), gender_counts=att.gender.value_counts(dropna=False).to_dict(),
               match_types=att.match_type.value_counts(dropna=False).to_dict(), unmatched=sorted(att[att.fie_id.isna()].dataset_name.tolist()),
               n_requests=c.n_requests, elapsed_s=round(time.time() - t0, 1), fetched_at=time.strftime("%Y-%m-%d %H:%M"),
               ranking_rows=int(len(rk)), ranking_people=int(len(people)))
    (WORK / "fie_coverage.json").write_text(json.dumps(cov, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in cov.items() if k != "unmatched"}, ensure_ascii=False, default=str))
    print("sin casar:", cov["unmatched"][:40])


if __name__ == "__main__":
    main(fetch_profiles="--no-profiles" not in sys.argv)
