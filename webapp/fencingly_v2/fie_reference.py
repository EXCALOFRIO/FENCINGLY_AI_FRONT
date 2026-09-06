"""fie_reference.py - referencia FIE preincrustada (sin red) de identidad, nacionalidad, mano y ranking.

`data/fie_reference.json` es una instantanea *columnar* de lo que publicaba la API interna de fie.org (los mismos
endpoints de solo lectura que documenta `fie_client.py`) en las fechas que guarda su tabla `sources`. No es una
verificacion independiente de nada: se copia lo publicado y se etiqueta su origen. Pais, mano y fecha de nacimiento
son atributos estables; `rank`/`points` son una foto de una temporada y categoria concretas y viajan siempre con su
arma/categoria/temporada, nunca como "el ranking" a secas. La altura casi nunca la publica la FIE y queda vacia.

Sirve para que la web y los cuadernos resuelvan nombre -> ficha FIE sin pedir nada a fie.org: `fie_client.FIEClient`
la consulta antes de salir a la red (cache en disco -> referencia incrustada -> red). Si el JSON no esta, esta
corrupto o trae otro esquema, `load_reference()` devuelve una referencia vacia con el motivo y nadie falla.

Uso rapido:
    from fencingly_v2.fie_reference import load_reference
    ref = load_reference()
    ref.athlete(21717)                    # ficha incrustada (dict) o None
    ref.by_name('Lee Kiefer')             # None si no hay coincidencia unica
    ref.profile(21717)                    # dict con las claves de /api/fie/fencer/<id> + `_reference`
    ref.country('ITA')                    # {'ioc': 'ITA', 'iso2': 'IT', 'fie_name': 'Italy', ...}
    ref.coverage()                        # recuentos reales medidos sobre el fichero, sin estimar

Reconstruir la instantanea (necesita red y respeta el ritmo de FIEClient, min_delay >= 0.6 s):
    python -B -m fencingly_v2.fie_reference --build --season 2026
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .fie_client import API, GENDERS, HANDS, WEAPONS, age_from, gender_code, norm_name, weapon_code

SCHEMA = "fencingly.fie-reference.v1"
PHOTO_BASE = "https://static.fie.org/uploads/"
ENV_PATH = "FENCINGLY_FIE_REFERENCE"
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "fie_reference.json"
ATHLETE_FIELDS = ("id", "last", "first", "ioc", "gender", "birth_date", "hand", "height", "photo", "license",
                  "source", "detail_source")
COUNTRY_FIELDS = ("ioc", "iso2", "fie_name", "source")
RANKING_FIELDS = ("id", "rank", "points")
NOTE = ("Copia local de lo publicado por fie.org en las fechas de `sources`; no hay verificacion independiente. "
        "rank/points valen solo para el arma, categoria y temporada de su fuente.")


def reference_path(path: str | os.PathLike | None = None) -> Path:
    """Ruta del JSON: argumento explicito, variable FENCINGLY_FIE_REFERENCE o `data/fie_reference.json`."""
    if path:
        return Path(path)
    env = os.environ.get(ENV_PATH)
    return Path(env) if env else DEFAULT_PATH


def license_from(birth_date: str | None) -> str | None:
    """Licencia FIE habitual (ddmmyyyy + '000'); se guarda aparte solo cuando la publicada no sigue la regla."""
    if not isinstance(birth_date, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", birth_date[:10]):
        return None
    y, m, d = birth_date[:10].split("-")
    return f"{d}{m}{y}000"


def photo_url(photo: str | None) -> str | None:
    return PHOTO_BASE + photo if isinstance(photo, str) and photo else None


def _table(block: Any, fields: Iterable[str], name: str) -> list[dict]:
    """Bloque columnar {'fields': [...], 'rows': [[...]]} -> lista de dicts; ValueError si la forma no cuadra."""
    if not isinstance(block, dict):
        raise ValueError(f"{name}: bloque ausente")
    columns, rows = block.get("fields"), block.get("rows")
    if not isinstance(columns, list) or not all(isinstance(c, str) for c in columns):
        raise ValueError(f"{name}: cabecera invalida")
    missing = [c for c in fields if c not in columns]
    if missing:
        raise ValueError(f"{name}: faltan columnas {missing}")
    if not isinstance(rows, list):
        raise ValueError(f"{name}: filas invalidas")
    out = []
    for row in rows:
        if not isinstance(row, list) or len(row) != len(columns):
            raise ValueError(f"{name}: fila de longitud {len(row) if isinstance(row, list) else '?'} != {len(columns)}")
        out.append(dict(zip(columns, row)))
    return out


class FIEReference:
    """Instantanea FIE incrustada. `available` es False (con `reason`) cuando no hay datos utilizables."""

    def __init__(self, payload: Any = None, *, path: str | os.PathLike | None = None, reason: str | None = None):
        self.path = Path(path) if path else None
        self.reason = reason
        self.available = False
        self.schema: str | None = None
        self.created_utc: str | None = None
        self.season: int | None = None
        self.note: str | None = None
        self.sources: dict[str, dict] = {}
        self.countries: dict[str, dict] = {}
        self._iso2: dict[str, dict] = {}
        self._rows: dict[int, dict] = {}
        self._ranking: dict[int, list[dict]] = {}
        self._keys: dict[str, list[int]] = {}
        self._athlete_keys: dict[int, list[str]] = {}
        if payload is None:
            self.reason = reason or "missing_payload"
            return
        try:
            self._load(payload)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:  # noqa: BLE001 (JSON externo)
            self.__init__(None, path=path, reason=f"invalid_payload: {exc}")

    # ------------------------------------------------------------------ carga
    def _load(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            raise ValueError("el documento no es un objeto JSON")
        self.schema = payload.get("schema")
        if self.schema != SCHEMA:
            raise ValueError(f"esquema {self.schema!r} != {SCHEMA!r}")
        self.created_utc, self.note = payload.get("created_utc"), payload.get("note")
        self.season = payload.get("season") if isinstance(payload.get("season"), int) else None
        self.sources = {k: v for k, v in (payload.get("sources") or {}).items() if isinstance(v, dict)}
        for row in _table(payload.get("countries"), COUNTRY_FIELDS, "countries"):
            if isinstance(row.get("ioc"), str):
                self.countries[row["ioc"]] = row
                if isinstance(row.get("iso2"), str):
                    self._iso2.setdefault(row["iso2"], row)
        for row in _table(payload.get("athletes"), ATHLETE_FIELDS, "athletes"):
            identity = row.get("id")
            if not isinstance(identity, int) or isinstance(identity, bool) or identity <= 0:
                raise ValueError(f"athletes: id invalido {identity!r}")
            self._rows[identity] = row
            key = norm_name(f"{row.get('last') or ''} {row.get('first') or ''}")
            self._keys.setdefault(key, []).append(identity)
            self._athlete_keys.setdefault(identity, []).append(key)
        block = payload.get("ranking") or {}
        for key, rows in (block.get("by_source") or {}).items():
            for row in _table({"fields": block.get("fields"), "rows": rows}, RANKING_FIELDS, f"ranking[{key}]"):
                if row["id"] in self._rows:
                    self._ranking.setdefault(row["id"], []).append({**row, "source": key})
        for key, ids in (payload.get("aliases") or {}).items():
            for identity in ids if isinstance(ids, list) else []:
                if identity in self._rows and identity not in self._keys.setdefault(key, []):
                    self._keys[key].append(identity)
                    self._athlete_keys.setdefault(identity, []).append(key)
        self._keys.pop("", None)
        self.available = bool(self._rows)
        self.reason = None if self.available else "empty_reference"

    # ------------------------------------------------------------------ consulta
    def _scope(self, source_key: str) -> dict:
        """Arma/categoria/temporada declaradas por una fuente de ranking (nunca inferidas de otra cosa)."""
        params = (self.sources.get(source_key) or {}).get("request_params") or {}
        return {"weapon": params.get("weapon"), "category": params.get("category"), "season": params.get("season")}

    def athlete(self, fie_id: Any) -> dict | None:
        """Ficha incrustada por id FIE: identidad, pais (CIO e ISO2), mano, nacimiento, ranking y procedencia."""
        try:
            identity = int(fie_id)
        except (TypeError, ValueError):
            return None
        row = self._rows.get(identity)
        if row is None:
            return None
        country = self.countries.get(row.get("ioc")) or {}
        detail = row.get("detail_source")
        ranking = [{"weapon": s["weapon"], "weapon_label": WEAPONS.get(s["weapon"] or ""), "category": s["category"],
                    "season": s["season"], "rank": r.get("rank"), "points": r.get("points"), "source": r["source"],
                    "kind": "published_season_snapshot"}
                   for r in self._ranking.get(identity, []) for s in (self._scope(r["source"]),)]
        return {
            "fie_id": identity, "name": f"{row.get('last') or ''} {row.get('first') or ''}".strip(),
            "first_name": row.get("first"), "last_name": row.get("last"),
            "name_key": norm_name(f"{row.get('last') or ''} {row.get('first') or ''}"),
            "name_keys": sorted(set(self._athlete_keys.get(identity, ()))),
            "country_ioc": row.get("ioc"), "country_iso2": country.get("iso2"), "country_name": country.get("fie_name"),
            "gender": row.get("gender"), "hand": row.get("hand"), "hand_label": HANDS.get(row.get("hand") or ""),
            "birth_date": row.get("birth_date"), "age": age_from(row.get("birth_date")), "height": row.get("height"),
            "photo_url": photo_url(row.get("photo")), "license_number": row.get("license") or license_from(row.get("birth_date")),
            "ranking": sorted(ranking, key=lambda r: (r["weapon"] or "", r["category"] or "")),
            "provenance": {"identity": row.get("source"), "country": row.get("source"), "gender": row.get("source"),
                           "birth_date": row.get("source"), "photo_url": row.get("source"),
                           "license_number": row.get("source") if row.get("license") else "derived_from_birth_date",
                           "hand": detail if row.get("hand") else None, "height": detail if row.get("height") else None,
                           "ranking": sorted({r["source"] for r in ranking})},
            "independently_verified_here": False,
        }

    def candidates(self, name: str, gender: str | None = None, weapon: str | None = None) -> list[dict]:
        """Fichas cuyo nombre normalizado (`fie_client.norm_name`) coincide, filtradas por genero/arma si se piden."""
        g, w = gender_code(gender), weapon_code(weapon)
        out = []
        for identity in self._keys.get(norm_name(name), ()):
            record = self.athlete(identity)
            if record is None or (g is not None and (g not in GENDERS or record["gender"] != g)):
                continue
            if w is not None and (w not in WEAPONS or not any(r["weapon"] == w for r in record["ranking"])):
                continue
            out.append(record)
        return out

    def by_name(self, name: str, gender: str | None = None, weapon: str | None = None) -> dict | None:
        """Ficha unica para ese nombre; None si no hay ninguna o si hay homonimos (nunca se elige el primero)."""
        found = self.candidates(name, gender, weapon)
        return found[0] if len({r["fie_id"] for r in found}) == 1 else None

    def country(self, code: Any) -> dict | None:
        """Fila de paises por codigo CIO (ITA) o ISO2 (IT), tal como los publica fie.org."""
        key = str(code).strip().upper() if isinstance(code, str) and code.strip() else None
        return self.countries.get(key) or self._iso2.get(key) if key else None

    def profile(self, fie_id: Any, weapon: str | None = None) -> dict | None:
        """Ficha con las claves de /api/fie/fencer/<id> (subconjunto publicado) mas `_reference` con la procedencia.

        `weapon`/`rank`/`points`/`category`/`season` solo se rellenan cuando la seleccion es inequivoca: un arma
        pedida que casa con una unica fila, o una unica fila de ranking. Con varias armas se dejan vacios."""
        record = self.athlete(fie_id)
        if record is None:
            return None
        w = weapon_code(weapon)
        rows = [r for r in record["ranking"] if w is None or r["weapon"] == w]
        row = rows[0] if len(rows) == 1 else None
        source = self.sources.get(record["provenance"]["identity"]) or {}
        return {
            "id": record["fie_id"], "name": record["name"], "firstName": record["first_name"], "lastName": record["last_name"],
            "country": record["country_name"], "countryCode": record["country_ioc"], "flag": record["country_iso2"],
            "gender": record["gender"], "hand": record["hand"], "date": record["birth_date"], "age": record["age"],
            "height": record["height"], "licenseNumber": record["license_number"], "image": record["photo_url"],
            "weapon": row["weapon"] if row else None, "category": row["category"] if row else None,
            "season": row["season"] if row else None, "rank": row["rank"] if row else None,
            "points": row["points"] if row else None,
            "ranking": [{k: r[k] for k in ("weapon", "category", "season", "rank", "points", "kind")} for r in record["ranking"]],
            "_reference": {"schema": self.schema, "created_utc": self.created_utc, "path": str(self.path) if self.path else None,
                           "source_url": source.get("source_url"), "source_kind": source.get("kind"),
                           "fetched_at": source.get("fetched_at"), "provenance": record["provenance"],
                           "independently_verified_here": False, "note": NOTE},
        }

    def response_metadata(self, fie_id: Any) -> dict:
        """Procedencia con la forma de `FIEClient.last_response_metadata`, marcada como lectura de la copia local."""
        record = self.athlete(fie_id) or {}
        source = self.sources.get((record.get("provenance") or {}).get("identity")) or {}
        return {"source_url": source.get("source_url"), "request_params": source.get("request_params") or {},
                "cache_file": None, "sha256": source.get("sha256"), "cache_hit": False,
                "fetched_at": source.get("fetched_at"), "cache_mtime": None,
                "read_at": datetime.now(timezone.utc).isoformat(),
                "metadata_status": "embedded_reference", "timestamp_basis": source.get("timestamp_basis") or "recorded_http_fetch",
                "reference_schema": self.schema, "reference_created_utc": self.created_utc,
                "reference_path": str(self.path) if self.path else None, "note": NOTE}

    def coverage(self) -> dict:
        """Recuentos medidos sobre el fichero cargado (no estimaciones)."""
        rows = list(self._rows.values())
        return {"available": self.available, "reason": self.reason, "schema": self.schema, "created_utc": self.created_utc,
                "season": self.season, "path": str(self.path) if self.path else None,
                "athletes": len(rows), "countries": len(self.countries), "name_keys": len(self._keys),
                "sources": len(self.sources), "ranked_athletes": len(self._ranking),
                "ranking_rows": sum(len(v) for v in self._ranking.values()),
                "with_country": sum(1 for r in rows if r.get("ioc")), "with_hand": sum(1 for r in rows if r.get("hand")),
                "with_birth_date": sum(1 for r in rows if r.get("birth_date")),
                "with_height": sum(1 for r in rows if r.get("height")), "with_photo": sum(1 for r in rows if r.get("photo")),
                "ambiguous_name_keys": sum(1 for ids in self._keys.values() if len(set(ids)) > 1),
                "independently_verified_here": False}


_CACHE: dict[tuple, FIEReference] = {}


def load_reference(path: str | os.PathLike | None = None, *, reload: bool = False) -> FIEReference:
    """Carga (y memoriza por ruta/mtime/tamano) la referencia incrustada. Nunca lanza: sin fichero -> `available` False."""
    target = reference_path(path)
    try:
        stat = target.stat()
        key = (str(target), stat.st_mtime_ns, stat.st_size)
    except OSError as exc:
        return FIEReference(None, path=target, reason=f"missing_file: {exc.__class__.__name__}")
    if not reload and key in _CACHE:
        return _CACHE[key]
    try:
        with target.open(encoding="utf-8") as stream:
            payload = json.load(stream)
    except (OSError, ValueError) as exc:
        return FIEReference(None, path=target, reason=f"unreadable: {exc.__class__.__name__}")
    reference = FIEReference(payload, path=target)
    _CACHE.clear()
    _CACHE[key] = reference
    return reference


# ---------------------------------------------------------------------- construccion (necesita red)

def _source_entry(kind: str, metadata: dict | None, extra: dict | None = None) -> dict:
    """Fila de `sources` a partir de `FIEClient.last_response_metadata`: sin inventar fechas si la cache es antigua."""
    meta = dict(metadata or {})
    return {"kind": kind, "source_url": meta.get("source_url"), "request_params": meta.get("request_params") or {},
            "fetched_at": meta.get("fetched_at"), "http_date": meta.get("http_date"), "sha256": meta.get("sha256"),
            "metadata_status": meta.get("metadata_status"), "timestamp_basis": meta.get("timestamp_basis"),
            **(extra or {})}


def _pages(client, path: str, params: dict, page_size: int, refresh: bool) -> tuple[list[dict], list[dict]]:
    """Recorre todas las paginas de un listado FIE y devuelve (filas, metadatos por pagina)."""
    rows: list[dict] = []
    metadata: list[dict] = []
    page = 1
    while True:
        data = client.get_json(path, {**params, "page": page, "pageSize": page_size}, use_cache=not refresh)
        items = data.get("items", []) if isinstance(data, dict) else list(data)
        metadata.append(dict(client.last_response_metadata or {}))
        rows.extend(item for item in items if isinstance(item, dict))
        total = (data.get("totalFound") or 0) if isinstance(data, dict) else 0
        if not items or page * page_size >= total:
            return rows, metadata
        page += 1


def build_reference(client=None, *, out_path: str | os.PathLike | None = None, season: int = 2026,
                    weapons: Iterable[str] = ("F", "E", "S"), categories: Iterable[str] = ("S", "J", "C"),
                    census: Iterable[tuple[str, str]] = (("F", "F"), ("F", "M")), attributes_csv: str | os.PathLike | None = None,
                    max_profiles: int = 0, page_size: int = 1000, verbose: bool = False) -> dict:
    """Reconstruye `data/fie_reference.json` desde la API publica de fie.org (necesita red; respeta el ritmo del cliente).

    Estrategia por peticiones, de barata a cara: (1) rankings en bloque `/fencers/ranking` por arma/categoria/genero,
    (2) censo `/fencers-all` por arma/genero (identidad, pais, nacimiento, foto), (3) solo para los nombres de
    `fie_attributes.csv` que sigan sin mano o sin altura, fichas `/fencer/<id>` hasta `max_profiles`."""
    from .fie_client import FIEClient  # import diferido: fie_client importa este modulo de forma perezosa

    client = client or FIEClient(min_delay=0.65, cache_ttl_days=3650, use_reference=False)
    sources: dict[str, dict] = {}
    stable: dict[int, dict] = {}      # id -> fila del censo/ranking con la identidad
    detail: dict[int, dict] = {}      # id -> mano/altura y su fuente
    ranking: dict[str, list[list]] = {}
    countries: dict[str, dict] = {}
    log = print if verbose else (lambda *a, **k: None)

    def note_country(row: dict, key: str) -> None:
        ioc, iso2, name = row.get("countryCode"), row.get("flag"), row.get("country")
        if isinstance(ioc, str) and ioc:
            countries.setdefault(ioc, {"ioc": ioc, "iso2": iso2 if isinstance(iso2, str) else None,
                                       "fie_name": name if isinstance(name, str) else None, "source": key})

    for weapon in weapons:
        for category in categories:
            for gender in ("F", "M"):
                key = f"r:{weapon}:{category}:{gender}"
                params = {"weapon": weapon, "gender": gender, "category": category, "season": int(season), "type": "I"}
                rows, metadata = _pages(client, "/fencers/ranking", params, page_size, False)
                sources[key] = _source_entry("fie_ranking", metadata[0] if metadata else None,
                                             {"pages": len(metadata), "rows": len(rows),
                                              "request_params": {**params, "pageSize": page_size}})
                ranking[key] = []
                for row in rows:
                    identity = row.get("id")
                    if not isinstance(identity, int) or isinstance(identity, bool) or identity <= 0:
                        continue
                    note_country(row, key)
                    stable.setdefault(identity, {**row, "_source": key})
                    if row.get("hand") or row.get("height"):
                        detail.setdefault(identity, {"hand": row.get("hand"), "height": row.get("height"), "_source": key})
                    ranking[key].append([identity, row.get("rank"), row.get("points")])
                log(f"[ranking] {key}: {len(rows)} filas, {len(metadata)} peticion(es)")

    for weapon, gender in census:
        key = f"a:{weapon}:{gender}"
        params = {"weapon": weapon, "gender": gender}
        rows, metadata = _pages(client, "/fencers-all", params, page_size, False)
        sources[key] = _source_entry("fie_fencers_all", metadata[0] if metadata else None,
                                     {"pages": len(metadata), "rows": len(rows), "request_params": {**params, "pageSize": page_size}})
        for row in rows:
            identity = row.get("id")
            if not isinstance(identity, int) or isinstance(identity, bool) or identity <= 0:
                continue
            note_country(row, key)
            stable[identity] = {**row, "_source": key}          # el censo manda: trae licencia y foto
        log(f"[censo] {key}: {len(rows)} filas, {len(metadata)} peticion(es)")

    dataset: list[tuple[str, int]] = []
    csv_path = Path(attributes_csv) if attributes_csv else DEFAULT_PATH.parent / "fie_attributes.csv"
    dataset_names = 0
    if csv_path.is_file():
        import csv as _csv
        with csv_path.open(encoding="utf-8", newline="") as stream:
            for row in _csv.DictReader(stream):
                dataset_names += 1
                try:
                    dataset.append((row.get("dataset_name") or "", int(float(row.get("fie_id") or ""))))
                except ValueError:
                    continue
    # Fichas individuales solo para los nombres del conjunto de datos que el bloque no cubre o deja sin mano/altura.
    wanted = [i for _, i in dataset if i not in stable]
    wanted += [i for _, i in dataset if i in stable and not (detail.get(i, {}).get("hand") and detail.get(i, {}).get("height"))]
    profiles = 0
    for identity in list(dict.fromkeys(wanted))[:max(0, int(max_profiles))]:
        try:
            data = client.get_json(f"/fencer/{identity}")
        except Exception as exc:  # noqa: BLE001 (sin red, proxy, 404)
            log(f"[perfil] {identity}: {exc!r}")
            continue
        if not isinstance(data, dict) or data.get("id") != identity:
            continue
        key = f"p:{identity}"
        sources[key] = _source_entry("fie_fencer_profile", client.last_response_metadata)
        note_country(data, key)
        stable.setdefault(identity, {**data, "_source": key})
        current = detail.get(identity) or {}
        # mano y altura viajan juntas con una unica fuente: la ficha solo sustituye al ranking si no pierde ningun valor
        if (data.get("hand") or data.get("height")) and not (current.get("hand") and not data.get("hand")) \
                and not (current.get("height") and not data.get("height")):
            detail[identity] = {"hand": data.get("hand"), "height": data.get("height"), "_source": key}
        profiles += 1
    log(f"[perfiles] {profiles} fichas individuales")

    aliases: dict[str, list[int]] = {}
    for name, identity in dataset:
        key = norm_name(name)
        if key and identity in stable and key != norm_name(stable[identity].get("name") or ""):
            aliases.setdefault(key, []).append(identity)

    athletes = []
    for identity in sorted(stable):
        row, extra = stable[identity], detail.get(identity, {})
        height = extra.get("height")
        try:
            height = float(height) if height is not None and 140 <= float(height) <= 215 else None
        except (TypeError, ValueError):
            height = None
        published = row.get("licenseNumber")
        image = row.get("image") if isinstance(row.get("image"), str) else None
        athletes.append([identity, row.get("lastName"), row.get("firstName"), row.get("countryCode"), row.get("gender"),
                         row.get("date"), extra.get("hand"), height,
                         image[len(PHOTO_BASE):] if image and image.startswith(PHOTO_BASE) else image,
                         published if published and published != license_from(row.get("date")) else None,
                         row["_source"], extra.get("_source")])
    payload = {
        "schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(), "season": int(season),
        "note": NOTE, "photo_base": PHOTO_BASE,
        "license_rule": "license = ddmmyyyy+'000' derivada de birth_date salvo que la columna traiga la publicada",
        "layout": "tablas columnares {fields, rows}; `source`/`detail_source`/`by_source` apuntan a `sources`",
        "api_base": API,
        "countries": {"fields": list(COUNTRY_FIELDS), "rows": [[c["ioc"], c["iso2"], c["fie_name"], c["source"]]
                                                               for c in sorted(countries.values(), key=lambda c: c["ioc"])]},
        "athletes": {"fields": list(ATHLETE_FIELDS), "rows": athletes},
        "ranking": {"fields": list(RANKING_FIELDS), "by_source": {k: v for k, v in ranking.items() if v}},
        "aliases": {k: sorted(set(v)) for k, v in sorted(aliases.items())},
        "sources": sources,
        "coverage": {"athletes": len(athletes), "countries": len(countries), "aliases": len(aliases),
                     "ranking_rows": sum(len(v) for v in ranking.values()), "profiles": profiles,
                     "dataset_names": dataset_names, "requests": getattr(client, "n_requests", None),
                     "independently_verified_here": False},
    }
    target = Path(out_path) if out_path else DEFAULT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    # Compacto (las tablas son grandes) pero con una clave de primer nivel por linea, para poder leer la cabecera.
    body = ",\n".join(f"{json.dumps(k, ensure_ascii=False)}:{json.dumps(v, ensure_ascii=False, allow_nan=False, separators=(',', ':'))}"
                      for k, v in payload.items())
    target.write_text("{\n" + body + "\n}\n", encoding="utf-8", newline="\n")
    log(f"[salida] {target} ({target.stat().st_size} bytes)")
    return payload


def main(argv=None) -> int:  # pragma: no cover - utilidad de linea de ordenes
    import argparse
    parser = argparse.ArgumentParser(description="Referencia FIE incrustada: informe de cobertura o reconstruccion con red")
    parser.add_argument("--build", action="store_true", help="reconstruir data/fie_reference.json desde fie.org")
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--max-profiles", type=int, default=0, help="fichas /fencer/<id> para nombres sin mano/altura")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    if args.build:
        build_reference(out_path=args.out, season=args.season, max_profiles=args.max_profiles, verbose=True)
    print(json.dumps(load_reference(args.out, reload=True).coverage(), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
