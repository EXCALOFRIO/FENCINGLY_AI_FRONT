"""fie_client.py - cliente Python (solo lectura) de la API interna JSON de fie.org (Nuxt 3, base /api/fie).

Endpoints descubiertos en los chunks JS de fie.org (samples/chunks/C-6_iQJK.js, "Fencers API"):
  GET /api/fie/fencers-all?name=<texto>&gender=F|M&weapon=F|E|S&category=S|J|C|V&country=USA&page=1&pageSize=20
  GET /api/fie/fencers/ranking?weapon=F&gender=F&category=S&season=2025&type=I&page=1&pageSize=20[&name=][&country=]
  GET /api/fie/fencer/<id>                         -> perfil (hand, date=nacimiento, height, country, rank, points, medals...)
  GET /api/fie/fencer/<id>/opponents | /results?category=S&season=2025 | /head-to-head/<oppId> | /ranking-breakdown
  GET /api/fie/fencer/<id>/latest-bouts | /recent-bouts | /news | /photos | /photo-albums
  GET /api/fie/competitions/seasons, /competitions/calendar/<year>, /competition/<year>/<compId>/results/ranking ...

Uso rapido:
    from fie_client import FIEClient, match_names
    c = FIEClient(cache_dir='.fie_cache', min_delay=0.6)
    c.search_athlete('Lee Kiefer')            # lista de dicts (id, name, country, date, age, ...)
    c.athlete_profile(21717)                  # dict con hand, date, height, ...
    df = c.ranking(2025, 'F', 'F')            # DataFrame ranking senior florete femenino temporada 2025 (todas las paginas)
    m = match_names(['Lee Kiefer'], df)       # DataFrame nombre_dataset -> id FIE, hand, date, age, ...

Ritmo: min_delay >= 0.5 s entre peticiones, cache en disco (JSON) y cabeceras de navegador. Solo GET publicos.
Orden de consulta sin `refresh`: cache en disco -> referencia incrustada (`fie_reference`, data/fie_reference.json)
-> red. Asi un arranque limpio (Colab) resuelve nombre/pais/mano/nacimiento sin pedir nada a fie.org; `refresh=True`
fuerza la lectura en vivo. Si el llamante inyecta su propia `session` controla el transporte y la referencia no se
interpone salvo que active `use_reference=True` a mano.
Colab: !pip -q install requests pandas rapidfuzz ; importar este fichero; NO hace falta truststore fuera del proxy corporativo.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import unicodedata
from datetime import date, datetime, timezone
from typing import Any, Iterable
from urllib.parse import urlsplit, urlunsplit

import requests

try:  # proxy corporativo con CA propia (Windows). Fuera de la empresa/Colab no hace falta.
    import truststore  # type: ignore
    truststore.inject_into_ssl()
except Exception:  # pragma: no cover
    pass

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None  # type: ignore

BASE = "https://fie.org"
API = BASE + "/api/fie"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
WEAPONS = {"F": "foil", "E": "epee", "S": "sabre"}
GENDERS = {"F": "female", "M": "male"}
HANDS = {"R": "right", "L": "left"}
_WEAPON_CODE = {"f": "F", "foil": "F", "fleuret": "F", "florete": "F", "e": "E", "epee": "E", "épée": "E", "espada": "E",
                "s": "S", "sabre": "S", "saber": "S", "sable": "S"}
_GENDER_CODE = {"f": "F", "female": "F", "women": "F", "w": "F", "m": "M", "male": "M", "men": "M"}


def weapon_code(w: str | None) -> str | None:
    """'foil'/'F' -> 'F'; 'epee' -> 'E'; 'sabre' -> 'S'."""
    return _WEAPON_CODE.get(str(w).strip().lower(), str(w).upper()) if w else None


def gender_code(g: str | None) -> str | None:
    """'female'/'F'/'women' -> 'F'; 'male'/'M' -> 'M'."""
    return _GENDER_CODE.get(str(g).strip().lower(), str(g).upper()) if g else None


class FIEError(RuntimeError):
    pass


def norm_name(s: str) -> str:
    """Normaliza un nombre: sin acentos, minusculas, solo letras/espacios, tokens ordenados."""
    s = unicodedata.normalize("NFKD", s if isinstance(s, str) else "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^a-zA-Z ]+", " ", s.replace("-", " ")).lower()
    return " ".join(sorted(s.split()))


def norm_tokens(s: str) -> set[str]:
    return set(norm_name(s).split())


def age_from(date_str: str | None, ref: date | None = None) -> int | None:
    if not date_str:
        return None
    try:
        y, m, d = (int(x) for x in date_str[:10].split("-"))
    except Exception:
        return None
    ref = ref or date.today()
    return ref.year - y - ((ref.month, ref.day) < (m, d))


def _candidate_id(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
        return int(number) if math.isfinite(number) and number > 0 and number.is_integer() else None
    except (ValueError, TypeError, OverflowError):
        return None


def _candidate_name(row: dict) -> str:
    parts = [row.get(key) for key in ("firstName", "lastName")]
    full = " ".join(part for part in parts if isinstance(part, str) and part.strip())
    return full or (row.get("name") if isinstance(row.get("name"), str) else "")


def _filter_candidates(candidates: Iterable[dict], gender: str | None = None, weapon: str | None = None,
                       category: str | None = None) -> list[dict]:
    g, w = gender_code(gender), weapon_code(weapon)
    out = []
    for row in candidates:
        if not isinstance(row, dict) or _candidate_id(row.get("id")) is None:
            continue
        if g is not None and (g not in GENDERS or gender_code(row.get("gender")) != g):
            continue
        if w is not None and (w not in WEAPONS or weapon_code(row.get("weapon")) != w):
            continue
        if category is not None and str(row.get("category") or "").upper() != category.upper():
            continue
        out.append(row)
    return out


def _unique_candidate(candidates: Iterable[dict]) -> dict | None:
    rows = list(candidates)
    identities = {_candidate_id(row.get("id")) for row in rows}
    if len(identities) != 1 or None in identities:
        return None
    for key in ("weapon", "gender"):
        values = {row[key] for row in rows if isinstance(row.get(key), str) and row[key]}
        if len(values) > 1:
            return None
    return rows[0]


class FIEClient:
    """Cliente de solo lectura de la API interna de fie.org con cache en disco y pausas."""

    def __init__(self, cache_dir: str = ".fie_cache", min_delay: float = 0.6, timeout: int = 60,
                 cache_ttl_days: float = 7.0, session: requests.Session | None = None, verbose: bool = False,
                 reference: Any = None, use_reference: bool | None = None):
        self.cache_dir = cache_dir
        self.min_delay = max(0.6, float(min_delay))
        self.timeout = timeout
        self.cache_ttl = cache_ttl_days * 86400
        self.verbose = verbose
        self._last = 0.0
        self.n_requests = 0
        self.last_response_metadata: dict | None = None
        # La referencia incrustada solo se interpone cuando el cliente gestiona su propia sesion: si el llamante
        # inyecta una `session` esta ejercitando el transporte HTTP y se respeta salvo peticion explicita.
        self.use_reference = (session is None) if use_reference is None else bool(use_reference)
        self._reference = reference
        os.makedirs(cache_dir, exist_ok=True)
        self.s = session or requests.Session()
        self.s.headers.update({
            "User-Agent": UA,
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": BASE + "/athletes",
        })

    # ------------------------------------------------------------------ HTTP
    def _cache_path(self, url: str, params: dict | None) -> str:
        key = url + "?" + json.dumps(params or {}, sort_keys=True)
        h = hashlib.sha1(key.encode()).hexdigest()[:20]
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", url.replace(API, ""))[:60].strip("_")
        return os.path.join(self.cache_dir, f"{slug}_{h}.json")

    def _response_source(self, url: str, params: dict, cp: str, raw: bytes, cache_hit: bool) -> dict:
        parsed = urlsplit(url)
        safe_url = urlunsplit((parsed.scheme, parsed.netloc.rsplit("@", 1)[-1], parsed.path, "", ""))
        allowed = {"season", "category", "weapon", "gender", "type", "page", "pageSize", "name", "country"}
        return {
            "source_url": safe_url, "request_params": {k: v for k, v in params.items() if k in allowed},
            "cache_file": os.path.basename(cp), "sha256": hashlib.sha256(raw).hexdigest(),
            "cache_hit": cache_hit, "fetched_at": None,
            "cache_mtime": datetime.fromtimestamp(os.path.getmtime(cp), timezone.utc).isoformat(),
            "read_at": datetime.now(timezone.utc).isoformat(),
            "metadata_status": "legacy_cache", "timestamp_basis": "filesystem_mtime_not_fetch_time",
        }

    def get_json(self, path: str, params: dict | None = None, use_cache: bool = True) -> Any:
        self.last_response_metadata = None
        url = path if path.startswith("http") else API + path
        params = {k: v for k, v in (params or {}).items() if v is not None and v != ""}
        cp = self._cache_path(url, params)
        if use_cache and os.path.exists(cp) and (time.time() - os.path.getmtime(cp)) < self.cache_ttl:
            with open(cp, "rb") as f:
                raw = f.read()
            metadata = self._response_source(url, params, cp, raw, True)
            try:
                with open(cp + ".meta.json", encoding="utf-8") as f:
                    saved = json.load(f)
                if not isinstance(saved, dict):
                    metadata["metadata_status"] = "invalid_sidecar"
                elif saved.get("sha256") != metadata["sha256"]:
                    metadata["metadata_status"] = "hash_mismatch"
                elif saved.get("source_url") != metadata["source_url"] or saved.get("request_params") != metadata["request_params"]:
                    metadata["metadata_status"] = "request_mismatch"
                else:
                    metadata.update({k: saved.get(k) for k in ("fetched_at", "http_date", "last_modified")})
                    metadata.update(metadata_status="verified_sidecar", timestamp_basis="recorded_http_fetch")
            except FileNotFoundError:
                pass
            except (OSError, ValueError, TypeError):
                metadata["metadata_status"] = "invalid_sidecar"
            self.last_response_metadata = metadata
            return json.loads(raw)
        wait = self.min_delay - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        try:
            r = self.s.get(url, params=params, timeout=self.timeout, allow_redirects=False)
        finally:
            self._last = time.monotonic()
            self.n_requests += 1
        if self.verbose:
            print(f"[fie] {r.status_code} {r.url}")
        if "ns-template" in r.text[:3000] or "Noncompliant" in r.text[:3000]:
            raise FIEError(f"Bloqueado por proxy corporativo: {r.url}")
        if r.status_code == 429:
            time.sleep(5)
            raise FIEError(f"429 rate limited: {r.url}")
        if 300 <= r.status_code < 400:
            raise FIEError(f"Redireccion no seguida: HTTP {r.status_code} {url}")
        if r.status_code >= 400:
            raise FIEError(f"HTTP {r.status_code} {r.url}: {r.text[:200]}")
        data = r.json()
        fetched_at = datetime.now(timezone.utc).isoformat()
        raw = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
        with open(cp, "wb") as f:
            f.write(raw)
        metadata = self._response_source(url, params, cp, raw, False)
        metadata.update(fetched_at=fetched_at, http_date=r.headers.get("Date"), last_modified=r.headers.get("Last-Modified"),
                        metadata_status="recorded_fetch", timestamp_basis="recorded_http_fetch")
        with open(cp + ".meta.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, allow_nan=False)
        self.last_response_metadata = metadata
        return data

    def _cached(self, path: str, params: dict | None = None) -> Any:
        """Respuesta ya guardada en disco y vigente, sin tocar la red; None si no la hay. Deja la procedencia normal."""
        url = path if path.startswith("http") else API + path
        clean = {k: v for k, v in (params or {}).items() if v is not None and v != ""}
        cp = self._cache_path(url, clean)
        if not (os.path.exists(cp) and (time.time() - os.path.getmtime(cp)) < self.cache_ttl):
            return None
        return self.get_json(path, params, use_cache=True)

    # ------------------------------------------------ referencia incrustada (offline)
    def reference(self):
        """`FIEReference` de data/fie_reference.json (o la inyectada). None si esta desactivada o no hay fichero util."""
        if not self.use_reference:
            return None
        if self._reference is None or isinstance(self._reference, (str, os.PathLike)):
            try:
                from .fie_reference import load_reference
                self._reference = load_reference(self._reference)
            except Exception as exc:  # noqa: BLE001 (nunca debe romper una consulta)
                if self.verbose:
                    print(f"[fie] referencia no disponible: {exc!r}")
                self.use_reference = False
                return None
        return self._reference if getattr(self._reference, "available", False) else None

    def _embedded(self, fencer_id: int) -> dict | None:
        """Ficha con forma de /fencer/<id> tomada de la copia local; publica su procedencia en last_response_metadata."""
        ref = self.reference()
        profile = ref.profile(fencer_id) if ref is not None else None
        if profile is None:
            return None
        self.last_response_metadata = ref.response_metadata(fencer_id)
        return profile

    # ------------------------------------------------------------------ API
    def search_athlete(self, name: str, gender: str | None = None, weapon: str | None = None,
                       category: str | None = None, country: str | None = None,
                       page: int = 1, page_size: int = 20) -> list[dict]:
        """Busca tiradores por nombre (nombre o apellido, parcial). Devuelve items con id, name, country, date, age..."""
        params = {"name": name, "gender": gender_code(gender), "weapon": weapon_code(weapon),
                  "category": category, "country": country, "page": page, "pageSize": page_size}
        data = self.get_json("/fencers-all", params)
        return data.get("items", []) if isinstance(data, dict) else data

    def find_athlete(self, full_name: str, gender: str | None = None, weapon: str | None = None,
                     max_pages: int = 3, *, fencer_id: int | None = None, refresh: bool = False) -> dict | None:
        """'Lee Kiefer' -> item FIE de KIEFER Lee. Sin `refresh` mira primero la referencia incrustada (sin red) y solo
        despues busca por apellido (ultimo token; tambien prueba el primero) filtrando por nombre normalizado; si hay
        varios, prefiere el que tiene el nombre de pila igual. None si no hay candidato unico."""
        if fencer_id is not None:
            identity = _candidate_id(fencer_id)
            if identity is None:
                return None
            profile = self.athlete_profile(identity, refresh=refresh)
            if _candidate_id(profile.get("id")) != identity:
                return None
            return _unique_candidate(_filter_candidates([profile], gender, weapon))
        key = norm_name(full_name)
        if not key:
            return None
        ref = None if refresh else self.reference()
        embedded = ref.by_name(full_name, gender=gender) if ref is not None else None
        if embedded is not None:
            found = _unique_candidate(_filter_candidates([self._embedded(embedded["fie_id"])], gender, weapon))
            if found is not None:
                return found
        cands: list[dict] = []
        raw = full_name.split()
        truncated = False
        for last in dict.fromkeys([raw[-1], raw[0]]):
            for page in range(1, max_pages + 1):
                items = self.search_athlete(last, gender=gender, weapon=weapon, page=page, page_size=50)
                cands.extend(_filter_candidates(items, gender, weapon))
                if len(items) < 50:
                    break
                if page == max_pages:
                    truncated = True
            if any(norm_name(_candidate_name(c)) == key for c in cands):
                break
        exact = [c for c in cands if norm_name(_candidate_name(c)) == key]
        return None if truncated else _unique_candidate(exact)

    def athlete_profile(self, fencer_id: int, *, refresh: bool = False) -> dict:
        """Ficha completa: id, name, firstName, lastName, country, countryCode, weapon, gender, points, date (nacimiento),
        category, hand (R/L), height (cm), rank, flag, image, biography, graceNoteBiography, ranking[], medals[],
        olympicMedals, worldChampionshipMedals, licenseNumber, licenseStatus, availableWeapons, availableCategories.

        Sin `refresh`: cache en disco -> referencia incrustada (subconjunto de claves, con `_reference`) -> red."""
        identity = int(fencer_id)
        if not refresh and self.use_reference:
            cached = self._cached(f"/fencer/{identity}")
            if cached is not None:
                return cached
            embedded = self._embedded(identity)
            if embedded is not None:
                return embedded
        return self.get_json(f"/fencer/{identity}", use_cache=not refresh)

    def athlete_results(self, fencer_id: int, season: int | None = None, category: str = "S", page: int = 1, page_size: int = 20) -> dict:
        return self.get_json(f"/fencer/{int(fencer_id)}/results", {"category": category, "season": season, "page": page, "pageSize": page_size})

    def athlete_opponents(self, fencer_id: int, page: int = 1, page_size: int = 20) -> dict:
        return self.get_json(f"/fencer/{int(fencer_id)}/opponents", {"page": page, "pageSize": page_size})

    def head_to_head(self, fencer_id: int, opponent_id: int) -> dict:
        return self.get_json(f"/fencer/{int(fencer_id)}/head-to-head/{int(opponent_id)}")

    def ranking_page(self, season: int, weapon: str, gender: str, category: str = "S", type_: str = "I",
                     page: int = 1, page_size: int = 100, name: str | None = None, country: str | None = None) -> dict:
        params = {"weapon": weapon_code(weapon), "gender": gender_code(gender),
                  "category": category, "season": int(season), "type": type_, "page": page, "pageSize": page_size,
                  "name": name, "country": country}
        return self.get_json("/fencers/ranking", params)

    def ranking(self, season: int, weapon: str, gender: str, category: str = "S", type_: str = "I",
                max_pages: int = 50, page_size: int = 100):
        """Ranking oficial FIE (todas las paginas) -> DataFrame con columnas:
        rank, id, name, firstName, lastName, country, countryCode, points, date (nacimiento), age, hand, height, weapon, gender, category, season."""
        items: list[dict] = []
        page = 1
        while page <= max_pages:
            data = self.ranking_page(season, weapon, gender, category, type_, page=page, page_size=page_size)
            batch = data.get("items", [])
            for row in batch:
                item = dict(row)
                item.setdefault("type", type_)
                item["_source"] = dict(self.last_response_metadata or {})
                items.append(item)
            total = data.get("totalFound") or 0
            ps = data.get("pageSize") or page_size
            if not batch or page * ps >= total:
                break
            page += 1
        for it in items:
            it["season"] = int(season)
            it["age"] = age_from(it.get("date"))
            it["hand_label"] = HANDS.get(it.get("hand") or "", None)
        if pd is None:
            return items
        cols = ["rank", "id", "name", "firstName", "lastName", "country", "countryCode", "points", "date", "age",
                "hand", "hand_label", "height", "weapon", "gender", "category", "season", "flag", "image", "type", "_source"]
        df = pd.DataFrame(items)
        for c in cols:
            if c not in df.columns:
                df[c] = None
        return df[cols].sort_values("rank").reset_index(drop=True)

    def seasons(self) -> list[int]:
        data = self.get_json("/competitions/seasons")
        return [it["label"] for it in data.get("items", [])]


# ---------------------------------------------------------------------- matching

def _first_last(name: str) -> tuple[str, str]:
    """'Lee Kiefer' -> ('lee', 'kiefer'); nombres FIE 'KIEFER Lee' -> lastName/firstName ya separados."""
    toks = re.sub(r"[^a-zA-Z\- ]+", " ", unicodedata.normalize("NFKD", name)).split()
    if not toks:
        return "", ""
    return toks[0].lower(), toks[-1].lower()


def match_names(dataset_names: Iterable[str], ranking_df, fuzzy: bool = True, min_score: int = 88, *,
                weapon: str | None = None, gender: str | None = None, category: str | None = None,
                confirmed_ids: dict[str, int] | None = None):
    """Casa nombres del dataset ('Lee Kiefer') con filas del ranking FIE ('KIEFER Lee').

    Estrategia: (1) igualdad de tokens normalizados (sin acentos, orden libre); (2) apellido igual + inicial de nombre;
    (3) fuzzy (rapidfuzz token_sort_ratio >= min_score) si esta instalado. Devuelve DataFrame con
    dataset_name, match_type, score, fie_id, fie_name, country, date, age, hand, height, rank, points."""
    names = list(dict.fromkeys(n for n in dataset_names if isinstance(n, str) and norm_name(n)))
    rows = ranking_df.to_dict("records") if pd is not None and hasattr(ranking_df, "to_dict") else list(ranking_df)
    rows = _filter_candidates(rows, gender, weapon, category)
    by_norm: dict[str, list[dict]] = {}
    by_last: dict[str, list[dict]] = {}
    for r in rows:
        key = norm_name(_candidate_name(r))
        if key:
            by_norm.setdefault(key, []).append(r)
        for tok in norm_tokens(r.get("lastName")):
            by_last.setdefault(tok, []).append(r)
    try:
        from rapidfuzz import fuzz, process  # type: ignore
    except Exception:
        fuzz = process = None  # type: ignore
    choices = list(by_norm)
    out = []
    for n in names:
        rec, mtype, score = None, None, 0
        cands, proposed = [], None
        key = norm_name(n)
        if confirmed_ids is not None and n in confirmed_ids:
            identity = _candidate_id(confirmed_ids[n])
            cands = [r for r in rows if identity is not None and _candidate_id(r.get("id")) == identity]
            rec = _unique_candidate(cands)
            mtype, score = ("confirmed_id", 100) if rec is not None else ("confirmation_invalid", 0)
        elif key in by_norm:
            cands = by_norm[key]
            rec = _unique_candidate(cands)
            mtype, score = ("exact", 100) if rec is not None else ("ambiguous", 0)
        else:
            toks = norm_tokens(n)
            cands = [r for t in toks for r in by_last.get(t, [])]
            # apellido coincide y ademas el nombre coincide o empieza igual
            partial = []
            for r in cands:
                fn = norm_tokens(r.get("firstName"))
                if fn & toks or any(a[:3] == b[:3] for a in fn for b in toks if a and b):
                    partial.append(r)
            if partial:
                cands, proposed, score = partial, "lastname+first", 95
            elif cands:
                proposed, score = "lastname_only", 80
            elif fuzzy and process is not None and choices:
                best = process.extract(key, choices, scorer=fuzz.token_sort_ratio, limit=None)
                for candidate, candidate_score, _ in best:
                    if candidate_score >= min_score:
                        cands.extend(by_norm[candidate])
                if cands:
                    proposed, score = "fuzzy", int(best[0][1])
            if cands:
                mtype = "confirmation_required" if _unique_candidate(cands) is not None else "ambiguous"
        out.append({
            "dataset_name": n, "match_type": mtype, "score": score, "proposed_match_type": proposed,
            "candidate_ids": sorted({_candidate_id(r.get("id")) for r in cands}),
            "fie_id": rec.get("id") if rec else None, "fie_name": rec.get("name") if rec else None,
            "country": rec.get("countryCode") if rec else None, "date": rec.get("date") if rec else None,
            "age": (rec.get("age") if rec and rec.get("age") is not None else age_from(rec.get("date"))) if rec else None,
            "hand": rec.get("hand") if rec else None, "height": rec.get("height") if rec else None,
            "rank": rec.get("rank") if rec else None, "points": rec.get("points") if rec else None,
        })
    return pd.DataFrame(out) if pd is not None else out


def enrich_with_profiles(client: FIEClient, matches, only_missing: bool = True):
    """Para filas con fie_id, baja la ficha /fencer/<id> y completa hand/height/date si faltan (+ weapon, licenseNumber)."""
    recs = matches.to_dict("records") if hasattr(matches, "to_dict") else list(matches)
    for r in recs:
        identity = _candidate_id(r.get("fie_id"))
        if identity is None or r.get("match_type") in ("ambiguous", "confirmation_required", "confirmation_invalid"):
            continue
        if only_missing and r.get("hand") and r.get("date") and r.get("height"):
            continue
        try:
            p = client.athlete_profile(identity)
        except FIEError as e:
            r["profile_error"] = str(e)[:120]
            continue
        if _candidate_id(p.get("id")) != identity:
            r["profile_error"] = "profile_identity_mismatch"
            continue
        if any(isinstance(r.get(key), str) and isinstance(p.get(key), str) and r[key] != p[key] for key in ("weapon", "gender")):
            r["profile_error"] = "profile_scope_mismatch"
            continue
        for k in ("hand", "height", "date"):
            if not r.get(k) and p.get(k):
                r[k] = p[k]
        r["age"] = age_from(r.get("date"))
        r["weapon"] = p.get("weapon")
        r["licenseNumber"] = p.get("licenseNumber")
        r["profile_rank"] = p.get("rank")
        r["profile_rank_kind"] = "current"
        r["profile_rank_season"] = p.get("season")
        r["profile_rank_source"] = dict(client.last_response_metadata or {})
    return pd.DataFrame(recs) if pd is not None else recs


if __name__ == "__main__":  # demo minima
    import sys
    c = FIEClient(verbose=True)
    q = " ".join(sys.argv[1:]) or "Kiefer"
    res = c.search_athlete(q)
    print(f"search_athlete({q!r}) -> {len(res)} resultados")
    for it in res[:5]:
        print("  ", {k: it.get(k) for k in ("id", "name", "country", "countryCode", "date", "age", "gender", "weapon", "licenseNumber")})
    if res:
        p = c.athlete_profile(res[0]["id"])
        print("perfil:", {k: p.get(k) for k in ("id", "name", "country", "weapon", "gender", "date", "hand", "height", "rank", "points", "category", "licenseNumber")})
