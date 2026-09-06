"""FENCINGLY web standalone -- backend FastAPI (arbitraje + analitica de florete).

Uso (PC del usuario):
    python server.py --work-dir <WORK_DIR> --bundle model_bundle.zip [--clips-dir <dir>]... [--host 127.0.0.1 --port 8000] [--reload]

  * WORK_DIR = carpeta con manifest_foil.csv, npz/index.csv, taxonomy.csv, clip_stats.csv (salida de los notebooks 1-3).
  * --bundle  = zip de `train.save_bundle` (Parte 2). Tambien se puede subir desde la web (pestana Modelo).
  * El paquete `fencingly_v2` se importa desde --repo (o env FENCINGLY_REPO); por defecto la carpeta `repo` hermana.
  * Sirve el frontend compilado (frontend/dist) en `/` y una API JSON en `/api/*` (docs en /docs).
"""
from __future__ import annotations
import argparse, base64, io, json, math, os, re, sys, tempfile, threading, time, traceback, unicodedata
from pathlib import Path
from typing import Annotated, Any, Optional

os.environ.setdefault("MPLBACKEND", "Agg")
HERE = Path(__file__).resolve().parent
_DEFAULT_REPO = HERE.parent          # el paquete fencingly_v2 esta en la raiz del repo (webapp_react/ es una subcarpeta)


def _cfg(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    return v if v not in (None, "") else default


REPO = Path(_cfg("FENCINGLY_REPO", str(_DEFAULT_REPO)))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402
import torch                                         # noqa: E402
torch.set_num_threads(int(_cfg("FENCINGLY_TORCH_THREADS", "1")))

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, Query, Depends    # noqa: E402
from fastapi.middleware.cors import CORSMiddleware   # noqa: E402
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles          # noqa: E402

import fencingly_v2  # noqa: E402,F401  (comprueba que el paquete se importa)
from fencingly_v2.data_source import FencerIndex, norm_name  # noqa: E402

API_VERSION = "1.1.0"
HEAVY_LOCK = threading.RLock()


# =====================================================================================================================
# utilidades
# =====================================================================================================================
def slug(name: str) -> str:
    return str(name).strip().replace(" ", "_")


def safe_slug(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9_-]+", "_", s).strip("_") or "x"


def jsonable(o: Any) -> Any:
    """Convierte numpy / pandas / NaN a tipos JSON (NaN -> None)."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, pd.DataFrame):
        return jsonable(o.to_dict("records"))
    if isinstance(o, pd.Series):
        return jsonable(o.to_dict())
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    if o is pd.NA or o is pd.NaT:
        return None
    if isinstance(o, Path):
        return str(o)
    return o


def _opt(name: str):
    try:
        import importlib
        return importlib.import_module(f"fencingly_v2.{name}")
    except Exception:
        return None


def _num(v):
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


# codigo CIO (3 letras, el que usa fie_attributes.csv / manifiesto) -> ISO 3166-1 alpha-2 (banderas: flagcdn / emoji)
IOC_TO_ISO2 = {
    "ITA": "IT", "USA": "US", "RUS": "RU", "HUN": "HU", "CAN": "CA", "FRA": "FR", "GER": "DE", "JPN": "JP", "KOR": "KR", "CHN": "CN",
    "GBR": "GB", "POL": "PL", "UKR": "UA", "ESP": "ES", "EGY": "EG", "HKG": "HK", "BRA": "BR", "ISR": "IL", "ROU": "RO", "AUT": "AT",
    "SUI": "CH", "BEL": "BE", "NED": "NL", "DEN": "DK", "SWE": "SE", "NOR": "NO", "FIN": "FI", "CZE": "CZ", "SVK": "SK", "SLO": "SI",
    "CRO": "HR", "SRB": "RS", "GRE": "GR", "TUR": "TR", "KAZ": "KZ", "UZB": "UZ", "GEO": "GE", "ARM": "AM", "AZE": "AZ", "BLR": "BY",
    "EST": "EE", "LAT": "LV", "LTU": "LT", "BUL": "BG", "MDA": "MD", "POR": "PT", "IRL": "IE", "AUS": "AU", "NZL": "NZ", "ARG": "AR",
    "CHI": "CL", "COL": "CO", "MEX": "MX", "VEN": "VE", "PER": "PE", "PUR": "PR", "DOM": "DO", "CUB": "CU", "TUN": "TN", "ALG": "DZ",
    "MAR": "MA", "SEN": "SN", "RSA": "ZA", "IRI": "IR", "IRQ": "IQ", "KUW": "KW", "KSA": "SA", "QAT": "QA", "UAE": "AE", "JOR": "JO",
    "LBN": "LB", "IND": "IN", "SGP": "SG", "SIN": "SG", "MAS": "MY", "THA": "TH", "VIE": "VN", "PHI": "PH", "INA": "ID", "TPE": "TW",
    "MGL": "MN", "LUX": "LU", "MON": "MC", "SMR": "SM", "ISL": "IS", "CYP": "CY", "MLT": "MT", "MKD": "MK", "BIH": "BA", "MNE": "ME",
    "ALB": "AL", "KOS": "XK", "GUA": "GT", "ESA": "SV", "HON": "HN", "CRC": "CR", "PAN": "PA", "ECU": "EC", "URU": "UY", "PAR": "PY",
    "BOL": "BO", "TTO": "TT", "JAM": "JM", "BAR": "BB", "HAI": "HT", "NGR": "NG", "GHA": "GH", "CMR": "CM", "KEN": "KE", "ETH": "ET",
    "UGA": "UG", "LBA": "LY", "MAD": "MG", "MRI": "MU", "ANG": "AO", "MOZ": "MZ", "ZAM": "ZM", "ZIM": "ZW", "BOT": "BW", "NAM": "NA",
    "BRN": "BH", "OMA": "OM", "SYR": "SY", "PLE": "PS", "TJK": "TJ", "KGZ": "KG", "TKM": "TM", "AFG": "AF", "PAK": "PK", "BAN": "BD",
    "SRI": "LK", "NEP": "NP", "MYA": "MM", "CAM": "KH", "LAO": "LA", "BRU": "BN", "MAC": "MO", "PRK": "KP", "FIJ": "FJ", "PNG": "PG",
    "AND": "AD", "LIE": "LI", "CIV": "CI", "COD": "CD", "BUR": "BF", "MLI": "ML", "NIG": "NE", "TOG": "TG", "BEN": "BJ", "GAB": "GA",
    "GUI": "GN", "SLE": "SL", "TAN": "TZ", "RWA": "RW", "SUD": "SD", "SEY": "SC", "ISV": "VI", "BER": "BM", "BAH": "BS", "GUY": "GY",
    "SUR": "SR", "NCA": "NI", "AIN": None, "ROC": None, "EUN": None, "IOC": None, "MIX": None,
}


def iso2_from(code: str | None) -> str | None:
    """'ITA' -> 'IT', 'IT' -> 'IT'; None si no se conoce."""
    if not code or not isinstance(code, str):
        return None
    c = code.strip().upper()
    if len(c) == 2 and c.isalpha():
        return c
    return IOC_TO_ISO2.get(c)


# =====================================================================================================================
# estado de la aplicacion (carga perezosa + caches)
# =====================================================================================================================
class Store:
    def __init__(self, work_dir: str, bundle: str | None, clips_dirs: list[str], pose_weights: str | None, pose_imgsz: int = 640,
                 use_fie: bool = True, frontend_dist: str | None = None, manifest_path: str | None = None, npz_dirs: list[str] | None = None):
        self.work_dir = Path(work_dir).resolve()
        self.manifest_path = Path(manifest_path).resolve() if manifest_path else self.work_dir / "manifest_foil.csv"
        self.npz_dir = self.work_dir / "npz"
        self.analysis_npz_dirs = list(dict.fromkeys([Path(path).resolve() for path in (npz_dirs or [])] + [self.npz_dir]))
        self.bundle_zip = Path(bundle).resolve() if bundle else None
        self.clips_dirs = [Path(d) for d in clips_dirs if d]
        self.pose_weights = pose_weights
        self.pose_imgsz = pose_imgsz
        self.use_fie = use_fie
        self.frontend_dist = Path(frontend_dist) if frontend_dist else HERE / "frontend" / "dist"
        self.cache_dir = self.work_dir / "web_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir = self.cache_dir / "uploads"
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self._c: dict = {}
        self._source_versions: dict = {}
        self.allow_remote_video = _cfg("FENCINGLY_ALLOW_REMOTE_VIDEO", "0") == "1"
        self._lock = threading.RLock()
        self._judge_lock = HEAVY_LOCK
        self._tournament_lock = threading.Lock()
        self._profile_cache: dict[str, dict] = {}
        self._fie_cache: dict[str, dict | None] = {}
        self.started = time.time()
        self.model_error: str | None = None
        self.bundle_import_error: str | None = None
        self.bundle_loaded_at: str | None = None

    def analysis_repository(self):
        with self._lock:
            if "analysis_repository" not in self._c:
                from webapp_react.analysis_store import AnalysisRepository
                self._c["analysis_repository"] = AnalysisRepository(self.analysis_npz_dirs, self.cache_dir / "analysis")
            return self._c["analysis_repository"]

    @property
    def report_dir(self) -> Path:
        import hashlib
        sources = [self.manifest_path, self.work_dir / "clip_stats.csv", self.work_dir / "taxonomy.csv", self.work_dir / "fie_attributes.csv"]
        sources += sorted((REPO / "fencingly_v2").glob("*.py"))
        for directory in self.analysis_npz_dirs:
            sources += [directory / "index.csv", *sorted(directory.glob("*.npz"))]
        signature = [(str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in sources if path.is_file()]
        token = hashlib.sha256(json.dumps(signature).encode("utf-8")).hexdigest()[:16]
        directory = self.cache_dir / f"reports_{token}"
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    # ----------------------------------------------------------------------------------------------- tablas
    def _csv(self, key: str, path: Path) -> pd.DataFrame:
        with self._lock:
            stat = path.stat() if path.is_file() else None
            version = (str(path.resolve()), stat.st_mtime_ns, stat.st_size) if stat else None
            if key not in self._c or self._source_versions.get(key) != version:
                self._c[key] = pd.read_csv(path, low_memory=False) if stat else pd.DataFrame()
                self._source_versions[key] = version
                self._profile_cache.clear()
                if key == "man":
                    for derived in ("fx", "typology", "man_gender", "man_clean"):
                        self._c.pop(derived, None)
            return self._c[key]

    def manifest(self) -> pd.DataFrame:
        raw = self._csv("man", self.manifest_path)
        with self._lock:
            if "man_clean" not in self._c:
                from fencingly_v2.psychology import reporting_manifest
                self._c["man_clean"] = reporting_manifest(raw) if len(raw) else raw
            return self._c["man_clean"]

    def index(self) -> pd.DataFrame:
        if len(self.analysis_npz_dirs) > 1:
            return self.analysis_repository().index()
        p = self.npz_dir / "index.csv"
        if not p.is_file():
            p = self.work_dir / "index.csv"
        return self._csv("index", p)

    def taxonomy(self) -> pd.DataFrame:
        return self._csv("tax", self.work_dir / "taxonomy.csv")

    def clip_stats(self) -> pd.DataFrame:
        return self._csv("cs", self.work_dir / "clip_stats.csv")

    def tournaments(self) -> pd.DataFrame:
        TN = _opt("tournaments")
        p = Path(getattr(TN, "TOURNAMENTS_CSV", REPO / "fencingly_v2" / "data" / "tournaments.csv")) if TN else REPO / "fencingly_v2" / "data" / "tournaments.csv"
        return self._csv("tourn", Path(p))

    def fencer_index(self) -> FencerIndex | None:
        with self._lock:
            man = self.manifest()
            if "fx" not in self._c:
                self._c["fx"] = FencerIndex(man) if len(man) else None
            return self._c["fx"]

    # ----------------------------------------------------------------------------------------------- modelo
    def model(self):
        with self._lock:
            if "model" in self._c:
                return self._c["model"]
        with self._judge_lock, self._lock:
            if "model" not in self._c:
                self._c["model"] = (None, {})
                self.model_error = None
                if self.bundle_zip and self.bundle_zip.is_file():
                    try:
                        from fencingly_v2 import train as TR, feature_contract as FC
                        model, metadata = TR.load_bundle(str(self.bundle_zip), device="cpu")
                        FC.resolve_contract(model)
                        self._c["model"] = (model, metadata)
                        self.bundle_loaded_at = time.strftime("%Y-%m-%d %H:%M:%S")
                    except Exception as e:  # noqa: BLE001
                        self.model_error = repr(e)
            return self._c["model"]

    def set_bundle(self, path: str):
        from fencingly_v2 import train as TR, feature_contract as FC
        candidate = Path(path).resolve()
        try:
            with self._judge_lock:
                model, metadata = TR.load_bundle(candidate, device="cpu")
                FC.resolve_contract(model)
        except Exception as exc:
            self.bundle_import_error = repr(exc)
            return None, {}
        with self._lock:
            self.bundle_zip = candidate
            self._c["model"] = (model, metadata)
            self.model_error = None
            self.bundle_import_error = None
            self.bundle_loaded_at = time.strftime("%Y-%m-%d %H:%M:%S")
        return model, metadata

    def extractor(self):
        with self._lock:
            if "ext" not in self._c:
                if not self.pose_weights or not Path(self.pose_weights).is_file():
                    raise HTTPException(503, "Faltan pesos de pose locales; la aplicación no los descarga automáticamente")
                from fencingly_v2 import pose as P
                self._c["ext"] = P.PoseExtractor(self.pose_weights, imgsz=self.pose_imgsz, device="cpu")
            return self._c["ext"]

    # ----------------------------------------------------------------------------------------------- videos
    def _video_roots(self) -> list[Path]:
        roots: list[Path] = []
        for d in list(self.clips_dirs) + [self.work_dir, self.work_dir.parent, self.work_dir.parent / "clips", REPO]:
            for sub in ("", "clips", "clips_tmp"):
                p = d / sub if sub else d
                if p.is_dir() and p not in roots:
                    roots.append(p)
        # subcarpetas de un nivel dentro de clips_dirs (p.ej. clips/foil_Alice_Volpi/x.mp4)
        for d in list(self.clips_dirs) + [self.work_dir.parent / "clips"]:
            if d.is_dir():
                for sub in d.iterdir():
                    if sub.is_dir() and sub not in roots:
                        roots.append(sub)
        return roots

    def video_index(self, max_age_s: float = 60.0) -> dict[str, Path]:
        """clip_id -> ruta local del mp4 (indice construido una vez; se refresca cada `max_age_s`)."""
        with self._lock:
            vi = self._c.get("video_index")
            if vi is None or time.time() - vi[0] > max_age_s:
                idx: dict[str, Path] = {}
                for root in self._video_roots():
                    try:
                        for p in root.glob("*.mp4"):
                            idx.setdefault(p.stem, p)
                    except OSError:
                        continue
                vi = (time.time(), idx)
                self._c["video_index"] = vi
            return vi[1]

    def local_video(self, clip_id: str) -> Path | None:
        cid = safe_slug(clip_id)
        p = self.video_index().get(cid)
        if p is not None and p.is_file():
            return p
        return None

    def video_url(self, clip_id: str, download_url: str | None = None) -> tuple[str | None, bool]:
        if self.local_video(clip_id) is not None:
            return f"/media/{clip_id}.mp4", True
        if not self.allow_remote_video:
            return None, False
        if isinstance(download_url, str) and download_url.startswith("http"):
            return download_url, False
        man = self.manifest()
        if len(man) and "download_url" in man.columns:
            m = man.loc[man.clip_id == clip_id, "download_url"]
            if len(m) and isinstance(m.iloc[0], str):
                return m.iloc[0], False
        return None, False

    # ----------------------------------------------------------------------------------------------- FIE
    def fie_client(self):
        with self._lock:
            if "fie_client" not in self._c:
                from fencingly_v2.fie_client import FIEClient
                self._c["fie_client"] = FIEClient(cache_dir=str(self.work_dir / "fie_cache"), timeout=8)
            return self._c["fie_client"]

    def tournament_client(self):
        with self._lock:
            if "tournament_client" not in self._c:
                from fencingly_v2.fie_tournaments import FIETournamentClient
                self._c["tournament_client"] = FIETournamentClient(self.work_dir / "fie_tournaments_cache", offline=not self.use_fie,
                                                                 min_delay=0.65, timeout=20, max_requests=80, max_documents=3)
            return self._c["tournament_client"]

    def fie_info(self, name: str) -> dict | None:
        if not self.use_fie:
            return None
        with self._lock:
            if name in self._fie_cache:
                return self._fie_cache[name]
            info = None
            FIE = _opt("fie_client")
            if FIE is not None:
                try:
                    cli = self.fie_client()
                    ath = cli.find_athlete(name, gender=self.manifest_gender().get(name))
                    if ath:
                        prof = cli.athlete_profile(ath["id"])
                        keys = ("id", "name", "firstName", "lastName", "country", "countryCode", "hand", "date", "age", "height", "rank",
                                "points", "licenseNumber", "flag", "image", "weapon", "gender", "category", "season", "type")
                        info = {k: prof.get(k) for k in keys if prof.get(k) is not None}
                        info["_source"] = dict(cli.last_response_metadata or {})
                        for k in ("medals", "olympicMedals", "worldChampionshipMedals"):
                            if prof.get(k):
                                info[k] = prof[k]
                        if isinstance(prof.get("ranking"), list):
                            info["ranking"] = prof["ranking"]
                except Exception as exc:  # noqa: BLE001  (sin red / proxy / no encontrado)
                    self._c.setdefault("fie_errors", {})[name] = str(exc)
            self._fie_cache[name] = info
            return info

    def fie_head_to_head(self, a: dict | None, b: dict | None) -> dict:
        if not self.use_fie or not a or not b or not a.get("id") or not b.get("id"):
            return {"available": False, "reason": "Identidad FIE no confirmada o consulta desactivada"}
        key = ("fie_h2h", int(a["id"]), int(b["id"]))
        with self._lock:
            if key not in self._c:
                from fencingly_v2.ranking_context import head_to_head_summary
                try:
                    cli = self.fie_client()
                    raw = cli.head_to_head(key[1], key[2])
                    source = dict(cli.last_response_metadata or {})
                    summary = head_to_head_summary(raw, key[1], key[2], source=source)
                    first = str((raw.get("fencer1") or {}).get("id"))
                    second = str((raw.get("fencer2") or {}).get("id"))
                    identified = {first, second} == {str(key[1]), str(key[2])}
                    records = [dict(record) for record in raw.get("matches", []) if isinstance(record, dict)] if identified else []
                    if identified and first != str(key[1]):
                        for record in records:
                            record["score1"], record["score2"] = record.get("score2"), record.get("score1")
                    self._c[key] = {"available": identified, "summary": summary, "records": records, "source": source,
                                    "orientation": "requested_a_b" if identified else "unverified",
                                    "note": "Resultados publicados por FIE; no se fusionan con clips locales ni se infiere el formato ausente."}
                except Exception as exc:
                    self._c[key] = {"available": False, "reason": str(exc)}
            return self._c[key]

    def fie_attrs(self) -> pd.DataFrame:
        """fie_attributes.csv (fie_fetch.py): pais CIO, genero, mano, altura, edad, ranking por tirador (indice = nombre del dataset)."""
        with self._lock:
            if "fie_attrs" not in self._c:
                p = self.work_dir / "fie_attributes.csv"
                df = pd.DataFrame()
                if p.is_file():
                    try:
                        df = pd.read_csv(p)
                        if "dataset_name" in df.columns:
                            df = df.drop_duplicates("dataset_name").set_index("dataset_name")
                    except Exception:  # noqa: BLE001
                        df = pd.DataFrame()
                self._c["fie_attrs"] = df
            return self._c["fie_attrs"]

    def manifest_gender(self) -> dict[str, str]:
        """genero por tirador segun el manifiesto ('F'/'M'), por mayoria de clips."""
        with self._lock:
            if "man_gender" not in self._c:
                out: dict[str, str] = {}
                man = self.manifest()
                if len(man) and "gender" in man.columns:
                    g = man["gender"].astype(str).str.lower().str[0].map({"f": "F", "w": "F", "m": "M"})
                    both = pd.concat([pd.DataFrame({"n": man["fotl_name"], "g": g}), pd.DataFrame({"n": man["fotr_name"], "g": g})]).dropna()
                    if len(both):
                        out = both.groupby("n")["g"].agg(lambda x: x.value_counts().index[0]).to_dict()
                self._c["man_gender"] = out
            return self._c["man_gender"]

    def fencer_meta(self, name: str) -> dict:
        """pais (CIO + ISO2), genero, mano, edad, altura, ranking de un tirador SIN consultar la red:
        fie_attributes.csv del work_dir o, si ya esta cacheado, el perfil FIE."""
        fa = self.fie_attrs()
        out: dict[str, Any] = {"country": None, "flag": None, "gender": None, "hand": None, "age": None, "height": None, "rank": None,
                               "best_rank": None, "rank_kind": "unavailable"}
        if len(fa) and name in fa.index:
            r = fa.loc[name]
            c = r.get("country")
            out["country"] = str(c) if isinstance(c, str) and c and c.lower() != "nan" else None
            g = r.get("gender") if isinstance(r.get("gender"), str) else r.get("fie_gender")
            out["gender"] = str(g)[:1].upper() if isinstance(g, str) and g else None
            h = r.get("hand"); out["hand"] = str(h) if isinstance(h, str) and h else None
            for k in ("age", "height"):
                v = _num(r.get(k)); out[k] = (int(v) if v is not None else None)
            best_rank = _num(r.get("best_rank")) or _num(r.get("rank"))
            out["best_rank"] = int(best_rank) if best_rank is not None else None
        if out["gender"] is None:
            out["gender"] = self.manifest_gender().get(name)
        fie = self._fie_cache.get(name)
        if fie:
            out["country"] = out["country"] or fie.get("countryCode")
            out["flag"] = iso2_from(fie.get("flag")) or iso2_from(fie.get("countryCode"))
            out["hand"] = out["hand"] or fie.get("hand")
            ranking = _ranking_view(fie)
            if ranking["available"]:
                out["rank"] = ranking["current"]["rank"]
                out["rank_kind"] = "published_current_snapshot"
        out["flag"] = out["flag"] or iso2_from(out["country"])
        return out

    # ----------------------------------------------------------------------------------------------- foto FIE (cache en disco)
    def has_photo_cached(self, name: str) -> bool:
        """True si ya sabemos que hay foto (perfil FIE en memoria con `image`, o fichero ya descargado en fie_cache/photos/). Sin red."""
        if not self.use_fie:
            return self.photo_path(name) is not None
        info = self._fie_cache.get(name)
        if isinstance(info, dict) and isinstance(info.get("image"), str) and info["image"].startswith("http"):
            return True
        pdir = self.work_dir / "fie_cache" / "photos"
        if not pdir.is_dir():
            return False
        stem = safe_slug(name) + "_"
        return any(p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".gif") and p.stat().st_size > 0 for p in pdir.glob(f"{stem}*"))

    def photo_path(self, name: str) -> Path | None:
        """Descarga (una vez) la foto del perfil FIE a work_dir/fie_cache/photos/ y devuelve la ruta; None si no hay."""
        if not self.use_fie:
            directory = self.work_dir / "fie_cache" / "photos"
            candidates = [path for path in directory.glob(f"{safe_slug(name)}_*") if path.is_file() and path.stat().st_size > 0
                          and path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".gif")]
            return candidates[0] if len(candidates) == 1 else None
        info = self.fie_info(name)
        url = (info or {}).get("image")
        if not isinstance(url, str) or not url.startswith("http"):
            return None
        pdir = self.work_dir / "fie_cache" / "photos"
        pdir.mkdir(parents=True, exist_ok=True)
        ext = Path(url.split("?")[0]).suffix.lower()
        if ext not in (".jpg", ".jpeg", ".png", ".webp", ".gif"):
            ext = ".jpg"
        stem = f"{safe_slug(name)}_{info.get('id', 'x')}"
        for cand in pdir.glob(f"{stem}.*"):
            if cand.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".gif") and cand.is_file() and cand.stat().st_size > 0:
                return cand
        miss = pdir / f"{stem}.missing"
        if miss.is_file() and time.time() - miss.stat().st_mtime < 6 * 3600:
            return None
        try:
            import requests
            r = requests.get(url, timeout=12, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0", "Referer": "https://fie.org/athletes"})
            ct = (r.headers.get("content-type") or "").lower()
            if r.status_code == 200 and r.content and ("image" in ct or len(r.content) > 2000):
                if "png" in ct:
                    ext = ".png"
                elif "webp" in ct:
                    ext = ".webp"
                elif "jpeg" in ct or "jpg" in ct:
                    ext = ".jpg"
                out = pdir / f"{stem}{ext}"
                out.write_bytes(r.content)
                return out
        except Exception:  # noqa: BLE001  (sin red / proxy)
            pass
        try:
            miss.write_text(url, encoding="utf-8")
        except OSError:
            pass
        return None

    # ----------------------------------------------------------------------------------------------- tipologia (tiradores parecidos)
    def typology(self):
        """fencingly_v2.typology.Typology: la del work_dir (typology/typology_table.csv) o construida una vez (sin UMAP) y cacheada."""
        with self._lock:
            if "typology" not in self._c:
                T = None
                err = None
                os.environ.setdefault("FENCINGLY_WORK", str(self.work_dir))
                try:
                    from fencingly_v2.typology import Typology
                    out_dir = self.work_dir / "typology"
                    try:
                        if (out_dir / "typology_table.csv").is_file() and (out_dir / "typology.json").is_file():
                            T = Typology.load(out_dir)
                    except Exception as e:  # noqa: BLE001
                        err = repr(e)
                    if T is None:
                        MU = _load_external_matchup()
                        if MU is not None and hasattr(MU, "get_typology"):
                            try:
                                T = MU.get_typology(self.manifest())
                            except Exception as e:  # noqa: BLE001
                                err = repr(e)
                    if T is None:
                        T = Typology.build(self.manifest(), use_umap=False, save=False)
                        try:
                            T.save(out_dir)
                        except Exception:  # noqa: BLE001
                            pass
                except Exception as e:  # noqa: BLE001
                    err = repr(e)
                self._c["typology"] = (T, err)
            return self._c["typology"]

    # ----------------------------------------------------------------------------------------------- version de datos
    def data_version(self) -> dict:
        man, idx, tax, cs = self.manifest(), self.index(), self.taxonomy(), self.clip_stats()
        out: dict[str, Any] = {"work_dir": str(self.work_dir)}
        if len(man):
            yrs = pd.to_numeric(man["year"], errors="coerce")
            names = pd.concat([man["fotl_name"], man["fotr_name"]]).dropna()
            out["manifest"] = {"n_clips": int(len(man)), "n_label_ok": int(man["label_ok"].sum()) if "label_ok" in man.columns else None,
                               "n_fencers": int(names.nunique()), "n_tournaments": int(man["tournament_id"].nunique()),
                               "n_bouts": int(man["bout_id"].nunique()) if "bout_id" in man.columns else None,
                               "year_min": int(yrs.min()) if yrs.notna().any() else None, "year_max": int(yrs.max()) if yrs.notna().any() else None,
                               "file_mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(self.manifest_path.stat().st_mtime))}
            # 'datos hasta': ultimo torneo (ano/mes) presente en el manifiesto segun tournaments.csv
            tour = self.tournaments()
            until = None
            if len(tour) and {"tournament_id", "year", "month"} <= set(tour.columns):
                t = tour[tour["tournament_id"].isin(man["tournament_id"].unique())].copy()
                t["year"] = pd.to_numeric(t["year"], errors="coerce"); t["month"] = pd.to_numeric(t["month"], errors="coerce")
                t = t.dropna(subset=["year"])
                if len(t):
                    t = t.sort_values(["year", "month"], na_position="first").iloc[-1]
                    until = {"year": int(t["year"]), "month": (int(t["month"]) if pd.notna(t["month"]) else None),
                             "tournament_id": t["tournament_id"], "tournament_name": t.get("tournament_name"),
                             "label": (f"{int(t['month']):02d}/{int(t['year'])}" if pd.notna(t["month"]) else str(int(t["year"])))}
            if until is None and out["manifest"]["year_max"]:
                until = {"year": out["manifest"]["year_max"], "month": None, "label": str(out["manifest"]["year_max"])}
            out["data_until"] = until
            # version del dataset sellada por la Parte 1 (dataset_update.stamp): fecha de descarga del JSON, nº clips, hash
            dvp = self.work_dir / "data_version.json"
            if dvp.is_file():
                try:
                    dv = json.loads(dvp.read_text(encoding="utf-8"))
                    out["dataset_version"] = dv
                    period = (until or {}).get("label", "sin fecha de competición")
                    fetched = str(dv.get("json_date", ""))[:10] or "sin fecha"
                    out["footer"] = f"Competiciones hasta {period} · copia de datos {fetched} · versión {dv.get('version', 'sin versión')}"
                    out["snapshot_date"] = fetched
                except Exception:
                    pass
            last_tours = man.groupby("tournament_id").size().sort_values(ascending=False)
            out["top_tournaments"] = [{"tournament_id": k, "n_clips": int(v)} for k, v in last_tours.head(8).items()]
        else:
            out["manifest"] = None; out["data_until"] = None
        if len(idx):
            ok = idx["status"].isin(["ok", "cached"]) if "status" in idx.columns else pd.Series(True, index=idx.index)
            out["processed"] = {"n_clips": int(len(idx)), "n_ok": int(ok.sum()), "n_npz_files": len(list(self.npz_dir.glob("*.npz"))) if self.npz_dir.is_dir() else 0,
                                "last_ts": (str(idx["ts"].dropna().astype(str).max()) if "ts" in idx.columns and idx["ts"].notna().any() else None),
                                "n_two_lights": int((pd.to_numeric(idx.get("n_valid_lights"), errors="coerce") == 2).sum()) if "n_valid_lights" in idx.columns else None}
        else:
            out["processed"] = None
        out["taxonomy"] = {"n_clips": int(len(tax)), "n_types": int(tax["cluster_name"].nunique()) if "cluster_name" in tax.columns else 0} if len(tax) else None
        if len(cs):
            ncol = "fencer_name" if "fencer_name" in cs.columns else "name"
            vc = cs[ncol].value_counts() if ncol in cs.columns else pd.Series(dtype=int)
            out["clip_stats"] = {"n_rows": int(len(cs)), "n_fencers": int(len(vc)), "fencers_with_video_profile": [str(n) for n, c in vc.items() if c >= 30]}
        else:
            out["clip_stats"] = None
        model, meta = self.model()
        out["model"] = {"loaded": model is not None, "bundle": (str(self.bundle_zip) if self.bundle_zip else None),
                        "bundle_exists": bool(self.bundle_zip and self.bundle_zip.is_file()), "loaded_at": self.bundle_loaded_at,
                        "error": self.model_error, "meta": {k: v for k, v in (meta or {}).items() if k != "feature_names"},
                        "n_features": len((meta or {}).get("feature_names", []) or []) or (meta or {}).get("n_features")}
        out["pose_weights"] = self.pose_weights
        out["pose_weights_exists"] = bool(self.pose_weights and Path(self.pose_weights).is_file())
        out["fie_enabled"] = self.use_fie
        out["clips_dirs"] = [str(d) for d in self.clips_dirs]
        out["generated_files"] = sorted(p.name for p in self.work_dir.glob("*") if p.suffix.lower() in (".pdf", ".png") and
                                        (p.name.startswith(("dossier_", "pista_", "perfil_video_"))))
        out["api_version"] = API_VERSION
        out["uptime_s"] = round(time.time() - self.started, 1)
        return jsonable(out)


# =====================================================================================================================
# configuracion (env -> Store); server.py main() rellena los env desde argparse para que --reload funcione
# =====================================================================================================================
def _default_pose_weights(work_dir: Path) -> str | None:
    cands = []
    cfg = work_dir / "parte1_config.json"
    if cfg.is_file():
        try:
            cands.append(json.loads(cfg.read_text(encoding="utf-8")).get("pose_weights"))
        except Exception:
            pass
    cands += [str(HERE / "yolo11s-pose.pt"), str(HERE.parent.parent / "yolo11s-pose.pt"), str(work_dir / "yolo11s-pose.pt"), str(REPO / "yolo11s-pose.pt"), "yolo11s-pose.pt"]
    for c in cands:
        if c and Path(c).is_file():
            return c
    return None  # sin pesos locales no se inicia una descarga implícita


def build_store() -> Store:
    work = _cfg("FENCINGLY_WORK", str(HERE.parent.parent / "work" / "nb4"))
    bundle = _cfg("FENCINGLY_BUNDLE")
    if not bundle and (Path(work) / "model_bundle.zip").is_file():
        bundle = str(Path(work) / "model_bundle.zip")
    clips = [c for c in (_cfg("FENCINGLY_CLIPS", "") or "").split(os.pathsep) if c]
    if not clips:
        default_clips = Path(work).parent / "clips"
        if default_clips.is_dir():
            clips = [str(default_clips)]
    weights = _cfg("FENCINGLY_POSE_WEIGHTS") or _default_pose_weights(Path(work))
    npz_dirs = [path for path in (_cfg("FENCINGLY_NPZ_DIRS", "") or "").split(os.pathsep) if path]
    return Store(work, bundle, clips, weights, int(_cfg("FENCINGLY_POSE_IMGSZ", "640")), use_fie=_cfg("FENCINGLY_FIE", "1") != "0",
                 frontend_dist=_cfg("FENCINGLY_DIST"), manifest_path=_cfg("FENCINGLY_MANIFEST"), npz_dirs=npz_dirs)


from webapp_react.application_state import ApplicationState, WorkspaceContextMiddleware
from webapp_react.transfers import UploadLimitMiddleware

APP_STATE = ApplicationState(build_store() if __name__ != "__main__" else None)
STORE: Store = APP_STATE.proxy if __name__ != "__main__" else None  # type: ignore[assignment]  (en __main__ solo se lanza uvicorn)
STATE_DIR = Path(_cfg("FENCINGLY_STATE_DIR", str(REPO / "local_state"))).resolve()
PREPARED_WORKSPACES: dict[str, tuple[Store, dict]] = {}
DIST = Path(_cfg("FENCINGLY_DIST") or (HERE / "frontend" / "dist"))

# =====================================================================================================================
# app
# =====================================================================================================================
app = FastAPI(title="FENCINGLY web API", version=API_VERSION, description="Fencing analysis with explicit measurement provenance.")
app.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=5)
app.add_middleware(WorkspaceContextMiddleware, state=APP_STATE)
app.add_middleware(UploadLimitMiddleware)
app.add_middleware(CORSMiddleware, allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\])(:\d+)?$",
                   allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(HTTPException)
async def _http_exc(request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"error": exc.detail, "status": exc.status_code, "path": str(request.url.path)})


@app.exception_handler(Exception)
async def _any_exc(request: Request, exc: Exception):
    tb = traceback.format_exc(limit=6)
    return JSONResponse(status_code=500, content={"error": f"{type(exc).__name__}: {exc}", "status": 500, "path": str(request.url.path), "trace": tb[-1500:]})


def _resolve(name: str) -> str:
    man = STORE.manifest()
    if not len(man):
        raise HTTPException(503, "no hay manifiesto (manifest_foil.csv) en el work_dir")
    fx = STORE.fencer_index()
    exact = [candidate for candidate in fx.names if norm_name(candidate) == norm_name(name)] if fx else []
    hits = exact or [candidate for candidate, _ in fx.search(name, limit=200)] if fx else []
    if not hits:
        raise HTTPException(404, f"tirador no encontrado: {name!r}")
    if len(hits) != 1:
        raise HTTPException(409, "Nombre ambiguo: selecciona un tirador concreto de las sugerencias")
    return hits[0]


# ----------------------------------------------------------------------------------------------------- version / datos
@app.get("/api/version")
def api_version():
    return STORE.data_version()


@app.get("/api/health")
def api_health():
    return {"ok": True, "time": time.strftime("%Y-%m-%d %H:%M:%S")}


def _fie_read(method: str, *args, **kwargs):
    from fencingly_v2.fie_tournaments import FIETournamentError, FIEOfflineError
    try:
        client = STORE.tournament_client()
        with STORE._tournament_lock:
            return getattr(client, method)(*args, **kwargs)
    except FIEOfflineError as exc:
        raise HTTPException(503, f"FIE data unavailable offline: {exc.code}") from exc
    except FIETournamentError as exc:
        raise HTTPException(502, {"code": exc.code, "message": str(exc), "details": exc.details}) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/fie/events")
def api_fie_events(season: int = Query(2026, ge=1900, le=2100), weapon: str | None = "F", gender: str | None = None,
                   category: str | None = "S", type_: str | None = Query(None, alias="type")):
    return _fie_read("calendar", season, weapon=weapon, gender=gender, category=category, type_=type_, max_pages=20)


def _event_page(event: dict, collection: str, offset: int, limit: int, phase: str | None = None):
    fields = {"entries", "results", "bouts", "team_matches", "relays", "pool_results"}
    if collection not in fields:
        raise HTTPException(422, "Unknown event record collection")
    records = event.get(collection) or []
    if phase is not None:
        records = [record for record in records if str(record.get("phase")) == phase]
    out = {key: event.get(key) for key in ("schema", "kind", "event", "coverage", "warnings", "sources", "documents", "statistics") if key in event}
    out["counts"] = {key: len(event.get(key) or []) for key in fields}
    out["record_page"] = {"collection": collection, "phase": phase, "offset": offset, "limit": limit, "total": len(records),
                           "items": records[offset:offset + limit], "has_more": offset + limit < len(records)}
    return out


@app.get("/api/fie/event")
def api_fie_event(season: int, competition_id: int, tournament_id: int | None = None, collection: str = "bouts",
                  offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200), phase: str | None = None):
    event = _fie_read("event", season, tournament_id, competition_id, max_pages=20)
    return _event_page(event, collection, offset, limit, phase)


@app.get("/api/fie/events/{season}/{tournament_id}/{competition_id}")
def api_fie_event_route(season: int, tournament_id: int, competition_id: int, collection: str = "bouts",
                        offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200)):
    return api_fie_event(season, competition_id, tournament_id, collection, offset, limit)


@app.get("/api/fie/event/export")
def api_fie_event_export(season: int, competition_id: int, tournament_id: int | None = None):
    event = _fie_read("event", season, tournament_id, competition_id, max_pages=20)
    return JSONResponse(event, headers={"Content-Disposition": f'attachment; filename="FIE_{season}_{competition_id}.json"'})


@app.get("/api/data/summary")
def api_data_summary():
    man, idx = STORE.manifest(), STORE.index()
    out: dict[str, Any] = {}
    if len(man):
        by_year = man.groupby("year").agg(clips=("clip_id", "size"), ok=("label_ok", "sum") if "label_ok" in man.columns else ("clip_id", "size"),
                                          tournaments=("tournament_id", "nunique"), bouts=("bout_id", "nunique")).reset_index()
        out["manifest_by_year"] = by_year
        if "flag" in man.columns:
            out["manifest_flags"] = man["flag"].value_counts().rename_axis("flag").reset_index(name="n")
        if "comp_type_es" in man.columns:
            out["manifest_by_comp_type"] = man.groupby("comp_type_es").agg(clips=("clip_id", "size"), tournaments=("tournament_id", "nunique")).reset_index().sort_values("clips", ascending=False)
        if "gender" in man.columns:
            out["manifest_by_gender"] = man["gender"].fillna("?").value_counts().rename_axis("gender").reset_index(name="n")
        if "touch" in man.columns:
            out["touch_balance"] = man["touch"].value_counts().rename_axis("touch").reset_index(name="n")
        top = pd.concat([man["fotl_name"], man["fotr_name"]]).value_counts().head(15)
        out["top_fencers"] = [{"name": k, "touches": int(v)} for k, v in top.items()]
        if {"country", "tournament_id"} <= set(man.columns):
            out["manifest_by_country"] = man.groupby("country").agg(clips=("clip_id", "size"), tournaments=("tournament_id", "nunique")).reset_index().sort_values("clips", ascending=False).head(20)
    if len(idx):
        out["processed_status"] = idx["status"].value_counts().rename_axis("status").reset_index(name="n") if "status" in idx.columns else None
        ok = idx[idx["status"].isin(["ok", "cached"])] if "status" in idx.columns else idx
        if len(ok):
            agg = {"clips": ("clip_id", "size")}
            if "n_valid_lights" in ok.columns:
                agg["two_lights"] = ("n_valid_lights", lambda s: int((pd.to_numeric(s, errors="coerce") == 2).sum()))
            if "coverage_L" in ok.columns:
                agg["coverage_L"] = ("coverage_L", "mean")
            if "coverage_R" in ok.columns:
                agg["coverage_R"] = ("coverage_R", "mean")
            out["processed_by_tournament"] = ok.groupby("tournament_id").agg(**agg).reset_index()
            A = _opt("analytics")
            if A is not None and hasattr(A, "first_light_stats"):
                try:
                    out["first_light_stats"] = A.first_light_stats(idx)
                except Exception as e:  # noqa: BLE001
                    out["first_light_stats_error"] = repr(e)
            if "dt_ms" in ok.columns:
                dt = pd.to_numeric(ok["dt_ms"], errors="coerce").dropna()
                if len(dt):
                    hist, edges = np.histogram(dt.abs().clip(upper=400), bins=[0, 40, 80, 120, 160, 200, 300, 400])
                    out["dt_hist"] = [{"bin": f"{int(a)}-{int(b)}", "n": int(n)} for a, b, n in zip(edges[:-1], edges[1:], hist)]
    return jsonable(out)


# ----------------------------------------------------------------------------------------------------- tiradores
@app.get("/api/fencers")
def api_fencers(q: str = Query("", description="nombre parcial"), limit: int = Query(20, ge=1, le=200)):
    fx = STORE.fencer_index()
    if fx is None:
        return {"query": q, "results": []}
    if not q.strip():
        hits = [(str(n), int(c)) for n, c in fx.counts.head(limit).items()]
    else:
        hits = fx.search(q, limit=limit)

    def hit(n: str, c: int) -> dict:
        m = STORE.fencer_meta(n)
        return {"name": n, "touches": int(c), "country": m["country"], "flag": m["flag"], "gender": m["gender"], "hand": m["hand"], "rank": m["rank"],
                "has_photo": STORE.has_photo_cached(n)}
    return {"query": q, "results": [hit(n, c) for n, c in hits]}


@app.get("/api/fencers/{name}/photo")
def api_fencer_photo(name: str):
    """Foto del perfil FIE (static.fie.org) descargada una vez y cacheada en work_dir/fie_cache/photos/. 404 si no hay."""
    real = _resolve(name)
    p = STORE.photo_path(real)
    if p is None:
        raise HTTPException(404, f"sin foto FIE para {real}")
    media = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp", ".gif": "image/gif"}.get(p.suffix.lower(), "application/octet-stream")
    return FileResponse(str(p), media_type=media, headers={"Cache-Control": "public, max-age=604800"})


@app.get("/api/fencers/{name}/similar")
def api_fencer_similar(name: str, k: int = Query(6, ge=1, le=30)):
    """Tiradores parecidos (vecinos en el espacio de rasgos estandarizados de la tipologia, mismo genero) + tipo del tirador."""
    real = _resolve(name)
    T, err = STORE.typology()
    out: dict[str, Any] = {"name": real, "k": k, "similar": [], "type": None, "available": False}
    if T is None:
        out["error"] = err or "tipologia no disponible"
        return out
    try:
        ft = T.fencer_type(real)
        out["type"] = {kk: ft.get(kk) for kk in ("gender", "cluster", "cluster_name", "cluster_size", "own_descriptors", "video_descriptors", "touches", "n_bouts", "n_clips")}
    except KeyError as e:
        out["error"] = str(e)
        return out
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)
        return out
    try:
        sim = T.similar_fencers(real, k=k)
        rows = []
        for n, r in sim.iterrows():
            m = STORE.fencer_meta(str(n))
            rows.append({"name": str(n), "distance": _num(r.get("distance")), "n_shared_features": _num(r.get("n_shared_features")),
                         "feature_coverage": _num(r.get("feature_coverage")), "cluster": (int(r["cluster"]) if pd.notna(r.get("cluster")) else None),
                         "cluster_name": (r.get("cluster_name") if isinstance(r.get("cluster_name"), str) else None),
                         "touches": (int(r["touches"]) if pd.notna(r.get("touches")) else None), "touch_win_pct": _num(r.get("touch_win_pct")),
                         "height": _num(r.get("height")), "age": (int(r["age"]) if pd.notna(r.get("age")) else None),
                         "hand": (r.get("hand") if isinstance(r.get("hand"), str) else m["hand"]),
                         "country": (r.get("country") if isinstance(r.get("country"), str) else m["country"]),
                         "flag": iso2_from(r.get("country") if isinstance(r.get("country"), str) else None) or m["flag"],
                         "has_photo": STORE.has_photo_cached(str(n)),
                         "same_type": bool(out["type"] and pd.notna(r.get("cluster")) and int(r["cluster"]) == out["type"]["cluster"])})
        out["similar"] = rows
        out["available"] = True
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)
    return jsonable(out)


def _ranking_view(profile: dict | None) -> dict:
    from fencingly_v2.ranking_context import athlete_context
    context = athlete_context(profile, type_="I")
    rank = context["current_rank"]
    source = rank["source"]
    current = {key: rank.get(key) for key in ("rank", "season", "category", "weapon", "gender", "kind")}
    current.update(as_of_date=rank.get("effective_date"), fetched_at=source.get("fetched_at"),
                   source_url=source.get("source_url"), label="Clasificación publicada por FIE; no es el ranking histórico del asalto")
    warnings = ["El ranking es ordinal, no una probabilidad de ganar.",
                "No se aplica una clasificación actual a combates antiguos sin una fecha de vigencia verificable."]
    if source.get("fetched_at") is None:
        warnings.append("Copia de FIE sin fecha de consulta verificable; se mantiene la temporada publicada.")
    return {"available": rank.get("rank") is not None, "current": current, "historical_available": False,
            "warnings": warnings, "validation": context}


def _profile(name: str) -> dict:
    man = STORE.manifest()
    index = STORE.index()
    STORE.clip_stats()
    STORE.taxonomy()
    if name in STORE._profile_cache:
        return STORE._profile_cache[name]
    FS, TN = _opt("fencer_stats"), _opt("tournaments")
    fx = STORE.fencer_index()
    clips = fx.clips_of(name)
    yrs = pd.to_numeric(clips["year"], errors="coerce")
    out: dict[str, Any] = {"name": name, "clips_summary": {
        "n_touches": int(len(clips)), "n_tournaments": int(clips["tournament_id"].nunique()), "n_bouts": int(clips["bout_id"].nunique()) if "bout_id" in clips.columns else None,
        "touch_win_pct": float(clips["won"].mean()) if clips["won"].notna().any() else None,
        "n_single_labeled": int(clips["won"].notna().sum()), "n_double": int(clips["touch"].eq("double").sum()),
        "year_min": int(yrs.min()) if yrs.notna().any() else None,
        "year_max": int(yrs.max()) if yrs.notna().any() else None,
        "n_left": int((clips["side"] == "left").sum()), "n_right": int((clips["side"] == "right").sum()),
        "gender": (clips["gender"].dropna().mode().iloc[0] if "gender" in clips.columns and clips["gender"].notna().any() else None),
        "n_opponents": int(clips["opponent"].nunique())}}
    if FS is not None:
        try:
            from fencingly_v2.psychology import scoped_profile
            prof = scoped_profile(man, name)
            prof = FS.to_jsonable(prof) if hasattr(FS, "to_jsonable") else prof
            out["profile"] = prof
            out["markdown"] = FS.profile_markdown(prof) if hasattr(FS, "profile_markdown") else None
            out["metric_labels"] = [{"key": k, "label": lab, "higher_is_better": hib} for k, lab, hib in getattr(FS, "PCT_METRICS", [])]
        except Exception as e:  # noqa: BLE001
            out["profile"] = None; out["profile_error"] = repr(e)
    if TN is not None:
        try:
            man_t = man if "comp_type" in man.columns else TN.annotate(man, TN.TOURNAMENTS_CSV)
            out["by_comp_type"] = TN.fencer_by_tournament_type(man_t, name).reset_index()
            out["by_country"] = TN.fencer_by_country(man_t, name).reset_index().head(15)
        except Exception as e:  # noqa: BLE001
            out["tournaments_error"] = repr(e)
    # video stats agregadas (clip_stats) si existen
    cs = STORE.clip_stats(); CS = _opt("clip_stats")
    ncol = "fencer_name" if "fencer_name" in cs.columns else "name"
    if len(cs) and ncol in cs.columns:
        mine = cs[cs[ncol] == name]
        out["video_n_clips"] = int(mine["clip_id"].nunique()) if len(mine) else 0
        if len(mine) and CS is not None and hasattr(CS, "aggregate_fencer"):
            try:
                out["video_aggregate"] = CS.aggregate_fencer(cs, name)
            except Exception as e:  # noqa: BLE001
                out["video_aggregate_error"] = repr(e)
    else:
        out["video_n_clips"] = 0
    out["video_files"] = _video_files(name)
    fie = STORE.fie_info(name)
    out["fie"] = fie
    out["ranking_context"] = _ranking_view(fie)
    # foto FIE via el backend (cache en disco) + bandera ISO2 + pais aunque no haya red (fie_attributes.csv)
    meta = STORE.fencer_meta(name)
    from urllib.parse import quote
    out["photo_url"] = f"/api/fencers/{quote(name)}/photo" if (fie or {}).get("image") else None
    out["country"] = (fie or {}).get("countryCode") or meta["country"]
    out["flag"] = iso2_from((fie or {}).get("flag")) or meta["flag"]
    out["meta"] = meta
    from fencingly_v2.evidence_metrics import profile_evidence
    bouts = FS.bouts_table(man) if FS is not None else pd.DataFrame()
    mine = bouts[(bouts["left"] == name) | (bouts["right"] == name)] if {"left", "right"} <= set(bouts.columns) else bouts
    out["evidence"] = profile_evidence(clips, index, mine)
    out = jsonable(out)
    STORE._profile_cache[name] = out
    return out


def _video_files(name: str) -> dict:
    s = slug(name)
    files = {}
    for key, fn in (("piste_png", f"pista_{s}.png"), ("video_profile_png", f"perfil_video_{s}.png"), ("video_profile_json", f"perfil_video_{s}.json"),
                    ("dossier_pdf", f"dossier_{s}.pdf")):
        p = STORE.report_dir / fn
        files[key] = f"/files/{fn}" if p.is_file() else None
    return files


def _profile_light(name: str) -> dict:
    from fencingly_v2 import fencer_stats as FS
    from fencingly_v2.evidence_metrics import profile_evidence
    from urllib.parse import quote
    man = STORE.manifest()
    clips = STORE.fencer_index().clips_of(name)
    selected = man[man.fotl_name.eq(name) | man.fotr_name.eq(name)]
    bouts = FS.bouts_table(selected)
    index = STORE.index()
    processed = index[index.clip_id.isin(clips.clip_id) & index.status.isin(["ok", "cached"])] if {"clip_id", "status"} <= set(index) else index.iloc[:0]
    years = pd.to_numeric(clips["year"], errors="coerce")
    fie = STORE.fie_info(name)
    metadata = STORE.fencer_meta(name)
    out = {"name": name, "profile": None, "detail": False, "clips_summary": {
        "n_touches": len(clips), "n_tournaments": int(clips.tournament_id.nunique()), "n_bouts": len(bouts),
        "n_single_labeled": int(clips.won.notna().sum()), "touch_win_pct": float(clips.won.mean()) if clips.won.notna().any() else None,
        "n_double": int(clips.touch.eq("double").sum()), "n_left": int(clips.side.eq("left").sum()), "n_right": int(clips.side.eq("right").sum()),
        "year_min": int(years.min()) if years.notna().any() else None, "year_max": int(years.max()) if years.notna().any() else None,
        "gender": metadata.get("gender"), "n_opponents": int(clips.opponent.nunique())},
        "video_n_clips": int(processed.clip_id.nunique()) if "clip_id" in processed else 0, "video_files": {}, "metric_labels": [],
        "fie": fie, "meta": metadata, "ranking_context": _ranking_view(fie), "country": (fie or {}).get("countryCode") or metadata.get("country"),
        "flag": metadata.get("flag"), "photo_url": f"/api/fencers/{quote(name)}/photo" if STORE.has_photo_cached(name) else None,
        "evidence": profile_evidence(clips, index, bouts)}
    return jsonable(out)


@app.get("/api/fencers/{name}/profile")
def api_fencer_profile(name: str, refresh: bool = False, detail: bool = True):
    real = _resolve(name)
    if refresh:
        STORE._profile_cache.pop(real, None)
    return _profile(real) if detail else _profile_light(real)


def _analysis_call(function, *args, **kwargs):
    try:
        return function(STORE, *args, **kwargs)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(503, "Analysis module is not available") from exc


@app.get("/api/fencers/{name}/analysis")
def api_fencer_analysis(name: str, tournament_id: str | None = None, opponent: str | None = None, bout_id: str | None = None,
                        weapon: str | None = None, gender: str | None = None, bout_format: str | None = None, statistics_scope: str | None = None):
    from webapp_react.analysis_service import profile_analysis
    real = _resolve(name)
    filters = {key: value for key, value in {"tournament_id": tournament_id, "opponent": opponent, "bout_id": bout_id,
               "weapon": weapon, "gender": gender, "bout_format": bout_format, "statistics_scope": statistics_scope}.items() if value is not None}
    data, key = _analysis_call(profile_analysis, real, filters)
    return JSONResponse(data, headers={"X-Analysis-Key": key})


def _blade_roots():
    return [(STORE.work_dir / "analysis" / "blades", "workspace"), (REPO / "data" / "blade_examples_v2", "reference_example"),
            (REPO / "data" / "blade_examples", "reference_example")]


def _blade_source(clip_id):
    from fencingly_v2 import blade_artifacts as BA
    if not isinstance(clip_id, str) or not BA.ID.fullmatch(clip_id):
        raise HTTPException(400, "Invalid blade clip ID")
    for root, origin in _blade_roots():
        if (root / clip_id / "evidence.json").exists():
            return root, origin
    raise FileNotFoundError("No local blade review artifact")


@app.get("/api/blade-reviews")
def api_blade_reviews():
    from fencingly_v2 import blade_artifacts as BA
    reviews, seen = [], set()
    for root, origin in _blade_roots():
        for path in sorted(root.glob("*/evidence.json")):
            clip_id = path.parent.name
            if clip_id in seen or len(reviews) >= 100:
                continue
            seen.add(clip_id)
            try:
                data, _ = BA.read(root, clip_id)
                reviews.append({"clip_id": clip_id, "available": True, "artifact_origin": origin,
                                "actor_labels": data["source"].get("actor_labels", []), "n_frames": len(data["frames"]), "human_verified": False})
            except (ValueError, OSError, RecursionError) as error:
                reviews.append({"clip_id": clip_id, "available": False, "artifact_origin": origin, "error": str(error), "human_verified": False})
    return {"reviews": reviews, "limit": 100, "scope": "experimental_image_reviews_not_sporting_validation"}


@app.get("/api/clips/{clip_id}/blades")
def api_clip_blades(clip_id: str):
    from fencingly_v2 import blade_artifacts as BA
    try:
        root, origin = _blade_source(clip_id)
        data, _ = BA.read(root, clip_id)
    except FileNotFoundError:
        return {"available": False, "clip_id": clip_id, "reason": "No local blade evidence; missing is not zero weapon use"}
    except (ValueError, OSError, RecursionError) as error:
        raise HTTPException(409, f"Blade artifact rejected: {error}") from error
    data.update(available=True, artifact_origin=origin)
    data["frames"] = [{**row, "image_url": f"/api/clips/{clip_id}/blade-frame/{row['frame_index']}?revision={data['artifact_sha256']}"} for row in data["frames"]]
    return jsonable(data)


@app.get("/api/clips/{clip_id}/blade-frame/{frame_index}")
def api_blade_frame(clip_id: str, frame_index: int, revision: str | None = None):
    from fencingly_v2 import blade_artifacts as BA
    try:
        root, _ = _blade_source(clip_id)
        path = BA.frame_path(root, clip_id, frame_index, revision)
    except FileNotFoundError as error:
        raise HTTPException(404, str(error)) from error
    except (ValueError, OSError, RecursionError) as error:
        raise HTTPException(409, f"Blade image rejected: {error}") from error
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600", "X-Content-Type-Options": "nosniff"})


@app.get("/api/clips/{clip_id}/motion")
def api_clip_motion(clip_id: str):
    from webapp_react.analysis_service import clip_motion
    data, key = _analysis_call(clip_motion, clip_id)
    return JSONResponse(data, headers={"X-Analysis-Key": key})


@app.get("/api/bout-analysis")
def api_bout_analysis(bout_id: str, fencer: str):
    from webapp_react.analysis_service import bout_analysis
    data, key = _analysis_call(bout_analysis, bout_id, _resolve(fencer))
    return JSONResponse(data, headers={"X-Analysis-Key": key})


def _pdf_options(weapon: str | None = None, gender: str | None = None, bout_format: str | None = None, statistics_scope: str | None = None,
                 tournament_id: str | None = None, sample_opponent: str | None = None, sample_bout_id: str | None = None, analysis_scope: str = "auto"):
    if analysis_scope not in {"auto", "all"}:
        raise HTTPException(422, "Unknown PDF scope selection")
    filters = {key: value for key, value in {"weapon": weapon, "gender": gender, "bout_format": bout_format, "statistics_scope": statistics_scope,
               "tournament_id": tournament_id, "opponent": sample_opponent, "bout_id": sample_bout_id}.items() if value not in (None, "")}
    return {"filters": filters, "selection": analysis_scope}


def _analysis_pdf_response(name: str, opponent: str | None = None, bout_id: str | None = None, clip_id: str | None = None, *, filters=None, selection="auto"):
    from webapp_react.analysis_service import pdf_profile, bout_analysis, clip_motion
    from fencingly_v2.analysis_pdf import build_analysis_pdf
    real = _resolve(name)
    payload, profile_key = _analysis_call(pdf_profile, real, filters, selection)
    rival_filters = {key: value for key, value in payload.get("filters", {}).items() if key in {"weapon", "gender", "bout_format", "statistics_scope"}}
    rival, rival_key = _analysis_call(pdf_profile, _resolve(opponent), rival_filters, selection) if opponent else (None, None)
    bout, bout_key = _analysis_call(bout_analysis, bout_id, real) if bout_id else (None, None)
    motion, motion_key = _analysis_call(clip_motion, clip_id) if clip_id else (None, None)
    repository = STORE.analysis_repository()
    signature = repository.fingerprint("analysis_pdf", {"profile": profile_key, "rival": rival_key, "bout": bout_key, "motion": motion_key,
                                       "language": "es", "scope_selection": payload["provenance"]["pdf_scope_selection"]}, [])
    directory = STORE.cache_dir / "analysis_reports"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"ficha_{safe_slug(real)[:48]}_{signature[:16]}.pdf"
    with STORE._judge_lock:
        if not path.is_file():
            build_analysis_pdf(payload, path, motion_payload=motion, bout_payload=bout, matchup_payload=rival, language="es")
    return FileResponse(str(path), media_type="application/pdf", filename=f"FENCINGLY_{safe_slug(real)[:48]}.pdf", headers={"X-Analysis-Key": profile_key})


@app.get("/api/fencers/{name}/analysis.pdf")
def api_analysis_pdf(name: str, opponent: str | None = None, bout_id: str | None = None, clip_id: str | None = None, options: Annotated[dict | None, Depends(_pdf_options)] = None):
    return _analysis_pdf_response(name, opponent, bout_id, clip_id, **(options or {}))


@app.get("/api/fencers/{name}/clips")
def api_fencer_clips(name: str, limit: int = Query(400, ge=1, le=5000), only_local: bool = False):
    real = _resolve(name)
    fx = STORE.fencer_index()
    clips = fx.clips_of(real)
    tax = STORE.taxonomy()
    cols = [c for c in ("clip_id", "year", "tournament_id", "tournament_name", "city", "country", "comp_type_es", "opponent", "side", "left_score", "right_score",
                        "touch", "won", "download_url", "bout_id", "phrase_idx", "flag", "label_ok", "gender") if c in clips.columns]
    sort_cols = [c for c in ("year", "tournament_id", "bout_id", "phrase_idx") if c in clips.columns]
    ct = clips.sort_values(sort_cols, ascending=[c not in ("year", "tournament_id") for c in sort_cols], na_position="last")[cols]
    if len(tax) and "cluster_name" in tax.columns:
        # v2_label_scorer/v2_label_loser: tipo de tocado v2 (taxonomy_v2) para el filtro de la pestana Videos
        tcols = [c for c in ("clip_id", "cluster_name", "cluster", "rule_label", "action_type", "footwork", "distance", "tempo", "lights", "scorer_side",
                             "v2_label_scorer", "v2_label_loser", "v2_role", "v2_confidence") if c in tax.columns]
        ct = ct.merge(tax[tcols].drop_duplicates("clip_id"), on="clip_id", how="left")
    FS = _opt("fencer_stats")
    if FS is not None and "bout_id" in ct:
        bouts = FS.bouts_table(STORE.manifest())
        format_cols = [c for c in ("bout_id", "bout_format", "format_source", "complete", "target_score", "statistics_scope") if c in bouts]
        if "bout_id" in format_cols:
            ct = ct.merge(bouts[format_cols].drop_duplicates("bout_id"), on="bout_id", how="left")
    idx = STORE.index()
    processed = set(idx.loc[idx.status.isin(("ok", "cached")), "clip_id"].astype(str)) if {"status", "clip_id"} <= set(idx.columns) else set()
    rows = []
    for r in ct.to_dict("records"):
        url, local = STORE.video_url(str(r["clip_id"]), r.get("download_url"))
        if only_local and not local:
            continue
        r["video_url"] = url; r["local"] = local; r["processed"] = str(r["clip_id"]) in processed
        rows.append(r)
        if len(rows) >= limit:
            break
    return jsonable({"name": real, "n_total": int(len(ct)), "n_local": int(sum(1 for r in rows if r["local"])), "clips": rows})


@app.get("/api/fencers/{name}/video")
def api_fencer_video(name: str, compute: bool = Query(True, description="calcular perfil/pista si faltan y hay >= 30 clips")):
    real = _resolve(name)
    cs, tax = STORE.clip_stats(), STORE.taxonomy()
    ncol = "fencer_name" if "fencer_name" in cs.columns else "name"
    n = int(cs.loc[cs[ncol] == real, "clip_id"].nunique()) if len(cs) and ncol in cs.columns else 0
    files = _video_files(real)
    out: dict[str, Any] = {"name": real, "n_clips_video": n, "min_clips": 30, "available": n >= 30, "files": files, "profile": None, "notes": []}
    s = slug(real)
    pj = STORE.report_dir / f"perfil_video_{s}.json"
    if pj.is_file():
        try:
            out["profile"] = json.loads(pj.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            out["notes"].append(f"perfil json ilegible: {e!r}")
    if n >= 30 and compute:
        FVP = _opt("fencer_video_profile"); PV = _opt("piste_viz")
        if out["profile"] is None and FVP is not None:
            try:
                prof = FVP.video_profile(real, cs, tax if len(tax) else None)
                if prof:
                    pj.write_text(json.dumps(jsonable(prof), ensure_ascii=False, indent=1), encoding="utf-8")
                    out["profile"] = jsonable(prof)
                    if hasattr(FVP, "plot_video_profile"):
                        FVP.plot_video_profile(prof, STORE.report_dir / f"perfil_video_{s}.png")
            except Exception as e:  # noqa: BLE001
                out["notes"].append(f"video_profile: {e!r}")
        if files.get("piste_png") is None and PV is not None and STORE.npz_dir.is_dir():
            try:
                idx_csv = STORE.npz_dir / "index.csv"
                pos = PV.collect_positions(idx_csv, STORE.npz_dir, None, detect_center=False, verbose=False, cache=STORE.report_dir / "positions.pkl")
                PV.fencer_dashboard(cs, real, STORE.report_dir / f"pista_{s}.png", positions=pos)
            except Exception as e:  # noqa: BLE001
                out["notes"].append(f"piste: {e!r}")
        out["files"] = _video_files(real)
    if out["profile"] is not None and hasattr(_opt("fencer_video_profile"), "video_profile_markdown"):
        try:
            out["markdown"] = _opt("fencer_video_profile").video_profile_markdown(out["profile"])
        except Exception:
            pass
    return jsonable(out)


def _simple_card_pdf(name: str, prof: dict, out_pdf: Path) -> Path:
    """Ficha de una pagina (fallback si dossier.py no esta o falla)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    FS = _opt("fencer_stats")
    with PdfPages(out_pdf) as pdf:
        if FS is not None and prof.get("profile"):
            fig = FS.plot_profile(prof["profile"])
            pdf.savefig(fig); plt.close(fig)
        fig = plt.figure(figsize=(8.27, 11.69)); fig.text(0.05, 0.95, f"Ficha: {name}", fontsize=18, weight="bold")
        cs = prof.get("clips_summary", {})
        lines = [f"Tocados: {cs.get('n_touches')}  |  torneos: {cs.get('n_tournaments')}  |  anos: {cs.get('year_min')}-{cs.get('year_max')}",
                 f"% tocados ganados: {100 * (cs.get('touch_win_pct') or 0):.1f}%  |  rivales: {cs.get('n_opponents')}"]
        md = (prof.get("markdown") or "")[:3500]
        fig.text(0.05, 0.9, "\n".join(lines), fontsize=10, va="top")
        fig.text(0.05, 0.85, md, fontsize=6.5, va="top", family="monospace", wrap=True)
        pdf.savefig(fig); plt.close(fig)
    return out_pdf


@app.get("/api/fencers/{name}/card.pdf")
def api_fencer_card(name: str, refresh: bool = False, theme: str = "dark", options: Annotated[dict | None, Depends(_pdf_options)] = None):
    if theme == "dark":
        return _analysis_pdf_response(name, **(options or {}))
    if theme != "legacy":
        raise HTTPException(422, "Unknown report theme")
    real = _resolve(name)
    s = slug(real)
    out_pdf = STORE.report_dir / f"dossier_{s}.pdf"
    if out_pdf.is_file() and not refresh:
        return FileResponse(str(out_pdf), media_type="application/pdf", filename=f"dossier_{s}.pdf")
    DO = _opt("dossier")
    man = STORE.manifest(); cs = STORE.clip_stats(); tx = STORE.taxonomy()
    err = None
    if DO is not None:
        try:
            with STORE._judge_lock:  # matplotlib no es thread-safe: serializamos los procesos pesados
                DO.build_dossier(real, man, str(out_pdf), clip_stats_df=cs if len(cs) else None, taxonomy_df=tx if len(tx) else None, fie_info=STORE.fie_info(real))
        except Exception as e:  # noqa: BLE001
            err = repr(e)
    if not out_pdf.is_file():
        try:
            with STORE._judge_lock:
                _simple_card_pdf(real, _profile(real), STORE.report_dir / f"ficha_{s}.pdf")
            return FileResponse(str(STORE.report_dir / f"ficha_{s}.pdf"), media_type="application/pdf", filename=f"ficha_{s}.pdf",
                                headers={"X-Fallback": "ficha", "X-Dossier-Error": (err or "")[:200]})
        except Exception as e:  # noqa: BLE001
            raise HTTPException(500, f"no se pudo generar el PDF: dossier={err} ficha={e!r}")
    return FileResponse(str(out_pdf), media_type="application/pdf", filename=f"dossier_{s}.pdf")


# ----------------------------------------------------------------------------------------------------- ficha vertical (movil)
@app.get("/api/fencers/{name}/ficha.pdf")
def api_fencer_ficha(name: str, opponent: str | None = Query(None), refresh: bool = Query(False), theme: str = "dark",
                     bout_id: str | None = None, clip_id: str | None = None, options: Annotated[dict | None, Depends(_pdf_options)] = None):
    """Ficha VERTICAL (A4 portrait, para el movil): identidad + FIE + tipo de tirador, fuertes/debiles, video, rivales y duelo opcional."""
    if theme == "dark":
        return _analysis_pdf_response(name, opponent, bout_id, clip_id, **(options or {}))
    if theme != "legacy":
        raise HTTPException(422, "Unknown report theme")
    real = _resolve(name); s_ = slug(real)
    out_pdf = STORE.report_dir / (f"ficha_{s_}_vs_{slug(_resolve(opponent))}.pdf" if opponent else f"ficha_{s_}.pdf")
    if refresh or not out_pdf.is_file():
        CP = _opt("card_pdf")
        if CP is None:
            raise HTTPException(500, "modulo card_pdf no disponible")
        dv = None
        dvp = STORE.work_dir / "data_version.json"
        if dvp.is_file():
            try:
                dv = json.loads(dvp.read_text(encoding="utf-8"))
            except Exception:
                dv = None
        try:
            with STORE._judge_lock:
                CP.build_card(real, STORE.manifest(), str(out_pdf), opponent=(_resolve(opponent) if opponent else None), data_version=dv)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(500, f"no se pudo generar la ficha: {e!r}")
    return FileResponse(str(out_pdf), media_type="application/pdf", filename=out_pdf.name)


# ----------------------------------------------------------------------------------------------------- ficha de entrenador
@app.get("/api/fencers/{name}/coach")
def api_fencer_coach(name: str, compute: bool = Query(True)):
    """Ficha de entrenador (pies + mano + distancia vs poblacion) si el tirador tiene >= 30 clips procesados."""
    real = _resolve(name)
    s_ = slug(real)
    png = STORE.report_dir / f"coach_{s_}.png"; js = STORE.report_dir / f"coach_{s_}.json"
    out: dict[str, Any] = {"name": real, "available": False, "png_url": None, "summary": None, "min_clips": 30}
    if not png.is_file() and compute:
        try:
            CP = _opt("coach_panel")
            if CP is not None:
                with STORE._judge_lock:
                    vs_csv = STORE.report_dir / "video_stats.csv"
                    vs = CP.build_video_stats(str(STORE.npz_dir), str(STORE.npz_dir / "index.csv"), cache_csv=str(vs_csv), verbose=False)
                    vs = CP.add_derived(CP.fill_gender(vs))
                    summ = CP.coach_summary(vs, real, min_clips=30)
                    if summ:
                        CP.plot_coach_panel(summ, str(png)); js.write_text(json.dumps(summ, default=str, ensure_ascii=False), encoding="utf-8")
                    else:
                        out["reason"] = "menos de 30 clips procesados"
        except Exception as e:  # noqa: BLE001
            out["error"] = repr(e)
    if png.is_file():
        out.update({"available": True, "png_url": f"/files/{png.name}"})
        if js.is_file():
            try:
                out["summary"] = json.loads(js.read_text(encoding="utf-8"))
            except Exception:
                pass
    return out


# ----------------------------------------------------------------------------------------------------- duelo
def _load_external_matchup():
    """fencingly_v2.matchup (tipologia + duelo) si esta disponible."""
    try:
        from fencingly_v2 import matchup as mod  # type: ignore
        return mod
    except Exception:
        return None


def _direct_bouts(man: pd.DataFrame, a: str, b: str) -> list[dict]:
    FS = _opt("fencer_stats")
    rows = []
    try:
        bt = FS.bouts_table(man) if FS is not None else None
    except (KeyError, ValueError):
        bt = None
    if bt is not None and len(bt):
        sel = bt[((bt["left"] == a) & (bt["right"] == b)) | ((bt["left"] == b) & (bt["right"] == a))]
        for r in sel.to_dict("records"):
            a_left = r["left"] == a
            la, lb = ("left", "right") if a_left else ("right", "left")
            complete = str(r.get("complete", "")).lower() in ("true", "1")
            winner = r.get("winner") if complete and r.get("winner") in (a, b) else None
            seq = str(r.get("seq") or "")
            known = str(r.get("known") or "0" * len(seq))
            rows.append({"bout_id": r["bout_id"], "tournament_id": r["tournament_id"], "year": r.get("year"),
                         "score_a": _num(r.get(f"final_{la}")), "score_b": _num(r.get(f"final_{lb}")),
                         "start_score_a": _num(r.get(f"start_{la}")), "start_score_b": _num(r.get(f"start_{lb}")),
                         "touches_a": _num(r.get("L_touches_for" if a_left else "R_touches_for")),
                         "touches_b": _num(r.get("R_touches_for" if a_left else "L_touches_for")),
                         "winner": winner, "n_touches": r.get("n_touches"),
                         "seq": seq if a_left else seq.translate(str.maketrans("LR", "RL")), "known": known,
                         "sequence_is_observed": bool(seq and len(known) == len(seq) and set(known) <= {"1"}),
                         "format": r.get("format", "unknown"), "bout_format": r.get("bout_format", "unknown"),
                         "format_source": r.get("format_source", "unknown"), "complete": complete,
                         "completion_source": r.get("completion_source", "unknown"),
                         "statistics_scope": r.get("statistics_scope", "unknown")})
    elif {"fotl_name", "fotr_name", "bout_id"} <= set(man.columns):
        sel = man[((man["fotl_name"] == a) & (man["fotr_name"] == b)) | ((man["fotl_name"] == b) & (man["fotr_name"] == a))]
        for bid, g in sel.groupby("bout_id"):
            scores = g.assign(_total=pd.to_numeric(g.left_score, errors="coerce") + pd.to_numeric(g.right_score, errors="coerce"))
            r0 = scores.sort_values("_total", kind="stable").iloc[-1]
            a_left = r0["fotl_name"] == a
            rows.append({"bout_id": bid, "tournament_id": r0["tournament_id"], "year": _num(r0.get("year")),
                         "score_a": _num(r0["left_score"] if a_left else r0["right_score"]),
                         "score_b": _num(r0["right_score"] if a_left else r0["left_score"]),
                         "winner": None, "complete": False, "bout_format": "unknown", "format_source": "unavailable",
                         "n_touches": len(g), "touches_a": None, "touches_b": None,
                         "seq": "", "known": "", "sequence_is_observed": False, "statistics_scope": "unknown"})
    rows.sort(key=lambda d: (_num(d.get("year")) or 0, str(d["tournament_id"])), reverse=True)
    return rows


def _actions_dist(name: str) -> dict | None:
    tax, cs = STORE.taxonomy(), STORE.clip_stats()
    if not len(tax) or "action_type" not in tax.columns:
        return None
    # accion del que puntua: el tirador puntua si scorer_side coincide con su lado
    t = tax.copy()
    mine_l = (t["fotl_name"] == name) & (t["scorer_side"] == "L"); mine_r = (t["fotr_name"] == name) & (t["scorer_side"] == "R")
    opp_l = (t["fotl_name"] == name) & (t["scorer_side"] == "R"); opp_r = (t["fotr_name"] == name) & (t["scorer_side"] == "L")
    scored = t[mine_l | mine_r]; received = t[opp_l | opp_r]
    if not len(scored) and not len(received):
        return None
    def dist(d, col):
        vc = d[col].dropna().astype(str).value_counts()
        return [{"key": k, "n": int(v), "frac": float(v / max(1, len(d)))} for k, v in vc.items()]
    return {"n_scored": int(len(scored)), "n_received": int(len(received)), "scored_action": dist(scored, "action_type"), "received_action": dist(received, "action_type"),
            "scored_footwork": dist(scored, "footwork") if "footwork" in t.columns else None, "scored_distance": dist(scored, "distance") if "distance" in t.columns else None,
            "scored_tempo": dist(scored, "tempo") if "tempo" in t.columns else None}


@app.get("/api/matchup")
def api_matchup(a: str = Query(...), b: str = Query(...)):
    A, B = _resolve(a), _resolve(b)
    if A == B:
        raise HTTPException(400, "elige dos tiradores distintos")
    man = STORE.manifest()
    out: dict[str, Any] = {"a": A, "b": B, "source": "fencer_stats.compare + manifiesto"}
    ext = None
    try:
        ext = _load_external_matchup()
    except Exception as e:  # noqa: BLE001
        out["external_error"] = repr(e)
    if ext is not None and hasattr(ext, "preview"):          # fencingly_v2.matchup: tipologia + cara a cara + claves del duelo
        try:
            with STORE._lock:
                typology, _ = STORE.typology()
                res = ext.preview_full(A, B, man=man, T=typology) if hasattr(ext, "preview_full") else ext.preview(A, B, man=man, T=typology)
            out["external"] = jsonable(res if isinstance(res, dict) else {"result": res}); out["source"] = "fencingly_v2.matchup.preview_full"
            if hasattr(ext, "preview_markdown"):
                out["external_markdown"] = ext.preview_markdown(res)
            if isinstance(res, dict) and res.get("reference_markdown"):
                out["reference_markdown"] = res["reference_markdown"]; out["what_worked_markdown"] = res.get("what_worked_markdown")
        except Exception as e:  # noqa: BLE001
            out["external_error"] = repr(e)
    FS = _opt("fencer_stats")
    if FS is not None:
        try:
            cmp_ = FS.compare(man, A, B)
            out["compare"] = FS.to_jsonable(cmp_) if hasattr(FS, "to_jsonable") else cmp_
        except Exception as e:  # noqa: BLE001
            out["compare_error"] = repr(e)
    pa, pb = _profile(A), _profile(B)
    from fencingly_v2.ranking_context import compare_rankings
    ranks = compare_rankings(pa["ranking_context"]["validation"]["current_rank"], pb["ranking_context"]["validation"]["current_rank"])
    out["ranking_context"] = {"a": pa["ranking_context"], "b": pb["ranking_context"], "comparable": ranks["comparable"],
                              "comparison": ranks, "warning": "Clasificaciones publicadas, no rankings al día de cada asalto histórico."}
    out["official_history"] = STORE.fie_head_to_head(pa.get("fie"), pb.get("fie"))
    out["evidence"] = {"kind": "retrospective", "scope_note": "Clips locales y resultados FIE separados; no se predice el resultado del próximo combate.",
                       "warnings": ["Las semejanzas describen esta muestra y no demuestran qué táctica causó una victoria."]}
    out["summary_a"] = {"clips": pa.get("clips_summary"), "summary": (pa.get("profile") or {}).get("summary"), "percentiles": (pa.get("profile") or {}).get("percentiles"), "fie": pa.get("fie")}
    out["summary_b"] = {"clips": pb.get("clips_summary"), "summary": (pb.get("profile") or {}).get("summary"), "percentiles": (pb.get("profile") or {}).get("percentiles"), "fie": pb.get("fie")}
    bouts = _direct_bouts(man, A, B)
    contributions = [x for x in bouts if x.get("touches_a") is not None and x.get("touches_b") is not None]
    ta = sum(x["touches_a"] for x in contributions) if contributions else None
    tb = sum(x["touches_b"] for x in contributions) if contributions else None
    decided = [x for x in bouts if x["winner"] in (A, B)]
    from collections import Counter
    out["direct"] = {"n_bouts": len(bouts), "n_decided": len(decided), "n_unresolved": len(bouts) - len(decided),
                     "wins_a": sum(x["winner"] == A for x in decided), "wins_b": sum(x["winner"] == B for x in decided),
                     "touches_a": ta, "touches_b": tb, "n_contribution_known": len(contributions), "bouts": bouts,
                     "format_counts": dict(Counter(x.get("bout_format", "unknown") for x in bouts)),
                     "warnings": ["Un fragmento de marcador no determina el ganador ni el formato del asalto."] if len(decided) < len(bouts) else []}
    # tocados directos uno a uno del manifiesto (clips) con video
    sel = man[((man["fotl_name"] == A) & (man["fotr_name"] == B)) | ((man["fotl_name"] == B) & (man["fotr_name"] == A))]
    clips = []
    for r in sel.sort_values(["year", "tournament_id", "phrase_idx"], ascending=[False, False, True]).head(300).itertuples():
        url, local = STORE.video_url(r.clip_id, getattr(r, "download_url", None))
        scorer = r.fotl_name if r.touch == "left" else (r.fotr_name if r.touch == "right" else None)
        clips.append({"clip_id": r.clip_id, "bout_id": r.bout_id, "tournament_id": r.tournament_id, "year": r.year, "left": r.fotl_name, "right": r.fotr_name,
                      "left_score": r.left_score, "right_score": r.right_score, "touch": r.touch, "scorer": scorer, "video_url": url, "local": local})
    out["direct"]["clips"] = clips
    out["video_a"] = _actions_dist(A); out["video_b"] = _actions_dist(B)
    # comun: rivales compartidos
    try:
        ha = {h["opponent"]: h for h in (pa.get("profile") or {}).get("h2h", [])}; hb = {h["opponent"]: h for h in (pb.get("profile") or {}).get("h2h", [])}
        common = sorted(set(ha) & set(hb) - {A, B}, key=lambda o: -(ha[o]["bouts"] + hb[o]["bouts"]))
        out["common_opponents"] = [{"opponent": o, "a": ha[o], "b": hb[o]} for o in common[:12]]
    except Exception:
        out["common_opponents"] = []
    return jsonable(out)


# ----------------------------------------------------------------------------------------------------- taxonomia
@app.get("/api/taxonomy")
def api_taxonomy():
    tax = STORE.taxonomy()
    if not len(tax):
        return {"n": 0, "points": [], "clusters": [], "message": "no hay taxonomy.csv en el work_dir (seccion de taxonomia del notebook 3)"}
    cols = [c for c in ("clip_id", "x2d", "y2d", "cluster", "cluster_name", "rule_label", "action_type", "footwork", "distance", "tempo", "lights", "scorer_side",
                        "fotl_name", "fotr_name", "tournament_id", "download_url", "n_lights", "dt_ms", "referee_decision", "referee_confidence", "explanation", "t_touch_s", "cluster_desc") if c in tax.columns]
    pts = []
    for r in tax[cols].to_dict("records"):
        url, local = STORE.video_url(str(r["clip_id"]), r.get("download_url"))
        r["video_url"] = url; r["local"] = local; r.pop("download_url", None)
        pts.append(r)
    clusters = []
    if "cluster_name" in tax.columns:
        for (cid, cname), g in tax.groupby(["cluster", "cluster_name"] if "cluster" in tax.columns else ["cluster_name", "cluster_name"]):
            clusters.append({"id": int(cid) if _num(cid) is not None else str(cid), "name": str(cname), "n": int(len(g)),
                             "desc": (str(g["cluster_desc"].dropna().iloc[0]) if "cluster_desc" in g.columns and g["cluster_desc"].notna().any() else None),
                             "top_action": (str(g["action_type"].mode().iloc[0]) if "action_type" in g.columns and g["action_type"].notna().any() else None),
                             "x": float(pd.to_numeric(g["x2d"], errors="coerce").mean()), "y": float(pd.to_numeric(g["y2d"], errors="coerce").mean())})
    return jsonable({"n": int(len(tax)), "points": pts, "clusters": clusters})


# ----------------------------------------------------------------------------------------------------- arbitrar
def _attention_series(res: dict) -> dict | None:
    att = res.get("attention")
    s = res.get("sample") or {}
    if att is None:
        return None
    from fencingly_v2 import sample_time as ST
    t_touch = _num(res.get("t_touch_s"))
    n = len(att)
    a = np.asarray(att, float)
    if t_touch is None or not n or not np.isfinite(a).all():
        return None
    times = ST.prepared_time_axis(s)[-n:]
    if len(times) != n:
        return None
    fps = ST.TARGET_FPS
    t = times - t_touch
    ft_rel = int(np.argmin(np.abs(t))) if t[0] <= 0 <= t[-1] else None
    peak = int(np.argmax(a))
    return {"t": [round(x, 3) for x in t], "w": [float(x) for x in a], "fps": fps, "n": n, "touch_index": ft_rel,
            "peak_index": peak, "peak_t": round(t[peak], 3) if n else None, "peak_w": float(a[peak]) if n else None}


def _png_b64(img: np.ndarray | None, max_w: int = 960, quality: int = 85) -> str | None:
    """Frame RGB -> data URL JPEG (reescalado a max_w px de ancho; ~80-150 KB en vez de ~1.5 MB en PNG)."""
    if img is None:
        return None
    import cv2
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    if w > max_w:
        bgr = cv2.resize(bgr, (max_w, int(round(h * max_w / w))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return ("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()) if ok else None


_TIMINGS: dict[str, float] = {}


def _instrument_infer():
    """Envuelve las etapas pesadas de infer (luces, poses, modelo) para medir tiempos por etapa (diagnostico en la web)."""
    from fencingly_v2 import infer as INF
    if getattr(INF, "_web_instrumented", False):
        return INF

    def timed(mod, attr, key):
        fn = getattr(mod, attr)

        def w(*a, **k):
            t = time.time()
            try:
                return fn(*a, **k)
            finally:
                _TIMINGS[key] = _TIMINGS.get(key, 0.0) + time.time() - t
        setattr(mod, attr, w)
    timed(INF.L, "analyze", "luces_s"); timed(INF.P, "extract_clip", "poses_s"); timed(INF.AU, "clip_audio_features", "audio_s")
    timed(INF.RF, "referee", "reglas_s")
    INF._web_instrumented = True
    return INF


@app.post("/api/judge")
async def api_judge(file: UploadFile = File(...), keep: bool = Query(False, description="conservar el mp4 subido en web_cache/uploads"),
                    weapon: str | None = Query(None, description="arma declarada: foil, epee o sabre; no se infiere del modelo")):
    if weapon is not None and weapon not in ("foil", "epee", "sabre"):
        raise HTTPException(400, "arma no valida: foil, epee o sabre")
    INF = _instrument_infer()
    name = safe_slug(Path(file.filename or "clip").stem)[:60]
    dst = STORE.upload_dir / f"{int(time.time())}_{name}.mp4"
    data = await file.read()
    if not data:
        raise HTTPException(400, "fichero vacio")
    dst.write_bytes(data)
    t0 = time.time()
    try:
        model, meta = STORE.model()
        extractor = STORE.extractor()
        with STORE._judge_lock:
            _TIMINGS.clear()
            res = INF.judge(str(dst), model, extractor, wav_dir=str(STORE.work_dir / "wav"), weapon=weapon)
            timings = {k: round(v, 2) for k, v in _TIMINGS.items()}
        elapsed = time.time() - t0
        timings["total_s"] = round(elapsed, 2); timings["torch_threads"] = torch.get_num_threads()
        if res.get("decision") is None and res.get("error"):
            return jsonable({"ok": False, "error": res["error"], "avisos": res.get("avisos"), "elapsed_s": round(elapsed, 2), "clip": name,
                             "weapon": weapon, "diagnostics": res.get("diagnostics")})
        out = {k: res.get(k) for k in ("decision", "como", "p_right", "luces", "dt_ms", "primera_luz", "t_touch_s", "avisos", "cobertura", "reglas",
                                        "reglas_confianza", "explicacion_reglas", "diagnostics")}
        out.update({"ok": True, "weapon": weapon, "clip": name, "elapsed_s": round(elapsed, 2), "timings": timings, "model_loaded": model is not None, "p_left": (1.0 - res["p_right"]) if res.get("p_right") is not None else None,
                    "attention": _attention_series(res), "frame_png": None, "frames_png": [], "model_meta": {k: v for k, v in (meta or {}).items() if k in ("created", "d", "params", "n_features", "metrics", "val_acc", "test_acc")}})
        lr = res.get("lights_res") or {}
        out["lights"] = {k: lr.get(k) for k in ("fps", "n_frames", "size", "n_valid_lights", "touch_lights", "first_light", "dt_ms_green_minus_red", "t_touch_s", "quality_flags", "method") if k in lr}
        try:
            out["frame_png"] = _png_b64(INF.render_touch_frame(res, offset=-2))
            for off in (-15, -8, 0):
                img = INF.render_touch_frame(res, offset=off)
                if img is not None:
                    out["frames_png"].append({"offset": off, "png": _png_b64(img)})
        except Exception as e:  # noqa: BLE001
            out["frame_error"] = repr(e)
        meta_s = (res.get("sample") or {}).get("meta", {})
        out["window"] = {k: meta_s.get(k) for k in ("fps", "f0", "f1", "src_fps", "size")}
        return jsonable(out)
    finally:
        if not keep:
            try:
                dst.unlink()
            except OSError:
                pass


def _persist_workspace(store, import_id=None):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    root = store.work_dir.resolve()
    if root.is_relative_to(STATE_DIR):
        location = {"base": "state", "path": root.relative_to(STATE_DIR).as_posix()}
    elif root.is_relative_to(REPO.resolve()):
        location = {"base": "application", "path": root.relative_to(REPO.resolve()).as_posix()}
    else:
        location = {"base": "external_explicit", "path": str(root)}
    bundle = store.bundle_zip
    configuration = {"schema": "fencingly.active-workspace.v1", "location": location, "manifest": store.manifest_path.name,
                     "bundle": bundle.relative_to(root).as_posix() if bundle and bundle.is_relative_to(root) else (str(bundle) if bundle else None),
                     "import_id": import_id, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=STATE_DIR, suffix=".tmp", delete=False) as stream:
        json.dump(configuration, stream, ensure_ascii=False, allow_nan=False)
        temporary = Path(stream.name)
    temporary.replace(STATE_DIR / "active_workspace.json")


def _prepare_workspace_import(path, previous):
    from uuid import uuid4
    from webapp_react.workspace_service import prepare_workspace
    import_id = uuid4().hex
    directory = STATE_DIR / "imports"
    directory.mkdir(parents=True, exist_ok=True)
    candidate, summary = prepare_workspace(path, directory / import_id, previous, Store)
    with APP_STATE.activation_lock:
        if len(PREPARED_WORKSPACES) >= 3:
            raise ValueError("Activate an existing prepared workspace before importing another")
        PREPARED_WORKSPACES[import_id] = (candidate, summary)
    return {"status": "ready", "import_id": import_id, "summary": summary, "active_workspace_unchanged": True}


@app.post("/api/workspace")
async def api_workspace_upload(request: Request):
    from fastapi.concurrency import run_in_threadpool
    from webapp_react.transfers import save_workspace_upload
    if len(PREPARED_WORKSPACES) >= 3:
        raise HTTPException(409, "Activate a prepared workspace before importing another")
    path = await save_workspace_upload(request, STATE_DIR / "uploads")
    try:
        return await run_in_threadpool(_prepare_workspace_import, path, APP_STATE.current())
    except (ValueError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        path.unlink(missing_ok=True)


@app.get("/api/workspace")
def api_workspace_status():
    with APP_STATE.activation_lock:
        pending = [{"import_id": identifier, "summary": item[1]} for identifier, item in PREPARED_WORKSPACES.items()]
    return {"generation": APP_STATE.generation, "active_work_dir": str(STORE.work_dir), "prepared": pending}


@app.post("/api/workspace/{import_id}/activate")
def api_workspace_activate(import_id: str):
    from fencingly_v2 import feature_contract as FC
    if not re.fullmatch(r"[a-f0-9]{32}", import_id):
        raise HTTPException(422, "Invalid prepared-workspace identifier")
    with APP_STATE.activation_lock:
        if import_id not in PREPARED_WORKSPACES:
            raise HTTPException(404, "Prepared workspace is unavailable; upload it again")
        candidate, summary = PREPARED_WORKSPACES[import_id]
        model, _ = candidate.model()
        if model is not None:
            with candidate._judge_lock:
                FC.resolve_contract(model)
        _persist_workspace(candidate, import_id)
        APP_STATE.activate(candidate)
        PREPARED_WORKSPACES.pop(import_id)
        generation = APP_STATE.generation
    return {"status": "active", "generation": generation, "summary": summary, "previous_data_preserved": True}


# ----------------------------------------------------------------------------------------------------- modelo
@app.get("/api/model")
def api_model():
    model, meta = STORE.model()
    return jsonable({"loaded": model is not None, "bundle": str(STORE.bundle_zip) if STORE.bundle_zip else None, "loaded_at": STORE.bundle_loaded_at,
                     "error": STORE.model_error, "meta": {k: v for k, v in (meta or {}).items() if k != "feature_names"},
                     "feature_names": (meta or {}).get("feature_names"), "n_params": int(sum(p.numel() for p in model.parameters())) if model is not None else None,
                     "portable_verification": getattr(model, "portable_verification", None) if model is not None else None})


@app.post("/api/bundle")
async def api_bundle(file: UploadFile = File(...)):
    from fastapi.concurrency import run_in_threadpool
    from webapp_react.transfers import save_model_upload
    dst = await save_model_upload(file, STORE.work_dir / "bundles")
    model, meta = await run_in_threadpool(STORE.set_bundle, str(dst))
    if model is None:
        raise HTTPException(400, f"Bundle rejected; the previous model was preserved: {STORE.bundle_import_error}")
    with APP_STATE.activation_lock:
        if APP_STATE.current() is APP_STATE.active:
            _persist_workspace(APP_STATE.active)
    return api_model()


@app.post("/api/bundle/path")
def api_bundle_path(body: dict):
    p = (body or {}).get("path")
    if not p or not Path(p).is_file():
        raise HTTPException(400, f"ruta no valida: {p!r}")
    model, meta = STORE.set_bundle(p)
    if model is None:
        raise HTTPException(400, f"Bundle rejected; the previous model was preserved: {STORE.bundle_import_error}")
    with APP_STATE.activation_lock:
        if APP_STATE.current() is APP_STATE.active:
            _persist_workspace(APP_STATE.active)
    return api_model()


@app.post("/api/model/evaluate")
def api_model_evaluate(split: str | None = Query(None, description="test|val|train|None=todos"), min_coverage: float = 0.5):
    model, _ = STORE.model()
    if model is None:
        raise HTTPException(400, "no hay modelo cargado")
    from fencingly_v2 import train as TR
    idx = STORE.index()
    if not len(idx) or not STORE.npz_dir.is_dir():
        raise HTTPException(400, "no hay indice de clips procesados (npz/index.csv)")
    if not {"label_ok", "y", "split"} <= set(idx.columns):
        raise HTTPException(400, "Faltan etiquetas verificadas o particiones explícitas; no se infieren para evaluar")
    split = split or "test"
    tmp = STORE.report_dir / "index_web.csv"; idx.to_csv(tmp, index=False)
    with STORE._judge_lock:
        try:
            samples = TR.load_split(str(tmp), str(STORE.npz_dir), split, min_coverage=min_coverage)
            rep = TR.report(model, samples) if len(samples) else {"n": 0, "note": "Sin muestras evaluables en la partición solicitada"}
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    rep["split"] = split
    per_clip = rep.pop("per_clip", None)
    rep["per_clip"] = per_clip[:200] if per_clip else None
    return jsonable(rep)


# ----------------------------------------------------------------------------------------------------- ficheros
@app.get("/media/{clip_id}.mp4")
def media(clip_id: str):
    p = STORE.local_video(clip_id)
    if p is None:
        raise HTTPException(404, f"video no disponible en local: {clip_id}")
    return FileResponse(str(p), media_type="video/mp4")


@app.get("/files/{name}")
def files(name: str):
    if "/" in name or "\\" in name or ".." in name:
        raise HTTPException(400, "nombre no valido")
    generated = name.startswith(("coach_", "dossier_", "ficha_", "pista_", "perfil_video_"))
    p = (STORE.report_dir if generated else STORE.work_dir) / name
    if not p.is_file() or p.suffix.lower() not in (".png", ".pdf", ".json", ".csv", ".jpg", ".svg"):
        raise HTTPException(404, f"fichero no disponible: {name}")
    media_type = {".png": "image/png", ".pdf": "application/pdf", ".json": "application/json", ".csv": "text/csv", ".jpg": "image/jpeg", ".svg": "image/svg+xml"}[p.suffix.lower()]
    return FileResponse(str(p), media_type=media_type)


@app.get("/api/{rest:path}")
def api_404(rest: str):
    raise HTTPException(404, f"endpoint no encontrado: /api/{rest}")


# ----------------------------------------------------------------------------------------------------- frontend
if (DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=str(DIST / "assets")), name="assets")


@app.get("/{full_path:path}", include_in_schema=False)
def spa(full_path: str):
    index = DIST / "index.html"
    cand = DIST / full_path if full_path else None
    if cand is not None and full_path and cand.is_file() and DIST in cand.resolve().parents:
        return FileResponse(str(cand))
    if index.is_file():
        return FileResponse(str(index), media_type="text/html")
    return Response("<h1>FENCINGLY API</h1><p>Frontend no compilado: ejecuta <code>npm run build</code> en <code>frontend/</code>. "
                    "Documentacion de la API en <a href='/docs'>/docs</a>.</p>", media_type="text/html")


# =====================================================================================================================
# CLI
# =====================================================================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description="FENCINGLY web (FastAPI + React)")
    ap.add_argument("--work-dir", default=_cfg("FENCINGLY_WORK", str(HERE.parent.parent / "work" / "nb4")), help="carpeta de datos (manifest_foil.csv, npz/, taxonomy.csv...)")
    ap.add_argument("--bundle", default=_cfg("FENCINGLY_BUNDLE"), help="zip del modelo (train.save_bundle); por defecto <work-dir>/model_bundle.zip")
    ap.add_argument("--clips-dir", action="append", default=None, help="carpeta(s) con mp4 locales (repetible)")
    ap.add_argument("--manifest", default=_cfg("FENCINGLY_MANIFEST"), help="manifest CSV; puede contener varias armas con contexto explícito")
    ap.add_argument("--npz-dir", action="append", default=None, help="carpeta de NPZ e index.csv; prioridad en el orden indicado, sin elegir por mtime")
    ap.add_argument("--repo", default=str(REPO), help="carpeta que contiene el paquete fencingly_v2")
    ap.add_argument("--pose-weights", default=_cfg("FENCINGLY_POSE_WEIGHTS"), help="yolo11s-pose.pt")
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--reload", action="store_true", help="recarga automatica del backend (desarrollo)")
    ap.add_argument("--no-fie", action="store_true", help="no consultar fie.org (sin red)")
    ap.add_argument("--dist", default=_cfg("FENCINGLY_DIST"), help="carpeta frontend/dist compilada")
    ap.add_argument("--torch-threads", type=int, default=int(_cfg("FENCINGLY_TORCH_THREADS", "1")),
                    help="hilos de torch para YOLO/modelo (1 = CPU compartida; sube a los nucleos del PC para arbitrar 3-4x mas rapido)")
    a = ap.parse_args(argv)
    os.environ["FENCINGLY_TORCH_THREADS"] = str(max(1, a.torch_threads))
    os.environ["FENCINGLY_WORK"] = str(Path(a.work_dir).resolve())
    if a.manifest:
        os.environ["FENCINGLY_MANIFEST"] = str(Path(a.manifest).resolve())
    if a.npz_dir:
        os.environ["FENCINGLY_NPZ_DIRS"] = os.pathsep.join(str(Path(path).resolve()) for path in a.npz_dir)
    if a.bundle:
        os.environ["FENCINGLY_BUNDLE"] = str(Path(a.bundle).resolve() if Path(a.bundle).is_file() else Path(a.work_dir) / a.bundle)
    if a.clips_dir:
        os.environ["FENCINGLY_CLIPS"] = os.pathsep.join(str(Path(c).resolve()) for c in a.clips_dir)
    os.environ["FENCINGLY_REPO"] = str(Path(a.repo).resolve())
    if a.pose_weights:
        os.environ["FENCINGLY_POSE_WEIGHTS"] = a.pose_weights
    if a.no_fie:
        os.environ["FENCINGLY_FIE"] = "0"
    if a.dist:
        os.environ["FENCINGLY_DIST"] = str(Path(a.dist).resolve())
    import uvicorn
    print(f"FENCINGLY web -> http://{a.host}:{a.port}  (API docs: /docs)  work_dir={os.environ['FENCINGLY_WORK']}")
    uvicorn.run("server:app", host=a.host, port=a.port, reload=a.reload, app_dir=str(HERE), log_level="info")


if __name__ == "__main__":
    main()
