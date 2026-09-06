"""Origen de los datos: el JSON completo de fencingdatabase (mas clips que el del repo) con caida al JSON local.

  * https://clips.fencingdatabase.com/all_gfy_info.json  -> lista de clips de TODAS las armas (se filtra weapon="foil").
  * Si la descarga falla (403 desde algunas redes, sin internet), se usa src/json/foil/foil_data.json del repo.
Se cachea en disco (WORK_DIR/all_gfy_info.json) para no volver a bajarlo en la misma sesion.
El indice por tirador (`FencerIndex`) permite buscar por nombre en milisegundos (nombres normalizados sin acentos).
"""
from __future__ import annotations
import json, time, unicodedata, urllib.request
from pathlib import Path
import pandas as pd

REMOTE_JSON = "https://clips.fencingdatabase.com/all_gfy_info.json"
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
           "Accept": "application/json,*/*", "Referer": "https://www.fencingdatabase.com/"}


def fetch_all_clips(cache_path: str | Path, url: str = REMOTE_JSON, timeout: float = 60.0, retries: int = 2) -> tuple[list[dict] | None, str]:
    """Descarga (o lee de cache) la lista completa de clips. Devuelve (lista | None, origen)."""
    cache_path = Path(cache_path)
    if cache_path.is_file() and cache_path.stat().st_size > 1000:
        return json.loads(cache_path.read_text(encoding="utf-8")), f"cache {cache_path}"
    last = None
    for k in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
            data = json.loads(raw.decode("utf-8"))
            cache_path.parent.mkdir(parents=True, exist_ok=True); cache_path.write_bytes(raw)
            return data, f"descargado de {url} ({len(raw) / 2**20:.1f} MB)"
        except Exception as e:
            last = e; time.sleep(2 * (k + 1))
    return None, f"fallo la descarga: {last!r}"


def load_clip_list(work_dir: str | Path, repo_dir: str | Path, weapon: str = "foil", prefer_remote: bool = True) -> tuple[list[dict], str]:
    """Lista de clips del arma `weapon`: remoto (all_gfy_info.json) si se puede, si no el JSON del repo."""
    data, origin = (fetch_all_clips(Path(work_dir) / "all_gfy_info.json") if prefer_remote else (None, "remoto desactivado"))
    if data is None:
        local = Path(repo_dir) / "src" / "json" / ("brutoVideos.json")
        if not local.is_file():
            local = Path(repo_dir) / "src" / "json" / weapon / f"{weapon}_data.json"
        data = json.loads(local.read_text(encoding="utf-8")); origin = f"{origin} -> JSON local {local.name}"
    clips = [c for c in data if c.get("weapon") == weapon]
    return clips, f"{origin} | total {len(data)} clips, {weapon}: {len(clips)}"


def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode()
    return " ".join(s.upper().replace("-", " ").split())


class FencerIndex:
    """Busqueda rapida de tiradores y de sus clips (izquierda o derecha) sobre el manifiesto."""
    def __init__(self, man: pd.DataFrame):
        self.man = man
        names = pd.concat([man["fotl_name"], man["fotr_name"]]).dropna().astype(str)
        self.names = sorted(set(names))
        self._norm = {norm_name(n): n for n in self.names}
        counts = pd.concat([man["fotl_name"], man["fotr_name"]]).value_counts()
        self.counts = counts

    def search(self, query: str, limit: int = 15) -> list[tuple[str, int]]:
        q = norm_name(query)
        if not q:
            return []
        toks = q.split()
        hits = [n for k, n in self._norm.items() if all(t in k for t in toks)]
        hits.sort(key=lambda n: -int(self.counts.get(n, 0)))
        return [(n, int(self.counts.get(n, 0))) for n in hits[:limit]]

    def clips_of(self, name: str) -> pd.DataFrame:
        m = self.man
        sel = m[(m["fotl_name"] == name) | (m["fotr_name"] == name)].copy()
        sel["side"] = pd.Series(["left"] * len(sel), index=sel.index).where(sel["fotl_name"] == name, "right")
        sel["opponent"] = sel["fotr_name"].where(sel["side"] == "left", sel["fotl_name"])
        single = sel["touch"].isin(("left", "right"))
        weapon = sel.get("weapon", pd.Series(None, index=sel.index)).astype(str).str.lower()
        double = sel["touch"].eq("double") & weapon.isin(("epee", "épée", "e", "espada"))
        sel["won"] = sel["touch"].eq(sel["side"]).astype("boolean").where(single)
        sel["scored"] = (sel["touch"].eq(sel["side"]) | double).astype("boolean").where(single | double)
        sel["received"] = (sel["touch"].ne(sel["side"]) | double).astype("boolean").where(single | double)
        return sel
