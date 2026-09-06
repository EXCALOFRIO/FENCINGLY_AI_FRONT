"""colab_utils: procesar miles de clips en Google Colab (o en local) por lotes SIN perder trabajo.

Modulo independiente (solo biblioteca estandar; numpy/pandas/tqdm se usan si estan instalados).
Pensado para el notebook FENCINGLY v2, pero sirve para cualquier pipeline "un fichero de entrada -> un
fichero de salida pequeno" (aqui: clip .mp4 -> <clip_id>.npz de ~30 KB).

    from colab_utils import Checkpointer, process_in_batches, download_clips, disk_report, is_colab

    ckpt = Checkpointer("/content/work")                   # npz en /content/work/npz, indice en index.csv
    fn = lambda p: D.process_clip(p, extractor, ckpt.npz_dir)
    def cada_lote(i):                                      # cada 5 lotes: zip + copia a Drive
        if (i + 1) % 5 == 0:
            ckpt.to_drive(ckpt.zip_results("fencingly_latest.zip"))
    index = process_in_batches(clip_paths, fn, batch_size=25, delete_videos=True, on_batch_end=cada_lote, ckpt=ckpt)
    ckpt.download(ckpt.zip_results())                      # al final de la celda: descarga al PC

Reanudar en otra sesion:  ckpt.restore("/content/fencingly_latest.zip") -> los clips con npz se SALTAN.

NOTAS SOBRE COLAB (investigado en la documentacion publica y el codigo de colabtools, abril 2026)
-------------------------------------------------------------------------------------------------
1. google.colab.files.download(path)
   * Implementacion (colabtools/google/colab/files.py): el kernel envia el fichero por un "comm" de Jupyter en
     trozos de 1 MB; el JavaScript del navegador acumula TODOS los trozos en memoria, construye un Blob y hace
     click en un <a download>. Consecuencias:
       - El fichero entero vive en la RAM del navegador antes de descargarse. En la practica: fiable hasta unos
         cientos de MB; ficheros de varios GB fallan o se cuelgan (issues #4652, #5917). Para grandes: Drive.
       - Es ASINCRONA y NO EMPIEZA HASTA QUE TERMINA LA CELDA (issue #3155): llamarla dentro de un bucle largo
         solo "encola" la descarga; el navegador la inicia cuando la celda acaba. Si se encolan varias, Chrome
         pregunta "Este sitio intenta descargar varios archivos" y hay que pulsar "Permitir" (si no, se pierden).
       - Requiere que la pestana del navegador siga abierta y conectada; con la salida de la celda borrada
         (clear_output) o el runtime desconectado, no se descarga nada. Firefox/Safari han dado problemas
         historicamente; Chrome es lo mas fiable.
       - No hay forma de saber desde Python si la descarga termino (issue #4423): no llames a exit()/unassign()
         justo despues.
   * Alternativa robusta: copiar el zip a Google Drive montado (to_drive) -> sincrono, sobrevive a la muerte del
     runtime, y se baja desde drive.google.com con el gestor de descargas normal del navegador (reanudable).

2. Google Drive (drive.mount("/content/drive"))
   * Es un sistema de ficheros FUSE: lento con muchos ficheros pequenos, y las carpetas con miles de elementos
     dan timeouts y "OSError: [Errno 5] Input/output error" (FAQ oficial: no mas de ~10.000 elementos por carpeta,
     y nunca miles en la raiz de "Mi unidad"). Por eso aqui se trabaja en el disco local de la VM (/content) y a
     Drive solo se copian ZIPs (pocos ficheros grandes), que es justo lo que recomienda la FAQ.
   * Las escrituras se suben en segundo plano: tras copiar, dale unos segundos antes de matar el runtime
     (drive.flush_and_unmount() fuerza la subida, pero desmonta).
   * El montaje puede caerse en sesiones muy largas (~10 h, issue #3436): comprueba drive_mounted() antes de copiar;
     to_drive() devuelve None y avisa si no esta montado (no rompe el bucle).

3. Desconexiones del runtime
   * FAQ oficial: la VM se elimina "cuando esta inactiva un rato" y tiene una vida maxima (no publicada; en la
     practica ~90 min sin interaccion con la pestana y ~12 h de vida en el plan gratuito; Pro+ hasta 24 h de
     ejecucion en segundo plano). Al morir la VM se pierde TODO el disco local (/content).
   * Estrategia: (a) resultados pequenos por clip (npz) + indice incremental (index.jsonl se escribe clip a clip);
     (b) cada N lotes: zip + copia a Drive (sincrono) -- o descarga al PC al final de cada celda;
     (c) al reconectar: restore(zip) y volver a lanzar process_in_batches: los clips con npz se saltan;
     (d) borrar el video tras procesarlo (delete_videos=True): el disco de Colab (~70-110 GB) no aguanta 25k clips
         de 2-5 MB (= 50-125 GB) y ademas la descarga es lo primero que se pierde.
   * Los scripts JavaScript de "auto-click" para evitar el timeout de inactividad van contra el espiritu de las
     normas de Colab (prioriza uso interactivo) y no evitan la vida maxima: no se usan aqui.

4. Como saber si estamos en Colab
   * Variable de entorno COLAB_RELEASE_TAG (tambien COLAB_BACKEND_VERSION, COLAB_GPU solo con GPU) y/o el modulo
     "google.colab" ya cargado en sys.modules (el kernel de Colab lo importa al arrancar). is_colab() combina ambas.
   * Otras pistas: /content existe y es el cwd; `import google.colab` funciona (pero puede estar instalado en local).

5. Disco de la VM: shutil.disk_usage("/content"); tipicamente 70-110 GB segun el tipo de runtime, compartido con
   el sistema. disk_report() lo muestra junto con el tamano del work_dir y cuantos videos mas caben.

Fuentes: FAQ de Colab (research.google.com/colaboratory/faq.html: idle/lifetime, Drive timeouts y cuotas),
colabtools/google/colab/files.py (implementacion de download), issues googlecolab/colabtools #3155 (download espera al
fin de la celda), #4652 y #5917 (ficheros grandes), #4423 (asincrona, exit() la rompe), #3436 (Drive se desmonta ~10 h),
#34/#123 (navegadores), stackoverflow 53581278 (detectar Colab).
"""
from __future__ import annotations

import csv
import http.client
import io
import json
import os
import random
import shutil
import socket
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

__version__ = "1.0.0"
__all__ = ["Checkpointer", "process_in_batches", "download_clips", "disk_report", "dir_size", "is_colab",
           "colab_info", "drive_mounted", "mount_drive", "human_bytes", "VIDEO_EXT", "DEFAULT_HEADERS"]

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv", ".flv", ".ts", ".3gp"}
ZIP_EXCLUDE_EXT = VIDEO_EXT | {".zip", ".part", ".tmp", ".pyc"}
ZIP_EXCLUDE_NAMES = {"all_gfy_info.json"}      # cache del JSON de fencingdatabase (44 MB): se vuelve a descargar, no viaja en los zips
ZIP_EXCLUDE_DIRS = {"zips", "__pycache__", ".ipynb_checkpoints", "videos", "clips", "wav"}
STORED_EXT = {".npz", ".zip", ".gz", ".xz", ".bz2", ".7z", ".jpg", ".jpeg", ".png", ".webp", ".pt", ".pth"}
OK_STATUSES = ("ok", "cached")
DRIVE_ROOT = "/content/drive"
DRIVE_MYDRIVE = "/content/drive/MyDrive"
DEFAULT_HEADERS = {"Referer": "https://fencingdatabase.com/",
                   "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/128 Safari/537.36",
                   "Accept": "video/mp4,video/*;q=0.9,*/*;q=0.8"}

# --------------------------------------------------------------------------------------------------- utilidades
try:  # tqdm.auto: widget en notebooks (Colab), texto en consola
    from tqdm.auto import tqdm as _tqdm
except Exception:  # pragma: no cover
    try:
        from tqdm import tqdm as _tqdm
    except Exception:
        _tqdm = None


class _NoBar:
    """Sustituto minimo de tqdm cuando no esta instalado o progress=False."""

    def __init__(self, total=None, desc="", **_):
        self.total, self.desc, self.n = total, desc, 0

    def update(self, n=1):
        self.n += n

    def set_postfix(self, **_):
        pass

    def set_postfix_str(self, *_ , **__):
        pass

    def set_description(self, *_ , **__):
        pass

    def close(self):
        pass

    @staticmethod
    def write(s, **_):
        print(s)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _bar(total, desc, enabled=True, **kw):
    if enabled and _tqdm is not None:
        return _tqdm(total=total, desc=desc, dynamic_ncols=True, **kw)
    return _NoBar(total=total, desc=desc)


def _say(bar, msg):
    """Imprime sin romper la barra (tqdm.write) o con print."""
    try:
        bar.write(msg)
    except Exception:
        print(msg)


def human_bytes(n: float) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    if isinstance(o, bytes):
        return o.decode("utf-8", "replace")
    return str(o)


def _atomic_write_text(path: Path, text: str):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def is_colab() -> bool:
    """True si el codigo corre dentro de Google Colab (variables de entorno del runtime o modulo google.colab cargado)."""
    env = os.environ
    if env.get("COLAB_RELEASE_TAG") or env.get("COLAB_BACKEND_VERSION") or env.get("COLAB_GPU") is not None:
        return True
    return "google.colab" in sys.modules


def colab_info() -> dict:
    """Datos del entorno: in_colab, version del runtime, GPU/TPU (variables COLAB_*), cwd, python."""
    env = os.environ
    return {"in_colab": is_colab(), "release_tag": env.get("COLAB_RELEASE_TAG"), "gpu_env": env.get("COLAB_GPU"),
            "tpu": env.get("COLAB_TPU_ADDR") or env.get("TPU_NAME"), "cwd": os.getcwd(),
            "python": sys.version.split()[0], "drive_mounted": drive_mounted()}


def drive_mounted(mount_point: str = DRIVE_ROOT) -> bool:
    """True si Google Drive esta montado (existe /content/drive/MyDrive o el punto de montaje es un mount)."""
    try:
        if os.path.isdir(os.path.join(mount_point, "MyDrive")):
            return True
        return os.path.ismount(mount_point)
    except Exception:
        return False


def mount_drive(mount_point: str = DRIVE_ROOT, force_remount: bool = False) -> Path | None:
    """Monta Drive en Colab (pide autorizacion interactiva). Devuelve la ruta a 'Mi unidad' o None fuera de Colab."""
    if not is_colab():
        print("mount_drive: no estamos en Colab; no hay Drive que montar.")
        return None
    if drive_mounted(mount_point) and not force_remount:
        return Path(mount_point) / "MyDrive"
    from google.colab import drive  # type: ignore
    drive.mount(mount_point, force_remount=force_remount)
    return Path(mount_point) / "MyDrive"


def dir_size(path: str | Path) -> dict:
    """Tamano de un directorio (recursivo): {'bytes', 'n_files', 'by_ext': {ext: [n, bytes]}}."""
    path = Path(path)
    total, n, by_ext = 0, 0, {}
    if not path.exists():
        return {"bytes": 0, "n_files": 0, "by_ext": {}}
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                sz = os.path.getsize(os.path.join(root, f))
            except OSError:
                continue
            ext = os.path.splitext(f)[1].lower() or "(sin ext)"
            e = by_ext.setdefault(ext, [0, 0])
            e[0] += 1
            e[1] += sz
            total += sz
            n += 1
    return {"bytes": total, "n_files": n, "by_ext": by_ext}


def disk_report(work_dir: str | Path | None = None, path: str | Path | None = None, videos_dir: str | Path | None = None,
                verbose: bool = True) -> dict:
    """Espacio libre/usado del disco (shutil.disk_usage) + tamano del work_dir (y de la carpeta de videos).

    Devuelve un dict y, si verbose, imprime un resumen legible. En Colab el disco relevante es el de /content."""
    if path is None:
        if work_dir and Path(work_dir).exists():
            path = work_dir
        elif is_colab() and os.path.isdir("/content"):
            path = "/content"
        else:
            path = Path.cwd()
    du = shutil.disk_usage(str(path))
    rep = {"path": str(path), "total_gb": round(du.total / 1e9, 2), "used_gb": round(du.used / 1e9, 2),
           "free_gb": round(du.free / 1e9, 2), "free_pct": round(100 * du.free / max(du.total, 1), 1)}
    if work_dir is not None:
        ds = dir_size(work_dir)
        npz = ds["by_ext"].get(".npz", [0, 0])
        vids = [v for k, v in ds["by_ext"].items() if k in VIDEO_EXT]
        rep.update({"work_dir": str(work_dir), "work_dir_mb": round(ds["bytes"] / 1e6, 1), "work_dir_files": ds["n_files"],
                    "npz_files": npz[0], "npz_mb": round(npz[1] / 1e6, 1),
                    "video_files": sum(v[0] for v in vids), "video_mb": round(sum(v[1] for v in vids) / 1e6, 1)})
    if videos_dir is not None and Path(videos_dir).exists():
        ds = dir_size(videos_dir)
        vids = [v for k, v in ds["by_ext"].items() if k in VIDEO_EXT]
        nv, bv = sum(v[0] for v in vids), sum(v[1] for v in vids)
        rep.update({"videos_dir": str(videos_dir), "videos_dir_files": nv, "videos_dir_mb": round(bv / 1e6, 1)})
        if nv:
            avg = bv / nv
            rep["avg_video_mb"] = round(avg / 1e6, 2)
            rep["videos_that_fit"] = int(0.8 * du.free / avg)   # dejando un 20 % de margen
    if verbose:
        print(f"Disco {rep['path']}: libre {rep['free_gb']:.1f} GB de {rep['total_gb']:.1f} GB ({rep['free_pct']:.0f} % libre)")
        if "work_dir" in rep:
            print(f"work_dir {rep['work_dir']}: {rep['work_dir_mb']:.1f} MB en {rep['work_dir_files']} ficheros "
                  f"| npz: {rep['npz_files']} ({rep['npz_mb']:.1f} MB) | videos: {rep['video_files']} ({rep['video_mb']:.1f} MB)")
        if "videos_dir" in rep:
            extra = f" | media {rep['avg_video_mb']:.2f} MB -> caben ~{rep['videos_that_fit']} videos mas" if rep.get("avg_video_mb") else ""
            print(f"videos {rep['videos_dir']}: {rep['videos_dir_files']} ficheros ({rep['videos_dir_mb']:.1f} MB){extra}")
    return rep


def _as_table(rows: Iterable[dict]):
    """DataFrame si hay pandas; si no, lista de dicts."""
    rows = list(rows)
    try:
        import pandas as pd
        return pd.DataFrame(rows)
    except ImportError:
        return rows


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        _atomic_write_text(path, "")
        return
    try:
        import pandas as pd
        tmp = path.with_suffix(".csv.tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False)
        os.replace(tmp, path)
    except ImportError:
        cols = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
        tmp = path.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({k: (json.dumps(v, default=_json_default) if isinstance(v, (dict, list)) else v) for k, v in r.items()})
        os.replace(tmp, path)


def _safe_member_path(name: str) -> str | None:
    """Ruta relativa segura dentro del zip (sin '..', sin absolutas). None si hay que ignorarla."""
    name = name.replace("\\", "/")
    if name.endswith("/") or not name.strip():
        return None
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts) or ":" in parts[0]:
        return None
    return "/".join(parts)


# --------------------------------------------------------------------------------------------------- Checkpointer
class Checkpointer:
    """Guarda resultados incrementales (npz por clip + index.jsonl/index.csv + state.json) y los mueve de sitio.

    Estructura en work_dir:
        npz/<clip_id>.npz    resultado de cada clip (lo escribe la funcion de proceso; su existencia = "hecho")
        index.jsonl          una linea JSON por clip procesado (se escribe al momento: sobrevive a un corte)
        index.csv            el mismo indice en CSV (se regenera en flush(), una vez por lote)
        state.json           resumen: contadores, ultimo zip, ids ya zipeados (para zips incrementales)
        zips/                los zips generados (nunca se incluyen en otro zip)

    Metodos clave: zip_results(name) -> ruta | download(path) | to_drive(path, drive_dir) | restore(zip_path).
    Idempotente: restore() + process_in_batches() nunca reprocesan un clip cuyo npz ya existe.
    """

    def __init__(self, work_dir: str | Path, npz_dir: str | Path | None = None, drive_dir: str | Path | None = None,
                 verbose: bool = True):
        self.work_dir = Path(work_dir).expanduser()
        self.npz_dir = Path(npz_dir).expanduser() if npz_dir else self.work_dir / "npz"
        self.zip_dir = self.work_dir / "zips"
        self.index_jsonl = self.work_dir / "index.jsonl"
        self.index_csv = self.work_dir / "index.csv"
        self.state_json = self.work_dir / "state.json"
        self.drive_dir = Path(drive_dir) if drive_dir else Path(DRIVE_MYDRIVE) / "fencingly"
        self.verbose = verbose
        self._lock = threading.RLock()
        for d in (self.work_dir, self.npz_dir, self.zip_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._rows: dict[str, dict] = self._load_rows()
        self.state: dict = self._load_state()
        if verbose:
            n = len(self.done_ids())
            print(f"Checkpointer: {self.work_dir} | npz ya hechos: {n} | filas de indice: {len(self._rows)}"
                  + (" | REANUDARA (los hechos se saltan)" if n else ""))

    # ----- estado -----
    def _load_rows(self) -> dict[str, dict]:
        rows: dict[str, dict] = {}
        if self.index_jsonl.is_file():
            with open(self.index_jsonl, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue   # linea cortada por un corte de luz: se ignora
                    if isinstance(r, dict) and r.get("clip_id"):
                        rows[str(r["clip_id"])] = r
        return rows

    def _load_state(self) -> dict:
        st = {"created": _now(), "updated": _now(), "zipped_ids": [], "last_zip": None, "batches_done": 0, "history": []}
        if self.state_json.is_file():
            try:
                st.update(json.loads(self.state_json.read_text(encoding="utf-8")))
            except Exception:
                pass
        return st

    def npz_path(self, clip: str | Path) -> Path:
        """Ruta del npz de un clip (acepta clip_id o ruta al video)."""
        return self.npz_dir / f"{Path(str(clip)).stem}.npz"

    def is_done(self, clip: str | Path) -> bool:
        p = self.npz_path(clip)
        try:
            return p.is_file() and p.stat().st_size > 0
        except OSError:
            return False

    def done_ids(self) -> set[str]:
        """Ids con npz valido (>0 bytes)."""
        out = set()
        for p in self.npz_dir.glob("*.npz"):
            try:
                if p.stat().st_size > 0:
                    out.add(p.stem)
            except OSError:
                pass
        return out

    def pending(self, paths: Iterable[str | Path]) -> list[Path]:
        """Los paths cuyo npz NO existe todavia (en el orden dado)."""
        done = self.done_ids()
        return [Path(p) for p in paths if Path(p).stem not in done]

    def record(self, row: dict) -> dict:
        """Anade/actualiza la fila de un clip y la persiste al momento en index.jsonl."""
        return self.record_many([row])[0]

    def record_many(self, rows: Iterable[dict]) -> list[dict]:
        """Como record() para varias filas, con una sola escritura (restore/rebuild de miles de filas)."""
        out = []
        with self._lock:
            with open(self.index_jsonl, "a", encoding="utf-8") as f:
                for row in rows:
                    row = dict(row)
                    if not row.get("clip_id"):
                        raise ValueError("la fila necesita 'clip_id'")
                    row.setdefault("status", "ok")
                    row.setdefault("ts", _now())
                    self._rows[str(row["clip_id"])] = row
                    f.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")
                    out.append(row)
        return out

    def _row_from_npz(self, clip_id: str) -> dict | None:
        p = self.npz_path(clip_id)
        if not p.is_file():
            return None
        row = {"clip_id": clip_id, "status": "ok", "restored": True}
        try:
            import numpy as np
            with np.load(p, allow_pickle=False) as d:
                if "meta_json" in d.files:
                    meta = json.loads(str(d["meta_json"].item()))
                    if isinstance(meta, dict):
                        meta.setdefault("clip_id", clip_id)
                        meta["status"] = "ok"          # si hay npz, el clip se proceso bien
                        row = {**meta, "restored": True}
        except Exception as e:  # npz de otro formato: fila minima
            row["meta_error"] = repr(e)
        return row

    def ensure_row(self, clip_id: str) -> dict | None:
        """Si un npz existe pero no tiene fila (p.ej. restaurado sin indice), la reconstruye desde meta_json del npz."""
        if clip_id in self._rows:
            return self._rows[clip_id]
        row = self._row_from_npz(clip_id)
        return self.record(row) if row is not None else None

    def rebuild_index(self) -> int:
        """Crea filas para todos los npz sin fila. Devuelve cuantas se anadieron."""
        rows = [r for r in (self._row_from_npz(cid) for cid in sorted(self.done_ids() - set(self._rows))) if r is not None]
        if rows:
            self.record_many(rows)
        return len(rows)

    def flush(self, note: str | None = None) -> None:
        """Escribe index.csv y state.json (atomico). Llamar al final de cada lote."""
        with self._lock:
            rows = list(self._rows.values())
            _write_csv(self.index_csv, rows)
            st = self.state
            st["updated"] = _now()
            st["n_rows"] = len(rows)
            st["n_ok"] = sum(r.get("status") in OK_STATUSES for r in rows)
            st["n_failed"] = len(rows) - st["n_ok"]
            st["n_npz"] = len(self.done_ids())
            if note:
                st.setdefault("history", []).append({"ts": st["updated"], "note": note})
                st["history"] = st["history"][-200:]
            _atomic_write_text(self.state_json, json.dumps(st, indent=1, ensure_ascii=False, default=_json_default))

    def index(self):
        """Indice completo (DataFrame si hay pandas; si no, lista de dicts)."""
        with self._lock:
            return _as_table(list(self._rows.values()))

    def failed(self):
        """Filas cuyo status no es ok/cached (para reintentar o inspeccionar)."""
        with self._lock:
            return _as_table([r for r in self._rows.values() if r.get("status") not in OK_STATUSES])

    def summary(self) -> dict:
        ds = dir_size(self.npz_dir)
        rows = list(self._rows.values())
        return {"work_dir": str(self.work_dir), "n_npz": ds["n_files"], "npz_mb": round(ds["bytes"] / 1e6, 2),
                "n_rows": len(rows), "n_ok": sum(r.get("status") in OK_STATUSES for r in rows),
                "n_failed": sum(r.get("status") not in OK_STATUSES for r in rows),
                "last_zip": (self.state.get("last_zip") or {}).get("path"), "drive_dir": str(self.drive_dir)}

    def __repr__(self) -> str:
        s = self.summary()
        return (f"Checkpointer({s['work_dir']}: npz={s['n_npz']} ({s['npz_mb']} MB), filas={s['n_rows']}, "
                f"ok={s['n_ok']}, fallos={s['n_failed']})")

    # ----- zip / descarga / Drive -----
    def _iter_zip_files(self, incremental: bool):
        zipped = set(self.state.get("zipped_ids") or []) if incremental else set()
        seen = set()
        roots = [(self.work_dir, "")]
        try:
            self.npz_dir.relative_to(self.work_dir)
        except ValueError:      # npz fuera de work_dir: se anade bajo npz/
            roots.append((self.npz_dir, "npz/"))
        for root, prefix in roots:
            for dirpath, dirnames, filenames in os.walk(root):
                dp = Path(dirpath)
                if dp == self.zip_dir or self.zip_dir in dp.parents:
                    dirnames[:] = []
                    continue
                dirnames[:] = [d for d in dirnames if d not in ZIP_EXCLUDE_DIRS or (dp / d) == self.npz_dir
                               or self.npz_dir in (dp / d).parents]
                for fn in filenames:
                    p = dp / fn
                    ext = p.suffix.lower()
                    if ext in ZIP_EXCLUDE_EXT or p.name in ZIP_EXCLUDE_NAMES or p.name.endswith(".csv.tmp") or p.name.endswith(".json.tmp"):
                        continue
                    if ext == ".npz" and p.stem in zipped:
                        continue
                    arc = prefix + p.relative_to(root).as_posix()
                    if arc in seen:
                        continue
                    seen.add(arc)
                    yield p, arc

    def zip_results(self, name: str | None = None, incremental: bool = False, compresslevel: int = 6,
                    out_dir: str | Path | None = None, compress_all: bool = False) -> Path:
        """Zip de los resultados (npz + indices + json), SIN videos ni otros zips. Devuelve la ruta.

        name: nombre del zip (por defecto fencingly_results_<fecha>_<n>clips.zip). Si existe, se sustituye.
        incremental=True: solo los npz que no han ido en zips anteriores (partes pequenas; restore() acepta varias).
        Los .npz ya van comprimidos (savez_compressed): se guardan STORED (rapido; DEFLATE solo ganaria ~3 %);
        csv/json/jsonl se comprimen con DEFLATE. compress_all=True fuerza DEFLATE para todo."""
        self.flush()
        files = list(self._iter_zip_files(incremental))
        n_npz = sum(1 for _, a in files if a.endswith(".npz"))
        if name is None:
            name = f"fencingly_{'part' if incremental else 'results'}_{time.strftime('%Y%m%d_%H%M%S')}_{n_npz}clips.zip"
        if not name.lower().endswith(".zip"):
            name += ".zip"
        out_dir = Path(out_dir) if out_dir else self.zip_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / name
        tmp = out.with_suffix(".zip.part")
        t0 = time.time()
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=compresslevel, allowZip64=True) as zf:
            for p, arc in files:
                ct = zipfile.ZIP_STORED if (p.suffix.lower() in STORED_EXT and not compress_all) else zipfile.ZIP_DEFLATED
                zf.write(p, arc, compress_type=ct)
            zf.writestr("zip_meta.json", json.dumps({"created": _now(), "n_files": len(files), "n_npz": n_npz,
                                                     "incremental": incremental, "work_dir": str(self.work_dir),
                                                     "colab": is_colab(), "colab_utils": __version__}, indent=1))
        os.replace(tmp, out)
        size = out.stat().st_size
        with self._lock:
            if incremental:
                z = set(self.state.get("zipped_ids") or [])
                z.update(a.rsplit("/", 1)[-1][:-4] for _, a in files if a.endswith(".npz"))
                self.state["zipped_ids"] = sorted(z)
            self.state["last_zip"] = {"path": str(out), "bytes": size, "n_files": len(files), "n_npz": n_npz,
                                      "incremental": incremental, "ts": _now(), "seconds": round(time.time() - t0, 2)}
        self.flush(note=f"zip {out.name}: {n_npz} npz, {human_bytes(size)}")
        if self.verbose:
            print(f"zip: {out} | {n_npz} npz, {len(files)} ficheros, {human_bytes(size)}, {time.time() - t0:.1f} s")
        return out

    def last_zip(self) -> Path | None:
        lz = (self.state.get("last_zip") or {}).get("path")
        return Path(lz) if lz and Path(lz).is_file() else None

    def download(self, path: str | Path | None = None) -> bool:
        """Descarga al PC con google.colab.files.download (si estamos en Colab); si no, imprime la ruta.

        OJO (Colab): la descarga es asincrona y no empieza hasta que TERMINA la celda; si se encolan varias, el
        navegador pedira permiso para "descargar varios archivos". Para ficheros grandes (> cientos de MB) usa to_drive()."""
        path = Path(path) if path else self.last_zip()
        if path is None or not path.is_file():
            print("download: no hay fichero que descargar (llama antes a zip_results()).")
            return False
        size = human_bytes(path.stat().st_size)
        if is_colab():
            try:
                from google.colab import files  # type: ignore
                files.download(str(path))
                print(f"download: {path.name} ({size}) encolado. El navegador lo descargara cuando termine esta celda; "
                      f"si pregunta por 'varios archivos', pulsa Permitir.")
                return True
            except Exception as e:
                print(f"download: files.download fallo ({e!r}). Alternativa: to_drive() o descargalo desde el panel "
                      f"Archivos de Colab: {path}")
                return False
        print(f"download: (fuera de Colab) el fichero esta en {path} ({size})")
        return False

    def to_drive(self, path: str | Path | None = None, drive_dir: str | Path | None = None) -> Path | None:
        """Copia un fichero a Google Drive montado (por defecto /content/drive/MyDrive/fencingly). None si no hay Drive.

        Copia a <nombre>.tmp y renombra (nunca deja un zip a medias con el nombre final). Verifica el tamano."""
        path = Path(path) if path else self.last_zip()
        if path is None or not path.is_file():
            print("to_drive: no hay fichero que copiar (llama antes a zip_results()).")
            return None
        drive_dir = Path(drive_dir) if drive_dir else self.drive_dir
        root = Path(DRIVE_ROOT)
        if str(drive_dir).startswith(str(root)) and not drive_mounted(str(root)):
            print(f"to_drive: Drive NO esta montado ({root}); el zip sigue en {path}. "
                  f"Monta con mount_drive() o descargalo con download().")
            return None
        try:
            drive_dir.mkdir(parents=True, exist_ok=True)
            dest = drive_dir / path.name
            tmp = drive_dir / (path.name + ".tmp")
            t0 = time.time()
            shutil.copyfile(path, tmp)
            os.replace(tmp, dest)
            if dest.stat().st_size != path.stat().st_size:
                raise IOError(f"tamano distinto tras copiar: {dest.stat().st_size} != {path.stat().st_size}")
            if self.verbose:
                print(f"to_drive: {dest} ({human_bytes(dest.stat().st_size)}, {time.time() - t0:.1f} s)")
            with self._lock:
                self.state["last_drive_copy"] = {"path": str(dest), "ts": _now()}
            return dest
        except Exception as e:
            print(f"to_drive: fallo copiando a {drive_dir}: {e!r}. El zip sigue en {path}.")
            return None

    def restore(self, zip_path: str | Path, overwrite: bool = False, skip_videos: bool = True):
        """Descomprime un zip de resultados en work_dir y devuelve el indice de lo ya procesado (DataFrame).

        - Acepta zips de zip_results() (completos o incrementales, varios seguidos) y zips hechos a mano de la carpeta.
        - Los npz van a npz_dir; index.jsonl se FUSIONA (no se pisa); videos y otros zips se ignoran.
        - Idempotente: lo que ya existe no se toca (overwrite=False). Despues, process_in_batches salta los npz existentes."""
        zip_path = Path(zip_path)
        if not zip_path.is_file():
            raise FileNotFoundError(zip_path)
        t0 = time.time()
        n_new = n_skip = n_ign = 0
        merged_rows: dict[str, dict] = {}
        csv_rows: dict[str, dict] = {}
        restored_npz: list[str] = []
        made_dirs: set[Path] = set()
        with zipfile.ZipFile(zip_path) as zf:
            infos = [i for i in zf.infolist() if not i.is_dir()]
            rels = [(_safe_member_path(i.filename), i) for i in infos]
            rels = [(r, i) for r, i in rels if r]
            tops = {r.split("/")[0] for r, _ in rels if "/" in r}
            strip = None
            if len(tops) == 1 and all("/" in r for r, _ in rels):
                top = tops.pop()
                if top not in ("npz",):
                    strip = top + "/"
            for rel, info in rels:
                if strip and rel.startswith(strip):
                    rel = rel[len(strip):]
                ext = Path(rel).suffix.lower()
                base = rel.rsplit("/", 1)[-1]
                if (skip_videos and ext in VIDEO_EXT) or ext in (".zip", ".part", ".tmp") or base == "zip_meta.json":
                    n_ign += 1
                    continue
                if base in ("index.jsonl",):
                    with zf.open(info) as f:
                        for line in f.read().decode("utf-8", "replace").splitlines():
                            line = line.strip()
                            if line:
                                try:
                                    r = json.loads(line)
                                    if isinstance(r, dict) and r.get("clip_id"):
                                        merged_rows[str(r["clip_id"])] = r
                                except json.JSONDecodeError:
                                    pass
                    continue
                if base == "index.csv":     # solo se usa si el zip no trae index.jsonl (zip hecho a mano)
                    with zf.open(info) as f:
                        for r in csv.DictReader(io.StringIO(f.read().decode("utf-8", "replace"))):
                            if r.get("clip_id"):
                                csv_rows[str(r["clip_id"])] = {k: v for k, v in r.items() if v not in (None, "")}
                    continue
                if base == "state.json":
                    n_ign += 1          # se regenera desde las filas
                    continue
                if ext == ".npz":
                    dest = self.npz_dir / base
                else:
                    dest = self.work_dir / rel
                if dest.exists() and not overwrite:
                    n_skip += 1
                    if ext == ".npz":
                        restored_npz.append(dest.stem)
                    continue
                if dest.parent not in made_dirs:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    made_dirs.add(dest.parent)
                with zf.open(info) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
                n_new += 1
                if ext == ".npz":
                    restored_npz.append(dest.stem)
        if not merged_rows and csv_rows:
            merged_rows = csv_rows
        with self._lock:
            new_rows = [r for cid, r in merged_rows.items() if cid not in self._rows]
            added = len(self.record_many(new_rows)) if new_rows else 0
            z = set(self.state.get("zipped_ids") or [])
            z.update(restored_npz)
            self.state["zipped_ids"] = sorted(z)
        rebuilt = self.rebuild_index()
        self.flush(note=f"restore {zip_path.name}: {n_new} nuevos, {n_skip} ya existian")
        if self.verbose:
            print(f"restore: {zip_path.name} -> {n_new} ficheros nuevos, {n_skip} ya existian, {n_ign} ignorados | "
                  f"filas anadidas: {added} (+{rebuilt} reconstruidas desde npz) | npz hechos ahora: {len(self.done_ids())} "
                  f"| {time.time() - t0:.1f} s")
        return self.index()


# --------------------------------------------------------------------------------------------------- lotes
def _short_tb(e: BaseException) -> str:
    tb = traceback.extract_tb(e.__traceback__)
    if not tb:
        return ""
    fr = tb[-1]
    return f"{Path(fr.filename).name}:{fr.lineno} in {fr.name}"


def process_in_batches(paths: Sequence[str | Path], fn: Callable[[Path], dict | None], batch_size: int = 25,
                       delete_videos: bool = False, progress: bool = True,
                       on_batch_end: Callable[[int], Any] | None = None, *, ckpt: Checkpointer | None = None,
                       npz_dir: str | Path | None = None, delete_failed: bool = False, max_batches: int | None = None,
                       max_seconds: float | None = None, min_free_gb: float | None = None, desc: str = "clips",
                       no_delete_under: Sequence[str] = (DRIVE_ROOT,)):
    """Procesa clips por lotes con barra de progreso, capturando errores por clip y reanudando.

    paths          rutas a los videos (el clip_id es el nombre sin extension).
    fn             fn(path) -> dict (fila de metadatos; p.ej. dataset.process_clip). Debe escribir <clip_id>.npz en
                   npz_dir (o ckpt.npz_dir). Las excepciones se capturan: fila con status="error" y se sigue.
    batch_size     clips por lote; al final de cada lote se escribe index.csv/state.json y se llama on_batch_end(i).
    delete_videos  True: borra el video tras procesarlo con exito (status ok/cached) o si ya tenia npz (saltado).
                   Los videos de clips fallidos se conservan para reintentar (delete_failed=True los borra tambien).
                   SEGURIDAD: nunca se borra nada bajo no_delete_under (por defecto /content/drive: tus originales).
    on_batch_end   callback on_batch_end(batch_idx) (0-based); sus excepciones se muestran pero no paran el bucle.
    ckpt / npz_dir donde viven los npz (para saltar los ya hechos). Con ckpt, cada fila se persiste al momento.
    max_batches    parar tras N lotes de trabajo NUEVO (los clips ya hechos no cuentan): util para partir el trabajo en
                   celdas -> al terminar cada celda se descarga el zip y se vuelve a ejecutar la celda para seguir.
    max_seconds    parar (limpiamente, al final de un lote) cuando se supere este tiempo.
    min_free_gb    parar si el disco baja de este umbral (evita llenar el disco de Colab).
    Reanudacion: primero se separan los clips con npz (se saltan en bloque, sin abrir el video) y los lotes se forman
    solo con los pendientes. Devuelve el indice de ESTA llamada (DataFrame; lista de dicts si no hay pandas).
    Ctrl-C / "Interrumpir ejecucion": guarda lo hecho y sale.
    """
    paths = [Path(p) for p in paths]
    if ckpt is not None:
        npz_root: Path | None = ckpt.npz_dir
    elif npz_dir is not None:
        npz_root = Path(npz_dir)
        npz_root.mkdir(parents=True, exist_ok=True)
    else:
        npz_root = None
        print("process_in_batches: sin ckpt ni npz_dir no se puede saltar lo ya hecho (se procesa todo).")
    n = len(paths)
    batch_size = max(1, int(batch_size))
    rows: list[dict] = []
    c = {"ok": 0, "skip": 0, "fail": 0, "del": 0}
    t_start = time.time()
    stop_reason = None

    protected = [str(Path(d)) for d in (no_delete_under or ())]
    warned = {"protected": False}

    def _delete_video(path: Path, row: dict):
        if delete_videos and path.suffix.lower() in VIDEO_EXT and path.is_file():
            try:
                candidates = {str(path), str(path.resolve())}
            except OSError:
                candidates = {str(path)}
            if any(s.startswith(d) for s in candidates for d in protected):
                row["video_deleted"] = False
                if not warned["protected"]:
                    warned["protected"] = True
                    _say(bar, f"delete_videos: NO se borran videos bajo {protected} (originales protegidos).")
                return
            try:
                path.unlink()
                c["del"] += 1
                row["video_deleted"] = True
            except OSError as e:
                row["delete_error"] = repr(e)

    # 1) separar hechos (npz existente) de pendientes: una pasada rapida por el disco, sin abrir videos
    todo: list[Path] = []
    done_paths: list[Path] = []
    for path in paths:
        npz = (npz_root / f"{path.stem}.npz") if npz_root is not None else None
        try:
            done = npz is not None and npz.is_file() and npz.stat().st_size > 0
        except OSError:
            done = False
        (done_paths if done else todo).append(path)
    n_batches = (len(todo) + batch_size - 1) // batch_size
    if done_paths:
        print(f"process_in_batches: {len(done_paths)} clips ya tienen npz (se saltan) | {len(todo)} pendientes en {n_batches} lotes de {batch_size}")
    bar = _bar(n, desc, progress)
    try:
        for path in done_paths:
            row = {"clip_id": path.stem, "status": "skipped"}
            if ckpt is not None:
                prev = ckpt.ensure_row(path.stem)
                if prev:
                    row = {**prev, "status": "skipped"}
            c["skip"] += 1
            _delete_video(path, row)
            rows.append(row)
            bar.update(1)
        if done_paths:
            bar.set_postfix(ok=c["ok"], skip=c["skip"], fail=c["fail"], **({"del": c["del"]} if delete_videos else {}))
        # 2) lotes de pendientes
        for b in range(n_batches):
            if max_batches is not None and b >= max_batches:
                stop_reason = f"max_batches={max_batches} (quedan {len(todo) - b * batch_size} clips: vuelve a ejecutar)"
                break
            for path in todo[b * batch_size:(b + 1) * batch_size]:
                clip_id = path.stem
                t0 = time.time()
                try:
                    out = fn(path)
                    row = dict(out) if isinstance(out, dict) else {}
                    row.setdefault("clip_id", clip_id)
                    row.setdefault("status", "ok")
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    row = {"clip_id": clip_id, "status": "error", "error": f"{type(e).__name__}: {e}"[:500],
                           "error_where": _short_tb(e)}
                row.setdefault("seconds", round(time.time() - t0, 2))
                row["batch"] = b
                ok_ = row["status"] in OK_STATUSES
                c["ok" if ok_ else "fail"] += 1
                if ckpt is not None:
                    ckpt.record(row)
                if ok_ or delete_failed:
                    _delete_video(path, row)
                rows.append(row)
                bar.update(1)
                bar.set_postfix(ok=c["ok"], skip=c["skip"], fail=c["fail"], **({"del": c["del"]} if delete_videos else {}))
            # fin de lote
            if ckpt is not None:
                ckpt.state["batches_done"] = int(ckpt.state.get("batches_done", 0)) + 1
                ckpt.flush()
            if on_batch_end is not None:
                try:
                    on_batch_end(b)
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    _say(bar, f"[lote {b}] on_batch_end fallo: {e!r} (se continua)")
            if max_seconds is not None and time.time() - t_start > max_seconds:
                stop_reason = f"max_seconds={max_seconds}"
                break
            if min_free_gb is not None:
                free = shutil.disk_usage(str(npz_root or Path.cwd())).free / 1e9
                if free < min_free_gb:
                    stop_reason = f"disco casi lleno ({free:.1f} GB libres < {min_free_gb} GB)"
                    break
    except KeyboardInterrupt:
        stop_reason = "interrumpido por el usuario"
        if ckpt is not None:
            ckpt.flush(note="interrumpido")
        raise
    finally:
        bar.close()
        el = time.time() - t_start
        done_total = f" | npz totales: {len(ckpt.done_ids())}" if ckpt is not None else ""
        msg = (f"process_in_batches: {len(rows)}/{n} clips vistos en {el:.1f} s | ok={c['ok']} saltados={c['skip']} "
               f"fallos={c['fail']}" + (f" borrados={c['del']}" if delete_videos else "") + done_total
               + (f" | parado: {stop_reason}" if stop_reason else ""))
        print(msg)
    return _as_table(rows)


# --------------------------------------------------------------------------------------------------- descargas
class _Throttle:
    """Separacion minima entre inicios de peticion (compartida por todos los hilos)."""

    def __init__(self, min_interval: float):
        self.min_interval = max(0.0, float(min_interval))
        self._lock = threading.Lock()
        self._last = 0.0

    def wait(self):
        if self.min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            delay = self._last + self.min_interval - now
            if delay > 0:
                time.sleep(delay)
                now = time.monotonic()
            self._last = now


def _fetch_to_file(url: str, tmp: Path, headers: dict, timeout: float) -> tuple[int, int | None]:
    req = urllib.request.Request(url, headers=headers)
    n = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
        length = resp.headers.get("Content-Length")
        expected = int(length) if length and length.isdigit() else None
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
            n += len(chunk)
    if expected is not None and n != expected:
        raise http.client.IncompleteRead(b"", expected - n)
    return n, expected


def _download_one(url: str, out: Path, headers: dict, retries: int, timeout: float, backoff: float,
                  retry_statuses: tuple, throttle: _Throttle, stop: threading.Event) -> dict:
    res = {"url": url, "path": str(out), "status": "error", "bytes": 0, "attempts": 0, "http_status": None, "error": None}
    tmp = out.with_suffix(out.suffix + ".part")
    t0 = time.time()
    for attempt in range(retries + 1):
        if stop.is_set():
            res.update(status="aborted", error="abortado (demasiados errores seguidos)")
            break
        res["attempts"] = attempt + 1
        throttle.wait()
        try:
            n, _exp = _fetch_to_file(url, tmp, headers, timeout)
            os.replace(tmp, out)
            res.update(status="ok", bytes=n, http_status=200, error=None)
            break
        except urllib.error.HTTPError as e:
            res.update(http_status=e.code, error=f"HTTP {e.code} {e.reason}")
            retry_after = e.headers.get("Retry-After") if e.headers else None
            if e.code in retry_statuses and attempt < retries:
                wait = float(retry_after) if retry_after and str(retry_after).isdigit() else backoff * (2 ** attempt)
                time.sleep(min(60.0, wait + random.uniform(0, 0.3 * backoff)))
                continue
            break   # 401/403/404...: reintentar no sirve
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, http.client.HTTPException, OSError) as e:
            res.update(error=f"{type(e).__name__}: {e}"[:300])
            if attempt < retries:
                time.sleep(min(60.0, backoff * (2 ** attempt) + random.uniform(0, 0.3 * backoff)))
                continue
            break
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
    res["seconds"] = round(time.time() - t0, 2)
    return res


def download_clips(urls: Sequence[str], dest: str | Path, headers: dict | None = None, max_workers: int = 4,
                   delete_after: Callable[[Path], Any] | None = None, *, names: Sequence[str] | None = None,
                   retries: int = 3, timeout: float = 60.0, backoff: float = 1.0, skip_existing: bool = True,
                   progress: bool = True, min_interval: float = 0.0, abort_after: int | None = 10,
                   retry_statuses: tuple = (408, 425, 429, 500, 502, 503, 504)) -> list[dict]:
    """Descarga concurrente con reintentos (backoff exponencial) y barra de progreso.

    urls           lista de URLs; el nombre de fichero es el ultimo segmento de la URL (o names[i]).
    dest           carpeta destino. Cada fichero se baja a <nombre>.part y se renombra al acabar (nunca quedan
                   ficheros a medias con el nombre final); si ya existe (>0 bytes) se salta (skip_existing).
    headers        cabeceras HTTP (por defecto DEFAULT_HEADERS: Referer + User-Agent de navegador).
    max_workers    descargas simultaneas (hilos).
    delete_after   callable(path) que se ejecuta en el hilo PRINCIPAL sobre cada fichero descargado (p.ej. la funcion de
                   proceso del clip); si no lanza excepcion, el video se BORRA. Asi disco = solo los videos en vuelo.
                   None: conservar los videos.
    retries/backoff/timeout  reintentos por fichero en errores de red y HTTP 408/425/429/5xx (Retry-After se respeta).
                   401/403/404 no se reintentan (reintentar un 403 solo empeora el bloqueo).
    min_interval   segundos minimos entre inicios de peticion (compartido entre hilos): cortesia con el servidor.
    abort_after    si N descargas seguidas fallan con error definitivo (p.ej. 403 de clips.fencingdatabase.com), se
                   abortan las restantes (None = nunca abortar).
    Devuelve una lista de dicts: url, path, status (ok|exists|error|aborted), bytes, attempts, http_status, error,
    seconds y, con delete_after, processed (lo que devolvio) / process_error / deleted.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    headers = dict(DEFAULT_HEADERS if headers is None else headers)
    urls = list(urls)
    if names is not None and len(names) != len(urls):
        raise ValueError("names debe tener la misma longitud que urls")
    jobs: list[tuple[str, Path]] = []
    for i, u in enumerate(urls):
        if names is not None:
            name = str(names[i])
        else:
            name = urllib.parse.unquote(urllib.parse.urlsplit(u).path.rsplit("/", 1)[-1]) or f"clip_{i}"
        name = name.replace("/", "_").replace("\\", "_")
        if not Path(name).suffix:
            name += ".mp4"
        jobs.append((u, dest / name))
    results: list[dict | None] = [None] * len(jobs)
    stop = threading.Event()
    throttle = _Throttle(min_interval)
    consecutive_fatal = 0
    bar = _bar(len(jobs), "descargas", progress, unit="clip")
    t0 = time.time()

    def _post(i: int, r: dict):
        """Tras la descarga (en el hilo principal): procesar y borrar si procede."""
        if delete_after is not None and r["status"] in ("ok", "exists"):
            p = Path(r["path"])
            try:
                r["processed"] = delete_after(p)
                try:
                    p.unlink()
                    r["deleted"] = True
                except OSError as e:
                    r["delete_error"] = repr(e)
            except KeyboardInterrupt:
                raise
            except Exception as e:
                r["process_error"] = f"{type(e).__name__}: {e}"[:300]
        results[i] = r

    ex = ThreadPoolExecutor(max_workers=max(1, int(max_workers)))
    futures = {}
    try:
        for i, (u, out) in enumerate(jobs):
            if skip_existing and out.is_file() and out.stat().st_size > 0:
                _post(i, {"url": u, "path": str(out), "status": "exists", "bytes": out.stat().st_size, "attempts": 0,
                          "http_status": None, "error": None, "seconds": 0.0})
                bar.update(1)
                continue
            futures[ex.submit(_download_one, u, out, headers, retries, timeout, backoff, retry_statuses, throttle, stop)] = i
        for fut in as_completed(futures):
            i = futures[fut]
            r = fut.result()
            if r["status"] == "ok":
                consecutive_fatal = 0
            elif r["status"] == "error" and r.get("http_status") in (401, 403, 404):
                consecutive_fatal += 1
                if abort_after is not None and consecutive_fatal >= abort_after and not stop.is_set():
                    stop.set()
                    _say(bar, f"download_clips: {consecutive_fatal} errores HTTP {r.get('http_status')} seguidos -> se abortan "
                              f"las descargas restantes (el servidor bloquea la descarga masiva).")
            _post(i, r)
            bar.update(1)
            n_ok = sum(1 for x in results if x and x["status"] in ("ok", "exists"))
            n_err = sum(1 for x in results if x and x["status"] in ("error", "aborted"))
            bar.set_postfix(ok=n_ok, err=n_err)
    except KeyboardInterrupt:
        stop.set()
        ex.shutdown(wait=False, cancel_futures=True)
        for i, (u, out) in enumerate(jobs):
            if results[i] is None:
                results[i] = {"url": u, "path": str(out), "status": "aborted", "bytes": 0, "attempts": 0,
                              "http_status": None, "error": "interrumpido", "seconds": 0.0}
        print("download_clips: interrumpido por el usuario.")
        raise
    finally:
        ex.shutdown(wait=True)
        bar.close()
    out_rows = [r if r is not None else {"url": u, "path": str(o), "status": "aborted", "bytes": 0, "attempts": 0,
                                         "http_status": None, "error": "abortado", "seconds": 0.0}
                for r, (u, o) in zip(results, jobs)]
    n_ok = sum(r["status"] == "ok" for r in out_rows)
    n_ex = sum(r["status"] == "exists" for r in out_rows)
    n_err = sum(r["status"] == "error" for r in out_rows)
    n_ab = sum(r["status"] == "aborted" for r in out_rows)
    mb = sum(r.get("bytes", 0) for r in out_rows if r["status"] == "ok") / 1e6
    el = time.time() - t0
    print(f"download_clips: {n_ok} descargados ({mb:.1f} MB, {mb / max(el, 1e-6):.1f} MB/s), {n_ex} ya existian, "
          f"{n_err} errores, {n_ab} abortados | {el:.1f} s")
    if n_err:
        codes: dict[Any, int] = {}
        for r in out_rows:
            if r["status"] == "error":
                k = r.get("http_status") or (r.get("error") or "?").split(":")[0]
                codes[k] = codes.get(k, 0) + 1
        print(f"  errores por tipo: {codes}")
    return out_rows
