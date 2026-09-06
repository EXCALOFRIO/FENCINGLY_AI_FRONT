"""dataset_update: volver otro dia con el zip de la Parte 1, comparar con el JSON ACTUAL de fencingdatabase y
procesar SOLO lo nuevo (sin perder nada de lo ya hecho: npz, indice, columnas OCR, store).

Flujo tipico (celda del notebook, ver notebook_cells.md):

    from dataset_update import restore_and_update, merge_after_processing, stamp, footer_text, manifest_diff_report
    GLOBAL_SPLITS = "/content/drive/MyDrive/fencingly/tournament_splits_global.json"
    R = restore_and_update("/content/drive/MyDrive/fencingly/parte1_20260905_0145_n33.zip", WORK_DIR, weapon="foil", split_registry=GLOBAL_SPLITS)
    print(R["report_md"])                       # que ha cambiado desde la ultima vez (nuevos / eliminados / cambiados)
    plan = R["plan"]                            # DataFrame de clips pendientes (nuevos coherentes sin npz), priorizados
    ... descargar + procesar plan.download_url / plan.clip_id (pipeline.process_many o process_in_batches) ...
    index = merge_after_processing(WORK_DIR, split_registry=GLOBAL_SPLITS)  # npz + manifiesto NUEVO + OCR previo
    dv = stamp(WORK_DIR)                        # data_version.json ("datos hasta <fecha>")
    print(footer_text(dv))                      # pie para la web y el PDF

Ficheros que gestiona dentro de work_dir:
    all_gfy_info.json        JSON actual (el anterior queda en all_gfy_info.prev.json mientras dura la sesion)
    all_gfy_info.meta.json   fecha de descarga + sha1 del JSON (sobrevive al zip; el mtime NO sobrevive a extractall)
    manifest_<arma>.csv      manifiesto NUEVO (el anterior queda en manifest_<arma>.prev.csv)
    update_diff.md/.json     informe de diferencias legible / resumen numerico
    plan_update.csv          clips pendientes priorizados (lo que devuelve plan_update)
    npz/index.csv            indice fusionado (proceso + manifiesto + OCR) que leen store.build_store, la web y la Parte 3
    data_version.json        version de los datos: fecha del JSON, nº clips, nº procesados, hash corto, ultimo proceso

Reglas de decision (casos limite):
  * Clip ELIMINADO del JSON: se conserva su npz (trabajo valido) pero en el indice queda flag="removed_from_json" y
    label_ok=False -> el store (only_label_ok=True) y el entrenamiento lo excluyen; la web lo ve como no coherente.
  * Clip CAMBIADO (marcador/touch/nombres): NO se reprocesa el video (las poses no dependen de la etiqueta); el indice
    toma las columnas del manifiesto NUEVO en merge_after_processing. Si el cambio lo vuelve coherente y no tiene npz,
    entra en el plan con reason="newly_coherent". Si un cambio en un clip altera la coherencia de sus vecinos del
    asalto, esos aparecen como "relabeled" en el diff (tampoco requieren reproceso).
  * Clip FALLIDO antes (status error/pose_fail, sin npz): entra en el plan con reason="retry" (prioridad baja).
    "no_lights" NO se reintenta por defecto (fallo determinista del video), salvo retry_statuses lo incluya.
  * Reanudacion: la existencia de <clip_id>.npz (>0 bytes) es la unica verdad de "hecho"; process_in_batches y
    pipeline.process_many saltan esos clips, y Checkpointer.zip_results(incremental=True) solo empaqueta los npz que no
    fueron en zips anteriores (restore() registra los restaurados como ya zipeados).
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

try:  # dentro del paquete fencingly_v2
    from . import manifest as M, data_source as DS, colab_utils as cu, split_contract as SC  # type: ignore
except ImportError:  # modulo suelto junto al repo (sys.path debe contener la carpeta del repo)
    from fencingly_v2 import manifest as M, data_source as DS, colab_utils as cu, split_contract as SC  # type: ignore

__all__ = ["data_version", "stamp", "compare_with_latest", "manifest_diff_report", "plan_update",
           "merge_after_processing", "restore_and_update", "refresh_json", "footer_text", "dummy_process_clip",
           "OK_STATUSES", "COMPARE_FIELDS", "prepare_manifest"]

OK_STATUSES = ("ok", "cached")
COMPARE_FIELDS = ("left_score", "right_score", "touch", "fotl_name", "fotr_name", "tournament_id", "gender")
LABEL_COLS = ("tournament_id", "year", "gender", "fotl_name", "fotr_name", "left_score", "right_score", "touch", "y",
              "bout_id", "phrase_idx", "d_left", "d_right", "flag", "label_ok", "split", "download_url", "weapon",
              "video_sha256", "input_npz_sha256", "duplicate_group_id", "split_registry_sha256")
JSON_NAME = "all_gfy_info.json"
JSON_META = "all_gfy_info.meta.json"
VERSION_FILE = "data_version.json"


# ------------------------------------------------------------------------------------------------------ utilidades
def _now_iso() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def _fmt_date(iso: str | None, with_time: bool = False) -> str:
    if not iso:
        return "?"
    try:
        d = _dt.datetime.fromisoformat(str(iso))
        return d.strftime("%d/%m/%Y %H:%M") if with_time else d.strftime("%d/%m/%Y")
    except ValueError:
        return str(iso)[:10]


def _mtime_iso(p: Path) -> str:
    return _dt.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds")


def json_hash(path: str | Path, n: int = 12) -> str:
    """sha1 corto del fichero (43 MB -> ~0.1 s)."""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def _truthy(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])


def _norm_val(v) -> str:
    """Valor comparable entre JSON (int) y CSV (float/str): NaN/None -> '', 3.0 -> '3', '  x ' -> 'x'."""
    if v is None:
        return ""
    if isinstance(v, float):
        if np.isnan(v):
            return ""
        if v.is_integer():
            return str(int(v))
        return repr(v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    try:
        if pd.isna(v):
            return ""
    except (TypeError, ValueError):
        pass
    return str(v).strip()


def _npz_dir(work_dir: Path) -> Path:
    return Path(work_dir) / "npz"


def _done_ids(npz_dir: Path) -> set[str]:
    out = set()
    if not Path(npz_dir).is_dir():
        return out
    for p in Path(npz_dir).glob("*.npz"):
        try:
            if p.stat().st_size > 0 and not p.name.endswith(".tmp.npz"):
                out.add(p.stem)
        except OSError:
            pass
    return out


def _read_csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, low_memory=False) if Path(p).is_file() and Path(p).stat().st_size > 0 else pd.DataFrame()


def _read_index(work_dir: Path) -> pd.DataFrame:
    """Indice mas completo disponible: npz/index.csv (fusionado) > index.csv (Checkpointer) > index.jsonl."""
    work_dir = Path(work_dir)
    for p in (work_dir / "npz" / "index.csv", work_dir / "index.csv"):
        df = _read_csv(p)
        if len(df) and "clip_id" in df.columns:
            return df
    jl = work_dir / "index.jsonl"
    rows: dict[str, dict] = {}
    if jl.is_file():
        for line in jl.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line:
                try:
                    r = json.loads(line)
                    if isinstance(r, dict) and r.get("clip_id"):
                        rows[str(r["clip_id"])] = r
                except json.JSONDecodeError:
                    pass
    return pd.DataFrame(list(rows.values()))


def _load_json_clips(path: Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _annotate_tournaments(man: pd.DataFrame) -> pd.DataFrame:
    """Como la celda 3 del notebook: si existe fencingly_v2.tournaments se anaden sede/tipo/formato."""
    try:
        try:
            from . import tournaments as TN  # type: ignore
        except ImportError:
            from fencingly_v2 import tournaments as TN  # type: ignore
        return TN.annotate(man, TN.TOURNAMENTS_CSV)
    except Exception:
        return man


def _write_json(p: Path, obj) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, p)


def _read_json(p: Path) -> dict:
    try:
        return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).is_file() else {}
    except Exception:
        return {}


# ------------------------------------------------------------------------------------------------------ JSON actual
def _json_meta(work_dir: Path, json_path: Path, source: str | None = None, downloaded: str | None = None) -> dict:
    """Sidecar all_gfy_info.meta.json: fecha de descarga + sha1. Se crea si no existe (fecha = mtime del fichero)."""
    meta_p = Path(work_dir) / JSON_META
    h = json_hash(json_path)
    meta = _read_json(meta_p)
    if meta.get("sha1") != h or downloaded:
        meta = {"sha1": h, "bytes": json_path.stat().st_size, "downloaded": downloaded or _mtime_iso(json_path),
                "date_source": "download" if downloaded else "mtime", "source": source or meta.get("source") or DS.REMOTE_JSON}
        _write_json(meta_p, meta)
    return meta


def refresh_json(work_dir: str | Path, repo_dir: str | Path | None = None, weapon: str = "foil", prefer_remote: bool = True,
                 verbose: bool = True) -> tuple[list[dict], str, dict]:
    """Trae el JSON ACTUAL aunque en work_dir haya uno restaurado del zip (data_source lo usaria como cache).

    El JSON anterior pasa a all_gfy_info.prev.json. Si la descarga falla se vuelve a usar el anterior (avisando) y, si
    tampoco hay, el JSON del repo. Devuelve (clips del arma, origen, meta {n_total, downloaded, sha1, fallback})."""
    work_dir = Path(work_dir); work_dir.mkdir(parents=True, exist_ok=True)
    cur, prev = work_dir / JSON_NAME, work_dir / "all_gfy_info.prev.json"
    prev_meta = None
    if cur.is_file():
        prev_meta = _json_meta(work_dir, cur)
        if prefer_remote:
            shutil.copyfile(cur, prev)          # copia (no move): si la descarga falla, el actual sigue siendo valido
            cur.unlink()
    data, origin, fallback = None, "", None
    if prefer_remote:
        t0 = time.time()
        data, origin = DS.fetch_all_clips(cur)
        if data is not None:
            origin = f"{origin} en {time.time() - t0:.1f} s"
    if data is None:
        if prev.is_file() and not cur.is_file():
            shutil.move(str(prev), str(cur))
        if cur.is_file():
            data = _load_json_clips(cur); fallback = "json_previo"
            origin = (f"{origin} -> " if origin else "") + f"se usa el JSON anterior de work_dir ({_fmt_date((prev_meta or {}).get('downloaded'))})"
        elif repo_dir is not None:
            clips, origin2 = DS.load_clip_list(work_dir, repo_dir, weapon, prefer_remote=False)
            data = None; fallback = "json_repo"; origin = (origin or "remoto desactivado") + " -> " + origin2
            meta = {"n_total": None, "n_weapon": len(clips), "downloaded": None, "sha1": None, "fallback": fallback, "origin": origin}
            if verbose:
                print("refresh_json:", origin)
            return clips, origin, meta
        else:
            raise RuntimeError(f"No hay JSON: descarga fallida ({origin}) y no existe {cur}")
    downloaded = _now_iso() if fallback is None else None
    jm = _json_meta(work_dir, cur, source=DS.REMOTE_JSON, downloaded=downloaded)
    clips = [c for c in data if c.get("weapon") == weapon]
    meta = {"n_total": len(data), "n_weapon": len(clips), "downloaded": jm["downloaded"], "sha1": jm["sha1"], "fallback": fallback,
            "origin": origin, "prev_sha1": (prev_meta or {}).get("sha1"), "prev_downloaded": (prev_meta or {}).get("downloaded")}
    if verbose:
        print(f"refresh_json: {origin} | total {len(data)} clips, {weapon}: {len(clips)} | fecha datos {_fmt_date(jm['downloaded'], True)}"
              + (f" | JSON anterior: {_fmt_date(meta['prev_downloaded'], True)} ({'igual' if meta['prev_sha1'] == jm['sha1'] else 'distinto'})" if prev_meta else ""))
    return clips, origin, meta


# ------------------------------------------------------------------------------------------------------ version
def data_version(work_dir: str | Path, weapon: str = "foil", write: bool = True, clips: Sequence[dict] | None = None) -> dict:
    """Version de los datos del work_dir (se guarda en data_version.json si write=True).

    Campos: json_date (fecha de DESCARGA del JSON: sidecar meta > data_version previo > mtime), json_hash (sha1 corto),
    n_clips_total (3 armas), n_clips_weapon, n_coherent (label_ok del manifiesto), n_tournaments, years, n_processed_ok,
    n_two_lights, n_failed, last_process (ultimo ts del indice o mtime del ultimo npz), version (AAAAMMDD-hash), stamped."""
    work_dir = Path(work_dir)
    jp = work_dir / JSON_NAME
    prev = _read_json(work_dir / VERSION_FILE)
    dv: dict = {"work_dir": str(work_dir), "weapon": weapon, "stamped": _now_iso()}
    # --- JSON (fichero de work_dir; `clips` solo se usa si no hay fichero)
    if jp.is_file():
        h = json_hash(jp)
        meta = _read_json(work_dir / JSON_META)
        if meta.get("sha1") == h and meta.get("downloaded"):
            date, src = meta["downloaded"], meta.get("date_source", "meta")
        elif prev.get("json_hash") == h and prev.get("json_date"):
            date, src = prev["json_date"], "data_version_previo"
        else:
            date, src = _mtime_iso(jp), "mtime"
        dv.update(json_path=str(jp), json_hash=h, json_bytes=jp.stat().st_size, json_date=date, json_date_source=src)
        data = _load_json_clips(jp)
        dv["n_clips_total"] = len(data)
        clips_w = [c for c in data if c.get("weapon") == weapon]
        dv["n_clips_weapon"] = len(clips_w)
    elif clips is not None and len(clips) and isinstance(clips[0], dict):
        clips_w = [c for c in clips if c.get("weapon") == weapon]
        multi = any(c.get("weapon") != weapon for c in clips)
        dv.update(json_path=None, json_hash=None, json_date=prev.get("json_date"), json_date_source="lista_en_memoria",
                  n_clips_total=len(clips) if multi else prev.get("n_clips_total"), n_clips_weapon=len(clips_w))
    else:
        dv.update(json_path=None, json_hash=None, json_date=prev.get("json_date"), json_date_source="sin_json",
                  n_clips_total=prev.get("n_clips_total"), n_clips_weapon=prev.get("n_clips_weapon"))
        clips_w = None
    # --- manifiesto
    mp = work_dir / f"manifest_{weapon}.csv"
    man = _read_csv(mp)
    if not len(man) and clips_w:
        man = _as_manifest(clips_w, weapon)
    if len(man):
        dv["n_coherent"] = int(_truthy(man["label_ok"]).sum()) if "label_ok" in man.columns else None
        dv["n_tournaments"] = int(man["tournament_id"].nunique()) if "tournament_id" in man.columns else None
        yrs = pd.to_numeric(man["year"], errors="coerce").dropna() if "year" in man.columns else pd.Series(dtype=float)
        dv["years"] = [int(yrs.min()), int(yrs.max())] if len(yrs) else None
        dv["n_manifest"] = int(len(man))
        if dv.get("n_clips_weapon") is None:
            dv["n_clips_weapon"] = int(len(man))
    else:
        dv.update(n_coherent=None, n_tournaments=None, years=None, n_manifest=0)
    # --- procesado
    npz_dir = _npz_dir(work_dir)
    done = _done_ids(npz_dir)
    idx = _read_index(work_dir)
    dv["n_npz"] = len(done)
    if len(idx) and "status" in idx.columns:
        ok = idx[idx["status"].astype(str).isin(OK_STATUSES)]
        dv["n_processed_rows"] = int(len(idx)); dv["n_processed_ok"] = int(len(ok)); dv["n_failed"] = int(len(idx) - len(ok))
        dv["n_two_lights"] = int((pd.to_numeric(ok.get("n_valid_lights", pd.Series(dtype=float)), errors="coerce") == 2).sum())
        if "label_ok" in ok.columns:
            dv["n_processed_coherent"] = int(_truthy(ok["label_ok"]).sum())
        ts = pd.to_datetime(idx.get("ts", pd.Series(dtype=str)), errors="coerce").dropna()
        dv["last_process"] = ts.max().isoformat(timespec="seconds") if len(ts) else None
        dv["status_counts"] = {str(k): int(v) for k, v in idx["status"].astype(str).value_counts().items()}
    else:
        dv.update(n_processed_rows=len(done), n_processed_ok=len(done), n_failed=0, n_two_lights=None, last_process=None, status_counts={})
    if not dv.get("last_process") and done:
        newest = max((npz_dir / f"{c}.npz" for c in done), key=lambda p: p.stat().st_mtime)
        dv["last_process"] = _mtime_iso(newest)
    d = dv.get("json_date")
    dv["version"] = (f"{_dt.datetime.fromisoformat(d):%Y%m%d}" if d else "sinfecha") + (f"-{dv['json_hash'][:8]}" if dv.get("json_hash") else "")
    dv["footer"] = footer_text(dv)
    if write:
        _write_json(work_dir / VERSION_FILE, dv)
    return dv


def stamp(work_dir: str | Path, weapon: str = "foil", note: str | None = None, clips: Sequence[dict] | None = None) -> dict:
    """Escribe data_version.json y anade 'data_version' a parte1_config.json (si existe). Devuelve la version."""
    work_dir = Path(work_dir)
    dv = data_version(work_dir, weapon, write=True, clips=clips)
    if note:
        dv["note"] = note; _write_json(work_dir / VERSION_FILE, dv)
    cfg_p = work_dir / "parte1_config.json"
    cfg = _read_json(cfg_p)
    if cfg or cfg_p.is_file():
        cfg["data_version"] = {k: dv.get(k) for k in ("version", "json_date", "json_hash", "n_clips_total", "n_clips_weapon", "n_coherent",
                                                       "n_processed_ok", "n_two_lights", "last_process", "stamped", "footer")}
        cfg["updated"] = dv["stamped"]
        _write_json(cfg_p, cfg)
    print(f"stamp: {dv['footer']}")
    return dv


def footer_text(dv: dict | str | Path | None, lang: str = "es") -> str:
    """Linea de pie para la web (Gradio) y el PDF (dossier): 'Datos hasta dd/mm/aaaa ...'. Acepta el dict o work_dir."""
    if dv is None:
        return "Datos: fencingdatabase.com (fecha desconocida)"
    if not isinstance(dv, dict):
        p = Path(dv)
        dv = _read_json(p if p.suffix == ".json" else p / VERSION_FILE)
    n = lambda k: (f"{int(dv[k]):,}".replace(",", ".") if dv.get(k) is not None else "?")
    arma = {"foil": "florete", "epee": "espada", "sabre": "sable"}.get(dv.get("weapon", "foil"), dv.get("weapon", ""))
    date = _fmt_date(dv.get("json_date"))
    if lang == "en":
        arma = {"florete": "foil", "espada": "epee", "sable": "sabre"}.get(arma, arma)
        return (f"Data up to {date} (fencingdatabase.com: {n('n_clips_weapon')} {arma} clips, {n('n_coherent')} coherent, "
                f"{n('n_processed_ok')} processed) - version {dv.get('version', '?')}")
    return (f"Datos hasta {date} (fencingdatabase.com: {n('n_clips_weapon')} clips de {arma}, {n('n_coherent')} coherentes, "
            f"{n('n_processed_ok')} procesados) - version {dv.get('version', '?')}")


# ------------------------------------------------------------------------------------------------------ comparar
def _as_manifest(new_clips, weapon: str | None) -> pd.DataFrame:
    """Anota metadata sin inventar splits; una comparación sin registro no es un dataset de entrenamiento."""
    if isinstance(new_clips, (str, Path)) and str(new_clips).lower().endswith(".csv"):
        new_clips = pd.read_csv(new_clips, low_memory=False)
    if isinstance(new_clips, pd.DataFrame) and {"flag", "clip_id"} <= set(new_clips):
        result = new_clips.copy(deep=True)
        if weapon is not None and "weapon" in result:
            result = result[result["weapon"].eq(weapon)].copy()
        return result
    return M.annotate_bouts(M.load_clips(new_clips, weapon)).reset_index(drop=True)


def _require_registry(split_registry):
    if split_registry is None or not str(split_registry).strip():
        raise ValueError("Indique split_registry: registro GLOBAL compartido por todas las armas; no hay fallback por carpeta")
    return Path(split_registry)


def prepare_manifest(new_clips, weapon: str | None = "foil", *, split_registry=None, previous=None, write=True) -> pd.DataFrame:
    """Registro global ANTES de filtrar arma; conserva historia anterior y nunca declara un holdout nuevo.
    previous permite registrar particiones históricas explícitas, no reconstruirlas con make_splits.
    write=False produce una propuesta identificada como no comprometida; no escribe el registro.
    """
    path = _require_registry(split_registry)
    new = _as_manifest(new_clips, None)
    old = previous.copy(deep=True) if isinstance(previous, pd.DataFrame) else _read_csv(Path(previous)) if previous is not None else pd.DataFrame()
    if len(old):
        combined = pd.concat([old, new], ignore_index=True)
    else:
        combined = new.copy(deep=True)
    assigned = SC.frozen_splits(combined, path, write=write)
    result = assigned.iloc[len(assigned) - len(new):].copy() if len(new) else assigned.iloc[:0].copy()
    if weapon is not None and "weapon" in result:
        result = result[result["weapon"].eq(weapon)].copy()
    result = result.reset_index(drop=True)
    result.attrs["split_registry"] = dict(assigned.attrs["split_registry"])
    result["split_registry_sha256"] = assigned.attrs["split_registry"]["state_sha256"]
    return result


def compare_with_latest(old_manifest_csv, new_clips_list, weapon: str = "foil", fields: Sequence[str] = COMPARE_FIELDS) -> dict:
    """Diferencias entre el manifiesto ANTERIOR (csv del zip, o DataFrame) y la lista de clips ACTUAL (JSON, DataFrame o csv).

    Devuelve dict con DataFrames: added (filas nuevas del manifiesto nuevo), removed (filas antiguas que ya no estan),
    changed (formato largo: clip_id, field, old, new), changed_clips (ids), relabeled (mismo clip sin cambios de campos pero
    con flag distinto: efecto de un vecino cambiado o de otra version de manifest.annotate_bouts), new_tournaments,
    new_manifest, old_manifest y contadores n_*."""
    old = old_manifest_csv.copy() if isinstance(old_manifest_csv, pd.DataFrame) else _read_csv(Path(old_manifest_csv)) if old_manifest_csv else pd.DataFrame()
    new = _as_manifest(new_clips_list, weapon).copy()
    if "clip_id" not in old.columns:
        old = pd.DataFrame(columns=["clip_id", *fields, "flag", "label_ok"])
    old["clip_id"] = old["clip_id"].astype(str); new["clip_id"] = new["clip_id"].astype(str)
    old_ids, new_ids = set(old["clip_id"]), set(new["clip_id"])
    added = new[~new["clip_id"].isin(old_ids)].copy()
    removed = old[~old["clip_id"].isin(new_ids)].copy()
    common = sorted(old_ids & new_ids)
    o = old.set_index("clip_id").loc[common]; n_ = new.set_index("clip_id").loc[common]
    o = o[~o.index.duplicated()]; n_ = n_[~n_.index.duplicated()]
    rows = []
    fields = [f for f in fields if f in o.columns and f in n_.columns]
    for f in fields:
        ov = o[f].map(_norm_val); nv = n_[f].map(_norm_val)
        m = ov.values != nv.values
        if m.any():
            for cid, a, b in zip(o.index[m], ov.values[m], nv.values[m]):
                rows.append({"clip_id": cid, "field": f, "old": a, "new": b})
    changed = pd.DataFrame(rows, columns=["clip_id", "field", "old", "new"])
    changed_clips = sorted(set(changed["clip_id"])) if len(changed) else []
    if "flag" in o.columns and "flag" in n_.columns:
        fo, fn = o["flag"].map(_norm_val), n_["flag"].map(_norm_val)
        rl = fo.values != fn.values
        relabeled = pd.DataFrame({"clip_id": o.index[rl], "flag_old": fo.values[rl], "flag_new": fn.values[rl]})
        relabeled = relabeled[~relabeled["clip_id"].isin(changed_clips)].reset_index(drop=True)
    else:
        relabeled = pd.DataFrame(columns=["clip_id", "flag_old", "flag_new"])
    old_t = set(old["tournament_id"].dropna().astype(str)) if "tournament_id" in old.columns else set()
    new_t = set(new["tournament_id"].dropna().astype(str)) if "tournament_id" in new.columns else set()
    diff = {"n_old": int(len(old)), "n_new": int(len(new)), "n_added": int(len(added)), "n_removed": int(len(removed)),
            "n_changed": int(len(changed)), "n_changed_clips": len(changed_clips), "n_relabeled": int(len(relabeled)),
            "n_added_coherent": int(_truthy(added["label_ok"]).sum()) if "label_ok" in added.columns and len(added) else 0,
            "new_tournaments": sorted(new_t - old_t), "gone_tournaments": sorted(old_t - new_t),
            "added": added.reset_index(drop=True), "removed": removed.reset_index(drop=True), "changed": changed,
            "changed_clips": changed_clips, "relabeled": relabeled, "new_manifest": new, "old_manifest": old, "weapon": weapon,
            "split_status": ("registered_global" if new.attrs.get("split_registry", {}).get("committed") else
                             "declared_unverified" if "split" in new else "unassigned_comparison_only")}
    return diff


def _md_table(df: pd.DataFrame, cols: Sequence[str], max_rows: int = 15) -> str:
    cols = [c for c in cols if c in df.columns]
    if not len(df) or not cols:
        return "_(nada)_\n"
    d = df[cols].head(max_rows)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in d.itertuples(index=False):
        out.append("| " + " | ".join("" if (isinstance(x, float) and np.isnan(x)) else str(x) for x in r) + " |")
    if len(df) > max_rows:
        out.append(f"\n_... y {len(df) - max_rows} mas_")
    return "\n".join(out) + "\n"


def manifest_diff_report(diff: dict, old_version: dict | None = None, new_version: dict | None = None, plan: pd.DataFrame | None = None,
                         max_rows: int = 15) -> str:
    """Informe en markdown (para display(Markdown(...)) en la celda del notebook)."""
    L = ["## Actualizacion del dataset: que ha cambiado en fencingdatabase", ""]
    if old_version or new_version:
        ov, nv = old_version or {}, new_version or {}
        L += [f"- Datos anteriores: **hasta {_fmt_date(ov.get('json_date'))}** ({ov.get('n_clips_weapon', '?')} clips, {ov.get('n_coherent', '?')} coherentes, "
              f"{ov.get('n_processed_ok', '?')} procesados, version {ov.get('version', '?')})",
              f"- Datos actuales: **hasta {_fmt_date(nv.get('json_date'))}** ({nv.get('n_clips_weapon', '?')} clips, {nv.get('n_coherent', '?')} coherentes, version {nv.get('version', '?')})", ""]
    L += [f"| | clips |", "|---|---|", f"| manifiesto anterior | {diff['n_old']} |", f"| manifiesto actual | {diff['n_new']} |",
          f"| **nuevos** | **{diff['n_added']}** ({diff['n_added_coherent']} coherentes) |", f"| eliminados del JSON | {diff['n_removed']} |",
          f"| cambiados (marcador/touch/nombres/torneo) | {diff['n_changed_clips']} clips, {diff['n_changed']} campos |",
          f"| re-etiquetados por vecinos (flag distinto sin cambiar campos) | {diff['n_relabeled']} |", ""]
    if diff["new_tournaments"]:
        L += [f"**Torneos nuevos** ({len(diff['new_tournaments'])}): " + ", ".join(diff["new_tournaments"]), ""]
    if diff["gone_tournaments"]:
        L += [f"Torneos que ya no estan: " + ", ".join(diff["gone_tournaments"]), ""]
    added = diff["added"]
    if len(added) and "tournament_id" in added.columns:
        g = added.groupby("tournament_id").agg(clips=("clip_id", "size"), coherentes=("label_ok", lambda s: int(_truthy(s).sum()))).reset_index()
        g = g.sort_values("clips", ascending=False)
        L += ["### Clips nuevos por torneo", _md_table(g, ["tournament_id", "clips", "coherentes"], max_rows)]
    if len(diff["changed"]):
        L += ["### Clips cambiados (mismo clip_id, valor distinto)", _md_table(diff["changed"], ["clip_id", "field", "old", "new"], max_rows),
              "_No hace falta reprocesar el video: el indice toma las etiquetas nuevas en merge_after_processing._", ""]
    if len(diff["removed"]):
        rem = diff["removed"]
        g = rem.groupby("tournament_id").size().reset_index(name="clips") if "tournament_id" in rem.columns else rem
        L += ["### Clips eliminados del JSON (por torneo)", _md_table(g, ["tournament_id", "clips"], max_rows),
              "_Sus npz se conservan pero quedan con flag=removed_from_json y label_ok=False (fuera del store y del entrenamiento)._", ""]
    if len(diff["relabeled"]):
        rl = diff["relabeled"]
        g = rl.groupby(["flag_old", "flag_new"]).size().reset_index(name="clips").sort_values("clips", ascending=False)
        L += ["### Re-etiquetados (coherencia del asalto recalculada)", _md_table(g, ["flag_old", "flag_new", "clips"], max_rows)]
    if plan is not None:
        L += ["### Plan de proceso", ""]
        if len(plan):
            g = plan.groupby("reason").size().to_dict()
            L += [f"- **{len(plan)} clips pendientes**: " + ", ".join(f"{k}={v}" for k, v in g.items()),
                  f"- prioridad 0 (torneos nuevos): {int((plan['priority'] == 0).sum())} | torneos afectados: {plan['tournament_id'].nunique()}", ""]
        else:
            L += ["- No hay nada pendiente: el dataset ya esta al dia.", ""]
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------------ plan
def plan_update(work_dir: str | Path, weapon: str = "foil", prefer_remote: bool = True, repo_dir: str | Path | None = None,
                new_clips=None, new_json_path: str | Path | None = None, include_backlog: bool = False,
                retry_statuses: Sequence[str] = ("error", "pose_fail"), save: bool = True, verbose: bool = True,
                *, split_registry: str | Path | None = None) -> pd.DataFrame:
    """Clips pendientes de procesar tras comparar el manifiesto del work_dir con el JSON ACTUAL.

    split_registry es obligatorio y global, no uno por arma/carpeta. Las particiones históricas se registran
    antes de incorporar nuevos torneos. save=False exige new_clips y es una propuesta sin escrituras.
    attrs['split_registry'] declara hash, overrides y que la independencia no está establecida.

    prefer_remote=True descarga el JSON de fencingdatabase (el restaurado del zip pasa a .prev.json); new_clips permite
    pasar la lista ya cargada y no descargar (OJO: tras restaurar un zip, DS.load_clip_list devolveria el JSON VIEJO de la
    cache; usa refresh_json o prefer_remote=True). new_json_path: fichero JSON del que salio new_clips -> se copia a
    work_dir/all_gfy_info.json (+ sidecar de fecha) para que data_version sea coherente. include_backlog=True anade los
    clips coherentes antiguos que nunca se procesaron (prioridad 9). Escribe manifest_<arma>.csv (nuevo), .prev.csv
    (anterior), update_diff.md/.json y plan_update.csv. El DataFrame lleva .attrs['diff'] con los contadores.

    Columnas: clip_id, tournament_id, year, gender, fotl_name, fotr_name, left_score, right_score, touch, flag, label_ok,
    bout_id, phrase_idx, download_url, reason (new|newly_coherent|retry|backlog), priority (0 torneo nuevo, 1 nuevo,
    2 vuelto coherente, 3 reintento, 9 backlog), new_tournament, prev_status."""
    registry = _require_registry(split_registry)
    if not save and new_clips is None:
        raise ValueError("save=False requiere new_clips explícitos; no descarga ni modifica el registro")
    work_dir = Path(work_dir)
    man_p, prev_p = work_dir / f"manifest_{weapon}.csv", work_dir / f"manifest_{weapon}.prev.csv"
    old = _read_csv(man_p)
    old_version = data_version(work_dir, weapon, write=False) if (len(old) or (work_dir / JSON_NAME).is_file()) else None
    json_meta = None
    if new_clips is None:
        clips, origin, json_meta = refresh_json(work_dir, repo_dir, weapon, prefer_remote, verbose=verbose)
    else:
        clips = new_clips
    new_man = prepare_manifest(clips, weapon, split_registry=registry, previous=old, write=save)
    split_info = dict(new_man.attrs["split_registry"])
    new_man = _annotate_tournaments(new_man)
    new_man.attrs["split_registry"] = split_info
    diff = compare_with_latest(old, new_man, weapon)
    # persistir manifiestos
    if save:
        work_dir.mkdir(parents=True, exist_ok=True)
        if new_json_path is not None and Path(new_json_path).is_file():
            src = Path(new_json_path); cur = work_dir / JSON_NAME
            if not cur.is_file() or json_hash(src) != json_hash(cur):
                if cur.is_file():
                    shutil.copyfile(cur, work_dir / "all_gfy_info.prev.json")
                shutil.copyfile(src, cur)
                m = _json_meta(work_dir, cur, source=str(src), downloaded=_mtime_iso(src)); m["date_source"] = "fichero"
                _write_json(work_dir / JSON_META, m)
                json_meta = {"n_total": None, "downloaded": m["downloaded"], "sha1": m["sha1"], "fallback": None, "origin": f"fichero {src}"}
        if len(old):
            old.to_csv(prev_p, index=False)
        new_man.to_csv(man_p, index=False)
    # pendientes
    done = _done_ids(_npz_dir(work_dir))
    idx = _read_index(work_dir)
    prev_status = {}
    if len(idx) and "status" in idx.columns:
        prev_status = dict(zip(idx["clip_id"].astype(str), idx["status"].astype(str)))
    added_ids = set(diff["added"]["clip_id"])
    old_ok = set(old.loc[_truthy(old["label_ok"]), "clip_id"].astype(str)) if len(old) and "label_ok" in old.columns else set()
    cand = new_man[_truthy(new_man["label_ok"]) & ~new_man["clip_id"].astype(str).isin(done)].copy()
    cand["clip_id"] = cand["clip_id"].astype(str)
    cand["prev_status"] = cand["clip_id"].map(prev_status)
    new_t = set(diff["new_tournaments"])

    def _reason(r):
        cid = r["clip_id"]
        if cid in added_ids:
            return "new"
        if cid not in old_ok:
            return "newly_coherent"
        st = prev_status.get(cid)
        if st is not None and st in retry_statuses:
            return "retry"
        if st is not None and st not in OK_STATUSES:
            return "failed_no_retry"
        return "backlog"
    cand["reason"] = cand.apply(_reason, axis=1) if len(cand) else pd.Series(dtype=str)
    cand["new_tournament"] = cand["tournament_id"].astype(str).isin(new_t) if len(cand) else pd.Series(dtype=bool)
    prio = {"new": 1, "newly_coherent": 2, "retry": 3, "backlog": 9}
    cand["priority"] = cand["reason"].map(prio).fillna(99).astype(int) if len(cand) else pd.Series(dtype=int)
    if len(cand):
        cand.loc[(cand["reason"] == "new") & cand["new_tournament"], "priority"] = 0
    keep = ["new", "newly_coherent", "retry"] + (["backlog"] if include_backlog else [])
    plan = cand[cand["reason"].isin(keep)].copy()
    sort_cols = [c for c in ("priority", "tournament_id", "bout_id", "phrase_idx") if c in plan.columns]
    plan = plan.sort_values(sort_cols, kind="stable").reset_index(drop=True) if len(plan) else plan
    cols = ["clip_id", "tournament_id", "year", "gender", "fotl_name", "fotr_name", "left_score", "right_score", "touch", "flag", "label_ok",
            "bout_id", "phrase_idx", "download_url", "reason", "priority", "new_tournament", "prev_status", "split", "split_registry_sha256"]
    plan = plan[[c for c in cols if c in plan.columns]]
    summary = {k: v for k, v in diff.items() if k.startswith("n_") or k in ("new_tournaments", "gone_tournaments", "changed_clips")}
    summary.update({"n_pending": int(len(plan)), "pending_by_reason": {str(k): int(v) for k, v in plan["reason"].value_counts().items()} if len(plan) else {},
                    "n_backlog": int((cand["reason"] == "backlog").sum()) if len(cand) else 0,
                    "n_failed_no_retry": int((cand["reason"] == "failed_no_retry").sum()) if len(cand) else 0,
                    "n_done_npz": len(done), "json": json_meta, "ts": _now_iso(), "weapon": weapon})
    new_version = data_version(work_dir, weapon, write=False, clips=clips if isinstance(clips, list) else None) if save else None
    report = manifest_diff_report(diff, old_version, new_version, plan)
    summary["split_registry"] = split_info
    plan.attrs["diff"] = summary; plan.attrs["report_md"] = report
    plan.attrs["old_version"] = old_version; plan.attrs["new_version"] = new_version
    plan.attrs["split_registry"] = split_info
    if save:
        plan.to_csv(work_dir / "plan_update.csv", index=False)
        (work_dir / "update_diff.md").write_text(report, encoding="utf-8")
        _write_json(work_dir / "update_diff.json", summary)
        for name, df in (("added", diff["added"]), ("removed", diff["removed"]), ("changed", diff["changed"]), ("relabeled", diff["relabeled"])):
            if len(df):
                df.to_csv(work_dir / f"update_{name}.csv", index=False)
    if verbose:
        print(f"plan_update: manifiesto {diff['n_old']} -> {diff['n_new']} clips | nuevos {diff['n_added']} ({diff['n_added_coherent']} coherentes) | "
              f"eliminados {diff['n_removed']} | cambiados {diff['n_changed_clips']} | re-etiquetados {diff['n_relabeled']} | "
              f"npz hechos {len(done)} | PENDIENTES {len(plan)} {summary['pending_by_reason']}"
              + (f" | backlog sin procesar (no incluido): {summary['n_backlog']}" if summary["n_backlog"] and not include_backlog else ""))
    return plan


# ------------------------------------------------------------------------------------------------------ merge
def merge_after_processing(work_dir: str | Path, weapon: str = "foil", verbose: bool = True,
                           *, split_registry: str | Path | None = None) -> pd.DataFrame:
    """Reconstruye npz/index.csv = filas de proceso (index.jsonl + npz sin fila) x manifiesto NUEVO x OCR previo.

    - Las filas de proceso salen del Checkpointer (index.jsonl; rebuild_index anade los npz sin fila a partir de meta_json).
    - Las etiquetas (touch, y, flag, label_ok, split, nombres, torneo...) se toman SIEMPRE del manifiesto actual.
    - Las columnas OCR se recuperan de npz/overlay_ocr.csv si existe; si no, del npz/index.csv (o .prev.csv) anterior.
    - Clips con npz que ya no estan en el manifiesto: flag=removed_from_json, label_ok=False, y=-1 (quedan fuera del store).
    Devuelve el indice fusionado (tambien escrito en npz/index.csv; el Checkpointer sigue con su index.csv)."""
    registry = _require_registry(split_registry)
    work_dir = Path(work_dir); npz_dir = _npz_dir(work_dir)
    man = _read_csv(work_dir / f"manifest_{weapon}.csv")
    if not len(man):
        raise FileNotFoundError(f"falta {work_dir / f'manifest_{weapon}.csv'}: ejecuta plan_update() antes")
    man = prepare_manifest(man, weapon, split_registry=registry)
    if man["clip_id"].duplicated().any():
        raise ValueError("clip_id duplicado en el manifiesto; no se toma arbitrariamente la primera fila")
    ckpt = cu.Checkpointer(work_dir, verbose=False)
    n_rebuilt = ckpt.rebuild_index(); ckpt.flush(note="merge_after_processing")
    base = ckpt.index()
    if not isinstance(base, pd.DataFrame):
        base = pd.DataFrame(base)
    if not len(base):
        base = pd.DataFrame(columns=["clip_id", "status"])
    base["clip_id"] = base["clip_id"].astype(str)
    # OCR previo (antes de pisar npz/index.csv)
    ocr = _read_csv(npz_dir / "overlay_ocr.csv")
    ocr_src = "overlay_ocr.csv" if len(ocr) else None
    prev_idx = _read_csv(npz_dir / "index.csv")
    if not len(prev_idx):
        prev_idx = _read_csv(npz_dir / "index.prev.csv")
    if not len(ocr) and len(prev_idx):
        proc_cols = set(base.columns) | set(LABEL_COLS) | {"clip_id"}
        extra = [c for c in prev_idx.columns if c not in proc_cols and not c.endswith(("_x", "_y"))
                 and c not in ("tournament_name", "city", "country", "country_code", "continent", "lat", "lon", "comp_type", "comp_type_es",
                               "season", "level", "event_format", "team_match_id", "relay_idx", "bout_to")]
        if extra:
            ocr = prev_idx[["clip_id", *extra]].copy(); ocr_src = "npz/index.csv anterior"
    if len(prev_idx):
        prev_idx.to_csv(npz_dir / "index.prev.csv", index=False)
    man = man.copy(); man["clip_id"] = man["clip_id"].astype(str)
    if base["clip_id"].duplicated().any():
        raise ValueError("clip_id duplicado en el índice de proceso")
    index = base.merge(man, on="clip_id", how="left", suffixes=("", "_man"), validate="one_to_one")
    present = index["clip_id"].isin(set(man["clip_id"]))
    for column in LABEL_COLS:
        incoming = column + "_man"
        if incoming in index:
            if column in ("video_sha256", "input_npz_sha256", "duplicate_group_id"):
                index[column] = index[incoming].where(index[incoming].notna(), index[column])
            else:
                index[column] = index[incoming].where(present, index[column])
            index = index.drop(columns=incoming)
    if len(ocr):
        ocr = ocr.copy(); ocr["clip_id"] = ocr["clip_id"].astype(str); ocr = ocr[~ocr["clip_id"].duplicated()]
        ocr = ocr.drop(columns=[key for key in LABEL_COLS if key in ocr])
        index = index.merge(ocr, on="clip_id", how="left")   # sufijos _x/_y como en la celda 7 del notebook (compatibilidad)
    removed = ~index["clip_id"].isin(set(man["clip_id"]))
    n_removed = int(removed.sum())
    if n_removed:
        index.loc[removed, "flag"] = "removed_from_json"; index.loc[removed, "label_ok"] = False
        if "y" in index.columns:
            index.loc[removed, "y"] = -1
    if "label_ok" in index.columns:
        index["label_ok"] = _truthy(index["label_ok"])
    index["in_manifest"] = ~removed
    known = index["tournament_id"].map(SC._identity).notna()
    if ((~removed) & ~known).any():
        raise ValueError("Muestras del manifiesto sin torneo; no se asigna un split por defecto")
    if known.any():
        assigned = SC.frozen_splits(index.loc[known].copy(), registry)
        index.loc[known, "split"] = assigned["split"].to_numpy()
        index.loc[known, "split_registry_sha256"] = assigned.attrs["split_registry"]["state_sha256"]
        index.attrs["split_registry"] = dict(assigned.attrs["split_registry"])
    index.loc[~known, "split"] = None
    index.attrs["unassigned_removed_rows"] = int((~known).sum())
    npz_dir.mkdir(parents=True, exist_ok=True)
    tmp = npz_dir / "index.csv.tmp"; index.to_csv(tmp, index=False); os.replace(tmp, npz_dir / "index.csv")
    if verbose:
        ok = index[index["status"].astype(str).isin(OK_STATUSES)]
        two = int((pd.to_numeric(ok.get("n_valid_lights", pd.Series(dtype=float)), errors="coerce") == 2).sum())
        print(f"merge_after_processing: {len(index)} filas ({len(ok)} ok, {int(_truthy(ok['label_ok']).sum()) if 'label_ok' in ok.columns else '?'} ok+coherentes, "
              f"dos luces {two}) | npz {len(_done_ids(npz_dir))} (+{n_rebuilt} filas reconstruidas desde npz) | eliminados del JSON: {n_removed} | "
              f"OCR: {ocr_src or 'no hay'} ({len(ocr)} filas) | -> {npz_dir / 'index.csv'}")
    return index


# ------------------------------------------------------------------------------------------------------ restore
def _rescue_zip_members(zip_path: Path, work_dir: Path) -> dict:
    """Lo que Checkpointer.restore no extrae: npz/index.csv (con OCR) -> npz/index.prev.csv; fecha del JSON del zip."""
    out: dict = {"json_zip_date": None, "rescued": []}
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            rel = info.filename.replace("\\", "/")
            base = rel.rsplit("/", 1)[-1]
            if base == JSON_NAME:
                out["json_zip_date"] = _dt.datetime(*info.date_time).isoformat(timespec="seconds")
            if base == "index.csv" and "/" in rel:                      # p.ej. npz/index.csv (fusionado con OCR)
                for name in ("index.prev.csv", "index.csv"):
                    dest = work_dir / Path(rel).parent / name
                    if name == "index.csv" and dest.exists():
                        continue                                        # el fusionado actual manda; el del zip queda en .prev
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info) as src, open(dest, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    out["rescued"].append(str(dest))
    return out


def restore_and_update(zip_path: str | Path, work_dir: str | Path, weapon: str = "foil", prefer_remote: bool = True,
                       repo_dir: str | Path | None = None, new_clips=None, new_json_path: str | Path | None = None,
                       include_backlog: bool = False, extra_zips: Iterable[str | Path] = (), verbose: bool = True,
                       *, split_registry: str | Path | None = None) -> dict:
    """Restore/update con registro global explícito fuera del árbol restaurado; no se restaura otra autoridad de splits."""
    registry = _require_registry(split_registry)
    if registry.resolve().is_relative_to(Path(work_dir).resolve()):
        raise ValueError("El registro global debe estar fuera del directorio restaurado para no ser sobrescrito por el zip")
    t0 = time.time()
    work_dir = Path(work_dir); work_dir.mkdir(parents=True, exist_ok=True)
    ckpt = cu.Checkpointer(work_dir, verbose=verbose)
    zips = [Path(zip_path), *[Path(z) for z in extra_zips]]
    rescued = []
    for z in zips:                                  # zip completo + incrementales posteriores (en orden)
        ckpt.restore(z)
        r = _rescue_zip_members(z, work_dir); rescued.append(r)
    jp = work_dir / JSON_NAME
    if jp.is_file() and not (work_dir / JSON_META).is_file():
        # el zip conserva la fecha del fichero (date_time), extractall no: usamos la del zip como fecha de descarga
        zd = next((r["json_zip_date"] for r in rescued if r.get("json_zip_date")), None)
        _json_meta(work_dir, jp, downloaded=zd)
        if zd:
            m = _read_json(work_dir / JSON_META); m["date_source"] = "zip_date_time"; _write_json(work_dir / JSON_META, m)
    version_before = data_version(work_dir, weapon, write=False)
    t1 = time.time()
    plan = plan_update(work_dir, weapon, prefer_remote=prefer_remote, repo_dir=repo_dir, new_clips=new_clips,
                       new_json_path=new_json_path, include_backlog=include_backlog, verbose=verbose, split_registry=registry)
    out = {"ckpt": ckpt, "plan": plan, "diff": plan.attrs.get("diff"), "report_md": plan.attrs.get("report_md"),
           "version_before": version_before, "version_now": plan.attrs.get("new_version"),
           "seconds": {"restore": round(t1 - t0, 2), "plan": round(time.time() - t1, 2)}}
    if verbose:
        print(f"restore_and_update: restore {out['seconds']['restore']} s | compare+plan {out['seconds']['plan']} s | "
              f"antes: {footer_text(version_before)}")
    return out


# ------------------------------------------------------------------------------------------------------ simulacion
def dummy_process_clip(path: str | Path, npz_dir: str | Path, T: int = 84, fps: float = 30.0, seed: int | None = None,
                       fail_ids: Iterable[str] = (), sleep_s: float = 0.0) -> dict:
    """Funcion de proceso SIMULADA (sin video ni modelos): escribe un npz minimo compatible con dataset.load_sample /
    dataset.prepare / store.build_store y devuelve una fila como pipeline.stage_save. Para pruebas de flujo."""
    path = Path(path); clip_id = path.stem
    if clip_id in set(fail_ids):
        raise RuntimeError("fallo simulado")
    if sleep_s:
        time.sleep(sleep_s)
    rng = np.random.default_rng(abs(hash(clip_id)) % (2**32) if seed is None else seed)
    t = np.linspace(0, 1, T, dtype=np.float32)[:, None, None]
    poses = np.zeros((T, 2, 17, 3), np.float32)
    poses[..., 0] = 0.3 + 0.1 * rng.random((1, 2, 17)) + 0.2 * t; poses[:, 1, :, 0] += 0.3
    poses[..., 1] = 0.4 + 0.2 * rng.random((1, 2, 17)); poses[..., 2] = 0.9
    boxes = np.tile(np.array([[0.2, 0.3, 0.45, 0.9], [0.55, 0.3, 0.8, 0.9]], np.float32), (T, 1, 1))
    lights = np.zeros((T, 4), np.uint8); n_l = int(rng.integers(1, 3)); lights[-9:, 0] = 1
    if n_l == 2:
        lights[-6:, 1] = 1
    row = {"clip_id": clip_id, "status": "ok", "f0": 0, "f1": T, "fps": fps, "n_frames_clip": T + 30, "size": [1280, 720],
           "pan_px_range": [0, 0], "dup_rate": 0.0, "dup_mode": "none", "dup_period": None, "src_fps": None, "t_touch_s": round((T - 9) / fps, 3),
           "n_valid_lights": n_l, "dt_ms": (int(rng.integers(-300, 300)) if n_l == 2 else None), "first_light": ("red" if n_l == 1 else ("red" if rng.random() < 0.5 else "green")),
           "clock_running_s": None, "touch_lights": ["red"] if n_l == 1 else ["red", "green"], "coverage_L": 1.0, "coverage_R": 1.0,
           "source_counts": None, "has_audio": False, "seconds": 0.01, "simulated": True}
    npz_dir = Path(npz_dir); npz_dir.mkdir(parents=True, exist_ok=True)
    npz = npz_dir / f"{clip_id}.npz"; tmp = npz.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, poses=poses.astype(np.float16), boxes=boxes.astype(np.float16), source=np.zeros((T, 2), np.int8),
                        lights=lights, pan=np.zeros(T, np.float32), dup=np.zeros(T, bool), meta_json=json.dumps(row, ensure_ascii=False))
    tmp.replace(npz)
    return row
