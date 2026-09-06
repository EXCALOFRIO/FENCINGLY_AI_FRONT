"""Almacen de muestras para entrenar a escala SIN cargar todo en RAM.

`build_store(index_csv, npz_dir, out_dir)` lee cada npz una vez, aplica `dataset.prepare` (paneo, duplicados, base de
tiempos real, 30 fps) y escribe arrays MEMMAP alineados por el final (T_MAX frames):
    poses.f16  (N, T_MAX, 2, 17, 3)   lights.u8 (N, T_MAX, 4)   audio.f16 (N, T_MAX, 7)   valid.u8 (N, T_MAX)
    meta.csv   una fila por muestra (clip_id, y, split, torneo, n_valid_lights, dt_ms, has_audio, ...)
El formato versionado conserva ademas geometria de imagen, timestamps y mascaras de procedencia; su tamano depende de T_MAX.
El Dataset lee cada muestra por memmap sin cargar todos los arrays; las aumentaciones se aplican a nivel de pose.
"""
from __future__ import annotations
import ast, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from . import dataset as D, feature_contract as FC, sample_time as ST
from .audio import N_AUDIO_FEATS

T_MAX = 135         # 4.0 s + 0.3 s a 30 fps + margen (agents/window_study); los npz de 2.8 s se alinean por el final
META_COLS = ["clip_id", "y", "split", "tournament_id", "year", "touch", "n_valid_lights", "dt_ms", "first_light", "has_audio",
             "coverage_L", "coverage_R", "fotl_name", "fotr_name", "bout_id", "label_ok", "weapon", "input_npz_sha256",
             "prepared_n_frames", "stored_n_frames", "store_truncated", "has_pose_image", "prepared_time_sha256", "analysis_touch_frame"]
STORE_SCHEMA_VERSION = 5
ARRAY_SPECS = {"poses": (np.float16, (2, 17, 3), np.nan), "lights": (np.uint8, (4,), 0),
               "audio": (np.float16, (N_AUDIO_FEATS,), 0), "valid": (np.uint8, (), 0),
               "boxes": (np.float32, (2, 4), np.nan), "source": (np.uint8, (2,), 3),
               "poses_image": (np.float16, (2, 17, 3), np.nan), "pan_applied": (np.float32, (), 0),
               "time_s": (np.float64, (), np.nan), "supported": (np.uint8, (), 0), "observed": (np.uint8, (), 0),
               "pose_observed": (np.uint8, (2,), 0), "pose_supported": (np.uint8, (2,), 0),
               "joint_observed": (np.uint8, (2, 17), 0), "joint_supported": (np.uint8, (2, 17), 0),
               "light_observed": (np.uint8, (4,), 0), "segment_id": (np.int32, (), -1), "derivative_valid": (np.uint8, (), 0)}
TIME_ARRAY_KEYS = ("supported", "observed", "pose_observed", "pose_supported", "joint_observed", "joint_supported",
                   "light_observed", "segment_id", "derivative_valid")


def _write_json_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)


def _save_array_new(path, value):
    with Path(path).open("xb") as stream:
        np.save(stream, value, allow_pickle=False)


def _bool(value):
    return str(value).strip().lower() in ("true", "1")


def build_store(index_csv: str | Path, npz_dir: str | Path, out_dir: str | Path, T_max: int = T_MAX, min_coverage: float = 0.6,
                only_label_ok: bool = True, progress: bool = True, aux_csv: str | Path | None = None) -> pd.DataFrame:
    """Store versionado en directorio nuevo/vacio, con size, tiempos, mascaras y procedencia de cada NPZ.
    aux_csv opcional anade etiquetas experimentales; los recortes y entradas no verificables se enmascaran."""
    from .aux_targets import neutral_analysis_frame
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Elija un directorio nuevo/vacio para el store: {out_dir}")
    if type(T_max) is not int or not 1 <= T_max <= FC.MAX_TIMESTEPS:
        raise ValueError("T_max invalido")
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json_new(out_dir / "build.lock", {"store_schema_version": STORE_SCHEMA_VERSION})
    df = pd.read_csv(index_csv, low_memory=False)
    df = df[df["status"].isin(("ok", "cached"))]
    if only_label_ok and "label_ok" in df.columns:
        df = df[df["label_ok"].astype(str).str.lower() == "true"]
    if only_label_ok and {"n_valid_lights", "touch_lights", "touch"} <= set(df.columns):
        # calidad de etiqueta (clip_quality): con UNA luz valida, la luz encendida debe ser la del que puntua; si no
        # (tocado anulado, luz de la frase anterior, lado mal detectado por el detector generico) el clip no entra al entrenamiento
        def _lit_side(s):
            try:
                if isinstance(s, str):
                    try:
                        d = json.loads(s)
                    except ValueError:
                        d = ast.literal_eval(s)
                else:
                    d = s if isinstance(s, dict) else {}
                r, g = d.get("red_L"), d.get("green_R")
                return "left" if (r is not None and g is None) else ("right" if (g is not None and r is None) else None)
            except Exception:
                return None
        lit = df["touch_lights"].map(_lit_side)
        one = pd.to_numeric(df["n_valid_lights"], errors="coerce") == 1
        mism = one & lit.notna() & (lit != df["touch"])
        if int(mism.sum()):
            print(f"store: {int(mism.sum())} clips con 1 luz cuya luz no coincide con la etiqueta -> excluidos (label_1light_mismatch)")
        df = df[~mism]
    if "y" in df.columns:
        df = df[df["y"].isin([0, 1])]
    df = df[(df["coverage_L"].astype(float) >= min_coverage) & (df["coverage_R"].astype(float) >= min_coverage)].reset_index(drop=True)
    if df["clip_id"].duplicated().any():
        raise ValueError("clip_id duplicado en el indice del store")
    N = len(df)
    arrays = {name: np.lib.format.open_memmap(out_dir / f"{name}.npy", mode="w+", dtype=dtype, shape=(N, T_max) + shape)
              for name, (dtype, shape, fill) in ARRAY_SPECS.items()}
    has_audio = np.zeros(N, bool); has_image = np.zeros(N, bool)
    input_hashes = []; prepared_lengths = []; stored_lengths = []; time_hashes = []; neutral_frames = []
    it = range(N)
    if progress:
        try:
            from tqdm.auto import tqdm
            it = tqdm(it, desc="store", unit="clip")
        except Exception:
            pass
    with (out_dir / "sample_meta.jsonl").open("x", encoding="utf-8") as metadata_file:
        for i in it:
            npz = Path(npz_dir) / f"{df.clip_id.iloc[i]}.npz"
            raw = D.load_sample(npz)
            s = D.prepare_sample(raw)
            length = len(s["poses"]); t = min(T_max, length); cut = length - t
            if length < 1:
                raise ValueError(f"Muestra vacia: {df.clip_id.iloc[i]}")
            timing = s["time_reliability"]
            if len(s["time_s"]) != length or s["prepared_fps"] != ST.TARGET_FPS:
                raise ValueError("Preparacion temporal incompatible con el store")
            for name, array in arrays.items():
                array[i] = ARRAY_SPECS[name][2]
                value = timing.get(name) if name in TIME_ARRAY_KEYS else s.get(name)
                if name == "valid":
                    value = np.ones(length, np.uint8)
                if value is not None:
                    value = np.asarray(value)
                    if value.shape != (length,) + ARRAY_SPECS[name][1]:
                        raise ValueError(f"Forma invalida de {name}: {value.shape}")
                    array[i, -t:] = value[-t:]
            has_audio[i] = s.get("audio") is not None
            has_image[i] = s.get("poses_image") is not None
            input_hashes.append(FC.file_sha256(npz)); prepared_lengths.append(length); stored_lengths.append(t)
            time_hashes.append(FC.array_sha256(s["time_s"]))
            neutral = neutral_analysis_frame(s, n_frames=length)
            neutral_frames.append(neutral)
            sm = dict(s["meta"])
            if neutral is not None and cut <= neutral < length:
                sm["analysis_touch_frame"] = neutral - cut
            else:
                sm.pop("analysis_touch_frame", None)
            sm.update(prepared_time_start_s=float(s["time_s"][cut]), prepared_n_frames=t,
                      prepared_cuts=(np.flatnonzero(np.diff(np.asarray(timing["segment_id"])[cut:]) != 0) + 1).tolist(),
                      store_truncated=bool(cut), store_schema_version=STORE_SCHEMA_VERSION,
                      input_npz_sha256=input_hashes[-1], original_meta=raw.get("meta", {}))
            flags = list(timing["flags"])
            if cut:
                flags.append("store_start_truncated")
            sm["time_reliability"] = {"flags": flags, "time_source": timing["time_source"], "absolute_time": timing["absolute_time"],
                                      "max_interp_gap_s": timing["max_interp_gap_s"], "pose_support_policy": timing["pose_support_policy"]}
            metadata_file.write(json.dumps(sm, ensure_ascii=False, allow_nan=False) + "\n")
    for m in arrays.values():
        m.flush()
    arrays.clear()
    df["has_audio"] = has_audio; df["has_pose_image"] = has_image
    df["input_npz_sha256"] = input_hashes; df["prepared_n_frames"] = prepared_lengths; df["stored_n_frames"] = stored_lengths
    df["prepared_time_sha256"] = time_hashes; df["analysis_touch_frame"] = neutral_frames
    df["store_truncated"] = np.asarray(prepared_lengths) > T_max
    meta = df[[c for c in META_COLS if c in df.columns]].copy()
    meta.to_csv(out_dir / "meta.csv", mode="x", index=False)
    _write_json_new(out_dir / "store.json", {"N": N, "T_max": T_max, "n_audio": N_AUDIO_FEATS, "fps": ST.TARGET_FPS,
                    "store_schema_version": STORE_SCHEMA_VERSION, "feature_schema_version": FC.FEATURE_SCHEMA_VERSION,
                    "aspect_convention": FC.ASPECT_CONVENTION, "temporal_version": ST.TEMPORAL_VERSION,
                    "provenance": FC.source_provenance(), "compatibility": FC.runtime_compatibility(), "index_sha256": FC.file_sha256(index_csv),
                    "meta_sha256": FC.file_sha256(out_dir / "meta.csv"), "sample_meta_sha256": FC.file_sha256(out_dir / "sample_meta.jsonl")})
    if aux_csv is not None:
        attach_aux(out_dir, aux_csv)
    return meta


def attach_aux(store_dir: str | Path, aux_csv: str | Path, names: list[str] | None = None) -> dict:
    """Anade auxiliares experimentales una sola vez; nunca reemplaza archivos existentes.
    Verifica version, NPZ origen y ausencia de recorte antes de admitir una etiqueta; conf es peso heuristico float32.
    Devuelve cobertura por etiqueta. No toca poses/lights/audio/valid."""
    from . import aux_targets as A
    store_dir = Path(store_dir)
    for name in ("aux.npy", "aux_mask.npy", "aux_conf.npy", "aux_names.json", "aux.lock"):
        if (store_dir / name).exists():
            raise FileExistsError(store_dir / name)
    meta = pd.read_csv(store_dir / "meta.csv", low_memory=False)
    adf = pd.read_csv(aux_csv, low_memory=False)
    codes, mask, conf, names = A.aux_arrays(adf, meta["clip_id"].astype(str).tolist(), names)
    aligned = adf.drop_duplicates().set_index(adf.drop_duplicates()["clip_id"].astype(str))
    verified = np.zeros(len(meta), bool)
    for i, row in meta.iterrows():
        cid = str(row["clip_id"])
        if cid not in aligned.index:
            continue
        a = aligned.loc[cid]
        digest = row.get("input_npz_sha256")
        anchor = A.neutral_analysis_frame({"meta": {"analysis_touch_frame": row.get("analysis_touch_frame")}},
                                          n_frames=row.get("prepared_n_frames", 0) or 0)
        cached_anchor = A.neutral_analysis_frame({"meta": {"analysis_touch_frame": a.get("aux_analysis_touch_frame")}},
                                                 n_frames=row.get("prepared_n_frames", 0) or 0)
        verified[i] = (anchor is not None and anchor == cached_anchor
                       and isinstance(digest, str) and len(digest) == 64 and digest == a.get("input_npz_sha256")
                       and not _bool(row.get("store_truncated", True)) and a.get("aux_n_frames") == row.get("prepared_n_frames")
                       and isinstance(row.get("prepared_time_sha256"), str) and row["prepared_time_sha256"] == a.get("aux_time_sha256")
                       and _bool(a.get("aux_temporal_valid", False)))
    codes[~verified] = -1; mask[~verified] = 0; conf[~verified] = 0
    _write_json_new(store_dir / "aux.lock", {"aux_version": A.AUX_VERSION})
    _save_array_new(store_dir / "aux.npy", codes); _save_array_new(store_dir / "aux_mask.npy", mask); _save_array_new(store_dir / "aux_conf.npy", conf)
    provenance_path = Path(aux_csv).with_suffix(Path(aux_csv).suffix + ".provenance.json")
    _write_json_new(store_dir / "aux_names.json", {"names": names, "aux_version": A.AUX_VERSION,
                    "status": "experimental", "confidence_semantics": "heuristic_weight_not_probability",
                    "csv_sha256": FC.file_sha256(aux_csv), "meta_sha256": FC.file_sha256(store_dir / "meta.csv"),
                    "source_provenance": json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.is_file() else None})
    cov = {n: float(mask[:, k].mean()) if len(meta) else 0.0 for k, n in enumerate(names)}
    return {"N": int(len(meta)), "K": len(names), "clips_con_aux": int((mask.sum(1) > 0).sum()), "coverage": cov,
            "unverified_or_truncated": int((~verified).sum()), "status": "experimental"}


class Store:
    """Acceso memmap a las muestras. `sample(i)` devuelve un dict compatible con dataset.to_features (ya preparado).
    Si el store tiene etiquetas auxiliares (aux.npy, ver attach_aux) se exponen en `aux` (N, K) int16, `aux_mask` (N, K),
    `aux_conf` (N, K) y `aux_names`; si no existen (stores antiguos) valen None y `sample(i)` no cambia."""
    def __init__(self, store_dir: str | Path, *, allow_legacy: bool = False):
        self.dir = Path(store_dir)
        self.info = info = json.loads((self.dir / "store.json").read_text(encoding="utf-8"))
        self.legacy_unverified = info.get("store_schema_version") != STORE_SCHEMA_VERSION
        if self.legacy_unverified:
            warnings.warn("Legacy store sin size/base temporal verificable; reconstruir desde NPZ", FC.LegacyContractWarning, stacklevel=2)
            if not allow_legacy:
                raise FC.ContractError("Legacy store rechazado por defecto; allow_legacy solo para inspeccion")
        elif (info.get("feature_schema_version") != FC.FEATURE_SCHEMA_VERSION or info.get("aspect_convention") != FC.ASPECT_CONVENTION
              or info.get("temporal_version") != ST.TEMPORAL_VERSION or info.get("fps") != ST.TARGET_FPS):
            raise FC.ContractError("Contrato de preparacion del store incompatible")
        if not self.legacy_unverified:
            FC.validate_runtime_compatibility(info)
        self.N, self.T_max = info["N"], info["T_max"]
        if type(self.N) is not int or self.N < 0 or type(self.T_max) is not int or not 1 <= self.T_max <= FC.MAX_TIMESTEPS:
            raise ValueError("Dimensiones de store invalidas")
        self.meta = pd.read_csv(self.dir / "meta.csv", low_memory=False)
        if len(self.meta) != self.N or self.meta["clip_id"].astype(str).duplicated().any():
            raise ValueError("meta.csv no alineado con el store")
        self.sample_meta = None
        if not self.legacy_unverified:
            if FC.file_sha256(self.dir / "meta.csv") != info.get("meta_sha256") or FC.file_sha256(self.dir / "sample_meta.jsonl") != info.get("sample_meta_sha256"):
                raise FC.ContractError("Metadatos de store modificados o inconsistentes")
            with (self.dir / "sample_meta.jsonl").open(encoding="utf-8") as stream:
                self.sample_meta = [json.loads(line) for line in stream]
            if len(self.sample_meta) != self.N:
                raise ValueError("sample_meta.jsonl no alineado")
        keys = ("poses", "lights", "audio", "valid") if self.legacy_unverified else ARRAY_SPECS
        self._arrays = {}
        try:
            for key in keys:
                a = np.load(self.dir / f"{key}.npy", mmap_mode="r", allow_pickle=False)
                self._arrays[key] = a
                if a.shape != (self.N, self.T_max) + ARRAY_SPECS[key][1] or a.dtype != np.dtype(ARRAY_SPECS[key][0]):
                    raise ValueError(f"Forma/dtype de {key}.npy incompatible")
                setattr(self, key, a)
        except Exception:
            self.close()
            raise
        self.aux = self.aux_mask = self.aux_conf = self.aux_names = None
        self.aux_version = None
        if (self.dir / "aux.npy").is_file():
            try:
                from . import aux_targets as A
                aux_meta = json.loads((self.dir / "aux_names.json").read_text(encoding="utf-8"))
                if self.legacy_unverified or aux_meta.get("aux_version") != A.AUX_VERSION or aux_meta.get("meta_sha256") != FC.file_sha256(self.dir / "meta.csv"):
                    raise ValueError("Auxiliares legacy o alineacion no verificable")
                self.aux = np.load(self.dir / "aux.npy", allow_pickle=False)
                self.aux_mask = np.load(self.dir / "aux_mask.npy", allow_pickle=False)
                self.aux_conf = np.load(self.dir / "aux_conf.npy", allow_pickle=False)
                self.aux_names = aux_meta["names"]
                if len(set(self.aux_names)) != len(self.aux_names) or any(n not in A.SCHEMA_BY_NAME for n in self.aux_names):
                    raise ValueError("aux_names invalidos")
                shape = (self.N, len(self.aux_names))
                if self.aux.shape != shape or self.aux_mask.shape != shape or self.aux_conf.shape != shape:
                    raise ValueError("Arrays auxiliares no alineados")
                for k, name in enumerate(self.aux_names):
                    good = ((self.aux[:, k] >= 0) & (self.aux[:, k] < A.SCHEMA_BY_NAME[name]["n_classes"])
                            & (self.aux[:, k] == self.aux[:, k].astype(np.int64)) & (self.aux_mask[:, k] == 1)
                            & np.isfinite(self.aux_conf[:, k]) & (self.aux_conf[:, k] > 0) & (self.aux_conf[:, k] <= 1))
                    self.aux[~good, k] = -1; self.aux_mask[~good, k] = 0; self.aux_conf[~good, k] = 0
                self.aux_version = A.AUX_VERSION
            except Exception as e:
                warnings.warn(f"store: etiquetas auxiliares ignoradas ({e!r})", UserWarning, stacklevel=2)
                self.aux = self.aux_mask = self.aux_conf = self.aux_names = None

    def close(self):
        for a in getattr(self, "_arrays", {}).values():
            mapping = getattr(a, "_mmap", None)
            if mapping is not None:
                mapping.close()
        self._arrays = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __len__(self): return self.N

    def indices(self, split: str | None = None) -> np.ndarray:
        return FC.select_split_indices(self.meta, split)

    def with_splits(self, selection):
        """Vista de selección externa verificada; no cambia meta.csv, arrays ni self.meta."""
        return _SplitStoreView(self, selection)

    def sample(self, i: int) -> dict:
        import copy
        if not self._arrays:
            raise ValueError("Store cerrado")
        v = self.valid[i].astype(bool); t0 = int(np.argmax(v)) if v.any() else self.T_max
        if not bool(v[t0:].all()):
            raise ValueError("valid.npy no es padding izquierdo contiguo")
        row = self.meta.iloc[i]
        meta = copy.deepcopy(self.sample_meta[i]) if self.sample_meta is not None else {"fps": 30.0, "clip_id": row["clip_id"], "src_fps": 30.0}
        meta["store_legacy_unverified"] = self.legacy_unverified
        s = {"poses": np.asarray(self.poses[i, t0:], np.float32), "lights": np.asarray(self.lights[i, t0:], np.float32),
             "audio": (np.asarray(self.audio[i, t0:], np.float32) if _bool(row.get("has_audio", False)) else None),
             "pan": None, "dup": None, "prepared": True, "prepared_fps": ST.TARGET_FPS,
             "meta": meta, "y": int(row["y"]), "row": row.to_dict()}
        if not self.legacy_unverified:
            for name in ("boxes", "source", "time_s", "pan_applied"):
                s[name] = np.array(self._arrays[name][i, t0:], copy=True)
            if _bool(row.get("has_pose_image", False)):
                s["poses_image"] = np.asarray(self.poses_image[i, t0:], np.float32)
            timing = meta.pop("time_reliability")
            for name in TIME_ARRAY_KEYS:
                timing[name] = np.asarray(self._arrays[name][i, t0:], np.int32 if name == "segment_id" else bool).copy()
            if len(timing["derivative_valid"]):
                timing["derivative_valid"][0] = False
            s["time_reliability"] = timing; s["light_observed"] = timing["light_observed"]
            s["touch_frame"] = ST.sample_touch_frame(s)
            timing["touch_frame"] = s["touch_frame"]
            timing["touch_in_support"] = s["touch_frame"] is not None and bool(timing["supported"][s["touch_frame"]])
        if self.aux is not None:      # etiquetas debiles auxiliares (marco L/R del clip; -1 = no disponible)
            s["aux"] = np.asarray(self.aux[i], np.int64); s["aux_conf"] = np.asarray(self.aux_conf[i], np.float32); s["aux_names"] = self.aux_names
            s["aux_version"] = self.aux_version
            s["aux_time_sha256"] = row.get("prepared_time_sha256")
            s["aux_analysis_touch_frame"] = row.get("analysis_touch_frame")
            s["aux_temporal_valid"] = not self.legacy_unverified and not _bool(row.get("store_truncated", True)) and bool(self.aux_mask[i].any())
        return s


def _selection_base(store):
    if not isinstance(store, Store) or store.legacy_unverified or not store._arrays:
        raise ValueError("La selección requiere un Store actual abierto y verificado")
    FC.validate_runtime_compatibility(store.info)
    meta = pd.read_csv(store.dir / "meta.csv", low_memory=False)
    if (FC.file_sha256(store.dir / "meta.csv") != store.info.get("meta_sha256")
            or FC.file_sha256(store.dir / "sample_meta.jsonl") != store.info.get("sample_meta_sha256")
            or not store.meta.equals(meta)):
        raise ValueError("No se selecciona un Store con metadatos modificados en disco o en memoria")
    binding = {"store_json_sha256": FC.file_sha256(store.dir / "store.json"),
               "meta_sha256": store.info["meta_sha256"], "sample_meta_sha256": store.info["sample_meta_sha256"],
               "store_schema_version": STORE_SCHEMA_VERSION, "N": store.N}
    return meta, binding


def build_split_selection(store, registry_path, *, clip_ids=None, out_path=None) -> dict:
    """Manifiesto externo e inmutable, ligado al Store original y a un snapshot global.

    No crea/amplía el registro, ni mueve un torneo para completar un test. Todos los
    clips seleccionados deben estar registrados. La procedencia no certifica un
    holdout independiente. out_path debe ser nuevo y estar FUERA del Store.
    """
    from . import split_contract as SC
    meta, binding = _selection_base(store)
    snapshot = SC.registry_snapshot(registry_path)
    all_ids = meta["clip_id"].map(SC._identity).tolist()
    ids = all_ids if clip_ids is None else [SC._identity(cid) for cid in clip_ids]
    if None in ids or len(set(ids)) != len(ids) or set(ids) - set(all_ids):
        raise ValueError("Selección con clip_id desconocidos, ausentes o duplicados")
    lookup = {cid: i for i, cid in enumerate(all_ids)}
    chosen = meta.iloc[[lookup[cid] for cid in ids]].reset_index(drop=True)
    assigned = SC.registered_splits(chosen, snapshot["state"])
    result = {"selection_schema_version": 1, "kind": "external_store_splits", "store_binding": binding,
              "registry_snapshot": snapshot, "rows": [{"clip_id": cid, "tournament_id": SC._identity(tour), "split": split}
                    for cid, tour, split in zip(ids, assigned["tournament_id"], assigned["split"])],
              "independence": "not_established"}
    result["selection_sha256"] = SC._state_hash(result)
    if out_path is not None:
        dest = Path(out_path)
        if dest.resolve().is_relative_to(store.dir.resolve()):
            raise ValueError("La selección debe guardarse fuera del Store inmutable")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return result


class _SplitStoreView:
    """Vista perezosa con filas/splits propios; los buffers y el Store base no se modifican."""
    def __init__(self, store, selection):
        import copy
        from . import split_contract as SC
        meta, binding = _selection_base(store)
        if isinstance(selection, (str, Path)):
            selection = SC._json_object(Path(selection).read_bytes())
        payload = copy.deepcopy(selection)
        required = {"selection_schema_version", "kind", "store_binding", "registry_snapshot", "rows", "independence", "selection_sha256"}
        if not isinstance(payload, dict) or set(payload) != required:
            raise ValueError("Manifiesto de selección inválido")
        digest = payload.pop("selection_sha256")
        if (type(payload["selection_schema_version"]) is not int or payload["selection_schema_version"] != 1
                or payload["kind"] != "external_store_splits" or payload["independence"] != "not_established"
                or digest != SC._state_hash(payload) or payload["store_binding"] != binding):
            raise ValueError("Selección modificada o ligada a otro Store")
        snapshot = payload["registry_snapshot"]
        if not isinstance(snapshot, dict) or set(snapshot) != {"path", "file_sha256", "state_sha256", "state"}:
            raise ValueError("Snapshot del registro ausente o inválido")
        for key in ("file_sha256", "state_sha256"):
            value = snapshot[key]
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("Huella de registro inválida")
        state = SC._validate_state(snapshot["state"])
        if snapshot["state_sha256"] != SC._state_hash(state):
            raise ValueError("Snapshot del registro modificado")
        rows = payload["rows"]
        if not isinstance(rows, list) or any(not isinstance(row, dict) or set(row) != {"clip_id", "tournament_id", "split"} for row in rows):
            raise ValueError("Filas de selección inválidas; no se admiten etiquetas o metadatos sustituidos")
        all_ids = meta["clip_id"].map(SC._identity).tolist()
        lookup = {cid: i for i, cid in enumerate(all_ids)}
        ids = [SC._identity(row["clip_id"]) for row in rows]
        if None in ids or len(set(ids)) != len(ids) or set(ids) - set(lookup):
            raise ValueError("Selección con clip_id desconocidos, ausentes o duplicados")
        self._indices = np.asarray([lookup[cid] for cid in ids], np.int64)
        self._original_rows = meta.iloc[self._indices].reset_index(drop=True)
        self._meta = SC.registered_splits(self._original_rows, state)
        for row, (_, expected) in zip(rows, self._meta.iterrows()):
            if row["tournament_id"] != SC._identity(expected["tournament_id"]) or row["split"] != expected["split"]:
                raise ValueError("IDs/splits de la selección no coinciden con el registro y el Store")
        self._store = store
        self.T_max, self.N = store.T_max, len(rows)
        self._provenance = {"selection_kind": "external_store_splits", "split_selection_sha256": digest,
            "store_json_sha256": binding["store_json_sha256"], "store_meta_sha256": binding["meta_sha256"],
            "registry_file_sha256": snapshot["file_sha256"], "registry_state_sha256": snapshot["state_sha256"],
            "registry_scope": "global", "selected_clips": len(rows), "independence": "not_established"}

    @property
    def meta(self):
        return self._meta.copy(deep=True)

    @property
    def selection_provenance(self):
        return dict(self._provenance)

    def __len__(self):
        return self.N

    def indices(self, split=None):
        return FC.select_split_indices(self._meta, split)

    def sample(self, i):
        original = int(self._indices[i])
        if not self._store.meta.iloc[original].equals(self._original_rows.iloc[i]):
            raise ValueError("Store base modificado en memoria después de crear la selección")
        sample = self._store.sample(original)
        sample["row"] = self._meta.iloc[i].to_dict()
        sample["selection"] = self.selection_provenance
        return sample
