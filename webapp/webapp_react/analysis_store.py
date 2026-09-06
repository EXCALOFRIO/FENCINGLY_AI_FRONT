from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import re
import tempfile
import threading

import pandas as pd


class AnalysisRepository:
    def __init__(self, npz_dirs, cache_dir, source_paths=None):
        self.npz_dirs = list(dict.fromkeys(Path(path).resolve() for path in npz_dirs))
        self.cache_dir = Path(cache_dir).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.source_paths = source_paths
        self._lock = threading.RLock()
        self._key_locks = {}
        self._memory = OrderedDict()
        self._index_key = None
        self._index = pd.DataFrame()

    @staticmethod
    def valid_id(value):
        return isinstance(value, str) and bool(re.fullmatch(r"[A-Za-z0-9_-]{1,200}", value))

    @staticmethod
    def file_signature(path):
        path = Path(path)
        if not path.is_file():
            return {"path": str(path.resolve()), "exists": False}
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return {"path": str(path.resolve()), "sha256": digest.hexdigest(), "bytes": path.stat().st_size}

    def index(self):
        stamps = [self.file_signature(root / "index.csv") for root in self.npz_dirs]
        key = json.dumps(stamps, sort_keys=True)
        with self._lock:
            if self._index_key != key:
                parts = []
                for priority, root in enumerate(self.npz_dirs):
                    path = root / "index.csv"
                    if not path.is_file():
                        continue
                    frame = pd.read_csv(path, low_memory=False)
                    if "clip_id" not in frame:
                        continue
                    frame = frame[frame.clip_id.map(self.valid_id)].drop_duplicates("clip_id", keep="last").copy()
                    if "status" not in frame:
                        frame["status"] = "unverified"
                    frame["_dataset_dir"] = str(root)
                    frame["_dataset_priority"] = priority
                    frame["_npz_path"] = frame.clip_id.map(lambda clip_id: str(root / f"{clip_id}.npz"))
                    parts.append(frame)
                self._index = pd.concat(parts, ignore_index=True).drop_duplicates("clip_id", keep="first") if parts else pd.DataFrame(columns=["clip_id", "status", "_dataset_dir", "_dataset_priority", "_npz_path"])
                self._index_key = key
            return self._index.copy()

    def sample_record(self, clip_id):
        if not self.valid_id(clip_id):
            raise ValueError("Invalid clip identifier")
        frame = self.index()
        match = frame[frame.clip_id.eq(clip_id)]
        if match.empty:
            raise FileNotFoundError("No indexed pose sample for this clip")
        return match.iloc[0].to_dict()

    def sample_path(self, clip_id):
        record = self.sample_record(clip_id)
        path = Path(record["_npz_path"])
        if str(record.get("status")) not in {"ok", "cached"}:
            raise FileNotFoundError("The preferred extraction has no usable pose result")
        if not path.is_file() or path.resolve().parent not in self.npz_dirs:
            raise FileNotFoundError("The indexed pose sample is unavailable")
        return path

    def selected_index(self, man, name=None, filters=None):
        selected = man
        if name:
            selected = selected[selected.fotl_name.eq(name) | selected.fotr_name.eq(name)]
        for key, value in (filters or {}).items():
            if value in (None, ""):
                continue
            if key == "opponent":
                selected = selected.iloc[:0] if value == name else selected[selected.fotl_name.eq(value) | selected.fotr_name.eq(value)]
            elif key in {"tournament_id", "bout_id", "weapon", "gender", "bout_format", "statistics_scope"}:
                selected = selected[selected[key].astype(str).eq(str(value))] if key in selected else selected.iloc[:0]
        frame = self.index()
        frame = frame[frame.clip_id.isin(selected.clip_id) & frame.status.isin(["ok", "cached"])].copy()
        frame = frame.loc[frame._npz_path.map(lambda value: Path(value).is_file() and Path(value).resolve().parent in self.npz_dirs).astype(bool)]
        metadata = selected.drop_duplicates("clip_id").set_index("clip_id")
        from fencingly_v2 import measurement_artifacts as MA
        identity_fields = set(MA.NUMERIC_FIELDS + MA.BOOL_FIELDS + MA.TEXT_FIELDS + MA.STRUCTURED_FIELDS)
        identity_fields.update({"year", "y", "download_url", "flag", "label_ok", "poule_id", "winner", "complete", "completion_reason"})
        for column in metadata.columns:
            if column in identity_fields:
                frame[column] = frame.clip_id.map(metadata[column])
        return frame

    def fingerprint(self, kind, parameters, paths):
        import fencingly_v2
        root = Path(fencingly_v2.__file__).resolve().parent
        sources = self.source_paths if self.source_paths is not None else [Path(__file__), Path(__file__).with_name("analysis_service.py"),
                   Path(__file__).with_name("server.py"), *sorted(root.glob("*.py")), *sorted((root / "data").glob("params*.json"))]
        payload = {"schema": 1, "kind": kind, "parameters": parameters,
                   "inputs": [self.file_signature(path) for path in sorted(set(map(Path, paths)), key=str)],
                   "sources": [self.file_signature(path) for path in sources]}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()

    def cached(self, kind, parameters, paths, build):
        key = self.fingerprint(kind, parameters, paths)
        with self._lock:
            lock = self._key_locks.setdefault(key, threading.Lock())
        with lock:
            with self._lock:
                encoded = self._memory.get(key)
            path = self.cache_dir / f"{key}.json"
            if encoded is None and path.is_file():
                try:
                    envelope = json.loads(path.read_text(encoding="utf-8"))
                    if envelope.get("key") == key and envelope.get("cache_schema") == 1:
                        encoded = json.dumps(envelope["payload"], ensure_ascii=False, allow_nan=False)
                except (ValueError, KeyError, TypeError):
                    encoded = None
            if encoded is None:
                payload = build()
                encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
                envelope = json.dumps({"cache_schema": 1, "key": key, "payload": payload}, ensure_ascii=False, allow_nan=False)
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.cache_dir, prefix="payload_", suffix=".tmp", delete=False) as stream:
                    stream.write(envelope)
                    temporary = Path(stream.name)
                temporary.replace(path)
            with self._lock:
                self._memory[key] = encoded
                self._memory.move_to_end(key)
                while len(self._memory) > 32:
                    self._memory.popitem(last=False)
            return json.loads(encoded), key
