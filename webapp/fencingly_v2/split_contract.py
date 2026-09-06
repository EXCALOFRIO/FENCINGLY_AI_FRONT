"""Global frozen tournament assignments and observed duplicate-key history.

A registry records declarations, not an independent holdout certificate. Reusing a
previously inspected clip in another view does not establish new independence.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile

import pandas as pd


SPLITS = ("train", "val", "test")
REGISTRY_VERSION = 2
IDENTITY_COLUMNS = ("clip_id", "bout_id", "video_sha256", "input_npz_sha256", "duplicate_group_id")


def _identity(value):
    if value is None:
        return None
    if not pd.api.types.is_scalar(value):
        raise ValueError("La identidad debe ser un valor escalar")
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text if text else None


def _frame_ids(meta):
    if not {"clip_id", "tournament_id"} <= set(meta.columns):
        raise ValueError("Se necesita clip_id/tournament_id antes de congelar el split")
    for key in ("clip_id", "tournament_id"):
        if meta[key].map(_identity).isna().any():
            raise ValueError("Hay observaciones sin identidad de torneo o clip")


def validate_splits(meta: pd.DataFrame, require=SPLITS) -> dict:
    if meta.empty or not {"clip_id", "tournament_id", "split"} <= set(meta.columns):
        raise ValueError("Evaluación sin datos o sin clip_id/tournament_id/split explícitos")
    _frame_ids(meta)
    if not meta["split"].isin(SPLITS).all():
        raise ValueError("Identidad de torneo o nombre de split no válido")
    missing = set(require) - set(meta["split"])
    if missing:
        raise ValueError(f"Faltan particiones independientes: {', '.join(sorted(missing))}; no se sustituye test por validación")
    diagnostics = {}
    columns = (("clip_id", "clips"), ("tournament_id", "tournaments"), ("bout_id", "bouts"),
               ("video_sha256", "videos"), ("input_npz_sha256", "npz"), ("duplicate_group_id", "duplicate_groups"))
    for column, label in columns:
        count = 0
        if column in meta:
            groups = pd.DataFrame({"key": meta[column].map(_identity), "split": meta["split"]})
            counts = groups.dropna(subset=["key"]).groupby("key")["split"].nunique()
            count = int((counts > 1).sum())
        diagnostics[f"shared_{label}"] = count
        if count:
            raise ValueError(f"Fuga entre particiones: {count} {column} compartidos")
    diagnostics["counts"] = {str(key): int(value) for key, value in meta["split"].value_counts().items()}
    diagnostics["unit"] = "tournament"
    return diagnostics


def _new_split(tournament: str, seed: int) -> str:
    value = int(hashlib.sha256(f"{seed}|{tournament}".encode("utf-8")).hexdigest()[:16], 16) / 2 ** 64
    return "test" if value < .2 else "val" if value < .4 else "train"


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _state_hash(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _json_object(payload):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Clave de registro duplicada: {key}")
            result[key] = value
        return result
    def invalid(value):
        raise ValueError(f"Valor no finito en registro: {value}")
    return json.loads(payload, object_pairs_hook=pairs, parse_constant=invalid)


def _validate_state(state, seed=None):
    if not isinstance(state, dict) or type(state.get("version")) is not int or state["version"] not in (1, REGISTRY_VERSION):
        raise ValueError("Versión del registro global no válida")
    if type(state.get("seed")) is not int or (seed is not None and state["seed"] != seed) or state.get("unit") != "tournament":
        raise ValueError("El mapa de splits existente usa otro contrato o semilla")
    mappings = state.get("assignments")
    if not isinstance(mappings, dict) or any(not isinstance(k, str) or not k.strip() or k != k.strip() or v not in SPLITS for k, v in mappings.items()):
        raise ValueError("El mapa de splits contiene asignaciones no válidas")
    result = copy.deepcopy(state)
    if state["version"] == 1:
        result.update(version=REGISTRY_VERSION, scope="global", identity_splits={key: {} for key in IDENTITY_COLUMNS},
                      legacy_history_incomplete=True, history_scope="registered_calls_only", independence="not_established")
    if result.get("scope") != "global" or not isinstance(result.get("identity_splits"), dict) or set(result["identity_splits"]) != set(IDENTITY_COLUMNS):
        raise ValueError("Se requiere un registro GLOBAL con historial de claves de duplicados")
    for key, mapping in result["identity_splits"].items():
        if not isinstance(mapping, dict) or any(not isinstance(k, str) or not k.strip() or k != k.strip() or v not in SPLITS for k, v in mapping.items()):
            raise ValueError(f"Historial de identidad inválido: {key}")
    if result.get("independence") != "not_established" or result.get("history_scope") != "registered_calls_only":
        raise ValueError("El registro no certifica independencia ni historia externa no registrada")
    if type(result.get("legacy_history_incomplete")) is not bool:
        raise ValueError("Falta declaración del alcance histórico del registro")
    return result


def registry_snapshot(path: str | Path) -> dict:
    """Read-only snapshot; absence/corruption is an error, never a new split assignment."""
    if path is None or not str(path).strip() or not Path(path).is_file():
        raise ValueError("Falta el registro global de splits explícito y existente")
    path = Path(path)
    payload = path.read_bytes()
    state = _validate_state(_json_object(payload))
    return {"path": str(path.resolve()), "file_sha256": hashlib.sha256(payload).hexdigest(),
            "state_sha256": _state_hash(state), "state": state}


def _check_history(meta, state, require_registered_ids=False):
    for column in IDENTITY_COLUMNS:
        if column not in meta:
            continue
        known = state["identity_splits"][column]
        for value, split in zip(meta[column], meta["split"]):
            key = _identity(value)
            if key is None:
                continue
            if key in known and known[key] != split:
                raise ValueError(f"Fuga entre particiones: {column} compartido con historial {key}")
            if require_registered_ids and column == "clip_id" and key not in known:
                raise ValueError(f"clip_id no registrado: {key}; registrar su procedencia histórica explícitamente")


def registered_splits(meta: pd.DataFrame, state: dict, *, require_registered_ids=True) -> pd.DataFrame:
    """Apply a verified registry snapshot without extending or mutating it."""
    _frame_ids(meta)
    state = _validate_state(state)
    result = meta.copy(deep=True)
    result["split"] = result["tournament_id"].map(_identity).map(state["assignments"])
    if result["split"].isna().any():
        raise ValueError("Hay torneos no registrados; no se constituye un nuevo holdout desde una selección")
    if len(result):
        validate_splits(result, require=())
        _check_history(result, state, require_registered_ids)
    return result


def frozen_splits(meta: pd.DataFrame, path: str | Path, seed: int = 7, *, write: bool = True) -> pd.DataFrame:
    """Freeze GLOBAL tournament assignments, remembering known duplicate keys across calls.

    Existing assignments always win; overrides are counted in attrs['split_registry'].
    Version-1 maps keep their assignments and are marked history-incomplete. No call
    claims a new independent test. write=False is an explicit uncommitted proposal.
    Cooperative concurrent writers fail on the lock rather than overwrite each other.
    """
    _frame_ids(meta)
    if path is None or not str(path).strip():
        raise ValueError("Debe indicar un registro global de splits, compartido por todas las armas")
    if type(seed) is not int:
        raise ValueError("La semilla del registro debe ser un entero")
    path = Path(path)
    lock = path.with_name(path.name + ".lock")
    locked = False
    temporary = None
    try:
        if write:
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with lock.open("x", encoding="utf-8") as f:
                    f.write(str(os.getpid()))
                locked = True
            except FileExistsError as exc:
                raise ValueError("Registro global ocupado; no se sobrescribe otro escritor") from exc
        original = path.read_bytes() if path.is_file() else None
        state = _validate_state(_json_object(original), seed) if original is not None else {
            "version": REGISTRY_VERSION, "seed": seed, "unit": "tournament", "scope": "global", "assignments": {},
            "identity_splits": {key: {} for key in IDENTITY_COLUMNS}, "legacy_history_incomplete": False,
            "history_scope": "registered_calls_only", "independence": "not_established"}
        result = meta.copy(deep=True)
        tours = result["tournament_id"].map(_identity)
        incoming = result["split"].map(_identity) if "split" in result else pd.Series(None, index=result.index, dtype=object)
        for tournament in sorted(set(tours)):
            if tournament not in state["assignments"]:
                given = incoming[tours == tournament].dropna().unique().tolist()
                if len(given) > 1 or any(value not in SPLITS for value in given):
                    raise ValueError(f"El torneo {tournament} tiene un split ambiguo")
                state["assignments"][tournament] = given[0] if given else _new_split(tournament, seed)
        result["split"] = tours.map(state["assignments"])
        overridden = int((incoming.notna() & incoming.ne(result["split"])).sum())
        if len(result):
            validate_splits(result, require=())
            _check_history(result, state)
        for column in IDENTITY_COLUMNS:
            if column in result:
                for value, split in zip(result[column], result["split"]):
                    key = _identity(value)
                    if key is not None:
                        state["identity_splits"][column][key] = split
        serialized = json.dumps(state, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")
        if write and serialized != original:
            with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as f:
                temporary = Path(f.name)
                f.write(serialized)
            os.replace(temporary, path)
            temporary = None
        payload = serialized if write else original
        result.attrs["split_registry"] = {"path": str(path.resolve()), "version": REGISTRY_VERSION, "scope": "global",
            "state_sha256": _state_hash(state), "file_sha256": hashlib.sha256(payload).hexdigest() if payload is not None else None,
            "committed": bool(write), "overridden_input_splits": overridden,
            "legacy_history_incomplete": state["legacy_history_incomplete"], "history_scope": state["history_scope"],
            "independence": "not_established"}
        return result
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        if locked:
            lock.unlink()
