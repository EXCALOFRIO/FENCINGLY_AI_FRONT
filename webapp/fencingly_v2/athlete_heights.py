"""athlete_heights.py - tabla local de alturas publicadas (censo FIE + Wikidata) para fijar la escala metrica.

Uso:
    from fencingly_v2 import athlete_heights as AH
    heights = AH.load()                       # dict nombre_normalizado -> metros, {} si falta el fichero
    AH.height_of("Alice Volpi")               # 1.77 o None

Estas alturas son de terceros y NO estan verificadas aqui. Fijan escala; no validan el estimador de estatura:
si una altura fija la escala, recuperarla despues es circular (calibration_reference.compare_reference lo rechaza).
`exclude_quality` permite dejar fuera las etiquetas en conflicto (dos fuentes que difieren > 3 cm: homonimos o
erratas de ficha), medidas con MAE 16.27 cm frente a 7.84 cm de las de fuente unica.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

SCHEMA = "fencingly.athlete-heights.v1"
DATA = Path(__file__).resolve().parent.parent / "data" / "athlete_heights.json"
MIN_M, MAX_M = 1.40, 2.20


def _norm(name):
    from .calibration import norm_name          # una sola normalizacion en todo el proyecto
    return norm_name(name)


@lru_cache(maxsize=1)
def _table(path: str | None = None) -> dict:
    """Devuelve {'heights': {clave: m}, 'quality': {clave: str}, 'meta': {...}}; vacio si no hay fichero valido."""
    source = Path(path) if path else DATA
    empty = {"heights": {}, "quality": {}, "meta": {"available": False, "reason": "file_missing"}}
    if not source.is_file() or source.stat().st_size > 8 * 1024 ** 2:
        return empty
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {**empty, "meta": {"available": False, "reason": "unreadable"}}
    if raw.get("schema") != SCHEMA or not isinstance(raw.get("rows"), list):
        return {**empty, "meta": {"available": False, "reason": "unsupported_schema"}}
    fields = raw.get("fields") or []
    try:
        key_i, height_i, quality_i = fields.index("name_key"), fields.index("height_m"), fields.index("label_quality")
    except ValueError:
        return {**empty, "meta": {"available": False, "reason": "unexpected_fields"}}
    heights, quality = {}, {}
    for row in raw["rows"]:
        try:
            key, value = row[key_i], float(row[height_i])
        except (IndexError, TypeError, ValueError):
            continue
        if key and MIN_M <= value <= MAX_M:
            heights[key] = value
            quality[key] = row[quality_i] if quality_i < len(row) else None
    return {"heights": heights, "quality": quality,
            "meta": {"available": bool(heights), "n": len(heights), "path": str(source),
                     "created_utc": raw.get("created_utc"), "sources": raw.get("sources"),
                     "independently_verified_here": False}}


def load(*, exclude_quality: tuple[str, ...] = (), path: str | None = None) -> dict:
    """dict nombre_normalizado -> metros, apto para calibration.clip_scale(fie_heights=...)."""
    table = _table(path)
    if not exclude_quality:
        return dict(table["heights"])
    drop = set(exclude_quality)
    return {k: v for k, v in table["heights"].items() if table["quality"].get(k) not in drop}


def height_of(name, *, exclude_quality: tuple[str, ...] = (), path: str | None = None) -> float | None:
    if not isinstance(name, str) or not name.strip():
        return None
    return load(exclude_quality=exclude_quality, path=path).get(_norm(name))


def coverage(path: str | None = None) -> dict:
    """Procedencia y recuento; nunca lanza, para poder llamarlo desde un notebook sin datos."""
    table = _table(path)
    by_quality: dict[str, int] = {}
    for value in table["quality"].values():
        by_quality[value or "unknown"] = by_quality.get(value or "unknown", 0) + 1
    return {**table["meta"], "by_label_quality": by_quality}
