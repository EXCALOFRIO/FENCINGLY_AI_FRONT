from __future__ import annotations

from collections import Counter
import hashlib
import math

import pandas as pd


UNKNOWN = {"", "?", "nd", "unknown", "indeterminado", "err", "nan", "none"}


def _label(value):
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return None if text.lower() in UNKNOWN else text


def proportion(successes: int, total: int) -> dict:
    if int(successes) != successes or int(total) != total or not 0 <= successes <= total:
        raise ValueError("Expected integer counts with 0 <= successes <= total")
    successes, total = int(successes), int(total)
    if not total:
        return {"successes": successes, "n": 0, "rate": None, "interval_95": None}
    rate = successes / total
    z = 1.959963984540054
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return {"successes": successes, "n": total, "rate": rate,
            "interval_95": [max(0.0, center - radius), min(1.0, center + radius)]}


def classification_evidence(reference, prediction, *, reference_kind: str, independent: bool = False) -> dict:
    if len(reference) != len(prediction):
        raise ValueError("Reference and prediction must describe the same observations")
    pairs = [(_label(a), _label(b)) for a, b in zip(reference, prediction)]
    usable = [(a, b) for a, b in pairs if a is not None]
    decided = [(a, b) for a, b in usable if b is not None]
    support = Counter(a for a, _ in usable)
    labels = sorted(set(support) | {b for _, b in decided})
    matched = sum(a == b for a, b in decided)
    classes = {}
    for label in labels:
        tp = sum(a == label and b == label for a, b in usable)
        fp = sum(a != label and b == label for a, b in usable)
        fn = sum(a == label and b != label for a, b in usable)
        classes[label] = {"support": support[label], "tp": tp, "fp": fp, "fn": fn,
                          "precision": tp / (tp + fp) if tp + fp else None,
                          "recall": tp / (tp + fn) if tp + fn else None}
    agreement = proportion(matched, len(usable))
    human_reference = reference_kind in {"human_review", "official_adjudication"} and independent
    warnings = []
    if not human_reference:
        warnings.append("Acuerdo con una referencia provisional; no es precisión validada de forma independiente.")
    if not independent:
        warnings.append("La muestra no acredita una evaluación independiente de los ajustes del detector.")
    if len(usable) < 30:
        warnings.append("Muestra pequeña: no extrapolar este resultado a otros torneos o escenarios.")
    recalls = [value["recall"] for value in classes.values() if value["support"]]
    return {"reference_kind": reference_kind, "independent": independent, "n": len(pairs),
            "n_reference": len(usable), "n_unlabeled": len(pairs) - len(usable),
            "n_decided": len(decided), "n_abstained": len(usable) - len(decided),
            "coverage": len(decided) / len(usable) if usable else None,
            "agreement_all": agreement["rate"], "agreement_interval_95": agreement["interval_95"],
            "selective_agreement": matched / len(decided) if decided else None,
            "majority_baseline": max(support.values()) / len(usable) if usable else None,
            "balanced_agreement": sum(recalls) / len(recalls) if recalls else None,
            "validated_accuracy": agreement["rate"] if human_reference else None,
            "classes": classes, "warnings": warnings,
            "interval_note": "Wilson por observación; no corrige dependencia entre clips del mismo asalto."}


def frame_signature(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256("|".join(map(str, frame.columns)).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(frame.astype(str), index=False).to_numpy().tobytes())
    return digest.hexdigest()


def profile_evidence(clips: pd.DataFrame, index: pd.DataFrame, bouts: pd.DataFrame | None = None) -> dict:
    ids = set(clips["clip_id"].dropna().astype(str)) if "clip_id" in clips else set()
    processed = set()
    if {"clip_id", "status"} <= set(index.columns):
        processed = set(index.loc[index.status.isin(("ok", "cached")), "clip_id"].dropna().astype(str)) & ids
    formats = {}
    n_bouts = n_complete = 0
    if bouts is not None and len(bouts):
        unique = bouts.drop_duplicates("bout_id") if "bout_id" in bouts else bouts
        n_bouts = len(unique)
        if "complete" in unique:
            n_complete = int(unique.complete.astype(str).str.lower().isin(("true", "1")).sum())
        field = "bout_format" if "bout_format" in unique else "format"
        if field in unique:
            formats = {str(k): int(v) for k, v in unique[field].fillna("unknown").value_counts().items()}
    warnings = ["Los clips disponibles no constituyen una muestra exhaustiva ni aleatoria de la carrera del tirador.",
                "Tipos de acción, pausas, fintas y rasgos de estilo son estimaciones; no decisiones arbitrales ni diagnósticos psicológicos."]
    if len(processed) < len(ids):
        warnings.append("Las estadísticas de vídeo usan sólo los clips procesados, no todos los registros del marcador.")
    if n_complete < n_bouts:
        warnings.append("Hay asaltos parciales o con formato no confirmado; no se cuentan como victorias o derrotas finales.")
    return {"kind": "retrospective", "n_clips": len(ids), "n_processed": len(processed),
            "n_bouts": n_bouts, "n_complete": n_complete, "n_unresolved": n_bouts - n_complete,
            "format_counts": formats, "scope_note": "Marcadores observados y resultados confirmados; individuales y equipos separados.",
            "warnings": warnings}
