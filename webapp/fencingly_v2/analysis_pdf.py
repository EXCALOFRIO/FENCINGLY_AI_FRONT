"""Dark, Spanish, vector-only presentation of the web analysis JSON.

Public API::

    build_analysis_pdf(profile_payload, out_pdf, motion_payload=None,
                       bout_payload=None, matchup_payload=None,
                       *, language="es", overwrite=False) -> pathlib.Path

``profile_payload`` is fencingly.analysis.v1, motion is fencingly.motion.v1,
 bout is fencingly.bout.v1. ``matchup_payload`` is a second analysis profile,
not a legacy matchup/win-probability object. No statistics are recomputed, no
models/data files are loaded, and no old card/dossier/coach renderer is called.
Numbers retain their supplied units (including percentages); n/d is not zero.

Reference charts require explicit comparison eligibility or fully specified,
matching scopes. Cross-profile comparisons additionally require the same metric
key, unit and definition. Optional ``scope`` dictionaries use weapon, gender,
bout_format and statistics_scope. The JSON remains the complete data source:
long lists are sampled across metric families and omissions are disclosed.

There are 2--6 A4 pages. The caller owns the output directory; it must already
exist. Existing files are refused unless overwrite=True is explicitly supplied.
Rendering needs only the existing Matplotlib installation. PyMuPDF is QA-only.
"""
from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
from typing import Any

import matplotlib as mpl
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.textpath import TextToPath


RENDERER_VERSION = "fencingly.analysis_pdf.v1"
PALETTE_VERSION = "fencingly.dark.v1"
PALETTE = {
    "background": "#09090b",
    "surface": "#131315",
    "surface_raised": "#1c1c20",
    "border": "#303037",
    "text": "#f4f4f5",
    "muted": "#b4b4bd",
    "mint": "#99f6d4",
    "secondary": "#a5b4fc",
    "warning": "#fcd34d",
}
FONT_FAMILY = "DejaVu Sans"
PAGE_WIDTH, PAGE_HEIGHT = 595.276, 841.890
MARGIN = 38.0
CONTENT_WIDTH = PAGE_WIDTH - 2 * MARGIN
HEADER_BOTTOM, FOOTER_TOP = 54.0, 792.0
METRICS_PER_PAGE = 11
_RENDER_LOCK = threading.RLock()
_SCOPE_KEYS = ("weapon", "gender", "bout_format", "statistics_scope")
_UNKNOWN = {"", "unknown", "mixed", "unavailable", "n/d", "none", "null"}
_SECRET_KEY = re.compile(r"(?:secret|password|passwd|token|api[_-]?key|authorization|cookie|credential)", re.I)
_FORMATS = {
    "individual_5": "Individual a 5",
    "individual_15": "Individual a 15",
    "team_match": "Encuentro de equipos",
    "team_relay": "Relevo de equipos",
    "cumulative_unknown": "Acumulativo · alcance desconocido",
    "unknown": "Formato desconocido",
}
_STATUSES = {
    "estimated": "estimado", "observed": "observado", "available": "disponible",
    "unavailable": "no disponible", "insufficient": "muestra insuficiente",
    "insufficient_data": "muestra insuficiente", "unknown": "desconocido",
    "experimental": "experimental", "supported": "con soporte",
    "conditional": "condicional", "insufficient_support": "sin soporte suficiente",
    "conditional_height_free_piste_geometry": "estimado (escala de pista sin altura)",
    "conditional_on_assumed_stature": "condicionado a una estatura supuesta",
}


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _number(value: Any) -> str:
    """Display precision only: never rescale the payload or impute a number."""
    if not _finite(value):
        return "n/d"
    if isinstance(value, int):
        return str(value)
    return format(value, ".6g").replace(".", ",")


def _count(value: Any) -> str:
    if not _finite(value) or value < 0 or value != int(value):
        return "n/d"
    return str(int(value))


def _local(value: Any, default: str = "n/d") -> str:
    if isinstance(value, Mapping):
        for lang in ("es", "en"):
            text = value.get(lang)
            if isinstance(text, str) and text.strip():
                return " ".join(text.split())
        return default
    if isinstance(value, str) and value.strip():
        return " ".join(value.split())
    return default


def _rows(value: Any) -> list[Mapping]:
    return [row for row in value if isinstance(row, Mapping)] if isinstance(value, (list, tuple)) else []


def _map(value: Any) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _json_safe(value: Any, *, redact: bool = True) -> Any:
    if isinstance(value, Mapping):
        return {str(k): ("[dato sensible omitido]" if redact and _SECRET_KEY.search(str(k))
                         else _json_safe(v, redact=redact)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v, redact=redact) for v in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    raise TypeError("El payload debe contener únicamente valores JSON.")


def _json_text(value: Any) -> str:
    return json.dumps(_json_safe(value), ensure_ascii=False, sort_keys=True, separators=(", ", ": "))


def _fingerprint(payload: Mapping) -> str:
    data = json.dumps(_json_safe(payload), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(data.encode("utf-8")).hexdigest()


def _validate(payload: Any, schema: str, label: str) -> Mapping:
    if not isinstance(payload, Mapping):
        raise TypeError(f"{label} debe ser un objeto JSON, no un informe legacy.")
    actual = payload.get("schema")
    if actual is not None and actual != schema:
        raise ValueError(f"Esquema incompatible en {label}: se requiere {schema}.")
    # Empty/partial payloads are useful, but absent schema/provenance stay n/d.
    _json_safe(payload)
    return payload


def _estimated(metric: Mapping) -> bool:
    return (metric.get("status") in {"estimated", "experimental", "supported", "conditional",
                                     "conditional_height_free_piste_geometry", "conditional_on_assumed_stature"}
            or metric.get("estimated") is True
            or metric.get("source") in {"pose_estimate", "pose_2d_estimate", "anthropometric_estimate"})


def _unit(value: Any) -> str:
    # Translate unit labels only; never turn body units into metres or ratios into %.
    labels = {"leg_length": "L pierna", "torso_length": "L torso", "leg_length/s": "L pierna/s",
              "torso_length/s": "L torso/s", "fraction": "fracción", "steps/s": "pasos/s",
              "count/clip": "n/clip", "deg": "°", "labeled_clip": "clips etiquet.",
              "image_width": "ancho img.", "image_width/s": "ancho img./s", "binary": "0/1",
              "m": "m", "m/s": "m/s", "s": "s", "s/clip": "s/clip"}
    return labels.get(value, value) if isinstance(value, str) and value else "unidad n/d"


def _metric_value(metric: Mapping) -> str:
    value = _number(metric.get("value"))
    if value == "n/d":
        return value
    return f"{'~ ' if _estimated(metric) else ''}{value} {_unit(metric.get('unit'))}"


def _scope_known(scope: Any) -> bool:
    return (isinstance(scope, Mapping) and all(
        isinstance(scope.get(key), str) and scope[key].strip().lower() not in _UNKNOWN
        for key in _SCOPE_KEYS
    ) and not any(value is None or (isinstance(value, str) and value.strip().lower() in _UNKNOWN)
                  for value in scope.values()))


def _same_scope(left: Any, right: Any) -> bool:
    # Optional dimensions (e.g. senior/junior or period) must also match.
    return _scope_known(left) and _scope_known(right) and dict(left) == dict(right)


def _effective_scope(metric: Mapping, profile: Mapping) -> Any:
    if "scope" in metric:
        return metric["scope"]
    if "scope" in profile:
        return profile["scope"]
    return profile.get("metric_scope")


def _reference_eligible(metric: Mapping, profile: Mapping) -> bool:
    if not _finite(metric.get("reference_value")) or not _finite(metric.get("value")):
        return False
    if any(_count(metric.get(key)) == "n/d" or metric[key] <= 0 for key in ("n", "reference_n")):
        return False
    if (not isinstance(metric.get("unit"), str) or not metric["unit"]
            or metric.get("profile_eligible") is False
            or metric.get("status") in {"unavailable", "insufficient", "insufficient_data"}):
        return False
    flags = [metric.get("comparison_eligible"), metric.get("reference_compatible"),
             profile.get("comparison_eligible")]
    if any(flag is False for flag in flags):
        return False
    own_scope = _effective_scope(metric, profile)
    ref_scope = metric.get("reference_scope", profile.get("reference_scope"))
    declared_scope = "scope" in metric or "scope" in profile or "metric_scope" in profile
    if declared_scope or ref_scope is not None:
        return _same_scope(own_scope, ref_scope)
    return any(flag is True for flag in flags)


def _comparison_metric(metric: Mapping, profile: Mapping, other: Mapping | None,
                       candidates: Mapping) -> Mapping | None:
    if other is None:
        return None
    matches = candidates.get(metric.get("key"), [])
    if len(matches) != 1:
        return None
    candidate = matches[0]
    if not (_finite(metric.get("value")) and _finite(candidate.get("value"))):
        return None
    if any(m.get("status") in {"unavailable", "insufficient", "insufficient_data"} for m in (metric, candidate)):
        return None
    if any(m.get("comparison_eligible") is False for m in (metric, candidate, profile, other)):
        return None
    definition = _local(metric.get("definition"), "")
    if (not definition or definition != _local(candidate.get("definition"), "")
            or metric.get("unit") != candidate.get("unit") or metric.get("unit") is None):
        return None
    if not _same_scope(_effective_scope(metric, profile), _effective_scope(candidate, other)):
        return None
    if any(_count(m.get("n")) == "n/d" or m["n"] <= 0 or m.get("profile_eligible") is False
           for m in (metric, candidate)):
        return None
    return candidate


def _interval_text(metric: Mapping) -> str:
    interval = metric.get("interval")
    if interval is None:
        return ""
    low = high = None
    if isinstance(interval, (list, tuple)) and len(interval) == 2:
        low, high = interval
    elif isinstance(interval, Mapping):
        for a, b in (("lower", "upper"), ("low", "high"), ("lo", "hi"), ("q25", "q75")):
            if a in interval and b in interval:
                low, high = interval[a], interval[b]
                break
    kind = metric.get("interval_kind")
    label = {"iqr": "Q25–Q75", "q25_q75": "Q25–Q75", "p25_p75": "Q25–Q75",
             "quantile": "Cuantiles", "quantiles": "Cuantiles", "range": "Rango",
             "minmax": "Rango", "confidence": "IC (nivel n/d)",
             "confidence_interval": "IC (nivel n/d)", "bootstrap_ci": "IC bootstrap (nivel n/d)"}.get(kind)
    if label is None:
        label = "Intervalo (tipo n/d)" if kind is None else f"Intervalo {str(kind)}"
    if not (_finite(low) and _finite(high)):
        return f"{label}: n/d"
    if low > high:
        return f"{label}: no válido"
    return f"{label}: {_number(low)}–{_number(high)}"


def _reason_text(value: Any) -> str:
    reasons = {
        "mixed_scopes": "Alcances mezclados: seleccione un filtro compatible.",
        "no_processed_clips": "Sin clips procesados para esta métrica.",
        "missing_feature": "La fuente no incluye esta medida.",
        "no_evaluable_measurement": "No hay medidas evaluables.",
        "module_error": "La fuente declara un error de extracción.",
        "conflicting_duplicate_measurement": "Medidas duplicadas en conflicto.",
        "no_valid_measurement_frames": "Sin fotogramas de medida válidos.",
        "motion_frame_denominator_unavailable": "Denominador de fotogramas no disponible.",
        "touch_time_unreliable": "Ancla del tocado no fiable.",
        "fraction_out_of_range": "Fracción fuera del intervalo permitido.",
        "no_validated_reference_supplied": "Sin referencia validada suministrada.",
    }
    return reasons.get(value, value) if isinstance(value, str) else _local(value, "")


def _format_name(value: Any) -> str:
    return _FORMATS.get(value, _local(value, "Formato desconocido")) if isinstance(value, str) else "Formato desconocido"


def _result_text(bout: Mapping) -> str:
    # No score-based result, even when the last visible score looks decisive.
    if (bout.get("complete") is not True or bout.get("outcome_known") is not True
            or bout.get("format") not in {"individual_5", "individual_15", "team_match"}):
        return "Resultado final n/d"
    result = bout.get("result")
    labels = {"won": "Victoria declarada", "win": "Victoria declarada", "W": "Victoria declarada",
              "lost": "Derrota declarada", "loss": "Derrota declarada", "L": "Derrota declarada",
              "draw": "Empate declarado"}
    return labels.get(result, "Resultado final n/d") if isinstance(result, str) else "Resultado final n/d"


def _flatten(profile: Mapping) -> list[tuple[Mapping, Mapping]]:
    return [(group, metric) for group in _rows(profile.get("metric_groups"))
            for metric in _rows(group.get("metrics"))]


def _select_metrics(profile: Mapping, capacity: int) -> list[tuple[Mapping, Mapping]]:
    """Round-robin selection prevents a long first family hiding every other one."""
    groups = _rows(profile.get("metric_groups"))
    queues = [[(group, metric) for metric in _rows(group.get("metrics"))] for group in groups]
    selected: list[tuple[Mapping, Mapping]] = []
    depth = 0
    while len(selected) < capacity and any(depth < len(queue) for queue in queues):
        for queue in queues:
            if depth < len(queue) and len(selected) < capacity:
                selected.append(queue[depth])
        depth += 1
    order = {id(metric): index for index, (_, metric) in enumerate(_flatten(profile))}
    return sorted(selected, key=lambda item: order[id(item[1])])


def _plan(profile: Mapping, motion: Mapping | None, bout: Mapping | None) -> dict:
    activity = bool(_rows(profile.get("actions")) or _rows(profile.get("bouts")))
    fixed = 2 + int(activity) + int(bool(motion)) + int(bool(bout))
    metrics = _flatten(profile)
    needed = math.ceil(len(metrics) / METRICS_PER_PAGE)
    if metrics and not any(_finite(metric.get("value")) for _, metric in metrics):
        needed = 1  # One availability overview, not pages of empty metric slots.
    metric_pages = min(needed, 6 - fixed)
    selected = _select_metrics(profile, metric_pages * METRICS_PER_PAGE)
    pages = [("overview", None)]
    pages += [("metrics", selected[i:i + METRICS_PER_PAGE]) for i in range(0, len(selected), METRICS_PER_PAGE)]
    if activity:
        pages.append(("activity", None))
    if bout:
        pages.append(("bout", None))
    if motion:
        pages.append(("motion", None))
    pages.append(("sources", None))
    return {"pages": pages, "metrics_total": len(metrics), "metrics_shown": len(selected),
            "actions_total": len(_rows(profile.get("actions"))),
            "bouts_total": len(_rows(profile.get("bouts")))}


class _Page:
    """Point-based grid. Text wrapping uses the actual embedded font metrics."""

    def __init__(self, title: str, subtitle: str, name: Any, index: int, total: int):
        self.fig = Figure(figsize=(PAGE_WIDTH / 72, PAGE_HEIGHT / 72), dpi=72,
                          facecolor=PALETTE["background"])
        self.text_metrics = TextToPath()  # Unhinted vector widths, not raster-pixel font advances.
        self.text_artists: list[tuple[Any, str]] = []
        self.text("FENCINGLY", MARGIN, 27, 180, size=11, bold=True, color="mint", role="header")
        self.text(_local(name, "PERFIL DE ANÁLISIS"), 265, 28, PAGE_WIDTH - MARGIN - 265,
                  size=8, align="right", color="muted", role="header")
        self.line(MARGIN, HEADER_BOTTOM, PAGE_WIDTH - MARGIN, HEADER_BOTTOM, "border", .7)
        self.text(title, MARGIN, 75, CONTENT_WIDTH, size=24, bold=True)
        self.text(subtitle, MARGIN, 110, CONTENT_WIDTH, size=8.7, color="muted", lines=2)
        self.line(MARGIN, FOOTER_TOP, PAGE_WIDTH - MARGIN, FOOTER_TOP, "border", .7)
        self.text("FENCINGLY  /  ANÁLISIS · ES  /  " + PALETTE_VERSION, MARGIN, 806, CONTENT_WIDTH - 85,
                  size=7.5, color="muted", role="footer")
        self.text(f"{index} / {total}", PAGE_WIDTH - MARGIN - 55, 804, 55, size=9,
                  color="text", align="right", role="footer")

    def _width(self, text: str, size: float, bold: bool) -> float:
        prop = FontProperties(family=FONT_FAMILY, size=size, weight="bold" if bold else "normal")
        return self.text_metrics.get_text_width_height_descent(text, prop, ismath=False)[0]

    def _wrap(self, text: str, width: float, size: float, bold: bool, count: int) -> list[str]:
        words = text.split()
        lines: list[str] = []
        current = ""
        for word in words:
            proposal = (current + " " + word).strip()
            if self._width(proposal, size, bold) <= width:
                current = proposal
                continue
            if current:
                lines.append(current)
                current = ""
            # Long identifiers/JSON tokens are broken by measured glyph width.
            while self._width(word, size, bold) > width and len(word) > 1:
                cut = max(1, int(len(word) * width / self._width(word, size, bold)))
                while cut > 1 and self._width(word[:cut], size, bold) > width:
                    cut -= 1
                lines.append(word[:cut])
                word = word[cut:]
                if len(lines) > count:
                    break
            current = word
            if len(lines) > count:
                break
        if current:
            lines.append(current)
        if len(lines) > count:
            lines = lines[:count]
            tail = lines[-1]
            while tail and self._width(tail + "…", size, bold) > width:
                tail = tail[:-1]
            lines[-1] = tail.rstrip() + "…"
        return lines or [""]

    def text(self, text: Any, x: float, y: float, width: float, *, size: float = 10,
             color: str = "text", bold: bool = False, lines: int = 1,
             align: str = "left", role: str = "body", leading: float = 1.32, fit: bool = False) -> float:
        content = _local(text) if not isinstance(text, str) else " ".join(text.split())
        if fit:
            while size > 7.5 and self._width(content, size, bold) > width - 2:
                size -= .25
        wrapped = self._wrap(content, max(1, width - 2), size, bold, lines)
        for i, line in enumerate(wrapped):
            xpos = x + width if align == "right" else x
            artist = self.fig.text(xpos / PAGE_WIDTH, 1 - (y + i * size * leading) / PAGE_HEIGHT,
                                   line, fontsize=size, color=PALETTE.get(color, color),
                                   fontfamily=FONT_FAMILY, fontweight="bold" if bold else "normal",
                                   va="top", ha=align, parse_math=False)
            self.text_artists.append((artist, role))
        return y + len(wrapped) * size * leading

    def rect(self, x: float, y: float, width: float, height: float,
             color: str = "surface", radius: float = 7, edge: bool = False):
        # Thin true-proportion bars must not fold their corner paths outside the
        # declared width (e.g. 2 processed clips out of 1216 registered).
        radius = max(0, min(radius, width / 2, height * PAGE_WIDTH / PAGE_HEIGHT / 2))
        patch = FancyBboxPatch((x / PAGE_WIDTH, 1 - (y + height) / PAGE_HEIGHT),
                               width / PAGE_WIDTH, height / PAGE_HEIGHT,
                               boxstyle=f"round,pad=0,rounding_size={radius / PAGE_WIDTH}",
                               transform=self.fig.transFigure, facecolor=PALETTE[color],
                               edgecolor=PALETTE["border"] if edge else "none", linewidth=.6)
        self.fig.add_artist(patch)

    def line(self, x1: float, y1: float, x2: float, y2: float, color: str = "mint",
             width: float = 1, dashed: bool = False):
        self.fig.add_artist(Line2D([x1 / PAGE_WIDTH, x2 / PAGE_WIDTH],
                                  [1 - y1 / PAGE_HEIGHT, 1 - y2 / PAGE_HEIGHT],
                                  transform=self.fig.transFigure, color=PALETTE[color],
                                  linewidth=width, linestyle="--" if dashed else "-"))

    def dot(self, x: float, y: float, color: str, radius: float = 2.4, filled: bool = True):
        # Ellipse in normalized coordinates would distort; use point transform.
        transform = mpl.transforms.Affine2D().scale(1 / PAGE_WIDTH, 1 / PAGE_HEIGHT) + self.fig.transFigure
        patch = Circle((x, PAGE_HEIGHT - y), radius, transform=transform, edgecolor=PALETTE[color],
                       facecolor=PALETTE[color] if filled else "none", linewidth=.7)
        self.fig.add_artist(patch)

    def axes(self, x: float, y: float, width: float, height: float):
        ax = self.fig.add_axes([x / PAGE_WIDTH, 1 - (y + height) / PAGE_HEIGHT,
                                width / PAGE_WIDTH, height / PAGE_HEIGHT], facecolor=PALETTE["surface"])
        ax.tick_params(colors=PALETTE["muted"], labelsize=8, length=0, pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(True, color=PALETTE["border"], linewidth=.55, alpha=.8)
        ax.set_axisbelow(True)
        ax.xaxis.label.set_color(PALETTE["muted"])
        ax.yaxis.label.set_color(PALETTE["muted"])
        ax.xaxis.get_offset_text().set_color(PALETTE["muted"])
        ax.yaxis.get_offset_text().set_color(PALETTE["muted"])
        return ax

    def validate_layout(self):
        # Font advances at vector resolution; low-dpi hinted Agg can differ by
        # >10% for small text. Final PDF spans are separately tested with fitz.
        for artist, role in self.text_artists:
            x, y = artist.get_position()
            x, y = x * PAGE_WIDTH, (1 - y) * PAGE_HEIGHT
            size = artist.get_fontsize()
            width = self._width(artist.get_text(), size, artist.get_fontweight() == "bold")
            left = x - width if artist.get_ha() == "right" else x
            right = x if artist.get_ha() == "right" else x + width
            top, bottom = y - .2 * size, y + 1.2 * size  # Conservative DejaVu vertical envelope.
            if left < MARGIN - 2 or right > PAGE_WIDTH - MARGIN + 2:
                raise ValueError("Texto fuera del margen horizontal del PDF.")
            if top < 16 or bottom > PAGE_HEIGHT - 17:
                raise ValueError("Texto fuera de la página PDF.")
            if role == "body" and (top < HEADER_BOTTOM + 4 or bottom > FOOTER_TOP - 4):
                raise ValueError("Texto del cuerpo invade cabecera o pie del PDF.")


def _warning_texts(payload: Mapping) -> list[str]:
    result = []
    for warning in payload.get("warnings", []) if isinstance(payload.get("warnings"), (list, tuple)) else []:
        text = _local(warning.get("message")) if isinstance(warning, Mapping) else _local(warning)
        if text != "n/d":
            result.append(text)
    return result


def _stature_text(profile: Mapping) -> str:
    """Estatura ESTIMADA por el algoritmo. Una altura aportada por el usuario nunca se presenta como la del tirador."""
    block = _map(profile.get("stature"))
    coverage = _map(block.get("clip_coverage"))
    free, total = coverage.get("clips_height_free"), coverage.get("denominator")
    if not block:
        return ("Estatura estimada: no informada por la fuente. No se sustituye por una altura aportada por el usuario.")
    if not _finite(block.get("value")):
        reason = {"no_height_free_scale_support": "ningún clip aporta una escala geométrica libre de altura",
                  "insufficient_height_free_clips": "hay menos clips con escala libre de altura de los exigidos"}.get(
                      _local(block.get("reason")), "sin soporte suficiente")
        return (f"Estatura estimada: n/d ({reason}; {_count(free)} de {_count(total)} clips). Invertir una escala "
                "fijada con una estatura supuesta devolvería esa estatura, no una medida: no se publica.")
    dispersion = _map(_map(block.get("uncertainty")).get("assumption_sensitivity")).get("bounds")
    spread = ""
    if isinstance(dispersion, (list, tuple)) and len(dispersion) == 2 and all(_finite(v) for v in dispersion):
        spread = f" · sensibilidad a supuestos {_number(dispersion[0])}–{_number(dispersion[1])} m"
    log_mad = _map(block.get("uncertainty")).get("between_clip_log_mad")
    if _finite(log_mad):
        spread += f" · dispersión entre clips (MAD log) {_number(log_mad)}"
    return (f"Estatura estimada por el algoritmo: ~ {_number(block.get('value'))} m "
            f"(n={_count(block.get('n'))} clips con escala de pista libre de altura de {_count(total)}{spread}). "
            "Estimación, no una altura medida ni una altura aportada por el usuario.")


def _note(page: _Page, text: str, y: float, height: float = 48, *, color: str = "muted"):
    page.rect(MARGIN, y, CONTENT_WIDTH, height)
    page.text(text, MARGIN + 13, y + 8, CONTENT_WIDTH - 26, size=8.2,
              lines=max(1, int((height - 8) / (8.2 * 1.22))), color=color, leading=1.22)


def _overview(page: _Page, profile: Mapping, plan: Mapping, other: Mapping | None):
    coverage, outcomes = _map(profile.get("coverage")), _map(profile.get("outcomes"))
    page.rect(MARGIN, 146, CONTENT_WIDTH, 105)
    name_end = page.text(_local(profile.get("name"), "Nombre no disponible"), MARGIN + 16, 160, CONTENT_WIDTH - 32,
                         size=22, bold=True, lines=2)
    scope = _map(profile.get("scope", profile.get("metric_scope")))
    if scope:
        labels = {"weapon": {"foil": "Florete", "epee": "Espada", "sabre": "Sable"},
                  "gender": {"female": "Femenino", "male": "Masculino"}, "bout_format": _FORMATS,
                  "statistics_scope": {"observed_segment": "Tramo observado", "individual": "Individual", "relay": "Relevo", "team_match": "Equipos"}}
        parts = [labels[key].get(_local(scope.get(key)), "Desconocido") for key in _SCOPE_KEYS]
        page.text("Ámbito: " + " · ".join(parts), MARGIN + 16, max(202, name_end + 3), CONTENT_WIDTH - 32, size=8, color="mint")
    kind = _local(_map(profile.get("provenance")).get("kind"))
    page.text(f"Tipo de fuente: {kind}  ·  {plan['metrics_total']} métricas recibidas", MARGIN + 16, 237,
              CONTENT_WIDTH - 32, size=8.7, color="muted")
    fields = [("registered_clips", "Clips registrados"), ("processed_clips", "Clips procesados"),
              ("bout_groups", "Grupos nominales"), ("complete_bouts", "Asaltos completos")]
    gap, width = 9, (CONTENT_WIDTH - 27) / 4
    for i, (key, label) in enumerate(fields):
        x = MARGIN + i * (width + gap)
        page.rect(x, 267, width, 89)
        count = _count(coverage.get(key))
        page.text(count, x + 12, 280, width - 24, size=25, bold=True,
                  color="muted" if count == "n/d" else "mint", fit=True)
        page.text(label, x + 12, 323, width - 24, size=8.4, lines=2, color="muted")
    registered, processed = coverage.get("registered_clips"), coverage.get("processed_clips")
    page.text("COBERTURA DECLARADA", MARGIN, 377, CONTENT_WIDTH, size=8.5, bold=True, color="muted")
    page.rect(MARGIN, 400, CONTENT_WIDTH, 7, color="surface_raised", radius=3)
    if (_finite(registered) and _finite(processed) and registered > 0 and 0 <= processed <= registered):
        if processed > 0:
            page.rect(MARGIN, 400, CONTENT_WIDTH * processed / registered, 7, color="mint", radius=3)
        coverage_text = f"{_count(processed)} / {_count(registered)} clips procesados · cobertura no equivale a precisión."
    else:
        coverage_text = "Cobertura no calculable con los conteos recibidos; no se sustituye por cero."
    page.text(coverage_text, MARGIN, 418, CONTENT_WIDTH, size=8.6, color="muted", lines=2)
    page.rect(MARGIN, 455, CONTENT_WIDTH, 142)
    page.text("RESULTADOS EN EL ALCANCE DEL JSON", MARGIN + 14, 469, CONTENT_WIDTH - 28, size=8.5, color="muted", bold=True)
    columns = [("Conocidos", _count(outcomes.get("known"))),
               ("Sin resultado conocido", _count(outcomes.get("unknown"))),
               ("Tocados a favor / en contra", _count(outcomes.get("touches_for")) + " / " + _count(outcomes.get("touches_against")))]
    cw = (CONTENT_WIDTH - 28) / 3
    for i, (label, value) in enumerate(columns):
        x = MARGIN + 14 + i * cw
        page.text(value, x, 493, cw - 10, size=20, bold=True)
        page.text(label, x, 525, cw - 10, size=8.3, lines=2, color="muted")
    page.text(f"Ganados declarados: {_count(outcomes.get('won'))}   ·   Perdidos declarados: {_count(outcomes.get('lost'))}",
              MARGIN + 14, 569, CONTENT_WIDTH - 28, size=8.6, color="muted")
    page.text("LECTURA RESPONSABLE", MARGIN, 620, CONTENT_WIDTH, size=8.5, color="mint", bold=True)
    notes = ["Muestra retrospectiva: no representa necesariamente toda la carrera. Un fragmento no demuestra el resultado final.",
             _stature_text(profile)]
    if other is not None:
        notes.append("Perfil rival recibido: " + _local(other.get("name")) + ". Solo se comparan métricas de alcance compatible.")
    notes += _warning_texts(profile)
    y = 641
    for text in notes[:4]:
        page.text("• " + text, MARGIN, y, CONTENT_WIDTH, size=9, lines=2, color="muted")
        y += 33
    if len(notes) > 4:
        page.text(f"{len(notes) - 4} avisos adicionales: consultar el JSON completo.", MARGIN, 777,
                  CONTENT_WIDTH, size=7, color="warning")


def _metric_pages(page: _Page, profile: Mapping, metrics: list, plan: Mapping,
                  other: Mapping | None):
    candidates: dict[Any, list] = {}
    if other is not None:
        for _, metric in _flatten(other):
            candidates.setdefault(metric.get("key"), []).append(metric)
    page.text("FAMILIA / MÉTRICA", MARGIN + 12, 143, 225, size=7.5, color="muted", bold=True)
    page.text("VALOR · UNIDAD / n", MARGIN + 246, 143, 113, size=7.5, color="muted", bold=True)
    page.text("COMPARACIÓN / INTERVALO", MARGIN + 369, 143, 146, size=7.1, color="muted", bold=True)
    for i, (group, metric) in enumerate(metrics):
        y = 164 + i * 52
        page.rect(MARGIN, y, CONTENT_WIDTH, 47, radius=5)
        label = _local(metric.get("label"), _local(metric.get("key")))
        page.text(_local(group.get("label"), _local(group.get("id"))).upper(), MARGIN + 12, y + 5,
                  207, size=7, color="muted", bold=True)
        page.text(label, MARGIN + 12, y + 17, 207, size=9.4, bold=True)
        detail = _reason_text(metric.get("reason")) if not _finite(metric.get("value")) else ""
        if not detail:
            detail = _local(metric.get("definition"), _STATUSES.get(metric.get("status"), "Definición: n/d"))
        page.text(detail, MARGIN + 12, y + 33, 207, size=7.4, color="muted")
        page.text(_metric_value(metric), MARGIN + 246, y + 8, 111, size=12,
                  color="mint" if _finite(metric.get("value")) else "muted", fit=True)
        status = _STATUSES.get(metric.get("status"), "estado n/d")
        if metric.get("profile_eligible") is False and _finite(metric.get("value")):
            status = "muestra limitada"
        page.text(f"n={_count(metric.get('n'))} · {status}", MARGIN + 246, y + 33, 111, size=7.3, color="muted")
        candidate = _comparison_metric(metric, profile, other, candidates)
        eligible = _reference_eligible(metric, profile)
        compare_value = None
        if candidate is not None:
            compare_value = candidate.get("value")
            text = "Rival: " + _metric_value(candidate)
            meta = f"n rival={_count(candidate.get('n'))}"
        elif eligible:
            compare_value = metric.get("reference_value")
            text = "Ref.: " + ("~ " if _estimated(metric) else "") + _number(compare_value)
            text += " " + _unit(metric.get("unit"))
            meta = f"n ref.={_count(metric.get('reference_n'))}"
            percentile = metric.get("percentile")
            if _finite(percentile) and 0 <= percentile <= 100:
                meta += f" · P{_number(percentile)}"
        else:
            text, meta = "Sin referencia compatible", ""
        interval = _interval_text(metric)
        page.text(text, MARGIN + 369, y + 6, 139, size=7.7, color="secondary" if compare_value is not None else "muted")
        if meta:
            page.text(meta, MARGIN + 369, y + 19, 139, size=7.1, color="muted")
        if interval:
            page.text(interval, MARGIN + 369, y + 33, 139, size=6.9, color="muted")
        elif compare_value is not None and _finite(metric.get("value")):
            value = metric["value"]
            lo, hi = min(value, compare_value), max(value, compare_value)
            pad = max(abs(hi - lo) * .25, abs(hi) * .03, .01)
            lo, hi = lo - pad, hi + pad
            x = MARGIN + 375
            page.line(x, y + 37, x + 120, y + 37, "border", 1)
            a, b = x + 120 * (value - lo) / (hi - lo), x + 120 * (compare_value - lo) / (hi - lo)
            page.line(a, y + 37, b, y + 37, "muted", 1.2)
            page.dot(a, y + 37, "mint", 2.2)
            page.dot(b, y + 37, "secondary", 2.2)
    text = (f"{plan['metrics_shown']} de {plan['metrics_total']} métricas; selección entre familias. Menta: perfil; lila: ref./rival. "
            "~ estimado · n/d no disponible. P = percentil muestral, no probabilidad de victoria. "
            "Escala propia por fila; intervalos recibidos, nunca calculados por el PDF.")
    _note(page, text, 742, 40)


def _activity(page: _Page, profile: Mapping, plan: Mapping):
    actions, bouts = _rows(profile.get("actions")), _rows(profile.get("bouts"))
    action_limit = 6 if bouts else 12
    shown_actions = actions[:action_limit]
    y = 146
    if actions:
        height = 63 + 32 * len(shown_actions)
        page.rect(MARGIN, y, CONTENT_WIDTH, height)
        page.text(f"Acciones · {len(shown_actions)} de {len(actions)} recibidas", MARGIN + 14, y + 13,
                  CONTENT_WIDTH - 28, size=11, bold=True)
        labels = [("A favor", 265, "mint"), ("En contra", 335, "secondary"),
                  ("Desconoc.", 412, "muted"), ("n", 486, "muted")]
        for label, xx, color in labels:
            page.text(label, MARGIN + xx, y + 36, 60 if label != "n" else 18, size=7.4, color=color)
        complete_counts = [sum(a[k] for k in ("for_count", "against_count", "unknown_count")) for a in shown_actions
                           if all(_finite(a.get(k)) and a[k] >= 0 for k in ("for_count", "against_count", "unknown_count"))]
        maximum = max(complete_counts, default=0)
        for i, action in enumerate(shown_actions):
            yy = y + 57 + i * 32
            page.text(_local(action.get("label"), _local(action.get("key"))), MARGIN + 14, yy,
                      235, size=9, bold=True)
            for key, xx in (("for_count", 265), ("against_count", 335), ("unknown_count", 412), ("n", 486)):
                page.text(_count(action.get(key)), MARGIN + xx, yy, 48 if key != "n" else 33, size=9, fit=True)
            if maximum and all(_finite(action.get(k)) and action[k] >= 0 for k in ("for_count", "against_count", "unknown_count")):
                xx = MARGIN + 14
                for key, color in (("for_count", "mint"), ("against_count", "secondary"), ("unknown_count", "muted")):
                    width = 226 * action[key] / maximum
                    if width > 0:
                        page.rect(xx, yy + 17, width, 3, color=color, radius=0)
                    xx += width
        y += height + 19
    if bouts:
        available = 735 - y
        limit = max(1, min(len(bouts), int((available - 41) / 49)))
        page.text(f"Grupos nominales · {limit} de {len(bouts)} recibidos", MARGIN, y, CONTENT_WIDTH,
                  size=11, bold=True)
        y += 27
        for bout in bouts[:limit]:
            page.rect(MARGIN, y, CONTENT_WIDTH, 44, radius=5)
            page.text(_local(bout.get("opponent")), MARGIN + 12, y + 7, 210, size=9.3, bold=True)
            page.text(_format_name(bout.get("format")), MARGIN + 12, y + 24, 210, size=7.7, color="muted")
            start = f"{_count(bout.get('start_for'))}–{_count(bout.get('start_against'))}"
            end = f"{_count(bout.get('end_for'))}–{_count(bout.get('end_against'))}"
            page.text(f"Visible {start} → {end}", MARGIN + 234, y + 7, 171, size=8.5)
            page.text(_result_text(bout), MARGIN + 234, y + 24, 171, size=7.7, color="muted")
            page.text(f"{_count(bout.get('processed_count'))} / {_count(bout.get('clip_count'))}",
                      MARGIN + 417, y + 7, 91, size=9, color="mint")
            page.text("clips procesados", MARGIN + 417, y + 24, 91, size=7.2, color="muted")
            y += 49
    _note(page, "Las barras son recuentos, no tasas de éxito de una táctica. Marcadores visibles no equivalen a aportaciones: "
          "un relevo no declara la victoria del equipo. Listas completas y filtros: JSON de la web.", 741, 41)


def _motion_runs(points: list[Mapping], max_gap: float = .2) -> list[list[Mapping]]:
    """Never bridge unsupported points, unknown segments, cuts or long gaps.

    The 0.2 s ceiling is a conservative drawing rule, not new interpolation.
    All valid isolated samples remain visible as points.
    """
    runs: list[list[Mapping]] = []
    current: list[Mapping] = []
    previous: Mapping | None = None
    for point in points:
        supported = point.get("observed") is True or point.get("supported") is True
        valid = _finite(point.get("t")) and _finite(point.get("value")) and supported
        same = (valid and previous is not None and previous.get("segment") is not None
                and point.get("break_before") is not True
                and point.get("segment") == previous.get("segment") and 0 < point["t"] - previous["t"] <= max_gap)
        if not valid or (current and not same):
            if current:
                runs.append(current)
            current = []
        if valid:
            current.append(point)
        previous = point if valid else None
    if current:
        runs.append(current)
    return runs


def _score_runs(points: list[Mapping], side: str) -> list[list[Mapping]]:
    runs: list[list[Mapping]] = []
    current: list[Mapping] = []
    previous = None
    for point in points:
        valid = ((point.get("known") is True or point.get("score_known") is True)
                 and _finite(point.get("index")) and _finite(point.get(side)))
        connected = (valid and previous is not None and point["index"] == previous["index"] + 1
                     and point.get("known") is True and previous.get("known") is True
                     and point.get("kind") != "gap" and previous.get("kind") != "gap"
                     and point.get("connect_previous") is not False and point.get("break_before") is not True
                     and point.get("segment") == previous.get("segment"))
        if not valid or (current and not connected):
            if current:
                runs.append(current)
            current = []
        if valid:
            current.append(point)
        previous = point if valid else None
    if current:
        runs.append(current)
    return runs


def _series_bounds(ax, points: list[Mapping], xkey: str, valuekeys: tuple[str, ...]):
    xs = [p[xkey] for p in points if _finite(p.get(xkey))]
    ys = [p[key] for p in points for key in valuekeys if _finite(p.get(key))]
    if xs:
        lo, hi = min(xs), max(xs)
        pad = (hi - lo) * .04 or .1
        ax.set_xlim(lo - pad, hi + pad)
    if ys:
        lo, hi = min(ys), max(ys)
        pad = (hi - lo) * .16 or max(abs(lo) * .1, .1)
        ax.set_ylim(lo - pad, hi + pad)
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: _number(float(v))))
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: _number(float(v))))


def _ordinal_axis(ax, points: list[Mapping]):
    indexes = [point["index"] for point in points if _finite(point.get("index"))]
    if not indexes:
        return
    lo, hi = min(indexes), max(indexes)
    ax.set_xlim(lo - .5, hi + .5)
    if lo == hi:
        ax.set_xticks([lo])
    else:
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(6, integer=True, min_n_ticks=1))


def _bout_page(page: _Page, bout: Mapping):
    page.rect(MARGIN, 146, CONTENT_WIDTH, 109)
    names = _local(bout.get("fencer"), "Tirador n/d") + " / " + _local(bout.get("opponent"), "Rival n/d")
    page.text(names, MARGIN + 14, 159, CONTENT_WIDTH - 28, size=16, bold=True, lines=2)
    page.text(_format_name(bout.get("format")), MARGIN + 14, 203, CONTENT_WIDTH - 28, size=10, color="mint")
    complete = "Final acreditado" if bout.get("complete") is True else "Final no acreditado"
    page.text(complete + " · " + _result_text(bout), MARGIN + 14, 225, CONTENT_WIDTH - 28, size=8.6, color="muted")
    page.text("MARCADOR OBSERVADO", MARGIN, 277, CONTENT_WIDTH, size=8.5, color="muted", bold=True)
    points = _rows(bout.get("score_points"))
    ax = page.axes(MARGIN + 40, 305, CONTENT_WIDTH - 47, 165)
    plotted = []
    for side, color in (("for", "mint"), ("against", "secondary")):
        for run in _score_runs(points, side):
            ax.plot([p["index"] for p in run], [p[side] for p in run], "o-", drawstyle="steps-post",
                    color=PALETTE[color], markersize=3.5, linewidth=1.5)
            plotted += run
    if not plotted:
        ax.set_axis_off()
        page.text("n/d · No hay marcadores con continuidad acreditada.", MARGIN + 60, 370,
                  CONTENT_WIDTH - 85, size=10, color="muted", lines=2)
    else:
        _series_bounds(ax, plotted, "index", ("for", "against"))
        _ordinal_axis(ax, plotted)
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5, integer=True, min_n_ticks=1))
        ax.set_xlabel("Índice de evento observado · no es tiempo continuo", fontsize=8, labelpad=7)
    page.text("A favor", MARGIN + 40, 287, 85, size=8, color="mint")
    page.text("En contra", MARGIN + 126, 287, 85, size=8, color="secondary")
    series = _rows(bout.get("series"))[:2]
    if series:
        page.text(f"MEDIDAS POR CLIP · {len(series)} de {len(_rows(bout.get('series')))} series", MARGIN, 524,
                  CONTENT_WIDTH, size=8.5, color="muted", bold=True)
        for i, item in enumerate(series):
            y = 562 + i * 99
            label = _local(item.get("label"), _local(item.get("key")))
            page.text(("~ " if _estimated(item) else "") + label + " · " + _unit(item.get("unit")),
                      MARGIN, y - 18, CONTENT_WIDTH, size=8.5)
            ax = page.axes(MARGIN + 40, y, CONTENT_WIDTH - 47, 63)
            valid = [p for p in _rows(item.get("points")) if _finite(p.get("index")) and _finite(p.get("value"))]
            if valid:
                ax.scatter([p["index"] for p in valid], [p["value"] for p in valid], s=12, color=PALETTE["mint"])
                _series_bounds(ax, valid, "index", ("value",))
                _ordinal_axis(ax, valid)
            else:
                ax.set_axis_off()
                page.text("n/d · Sin medidas disponibles", MARGIN + 60, y + 24, CONTENT_WIDTH - 80, size=9, color="muted")
    else:
        _note(page, "No se recibieron series métricas por clip. Los vídeos siguen siendo fragmentos separados; "
              "no se inventa una cronología de asalto ni un tiempo transcurrido a partir del número de clips.", 536, 91)
    _note(page, "Los huecos cortan el trazado. Los puntos por clip no se unen entre sí. "
          "Formato, final y resultado proceden del JSON, nunca del máximo del marcador.", 744, 38)


def _pose_joints(frame: Mapping, pose: Mapping, side_index: int, side: str) -> dict:
    """Preserve per-joint observation/support and any supplied confidence cutoff."""
    threshold = pose.get("confidence_min", 0)
    if not _finite(threshold) or not 0 <= threshold <= 1:
        return {}
    joint_masks = "joint_observed" in frame or "joint_supported" in frame

    def flag(key: str, joint_index: int) -> bool:
        values = frame.get(key)
        if not isinstance(values, (list, tuple)) or len(values) <= side_index:
            return False
        value = values[side_index]
        if joint_masks:
            return isinstance(value, (list, tuple)) and len(value) > joint_index and value[joint_index] is True
        return value is True

    joints = frame.get(side)
    usable = {}
    if not isinstance(joints, (list, tuple)):
        return usable
    for index, joint in enumerate(joints):
        observed = flag("joint_observed" if joint_masks else "observed", index)
        supported = flag("joint_supported" if joint_masks else "supported", index)
        if (not (observed or supported) or not isinstance(joint, (list, tuple)) or len(joint) < 3
                or not all(_finite(v) for v in joint[:3]) or joint[2] <= 0 or joint[2] < threshold
                or not (0 <= joint[0] <= 1 and 0 <= joint[1] <= 1)):
            continue
        usable[index] = (joint[0], joint[1], observed)
    return usable


def _pose_strip(page: _Page, pose: Mapping, y: float, time_unit: str):
    frames = _rows(pose.get("frames"))
    if not frames:
        page.text("Pose 2D: n/d · No se recibieron fotogramas.", MARGIN + 12, y + 35,
                  CONTENT_WIDTH - 24, size=8.3, color="muted")
        return
    indexes = sorted(set((0, len(frames) // 2, len(frames) - 1)))
    width, height = pose.get("width"), pose.get("height")
    if not (_finite(width) and _finite(height) and width > 0 and height > 0 and pose.get("space") == "image_normalized"):
        page.text("Pose 2D: n/d · Espacio o dimensiones sin declarar.", MARGIN + 12, y + 35,
                  CONTENT_WIDTH - 24, size=8.3, color="muted")
        return
    for column, index in enumerate(indexes):
        frame = frames[index]
        x = MARGIN + 12 + column * (CONTENT_WIDTH - 24) / len(indexes)
        cell_width = (CONTENT_WIDTH - 24) / len(indexes) - 8
        page.text("t = " + _number(frame.get("t")) + " " + time_unit, x, y + 5, cell_width, size=7.3, color="muted")
        scale = min(cell_width / width, 46 / height)
        offset = (cell_width - width * scale) / 2
        visible = False
        for side_index, (side, color) in enumerate((("left", "mint"), ("right", "secondary"))):
            joints = _pose_joints(frame, pose, side_index, side)
            usable = {index: (x + offset + xx * width * scale, y + 23 + yy * height * scale, observed)
                      for index, (xx, yy, observed) in joints.items()}
            visible = visible or bool(usable)
            for link in pose.get("links", []) if isinstance(pose.get("links"), (list, tuple)) else []:
                if isinstance(link, (list, tuple)) and len(link) == 2 and all(isinstance(k, int) for k in link):
                    if link[0] in usable and link[1] in usable:
                        a, b = usable[link[0]], usable[link[1]]
                        page.line(*a[:2], *b[:2], color, .95, dashed=not (a[2] and b[2]))
            for xx, yy, observed in usable.values():
                page.dot(xx, yy, color, 1.25, filled=observed)
        if not visible:
            page.text("n/d · sin soporte", x, y + 39, cell_width, size=7.5, color="muted")


def _selected_motion_series(motion: Mapping) -> list[Mapping]:
    series = _rows(motion.get("series"))
    if len(series) <= 2:
        return series
    # Avoid spending both slots on the same distance curve in two units when
    # the payload also supplies an arm/foot/light series. No values are changed.
    first = series[0]
    key = _local(first.get("key"), "")
    second = next((row for row in series[1:] if not
                   (key.startswith("distance") and _local(row.get("key"), "").startswith("distance"))), series[1])
    return [first, second]


def _event_description(event: Mapping) -> str:
    prefix = "~ " if _estimated(event) else ""
    side = {"L": "izq.", "R": "der."}.get(event.get("side"), "lado n/d")
    kind = event.get("interval_kind")
    kinds = {"observation_bracket_not_statistical_ci": "intervalo observado, no IC",
             "left_censored": "censura izquierda", "right_censored": "censura derecha",
             "interval_censored": "intervalo censurado"}
    description = kinds.get(kind, str(kind)) if isinstance(kind, str) else ""
    return prefix + side + " · " + (description + " · " if description else "") + _local(event.get("label"), _local(event.get("key")))


def _motion_page(page: _Page, motion: Mapping):
    page.rect(MARGIN, 146, CONTENT_WIDTH, 70)
    page.text(_local(motion.get("clip_id")), MARGIN + 13, 158, CONTENT_WIDTH - 26, size=12, bold=True)
    origin = {"touch": "tocado declarado", "clip": "inicio del clip", "window_start": "inicio de ventana",
              "source": "tiempo de la fuente"}.get(motion.get("time_origin"), "n/d")
    page.text(f"Origen: {origin} · FPS serie: {_number(motion.get('fps'))} · FPS fuente: {_number(motion.get('source_fps'))}",
              MARGIN + 13, 184, CONTENT_WIDTH - 26, size=8.5, color="muted")
    provenance = _map(motion.get("provenance"))
    count_fields = ("source_frame_count", "prepared_frame_count", "returned_frame_count")
    if any(key in provenance for key in count_fields):
        counts = " / ".join(_count(provenance.get(key)) for key in count_fields)
        page.text("Fotogramas fuente / preparados / recibidos: " + counts,
                  MARGIN + 13, 201, CONTENT_WIDTH - 26, size=7.2, color="muted")
    series = _selected_motion_series(motion)
    for i, item in enumerate(series):
        y = 254 + i * 153
        prefix = "~ " if _estimated(item) else ""
        page.text(prefix + _local(item.get("label"), _local(item.get("key"))) + " · " + _unit(item.get("unit")),
                  MARGIN, y - 25, CONTENT_WIDTH, size=10, bold=True)
        ax = page.axes(MARGIN + 42, y, CONTENT_WIDTH - 49, 92)
        points = _rows(item.get("points"))
        runs = _motion_runs(points)
        for run in runs:
            # Only observed-to-observed edges are solid; interpolation stays dashed.
            for left, right in zip(run, run[1:]):
                observed = left.get("observed") is True and right.get("observed") is True
                ax.plot([left["t"], right["t"]], [left["value"], right["value"]],
                        color=PALETTE["mint"], linewidth=1.3, linestyle="-" if observed else "--",
                        drawstyle="steps-post" if item.get("unit") == "binary" else "default")
            obs = [p for p in run if p.get("observed") is True]
            sup = [p for p in run if p.get("observed") is not True]
            if obs:
                ax.scatter([p["t"] for p in obs], [p["value"] for p in obs], s=10, color=PALETTE["mint"])
            if sup:
                ax.scatter([p["t"] for p in sup], [p["value"] for p in sup], s=11,
                           edgecolors=PALETTE["mint"], facecolors="none", linewidths=.75)
        if runs:
            _series_bounds(ax, [p for run in runs for p in run], "t", ("value",))
            if item.get("unit") == "binary":
                ax.set_yticks([0, 1])
        else:
            ax.set_axis_off()
            page.text("n/d · Sin puntos observados ni con soporte.", MARGIN + 62, y + 37,
                      CONTENT_WIDTH - 83, size=9, color="muted", lines=2)
        caption = "Tiempo (" + _local(motion.get("time_unit")) + ") · sólido observado / discontinuo con soporte"
        source_counts = _map(item.get("provenance"))
        if any(key in source_counts for key in ("n_observed", "n_supported", "n_total")):
            caption = (f"Tiempo ({_local(motion.get('time_unit'))}) · Fuente obs./soporte/total: "
                       f"{_count(source_counts.get('n_observed'))} / {_count(source_counts.get('n_supported'))} / "
                       f"{_count(source_counts.get('n_total'))} · Sólido observado; discontinuo con soporte")
        page.text(caption, MARGIN + 42, y + 117, CONTENT_WIDTH - 49, size=7.5, color="muted", fit=True)
    if not series:
        _note(page, "No se recibieron series de movimiento. No se crean distancias, extensiones o velocidades a cero "
              "para llenar la página.", 248, 72)
    events = _rows(motion.get("events"))
    page.rect(MARGIN, 558, CONTENT_WIDTH, 76)
    page.text(f"Momentos declarados · {min(3, len(events))} de {len(events)}", MARGIN + 12, 568,
              CONTENT_WIDTH - 24, size=8.7, bold=True)
    for i, event in enumerate(events[:3]):
        page.text(_event_description(event), MARGIN + 12, 586 + i * 14, 330, size=7.8, color="muted")
        page.text(_number(event.get("start")) + " a " + _number(event.get("end")) + " " + _local(motion.get("time_unit")),
                  MARGIN + 354, 586 + i * 14, 153, size=8.3)
    if not events:
        page.text("n/d · Sin momentos recibidos.", MARGIN + 12, 593, CONTENT_WIDTH - 24, size=8, color="muted")
    page.rect(MARGIN, 643, CONTENT_WIDTH, 87)
    _pose_strip(page, _map(motion.get("pose")), 646, _local(motion.get("time_unit")))
    page.text("Pose 2D · menta: izq.; lila: der. · hueco/discontinuo: con soporte; sólido: observado. No 3D.", MARGIN + 12,
              722, CONTENT_WIDTH - 24, size=6.7, color="muted")
    _note(page, f"Series mostradas: {len(series)}/{len(_rows(motion.get('series')))}. "
          "No se unen segmentos ni huecos sin soporte. Solapamiento temporal no demuestra simultaneidad arbitral. "
          "Las magnitudes de pose siguen siendo estimaciones.", 743, 39)


def _source_card(page: _Page, label: str, payload: Mapping, x: float, y: float, width: float):
    page.rect(x, y, width, 133)
    page.text(label, x + 12, y + 11, width - 24, size=10, bold=True, color="mint")
    page.text("Esquema: " + _local(payload.get("schema")), x + 12, y + 31, width - 24, size=7.2, color="muted")
    id_key = "clip_id" if "clip_id" in payload else "bout_id" if "bout_id" in payload else "name"
    page.text("ID: " + _local(payload.get(id_key)), x + 12, y + 44, width - 24, size=7.2, color="muted")
    details = {key: payload[key] for key in ("provenance", "parameters", "sources") if key in payload}
    text = _json_text(details) if details else "Procedencia y parámetros: n/d"
    page.text(text, x + 12, y + 61, width - 24, size=7.7, lines=5, color="muted")
    page.text("SHA-256 canónico: " + _fingerprint(payload)[:16] + "…", x + 12, y + 115,
              width - 24, size=6.7, color="muted")


def _sources(page: _Page, profile: Mapping, motion: Mapping | None, bout: Mapping | None,
             other: Mapping | None, plan: Mapping):
    payloads = [("Perfil", profile)]
    payloads += [(label, data) for label, data in (("Movimiento seleccionado", motion), ("Asalto seleccionado", bout),
                                                  ("Perfil rival", other)) if data is not None]
    width = (CONTENT_WIDTH - 12) / 2 if len(payloads) > 1 else CONTENT_WIDTH
    for i, (label, payload) in enumerate(payloads):
        x = MARGIN + (i % 2) * (width + 12) if len(payloads) > 1 else MARGIN
        y = 146 + (i // 2) * 144
        _source_card(page, label, payload, x, y, width)
    y = 447 if len(payloads) > 2 else 306
    page.rect(MARGIN, y, CONTENT_WIDTH, 103)
    page.text("Filtros recibidos · valores del JSON", MARGIN + 13, y + 12, CONTENT_WIDTH - 26, size=10, bold=True)
    filters = profile.get("filters")
    if isinstance(filters, Mapping) and filters:
        items = list(filters.items())
        for row, (key, value) in enumerate(items[:4]):
            page.text(_json_text({key: value}), MARGIN + 13, y + 34 + row * 14,
                      CONTENT_WIDTH - 26, size=8.5, color="muted")
        if len(items) > 4:
            page.text(f"+ {len(items) - 4} campos en el JSON completo.", MARGIN + 13, y + 91,
                      CONTENT_WIDTH - 26, size=6.7, color="warning")
    else:
        text = _json_text(filters) if "filters" in profile else "n/d"
        page.text(text, MARGIN + 13, y + 34, CONTENT_WIDTH - 26, size=8.5, lines=4, color="muted")
    y += 123
    page.text("CLAVES DE INTERPRETACIÓN", MARGIN, y, CONTENT_WIDTH, size=8.5, bold=True, color="mint")
    bullets = [
        "n/d = no disponible; ~ = estimado. Un cero real se conserva. Las cifras se redondean solo para lectura; el JSON conserva su precisión.",
        "Cada n pertenece a su métrica. Clips, grupos nominales y resultados finales tienen denominadores distintos.",
        "P = percentil descriptivo de una referencia compatible, no probabilidad de victoria. Los intervalos conservan el tipo declarado; no se inventan IC.",
        "Metros por pose no implican calibración independiente. No se mezclan relevos, equipos, individuales o alcances desconocidos.",
        "No se usan rankings actuales como históricos ni se infieren consejos causales. La fecha de generación no amplía el período de los datos.",
    ]
    for text in bullets:
        y += 27
        page.text("• " + text, MARGIN, y, CONTENT_WIDTH, size=8.2, lines=2, color="muted")
    _note(page, f"Contenido recibido: {plan['metrics_total']} métricas, {plan['actions_total']} acciones, {plan['bouts_total']} grupos. "
          f"Métricas mostradas: {plan['metrics_shown']}. (…) indica texto abreviado. JSON completo en la web; "
          "los campos sensibles se omiten de este apéndice.", 744, 38)


def _write_pdf(path: Path, data: bytes, overwrite: bool) -> Path:
    if path.is_symlink():
        raise ValueError("No se escribe un PDF sobre un enlace simbólico.")
    if not overwrite:
        with path.open("xb") as stream:
            stream.write(data)
        return path
    if path.exists() and not path.is_file():
        raise ValueError("La salida PDF debe ser un archivo regular.")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".fencingly-analysis-", suffix=".pdf", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        if path.is_symlink():
            raise ValueError("No se reemplaza un enlace simbólico.")
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return path


def build_analysis_pdf(profile_payload: Mapping, out_pdf: str | os.PathLike,
                       motion_payload: Mapping | None = None, bout_payload: Mapping | None = None,
                       matchup_payload: Mapping | None = None, *, language: str = "es",
                       overwrite: bool = False) -> Path:
    """Render the same web JSON as a 2--6 page, dark, vector/text PDF.

    Spanish is the only currently implemented language; unsupported languages
    raise ValueError rather than silently produce a partially translated file.
    ``overwrite=False`` is deliberately the default, including for route callers.
    The renderer makes no network calls and writes no CSV, PNG or JSON sidecars.
    """
    if language != "es":
        raise ValueError("Este renderer implementa PDF en español (language='es').")
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite debe ser un booleano explícito.")
    profile = _validate(profile_payload, "fencingly.analysis.v1", "profile_payload")
    motion = _validate(motion_payload, "fencingly.motion.v1", "motion_payload") if motion_payload is not None else None
    bout = _validate(bout_payload, "fencingly.bout.v1", "bout_payload") if bout_payload is not None else None
    other = _validate(matchup_payload, "fencingly.analysis.v1", "matchup_payload") if matchup_payload is not None else None
    path = Path(out_pdf)
    if path.suffix.lower() != ".pdf":
        raise ValueError("out_pdf debe terminar en .pdf.")
    if not path.parent.is_dir():
        raise FileNotFoundError("El directorio de salida debe existir y pertenecer al llamador.")
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("La salida PDF debe ser un archivo regular, no un enlace ni directorio.")
    if path.exists() and not overwrite:
        raise FileExistsError(f"El PDF ya existe: {path.name}. Use una ruta propia nueva.")
    # Verified bundled font: no assumption about Windows or network font access.
    findfont(FONT_FAMILY, fallback_to_default=False)
    plan = _plan(profile, motion, bout)
    buffer = BytesIO()
    titles = {
        "overview": ("Resumen del perfil", "Datos recibidos, cobertura y límites de interpretación."),
        "metrics": ("Métricas de la muestra", "Mismos valores y unidades que el JSON web · no se recalculan estadísticas."),
        "activity": ("Acciones y asaltos", "Recuentos retrospectivos; solo se presentan resultados acreditados en la fuente."),
        "bout": ("Asalto seleccionado", "Marcador por evento observado y medidas por clip; sin unir vídeos en un tiempo ficticio."),
        "motion": ("Movimiento seleccionado", "Señal observada y estimación con soporte, conservando cortes y desconocidos."),
        "sources": ("Fuentes y límites", "Procedencia recibida, parámetros y filtros; sin completar metadatos ausentes."),
    }
    with _RENDER_LOCK, mpl.rc_context({"font.family": FONT_FAMILY, "pdf.fonttype": 42,
                                      "pdf.compression": 6, "text.usetex": False,
                                      "text.parse_math": False, "savefig.bbox": None}):
        with PdfPages(buffer, metadata={"Title": "Fencingly · análisis del perfil", "Author": "Fencingly",
                                       "Subject": "Mismo JSON web; observaciones retrospectivas",
                                       "Creator": RENDERER_VERSION, "Keywords": PALETTE_VERSION,
                                       "CreationDate": None, "ModDate": None}) as pdf:
            for index, (kind, content) in enumerate(plan["pages"], 1):
                title, subtitle = titles[kind]
                page = _Page(title, subtitle, profile.get("name"), index, len(plan["pages"]))
                try:
                    if kind == "overview":
                        _overview(page, profile, plan, other)
                    elif kind == "metrics":
                        _metric_pages(page, profile, content, plan, other)
                    elif kind == "activity":
                        _activity(page, profile, plan)
                    elif kind == "bout":
                        _bout_page(page, bout)
                    elif kind == "motion":
                        _motion_page(page, motion)
                    else:
                        _sources(page, profile, motion, bout, other, plan)
                    page.validate_layout()
                    pdf.savefig(page.fig, facecolor=PALETTE["background"], edgecolor=PALETTE["background"], transparent=False)
                finally:
                    page.fig.clear()
    return _write_pdf(path, buffer.getvalue(), overwrite)
