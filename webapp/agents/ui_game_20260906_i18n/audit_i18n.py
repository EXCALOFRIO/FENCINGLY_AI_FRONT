from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "webapp_react" / "frontend" / "src"
CATALOG = SRC / "lib" / "i18n"
BACKEND = ROOT / "fencingly_v2" / "analysis_payloads.py"
CALL = re.compile(r"\b(t|tr)\s*\(\s*")
SPACE = re.compile(r"\s*")
SPANISH_UI = re.compile(r"\b(?:ajustes|buscar|tiradores?|tocados?|cargando|reintentar|fotogramas?|archivo|archivos|izquierda|derecha|desconocido|desconocida|subiendo|guardado|muestra\s+insuficiente|sin\s+(?:modelo|soporte|datos))\b", re.IGNORECASE)
NEUTRAL_WORDS = set("FENCINGLY FIE API JSON CSV PDF PNG ZIP CPU GPU NPZ MP4 MOV M4V WebM FPS SHA 2D 3D GET POST URL UTC ID L R A B X Y n t m s ms px deg min cm mm kg Hz B KiB MiB GiB English Español Italiano vs VS".split())


def literal(source, start):
    start = SPACE.match(source, start).end()
    if start >= len(source) or source[start] not in "'\"`":
        return None
    quote = source[start]
    end = start + 1
    value = []
    while end < len(source):
        ch = source[end]
        if ch == quote:
            return "".join(value), end + 1
        if ch == "\\":
            end += 1
            if end >= len(source):
                return None
            escaped = source[end]
            if escaped == "u" and re.fullmatch(r"[0-9a-fA-F]{4}", source[end + 1:end + 5]):
                value.append(chr(int(source[end + 1:end + 5], 16)))
                end += 5
                continue
            if escaped == "x" and re.fullmatch(r"[0-9a-fA-F]{2}", source[end + 1:end + 3]):
                value.append(chr(int(source[end + 1:end + 3], 16)))
                end += 3
                continue
            value.append({"n": "\n", "r": "\r", "t": "\t", "0": "\0"}.get(escaped, escaped))
        else:
            value.append(ch)
        end += 1
    return None


def sequence(source, start, minimum=2):
    values = []
    pos = start
    while len(values) < 4:
        item = literal(source, pos)
        if item is None:
            break
        value, pos = item
        values.append(value)
        pos = SPACE.match(source, pos).end()
        if pos >= len(source) or source[pos] != ",":
            break
        pos += 1
    return (values, pos) if len(values) >= minimum else None


def entry(path, source, position, values, kind="call"):
    return {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "line": source.count("\n", 0, position) + 1,
            "en": values[0], "es": values[1], "it": values[2] if len(values) > 2 else None, "kind": kind}


def frontend_entries():
    result = []
    for path in sorted(SRC.rglob("*")):
        if path.suffix not in (".ts", ".tsx") or CATALOG in path.parents:
            continue
        source = path.read_text(encoding="utf-8")
        for match in CALL.finditer(source):
            found = sequence(source, match.end())
            if found:
                result.append(entry(path, source, match.start(), found[0]))
        if path.name != "i18n.ts":
            for match in re.finditer(r"\ben\s*:\s*", source):
                en = literal(source, match.end())
                if en is None:
                    continue
                separator = re.match(r"\s*,\s*es\s*:\s*", source[en[1]:])
                if separator is None:
                    continue
                es = literal(source, en[1] + separator.end())
                if es is None:
                    continue
                values = [en[0], es[0]]
                it_separator = re.match(r"\s*,\s*it\s*:\s*", source[es[1]:])
                if it_separator:
                    it = literal(source, es[1] + it_separator.end())
                    if it:
                        values.append(it[0])
                result.append(entry(path, source, match.start(), values, "object"))
        if path.name == "fie.ts":
            for match in re.finditer(r"\[\s*(?=['\"`])", source):
                found = sequence(source, match.end())
                if found and source[SPACE.match(source, found[1]).end():].startswith("]"):
                    result.append(entry(path, source, match.start(), found[0], "table"))
        if path.name in ("Layout.tsx", "Fencer.tsx"):
            for match in re.finditer(r"\[\s*(?=['\"`])", source):
                found = sequence(source, match.end(), 3)
                if found and len(found[0]) >= 3 and (found[0][0].startswith("/") or found[0][0] in ("overview", "video", "official", "clips", "history", "style", "similar", "profile", "analysis", "bouts", "summary")):
                    result.append(entry(path, source, match.start(), found[0][1:], "navigation"))
    return result


def pytext(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        text = []
        for part in node.values:
            if isinstance(part, ast.Constant):
                text.append(part.value)
            elif isinstance(part, ast.FormattedValue):
                name = {"len(processed)": "count", "quarantined": "count", "profile_minimum": "minimum", "side": "side"}.get(ast.unparse(part.value), ast.unparse(part.value))
                text.append("{" + name + "}")
        return "".join(text)
    return None


def backend_entries():
    result = []
    for path in (BACKEND, ROOT / "webapp_react" / "analysis_service.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            pairs = []
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                indices = {"localized": [(0, 1)], "_warning": [(1, 2)], "_spec": [(5, 6), (7, 8)]}.get(node.func.id, [])
                pairs = [(pytext(node.args[a]), pytext(node.args[b])) for a, b in indices if len(node.args) > b]
            elif isinstance(node, ast.Dict):
                values = {k.value: v for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant) and isinstance(k.value, str)}
                if "en" in values and "es" in values:
                    pairs = [(pytext(values["en"]), pytext(values["es"]))]
            for en, es in pairs:
                if en is not None and es is not None:
                    result.append({"path": str(path.relative_to(ROOT)).replace("\\", "/"), "line": node.lineno, "en": en, "es": es, "it": None, "kind": "backend"})
    return sorted(result, key=lambda item: (item["path"], item["line"], item["en"]))


def catalog_entries():
    result = []
    for path in sorted(CATALOG.glob("*.ts")):
        if path.name == "countries.ts":
            continue
        source = path.read_text(encoding="utf-8")
        for match in re.finditer(r"\[\s*(?=['\"`])", source):
            found = sequence(source, match.end(), 2)
            if found and len(found[0]) in (2, 3) and source[SPACE.match(source, found[1]).end():].startswith("]"):
                values = found[0] if len(found[0]) == 3 else [found[0][0], "", found[0][1]]
                result.append(entry(path, source, match.start(), values, "catalog"))
    return result


def unique(entries):
    result = {}
    for item in entries:
        result.setdefault((item["en"], item["es"]), item)
    return list(result.values())


def unwrapped_entries():
    result = []
    for path in sorted(SRC.rglob("*.tsx")):
        source = path.read_text(encoding="utf-8")
        clean = re.sub(r"/\*.*?\*/", lambda match: "".join("\n" if ch == "\n" else " " for ch in match.group()), source, flags=re.DOTALL)
        candidates = []
        for match in re.finditer(r">([^<>{}\r\n]+)<(?=[A-Za-z/])", clean):
            text = match.group(1).strip()
            if clean[max(0, match.start() - 1):match.start()] == "=" or re.search(r"===|&&|\?\.|\|\||\$|[;\[\]]|^[:=]|\breturn\b", text):
                continue
            candidates.append((match.start(1), text, "JSX text"))
        for match in re.finditer(r"\b(aria-label|placeholder|title|alt)\s*=\s*", clean):
            value = literal(clean, match.end())
            if value:
                candidates.append((match.start(), value[0], match.group(1)))
        for position, text, kind in candidates:
            words = re.findall(r"[^\W_]+", re.sub(r"\$\{[^}]*\}", "", text), re.UNICODE)
            if not words or all(word.isdecimal() or word in NEUTRAL_WORDS for word in words):
                continue
            result.append(entry(path, source, position, [text, ""], kind))
    return result


def check(entries, catalogs):
    errors = []
    for item in entries + catalogs:
        if SPANISH_UI.search(item["en"]):
            errors.append((item, "Spanish literal in an English UI/catalog field"))
    mapped = {}
    english = {}
    for item in catalogs:
        pair = (item["en"], item["es"])
        if not item["it"]:
            errors.append((item, "empty Italian translation"))
        if pair in mapped and mapped[pair]["it"] != item["it"]:
            errors.append((item, "conflicting translation for the same EN/ES pair"))
        mapped[pair] = item
        english.setdefault(item["en"], set()).add(item["it"])
        slots = lambda text: set(re.findall(r"\{([a-zA-Z][a-zA-Z0-9_]*)\}", text))
        if slots(item["en"]) != slots(item["it"]):
            errors.append((item, "template placeholders differ"))
    for item in entries:
        if item["it"]:
            continue
        pair = (item["en"], item["es"])
        if pair not in mapped and len(english.get(item["en"], set())) != 1:
            errors.append((item, "missing Italian catalog key"))
    return errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", choices=["frontend", "backend", "all", "missing", "unwrapped"])
    parser.add_argument("--path", default="")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    frontend = frontend_entries()
    backend = backend_entries()
    catalogs = catalog_entries()
    errors = check(frontend + backend, catalogs)
    if args.inventory:
        entries = frontend if args.inventory == "frontend" else backend if args.inventory == "backend" else frontend + backend if args.inventory == "all" else unwrapped_entries() if args.inventory == "unwrapped" else [item for item, error in errors if error == "missing Italian catalog key"]
        entries = unique(frontend) + unique(backend) if args.inventory == "all" else unique(entries)
        entries = [item for item in entries if args.path.lower() in item["path"].lower()]
        selected = entries[args.offset:args.offset + args.limit]
        if args.json:
            print(json.dumps(selected, ensure_ascii=False, indent=2))
        else:
            for index, item in enumerate(selected, args.offset):
                print(f"{index + 1}. {item['path']}:{item['line']}\n{json.dumps([item['en'], item['es'], item['it']], ensure_ascii=False)}")
        print(f"Inventory: {len(entries)} unique pairs; showing {len(selected)}", file=sys.stderr)
        return 0
    for item, error in errors:
        print(f"{item['path']}:{item['line']}: {error}: {item['en']}")
    print(f"Frontend: {len(frontend)} uses / {len(unique(frontend))} pairs; backend: {len(backend)} definitions / {len(unique(backend))} pairs; catalog: {len(catalogs)} entries; errors: {len(errors)}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
