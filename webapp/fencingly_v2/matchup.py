"""matchup.py -- `preview(name_a, name_b)`: cara a cara directo + rendimiento cruzado por TIPO de rival (tipologia), mano,
altura, tipo de competicion / formato, forma reciente y 5 'claves del duelo' en espanol.

    from matchup import preview, preview_markdown
    p = preview("Alice Volpi", "Lee Kiefer")           # dict serializable
    print(preview_markdown(p))

Fuentes: manifest (fencer_stats.fencer_bouts), tipologia (typology.Typology.load()), FIE (fie_attributes.csv: mano/altura),
tournaments.static_table() (comp_type). La RONDA (tabla de 64/32/...) no existe en el manifiesto: se usa el formato
(poule a 5 / directa a 15 / relevo) como aproximacion y se indica.
"""
from __future__ import annotations
import json, math, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("FENCINGLY_WORK", "work"))
from . import fencer_stats as FS  # noqa: E402
from . import tournaments as TN  # noqa: E402
from .typology import Typology, load_fie_attributes, GENDER_ES  # noqa: E402

_T: Typology | None = None
_MAN: pd.DataFrame | None = None


def get_typology(man: pd.DataFrame | None = None) -> Typology:
    global _T
    from .evidence_metrics import frame_signature
    man = get_man() if man is None else man
    signature = frame_signature(man)
    if _T is None or getattr(_T, "data_signature", None) != signature:
        try:
            _T = Typology.load(expected_signature=signature)
        except Exception:  # noqa: BLE001
            _T = Typology.build(man, use_umap=False, save=False)
    return _T


def get_man() -> pd.DataFrame:
    global _MAN
    if _MAN is None:
        _MAN = FS.load_manifest(WORK / "manifest_foil.csv")
    return _MAN


def _rate(n, d):
    return float(n) / float(d) if d else float("nan")


def _pct(x, nd=0):
    return "n/d" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{nd}f}%"


def _rec(g: pd.DataFrame) -> dict:
    """Registro (asaltos, G, P, tocados F/C, % tocados) de un subconjunto de filas asalto x tirador."""
    dec = g[g.result.isin(("G", "P"))]
    usable = g[g.touches_for.notna() & g.touches_against.notna()]
    return dict(bouts=int(len(g)), decided=int(len(dec)), unresolved=int(len(g) - len(dec)),
                won=int(g.won.sum()), lost=int(g.lost.sum()), bout_win_pct=_rate(g.won.sum(), len(dec)),
                touches_for=int(usable.touches_for.sum()), touches_against=int(usable.touches_against.sum()),
                touch_win_pct=_rate(usable.touches_for.sum(), usable.n_touches.sum()),
                observed_segments=len(usable), format_counts=g["format"].value_counts().to_dict() if "format" in g else {},
                evidence_kind="retrospective_observations")


def _split(fb: pd.DataFrame, col: str, order=None) -> dict:
    out = {}
    for k, g in fb.groupby(col, dropna=False):
        key = "desconocido" if (isinstance(k, float) and math.isnan(k)) or k is None else str(k)
        out[key] = _rec(g)
    if order:
        out = {k: out[k] for k in order if k in out} | {k: v for k, v in out.items() if k not in order}
    return out


def _last_years(fb: pd.DataFrame, n: int = 2) -> pd.DataFrame:
    yrs = sorted(fb.year.dropna().unique())
    return fb[fb.year >= yrs[-1] - (n - 1)] if yrs else fb.iloc[0:0]


def _fencer_context(fb_all: pd.DataFrame, name: str, T: Typology, fie: pd.DataFrame, ctypes: dict) -> dict:
    fb = fb_all[fb_all.fencer == name].copy()
    # atributos de los rivales
    fb["opp_hand"] = fb.opponent.map(fie["hand"]) if "hand" in fie.columns else None
    fb["opp_height"] = pd.to_numeric(fb.opponent.map(fie["height"]), errors="coerce") if "height" in fie.columns else np.nan
    fb["opp_cluster"] = fb.opponent.map(T.table["cluster"]) if T is not None else np.nan
    fb["opp_cluster_name"] = fb.opponent.map(T.table["cluster_name"]) if T is not None else None
    fb["comp_type"] = fb.tournament_id.map(ctypes).fillna("other")
    try:
        ft = T.fencer_type(name)
    except KeyError:
        ft = None
    me_h = float(fie.loc[name, "height"]) if (name in fie.index and pd.notna(fie.loc[name, "height"])) else None
    me_hand = fie.loc[name, "hand"] if (name in fie.index and isinstance(fie.loc[name, "hand"], str)) else None
    me_age = int(fie.loc[name, "age"]) if (name in fie.index and pd.notna(fie.loc[name, "age"])) else None
    me_country = fie.loc[name, "country"] if (name in fie.index and isinstance(fie.loc[name, "country"], str)) else None
    if me_h is not None:
        fb["opp_taller"] = np.where(fb.opp_height.isna(), None, np.where(fb.opp_height > me_h + 2, "mas alto", np.where(fb.opp_height < me_h - 2, "mas bajo", "similar")))
    else:
        fb["opp_taller"] = None
    vs_hand = _split(fb, "opp_hand", ["R", "L"])
    vs_hand = {{"R": "vs diestros", "L": "vs zurdos"}.get(k, "vs mano desconocida"): v for k, v in vs_hand.items()}
    vs_height = {("vs rival " + k if k != "desconocido" else "vs altura desconocida"): v for k, v in _split(fb[fb.opp_taller.notna()] if me_h else fb.iloc[0:0], "opp_taller").items()}
    vs_type = {}
    if T is not None:
        for c, g in fb[fb.opp_cluster.notna()].groupby("opp_cluster"):
            vs_type[int(c)] = dict(type_name=g.opp_cluster_name.iloc[0], **_rec(g))
    recent = _last_years(fb, 2)
    yrs = sorted(fb.year.dropna().unique())
    return dict(name=name, type=ft, hand=me_hand, height=me_h, age=me_age, country=me_country, overall=_rec(fb),
                by_comp_type={TN.COMP_TYPE_ES.get(k, k): v for k, v in _split(fb, "comp_type").items()},
                by_format=_split(fb, "format", ["a15", "a5", "relevo"]), vs_hand=vs_hand, vs_height=vs_height, vs_type=vs_type,
                recent=dict(years=[int(y) for y in yrs[-2:]], **_rec(recent)), by_year={int(k): v for k, v in _split(fb[fb.year.notna()], "year").items()},
                summary={k: T.table.loc[name, k] for k in ("touch_win_pct", "press_share", "lift_after_concede", "lift_after_score", "comeback_rate", "collapse_rate", "start_share", "close_share", "first_scorer_pct", "streak_own_mean", "streak_opp_mean") if T is not None and name in T.table.index},
                _fb=fb)


def preview(name_a: str, name_b: str, man: pd.DataFrame | None = None, T: Typology | None = None) -> dict:
    t0 = time.time()
    man = get_man() if man is None else man
    T = get_typology(man) if T is None else T
    fie = load_fie_attributes()
    a, b = FS.resolve_name(man, name_a), FS.resolve_name(man, name_b)
    fb_all = FS.fencer_bouts(man)
    ctypes = TN.static_table().set_index("tournament_id")["comp_type"].to_dict()
    A, B = (_fencer_context(fb_all, n, T, fie, ctypes) for n in (a, b))
    # ---- cara a cara directo
    h = A["_fb"][A["_fb"].opponent == b].sort_values(["year", "tournament_id"])
    h2h = dict(bouts=int(len(h)), n_decided=int(h.result.isin(("G", "P")).sum()), won_a=int(h.won.sum()), won_b=int(h.lost.sum()), touches_a=int(h.touches_for.sum()), touches_b=int(h.touches_against.sum()),
               touch_pct_a=_rate(h.touches_for.sum(), h.n_touches.sum()),
               bouts_list=[dict(bout_id=r.bout_id, tournament=r.tournament_id, year=None if pd.isna(r.year) else int(r.year), score=r.score, result=r.result, format=r.format,
                                complete=bool(r.complete), comeback_a=bool(r.comeback), comeback_b=bool(r.collapse) and r.result == "P", max_deficit_overcome_a=int(r.max_deficit_overcome) if pd.notna(r.max_deficit_overcome) else None, max_lead_lost_a=int(r.max_lead_lost) if pd.notna(r.max_lead_lost) else None)
                           for r in h.itertuples()],
               last=None, comebacks_a=int(h.comeback.sum()), comebacks_b=int(((h.result == "P") & (h.max_lead_lost >= 3)).sum()))
    if len(h):
        r = h.iloc[-1]
        h2h["last"] = dict(tournament=r.tournament_id, year=None if pd.isna(r.year) else int(r.year), score=r.score, winner=a if r.result == "G" else (b if r.result == "P" else None))
    # ---- rendimiento cruzado por tipo
    def vs_type_of(X, Y):
        if not Y["type"]:
            return None
        rec = dict(X["vs_type"].get(Y["type"]["cluster"]) or {"bouts": 0})
        rec.update(type_id=Y["type"]["cluster"], type_name=Y["type"]["cluster_name"])
        return rec
    a_vs_type_b, b_vs_type_a = vs_type_of(A, B), vs_type_of(B, A)
    def vs_hand_of(X, Y):
        if not Y["hand"]:
            return None
        return X["vs_hand"].get({"R": "vs diestros", "L": "vs zurdos"}[Y["hand"]])
    def vs_height_of(X, Y):
        if X["height"] is None or Y["height"] is None:
            return None
        rel = "mas alto" if Y["height"] > X["height"] + 2 else ("mas bajo" if Y["height"] < X["height"] - 2 else "similar")
        return dict(relation=rel, **(X["vs_height"].get("vs rival " + rel) or dict(bouts=0)))
    out = dict(a=a, b=b, gender=(A["type"] or {}).get("gender") or (B["type"] or {}).get("gender"), h2h=h2h,
               a_vs_type_b=a_vs_type_b, b_vs_type_a=b_vs_type_a,
               a_vs_hand_b=vs_hand_of(A, B), b_vs_hand_a=vs_hand_of(B, A), a_vs_height_b=vs_height_of(A, B), b_vs_height_a=vs_height_of(B, A),
               A={k: v for k, v in A.items() if k != "_fb"}, B={k: v for k, v in B.items() if k != "_fb"},
               round_note="Formato y ronda se informan solo cuando constan; no se deduce uno del otro. Comparación retrospectiva, no pronóstico.",
               generated_at=time.strftime("%Y-%m-%d %H:%M"))
    out["keys"] = duel_keys(out)
    out["elapsed_s"] = round(time.time() - t0, 2)
    return out


# ------------------------------------------------------------------------------------------------------ claves del duelo
def _first(s: str) -> str:
    return s.split()[-1]


def duel_keys(p: dict, n: int = 5) -> list[str]:
    a, b, A, B = p["a"], p["b"], p["A"], p["B"]
    sa, sb = _first(a), _first(b)
    cands: list[tuple[float, str]] = []
    h = p["h2h"]
    if h["bouts"]:
        last = h["last"]
        bal = f"{h['won_a']}-{h['won_b']} para {sa}" if (h["won_a"] or h["won_b"]) else "sin asaltos decididos"
        s = f"Cara a cara: {h['bouts']} asalto(s), {bal} ({h['touches_a']}-{h['touches_b']} en tocados, {_pct(h['touch_pct_a'])} para {sa})."
        if last:
            s += f" Ultimo: {last['tournament']} {last['score']}" + (f", gano {_first(last['winner'])}." if last["winner"] else " (sin decidir).")
        if h["comebacks_a"] or h["comebacks_b"]:
            s += f" Remontadas entre ellos: {sa} {h['comebacks_a']}, {sb} {h['comebacks_b']}."
        cands.append((10, s))
    else:
        cands.append((3, f"Sin precedentes directos en los datos: {sa} y {sb} no se han cruzado en los asaltos disponibles."))
    # tipo
    for X, Y, vs, sx, sy in ((A, B, p["a_vs_type_b"], sa, sb), (B, A, p["b_vs_type_a"], sb, sa)):
        if vs and vs.get("bouts") and pd.notna(vs.get("touch_win_pct")) and pd.notna(X["overall"].get("touch_win_pct")):
            base = X["overall"]["touch_win_pct"]; d = vs["touch_win_pct"] - base
            tone = "mejor" if d > 0.02 else ("peor" if d < -0.02 else "igual")
            cands.append((8 + abs(d) * 20, f"{sx} rinde {tone} contra rivales del tipo de {sy} ('{vs['type_name']}'): {_pct(vs['touch_win_pct'])} de tocados en {vs['bouts']} asaltos "
                          f"({vs['won']}G/{vs['lost']}P) frente a su {_pct(base)} global."))
    # mano
    for X, Y, vs, sx, sy in ((A, B, p["a_vs_hand_b"], sa, sb), (B, A, p["b_vs_hand_a"], sb, sa)):
        if vs and vs.get("bouts") and Y["hand"]:
            lab = "zurdos" if Y["hand"] == "L" else "diestros"
            d = vs["touch_win_pct"] - X["overall"]["touch_win_pct"]
            cands.append((5 + abs(d) * 25 + (2 if Y["hand"] == "L" else 0), f"{sy} es {'zurdo/a' if Y['hand'] == 'L' else 'diestro/a'}: {sx} gana {_pct(vs['touch_win_pct'])} de los tocados contra {lab} "
                          f"({vs['bouts']} asaltos, {vs['won']}G/{vs['lost']}P; {d * 100:+.1f} pts sobre su media)."))
    # altura
    for X, Y, vs, sx, sy in ((A, B, p["a_vs_height_b"], sa, sb), (B, A, p["b_vs_height_a"], sb, sa)):
        if vs and vs.get("bouts"):
            d = vs["touch_win_pct"] - X["overall"]["touch_win_pct"]
            cands.append((4 + abs(d) * 25, f"Altura: {sy} ({Y['height']:.0f} cm) es {vs['relation']} que {sx} ({X['height']:.0f} cm); {sx} rinde {_pct(vs['touch_win_pct'])} contra rivales {vs['relation'] if vs['relation'] != 'similar' else 'de altura similar'}s"
                          .replace("similars", "similar") + f" ({vs['bouts']} asaltos, {d * 100:+.1f} pts sobre su media)."))
            break
    # forma reciente
    for X, sx in ((A, sa), (B, sb)):
        r = X["recent"]
        if r["bouts"] >= 3:
            d = r["touch_win_pct"] - X["overall"]["touch_win_pct"]
            tone = "al alza" if d > 0.02 else ("a la baja" if d < -0.02 else "estable")
            cands.append((4 + abs(d) * 20, f"Forma reciente de {sx} ({'-'.join(map(str, r['years']))}): {_pct(r['touch_win_pct'])} de tocados y {r['won']}G/{r['lost']}P en {r['bouts']} asaltos, {tone} ({d * 100:+.1f} pts vs su historico)."))
    # presion / momentum / remontadas (diferencias entre ambos)
    S_a, S_b = A.get("summary", {}), B.get("summary", {})
    if S_a and S_b:
        pa, pb = S_a.get("press_share"), S_b.get("press_share")
        if pa is not None and pb is not None and not (math.isnan(pa) or math.isnan(pb)) and abs(pa - pb) >= 0.03:
            w, l = (sa, sb) if pa > pb else (sb, sa)
            cands.append((6 + abs(pa - pb) * 30, f"Bajo presion (diferencia <=1 con marcador >=10) {w} es mas fiable: {_pct(max(pa, pb))} de los tocados frente a {_pct(min(pa, pb))} de {l}."))
        ra, rb = S_a.get("lift_after_concede"), S_b.get("lift_after_concede")
        if ra is not None and rb is not None and not (math.isnan(ra) or math.isnan(rb)) and abs(ra - rb) >= 0.03:
            w = sa if ra > rb else sb
            cands.append((5 + abs(ra - rb) * 30, f"Resiliencia: tras recibir un tocado, {w} responde mejor ({sa}: {100 * ra:+.1f} pts sobre su media; {sb}: {100 * rb:+.1f} pts)."))
        ca, cb = S_a.get("comeback_rate"), S_b.get("comeback_rate")
        if ca is not None and cb is not None and not (math.isnan(ca) or math.isnan(cb)) and abs(ca - cb) >= 0.1:
            w = sa if ca > cb else sb
            cands.append((4 + abs(ca - cb) * 10, f"Remontadas (perdiendo por >=3): {sa} {_pct(ca)} vs {sb} {_pct(cb)}; no dar por cerrado un asalto contra {w}."))
        st_a = (S_a.get("start_share") or 0) - (S_a.get("close_share") or 0); st_b = (S_b.get("start_share") or 0) - (S_b.get("close_share") or 0)
        if abs(st_a - st_b) >= 0.06:
            f_, c_ = (sa, sb) if st_a > st_b else (sb, sa)
            cands.append((4 + abs(st_a - st_b) * 20, f"Ritmo: {f_} arranca mas fuerte (5 primeros tocados) mientras que {c_} es mas cerrador (5 ultimos): duelo de tempos distintos."))
    # tipos
    if A["type"] and B["type"]:
        cands.append((3.5, f"Tipos: {sa} = '{A['type']['cluster_name']}' ({', '.join(A['type']['own_descriptors'][:3]) or 'sin rasgo dominante'}); {sb} = '{B['type']['cluster_name']}' ({', '.join(B['type']['own_descriptors'][:3]) or 'sin rasgo dominante'})."))
    cands.sort(key=lambda t: -t[0])
    return [s for _, s in cands[:n]]


# ------------------------------------------------------------------------------------------------------ salida
def _rec_str(r: dict | None) -> str:
    if not r or not r.get("bouts"):
        return "sin datos"
    return f"{r['bouts']} asaltos, {r['won']}G/{r['lost']}P, {_pct(r['touch_win_pct'])} tocados"


def preview_markdown(p: dict) -> str:
    a, b, A, B = p["a"], p["b"], p["A"], p["B"]
    L = [f"# Matchup: {a} vs {b}", "", "## Claves del duelo"] + [f"{i + 1}. {s}" for i, s in enumerate(p["keys"])] + [""]
    h = p["h2h"]
    L += ["## Cara a cara directo", f"- Asaltos: {h['bouts']} ({h['won_a']} {a} / {h['won_b']} {b}); tocados {h['touches_a']}-{h['touches_b']} ({_pct(h['touch_pct_a'])} para {a})"]
    if h["last"]:
        L.append(f"- Ultimo: {h['last']['tournament']} {h['last']['year'] or ''} {h['last']['score']} -> {h['last']['winner'] or 'sin decidir'}")
    L += [f"- {r['tournament']} ({r['year']}, {r['format']}): {r['score']} {'G' if r['result'] == 'G' else 'P' if r['result'] == 'P' else '?'} para {a}" + (" [remontada]" if r["comeback_a"] else "") for r in h["bouts_list"]]
    L += ["", "## Rendimiento cruzado", "| | " + a + " | " + b + " |", "|---|---|---|",
          f"| tipo | {(A['type'] or {}).get('cluster_name', 'n/d')} | {(B['type'] or {}).get('cluster_name', 'n/d')} |",
          f"| mano / altura / edad | {A['hand'] or 'n/d'} / {A['height'] or 'n/d'} / {A['age'] or 'n/d'} | {B['hand'] or 'n/d'} / {B['height'] or 'n/d'} / {B['age'] or 'n/d'} |",
          f"| global | {_rec_str(A['overall'])} | {_rec_str(B['overall'])} |",
          f"| vs rivales del tipo del otro | {_rec_str(p['a_vs_type_b'])} | {_rec_str(p['b_vs_type_a'])} |",
          f"| vs la mano del otro | {_rec_str(p['a_vs_hand_b'])} | {_rec_str(p['b_vs_hand_a'])} |",
          f"| vs rivales de la altura del otro ({(p['a_vs_height_b'] or {}).get('relation', 'altura n/d')} / {(p['b_vs_height_a'] or {}).get('relation', 'altura n/d')}) | {_rec_str(p['a_vs_height_b'])} | {_rec_str(p['b_vs_height_a'])} |",
          f"| forma reciente ({'-'.join(map(str, A['recent']['years']))} / {'-'.join(map(str, B['recent']['years']))}) | {_rec_str(A['recent'])} | {_rec_str(B['recent'])} |", ""]
    for X in (A, B):
        L += [f"### {X['name']} por tipo de competicion / formato", "| segmento | asaltos | G | P | % tocados |", "|---|---|---|---|---|"]
        L += [f"| {k} | {v['bouts']} | {v['won']} | {v['lost']} | {_pct(v['touch_win_pct'])} |" for k, v in X["by_comp_type"].items()]
        L += [f"| formato {k} | {v['bouts']} | {v['won']} | {v['lost']} | {_pct(v['touch_win_pct'])} |" for k, v in X["by_format"].items()]
        L += [f"| {k} | {v['bouts']} | {v['won']} | {v['lost']} | {_pct(v['touch_win_pct'])} |" for k, v in X["vs_hand"].items()]
        L += [f"| {k} | {v['bouts']} | {v['won']} | {v['lost']} | {_pct(v['touch_win_pct'])} |" for k, v in X["vs_height"].items()]
        L += [f"| vs tipo {k} '{v['type_name']}' | {v['bouts']} | {v['won']} | {v['lost']} | {_pct(v['touch_win_pct'])} |" for k, v in X["vs_type"].items()]
        L.append("")
    L.append(f"_{p['round_note']}. Generado {p['generated_at']}._")
    return "\n".join(L)


if __name__ == "__main__":
    pairs = [("Alice Volpi", "Lee Kiefer"), ("Alessio Foconi", "Daniele Garozzo"), ("Leonie Ebert", "Alice Volpi")]
    if len(sys.argv) >= 3:
        pairs = [(sys.argv[1], sys.argv[2])]
    out = WORK / "typology"; out.mkdir(parents=True, exist_ok=True)
    for x, y in pairs:
        p = preview(x, y)
        slug = f"matchup_{x.split()[-1]}_{y.split()[-1]}".lower()
        (out / f"{slug}.json").write_text(json.dumps(FS.to_jsonable(p), ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        md = preview_markdown(p)
        (out / f"{slug}.md").write_text(md, encoding="utf-8")
        print(md); print("=" * 100)


def preview_full(a: str, b: str, **kw) -> dict:
    """preview(a, b) + asaltos de referencia y patrones que funcionan (crossref): 'mira como una tiradora de tu perfil
    gano a una del perfil de tu rival'. Si crossref falla, devuelve el preview basico con `crossref_error`."""
    p = preview(a, b, **kw)
    try:
        from . import crossref as XR
        p = XR.enrich_preview(p, man=kw.get("man"), T=kw.get("T"))
    except Exception as e:  # noqa: BLE001
        p["crossref_error"] = repr(e)
    return p
