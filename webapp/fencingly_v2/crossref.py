"""crossref.py -- 'Antes de enfrentarte a B, mira como una tiradora de TU perfil gano a una del perfil de B'.

Cruza la tipologia (typology.Typology: vecinos en el espacio de z-scores, mismo genero) con la tabla de asaltos
(fencer_stats.bouts_table / fencer_bouts) y los clips del manifiesto (download_url) + clips procesados (taxonomy.csv,
clip_stats.csv) para devolver asaltos de referencia comentados y enlazados.

    import crossref as XR
    res = XR.reference_bouts("Alice Volpi", "Lee Kiefer")         # dict serializable
    print(XR.reference_markdown(res))                             # espanol, con enlaces a los clips
    ww  = XR.what_worked(res["A"]["type"], res["B"]["type"])       # agregados tipo A vs tipo B (mismo genero)
    p   = XR.enrich_preview(matchup.preview("Alice Volpi", "Lee Kiefer"))   # anade reference_bouts + what_worked

Definiciones
  * similitud(A, X) = exp(-d(A, X) / d_k(A)), d = distancia euclidea en los 15 z-scores de la tipologia (mismo genero),
    d_k = distancia al k-esimo vecino de A (k = k_similar). Asi el k-esimo vecino vale e^-1 = 0.37 y A misma vale 1.
  * recencia(ano) = 0.5 ** ((ano_max - ano) / 2)  (se divide por dos cada 2 anos).
  * relevancia de un asalto X vs Y = similitud(A, X) * similitud(B, Y) * recencia.
  * 'tipo de B' = mismo cluster que B  U  k vecinos mas cercanos de B (mismo genero).
Secciones de reference_bouts: (i) directos A-B; (ii) parecidos a A que GANARON a B; (iii) parecidos a A que ganaron a
tiradores del tipo de B; (iv) derrotas de A contra el tipo de B (que evitar). Cada seccion devuelve <= max_bouts asaltos.
No modifica el repo: solo lee. Salidas en ./out.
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
from .typology import Typology, CLUSTER_FEATURES, META_FEATURES, GENDER_ES  # noqa: E402

OUT = WORK / "crossref"
_CTX: dict = {}


# ------------------------------------------------------------------------------------------------------ contexto (cache)
def ctx(man: pd.DataFrame | None = None, T: Typology | None = None) -> dict:
    """Carga (una vez) manifiesto, tipologia, tablas de asaltos, torneos y clips procesados."""
    from .evidence_metrics import frame_signature
    from .matchup import get_typology
    man = FS.load_manifest(WORK / "manifest_foil.csv") if man is None else man
    signature = frame_signature(man)
    T = get_typology(man) if T is None else T
    if not _CTX or _CTX.get("signature") != signature or _CTX.get("T") is not T:
        t0 = time.time()
        bt = FS.bouts_table(man)
        fb = FS.fencer_bouts(man).copy()
        typed = T.table[["gender", "cluster", "cluster_name"]]
        fb["f_gender"] = fb.fencer.map(typed["gender"]); fb["f_cluster"] = fb.fencer.map(typed["cluster"])
        fb["o_gender"] = fb.opponent.map(typed["gender"]); fb["o_cluster"] = fb.opponent.map(typed["cluster"])
        try:
            tour = TN.load_tournaments().drop_duplicates("tournament_id").set_index("tournament_id")
        except Exception:  # noqa: BLE001
            tour = pd.DataFrame(columns=["tournament_name", "city", "comp_type_es"])
        tax = pd.read_csv(WORK / "taxonomy.csv") if (WORK / "taxonomy.csv").exists() else pd.DataFrame(columns=["clip_id"])
        cs = pd.read_csv(WORK / "clip_stats.csv", low_memory=False) if (WORK / "clip_stats.csv").exists() else pd.DataFrame(columns=["clip_id"])
        years = pd.to_numeric(bt.year, errors="coerce").dropna() if "year" in bt else pd.Series(dtype=float)
        _CTX.update(man=man, signature=signature, T=T, bt=bt, fb=fb, tour=tour, tax=tax.drop_duplicates("clip_id").set_index("clip_id"), cs=cs,
                    ymax=int(years.max()) if len(years) else 0, elapsed_s=round(time.time() - t0, 1))
    return _CTX


# ------------------------------------------------------------------------------------------------------ similitud
def similarity(T: Typology, name: str, k: int = 5) -> pd.Series:
    """Similitud de `name` con TODOS los tiradores de su genero (self = 1; k-esimo vecino = e^-1)."""
    r = T._row(name)
    neighbors = T.similar_fencers(r.name, k=len(T.table))
    d = neighbors["distance"]
    d_k = float(d.iloc[min(max(1, k), len(d)) - 1]) if len(d) else 1.0
    sim = np.exp(-d / max(d_k, 1e-6))
    sim.loc[r.name] = 1.0
    return sim.sort_values(ascending=False)


def recency(year, ymax: int, half_life: float = 2.0) -> float:
    if year is None or (isinstance(year, float) and math.isnan(year)):
        return 0.5
    return float(0.5 ** ((ymax - int(year)) / half_life))


def _short(name: str) -> str:
    return str(name).split()[-1]


def _type_of(T: Typology, name: str) -> dict | None:
    try:
        return T.fencer_type(name)
    except KeyError:
        return None


def _profile_words(T: Typology, name: str, n: int = 3) -> str:
    ft = _type_of(T, name)
    if not ft:
        return "sin tipologia"
    own = ft["own_descriptors"][:n]
    return f"'{ft['cluster_name']}'" + (f": {', '.join(own)}" if own else "")


def _tourn(tour: pd.DataFrame, tid: str) -> dict:
    if tid in tour.index:
        r = tour.loc[tid]
        return dict(id=tid, name=str(r.get("tournament_name", tid)), city=str(r.get("city", "")), comp_type=str(r.get("comp_type_es", "")))
    return dict(id=tid, name=tid, city="", comp_type="")


# ------------------------------------------------------------------------------------------------------ narrativa de un asalto
def _score_path(own: np.ndarray, every: int = 5) -> list[str]:
    cum_me, cum_op = np.cumsum(own), np.cumsum(~own)
    idx = list(range(every - 1, len(own), every))
    if not idx or idx[-1] != len(own) - 1:
        idx.append(len(own) - 1)
    return [f"{cum_me[i]}-{cum_op[i]}" for i in idx]


def bout_story(seq: str, known: str, me_first: bool = True, *, complete: bool = False, sequence_complete: bool = False) -> dict:
    """Hechos de un asalto desde la perspectiva del tirador 'L' de `seq` (en fencer_bouts, 'L' = el propio tirador)."""
    seq = seq if isinstance(seq, str) else ""
    known = known if isinstance(known, str) else ""
    observed = bool(seq and len(seq) == len(known) and set(known) <= {"1"} and set(seq) <= {"L", "R"})
    if not observed or not complete or not sequence_complete:
        return {"facts": [], "score_path": [], "seq": seq, "sequence_is_observed": False,
                "reason": "Secuencia parcial, simultánea o reconstruida: no se infieren rachas, remontadas ni cierre."}
    own = np.frombuffer(seq.encode(), dtype="S1") == b"L"
    kn = np.frombuffer(str(known).encode(), dtype="S1") == b"1"
    n = len(own)
    cum_me, cum_op = np.cumsum(own), np.cumsum(~own)
    diff = cum_me - cum_op
    facts, out = [], {}
    # arranque
    n0 = min(7, n)
    s0 = int(own[:n0].sum())
    out["start"] = dict(first7_for=s0, n=n0)
    if n0 >= 5:
        if s0 >= n0 - 1:
            facts.append(f"arranco en tromba: marco {s0} de los primeros {n0}")
        elif s0 >= math.ceil(0.6 * n0):
            facts.append(f"marco {s0} de los primeros {n0}")
        elif s0 <= n0 // 3:
            facts.append(f"empezo por detras ({s0} de los primeros {n0})")
    if kn[0]:
        facts.append("marco primero" if own[0] else "encajo el primer tocado")
        out["first_scorer"] = bool(own[0])
    else:
        out["first_scorer"] = None
    # racha propia maxima (con marcador de inicio y fin)
    best, cur, start, best_span = 0, 0, 0, None
    for i in range(n):
        if own[i] and kn[i]:
            cur = cur + 1 if cur else 1
            if cur == 1:
                start = i
            if cur > best:
                best, best_span = cur, (start, i)
        else:
            cur = 0
    out["max_streak"] = best
    if best >= 3 and best_span:
        a_, b_ = best_span
        sc0 = f"{cum_me[a_] - 1}-{cum_op[a_]}"; sc1 = f"{cum_me[b_]}-{cum_op[b_]}"
        facts.append(f"racha de {best} tocados seguidos (de {sc0} a {sc1})")
    # racha concedida maxima
    best_o, cur = 0, 0
    for i in range(n):
        cur = cur + 1 if (not own[i] and kn[i]) else 0
        best_o = max(best_o, cur)
    out["max_streak_conceded"] = best_o
    # remontada / ventaja perdida
    fin = int(diff[-1])
    mn_i = int(np.argmin(diff)); mx_i = int(np.argmax(diff))
    out["min_diff"], out["max_diff"], out["final_diff"] = int(diff.min()), int(diff.max()), fin
    if fin > 0 and diff.min() <= -2:
        facts.append(f"remonto un {cum_me[mn_i]}-{cum_op[mn_i]}")
    if fin < 0 and diff.max() >= 2:
        facts.append(f"desperdicio un {cum_me[mx_i]}-{cum_op[mx_i]}")
    if fin > 0 and diff.min() >= 0:
        facts.append("nunca fue por detras")
    # cambios de liderazgo
    sign = np.sign(diff); sign = sign[sign != 0]
    out["lead_changes"] = int((np.diff(sign) != 0).sum()) if len(sign) > 1 else 0
    if out["lead_changes"] >= 4:
        facts.append(f"{out['lead_changes']} cambios de lider")
    # cierre
    n5 = min(5, n); c5 = int(own[-n5:].sum())
    out["close"] = dict(last5_for=c5, n=n5)
    if n5 == 5:
        if c5 >= 4:
            facts.append(f"cerro {c5} de los ultimos 5")
        elif c5 <= 1 and fin > 0:
            facts.append(f"gano pese a ceder {5 - c5} de los ultimos 5")
    # presion: diferencia <=1 con marcador >= 10 (misma definicion que fencer_stats)
    before = np.concatenate([[0], diff[:-1]])
    my_b = np.concatenate([[0], cum_me[:-1]]); op_b = np.concatenate([[0], cum_op[:-1]])
    press = (np.abs(before) <= 1) & (np.maximum(my_b, op_b) >= 10)
    pf, pa = int((own & press).sum()), int((~own & press).sum())
    out["press"] = dict(for_=pf, against=pa)
    if pf + pa >= 3:
        facts.append(f"bajo presion (dif<=1 con >=10) gano {pf} de {pf + pa}")
    # momentum dentro del asalto
    ok2 = kn[1:] & kn[:-1]
    a_s = own[1:][ok2 & own[:-1]]; a_c = own[1:][ok2 & ~own[:-1]]
    out["p_after_score"] = float(a_s.mean()) if len(a_s) else None
    out["p_after_concede"] = float(a_c.mean()) if len(a_c) else None
    if out["p_after_concede"] is not None and len(a_c) >= 5:
        if out["p_after_concede"] >= 0.6:
            facts.append(f"respondio al tocado rival {a_c.sum()} de {len(a_c)} veces")
        elif out["p_after_concede"] <= 0.3:
            facts.append(f"encajaba mal el tocado (respondio {a_c.sum()} de {len(a_c)})")
    out["score_path"] = _score_path(own)
    out["facts"] = facts
    out["seq"] = seq
    out["sequence_is_observed"] = True
    return out


# ------------------------------------------------------------------------------------------------------ clips de un asalto
def _clips_for_bout(C: dict, bout_id: str, x_side: str) -> tuple[list[dict], dict]:
    """Clips del asalto (con url) + resumen de clips procesados (taxonomy / clip_stats) desde la perspectiva del lado `x_side`."""
    man, tax, cs = C["man"], C["tax"], C["cs"]
    g = man[man.bout_id == bout_id].copy()
    g["tot"] = g.left_score.fillna(0) + g.right_score.fillna(0)
    g = g.sort_values(["tot", "phrase_idx"])
    clips, won_with, lost_to, n_proc = [], {}, {}, 0
    cs_b = cs[cs.bout_id == bout_id] if "bout_id" in cs.columns else cs.iloc[0:0]
    for r in g.itertuples():
        by_x = (r.touch == x_side)
        if pd.notna(r.left_score) and pd.notna(r.right_score):
            ls, rs = int(r.left_score), int(r.right_score)
            score = f"{ls}-{rs}" if x_side == "left" else f"{rs}-{ls}"   # siempre X-Y (perspectiva del protagonista)
        else:
            score = "?"
        d = dict(clip_id=r.clip_id, score=score, touch=r.touch, scored_by_x=bool(by_x), url=r.download_url)
        # taxonomy (tipo del tocado del que puntua)
        if r.clip_id in tax.index:
            t = tax.loc[r.clip_id]
            d["taxonomy"] = dict(action=t.get("action_type"), footwork=t.get("footwork"), distance=t.get("distance"), tempo=t.get("tempo"))
        # clip_stats (accion de cada lado)
        rows = cs_b[cs_b.clip_id == r.clip_id]
        if len(rows):
            side_x = "L" if x_side == "left" else "R"
            ax = rows[rows.side == side_x]["action_type"]; ay = rows[rows.side != side_x]["action_type"]
            d["clipstats"] = dict(action_x=ax.iloc[0] if len(ax) else None, action_y=ay.iloc[0] if len(ay) else None)
        if "taxonomy" in d or "clipstats" in d:
            n_proc += 1
            act = (d.get("taxonomy") or {}).get("action") or ((d.get("clipstats") or {}).get("action_x") if by_x else (d.get("clipstats") or {}).get("action_y"))
            if isinstance(act, str):
                (won_with if by_x else lost_to)[act] = (won_with if by_x else lost_to).get(act, 0) + 1
        clips.append(d)
    proc = dict(n_processed=n_proc, x_scored_with=dict(sorted(won_with.items(), key=lambda t: -t[1])),
                x_hit_by=dict(sorted(lost_to.items(), key=lambda t: -t[1])))
    return clips, proc


def describe_bout(C: dict, row, x: str, sim_x: float, sim_y: float, role: str) -> dict:
    """Ficha completa de un asalto de fencer_bouts (fila `row`, perspectiva de `row.fencer`)."""
    st = bout_story(row.seq, row.known, complete=bool(row.complete),
                    sequence_complete=bool(getattr(row, "sequence_complete", False)) and getattr(row, "statistics_scope", None) == "individual")
    t = _tourn(C["tour"], row.tournament_id)
    rec = recency(row.year, C["ymax"])
    clips, proc = _clips_for_bout(C, row.bout_id, row.side)
    return dict(role=role, bout_id=row.bout_id, tournament=t, year=None if pd.isna(row.year) else int(row.year), format=row.format,
                x=row.fencer, y=row.opponent, x_side=row.side, score=row.score, winner=row.fencer if row.won else (row.opponent if row.lost else None),
                x_won=bool(row.won), complete=bool(row.complete), n_gaps=int(row.n_gaps),
                sim_x=round(float(sim_x), 3), sim_y=round(float(sim_y), 3), recency=round(rec, 3), relevance=round(float(sim_x * sim_y * rec), 4),
                story=st, clips=clips, processed=proc)


# ------------------------------------------------------------------------------------------------------ patrones agregados
def _agg_patterns(g: pd.DataFrame) -> dict:
    """Patrones de asalto agregados sobre filas (asalto x tirador) — perspectiva del tirador protagonista."""
    if "statistics_scope" in g:
        g = g[g.statistics_scope.eq("individual")]
    if not len(g):
        return {}
    dec = g[g.result.isin(("G", "P"))]
    a = FS.aggregate(g)
    fs = dec[dec.first_scorer.notna()]
    start = dec[dec.start5_n >= 5]
    strong, weak = start[start.start5_for >= 3], start[start.start5_for <= 2]
    def rate(num, den):
        return float(num) / float(den) if den else None
    out = dict(
        n_bouts=int(len(g)), n_decided=int(len(dec)), bout_win_pct=rate(dec.won.sum(), len(dec)), touch_win_pct=a.get("touch_win_pct"),
        first_scorer_pct=a.get("first_scorer_pct"), n_first_known=int(len(fs)),
        win_if_first_scorer=rate(fs[fs.first_scorer.astype(bool)].won.sum(), (fs.first_scorer.astype(bool)).sum()),
        win_if_not_first_scorer=rate(fs[~fs.first_scorer.astype(bool)].won.sum(), (~fs.first_scorer.astype(bool)).sum()),
        win_if_start_strong=rate(strong.won.sum(), len(strong)), win_if_start_weak=rate(weak.won.sum(), len(weak)),
        n_start_strong=len(strong), n_start_weak=len(weak), n_first_yes=int(fs.first_scorer.astype(bool).sum()),
        n_first_no=int((~fs.first_scorer.astype(bool)).sum()),
        win_pct_behind_mid=a.get("win_pct_behind_mid"), win_pct_ahead_mid=a.get("win_pct_ahead_mid"), n_behind_mid=a.get("n_behind_mid"),
        comeback_rate=a.get("comeback_rate"), collapse_rate=a.get("collapse_rate"), n_trailed3=a.get("bouts_trailed3"), n_led3=a.get("bouts_led3"),
        streak_own_max_mean=a.get("streak_own_max_mean"), streak_opp_max_mean=a.get("streak_opp_max_mean"),
        press_share=a.get("press_share"), press_n=a.get("press_n"), start_share=a.get("start_share"), close_share=a.get("close_share"),
        p_after_score=a.get("p_after_score"), p_after_concede=a.get("p_after_concede"), lift_after_score=a.get("lift_after_score"), lift_after_concede=a.get("lift_after_concede"),
    )
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in out.items()}


# (etiqueta, clave, mayor_es_mejor, formato, n minimo, clave del n)
PATTERN_SPECS = [
    ("Ganar el asalto", "bout_win_pct", True, "pct", 8, "n_decided"), ("% tocados", "touch_win_pct", True, "pct", 8, "n_decided"),
    ("Marcar primero (frecuencia)", "first_scorer_pct", True, "pct", 8, "n_first_known"),
    ("Ganar si marca primero", "win_if_first_scorer", True, "pct", 8, "n_first_yes"), ("Ganar si NO marca primero", "win_if_not_first_scorer", True, "pct", 8, "n_first_no"),
    ("Ganar con arranque fuerte (>=3 de los 5 primeros)", "win_if_start_strong", True, "pct", 8, "n_start_strong"),
    ("Ganar con arranque flojo (<=2 de 5)", "win_if_start_weak", True, "pct", 8, "n_start_weak"),
    ("Ganar yendo por detras a mitad", "win_pct_behind_mid", True, "pct", 5, "n_behind_mid"),
    ("Remontar (perdia por >=3)", "comeback_rate", True, "pct", 5, "n_trailed3"), ("Derrumbarse (ganaba por >=3)", "collapse_rate", False, "pct", 5, "n_led3"),
    ("Racha propia max por asalto", "streak_own_max_mean", True, "num", 8, "n_decided"), ("Racha concedida max por asalto", "streak_opp_max_mean", False, "num", 8, "n_decided"),
    ("Presion: % tocados con dif<=1 y >=10", "press_share", True, "pct", 20, "press_n"),
    ("Arranque: % de los 5 primeros", "start_share", True, "pct", 8, "n_decided"), ("Cierre: % de los 5 ultimos", "close_share", True, "pct", 8, "n_decided"),
    ("Rachosidad: P(marca | acaba de marcar)", "p_after_score", True, "pct", 8, "n_decided"), ("Resiliencia: P(marca | acaba de recibir)", "p_after_concede", True, "pct", 8, "n_decided"),
]


def _pattern_rows(P_sel: dict, P_pop: dict) -> list[dict]:
    """Compara los patrones del subconjunto con la poblacion: delta y veredicto (funciona / en contra / neutro)."""
    rows = []
    for name, key, better_high, fmt, min_n, n_key in PATTERN_SPECS:
        v, p = P_sel.get(key), P_pop.get(key)
        n = P_sel.get(n_key)
        if v is None or p is None or n is None or n < min_n or not np.isfinite(v) or not np.isfinite(p):
            continue
        d = v - p
        thr = 0.03 if fmt == "pct" else 0.15
        verdict = "similar" if abs(d) < thr else ("mayor en esta muestra" if d > 0 else "menor en esta muestra")
        rows.append(dict(pattern=name, key=key, type_a=v, population=p, delta=d, n=n, fmt=fmt, verdict=verdict,
                         evidence_kind="retrospective_association"))
    return rows


def _patterns_table(rows: list[dict], col_a: str = "tipo A vs B") -> list[str]:
    L = [f"| patron | {col_a} | poblacion | delta | n | veredicto |", "|---|---|---|---|---|---|"]
    for p in rows:
        isnum = p["fmt"] == "num"
        f = (lambda v: f"{v:.2f}") if isnum else (lambda v: f"{100 * v:.0f}%")
        delta = f"{p['delta']:+.2f}" if isnum else f"{100 * p['delta']:+.0f} pts"
        L.append(f"| {p['pattern']} | {f(p['type_a'])} | {f(p['population'])} | {delta} | {p['n']} | {p['verdict']} |")
    return L


# ------------------------------------------------------------------------------------------------------ 1. reference_bouts
def reference_bouts(a: str, b: str, k_similar: int = 5, max_bouts: int = 8, man: pd.DataFrame | None = None, T: Typology | None = None) -> dict:
    t0 = time.time()
    C = ctx(man, T); T = C["T"]; fb = C["fb"]
    a, b = FS.resolve_name(C["man"], a), FS.resolve_name(C["man"], b)
    ta, tb = _type_of(T, a), _type_of(T, b)
    sim_a = similarity(T, a, k_similar) if ta else pd.Series({a: 1.0})
    sim_b = similarity(T, b, k_similar) if tb else pd.Series({b: 1.0})
    nbrs_a = [n for n in sim_a.index if n != a][:k_similar]
    nbrs_b = [n for n in sim_b.index if n != b][:k_similar]
    type_b = set(nbrs_b) | (set(T.table[(T.table.gender == tb["gender"]) & (T.table.cluster == tb["cluster"])].index) if tb else set())
    type_b -= {a, b}
    like_a = set(nbrs_a) - {b}

    def rel(r):
        return float(sim_a.get(r.fencer, 0.0) * sim_b.get(r.opponent, 0.0) * recency(r.year, C["ymax"]))

    def pick(sel: pd.DataFrame, role: str, sx=None, sy=None, max_per_x: int | None = None, max_per_y: int | None = None) -> list[dict]:
        """Top-`max_bouts` por relevancia, con tope de asaltos por protagonista X y por rival Y (diversidad)."""
        if not len(sel):
            return []
        sel = sel.assign(_rel=[rel(r) for r in sel.itertuples()]).sort_values(["_rel", "year"], ascending=False)
        chosen, nx, ny = [], {}, {}
        for r in sel.itertuples():
            if max_per_x and nx.get(r.fencer, 0) >= max_per_x:
                continue
            if max_per_y and ny.get(r.opponent, 0) >= max_per_y:
                continue
            chosen.append(r); nx[r.fencer] = nx.get(r.fencer, 0) + 1; ny[r.opponent] = ny.get(r.opponent, 0) + 1
            if len(chosen) >= max_bouts:
                break
        return [describe_bout(C, r, r.fencer, sim_a.get(r.fencer, 0.0) if sx is None else sx, sim_b.get(r.opponent, 0.0) if sy is None else sy, role) for r in chosen]

    # (i) directos A-B (perspectiva de A), mas recientes primero
    direct = fb[(fb.fencer == a) & (fb.opponent == b)]
    sec_direct = pick(direct, "directo", 1.0, 1.0)
    if "statistics_scope" in fb:
        fb = fb[fb.statistics_scope.eq("individual") & fb.complete]
    # (ii) parecidos a A que ganaron a B
    s2 = fb[fb.fencer.isin(like_a) & (fb.opponent == b) & fb.won]
    sec_like_a_beat_b = pick(s2, "parecido_a_A_gano_a_B", None, 1.0)
    # (iii) parecidos a A que ganaron a tiradores del tipo de B (tope 3 por protagonista, 2 por rival: diversidad)
    s3 = fb[fb.fencer.isin(like_a) & fb.opponent.isin(type_b) & fb.won]
    sec_like_a_beat_type_b = pick(s3, "parecido_a_A_gano_a_tipo_B", max_per_x=max(2, max_bouts // 3), max_per_y=2)
    # (iv) derrotas de A contra el tipo de B (para aprender que evitar; tope 2 por rival)
    s4 = fb[(fb.fencer == a) & fb.opponent.isin(type_b) & fb.lost]
    sec_a_lost_type_b = pick(s4, "A_perdio_vs_tipo_B", 1.0, None, max_per_y=2)
    # contexto de A vs B como poblaciones
    s2_all = fb[fb.fencer.isin(like_a) & (fb.opponent == b)]
    s3_all = fb[fb.fencer.isin(like_a) & fb.opponent.isin(type_b)]
    s4_all = fb[(fb.fencer == a) & fb.opponent.isin(type_b)]
    # patrones de los parecidos a A contra el tipo de B (nivel vecinos, mas fino que el cluster) frente a la poblacion del genero
    g_ = (ta or tb or {}).get("gender")
    pop = fb[(fb.f_gender == g_) & (fb.o_gender == g_)] if g_ else fb
    nb_patterns = _pattern_rows(_agg_patterns(s3_all), _agg_patterns(pop))
    def rec_(g):
        dec = g[g.result != "?"]
        return dict(bouts=int(len(g)), won=int(g.won.sum()), lost=int(g.lost.sum()),
                    bout_win_pct=(float(g.won.sum()) / len(dec)) if len(dec) else None,
                    touch_win_pct=(float(g.touches_for.sum()) / g.n_touches.sum()) if g.n_touches.sum() else None)
    res = dict(a=a, b=b, k_similar=k_similar, max_bouts=max_bouts,
               A=dict(name=a, type=ta, profile=_profile_words(T, a), similar=[dict(name=n, similarity=round(float(sim_a[n]), 3), type=(T.table.loc[n, "cluster_name"] if n in T.table.index else None)) for n in nbrs_a]),
               B=dict(name=b, type=tb, profile=_profile_words(T, b), similar=[dict(name=n, similarity=round(float(sim_b[n]), 3), type=(T.table.loc[n, "cluster_name"] if n in T.table.index else None)) for n in nbrs_b],
                      type_set_size=len(type_b)),
               counts=dict(direct=int(len(direct)), like_a_vs_b=rec_(s2_all), like_a_vs_type_b=rec_(s3_all), a_vs_type_b=rec_(s4_all)),
               neighbors_patterns=nb_patterns,
               sections=dict(direct=sec_direct, like_a_beat_b=sec_like_a_beat_b, like_a_beat_type_b=sec_like_a_beat_type_b, a_lost_to_type_b=sec_a_lost_type_b),
               definitions=dict(similarity="exp(-d/d_k): d = distancia euclidea en z-scores de la tipologia (mismo genero), d_k = distancia al k-esimo vecino",
                                recency="0.5 ** ((ano_max - ano) / 2)", relevance="similitud(A,X) * similitud(B,Y) * recencia",
                                type_b="mismo cluster que B U k vecinos de B (sin A ni B)"),
               generated_at=time.strftime("%Y-%m-%d %H:%M"), elapsed_s=round(time.time() - t0, 2))
    return res


# ------------------------------------------------------------------------------------------------------ 2. markdown
def _link_line(bd: dict, max_links: int = 40) -> str:
    """Marcador tocado a tocado con enlaces: **negrita** = tocado de X."""
    parts = []
    for c in bd["clips"][:max_links]:
        lab = c["score"]
        if c.get("taxonomy") and c["taxonomy"].get("action"):
            lab += f" {c['taxonomy']['action']}"
        elif c.get("clipstats"):
            act = c["clipstats"]["action_x"] if c["scored_by_x"] else c["clipstats"]["action_y"]
            if isinstance(act, str):
                lab += f" {act}"
        s = f"[{lab}]({c['url']})"
        parts.append(f"**{s}**" if c["scored_by_x"] else s)
    more = "" if len(bd["clips"]) <= max_links else f" … (+{len(bd['clips']) - max_links})"
    return " · ".join(parts) + more


def _bout_paragraph(bd: dict, T: Typology, you: str, rival: str, intro: str) -> list[str]:
    x, y = bd["x"], bd["y"]
    t = bd["tournament"]
    where = f"{t['city'] or t['name']} {bd['year'] or ''}".strip()
    if bd["x_won"]:
        verb = f"gano **{bd['score']}** a"
    elif bd["winner"]:
        verb = f"perdio **{bd['score']}** contra"
    else:
        verb = f"quedo **{bd['score']}** (asalto incompleto en los datos) con"
    st = bd["story"]
    facts = "; ".join(st["facts"]) if st["facts"] else "sin patrones destacables"
    L = [f"### {intro}: {x} {bd['score']} {y} ({where})",
         f"{'Mira como' if bd['x_won'] else 'Fijate en como'} **{_short(x)}** ({_profile_words(T, x)}) {verb} **{_short(y)}** "
         f"({_profile_words(T, y)}) en {where} ({t['comp_type'] or 'competicion'}, formato {bd['format']}): {facts}. "
         f"Marcador cada 5 tocados: {' → '.join(st['score_path'])}. Relevancia {bd['relevance']:.2f} (sim {bd['sim_x']:.2f} x {bd['sim_y']:.2f} x recencia {bd['recency']:.2f})."]
    pr = bd["processed"]
    if pr["n_processed"]:
        ww = ", ".join(f"{k} (x{v})" for k, v in pr["x_scored_with"].items()) or "n/d"
        hb = ", ".join(f"{k} (x{v})" for k, v in pr["x_hit_by"].items()) or "n/d"
        L.append(f"Clips procesados ({pr['n_processed']}): {_short(x)} marco con {ww}; le tocaron con {hb}.")
    L.append(f"Clips ({len(bd['clips'])}; en negrita los tocados de {_short(x)}): {_link_line(bd)}")
    L.append("")
    return L


def reference_markdown(res: dict, T: Typology | None = None) -> str:
    T = T or ctx()["T"]
    a, b = res["a"], res["b"]
    sa, sb = _short(a), _short(b)
    A, B, S, c = res["A"], res["B"], res["sections"], res["counts"]
    L = [f"# Asaltos de referencia: {a} vs {b}", "",
         f"Tu perfil ({sa}): {A['profile']}. Perfil del rival ({sb}): {B['profile']}.",
         f"Parecidos a {sa}: " + ", ".join(f"{d['name']} ({d['similarity']:.2f})" for d in A["similar"]) + ".",
         f"Parecidos a {sb}: " + ", ".join(f"{d['name']} ({d['similarity']:.2f})" for d in B["similar"]) + f" (tipo de {sb}: {B['type_set_size']} tiradores).", "",
         "## Resumen",
         f"- Directos {sa}-{sb}: {c['direct']} asalto(s).",
         f"- Parecidos a {sa} contra {sb}: {c['like_a_vs_b']['bouts']} asaltos, {c['like_a_vs_b']['won']}G/{c['like_a_vs_b']['lost']}P" + (f", {100 * c['like_a_vs_b']['touch_win_pct']:.0f}% tocados" if c['like_a_vs_b']['touch_win_pct'] is not None else "") + ".",
         f"- Parecidos a {sa} contra el tipo de {sb}: {c['like_a_vs_type_b']['bouts']} asaltos, {c['like_a_vs_type_b']['won']}G/{c['like_a_vs_type_b']['lost']}P" + (f", {100 * c['like_a_vs_type_b']['touch_win_pct']:.0f}% tocados" if c['like_a_vs_type_b']['touch_win_pct'] is not None else "") + ".",
         f"- {sa} contra el tipo de {sb}: {c['a_vs_type_b']['bouts']} asaltos, {c['a_vs_type_b']['won']}G/{c['a_vs_type_b']['lost']}P" + (f", {100 * c['a_vs_type_b']['touch_win_pct']:.0f}% tocados" if c['a_vs_type_b']['touch_win_pct'] is not None else "") + ".", ""]
    if res.get("neighbors_patterns"):
        L += [f"### Que les funciono a los parecidos a {sa} contra el tipo de {sb} ({c['like_a_vs_type_b']['bouts']} asaltos, frente a la poblacion del genero)"]
        L += _patterns_table(res["neighbors_patterns"], col_a=f"parecidos a {sa}") + [""]
    L += ["## (i) Cara a cara directo"]
    L += sum((_bout_paragraph(bd, T, a, b, "Directo") for bd in S["direct"]), []) or [f"Sin asaltos directos {sa}-{sb} en los datos.", ""]
    L += [f"## (ii) Tiradores de tu perfil que ganaron a {sb}"]
    L += sum((_bout_paragraph(bd, T, a, b, "Referencia") for bd in S["like_a_beat_b"]), []) or ["No constan victorias completas comparables en esta muestra.", ""]
    L += [f"## (iii) Tiradores de tu perfil que ganaron a rivales del tipo de {sb}"]
    L += sum((_bout_paragraph(bd, T, a, b, "Referencia") for bd in S["like_a_beat_type_b"]), []) or ["Sin asaltos.", ""]
    L += [f"## (iv) Derrotas documentadas de {sa} frente al grupo de {sb}"]
    L += sum((_bout_paragraph(bd, T, a, b, "Referencia") for bd in S["a_lost_to_type_b"]), []) or ["No hay derrotas completas comparables documentadas en esta muestra.", ""]
    d = res["definitions"]
    L += ["---", f"_Relevancia = {d['relevance']}; similitud = {d['similarity']}; recencia = {d['recency']}; tipo de B = {d['type_b']}. "
          "El formato no determina la ronda. Cobertura limitada a los registros procesados aportados. No es una predicción ni una recomendación causal. Generado " + res["generated_at"] + "._"]
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------------ 3. what_worked
def _resolve_type(x, gender: str | None, T: Typology) -> tuple[str, int]:
    """Acepta: dict de fencer_type / preview (cluster, gender), nombre de tirador, id de cluster (con gender), o nombre de cluster."""
    if isinstance(x, dict):
        return x["gender"], int(x["cluster"])
    if isinstance(x, (int, np.integer)):
        if gender is None:
            raise ValueError("gender requerido con id de cluster")
        return gender, int(x)
    if isinstance(x, str):
        ft = _type_of(T, x)
        if ft:
            return ft["gender"], ft["cluster"]
        for g, m in T.models.items():
            if gender in (None, g):
                for cid, nm in m["names"].items():
                    if nm == x:
                        return g, int(cid)
    raise ValueError(f"tipo no reconocido: {x!r}")


def what_worked(a_type, b_type, gender: str | None = None, man: pd.DataFrame | None = None, T: Typology | None = None, min_clips: int = 10) -> dict:
    """Agrega TODOS los asaltos entre tiradores del tipo A y del tipo B (mismo genero): win rate del tipo A, patrones que
    funcionan frente a la poblacion (misma categoria de genero, ambos tipados), lo que distingue a los ganadores de tipo A de
    los perdedores de tipo A, y (si n >= min_clips) la distribucion de tipos de tocado con los que el tipo A marco."""
    t0 = time.time()
    C = ctx(man, T); T = C["T"]; fb = C["fb"]
    g, ca = _resolve_type(a_type, gender, T)
    g2, cb = _resolve_type(b_type, g, T)
    if g2 != g:
        raise ValueError("los dos tipos deben ser del mismo genero")
    m = T.models[g]
    pop = fb[(fb.f_gender == g) & (fb.o_gender == g)]
    if "statistics_scope" in pop:
        pop = pop[pop.statistics_scope.eq("individual") & pop.complete]
    sel = pop[(pop.f_cluster == ca) & (pop.o_cluster == cb)]
    same = (ca == cb)
    P_sel, P_pop = _agg_patterns(sel), _agg_patterns(pop)
    # ganadores vs perdedores de tipo A en estos asaltos
    W, Lo = sel[sel.won], sel[sel.lost]
    def mean_(s):
        s = pd.to_numeric(s, errors="coerce").dropna()
        return float(s.mean()) if len(s) else None
    wl = {}
    for key, col in (("first_scorer_pct", "first_scorer"), ("start5_for", "start5_for"), ("close5_for", "close5_for"), ("streak_own_max", "streak_own_max"),
                     ("streak_opp_max", "streak_opp_max"), ("press_for", "press_for"), ("max_deficit_overcome", "max_deficit_overcome"), ("hot_for", "hot_for")):
        wl[key] = dict(winners=mean_(W[col].astype(float) if col != "first_scorer" else W[col].dropna().astype(float)),
                       losers=mean_(Lo[col].astype(float) if col != "first_scorer" else Lo[col].dropna().astype(float)))
    # patrones frente a la poblacion (misma categoria de genero)
    patterns = _pattern_rows(P_sel, P_pop)
    # clips procesados: tocados marcados por tiradores de tipo A contra tipo B
    cs = C["cs"]; tax = C["tax"]; typed = T.table[["gender", "cluster"]]
    tt = {}
    if len(cs) and "fencer_name" in cs.columns:
        c2 = cs[(cs.fencer_name.map(typed["gender"]) == g) & (cs.fencer_name.map(typed["cluster"]) == ca) & (cs.opponent_name.map(typed["cluster"]) == cb) & (cs.opponent_name.map(typed["gender"]) == g)]
        sc = c2[c2.scored.astype(str).str.lower().isin(["true", "1", "1.0"])]
        dist = sc.action_type.dropna().astype(str).value_counts()
        tt["clip_stats"] = dict(n_scored=int(len(sc)), n_clips_typeA_involved=int(c2.clip_id.nunique()), sufficient=bool(len(sc) >= min_clips),
                                scored_with={k: int(v) for k, v in dist.items()}, scored_with_pct={k: round(float(v) / max(len(sc), 1), 3) for k, v in dist.items()},
                                hit_by={k: int(v) for k, v in c2[~c2.index.isin(sc.index)].action_type.dropna().astype(str).value_counts().items()})
    if len(tax):
        man = C["man"].set_index("clip_id")
        ids = tax.index.intersection(man.index)
        mm = man.loc[ids]
        scorer = np.where(mm.touch == "left", mm.fotl_name, mm.fotr_name); other = np.where(mm.touch == "left", mm.fotr_name, mm.fotl_name)
        sc_ok = (pd.Series(scorer, index=ids).map(typed["cluster"]) == ca) & (pd.Series(scorer, index=ids).map(typed["gender"]) == g) & (pd.Series(other, index=ids).map(typed["cluster"]) == cb)
        tsel = tax.loc[ids[sc_ok.values]]
        dist = tsel.action_type.dropna().astype(str).value_counts()
        tt["taxonomy"] = dict(n_scored=int(len(tsel)), sufficient=bool(len(tsel) >= min_clips), scored_with={k: int(v) for k, v in dist.items()},
                              footwork={k: int(v) for k, v in tsel.footwork.dropna().astype(str).value_counts().items()} if "footwork" in tsel else {})
    return dict(gender=g, gender_es=GENDER_ES.get(g, g), type_a=dict(cluster=ca, name=m["names"][ca], size=m["sizes"].get(ca)),
                type_b=dict(cluster=cb, name=m["names"][cb], size=m["sizes"].get(cb)), same_type=same,
                n_bouts=int(len(sel)) if not same else int(len(sel) // 2), n_rows=int(len(sel)), n_population_rows=int(len(pop)),
                type_a_record=P_sel, population=P_pop, patterns=patterns, winners_vs_losers=wl, touch_types=tt,
                note=("A y B son del MISMO tipo: cada asalto cuenta dos veces (una por cada lado) y el win rate es 50% por construccion; "
                      "lo informativo son los patrones condicionales y 'ganadores vs perdedores'." if same else None),
                elapsed_s=round(time.time() - t0, 2))


def what_worked_markdown(w: dict) -> str:
    ta, tb = w["type_a"], w["type_b"]
    P, Q = w["type_a_record"], w["population"]
    def pc(x, nd=0):
        return "n/d" if x is None else f"{100 * x:.{nd}f}%"
    L = [f"## Patrones retrospectivos: grupo '{ta['name']}' (A, {ta['size']} tiradores) frente a '{tb['name']}' (B, {tb['size']}) — {w['gender_es']}",
         f"Asaltos A-B: {w['n_bouts']} ({w['n_rows']} filas asalto x tirador); poblacion de referencia: {w['n_population_rows']} filas del mismo genero.",
         (f"_{w['note']}_" if w.get("note") else ""),
         f"- Win rate del tipo A: {pc(P.get('bout_win_pct'))} de asaltos, {pc(P.get('touch_win_pct'), 1)} de tocados (poblacion: {pc(Q.get('bout_win_pct'))} / {pc(Q.get('touch_win_pct'), 1)}).", ""]
    L += _patterns_table(w["patterns"])
    wl = w["winners_vs_losers"]
    L += ["", "Ganadores vs perdedores de tipo A en estos asaltos (medias por asalto):", "| rasgo | ganadores | perdedores |", "|---|---|---|"]
    lab = dict(first_scorer_pct="marca primero", start5_for="tocados en los 5 primeros", close5_for="tocados en los 5 ultimos", streak_own_max="racha propia max",
               streak_opp_max="racha concedida max", press_for="tocados bajo presion", max_deficit_overcome="mayor desventaja remontada", hot_for="tocados en momentos calientes")
    for k, v in wl.items():
        fmt = (lambda x: "n/d" if x is None else (f"{100 * x:.0f}%" if k == "first_scorer_pct" else f"{x:.2f}"))
        L.append(f"| {lab.get(k, k)} | {fmt(v['winners'])} | {fmt(v['losers'])} |")
    tt = w["touch_types"]
    L.append("")
    for src, d in tt.items():
        if d["n_scored"] == 0:
            L.append(f"- Tipos de tocado ({src}): sin clips procesados de tipo A marcando a tipo B.")
        elif not d["sufficient"]:
            L.append(f"- Tipos de tocado ({src}): solo {d['n_scored']} tocados procesados (< 10), no se agrega: " + ", ".join(f"{k} x{v}" for k, v in d["scored_with"].items()))
        else:
            L.append(f"- Tipos de tocado con los que el tipo A marco al tipo B ({src}, n={d['n_scored']}): " + ", ".join(f"{k} {100 * v / d['n_scored']:.0f}%" for k, v in d["scored_with"].items()))
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------------ 4. enrich_preview
def enrich_preview(preview: dict, k_similar: int = 5, max_bouts: int = 8, man: pd.DataFrame | None = None, T: Typology | None = None) -> dict:
    """Devuelve una COPIA del dict de matchup.preview con `reference_bouts`, `reference_markdown`, `what_worked`,
    `what_worked_markdown` y una clave extra en `keys` (la mejor referencia). No toca el repo."""
    p = dict(preview)
    a, b = p["a"], p["b"]
    T = ctx(man, T)["T"]
    rb = reference_bouts(a, b, k_similar=k_similar, max_bouts=max_bouts, man=man, T=T)
    p["reference_bouts"] = rb
    p["reference_markdown"] = reference_markdown(rb, T=T)
    ta, tb = (p.get("A") or {}).get("type") or rb["A"]["type"], (p.get("B") or {}).get("type") or rb["B"]["type"]
    if ta and tb and ta.get("gender") == tb.get("gender"):
        ww = what_worked(ta, tb, man=man, T=T)
        p["what_worked"] = ww; p["what_worked_markdown"] = what_worked_markdown(ww)
    else:
        p["what_worked"] = None; p["what_worked_markdown"] = ""
    best = (rb["sections"]["like_a_beat_b"] or rb["sections"]["like_a_beat_type_b"] or [None])[0]
    if best:
        st = best["story"]
        key = (f"Referencia: {_short(best['x'])} (perfil parecido a {_short(a)}) gano {best['score']} a {_short(best['y'])} en {best['tournament']['city'] or best['tournament']['id']} {best['year'] or ''}"
               + (f": {'; '.join(st['facts'][:3])}." if st["facts"] else "."))
        p["keys"] = list(p.get("keys", [])) + [key]
    return p


# ------------------------------------------------------------------------------------------------------ CLI / prueba
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if math.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Series, pd.DataFrame)):
        return _jsonable(o.to_dict())
    if o is pd.NaT or o is None:
        return None
    return o if isinstance(o, (str, int, bool)) else str(o)


if __name__ == "__main__":
    pairs = [("Alice Volpi", "Lee Kiefer"), ("Leonie Ebert", "Alice Volpi"), ("Alessio Foconi", "Daniele Garozzo")]
    if len(sys.argv) >= 3:
        pairs = [(sys.argv[1], sys.argv[2])]
    OUT.mkdir(parents=True, exist_ok=True)
    C = ctx()
    print(f"contexto cargado en {C['elapsed_s']}s: {len(C['bt'])} asaltos, {len(C['T'].table)} tiradores tipados, {len(C['cs'])} filas clip_stats, {len(C['tax'])} taxonomy")
    for x, y in pairs:
        t0 = time.time()
        res = reference_bouts(x, y)
        md = reference_markdown(res)
        ww = what_worked(res["A"]["type"], res["B"]["type"]) if res["A"]["type"] and res["B"]["type"] else None
        slug = f"crossref_{x.split()[-1]}_{y.split()[-1]}".lower()
        (OUT / f"{slug}.json").write_text(json.dumps(_jsonable(dict(reference_bouts=res, what_worked=ww)), ensure_ascii=False, indent=1), encoding="utf-8")
        (OUT / f"{slug}.md").write_text(md + "\n\n" + (what_worked_markdown(ww) if ww else ""), encoding="utf-8")
        S = res["sections"]
        print(f"{slug}: directos {len(S['direct'])}, parecidos->B {len(S['like_a_beat_b'])}, parecidos->tipoB {len(S['like_a_beat_type_b'])}, "
              f"A perdio vs tipoB {len(S['a_lost_to_type_b'])}; what_worked n_bouts={ww['n_bouts'] if ww else 'n/d'} ({time.time() - t0:.1f}s)")
