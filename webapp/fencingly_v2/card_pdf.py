"""card_pdf.py -- FICHA VERTICAL (A4 portrait, pensada para movil) de un tirador de florete.

    from card_pdf import build_card, card_markdown
    build_card("Alice Volpi", man, "out/card_volpi.pdf", opponent="Lee Kiefer", data_version={"json_fetched": "2023-06-30", "n_clips": 54})
    md = card_markdown("Alice Volpi", man, opponent="Lee Kiefer", data_version=...)

Paginas: 1 identidad (nombre, pais, mano, edad, altura, tipo, KPIs, percentiles) · 2 puntos fuertes/debiles y momentum ·
3 video (pista, distancia, acciones; aviso si no hay clips) · 4 rivales (+ matchup opcional `opponent=`).
Pie en TODAS: 'datos hasta <json_fetched> · generado <hoy>' (+ n_clips). Paleta unica, una columna, sin solapes.
"""
from __future__ import annotations
import math, os, sys, textwrap, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("FENCINGLY_WORK", "work"))
from . import fencer_stats as FS  # noqa: E402
from .typology import Typology, video_traits, load_fie_attributes, GENDER_ES  # noqa: E402
from . import matchup as MU  # noqa: E402
from . import bout_formats as BF
from .psychology import reporting_manifest, scoped_profile, SCOPE_COLUMNS

# ---- paleta
C_INK, C_ACC, C_ACC2, C_GREY, C_BG, C_LINE = "#1b2a41", "#c1121f", "#2a9d8f", "#6c757d", "#f4f6f8", "#d9dee3"
C_GOOD, C_BAD, C_MID = "#2a9d8f", "#c1121f", "#8d99ae"
PAGE = (8.27, 11.69)  # A4 portrait (pulgadas)
HAND_ES = {"R": "diestro/a", "L": "zurdo/a"}
GENDER_PERSON = {"F": "femenino", "M": "masculino"}  # para la linea de identidad (GENDER_ES = 'mujeres'/'hombres' es para grupos)
PCT_LABEL_SHORT = {
    "touch_win_pct": "% tocados ganados", "bout_win_pct": "% asaltos ganados", "p_after_score": "P(marca | marco)", "p_after_concede": "P(marca | recibio)",
    "p_after_2conceded": "corte de rachas", "p_leading": "P(marca | delante)", "p_trailing": "P(marca | detras)", "lift_after_concede": "cambio tras recibir",
    "lift_after_2conceded": "corta rachas (lift)", "lift_after_score": "rachosidad", "streak_own_mean": "racha propia media", "streak_opp_mean": "racha concedida (menos=mejor)",
    "hot_share": "% en momentos calientes", "press_share": "% bajo presion", "start_share": "% arranque (5 prim.)", "close_share": "% cierre (5 ult.)",
    "comeback_rate": "tasa de remontada", "collapse_rate": "tasa de derrumbe (menos=mejor)", "win_pct_behind_mid": "% victorias por detras a mitad",
    "first_scorer_pct": "% marca primero", "last_scorer_pct": "% marca el ultimo", "mean_margin": "margen medio",
}
PCT_SHOW = ["touch_win_pct", "bout_win_pct", "press_share", "hot_share", "lift_after_concede", "lift_after_score", "lift_after_2conceded",
            "comeback_rate", "collapse_rate", "win_pct_behind_mid", "start_share", "close_share", "first_scorer_pct", "last_scorer_pct",
            "streak_own_mean", "streak_opp_mean"]


def _pct(x, nd=0):
    return "n/d" if not _nn(x) else f"{100 * x:.{nd}f}%"


def _nn(x):
    try:
        return x is not None and bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def _number(x, spec=".2f"):
    return format(float(x), spec) if _nn(x) else "n/d"


def _video_observations(clips, min_clips=30):
    if len(clips) < min_clips:
        return None
    def numeric(col):
        return pd.to_numeric(clips[col], errors="coerce") if col in clips else pd.Series(dtype=float)
    def rate(col):
        values = clips[col].map(BF.truth).dropna() if col in clips else pd.Series(dtype=float)
        return float(values.mean()) if len(values) else None
    actions = clips.action_type.dropna().value_counts() if "action_type" in clips else pd.Series(dtype=int)
    return dict(n_clips=clips.clip_id.nunique(), initiative_rate=rate("initiative"), parry_rate=rate("parry"),
                lunge_rate=None, dist_prep_m=numeric("dist_prep_m").median(), v_peak_fwd_ms=numeric("v_peak_fwd_ms").median(),
                ground_gained_m=numeric("ground_gained_m").mean(), height_est_m=numeric("height_est_m").median(),
                actions=", ".join(f"{key} ({value})" for key, value in actions.head(5).items()),
                note="Estimaciones de clips; sin validacion independiente ni confianza calibrada.")


def _observed_matchup(name, opponent, man):
    other = FS.resolve_name(man, opponent)
    fb = FS.fencer_bouts(man)
    bouts = fb[fb.fencer.eq(name) & fb.opponent.eq(other)]
    a = FS.aggregate(bouts)
    last = bouts.sort_values(["year", "tournament_id"]).iloc[-1] if len(bouts) else None
    h = dict(bouts=len(bouts), won_a=a["bouts_won"], won_b=a["bouts_lost"], n_evaluable=a["n_bouts_decided"],
             touches_a=a["touches_for"], touches_b=a["touches_against"],
             last=dict(tournament=last.tournament_id, score=last.score) if last is not None else None)
    return dict(a=name, b=other, h2h=h, B=dict(type=None, hand=None, height=None, overall=FS.aggregate(fb[fb.fencer.eq(other)])),
                keys=[f"Observaciones de muestra: {len(bouts)} grupos, {a['n_bouts_decided']} resultados evaluables; no se predice un ganador.",
                      "Puntos atribuibles al intervalo observado; los relevos no producen una victoria del equipo."],
                round_note="Sin resultado oficial no se infiere victoria final. Formatos y alcances deben revisarse por separado.")


# ------------------------------------------------------------------------------------------------------ datos de la ficha
def card_data(name: str, man: pd.DataFrame, opponent: str | None = None, T: Typology | None = None, cs: pd.DataFrame | None = None) -> dict:
    man = reporting_manifest(man)
    cs = getattr(T, 'cs', None) if cs is None else cs
    if cs is None and (WORK / 'clip_stats.csv').is_file():
        cs = pd.read_csv(WORK / 'clip_stats.csv', low_memory=False)
    prof = scoped_profile(man, name)
    name = prof["name"]
    observed = man[man.fotl_name.eq(name) | man.fotr_name.eq(name)].copy()
    if observed.clip_id.notna().all():
        observed = observed.drop_duplicates('clip_id')
    labels = observed[observed.touch.isin(['left', 'right'])]
    own_side = np.where(labels.fotl_name.eq(name), 'left', 'right')
    prof['observed_clips'] = dict(n_clips=len(observed), n_evaluable=len(labels),
                                  touch_clip_rate=float(labels.touch.eq(own_side).mean()) if len(labels) else None, source='manifest_label')
    fie = load_fie_attributes(WORK / 'fie_attributes.csv') if (WORK / 'fie_attributes.csv').is_file() else pd.DataFrame()
    f = fie.loc[name] if name in fie.index else None
    try:
        ftype = T.fencer_type(name) if T is not None and getattr(T, 'reporting_validated', False) else None
    except KeyError:
        ftype = None
    try:
        sim = T.similar_fencers(name, 5) if ftype is not None else None
    except KeyError:
        sim = None
    clips = cs[cs.fencer_name.eq(name)].copy() if cs is not None and 'fencer_name' in cs else pd.DataFrame(columns=['clip_id', 'fencer_name'])
    clips = clips[clips.clip_id.map(BF.present).astype(bool)].drop_duplicates('clip_id') if 'clip_id' in clips else clips.iloc[:0]
    vt = _video_observations(clips)
    mu = _observed_matchup(name, opponent, man) if opponent else None
    genders = man.loc[man.fotl_name.eq(name) | man.fotr_name.eq(name), 'gender'].dropna().unique()
    gender = {'female': 'F', 'male': 'M', 'F': 'F', 'M': 'M'}.get(genders[0]) if len(genders) == 1 else None
    ident = dict(name=name, country=(f.get('country') if f is not None and isinstance(f.get('country'), str) else None),
                 hand=(f.get('hand') if f is not None and isinstance(f.get('hand'), str) else None),
                 age=(int(f.get('age')) if f is not None and _nn(f.get('age')) else None),
                 birth=(str(f.get('date'))[:10] if f is not None and isinstance(f.get('date'), str) else None),
                 height=(float(f.get('height')) if f is not None and _nn(f.get('height')) else None),
                 height_video=(vt.get('height_est_m') if vt and _nn(vt.get('height_est_m')) else None), gender=gender)
    notes = ['Observaciones de muestra; resultados solo con evidencia. No se entrena ni se reconstruye una tipologia al generar la ficha.',
             'Video: mediciones estimadas; CSV/extraccion legacy no revalidan deteccion ni confidence calibrada. Minimo: 30 clips unicos.']
    return dict(name=name, profile=prof, ident=ident, type=ftype, similar=sim, video=vt, clips=clips, matchup=mu,
                notes=notes, n_evaluable=prof['n_evaluable'], by_scope=prof['by_scope'])


# ------------------------------------------------------------------------------------------------------ primitivas de dibujo
def _page(title: str, page_no: int, footer: str, subtitle: str | None = None):
    fig = plt.figure(figsize=PAGE)
    fig.patch.set_facecolor("white")
    fig.add_artist(FancyBboxPatch((0.0, 0.94), 1.0, 0.06, boxstyle="square,pad=0", transform=fig.transFigure, color=C_INK))
    fig.text(0.05, 0.965, title, color="white", fontsize=17, fontweight="bold", va="center")
    if subtitle:
        fig.text(0.95, 0.965, subtitle, color="#cfd8e3", fontsize=9, va="center", ha="right")
    fig.text(0.05, 0.022, footer, color=C_GREY, fontsize=7.5, va="center")
    fig.text(0.95, 0.022, f"pag. {page_no}/4", color=C_GREY, fontsize=7.5, va="center", ha="right")
    fig.add_artist(plt.Line2D([0.05, 0.95], [0.04, 0.04], transform=fig.transFigure, color=C_LINE, lw=0.8))
    return fig


def _box(fig, x, y, w, h, value, label, color=C_INK, vsize=17):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004", transform=fig.transFigure, facecolor=C_BG, edgecolor=C_LINE, lw=0.8))
    fig.text(x + w / 2, y + h * 0.60, value, ha="center", va="center", fontsize=vsize, fontweight="bold", color=color)
    fig.text(x + w / 2, y + h * 0.22, label, ha="center", va="center", fontsize=7.5, color=C_GREY)


def _section(fig, y, text):
    fig.text(0.05, y, text.upper(), fontsize=9.5, fontweight="bold", color=C_ACC)
    fig.add_artist(plt.Line2D([0.05, 0.95], [y - 0.008], transform=fig.transFigure, color=C_LINE, lw=0.8))


def _wrap_lines(items, width=95, bullet="- "):
    out = []
    for it in items:
        w = textwrap.wrap(it, width)
        out += [bullet + w[0]] + ["  " + l for l in w[1:]] if w else []
    return out


def _text_block(fig, x, y_top, lines, fontsize=8.6, lh=0.0165, color=C_INK, max_lines=None):
    if max_lines:
        lines = lines[:max_lines]
    for i, l in enumerate(lines):
        fig.text(x, y_top - i * lh, l, fontsize=fontsize, color=color, va="top", family="DejaVu Sans")
    return y_top - len(lines) * lh


# ------------------------------------------------------------------------------------------------------ paginas
def _page1(pdf, D, footer):
    p, a, pc, idn, ft = D["profile"], D["profile"]["summary"], D["profile"]["percentiles"], D["ident"], D["type"]
    fig = _page(D["name"], 1, footer, subtitle="FICHA DE TIRADOR · florete")
    # identidad
    y = 0.905
    parts = [f"Pais: {idn['country'] or 'n/d'}", f"Mano: {HAND_ES.get(idn['hand'], 'n/d')}", f"Edad: {idn['age'] if idn['age'] is not None else 'n/d'}" + (f" ({idn['birth'][:4]})" if idn['birth'] else ""),
             f"Altura: {f'{idn['height']:.0f} cm' if idn['height'] else (f'~{100 * idn['height_video']:.0f} cm (video)' if idn['height_video'] else 'n/d')}",
             f"Genero: {GENDER_PERSON.get(idn['gender'], GENDER_ES.get(idn['gender'], 'n/d'))}"]
    fig.text(0.05, y, "   ·   ".join(parts), fontsize=9.5, color=C_INK, va="top")
    # tipo
    y -= 0.03
    fig.add_artist(FancyBboxPatch((0.05, y - 0.075), 0.90, 0.075, boxstyle="round,pad=0.004", transform=fig.transFigure, facecolor="#fff5f5", edgecolor=C_ACC, lw=1.0))
    if ft:
        fig.text(0.07, y - 0.012, "TIPO DE TIRADOR", fontsize=7.5, color=C_ACC, va="top", fontweight="bold")
        fig.text(0.07, y - 0.030, ft["cluster_name"], fontsize=13, color=C_INK, va="top", fontweight="bold")
        desc = ", ".join(ft["own_descriptors"]) or "sin rasgo dominante"
        vdesc = (" · video: " + ", ".join(ft["video_descriptors"])) if ft["video_descriptors"] else ""
        fig.text(0.07, y - 0.052, textwrap.shorten(f"Rasgos propios: {desc}{vdesc}", 120), fontsize=8.5, color=C_GREY, va="top")
        fig.text(0.93, y - 0.012, f"grupo de {ft['cluster_size']} {GENDER_ES.get(ft['gender'], '')}", fontsize=7.5, color=C_GREY, va="top", ha="right")
    else:
        fig.text(0.07, y - 0.03, "Tipologia no verificada para este informe; no se recalcula al generar la ficha", fontsize=10, color=C_GREY, va="top")
    # KPIs
    y -= 0.10
    _section(fig, y, "Indicadores clave")
    y -= 0.075
    observed = p['observed_clips']
    kp = [(_pct(observed['touch_clip_rate']), f"clips a favor (n={observed['n_evaluable']})", C_INK),
          (_pct(a['bout_win_pct']), f"resultado final (n={a['n_bouts_decided']})", C_INK),
          (f"{a['touches']}", f"puntos atribuibles · {a['n_bouts_touches']} grupos", C_INK),
          (f"{a['comebacks']} / {a['bouts_trailed3']}" if a['bouts_trailed3'] else 'n/d', f"remontadas (evaluable={a['n_bouts_comeback_eligible']})", C_INK),
          (_pct(a['press_share']), f"puntos cerca del objetivo (n={a['press_n']})", C_INK), (_number(a['mean_margin'], '+.1f'), 'margen final evaluable', C_INK)]
    w, h, gap = 0.28, 0.062, 0.03
    for i, (v, l, c) in enumerate(kp):
        r, cidx = divmod(i, 3)
        _box(fig, 0.05 + cidx * (w + gap), y - r * (h + 0.012), w, h, v, l, c, vsize=15 if len(v) < 10 else 12)
    # percentiles
    y -= 0.11
    _section(fig, y, f"Referencia descriptiva (n={p['population_size']}); no capacidad certificada")
    items = [(PCT_LABEL_SHORT.get(k, k), pc[k]) for k, _, hib in FS.PCT_METRICS if k in pc and k in PCT_SHOW]
    ax = fig.add_axes([0.36, 0.07, 0.58, y - 0.10])
    labels = [l for l, _ in items][::-1]; vals = [v for _, v in items][::-1]
    if items:
        ax.barh(labels, vals, color=C_MID, height=0.65)
        for i, v in enumerate(vals):
            inside = v > 88
            ax.text(v - 1.5 if inside else v + 1.5, i, f"{v:.0f}", va="center", ha="right" if inside else "left", fontsize=7.5, color="white" if inside else C_INK)
        ax.axvline(50, color=C_GREY, ls="--", lw=0.8); ax.set_xlim(0, 105); ax.tick_params(axis="y", labelsize=8.2); ax.tick_params(axis="x", labelsize=7.5)
    else:
        ax.axis('off')
        details = ["Sin percentiles comparables. Evidencia por alcance:", ""]
        for block in D['by_scope']:
            text = ' / '.join(str(block[col]) for col in SCOPE_COLUMNS)
            details.extend(textwrap.wrap(f"{text}: {block['n_bouts']} grupos, resultados evaluables={block['n_bouts_decided']}.", 52))
            details.append('')
        ax.text(0, 1, '\n'.join(details), transform=ax.transAxes, va='top', fontsize=8, color=C_GREY)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    pdf.savefig(fig); plt.close(fig)


def _page2(pdf, D, footer):
    p, a, pc, b, mo = D["profile"], D["profile"]["summary"], D["profile"]["percentiles"], D["profile"]["population_baseline"], D["profile"]["momentum"]
    fig = _page("Observaciones de muestra", 2, footer, subtitle=D["name"])
    strong = [(PCT_LABEL_SHORT.get(k, k), pc[k], a[k], k) for k, lab, hib in FS.PCT_METRICS if k in pc and pc[k] >= 75]
    weak = [(PCT_LABEL_SHORT.get(k, k), pc[k], a[k], k) for k, lab, hib in FS.PCT_METRICS if k in pc and pc[k] <= 25]
    def fmt(v, k):
        return _number(v) if k.startswith("streak") or k == "mean_margin" else _pct(v, 1)
    y = 0.905
    _section(fig, y, "Valores altos en la referencia compatible (descriptivos)")
    lines = _wrap_lines([f"{lab}: {fmt(v, k)} (pct {pcv:.0f})" for lab, pcv, v, k in strong] or ["ninguno destacado"], 100)
    y = _text_block(fig, 0.05, y - 0.02, lines, max_lines=8, color=C_GOOD) - 0.025
    _section(fig, y, "Valores bajos en la referencia compatible (descriptivos)")
    lines = _wrap_lines([f"{lab}: {fmt(v, k)} (pct {pcv:.0f})" for lab, pcv, v, k in weak] or ["ninguno destacado"], 100)
    y = _text_block(fig, 0.05, y - 0.02, lines, max_lines=8, color=C_BAD) - 0.025
    # momentum
    _section(fig, y, "Momentum: P(marcar el siguiente | condicion) vs poblacion")
    hgt = 0.17
    ax = fig.add_axes([0.08, y - 0.03 - hgt, 0.87, hgt])
    keys = [("p_after_score", "tras marcar"), ("p_after_concede", "tras recibir"), ("p_after_2conceded", "tras 2 recibidos"), ("p_leading", "por delante"), ("p_trailing", "por detras"), ("p_tied", "empate")]
    x = np.arange(len(keys))
    if any(_nn(mo.get(k)) for k, _ in keys):
        ax.bar(x - 0.2, [100 * (mo.get(k) if _nn(mo.get(k)) else np.nan) for k, _ in keys], 0.4, color=C_ACC, label=D["name"])
        ax.bar(x + 0.2, [100 * (b.get(k) if _nn(b.get(k)) else np.nan) for k, _ in keys], 0.4, color=C_MID, label="referencia descriptiva")
        for i, (k, _) in enumerate(keys):
            if _nn(mo.get(k)):
                ax.text(i - 0.2, 100 * mo[k] + 0.6, f"{100 * mo[k]:.0f}", ha="center", fontsize=7.5, color=C_INK)
        ax.set_xticks(x); ax.set_xticklabels([l for _, l in keys], fontsize=8); ax.set_ylim(0, 105); ax.axhline(50, color=C_GREY, ls="--", lw=0.8)
        ax.legend(fontsize=7.5, loc="upper right", frameon=False); ax.tick_params(axis="y", labelsize=7.5)
    else:
        ax.axis('off')
        ax.text(0, 1, 'Sin cuota agregada comparable entre estratos.\nLos huecos y dobles no generan transiciones.\nLas observaciones por alcance se conservan en los datos del perfil.', transform=ax.transAxes, va='top', fontsize=8.5, color=C_GREY)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    y = y - 0.03 - hgt - 0.045
    pm = mo["permutation"]
    txt = (f"Rachas con trayectoria conocida: media propia {_number(a['streak_own_mean'])}, rival {_number(a['streak_opp_mean'])}; grupos evaluables={a['n_bouts_path']}. "
           f"Transiciones: tras marcar n={a['n_after_score']}, tras recibir n={a['n_after_concede']}. No son medidas psicologicas.")
    if pm.get("n_bouts"):
        txt += f" Permutacion descriptiva: {pm['n_bouts']} grupos, {pm.get('n_touches', 0)} tocados simples de orden conocido; z={_number(pm.get('z'), '+.2f')}, p={_number(pm.get('p_value'), '.3f')}."
    y = _text_block(fig, 0.05, y, textwrap.wrap(txt, 105), fontsize=8.2) - 0.01
    # fases + tendencia anual (dos ejes lado a lado)
    _section(fig, y, "Fases del asalto y evolucion por ano")
    hgt = max(0.10, y - 0.03 - 0.075)
    ax1 = fig.add_axes([0.08, 0.075, 0.40, hgt]); ax2 = fig.add_axes([0.57, 0.075, 0.38, hgt])
    ph = [("start_share", "5 prim."), ("third1_share", "1/3"), ("third2_share", "2/3"), ("third3_share", "3/3"), ("close_share", "5 ult."), ("press_share", "presion"), ("hot_share", "calientes")]
    vals = [100 * (a.get(k) if _nn(a.get(k)) else np.nan) for k, _ in ph]
    if any(np.isfinite(v) for v in vals):
        ax1.bar([l for _, l in ph], vals, color=C_MID)
        ax1.axhline(50, color=C_GREY, ls="--", lw=0.8); ax1.set_ylim(0, 105); ax1.set_xlim(-0.6, len(ph) - 0.4)
        ax1.tick_params(axis="x", labelsize=6.5, rotation=30); ax1.tick_params(axis="y", labelsize=7.5)
        ax1.set_title("Cuota de puntos por ventana evaluable", fontsize=8, color=C_INK)
    else:
        ax1.axis('off')
        ax1.text(0, 1, f"Fases sin cuota agregada evaluable.\nGrupos completos para fases: {a['n_bouts_phase']}.\nInicio: n={a['start_n']} puntos; cierre: n={a['close_n']}.\nConsultar el desglose por alcance.", transform=ax1.transAxes, va='top', fontsize=8, color=C_GREY)
    yrs = [r for r in p["by_year"] if r["year"] is not None and r["touches"] > 0 and _nn(r.get('touch_win_pct'))]
    xp = np.arange(len(yrs))
    ax2.bar(xp, [100 * r["touch_win_pct"] for r in yrs], color=C_ACC2)
    for i, r in enumerate(yrs):
        ax2.text(i, 100 * r["touch_win_pct"] + 1, f"n={r['touches']}", ha="center", fontsize=5.8, color=C_INK)
    labels = [_number(r['year'], '.0f') + '\n' + {'female': 'F', 'male': 'M', 'unknown': '?'}.get(r.get('gender'), '?') + '/' + {'individual_5': '5', 'individual_15': '15', 'team_relay': 'rel'}.get(r.get('bout_format'), '?') + '/' + {'individual': 'ind', 'relay': 'rel', 'observed_segment': 'seg'}.get(r.get('statistics_scope'), '?') for r in yrs]
    ax2.set_xticks(xp); ax2.set_xticklabels(labels, fontsize=5.8, rotation=40, ha='right')
    ax2.axhline(50, color=C_GREY, ls="--", lw=0.8); ax2.set_ylim(0, 105); ax2.set_xlim(-0.7, max(len(yrs) - 0.3, 0.7)); ax2.tick_params(axis="y", labelsize=7.5)
    ax2.set_title("Cuota de puntos por ano / genero / alcance", fontsize=7.5, color=C_INK)
    for ax in (ax1, ax2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    pdf.savefig(fig); plt.close(fig)


def _draw_piste(ax):
    try:
        from fencingly_v2 import piste_viz as PV
        PV.draw_piste(ax, width_m=1.5, mode="relative", labels=True, equal=False)
    except Exception:  # noqa: BLE001
        ax.add_patch(plt.Rectangle((-7, -0.75), 14, 1.5, facecolor="#e9ecef", edgecolor=C_INK))
        for x in (-7, -5, -3, -2, 0, 2, 3, 5, 7):
            ax.plot([x, x], [-0.75, 0.75], color=C_INK, lw=0.8)
        ax.set_xlim(-7.5, 7.5); ax.set_ylim(-1.5, 1.5)


def _page3(pdf, D, footer):
    fig = _page("Video: pista, distancia y acciones", 3, footer, subtitle=D["name"])
    clips, vt = D["clips"], D["video"]
    n = int(len(clips))
    y = 0.905
    if n < 30 or vt is None:
        fig.add_artist(FancyBboxPatch((0.05, 0.55), 0.90, 0.20, boxstyle="round,pad=0.006", transform=fig.transFigure, facecolor=C_BG, edgecolor=C_LINE))
        fig.text(0.5, 0.67, f"{n} clips unicos con estadisticas de video (minimo 30)", ha="center", fontsize=13, color=C_INK, fontweight="bold")
        fig.text(0.5, 0.62, "Los conteos de clips se conservan; no se resumen rasgos con una muestra inferior al minimo.", ha="center", fontsize=8.5, color=C_GREY, wrap=True)
        fig.text(0.5, 0.59, "Mas clips no certifican deteccion: acciones y medidas son estimaciones y requieren validacion independiente.", ha="center", fontsize=8.5, color=C_GREY)
        pdf.savefig(fig); plt.close(fig); return
    warn = "Medidas estimadas; revisar extraccion legacy y procedencia. Confianza no calibrada."
    nt = int(clips.tournament_id.nunique()) if "tournament_id" in clips else 0
    _section(fig, y, f"{n} clips unicos procesados en {nt} torneos")
    fig.text(0.05, y - 0.022, warn, fontsize=7.5, color=C_GREY, va='top')
    y -= 0.09
    num = lambda c: pd.to_numeric(clips[c], errors="coerce") if c in clips else pd.Series(dtype=float)
    kp = [(_pct(vt.get("initiative_rate")), "iniciativa (inicia la frase)"), (f"{num('dist_prep_m').median():.2f} m" if num("dist_prep_m").notna().any() else "n/d", "distancia de preparacion (mediana)"),
          (f"{num('v_peak_fwd_ms').median():.1f} m/s" if num("v_peak_fwd_ms").notna().any() else "n/d", "velocidad pico hacia delante"),
          (f"{num('ground_gained_m').mean():+.2f} m" if num("ground_gained_m").notna().any() else "n/d", "terreno ganado medio por frase"),
          (_pct(vt.get("parry_rate")), "frases con parada"), (_pct(vt.get("lunge_rate")), "frases con fondo/flecha")]
    w, h, gap = 0.28, 0.058, 0.03
    for i, (v, l) in enumerate(kp):
        r, cidx = divmod(i, 3)
        _box(fig, 0.05 + cidx * (w + gap), y - r * (h + 0.012), w, h, v, l, C_INK, vsize=13)
    y -= 0.10
    # pista: terreno ganado (inicio -> tocado) relativo a la posicion de guardia
    _section(fig, y, "Pista: desplazamiento de la guardia al tocado (0 = inicio de la frase, + = hacia el rival)")
    ax = fig.add_axes([0.06, y - 0.19, 0.88, 0.14])
    _draw_piste(ax)
    gg = num("ground_gained_m").dropna()
    if len(gg):
        rng = np.random.default_rng(0)
        jitter = rng.uniform(-0.5, 0.5, len(gg))
        sc = clips.loc[gg.index, "scored"].map(BF.truth) if "scored" in clips else pd.Series(None, index=gg.index, dtype=object)
        own, other, unknown = sc.eq(True), sc.eq(False), sc.isna()
        ax.scatter(gg[own], jitter[own.to_numpy()], s=28, color=C_GOOD, edgecolor="white", lw=0.5, label=f"etiqueta a favor ({int(own.sum())})", zorder=5)
        ax.scatter(gg[other], jitter[other.to_numpy()], s=28, color=C_BAD, edgecolor="white", lw=0.5, label=f"etiqueta en contra ({int(other.sum())})", zorder=5)
        ax.scatter(gg[unknown], jitter[unknown.to_numpy()], s=28, color=C_GREY, label=f"sin etiqueta ({int(unknown.sum())})", zorder=5)
        ax.axvline(float(gg.mean()), color=C_INK, lw=1.2, ls="--", zorder=6, label=f"media {gg.mean():+.2f} m")
        ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=False)
    ax.set_xlim(-8.9, 8.9); ax.set_yticks([]); ax.tick_params(axis="x", labelsize=7.5)  # +-8.9: las etiquetas MI FONDO / FONDO RIVAL (+-7.75 m) quedan dentro de la pagina
    y -= 0.27
    # distancia + acciones
    _section(fig, y, "Distancia (preparacion vs tocado) y tipos de accion")
    hgt = max(0.12, y - 0.04 - 0.075)
    ax1 = fig.add_axes([0.08, 0.075, 0.38, hgt]); ax2 = fig.add_axes([0.60, 0.075, 0.35, hgt])
    dp, dt = num("dist_prep_m").dropna(), num("dist_touch_m").dropna()
    if len(dp) or len(dt):
        bins = np.linspace(0, max(4.0, float(max(dp.max() if len(dp) else 0, dt.max() if len(dt) else 0))), 14)
        ax1.hist(dp, bins=bins, alpha=0.75, color=C_ACC2, label=f"preparacion (med {dp.median():.2f} m)")
        ax1.hist(dt, bins=bins, alpha=0.6, color=C_ACC, label=f"al tocado (med {dt.median():.2f} m)")
        ax1.set_ylim(0, ax1.get_ylim()[1] * 1.35)  # hueco para la leyenda (antes pisaba las barras mas altas)
        ax1.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax1.legend(fontsize=7, frameon=False, loc="upper right"); ax1.set_xlabel("m", fontsize=7.5); ax1.set_ylabel("frases", fontsize=7.5); ax1.tick_params(labelsize=7.5)
    ax1.set_title("distancia entre tiradores", fontsize=8.5, color=C_INK)
    acts = clips["action_type"].dropna().astype(str).value_counts() if "action_type" in clips else pd.Series(dtype=int)
    if len(acts):
        acts = acts.head(8)[::-1]
        ax2.barh([textwrap.shorten(str(k), 22) for k in acts.index], acts.values, color=C_INK, height=min(0.8, 0.15 * len(acts) + 0.1))
        for i, v in enumerate(acts.values):
            ax2.text(v + 0.02 * acts.values.max(), i, str(v), va="center", fontsize=7.5)
        ax2.set_xlim(0, acts.values.max() * 1.2); ax2.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))  # con 1 clip salian ticks 0.0..1.0 y el valor fuera
        ax2.set_ylim(-0.5, max(len(acts), 4) - 0.5)  # con 1-3 acciones la barra no llena todo el eje
        ax2.set_xlabel("frases", fontsize=7.5); ax2.tick_params(labelsize=7.5)
    ax2.set_title("tipo de accion (reglas)", fontsize=8.5, color=C_INK)
    for ax_ in (ax1, ax2):
        for s in ("top", "right"):
            ax_.spines[s].set_visible(False)
    pdf.savefig(fig); plt.close(fig)


def _page4(pdf, D, footer):
    p, mu, sim = D["profile"], D["matchup"], D["similar"]
    fig = _page("Rivales" + (f" y duelo vs {mu['b']}" if mu else ""), 4, footer, subtitle=D["name"])
    y = 0.905
    _section(fig, y, "Rivales: cuota de puntos atribuibles al intervalo (no resultado final)")
    hh = [h for h in p['h2h'] if _nn(h.get('touch_win_pct'))][:10][::-1]
    hgt = 0.26
    ax = fig.add_axes([0.42, y - 0.03 - hgt, 0.52, hgt])
    ax.barh([f"{textwrap.shorten(h['opponent'], 24)} ({h['touches_for']}-{h['touches_against']} pts)" for h in hh], [100 * h["touch_win_pct"] for h in hh],
            color=[C_GOOD if h["touch_win_pct"] >= 0.5 else C_BAD for h in hh])
    ax.axvline(50, color=C_GREY, ls="--", lw=0.8); ax.set_xlim(0, 85); ax.tick_params(axis="y", labelsize=7.8); ax.tick_params(axis="x", labelsize=7.5)
    for i, h in enumerate(hh):
        ax.text(100 * h["touch_win_pct"] + 0.8, i, f"{100 * h['touch_win_pct']:.0f}%", va="center", fontsize=7, color=C_INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("% tocados ganados", fontsize=7.5)
    y = y - 0.03 - hgt - 0.06
    if sim is not None and len(sim):
        _section(fig, y, "Tiradores parecidos (tipologia, mismo genero)")
        lines = [f"{n}: {r.cluster_name} · {_pct(r.touch_win_pct)} tocados · {r.country if isinstance(r.country, str) else 'n/d'} · dist. {r.distance:.2f}" for n, r in sim.iterrows()]
        y = _text_block(fig, 0.05, y - 0.02, _wrap_lines(lines, 100), fontsize=8.2) - 0.015
    if mu:
        h = mu["h2h"]
        _section(fig, y, f"Duelo: {mu['a']} vs {mu['b']}")
        record = f"{h['won_a']}-{h['won_b']}" if h.get('n_evaluable', 0) else 'n/d'
        head = f"Cara a cara: {h['bouts']} grupos, resultados {record} (n_evaluable={h.get('n_evaluable', 0)}), puntos {h['touches_a']}-{h['touches_b']}"
        if h["last"]:
            head += f" · ultimo {h['last']['tournament']} {h['last']['score']}"
        B = mu["B"]
        head2 = f"{mu['b']}: {(B['type'] or {}).get('cluster_name', 'tipo n/d')} · {HAND_ES.get(B['hand'], 'mano n/d')} · {f'{B['height']:.0f} cm' if B['height'] else 'altura n/d'} · {_pct(B['overall']['touch_win_pct'])} tocados"
        y = _text_block(fig, 0.05, y - 0.02, textwrap.wrap(head, 105) + textwrap.wrap(head2, 105), fontsize=8.4) - 0.008
        fig.text(0.05, y, "Claves del duelo", fontsize=9, fontweight="bold", color=C_INK, va="top"); y -= 0.02
        lines = []
        for i, k in enumerate(mu["keys"]):
            w = textwrap.wrap(k, 108)
            lines += [f"{i + 1}. {w[0]}"] + ["    " + l for l in w[1:]]
        y = _text_block(fig, 0.05, y, lines, fontsize=8.2, lh=0.0155, max_lines=22) - 0.01
        if y > 0.09:
            fig.text(0.05, y, mu["round_note"], fontsize=7, color=C_GREY, va="top", style="italic")
    else:
        _section(fig, y, "Duelo")
        fig.text(0.05, y - 0.03, "Sin rival seleccionado: elige un rival al generar la ficha para ver el cara a cara y las claves del duelo.", fontsize=8.5, color=C_GREY, va="top")
    pdf.savefig(fig); plt.close(fig)


# ------------------------------------------------------------------------------------------------------ API
def _footer(data_version: dict | None, n_clips: int) -> str:
    dv = data_version or {}
    # dataset_update.data_version() devuelve 'json_date' (ISO con hora); 'json_fetched' se mantiene por compatibilidad
    fetched = next((str(dv[k])[:10] for k in ('json_fetched', 'json_date') if BF.present(dv.get(k))), 'n/d')
    nc = int(dv['n_clips']) if _nn(dv.get('n_clips')) else n_clips
    return f"copia de datos consultada {fetched} · generado {time.strftime('%Y-%m-%d')} · {nc} registro{'s' if nc != 1 else ''} de clip · fencingly (privado)"


def build_card(name: str, man: pd.DataFrame, out_pdf: str | os.PathLike, opponent: str | None = None, data_version: dict | None = None,
               T: Typology | None = None, cs: pd.DataFrame | None = None) -> Path:
    D = card_data(name, man, opponent, T, cs)
    footer = _footer(data_version, len(D["clips"]))
    out_pdf = Path(out_pdf); out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_pdf) as pdf:
        _page1(pdf, D, footer); _page2(pdf, D, footer); _page3(pdf, D, footer); _page4(pdf, D, footer)
        pdf.infodict()["Title"] = f"Ficha {D['name']}"
    return out_pdf


def card_markdown(name: str, man: pd.DataFrame, opponent: str | None = None, data_version: dict | None = None, T: Typology | None = None, cs: pd.DataFrame | None = None) -> str:
    D = card_data(name, man, opponent, T, cs)
    p, a, idn = D['profile'], D['profile']['summary'], D['ident']
    observed = p['observed_clips']
    L = [f"# {D['name']} — observaciones de muestra", f"_{_footer(data_version, len(D['clips']))}_", '',
         f"Pais: {idn['country'] or 'n/d'} · Mano: {HAND_ES.get(idn['hand'], 'n/d')} · Edad: {_number(idn['age'], '.0f')} · Altura: {_number(idn['height'], '.0f')} cm", '',
         *D['notes'], '', '## Conteos y denominadores',
         f"- Clips etiquetados: {observed['n_evaluable']}/{observed['n_clips']}; cuota a favor {_pct(observed['touch_clip_rate'])} (fuente: etiqueta del manifiesto).",
         f"- Puntos atribuibles al intervalo: {a['touches']} en {a['n_bouts_touches']} grupos; cuota {_pct(a['touch_win_pct'])}.",
         f"- Resultados finales evaluables: {a['n_bouts_decided']} de {a['n_bouts']} grupos; cuota {_pct(a['bout_win_pct'])}; margen {_number(a['mean_margin'], '+.1f')}.",
         f"- Trayectorias con resultado para remontadas: {a['n_bouts_comeback_eligible']}; fases evaluables: {a['n_bouts_phase']}.",
         f"- Transiciones observadas: tras marcar {_pct(a['p_after_score'])} (n={a['n_after_score']}), tras recibir {_pct(a['p_after_concede'])} (n={a['n_after_concede']}).", '',
         '| arma | genero | formato | alcance | grupos | n_evaluable final | puntos | cuota puntos |', '|---|---|---|---|---|---|---|---|']
    for block in D['by_scope']:
        L.append('| ' + ' | '.join(str(block[col]) for col in SCOPE_COLUMNS) + f" | {block['n_bouts']} | {block['n_bouts_decided']} | {block['touches']} | {_pct(block['touch_win_pct'])} |")
    L += ['', '## Referencia descriptiva compatible']
    L += [f"- {PCT_LABEL_SHORT.get(key, key)}: p{_number(value, '.0f')} (n={p['metric_denominators'].get(key, 0)})" for key, value in p['percentiles'].items()]
    vt = D['video']
    L += ['', '## Video']
    if vt:
        L += [f"- {vt['n_clips']} clips unicos; medidas estimadas: iniciativa {_pct(vt.get('initiative_rate'))}, distancia preparacion {_number(vt.get('dist_prep_m'))} m, v pico {_number(vt.get('v_peak_fwd_ms'))} m/s.",
              f"- Candidatos de accion: {vt.get('actions') or 'n/d'}."]
    else:
        L += [f"- {len(D['clips'])} clips disponibles: minimo 30 clips unicos para resumir rasgos."]
    L += ['', '## Rivales frecuentes', '| rival | grupos | n_evaluable final | cuota puntos |', '|---|---|---|---|']
    L += [f"| {h['opponent']} | {h['bouts']} | {h.get('n_evaluable', 0)} | {_pct(h['touch_win_pct'])} |" for h in p['h2h'][:10]]
    if D['matchup']:
        L += ['', f"## Observaciones vs {D['matchup']['b']}", *D['matchup']['keys']]
    return '\n'.join(L)


if __name__ == "__main__":
    import fitz  # PyMuPDF, solo para renderizar a PNG y revisar
    man = FS.load_manifest(WORK / "manifest_foil.csv")
    out = WORK / "typology"; out.mkdir(parents=True, exist_ok=True)
    fetched = time.strftime("%Y-%m-%d", time.localtime((WORK / "manifest_foil.csv").stat().st_mtime))
    jobs = [("Alice Volpi", "Lee Kiefer"), ("Alessio Foconi", "Daniele Garozzo"), ("Leonie Ebert", None)]
    if len(sys.argv) > 1:
        jobs = [(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)]
    for nm, opp in jobs:
        t0 = time.time()
        slug = "card_" + nm.split()[-1].lower()
        observed = card_data(nm, man, opponent=opp)
        nclips = int(observed['clips'].clip_id.nunique()) if 'clip_id' in observed['clips'] else 0
        pdf = build_card(nm, man, out / f"{slug}.pdf", opponent=opp, data_version={"json_fetched": fetched, "n_clips": nclips})
        (out / f"{slug}.md").write_text(card_markdown(nm, man, opponent=opp, data_version={"json_fetched": fetched, "n_clips": nclips}), encoding="utf-8")
        doc = fitz.open(pdf)
        for i, page in enumerate(doc):
            page.get_pixmap(dpi=70).save(out / f"{slug}_p{i + 1}.png")
        print(f"{nm}: {pdf} ({len(doc)} paginas, {time.time() - t0:.1f}s)")
