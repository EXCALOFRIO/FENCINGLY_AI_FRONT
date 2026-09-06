"""Evalua los detectores automaticos contra el gold set anotado a ojo (gold_lote*_anotado.csv)."""
import sys, os, glob, json, warnings
sys.path.insert(0, r"C:\Users\x518636\AppData\Local\Temp\fencingly_review\repo")
os.environ.setdefault("FENCINGLY_WORK", r"C:\Users\x518636\AppData\Local\Temp\fencingly_review\work")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from fencingly_v2 import dataset as D, footwork as FW, armwork as AW, distance_control as DC, taxonomy_v2 as T2, rules_fie_v2 as R2, features as F

G = r"C:\Users\x518636\AppData\Local\Temp\fencingly_review\work\gold"
gold = pd.concat([pd.read_csv(p, dtype=str).fillna("?") for p in sorted(glob.glob(os.path.join(G, "gold_lote*_anotado.csv")))], ignore_index=True)
gold["clip_id"] = gold["clip_id"].str.strip()
meta = pd.read_csv(os.path.join(G, "gold_clips_all.csv"))
gold = gold.merge(meta, on="clip_id", how="inner")
print("clips anotados:", len(gold))

def norm_phase(p):
    p = str(p).strip().lower()
    m = {"fondo_carrera": "fondo", "fondo en carrera": "fondo", "paso_fondo": "fondo", "balestra_fondo": "fondo", "flecha": "flecha", "carrera": "paso_adelante",
         "cuerpo_a_cuerpo": "cuerpo_a_cuerpo", "recuperacion": "recuperacion", "guardia": "guardia", "paso_adelante": "paso_adelante", "paso_atras": "paso_atras", "fondo": "fondo", "nd": "?", "?": "?"}
    return m.get(p, p)

def norm_action(a):
    a = str(a).strip().lower().replace("-", "_").replace(" ", "_")
    m = {"ataque_simple": "ataque", "ataque_compuesto": "ataque", "atacante": "ataque", "ataque": "ataque", "ataque_en_preparacion": "ataque_en_preparacion",
         "parada_respuesta": "parada_respuesta", "contraataque": "contraataque", "remise": "remise", "punta_en_linea": "punta_en_linea", "simultaneo": "simultaneo", "indeterminado": "?", "?": "?"}
    return m.get(a, a)

rows = []
for _, g in gold.iterrows():
    npz = os.path.join(g.npz_dir, g.clip_id + ".npz")
    if not os.path.isfile(npz):
        continue
    s = D.load_sample(npz); row = g.to_dict()
    X, _, names, _ = D.to_features(s, context=False)
    out = {"clip_id": g.clip_id, "n_lights": g.n_valid_lights, "scorer": "L" if g.touch == "left" else "R"}
    # pies
    try:
        fw = FW.footwork_stats(s, row)
        out["auto_phase_L"], out["auto_phase_R"] = norm_phase(fw[0].get("phase_at_touch")), norm_phase(fw[1].get("phase_at_touch"))
    except Exception as e:
        out["auto_phase_L"] = out["auto_phase_R"] = "err"
    # taxonomia v2 (accion del que puntua)
    try:
        lab = T2.label_clip(X, names, row, sample=s)
        out["auto_action"] = norm_action(lab.get("role")); out["auto_label"] = lab.get("label_scorer")
        out["auto_feints"] = lab.get("arm")
    except Exception:
        out["auto_action"] = "err"
    # reglas v2: quien inicia / decision
    try:
        r2 = R2.referee(X, names, 30.0, {"n_valid_lights": g.n_valid_lights, "dt_ms": g.dt_ms, "touch_lights": None})
        out["auto_decision"] = r2.get("decision"); out["auto_rule"] = r2.get("rule")
        ev = r2.get("events", {}) or {}
        eL, eR = (ev.get("L", {}) or {}), (ev.get("R", {}) or {})
        tL = eL.get("t_attack") if eL.get("t_attack") is not None else eL.get("ext_start")
        tR = eR.get("t_attack") if eR.get("t_attack") is not None else eR.get("ext_start")
        out["auto_initiator"] = ("L" if tL < tR else "R") if (tL is not None and tR is not None) else ("L" if tL is not None else ("R" if tR is not None else "?"))
    except Exception:
        out["auto_decision"] = "err"
    # mano armada: fraccion de frames en que la muneca adelantada (armada) es la COCO 'derecha' (10)
    P = s["poses"]
    for side, sign, tag in ((0, 1, "L"), (1, -1, "R")):
        Pc = P[:, side, :, :2].copy()
        if sign < 0: Pc[..., 0] = 1.0 - Pc[..., 0]
        use_r = F._choose_forward(Pc, 9, 10); out[f"auto_hand_{tag}"] = "derecha" if use_r.mean() >= 0.5 else "izquierda"; out[f"auto_hand_frac_{tag}"] = round(float(use_r.mean()), 2)
    # distancia en el tocado (categoria de distance_control) y contacto
    try:
        dc = DC.distance_stats(s, row)
        d = dc[0].get("dist_touch_h")
        out["auto_dist"] = "?" if d is None or not np.isfinite(d) else ("corta" if d < 1.0 else ("media" if d < 1.4 else "larga"))
    except Exception:
        out["auto_dist"] = "err"
    out["auto_contact"] = "si" if X[:, names.index("contact_peak")].sum() > 0 else "no"
    rows.append(out)
auto = pd.DataFrame(rows)
df = gold.merge(auto, on="clip_id", how="inner")
df.to_csv(os.path.join(G, "gold_eval_rows.csv"), index=False)

def acc(col_gold, col_auto, norm=lambda x: str(x).strip().lower(), subset=None):
    d = df if subset is None else df[subset]
    gd = d[col_gold].map(norm); au = d[col_auto].map(norm)
    ok = (gd != "?") & (au != "?") & (au != "err")
    return int((gd[ok] == au[ok]).sum()), int(ok.sum())

res = {}
res["pies L (fase al tocar)"] = acc("phase_touch_L", "auto_phase_L", norm_phase)
res["pies R (fase al tocar)"] = acc("phase_touch_R", "auto_phase_R", norm_phase)
res["accion del que puntua (rol)"] = acc("action_scorer", "auto_action", norm_action)
res["quien inicia"] = acc("initiator", "auto_initiator", lambda x: str(x).strip().upper())
res["mano armada L (etiqueta COCO)"] = acc("armed_hand_L", "auto_hand_L")
res["mano armada R (etiqueta COCO)"] = acc("armed_hand_R", "auto_hand_R")
res["distancia al tocar"] = acc("distance_touch", "auto_dist")
res["contacto de hojas"] = acc("blade_contact", "auto_contact")
two = df.n_valid_lights.astype(float) == 2
res["reglas v2 decision (2 luces)"] = (int((df[two].auto_decision.map(lambda d: "L" if d == "left" else ("R" if d == "right" else "?")) == df[two].scorer).sum()), int(two.sum()))
print("\n== Precision frente al gold set ==")
for k, (a, n) in res.items():
    print(f"{k:34s} {a:3d}/{n:3d} = {a / n:.0%}" if n else f"{k:34s} sin datos")
# matrices de confusion utiles
for gc, ac, nm in (("phase_touch_L", "auto_phase_L", norm_phase), ("phase_touch_R", "auto_phase_R", norm_phase), ("action_scorer", "auto_action", norm_action)):
    d = df[(df[gc] != "?")]
    print(f"\n-- {gc} vs {ac}"); print(pd.crosstab(d[gc].map(nm), d[ac].map(nm)))
json.dump({k: list(v) for k, v in res.items()}, open(os.path.join(G, "gold_eval_summary.json"), "w"), indent=1)
