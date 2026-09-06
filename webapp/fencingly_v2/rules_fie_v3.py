"""rules_fie_v3.py - COPIA con la MISMA API que fencingly_v2.rules_fie_v2.referee(X, names, fps, meta) -> dict.
Con 1 luz decide el aparato (identico a v2). Con 2 luces, antes de la frase de v2:
  (a) parada-respuesta v3: score logistico de 'firma del rival' (taxonomy_v3.v3_features) para las dos hipotesis (S=L, S=R);
      si una supera thr_parry y la otra no (margen >= parry_margin) -> gana la que 'para y responde'.
  (b) ataque en preparacion v3: el rival avanza con el brazo doblado >= thr_prep_bent de [-0.9,-0.3] s y yo no -> gano.
  (c) si no, decision de rules_fie_v2 (presion / extension antes / desempates).
"""
from __future__ import annotations
import numpy as np
from . import rules_fie_v2 as R2
from . import taxonomy_v3 as T3

PARAMS = dict(R2.PARAMS)
# grid (grid_rules_v3.csv) en los 24 clips de 2 luces de los lotes 1-3: NINGUNA variante supera a v2 (16/24); la mas parsimoniosa sin
# perdida es parada v3 con thr 0.45 / margen 0.20 y SIN ataque en preparacion decisivo (test 19/27 vs 18/27 de v2; +1 clip, no significativo)
PARAMS.update(parry_v3=True, prep_v3=False, parry_margin=0.20, thr_parry=0.45, thr_prep_bent=T3.PARAMS_V3["thr_prep_bent"])
SIDE_ES = R2.SIDE_ES; DECISION_OF = R2.DECISION_OF


def referee(X, names, fps, meta=None, P=PARAMS, phases=None):
    P2 = {k: v for k, v in P.items() if k in R2.PARAMS}
    res = R2.referee(X, names, fps, meta, P2)
    res["rule_v2"], res["decision_v2"], res["confidence_v2"] = res.get("rule"), res.get("decision"), res.get("confidence")
    if not res.get("events") or "L" not in res["events"] or int(res.get("n_lights") or 0) != 2:
        return res                                                # 1 luz: decide el aparato (v2) / ventana corta
    fL = T3.v3_features(X, names, res, "L", fps, phases); fR = T3.v3_features(X, names, res, "R", fps, phases)
    res["v3"] = {"parry_score_L": round(fL["parry_score"], 3), "parry_score_R": round(fR["parry_score"], 3),
                 "bent_adv_L": round(fR["O_bent_adv_frac"], 3), "bent_adv_R": round(fL["O_bent_adv_frac"], 3)}
    end = res.get("end")
    if P.get("parry_v3"):
        sc = {"L": fL["parry_score"], "R": fR["parry_score"]}
        for w in ("L", "R"):
            o = "R" if w == "L" else "L"
            if sc[w] >= P["thr_parry"] and sc[w] - sc[o] >= P["parry_margin"]:
                f = fL if w == "L" else fR
                res.update({"decision": DECISION_OF[w], "priority_decision": DECISION_OF[w], "rule": "parada_respuesta_v3", "confidence": float(np.clip(0.5 + (sc[w] - P["thr_parry"]), 0.5, 0.9)),
                            "articles": ["t.86", "t.89.5"],
                            "explanation": f"la {SIDE_ES[o]} ataca con fondo (v cadera {f['lunge_v_O']:.2f}, avanza {f['disp_O_0.8']:+.2f} en 0.8 s, fondo={int(f['fondo_O_0.5'])}) y la {SIDE_ES[w]} no presionaba ({f['prep_diff']:+.2f}) y toca: parada-respuesta (firma del rival, score {sc[w]:.2f} vs {sc[o]:.2f}) -> tocado {SIDE_ES[w]}. [v2: {res['decision_v2']} por {res['rule_v2']}]"})
                return res
    if P.get("prep_v3"):
        bent = {"L": fR["O_bent_adv_frac"], "R": fL["O_bent_adv_frac"]}     # bent[s] = s avanza con el brazo doblado
        for w in ("L", "R"):
            o = "R" if w == "L" else "L"
            if bent[o] >= P["thr_prep_bent"] and bent[w] < 0.2:
                res.update({"decision": DECISION_OF[w], "priority_decision": DECISION_OF[w], "rule": "ataque_en_preparacion_v3", "confidence": 0.6, "articles": ["t.83.2d"],
                            "explanation": f"la {SIDE_ES[o]} avanza con el brazo doblado el {bent[o]:.0%} de [-0.9,-0.3] s (preparacion) y la {SIDE_ES[w]} ataca sobre ella -> tocado {SIDE_ES[w]}. [v2: {res['decision_v2']} por {res['rule_v2']}]"})
                return res
    return res
