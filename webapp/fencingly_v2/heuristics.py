"""Arbitro por REGLAS (baseline transparente, no aprende): una aproximacion a las convenciones del florete a partir de
los rasgos cinematicos. Sirve para (1) comprobar que los rasgos significan lo que creemos, (2) tener una referencia
explicable contra la que medir el modelo y (3) generar 'razones' en lenguaje natural.

Convencion simplificada:
  * quien inicia antes la ultima accion ofensiva (avance sostenido + brazo extendiendose) tiene la prioridad;
  * si el defensor hace parada (pico de velocidad lateral de muneca) y responde (extension despues), la prioridad pasa;
  * con una sola luz decide el aparato.
"""
from __future__ import annotations
import numpy as np


def _first_sustained(v: np.ndarray, thr: float, k: int, end: int) -> int | None:
    """primer frame t <= end tal que v[t:t+k] > thr (ultimo tramo de avance sostenido antes de `end`)."""
    best = None
    t = end - k
    while t >= 0:
        if (v[t:t + k] > thr).all():
            best = t; t -= 1                     # seguir hacia atras mientras se mantenga el avance
        elif best is not None:
            break
        else:
            t -= 1
    return best


def rule_referee(X: np.ndarray, names: list[str], fps: float, n_lights: int | None = None, touch_lights: dict | None = None) -> dict:
    idx = {n: i for i, n in enumerate(names)}
    T = X.shape[0]
    end = T - int(0.3 * fps) - 1                  # frame del tocado (la ventana acaba 0.3 s despues)
    out = {"decision": None, "reason": "", "attack_start": {}, "parry": {}}
    if n_lights == 1 and touch_lights:
        side = "left" if touch_lights.get("red_L") is not None else "right"
        out.update({"decision": side, "reason": "una sola luz valida: decide el aparato"}); return out
    k = max(3, int(0.15 * fps))
    starts, parries = {}, {}
    for side in ("L", "R"):
        v = X[:, idx[f"{side}_hip_vx"]]
        ext_v = X[:, idx[f"{side}_arm_ext_v"]]
        s_move = _first_sustained(v, 0.12, k, end)
        s_arm = _first_sustained(ext_v, 0.8, 2, end)
        starts[side] = min([s for s in (s_move, s_arm) if s is not None], default=None)
        # parada: pico de velocidad lateral (vertical en imagen) de la muneca en los ultimos 0.6 s, seguido de extension
        wvy = np.abs(X[:, idx[f"{side}_wrist_vy"]]); win0 = max(0, end - int(0.6 * fps))
        if win0 < end:
            pk = win0 + int(np.argmax(wvy[win0:end]))
            riposte = ext_v[pk:end].max() > 0.8 if pk < end else False
            parries[side] = {"peak_frame": int(pk), "strength": float(wvy[pk]), "riposte": bool(riposte)} if wvy[pk] > 2.5 else None
        else:
            parries[side] = None
    out["attack_start"], out["parry"] = starts, parries
    sL, sR = starts["L"], starts["R"]
    if sL is None and sR is None:
        out.update({"decision": None, "reason": "no se detecta accion ofensiva clara"}); return out
    attacker = "L" if (sR is None or (sL is not None and sL <= sR)) else "R"
    defender = "R" if attacker == "L" else "L"
    reason = f"ataque de {'izquierda' if attacker == 'L' else 'derecha'} (inicia en t={starts[attacker]}"
    reason += f" vs t={starts[defender]})" if starts[defender] is not None else ")"
    winner = attacker
    p = parries.get(defender)
    if p and p["riposte"] and p["peak_frame"] > (starts[attacker] or 0):
        winner = defender; reason += f"; parada-respuesta de {'izquierda' if defender == 'L' else 'derecha'} (t={p['peak_frame']})"
    out.update({"decision": "left" if winner == "L" else "right", "reason": reason})
    return out
