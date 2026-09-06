"""Explicabilidad de TemporalNet para un clip: atencion temporal + atribucion por rasgo (gradientes integrados, sin captum).

    explain(model, X, names, T_max=90) -> dict(text, attention, times, attributions, families, prediction, ablation, fig)

* X: rasgos crudos (T, F) de dataset.to_features (SIN normalizar). Se aplica model.normalizer (si existe) y pad_batch
  (alineado por el final: el ultimo frame es tocado + 0.3 s -> eje temporal en segundos relativos al tocado).
* Atencion temporal: los pesos w (softmax) que TemporalNet usa para el pooling -> que frames pesan en la decision.
* Atribucion por rasgo y frame: Integrated Gradients (Sundararajan 2017) sobre el MARGEN hacia la clase predicha
  (logit[pred] - logit[otra]), sin captum. Se comprueba la completitud (sum(attr) ~ delta margen).
  HALLAZGO: el baseline 'ceros' (= mediana de train tras el normalizador robusto, luces apagadas) es DEGENERADO con
  TemporalNet: su primera capa es nn.LayerNorm(n_features) por frame, asi que la red es invariante a la escala de cada frame
  y el margen es constante a lo largo del camino alpha*x (alpha>0): la completitud falla (sum(attr) ~ 0, error ~100 %).
  Por eso el baseline por defecto es 'static' (pose estatica = media temporal del clip, contexto a 0) y, si se pasan
  `references` (X crudos de otros clips), Expected Gradients (media sobre baselines reales; recomendado).
* Agregacion por tirador (L_ = izquierda, R_ = derecha, resto = pareja/contexto) y por familia
  (pies, brazo, tronco, distancia, luces, audio) + ventana temporal donde se concentra la evidencia (cuartiles 25-75 %
  de la masa |attr|) -> frase en espanol.
* Ablacion por familia (poner a baseline los canales de la familia) como contraste barato de la atribucion.
* Figura de 2 paneles: (1) atencion + perfil temporal de |attr|; (2) top-12 rasgos (barra con signo, color = familia)
  con el reparto por familia y tirador.

Smoke test: python explain.py  -> usa work/bundle_test.zip sobre 3 clips (1 luz L, 1 luz R, 2 luces) y guarda
figures/explain_<clip>.png + results/explain_<clip>.json + results/explain_summary.json
"""
from __future__ import annotations
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json, math, time
from pathlib import Path
import numpy as np
from . import dataset as D
from . import train as TR
from .models import TemporalNet

FPS = 30.0
POST_S = 0.3          # la ventana termina 0.3 s despues del tocado


def num(v):
    try:
        f = float(v); return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def n_lights(row: dict):
    v = num(row.get("n_valid_lights")); return None if v is None else int(v)


def dt_abs(row: dict):
    v = num(row.get("dt_ms")); return None if v is None else abs(v)


def _json_default(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, float) and math.isnan(o): return None
    return str(o)


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_json_default), encoding="utf-8")


class Timer:
    def __init__(self): self.t = time.time()
    def lap(self) -> float:
        now = time.time(); d = now - self.t; self.t = now; return d


def family_of(name: str) -> str:
    n = name.split("_", 1)[1] if name[:2] in ("L_", "R_") else name
    if n.startswith("ctx_light") or n.startswith("ctx_tsince") or n == "ctx_t_to_touch": return "luces"
    if n.startswith("audio_") or n == "ctx_has_audio": return "audio"
    if n in ("dist", "dist_v", "min_wrist_dist", "contact_proxy"): return "distancia"
    if any(k in n for k in ("ank", "stance", "knee", "hip_v", "hip_height")): return "pies"
    if any(k in n for k in ("arm_ext", "wrist", "forearm", "hand_")): return "brazo"
    if any(k in n for k in ("pressing", "pressed", "closing_share", "t_since_opp", "contact_peak")): return "distancia"
    return "tronco"


def fencer_of(name: str) -> str:
    return {"L_": "izquierda", "R_": "derecha"}.get(name[:2], "pareja/contexto")


def time_axis(T: int, fps: float = FPS, post_s: float = POST_S) -> np.ndarray:
    return (np.arange(T) - (T - 1)) / fps + post_s


FAMILIES = ("brazo", "pies", "tronco", "distancia", "luces", "audio")
FAM_COLOR = {"brazo": "#d62728", "pies": "#1f77b4", "tronco": "#7f7f7f", "distancia": "#2ca02c", "luces": "#ff7f0e", "audio": "#9467bd"}
FAM_LABEL = {"brazo": "brazo", "pies": "pies/desplazamiento", "tronco": "tronco", "distancia": "distancia", "luces": "luces", "audio": "audio"}
CLASS_NAME = {0: "IZQUIERDA", 1: "DERECHA"}


def _margin(model: TemporalNet, x: torch.Tensor, m: torch.Tensor, target: int):
    logits, att = model(x, m)
    return logits[:, target] - logits[:, 1 - target], logits, att


def make_baselines(x: torch.Tensor, m: torch.Tensor, names: list[str], kind: str = "static", references: list[np.ndarray] | None = None,
                   T_max: int = 90) -> torch.Tensor:
    """Baselines (K, T, F) para IG, ya enmascarados (0 donde x es padding -> atribucion nula ahi).
    * 'zeros'   : ceros = mediana de train (normalizador robusto) y luces apagadas. OJO: DEGENERADO con TemporalNet, porque
                  la primera capa es nn.LayerNorm(n_features) por frame => la red es invariante a escala por frame y el camino
                  alpha*x es constante para alpha>0: todo el cambio ocurre en alpha=0 y la completitud falla (sum(attr) ~ 0).
    * 'static'  : pose estatica = media temporal (frames validos) de los rasgos cinematicos del propio clip; contexto/audio a 0
                  ('sin luces, sin sonido'). Autocontenido, no degenerado. Responde a: que aporta el MOVIMIENTO y el contexto.
    * references: Expected Gradients (Erion 2021): baselines = otros clips reales (normalizados, ya en la escala del modelo);
                  sum(attr) ~ f(x) - E_ref[f(ref)]. Responde a: que distingue este clip de una frase tipica."""
    T, F_ = x.shape[1], x.shape[2]
    if references:
        Xr, _ = D.pad_batch([np.asarray(r, np.float32)[-T_max:] for r in references], T_max)
        B = torch.from_numpy(Xr).to(device=x.device, dtype=x.dtype)
    elif kind == "zeros":
        B = torch.zeros(1, T, F_, device=x.device, dtype=x.dtype)
    else:
        valid = m[0] > 0.5
        mean = x[0][valid].mean(0, keepdim=True)                                 # (1, F)
        ctx = torch.tensor([n.startswith(("ctx_", "audio_")) for n in names], device=x.device)
        mean = torch.where(ctx, torch.zeros_like(mean), mean)
        B = mean.expand(T, -1).unsqueeze(0).clone()
    return B * m[0].unsqueeze(-1)


def integrated_gradients(model: TemporalNet, x: torch.Tensor, m: torch.Tensor, target: int, baselines: torch.Tensor,
                         n_steps: int = 16) -> tuple[np.ndarray, dict]:
    """IG / Expected Gradients del margen hacia `target` respecto a la entrada x (1, T, F), promediando sobre K baselines
    (K, T, F). Riemann en punto medio con n_steps alphas por baseline; un solo lote de K*n_steps secuencias.
    Devuelve (attr (T, F), diagnostico de completitud: sum(attr) ~ f(x) - mean_k f(baseline_k))."""
    K, T, F_ = baselines.shape
    if n_steps < 1:
        raise ValueError("n_steps debe ser positivo")
    alphas = (torch.arange(n_steps, dtype=x.dtype, device=x.device) + 0.5) / n_steps
    diff = x - baselines                                                          # (K, T, F)
    xs = (baselines.unsqueeze(1) + alphas.view(1, -1, 1, 1) * diff.unsqueeze(1)).reshape(K * n_steps, T, F_)
    xs.requires_grad_(True)
    score, _, _ = _margin(model, xs, m.expand(K * n_steps, -1), target)
    grads, = torch.autograd.grad(score.sum(), xs)
    grads = grads.reshape(K, n_steps, T, F_).mean(1)                              # (K, T, F)
    attr = (diff * grads).mean(0).detach().cpu().numpy()                          # (T, F)
    with torch.no_grad():
        s1 = float(_margin(model, x, m, target)[0])
        s0 = _margin(model, baselines, m.expand(K, -1), target)[0].mean().item()
    total = float(attr.sum()); delta = s1 - s0
    diag = {"margin_x": s1, "margin_baseline_mean": s0, "delta": delta, "sum_attr": total,
            "rel_err": abs(total - delta) / max(abs(delta), 1e-6), "n_steps": n_steps, "n_baselines": K}
    return attr, diag


def _mass_window(times: np.ndarray, w: np.ndarray, lo_q: float = 0.25, hi_q: float = 0.75) -> tuple[float, float]:
    """Intervalo temporal [t_lo, t_hi] que contiene la masa central (cuartiles) del perfil no negativo w."""
    c = np.cumsum(w); c = c / max(c[-1], 1e-12)
    i0 = int(np.searchsorted(c, lo_q)); i1 = int(np.searchsorted(c, hi_q))
    return float(times[min(i0, len(times) - 1)]), float(times[min(i1, len(times) - 1)])


def _fmt_t(t: float) -> str:
    return f"{t:+.1f} s".replace("+0.0", "0.0")


def explain(model: TemporalNet, X: np.ndarray, names: list[str], T_max: int | None = None, n_steps: int = 16, target: int | None = None,
            baseline: str = "static", references: list[np.ndarray] | None = None, fps: float = FPS, post_s: float = POST_S,
            top_k: int = 12, title: str = "", make_fig: bool = True, valid_mask=None, feature_mask=None, time_values=None) -> dict:
    """X: rasgos CRUDOS (T, F) de to_features. references: lista opcional de X crudos de otros clips (p.ej. 8 de train) ->
    Expected Gradients; si None, baseline 'static' (o 'zeros', degenerado: ver make_baselines)."""
    model.eval()
    contract = getattr(model, "feature_contract", None) or (getattr(model, "meta", {}) or {}).get("feature_contract") or {}
    T_max = T_max or contract.get("temporal", {}).get("T_max") or max(1, len(X))
    norm = getattr(model, "normalizer", None)
    tf = (lambda A: norm.transform(A)) if norm is not None else (lambda A: np.asarray(A, np.float32))
    valid_rows = np.asarray(valid_mask, bool) if valid_mask is not None else np.isfinite(X).all(axis=1)
    values = tf(X)
    if feature_mask is not None:
        values = np.where(np.asarray(feature_mask, bool), values, 0).astype(np.float32)
    Xp, M = D.pad_batch([values], T_max, masks=[valid_rows])
    if not M.any():
        return {"abstained": True, "prediction": None, "text": "Sin observaciones utilizables para atribuir una salida del modelo.",
                "families": {"familia": {}}, "fig": None}
    device = next(model.parameters()).device
    x = torch.from_numpy(Xp).to(device); m = torch.from_numpy(M).to(device)
    with torch.no_grad():
        logits, att = model(x, m)
        probs = torch.softmax(logits, 1)[0].detach().cpu().numpy()
    pred = int(probs.argmax()) if target is None else int(target)
    attention = att[0].detach().cpu().numpy()                                                   # (T_max,) suma 1; 0 en el padding
    times = time_axis(T_max, fps, post_s if time_values is None else float(np.asarray(time_values)[-1]))
    valid = M[0] > 0.5
    # ---- atribucion por rasgo (IG / Expected Gradients) ------------------------------------------------------
    refs = [tf(r) for r in references] if references else None
    B = make_baselines(x, m, names, kind=baseline, references=refs, T_max=T_max)
    if feature_mask is not None:
        padded_mask = np.zeros((T_max, len(names)), bool)
        length = min(T_max, len(X))
        padded_mask[-length:] = np.asarray(feature_mask, bool)[-length:]
        B = B * torch.as_tensor(padded_mask, device=x.device)
    attr, diag = integrated_gradients(model, x, m, pred, B, n_steps=n_steps)     # (T_max, F), signo: + apoya la prediccion
    diag["baseline"] = "references" if refs else baseline
    attr[~valid] = 0.0
    A = np.abs(attr)
    per_feat = attr.sum(0); per_feat_abs = A.sum(0); tot = max(per_feat_abs.sum(), 1e-12)
    share = per_feat_abs / tot
    order = np.argsort(-per_feat_abs)
    top = [{"name": names[i], "attr": float(per_feat[i]), "share": float(share[i]), "family": family_of(names[i]), "fencer": fencer_of(names[i])}
           for i in order[:top_k]]
    fam = {f: 0.0 for f in FAMILIES}; fen = {"izquierda": 0.0, "derecha": 0.0, "pareja/contexto": 0.0}; fam_fen = {}
    for i, n in enumerate(names):
        f, p = family_of(n), fencer_of(n)
        fam[f] += float(share[i]); fen[p] += float(share[i]); fam_fen[f"{p}|{f}"] = fam_fen.get(f"{p}|{f}", 0.0) + float(share[i])
    # ---- perfil temporal de la evidencia y ventana --------------------------------------------------------
    prof = A.sum(1)                                                              # (T_max,)
    t_lo, t_hi = _mass_window(times, prof)
    t_att = float(times[int(np.argmax(attention))])
    a_lo, a_hi = _mass_window(times, attention)
    # ---- ablacion por familia (contraste) -------------------------------------------------------------------
    ablation = {}
    with torch.no_grad():
        for f in FAMILIES:
            idx = [i for i, n in enumerate(names) if family_of(n) == f]
            if not idx:
                continue
            xa = x.clone(); xa[..., idx] = 0.0
            pa = torch.softmax(model(xa, m)[0], 1)[0, pred].item()
            ablation[f] = {"n_channels": len(idx), "p_pred_sin_familia": pa, "delta_p": pa - float(probs[pred])}
    # ---- frase en espanol --------------------------------------------------------------------------------------
    fam_sorted = sorted(fam.items(), key=lambda kv: -kv[1])
    fen_sorted = sorted(fen.items(), key=lambda kv: -kv[1])
    def _desc(k: str) -> str:
        p, f = k.split("|")
        who = {"izquierda": "del tirador izquierdo", "derecha": "del tirador derecho", "pareja/contexto": "de la pareja/contexto"}[p]
        return f"{FAM_LABEL[f]} {who}"
    ff_sorted = sorted(fam_fen.items(), key=lambda kv: -kv[1])[:2]
    top_names = ", ".join(t["name"] for t in top[:3])
    conf = float(probs[pred])
    lines = ["Diagnóstico de una vista sin TTA ni calibración; no prueba causalidad ni validez arbitral.",
             f"Salida del modelo: {CLASS_NAME[pred]} (p={conf:.2f}; p_derecha={probs[1]:.2f}).",
             f"El modelo se apoya sobre todo en {' y en '.join(_desc(k) + f' ({100 * v:.0f} %)' for k, v in ff_sorted)} "
             f"entre {_fmt_t(t_lo)} y {_fmt_t(t_hi)} respecto al tocado (rasgos: {top_names}).",
             f"La atencion temporal alcanza su maximo en {_fmt_t(t_att)} y concentra su masa central entre {_fmt_t(a_lo)} y {_fmt_t(a_hi)}.",
             "Reparto por familia: " + ", ".join(f"{FAM_LABEL[k]} {100 * v:.0f} %" for k, v in fam_sorted) + ".",
             "Reparto por tirador: " + ", ".join(f"{k} {100 * v:.0f} %" for k, v in fen_sorted) + "."]
    if fam["luces"] >= 0.25:
        lines.append(f"AVISO: {100 * fam['luces']:.0f} % de la evidencia procede de los canales de luces (posible fuga: el modelo lee el marcador, no la frase).")
    if diag["rel_err"] > 0.10:
        lines.append(f"(completitud IG: error relativo {100 * diag['rel_err']:.0f} % -> subir n_steps)")
    text = "\n".join(lines)
    out = {"text": text, "attention": attention, "times": times, "valid": np.asarray(valid, bool),
           "attributions": {"matrix": attr, "per_feature": dict(zip(names, per_feat.tolist())), "share": dict(zip(names, share.tolist())),
                            "top": top, "window_s": (t_lo, t_hi), "completeness": diag},
           "families": {"familia": fam, "tirador": fen, "tirador_familia": fam_fen},
           "abstained": False, "mask_source": "provided" if valid_mask is not None else "unverified_finite_rows", "causal_interpretation": False,
           "prediction": {"pred": pred, "class": CLASS_NAME[pred], "p_right": float(probs[1]), "logits": logits[0].detach().cpu().numpy().tolist(),
                          "probability_kind": "uncalibrated_single_view",
                          "attention_peak_s": t_att, "attention_window_s": (a_lo, a_hi)},
           "ablation": ablation, "fig": None}
    if make_fig:
        out["fig"] = _figure(out, names, title)
    return out


def _figure(r: dict, names: list[str], title: str = ""):
    times, att, prof = r["times"], r["attention"], np.abs(r["attributions"]["matrix"]).sum(1)
    valid = r["valid"]; t_lo, t_hi = r["attributions"]["window_s"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
    a0 = ax[0]
    a0.fill_between(times[valid], 0, prof[valid] / max(prof.max(), 1e-12), color="#bbbbbb", alpha=0.6, label="|atribucion| por frame (norm.)")
    a0.plot(times[valid], att[valid] / max(att.max(), 1e-12), color="#d62728", lw=2, label="atencion temporal (norm.)")
    a0.axvspan(t_lo, t_hi, color="#ffcc66", alpha=0.35, label=f"ventana de evidencia [{t_lo:+.1f}, {t_hi:+.1f}] s")
    a0.axvline(0.0, color="k", ls="--", lw=1); a0.text(0.02, 0.95, "tocado", transform=a0.get_xaxis_transform(), fontsize=8)
    a0.set_xlabel("tiempo respecto al tocado (s)"); a0.set_ylabel("peso relativo"); a0.set_ylim(0, 1.08)
    a0.set_title(f"{title} — {r['prediction']['class']} (p={max(r['prediction']['p_right'], 1 - r['prediction']['p_right']):.2f})", fontsize=10)
    a0.legend(loc="upper left", fontsize=8, bbox_to_anchor=(0.0, 0.9))
    a1 = ax[1]
    top = r["attributions"]["top"][::-1]
    a1.barh([t["name"] for t in top], [t["attr"] for t in top], color=[FAM_COLOR[t["family"]] for t in top])
    a1.axvline(0, color="k", lw=0.8); a1.set_xlabel("atribucion IG (+ apoya la prediccion)"); a1.tick_params(axis="y", labelsize=8)
    fam = r["families"]["familia"]; fen = r["families"]["tirador"]
    handles = [plt.Rectangle((0, 0), 1, 1, color=FAM_COLOR[f]) for f in FAMILIES]
    a1.legend(handles, [f"{FAM_LABEL[f]} {100 * fam[f]:.0f} %" for f in FAMILIES], fontsize=7.5, loc="lower right", title="familia (% |attr|)", title_fontsize=8)
    a1.set_title("Top rasgos | tirador: " + ", ".join(f"{k} {100 * v:.0f} %" for k, v in fen.items()), fontsize=9)
    fig.tight_layout()
    return fig
