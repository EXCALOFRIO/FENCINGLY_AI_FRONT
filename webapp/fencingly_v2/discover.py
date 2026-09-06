"""discover.py - Descubrimiento de RASGOS NUEVOS de video (florete) que (a) predicen quien puntua y (b) describen el
estilo de un tirador. Exploratorio: n pequeno, todo se reporta con validacion cruzada por torneo y bootstrap.

Uso (PowerShell, CPU compartida -> 1 hilo BLAS):
    python discover.py                       # npz36_v3 + Volpi (+ foil/ si tiene index.csv)
    python discover.py --dirs <d1> <d2> ...  # directorios de npz (index.csv opcional: si falta, usa manifest_foil.csv)
    python discover.py --focus "Alice Volpi" --min-focus 20 --boot 300

Filas: una por tirador y clip (side L/R). Etiqueta `scored` = touch == side. Rasgos:
  * de clip_stats.clip_stats (ya existentes: tempo, distancias, eventos del arbitro por reglas) -> prefijo cs_
  * NUEVOS (este modulo, funcion `fencer_discover_features`): cadencia de pasos, preparacion, gestion de distancia,
    presion, reaccion al avance rival, extension-vs-fondo, cierre de distancia, hierro, cambios de ritmo, mano, tronco,
    regularidad del juego de pies + ideas propias (fintas, cuota de cierre, drawdown de terreno, lead/lag, caida de cadera,
    explosividad).
Salidas (en --out): discover_features.csv, discover_auc.csv, discover_corr.csv, discover_profile_<focus>.csv,
    fig_*.png, REPORT.md (tablas + frases generadas; la interpretacion se completa a mano).
"""
from __future__ import annotations
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, json, math, glob, time, argparse, warnings, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd

WORK = os.environ.get("FENCINGLY_WORK", "work")
HERE = Path(__file__).resolve().parent
warnings.filterwarnings("ignore")
from . import dataset as D, rules_fie as RF, clip_stats as CS  # noqa: E402
from scipy import signal as SG, stats as ST  # noqa: E402

FPS = 30.0
ADV_V = RF.PARAMS["adv_v"]           # 0.06 img/s: se desplaza
EXT_V_MIN = RF.PARAMS["ext_v_min"]   # 1.0 torsos/s: extendiendo
OTHER = {"L": "R", "R": "L"}
DEFAULT_DIRS = [os.path.join(WORK, "npz36_v3"), os.path.join(WORK, "npz_media", "foil_Alice_Volpi"), os.path.join(WORK, "npz_media", "foil")]

# --------------------------------------------------------------------------------------------------- utilidades
def _f(x, nd=4):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return np.nan if not math.isfinite(v) else round(v, nd)


def _frame(ev: dict, key: str):
    v = ev.get(key) if isinstance(ev, dict) else None
    return int(v) if isinstance(v, (int, np.integer)) and not isinstance(v, bool) else None


def _slope_per_s(y: np.ndarray, fps: float) -> float:
    y = np.asarray(y, float); ok = np.isfinite(y)
    if ok.sum() < 4:
        return np.nan
    t = np.arange(len(y))[ok] / fps
    return float(np.polyfit(t, y[ok], 1)[0])


def _autocorr_cadence(x: np.ndarray, fps: float, lo_s=0.20, hi_s=1.20) -> tuple[float, float]:
    """Cadencia (Hz) por autocorrelacion de la senal detrended: primer pico en [lo_s, hi_s]. Devuelve (hz, fuerza)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < int(2 * lo_s * fps) + 4:
        return np.nan, np.nan
    x = SG.detrend(x)
    if np.std(x) < 1e-6:
        return np.nan, np.nan
    ac = np.correlate(x, x, "full")[n - 1:]
    ac = ac / max(ac[0], 1e-12)
    lo, hi = int(round(lo_s * fps)), min(int(round(hi_s * fps)), n - 2)
    if hi <= lo + 1:
        return np.nan, np.nan
    pk, _ = SG.find_peaks(ac[lo:hi + 1])
    if len(pk) == 0:
        return np.nan, np.nan
    pk = pk + lo
    best = pk[int(np.argmax(ac[pk]))]
    return float(fps / best), float(ac[best])


def _fft_cadence(x: np.ndarray, fps: float, lo_hz=0.8, hi_hz=5.0) -> float:
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < int(1.0 * fps):
        return np.nan
    x = SG.detrend(x) * np.hanning(len(x))
    nfft = max(256, 1 << int(np.ceil(np.log2(len(x) * 4))))
    spec = np.abs(np.fft.rfft(x, nfft)); fr = np.fft.rfftfreq(nfft, 1 / fps)
    m = (fr >= lo_hz) & (fr <= hi_hz)
    return float(fr[m][np.argmax(spec[m])]) if m.any() and spec[m].max() > 0 else np.nan


def _max_drawdown(x: np.ndarray) -> float:
    """Mayor retroceso respecto al maximo alcanzado (x canonico: crece hacia el rival)."""
    x = np.asarray(x, float)
    if not np.isfinite(x).any():
        return np.nan
    x = np.where(np.isfinite(x), x, np.nanmin(x))
    return float(np.max(np.maximum.accumulate(x) - x))


def _lead_lag(a: np.ndarray, b: np.ndarray, fps: float, max_lag_s=0.6) -> tuple[float, float]:
    """Lag (s) que maximiza corr(a(t), b(t+lag)); >0: b sigue a a (a 'lidera'). Devuelve (lag_s, corr_max)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    n = len(a)
    if n < int(1.0 * fps):
        return np.nan, np.nan
    a = a - a.mean(); b = b - b.mean()
    sa, sb = a.std(), b.std()
    if sa < 1e-6 or sb < 1e-6:
        return np.nan, np.nan
    L = int(round(max_lag_s * fps))
    best = (np.nan, -2.0)
    for lag in range(-L, L + 1):
        if lag >= 0:
            x, y = a[:n - lag] if lag else a, b[lag:]
        else:
            x, y = a[-lag:], b[:n + lag]
        if len(x) < int(0.6 * fps):
            continue
        c = float(np.mean(x * y) / (sa * sb))
        if c > best[1]:
            best = (lag / fps, c)
    return best


# --------------------------------------------------------------------------------------------------- rasgos nuevos
def fencer_discover_features(X: np.ndarray, names: list[str], fps: float, res: dict, side: str, torso_img: float, meta=None, end_frame=None, touch_frame=None) -> dict:
    """Rasgos NUEVOS de un tirador (side) en un clip. X/names de dataset.to_features(context=False) (vista canonica:
    hip_vx > 0 = hacia el rival para ambos), res = rules_fie.referee(...). torso_img: torso mediano en fraccion de H."""
    idx = {n: i for i, n in enumerate(names)}
    T = X.shape[0]
    meta = dict(res) if meta is None else dict(meta)
    timing = RF._resolve_timing(T, fps, meta, end_frame, touch_frame)
    end = timing["end"]
    o = OTHER[side]
    S = RF.clean_signals(X, names, fps, meta=meta)
    sg, so = S[side], S[o]
    hv, hvo, fv, ae, aev, wx, wy, sw = sg["hv"], so["hv"], sg["fv"], sg["ae"], sg["aev"], sg["wx"], sg["wy"], sg["sw"]
    dist, cp = S["dist"], S["cp"]
    ev = (res.get("events") or {}).get(side, {}) or {}
    evo = (res.get("events") or {}).get(o, {}) or {}
    contacts = (res.get("events") or {}).get("contacts", []) or []
    hipx = X[:, idx[f"{side}_hip_x_abs"]]; hipy = X[:, idx[f"{side}_hip_y_abs"]]
    lean = X[:, idx[f"{side}_lean"]]; knee = X[:, idx[f"{side}_knee_front_y"]]
    torso_img = torso_img if (np.isfinite(torso_img) and torso_img > 1e-3) else 0.1
    out: dict = dict(timing)

    # ---- inicio de la accion final del tirador (f_act) y ventana de preparacion [0, f_act) ----------------------
    lunge_f, ext_f, adv_f, init_f = _frame(ev, "lunge_start"), _frame(ev, "ext_start"), _frame(ev, "adv_start"), _frame(ev, "t_init")
    parry = ev.get("parry") if isinstance(ev.get("parry"), dict) else None
    cands = [c for c in (lunge_f, ext_f) if c is not None]
    if parry and _frame(parry, "frame") is not None and not cands:
        f_act = _frame(parry, "frame")
    elif cands:
        f_act = min(cands)
    elif init_f is not None:
        f_act = init_f
    else:
        f_act = end - int(round(0.4 * fps))
    f_act = int(np.clip(f_act, 1, end))
    out["f_act_rel_s"] = _f((f_act - end) / fps, 3)       # cuando empieza su accion final (s antes del tocado)
    out["act_dur_s"] = _f((end - f_act) / fps, 3)
    out["act_default"] = float(not cands and init_f is None and parry is None)   # 1 = sin eventos: f_act por defecto
    prep = slice(0, f_act)
    n_prep = f_act
    prep_s = n_prep / fps
    out["prep_window_s"] = _f(prep_s, 3)

    # ---- 1) cadencia de pasos (pie delantero y cadera) en la preparacion --------------------------------------
    hz_ac, ac_str = _autocorr_cadence(fv[prep], fps)
    out["cadence_hz"] = _f(hz_ac, 3); out["cadence_strength"] = _f(ac_str, 3)
    out["cadence_fft_hz"] = _f(_fft_cadence(fv[prep], fps), 3)
    hz_hip, _s = _autocorr_cadence(hv[prep], fps)
    out["cadence_hip_hz"] = _f(hz_hip, 3)
    min_d = max(1, int(round(0.15 * fps)))
    pk_f, _ = SG.find_peaks(np.abs(fv[prep]), height=1.5, distance=min_d)      # pasos = picos de |v pie| >= 1.5 torsos/s
    out["n_steps_prep"] = float(len(pk_f)); out["steps_per_s_prep"] = _f(len(pk_f) / prep_s if prep_s > 0.3 else np.nan, 3)
    if len(pk_f) >= 3:
        iv = np.diff(pk_f) / fps
        out["step_interval_cv"] = _f(np.std(iv) / max(np.mean(iv), 1e-6), 3)
        out["step_interval_med_s"] = _f(np.median(iv), 3)
    else:
        out["step_interval_cv"] = np.nan; out["step_interval_med_s"] = np.nan
    n_fwd = int((fv[prep][pk_f] > 0).sum()) if len(pk_f) else 0
    out["step_fwd_ratio"] = _f(n_fwd / len(pk_f) if len(pk_f) else np.nan, 3)      # 1 = todos los pasos del pie delantero hacia delante

    # ---- 2) preparacion: ultimo cambio de sentido antes de la accion final; primer movimiento -----------------
    st = np.where(hv[:f_act] > ADV_V, 1, np.where(hv[:f_act] < -ADV_V, -1, 0))
    nz_idx = np.where(st != 0)[0]
    last_change = None
    if len(nz_idx) > 1:
        ch = np.where(np.diff(st[nz_idx]) != 0)[0]
        if len(ch):
            last_change = int(nz_idx[ch[-1] + 1])
    out["prep_len_s"] = _f((f_act - last_change) / fps if last_change is not None else prep_s, 3)
    out["prep_censored"] = float(last_change is None)      # 1 = sin cambio de sentido en la ventana (cota inferior)
    out["n_dir_changes_prep"] = float(int((np.diff(st[nz_idx]) != 0).sum()) if len(nz_idx) > 1 else 0)
    moving = np.where(np.abs(hv[:end + 1]) > ADV_V)[0]
    out["t_first_move_s"] = _f((moving[0] - end) / fps if len(moving) else np.nan, 3)
    out["frac_still_prep"] = _f(np.mean(st == 0) if n_prep else np.nan, 3)
    out["frac_adv_prep"] = _f(np.mean(st == 1) if n_prep else np.nan, 3)
    out["frac_ret_prep"] = _f(np.mean(st == -1) if n_prep else np.nan, 3)

    # ---- 3) gestion de la distancia en la preparacion --------------------------------------------------------
    dp = dist[prep]
    out["dist_prep_mean"] = _f(np.nanmean(dp)); out["dist_prep_std"] = _f(np.nanstd(dp))
    out["dist_prep_slope"] = _f(_slope_per_s(dp, fps))        # img/s (< 0: la distancia se acorta durante la preparacion)
    out["dist_prep_min"] = _f(np.nanmin(dp)); out["dist_prep_range"] = _f(np.nanmax(dp) - np.nanmin(dp))
    out["dist_at_action"] = _f(np.nanmean(dist[max(0, f_act - 1):f_act + 2]))
    out["dist_at_hit"] = _f(np.nanmean(dist[max(0, end - 1):end + 1]))
    out["dist_closed_final"] = _f(out["dist_at_action"] - out["dist_at_hit"])     # distancia recorrida en la accion final

    # ---- 4) presion: el rival retrocede durante MI preparacion ---------------------------------------------
    adv_o, ret_o = hvo[:end + 1] > ADV_V, hvo[:end + 1] < -ADV_V
    adv_s, ret_s = hv[:end + 1] > ADV_V, hv[:end + 1] < -ADV_V
    out["frac_opp_ret_prep"] = _f(np.mean(ret_o[:f_act]) if n_prep else np.nan, 3)
    out["frac_opp_adv_prep"] = _f(np.mean(adv_o[:f_act]) if n_prep else np.nan, 3)
    out["frac_press_prep"] = _f(np.mean(adv_s[:f_act] & ret_o[:f_act]) if n_prep else np.nan, 3)     # yo avanzo y el retrocede
    out["frac_pressed_prep"] = _f(np.mean(ret_s[:f_act] & adv_o[:f_act]) if n_prep else np.nan, 3)   # el avanza y yo retrocedo
    out["pressure_net"] = _f(out["frac_press_prep"] - out["frac_pressed_prep"], 3)
    out["frac_opp_ret_all"] = _f(np.mean(ret_o), 3)

    # ---- 5) reaccion al primer avance sostenido del rival ---------------------------------------------------
    gap = int(round(RF.PARAMS["adv_gap_s"] * fps)); min_len = int(round(RF.PARAMS["adv_min_s"] * fps))
    runs_o = [r for r in RF.merge_runs(RF.runs_of(adv_o), gap) if r[1] - r[0] >= min_len]
    out["react_adv_s"] = np.nan; out["react_adv_kind"] = None
    if runs_o:
        f0 = runs_o[0][0]
        resp = []
        mv = np.where((np.abs(hv[f0:end + 1]) > ADV_V) & (np.sign(hv[f0:end + 1]) != np.sign(hv[max(0, f0 - 1)]) if f0 > 0 else np.abs(hv[f0:end + 1]) > ADV_V))[0]
        if len(mv):
            resp.append((f0 + int(mv[0]), "retrocede" if hv[f0 + mv[0]] < 0 else "avanza"))
        ex = np.where(aev[f0:end + 1] > EXT_V_MIN)[0]
        if len(ex):
            resp.append((f0 + int(ex[0]), "extiende"))
        if resp:
            fr, kind = min(resp, key=lambda z: z[0])
            out["react_adv_s"] = _f((fr - f0) / fps, 3); out["react_adv_kind"] = kind
        out["t_opp_first_adv_s"] = _f((f0 - end) / fps, 3)
    else:
        out["t_opp_first_adv_s"] = np.nan

    # ---- 6) timing extension vs fondo -----------------------------------------------------------------------
    out["ext_lunge_lag_s"] = _f((ext_f - lunge_f) / fps if (ext_f is not None and lunge_f is not None) else np.nan, 3)
    out["has_lunge"] = float(lunge_f is not None); out["has_ext"] = float(ext_f is not None)
    lp = _frame(ev, "lunge_peak")
    out["lunge_ttp_s"] = _f((lp - lunge_f) / fps if (lp is not None and lunge_f is not None) else np.nan, 3)

    # ---- 7) cierre de distancia y cuota propia del cierre ---------------------------------------------------
    fin = slice(f_act, end + 1)
    dv = RF._gradient(dist, fps, meta.get("segment_id"), meta.get("supported"))
    out["closing_v_max"] = _f(np.max(-dv[fin]) if end >= f_act else np.nan, 3)              # img/s
    out["closing_v_mean"] = _f(np.mean(-dv[fin]) if end >= f_act else np.nan, 3)
    ms, mo = float(np.mean(hv[fin])), float(np.mean(hvo[fin]))
    out["own_share_closing"] = _f(np.clip(ms / (ms + mo), -1, 2) if abs(ms + mo) > 0.02 else np.nan, 3)   # 1 = cierro yo; 0 = cierra el
    acc = RF._gradient(hv, fps, meta.get("segment_id"), meta.get("supported"))
    out["hip_acc_max_final"] = _f(np.max(acc[fin]) if end >= f_act else np.nan, 3)          # explosividad (img/s^2)

    # ---- 8) accion sobre el hierro: picos de contacto -------------------------------------------------------
    c_prep = [c for c in contacts if c < f_act]; c_fin = [c for c in contacts if f_act <= c <= end]
    out["n_contacts_prep"] = float(len(c_prep)); out["contacts_per_s_prep"] = _f(len(c_prep) / prep_s if prep_s > 0.3 else np.nan, 3)
    out["n_contacts_final"] = float(len(c_fin)); out["n_contacts_all"] = float(len([c for c in contacts if c <= end]))
    out["cp_max_prep"] = _f(np.max(cp[prep]) if n_prep else np.nan, 2)
    mwd = X[:, idx["min_wrist_dist"]]
    out["min_wrist_dist_prep"] = _f(np.nanmin(mwd[prep]) if n_prep else np.nan)

    # ---- 9) cambios de ritmo ---------------------------------------------------------------------------------
    acc_s = RF.smooth(acc, 3)
    pk_a, _ = SG.find_peaks(np.abs(acc_s[:end + 1]), height=1.0, distance=int(round(0.2 * fps)))
    out["n_accel_peaks"] = float(len(pk_a)); out["accel_peaks_per_s"] = _f(len(pk_a) / ((end + 1) / fps), 3)
    out["hv_std_prep"] = _f(np.std(hv[prep]) if n_prep > 2 else np.nan)
    out["hv_mean_prep"] = _f(np.mean(hv[prep]) if n_prep else np.nan)

    # ---- 10) mano armada -------------------------------------------------------------------------------------
    out["wrist_h_prep"] = _f(-np.median(wy[prep]) if n_prep else np.nan, 3)      # torsos por encima de la cadera (+ = alta)
    out["wrist_h_hit"] = _f(-np.mean(wy[max(0, end - 1):end + 1]), 3)
    out["hand_motion_prep"] = _f((np.std(wx[prep]) + np.std(wy[prep])) if n_prep > 2 else np.nan, 3)   # mano inquieta
    out["arm_ext_prep_med"] = _f(np.median(ae[prep]) if n_prep else np.nan, 3)
    out["arm_ext_prep_std"] = _f(np.std(ae[prep]) if n_prep > 2 else np.nan, 3)
    pk_e, _ = SG.find_peaks(ae[prep], prominence=0.15, distance=int(round(0.2 * fps)))
    out["n_arm_pulses_prep"] = float(len(pk_e))                                  # fintas / amagos de brazo
    thr = ev.get("ext_thr") if isinstance(ev.get("ext_thr"), (int, float)) else 0.85
    ext_mask = ae[:end + 1] >= float(thr)
    out["adv_ext_frac"] = _f(np.mean(ext_mask[adv_s]) if adv_s.sum() >= 3 else np.nan, 3)   # avanza con el brazo extendido

    # ---- 11) tronco --------------------------------------------------------------------------------------
    out["lean_hit"] = _f(np.mean(lean[max(0, end - 1):end + 1]), 3)
    out["lean_prep_med"] = _f(np.median(lean[prep]) if n_prep else np.nan, 3)
    out["lean_delta_final"] = _f(out["lean_hit"] - out["lean_prep_med"], 3)
    out["knee_front_y_hit"] = _f(np.mean(knee[max(0, end - 1):end + 1]), 3)
    out["hip_drop_hit"] = _f((np.mean(hipy[max(0, end - 1):end + 1]) - np.median(hipy[prep])) / torso_img if n_prep else np.nan, 3)   # + = baja el centro de masas
    out["bounce_prep"] = _f(np.std(hipy[prep]) / torso_img if n_prep > 2 else np.nan, 3)

    # ---- 12) postura / regularidad --------------------------------------------------------------------------
    out["stance_prep_mean"] = _f(np.median(sw[prep]) if n_prep else np.nan, 3)
    out["stance_prep_std"] = _f(np.std(sw[prep]) if n_prep > 2 else np.nan, 3)
    out["stance_hit"] = _f(np.mean(sw[max(0, end - 1):end + 1]), 3)

    # ---- 13) ideas propias: terreno cedido, quien lidera la distancia ----------------------------------------
    out["retreat_depth"] = _f(_max_drawdown(hipx[:end + 1]))                     # img: cuanto cede desde su punto mas avanzado
    lag, corr = _lead_lag(hv[:f_act], -hvo[:f_act], fps)
    out["lead_lag_s"] = _f(lag, 3); out["lead_corr"] = _f(corr, 3)              # lag > 0: el rival reacciona a mi (yo dicto)
    out["x_range_prep"] = _f(np.nanmax(hipx[prep]) - np.nanmin(hipx[prep]) if n_prep else np.nan)
    reasons = res.get("measurement_reasons", {})
    own, other = reasons.get(side, {}), reasons.get(o, {})
    groups = {"arm": ("wrist_h_hit",), "phase": ("knee_front_y_hit", "stance_hit"),
              "torso": ("lean_hit", "lean_delta_final", "hip_drop_hit")}
    for kind, keys in groups.items():
        if own.get(kind) or not timing["timing_eligible"]:
            for key in keys:
                out[key + "_legacy"] = out[key]
                out[key] = None
    distance_reason = own.get("torso") or other.get("torso")
    if distance_reason or not timing["timing_eligible"]:
        for key in ("dist_at_hit", "dist_closed_final"):
            out[key + "_legacy"] = out[key]
            out[key] = None
    out.update(extension_reason=own.get("arm"), phase_reason=own.get("phase"), distance_reason=distance_reason,
               measurement_eligible=bool(res.get("measurement_eligible", False)),
               measurement_source=res.get("measurement_source", "features_unverified"))
    return out


# --------------------------------------------------------------------------------------------------- carga de datos
_MANIFEST = None


def _manifest() -> pd.DataFrame:
    global _MANIFEST
    if _MANIFEST is None:
        p = os.path.join(WORK, "manifest_foil.csv")
        _MANIFEST = pd.read_csv(p) if os.path.isfile(p) else pd.DataFrame(columns=["clip_id"])
    return _MANIFEST


def load_dir(npz_dir: str) -> list[tuple[str, dict]]:
    """[(npz_path, fila de metadatos)]: index.csv si existe; si no, meta del npz + manifest_foil.csv."""
    npz_dir = str(npz_dir)
    paths = sorted(glob.glob(os.path.join(npz_dir, "*.npz")))
    if not paths:
        return []
    man = _manifest().drop_duplicates("clip_id").set_index("clip_id")
    idx_csv = os.path.join(npz_dir, "index.csv")
    idx = None
    if os.path.isfile(idx_csv):
        try:
            idx = pd.read_csv(idx_csv).drop_duplicates("clip_id").set_index("clip_id")
        except Exception:
            idx = None
    out = []
    for p in paths:
        cid = Path(p).stem
        row = {}
        if idx is not None and cid in idx.index:
            row = idx.loc[cid].to_dict()
            if str(row.get("status")) not in ("ok", "cached"):
                continue
        else:
            try:
                row = json.loads(np.load(p, allow_pickle=False)["meta_json"].item())
            except Exception:
                continue
        if cid in man.index:
            for k, v in man.loc[cid].to_dict().items():
                if k not in row or (isinstance(row.get(k), float) and math.isnan(row.get(k))) or row.get(k) is None:
                    row[k] = v
        row["clip_id"] = cid; row["dataset"] = Path(npz_dir).name
        t = row.get("touch")
        if not (isinstance(t, str) and t in ("left", "right")):
            continue
        # 'flag' del manifiesto: 'ok' (marcador coherente) y 'no_bout' (sin asalto reconstruible, la etiqueta touch es la de
        # origen) se aceptan; se excluyen las etiquetas incoherentes con el marcador (double, gap, correction, inconsistent...)
        if str(row.get("flag")) in ("double", "gap", "correction", "inconsistent", "dup_score"):
            continue
        out.append((p, row))
    return out


def process_clip(npz_path: str, row: dict) -> list[dict]:
    sample = D.load_sample(npz_path)
    poses, lights, _a, fps = D.prepare(sample)
    X, valid, names = RF.sample_features(sample)
    meta = {k: row.get(k) for k in ("n_valid_lights", "dt_ms", "touch_lights", "coverage_L", "coverage_R")}
    timing = RF._sample_timing(sample, len(X), fps)
    meta.update(timing, measurement_masks=RF._joint_masks(poses, timing["time_reliability"]))
    res = RF.referee(X, names, fps, meta)
    cs = CS.clip_stats(sample, row)
    T = poses.shape[0]
    rows = []
    for i, side in enumerate(("L", "R")):
        hip = np.nanmean(poses[:, i, [11, 12], :2], axis=1); sho = np.nanmean(poses[:, i, [5, 6], :2], axis=1)
        torso_img = float(np.nanmedian(np.linalg.norm(sho - hip, axis=1)))
        new = fencer_discover_features(X, names, fps, res, side, torso_img)
        c = cs[i]
        base = {"clip_id": row["clip_id"], "dataset": row.get("dataset"), "side": side,
                "fencer_name": row.get("fotl_name") if side == "L" else row.get("fotr_name"),
                "opponent_name": row.get("fotr_name") if side == "L" else row.get("fotl_name"),
                "tournament_id": row.get("tournament_id"), "bout_id": row.get("bout_id"), "gender": row.get("gender"),
                "n_valid_lights": _f(row.get("n_valid_lights"), 0), "dt_ms": _f(row.get("dt_ms"), 1),
                "scored": float(row["touch"] == ("left" if side == "L" else "right")), "T": T, "fps": fps,
                "coverage": _f(row.get(f"coverage_{side}"), 3), "valid_frac": _f(np.mean(valid), 3),
                "ref_decision": res.get("decision"), "ref_priority": res.get("priority_decision"), "initiator": res.get("initiator"),
                "action_type": c.get("action_type")}
        csn = {f"cs_{k}": c.get(k) for k in CS_FEATS if k in c}
        rows.append({**base, **new, **csn})
    return rows


CS_FEATS = ["frac_adv", "frac_ret", "frac_still", "v_peak_fwd", "v_peak_back", "v_mean_signed", "n_dir_changes", "n_adv_runs", "n_ret_runs",
            "arm_ext_guard", "arm_ext_touch", "arm_ext_max", "wrist_speed_p95", "t_adv_start", "t_lunge_start", "t_ext_start", "t_init",
            "ext_duration_s", "ext_amp", "ext_v_max", "lunge_v", "reaction_s", "t_init_opp", "ground_gained", "dist_prep", "dist_touch", "dist_min",
            "height_ratio", "x_img_start"]
NEW_FEATS = ["cadence_hz", "cadence_strength", "cadence_fft_hz", "cadence_hip_hz", "n_steps_prep", "steps_per_s_prep", "step_interval_cv", "step_interval_med_s",
             "step_fwd_ratio", "prep_len_s", "n_dir_changes_prep", "t_first_move_s", "frac_still_prep", "frac_adv_prep", "frac_ret_prep",
             "dist_prep_mean", "dist_prep_std", "dist_prep_slope", "dist_prep_min", "dist_prep_range", "dist_at_action", "dist_at_hit", "dist_closed_final",
             "frac_opp_ret_prep", "frac_opp_adv_prep", "frac_press_prep", "frac_pressed_prep", "pressure_net", "frac_opp_ret_all",
             "react_adv_s", "t_opp_first_adv_s", "ext_lunge_lag_s", "lunge_ttp_s", "closing_v_max", "closing_v_mean", "own_share_closing", "hip_acc_max_final",
             "n_contacts_prep", "contacts_per_s_prep", "n_contacts_final", "n_contacts_all", "cp_max_prep", "min_wrist_dist_prep",
             "n_accel_peaks", "accel_peaks_per_s", "hv_std_prep", "hv_mean_prep", "wrist_h_prep", "wrist_h_hit", "hand_motion_prep", "arm_ext_prep_med",
             "arm_ext_prep_std", "n_arm_pulses_prep", "adv_ext_frac", "lean_hit", "lean_prep_med", "lean_delta_final", "knee_front_y_hit", "hip_drop_hit",
             "bounce_prep", "stance_prep_mean", "stance_prep_std", "stance_hit", "retreat_depth", "lead_lag_s", "lead_corr", "x_range_prep",
             "f_act_rel_s", "act_dur_s"]

FEAT_ES = {  # descripcion corta en espanol (para figuras / informe)
    "cadence_hz": "cadencia de pasos (Hz, autocorr. pie)", "cadence_strength": "regularidad de la cadencia (autocorr.)", "cadence_fft_hz": "cadencia (Hz, FFT)",
    "cadence_hip_hz": "cadencia de la cadera (Hz)", "n_steps_prep": "n. pasos en la preparacion", "steps_per_s_prep": "pasos/s en la preparacion",
    "step_interval_cv": "irregularidad de los pasos (CV intervalos)", "step_interval_med_s": "intervalo entre pasos (s)", "step_fwd_ratio": "fraccion de pasos hacia delante",
    "prep_len_s": "preparacion: ultimo cambio de sentido -> accion (s)", "n_dir_changes_prep": "cambios de sentido en la preparacion", "t_first_move_s": "primer movimiento (s antes del tocado)",
    "frac_still_prep": "fraccion quieto en la preparacion", "frac_adv_prep": "fraccion avanzando en la preparacion", "frac_ret_prep": "fraccion retrocediendo en la preparacion",
    "dist_prep_mean": "distancia media en la preparacion", "dist_prep_std": "variabilidad de la distancia (prep.)", "dist_prep_slope": "tendencia de la distancia (img/s, prep.)",
    "dist_prep_min": "distancia minima en la preparacion", "dist_prep_range": "rango de distancia (prep.)", "dist_at_action": "distancia al iniciar la accion final",
    "dist_at_hit": "distancia al tocar", "dist_closed_final": "distancia recorrida en la accion final",
    "frac_opp_ret_prep": "presion: rival retrocede (frac. prep.)", "frac_opp_adv_prep": "rival avanza (frac. prep.)", "frac_press_prep": "yo avanzo y el retrocede (frac.)",
    "frac_pressed_prep": "el avanza y yo retrocedo (frac.)", "pressure_net": "presion neta", "frac_opp_ret_all": "rival retrocede (frac. total)",
    "react_adv_s": "reaccion al avance rival (s)", "t_opp_first_adv_s": "primer avance rival (s antes del tocado)", "ext_lunge_lag_s": "extension - fondo (s; <0 brazo antes)",
    "lunge_ttp_s": "fondo: inicio -> pico de velocidad (s)", "closing_v_max": "velocidad max. de cierre (img/s)", "closing_v_mean": "velocidad media de cierre (img/s)",
    "own_share_closing": "cuota propia del cierre (1 = cierro yo)", "hip_acc_max_final": "explosividad: acel. max. cadera (img/s2)",
    "n_contacts_prep": "contactos de hierro en la preparacion", "contacts_per_s_prep": "contactos de hierro por s (prep.)", "n_contacts_final": "contactos en la accion final",
    "n_contacts_all": "contactos totales", "cp_max_prep": "pico de contacto en la preparacion", "min_wrist_dist_prep": "min. distancia entre munecas (prep.)",
    "n_accel_peaks": "cambios de ritmo (picos de aceleracion)", "accel_peaks_per_s": "cambios de ritmo por s", "hv_std_prep": "variabilidad de velocidad (prep.)", "hv_mean_prep": "velocidad media hacia el rival (prep.)",
    "wrist_h_prep": "altura de la mano armada (prep., torsos)", "wrist_h_hit": "altura de la mano al tocar", "hand_motion_prep": "movimiento de la mano (prep.)",
    "arm_ext_prep_med": "extension del brazo en guardia (prep.)", "arm_ext_prep_std": "variabilidad de la extension (prep.)", "n_arm_pulses_prep": "fintas / pulsos de brazo (prep.)",
    "adv_ext_frac": "avanza con el brazo extendido (frac.)", "lean_hit": "inclinacion del tronco al tocar", "lean_prep_med": "inclinacion del tronco (prep.)",
    "lean_delta_final": "cambio de inclinacion en la accion final", "knee_front_y_hit": "rodilla delantera al tocar (y rel.)", "hip_drop_hit": "caida de la cadera al tocar (torsos)",
    "bounce_prep": "rebote vertical (prep.)", "stance_prep_mean": "anchura de guardia (prep.)", "stance_prep_std": "variabilidad de la guardia", "stance_hit": "anchura de piernas al tocar",
    "retreat_depth": "terreno cedido max. (img)", "lead_lag_s": "lidera la distancia (lag s; >0 el rival me sigue)", "lead_corr": "acoplamiento de movimientos con el rival",
    "x_range_prep": "recorrido en pista (prep.)", "f_act_rel_s": "inicio de la accion final (s antes del tocado)", "act_dur_s": "duracion de la accion final (s)",
}
for _k in CS_FEATS:
    FEAT_ES.setdefault(f"cs_{_k}", f"clip_stats: {_k}")


# --------------------------------------------------------------------------------------------------- evaluacion
def auc(y, x) -> float:
    y = np.asarray(y, float); x = np.asarray(x, float)
    ok = np.isfinite(x) & np.isfinite(y)
    y, x = y[ok] > 0.5, x[ok]
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = ST.rankdata(x)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_loto(y, x, groups) -> float:
    """AUC con el SIGNO del rasgo elegido fuera de muestra (leave-one-group-out por torneo); se agrupan las
    puntuaciones orientadas de los folds y se calcula un unico AUC. <= 0.5 => la direccion no generaliza."""
    y = np.asarray(y, float); x = np.asarray(x, float); groups = np.asarray(groups).astype(str)
    ok = np.isfinite(x)
    if ok.sum() < 8:
        return np.nan
    g = np.unique(groups[ok])
    if len(g) < 3:
        return np.nan
    orient = np.full(len(x), np.nan)
    for gi in g:
        tr = ok & (groups != gi); te = ok & (groups == gi)
        a = auc(y[tr], x[tr])
        s = 1.0 if (np.isnan(a) or a >= 0.5) else -1.0
        orient[te] = s * x[te]
    return auc(y, orient)


def pair_concordance(df: pd.DataFrame, feat: str) -> tuple[float, int]:
    """P(valor del que puntua > valor del que no) por clip (empates 0.5). Elimina efectos de clip (camara, tempo)."""
    piv = df.pivot_table(index="clip_id", columns="side", values=[feat, "scored"], aggfunc="first")
    if feat not in piv or "L" not in piv[feat] or "R" not in piv[feat]:
        return np.nan, 0
    vL, vR = piv[feat]["L"].values.astype(float), piv[feat]["R"].values.astype(float)
    sL = piv["scored"]["L"].values.astype(float)
    ok = np.isfinite(vL) & np.isfinite(vR) & np.isfinite(sL)
    if ok.sum() < 5:
        return np.nan, int(ok.sum())
    d = np.where(sL[ok] > 0.5, vL[ok] - vR[ok], vR[ok] - vL[ok])
    return float(np.mean(np.where(d > 0, 1.0, np.where(d < 0, 0.0, 0.5)))), int(ok.sum())


def boot_indices(df: pd.DataFrame, B: int, rng: np.random.Generator) -> list[np.ndarray]:
    """B remuestreos por CLIP (las dos filas de un clip van juntas) -> listas de indices de fila."""
    codes, uniq = pd.factorize(df["clip_id"].values)
    if len(uniq) < 6:
        return []
    rows_of = [np.where(codes == k)[0] for k in range(len(uniq))]
    out = []
    for _ in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        out.append(np.concatenate([rows_of[k] for k in pick]))
    return out


def bootstrap_auc(y: np.ndarray, x: np.ndarray, idx_sets: list[np.ndarray]) -> tuple[float, float, float]:
    """IC 95 % percentil del AUC y estabilidad (frac. de replicas en el mismo lado de 0.5 que la estimacion puntual)."""
    if not idx_sets:
        return np.nan, np.nan, np.nan
    a0 = auc(y, x)
    if np.isnan(a0):
        return np.nan, np.nan, np.nan
    vals = np.array([auc(y[ii], x[ii]) for ii in idx_sets])
    vals = vals[np.isfinite(vals)]
    if len(vals) < 10:
        return np.nan, np.nan, np.nan
    lo, hi = np.percentile(vals, [2.5, 97.5])
    stab = float(np.mean((vals - 0.5) * (a0 - 0.5) > 0))
    return float(lo), float(hi), stab


def evaluate(df: pd.DataFrame, feats: list[str], B: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    subsets = {"todas": df, "1_luz": df[df["n_valid_lights"] == 1], "2_luces": df[df["n_valid_lights"] == 2]}
    subsets = {k: d.reset_index(drop=True) for k, d in subsets.items()}
    bidx = {k: boot_indices(d, B, rng) for k, d in subsets.items()}
    rows = []
    # simetria por pares: el rasgo vale lo mismo para L y R en (casi) todos los clips -> inutil para 'quien puntua'
    for f in feats:
        piv = df.pivot_table(index="clip_id", columns="side", values=f, aggfunc="first")
        sym = False
        if "L" in piv and "R" in piv:
            d = (piv["L"] - piv["R"]).abs()
            sym = bool(np.isfinite(d).sum() >= 5 and (d[np.isfinite(d)] < 1e-9).mean() > 0.95)
        for sub, d in subsets.items():
            x = d[f].values.astype(float); y = d["scored"].values
            n = int(np.isfinite(x).sum())
            if n < 8:
                rows.append({"feature": f, "subset": sub, "n_rows": n, "n_clips": int(d.loc[np.isfinite(x), "clip_id"].nunique())})
                continue
            a = auc(y, x)
            al = auc_loto(y, x, d["tournament_id"].fillna("?").values)
            pc, npairs = pair_concordance(d, f)
            lo, hi, stab = bootstrap_auc(y.astype(float), x, bidx[sub])
            rows.append({"feature": f, "subset": sub, "kind": ("clip_stats" if f.startswith("cs_") else "nuevo"), "pair_symmetric": sym,
                         "n_rows": n, "n_clips": int(d.loc[np.isfinite(x), "clip_id"].nunique()), "n_tournaments": int(d.loc[np.isfinite(x), "tournament_id"].nunique()),
                         "auc": a, "auc_dir": ("mayor->puntua" if a >= 0.5 else "menor->puntua"), "auc_abs": abs(a - 0.5) + 0.5,
                         "auc_loto": al, "pair_conc": pc, "n_pairs": npairs, "ci_lo": lo, "ci_hi": hi, "boot_stability": stab,
                         "mean_scored": float(np.nanmean(x[y > 0.5])), "mean_not": float(np.nanmean(x[y < 0.5])), "desc": FEAT_ES.get(f, f)})
    return pd.DataFrame(rows)


def correlations(df: pd.DataFrame, feats: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    sub = df[feats].apply(pd.to_numeric, errors="coerce")
    keep = [f for f in feats if sub[f].notna().sum() >= 10 and sub[f].nunique() > 2]
    C = sub[keep].corr(method="spearman", min_periods=10)
    pairs = []
    for i, a in enumerate(keep):
        for b in keep[i + 1:]:
            r = C.loc[a, b]
            if np.isfinite(r) and abs(r) >= 0.7:
                pairs.append({"a": a, "b": b, "spearman": round(float(r), 3)})
    return C, pd.DataFrame(pairs).sort_values("spearman", key=lambda s: -s.abs()) if pairs else pd.DataFrame(columns=["a", "b", "spearman"])


# --------------------------------------------------------------------------------------------------- perfil de estilo
def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan
    r = ST.rankdata(np.concatenate([a, b]))
    ua = r[:len(a)].sum() - len(a) * (len(a) + 1) / 2
    return float(2 * ua / (len(a) * len(b)) - 1)


RADAR = ["dist_prep_mean", "prep_len_s", "cadence_hz", "frac_opp_ret_prep", "react_adv_s", "ext_lunge_lag_s", "closing_v_max",
         "contacts_per_s_prep", "n_accel_peaks", "wrist_h_prep", "lean_hit", "step_interval_cv", "retreat_depth", "own_share_closing", "n_arm_pulses_prep"]
RADAR_ES = {"dist_prep_mean": "distancia", "prep_len_s": "preparacion", "cadence_hz": "cadencia", "frac_opp_ret_prep": "presion", "react_adv_s": "reaccion (lenta)",
            "ext_lunge_lag_s": "brazo tarde", "closing_v_max": "cierre explosivo", "contacts_per_s_prep": "busca el hierro", "n_accel_peaks": "cambios de ritmo",
            "wrist_h_prep": "mano alta", "lean_hit": "inclinacion", "step_interval_cv": "pasos irregulares", "retreat_depth": "cede terreno", "own_share_closing": "cierra ella/el",
            "n_arm_pulses_prep": "fintas"}
SENT = {  # (texto si percentil alto, texto si percentil bajo)
    "dist_prep_mean": ("mantiene una distancia larga en la preparacion", "trabaja a distancia corta"),
    "prep_len_s": ("prepara mucho: fases largas entre el ultimo cambio de sentido y la accion final", "ataca pronto, con poca preparacion"),
    "cadence_hz": ("juego de pies de cadencia alta (pasos cortos y rapidos)", "pasos largos y cadencia baja"),
    "frac_opp_ret_prep": ("toca sobre todo tras hacer retroceder al rival (presion)", "toca sin hacer retroceder al rival (espera, contra-tempo o respuesta)"),
    "react_adv_s": ("deja venir al rival antes de reaccionar", "reacciona muy rapido al avance rival"),
    "ext_lunge_lag_s": ("sale de piernas con el brazo doblado (extiende tarde)", "extiende claramente antes de salir de piernas (ataque correcto)"),
    "closing_v_max": ("cierra la distancia de forma explosiva", "cierra la distancia de forma progresiva"),
    "contacts_per_s_prep": ("busca el hierro en la preparacion (batimientos / tomas)", "evita el hierro: ausencia de hoja"),
    "n_accel_peaks": ("muchos cambios de ritmo", "ritmo uniforme, sin cambios de velocidad"),
    "wrist_h_prep": ("mano armada alta en guardia", "mano armada baja (guardia baja / invitacion)"),
    "lean_hit": ("se inclina mucho hacia delante al tocar", "tronco vertical al tocar"),
    "step_interval_cv": ("juego de pies irregular (rompe el ritmo de los pasos)", "juego de pies muy regular"),
    "retreat_depth": ("cede mucho terreno antes de tocar (defensa en retroceso)", "apenas cede terreno"),
    "own_share_closing": ("es quien cierra la distancia en la accion final", "toca sobre el rival que viene (contra / respuesta)"),
    "n_arm_pulses_prep": ("muchas fintas / amagos de brazo antes de la accion final", "brazo muy quieto antes de la accion final"),
    "hand_motion_prep": ("mano inquieta en la preparacion", "mano muy tranquila en la preparacion"),
    "hip_drop_hit": ("fondo profundo (baja mucho la cadera al tocar)", "toca sin bajar la cadera (fondo corto / extension)"),
    "hip_acc_max_final": ("arranque explosivo en la accion final", "arranque suave en la accion final"),
    "dist_prep_slope": ("acorta la distancia progresivamente durante la preparacion", "la distancia se abre o se mantiene durante la preparacion"),
    "frac_still_prep": ("pasa mucho tiempo quieto/a en la preparacion", "siempre en movimiento en la preparacion"),
    "lead_lag_s": ("dicta la distancia: el rival reacciona a sus movimientos", "reacciona a los movimientos del rival"),
}


def profile(df: pd.DataFrame, focus: str, feats: list[str]) -> pd.DataFrame:
    me = df[df["fencer_name"] == focus]; pop = df[df["fencer_name"] != focus]
    rows = []
    for f in feats:
        a = me[f].values.astype(float); b = pop[f].values.astype(float)
        a_ok, b_ok = a[np.isfinite(a)], b[np.isfinite(b)]
        if len(a_ok) < 5 or len(b_ok) < 10:
            continue
        pct = float(ST.percentileofscore(b_ok, np.median(a_ok), kind="mean"))
        try:
            p = float(ST.mannwhitneyu(a_ok, b_ok, alternative="two-sided").pvalue)
        except Exception:
            p = np.nan
        s = me["scored"].values > 0.5
        fa = np.isfinite(a)
        n_in = (int((s & fa).sum()), int((~s & fa).sum()))
        enough = min(n_in) >= 8            # minimo por clase para el AUC intra-tirador (si no, NaN)
        d_in = np.nanmedian(a[s]) - np.nanmedian(a[~s]) if enough else np.nan
        rows.append({"feature": f, "desc": FEAT_ES.get(f, f), "n_focus": len(a_ok), "n_pop": len(b_ok), "focus_median": np.median(a_ok), "pop_median": np.median(b_ok),
                     "pop_p25": np.percentile(b_ok, 25), "pop_p75": np.percentile(b_ok, 75), "focus_pct_in_pop": pct, "cliffs_delta": cliffs_delta(a_ok, b_ok), "mw_p": p,
                     "focus_scored_minus_not": d_in, "auc_within_focus": auc(me["scored"].values, a) if enough else np.nan,
                     "n_within": f"{n_in[0]}/{n_in[1]}"})
    return pd.DataFrame(rows)


def sentences(prof: pd.DataFrame, focus: str, hi=75, lo=25) -> list[str]:
    out = []
    if not len(prof):
        return out
    P = prof.set_index("feature")
    for f, (t_hi, t_lo) in SENT.items():
        if f not in P.index:
            continue
        pct = P.loc[f, "focus_pct_in_pop"]
        if pct >= hi:
            out.append(f"{t_hi} (percentil {pct:.0f} de la poblacion, n={int(P.loc[f, 'n_focus'])})")
        elif pct <= lo:
            out.append(f"{t_lo} (percentil {pct:.0f}, n={int(P.loc[f, 'n_focus'])})")
    # cuando puntua vs cuando la/lo tocan
    w = P[np.isfinite(P["auc_within_focus"])].copy()
    if len(w):
        w["dev"] = (w["auc_within_focus"] - 0.5).abs()
        for f, r in w.sort_values("dev", ascending=False).head(3).iterrows():
            if r["dev"] < 0.15:
                continue
            more = "mayor" if r["auc_within_focus"] > 0.5 else "menor"
            out.append(f"cuando puntua, '{FEAT_ES.get(f, f)}' es {more} que cuando le tocan (AUC intra-tirador {r['auc_within_focus']:.2f}, n puntua/no = {r['n_within']}; exploratorio)")
    return out


# --------------------------------------------------------------------------------------------------- figuras
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def fig_small_multiples(df: pd.DataFrame, ev: pd.DataFrame, out: Path, top: int = 12):
    plt = _plt()
    e = ev[(ev["subset"] == "todas") & (~ev["pair_symmetric"].fillna(False).astype(bool)) & ev["auc"].notna()].copy()
    e["score"] = (e["auc_loto"].fillna(0.5) - 0.5).abs() * 0.5 + (e["auc"] - 0.5).abs() * 0.5
    e = e.sort_values("score", ascending=False).head(top)
    if not len(e):
        return
    n = len(e); nc = 4; nr = int(np.ceil(n / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.1 * nr)); axes = np.atleast_1d(axes).ravel()
    e2 = ev[ev["subset"] == "2_luces"].set_index("feature"); e1 = ev[ev["subset"] == "1_luz"].set_index("feature")
    for ax, (_, r) in zip(axes, e.iterrows()):
        f = r["feature"]; x = df[f].astype(float); y = df["scored"] > 0.5
        a, b = x[y & x.notna()], x[~y & x.notna()]
        lo_, hi_ = np.nanpercentile(x, [1, 99])
        bins = np.linspace(lo_, hi_, 16) if hi_ > lo_ else 10
        ax.hist(b, bins=bins, alpha=0.55, color="#888", label="no puntua", density=True)
        ax.hist(a, bins=bins, alpha=0.55, color="#d62728", label="puntua", density=True)
        a2 = e2["auc"].get(f, np.nan); a1 = e1["auc"].get(f, np.nan)
        ax.set_title(f"{FEAT_ES.get(f, f)[:44]}\nAUC {r['auc']:.2f} [{r['ci_lo']:.2f},{r['ci_hi']:.2f}] LOTO {r['auc_loto']:.2f} | 1L {a1:.2f} 2L {a2:.2f}", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes[n:]:
        ax.axis("off")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Rasgos con mayor AUC para 'este tirador puntua' (fila = tirador x clip; n={len(df)} filas, {df['clip_id'].nunique()} clips). EXPLORATORIO", fontsize=10)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


def fig_forest(ev: pd.DataFrame, out: Path, top: int = 20):
    plt = _plt()
    e = ev[(ev["subset"] == "todas") & (~ev["pair_symmetric"].fillna(False).astype(bool)) & ev["auc"].notna()].copy()
    e["score"] = (e["auc_loto"].fillna(0.5) - 0.5).abs()
    e = e.sort_values("score", ascending=False).head(top)
    if not len(e):
        return
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(e) + 1.5))
    yy = np.arange(len(e))[::-1]
    ax.hlines(yy, e["ci_lo"], e["ci_hi"], color="#555", lw=2)
    ax.plot(e["auc"], yy, "o", color="#d62728", label="AUC (todas)")
    ax.plot(e["auc_loto"], yy, "s", color="#1f77b4", mfc="none", label="AUC LOTO (signo fuera de muestra)")
    e2 = ev[ev["subset"] == "2_luces"].set_index("feature")
    ax.plot([e2["auc"].get(f, np.nan) for f in e["feature"]], yy, "^", color="#2ca02c", label="AUC 2 luces")
    ax.axvline(0.5, color="k", lw=0.8)
    ax.set_yticks(yy); ax.set_yticklabels([FEAT_ES.get(f, f)[:48] for f in e["feature"]], fontsize=8)
    ax.set_xlabel("AUC univariante (IC 95 % bootstrap por clip)"); ax.legend(fontsize=8, loc="lower right"); ax.set_xlim(0.1, 0.9)
    ax.set_title("Quien puntua: rasgos ordenados por |AUC LOTO - 0.5|", fontsize=10)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


def fig_corr(C: pd.DataFrame, out: Path):
    plt = _plt()
    if C.empty:
        return
    # ordenar por clustering jerarquico simple para ver bloques
    from scipy.cluster.hierarchy import linkage, leaves_list
    M = C.fillna(0).values
    try:
        order = leaves_list(linkage(1 - np.abs(M), "average"))
    except Exception:
        order = np.arange(len(M))
    cols = [C.columns[i] for i in order]
    fig, ax = plt.subplots(figsize=(0.28 * len(cols) + 3, 0.28 * len(cols) + 2.5))
    im = ax.imshow(C.loc[cols, cols].values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols))); ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90, fontsize=6); ax.set_yticklabels(cols, fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.03); ax.set_title("Correlacion de Spearman entre rasgos (filas tirador x clip)", fontsize=10)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


def fig_radar(prof: pd.DataFrame, focus: str, out: Path):
    plt = _plt()
    P = prof.set_index("feature")
    feats = [f for f in RADAR if f in P.index]
    if len(feats) < 4:
        return
    vals = [P.loc[f, "focus_pct_in_pop"] for f in feats]
    ang = np.linspace(0, 2 * np.pi, len(feats), endpoint=False).tolist()
    v = vals + vals[:1]; a = ang + ang[:1]
    fig = plt.figure(figsize=(7, 7)); ax = fig.add_subplot(111, polar=True)
    ax.plot(a, [50] * len(a), color="#888", lw=1, ls="--", label="mediana de la poblacion (p50)")
    ax.fill(a, v, color="#d62728", alpha=0.25); ax.plot(a, v, color="#d62728", lw=2, label=focus)
    ax.set_xticks(ang); ax.set_xticklabels([RADAR_ES.get(f, f) for f in feats], fontsize=9)
    ax.set_ylim(0, 100); ax.set_yticks([25, 50, 75]); ax.set_yticklabels(["p25", "p50", "p75"], fontsize=7)
    ax.set_title(f"Firma de estilo de {focus}: percentil de su mediana dentro de la poblacion (n={int(P['n_focus'].max())} filas)", fontsize=10, pad=18)
    ax.legend(loc="lower right", bbox_to_anchor=(1.15, -0.1), fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


def fig_violins(df: pd.DataFrame, prof: pd.DataFrame, focus: str, out: Path, top: int = 10):
    plt = _plt()
    p = prof[np.isfinite(prof["cliffs_delta"])].copy()
    p["d"] = p["cliffs_delta"].abs(); p = p.sort_values("d", ascending=False).head(top)
    if not len(p):
        return
    n = len(p); nc = 5; nr = int(np.ceil(n / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.4 * nc, 3.2 * nr)); axes = np.atleast_1d(axes).ravel()
    for ax, (_, r) in zip(axes, p.iterrows()):
        f = r["feature"]
        a = df.loc[df["fencer_name"] == focus, f].astype(float).dropna().values; b = df.loc[df["fencer_name"] != focus, f].astype(float).dropna().values
        parts = ax.violinplot([b, a], positions=[0, 1], showmedians=True, widths=0.8)
        for body, c in zip(parts["bodies"], ["#888", "#d62728"]):
            body.set_facecolor(c); body.set_alpha(0.5)
        ax.set_xticks([0, 1]); ax.set_xticklabels([f"poblacion\n(n={len(b)})", f"{focus.split()[-1]}\n(n={len(a)})"], fontsize=8)
        ax.set_title(f"{FEAT_ES.get(f, f)[:40]}\npct {r['focus_pct_in_pop']:.0f} | delta Cliff {r['cliffs_delta']:+.2f} | p={r['mw_p']:.3f}", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(f"{focus} frente a la poblacion: rasgos con mayor diferencia (delta de Cliff). Exploratorio.", fontsize=10)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


# --------------------------------------------------------------------------------------------------- informe
def _md_table(df: pd.DataFrame, cols: list[str], fmt: dict | None = None, max_rows: int = 30) -> str:
    fmt = fmt or {}
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.head(max_rows).iterrows():
        cells = []
        for c in cols:
            v = r.get(c)
            if isinstance(v, (float, np.floating)):
                cells.append("" if not np.isfinite(v) else (fmt.get(c, "{:.2f}")).format(v))
            else:
                cells.append(str(v) if v is not None else "")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(out_dir: Path, df: pd.DataFrame, ev: pd.DataFrame, pairs: pd.DataFrame, prof: pd.DataFrame | None, focus: str, sents: list[str], dirs_used: list[str], t_run: float):
    n_clips = df["clip_id"].nunique(); n1 = df[df.n_valid_lights == 1]["clip_id"].nunique(); n2 = df[df.n_valid_lights == 2]["clip_id"].nunique()
    n_t = df["tournament_id"].nunique()
    ok = ev[(ev["subset"] == "todas") & ev["auc"].notna() & (~ev["pair_symmetric"].fillna(False).astype(bool))].copy()
    ok["score"] = (ok["auc_loto"].fillna(0.5) - 0.5).abs()
    top_all = ok.sort_values("score", ascending=False)
    e2 = ev[(ev["subset"] == "2_luces") & ev["auc"].notna() & (~ev["pair_symmetric"].fillna(False).astype(bool))].copy()
    e2["score"] = (e2["auc"] - 0.5).abs(); e2 = e2.sort_values("score", ascending=False)
    e1 = ev[(ev["subset"] == "1_luz") & ev["auc"].notna() & (~ev["pair_symmetric"].fillna(False).astype(bool))].copy()
    e1["score"] = (e1["auc_loto"].fillna(0.5) - 0.5).abs(); e1 = e1.sort_values("score", ascending=False)
    sym = ev[(ev["subset"] == "todas") & ev["pair_symmetric"].fillna(False).astype(bool)]["feature"].tolist()
    cols = ["feature", "desc", "n_rows", "auc", "ci_lo", "ci_hi", "auc_loto", "pair_conc", "boot_stability", "auc_dir"]
    fmt = {"auc": "{:.3f}", "ci_lo": "{:.2f}", "ci_hi": "{:.2f}", "auc_loto": "{:.3f}", "pair_conc": "{:.2f}", "boot_stability": "{:.2f}", "n_rows": "{:.0f}"}
    L = []
    L.append("# discover.py - Rasgos nuevos de video para florete: quien puntua y estilo del tirador\n")
    L.append(f"_Generado automaticamente por discover.py ({time.strftime('%Y-%m-%d %H:%M')}; {t_run:.0f} s). La seccion 'Interpretacion y recomendaciones' se revisa a mano._\n")
    L.append("## 0. Datos y advertencia de honestidad\n")
    L.append(f"* Directorios: {', '.join(dirs_used)}.")
    L.append(f"* **{n_clips} clips** ({n1} con 1 luz = decide el aparato, {n2} con 2 luces = decision arbitral), {len(df)} filas tirador x clip, {n_t} torneos, {df['fencer_name'].nunique()} tiradores.")
    L.append(f"* Etiqueta: `scored` = `touch` (index/manifest) coincide con el lado. Cada clip aporta una fila positiva y una negativa (perfectamente anticorreladas).")
    L.append("* **EXPLORATORIO**: con estas n, un AUC univariante de 0.60 tiene un IC 95 % de +-0.10 o mas. Se reportan: AUC agrupado, IC bootstrap "
             "(remuestreo por clip), **AUC LOTO** (el signo del rasgo se decide fuera de muestra, leave-one-tournament-out; <= 0.5 = la direccion no generaliza), "
             "concordancia por pares (P[valor del que puntua > valor del rival] dentro del mismo clip) y estabilidad bootstrap (fraccion de replicas en el mismo lado de 0.5).")
    L.append("* Los rasgos 'pair_symmetric' (misma cifra para los dos tiradores del clip: distancia media, contactos totales...) no pueden decir quien puntua y solo se usan para estilo: "
             + (", ".join(f"`{s}`" for s in sym) if sym else "ninguno") + ".\n")
    L.append("## 1. Rasgos candidatos implementados (por tirador y clip)\n")
    L.append("Funcion `fencer_discover_features(X, names, fps, res, side, torso_img)`; ventana de preparacion = [inicio de la ventana, inicio de la accion final `f_act`), "
             "con `f_act` = min(inicio del fondo, inicio de la extension) del arbitro por reglas (o parada / t_init / tocado - 0.4 s si faltan; `act_default` = 1 marca ese caso).\n")
    L.append(_md_table(pd.DataFrame([{"rasgo": f, "descripcion": FEAT_ES.get(f, f)} for f in NEW_FEATS]), ["rasgo", "descripcion"], max_rows=100))
    L.append(f"\nAdemas se arrastran {len(CS_FEATS)} rasgos de `clip_stats` (prefijo `cs_`) para comparar.\n")
    L.append("## 2. Quien puntua: AUC univariante\n")
    # inversion de signo 1 luz vs 2 luces (hallazgo principal): pivot de AUC por subconjunto
    pv = ev[ev["auc"].notna() & (~ev["pair_symmetric"].fillna(False).astype(bool))].pivot_table(index="feature", columns="subset", values="auc", aggfunc="first")
    n2r = ev[ev["subset"] == "2_luces"].set_index("feature")["n_rows"] if "n_rows" in ev else None
    if {"1_luz", "2_luces"} <= set(pv.columns):
        pv = pv.dropna(subset=["1_luz", "2_luces"]).copy()
        pv["n_rows_2L"] = [n2r.get(f, np.nan) if n2r is not None else np.nan for f in pv.index]
        pv["flip"] = (pv["1_luz"] - 0.5) * (pv["2_luces"] - 0.5) < 0
        pv["gap"] = (pv["1_luz"] - pv["2_luces"]).abs()
        pv = pv[(pv["gap"] >= 0.2) & (pv["n_rows_2L"] >= 15)].sort_values("gap", ascending=False).reset_index()
        pv["desc"] = pv["feature"].map(lambda f: FEAT_ES.get(f, f))
        L.append("### 2.0 Rasgos cuyo AUC cambia (o se invierte) entre 1 luz y 2 luces (|dif| >= 0.2, >= 15 filas con 2 luces)\n")
        L.append("Con 1 luz decide el aparato (el atacante que fallo no enciende luz); con 2 luces decide la prioridad. Un rasgo util para el modelo debe poder interactuar con `n_valid_lights`.\n")
        L.append(_md_table(pv, ["feature", "desc", "1_luz", "2_luces", "todas", "n_rows_2L", "flip"], {"1_luz": "{:.2f}", "2_luces": "{:.2f}", "todas": "{:.2f}", "n_rows_2L": "{:.0f}"}, 25) if len(pv) else "_ninguno_")
        L.append("")
    L.append("### 2.1 Todas las luces (ordenado por |AUC LOTO - 0.5|)\n")
    L.append(_md_table(top_all, cols, fmt, 25))
    L.append("\n### 2.2 Solo 2 luces (decision arbitral)\n")
    L.append(f"n = {n2} clips: AUC agrupado (LOTO solo si hay >= 3 torneos con datos).\n")
    L.append(_md_table(e2, cols, fmt, 20))
    L.append("\n### 2.3 Solo 1 luz (decide el aparato)\n")
    L.append(_md_table(e1, cols, fmt, 15))
    L.append("\n### 2.4 Redundancia (|Spearman| >= 0.7)\n")
    L.append(_md_table(pairs, ["a", "b", "spearman"], {"spearman": "{:+.2f}"}, 40) if len(pairs) else "_sin pares redundantes_")
    L.append("\n![corr](fig_corr.png)\n")
    L.append("![small multiples](fig_auc_small_multiples.png)\n")
    L.append("![forest](fig_auc_forest.png)\n")
    if prof is not None and len(prof):
        L.append(f"## 3. Perfil de estilo: {focus}\n")
        n_me = int(df[df["fencer_name"] == focus]["clip_id"].nunique())
        L.append(f"{n_me} clips de {focus} frente a {int(df[df['fencer_name'] != focus]['clip_id'].nunique())} clips del resto (poblacion = todas las demas filas tirador x clip, "
                 "incluidos sus rivales). `focus_pct_in_pop` = percentil de SU mediana dentro de la poblacion; delta de Cliff y p de Mann-Whitney sin corregir (exploratorio).\n")
        pcols = ["feature", "desc", "n_focus", "focus_median", "pop_median", "pop_p25", "pop_p75", "focus_pct_in_pop", "cliffs_delta", "mw_p", "auc_within_focus"]
        pf = {"n_focus": "{:.0f}", "focus_median": "{:.3f}", "pop_median": "{:.3f}", "pop_p25": "{:.3f}", "pop_p75": "{:.3f}", "focus_pct_in_pop": "{:.0f}", "cliffs_delta": "{:+.2f}", "mw_p": "{:.3f}", "auc_within_focus": "{:.2f}"}
        pp = prof.copy(); pp["d"] = pp["cliffs_delta"].abs(); pp = pp.sort_values("d", ascending=False)
        L.append(_md_table(pp, pcols, pf, 25))
        L.append("\n**Firma (frases generadas a partir de percentiles, umbrales p75 / p25):**\n")
        L.extend([f"* {s}" for s in sents] or ["* (sin rasgos fuera de p25-p75)"])
        L.append("\n![radar](fig_focus_radar.png)\n")
        L.append("![violines](fig_focus_violins.png)\n")
    else:
        L.append(f"## 3. Perfil de estilo\n\n_No hay ningun tirador con >= min_focus clips ({focus} todavia no alcanza el minimo); se generara al reejecutar (`rerun.py`)._\n")
    auto = "\n".join(L)
    (out_dir / "REPORT_auto.md").write_text(auto, encoding="utf-8")
    notes = HERE / "REPORT_notes.md"          # interpretacion y recomendaciones escritas a mano (se conservan al reejecutar)
    txt = auto + "\n" + (notes.read_text(encoding="utf-8") if notes.is_file() else "## 4. Interpretacion y recomendaciones\n\n_(pendiente)_\n")
    (out_dir / "REPORT.md").write_text(txt, encoding="utf-8")
    return txt


# --------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="*", default=None)
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--focus", default="Alice Volpi")
    ap.add_argument("--min-focus", type=int, default=20)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--require-index", action="store_true", help="solo usar directorios con index.csv (para foil/ en curso)")
    ap.add_argument("--max-clips", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    dirs = a.dirs or DEFAULT_DIRS
    items, used = [], []
    for d in dirs:
        if not os.path.isdir(d):
            print(f"[skip] no existe: {d}"); continue
        if a.require_index and not os.path.isfile(os.path.join(d, "index.csv")) and Path(d).name == "foil":
            print(f"[skip] sin index.csv todavia: {d}"); continue
        it = load_dir(d)
        print(f"[dir] {d}: {len(it)} clips con etiqueta" + ("" if os.path.isfile(os.path.join(d, 'index.csv')) else " (sin index.csv: meta npz + manifest_foil.csv)"))
        if it:
            items += it; used.append(d)
    if a.max_clips:
        items = items[:a.max_clips]
    rows, errs = [], []
    for k, (p, row) in enumerate(items):
        try:
            rows.extend(process_clip(p, row))
        except Exception as e:
            errs.append((row.get("clip_id"), repr(e)))
        if (k + 1) % 25 == 0:
            print(f"  {k + 1}/{len(items)} clips ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    if errs:
        print(f"[warn] {len(errs)} clips con error: {errs[:3]}")
    if not len(df):
        print("sin datos"); return
    # de-duplicar por (clip_id, side) si el mismo clip esta en dos directorios
    df = df.drop_duplicates(["clip_id", "side"], keep="first").reset_index(drop=True)
    df.to_csv(out_dir / "discover_features.csv", index=False)
    print(f"[features] {df.shape} -> discover_features.csv ({time.time() - t0:.0f} s)")
    feats = [f for f in NEW_FEATS + [f"cs_{k}" for k in CS_FEATS] if f in df.columns and pd.to_numeric(df[f], errors="coerce").notna().sum() >= 8]
    for f in feats:
        df[f] = pd.to_numeric(df[f], errors="coerce")
    ev = evaluate(df, feats, B=a.boot)
    ev.to_csv(out_dir / "discover_auc.csv", index=False)
    print(f"[auc] {ev.shape} -> discover_auc.csv ({time.time() - t0:.0f} s)")
    C, pairs = correlations(df, feats)
    C.to_csv(out_dir / "discover_corr.csv")
    fig_corr(C, out_dir / "fig_corr.png")
    fig_small_multiples(df, ev, out_dir / "fig_auc_small_multiples.png")
    fig_forest(ev, out_dir / "fig_auc_forest.png")
    prof, sents = None, []
    counts = df.groupby("fencer_name")["clip_id"].nunique().sort_values(ascending=False)
    focus = a.focus
    if counts.get(focus, 0) < a.min_focus and len(counts) and counts.iloc[0] >= a.min_focus:
        focus = counts.index[0]
    if counts.get(focus, 0) >= a.min_focus:
        prof = profile(df, focus, feats)
        safe = unicodedata.normalize("NFKD", focus).encode("ascii", "ignore").decode().replace(" ", "_")
        prof.to_csv(out_dir / f"discover_profile_{safe}.csv", index=False)
        sents = sentences(prof, focus)
        fig_radar(prof, focus, out_dir / "fig_focus_radar.png")
        fig_violins(df, prof, focus, out_dir / "fig_focus_violins.png")
        print(f"[profile] {focus}: {counts[focus]} clips; {len(sents)} frases")
    else:
        print(f"[profile] ningun tirador con >= {a.min_focus} clips (max: {counts.head(3).to_dict()})")
    write_report(out_dir, df, ev, pairs, prof, focus, sents, used, time.time() - t0)
    print(f"[done] {time.time() - t0:.0f} s -> {out_dir}")


if __name__ == "__main__":
    main()
