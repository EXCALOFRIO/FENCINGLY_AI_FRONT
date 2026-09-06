"""Zumbador del aparato como ancla / comprobacion cruzada del tocado (agents/audio_touch + agents/audio_v2).

API:
  buzzer_onset(path_or_wav, prior=None, band_hint=None) -> dict(t_buzzer_s, confidence, f_peak_hz, duration_s, snr_db,
                                                              n_events, events, band_hz)
  touch_qc(t_buzzer, t_touch, tournament_offset=None, conf=None) -> flag ('ok' | 'audio_disagrees' | 'low_conf' | 'no_audio')
  tournament_offsets(index_df) -> DataFrame por torneo: offset mediano audio-overlay (t_buzzer - t_touch), MAD, n, f_peak_hz

Hallazgos que motivan el diseno (agents/audio_touch/REPORT.md, agents/audio_v2/REPORT.md):
  * el tono es estrecho y estable pero su frecuencia depende del APARATO: ~3.2 kHz en la mayoria (Belgrado, Serbia,
    Euros, Turin, Tbilisi, Cairo epee, Budapest), ~4.0 kHz en Cairo Mundial 2022 y Orleans, ~4.4 kHz a pulsos en Incheon.
    -> se busca en 2.5-4.6 kHz y se acepta un `band_hint` (Hz centrales o (lo, hi)) aprendido del torneo.
  * los zumbadores de las pistas vecinas suenan igual: la confianza del tono NO prueba que el tocado sea de este clip;
    el detector elige por SNR + posicion en el clip y admite un `prior=(t0, t1)` (fin del reloj, t_touch del overlay...).
  * hay un offset sistematico audio-overlay por torneo (-0.3..+0.2 s: latencia de la grafica / sincronia A-V) ->
    `tournament_offsets` lo aprende con los clips de 1 luz y `touch_qc` lo descuenta antes de comparar.
Metodo del detector: STFT (2048, hop 10 ms) en dB -> prominencia tonal P = dB - mediana en frecuencia (+-300 Hz) ->
tramos con P > 8 dB durante >= 0.3 s en la banda, partidos por salto de frecuencia / escalon de nivel -> confianza =
sigmoides de SNR, duracion, estabilidad y limpieza armonica -> onset = maxima derivada del nivel bruto en +-80 ms.
Sin dependencias fuera de numpy/scipy (+ ffmpeg de imageio para mp4 via .audio).
"""
from __future__ import annotations
import subprocess, tempfile
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from .audio import ffmpeg_exe, load_wav, BUZZER_SEARCH_BAND

BAND = BUZZER_SEARCH_BAND            # (2500, 4600) Hz: cubre los aparatos vistos (3.2 / 4.0 / 4.4 kHz)
HINT_HALF_BW_HZ = 90.0               # band_hint escalar -> f0 +- 90 Hz (el tono se mueve +-1-2 bins de 23 Hz entre clips)
QC_TOL_S = 0.6                       # |t_buzzer - offset - t_touch| > QC_TOL_S con conf >= QC_MIN_CONF -> 'audio_disagrees'
QC_MIN_CONF = 0.8


def load_any(path_or_wav, sr_out=48000):
    """(x, sr) | wav -> lee; mp4/otros -> extrae con ffmpeg a wav temporal mono."""
    if isinstance(path_or_wav, tuple):
        return path_or_wav
    p = Path(path_or_wav)
    if p.suffix.lower() == ".wav":
        return load_wav(p)
    ff = ffmpeg_exe()
    if not ff:
        raise RuntimeError("ffmpeg no disponible")
    tmp = Path(tempfile.mkdtemp()) / (p.stem + ".wav")
    r = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-i", str(p), "-vn", "-ac", "1", "-ar", str(sr_out), "-f", "wav", str(tmp)],
                       capture_output=True)
    if r.returncode != 0 or not tmp.is_file() or tmp.stat().st_size < 1000:
        raise RuntimeError("sin pista de audio")
    x, sr = load_wav(tmp)
    try:
        tmp.unlink(); tmp.parent.rmdir()
    except Exception:
        pass
    return x, sr


def stft_db(x, sr, n_fft=2048, hop_s=0.010):
    hop = max(1, int(round(hop_s * sr)))
    if sr < 2 * BAND[1] + 500:
        raise ValueError("sr demasiado bajo para la banda del zumbador")
    win = np.hanning(n_fft).astype(np.float32)
    pad = np.pad(x.astype(np.float32), (n_fft // 2, n_fft // 2))
    frames = np.lib.stride_tricks.sliding_window_view(pad, n_fft)[::hop]
    S = np.abs(np.fft.rfft(frames * win, axis=1))
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    t = np.arange(len(S)) * hop / sr
    return 20 * np.log10(S + 1e-7), f, t


def prominence(Sdb, f, half_bw_hz=300.0, lo=1500.0, hi=6000.0):
    """P[t, k] = dB - mediana movil en frecuencia (+-half_bw_hz) en la sub-banda [lo, hi]."""
    m = (f >= lo) & (f <= hi)
    df = f[1] - f[0]
    w = int(2 * round(half_bw_hz / df) + 1)
    sub = Sdb[:, m]
    bg = median_filter(sub, size=(1, w), mode="nearest")
    return sub - bg, f[m]


def _runs(mask, max_gap=2):
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    out = []; s = idx[0]; prev = idx[0]
    for i in idx[1:]:
        if i - prev > max_gap + 1:
            out.append((s, prev + 1)); s = i
        prev = i
    out.append((s, prev + 1))
    return out


def _sig(x, x0, k):
    return 1.0 / (1.0 + np.exp(-(x - x0) / k))


def tone_track(P, fb, band=BAND, smooth_s=0.05, hop_s=0.010):
    """Por trama: V[t] = maxima prominencia (suavizada, +-1 bin) en la banda; F[t] = bin de ese maximo."""
    ks = np.flatnonzero((fb >= band[0]) & (fb <= band[1]))
    ks = ks[(ks >= 1) & (ks < P.shape[1] - 1)]
    ksm = max(1, int(round(smooth_s / hop_s)))
    Pm = np.maximum.reduce([P[:, ks - 1], P[:, ks], P[:, ks + 1]])
    Ps = uniform_filter1d(Pm, size=ksm, axis=0, mode="nearest")
    j = Ps.argmax(1)
    V = Ps[np.arange(len(Ps)), j]
    return V, ks[j], ks, Pm, Ps


def _split_by_freq(F, i0, i1, max_jump_bins=6, min_len=3):
    seg = F[i0:i1]
    out = []; s = 0; ref = np.median(seg[:max(3, min(10, len(seg)))])
    n_off = 0
    for i in range(len(seg)):
        if abs(seg[i] - ref) > max_jump_bins:
            n_off += 1
            if n_off >= min_len:
                if i - min_len + 1 - s > 0:
                    out.append((i0 + s, i0 + i - min_len + 1))
                s = i - min_len + 1; ref = np.median(seg[s:min(len(seg), s + 10)]); n_off = 0
        else:
            n_off = 0
            if i - s < 10:
                ref = np.median(seg[s:i + 1])
    out.append((i0 + s, i1))
    return [(a, b) for a, b in out if b > a]


def resolve_band(band_hint) -> tuple[float, float]:
    """band_hint: None -> banda de busqueda completa; escalar (Hz) -> f0 +- HINT_HALF_BW_HZ; (lo, hi) -> tal cual."""
    if band_hint is None:
        return BAND
    if np.isscalar(band_hint):
        f0 = float(band_hint)
        return (max(BAND[0], f0 - HINT_HALF_BW_HZ), min(BAND[1], f0 + HINT_HALF_BW_HZ))
    lo, hi = float(band_hint[0]), float(band_hint[1])
    return (lo, hi)


def buzzer_onset(path_or_wav, prior=None, band_hint=None, thr_db=8.0, min_dur_s=0.30, smooth_s=0.05, n_fft=2048,
                 hop_s=0.010, return_curves=False, select="score", merge_gap_s=0.8):
    """Arranque del zumbador. Devuelve dict(t_buzzer_s, confidence, f_peak_hz, duration_s, snr_db, n_events, events, band_hz).
    prior: (t0, t1) opcional: solo eventos con onset en [t0, t1] (fin del reloj -1/+1.5 s, o t_touch del overlay +-1 s).
    band_hint: Hz centrales del zumbador del torneo (o (lo, hi)); None -> 2.5-4.6 kHz.
    select: 'score' (SNR + bonus por posicion en la 2a mitad del clip; por defecto) | 'best' | 'last' | 'snr'."""
    x, sr = load_any(path_or_wav)
    band = resolve_band(band_hint)
    Sdb, f, t = stft_db(x, sr, n_fft=n_fft, hop_s=hop_s)
    P, fb = prominence(Sdb, f)
    V, F, ks, Pm, Ps = tone_track(P, fb, band, smooth_s, hop_s)
    ksm = max(1, int(round(smooth_s / hop_s)))
    min_fr = int(round(min_dur_s / hop_s))
    df = fb[1] - fb[0]

    def _split_by_step(i0, i1, step_db=3.5, step_bins=2.0):
        if i1 - i0 < 2 * min_fr + 2:
            return [(i0, i1)]
        seg = V[i0:i1]; fseg = F[i0:i1]
        best, bi = 0.0, -1
        for i in range(min_fr, len(seg) - min_fr, 2):
            dv = np.median(seg[i:i + min_fr]) - np.median(seg[i - min_fr:i])
            dfq = abs(np.median(fseg[i:i + min_fr]) - np.median(fseg[i - min_fr:i]))
            s = max(dv / step_db, dfq / step_bins)
            if s > best:
                best, bi = s, i
        if best >= 1.0:
            return _split_by_step(i0, i0 + bi) + _split_by_step(i0 + bi, i1)
        return [(i0, i1)]

    events = []
    for r0, r1 in _runs(V > thr_db, max_gap=3):
        for f0_, f1_ in _split_by_freq(F, r0, r1):
            for i0, i1 in _split_by_step(f0_, f1_):
                if i1 - i0 < min_fr:
                    continue
                k = int(np.median(F[i0:i1]))
                fmad = float(np.median(np.abs(F[i0:i1] - k)))
                stab = float(np.mean(np.abs(F[i0:i1] - k) <= 2))
                snr = float(np.median(V[i0:i1]))
                dur = (i1 - i0) * hop_s
                nb = int(round(700 / df)); j0 = max(0, k - nb); j1 = min(P.shape[1], k + nb + 1)
                prof = np.median(P[i0:i1, j0:j1], axis=0)
                ex = int(round(150 / df))
                mask = np.ones(j1 - j0, bool); mask[max(0, k - ex - j0):min(j1 - j0, k + ex + 1 - j0)] = False
                lvl_thr = max(6.0, 0.5 * snr)
                pk = (prof[1:-1] > prof[:-2]) & (prof[1:-1] > prof[2:]) & (prof[1:-1] > lvl_thr)
                n_comb = int(np.sum(pk & mask[1:-1]))
                kk0 = max(0, k - 5 - ks[0]); kk1 = min(Pm.shape[1], k + 6 - ks[0])
                raw = Pm[:, kk0:kk1].max(1)
                a = max(0, i0 - ksm); b = min(len(t), i0 + ksm + 1)
                above = np.flatnonzero(raw[a:b] > 0.5 * snr)
                io = a + int(above[0]) if len(above) else i0
                w = int(round(0.08 / hop_s)); lo = max(1, io - w); hi = min(len(t) - 1, io + w)
                sm = uniform_filter1d(raw, size=3, mode="nearest")
                d = np.diff(sm[lo - 1:hi + 1])
                if len(d):
                    io = lo + int(np.argmax(d))
                c_snr = _sig(snr, 11.0, 2.0); c_dur = _sig(dur, 0.40, 0.08); c_stab = _sig(stab, 0.6, 0.1)
                c_comb = 1.0 / (1.0 + 0.7 * n_comb)
                conf = float(c_snr * c_dur * c_stab * c_comb)
                pr3 = np.median(P[i0:i1, max(0, k - 1):k + 2], axis=0); fpk = float(fb[k])
                if len(pr3) == 3:
                    den = pr3[0] - 2 * pr3[1] + pr3[2]
                    if den < 0:
                        fpk = float(fb[k] + 0.5 * (pr3[0] - pr3[2]) / den * df)
                events.append(dict(t_onset_s=round(float(t[io]), 3), t_start_run_s=round(float(t[i0]), 3), t_end_s=round(float(t[min(i1, len(t) - 1)]), 3),
                                   duration_s=round(dur, 3), f_peak_hz=round(fpk, 1), snr_db=round(snr, 1), stability=round(stab, 2), f_mad_bins=round(fmad, 2),
                                   n_comb=n_comb, confidence=round(conf, 3), truncated=bool(i1 >= len(t) - 2)))
    events.sort(key=lambda e: e["t_onset_s"])
    merged = []          # fusion de pulsos (zumbadores intermitentes: Incheon 4.4 kHz, Cairo 4.0 kHz)
    for e in events:
        gap = e["t_start_run_s"] - merged[-1]["t_end_s"] if merged else 99.0
        if merged and abs(e["f_peak_hz"] - merged[-1]["f_peak_hz"]) <= 2.5 * df and 0.05 <= gap <= merge_gap_s \
                and abs(e["snr_db"] - merged[-1]["snr_db"]) <= 3.0:
            m = merged[-1]
            tot = m["duration_s"] + e["duration_s"]
            m["snr_db"] = round((m["snr_db"] * m["duration_s"] + e["snr_db"] * e["duration_s"]) / tot, 1)
            m["duration_s"] = round(float(tot), 3); m["t_end_s"] = e["t_end_s"]; m["truncated"] = e["truncated"]
            m["n_pulses"] = m.get("n_pulses", 1) + 1
            m["confidence"] = round(max(m["confidence"], e["confidence"]), 3)
        else:
            e["n_pulses"] = 1; merged.append(e)
    events = merged
    T = float(len(x) / sr)
    out = dict(t_buzzer_s=None, confidence=0.0, f_peak_hz=None, duration_s=None, snr_db=None, n_events=len(events), events=events,
               sr=sr, clip_len_s=round(T, 3), band_hz=(round(band[0]), round(band[1])))
    cand = events
    if prior is not None:
        cand = [e for e in events if prior[0] <= e["t_onset_s"] <= prior[1]] or []
    if cand:
        good = [e for e in cand if e["confidence"] >= 0.5]
        if select == "last":
            best = good[-1] if good else max(cand, key=lambda e: e["confidence"])
        elif select == "snr":
            best = max(good or cand, key=lambda e: e["snr_db"])
        elif select == "score":
            def sc(e):
                pos = e["t_onset_s"] / max(T, 1e-6)
                bonus = 4.0 if pos >= 0.5 else (0.0 if pos >= 0.25 else -6.0)
                return e["snr_db"] + bonus + 2.0 * min(e["duration_s"], 1.5)
            best = max(good or cand, key=sc)
            i = cand.index(best)
            while i > 0 and cand[i]["t_start_run_s"] - cand[i - 1]["t_end_s"] < 0.12 and abs(cand[i]["f_peak_hz"] - cand[i - 1]["f_peak_hz"]) <= 3 * df \
                    and cand[i - 1]["snr_db"] >= best["snr_db"] - 6.0:
                i -= 1
            best = dict(best, t_onset_s=cand[i]["t_onset_s"])
        else:
            best = max(cand, key=lambda e: e["confidence"])
        out.update(t_buzzer_s=best["t_onset_s"], confidence=best["confidence"], f_peak_hz=best["f_peak_hz"], duration_s=best["duration_s"], snr_db=best["snr_db"])
    if return_curves:
        out["curves"] = dict(t=t, fb=fb, P=P, Sdb=Sdb, f=f, V=V, F=fb[F])
    return out


# ------------------------------------------------------------------------------------------ QC y offset por torneo
def _valid(t):
    return t is not None and np.isfinite(float(t))


def touch_qc(t_buzzer, t_touch, tournament_offset=None, conf=None, t_buzzer_free=None, conf_free=None, device_known: bool | None = None,
             tol_s: float = QC_TOL_S, min_conf: float = 0.5, min_conf_free: float = QC_MIN_CONF) -> str:
    """Bandera de comprobacion cruzada overlay vs audio (agents/audio_v2 s02c: la version con solo el tono libre daba 43/170
    'audio_disagrees', 26 de ellos con un tono junto a la luz = falsas alarmas por zumbador vecino; la version con prior baja a 10+18).
    Modo recomendado (2 detecciones):
      t_buzzer/conf           = audio_touch.buzzer_onset(wav, prior=(t_touch-1, t_touch+1), band_hint=f_torneo)  (corroboracion)
      t_buzzer_free/conf_free = audio_touch.buzzer_onset(wav, band_hint=f_torneo)                                 (tono libre)
      device_known            = el torneo tiene zumbador aprendido (tournament_offsets().f_peak_hz no NaN)
    Devuelve: 'no_audio' (sin t_touch o sin ninguna deteccion) | 'ok' (tono en el prior a <= tol_s de t_touch - offset) |
    'audio_shifted' (tono en el prior pero desplazado > tol_s: sincronia A-V / luz tardia; revisar solo si se acumula por torneo) |
    'audio_disagrees' (NADA en el prior pero tono libre fuerte en otra parte, en torneo con zumbador: revisar t_touch, suele ser la luz
    del tocado ANTERIOR o el zumbador truncado al final) | 'tone_elsewhere_unknown_device' (idem sin saber si el torneo tiene zumbador) |
    'no_audio_evidence' (ni en el prior ni libre: torneo sin zumbador audible o tono debil).
    Modo legado (1 deteccion, sin t_buzzer_free/conf_free): 'ok' | 'audio_disagrees' | 'low_conf' | 'no_audio'.
    tournament_offset: mediana de (t_buzzer - t_touch) del torneo (tournament_offsets); None/NaN -> 0."""
    if not _valid(t_touch):
        return "no_audio"
    v2 = t_buzzer_free is not None or conf_free is not None
    off = 0.0 if tournament_offset is None or not np.isfinite(float(tournament_offset)) else float(tournament_offset)
    has_det = _valid(t_buzzer) and (conf is None or float(conf) >= (min_conf if v2 else min_conf_free))
    if has_det:
        if abs(float(t_buzzer) - off - float(t_touch)) <= tol_s:
            return "ok"
        return "audio_shifted" if v2 else "audio_disagrees"
    if not v2:
        return "low_conf" if _valid(t_buzzer) else "no_audio"
    if _valid(t_buzzer_free) and conf_free is not None and float(conf_free) >= min_conf_free:
        return "audio_disagrees" if device_known else "tone_elsewhere_unknown_device"
    return "no_audio_evidence"


def tournament_offsets(index_df, min_conf: float = 0.5, max_abs_err_s: float = 0.5, min_n: int = 3, wav_col: str = "wav"):
    """Offset mediano audio-overlay por torneo con los clips de UNA luz (t_touch del overlay sin ambiguedad de doble).
    index_df: columnas tournament_id, t_touch_s, n_valid_lights y (t_buzzer_s, buzzer_conf) o, si faltan, `wav`/`mp4` para
    calcularlas aqui (buzzer_onset con prior t_touch +- 1 s, que es lo que se calibra: el desfase del tono que SI es el tocado).
    (s02c: con |err| <= 1.0 y n >= 2 el offset lo contaminan los zumbadores vecinos elegidos dentro del prior y la correccion EMPEORA;
    con |err| <= 0.5 y n >= 3 mejora 48 -> 50 clips en +-0.3 s y 18 -> 23 en +-0.15 s.)
    Devuelve DataFrame indexado por tournament_id: offset_s (mediana de t_buzzer - t_touch entre |err| <= max_abs_err_s),
    mad_s, n_used, n_clips, f_peak_hz (mediana: banda del aparato del torneo, util como band_hint)."""
    import pandas as pd
    df = index_df.copy()
    df = df[df["t_touch_s"].notna()]
    if "n_valid_lights" in df.columns:
        df = df[(df["n_valid_lights"].fillna(1) <= 1)]
    if "t_buzzer_s" not in df.columns:
        tb, cf, fp = [], [], []
        for _, r in df.iterrows():
            src = r.get(wav_col) if wav_col in df.columns else None
            src = src if isinstance(src, str) and Path(src).is_file() else r.get("mp4")
            try:
                o = buzzer_onset(src, prior=(float(r["t_touch_s"]) - 1.0, float(r["t_touch_s"]) + 1.0))
                tb.append(o["t_buzzer_s"]); cf.append(o["confidence"]); fp.append(o["f_peak_hz"])
            except Exception:
                tb.append(None); cf.append(0.0); fp.append(None)
        df["t_buzzer_s"] = tb; df["buzzer_conf"] = cf; df["f_peak_hz"] = fp
    conf_col = "buzzer_conf" if "buzzer_conf" in df.columns else ("confidence" if "confidence" in df.columns else None)
    df["_err"] = pd.to_numeric(df["t_buzzer_s"], errors="coerce") - df["t_touch_s"].astype(float)
    ok = df["_err"].notna() & (df["_err"].abs() <= max_abs_err_s)
    if conf_col:
        ok &= pd.to_numeric(df[conf_col], errors="coerce").fillna(0) >= min_conf
    cols = ["tournament_id", "n_clips", "n_used", "offset_s", "mad_s", "f_peak_hz"]
    rows = []
    for tid, g in df.groupby("tournament_id"):
        e = g.loc[ok.loc[g.index], "_err"].astype(float)
        fpk = pd.to_numeric(g.loc[ok.loc[g.index], "f_peak_hz"], errors="coerce").dropna() if "f_peak_hz" in g.columns else pd.Series(dtype=float)
        n = int(len(e))
        rows.append(dict(tournament_id=tid, n_clips=int(len(g)), n_used=n,
                         offset_s=float(e.median()) if n >= min_n else np.nan,
                         mad_s=float((e - e.median()).abs().median()) if n >= min_n else np.nan,
                         f_peak_hz=float(fpk.median()) if len(fpk) else np.nan))
    return pd.DataFrame(rows, columns=cols).set_index("tournament_id")


if __name__ == "__main__":
    import sys, json
    for p in sys.argv[1:]:
        r = buzzer_onset(p)
        r.pop("events", None)
        print(Path(p).name, json.dumps(r))
