"""Audio (solo clips 2022+ lo traen): extraccion con ffmpeg, rasgos por frame de video y zumbador del aparato.

Lo medido en 28 clips (agents/audio28):
  * la frase (2.5 s antes de la luz) tiene 7x mas transitorios agudos que el fondo previo al 'allez'; el 63 % tiene
    centroide > 3 kHz. Pisadas sobre la pista metalica y choques de hoja comparten espectro: NO hay separacion limpia
    con reglas -> los rasgos se dan al modelo (o a un clasificador con etiquetas debiles), no se decide aqui.
  * el aparato emite un TONO PURO a ~3.21 kHz (+9 dB sobre el fondo) al encenderse las luces en Belgrado/Tbilisi/Euro23
    (no en Bonn): util para CORROBORAR t_touch (sigma ~0.2 s), no para fijarlo a nivel de frame. Se excluye de los
    rasgos del modelo de prioridad (revelaria el tocado igual que el overlay).
  * el codec corta a 13 kHz en algunos torneos: todo se calcula por debajo de 12 kHz. La ganancia varia 15 dB entre
    torneos: normalizar por clip (lo hace FeatureNormalizer con estadisticas de train, y aqui restamos la mediana del clip).
Rasgos por frame de video (N_AUDIO_FEATS = 7): hf_db, lf_db, mid_db (relativos a la mediana del clip), flux_hf_max,
centroid_khz, onset_flag, n_onsets_last_10.

Zumbador ADAPTATIVO (agents/audio_v2): la frecuencia del tono depende del APARATO (~3.2 kHz en la mayoria de torneos, ~4.0 kHz
en Cairo Mundial 2022 y Orleans 2022, ~4.4 kHz a pulsos en Incheon 2022), asi que la banda fija BUZZER_BAND (3.0-3.35 kHz)
solo cubre parte de los torneos. `find_buzzer_band` busca el tono estable dominante en BUZZER_SEARCH_BAND (2.5-4.6 kHz)
alrededor del final del clip (o de `t_ref` = t_touch si se pasa) y devuelve una banda de +-BUZZER_HALF_BW_HZ; `buzzer_onset`
la usa por defecto (`adaptive_buzzer=True`). El rasgo por frame `audio_buzzer_db` (TNR del tono en esa banda) es OPCIONAL
(`frame_features(..., with_buzzer=True)` -> (T, 8)); por defecto la salida sigue siendo (T, 7): el zumbador revela el tocado
igual que el overlay y NO debe entrar en el modelo de prioridad sin decidirlo explicitamente.
"""
from __future__ import annotations
import shutil, subprocess, wave
from pathlib import Path
import numpy as np

N_AUDIO_FEATS = 7
AUDIO_FEAT_NAMES = ["audio_hf_db", "audio_lf_db", "audio_mid_db", "audio_flux_max", "audio_centroid_khz", "audio_onset", "audio_n_onsets_10"]
BUZZER_BAND = (3000.0, 3350.0)                 # banda FIJA historica (aparato de ~3.2 kHz); fallback si no se encuentra tono
BUZZER_SEARCH_BAND = (2500.0, 4600.0)          # donde buscar el tono del aparato (3.2 / 4.0 / 4.4 kHz vistos)
BUZZER_HALF_BW_HZ = 175.0                      # semi-anchura de la banda adaptativa (misma anchura de 350 Hz que BUZZER_BAND)
BUZZER_FEAT_NAME = "audio_buzzer_db"           # nombre de la 8a columna opcional (with_buzzer=True)


def ffmpeg_exe() -> str | None:
    p = shutil.which("ffmpeg")
    if p:
        return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def has_audio(path: str | Path) -> bool:
    ff = ffmpeg_exe()
    if not ff:
        return False
    r = subprocess.run([ff, "-hide_banner", "-i", str(path)], capture_output=True, text=True, errors="replace")
    return "Audio:" in (r.stderr or "")


def extract_wav(path: str | Path, out_wav: str | Path, sr: int = 48000, probe: bool = False) -> Path | None:
    """perf: sin el proceso ffmpeg extra de sondeo (has_audio) salvo `probe=True`: la extraccion falla sola (returncode
    != 0, sin fichero) cuando el video no tiene pista de audio -> mismo resultado con 1 proceso en vez de 2."""
    ff = ffmpeg_exe()
    if not ff or (probe and not has_audio(path)):
        return None
    out_wav = Path(out_wav); out_wav.parent.mkdir(parents=True, exist_ok=True)
    if out_wav.is_file() and out_wav.stat().st_size > 1000:
        return out_wav
    r = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "wav", str(out_wav)],
                       capture_output=True)
    if r.returncode == 0 and out_wav.is_file() and out_wav.stat().st_size > 1000:
        return out_wav
    try:
        out_wav.unlink(missing_ok=True)                  # sin pista de audio: ffmpeg deja (o no) un wav vacio
    except Exception:
        pass
    return None


def load_wav(p: str | Path) -> tuple[np.ndarray, int]:
    w = wave.open(str(p), "rb"); sr = w.getframerate()
    x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    return x, sr


def stft_mag(x: np.ndarray, sr: int, n_fft: int = 1024, hop: int | None = None):
    hop = hop or max(1, n_fft // 4)
    win = np.hanning(n_fft)
    pad = np.pad(x, (n_fft // 2, n_fft // 2))
    frames = np.lib.stride_tricks.sliding_window_view(pad, n_fft)[::hop]
    S = np.abs(np.fft.rfft(frames * win, axis=1))          # (n, freq)
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    t = np.arange(len(S)) * hop / sr
    return S, f, t


def find_buzzer_band(x: np.ndarray, sr: int, t_ref: float | None = None, win_s: float = 3.0, search=BUZZER_SEARCH_BAND,
                     half_bw_hz: float = BUZZER_HALF_BW_HZ, min_prom_db: float = 8.0, n_fft: int = 2048) -> dict:
    """Banda ADAPTATIVA del zumbador: tono estable dominante en `search` (2.5-4.6 kHz) en la ventana [t_ref - 0.2, t_ref + win_s - 0.2]
    (t_ref = t_touch si se conoce) o en los ultimos `win_s` s del clip (el tocado esta al ~80 % del clip y el tono dura 1.5-3 s).
    Prominencia tonal P = dB - mediana en frecuencia (+-300 Hz) -> por bin, percentil 70 en el tiempo (tono presente >= 30 % de la
    ventana); pico = bin con mayor p70 (+-1 bin). Devuelve {band, f_peak_hz, prom_db, found}; si prom < min_prom_db (torneo sin
    zumbador audible: Tauber, Heidenheim, Bonn...) found=False y band = BUZZER_BAND (comportamiento historico)."""
    hop = n_fft // 4
    T = len(x) / sr
    if t_ref is None:
        t0, t1 = max(0.0, T - win_s), T
    else:
        t0, t1 = max(0.0, float(t_ref) - 0.2), min(T, float(t_ref) + win_s - 0.2)
    i0, i1 = int(t0 * sr), int(t1 * sr)
    seg = x[i0:i1]
    if len(seg) < 4 * n_fft:
        return {"band": BUZZER_BAND, "f_peak_hz": None, "prom_db": 0.0, "found": False}
    S, f, _ = stft_mag(seg, sr, n_fft, hop)
    Sdb = 20 * np.log10(S + 1e-7)
    m = (f >= search[0] - 400) & (f <= search[1] + 400)
    Sdb = Sdb[:, m]; fm = f[m]
    df = f[1] - f[0]; w = int(2 * round(300.0 / df) + 1)
    # mediana movil en frecuencia (fondo local) sin scipy: ventana deslizante + mediana
    pad = np.pad(Sdb, ((0, 0), (w // 2, w // 2)), mode="edge")
    bg = np.median(np.lib.stride_tricks.sliding_window_view(pad, w, axis=1), axis=-1)
    P = Sdb - bg
    inb = (fm >= search[0]) & (fm <= search[1])
    Pm = np.maximum.reduce([P[:, :-2], P[:, 1:-1], P[:, 2:]])           # +-1 bin
    Pm = np.pad(Pm, ((0, 0), (1, 1)), mode="edge")
    p70 = np.percentile(Pm, 70, axis=0)
    p70[~inb] = -np.inf
    k = int(np.argmax(p70)); prom = float(p70[k])
    if not np.isfinite(prom) or prom < min_prom_db:
        return {"band": BUZZER_BAND, "f_peak_hz": None, "prom_db": round(max(prom, 0.0), 1) if np.isfinite(prom) else 0.0, "found": False}
    fpk = float(fm[k])
    return {"band": (fpk - half_bw_hz, fpk + half_bw_hz), "f_peak_hz": round(fpk, 1), "prom_db": round(prom, 1), "found": True}


def buzzer_track(S: np.ndarray, f: np.ndarray, band=BUZZER_BAND) -> np.ndarray:
    """TNR(t) en dB del tono en `band`: pico en la banda menos mediana de las bandas vecinas (100..450 Hz a cada lado)."""
    bm = (f >= band[0]) & (f <= band[1])
    nb = ((f >= band[0] - 450) & (f < band[0] - 100)) | ((f > band[1] + 100) & (f <= band[1] + 450))
    if not bm.any() or not nb.any():
        return np.zeros(len(S), np.float64)
    return 20 * np.log10(S[:, bm].max(1) + 1e-9) - 20 * np.log10(np.median(S[:, nb], axis=1) + 1e-9)


def frame_features(x: np.ndarray, sr: int, fps: float, n_frames: int, f0: int = 0, n_fft: int = 1024, with_buzzer: bool = False,
                   adaptive_buzzer: bool = True, t_ref: float | None = None) -> np.ndarray:
    """(n_frames, 7) rasgos por frame de video [f0, f0+n_frames). Impulsivos con MAX dentro del frame, estacionarios
    con MEDIA; dB relativos a la mediana del clip (quita la ganancia del torneo).
    with_buzzer=True -> (n_frames, 8): 8a columna `audio_buzzer_db` = TNR maximo en el frame del tono del aparato, en la banda
    adaptativa (find_buzzer_band, t_ref = t_touch si se conoce) si adaptive_buzzer, o en BUZZER_BAND fija si no. La forma por
    defecto (T, 7) NO cambia (el zumbador desvela el tocado: no entra en el modelo de prioridad salvo decision explicita)."""
    hop = max(1, int(round(sr / fps / 4)))                 # 4 tramas de audio por frame de video
    S, f, t_audio = stft_mag(x, sr, n_fft, hop)
    bz = None
    if with_buzzer:
        band = find_buzzer_band(x, sr, t_ref)["band"] if adaptive_buzzer else BUZZER_BAND
        bz = buzzer_track(S, f, band); bz = bz - np.median(bz)
    hf_m = (f >= 2500) & (f <= 12000); lf_m = (f >= 100) & (f < 1500); mid_m = (f >= 1500) & (f < 4000)
    hf = S[:, hf_m].mean(1); lf = S[:, lf_m].mean(1); mid = S[:, mid_m].mean(1)
    flux = np.r_[0, np.maximum(0, np.diff(S[:, hf_m], axis=0)).sum(1)]
    flux = flux / (np.median(flux) + 1e-9)
    # centroide del EXCESO sobre el fondo local (mediana 200 ms previos), en 0.1-12 kHz
    band = (f >= 100) & (f <= 12000); Sb = S[:, band]; fb = f[band]
    k = max(1, int(0.2 * sr / hop))
    # perf: el centroide solo se consume en las tramas de la ventana [f0, f0+n_frames) -> la mediana movil (bucle Python
    # sobre todo el clip) se calcula solo ahi; cada trama es independiente -> valores identicos
    lo = int(np.searchsorted(t_audio, f0 / fps)); hi = int(np.searchsorted(t_audio, (f0 + n_frames) / fps))
    lo, hi = max(0, lo - 1), min(len(Sb), hi + 1)
    centroid = np.zeros(len(Sb), np.float64)
    if hi > lo:
        bg = np.zeros_like(Sb[lo:hi])
        for j, i in enumerate(range(lo, hi)):
            bg[j] = np.median(Sb[max(0, i - k):i], axis=0) if i > 0 else Sb[i]
        exc = np.clip(Sb[lo:hi] - bg, 0, None)
        centroid[lo:hi] = (exc * fb).sum(1) / (exc.sum(1) + 1e-9) / 1000.0
    to_db = lambda v: 20 * np.log10(v + 1e-6)
    hf_db, lf_db, mid_db = to_db(hf), to_db(lf), to_db(mid)
    hf_db -= np.median(hf_db); lf_db -= np.median(lf_db); mid_db -= np.median(mid_db)
    n_cols = N_AUDIO_FEATS + (1 if bz is not None else 0)
    out = np.zeros((n_frames, n_cols), np.float32)
    onset_hist = []
    for kf in range(n_frames):
        t0 = (f0 + kf) / fps; t1 = (f0 + kf + 1) / fps
        m = (t_audio >= t0) & (t_audio < t1)
        if m.any():
            fl = flux[m].max(); onset = float(fl > 6.0)
            onset_hist.append(onset); onset_hist = onset_hist[-10:]
            out[kf, :N_AUDIO_FEATS] = [hf_db[m].mean(), lf_db[m].mean(), mid_db[m].mean(), np.log1p(fl), centroid[m][np.argmax(flux[m])], onset, sum(onset_hist)]
            if bz is not None:
                out[kf, N_AUDIO_FEATS] = bz[m].mean()           # tono estacionario -> MEDIA (el MAX infla el ruido de la banda)
    return out


def buzzer_onset(x: np.ndarray, sr: int, prior_t: float | None = None, prior_win: float = 1.0, min_dur_s: float = 0.3,
                 n_fft: int = 2048, adaptive_buzzer: bool = True) -> dict:
    """Arranque del tono del aparato: TNR(t) = pico en la banda del zumbador menos mediana de bandas vecinas, suavizado 50 ms;
    onset = maxima derivada positiva dentro del prior [prior_t - win, prior_t + win] (o en todo el clip).
    adaptive_buzzer=True (por defecto): banda = find_buzzer_band(t_ref=prior_t) (2.5-4.6 kHz; cae a BUZZER_BAND si no hay tono);
    False: BUZZER_BAND fija (3.0-3.35 kHz, comportamiento historico).
    Devuelve {t_onset_s, tnr_db, ok, band_hz, f_peak_hz}. Solo corrobora la luz (sigma ~0.2 s medida): no sustituye al overlay.
    Para el detector completo (eventos, confianza, pistas vecinas, prior temporal) ver audio_touch.buzzer_onset."""
    fb = find_buzzer_band(x, sr, prior_t) if adaptive_buzzer else {"band": BUZZER_BAND, "f_peak_hz": None, "found": False}
    band_hz = fb["band"]
    S, f, t = stft_mag(x, sr, n_fft, n_fft // 4)
    tnr = buzzer_track(S, f, band_hz)
    k = max(1, int(0.05 * sr / (n_fft // 4)))
    tnr_s = np.convolve(tnr, np.ones(k) / k, mode="same")
    tnr_s = tnr_s - np.median(tnr_s)
    lo, hi = (0, len(t)) if prior_t is None else (np.searchsorted(t, prior_t - prior_win), np.searchsorted(t, prior_t + prior_win))
    seg = tnr_s[max(lo, 1):hi]
    if len(seg) < 3:
        return {"t_onset_s": None, "tnr_db": None, "ok": False, "band_hz": band_hz, "f_peak_hz": fb["f_peak_hz"]}
    d = np.diff(seg); i = int(np.argmax(d)) + max(lo, 1)
    dur_frames = int(min_dur_s * sr / (n_fft // 4))
    level = float(np.median(tnr_s[i:i + dur_frames])) if i + 2 < len(tnr_s) else 0.0
    return {"t_onset_s": round(float(t[i]), 3), "tnr_db": round(level, 1), "ok": bool(level > 10.0),
            "band_hz": (round(float(band_hz[0])), round(float(band_hz[1]))), "f_peak_hz": fb["f_peak_hz"]}


def clip_audio_features(path: str | Path, wav_dir: str | Path, fps: float, f0: int, f1: int, with_buzzer: bool = False,
                        t_ref: float | None = None) -> np.ndarray | None:
    """(f1-f0, 7) rasgos por frame (o (f1-f0, 8) con with_buzzer=True: + audio_buzzer_db en banda adaptativa)."""
    wav = extract_wav(path, Path(wav_dir) / (Path(path).stem + ".wav"))
    if wav is None:
        return None
    x, sr = load_wav(wav)
    return frame_features(x, sr, fps, f1 - f0, f0, with_buzzer=with_buzzer, t_ref=t_ref)
