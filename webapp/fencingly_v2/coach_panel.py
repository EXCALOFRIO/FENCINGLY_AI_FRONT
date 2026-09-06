# -*- coding: utf-8 -*-
"""coach_panel - ficha de ENTRENADOR por tirador (florete) uniendo clip_stats + footwork + armwork + distance_control.

API:
  build_video_stats(npz_dir, index_csv=None, cache_csv=None, force=False) -> DataFrame  (1 fila por clip y tirador)
  coach_summary(df, name, min_clips=30) -> dict
  plot_coach_panel(summary, out_png)
  coach_markdown(summary) -> str

Todo se calcula sobre los npz (poses YOLO COCO-17, ventana [-2.5, +0.3] s). Solo escribe en OUT_DIR.
"""
from __future__ import annotations
import os, sys, json, math, time, warnings, textwrap, hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from . import bout_formats as BF, fencer_stats as FS
from .psychology import SCOPE_COLUMNS, reporting_manifest, scope_frame, scope_mask

WORK = Path(os.environ.get('FENCINGLY_WORK', 'work'))
OUT_DIR = WORK / 'coach'                       # salidas (video_stats.csv, fichas de entrenador)
FOIL_DIRS = ['npz', 'npz_media/foil', 'npz_media/foil_Alice_Volpi', 'npz36_v3']

ID_COLS = ['clip_id', 'side', 'fencer_name', 'opponent_name', 'scored', 'gender', 'n_valid_lights', 'tournament_id',
           'bout_id', 'weapon', 'touch', 'folder']
MODULES = ('cs', 'fw', 'aw', 'dc', 'ac')
REPORTING_VERSION = 'reporting_scopes_v1'


def _file_stamp(path):
    path = Path(path)
    if not path.is_file():
        return {'path': str(path.resolve()), 'missing': True}
    stat = path.stat()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return {'path': str(path.resolve()), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'sha256': digest.hexdigest()}


def _source_fingerprint():
    root = Path(__file__).resolve().parent
    files = sorted(root.glob('*.py')) + sorted((root / 'data').glob('params*.json'))
    payload = {'reporting_version': REPORTING_VERSION, 'numpy': np.__version__, 'pandas': pd.__version__,
               'files': [_file_stamp(p) for p in files]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _column(frame, name):
    return frame[name] if name in frame else pd.Series(np.nan, index=frame.index)


# ----------------------------------------------------------------------------------------------------------------------
# 1. build_video_stats
# ----------------------------------------------------------------------------------------------------------------------
def _modules():
    from . import dataset as D, clip_stats as CS, footwork as FW, armwork as AW, distance_control as DC, attack_continuity as AC
    return D, {'cs': CS.clip_stats, 'fw': FW.footwork_stats, 'aw': AW.arm_stats, 'dc': DC.distance_stats, 'ac': AC.attack_stats}


def _clean(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, (list, tuple, dict, np.ndarray)):
        return json.dumps(v, default=str) if not isinstance(v, np.ndarray) else json.dumps(v.tolist())
    return v


def _one_clip(sample, row, fns) -> list[dict]:
    """Ejecuta los 4 modulos sobre un clip -> 2 dicts (L, R) con prefijos; robusto a errores por modulo."""
    out = {'L': {}, 'R': {}}
    base = {'clip_id': row.get('clip_id'), 'fencer_name': None, 'opponent_name': None,
            'gender': row.get('gender'), 'n_valid_lights': row.get('n_valid_lights'), 'tournament_id': row.get('tournament_id'),
            'bout_id': row.get('bout_id'), 'weapon': row.get('weapon', 'unknown'), 'touch': row.get('touch'), 'year': row.get('year'),
            'bout_format': row.get('bout_format', 'unknown'), 'statistics_scope': row.get('statistics_scope', 'unknown'),
            'format_source': row.get('format_source', 'unknown'), 'touch_source': 'index_label'}
    names = {'L': row.get('fotl_name'), 'R': row.get('fotr_name')}
    for s in ('L', 'R'):
        d = dict(base); d['side'] = s; d['fencer_name'] = names[s]; d['opponent_name'] = names['R' if s == 'L' else 'L']
        t = str(row.get('touch'))
        d['scored'] = (t == ('left' if s == 'L' else 'right')) if t in ('left', 'right') else None
        out[s] = d
    for pref, fn in fns.items():
        try:
            rows = fn(sample, row)
            for r in rows:
                s = r.get('side')
                if s not in out:
                    continue
                for k, v in r.items():
                    if k == 'side':
                        continue
                    out[s][f'{pref}_{k}'] = _clean(v)
                # ids del modulo si faltan en el index
                for k in ('fencer_name', 'opponent_name', 'gender'):
                    if not BF.present(out[s].get(k)) and BF.present(r.get(k)):
                        out[s][k] = r.get(k)
                if row.get('touch') in ('left', 'right') and out[s].get('scored') is None:
                    out[s]['scored'] = BF.truth(r.get('scored'))
            out['L'][f'err_{pref}'] = None; out['R'][f'err_{pref}'] = None
        except Exception as e:  # noqa
            out['L'][f'err_{pref}'] = repr(e)[:200]; out['R'][f'err_{pref}'] = repr(e)[:200]
    return [out['L'], out['R']]


def build_video_stats(npz_dir, index_csv=None, cache_csv=None, force: bool = False, verbose: bool = True) -> pd.DataFrame:
    """Una fila por clip/tirador con heuristicas cs_/fw_/aw_/dc_/ac_, sin entrenamiento.
    Cache por huella de fuentes, contenido/tamano/mtime del indice y cada NPZ. Rechaza CSV sin firma vigente.
    Guarda en cache_csv, o OUT_DIR por defecto; la procedencia de extraccion legacy permanece explicita."""
    npz_dir = Path(npz_dir)
    index_csv = Path(index_csv) if index_csv else npz_dir / 'index.csv'
    folder = npz_dir.name
    cache_csv = Path(cache_csv) if cache_csv else OUT_DIR / f'video_stats_{folder}.csv'
    idx = reporting_manifest(pd.read_csv(index_csv, low_memory=False))
    context = FS.bouts_table(idx).set_index('bout_id')
    for col in ('bout_format', 'statistics_scope', 'format_source'):
        idx[col] = idx.bout_id.map(context[col]).fillna('unknown')
    ok = idx[idx['status'].astype(str).isin(['ok', 'cached']) & idx.clip_id.map(BF.present).astype(bool)].drop_duplicates('clip_id').copy()
    ok = ok.loc[[(npz_dir / f'{c}.npz').is_file() for c in ok['clip_id']]]
    source_hash = _source_fingerprint()
    index_stamp = _file_stamp(index_csv)
    stamps = {str(cid): _file_stamp(npz_dir / f'{cid}.npz') for cid in ok.clip_id}
    keys = {cid: hashlib.sha256(json.dumps({'source': source_hash, 'index': index_stamp, 'npz': stamp}, sort_keys=True).encode()).hexdigest()
            for cid, stamp in stamps.items()}
    cached = None
    if cache_csv.is_file() and not force:
        candidate = pd.read_csv(cache_csv, low_memory=False)
        required = {'clip_id', 'side', 'cache_key', 'reporting_version'}
        if required <= set(candidate.columns):
            candidate = candidate[candidate.cache_key.eq(candidate.clip_id.astype(str).map(keys)) & candidate.reporting_version.eq(REPORTING_VERSION)]
            complete = candidate.groupby('clip_id').side.agg(lambda s: len(s) == 2 and set(s) == {'L', 'R'})
            cached = candidate[candidate.clip_id.isin(complete[complete].index)].copy()
    done = set(cached.clip_id) if cached is not None else set()
    todo = ok[~ok.clip_id.isin(done)]
    rows = []
    if len(todo):
        D, fns = _modules()
        from .sample_time import TEMPORAL_VERSION
        t0 = time.time(); n_err = 0
        for i, (_, r) in enumerate(todo.iterrows()):
            row = r.to_dict()
            origin = 'unknown'
            try:
                sample = D.load_sample(npz_dir / f"{row['clip_id']}.npz")
                meta = sample.get('meta') or {}
                origin = 'declared_temporal_contract' if meta.get('temporal_version') == TEMPORAL_VERSION and sample.get('time_s') is not None else 'legacy_npz'
                rr = _one_clip(sample, row, fns)
            except Exception as e:  # noqa
                n_err += 1
                rr = [{'clip_id': row['clip_id'], 'side': s, 'fencer_name': row.get('fotl_name' if s == 'L' else 'fotr_name'),
                       'err_load': repr(e)[:200]} for s in ('L', 'R')]
            for d in rr:
                stamp = stamps[str(row['clip_id'])]
                d.update(folder=folder, cache_key=keys[str(row['clip_id'])], reporting_version=REPORTING_VERSION,
                         cache_source_hash=source_hash, cache_index_sha256=index_stamp['sha256'], cache_index_size=index_stamp['size'],
                         cache_index_mtime_ns=index_stamp['mtime_ns'], cache_npz_sha256=stamp['sha256'], cache_npz_size=stamp['size'],
                         cache_npz_mtime_ns=stamp['mtime_ns'], extraction_provenance=origin, metric_origin='recomputed_heuristics',
                         confidence_kind='heuristic_support_not_calibrated')
            rows.extend(rr)
            if verbose and (i + 1) % 20 == 0:
                print(f'  [{folder}] {i + 1}/{len(todo)} clips, {time.time() - t0:.0f}s')
        if verbose:
            print(f'[{folder}] {len(todo)} clips recalculados, {n_err} errores de carga, {time.time() - t0:.0f}s')
    new = pd.DataFrame(rows)
    parts = [x for x in (cached, new) if x is not None and len(x)]
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=ID_COLS + ['cache_key', 'reporting_version'])
    if len(df):
        df = df[df['clip_id'].isin(set(ok['clip_id']))]  # solo clips ok del index actual
        df = df.drop_duplicates(['clip_id', 'side'], keep='last')
        first = [c for c in ID_COLS if c in df.columns]
        df = df[first + [c for c in df.columns if c not in first]]
    cache_csv.parent.mkdir(parents=True, exist_ok=True)     # OUT_DIR (work/coach) puede no existir todavia
    df.to_csv(cache_csv, index=False)
    df.attrs['cache_source_hash'] = source_hash
    df.attrs['n_recomputed_clips'] = len(todo)
    return df


def build_population(dirs=FOIL_DIRS, out_csv=OUT_DIR / 'video_stats.csv', force=False) -> pd.DataFrame:
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    parts = []
    for sub in dirs:
        p = WORK / sub
        if not (p / 'index.csv').is_file():
            print('sin index:', p); continue
        parts.append(build_video_stats(p, cache_csv=out_csv.parent / f'video_stats_{p.name}.csv', force=force))
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=ID_COLS)
    # dedupe clips presentes en varias carpetas (prioridad: npz_media)
    df['_prio'] = df['folder'].map({'foil_Alice_Volpi': 0, 'foil': 1}).fillna(2)
    df = df.sort_values('_prio').drop_duplicates(['clip_id', 'side'], keep='first').drop(columns='_prio')
    df = fill_gender(df)
    df = add_derived(df)
    df.attrs['cache_source_hash'] = _source_fingerprint()
    df.to_csv(out_csv, index=False)
    return df


def fill_gender(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza genero declarado; si falta permanece unknown, sin propagar una mayoria por nombre."""
    df = scope_frame(df)
    known = df['gender'].isin(['female', 'male'])
    df['gender_src'] = np.where(known, 'index', 'unknown')
    df['gender'] = df['gender'].where(known, 'unknown')
    return df


# ----------------------------------------------------------------------------------------------------------------------
# 2. columnas derivadas + especificacion de metricas de entrenador
# ----------------------------------------------------------------------------------------------------------------------
def _num(s):
    values = s if isinstance(s, pd.Series) else pd.Series(s, dtype=object)
    return pd.to_numeric(values, errors='coerce').replace([np.inf, -np.inf], np.nan)


def _bool(s):
    values = s if isinstance(s, pd.Series) else pd.Series(s, dtype=object)
    return values.map(lambda v: float(BF.truth(v)) if BF.truth(v) is not None else np.nan).astype(float)


ATTACK_TYPES = ('ataque (fondo)', 'ataque (extension)', 'fondo brazo doblado')   # valores reales de cs_action_type (rules_fie)


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = scope_frame(df)
    raw = lambda col: _column(df, col)
    num = lambda col: _num(raw(col))
    boolean = lambda col: _bool(raw(col))
    known_label = lambda col: raw(col).map(BF.present) & ~raw(col).astype(str).str.lower().isin(['nd', 'unknown', '?', 'error'])
    ma = raw('fw_main_action').astype(str)
    mask = known_label('fw_main_action')
    df['fw_is_carrera'] = ma.isin(['fondo_carrera', 'carrera']).astype(float).where(mask)
    df['fw_is_paso_fondo'] = (ma == 'paso_fondo').astype(float).where(mask)
    df['fw_is_flecha'] = (ma == 'flecha').astype(float).where(mask)
    df['fw_is_balestra'] = ma.str.contains('balestra').astype(float).where(mask)
    df['fw_is_fondo_any'] = ma.str.contains('fondo').astype(float).where(mask)
    df['fw_touch_in_lunge'] = raw('fw_phase_at_touch').eq('fondo').astype(float).where(known_label('fw_phase_at_touch'))
    df['fw_step_len_fwd_n'] = num('fw_step_len_fwd')
    at = raw('cs_action_type').astype(str)
    mask = known_label('cs_action_type')
    df['cs_is_attack'] = at.isin(ATTACK_TYPES).astype(float).where(mask)
    df['cs_is_parry'] = at.str.startswith('parada').astype(float).where(mask)
    df['cs_is_counter'] = (at == 'contraataque').astype(float).where(mask)
    df['cs_initiative_b'] = boolean('cs_initiative')
    df['aw_parry_b'] = boolean('aw_parry')
    df['aw_arm_first_b'] = boolean('aw_arm_first')
    df['aw_still_guard_n'] = num('aw_still_guard')
    # continuidad del ataque (attack_continuity): ataque detectado, continuo, con detencion, marcha atras, brazo doblado
    att = boolean('ac_attack')
    df['ac_attack_b'] = att
    df['ac_continuo_b'] = boolean('ac_ataque_continuo').where(att == 1.0)
    df['ac_se_para_b'] = boolean('ac_se_para').where(att == 1.0)
    df['ac_atras_b'] = boolean('ac_marcha_atras').where(att == 1.0)
    df['ac_dobla_b'] = boolean('ac_dobla_brazo').where(att == 1.0)
    df['ac_t_parado_s_n'] = num('ac_t_parado_s').where(att == 1.0)
    df['ac_attack_len_s_n'] = num('ac_attack_len_s').where(att == 1.0)
    df['aw_n_feints_use'] = num('aw_n_feints_v3') if 'aw_n_feints_v3' in df.columns else num('aw_n_feints')   # candidatos heuristicos: sin garantia de ausencia de falsos positivos
    df['dc_touch_in_cq_b'] = boolean('dc_touch_in_cq')
    for dest, col in (('dc_pressured', 'dc_pressure_recv_n'), ('dc_pressing', 'dc_pressure_n'), ('dc_tempo_b', 'dc_tempo_n'),
                      ('dc_tempo_recv_b', 'dc_tempo_recv_n'), ('dc_break_b', 'dc_break_n'), ('dc_break_recv_b', 'dc_break_recv_n')):
        values = num(col)
        df[dest] = (values > 0).astype(float).where(values.notna())
    df['scored_b'] = boolean('scored')
    if 'touch' in df:
        side = raw('side').replace({'L': 'left', 'R': 'right'})
        observed = df.touch.eq(side).astype(float).where(df.touch.isin(['left', 'right']) & side.isin(['left', 'right']))
        df['scored_b'] = observed.where(df.touch.map(BF.present), df['scored_b'])
    lights = num('n_valid_lights')
    df['lights2'] = (lights >= 2).astype(float).where(lights.isin([1, 2]))
    # terciles de distancia por arma, genero, formato y alcance; sin umbrales imputados si falta muestra
    df['dc_touch_dist_cat'] = pd.Series(None, index=df.index, dtype=object)
    for _, group in df.groupby(SCOPE_COLUMNS, dropna=False, sort=False):
        dt = _num(_column(group, 'dc_dist_touch_h'))
        if dt.notna().sum() > 10:
            q = dt.quantile([1 / 3, 2 / 3]).values
            if q[0] < q[1]:
                df.loc[group.index, 'dc_touch_dist_cat'] = pd.cut(dt, [-np.inf, q[0], q[1], np.inf], labels=['corto', 'medio', 'largo']).astype(object)
    df['dc_control_cat'] = pd.cut(num('dc_control_share'), [-np.inf, 0.4, 0.6, np.inf], labels=['cede', 'reparte', 'domina']).astype(object)
    return df


# (key, grupo, etiqueta, columna, tipo, unidad, higher_is, palabra_alto, palabra_bajo, formato)
# tipo: 'median' (percentil frente a la distribucion por clip de la poblacion), 'rate' (proporcion, percentil binomial),
#       'mean' (media por clip, percentil bootstrap de la media con el mismo n)
METRICS = [
    # PIES
    ('fw_g_stance_width', 'PIES', 'anchura de guardia', 'fw_g_stance_width', 'median', 'L', 'neutral', 'guardia mas ancha', 'guardia mas estrecha', '{:.2f}'),
    ('fw_g_hip_height', 'PIES', 'altura de cadera en guardia', 'fw_g_hip_height', 'median', 'L', 'neutral', 'guardia mas alta (menos profunda)', 'guardia mas baja (mas profunda)', '{:.2f}'),
    ('fw_g_knee_front', 'PIES', 'rodilla delantera en guardia', 'fw_g_knee_front', 'median', 'deg', 'neutral', 'rodilla mas estirada', 'rodilla mas flexionada', '{:.0f}'),
    ('fw_g_bounce', 'PIES', 'bote en guardia', 'fw_g_bounce', 'median', 'L', 'neutral', 'mas bote', 'menos bote (guardia mas asentada)', '{:.3f}'),
    ('fw_step_len_fwd', 'PIES', 'longitud del paso adelante', 'fw_step_len_fwd_n', 'median', 'L', 'neutral', 'pasos mas largos', 'pasos mas cortos', '{:.2f}'),
    ('fw_cadence', 'PIES', 'cadencia de pasos', 'fw_cadence', 'median', 'pasos/s', 'neutral', 'mas cadencia', 'menos cadencia', '{:.2f}'),
    ('fw_n_accel', 'PIES', 'cambios de ritmo (aceleraciones)', 'fw_n_accel', 'mean', 'n/clip', 'good', 'mas cambios de ritmo', 'menos cambios de ritmo', '{:.2f}'),
    ('fw_lunge_len', 'PIES', 'longitud del fondo', 'fw_lunge_len', 'median', 'L', 'good', 'fondo mas largo', 'fondo mas corto', '{:.2f}'),
    ('fw_lunge_v_foot', 'PIES', 'velocidad del fondo (pie)', 'fw_lunge_v_foot', 'median', 'L/s', 'good', 'fondo mas rapido', 'fondo mas lento', '{:.1f}'),
    ('fw_lunge_recov_s', 'PIES', 'tiempo hasta recuperar el fondo', 'fw_lunge_recov_s', 'median', 's', 'bad', 'recuperacion mas tardia', 'recuperacion mas rapida', '{:.2f}'),
    ('fw_is_carrera', 'PIES', '% acciones en carrera', 'fw_is_carrera', 'rate', '%', 'neutral', 'mas acciones en carrera', 'menos acciones en carrera', '{:.0%}'),
    ('fw_is_paso_fondo', 'PIES', '% paso-fondo', 'fw_is_paso_fondo', 'rate', '%', 'neutral', 'mas paso-fondo', 'menos paso-fondo', '{:.0%}'),
    ('fw_is_balestra', 'PIES', '% balestra', 'fw_is_balestra', 'rate', '%', 'neutral', 'mas balestras', 'menos balestras', '{:.0%}'),
    # La flecha es legal en florete; el cruce detectado sigue siendo experimental y no determina prioridad.
    # MANO
    ('aw_h_sho_guard', 'MANO', 'altura de la mano en guardia', 'aw_h_sho_guard', 'median', 'torsos', 'neutral', 'mano mas alta', 'mano mas baja', '{:+.2f}'),
    ('aw_still_guard', 'MANO', 'variacion estimada de la mano en guardia', 'aw_still_guard_n', 'median', 'torsos', 'bad', 'mano mas inquieta', 'mano mas quieta', '{:.3f}'),
    ('aw_n_feints', 'MANO', 'fintas por accion', 'aw_n_feints_use', 'mean', 'n', 'neutral', 'mas fintas', 'menos fintas', '{:.2f}'),
    ('aw_n_pumps', 'MANO', 'bombeos por accion', 'aw_n_pumps', 'mean', 'n', 'bad', 'mas bombeo', 'menos bombeo', '{:.2f}'),
    ('aw_arm_first', 'MANO', '% brazo primero (brazo antes que el pie)', 'aw_arm_first_b', 'rate', '%', 'good', 'mas brazo primero', 'menos brazo primero', '{:.0%}'),
    ('aw_frac_threat', 'MANO', 'tiempo con la punta amenazando', 'aw_frac_threat', 'median', 'frac', 'good', 'mas tiempo amenazando', 'menos tiempo amenazando', '{:.0%}'),
    ('aw_speed_max', 'MANO', 'velocidad maxima de la mano', 'aw_speed_max', 'median', 'torsos/s', 'neutral', 'mano mas rapida', 'mano mas lenta', '{:.1f}'),
    ('aw_ext_hold_s', 'MANO', 'mantiene la extension', 'aw_ext_hold_s', 'median', 's', 'good', 'mantiene mas la extension', 'mantiene menos la extension', '{:.2f}'),
    ('aw_parry', 'MANO', '% clips con candidato a parada', 'aw_parry_b', 'rate', '%', 'neutral', 'mas paradas', 'menos paradas', '{:.0%}'),
    ('cs_is_attack', 'MANO', '% acciones de ataque', 'cs_is_attack', 'rate', '%', 'neutral', 'mas ataques', 'menos ataques', '{:.0%}'),
    # RITMO: pausas estimadas de desplazamiento, no una regla automática de pérdida de prioridad.
    ('ac_continuo', 'PIES', '% ataques continuos (sin detenerse)', 'ac_continuo_b', 'rate', '%', 'good', 'ataques mas continuos', 'ataques mas interrumpidos', '{:.0%}'),
    ('ac_se_para', 'PIES', '% ataques con detencion', 'ac_se_para_b', 'rate', '%', 'neutral', 'se detiene mas al atacar (dos tiempos)', 'se detiene menos al atacar', '{:.0%}'),
    ('ac_attack_len', 'PIES', 'duracion del ataque', 'ac_attack_len_s_n', 'median', 's', 'neutral', 'ataques mas largos', 'ataques mas cortos', '{:.2f}'),
    # DISTANCIA
    ('dc_dist_guard_m', 'DISTANCIA', 'distancia de guardia', 'dc_dist_guard_m', 'median', 'm', 'neutral', 'guardia mas lejana', 'guardia mas cercana', '{:.2f}'),
    ('dc_dist_action_m', 'DISTANCIA', 'distancia al iniciar la accion final', 'dc_dist_action_m', 'median', 'm', 'neutral', 'arranca desde mas lejos', 'arranca desde mas cerca', '{:.2f}'),
    ('dc_dist_touch_m', 'DISTANCIA', 'distancia en el tocado', 'dc_dist_touch_m', 'median', 'm', 'neutral', 'tocados mas largos', 'tocados mas cortos', '{:.2f}'),
    ('dc_control_share', 'DISTANCIA', 'control de la distancia (cuota)', 'dc_control_share', 'median', 'frac', 'good', 'controla mas la distancia', 'controla menos la distancia', '{:.0%}'),
    ('dc_final_close_share', 'DISTANCIA', 'cuota del cierre final', 'dc_final_close_share', 'median', 'frac', 'good', 'cierra mas la accion final', 'cierra menos la accion final (deja venir)', '{:.0%}'),
    ('dc_pressure_dur_s', 'DISTANCIA', 'presion ejercida', 'dc_pressure_dur_s', 'mean', 's/clip', 'good', 'presiona mas', 'presiona menos', '{:.2f}'),
    ('dc_pressure_recv_dur_s', 'DISTANCIA', 'presion recibida', 'dc_pressure_recv_dur_s', 'mean', 's/clip', 'bad', 'recibe mas presion', 'recibe menos presion', '{:.2f}'),
    ('dc_break_n', 'DISTANCIA', 'rompe la distancia', 'dc_break_b', 'rate', '%', 'bad', 'rompe mas la distancia', 'rompe menos la distancia', '{:.0%}'),
    ('dc_tempo_n', 'DISTANCIA', 'entra en tempo', 'dc_tempo_b', 'rate', '%', 'good', 'entra mas en tempo', 'entra menos en tempo', '{:.0%}'),
    ('dc_tempo_recv_n', 'DISTANCIA', 'le entran en tempo', 'dc_tempo_recv_b', 'rate', '%', 'bad', 'le entran mas en tempo', 'le entran menos en tempo', '{:.0%}'),
    ('dc_touch_in_cq', 'DISTANCIA', 'tocados en cuerpo a cuerpo', 'dc_touch_in_cq_b', 'rate', '%', 'neutral', 'mas cuerpo a cuerpo', 'menos cuerpo a cuerpo', '{:.0%}'),
    ('dc_v_close_max_ms', 'DISTANCIA', 'velocidad maxima de cierre', 'dc_v_close_max_ms', 'median', 'm/s', 'neutral', 'cierres mas rapidos', 'cierres mas lentos', '{:.1f}'),
]

# Temas de entrenamiento (clave estable para la interfaz). No sustituyen a 'group', que se conserva para el PDF y el markdown.
# Derivados del significado de cada medida, no del prefijo del modulo: fw_cadence/fw_n_accel describen ritmo, no geometria de pies,
# y cs_is_attack describe la eleccion de accion, no la mano.
METRIC_THEMES = {
    'footwork': ('fw_g_stance_width', 'fw_g_hip_height', 'fw_g_knee_front', 'fw_g_bounce', 'fw_step_len_fwd',
                 'fw_lunge_len', 'fw_lunge_v_foot', 'fw_lunge_recov_s', 'fw_is_carrera', 'fw_is_paso_fondo', 'fw_is_balestra'),
    'blade': ('aw_h_sho_guard', 'aw_still_guard', 'aw_n_feints', 'aw_n_pumps', 'aw_arm_first', 'aw_frac_threat',
              'aw_speed_max', 'aw_ext_hold_s', 'aw_parry'),
    'distance': ('dc_dist_guard_m', 'dc_dist_action_m', 'dc_dist_touch_m', 'dc_control_share', 'dc_final_close_share',
                 'dc_touch_in_cq', 'dc_v_close_max_ms'),
    'tempo': ('fw_cadence', 'fw_n_accel', 'dc_pressure_dur_s', 'dc_pressure_recv_dur_s', 'dc_tempo_n', 'dc_tempo_recv_n', 'dc_break_n'),
    'attack': ('cs_is_attack', 'ac_continuo', 'ac_se_para', 'ac_attack_len'),
}
THEME_BY_KEY = {key: theme for theme, keys in METRIC_THEMES.items() for key in keys}
SIGNATURE_MIN_CLIPS = 8         # por debajo la dispersion de remuestreo domina y la posicion no se presenta como destacada
SIGNATURE_MIN_DISTANCE = 10.0   # puntos de percentil respecto a p50 antes de considerar una posicion inusual
SIGNATURE_MAX = 6

# Escala de cada medida. Una estatura calibrada solo mueve las medidas en metros: las normalizadas por un segmento del
# propio cuerpo son cocientes (la escala se cancela) y los angulos, tiempos, tasas y recuentos no dependen de ninguna escala.
SCALE_KIND_BY_UNIT = {'m': 'assumed_stature_metres', 'm/s': 'assumed_stature_metres',
                      'L': 'body_normalised', 'L/s': 'body_normalised', 'torsos': 'body_normalised', 'torsos/s': 'body_normalised'}
# distance_control convierte a metros multiplicando por HEIGHT_M[gender], una media poblacional por sexo. El error por
# atleta es entonces del orden de una desviacion tipica de estatura adulta (~6-7 cm sobre ~1.7 m).
SCALE_REL_POPULATION_MEAN = 0.04
# Objetivo declarado del estimador de estatura calibrado (MAE <= 3 cm): se publica para poder comparar, no como estado actual.
SCALE_REL_TARGET_CALIBRATED = 0.017
# MEDIDO (height_study/s12_scale_rel.py, 427 atletas con altura publicada FIE+Wikidata y 1.961 clips extraidos):
# m_per_x_estimada / m_per_x_real = (estatura_supuesta / real) x (R_ALL / R_individual). Dos terminos independientes:
#   * estatura : 0 si se conoce; desviacion tipica RELATIVA dentro de sexo = 4,3 % si no (F 4,11 %, M 4,51 %)
#   * R_ALL    : cota SUPERIOR 4,6 % por atleta (residuo del estimador de pareja, donde la escala se cancela, en
#                atletas con >=12 clips y >=2 torneos; incluye todavia el error de etiqueta)
# Un clip promedia a los dos tiradores, asi que los errores independientes se dividen por raiz(2).
SCALE_REL_BY_KNOWN_STATURES = {2: 0.033, 1: 0.039, 0: 0.045}
# Sesgo medido de las medias por sexo de calibration.HEIGHT_M frente a las 427 alturas publicadas: F 1,68 vs 1,705 m
# (-2,5 cm), M 1,80 vs 1,818 m (-1,8 cm). Pequeno pero sistematico y a la baja en ambos sexos.


def scale_relative(known_statures: int | None = None) -> float:
    """Incertidumbre relativa (1 sigma) de la escala metrica de un clip segun cuantos de los dos tiradores tienen
    estatura publicada (0, 1 o 2). Sin informacion se devuelve la constante historica, que coincide con el caso 0."""
    if known_statures is None:
        return SCALE_REL_POPULATION_MEAN
    return SCALE_REL_BY_KNOWN_STATURES.get(int(known_statures), SCALE_REL_POPULATION_MEAN)
# Pareja adimensional de cada medida en metros: el control de deriva de instrumento. m = h x estatura supuesta.
DIMENSIONLESS_TWIN = {'dc_dist_guard_m': ('dc_dist_guard_h', 'h'), 'dc_dist_action_m': ('dc_dist_action_h', 'h'),
                      'dc_dist_touch_m': ('dc_dist_touch_h', 'h'), 'dc_v_close_max_ms': ('dc_v_close_max', 'h/s')}
# Denominadores de escala tal y como los mide cada modulo: si estos derivan por anio, lo que cambio fue el encuadre.
INSTRUMENT_COLUMNS = (('fw_leg_len_img', 'leg_length_image_fraction'), ('dc_h_pair_img', 'nose_ankle_image_fraction'),
                      ('cs_torso_img', 'torso_image_fraction'), ('cs_height_img', 'guard_height_image_fraction'))
DRIFT_MIN_CLIPS_OWN = 8
DRIFT_MIN_CLIPS_POP = 20


# (etiqueta, columna condicion, valor)  -> P(punto | condicion) ; None => cualquier valor no nulo (para categorias)
RESULT_CONDS = [
    ('entra en fondo al tocar', 'fw_touch_in_lunge', 1.0),
    ('no entra en fondo al tocar', 'fw_touch_in_lunge', 0.0),
    ('accion en carrera', 'fw_is_carrera', 1.0),
    ('paso-fondo', 'fw_is_paso_fondo', 1.0),
    ('ejerce presion', 'dc_pressing', 1.0),
    ('es presionada', 'dc_pressured', 1.0),
    ('entra en tempo', 'dc_tempo_b', 1.0),
    ('le entran en tempo', 'dc_tempo_recv_b', 1.0),
    ('rompe la distancia', 'dc_break_b', 1.0),
    ('le rompen la distancia', 'dc_break_recv_b', 1.0),
    ('acaba en cuerpo a cuerpo', 'dc_touch_in_cq_b', 1.0),
    ('tocado corto', 'dc_touch_dist_cat', 'corto'),
    ('tocado medio', 'dc_touch_dist_cat', 'medio'),
    ('tocado largo', 'dc_touch_dist_cat', 'largo'),
    ('domina la distancia (>60 %)', 'dc_control_cat', 'domina'),
    ('cede la distancia (<40 %)', 'dc_control_cat', 'cede'),
    ('brazo primero', 'aw_arm_first_b', 1.0),
    ('pie primero (brazo despues)', 'aw_arm_first_b', 0.0),
    ('con parada', 'aw_parry_b', 1.0),
    ('ataque continuo', 'ac_continuo_b', 1.0),
    ('ataque con detencion', 'ac_se_para_b', 1.0),
    ('ataque con marcha atras', 'ac_atras_b', 1.0),
    ('con fintas', 'aw_n_feints_use', 'pos'),
    ('accion de ataque', 'cs_is_attack', 1.0),
    ('accion de parada(-respuesta)', 'cs_is_parry', 1.0),
    ('contraataca', 'cs_is_counter', 1.0),
    ('tiene la iniciativa', 'cs_initiative_b', 1.0),
    ('no tiene la iniciativa', 'cs_initiative_b', 0.0),
    ('con 2 luces (prioridad)', 'lights2', 1.0),
    ('con 1 luz', 'lights2', 0.0),
]


# ----------------------------------------------------------------------------------------------------------------------
# 3. coach_summary
# ----------------------------------------------------------------------------------------------------------------------
def _pct_rank(value, pop):
    """Posicion percentil con posicion de trazado (i - 0.5) / N: una referencia de 7 valores no puede producir un p100.

    El recorte a [50/N, 100 - 50/N] es la convencion de Hazen; con 383 clips no cambia nada apreciable y con 7 tiradores
    de referencia impide presentar 'por encima de todos' como si fuese el extremo de una distribucion medida."""
    pop = np.asarray(pop, float); pop = pop[np.isfinite(pop)]
    n = len(pop)
    if not n or value is None or not np.isfinite(value):
        return None
    raw = 100.0 * (np.mean(pop < value) + 0.5 * np.mean(pop == value))
    return float(np.clip(raw, 50.0 / n, 100.0 - 50.0 / n))


def _boot_pct(value, pop, n, kind, rng, B=2000):
    """Percentil de la media/proporcion del tirador frente a la distribucion de la media de n clips de la poblacion."""
    pop = np.asarray(pop, float); pop = pop[np.isfinite(pop)]
    if not len(pop) or n < 1 or value is None or not np.isfinite(value):
        return None
    if kind == 'rate':
        k = int(round(value * n)); p = float(np.mean(pop))
        cdf = stats.binom.cdf(k, n, p); pmf = stats.binom.pmf(k, n, p)
        return float(100.0 * (cdf - 0.5 * pmf))
    means = rng.choice(pop, size=(B, n), replace=True).mean(axis=1)
    return float(100.0 * (np.mean(means < value) + 0.5 * np.mean(means == value)))


def _year_series(frame):
    """Anio por clip y su procedencia. Si el indice no lo declara se extrae del tournament_id, y eso se dice."""
    if not len(frame):
        return pd.Series(dtype=float), 'unavailable'
    if 'year' in frame:
        years = _num(frame['year'])
        if years.notna().any():
            return years, 'declared_index_year'
    if 'tournament_id' in frame:
        found = frame['tournament_id'].astype(str).str.extract(r'((?:19|20)\d{2})', expand=False)
        years = _num(found)
        if years.notna().any():
            return years, 'parsed_from_tournament_id'
    return pd.Series(np.nan, index=frame.index), 'unavailable'


def _stat(series, kind):
    values = _num(series).dropna()
    if not len(values):
        return None, 0
    return float(values.median() if kind == 'median' else values.mean()), int(len(values))


def _reference_fencers(pop, col, kind, min_clips=8):
    """Un valor por tirador de referencia con muestra propia suficiente.

    Para una tasa, el percentil frente a los valores 0/1 por clip no significa nada (devuelve la proporcion de ceros de
    la poblacion), asi que la referencia comparable de una tasa es la tasa de cada tirador de referencia, no cada clip."""
    if not len(pop) or col not in pop:
        return np.empty(0, float)
    values = []
    for _, group in pop.groupby('fencer_name', dropna=True, sort=False):
        s = _num(group[col]).dropna()
        if len(s) >= min_clips:
            values.append(float(s.median() if kind == 'median' else s.mean()))
    return np.asarray(values, float)


def _pct_spread(own, pop, kind, rng, B=1000, lo=10.0, hi=90.0):
    """Recorrido de la posicion percentil al remuestrear los clips propios (con reemplazo).

    Es dispersion de remuestreo sobre la muestra disponible, NO un intervalo de confianza calibrado: los clips de un
    mismo tirador comparten camara, sujeto y rivales, asi que no son extracciones independientes y el recorrido real
    sera mas ancho. Sirve para que 8 clips no se dibujen tan firmes como 300."""
    own = np.asarray(own, float); own = own[np.isfinite(own)]
    pop = np.asarray(pop, float); pop = pop[np.isfinite(pop)]
    n = len(own)
    if n < 2 or not len(pop):
        return None
    draws = rng.choice(own, size=(B, n), replace=True)
    stat = np.median(draws, axis=1) if kind == 'median' else draws.mean(axis=1)
    order = np.sort(pop); size = len(order)
    below = np.searchsorted(order, stat, side='left')
    equal = np.searchsorted(order, stat, side='right') - below
    pct = np.clip(100.0 * (below + 0.5 * equal) / size, 50.0 / size, 100.0 - 50.0 / size)   # misma posicion de trazado que _pct_rank
    return [float(np.percentile(pct, lo)), float(np.percentile(pct, hi))]


def _pvalue(own, pop, kind):
    own = np.asarray(own, float); own = own[np.isfinite(own)]
    pop = np.asarray(pop, float); pop = pop[np.isfinite(pop)]
    if len(own) < 3 or len(pop) < 3:
        return None
    try:
        if kind == 'rate':
            p0 = float(pop.mean())
            if not (0 < p0 < 1):
                return None
            return float(stats.binomtest(int(own.sum()), len(own), p0).pvalue)
        return float(stats.mannwhitneyu(own, pop, alternative='two-sided').pvalue)
    except Exception:
        return None


def _fmt(fmt, v):
    if not BF.present(v) or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
        return 'nd'
    try:
        return fmt.format(v)
    except Exception:
        return str(v)


def coach_summary(df: pd.DataFrame, name: str, min_clips: int = 30, gender: str | None = None, seed: int = 0) -> dict:
    """Observaciones de clips unicos y estimaciones con n_evaluable; conserva tasas de etiquetas sin inferir resultados finales.
    Comparaciones solo con >= min_clips propios y 40 clips de arma/genero/formato/alcance compatibles y cache vigente.
    strengths/weaknesses permanecen vacias; observations_high/low son asociaciones descriptivas, no capacidades ni causas."""
    df = df.copy()
    for col in ID_COLS:
        if col not in df:
            df[col] = None
    n_rows_input = int(df.fencer_name.eq(name).sum())
    df = df[df.clip_id.map(BF.present).astype(bool)].drop_duplicates(['clip_id', 'side', 'fencer_name']).reset_index(drop=True)
    df = add_derived(fill_gender(df))
    own = df[df['fencer_name'] == name].drop_duplicates('clip_id').copy()
    n_clips = int(own['clip_id'].nunique())
    eligible = n_clips >= min_clips
    warn = [] if eligible else [f'solo {n_clips} clips unicos (< {min_clips}): conteos descriptivos, sin comparaciones de perfil']
    warn.append('Observaciones de muestra: acciones y medidas son estimaciones; confidence es soporte heuristico, no una probabilidad calibrada.')
    current_source = _source_fingerprint()
    current = _column(own, 'reporting_version').eq(REPORTING_VERSION) & _column(own, 'cache_source_hash').eq(current_source)
    verified = bool(len(own) and current.all() and df.attrs.get('cache_source_hash') == current_source)
    if not verified:
        warn.append('CSV o filas legacy/no verificadas: no se presentan como salida vigente de los detectores; regenerar desde NPZ e indice.')
    legacy = _column(own, 'extraction_provenance').ne('declared_temporal_contract')
    if legacy.any():
        warn.append(f'{int(legacy.sum())} clips con extraccion legacy o procedencia temporal no verificada; recalcular no revalida la extraccion.')
    scopes = own[SCOPE_COLUMNS].drop_duplicates()
    g = str(scopes.gender.iloc[0]) if len(scopes) and scopes.gender.nunique() == 1 else 'unknown'
    others = df[df['fencer_name'] != name]
    compatible = len(scopes) == 1 and not scopes.iloc[0].eq('unknown').any() and (gender is None or gender == g)
    pop = others[scope_mask(others, tuple(scopes.iloc[0]))].copy() if compatible else others.iloc[:0].copy()
    pop_kind = ' / '.join(scopes.iloc[0]) if compatible else 'unknown: falta un estrato compatible unico'
    if not compatible:
        warn.append('Sin referencia comparable de arma, genero, formato y alcance: no se usa una poblacion ampliada como fallback.')
    pop_current = _column(pop, 'reporting_version').eq(REPORTING_VERSION) & _column(pop, 'cache_source_hash').eq(current_source)
    compare = eligible and compatible and verified and bool(pop_current.all()) and pop.clip_id.nunique() >= 40
    pob = 'clips compatibles de referencia'
    rng = np.random.default_rng(seed)
    metrics = []
    for key, grp, label, col, kind, unit, hi, w_hi, w_lo, fmt in METRICS:
        if col not in df.columns:
            continue
        o = _num(own[col]).dropna().to_numpy(float); p = _num(pop[col]).dropna().to_numpy(float)
        n = int(len(o)); n_pop = int(len(p))
        value = float(np.median(o) if kind == 'median' else np.mean(o)) if n else None
        popv = float(np.median(p) if kind == 'median' else np.mean(p)) if n_pop else None
        # Base de comparacion: una tasa se situa frente a la tasa de cada tirador de referencia; una mediana o una media
        # por clip se situa frente a los clips de referencia. Mezclar las dos bases devolveria la proporcion de ceros.
        by_fencer = _reference_fencers(pop, col, kind) if kind == 'rate' else np.empty(0, float)
        basis = by_fencer if kind == 'rate' else p
        basis_kind = 'reference_fencers' if kind == 'rate' else 'reference_clips'
        # una referencia sin ninguna variacion no situa a nadie: todos sus valores son el mismo y el percentil no significa nada
        enough = len(basis) >= (5 if kind == 'rate' else 40) and float(np.ptp(basis)) > 0
        comparable = bool(compare and n >= min_clips and n_pop >= 40 and enough)
        pct = _pct_rank(value, basis) if comparable else None
        centre = float(np.median(basis)) if comparable else popv
        # Estadisticos ya disponibles y hasta ahora descartados por la interfaz: posicion de la media frente a medias de
        # n clips de referencia, recorrido de remuestreo de la posicion, y contraste de rangos/binomial sin correccion.
        pct_of_mean = _boot_pct(value, p, n, kind, rng) if pct is not None else None
        spread = _pct_spread(o, basis, kind, rng) if pct is not None else None
        p_value = _pvalue(o, p, kind) if pct is not None else None
        quart = (lambda a: [float(np.percentile(a, 25)), float(np.percentile(a, 75))] if len(a) >= 4 else None)
        # Sensibilidad a la escala: solo los metros dependen de la estatura supuesta. Se mueve el valor del tirador
        # +-1 sigma poblacional de estatura y se vuelve a situar; la poblacion no se mueve, porque el sesgo es por atleta.
        scale_kind = SCALE_KIND_BY_UNIT.get(unit, 'scale_free')
        rel = SCALE_REL_POPULATION_MEAN if scale_kind == 'assumed_stature_metres' else None
        scale_band = None
        if pct is not None and rel and value is not None:
            edges = [_pct_rank(value * (1 - rel), basis), _pct_rank(value * (1 + rel), basis)]
            if all(edge is not None for edge in edges):
                scale_band = [float(min(edges)), float(max(edges))]
        phrase = f'{label}, estimacion: {_fmt(fmt, value)} (n_evaluable={n} clips)'
        if pct is not None:
            unidad = f'{len(basis)} tiradores de referencia' if kind == 'rate' else f'{n_pop} clips compatibles'
            phrase += f'; posicion descriptiva p{pct:.0f} en {unidad}, no percentil de capacidad'
        metrics.append({'key': key, 'group': grp, 'theme': THEME_BY_KEY.get(key, 'other'), 'label': label, 'value': value,
                        'pop_median': popv, 'pct': pct, 'pct_of_mean': pct_of_mean, 'pct_spread': spread, 'n': n,
                        'n_evaluable': n, 'n_pop': n_pop, 'unit': unit, 'kind': kind, 'higher_is': 'neutral', 'p_value': p_value,
                        'p_value_kind': ('binomial_vs_reference_rate' if kind == 'rate' else 'mann_whitney_two_sided') if p_value is not None else None,
                        'own_iqr': quart(o), 'pop_iqr': quart(p), 'pct_basis': basis_kind, 'n_reference': int(len(basis)),
                        'scale_kind': scale_kind, 'scale_relative': rel, 'pct_scale_band': scale_band,
                        'dimensionless_key': DIMENSIONLESS_TWIN.get(key, (None, None))[0], 'dimensionless_unit': DIMENSIONLESS_TWIN.get(key, (None, None))[1],
                        'reference_centre': centre if comparable else None, 'reference_iqr': quart(basis) if comparable else None,
                        'direction': None if pct is None or value is None or centre is None or value == centre else ('above' if value > centre else 'below'),
                        'estimated': True, 'comparison_eligible': comparable, 'phrase': phrase, 'fmt': fmt})
    # ---- DERIVA POR ANIO: la misma medida a lo largo del archivo, con sus denominadores de instrumento ---------------
    # La calidad de medida tambien cambia entre anios (encuadre, resolucion, soporte de escala). Sin esos denominadores
    # al lado, una deriva de instrumento se leeria como una evolucion tecnica: por eso viajan en el mismo bloque.
    own_year, year_source = _year_series(own)
    pop_year, pop_year_source = _year_series(pop)
    by_year = []
    if year_source != 'unavailable':
        labels = sorted({int(y) for y in pd.concat([own_year.dropna(), pop_year.dropna()]).unique()})
        for season in labels:
            own_y = own[own_year.eq(season).reindex(own.index, fill_value=False)]
            pop_y = pop[pop_year.eq(season).reindex(pop.index, fill_value=False)] if len(pop) else pop
            measures = {}
            for m_key, _m_grp, _m_label, m_col, m_kind, *_m_rest in METRICS:
                own_value, own_n = _stat(own_y[m_col], m_kind) if m_col in own_y else (None, 0)
                ref_value, ref_n = _stat(pop_y[m_col], m_kind) if m_col in pop_y else (None, 0)
                twin_col = DIMENSIONLESS_TWIN.get(m_key, (None, None))[0]
                twin_value, twin_n = _stat(own_y[twin_col], m_kind) if twin_col and twin_col in own_y else (None, 0)
                twin_ref, _twin_ref_n = _stat(pop_y[twin_col], m_kind) if twin_col and twin_col in pop_y else (None, 0)
                if own_n or ref_n:
                    measures[m_key] = {'value': own_value, 'n': own_n, 'pop_value': ref_value, 'pop_n': ref_n,
                                       'twin_value': twin_value, 'twin_n': twin_n, 'twin_pop_value': twin_ref}
            instrument = {}
            for i_col, i_name in INSTRUMENT_COLUMNS:
                i_value, i_n = _stat(own_y[i_col], 'median') if i_col in own_y else (None, 0)
                i_ref, i_ref_n = _stat(pop_y[i_col], 'median') if i_col in pop_y else (None, 0)
                if i_n or i_ref_n:
                    instrument[i_name] = {'value': i_value, 'n': i_n, 'pop_value': i_ref, 'pop_n': i_ref_n}
            methods = own_y['cs_scale_method'].astype(str) if 'cs_scale_method' in own_y else pd.Series(dtype=object)
            known = methods[methods.map(BF.present) & ~methods.isin(['nan', 'None'])]
            confidence, conf_n = _stat(own_y['cs_scale_confidence'], 'median') if 'cs_scale_confidence' in own_y else (None, 0)
            by_year.append({'year': season, 'n_clips': int(own_y['clip_id'].nunique()), 'n_clips_pop': int(pop_y['clip_id'].nunique()) if len(pop_y) else 0,
                            'n_fencers_pop': int(pop_y['fencer_name'].nunique()) if len(pop_y) else 0, 'metrics': measures, 'instrument': instrument,
                            'scale_methods': {str(k): int(v) for k, v in known.value_counts().items()}, 'n_scale_methods': int(len(known)),
                            'scale_geometry_share': float(known.isin(['allez', 'bout', 'tournament']).mean()) if len(known) else None,
                            'scale_confidence': confidence, 'n_scale_confidence': conf_n})
    drift = {'year_source': year_source, 'pop_year_source': pop_year_source, 'min_clips_own': DRIFT_MIN_CLIPS_OWN,
             'min_clips_pop': DRIFT_MIN_CLIPS_POP, 'n_years': len(by_year),
             'instrument_columns': [name for _, name in INSTRUMENT_COLUMNS],
             'resolution_recorded': False,   # el ancho/alto del clip no llega a video_stats: no se puede publicar la mezcla de resoluciones
             'note': ('deriva descriptiva del archivo disponible: no separa el cambio del tirador del cambio de la muestra '
                      'de torneos, rivales y calidad de video de cada anio')}

    # ---- FIRMA: posiciones inusuales que su propio remuestreo no devuelve al centro ----------------------------------
    signature, held_back = [], []
    for m in metrics:
        if m['pct'] is None:
            continue
        distance = abs(m['pct'] - 50.0)
        spread = m['pct_spread']
        settled = spread is not None and (min(spread) > 50.0 or max(spread) < 50.0)
        if distance < SIGNATURE_MIN_DISTANCE:
            continue
        if m['n'] < SIGNATURE_MIN_CLIPS or not settled:
            held_back.append(m['key'])
        else:
            signature.append({'key': m['key'], 'theme': m['theme'], 'pct': m['pct'], 'distance': distance,
                              'direction': m['direction'], 'n_evaluable': m['n']})
    signature = sorted(signature, key=lambda d: -d['distance'])[:SIGNATURE_MAX]
    # ---- RESULTADO -------------------------------------------------------------------------------------------------
    sb = own['scored_b']; overall = float(sb.mean()) if sb.notna().any() else None
    pop_overall = float(pop['scored_b'].mean()) if pop['scored_b'].notna().any() else None
    results = []
    for label, col, val in RESULT_CONDS:
        if col not in df.columns:
            continue
        if val == 'pos':
            m_o = _num(own[col]) > 0; m_p = _num(pop[col]) > 0
        elif isinstance(val, str):
            m_o = own[col].astype(str) == val; m_p = pop[col].astype(str) == val
        else:
            m_o = _num(own[col]) == val; m_p = _num(pop[col]) == val
        so = own.loc[m_o, 'scored_b'].dropna(); sp = pop.loc[m_p, 'scored_b'].dropna()
        n = int(len(so)); n_pop = int(len(sp))
        if n == 0:
            continue
        rate = float(so.mean()); prate = float(sp.mean()) if n_pop else None
        share = n / max(1, int(sb.notna().sum()))
        cond_txt = label.lower()
        phrase = f'etiqueta de tocado propio en {rate:.0%} de clips con {cond_txt} estimado (n_evaluable={n}; referencia {_fmt("{:.0%}", prate)})'
        results.append({'label': label, 'col': col, 'value': val, 'rate': rate, 'touch_clip_rate': rate, 'n': n, 'n_evaluable': n, 'share': share,
                        'estimated_condition': True, 'unit': 'labeled_clip', 'pop_rate': prate, 'n_pop': n_pop, 'phrase': phrase})
    # tocados ganados por tipo de accion propio y fase al tocar
    by_cat = {}
    for col, lab in (('cs_action_type', 'accion (arbitro por reglas)'), ('fw_main_action', 'accion de pies'), ('fw_phase_at_touch', 'fase de pies al tocar'),
                     ('aw_hand_hit', 'mano al tocar')):
        if col in own.columns:
            t = own.groupby(own[col].astype(str))['scored_b'].agg(['mean', 'count']).reset_index()
            t = t[(t['count'] >= 3) & (~t[col].isin(['None', 'nan', 'nd']))].sort_values('count', ascending=False)
            by_cat[col] = {'label': lab, 'rows': [{'cat': r[col], 'rate': float(r['mean']), 'n': int(r['count'])} for _, r in t.iterrows()]}
    # ---- COMO LE TOCAN: filas del rival en los clips que pierde ------------------------------------------------------
    lost = own[own['scored_b'] == 0]
    opp = df[df['clip_id'].isin(lost['clip_id']) & (df['fencer_name'] != name)].drop_duplicates('clip_id')
    how = {'n_lost': int(len(lost)), 'items': []}
    def _dist(series, label, mapping=None, min_n=2):
        s = series.astype(str); s = s[~s.isin(['None', 'nan', 'nd'])]
        if mapping:
            s = s.map(lambda x: mapping.get(x, x))
        vc = s.value_counts()
        for cat, c in vc.items():
            if c >= min_n:
                how['items'].append({'kind': label, 'cat': str(cat), 'n': int(c), 'n_evaluable': len(s), 'share': float(c / len(s)), 'estimated': True})
    if len(opp):
        _dist(_column(opp, 'cs_action_type'), 'accion estimada del rival')
        _dist(_column(opp, 'fw_main_action'), 'pies estimados del rival', {'fondo_carrera': 'fondo en carrera', 'pasos': 'en marcha (pasos)'})
        _dist(_column(opp, 'aw_hand_hit').where(_bool(_column(opp, 'aw_hand_hit_ok')) == 1), 'mano estimada del rival al tocar', {'alta': 'mano alta', 'media': 'mano media', 'baja': 'mano baja'})
    if len(lost):
        pats = {'es presionada': lost['dc_pressured'], 'le entran en tempo': lost['dc_tempo_recv_b'], 'rompe la distancia': lost['dc_break_b'],
                'cuerpo a cuerpo': lost['dc_touch_in_cq_b'], 'le rompen la distancia': lost['dc_break_recv_b'], 'ella presiona': lost['dc_pressing']}
        for k, s in pats.items():
            c = int((_num(s) == 1).sum())
            if c >= 2:
                how['items'].append({'kind': 'patron estimado', 'cat': k, 'n': c, 'n_evaluable': int(_num(s).notna().sum()), 'share': float(c / _num(s).notna().sum()), 'estimated': True})
        _dist(lost['dc_touch_dist_cat'], 'distancia del tocado', {'corto': 'tocado corto', 'medio': 'tocado medio', 'largo': 'tocado largo'})
    # P(perder | condicion) para las frases de 'como le tocan': ordenamos por share y anadimos la tasa de perdida condicional
    for it in how['items']:
        it['phrase'] = f"{it['cat']} ({it['kind']}): {it['share']:.0%} entre clips en contra con esa medida disponible ({it['n']}/{it['n_evaluable']})"
    how['items'] = sorted(how['items'], key=lambda d: -d['n'])
    # ---- fortalezas / a mejorar --------------------------------------------------------------------------------------
    strengths, weaknesses = [], []
    observations_high, observations_low = [], []
    if eligible and overall is not None and len(scopes) == 1:
        for result in results:
            if result['n'] < max(8, min_clips) or result['label'].startswith(('con 1 luz', 'con 2')):
                continue
            delta = result['rate'] - overall
            item = {'delta': delta, 'phrase': result['phrase'], 'n': result['n'], 'p_value': None, 'src': 'observed_clip_labels'}
            if delta >= 0.12:
                observations_high.append(item)
            elif delta <= -0.12:
                observations_low.append(item)
    observations_high = sorted(observations_high, key=lambda d: -d['delta'])[:5]
    observations_low = sorted(observations_low, key=lambda d: d['delta'])[:5]
    lunge = {k: next((m for m in metrics if m['key'] == k), None) for k in ('fw_lunge_len', 'fw_lunge_v_foot', 'fw_lunge_recov_s')}
    extra = {}
    for c in ('fw_lunge_width_land', 'fw_lunge_hip_drop', 'fw_lunge_trunk_land', 'fw_lunge_knee_front_land'):
        if c in df.columns:
            o = _num(own[c]).dropna(); p = _num(pop[c]).dropna()
            extra[c] = {'value': float(o.median()) if len(o) else None, 'pop_median': float(p.median()) if len(p) else None, 'n': int(len(o))}
    by_scope = []
    for scope, group in own.groupby(SCOPE_COLUMNS, dropna=False, sort=True):
        values = group.scored_b.dropna()
        measures = {key: {'value': float(_num(group[col]).median() if kind == 'median' else _num(group[col]).mean()),
                          'n_evaluable': int(_num(group[col]).notna().sum())} for key, _, _, col, kind, *_ in METRICS if col in group}
        by_scope.append({**dict(zip(SCOPE_COLUMNS, scope)), 'n_clips': group.clip_id.nunique(), 'n_evaluable': len(values),
                         'touch_clip_rate': float(values.mean()) if len(values) else None, 'metrics': measures})
    summ = {'name': name, 'gender': g, 'n_clips': n_clips, 'n_rows': n_rows_input, 'min_clips': min_clips, 'warnings': warn,
            'eligible': eligible, 'n_evaluable': int(sb.notna().sum()), 'n_unlabeled': int(sb.isna().sum()), 'by_scope': by_scope,
            'reporting_version': REPORTING_VERSION, 'summary_kind': 'observations_of_sample', 'cache_verified': verified,
            'n_legacy_extraction': int(legacy.sum()), 'confidence_kind': 'heuristic_support_not_calibrated',
            'population': {'kind': pop_kind, 'n_rows': int(len(pop)), 'n_clips': int(pop['clip_id'].nunique()), 'n_fencers': int(pop['fencer_name'].nunique())},
            'scored_rate': overall, 'touch_clip_rate': overall, 'touch_clip_n': int(sb.notna().sum()), 'pop_scored_rate': pop_overall,
            'scored_by_lights': {k: {'rate': float(v['scored_b'].mean()), 'n': int(v['scored_b'].notna().sum())} for k, v in own.groupby(own['lights2'].map({1.0: '2 luces', 0.0: '1 luz'}))},
            'tournaments': sorted(own['tournament_id'].dropna().astype(str).unique().tolist()),
            'metrics': metrics, 'results': results, 'by_category': by_cat, 'how_touched': how,
            'strengths': strengths, 'weaknesses': weaknesses, 'observations_high': observations_high, 'observations_low': observations_low,
            'lunge': lunge, 'lunge_extra': extra, 'pob_word': pob, 'themes': list(METRIC_THEMES),
            'signature': signature, 'signature_held_back': held_back, 'by_year': by_year, 'drift': drift,
            'scale': {'metres_from': 'assumed_population_mean_stature_by_sex', 'relative_uncertainty': SCALE_REL_POPULATION_MEAN,
                      'relative_uncertainty_basis': 'about one population SD of adult stature (~6-7 cm on ~1.7 m)',
                      'calibrated_target_relative': SCALE_REL_TARGET_CALIBRATED, 'calibrated_target_status': 'target_not_current_state',
                      'body_normalised_unaffected': True},
            'comparison': {'eligible': bool(compare), 'n_metrics': len(metrics),
                           'n_comparable': sum(1 for m in metrics if m['pct'] is not None),
                           'min_clips': min_clips, 'min_pop_clips': 40, 'signature_min_clips': SIGNATURE_MIN_CLIPS,
                           'signature_min_distance': SIGNATURE_MIN_DISTANCE, 'spread_kind': 'resample_of_own_clips_not_confidence_interval',
                           'spread_percentiles': [10, 90], 'p_value_correction': 'none'}}
    return _jsonable(summ)


def _jsonable(o):
    if o is pd.NA or o is pd.NaT:
        return None
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        v = o.item(); return None if isinstance(v, float) and not np.isfinite(v) else v
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


# ----------------------------------------------------------------------------------------------------------------------
# 4. plot_coach_panel
# ----------------------------------------------------------------------------------------------------------------------
def _color(pct):
    if pct is None:
        return '#bbbbbb'
    if pct < 25:
        return '#d62728'
    if pct > 75:
        return '#2ca02c'
    return '#f0a830' if (pct < 40 or pct > 60) else '#8c8c8c'


def _wrap(s, width):
    return '\n'.join(textwrap.wrap(s, width))


def plot_coach_panel(summary: dict, out_png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
    fig = plt.figure(figsize=(17, 11.5), dpi=110)
    fig.patch.set_facecolor('white')
    name = summary['name']; pob = summary['pob_word']
    sr = summary.get('scored_rate'); psr = summary.get('pop_scored_rate')
    lights = summary.get('scored_by_lights', {})
    l_txt = ' · '.join(f"{k}: {_fmt('{:.0%}', v['rate'])} (n={v['n']})" for k, v in lights.items())
    fig.text(0.03, 0.965, f'OBSERVACIONES DE MUESTRA · {name}', fontsize=20, fontweight='bold', va='center', color='#222')
    sub = (f"{summary['n_clips']} clips unicos · etiqueta de tocado propio {_fmt('{:.0%}', sr)} (n_evaluable={summary.get('touch_clip_n', 0)})" +
           (f" · {l_txt}" if l_txt else '') + f"\nReferencia: {summary['population']['kind']}, {summary['population']['n_clips']} clips / "
           f"{summary['population']['n_fencers']} tiradores. Medidas estimadas; barras descriptivas, no capacidad certificada.")
    fig.text(0.03, 0.925, sub, fontsize=9, va='center', color='#444')
    if summary.get('warnings'):
        fig.text(0.03, 0.89, textwrap.shorten(' | '.join(summary['warnings']), 210), fontsize=7.5, ha='left', va='center', color='#b00')
    groups = [('PIES', '#1f77b4'), ('MANO', '#9467bd'), ('DISTANCIA', '#17becf')]
    col_x = [0.205, 0.535, 0.865]; col_w = 0.115; label_w = 0.175
    y_top, y_bot = 0.840, 0.415
    for (grp, gcol), x0 in zip(groups, col_x):
        ms = [m for m in summary['metrics'] if m['group'] == grp]
        ax = fig.add_axes([x0, y_bot, col_w, y_top - y_bot])
        ax.set_xlim(0, 100); ax.set_ylim(-0.6, len(ms) - 0.4); ax.invert_yaxis()
        ax.set_yticks([])
        for sp in ('top', 'right', 'left'):
            ax.spines[sp].set_visible(False)
        ax.set_xticks([0, 25, 50, 75, 100]); ax.tick_params(axis='x', labelsize=7.5, colors='#666')
        for v in (25, 50, 75):
            ax.axvline(v, color='#dddddd', lw=0.8, zorder=0, ls='--' if v != 50 else '-')
        fig.text(x0 - label_w, y_top + 0.012, grp, fontsize=13, fontweight='bold', color=gcol, va='bottom', ha='left')
        fig.text(x0 + col_w, y_top + 0.012, 'percentil', fontsize=8, color='#888', va='bottom', ha='right')
        for i, m in enumerate(ms):
            pct = m['pct']
            if pct is not None:
                ax.barh(i, max(pct, 0.8), height=0.62, color=_color(pct), alpha=0.9, zorder=2)
                ax.text(min(pct + 1.5, 97), i, f'p{pct:.0f}', va='center', ha='left' if pct < 70 else 'right', fontsize=7.5,
                        color='white' if pct >= 70 else '#333', zorder=3, fontweight='bold' if pct >= 70 else 'normal')
            else:
                ax.text(2, i, 'ref. n/d' if m['value'] is not None else 'sin medida', va='center', fontsize=7.5, color='#999')
            # etiqueta a la izquierda (coordenadas: x en fraccion de ejes, y en datos)
            fmt = m.get('fmt', '{:.2f}')
            val = _fmt(fmt, m['value']); popv = _fmt(fmt, m['pop_median'])
            unit = '' if m['unit'] in ('%', 'frac', 'n') else f" {m['unit']}"
            # sin asterisco de significacion: 38 medidas comparadas sin correccion de multiplicidad y clips no independientes
            ax.text(-0.03, i - 0.16, f"{m['label']}", va='center', ha='right', fontsize=8.3, color='#222', transform=ax.get_yaxis_transform())
            ax.text(-0.03, i + 0.25, f"{val}{unit} · pob {popv} · n={m['n']}", va='center', ha='right', fontsize=6.8, color='#777',
                    transform=ax.get_yaxis_transform())
    # ---- mini esquema del fondo -----------------------------------------------------------------------------------
    fig.text(0.03, 0.345, 'EL FONDO', fontsize=12, fontweight='bold', color='#1f77b4', va='top')
    fig.text(0.03, 0.322, 'tirador en color, poblacion en gris (mediana)', fontsize=8, color='#666', va='top')
    axl = fig.add_axes([0.02, 0.045, 0.155, 0.265])
    _draw_lunge(axl, summary, text_ax=(0.178, 0.30))
    # ---- textos: fortalezas / a mejorar / como le tocan ------------------------------------------------------------
    boxes = [(0.315, 'CUOTAS MAYORES', '#2ca02c', [d['phrase'] for d in summary.get('observations_high', [])]),
             (0.545, 'CUOTAS MENORES', '#d62728', [d['phrase'] for d in summary.get('observations_low', [])]),
             (0.775, 'COMO LE TOCAN', '#7f3f00', _how_lines(summary))]
    for x0, title, col, lines in boxes:
        w = 0.21
        rect = FancyBboxPatch((x0, 0.04), w, 0.31, boxstyle='round,pad=0.005,rounding_size=0.01', transform=fig.transFigure,
                              fc='#fafafa', ec=col, lw=1.5)
        fig.patches.append(rect)
        fig.text(x0 + 0.01, 0.335, title, fontsize=12, fontweight='bold', color=col, va='top')
        if not lines:
            lines = ['(sin elementos destacables)']
        y = 0.305
        for k, ln in enumerate(lines[:6]):
            txt = _wrap(f'• {ln}', 52)
            nl = txt.count('\n') + 1
            fig.text(x0 + 0.01, y, txt, fontsize=8.2, va='top', color='#222', linespacing=1.25)
            y -= 0.0165 * nl + 0.012
            if y < 0.05:
                break
    fig.text(0.97, 0.012, 'coach_panel · estimaciones de poses 2D; L = longitud de pierna, torsos = |hombro-cadera|; '
             'confianza = soporte heuristico no calibrado. QA del informe no valida deteccion.', fontsize=7, ha='right', color='#888')
    fig.savefig(out_png, dpi=110, facecolor='white')
    plt.close(fig)
    return out_png


def _how_lines(summary):
    how = summary.get('how_touched', {})
    items = how.get('items', [])
    lines = []
    n_lost = how.get('n_lost', 0)
    if n_lost:
        lines.append(f'recibe {n_lost} tocados en {summary["n_clips"]} clips')
    used = {}
    for it in items:
        k = it['kind']
        used.setdefault(k, 0)
        if used[k] >= (2 if k in ('accion del rival', 'patron') else 1):
            continue
        used[k] += 1
        lines.append(f"{it['cat']} ({it['kind']}): {it['share']:.0%} (n={it['n']})")
        if len(lines) >= 7:
            break
    return lines


def _draw_lunge(ax, summary, text_ax=None):
    """Esquema de palotes del fondo: anchura de aterrizaje (L), caida de cadera y longitud/velocidad en texto.
    text_ax = (x, y) en coordenadas de figura donde escribir el bloque de texto (si None, dentro del eje)."""
    lg = summary.get('lunge', {}); ex = summary.get('lunge_extra', {})
    def g(k, d=None):
        m = lg.get(k); return (m or {}).get('value', d) if m else d
    def gp(k, d=None):
        m = lg.get(k); return (m or {}).get('pop_median', d) if m else d
    width = (ex.get('fw_lunge_width_land') or {}).get('value')
    width_p = (ex.get('fw_lunge_width_land') or {}).get('pop_median')
    drop = (ex.get('fw_lunge_hip_drop') or {}).get('value')
    drop_p = (ex.get('fw_lunge_hip_drop') or {}).get('pop_median')
    if width is None or drop is None:
        ax.text(0.5, 0.5, 'Sin geometria de fondo\ncon medidas disponibles', ha='center', va='center', transform=ax.transAxes, fontsize=8)
        ax.axis('off')
        return
    hip_h = 0.8
    from matplotlib.patches import Circle
    def figure(w, dr, color, lw, ls='-', z=2):
        # pie trasero en 0, pie delantero en w; cadera a 0.42 w, altura hip_h - dr; hombro; brazo extendido
        bx, fx = 0.0, w
        hx, hy = 0.42 * w, max(0.35, hip_h - dr)
        kx, ky = fx - 0.12 * w, hy * 0.62
        sx, sy = hx + 0.12, hy + 0.45
        ax.plot([bx, hx], [0, hy], color=color, lw=lw, ls=ls, zorder=z, solid_capstyle='round')
        ax.plot([hx, kx, fx], [hy, ky, 0], color=color, lw=lw, ls=ls, zorder=z, solid_capstyle='round')
        ax.plot([hx, sx], [hy, sy], color=color, lw=lw, ls=ls, zorder=z)
        ax.plot([sx, sx + 0.75], [sy, sy + 0.02], color=color, lw=lw, ls=ls, zorder=z)
        ax.plot([sx, sx - 0.35], [sy, sy - 0.3], color=color, lw=lw * 0.7, ls=ls, zorder=z)
        ax.add_patch(Circle((sx + 0.08, sy + 0.16), 0.09, fill=False, ec=color, lw=1.5, ls=ls, zorder=z))
        return fx, hx, hy
    if width_p is not None and drop_p is not None:
        figure(width_p, drop_p, '#bbbbbb', 2.2, '--', 1)
    fx, hx, hy = figure(width, drop, '#1f77b4', 2.8)
    ax.axhline(0, color='#333', lw=1)
    # cotas
    ax.annotate('', xy=(fx, -0.12), xytext=(0, -0.12), arrowprops=dict(arrowstyle='<->', color='#1f77b4', lw=1.2))
    ax.text(fx / 2, -0.17, f'pies al aterrizar {width:.2f} L (pob {_fmt('{:.2f}', width_p)})', ha='center', va='top', fontsize=7.5, color='#1f77b4')
    lines = []
    ln, lnp = g('fw_lunge_len'), gp('fw_lunge_len'); vf, vfp = g('fw_lunge_v_foot'), gp('fw_lunge_v_foot'); rc, rcp = g('fw_lunge_recov_s'), gp('fw_lunge_recov_s')
    if ln is not None:
        lines.append(f'longitud del fondo {ln:.2f} L' + (f' (pob {lnp:.2f})' if lnp is not None else ''))
    if vf is not None:
        lines.append(f'velocidad del pie {vf:.1f} L/s' + (f' (pob {vfp:.1f})' if vfp is not None else ''))
    if rc is not None:
        lines.append(f'recuperacion {rc:.2f} s' + (f' (pob {rcp:.2f})' if rcp is not None else ''))
    if (ex.get('fw_lunge_hip_drop') or {}).get('value') is not None:
        lines.append(f'caida de cadera {drop:.2f} L (pob {_fmt('{:.2f}', drop_p)})')
    kn = (ex.get('fw_lunge_knee_front_land') or {})
    if kn.get('value') is not None:
        lines.append(f"rodilla delantera al aterrizar {kn['value']:.0f} deg (pob {_fmt('{:.0f}', kn.get('pop_median'))})")
    n = (lg.get('fw_lunge_len') or {}).get('n')
    pct_len = (lg.get('fw_lunge_len') or {}).get('pct'); pct_v = (lg.get('fw_lunge_v_foot') or {}).get('pct')
    if pct_len is not None:
        lines.append(f'percentil longitud p{pct_len:.0f}' + (f' · velocidad p{pct_v:.0f}' if pct_v is not None else ''))
    if text_ax is not None:
        lines = [_wrap(ln, 26) for ln in lines]
    txt = '\n'.join(lines) + (f'\n(n={n} fondos medidos)' if n else '')
    if text_ax is None:
        ax.text(0.02, 0.98, txt, transform=ax.transAxes, fontsize=8, va='top', ha='left', color='#222',
                bbox=dict(fc='white', ec='#dddddd', boxstyle='round,pad=0.3'))
    else:
        ax.figure.text(text_ax[0], text_ax[1], txt, fontsize=8, va='top', ha='left', color='#222', linespacing=1.45,
                       bbox=dict(fc='white', ec='#dddddd', boxstyle='round,pad=0.4'))
    ax.set_xlim(-0.25, max(width, width_p if width_p is not None else width) + 1.05); ax.set_ylim(-0.32, 1.75)
    ax.set_aspect('equal'); ax.axis('off')


# ----------------------------------------------------------------------------------------------------------------------
# 5. coach_markdown
# ----------------------------------------------------------------------------------------------------------------------
def coach_markdown(summary: dict) -> str:
    s = summary; L = []
    L.append(f"# Observaciones de muestra — {s['name']}")
    sr = s.get('scored_rate'); psr = s.get('pop_scored_rate')
    L.append(f"{s['n_clips']} clips unicos ({', '.join(s['tournaments'][:8])}{'…' if len(s['tournaments']) > 8 else ''}). "
             f"Etiqueta de tocado propio: {_fmt('{:.0%}', sr)} (n_evaluable={s.get('touch_clip_n', 0)}); no es resultado de asalto. "
             + ' · '.join(f"{k}: {_fmt('{:.0%}', v['rate'])} (n={v['n']})" for k, v in s.get('scored_by_lights', {}).items()))
    L.append(f"Referencia: {s['population']['kind']}, {s['population']['n_clips']} clips, {s['population']['n_fencers']} tiradores "
             f"({s['population']['n_rows']} filas-tirador). Posicion descriptiva en clips compatibles; no es un percentil de capacidad ni una validacion del detector.")
    L += ['| arma | genero | formato | alcance | clips | n_evaluable | cuota de clips a favor |', '|---|---|---|---|---|---|---|']
    for block in s.get('by_scope', []):
        L.append('| ' + ' | '.join(str(block[col]) for col in SCOPE_COLUMNS) + f" | {block['n_clips']} | {block['n_evaluable']} | {_fmt('{:.0%}', block['touch_clip_rate'])} |")
    if s.get('warnings'):
        L.append('> ' + ' | '.join(s['warnings']))
    for grp in ('PIES', 'MANO', 'DISTANCIA'):
        L.append(f"\n## {grp}")
        L.append('| métrica | valor | mediana población | percentil | n | p | frase |')
        L.append('|---|---|---|---|---|---|---|')
        for m in [m for m in s['metrics'] if m['group'] == grp]:
            fmt = m.get('fmt', '{:.2f}')
            pv = '' if m.get('p_value') is None else f"{m['p_value']:.3f}"
            pct_txt = 'nd' if m['pct'] is None else f"p{m['pct']:.0f}"
            L.append(f"| {m['label']} ({m['unit']}) | {_fmt(fmt, m['value'])} | {_fmt(fmt, m['pop_median'])} | "
                     f"{pct_txt} | {m['n']} | {pv} | {m['phrase']} |")
    L.append('\n## RESULTADO — tocados ganados por situación')
    L.append('| situación | gana | n | % de sus acciones | población |')
    L.append('|---|---|---|---|---|')
    for r in s['results']:
        pop_txt = '' if r['pop_rate'] is None else f"{r['pop_rate']:.0%}"
        L.append(f"| {r['label']} | {r['rate']:.0%} | {r['n']} | {r['share']:.0%} | {pop_txt} (n={r['n_pop']}) |")
    for col, d in s.get('by_category', {}).items():
        if d['rows']:
            L.append(f"\n**Por {d['label']}** (`{col}`, n ≥ 3): " + ' · '.join(f"{r['cat']} {r['rate']:.0%} (n={r['n']})" for r in d['rows']))
    L.append('\n## Cuotas mayores observadas (no fortalezas certificadas)')
    L += [f"- {d['phrase']}" for d in s.get('observations_high', [])] or ['- sin muestra comparable suficiente']
    L.append('\n## Cuotas menores observadas (no diagnosticos)')
    L += [f"- {d['phrase']}" for d in s.get('observations_low', [])] or ['- sin muestra comparable suficiente']
    L.append('\n## Cómo le tocan')
    L += [f"- {ln}" for ln in _how_lines(s)] or ['- sin datos']
    L.append('\n*Limitaciones: poses 2D de una camara, sin hoja; escala metrica estimada sin error calibrado. Las acciones son candidatos heuristicos, '
             'no decisiones arbitrales ni rasgos psicologicos. Visibilidad, extraccion legacy y seleccion de clips limitan la interpretacion. QA del PDF no demuestra mejoras de deteccion.*')
    L.append('\n*La columna p es un contraste descriptivo frente a los clips de referencia (rangos de Mann-Whitney, o binomial para tasas), sin correccion '
             'de multiplicidad sobre las medidas comparadas y con clips de un mismo tirador que no son extracciones independientes: no es una prueba de capacidad. '
             'El recorrido de percentil que muestra la interfaz es dispersion de remuestreo de los clips propios, no un intervalo de confianza calibrado.*')
    return '\n'.join(L)


# ----------------------------------------------------------------------------------------------------------------------
def run_fencer(df, name, tag=None, min_clips=30):
    tag = tag or name.replace(' ', '_')
    s = coach_summary(df, name, min_clips=min_clips)
    (OUT_DIR / f'coach_{tag}.json').write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding='utf-8')
    (OUT_DIR / f'coach_{tag}.md').write_text(coach_markdown(s), encoding='utf-8')
    plot_coach_panel(s, OUT_DIR / f'coach_{tag}.png')
    return s


if __name__ == '__main__':
    force = '--force' in sys.argv
    df = build_population(force=force)
    print('video_stats:', df.shape, 'clips', df['clip_id'].nunique(), 'fencers', df['fencer_name'].nunique())
    for m in MODULES:
        c = f'err_{m}'
        if c in df.columns:
            print(f'  errores {m}:', int(df[c].notna().sum()))
    s = run_fencer(df, 'Alice Volpi', 'Alice_Volpi')
    print('Volpi clips', s['n_clips'], 'scored', s['scored_rate'])
    top = df[df['fencer_name'] != 'Alice Volpi'].groupby('fencer_name')['clip_id'].nunique().sort_values(ascending=False)
    print('top otros:', top.head(5).to_dict())
    if len(top) and top.iloc[0] >= 30:
        run_fencer(df, top.index[0])
    else:
        # ficha orientativa del segundo tirador con mas clips (< 30: marcada como orientativa)
        run_fencer(df, top.index[0], min_clips=30)
