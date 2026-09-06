/* Cliente de la API JSON del backend (mismo origen; en `npm run dev` Vite hace proxy a :8000). */

export class ApiError extends Error {
  status: number
  detail?: unknown
  constructor(status: number, message: string, detail?: unknown) {
    super(message)
    this.status = status
    this.detail = detail
  }
}

async function handle<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`
    let detail: unknown
    try {
      const j = await r.json()
      detail = j
      msg = j.error || j.detail || msg
    } catch {
      /* sin cuerpo JSON */
    }
    throw new ApiError(r.status, msg, detail)
  }
  return (await r.json()) as T
}

export async function getJSON<T>(path: string, signal?: AbortSignal): Promise<T> {
  const r = await fetch(path, { signal, cache: 'no-store', headers: { Accept: 'application/json' } })
  return handle<T>(r)
}

export async function postJSON<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
  return handle<T>(r)
}

/** Subida con progreso (XHR): onProgress recibe 0..1 de la subida; el procesado en servidor se indica aparte. */
export function uploadFile<T>(path: string, file: File, onProgress?: (p: number) => void, onUploaded?: () => void): { promise: Promise<T>; abort: () => void } {
  const xhr = new XMLHttpRequest()
  const promise = new Promise<T>((resolve, reject) => {
    const fd = new FormData()
    fd.append('file', file, file.name)
    xhr.open('POST', path)
    xhr.responseType = 'json'
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total)
    }
    xhr.upload.onload = () => onUploaded?.()
    xhr.onerror = () => reject(new ApiError(0, 'error de red'))
    xhr.onabort = () => reject(new ApiError(0, 'cancelado'))
    xhr.onload = () => {
      const j = xhr.response
      if (xhr.status >= 200 && xhr.status < 300) resolve(j as T)
      else reject(new ApiError(xhr.status, (j && (j.error || j.detail)) || `${xhr.status}`, j))
    }
    xhr.send(fd)
  })
  return { promise, abort: () => xhr.abort() }
}

/** Descarga un fichero binario (PDF) generado por el servidor y lo guarda con `filename`. Lanza Error si falla. */
export async function downloadFile(url: string, filename: string): Promise<void> {
  const r = await fetch(url)
  if (!r.ok) {
    let msg = `${r.status}`
    try { const j = await r.json(); msg = j.error || j.detail || msg } catch { /* sin JSON */ }
    throw new Error(msg)
  }
  const blob = await r.blob()
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = filename
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 5000)
}

// ------------------------------------------------------------------------------------------------ tipos
export interface DataUntil { year: number; month: number | null; label: string; tournament_id?: string; tournament_name?: string }
export interface Version {
  work_dir: string
  manifest: { n_clips: number; n_label_ok: number | null; n_fencers: number; n_tournaments: number; n_bouts: number | null; year_min: number | null; year_max: number | null; file_mtime: string } | null
  data_until: DataUntil | null
  processed: { n_clips: number; n_ok: number; n_npz_files: number; last_ts: string | null; n_two_lights: number | null } | null
  taxonomy: { n_clips: number; n_types: number } | null
  clip_stats: { n_rows: number; n_fencers: number; fencers_with_video_profile: string[] } | null
  model: { loaded: boolean; bundle: string | null; bundle_exists: boolean; loaded_at: string | null; error: string | null; meta: Record<string, unknown>; n_features: number | null }
  pose_weights: string | null
  pose_weights_exists: boolean
  fie_enabled: boolean
  clips_dirs: string[]
  generated_files: string[]
  top_tournaments: { tournament_id: string; n_clips: number }[]
  api_version: string
  uptime_s: number
  /** Pie de pagina 'Datos hasta ... - version ...' (data_version.json), si existe. */
  footer?: string | null
  dataset_version?: Record<string, unknown> | null
}

export interface Evidence {
  kind?: string
  n_clips?: number | null
  n_processed?: number | null
  scope_note?: string | null
  warnings?: string[]
  format_counts?: Record<string, number>
}
export interface RankingSnapshot {
  rank?: number | null
  season?: string | number | null
  category?: string | null
  weapon?: string | null
  gender?: string | null
  as_of_date?: string | null
  fetched_at?: string | null
  source_url?: string | null
  label?: string | null
  kind?: string | null
}
export interface RankingContext {
  available?: boolean
  current?: RankingSnapshot | null
  historical_available?: boolean
  warnings?: string[]
  validation?: unknown
}
export interface FencerHit {
  name: string; touches?: number | null
  ranking_context?: RankingContext
  weapon?: string | null
  category?: string | null
  /** codigo CIO del pais (ITA, USA...) de fie_attributes.csv o del perfil FIE cacheado */
  country?: string | null
  /** ISO2 para la bandera (IT, US...) */
  flag?: string | null
  gender?: string | null
  hand?: string | null
  rank?: number | null
  has_photo?: boolean
}

export function parseFencerHit(value: unknown): FencerHit | null {
  const object = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v)
  const text = (v: unknown) => typeof v === 'string' ? v : null
  const count = (v: unknown) => typeof v === 'number' && Number.isSafeInteger(v) && v >= 0 ? v : null
  if (!object(value) || typeof value.name !== 'string' || !value.name.trim()) return null
  const ranking = object(value.ranking_context) ? value.ranking_context : null
  const current = ranking && object(ranking.current) ? ranking.current : null
  return {
    name: value.name, touches: count(value.touches), country: text(value.country), flag: text(value.flag),
    hand: text(value.hand), weapon: text(value.weapon), gender: text(value.gender), category: text(value.category),
    rank: count(value.rank), has_photo: value.has_photo === true,
    ranking_context: current ? {
      available: typeof ranking?.available === 'boolean' ? ranking.available : undefined,
      historical_available: typeof ranking?.historical_available === 'boolean' ? ranking.historical_available : undefined,
      current: {
        rank: count(current.rank), as_of_date: text(current.as_of_date), fetched_at: text(current.fetched_at),
        season: typeof current.season === 'string' || typeof current.season === 'number' && Number.isFinite(current.season) ? current.season : null,
        category: text(current.category), weapon: text(current.weapon), gender: text(current.gender),
        source_url: text(current.source_url), label: text(current.label), kind: text(current.kind),
      },
    } : undefined,
  }
}

export function parseFencerResults(value: unknown): FencerHit[] | null {
  if (!value || typeof value !== 'object' || !('results' in value) || !Array.isArray(value.results)) return null
  const hits = value.results.map(parseFencerHit)
  return hits.every((hit): hit is FencerHit => hit !== null) ? hits : null
}

export interface SimilarFencer {
  name: string; distance: number | null; cluster: number | null; cluster_name: string | null; touches: number | null; touch_win_pct: number | null
  height: number | null; age: number | null; hand: string | null; country: string | null; flag: string | null; same_type: boolean
  /** foto FIE ya cacheada en el servidor (sin red): si es false, no se pide /photo (evita 404) */
  has_photo?: boolean
}
export interface SimilarResponse {
  name: string; k: number; available: boolean; error?: string
  type: { gender: string | null; cluster: number; cluster_name: string; cluster_size: number | null; own_descriptors: string[]; video_descriptors: string[]; touches: number; n_bouts: number; n_clips: number } | null
  similar: SimilarFencer[]
}

export interface GroupRow { [k: string]: string | number | null; bouts: number; won: number; lost: number; bout_win_pct: number | null; touches: number; touches_for: number; touch_win_pct: number | null }
export interface H2H { opponent: string; bouts: number; won: number; lost: number; touches_for: number; touches_against: number; touch_win_pct: number | null; scores: string }
export interface Profile {
  name: string
  evidence?: Evidence
  ranking_context?: RankingContext
  summary: Record<string, number | null>
  percentiles: Record<string, number>
  population_size: number
  population_baseline: Record<string, number | null>
  by_year: GroupRow[]
  by_tournament: GroupRow[]
  by_side: GroupRow[]
  by_gender: GroupRow[]
  by_format: GroupRow[]
  h2h: H2H[]
  comebacks: { tournament_id: string; opponent: string; score: string; min_diff: number; side: string }[]
  collapses: { tournament_id: string; opponent: string; score: string; max_diff: number; side: string }[]
  trend: { slope_touch_pct_per_year: number | null; recent5_touch_win_pct: number | null; recent5_bouts: { tournament_id: string; opponent: string; score: string; result: string }[] }
  momentum: Record<string, unknown> & { permutation: Record<string, number> }
  bouts: Record<string, unknown>[]
}
export interface FIEInfo { id?: number; name?: string; country?: string; countryCode?: string; hand?: string; date?: string; age?: number; height?: number; rank?: number; points?: number; flag?: string; image?: string; medals?: unknown; ranking?: unknown[] }
export interface FencerProfileResponse {
  name: string
  evidence?: Evidence
  ranking_context?: RankingContext
  clips_summary: { n_touches: number | null; n_tournaments: number | null; n_bouts: number | null; touch_win_pct: number | null; year_min: number | null; year_max: number | null; n_left: number | null; n_right: number | null; gender: string | null; n_opponents: number | null }
  profile: Profile | null
  profile_error?: string
  markdown: string | null
  metric_labels: { key: string; label: string; higher_is_better: boolean }[]
  by_comp_type?: Record<string, string | number | null>[]
  by_country?: Record<string, string | number | null>[]
  video_n_clips: number
  video_aggregate?: Record<string, unknown>
  video_files: { piste_png: string | null; video_profile_png: string | null; video_profile_json: string | null; dossier_pdf: string | null }
  fie: FIEInfo | null
  /** foto FIE servida por el backend (cache en disco): /api/fencers/{name}/photo */
  photo_url?: string | null
  /** pais CIO / bandera ISO2 (sin red: fie_attributes.csv) */
  country?: string | null
  flag?: string | null
  meta?: { country: string | null; flag: string | null; gender: string | null; hand: string | null; age: number | null; height: number | null; rank: number | null }
}

/** Duelo (fencingly_v2.matchup.preview_full) -> `external` */
export interface MatchupSegment { type_name?: string; type_id?: number; bouts: number; won: number; lost: number; bout_win_pct: number | null; touches_for: number; touches_against: number; touch_win_pct: number | null }
export interface MatchupExternal {
  a: string; b: string; gender?: string
  h2h?: { bouts: number; won_a: number; won_b: number; touches_a: number; touches_b: number; touch_pct_a: number | null
    bouts_list?: { tournament: string; year: number; score: string; result: string; format?: string; comeback_a?: boolean; comeback_b?: boolean; max_deficit_overcome_a?: number; max_lead_lost_a?: number }[]
    last?: { tournament: string; year: number; score: string; winner: string | null } | null; comebacks_a?: number; comebacks_b?: number }
  a_vs_type_b?: MatchupSegment | null; b_vs_type_a?: MatchupSegment | null
  a_vs_hand_b?: MatchupSegment | null; b_vs_hand_a?: MatchupSegment | null
  a_vs_height_b?: MatchupSegment | null; b_vs_height_a?: MatchupSegment | null
  A?: { name: string; type?: { cluster: number; cluster_name: string; own_descriptors?: string[]; video_descriptors?: string[] } | null; [k: string]: unknown }
  B?: { name: string; type?: { cluster: number; cluster_name: string; own_descriptors?: string[]; video_descriptors?: string[] } | null; [k: string]: unknown }
  keys?: string[]
  reference_bouts?: { sections?: Record<string, MatchupReference[]> }
  round_note?: string
  [k: string]: unknown
}

export interface Clip {
  clip_id: string; year: number; tournament_id: string; tournament_name?: string; city?: string; country?: string; comp_type_es?: string
  opponent: string; side: 'left' | 'right'; left_score: number | null; right_score: number | null; touch: string | null; won: boolean | null
  bout_format?: string | null; format?: string | null; format_source?: string | null; complete?: boolean | null; date?: string | null
  cluster_name?: string | null; action_type?: string | null; footwork?: string | null; distance?: string | null; tempo?: string | null; lights?: string | null
  /** tipo de tocado v2 (taxonomy_v2): etiqueta del que marca / del que recibe */
  v2_label_scorer?: string | null; v2_label_loser?: string | null; v2_role?: string | null; v2_confidence?: number | null
  video_url: string | null; local: boolean; processed: boolean; bout_id?: string; phrase_idx?: number | null
}
export interface ClipsResponse { name: string; n_total: number; n_local: number; clips: Clip[] }

export interface VideoProfileResponse {
  name: string; n_clips_video: number; min_clips: number; available: boolean
  files: { piste_png: string | null; video_profile_png: string | null; video_profile_json: string | null; dossier_pdf: string | null }
  profile: Record<string, any> | null
  markdown?: string
  notes: string[]
}

export interface TaxPoint {
  clip_id: string; x2d: number; y2d: number; cluster: number; cluster_name: string; rule_label?: string; action_type?: string; footwork?: string; distance?: string; tempo?: string
  lights?: string; scorer_side?: string; fotl_name?: string; fotr_name?: string; tournament_id?: string; n_lights?: number; dt_ms?: number | null
  referee_decision?: string; referee_confidence?: string; explanation?: string; t_touch_s?: number; video_url: string | null; local: boolean
}
export interface TaxCluster { id: number | string; name: string; n: number; desc: string | null; top_action: string | null; x: number; y: number }
export interface TaxonomyResponse { n: number; points: TaxPoint[]; clusters: TaxCluster[]; message?: string }

export type JudgeWeapon = 'foil' | 'epee' | 'sabre'
export interface JudgeResponse {
  weapon?: JudgeWeapon | null
  diagnostics?: { decision_source?: string | null; audio_present?: boolean | null; rules_signal_disagreement?: boolean | null; [key: string]: unknown }
  ok: boolean; error?: string; clip: string; elapsed_s: number; model_loaded: boolean; timings?: Record<string, number>
  decision: 'izquierda' | 'derecha' | null; como: string; p_right: number | null; p_left: number | null; luces: number; dt_ms: number | null; primera_luz: string | null
  t_touch_s: number | null; avisos: string[] | null; cobertura: unknown; reglas: string | null; reglas_confianza: string | null; explicacion_reglas: string
  attention: { t: number[]; w: number[]; fps: number; n: number; touch_index: number; peak_index: number; peak_t: number | null; peak_w: number | null } | null
  frame_png: string | null; frames_png: { offset: number; png: string }[]
  lights: Record<string, unknown>; window: Record<string, unknown>; model_meta: Record<string, unknown>
}

export interface PortableVerification { status?: string; [extra: string]: unknown }
export interface ModelResponse { loaded: boolean; bundle: string | null; loaded_at: string | null; error: string | null; meta: Record<string, unknown>; feature_names: string[] | null; n_params: number | null; n_features?: number | null; portable_verification?: PortableVerification | null; previous_model_preserved?: boolean }

export interface DirectBout {
  bout_id: string; tournament_id: string; year: number | null
  score_a: number | null; score_b: number | null; winner: string | null; n_touches: number | null
  seq?: string | null; format?: string | null; bout_format?: string | null; format_source?: string | null
  complete?: boolean | null; completion_source?: string | null
  known?: string | (boolean | number | null)[] | null
  start_score_a?: number | null; start_score_b?: number | null
  touches_a?: number | null; touches_b?: number | null
  left?: string; right?: string; sequence_left?: string; sequence_is_observed?: boolean
  statistics_scope?: string | null; date?: string | null
}
export interface DirectClip {
  clip_id: string; bout_id?: string | null; tournament_id: string; year: number | null
  left: string; right: string; left_score: number | null; right_score: number | null
  touch: string | null; scorer: string | null; video_url: string | null; local: boolean
}
export interface ReferenceClip {
  clip_id: string; bout_id?: string | null; video_url?: string | null; url?: string | null; local?: boolean; score?: string | null
}
export interface MatchupReference {
  bout_id: string; a?: string; b?: string; left?: string; right?: string; x?: string; y?: string; role?: string
  tournament_id?: string; tournament_name?: string; tournament?: { id?: string; name?: string }; year?: number | null; date?: string | null
  bout_format?: string | null; format?: string | null; complete?: boolean | null
  reason?: string | null; evidence?: Evidence; clips?: ReferenceClip[]
}
export interface OfficialHistorySource {
  source_url?: string | null; fetched_at?: string | null
  [key: string]: unknown
}
export interface OfficialHistoryGroup {
  category?: string | null; weapon?: string | null; gender?: string | null; type?: string | null
  sample_count?: number | null; explicit_results?: number | null; unknown_results?: number | null
  wins_a?: number | null; wins_b?: number | null
}
export interface OfficialHistoryRecord {
  competitionName?: string | null; eventType?: string | null; location?: string | null; date?: string | null
  category?: string | null; weapon?: string | null; gender?: string | null
  score1?: number | string | null; score2?: number | string | null
}
export interface OfficialHistory {
  available?: boolean
  summary?: { groups?: OfficialHistoryGroup[] | null; samples?: number | null; complete?: boolean | null; source?: OfficialHistorySource | null; warnings?: string[] | null } | null
  records?: OfficialHistoryRecord[] | null
  source?: OfficialHistorySource | null
  note?: string | null
}
export interface MatchupResponse {
  a: string; b: string; source: string
  evidence?: Evidence
  official_history?: OfficialHistory | null
  ranking_context?: { a?: RankingContext | RankingSnapshot | null; b?: RankingContext | RankingSnapshot | null; comparable?: boolean; comparison?: unknown; warning?: string | null }
  references?: MatchupReference[]
  compare?: { a: string; b: string; table: { metric: string; label: string; a: number | null; b: number | null; pct_a: number | null; pct_b: number | null; edge: string | null }[]; h2h: H2H | null }
  summary_a: { clips: FencerProfileResponse['clips_summary']; summary: Record<string, number | null> | null; percentiles: Record<string, number> | null; fie: FIEInfo | null }
  summary_b: { clips: FencerProfileResponse['clips_summary']; summary: Record<string, number | null> | null; percentiles: Record<string, number> | null; fie: FIEInfo | null }
  direct: { n_bouts: number; wins_a: number; wins_b: number; touches_a: number | null; touches_b: number | null
    n_decided?: number; n_unresolved?: number; format_counts?: Record<string, number>; warnings?: string[]
    bouts: DirectBout[]
    clips: DirectClip[] }
  video_a: ActionsDist | null; video_b: ActionsDist | null
  common_opponents: { opponent: string; a: H2H; b: H2H }[]
  external?: MatchupExternal
  external_error?: string
  /** fencingly_v2.matchup: tipologia + claves del duelo (markdown). */
  external_markdown?: string | null
  /** 'Asaltos de referencia' (markdown con secciones, tablas y enlaces a clips .mp4). */
  reference_markdown?: string | null
  /** 'Que funciona': tabla de patrones (markdown). */
  what_worked_markdown?: string | null
}

// ---- ficha de entrenador (pies · mano · distancia) --------------------------------------------------
export interface CoachMetric { key: string; group: string; label: string; value: number | null; pop_median: number | null; pct: number | null; n: number; n_pop: number; unit?: string; higher_is?: string; p_value?: number | null; phrase: string }
export interface CoachPoint { score: number; phrase: string; n: number; p_value: number | null; src: string }
export interface CoachTouchedItem { kind: string; cat: string; n: number; share: number; phrase: string }
export interface CoachSummary {
  name: string; gender?: string | null; n_clips: number; n_rows?: number; min_clips: number; warnings?: string[]
  population?: { kind: string; n_rows: number; n_clips: number; n_fencers: number }
  scored_rate?: number | null; pop_scored_rate?: number | null
  scored_by_lights?: Record<string, { rate: number; n: number }>
  tournaments?: string[]
  metrics?: CoachMetric[]
  results?: { label: string; rate: number; n: number; share: number; pop_rate: number | null; n_pop: number; phrase: string }[]
  how_touched?: { n_lost: number; items: CoachTouchedItem[] } | null
  strengths?: CoachPoint[] | null
  weaknesses?: CoachPoint[] | null
  lunge?: Record<string, CoachMetric>
  pob_word?: string
}
export interface CoachResponse { name: string; available: boolean; png_url: string | null; summary: CoachSummary | null; min_clips: number; reason?: string; error?: string }
export interface ActionsDist { n_scored: number; n_received: number; scored_action: { key: string; n: number; frac: number }[]; received_action: { key: string; n: number; frac: number }[]; scored_footwork?: { key: string; n: number; frac: number }[] | null; scored_distance?: { key: string; n: number; frac: number }[] | null; scored_tempo?: { key: string; n: number; frac: number }[] | null }

/** URLs de la API (para el cache SWR por URL y el prefetch). */
export const urls = {
  judge: (weapon: JudgeWeapon) => `/api/judge?weapon=${encodeURIComponent(weapon)}`,
  bladeReviews: '/api/blade-reviews',
  blades: (clip: string) => `/api/clips/${encodeURIComponent(clip)}/blades`,
  bladeFrame: (clip: string, frame: number, revision: string) => `/api/clips/${encodeURIComponent(clip)}/blade-frame/${frame}?revision=${encodeURIComponent(revision)}`,
  fencers: (q: string, limit = 12) => `/api/fencers?q=${encodeURIComponent(q)}&limit=${limit}`,
  profile: (name: string) => `/api/fencers/${encodeURIComponent(name)}/profile`,
  header: (name: string) => `/api/fencers/${encodeURIComponent(name)}/profile?detail=false`,
  analysis: (name: string, filters: Partial<Record<'tournament_id' | 'opponent' | 'bout_id' | 'weapon' | 'gender' | 'bout_format' | 'statistics_scope', string | null>> = {}) => {
    const query = new URLSearchParams(Object.entries(filters).filter((entry): entry is [string, string] => typeof entry[1] === 'string' && entry[1] !== '').sort(([a], [b]) => a.localeCompare(b)))
    return `/api/fencers/${encodeURIComponent(name)}/analysis${query.size ? `?${query}` : ''}`
  },
  motion: (clipId: string) => `/api/clips/${encodeURIComponent(clipId)}/motion`,
  boutAnalysis: (boutId: string, fencer: string) => `/api/bout-analysis?bout_id=${encodeURIComponent(boutId)}&fencer=${encodeURIComponent(fencer)}`,
  clips: (name: string, limit = 400) => `/api/fencers/${encodeURIComponent(name)}/clips?limit=${limit}`,
  video: (name: string) => `/api/fencers/${encodeURIComponent(name)}/video`,
  coach: (name: string) => `/api/fencers/${encodeURIComponent(name)}/coach`,
  similar: (name: string, k = 6) => `/api/fencers/${encodeURIComponent(name)}/similar?k=${k}`,
  photo: (name: string) => `/api/fencers/${encodeURIComponent(name)}/photo`,
  matchup: (a: string, b: string) => `/api/matchup?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`,
  summary: '/api/data/summary',
  version: '/api/version',
  taxonomy: '/api/taxonomy',
  model: '/api/model',
}

function reportUrl(name: string, kind: 'card' | 'ficha', opponent?: string | null, filters?: URLSearchParams) {
  const query = new URLSearchParams()
  for (const key of ['weapon', 'gender', 'bout_format', 'statistics_scope', 'tournament_id', 'opponent', 'bout_id', 'analysis_scope']) {
    const value = filters?.get(key)
    if (value) query.set(key === 'opponent' ? 'sample_opponent' : key === 'bout_id' ? 'sample_bout_id' : key, value)
  }
  if (opponent) query.set('opponent', opponent)
  return `/api/fencers/${encodeURIComponent(name)}/${kind}.pdf${query.size ? `?${query}` : ''}`
}

export const api = {
  version: () => getJSON<Version>('/api/version'),
  fencers: (q: string, signal?: AbortSignal) => getJSON<{ query: string; results: FencerHit[] }>(urls.fencers(q), signal),
  profile: (name: string) => getJSON<FencerProfileResponse>(urls.profile(name)),
  clips: (name: string, limit = 400) => getJSON<ClipsResponse>(urls.clips(name, limit)),
  video: (name: string) => getJSON<VideoProfileResponse>(urls.video(name)),
  similar: (name: string, k = 6) => getJSON<SimilarResponse>(urls.similar(name, k)),
  photoUrl: (name: string) => urls.photo(name),
  cardUrl: (name: string, filters?: URLSearchParams) => reportUrl(name, 'card', null, filters),
  /** Ficha vertical (A4 portrait, para el movil); con `opponent` incluye el duelo. */
  fichaUrl: (name: string, opponent?: string | null, filters?: URLSearchParams) => reportUrl(name, 'ficha', opponent, filters),
  /** Ficha de entrenador (pies · mano · distancia): PNG + resumen JSON si el tirador tiene >= 30 clips procesados. */
  coach: (name: string) => getJSON<CoachResponse>(`/api/fencers/${encodeURIComponent(name)}/coach`),
  taxonomy: () => getJSON<TaxonomyResponse>('/api/taxonomy'),
  matchup: (a: string, b: string) => getJSON<MatchupResponse>(`/api/matchup?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`),
  model: () => getJSON<ModelResponse>('/api/model'),
  summary: () => getJSON<Record<string, any>>('/api/data/summary'),
  evaluate: () => fetch('/api/model/evaluate', { method: 'POST' }).then((r) => handle<Record<string, any>>(r)),
  bundlePath: (path: string) => postJSON<ModelResponse>('/api/bundle/path', { path }),
}
