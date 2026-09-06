/* Modelo de la vista de entrenador: tipa lo que `coach_panel.coach_summary` publica de verdad y deriva sólo lo que la
   interfaz necesita para dibujar. No inventa ni suaviza ningún número: si el backend no da una posición, aquí es null. */
import { localized, numberLabel, percentLabel, term, tr, unitLabel } from '../../lib/i18n'
import type { CoachMetric, CoachSummary } from '../../lib/api'
import { coachEvidenceCategories, coachEvidenceKinds, coachMetricLabels, coachMetricWords, coachSituationLabels, coachThemeBlurbs, coachThemeLabels, coachUnitExtras, coachUnitKeys } from '../../lib/i18n/ui-coach'
import type { Locale, Message } from '../../lib/i18n/types'

export const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value)
const pick = (message: Message, locale: Locale) => message[locale === 'en' ? 0 : locale === 'es' ? 1 : 2]

/** Campos que `coach_summary` publica y que `CoachMetric` (contrato antiguo, de sólo lectura para esta vista) no declara. */
export interface CoachMetricPlus extends CoachMetric {
  theme?: string
  kind?: 'median' | 'mean' | 'rate' | string
  fmt?: string
  n_evaluable?: number
  pct_basis?: 'reference_clips' | 'reference_fencers' | string
  n_reference?: number
  pct_spread?: [number, number] | null
  pct_of_mean?: number | null
  p_value_kind?: string | null
  own_iqr?: [number, number] | null
  pop_iqr?: [number, number] | null
  reference_centre?: number | null
  reference_iqr?: [number, number] | null
  direction?: 'above' | 'below' | null
  comparison_eligible?: boolean
  estimated?: boolean
  scale_kind?: 'scale_free' | 'body_normalised' | 'assumed_stature_metres' | string
  scale_relative?: number | null
  pct_scale_band?: [number, number] | null
  dimensionless_key?: string | null
  dimensionless_unit?: string | null
}

export interface CoachYearMeasure { value: number | null; n: number; pop_value: number | null; pop_n: number; twin_value?: number | null; twin_n?: number; twin_pop_value?: number | null }
export interface CoachYear {
  year: number; n_clips: number; n_clips_pop: number; n_fencers_pop: number
  metrics: Record<string, CoachYearMeasure>
  instrument: Record<string, { value: number | null; n: number; pop_value: number | null; pop_n: number }>
  scale_methods: Record<string, number>; n_scale_methods: number; scale_geometry_share: number | null
  scale_confidence: number | null; n_scale_confidence: number
}
export interface CoachDrift {
  year_source: 'declared_index_year' | 'parsed_from_tournament_id' | 'unavailable' | string
  pop_year_source?: string; min_clips_own: number; min_clips_pop: number; n_years: number
  instrument_columns: string[]; resolution_recorded: boolean; note: string
}
export interface CoachScale {
  metres_from: string; relative_uncertainty: number; relative_uncertainty_basis: string
  calibrated_target_relative: number; calibrated_target_status: string; body_normalised_unaffected: boolean
}

export interface CoachSignatureItem { key: string; theme: string; pct: number; distance: number; direction: 'above' | 'below' | null; n_evaluable: number }
export interface CoachResultRow { label: string; col?: string; value?: unknown; rate: number; n: number; n_evaluable?: number; share: number; pop_rate: number | null; n_pop: number; phrase: string }
export interface CoachComparison {
  eligible: boolean; n_metrics: number; n_comparable: number; min_clips: number; min_pop_clips: number
  signature_min_clips: number; signature_min_distance: number; spread_kind: string; spread_percentiles: [number, number]; p_value_correction: string
}
export interface CoachSummaryPlus extends CoachSummary {
  metrics?: CoachMetricPlus[]
  themes?: string[]
  signature?: CoachSignatureItem[]
  signature_held_back?: string[]
  comparison?: CoachComparison
  results?: CoachResultRow[]
  how_touched?: { n_lost: number; items: { kind: string; cat: string; n: number; n_evaluable?: number; share: number; phrase: string }[] } | null
  n_evaluable?: number
  touch_clip_n?: number
  eligible?: boolean
  cache_verified?: boolean
  n_legacy_extraction?: number
  summary_kind?: string
  by_year?: CoachYear[]
  drift?: CoachDrift
  scale?: CoachScale
}

/** Un punto por año de una medida; `weak` marca los años que no llegan al mínimo de clips y no se unen con línea. */
export interface DriftPoint { year: number; value: number; n: number; weak: boolean }
export interface DriftSeries { key: string; label: string; tint: string; points: DriftPoint[] }

export function driftPoints(years: CoachYear[] | undefined, read: (year: CoachYear) => { value: number | null | undefined; n: number | null | undefined }, minimum: number): DriftPoint[] {
  return (years ?? []).map(year => { const { value, n } = read(year); return { year: year.year, value, n: n ?? 0 } })
    .filter((point): point is { year: number; value: number; n: number } => finite(point.value))
    .map(point => ({ ...point, weak: point.n < minimum }))
}

/** Primer a último punto con soporte suficiente; sin dos puntos sólidos no se afirma ninguna deriva. */
export function driftDelta(points: DriftPoint[]): { from: DriftPoint; to: DriftPoint; delta: number } | null {
  const solid = points.filter(point => !point.weak)
  if (solid.length < 2) return null
  const from = solid[0]
  const to = solid[solid.length - 1]
  return { from, to, delta: to.value - from.value }
}

export const SCALE_KIND_ORDER = ['scale_free', 'body_normalised', 'assumed_stature_metres'] as const

/* ---- formato de valores -------------------------------------------------------------------------------------- */
/** El payload trae el formato de Python (`{:.2f}`, `{:.0%}`); aquí sólo se extraen dígitos y si es porcentaje, y se
    delega en Intl para que la coma decimal y los separadores sean los del idioma activo. */
export function readFormat(fmt?: string): { digits: number; percent: boolean } {
  const match = /\.(\d+)([f%])/.exec(fmt || '')
  return { digits: match ? Number(match[1]) : 2, percent: match?.[2] === '%' }
}

export function metricValueLabel(metric: CoachMetricPlus, value: number | null | undefined): string {
  const { digits, percent } = readFormat(metric.fmt)
  if (!finite(value)) return tr('Not available', 'No disponible', 'Non disponibile')
  return percent ? percentLabel(value, digits) : numberLabel(value, digits)
}

/** Unidad legible, vacía cuando el propio número ya es un porcentaje. */
export function metricUnitLabel(metric: CoachMetricPlus): string {
  const raw = metric.unit || ''
  if (readFormat(metric.fmt).percent && (raw === '%' || raw === 'frac')) return ''
  const mapped = coachUnitKeys[raw]
  if (mapped) return unitLabel(mapped)
  const extra = coachUnitExtras[raw]
  return extra ? localized({ en: extra[0], es: extra[1], it: extra[2] }) : unitLabel(raw)
}

/* ---- etiquetas ----------------------------------------------------------------------------------------------- */
const fromMap = (map: Readonly<Record<string, Message>>, key: string, locale: Locale) => {
  const message = map[key]
  return message ? pick(message, locale) : undefined
}
/** Cae en `term()` y, si tampoco lo conoce, en la cita marcada de la fuente: nunca un español suelto en la interfaz. */
const sourceFallback = (raw: string) => localized({ es: raw }, raw)

export const metricLabel = (metric: CoachMetricPlus, locale: Locale) => fromMap(coachMetricLabels, metric.key, locale) ?? sourceFallback(metric.label)
export const themeLabel = (theme: string, locale: Locale) => fromMap(coachThemeLabels, theme, locale) ?? fromMap(coachThemeLabels, 'other', locale)!
export const themeBlurb = (theme: string, locale: Locale) => fromMap(coachThemeBlurbs, theme, locale) ?? fromMap(coachThemeBlurbs, 'other', locale)!
export const evidenceKindLabel = (kind: string, locale: Locale) => fromMap(coachEvidenceKinds, kind, locale) ?? sourceFallback(kind)
export const evidenceCategoryLabel = (cat: string, locale: Locale) => fromMap(coachEvidenceCategories, cat, locale) ?? (term(cat) !== cat ? term(cat) : sourceFallback(cat))

export function situationKey(row: CoachResultRow): string {
  const raw = row.value
  const value = typeof raw === 'number' ? String(Math.round(raw)) : String(raw ?? '')
  return `${row.col ?? ''}|${value}`
}
export const situationLabel = (row: CoachResultRow, locale: Locale) => fromMap(coachSituationLabels, situationKey(row), locale) ?? sourceFallback(row.label)

/** Palabra descriptiva de la dirección respecto a la referencia. Nunca «mejor» ni «peor»: el backend deja `higher_is` neutro. */
export function directionWord(metric: CoachMetricPlus, locale: Locale): string | null {
  if (!metric.direction) return null
  const pair = coachMetricWords[metric.key]
  if (pair) return pick(metric.direction === 'above' ? pair[0] : pair[1], locale)
  return metric.direction === 'above'
    ? tr('above the reference', 'por encima de la referencia', 'sopra il riferimento')
    : tr('below the reference', 'por debajo de la referencia', 'sotto il riferimento')
}

/* ---- derivaciones -------------------------------------------------------------------------------------------- */
export const placed = (metric: CoachMetricPlus) => finite(metric.pct)
/** Cuánto se aleja del centro de su propia referencia; 0 = indistinguible del centro. */
export const distanceFromCentre = (metric: CoachMetricPlus) => finite(metric.pct) ? Math.abs(metric.pct - 50) : -1

/** Orden de lectura dentro de un tema: primero lo más inusual, después lo situado, y al final lo que no se puede situar. */
export function rankedMetrics(metrics: CoachMetricPlus[]): CoachMetricPlus[] {
  return [...metrics].sort((a, b) => {
    const placedDelta = Number(placed(b)) - Number(placed(a))
    if (placedDelta) return placedDelta
    const distance = distanceFromCentre(b) - distanceFromCentre(a)
    if (distance) return distance
    return Number(finite(b.value)) - Number(finite(a.value))
  })
}

export const THEME_ORDER = ['footwork', 'blade', 'distance', 'tempo', 'attack', 'other'] as const

export function metricsByTheme(metrics: CoachMetricPlus[]): { theme: string; metrics: CoachMetricPlus[]; placed: number }[] {
  const seen = new Map<string, CoachMetricPlus[]>()
  metrics.forEach(metric => {
    const theme = metric.theme || 'other'
    const bucket = seen.get(theme)
    if (bucket) bucket.push(metric); else seen.set(theme, [metric])
  })
  const order = [...THEME_ORDER, ...[...seen.keys()].filter(theme => !THEME_ORDER.includes(theme as typeof THEME_ORDER[number]))]
  return order.filter(theme => seen.has(theme))
    .map(theme => ({ theme, metrics: rankedMetrics(seen.get(theme)!), placed: seen.get(theme)!.filter(placed).length }))
}

/** Sitúa un percentil en el eje dejando aire a los lados para que el punto de p0 o p100 no quede cortado. */
export const PLOT_INSET = 4
export const plotX = (pct: number) => PLOT_INSET + (Math.max(0, Math.min(100, pct)) / 100) * (100 - 2 * PLOT_INSET)
export const plotPercent = (pct: number) => `${plotX(pct)}%`

/** Marcas discretas cuando la referencia son unos pocos tiradores: se ve cuántos hay, no una distribución continua imaginaria. */
export const referenceTicks = (n: number) => n > 0 && n <= 24 ? Array.from({ length: n }, (_, index) => (100 * (index + 0.5)) / n) : null

/** Un año nunca lleva separador de millares: 2018, no 2.018. */
export const yearLabel = (year: number) => numberLabel(year, 0, { useGrouping: false })

export const percentileLabel = (pct: number | null | undefined) => finite(pct) ? `p${numberLabel(pct, 0)}` : tr('not placed', 'sin situar', 'non collocato')
