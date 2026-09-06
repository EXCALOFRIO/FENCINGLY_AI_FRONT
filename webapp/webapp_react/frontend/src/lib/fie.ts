import { tr } from './i18n'

export type FieCollection = 'entries' | 'results' | 'bouts' | 'team_matches' | 'relays' | 'pool_results'
export interface FieIdentity { season: number; competition_id: number; tournament_id?: number | null }
export interface FieSource { source_url?: string | null; response_url?: string | null; fetched_at?: string | null; cache_hit?: boolean; stale?: boolean; json_pointer?: string | null }
export interface FieCoverage { complete?: boolean | null; endpoint_exhausted?: boolean; publication_completeness?: boolean | null; declared_total?: number | null; retrieved?: number | null; pages?: number | null; scope?: string; status?: string; sections?: Record<string, FieCoverage> }
export interface FieEvent extends FieIdentity {
  id: string
  calendar_id?: number | null
  event_id?: number | null
  route_event_id?: number | null
  type: string | null
  raw_type?: string | null
  weapon?: string | null
  gender?: string | null
  category?: string | null
  competition_category?: string | null
  name: string | null
  location?: string | null
  country?: string | null
  start_date?: string | null
  end_date?: string | null
  date_role?: string
  public_url?: string | null
  detail_url?: string | null
  has_results_flag?: number | boolean | null
  reported_counts?: { entriesCount?: number | null; fencerCount?: number | null; nationCount?: number | null }
  source?: FieSource
  warnings?: string[]
}
export interface FieCalendar { schema: 'fencingly.fie.v1'; kind: 'calendar'; items: FieEvent[]; coverage?: FieCoverage; sources?: FieSource[]; warnings?: string[]; filters?: Record<string, string | number | null> }
export interface FieParticipant { id: number | null; namespace: string; kind?: string; name?: string | null; nationality?: string | null; identity_scope?: string }
export interface FieRecord {
  record_id?: string
  source_bout_id?: string | null
  id_kind?: string
  participant_id?: number | null
  participant_kind?: string
  participant_namespace?: string
  name?: string | null
  published_name?: string | null
  nationality?: string | null
  placement?: number | null
  competition_points?: number | string | null
  registered_at?: string | null
  published_overall_ranking?: number | string | null
  ranking_valid_for_history?: boolean
  status?: string | null
  participant_a?: FieParticipant | null
  participant_b?: FieParticipant | null
  score_a?: number | null
  score_b?: number | null
  winner?: string | null
  outcome_known?: boolean
  is_bye?: boolean
  score_usable?: boolean
  state?: string
  kind?: string
  format?: string
  phase?: string
  suite_id?: string | null
  round_id?: string | null
  round_label?: string | null
  round_size?: number | null
  target_score?: number | null
  score_semantics?: string
  start_a?: number | null
  start_b?: number | null
  end_a?: number | null
  end_b?: number | null
  contribution_a?: number | null
  contribution_b?: number | null
  date?: string | null
  row?: Record<string, unknown>
  fenced_pool?: boolean
  source?: FieSource
  warnings?: string[]
  published_winner_flags?: (boolean | null)[]
  raw_statuses?: unknown[]
}
export interface FieDescription { n: number | null; mean: number | null; median: number | null; min: number | null; max: number | null }
export interface FieStatisticGroup {
  season?: number
  competition_id?: number
  weapon?: string | null
  gender?: string | null
  category?: string | null
  type?: string | null
  kind: string
  format: string
  phase: string
  suite_id?: string | null
  round_id?: string | null
  relay_index?: number | null
  records: number | null
  byes: number | null
  participants?: number | null
  known_outcomes: number | null
  unknown_outcomes_excluding_byes: number | null
  special_status_records?: number | null
  score_pair_denominator: number | null
  excluded_from_score_statistics?: number | null
  touches_total?: number | null
  total_score?: FieDescription
  absolute_margin?: FieDescription
  one_touch_results?: { count: number | null; denominator: number | null }
  equal_score_decided_results?: { count: number | null; denominator: number | null }
  below_target_results?: { count: number | null; denominator: number | null }
}
export interface FieStatistics {
  kind?: string
  groups: FieStatisticGroup[]
  unique_records?: number
  input_records?: number
  duplicate_records_excluded?: number
  scope?: string
  warnings?: string[]
  classification?: { entries?: number | null; results?: number | null; entries_declared_total?: number | null; results_declared_total?: number | null; entry_unit?: string; result_unit?: string; registered_nations?: number | null; count_scope?: string }
}
export interface FieDocument { url: string; kind?: string; availability?: string; content_verified?: boolean; source?: FieSource }
export interface FieEventPage {
  schema: 'fencingly.fie.v1'
  kind?: string
  event: FieEvent
  coverage?: FieCoverage
  warnings?: string[]
  sources?: FieSource[]
  documents?: FieDocument[]
  statistics?: FieStatistics
  counts: Partial<Record<FieCollection, number | null>>
  record_page: { collection: FieCollection; phase?: string | null; offset: number; limit: number; total: number; items: FieRecord[]; has_more: boolean }
}
export interface FieCalendarFilters { season: number; weapon: string; category: string; gender: string; type: string }
export const positiveId = (value: unknown): number | null => typeof value === 'number' && Number.isInteger(value) && value > 0 ? value : typeof value === 'string' && /^[1-9]\d*$/.test(value) && Number.isSafeInteger(Number(value)) ? Number(value) : null
export const eventIdentity = (event: FieEvent): FieIdentity => ({ season: event.season, competition_id: event.competition_id, tournament_id: event.tournament_id ?? null })
export const eventIdentityKey = (event: FieIdentity) => `${event.season}:${event.competition_id}:${event.tournament_id ?? ''}`
export function fieIdentityQuery(event: FieIdentity) {
  const query = new URLSearchParams({ season: String(event.season), competition_id: String(event.competition_id) })
  if (positiveId(event.tournament_id)) query.set('tournament_id', String(event.tournament_id))
  return query
}
export const fieUrls = {
  calendar: (filters: FieCalendarFilters) => {
    const query = new URLSearchParams({ season: String(filters.season), weapon: filters.weapon, category: filters.category })
    if (filters.gender) query.set('gender', filters.gender)
    if (filters.type) query.set('type', filters.type)
    return `/api/fie/events?${query}`
  },
  event: (event: FieIdentity, collection: FieCollection, offset = 0, limit = 50, phase = '') => {
    const query = fieIdentityQuery(event)
    query.set('collection', collection); query.set('offset', String(offset)); query.set('limit', String(limit))
    if (phase && ['bouts', 'team_matches', 'relays'].includes(collection)) query.set('phase', phase)
    return `/api/fie/event?${query}`
  },
  export: (event: FieIdentity) => `/api/fie/event/export?${fieIdentityQuery(event)}`,
}
export const defaultCollection = (type?: string | null): FieCollection => type === 'T' ? 'team_matches' : 'bouts'
export const isFieBout = (record: FieRecord) => 'participant_a' in record || 'participant_b' in record || 'is_bye' in record
export const publishedWinner = (record: FieRecord): FieParticipant | null => record.is_bye !== true && record.outcome_known === true ? record.winner === 'a' ? record.participant_a ?? null : record.winner === 'b' ? record.participant_b ?? null : null : null
export const regularScore = (record: FieRecord) => record.is_bye !== true && record.state === 'result' && record.score_usable === true && Number.isInteger(record.score_a) && Number.isInteger(record.score_b)
export const statisticScopeKey = (group: FieStatisticGroup) => JSON.stringify([group.weapon, group.gender, group.category, group.type, group.kind, group.format, group.phase])
export const statisticRoundKey = (group: FieStatisticGroup) => JSON.stringify([statisticScopeKey(group), group.suite_id, group.round_id, group.relay_index])
export function validCalendar(data: FieCalendar | null): data is FieCalendar { return !!data && data.schema === 'fencingly.fie.v1' && data.kind === 'calendar' && Array.isArray(data.items) && data.items.every(event => !!positiveId(event.competition_id) && !!positiveId(event.season)) }
export function validEventPage(data: FieEventPage | null, identity: FieIdentity, collection: FieCollection, offset: number, phase: string): data is FieEventPage {
  return !!data && data.schema === 'fencingly.fie.v1' && data.event?.season === identity.season && data.event?.competition_id === identity.competition_id && (identity.tournament_id == null || data.event.tournament_id === identity.tournament_id) && !!data.counts && data.record_page?.collection === collection && data.record_page.offset === offset && (data.record_page.phase || '') === (['bouts', 'team_matches', 'relays'].includes(collection) ? phase : '') && Array.isArray(data.record_page.items)
}
const LABELS: Record<string, Record<string, [string, string]>> = {
  weapon: { F: ['Foil', 'Florete'], E: ['Épée', 'Espada'], S: ['Sabre', 'Sable'] },
  gender: { F: ['Women', 'Femenino'], M: ['Men', 'Masculino'] },
  category: { S: ['Senior', 'Sénior'], J: ['Junior', 'Júnior'], C: ['Cadet', 'Cadete'] },
  type: { I: ['Individual', 'Individual'], T: ['Team', 'Equipos'] },
  phase: { main: ['Main draw', 'Cuadro principal'], preliminary: ['Preliminary', 'Preliminar'], classification: ['Classification', 'Clasificación'], pool: ['Pools', 'Poules'] },
  format: { individual_5: ['Individual · 5-point format', 'Individual · formato a 5'], individual_15: ['Individual · 15-point format', 'Individual · formato a 15'], team_match: ['Team aggregate', 'Acumulado de equipos'], team_relay: ['Team relay', 'Relevo de equipos'], unknown: ['Unknown format', 'Formato desconocido'] },
  collection: { pools: ['Pools', 'Poules'], entries: ['Entries', 'Inscritos'], results: ['Event results', 'Resultados del evento'], bouts: ['Individual bout records', 'Registros de asaltos individuales'], team_matches: ['Team match records', 'Registros de encuentros por equipos'], relays: ['Relay records', 'Registros de relevos'], pool_results: ['Pool classification', 'Clasificación de poules'] },
  state: { result: ['Published result', 'Resultado publicado'], bye: ['Bye · not fenced', 'Exento · no disputado'], unknown: ['Outcome unknown', 'Resultado desconocido'], missing_participant: ['Participant missing', 'Falta un participante'], special_status: ['Special status', 'Estado especial'], result_with_missing_score: ['Result with missing score', 'Resultado con marcador incompleto'], conflicting_result: ['Conflicting result', 'Resultado contradictorio'], score_requires_review: ['Score requires review', 'El marcador requiere revisión'] },
}
export function fieLabel(field: string, value?: string | null) {
  const labels = Object.prototype.hasOwnProperty.call(LABELS, field) ? LABELS[field] : undefined
  const pair = value && labels && Object.prototype.hasOwnProperty.call(labels, value) ? labels[value] : null
  return pair ? tr(...pair) : value || tr('Not published', 'No publicado')
}
const WARNINGS: Record<string, [string, string]> = {
  listing_hasResults_not_reliable_for_availability: ['The calendar results flag does not prove whether records are available.', 'El indicador de resultados del calendario no demuestra si hay registros disponibles.'],
  season_not_calendar_year: ['FIE season is not the same as calendar year.', 'La temporada FIE no equivale al año natural.'],
  event_dates_not_bout_timestamps: ['Event dates are not individual bout timestamps.', 'Las fechas del evento no son marcas temporales de cada asalto.'],
  no_official_bout_ids: ['Record IDs are source locators, not official bout IDs or local video bindings.', 'Los ID de registro son localizadores de la fuente, no ID oficiales de asalto ni vínculos con vídeos locales.'],
  relays_not_exposed_by_verified_json_endpoints: ['Relay detail is not exposed by the verified JSON endpoints.', 'Los endpoints JSON verificados no publican el detalle de los relevos.'],
  team_result_ids_are_not_fencer_profile_ids: ['Team result IDs belong to this event; they are not athlete profile IDs.', 'Los ID de equipos pertenecen a este evento; no son ID de perfiles de deportistas.'],
  entry_result_counts_differ: ['Entries and results are different published collections; their counts are retained separately.', 'Inscritos y resultados son colecciones publicadas distintas; se conservan sus recuentos por separado.'],
  incomplete_pages: ['The retrieved pages do not cover all declared records.', 'Las páginas obtenidas no cubren todos los registros declarados.'],
  no_predictive_or_causal_interpretation: ['Descriptive statistics are not predictions or causal effects.', 'Las estadísticas descriptivas no son predicciones ni efectos causales.'],
  byes_and_special_status_scores_excluded: ['Byes and special-status scores are excluded from regular-score statistics.', 'Se excluyen exentos y marcadores con estados especiales de las estadísticas de marcadores regulares.'],
  team_aggregates_never_added_to_relay_contributions: ['Team totals are never added to relay contributions.', 'Los totales de equipos nunca se suman a los aportes de relevos.'],
  score_totals_include_awarded_points_not_observed_physical_actions: ['Score points can include awarded points; they are not counts of observed physical actions.', 'Los puntos de marcador pueden incluir puntos concedidos; no son recuentos de acciones físicas observadas.'],
  below_target_does_not_identify_duration_or_termination_reason: ['A score below the standard target does not establish bout duration or why it ended.', 'Un marcador inferior al objetivo estándar no establece la duración ni la causa de finalización.'],
  bye_slot_scores_not_a_fenced_result: ['Published bye-slot scores do not describe a fenced bout.', 'Los marcadores publicados de exentos no describen un asalto disputado.'],
  equal_scores_with_explicit_winner_cause_not_published: ['Equal scores have an explicit published winner; the cause is not published.', 'El empate a puntos tiene ganador explícito publicado; la causa no está publicada.'],
  placement_is_not_world_ranking: ['Event placement is not world ranking.', 'El puesto en el evento no es el ranking mundial.'],
  entry_not_proof_of_start_or_final_lineup: ['An entry does not prove participation or the final team lineup.', 'La inscripción no demuestra la participación ni la alineación final del equipo.'],
}
export function fieWarning(code: string) { return Object.prototype.hasOwnProperty.call(WARNINGS, code) ? tr(...WARNINGS[code]) : `${tr('Source note', 'Nota de la fuente')}: ${code}` }
