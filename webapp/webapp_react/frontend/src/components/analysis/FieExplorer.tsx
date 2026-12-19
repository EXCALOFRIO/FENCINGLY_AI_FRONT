import { useEffect, useId, useRef, useState, type FormEvent, type ReactNode } from 'react'
import { useSearchParams } from 'react-router-dom'
import { ArrowLeft, ArrowRight, ChevronDown, Download, ExternalLink, Search } from 'lucide-react'
import { downloadFile } from '../../lib/api'
import { countLabel, countValue, dateLabel, safeLink, scoreLabel } from '../../lib/evidence'
import {
  defaultCollection, eventIdentity, eventIdentityKey, fieLabel, fieUrls, fieWarning, isFieBout, positiveId,
  publishedWinner, regularScore, statisticRoundKey, statisticScopeKey, validCalendar, validEventPage,
  type FieCalendar, type FieCalendarFilters, type FieCollection, type FieCoverage, type FieDocument,
  type FieEvent, type FieEventPage, type FieIdentity, type FieParticipant, type FieRecord,
  type FieSource, type FieStatisticGroup, type FieStatistics,
} from '../../lib/fie'
import { countryName } from '../../lib/flags'
import { numberLabel, tr, useI18n } from '../../lib/i18n'
import { useSWR } from '../../lib/swr'
import { Empty, ErrorBox, SkeletonCard } from '../ui'
import { SelectField } from './AnalysisUI'

const currentYear = new Date().getFullYear()
const pageSize = 24
const categories = ['S', 'J', 'C', 'V', 'GV']
const dimensions = {
  weapon: ['', 'F', 'E', 'S'],
  category: categories,
  gender: ['', 'F', 'M'],
  type: ['', 'I', 'T'],
}
type Field = keyof typeof dimensions
const fields = Object.keys(dimensions) as Field[]
const clean = (value: unknown) => typeof value === 'string' ? value.trim() : ''
const fold = (value: string) => value.toLowerCase().normalize('NFD').replace(/\p{M}/gu, '')
const missing = () => tr('Not published', 'No publicado', 'Non pubblicato')
const location = (event: FieEvent) =>
  [clean(event.location), countryName(clean(event.country), clean(event.country))].filter(Boolean).join(' · ')
const eventDates = (event: FieEvent) => {
  const start = clean(event.start_date)
  const end = clean(event.end_date)
  return end && end !== start ? [start, end].filter(Boolean).map(dateLabel).join(' – ') : dateLabel(start)
}
function dimension(field: Field, code?: string | null) {
  if (field === 'category' && code === 'V') return tr('Veterans', 'Veteranos', 'Veterani')
  return fieLabel(field, clean(code))
}

function calendarMatches(data: FieCalendar | null, filters: FieCalendarFilters): data is FieCalendar {
  if (!Array.isArray(data?.items) || !data.items.every(Boolean) || !validCalendar(data)) return false
  const echoed = data.filters
  if (echoed != null && (typeof echoed !== 'object' || Array.isArray(echoed))) return false
  if (echoed && Object.entries(filters).some(([key, value]) =>
    key in echoed && (echoed[key] ?? '') !== value)) return false
  return data.items.every(event =>
    event.season === filters.season && Number.isSafeInteger(event.competition_id)
    && (event.tournament_id == null || Number.isSafeInteger(event.tournament_id) && !!positiveId(event.tournament_id))
    && fields.every(key => !filters[key] || event[key] === filters[key]))
    && new Set(data.items.map(eventIdentityKey)).size === data.items.length
}

export default function FieExplorer() {
  const { t } = useI18n()
  const [params, setParams] = useSearchParams()
  const [query, setQuery] = useState('')
  const [limit, setLimit] = useState(pageSize)
  const [selected, setSelected] = useState<FieEvent | null>(null)
  const season = positiveId(params.get('season') ?? currentYear)
  const competition = positiveId(params.get('competition_id'))
  const tournament = positiveId(params.get('tournament_id'))
  const detail = params.has('competition_id') || params.has('tournament_id')
  const filters: FieCalendarFilters = {
    season: season ?? currentYear,
    weapon: params.get('weapon') ?? '',
    category: params.get('category') ?? 'S',
    gender: params.get('gender') ?? '',
    type: params.get('type') ?? '',
  }
  const validYear = season && season >= 1900 && season <= 2100
  const invalidFilters = !validYear || fields.some(key => !dimensions[key].includes(filters[key]))
  const invalidEvent = detail && (!competition || !params.has('season') || params.has('tournament_id') && !tournament)
  const request = useSWR<FieCalendar>(detail || invalidFilters ? null : fieUrls.calendar(filters))
  const data = calendarMatches(request.data, filters) ? request.data : null
  const error = request.error || (!request.loading && !data
    ? t('Calendar data or filters do not match the request.', 'El calendario o los filtros no coinciden con la solicitud.', 'Il calendario o i filtri non corrispondono alla richiesta.') : null)
  const search = fold(query.trim())
  const events = data?.items.filter(event => !search || fold([
    event.name, event.location, event.country, location(event), event.competition_id,
  ].join(' ')).includes(search)) ?? []

  function back(reset = false) {
    const next = new URLSearchParams(params)
    next.delete('competition_id')
    next.delete('tournament_id')
    if (reset) for (const field of ['season', ...fields]) next.delete(field)
    setParams(next, { replace: true })
  }

  function update(key: keyof FieCalendarFilters, value: string) {
    const next = new URLSearchParams(params)
    if (value) next.set(key, value)
    else next.delete(key)
    next.set('view', 'fie')
    if (!next.has('season')) next.set('season', String(filters.season))
    setLimit(pageSize)
    setParams(next, { replace: true })
  }

  function open(identity: FieIdentity, event?: FieEvent) {
    const next = new URLSearchParams(params)
    next.set('view', 'fie')
    next.set('season', String(identity.season))
    next.set('competition_id', String(identity.competition_id))
    if (identity.tournament_id) next.set('tournament_id', String(identity.tournament_id))
    else next.delete('tournament_id')
    setSelected(event ?? null)
    setParams(next)
  }

  if (invalidFilters || invalidEvent) return <div className="space-y-3">
    <ErrorBox error={t('Invalid FIE season, filters or competition ID.', 'Temporada, filtros o ID de competición FIE no válidos.', 'Stagione, filtri o ID della competizione FIE non validi.')} />
    <button type="button" className="btn-ghost" onClick={() => back(invalidFilters)}>
      {t('Return to the calendar', 'Volver al calendario', 'Torna al calendario')}
    </button>
  </div>
  if (competition && season) {
    const identity = { season, competition_id: competition, tournament_id: tournament }
    const key = eventIdentityKey(identity)
    return <Publication key={key} identity={identity}
      initialType={selected && eventIdentityKey(selected) === key ? selected.type : null} back={() => back()} />
  }

  const labels: Record<Field, string> = {
    weapon: t('Discipline', 'Modalidad', 'Disciplina'),
    category: t('Category', 'Categoría', 'Categoria'),
    gender: t('Gender', 'Género', 'Genere'),
    type: t('Event type', 'Tipo de evento', 'Tipo di evento'),
  }
  const lastYear = Math.max(currentYear + 1, filters.season)
  return <div className="fie-explorer space-y-5" data-fie-explorer="calendar">
    <header className="arena-panel space-y-5 p-4 sm:p-6">
      <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">{t('FIE calendar', 'Calendario FIE', 'Calendario FIE')}</h1>
      <div className="fie-filters">
        <SelectField label={t('FIE season', 'Temporada FIE', 'Stagione FIE')} value={String(filters.season)} onChange={value => update('season', value)}>
          {Array.from({ length: lastYear - 1899 }, (_, index) => lastYear - index).map(year => <option key={year}>{year}</option>)}
        </SelectField>
        {fields.map(key => <SelectField key={key} label={labels[key]} value={filters[key]} onChange={value => update(key, value)}>
          {dimensions[key].map(code => <option value={code} key={code}>
            {code ? dimension(key, code) : t('All', 'Todos', 'Tutti')}
          </option>)}
        </SelectField>)}
      </div>
      <label className="relative block">
        <Search size={17} className="muted pointer-events-none absolute left-3 top-1/2 -translate-y-1/2" aria-hidden="true" />
        <input type="search" className="input min-h-11 !pl-10" value={query}
          aria-label={t('Search this calendar', 'Buscar en este calendario', 'Cerca nel calendario')}
          placeholder={t('Event, city, country or ID', 'Evento, ciudad, país o ID', 'Evento, città, paese o ID')}
          onChange={event => { setQuery(event.currentTarget.value); setLimit(pageSize) }} />
      </label>
      <Lookup season={filters.season} open={open} />
    </header>
    {error ? <ErrorBox error={error} onRetry={request.reload} /> : !data ? <SkeletonCard lines={5} /> : <>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p role="status" className="text-sm">
          {t('Matching events', 'Eventos encontrados', 'Eventi trovati')} · {countLabel(events.length)} / {countLabel(data.items.length)}
        </p>
        <Coverage coverage={data.coverage} />
      </div>
      {events.length ? <ul className="grid min-w-0 gap-3 sm:grid-cols-2 lg:grid-cols-3">
        {events.slice(0, limit).map(event => <li className="min-w-0" key={eventIdentityKey(event)}>
          <button className="fie-event-card" type="button" onClick={() => open(eventIdentity(event), event)}
            data-competition-id={event.competition_id} data-calendar-id={positiveId(event.calendar_id) ?? undefined}>
            <span className="text-xs font-medium text-[var(--arena-accent)]">{eventDates(event)}</span>
            <strong className="mt-3 text-base font-semibold">{clean(event.name) || missing()}</strong>
            <span className="muted mt-1 text-sm">{location(event) || missing()}</span>
            <span className="muted mt-2 text-xs">{fields.map(key => dimension(key, event[key])).join(' · ')}</span>
            <span className="mt-auto flex w-full items-center justify-between gap-2 pt-4 text-xs">
              <span>{t('Competition ID', 'ID de competición', 'ID competizione')} · {event.competition_id}</span>
              <ArrowRight size={16} aria-hidden="true" />
            </span>
          </button>
        </li>)}
      </ul> : <Empty>{t('No events match this search.', 'No hay eventos para esta búsqueda.', 'Nessun evento corrisponde alla ricerca.')}</Empty>}
      {events.length > limit && <button type="button" className="btn-ghost w-full" onClick={() => setLimit(limit + pageSize)}>
        {t('Show more events', 'Ver más eventos', 'Mostra altri eventi')} · {countLabel(events.length - limit)}
      </button>}
      <Sources sources={data.sources} warnings={data.warnings} coverage={data.coverage} />
    </>}
  </div>
}

function Lookup({ season, open }: { season: number; open: (identity: FieIdentity) => void }) {
  const { t } = useI18n()
  const [invalid, setInvalid] = useState(false)
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    const competition = positiveId(form.get('competition_id'))
    const tournament = positiveId(form.get('tournament_id'))
    if (!competition || (form.get('tournament_id') && !tournament)) {
      setInvalid(true)
      return
    }
    open({ season, competition_id: competition, tournament_id: tournament })
  }
  return <details className="source-details">
    <summary>
      {t('Open by competition ID', 'Abrir por ID de competición', 'Apri per ID competizione')}
      <ChevronDown className="ml-auto" size={15} aria-hidden="true" />
    </summary>
    <form className="space-y-3 px-4 pb-4 text-xs" onSubmit={submit} onChange={() => setInvalid(false)}>
      <p className="muted">{t('Use the competition ID from the FIE publication for this season. Calendar IDs are separate.', 'Usa el ID de competición de la publicación FIE de esta temporada. El calendario tiene otro ID.', 'Usa l’ID competizione della pubblicazione FIE della stagione. Il calendario ha un ID distinto.')}</p>
      <div className="grid gap-3 sm:grid-cols-3 sm:items-end">
        <label>{t('Competition ID', 'ID de competición', 'ID competizione')}
          <input name="competition_id" inputMode="numeric" className="input mt-1 min-h-11" pattern="[1-9][0-9]*" required />
        </label>
        <label>{t('Tournament ID (optional)', 'ID de torneo (opcional)', 'ID torneo (facoltativo)')}
          <input name="tournament_id" inputMode="numeric" className="input mt-1 min-h-11" pattern="[1-9][0-9]*" />
        </label>
        <button type="submit" className="btn-ghost">{t('Open publication', 'Abrir publicación', 'Apri pubblicazione')}</button>
      </div>
      {invalid && <p role="alert">{t('Check the IDs entered.', 'Comprueba los ID introducidos.', 'Controlla gli ID inseriti.')}</p>}
    </form>
  </details>
}

function Coverage({ coverage }: { coverage?: FieCoverage }) {
  const { t } = useI18n()
  const status = coverage?.publication_completeness
  const label = status === true ? t('Complete publication', 'Publicación completa', 'Pubblicazione completa')
    : status === false ? t('Partial publication', 'Publicación parcial', 'Pubblicazione parziale')
      : t('Publication completeness unknown', 'Se desconoce si la publicación está completa', 'Completezza della pubblicazione ignota')
  return <p className="muted text-xs leading-relaxed">
    {countValue(coverage?.retrieved) != null && <>
      {t('Retrieved / declared', 'Recuperados / declarados', 'Recuperati / dichiarati')}{' '}
      {countLabel(coverage?.retrieved)} / {countLabel(coverage?.declared_total)} ·{' '}
    </>}
    {coverage?.complete === false && <strong>{t('Incomplete retrieval', 'Recuperación parcial', 'Recupero parziale')} · </strong>}
    {label}
  </p>
}

function Source({ source }: { source: FieSource }) {
  const { t } = useI18n()
  const url = safeLink(clean(source.source_url)) || safeLink(clean(source.response_url))
  return <div className="space-y-1 text-xs">
    {url && <a className="underline underline-offset-2" href={url} target="_blank" rel="noopener noreferrer">{url}</a>}
    {clean(source.json_pointer) && <p><code>{source.json_pointer}</code></p>}
    <p className="muted">
      {clean(source.fetched_at) && dateLabel(source.fetched_at)}
      {source.cache_hit === true && ' · ' + t('Cached', 'En caché', 'In cache')}
      {source.stale === true && ' · ' + t('Stale data', 'Datos desactualizados', 'Dati non aggiornati')}
    </p>
  </div>
}

interface SourceProps {
  coverage?: FieCoverage
  warnings?: string[]
  sources?: FieSource[]
  documents?: FieDocument[]
}

function Sources({ coverage, warnings, sources, documents }: SourceProps) {
  const { t } = useI18n()
  const sections = Object.entries(coverage?.sections ?? {})
  const notes = new Set(Array.isArray(warnings) ? warnings.filter(clean) : [])
  const links = Array.isArray(sources) ? sources.filter(Boolean) : []
  return <details className="source-details" data-fie-sources>
    <summary>{t('Coverage and sources', 'Cobertura y fuentes', 'Copertura e fonti')}<ChevronDown size={16} className="ml-auto" aria-hidden="true" /></summary>
    <div className="space-y-4 px-4 pb-4 text-xs leading-relaxed">
      {sections.length > 0 && <dl className="metadata-grid">
        {sections.map(([key, section]) => section && <div key={key}>
          <dt>{fieLabel('collection', key)}</dt>
          <dd>
            {clean(section.status) && <span className="font-medium">{section.status}</span>}
            <Coverage coverage={section} />
          </dd>
        </div>)}
      </dl>}
      {notes.size > 0 && <ul className="list-disc space-y-2 pl-4">
        {[...notes].map(code => <li key={code}>{fieWarning(code)}</li>)}
      </ul>}
      {Array.isArray(documents) && documents.map((document, index) => {
        const url = safeLink(clean(document?.url))
        return url && <p key={index}>
          <a className="underline" href={url} rel="noopener noreferrer" target="_blank">
            {t('Published document', 'Documento publicado', 'Documento pubblicato')} · {clean(document.kind) || 'PDF'}
          </a>
          {document.content_verified !== true && ' · ' + t('Contents unverified', 'Contenido sin verificar', 'Contenuto non verificato')}
        </p>
      })}
      {links.map((source, index) => <Source key={index} source={source} />)}
      {!notes.size && !sections.length && !links.length && !documents?.length && <p>{missing()}</p>}
    </div>
  </details>
}

type PublicationProps = { identity: FieIdentity; initialType: string | null; back: () => void }
const hasPhase = (collection: FieCollection) => ['bouts', 'team_matches', 'relays'].includes(collection)
const collectionFor = (kind: string): FieCollection =>
  kind === 'team_match' ? 'team_matches' : kind === 'team_relay' ? 'relays' : 'bouts'
const searchableGroup = (group: FieStatisticGroup) =>
  ['individual_bout', 'team_match', 'team_relay'].includes(group.kind) && !!clean(group.phase)

function pageMatches(data: FieEventPage | null, identity: FieIdentity, collection: FieCollection, offset: number, limit: number, phase: string): data is FieEventPage {
  if (!validEventPage(data, identity, collection, offset, phase)) return false
  const page = data.record_page
  const groups = data.statistics?.groups
  const event = data.event
  return (event.type === 'I' || event.type === 'T') && !Array.isArray(data.counts) && typeof data.counts === 'object'
    && (event.tournament_id == null || Number.isSafeInteger(event.tournament_id) && !!positiveId(event.tournament_id))
    && Number.isSafeInteger(page.total) && page.total >= 0 && page.limit === limit
    && page.items.length === Math.min(Math.max(page.total - offset, 0), limit)
    && page.has_more === (offset + limit < page.total)
    && page.items.every(row => !!row && typeof row === 'object' && !Array.isArray(row)
      && hasPhase(collection) === isFieBout(row) && (!phase || row.phase === phase)
      && (!row.kind || !hasPhase(collection) || collectionFor(row.kind) === collection)
      && (!('competition_id' in row) || row.competition_id === event.competition_id)
      && (!('season' in row) || row.season === event.season)
      && (!('tournament_id' in row) || row.tournament_id == null || row.tournament_id === event.tournament_id))
    && (groups == null || Array.isArray(groups) && groups.every(group => group && clean(group.kind)
      && (group.competition_id == null || group.competition_id === event.competition_id)
      && (group.season == null || group.season === event.season)))
}

function Publication({ identity, initialType, back }: PublicationProps) {
  const { t } = useI18n()
  const [selection, setSelection] = useState<FieCollection | null>(null)
  const [phase, setPhase] = useState('')
  const [offset, setOffset] = useState(0)
  const [limit, setLimit] = useState(50)
  const [last, setLast] = useState<FieEventPage | null>(null)
  const [saving, setSaving] = useState(false)
  const [failure, setFailure] = useState('')
  const collection = selection ?? defaultCollection(last?.event.type ?? initialType)
  const request = useSWR<FieEventPage>(fieUrls.event(identity, collection, offset, limit, phase))
  const data = pageMatches(request.data, identity, collection, offset, limit, phase) ? request.data : null
  const error = request.error || (!request.loading && !data
    ? t('The event or record page does not match the request.', 'El evento o la página no coinciden con la solicitud.', 'L’evento o la pagina non corrisponde alla richiesta.') : null)
  // Al cambiar de página conservamos la navegación y mostramos sólo las filas de la solicitud activa.
  const summary = data ?? last
  const switching = data && !selection && collection !== defaultCollection(data.event.type)
  const page = switching || error ? null : data?.record_page
  const heading = useRef<HTMLHeadingElement>(null)
  const records = useRef<HTMLHeadingElement>(null)
  useEffect(() => { if (data) setLast(data) }, [data])
  useEffect(() => { heading.current?.focus({ preventScroll: true }) }, [summary?.event.id])

  function choose(next: FieCollection, filter = '') {
    setSelection(next)
    setPhase(hasPhase(next) ? filter : '')
    setOffset(0)
  }

  function showGroup(group: FieStatisticGroup) {
    choose(collectionFor(group.kind), group.phase)
    records.current?.focus()
  }

  async function save() {
    setSaving(true)
    setFailure('')
    try {
      await downloadFile(fieUrls.export(identity), `FIE_${identity.season}_${identity.competition_id}.json`)
    } catch (reason) {
      setFailure(reason instanceof Error ? reason.message : String(reason))
    } finally {
      setSaving(false)
    }
  }

  const backButton = <button type="button" className="btn-quiet text-xs" onClick={back}>
    <ArrowLeft size={16} aria-hidden="true" />{t('Back to FIE calendar', 'Volver al calendario FIE', 'Torna al calendario FIE')}
  </button>
  if (!summary) return <div className="space-y-4">
    {backButton}
    {error ? <ErrorBox error={error} onRetry={request.reload} /> : <SkeletonCard lines={6} />}
  </div>

  const { event, statistics, counts } = summary
  const url = safeLink(clean(event.public_url))
  const collections: FieCollection[] = ['entries', 'results', defaultCollection(event.type)]
  if (event.type === 'T' || countValue(counts.relays)) collections.push('relays')
  if (event.type === 'I' || countValue(counts.pool_results)) collections.push('pool_results')
  const phases = new Set((statistics?.groups ?? []).filter(group => searchableGroup(group)
    && collectionFor(group.kind) === collection).map(group => group.phase))
  if (phase) phases.add(phase)
  const notes = [event.warnings, summary.warnings, statistics?.warnings].flatMap(items => Array.isArray(items) ? items : [])
  const sources = Array.isArray(summary.sources) && summary.sources.length ? summary.sources : event.source ? [event.source] : []
  return <div className="fie-explorer space-y-5" data-fie-explorer="event" data-fie-competition-id={identity.competition_id}>
    <div className="flex flex-wrap justify-between gap-2">
      {backButton}
      <button className="btn-ghost text-xs" type="button" disabled={saving} onClick={save}>
        <Download size={16} aria-hidden="true" />
        {saving ? t('Exporting…', 'Exportando…', 'Esportazione…') : t('Export full JSON', 'Exportar JSON completo', 'Esporta JSON completo')}
      </button>
    </div>
    {failure && <ErrorBox error={failure} onRetry={save} />}
    <header className="arena-panel space-y-4 p-4 sm:p-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="arena-kicker">{fields.map(key => dimension(key, event[key])).join(' · ')}</p>
        {url && <a href={url} target="_blank" rel="noopener noreferrer" className="btn-quiet text-xs">
          {t('FIE publication', 'Publicación FIE', 'Pubblicazione FIE')}<ExternalLink size={15} aria-hidden="true" />
        </a>}
      </div>
      <h1 tabIndex={-1} ref={heading} className="text-2xl font-semibold tracking-tight sm:text-3xl">{clean(event.name) || missing()}</h1>
      <p className="text-sm">{[location(event), eventDates(event)].filter(Boolean).join(' · ')}</p>
      <dl className="fie-identity">
        <div><dt>{t('FIE season', 'Temporada FIE', 'Stagione FIE')}</dt><dd>{event.season}</dd></div>
        <div><dt>{t('Competition ID', 'ID de competición', 'ID competizione')}</dt><dd>{event.competition_id}</dd></div>
        <div><dt>{t('Tournament ID', 'ID de torneo', 'ID torneo')}</dt><dd>{positiveId(event.tournament_id) ?? missing()}</dd></div>
        <div><dt>{t('Calendar ID', 'ID de calendario', 'ID calendario')}</dt><dd>{positiveId(event.calendar_id) ?? missing()}</dd></div>
      </dl>
      <PublicationCounts data={summary} />
      <Coverage coverage={summary.coverage} />
    </header>
    {statistics?.groups?.length ? <Statistics stats={statistics} showGroup={showGroup} /> : null}
    <section className="arena-panel space-y-4 p-3 sm:p-5" data-fie-records-section>
      <h2 ref={records} tabIndex={-1} className="text-lg font-semibold">{t('Published records', 'Registros publicados', 'Dati pubblicati')}</h2>
      <div className="grid gap-3 sm:grid-cols-3">
        <SelectField label={t('Record collection', 'Colección de registros', 'Raccolta di dati')}
          value={collection} onChange={value => choose(value as FieCollection)}>
          {collections.map(key => <option key={key} value={key}>{fieLabel('collection', key)} · {collectionCount(summary, key)}</option>)}
        </SelectField>
        {hasPhase(collection) && <SelectField label={t('Record phase', 'Fase de los registros', 'Fase dei dati')}
          value={phase} onChange={value => choose(collection, value)} disabled={!phases.size}>
          <option value="">{t('All phases', 'Todas las fases', 'Tutte le fasi')}</option>
          {[...phases].map(code => <option key={code} value={code}>{fieLabel('phase', code)}</option>)}
        </SelectField>}
        <SelectField label={t('Rows per page', 'Filas por página', 'Righe per pagina')} value={String(limit)}
          onChange={value => { setLimit(Number(value)); setOffset(0) }}>
          {[25, 50, 100].map(size => <option key={size} value={size}>{size}</option>)}
        </SelectField>
      </div>
      <div className="fie-pagination">
        <p className="muted text-xs" role="status">
          {page ? `${countLabel(page.items.length ? offset + 1 : 0)}–${countLabel(page.items.length ? offset + page.items.length : 0)} / ${countLabel(page.total)}`
            : !error && t('Loading records…', 'Cargando registros…', 'Caricamento dei dati…')}
        </p>
        <div className="flex flex-wrap gap-2">
          <button type="button" className="btn-ghost text-xs" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - limit))}>
            {t('Previous', 'Anterior', 'Precedente')}
          </button>
          <button type="button" className="btn-ghost text-xs" disabled={!page?.has_more} onClick={() => setOffset(offset + limit)}>
            {t('Next', 'Siguiente', 'Successiva')}
          </button>
        </div>
      </div>
      {error ? <ErrorBox error={error} onRetry={request.reload} />
        : page ? <Records page={page} /> : <SkeletonCard />}
    </section>
    <Sources warnings={notes} sources={sources} coverage={summary.coverage} documents={summary.documents} />
  </div>
}

function collectionCount(data: FieEventPage, key: FieCollection) {
  const status = data.coverage?.sections?.[key]?.status
  return status && !['retrieved', 'partial'].includes(status) ? missing() : countLabel(data.counts[key])
}

function PublicationCounts({ data }: { data: FieEventPage }) {
  const { t } = useI18n()
  const { counts, event, statistics } = data
  const discrepancy = event.type === 'I' && countValue(counts.entries) !== null && countValue(counts.results) !== null
    && counts.entries !== counts.results && collectionCount(data, 'entries') !== missing() && collectionCount(data, 'results') !== missing()
  return <>
    <dl className="fie-publication-counts">
      <div>
        <dt>{t('Registered athletes', 'Deportistas inscritos', 'Atleti iscritti')}</dt>
        <dd>{collectionCount(data, 'entries')}</dd>
        <dd className="muted text-xs">{t('Declared', 'Declarados', 'Dichiarati')} · {countLabel(statistics?.classification?.entries_declared_total ?? data.coverage?.sections?.entries?.declared_total)}</dd>
      </div>
      <div>
        <dt>{event.type === 'T' ? t('Team results', 'Resultados de equipos', 'Risultati di squadra') : fieLabel('collection', 'results')}</dt>
        <dd>{collectionCount(data, 'results')}</dd>
        <dd className="muted text-xs">{t('Declared', 'Declarados', 'Dichiarati')} · {countLabel(statistics?.classification?.results_declared_total ?? data.coverage?.sections?.results?.declared_total)}</dd>
      </div>
    </dl>
    {discrepancy && <p className="arena-message text-xs" data-fie-count-discrepancy>{fieWarning('entry_result_counts_differ')}</p>}
  </>
}

function roundLabel(group: FieStatisticGroup) {
  const parts = [clean(group.suite_id), clean(group.round_id)]
  if (positiveId(group.relay_index)) parts.push(`${tr('Relay', 'Relevo', 'Frazione')} ${group.relay_index}`)
  return parts.filter(Boolean).join(' · ') || tr('Round not published', 'Ronda no publicada', 'Turno non pubblicato')
}

function Statistics({ stats, showGroup }: { stats: FieStatistics; showGroup: (group: FieStatisticGroup) => void }) {
  const { t } = useI18n()
  const [scopeId, setScopeId] = useState('')
  const [roundId, setRoundId] = useState('')
  const scopes = new Map(stats.groups.map(group => [statisticScopeKey(group), group]))
  const chosen = scopes.has(scopeId) ? scopeId : statisticScopeKey(stats.groups[0])
  const rounds = stats.groups.filter(group => statisticScopeKey(group) === chosen)
  const group = rounds.find(item => statisticRoundKey(item) === roundId) ?? rounds[0]
  const ratio = (value: FieStatisticGroup['one_touch_results']) =>
    `${countLabel(value?.count)} / ${countLabel(value?.denominator)}`
  const scopeName = (item: FieStatisticGroup) => [
    fieLabel('collection', collectionFor(item.kind)), fieLabel('format', item.format), fieLabel('phase', item.phase),
  ].join(' · ')
  return <section className="arena-panel space-y-4 p-4 sm:p-5" data-fie-statistics>
    <h2 className="text-lg font-semibold">{t('Results by round', 'Resultados por ronda', 'Risultati per turno')}</h2>
    <div className="grid gap-3 sm:grid-cols-2">
      <SelectField label={t('Published scope', 'Ámbito publicado', 'Ambito pubblicato')} value={chosen}
        onChange={value => { setScopeId(value); setRoundId('') }}>
        {[...scopes].map(([key, item]) => <option key={key} value={key}>{scopeName(item)}</option>)}
      </SelectField>
      <SelectField label={t('Round', 'Ronda', 'Turno')} value={statisticRoundKey(group)} onChange={setRoundId}>
        {rounds.map(item => <option key={statisticRoundKey(item)} value={statisticRoundKey(item)}>{roundLabel(item)}</option>)}
      </SelectField>
    </div>
    <div className="space-y-4" data-fie-round-readout>
      <dl className="fie-identity">
        <div><dt>{t('Source records', 'Registros de origen', 'Record di origine')}</dt><dd>{countLabel(group.records)}</dd></div>
        <div><dt>{t('Known outcomes', 'Resultados conocidos', 'Esiti noti')}</dt><dd>{countLabel(group.known_outcomes)}</dd></div>
        <div><dt>{t('Unknown, excluding byes', 'Desconocidos, sin exentos', 'Sconosciuti, esclusi i bye')}</dt><dd>{countLabel(group.unknown_outcomes_excluding_byes)}</dd></div>
        <div><dt>{t('Byes', 'Exentos', 'Bye')}</dt><dd>{countLabel(group.byes)}</dd></div>
        <div><dt>{t('Special statuses', 'Estados especiales', 'Stati speciali')}</dt><dd>{countLabel(group.special_status_records)}</dd></div>
        <div><dt>{t('Usable score pairs', 'Pares de marcador utilizables', 'Coppie di punteggi utilizzabili')}</dt><dd>{countLabel(group.score_pair_denominator)}</dd></div>
        <div><dt>{t('Excluded scores', 'Marcadores excluidos', 'Punteggi esclusi')}</dt><dd>{countLabel(group.excluded_from_score_statistics)}</dd></div>
        <div><dt>{t('One-point margins', 'Margen de un punto', 'Margine di un punto')}</dt><dd>{ratio(group.one_touch_results)}</dd></div>
      </dl>
      <details className="source-details">
        <summary>{t('Score distribution', 'Distribución de marcadores', 'Distribuzione dei punteggi')}<ChevronDown size={16} className="ml-auto" aria-hidden="true" /></summary>
        <dl className="metadata-grid px-4">
          <div><dt>{t('Median total score', 'Mediana del marcador total', 'Mediana del punteggio totale')}</dt>
            <dd>{numberLabel(group.total_score?.median)} · n = {countLabel(group.total_score?.n)}</dd></div>
          <div><dt>{t('Median absolute margin', 'Mediana del margen absoluto', 'Mediana del margine assoluto')}</dt>
            <dd>{numberLabel(group.absolute_margin?.median)} · n = {countLabel(group.absolute_margin?.n)}</dd></div>
          <div><dt>{t('Equal score with decision', 'Empates con decisión', 'Punteggi pari con decisione')}</dt><dd>{ratio(group.equal_score_decided_results)}</dd></div>
          <div><dt>{t('Below target', 'Por debajo del objetivo', 'Sotto la soglia')}</dt><dd>{ratio(group.below_target_results)}</dd></div>
        </dl>
        <p className="muted px-4 pb-4 text-xs">{fieWarning('below_target_does_not_identify_duration_or_termination_reason')}</p>
      </details>
      <p className="muted text-xs leading-relaxed">{fieWarning('byes_and_special_status_scores_excluded')} {fieWarning('score_totals_include_awarded_points_not_observed_physical_actions')}</p>
      {searchableGroup(group) && <button type="button" className="btn-ghost text-xs" onClick={() => showGroup(group)}>
        {t('Show records for this phase', 'Ver registros de esta fase', 'Mostra i dati di questa fase')}
        <ArrowRight size={14} aria-hidden="true" />
      </button>}
    </div>
  </section>
}

function participantLabel(person?: FieParticipant | null) {
  const name = clean(person?.name)
  const id = positiveId(person?.id)
  if (!name && !id) return missing()
  const nation = clean(person?.nationality)
  const source = [clean(person?.namespace), id].filter(Boolean).join(' #')
  return [name || source, countryName(nation, nation)].filter(Boolean).join(' · ')
}

function Participants({ record }: { record: FieRecord }) {
  if (isFieBout(record)) return <div className="space-y-1">
    <p data-participant-namespace={clean(record.participant_a?.namespace)}>{participantLabel(record.participant_a)}</p>
    <p data-participant-namespace={clean(record.participant_b?.namespace)}>{participantLabel(record.participant_b)}</p>
    <p className="muted text-xs">{[fieLabel('phase', record.phase), clean(record.round_label) || clean(record.round_id)].filter(Boolean).join(' · ')}</p>
  </div>
  const person = {
    name: clean(record.name) || clean(record.published_name) || clean(record.row?.name),
    id: positiveId(record.participant_id), namespace: clean(record.participant_namespace),
    nationality: clean(record.nationality) || clean(record.row?.nationality),
  }
  return <div data-participant-namespace={person.namespace}>{participantLabel(person)}</div>
}

function PublishedScore({ record }: { record: FieRecord }) {
  const { t } = useI18n()
  if (record.is_bye === true) return <span className="muted">—</span>
  if (record.kind === 'team_relay') return <div className="space-y-2">
    <p>{t('Contribution', 'Aportación', 'Contributo')} · {scoreLabel(record.contribution_a, record.contribution_b)}</p>
    <p className="muted text-xs">{t('Cumulative', 'Acumulado', 'Cumulativo')} · {scoreLabel(record.start_a, record.start_b)} → {scoreLabel(record.end_a, record.end_b)}</p>
  </div>
  if (!regularScore(record) || countValue(record.score_a) == null || countValue(record.score_b) == null) return <span className="muted">—</span>
  return <strong className="text-lg font-semibold tabular-nums">{scoreLabel(record.score_a, record.score_b)}</strong>
}

function PublishedOutcome({ record }: { record: FieRecord }) {
  const { t } = useI18n()
  const winner = publishedWinner(record)
  const state = record.is_bye === true ? 'bye' : clean(record.state) || 'unknown'
  return <div className="space-y-1">
    <p className="font-medium">{fieLabel('state', state)}</p>
    {winner ? <p>{t('Published winner', 'Ganador publicado', 'Vincitore pubblicato')} · {participantLabel(winner)}</p>
      : record.is_bye !== true && state !== 'unknown' && <p className="muted">{fieLabel('state', 'unknown')}</p>}
    {record.format && <p className="muted text-xs">{fieLabel('format', clean(record.format))}</p>}
  </div>
}

function SourceRecord({ record }: { record: FieRecord }) {
  const { t } = useI18n()
  const participants = isFieBout(record) ? [record.participant_a, record.participant_b]
    : [{ id: record.participant_id, namespace: record.participant_namespace }]
  const notes = Array.isArray(record.warnings) ? record.warnings.filter(clean) : []
  return <details>
    <summary className="flex min-h-11 items-center gap-1 text-xs font-medium">
      {t('Source details', 'Detalles de la fuente', 'Dettagli della fonte')}<ChevronDown size={14} className="shrink-0" aria-hidden="true" />
    </summary>
    <div className="space-y-2 pb-2 text-xs">
      {clean(record.record_id) && <p>{t('Source locator', 'Localizador de origen', 'Riferimento della fonte')} · {clean(record.record_id)}</p>}
      {participants.map((entry, index) => entry && <p key={index}>{clean(entry.namespace) || missing()} · {positiveId(entry.id) ?? missing()}</p>)}
      {isFieBout(record) && <>
        <p>{t('Raw score fields', 'Campos de marcador originales', 'Campi di punteggio originali')} · <code>{JSON.stringify([record.score_a, record.score_b])}</code></p>
        {Array.isArray(record.raw_statuses) && <p>{t('Source statuses', 'Estados de origen', 'Stati di origine')} · <code>{JSON.stringify(record.raw_statuses)}</code></p>}
        <p className="muted">{fieWarning('no_official_bout_ids')}</p>
      </>}
      {notes.map((code, index) => <p key={index}>{fieWarning(code)}</p>)}
      {record.source && <Source source={record.source} />}
    </div>
  </details>
}

export function Records({ page }: { page: FieEventPage['record_page'] }) {
  const { t } = useI18n()
  const id = useId()
  const bouts = hasPhase(page.collection)
  const entries = page.collection === 'entries'
  const pool = page.collection === 'pool_results'
  const headers = [
    t('Participants', 'Participantes', 'Partecipanti'),
    bouts ? t('Score', 'Marcador', 'Punteggio') : entries ? t('Registered', 'Inscripción', 'Iscrizione')
      : pool ? t('Pool placement', 'Puesto en poules', 'Posizione nel girone') : t('Event placement', 'Puesto del evento', 'Posizione nell’evento'),
    bouts || entries ? t('Publication status', 'Estado publicado', 'Stato pubblicato')
      : pool ? t('Wins / bouts', 'Victorias / asaltos', 'Vittorie / assalti') : t('Competition points', 'Puntos de competición', 'Punti della competizione'),
    t('Source details', 'Detalles de la fuente', 'Dettagli della fonte'),
  ]

  function columns(item: FieRecord): ReactNode[] {
    if (bouts) return [<PublishedScore record={item} />, <PublishedOutcome record={item} />]
    if (entries) return [dateLabel(clean(item.registered_at)), clean(item.status) || missing()]
    if (pool) return [
      positiveId(item.row?.rank) ?? missing(),
      item.fenced_pool === true ? `${countLabel(item.row?.victory)} / ${countLabel(item.row?.matches)}`
        : t('Exempt or no fenced pool recorded', 'Exento o sin poule disputada registrada', 'Esente o senza girone disputato registrato'),
    ]
    return [positiveId(item.placement) ?? missing(), typeof item.competition_points === 'number' ? numberLabel(item.competition_points) : clean(item.competition_points) || missing()]
  }

  if (!page.items.length) return <Empty>
    {t('No rows retrieved for this selection.', 'No se han recuperado filas para esta selección.', 'Nessuna riga recuperata per questa selezione.')}
  </Empty>
  return <div className="min-w-0">
    {entries && <p className="muted mb-3 text-xs">{fieWarning('entry_not_proof_of_start_or_final_lineup')}</p>}
    {page.collection === 'results' && <p className="muted mb-3 text-xs">{fieWarning('placement_is_not_world_ranking')}</p>}
    <table className="table-base fie-records">
      <caption className="sr-only">{fieLabel('collection', page.collection)}</caption>
      <thead><tr>{headers.map((title, i) => <th key={i} id={`${id}-${i}`} scope="col">{title}</th>)}</tr></thead>
      <tbody>{page.items.map((row, index) =>
        <tr key={`${page.collection}-${page.phase}-${page.offset + index}`} data-fie-record={page.collection}>
          <td headers={`${id}-0`} data-label={headers[0]}><Participants record={row} /></td>
          {columns(row).map((value, i) => <td headers={`${id}-${i + 1}`} key={i} data-label={headers[i + 1]}>{value}</td>)}
          <td headers={`${id}-3`} data-label={headers[3]}><SourceRecord record={row} /></td>
        </tr>)}
      </tbody>
    </table>
  </div>
}
