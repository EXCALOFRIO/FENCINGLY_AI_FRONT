import { lazy, Suspense, useId, useState, type ReactNode } from 'react'
import { useSearchParams } from 'react-router-dom'
import { ArrowRight, ChevronDown, Film, FilterX, Layers3, SlidersHorizontal, TriangleAlert } from 'lucide-react'
import {
  count, filtersMatch, finite, intervalBounds, preferredScope, scopeFilters, scopeIdentity,
  SCOPE_KEYS, SPECIFIC_FILTER_KEYS, validBout, validProfile, validScope, zeroBasedDomain,
  type AnalysisBout, type AnalysisFilters, type AnalysisMetric, type AnalysisWarning,
  type BoutAnalysis, type ProfileAnalysis as Profile, type ReferenceHeight, type SpecificFilterKey, type StatureEstimate,
} from '../../lib/analysis'
import { urls, type FencerProfileResponse } from '../../lib/api'
import { countLabel, dateLabel, formatLabel, safeLink, scoreLabel } from '../../lib/evidence'
import { numberLabel, percentLabel, term, tr, unitLabel, useI18n } from '../../lib/i18n'
import { useSWR } from '../../lib/swr'
import { FencingOrientationGuide } from '../FencingDiagram'
import { Empty, ErrorBox, SkeletonCard } from '../ui'
import { ChartCard, ReadChart, SelectField } from './AnalysisUI'

const CoachPanel = lazy(() => import('../coach/CoachPanel'))
const MotionReplay = lazy(() => import('./MotionReplay'))

interface ProfileProps {
  name: string
  legacy: FencerProfileResponse | null
  mode?: 'overview' | 'coach'
  onCombat: (opponent: string) => void
  onVideos: () => void
}

const analysisKeys = [...SCOPE_KEYS, ...SPECIFIC_FILTER_KEYS]
const nonempty = (value: unknown): value is string => typeof value === 'string' && !!value.trim()
const fields = (keys: readonly (keyof AnalysisFilters)[], params: URLSearchParams): AnalysisFilters =>
  Object.fromEntries(keys.filter(key => params.get(key)).map(key => [key, params.get(key)]))

function scopeLabel(filters: AnalysisFilters) {
  const scope = filters.statistics_scope === 'observed_segment'
    ? tr('Observed segment', 'Tramo observado', 'Segmento osservato')
    : term(filters.statistics_scope || 'unknown')
  return [term(filters.weapon || 'unknown'), term(filters.gender || 'unknown'), formatLabel(filters.bout_format), scope].join(' · ')
}

function matches(data: Profile | null, name: string, filters: AnalysisFilters): data is Profile {
  return validProfile(data, name) && filtersMatch(data, filters)
    && typeof data.coverage === 'object' && !Array.isArray(data.coverage)
    && typeof data.outcomes === 'object' && !Array.isArray(data.outcomes)
    && (data.filters == null || typeof data.filters === 'object' && !Array.isArray(data.filters))
    && analysisKeys.every(key => !data.filters?.[key] || filters[key] === data.filters[key])
    && (data.warnings == null || Array.isArray(data.warnings))
    && (data.by_scope == null || Array.isArray(data.by_scope) && data.by_scope.every(scope =>
      validScope(scope) && typeof scope.selectable === 'boolean' && count(scope.available_metric_count)
      && SCOPE_KEYS.every(key => nonempty(scope.selection_filters[key]))
      && Object.keys(scope.selection_filters).length === SCOPE_KEYS.length))
}

/** El PDF selecciona el primer ámbito disponible tras aplicar los filtros de muestra. */
export default function ProfileAnalysis({ name, legacy, mode = 'overview', onCombat, onVideos }: ProfileProps) {
  const { t } = useI18n()
  const [params, setParams] = useSearchParams()
  const specific = fields(SPECIFIC_FILTER_KEYS, params)
  const dimensions = fields(SCOPE_KEYS, params)
  const modeParam = params.get('analysis_scope') || 'auto'
  const hasDimensions = Object.keys(dimensions).length > 0
  const explicit = hasDimensions && SCOPE_KEYS.every(key => dimensions[key])
  const invalidQuery = !['auto', 'all'].includes(modeParam) || (hasDimensions && (!explicit || modeParam === 'all'))
  const choice = modeParam === 'all' ? 'all' : explicit ? scopeIdentity(dimensions) : null
  const catalog = useSWR<Profile>(nonempty(name) ? urls.analysis(name, specific) : null)
  const base = matches(catalog.data, name, specific) ? catalog.data : null
  const scopes = base?.by_scope ?? []
  const selected = explicit
    ? scopes.find(scope => scopeIdentity(scope.selection_filters) === choice) ?? null
    : preferredScope(scopes, choice)
  const requested = selected ? scopeFilters(specific, selected) : specific
  const request = useSWR<Profile>(selected?.selectable && !invalidQuery ? urls.analysis(name, requested) : null)
  const active = selected ? request : catalog
  const data = matches(active.data, name, requested) ? active.data : null
  const invalidScope = explicit && base && (!selected || !selected.selectable)
  const mismatch = selected && data?.metric_scope && SCOPE_KEYS.some(key =>
    data.metric_scope?.[key] != null && data.metric_scope[key] !== requested[key])
  const canMeasure = choice !== 'all' && (!!selected || !scopes.length && !data?.warnings?.some(w => w?.code === 'mixed_scopes'))
  const problem = catalog.error || active.error || (!catalog.loading && !active.loading && (!data || !base || mismatch)
    ? t('Analysis contract or sample mismatch', 'El contrato o la muestra del análisis no coinciden', 'Contratto o campione di analisi non corrispondente')
    : null)
  const [showFilters, setShowFilters] = useState(() => Object.keys(specific).length > 0)
  const filtersId = useId()
  const sampleKey = urls.analysis(name, requested) + modeParam

  function change(next: URLSearchParams) {
    if (next.toString() !== params.toString()) setParams(next, { replace: true })
  }

  function reset() {
    const next = new URLSearchParams(params)
    for (const key of analysisKeys) next.delete(key)
    next.delete('analysis_scope')
    change(next)
  }

  function setScope(value: string) {
    const next = new URLSearchParams(params)
    for (const key of SCOPE_KEYS) next.delete(key)
    next.delete('analysis_scope')
    if (value === 'all') next.set('analysis_scope', 'all')
    const scope = scopes.find(item => scopeIdentity(item.selection_filters) === value)
    if (scope?.selectable) for (const key of SCOPE_KEYS) next.set(key, scope.selection_filters[key])
    change(next)
  }

  function setSample(key: SpecificFilterKey, value: string) {
    const next = new URLSearchParams(params)
    if (value) next.set(key, value)
    else next.delete(key)
    for (const dimension of SCOPE_KEYS) next.delete(dimension)
    if (modeParam !== 'all') next.delete('analysis_scope')
    change(next)
  }

  const all = t('All scopes · counts only', 'Todos los ámbitos · sólo recuentos', 'Tutti gli ambiti · solo conteggi')
  const resetButton = <button type="button" className="btn-quiet text-xs" onClick={reset}>
    <FilterX size={16} aria-hidden="true" />{t('Clear filters', 'Borrar filtros', 'Cancella filtri')}
  </button>
  return <div className="profile-dashboard space-y-4" data-analysis-dashboard={mode}>
    <div className="profile-workspace-heading">
      <h2 className="text-xl font-semibold tracking-tight sm:text-2xl">
        {mode === 'coach' ? t('Coach workspace', 'Espacio de entrenamiento', 'Spazio del coach')
          : t('Sample overview', 'Resumen de la muestra', 'Sintesi del campione')}
      </h2>
      <button className="btn-ghost text-xs" type="button" onClick={onVideos}>
        <Film size={16} aria-hidden="true" />{t('Browse clips', 'Explorar clips', 'Sfoglia le clip')}
      </button>
    </div>
    <div className="profile-sample-bar">
      <details className="profile-scope-selector profile-disclosure" data-scope-selector>
        <summary>
          <Layers3 size={16} aria-hidden="true" />
          <span className="min-w-0 flex-1">
            <span className="profile-scope-eyebrow">
              {t('Analysis scope', 'Ámbito del análisis', 'Ambito dell’analisi')}
              {choice === null && selected && ` · ${t('Automatic', 'Automático', 'Automatico')}`}
            </span>
            <span className="block text-xs font-medium leading-relaxed" data-selected-scope-label>
              {selected ? scopeLabel(selected.selection_filters) : explicit ? scopeLabel(dimensions)
                : catalog.loading ? term('loading') : canMeasure && choice === null ? t('Available sample', 'Muestra disponible', 'Campione disponibile') : all}
            </span>
          </span>
          <Chevron />
        </summary>
        <div className="profile-scope-body space-y-2">
          <SelectField label={t('Select scope', 'Elegir ámbito', 'Seleziona ambito')}
            value={choice ?? 'auto'} onChange={setScope} disabled={catalog.loading}>
            <option value="auto">{t('First available scope', 'Primer ámbito disponible', 'Primo ambito disponibile')}</option>
            <option value="all">{all}</option>
            {explicit && !selected && choice !== 'all' && <option disabled value={scopeIdentity(dimensions)}>{scopeLabel(dimensions)}</option>}
            {scopes.map(scope => {
              const key = scopeIdentity(scope.selection_filters)
              return <option key={key} value={key} disabled={!scope.selectable}>
                {scopeLabel(scope.selection_filters)} · {countLabel(scope.processed_clips)} / {countLabel(scope.registered_clips)}
                {!scope.selectable && ` · ${term('unavailable')}`}
              </option>
            })}
          </SelectField>
          <p className="muted text-xs">{t('Processed / registered clips in each scope.', 'Clips procesados / registrados en cada ámbito.', 'Clip elaborate / registrate in ogni ambito.')}</p>
        </div>
      </details>
      <button type="button" className="btn-ghost profile-filter-trigger text-xs" aria-controls={filtersId}
        aria-expanded={showFilters} onClick={() => setShowFilters(!showFilters)}>
        <SlidersHorizontal size={16} aria-hidden="true" />
        <span>{t('Filters', 'Filtros', 'Filtri')}</span>
        {!!Object.keys(specific).length && <span className="profile-filter-count">{Object.keys(specific).length}</span>}
      </button>
    </div>
    <div id={filtersId} className="profile-refine-panel" hidden={!showFilters}>
      <SampleFields data={base} filters={specific} onChange={setSample} />
      {resetButton}
    </div>
    <div data-selected-sample aria-busy={active.loading}>
      {invalidQuery || invalidScope ? <div className="profile-evidence-alert" role="alert">
        <span>{t('This scope is unavailable. Select another scope or clear the filters.', 'Ámbito no disponible. Elige otro o borra los filtros.', 'Ambito non disponibile. Selezionane un altro o cancella i filtri.')}</span>
        {!showFilters && resetButton}
      </div> : problem ? <ErrorBox error={problem} onRetry={!nonempty(name) ? undefined : catalog.error ? catalog.reload : active.reload} />
        : !data || !base ? <SkeletonCard lines={6} />
        : <Sample key={sampleKey} data={data} canMeasure={canMeasure} onCombat={onCombat} />}
    </div>
    {base && <ArchiveContext name={name} legacy={legacy} />}
    {mode === 'coach' && nonempty(name) && <>
      <FencingOrientationGuide />
      <section className="space-y-3">
        <h2 className="text-lg font-semibold">{t('Coach · full archive', 'Entrenador · archivo completo', 'Coach · archivio completo')}</h2>
        <p className="muted text-xs">{t('This comparison uses the whole archive. The sample filters above apply to the PDF.', 'Esta comparación usa todo el archivo. Los filtros de muestra superiores se aplican al PDF.', 'Il confronto usa tutto l’archivio. I filtri del campione in alto si applicano al PDF.')}</p>
        <Suspense fallback={<SkeletonCard />}><CoachPanel name={name} onVideos={onVideos} showHeading={false} /></Suspense>
      </section>
    </>}
  </div>
}

function Chevron() {
  return <ChevronDown className="profile-chevron ml-auto h-4 w-4 shrink-0" aria-hidden="true" />
}

interface FieldProps {
  data: Profile | null
  filters: AnalysisFilters
  onChange: (key: SpecificFilterKey, value: string) => void
}

function SampleFields({ data, filters, onChange }: FieldProps) {
  const { t } = useI18n()
  const labels = {
    tournament_id: t('Tournament', 'Torneo', 'Torneo'),
    opponent: t('Opponent', 'Rival', 'Avversario'),
    bout_id: t('Bout', 'Asalto', 'Assalto'),
  }
  return <div className="grid gap-3 sm:grid-cols-3">
    {SPECIFIC_FILTER_KEYS.map(key => {
      const current = filters[key] || ''
      const supplied = data?.filter_options?.[key]
      const options = Array.isArray(supplied) ? supplied : data?.bouts.map(bout => key === 'bout_id' ? bout.id : bout[key]) ?? []
      const available = new Set(options.filter(nonempty))
      if (current) available.add(current)
      return <SelectField key={key} label={labels[key]} value={current} onChange={value => onChange(key, value)}>
        <option value="">{t('All', 'Todos', 'Tutti')}</option>
        {[...available].map(value => <option value={value} key={value}>{value}</option>)}
      </SelectField>
    })}
  </div>
}

function Coverage({ data }: { data: Profile }) {
  const { t } = useI18n()
  const coverage = data.coverage
  return <dl className="profile-archive-counts">
    <div className="arena-stat"><dt>{t('Registered clips', 'Clips registrados', 'Clip registrate')}</dt><dd>{countLabel(coverage.registered_clips)}</dd></div>
    <div className="arena-stat"><dt>{t('Processed clips', 'Clips procesados', 'Clip elaborate')}</dt><dd>{countLabel(coverage.processed_clips)}</dd></div>
    <div className="arena-stat"><dt>{t('Linked bouts', 'Asaltos vinculados', 'Assalti collegati')}</dt><dd>{countLabel(coverage.bout_groups)}</dd></div>
    <div className="arena-stat"><dt>{t('Complete bouts', 'Asaltos completos', 'Assalti completi')}</dt><dd>{countLabel(coverage.complete_bouts)}</dd></div>
  </dl>
}

function ArchiveContext({ name, legacy }: Pick<ProfileProps, 'name' | 'legacy'>) {
  const { t } = useI18n()
  const [open, setOpen] = useState(false)
  const archive = useSWR<Profile>(open ? urls.analysis(name) : null)
  const summary = legacy?.name === name ? legacy.clips_summary : null
  return <details className="source-details profile-disclosure" onToggle={event => setOpen(event.currentTarget.open)} data-global-coverage>
    <summary>{t('Full archive coverage', 'Cobertura de todo el archivo', 'Copertura dell’intero archivio')}<Chevron /></summary>
    {open && <div className="space-y-3 px-4 pb-4">
      {archive.loading ? <SkeletonCard /> : matches(archive.data, name, {}) && !archive.error
        ? <Coverage data={archive.data} /> : <ErrorBox error={archive.error || 'Analysis contract'} onRetry={archive.reload} />}
      {summary && <p className="muted text-xs">
        {t('Tournaments', 'Torneos', 'Tornei')} · {countLabel(summary.n_tournaments)}
        {' · '}{t('Opponents', 'Rivales', 'Avversari')} · {countLabel(summary.n_opponents)}
      </p>}
    </div>}
  </details>
}

function SourceNotes({ warnings, children }: { warnings?: AnalysisWarning[]; children?: ReactNode }) {
  const { t, text } = useI18n()
  const list = Array.isArray(warnings) ? warnings.filter(w => w && nonempty(w.code)) : []
  if (!list.length && !children) return null
  return <details className="source-details profile-sources profile-disclosure">
    <summary>
      {t('Sources & limitations', 'Fuentes y limitaciones', 'Fonti e limiti')}
      {!!list.length && <span className="profile-warning-count">{countLabel(list.length)}</span>}
      <Chevron />
    </summary>
    <div className="space-y-3 px-4 pb-4 text-xs leading-relaxed">
      {!!list.length && <ul className="profile-source-notes">
        {list.map((warning, index) => <li key={index} data-warning-code={warning.code}>{text(warning.message, warning.code)}</li>)}
      </ul>}
      {children}
    </div>
  </details>
}

interface SampleProps {
  data: Profile
  canMeasure: boolean
  onCombat: ProfileProps['onCombat']
}

function Sample({ data, canMeasure, onCombat }: SampleProps) {
  const { t, text, date } = useI18n()
  const { outcomes, provenance, coverage } = data
  const warnings = Array.isArray(data.warnings) ? data.warnings : []
  const groups = data.metric_groups.filter(group => group.metrics.length > 0)
  const scopeWarning = warnings.find(note => note?.code === 'small_sample')
  const withheld = warnings.filter(note => /quarantin|withheld|pose_review/.test(note?.code))
  const source = nonempty(provenance?.source_url) ? safeLink(provenance.source_url) : null
  const showMeasures = canMeasure && coverage.registered_clips !== 0
  return <div className="space-y-4">
    <section className="arena-panel space-y-4 p-4">
      <Coverage data={data} />
      <div className="profile-results">
        <dl>
          <div><dt>{t('Bouts won', 'Asaltos ganados', 'Assalti vinti')}</dt><dd>{countLabel(outcomes.won)}</dd></div>
          <div><dt>{t('Bouts lost', 'Asaltos perdidos', 'Assalti persi')}</dt><dd>{countLabel(outcomes.lost)}</dd></div>
          <div><dt>{t('Unknown outcome', 'Resultado desconocido', 'Esito sconosciuto')}</dt><dd>{countLabel(outcomes.unknown)}</dd></div>
        </dl>
        {canMeasure && <div>
          <span>{t('Score changes for / against', 'Cambios de marcador a favor / en contra', 'Variazioni del punteggio a favore / contro')}</span>
          <strong>{countLabel(outcomes.touches_for)} / {countLabel(outcomes.touches_against)}</strong>
        </div>}
      </div>
      <p className="muted text-xs leading-relaxed" role="status">
        {t('Known bout outcomes', 'Resultados de asalto conocidos', 'Esiti degli assalti noti')} · {countLabel(outcomes.known)}.{' '}
        {t('The videos cover selected fragments.', 'Los vídeos cubren fragmentos seleccionados.', 'I video coprono frammenti selezionati.')}
        {!canMeasure && ' ' + t('Counts only. Choose a single scope to inspect measurements.', 'Sólo recuentos. Elige un ámbito para examinar las medidas.', 'Solo conteggi. Scegli un ambito per esaminare le misure.')}
      </p>
    </section>
    {coverage.registered_clips === 0 && <Empty>{t('No clips match these filters.', 'Ningún clip coincide con estos filtros.', 'Nessuna clip corrisponde a questi filtri.')}</Empty>}
    {showMeasures && [...withheld, scopeWarning].map((note, index) => note &&
      <div key={index} className="profile-evidence-alert" data-warning-code={note.code}>
        <TriangleAlert size={16} className="shrink-0" aria-hidden="true" />
        <span>{text(note.message, note.code)}</span>
      </div>)}
    {showMeasures && (groups.length ? <Measures groups={groups} /> : <Empty>
      {t('Measurements are unavailable for this sample.', 'No hay medidas disponibles para esta muestra.', 'Misure non disponibili per questo campione.')}
    </Empty>)}
    <div className="profile-overview-grid">
      {!!data.actions.length && coverage.registered_clips !== 0 && <Actions actions={data.actions} />}
      {showMeasures && <Stature estimate={data.stature} reference={data.reference_height ?? provenance?.reference_height} />}
    </div>
    {!!data.bouts.length && <BoutExplorer name={data.name} bouts={data.bouts} onCombat={onCombat} />}
    <SourceNotes warnings={warnings}>
      <dl className="metadata-grid">
        <div><dt>{t('Source', 'Fuente', 'Fonte')}</dt><dd>{nonempty(provenance?.kind) ? term(provenance.kind) : term('not_supplied')}</dd></div>
        <div><dt>{t('Period', 'Periodo', 'Periodo')}</dt><dd>{text(data.time_range ?? provenance?.time_range, term('not_supplied'))}</dd></div>
        {provenance?.method && <div><dt>{t('Method', 'Método', 'Metodo')}</dt><dd>{text(provenance.method)}</dd></div>}
        {nonempty(provenance?.generated_at) && <div><dt>{t('Generated', 'Generado', 'Generato')}</dt><dd>{date(provenance.generated_at)}</dd></div>}
        {provenance?.anchor_semantics?.description && <div><dt>{t('Time origin', 'Origen temporal', 'Origine temporale')}</dt><dd>{text(provenance.anchor_semantics.description)}</dd></div>}
      </dl>
      {source && <a className="btn-quiet" href={source} target="_blank" rel="noopener noreferrer">
        {t('Original source', 'Fuente original', 'Fonte originale')}
      </a>}
    </SourceNotes>
  </div>
}

function Actions({ actions }: { actions: Profile['actions'] }) {
  const { t, text } = useI18n()
  const labels = [
    t('For', 'A favor', 'A favore'), t('Against', 'En contra', 'Contro'), t('Unknown', 'Desconocido', 'Sconosciuto'),
  ]
  return <ChartCard title={t('Estimated actions', 'Acciones estimadas', 'Azioni stimate')}
    description={t('Clip labels by touch outcome. Each row has its own sample.', 'Etiquetas de clips por resultado del tocado. Cada fila tiene su propia muestra.', 'Etichette delle clip per esito della stoccata. Ogni riga ha il suo campione.')}>
    {expanded => <div className="profile-action-plot" style={{ maxHeight: expanded ? 'none' : '24rem' }}
      tabIndex={expanded ? undefined : 0} role="region" aria-label={t('Action counts', 'Recuentos de acciones', 'Conteggi delle azioni')}>
      <ul className="profile-actions">
        {actions.map(action => {
          const values = [action.for_count, action.against_count, action.unknown_count]
          const total = action.n
          const consistent = count(total) && total > 0 && values.every(count) && values.reduce((a, b) => a + b, 0) === total
          return <li key={action.key}>
            <div className="flex flex-wrap justify-between gap-2">
              <strong>{text(action.label, action.key)}</strong><span className="muted">n = {countLabel(total)}</span>
            </div>
            {consistent && <div className="profile-action-stack" aria-hidden="true">
              {values.map((value, i) => <i key={i} style={{ width: `${value / total * 100}%` }} />)}
            </div>}
            <dl>{values.map((value, i) => <div key={i}><dt>{labels[i]}</dt><dd>{countLabel(value)}</dd></div>)}</dl>
          </li>
        })}
      </ul>
    </div>}
  </ChartCard>
}

type Metric = AnalysisMetric & { comparison_eligible?: boolean; registered_n?: number; aggregation?: string }

function available(metric: Metric) {
  return finite(metric.value) && count(metric.n) && metric.n > 0 && metric.status !== 'unavailable'
    && (metric.unit !== 'fraction' || metric.value >= 0 && metric.value <= 1)
}

function MetricValue({ metric, large = false }: { metric: Metric; large?: boolean }) {
  const { t } = useI18n()
  const estimate = [metric.status, metric.source, metric.value_kind].some(key => nonempty(key) && /estim|legacy/.test(key))
  return <span className={`profile-measure-value tabular-nums ${large ? 'profile-measure-value-large' : 'font-semibold'}`}>
    {available(metric) ? <>
      {estimate && <span className="profile-estimate-mark" aria-label={t('Estimated', 'Estimado', 'Stimato')}>≈</span>}
      {numberLabel(metric.value, 3)}{' '}
      <span className="profile-measure-unit">{nonempty(metric.unit) ? unitLabel(metric.unit) : term('not_supplied')}</span>
    </> : <span className="profile-value-unavailable">{term('unavailable')}</span>}
  </span>
}

function Measures({ groups }: { groups: Profile['metric_groups'] }) {
  const { t, text } = useI18n()
  const [dimension, setDimension] = useState('')
  const [key, setKey] = useState('')
  const group = groups.find(g => g.id === dimension) ?? groups.find(g => g.metrics.some(available)) ?? groups[0]
  const metric = group.metrics.find(m => m.key === key) ?? group.metrics.find(available) ?? group.metrics[0]
  function choose(id: string) {
    setDimension(id)
    setKey('')
  }
  return <ChartCard title={t('Movement measures', 'Medidas de movimiento', 'Misure di movimento')}
    description={t('Each value uses the clips evaluable for that measure. Estimates depend on the video and scale.', 'Cada valor usa los clips evaluables para esa medida. Las estimaciones dependen del vídeo y de la escala.', 'Ogni valore usa le clip valutabili per la misura. Le stime dipendono dal video e dalla scala.')}>
    {expanded => <div className="profile-movement-view is-wide">
      <div className="profile-dimensions" role="group" aria-label={t('Measurement dimensions', 'Dimensiones de las medidas', 'Dimensioni delle misure')}>
        {groups.map(item => <button key={item.id} type="button" data-dimension={item.id}
          aria-pressed={item === group} onClick={() => choose(item.id)}>
          <span>
            <span className="profile-dimension-label">{text(item.label, item.id)}</span>
            <span className="profile-dimension-count">{countLabel(item.metrics.filter(available).length)} / {countLabel(item.metrics.length)} {t('available', 'disponibles', 'disponibili')}</span>
          </span>
        </button>)}
      </div>
      <div className="profile-measure-pane profile-measure-layout">
        <div className="profile-measure-picker">
          <div className="profile-measure-select">
            <SelectField label={t('Inspect a measure', 'Examinar una medida', 'Esamina una misura')} value={metric.key} onChange={setKey}>
              {group.metrics.map(item => <option key={item.key} value={item.key}>{text(item.label, item.key)} · n = {countLabel(item.n)}</option>)}
            </SelectField>
          </div>
          <div className="profile-measure-list">
            {group.metrics.map(item => <button type="button" key={item.key} className="profile-measure-row"
              onClick={() => setKey(item.key)} aria-pressed={item === metric}>
              <span className="profile-measure-row-heading">
                <span>{text(item.label, item.key)}</span><span className="profile-measure-row-n">n = {countLabel(item.n)}</span>
              </span>
              <MetricValue metric={item} />
            </button>)}
          </div>
        </div>
        <div className="profile-measure-stage">
          <MetricDetail metric={metric} group={group.metrics} expanded={expanded} />
        </div>
      </div>
    </div>}
  </ChartCard>
}

function MetricDetail({ metric, group, expanded }: { metric: Metric; group: Metric[]; expanded: boolean }) {
  const { t, text } = useI18n()
  const comparable = available(metric) && nonempty(metric.unit) && metric.comparison_eligible !== false
    && finite(metric.reference_value) && count(metric.reference_n) && metric.reference_n > 0 && !!text(metric.reference_label).trim()
  const peers = group.filter(item => nonempty(metric.unit) && item.unit === metric.unit && available(item))
  const [low, high] = zeroBasedDomain([Math.min(...peers.map(item => item.value!)), Math.max(...peers.map(item => item.value!))])
  const span = high - low || 1
  return <div className="profile-metric-detail metric-detail" data-metric-detail={metric.key}>
    <h4 className="font-semibold">{text(metric.label, metric.key)}</h4>
    <div className="profile-measurement-readout">
      <MetricValue metric={metric} large />
      <div className="profile-sample-n">
        <span>{t('Evaluable clips', 'Clips evaluables', 'Clip valutabili')}</span>
        <strong>n = {countLabel(metric.n)}{count(metric.registered_n) && ` / ${countLabel(metric.registered_n)}`}</strong>
      </div>
    </div>
    {nonempty(metric.aggregation) && <p className="muted mb-2 text-xs">{term(metric.aggregation)}</p>}
    {metric.definition && <p className="text-sm leading-relaxed">{text(metric.definition)}</p>}
    {!available(metric) && <p className="profile-missing-note">{text(metric.reason, term('no_evaluable_measurement'))}</p>}
    {comparable ? <p className="profile-reference-caption" data-reference-available>
      {text(metric.reference_label)} · {numberLabel(metric.reference_value, 3)} {unitLabel(metric.unit)} · n = {countLabel(metric.reference_n)}
    </p> : <p className="profile-reference-unavailable" data-reference-unavailable>
      {t('No comparable reference sample.', 'Sin muestra de referencia comparable.', 'Nessun campione di riferimento comparabile.')}
    </p>}
    {peers.length > 1 && <figure className="profile-unit-chart" data-unit-chart={metric.unit}>
      <figcaption className="mb-2 text-xs font-medium">
        {t('Same unit, separate measures', 'Misma unidad, medidas distintas', 'Stessa unità, misure distinte')} · {unitLabel(metric.unit)}
      </figcaption>
      <ul className="profile-unit-plot" tabIndex={expanded ? undefined : 0} style={{ maxHeight: expanded ? 'none' : '17rem' }}>
        {peers.map(item => <li key={item.key} data-current={item === metric}>
          <span>{text(item.label, item.key)}</span>
          <span>{numberLabel(item.value, 3)} · n = {countLabel(item.n)}</span>
          <div aria-hidden="true">
            <i style={{ left: `${(Math.min(item.value!, 0) - low) / span * 100}%`, width: `${Math.abs(item.value!) / span * 100}%` }} />
            <b style={{ left: `${-low / span * 100}%` }} />
          </div>
        </li>)}
      </ul>
    </figure>}
    <ReadChart context={metric} />
  </div>
}

function Stature({ estimate, reference }: { estimate?: StatureEstimate | null; reference?: ReferenceHeight | null }) {
  const { t, text, number } = useI18n()
  const value = estimate?.schema === 'fencingly.stature.v1' ? estimate : null
  const ref = reference ?? value?.reference
  if (!value && !ref) return null
  const independent = value?.clip_coverage?.clips_height_free
  const usable = value && finite(value.value) && value.value > 0 && value.unit === 'm'
    && count(value.n) && value.n > 0 && !value.reason && value.status !== 'unavailable'
    && (independent == null || count(independent) && independent >= value.n)
  const bounds = value?.uncertainty?.assumption_sensitivity?.bounds
  const range = Array.isArray(bounds) ? intervalBounds([bounds[0], bounds[1]]) : null
  const coverage = value?.coverage
  const parts = [
    { label: t('Leg length', 'Longitud de pierna', 'Lunghezza della gamba'), measure: value?.leg_length_m },
    { label: t('Torso length', 'Longitud de torso', 'Lunghezza del tronco'), measure: value?.torso_length_m },
  ]
  return <section className="analysis-card arena-panel profile-chart" data-stature-estimate>
    <h3 className="text-base font-semibold">{t('Estimated stature', 'Estatura estimada', 'Statura stimata')}</h3>
    <div className="profile-measurement-readout">
      <span className="profile-measure-value profile-measure-value-large">
        {usable ? `≈ ${number(value.value, 3)} m` : <span className="profile-value-unavailable">{term('unavailable')}</span>}
      </span>
      <div className="profile-sample-n">
        <span>{t('Clips with an independent scale', 'Clips con escala independiente', 'Clip con scala indipendente')}</span>
        <strong>{countLabel(value?.n)} / {countLabel(value?.denominator)}
          {finite(coverage) && coverage >= 0 && coverage <= 1 && ` · ${percentLabel(coverage)}`}</strong>
      </div>
    </div>
    <p className="muted text-xs leading-relaxed">{usable
      ? t('The scale comes from piste geometry. This is an estimate from video.', 'La escala procede de la geometría de pista. Es una estimación a partir del vídeo.', 'La scala deriva dalla geometria della pedana. È una stima dal video.')
      : nonempty(value?.reason) ? term(value.reason)
        : t('An independent piste scale is required.', 'Se necesita una escala de pista independiente.', 'Serve una scala della pedana indipendente.')}</p>
    {usable && range && <p className="profile-reference-caption">
      {t('Sensitivity to assumptions', 'Sensibilidad a los supuestos', 'Sensibilità alle ipotesi')} · {number(range[0], 3)} – {number(range[1], 3)} m
    </p>}
    <details className="chart-method profile-disclosure">
      <summary>{t('How this height is estimated', 'Cómo se estima esta altura', 'Come viene stimata questa statura')}<Chevron /></summary>
      <dl className="metadata-grid">
        {value?.method && <div className="sm:col-span-2"><dt>{t('Method', 'Método', 'Metodo')}</dt><dd>{text(value.method)}</dd></div>}
        {parts.map(({ label, measure }) => measure && <div key={label}>
          <dt>{label}</dt>
          <dd>{finite(measure.value) && measure.value > 0 && measure.unit === 'm' && count(measure.n) && measure.n > 0
            ? `≈ ${number(measure.value, 3)} m` : term('unavailable')} · n = {countLabel(measure.n)}</dd>
        </div>)}
        {ref && finite(ref.height_m) && ref.height_m > 0 && <div className="sm:col-span-2" data-reference-height data-reference-role="calibration">
          <dt>{t('Calibration reference', 'Referencia de calibración', 'Riferimento di calibrazione')}</dt>
          <dd>{number(ref.height_m, 3)} m · {nonempty(ref.source_kind) && term(ref.source_kind)}{' '}
            {t('Used to document the scale. This value cannot replace an estimate from the video.', 'Documenta la escala. Este valor no sustituye una estimación del vídeo.', 'Documenta la scala. Questo valore non sostituisce una stima dal video.')}</dd>
        </div>}
        {nonempty(value?.reference_comparison?.status) && <div>
          <dt>{t('Reference check', 'Contraste con la referencia', 'Confronto con il riferimento')}</dt>
          <dd>{term(value.reference_comparison.status)}</dd>
        </div>}
        {nonempty(value?.circular_check?.reference_comparison?.status) && <div>
          <dt>{t('Calibration reuse', 'Reutilización de la calibración', 'Riutilizzo della calibrazione')}</dt>
          <dd>{term(value.circular_check.reference_comparison.status)}</dd>
        </div>}
      </dl>
    </details>
  </section>
}

interface BoutProps extends Pick<ProfileProps, 'name' | 'onCombat'> {
  bouts: AnalysisBout[]
}

function BoutExplorer({ name, bouts, onCombat }: BoutProps) {
  const { t } = useI18n()
  const [open, setOpen] = useState(false)
  const [id, setId] = useState('')
  const bout = bouts.find(item => item.id === id) ?? bouts[0]
  const allowed = nonempty(bout.id) && nonempty(bout.opponent) && (!('selectable' in bout) || bout.selectable === true)
  const request = useSWR<BoutAnalysis>(open && allowed ? urls.boutAnalysis(bout.id, name) : null)
  const detail = validBout(request.data, bout.id, name) && request.data.opponent === bout.opponent
    && request.data.clips.every(clip => nonempty(clip.clip_id)) ? request.data : null
  const outcome = bout.complete === true && bout.outcome_known === true && ['won', 'lost'].includes(bout.result ?? '')
    ? term(bout.result === 'won' ? 'win' : 'loss') : term('unknown')
  const dated = nonempty(bout.date) ? dateLabel(bout.date) : count(bout.year) ? String(bout.year) : ''
  const identity = [bout.opponent, bout.tournament_name, dated].filter(nonempty).join(' · ')
  return <details className="profile-bout-disclosure profile-disclosure" data-bout-explorer
    onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>
      <span className="text-sm font-semibold">{t('Review individual bouts', 'Revisar los asaltos', 'Esamina gli assalti')}</span>
      <span className="profile-filter-count">{countLabel(bouts.length)}</span><Chevron />
    </summary>
    {open && <div className="profile-bout-disclosure-body profile-bout-explorer space-y-4" data-bout-id={bout.id}>
      <SelectField label={t('Select a bout', 'Elige un asalto', 'Seleziona un assalto')} value={bout.id} onChange={setId}>
        {bouts.map(item => <option key={item.id} value={item.id}>
          {[item.opponent, item.tournament_name || item.tournament_id, item.id].filter(nonempty).join(' · ')}
        </option>)}
      </SelectField>
      {allowed ? <>
        <div className="profile-bout-identity bout-identity">
          <div className="min-w-0">
            <h3 className="font-semibold">{identity}</h3>
            <p className="muted mt-1 text-xs">{formatLabel(nonempty(bout.format) ? bout.format : null)} · {outcome}</p>
          </div>
          <button type="button" className="btn-ghost text-xs" onClick={() => onCombat(bout.opponent)}>
            {t('Compare opponents', 'Comparar rivales', 'Confronta avversari')}<ArrowRight size={16} aria-hidden="true" />
          </button>
        </div>
        <dl className="profile-score-strip">
          <div><dt>{t('Starting score', 'Marcador inicial', 'Punteggio iniziale')}</dt><dd>{scoreLabel(bout.start_for, bout.start_against)}</dd></div>
          <div><dt>{bout.complete === true ? t('Final score', 'Marcador final', 'Punteggio finale')
            : t('Last observed score', 'Último marcador observado', 'Ultimo punteggio osservato')}</dt><dd>{scoreLabel(bout.end_for, bout.end_against)}</dd></div>
          <div><dt>{t('Processed / registered clips', 'Clips procesados / registrados', 'Clip elaborate / registrate')}</dt>
            <dd>{countLabel(bout.processed_count)} / {countLabel(bout.clip_count)}</dd></div>
        </dl>
        {request.loading ? <SkeletonCard /> : request.error || !detail
          ? <ErrorBox error={request.error || 'Bout analysis contract'} onRetry={request.reload} />
          : <BoutEvents key={bout.id} data={detail} />}
      </> : <ErrorBox error="Bout identity contract" />}
    </div>}
  </details>
}

function BoutEvents({ data }: { data: BoutAnalysis }) {
  const { t, text } = useI18n()
  const points = [...data.score_points].sort((a, b) => a.index - b.index)
  const [position, setPosition] = useState(0)
  const [chosen, setChosen] = useState('')
  const [replay, setReplay] = useState(false)
  const point = points[Math.min(position, points.length - 1)]
  const clips = point ? data.clips.filter(clip => clip.index === point.index) : data.clips
  const clip = clips.find(item => item.clip_id === chosen) ?? clips[0]
  const gap = point && (point.kind === 'gap' || point.known !== true && !['start', 'observed_start'].includes(point.kind))
  const label = t('Observed event index', 'Índice de evento observado', 'Indice dell’evento osservato')
  const score = point ? scoreLabel(point.for, point.against) : '—'
  const selectPoint = (index: number) => {
    setPosition(index)
    setChosen('')
    setReplay(false)
  }
  return <div className="space-y-3">
    <p className="muted text-xs leading-relaxed">
      {t('Scores are shown for the selected fencer first. Events follow the observed order. Gaps have no inferred touches.', 'El marcador muestra primero al tirador seleccionado. Los eventos siguen el orden observado. Los huecos quedan sin completar.', 'Il punteggio mostra prima lo schermidore selezionato. Gli eventi seguono l’ordine osservato. Le lacune restano vuote.')}
    </p>
    {point && <div className="profile-event-log">
      <div className="profile-event-scrub">
        <button className="btn-ghost" type="button" disabled={position === 0} onClick={() => selectPoint(position - 1)}
          aria-label={t('Previous event', 'Evento anterior', 'Evento precedente')}>−</button>
        <input type="range" aria-label={label} min={0} max={points.length - 1} step={1} value={position}
          disabled={points.length < 2} aria-valuetext={`${point.index} · ${score}`} onChange={event => selectPoint(event.currentTarget.valueAsNumber)} />
        <button className="btn-ghost" type="button" disabled={position >= points.length - 1} onClick={() => selectPoint(position + 1)}
          aria-label={t('Next event', 'Evento siguiente', 'Evento successivo')}>+</button>
      </div>
      <div className="profile-event-inspector event-inspector" role="status">
        <span className="text-xs">{label} · {countLabel(point.index)}</span>
        <strong className="text-xl tabular-nums">{score}</strong>
        <span className="text-xs">{gap ? term('gap') : point.kind === 'start' || point.kind === 'observed_start'
          ? t('Starting point', 'Punto inicial', 'Punto iniziale') : nonempty(point.kind) && term(point.kind)}</span>
      </div>
    </div>}
    {clip ? <>
      <div className="profile-clip-readout">
        <SelectField label={t('Linked clip', 'Clip vinculado', 'Clip collegata')} value={clip.clip_id} onChange={setChosen}>
          {clips.map(item => <option key={item.clip_id} value={item.clip_id}>{item.clip_id}</option>)}
        </SelectField>
        <button className="btn-ghost text-xs" type="button" aria-expanded={replay} onClick={() => setReplay(!replay)}>
          <Film size={16} aria-hidden="true" />
          {replay ? t('Close replay', 'Cerrar reproducción', 'Chiudi riproduzione') : t('Open replay', 'Abrir reproducción', 'Apri riproduzione')}
        </button>
      </div>
      {!!data.series.length && <dl className="metadata-grid">
        {data.series.map(series => {
          const sample = series.points.find(item => item.index === clip.index && item.clip_id === clip.clip_id)
          return <div key={series.key}>
            <dt>{text(series.label, series.key)}</dt>
            <dd>{finite(sample?.value) && sample.n !== 0 && nonempty(series.unit)
              ? `≈ ${numberLabel(sample.value, 3)} ${unitLabel(series.unit)}` : term('unavailable')} · n = {countLabel(sample?.n)}</dd>
          </div>
        })}
      </dl>}
      {replay && <Suspense fallback={<SkeletonCard />}>
        <MotionReplay key={clip.clip_id} clipId={clip.clip_id} videoUrl={nonempty(clip.video_url) ? safeLink(clip.video_url) : null} />
      </Suspense>}
    </> : <Empty>{t('No clip linked to this event.', 'Sin clip asociado a este evento.', 'Nessuna clip associata a questo evento.')}</Empty>}
    <SourceNotes warnings={data.warnings} />
  </div>
}
