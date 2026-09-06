/* Vista de entrenador. Contrato: `GET /api/fencers/{name}/coach` (coach_panel.coach_summary).
   Orden de lectura: qué se sale de la referencia -> dónde cae dentro de ella -> una medida en detalle -> situaciones ->
   cómo le tocan -> fuentes. Nada de esto es una capacidad certificada: son posiciones descriptivas dentro de una muestra. */
import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react'
import { Activity, ArrowUpRight, ChevronDown, Footprints, Hand, Info, Layers3, MoveHorizontal, ShieldAlert, Swords, Timer } from 'lucide-react'
import { urls } from '../../lib/api'
import { useSWR } from '../../lib/swr'
import { useI18n, numberLabel, percentLabel } from '../../lib/i18n'
import { countLabel } from '../../lib/evidence'
import { Bar, Empty, ErrorBox, Skeleton } from '../ui'
import { SelectField } from '../analysis/AnalysisUI'
import { MetricRow, PercentilePlot, PercentileScale, SituationChart, Sparkline, YearChart } from './CoachCharts'
import {
  directionWord, driftDelta, driftPoints, evidenceCategoryLabel, evidenceKindLabel, finite, metricLabel, metricsByTheme, metricUnitLabel,
  metricValueLabel, percentileLabel, placed, rankedMetrics, situationLabel, themeBlurb, themeLabel, yearLabel,
  type CoachMetricPlus, type CoachResultRow, type CoachSummaryPlus, type DriftPoint,
} from './coach-model'
import './CoachPanel.css'

export interface CoachPanelProps {
  /** Nombre resuelto del tirador, tal como lo espera `/api/fencers/{name}/coach`. */
  name: string
  /** Enlace opcional al explorador de vídeos del archivo. */
  onVideos?: () => void
  /** Ponlo a false si el contenedor ya pinta su propio encabezado de la pestaña Coach. */
  showHeading?: boolean
  className?: string
}

const THEME_ICONS: Record<string, typeof Activity> = { footwork: Footprints, blade: Hand, distance: MoveHorizontal, tempo: Timer, attack: Swords, other: Activity }
const ALL = '__all__'
const SITUATION_HEAD = 8
const SITUATION_MIN_CLIPS = 8

export default function CoachPanel({ name, onVideos, showHeading = true, className = '' }: CoachPanelProps) {
  const { t, locale } = useI18n()
  const request = useSWR<{ name: string; available: boolean; summary: CoachSummaryPlus | null; min_clips: number; reason?: string; error?: string }>(urls.coach(name))
  const summary = request.data?.available ? request.data.summary : null
  const metrics = useMemo(() => (summary?.metrics ?? []).filter(metric => metric.key), [summary])
  const themes = useMemo(() => metricsByTheme(metrics), [metrics])
  const [theme, setTheme] = useState<string>(ALL)
  const tabsId = useId()
  const [chosen, setChosen] = useState<string>('')

  const visible = useMemo(() => theme === ALL ? rankedMetrics(metrics) : themes.find(group => group.theme === theme)?.metrics ?? [], [theme, themes, metrics])
  const selected = visible.find(metric => metric.key === chosen) ?? visible.find(placed) ?? visible[0] ?? null
  const changeTheme = useCallback((next: string) => { setTheme(next); setChosen('') }, [])

  if (request.loading && !request.data) return <div className="coach space-y-4" aria-busy="true" aria-label={t('Loading the coach view', 'Cargando la vista de entrenador', 'Caricamento della vista del coach')}><Skeleton className="h-24" /><Skeleton className="h-64" /></div>
  if (request.error) return <div className={`coach ${className}`}><CoachHeading summary={null} show={showHeading} /><ErrorBox error={request.error} onRetry={request.reload} /></div>
  if (!summary) return <div className={`coach ${className}`}><CoachHeading summary={null} show={showHeading} /><Unavailable reason={request.data?.reason} error={request.data?.error} minClips={request.data?.min_clips} onVideos={onVideos} /></div>

  const comparison = summary.comparison
  const signature = summary.signature ?? []
  const heldBack = summary.signature_held_back ?? []
  const byKey = new Map(metrics.map(metric => [metric.key, metric]))
  // El encabezado sólo muestra situaciones con muestra suficiente: una diferencia grande sobre 4 clips no encabeza nada.
  const gap = (row: CoachResultRow) => finite(row.pop_rate) ? Math.abs(row.rate - row.pop_rate) : -1
  const scored = [...(summary.results ?? [])].filter(row => finite(row.rate) && (row.n_evaluable ?? row.n) > 0)
  const supported = scored.filter(row => (row.n_evaluable ?? row.n) >= SITUATION_MIN_CLIPS).sort((a, b) => gap(b) - gap(a))
  const thin = scored.filter(row => (row.n_evaluable ?? row.n) < SITUATION_MIN_CLIPS).sort((a, b) => (b.n_evaluable ?? b.n) - (a.n_evaluable ?? a.n))
  const situations = [...supported, ...thin]

  return (
    <div className={`coach ${className}`} data-coach-panel>
      <CoachHeading summary={summary} show={showHeading} />
      <Signature summary={summary} signature={signature} heldBack={heldBack} byKey={byKey} onInspect={key => { const metric = byKey.get(key); if (metric) { setTheme(metric.theme || ALL); setChosen(key) } }} />

      <section className="coach-block arena-panel" aria-labelledby="coach-distribution">
        <header className="coach-block-head">
          <div className="min-w-0">
            <p className="arena-kicker">{t('Position inside the reference', 'Posición dentro de la referencia', 'Posizione dentro il riferimento')}</p>
            <h3 id="coach-distribution" className="coach-block-title">{t('Every measure, ranked by how far it sits from the reference centre.', 'Cada medida, ordenada por lo lejos que cae del centro de la referencia.', 'Ogni misura, ordinata per quanto dista dal centro del riferimento.')}</h3>
          </div>
          <span className="profile-status coach-status"><Layers3 className="h-3.5 w-3.5" aria-hidden="true" />{countLabel(comparison?.n_comparable)} / {countLabel(comparison?.n_metrics)} {t('placed', 'situadas', 'collocate')}</span>
        </header>
        <ThemeTabs idPrefix={tabsId} themes={themes} active={theme} total={metrics.length} onChange={changeTheme} />
        <div role="tabpanel" id={`${tabsId}-panel`} aria-labelledby={`${tabsId}-${theme}`} tabIndex={0} className="coach-panel-body">
          {visible.length === 0 ? <Empty>{t('No measures in this theme.', 'No hay medidas en este tema.', 'Nessuna misura in questo tema.')}</Empty> : <>
            <div className="coach-picker"><SelectField label={t('Inspect a measure', 'Examinar una medida', 'Esamina una misura')} value={selected?.key ?? ''} onChange={setChosen}>
              {visible.map(metric => <option key={metric.key} value={metric.key}>{metricLabel(metric, locale)} · {percentileLabel(metric.pct)} · n = {countLabel(metric.n_evaluable ?? metric.n)}</option>)}
            </SelectField></div>
            <PercentileScale aligned />
            <ul className="coach-rows" role="list">
              {visible.map(metric => <MetricRow key={metric.key} metric={metric} label={metricLabel(metric, locale)} direction={directionWord(metric, locale)} selected={selected?.key === metric.key} onSelect={() => setChosen(metric.key)} />)}
            </ul>
            <NumbersTable metrics={visible} />
          </>}
        </div>
      </section>

      {selected && <MetricDetail metric={selected} summary={summary} onVideos={onVideos} />}
      {selected && <StyleDrift metric={selected} summary={summary} />}

      {situations.length > 0 && <section className="coach-block arena-panel" aria-labelledby="coach-situations">
        <header className="coach-block-head">
          <div className="min-w-0">
            <p className="arena-kicker">{t('Situations · labelled clips', 'Situaciones · clips etiquetados', 'Situazioni · clip etichettate')}</p>
            <h3 id="coach-situations" className="coach-block-title">{t('Which situations look different from the reference.', 'Qué situaciones se ven distintas de la referencia.', 'Quali situazioni appaiono diverse dal riferimento.')}</h3>
            <p className="muted coach-block-note">{t('Share of clips in that situation whose touch label is this fencer’s. It is not a probability of winning the phrase, and the situation itself is an estimated label.',
              'Cuota de clips en esa situación cuya etiqueta de tocado es de este tirador. No es una probabilidad de ganar la frase, y la propia situación es una etiqueta estimada.',
              'Quota di clip in quella situazione la cui etichetta di stoccata è di questo schermidore. Non è una probabilità di vincere la frase, e la situazione stessa è un’etichetta stimata.')}</p>
          </div>
        </header>
        <SituationChart rows={supported.slice(0, SITUATION_HEAD)} labelOf={row => situationLabel(row, locale)} />
        {situations.length > supported.slice(0, SITUATION_HEAD).length && <details className="source-details profile-disclosure coach-more">
          <summary><Info className="h-4 w-4 shrink-0" aria-hidden="true" /><span>{t('All situations', 'Todas las situaciones', 'Tutte le situazioni')} · {countLabel(situations.length)}</span><ChevronDown className="profile-chevron ml-auto h-4 w-4 shrink-0" aria-hidden="true" /></summary>
          <div className="px-3 pb-4 sm:px-4"><p className="muted coach-block-note mb-2">{t('Includes situations backed by fewer than', 'Incluye situaciones sostenidas por menos de', 'Include situazioni sostenute da meno di')} {countLabel(SITUATION_MIN_CLIPS)} {t('labelled clips, where a large gap is not yet a difference.', 'clips etiquetados, donde una diferencia grande todavía no es una diferencia.', 'clip etichettate, dove uno scarto ampio non è ancora una differenza.')}</p><SituationChart rows={situations.slice(supported.slice(0, SITUATION_HEAD).length)} labelOf={row => situationLabel(row, locale)} /></div>
        </details>}
      </section>}

      <HowTouched summary={summary} />
      <Sources summary={summary} />
    </div>
  )
}

/* ---- cabecera y estados ---------------------------------------------------------------------------------------- */
function CoachHeading({ summary, show = true }: { summary: CoachSummaryPlus | null; show?: boolean }) {
  const { t } = useI18n()
  if (!show) return null
  return (
    <div className="coach-heading">
      <div className="min-w-0">
        <p className="arena-kicker">{t('Coach workspace · against a reference population', 'Espacio de entrenamiento · frente a una población de referencia', 'Spazio del coach · rispetto a una popolazione di riferimento')}</p>
        <h2 className="coach-title">{t('What stands out, and how sure the sample is.', 'Qué se sale, y cuánto lo sostiene la muestra.', 'Che cosa spicca, e quanto lo sostiene il campione.')}</h2>
      </div>
      {summary && <span className="profile-status coach-status"><Activity className="h-3.5 w-3.5" aria-hidden="true" />{countLabel(summary.n_clips)} {t('unique clips', 'clips únicos', 'clip uniche')}</span>}
    </div>
  )
}

function Unavailable({ reason, error, minClips, onVideos }: { reason?: string; error?: string; minClips?: number; onVideos?: () => void }) {
  const { t } = useI18n()
  return (
    <div className="space-y-4">
      <Empty>
        <p className="font-medium">{t('No coach comparison for this fencer yet.', 'Todavía no hay comparación de entrenador para este tirador.', 'Non c’è ancora un confronto del coach per questo schermidore.')}</p>
        <p className="mt-2">{t('The comparison needs at least', 'La comparación necesita al menos', 'Il confronto richiede almeno')} {countLabel(minClips ?? 30)} {t('processed clips of this fencer. Nothing is estimated in their place.', 'clips procesados de este tirador. No se estima nada en su lugar.', 'clip elaborate di questo schermidore. Nulla viene stimato al loro posto.')}</p>
        {reason && <p className="muted mt-2 text-xs">{t('Reported reason', 'Motivo informado', 'Motivo indicato')}: {reason}</p>}
      </Empty>
      {error && <ErrorBox error={error} />}
      {onVideos && <button type="button" className="btn-ghost text-sm" onClick={onVideos}>{t('Explore archive videos', 'Explorar vídeos del archivo', 'Esplora i video dell’archivio')}<ArrowUpRight className="h-4 w-4" aria-hidden="true" /></button>}
    </div>
  )
}

/* ---- 1. lo que se sale ------------------------------------------------------------------------------------------ */
function Signature({ summary, signature, heldBack, byKey, onInspect }:
  { summary: CoachSummaryPlus; signature: NonNullable<CoachSummaryPlus['signature']>; heldBack: string[]; byKey: Map<string, CoachMetricPlus>; onInspect: (key: string) => void }) {
  const { t, locale } = useI18n()
  const minimum = summary.drift?.min_clips_own ?? 8
  const ownDrift = (key: string) => driftPoints(summary.by_year, year => ({ value: year.metrics[key]?.value, n: year.metrics[key]?.n }), minimum)
  const comparison = summary.comparison
  const population = summary.population
  const comparable = comparison?.n_comparable ?? 0
  return (
    <section className="coach-block coach-signature arena-panel" aria-labelledby="coach-signature">
      <header className="coach-block-head">
        <div className="min-w-0">
          <p className="arena-kicker">{t('Read this first', 'Léelo primero', 'Leggi prima questo')}</p>
          <h3 id="coach-signature" className="coach-block-title">{t('Where this fencer is unlike the reference.', 'En qué se sale este tirador de la referencia.', 'In che cosa questo schermidore si discosta dal riferimento.')}</h3>
        </div>
      </header>
      {comparable === 0 ? (
        <Empty>
          <p className="font-medium">{t('No measure can be placed against a reference.', 'Ninguna medida se puede situar frente a una referencia.', 'Nessuna misura può essere collocata rispetto a un riferimento.')}</p>
          <p className="mt-2">{summary.eligible === false
            ? t('This fencer has fewer unique clips than the comparison threshold, so the values below stay descriptive.', 'Este tirador tiene menos clips únicos que el umbral de comparación, así que los valores de abajo son sólo descriptivos.', 'Questo schermidore ha meno clip uniche della soglia di confronto, quindi i valori qui sotto restano descrittivi.')
            : t('There is no reference sample matching this weapon, gender, bout format and scope. A wider population is never used as a fallback.', 'No hay muestra de referencia que coincida en arma, género, formato de asalto y ámbito. Nunca se usa una población más amplia como sustituto.', 'Non esiste un campione di riferimento con la stessa arma, genere, formato di assalto e ambito. Non si usa mai una popolazione più ampia come ripiego.')}</p>
        </Empty>
      ) : <>
        <div className="coach-hero">
          <p className="coach-hero-figure">{numberLabel(signature.length, 0)}<span className="coach-hero-of"> / {numberLabel(comparable, 0)}</span></p>
          <p className="coach-hero-line">{t('measures sit clearly away from the reference centre and stay there when this fencer’s own clips are resampled.',
            'medidas caen claramente lejos del centro de la referencia y siguen ahí al remuestrear sus propios clips.',
            'misure cadono nettamente lontano dal centro del riferimento e restano lì ricampionando le sue stesse clip.')}</p>
          {population && <p className="muted coach-hero-reference">{t('Reference', 'Referencia', 'Riferimento')}: {countLabel(population.n_clips)} {t('clips', 'clips', 'clip')} · {countLabel(population.n_fencers)} {t('fencers', 'tiradores', 'schermidori')}</p>}
        </div>
        {signature.length === 0
          ? <Empty>{t('Every placed measure either sits near the reference centre or moves too much across this fencer’s own clips to be called unusual.', 'Toda medida situada cae cerca del centro de la referencia o se mueve demasiado entre sus propios clips como para llamarla inusual.', 'Ogni misura collocata sta vicino al centro del riferimento oppure varia troppo fra le sue clip per definirla inusuale.')}</Empty>
          : <ul className="coach-signature-grid" role="list">
            {signature.map(item => {
              const metric = byKey.get(item.key)
              if (!metric) return null
              const unit = metricUnitLabel(metric)
              const Icon = THEME_ICONS[item.theme] ?? Activity
              return (
                <li key={item.key}>
                  <button type="button" className="coach-card" onClick={() => onInspect(item.key)}>
                    <span className="coach-card-theme muted"><Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />{themeLabel(item.theme, locale)}</span>
                    <span className="coach-card-label">{metricLabel(metric, locale)}</span>
                    <span className="coach-card-value">{metric.estimated && finite(metric.value) && <span className="coach-row-tilde" aria-label={t('Estimated', 'Estimado', 'Stimato')}>~</span>}{metricValueLabel(metric, metric.value)}{unit && <span className="coach-card-unit muted"> {unit}</span>}</span>
                    <span className="coach-card-word">{directionWord(metric, locale) ?? t('away from the reference', 'lejos de la referencia', 'lontano dal riferimento')}</span>
                    <PercentilePlot metric={metric} height={20} />
                    <span className="coach-card-foot muted">{percentileLabel(metric.pct)}{Array.isArray(metric.pct_spread) && <> · {t('spread', 'recorrido', 'intervallo')} p{numberLabel(metric.pct_spread[0], 0)}–p{numberLabel(metric.pct_spread[1], 0)}</>} · n = {countLabel(item.n_evaluable)}</span>
                    <DriftChip metric={metric} points={ownDrift(item.key)} />
                  </button>
                </li>
              )
            })}
          </ul>}
        {heldBack.length > 0 && <p className="coach-held muted">
          <ShieldAlert className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{countLabel(heldBack.length)} {t('further measures land away from the centre but are not shown here: their position moves across this fencer’s own clips, or fewer than',
            'medidas más caen lejos del centro pero no se muestran aquí: su posición se mueve entre sus propios clips, o menos de',
            'altre misure cadono lontano dal centro ma non compaiono qui: la loro posizione varia fra le sue clip, oppure meno di')} {countLabel(summary.comparison?.signature_min_clips ?? 8)} {t('clips support them. They are still in the ranked list below.', 'clips las sostienen. Siguen en la lista ordenada de abajo.', 'clip le sostengono. Restano nell’elenco ordinato qui sotto.')}</span>
        </p>}
      </>}
    </section>
  )
}

/* ---- 2. temas y lista ------------------------------------------------------------------------------------------- */
function ThemeTabs({ idPrefix, themes, active, total, onChange }: { idPrefix: string; themes: { theme: string; metrics: CoachMetricPlus[]; placed: number }[]; active: string; total: number; onChange: (theme: string) => void }) {
  const { t, locale } = useI18n()
  const id = idPrefix
  const listRef = useRef<HTMLDivElement>(null)
  const tabs = [{ theme: ALL, label: t('All themes', 'Todos los temas', 'Tutti i temi'), count: total, Icon: Layers3 },
    ...themes.map(group => ({ theme: group.theme, label: themeLabel(group.theme, locale), count: group.metrics.length, Icon: THEME_ICONS[group.theme] ?? Activity }))]
  const move = (index: number, key: string) => {
    let next = index
    if (key === 'ArrowRight') next = (index + 1) % tabs.length
    else if (key === 'ArrowLeft') next = (index + tabs.length - 1) % tabs.length
    else if (key === 'Home') next = 0
    else if (key === 'End') next = tabs.length - 1
    else return false
    onChange(tabs[next].theme)
    listRef.current?.querySelector<HTMLButtonElement>(`#${CSS.escape(`${id}-${tabs[next].theme}`)}`)?.focus({ preventScroll: true })
    return true
  }
  const blurb = active === ALL ? null : themeBlurb(active, locale)
  return <>
    <div ref={listRef} className="coach-tabs" role="tablist" aria-label={t('Coaching themes', 'Temas de entrenamiento', 'Temi di allenamento')}>
      {tabs.map((tab, index) => (
        <button key={tab.theme} type="button" id={`${id}-${tab.theme}`} role="tab" data-coach-theme={tab.theme}
          aria-selected={tab.theme === active} aria-controls={`${id}-panel`} tabIndex={tab.theme === active ? 0 : -1} className="coach-tab"
          onClick={() => onChange(tab.theme)} onKeyDown={event => { if (move(index, event.key)) event.preventDefault() }}>
          <tab.Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span className="coach-tab-label">{tab.label}</span>
          <span className="coach-tab-count">{countLabel(tab.count)}</span>
        </button>
      ))}
    </div>
    {blurb && <p className="muted coach-tab-blurb">{blurb}</p>}
  </>
}

/** Cómo entra la escala métrica en cada medida: es lo que decide si una estatura calibrada la mejora o no la toca. */
function scaleLabel(metric: CoachMetricPlus, t: (en: string, es: string, it?: string) => string): string {
  if (metric.scale_kind === 'assumed_stature_metres') return `${t('assumed stature', 'estatura supuesta', 'statura presunta')} ±${percentLabel(metric.scale_relative, 0)}`
  if (metric.scale_kind === 'body_normalised') return t('body-normalised ratio', 'cociente normalizado por el cuerpo', 'rapporto normalizzato sul corpo')
  return t('scale-free', 'sin escala', 'senza scala')
}

function NumbersTable({ metrics }: { metrics: CoachMetricPlus[] }) {
  const { t, locale } = useI18n()
  return (
    <details className="source-details profile-disclosure coach-more">
      <summary><Info className="h-4 w-4 shrink-0" aria-hidden="true" /><span>{t('Show every number', 'Ver todos los números', 'Mostra tutti i numeri')}</span><ChevronDown className="profile-chevron ml-auto h-4 w-4 shrink-0" aria-hidden="true" /></summary>
      <div className="coach-table-scroll" tabIndex={0} role="region" aria-label={t('Coach measurements table', 'Tabla de medidas del entrenador', 'Tabella delle misure del coach')}>
        <table className="table-base coach-table">
          <thead><tr>
            <th scope="col">{t('Measure', 'Medida', 'Misura')}</th>
            <th scope="col" className="text-right">{t('Value', 'Valor', 'Valore')}</th>
            <th scope="col" className="text-right">{t('Reference centre', 'Centro de referencia', 'Centro di riferimento')}</th>
            <th scope="col" className="text-right">{t('Percentile', 'Percentil', 'Percentile')}</th>
            <th scope="col" className="text-right">{t('Resampling spread', 'Recorrido de remuestreo', 'Intervallo di ricampionamento')}</th>
            <th scope="col" className="text-right">{t('Clips', 'Clips', 'Clip')}</th>
            <th scope="col" className="text-right">{t('Reference size', 'Tamaño de la referencia', 'Dimensione del riferimento')}</th>
            <th scope="col">{t('Metric scale', 'Escala métrica', 'Scala metrica')}</th>
          </tr></thead>
          <tbody>
            {metrics.map(metric => (
              <tr key={metric.key}>
                <th scope="row" className="coach-table-name">{metricLabel(metric, locale)}<span className="muted"> · {metricUnitLabel(metric) || t('no unit', 'sin unidad', 'senza unità')}</span></th>
                <td className="text-right tabular-nums">{metricValueLabel(metric, metric.value)}</td>
                <td className="text-right tabular-nums">{metricValueLabel(metric, metric.reference_centre ?? metric.pop_median)}</td>
                <td className="text-right tabular-nums">{percentileLabel(metric.pct)}</td>
                <td className="text-right tabular-nums">{Array.isArray(metric.pct_spread) ? `p${numberLabel(metric.pct_spread[0], 0)}–p${numberLabel(metric.pct_spread[1], 0)}` : '—'}</td>
                <td className="text-right tabular-nums">{countLabel(metric.n_evaluable ?? metric.n)}</td>
                <td className="text-right tabular-nums">{countLabel(metric.n_reference)} {metric.pct_basis === 'reference_fencers' ? t('fencers', 'tiradores', 'schermidori') : t('clips', 'clips', 'clip')}</td>
                <td>{scaleLabel(metric, t)}{Array.isArray(metric.pct_scale_band) && <span className="muted"> · p{numberLabel(metric.pct_scale_band[0], 0)}–p{numberLabel(metric.pct_scale_band[1], 0)}</span>}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  )
}

/* ---- 3. una medida en detalle ------------------------------------------------------------------------------------ */
function MetricDetail({ metric, summary, onVideos }: { metric: CoachMetricPlus; summary: CoachSummaryPlus; onVideos?: () => void }) {
  const { t, locale } = useI18n()
  const headingRef = useRef<HTMLHeadingElement>(null)
  const unit = metricUnitLabel(metric)
  const byFencers = metric.pct_basis === 'reference_fencers'
  const comparison = summary.comparison
  useEffect(() => { headingRef.current?.setAttribute('data-metric', metric.key) }, [metric.key])
  const range = (pair?: [number, number] | null) => Array.isArray(pair) ? `${metricValueLabel(metric, pair[0])} – ${metricValueLabel(metric, pair[1])}${unit ? ` ${unit}` : ''}` : t('Not quantified', 'No cuantificada', 'Non quantificata')
  const fields: [string, string][] = [
    [t('What the percentile compares', 'Qué compara el percentil', 'Che cosa confronta il percentile'), byFencers
      ? `${t('This fencer’s rate against the rate of each reference fencer with enough clips of their own', 'La tasa de este tirador frente a la tasa de cada tirador de referencia con clips propios suficientes', 'Il tasso di questo schermidore rispetto al tasso di ogni schermidore di riferimento con abbastanza clip proprie')} (${countLabel(metric.n_reference)}). ${t('A rate cannot be ranked against individual 0/1 clips: that would only return the share of zeros.', 'Una tasa no se puede ordenar frente a clips 0/1 sueltos: eso sólo devolvería la proporción de ceros.', 'Un tasso non può essere ordinato rispetto a singole clip 0/1: restituirebbe solo la quota di zeri.')}`
      : `${t('This fencer’s typical clip against every compatible reference clip', 'El clip típico de este tirador frente a cada clip de referencia compatible', 'La clip tipica di questo schermidore rispetto a ogni clip di riferimento compatibile')} (${countLabel(metric.n_reference)}).`],
    [t('Reference centre', 'Centro de la referencia', 'Centro del riferimento'), `${metricValueLabel(metric, metric.reference_centre ?? metric.pop_median)}${unit ? ` ${unit}` : ''} · ${t('middle half', 'mitad central', 'metà centrale')} ${range(metric.reference_iqr)}`],
    [t('Between-clip spread of this fencer', 'Dispersión entre clips de este tirador', 'Dispersione fra clip di questo schermidore'), `${range(metric.own_iqr)} · ${t('p25–p75 of their own clips, dispersion of the sample and not a confidence interval', 'p25–p75 de sus propios clips, dispersión de la muestra y no un intervalo de confianza', 'p25–p75 delle sue clip, dispersione del campione e non un intervallo di confidenza')}`],
    [t('Resampling spread of the position', 'Recorrido de remuestreo de la posición', 'Intervallo di ricampionamento della posizione'), Array.isArray(metric.pct_spread)
      ? `p${numberLabel(metric.pct_spread[0], 0)} – p${numberLabel(metric.pct_spread[1], 0)} · ${t('central 80 % over 1 000 resamples of this fencer’s own clips. Clips of one fencer share camera, subject and opponent pool, so they are not independent draws and the real spread is wider. Not a calibrated confidence interval.',
        'el 80 % central sobre 1 000 remuestreos de sus propios clips. Los clips de un mismo tirador comparten cámara, sujeto y rivales, así que no son extracciones independientes y el recorrido real es más ancho. No es un intervalo de confianza calibrado.',
        'l’80 % centrale su 1 000 ricampionamenti delle sue clip. Le clip di uno stesso schermidore condividono camera, soggetto e avversari, quindi non sono estrazioni indipendenti e l’intervallo reale è più ampio. Non è un intervallo di confidenza calibrato.')}`
      : t('Not computed: too few evaluable clips.', 'No calculado: hay muy pocos clips evaluables.', 'Non calcolato: troppo poche clip valutabili.')],
    [t('Position of the average', 'Posición de la media', 'Posizione della media'), finite(metric.pct_of_mean)
      ? `p${numberLabel(metric.pct_of_mean, 0)} · ${t('where this fencer’s average falls among averages of the same number of reference clips. It saturates near 0 or 100 as soon as the samples differ at all, so it is a detection statistic, not a size of the difference.',
        'dónde cae su media entre medias del mismo número de clips de referencia. Se satura cerca de 0 o 100 en cuanto las muestras difieren algo, así que detecta la diferencia, no la mide.',
        'dove cade la sua media fra medie dello stesso numero di clip di riferimento. Si satura vicino a 0 o 100 appena i campioni differiscono, quindi rileva la differenza, non la misura.')}`
      : t('Not available', 'No disponible', 'Non disponibile')],
    [t('Descriptive contrast', 'Contraste descriptivo', 'Contrasto descrittivo'), finite(metric.p_value)
      ? `p = ${numberLabel(metric.p_value, 4)} · ${metric.p_value_kind === 'binomial_vs_reference_rate' ? t('binomial against the pooled reference rate', 'binomial frente a la tasa de referencia agregada', 'binomiale rispetto al tasso di riferimento aggregato') : t('two-sided Mann-Whitney rank test', 'contraste de rangos de Mann-Whitney bilateral', 'test dei ranghi di Mann-Whitney bilaterale')} · ${t('no correction across the', 'sin corrección sobre las', 'senza correzione sulle')} ${countLabel(comparison?.n_metrics)} ${t('measures compared, and clips of one fencer are not independent draws. It is not evidence of ability.', 'medidas comparadas, y los clips de un mismo tirador no son extracciones independientes. No es evidencia de capacidad.', 'misure confrontate, e le clip di uno stesso schermidore non sono estrazioni indipendenti. Non è prova di capacità.')}`
      : t('Not computed for this measure.', 'No calculado para esta medida.', 'Non calcolato per questa misura.')],
    [t('Metric scale', 'Escala métrica', 'Scala metrica'), metric.scale_kind === 'assumed_stature_metres'
      ? `${t('Metres come from a population-mean stature for this sex, not from this athlete. The per-athlete error is about', 'Los metros salen de una estatura media poblacional para este sexo, no de este atleta. El error por atleta es de aproximadamente', 'I metri derivano da una statura media di popolazione per questo sesso, non da questo atleta. L’errore per atleta è di circa')} ±${percentLabel(metric.scale_relative, 0)} (${summary.scale?.relative_uncertainty_basis ?? ''}). ${t('The bracket under the dot is how far the position moves under that error. A calibrated per-athlete stature would reduce it towards', 'El corchete bajo el punto es cuánto se mueve la posición con ese error. Una estatura calibrada por atleta lo reduciría hacia', 'La parentesi sotto il punto è quanto si sposta la posizione con quell’errore. Una statura calibrata per atleta lo ridurrebbe verso')} ±${percentLabel(summary.scale?.calibrated_target_relative ?? 0.017, 1)} — ${t('a target, not the current state.', 'un objetivo, no el estado actual.', 'un obiettivo, non lo stato attuale.')}`
      : metric.scale_kind === 'body_normalised'
        ? t('A ratio to a body segment measured in the same clip, so the metric scale cancels out. A better stature estimate does not change this number; only pose noise does.', 'Un cociente respecto a un segmento corporal medido en el mismo clip, así que la escala métrica se cancela. Una mejor estimación de estatura no cambia este número; sólo lo hace el ruido de pose.', 'Un rapporto rispetto a un segmento corporeo misurato nella stessa clip, quindi la scala metrica si annulla. Una stima migliore della statura non cambia questo numero; solo il rumore della posa.')
        : t('An angle, a time, a rate or a count: no metric scale enters it at all, so stature accuracy is irrelevant here. The detection thresholds behind it are still normalised, though.', 'Un ángulo, un tiempo, una tasa o un recuento: no entra ninguna escala métrica, así que la exactitud de la estatura es irrelevante aquí. Los umbrales de detección que hay detrás sí están normalizados.', 'Un angolo, un tempo, un tasso o un conteggio: non vi entra alcuna scala metrica, quindi l’accuratezza della statura è irrilevante. Le soglie di rilevamento sottostanti restano però normalizzate.')],
  ]
  return (
    <section className="coach-block analysis-card arena-panel" aria-labelledby="coach-detail" data-coach-metric={metric.key}>
      <header className="coach-block-head">
        <div className="min-w-0">
          <p className="arena-kicker">{themeLabel(metric.theme || 'other', locale)}</p>
          <h3 id="coach-detail" ref={headingRef} className="coach-block-title">{metricLabel(metric, locale)}</h3>
        </div>
        <span className="profile-status">{metric.estimated ? t('Estimated', 'Estimado', 'Stimato') : t('Measured', 'Medido', 'Misurato')}</span>
      </header>
      <div className="coach-readout" role="status" aria-atomic="true">
        <p className="coach-readout-value">{metric.estimated && finite(metric.value) && <span className="coach-row-tilde" aria-label={t('Estimated', 'Estimado', 'Stimato')}>~</span>}{metricValueLabel(metric, metric.value)}{unit && <span className="coach-readout-unit muted"> {unit}</span>}</p>
        <dl className="coach-readout-side">
          <div><dt>{t('Evaluable clips', 'Clips evaluables', 'Clip valutabili')}</dt><dd>{countLabel(metric.n_evaluable ?? metric.n)}</dd></div>
          <div><dt>{t('Position', 'Posición', 'Posizione')}</dt><dd>{percentileLabel(metric.pct)}</dd></div>
        </dl>
      </div>
      {finite(metric.pct)
        ? <div className="coach-detail-plot"><PercentileScale caption={byFencers
          ? t('Percentile among the reference fencers · each tick is one reference fencer', 'Percentil entre los tiradores de referencia · cada marca es un tirador', 'Percentile fra gli schermidori di riferimento · ogni tacca è uno schermidore')
          : t('Percentile among the compatible reference clips · shaded band = the middle half', 'Percentil entre los clips de referencia compatibles · banda sombreada = la mitad central', 'Percentile fra le clip di riferimento compatibili · banda ombreggiata = la metà centrale')} /><PercentilePlot metric={metric} height={30} /></div>
        : <p className="coach-missing">{t('This measure has no comparable reference, so no position is shown. A missing position is not an average one.', 'Esta medida no tiene referencia comparable, así que no se muestra posición. Una posición ausente no es una posición media.', 'Questa misura non ha un riferimento confrontabile, quindi non si mostra alcuna posizione. Una posizione assente non è una posizione media.')}</p>}
      <details className="chart-method profile-disclosure">
        <summary><Info className="h-4 w-4 shrink-0" aria-hidden="true" />{t('How this comparison is made', 'Cómo se hace esta comparación', 'Come viene fatto questo confronto')}<ChevronDown className="profile-chevron ml-auto h-4 w-4 shrink-0" aria-hidden="true" /></summary>
        <dl className="metadata-grid">{fields.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
      </details>
      {onVideos && <button type="button" className="btn-quiet !px-0 text-xs" onClick={onVideos}>{t('Review archive videos', 'Revisar vídeos del archivo', 'Rivedi i video in archivio')}<ArrowUpRight className="h-4 w-4" aria-hidden="true" /></button>}
    </section>
  )
}

/* ---- 3b. deriva de estilo --------------------------------------------------------------------------------------- */
/** Cambio a lo largo del archivo. Cada punto lleva su n, y al lado van los denominadores de instrumento: si el encuadre
    cambió tanto como la medida, lo que derivó fue el instrumento y no el tirador. Eso se muestra, no se esconde. */
function StyleDrift({ metric, summary }: { metric: CoachMetricPlus; summary: CoachSummaryPlus }) {
  const { t, locale } = useI18n()
  const drift = summary.drift
  const years = summary.by_year ?? []
  if (!drift || drift.year_source === 'unavailable' || years.length < 2) return null
  const own = driftPoints(years, year => ({ value: year.metrics[metric.key]?.value, n: year.metrics[metric.key]?.n }), drift.min_clips_own)
  const population = driftPoints(years, year => ({ value: year.metrics[metric.key]?.pop_value, n: year.metrics[metric.key]?.pop_n }), drift.min_clips_pop)
  const twin = metric.dimensionless_key ? driftPoints(years, year => ({ value: year.metrics[metric.key]?.twin_value, n: year.metrics[metric.key]?.twin_n }), drift.min_clips_own) : []
  const twinPopulation = metric.dimensionless_key ? driftPoints(years, year => ({ value: year.metrics[metric.key]?.twin_pop_value, n: year.metrics[metric.key]?.pop_n }), drift.min_clips_pop) : []
  const leg = driftPoints(years, year => ({ value: year.instrument.leg_length_image_fraction?.value, n: year.instrument.leg_length_image_fraction?.n }), drift.min_clips_own)
  const height = driftPoints(years, year => ({ value: year.instrument.nose_ankle_image_fraction?.value, n: year.instrument.nose_ankle_image_fraction?.n }), drift.min_clips_own)
  const geometry = driftPoints(years, year => ({ value: year.scale_geometry_share, n: year.n_scale_methods }), drift.min_clips_own)
  if (own.length < 2 && population.length < 2) return null
  const unit = metricUnitLabel(metric)
  const format = (value: number) => metricValueLabel(metric, value)
  const mine = t('This fencer', 'Este tirador', 'Questo schermidore')
  const reference = t('Reference population', 'Población de referencia', 'Popolazione di riferimento')
  const change = driftDelta(own)
  const populationChange = driftDelta(population)
  const twinChange = driftDelta(twin)
  return (
    <section className="coach-block arena-panel" aria-labelledby="coach-drift">
      <header className="coach-block-head">
        <div className="min-w-0">
          <p className="arena-kicker">{t('Change across the archive', 'Cambio a lo largo del archivo', 'Cambiamento lungo l’archivio')}</p>
          <h3 id="coach-drift" className="coach-block-title">{metricLabel(metric, locale)} · {t('year by year', 'año por año', 'anno per anno')}</h3>
          <p className="muted coach-block-note">{t('Measurement quality also changes between years: framing, camera and scale support are not the same in every season. The instrument charts are the control — read them before calling any of this a change of style.',
            'La calidad de medida también cambia entre años: el encuadre, la cámara y el soporte de escala no son los mismos cada temporada. Los gráficos de instrumento son el control: léelos antes de llamar a esto un cambio de estilo.',
            'Anche la qualità della misura cambia fra gli anni: inquadratura, camera e supporto di scala non sono gli stessi ogni stagione. I grafici dello strumento sono il controllo: leggili prima di chiamare tutto questo un cambio di stile.')}</p>
        </div>
      </header>
      <div className="coach-drift-grid">
        <YearChart title={`${metricLabel(metric, locale)}${unit ? ` · ${unit}` : ''}`} series={[
          { key: 'own', label: mine, tint: 'var(--coach-mark)', points: own },
          { key: 'pop', label: reference, tint: 'var(--coach-reference)', points: population },
        ]} format={format} ariaLabel={`${metricLabel(metric, locale)} ${t('by year', 'por año', 'per anno')}`}
          emptyLabel={t('Not enough years with a value for this measure.', 'No hay años suficientes con valor para esta medida.', 'Non ci sono abbastanza anni con un valore per questa misura.')} />
        {metric.dimensionless_key
          ? <YearChart title={`${t('Same measure without the assumed stature', 'La misma medida sin la estatura supuesta', 'La stessa misura senza la statura presunta')} · ${metric.dimensionless_unit}`} series={[
            { key: 'own', label: mine, tint: 'var(--coach-mark)', points: twin },
            { key: 'pop', label: reference, tint: 'var(--coach-reference)', points: twinPopulation },
          ]} format={value => numberLabel(value, 2)} ariaLabel={t('Dimensionless control by year', 'Control adimensional por año', 'Controllo adimensionale per anno')}
            emptyLabel={t('The dimensionless twin is not available for these years.', 'La pareja adimensional no está disponible en estos años.', 'La coppia adimensionale non è disponibile in questi anni.')} />
          : <div className="coach-drift-note"><Info className="h-4 w-4 shrink-0" aria-hidden="true" /><p>{metric.scale_kind === 'body_normalised'
            ? t('This measure is already a ratio to a body segment measured in the same clip, so it has no metre twin and a better stature cannot move it.', 'Esta medida ya es un cociente respecto a un segmento corporal medido en el mismo clip, así que no tiene pareja en metros y una estatura mejor no la mueve.', 'Questa misura è già un rapporto rispetto a un segmento corporeo misurato nella stessa clip, quindi non ha una coppia in metri e una statura migliore non la sposta.')
            : t('This measure is an angle, a time, a rate or a count: no metric scale enters it, so there is no dimensionless twin to compare against.', 'Esta medida es un ángulo, un tiempo, una tasa o un recuento: no entra ninguna escala métrica, así que no hay pareja adimensional con la que comparar.', 'Questa misura è un angolo, un tempo, un tasso o un conteggio: non vi entra alcuna scala metrica, quindi non c’è una coppia adimensionale da confrontare.')}</p></div>}
      </div>
      <div className="coach-drift-summary">
        {change
          ? <p>{mine}: <b>{format(change.from.value)} → {format(change.to.value)}</b> {unit && <span className="muted">{unit} </span>}<span className="muted">({yearLabel(change.from.year)} → {yearLabel(change.to.year)}, n = {countLabel(change.from.n)} → {countLabel(change.to.n)})</span></p>
          : <p className="muted">{t('Fewer than two years reach', 'Menos de dos años llegan a', 'Meno di due anni raggiungono')} {countLabel(drift.min_clips_own)} {t('clips, so no trajectory is claimed for this fencer.', 'clips, así que no se afirma ninguna trayectoria para este tirador.', 'clip, quindi non si afferma alcuna traiettoria per questo schermidore.')}</p>}
        {populationChange && <p className="muted">{reference}: {format(populationChange.from.value)} → {format(populationChange.to.value)} ({yearLabel(populationChange.from.year)} → {yearLabel(populationChange.to.year)})</p>}
        {twinChange && change && <p className="muted">{t('Dimensionless control', 'Control adimensional', 'Controllo adimensionale')}: {numberLabel(twinChange.from.value, 2)} → {numberLabel(twinChange.to.value, 2)} {metric.dimensionless_unit} · {Math.sign(twinChange.delta) === Math.sign(change.delta) && twinChange.delta !== 0
          ? t('moves the same way as the metre value, so the change is not only the scale.', 'se mueve en el mismo sentido que el valor en metros, así que el cambio no es sólo la escala.', 'si muove nello stesso verso del valore in metri, quindi il cambiamento non è solo la scala.')
          : t('does not move with the metre value: read the metre change as scale drift, not as technique.', 'no se mueve con el valor en metros: lee el cambio en metros como deriva de escala, no como técnica.', 'non si muove con il valore in metri: leggi il cambiamento in metri come deriva di scala, non come tecnica.')}</p>}
      </div>
      <details className="source-details profile-disclosure coach-more">
        <summary><Layers3 className="h-4 w-4 shrink-0" aria-hidden="true" /><span>{t('Instrument control & per-year denominators', 'Control de instrumento y denominadores por año', 'Controllo dello strumento e denominatori per anno')}</span><ChevronDown className="profile-chevron ml-auto h-4 w-4 shrink-0" aria-hidden="true" /></summary>
        <div className="px-3 pb-4 sm:px-4">
          <div className="coach-drift-grid">
            <YearChart title={t('Body segments as a fraction of image height', 'Segmentos del cuerpo como fracción de la altura de imagen', 'Segmenti del corpo come frazione dell’altezza dell’immagine')} series={[
              { key: 'leg', label: t('Leg length', 'Longitud de pierna', 'Lunghezza della gamba'), tint: 'var(--coach-mark)', points: leg },
              { key: 'height', label: t('Nose-to-ankle height', 'Altura nariz-tobillo', 'Altezza naso-caviglia'), tint: 'var(--coach-reference)', points: height },
            ]} format={value => numberLabel(value, 3)} height={130} ariaLabel={t('Scale denominators by year', 'Denominadores de escala por año', 'Denominatori di scala per anno')}
              emptyLabel={t('The scale denominators were not recorded for these clips.', 'Los denominadores de escala no se registraron en estos clips.', 'I denominatori di scala non sono stati registrati in queste clip.')} />
            <YearChart title={t('Share of clips with geometry-supported scale', 'Cuota de clips con escala apoyada en geometría', 'Quota di clip con scala sostenuta dalla geometria')} series={[
              { key: 'geometry', label: t('Geometry-supported scale', 'Escala apoyada en geometría', 'Scala sostenuta dalla geometria'), tint: 'var(--coach-mark)', points: geometry },
            ]} format={value => percentLabel(value, 0)} height={130} ariaLabel={t('Scale support by year', 'Soporte de escala por año', 'Supporto di scala per anno')}
              emptyLabel={t('No scale-method provenance was recorded for these clips.', 'No se registró la procedencia del método de escala en estos clips.', 'Non è stata registrata la provenienza del metodo di scala in queste clip.')} />
          </div>
          <div className="coach-table-scroll" tabIndex={0} role="region" aria-label={t('Per-year denominators', 'Denominadores por año', 'Denominatori per anno')}>
            <table className="table-base coach-table coach-table-years">
              <thead><tr>
                <th scope="col">{t('Year', 'Año', 'Anno')}</th>
                <th scope="col" className="text-right">{t('Own clips', 'Clips propios', 'Clip proprie')}</th>
                <th scope="col" className="text-right">{t('Reference clips', 'Clips de referencia', 'Clip di riferimento')}</th>
                <th scope="col" className="text-right">{t('Reference fencers', 'Tiradores de referencia', 'Schermidori di riferimento')}</th>
                <th scope="col" className="text-right">{t('Leg length in image', 'Pierna en la imagen', 'Gamba nell’immagine')}</th>
                <th scope="col" className="text-right">{t('Geometry-supported scale', 'Escala por geometría', 'Scala per geometria')}</th>
                <th scope="col" className="text-right">{t('Scale confidence', 'Confianza de la escala', 'Confidenza della scala')}</th>
              </tr></thead>
              <tbody>{years.map(year => <tr key={year.year}>
                <th scope="row">{yearLabel(year.year)}</th>
                <td className="text-right tabular-nums">{countLabel(year.n_clips)}</td>
                <td className="text-right tabular-nums">{countLabel(year.n_clips_pop)}</td>
                <td className="text-right tabular-nums">{countLabel(year.n_fencers_pop)}</td>
                <td className="text-right tabular-nums">{finite(year.instrument.leg_length_image_fraction?.value) ? numberLabel(year.instrument.leg_length_image_fraction!.value, 3) : '—'}</td>
                <td className="text-right tabular-nums">{finite(year.scale_geometry_share) ? `${percentLabel(year.scale_geometry_share, 0)} (${countLabel(year.n_scale_methods)})` : '—'}</td>
                <td className="text-right tabular-nums">{finite(year.scale_confidence) ? numberLabel(year.scale_confidence, 2) : '—'}</td>
              </tr>)}</tbody>
            </table>
          </div>
          <p className="muted coach-block-note">{t('Video resolution is not carried into the clip statistics, so the resolution mix per year cannot be shown here and is not guessed.', 'La resolución de vídeo no llega a las estadísticas por clip, así que la mezcla de resoluciones por año no se puede mostrar aquí y no se adivina.', 'La risoluzione video non arriva alle statistiche per clip, quindi il mix di risoluzioni per anno non può essere mostrato qui e non viene indovinato.')} {t('Year source', 'Origen del año', 'Origine dell’anno')}: {drift.year_source === 'declared_index_year' ? t('declared in the index', 'declarado en el índice', 'dichiarato nell’indice') : t('parsed from the tournament identifier', 'extraído del identificador del torneo', 'estratto dall’identificativo del torneo')}. {t('This is drift of the available archive: it does not separate a change in the fencer from a change in which tournaments, opponents and video quality each year happens to contain.', 'Esto es deriva del archivo disponible: no separa un cambio del tirador de un cambio en qué torneos, rivales y calidad de vídeo contiene cada año.', 'Questa è deriva dell’archivio disponibile: non separa un cambiamento dello schermidore da un cambiamento nei tornei, negli avversari e nella qualità video che ogni anno contiene.')}</p>
        </div>
      </details>
    </section>
  )
}

/** Micro-trayectoria en la tarjeta: sólo si hay tres años y dos de ellos con muestra suficiente. */
function DriftChip({ metric, points }: { metric: CoachMetricPlus; points: DriftPoint[] }) {
  const { t } = useI18n()
  const change = driftDelta(points)
  if (!change || points.length < 3) return null
  const label = `${metricValueLabel(metric, change.from.value)} → ${metricValueLabel(metric, change.to.value)} (${yearLabel(change.from.year)}–${yearLabel(change.to.year)})`
  return (
    <span className="coach-card-drift">
      <Sparkline points={points} label={`${t('Trajectory', 'Trayectoria', 'Traiettoria')}: ${label}`} />
      <span className="muted">{label}</span>
    </span>
  )
}

/* ---- 4. cómo le tocan -------------------------------------------------------------------------------------------- */
function HowTouched({ summary }: { summary: CoachSummaryPlus }) {
  const { t, locale } = useI18n()
  const how = summary.how_touched
  const items = (how?.items ?? []).filter(item => finite(item.share))
  if (!how || items.length === 0) return null
  const groups = new Map<string, typeof items>()
  items.forEach(item => { const bucket = groups.get(item.kind); if (bucket) bucket.push(item); else groups.set(item.kind, [item]) })
  return (
    <section className="coach-block arena-panel" aria-labelledby="coach-how">
      <header className="coach-block-head">
        <div className="min-w-0">
          <p className="arena-kicker">{t('Clips going the other way', 'Clips en contra', 'Clip a sfavore')}</p>
          <h3 id="coach-how" className="coach-block-title">{t('What is happening when the touch goes against them.', 'Qué pasa cuando el tocado va en contra.', 'Che cosa succede quando la stoccata va contro.')}</h3>
          <p className="muted coach-block-note">{countLabel(how.n_lost)} {t('clips labelled against this fencer. Each share has its own denominator: only clips where that measure was available.', 'clips etiquetados en contra de este tirador. Cada cuota tiene su denominador: sólo los clips donde esa medida estaba disponible.', 'clip etichettate contro questo schermidore. Ogni quota ha il proprio denominatore: solo le clip in cui quella misura era disponibile.')}</p>
        </div>
      </header>
      <div className="coach-how-grid">
        {[...groups].map(([kind, rows]) => (
          <div key={kind} className="coach-how-group">
            <h4 className="coach-how-kind">{evidenceKindLabel(kind, locale)}</h4>
            <ul role="list" className="coach-how-list">
              {rows.slice(0, 4).map(item => (
                <li key={`${kind}-${item.cat}`}>
                  <span className="coach-how-row"><span className="coach-how-cat">{evidenceCategoryLabel(item.cat, locale)}</span><span className="coach-how-share tabular-nums">{percentLabel(item.share, 0)} <span className="muted">({countLabel(item.n)}/{countLabel(item.n_evaluable)})</span></span></span>
                  <Bar value={item.share} max={1} />
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>
    </section>
  )
}

/* ---- 5. fuentes y límites ---------------------------------------------------------------------------------------- */
function Sources({ summary }: { summary: CoachSummaryPlus }) {
  const { t, text } = useI18n()
  const population = summary.population
  const notes: string[] = [
    t('These are observations of an available sample of clips, not a career, not a rating and not a prediction of the next bout.',
      'Son observaciones de una muestra de clips disponible: ni una carrera, ni una puntuación, ni una predicción del próximo asalto.',
      'Sono osservazioni di un campione di clip disponibile: non una carriera, non un punteggio, non una previsione del prossimo assalto.'),
    t('Actions and measures are heuristic estimates from 2D pose. Confidence here is heuristic support, never a calibrated probability.',
      'Las acciones y las medidas son estimaciones heurísticas a partir de pose 2D. La confianza aquí es soporte heurístico, nunca una probabilidad calibrada.',
      'Azioni e misure sono stime euristiche dalla posa 2D. La confidenza qui è supporto euristico, mai una probabilità calibrata.'),
  ]
  if (summary.eligible === false) notes.push(t('Fewer unique clips than the comparison threshold: counts stay descriptive and no profile comparison is made.', 'Menos clips únicos que el umbral de comparación: los recuentos son descriptivos y no se hace comparación de perfil.', 'Meno clip uniche della soglia di confronto: i conteggi restano descrittivi e non si fa alcun confronto di profilo.'))
  if (summary.comparison && !summary.comparison.eligible) notes.push(t('No reference sample matching weapon, gender, bout format and scope. A wider population is never substituted.', 'No hay muestra de referencia que coincida en arma, género, formato y ámbito. Nunca se sustituye por una población más amplia.', 'Nessun campione di riferimento con arma, genere, formato e ambito corrispondenti. Non si sostituisce mai con una popolazione più ampia.'))
  if (summary.cache_verified === false) notes.push(t('Some rows are not verified against the current detectors; regenerate them from the NPZ files and the index before relying on them.', 'Algunas filas no están verificadas frente a los detectores vigentes; regenéralas desde los NPZ y el índice antes de fiarte de ellas.', 'Alcune righe non sono verificate rispetto ai rilevatori attuali; rigenerale dai file NPZ e dall’indice prima di fidartene.'))
  if ((summary.n_legacy_extraction ?? 0) > 0) notes.push(`${countLabel(summary.n_legacy_extraction)} ${t('clips come from a legacy extraction or an unverified temporal provenance; recomputing does not revalidate the extraction.', 'clips vienen de una extracción heredada o con procedencia temporal no verificada; recalcular no revalida la extracción.', 'clip provengono da un’estrazione pregressa o con provenienza temporale non verificata; ricalcolare non riconvalida l’estrazione.')}`)
  return (
    <details className="source-details profile-disclosure coach-sources">
      <summary><Info className="h-4 w-4 shrink-0" aria-hidden="true" /><span>{t('Sources & limitations', 'Fuentes y limitaciones', 'Fonti e limiti')}</span><span className="profile-warning-count"><ShieldAlert className="h-3.5 w-3.5" aria-hidden="true" />{countLabel(notes.length)}<span className="sr-only">{t('source notes', 'notas de la fuente', 'note della fonte')}</span></span><ChevronDown className="profile-chevron ml-auto h-4 w-4 shrink-0" aria-hidden="true" /></summary>
      <div className="space-y-3 px-3 pb-4 text-xs leading-relaxed sm:px-4">
        <ul className="coach-source-notes">{notes.map(note => <li key={note}>{note}</li>)}</ul>
        <dl className="metadata-grid">
          <div><dt>{t('Reference population', 'Población de referencia', 'Popolazione di riferimento')}</dt><dd>{population ? `${countLabel(population.n_clips)} ${t('clips', 'clips', 'clip')} · ${countLabel(population.n_fencers)} ${t('fencers', 'tiradores', 'schermidori')} · ${text({ es: population.kind }, population.kind)}` : t('Not supplied', 'No informada', 'Non fornita')}</dd></div>
          <div><dt>{t('Own sample', 'Muestra propia', 'Campione proprio')}</dt><dd>{countLabel(summary.n_clips)} {t('unique clips', 'clips únicos', 'clip uniche')} · {countLabel(summary.touch_clip_n ?? summary.n_evaluable)} {t('with a touch label', 'con etiqueta de tocado', 'con etichetta di stoccata')}</dd></div>
          <div><dt>{t('Kind of summary', 'Tipo de resumen', 'Tipo di sintesi')}</dt><dd>{t('Observations of a sample; no strengths or weaknesses are certified.', 'Observaciones de una muestra; no se certifica ninguna fortaleza ni debilidad.', 'Osservazioni di un campione; non si certifica alcun punto di forza o di debolezza.')}</dd></div>
          <div><dt>{t('Multiple comparisons', 'Comparaciones múltiples', 'Confronti multipli')}</dt><dd>{t('None of the contrasts is corrected for the number of measures compared.', 'Ninguno de los contrastes está corregido por el número de medidas comparadas.', 'Nessuno dei contrasti è corretto per il numero di misure confrontate.')}</dd></div>
        </dl>
        {(summary.warnings ?? []).length > 0 && <details className="coach-raw-warnings"><summary>{t('Warnings exactly as the source reported them', 'Avisos tal y como los informó la fuente', 'Avvisi esattamente come li ha riportati la fonte')}</summary>
          <ul className="coach-source-notes">{(summary.warnings ?? []).map((warning, index) => <li key={index}>{text({ es: warning }, warning)}</li>)}</ul>
        </details>}
      </div>
    </details>
  )
}
