import { useId, useState, type ReactNode } from 'react'
import { ChevronDown, Expand, Info } from 'lucide-react'
import { count, finite, intervalBounds, type AnalysisMetric, type MeasurementContext } from '../../lib/analysis'
import { countLabel } from '../../lib/evidence'
import { unitLabel, useI18n } from '../../lib/i18n'
import { Modal } from '../ui'
import './ProfileArena.css'

export const CHART_COLORS = {
  primary: 'var(--chart-primary)',
  secondary: 'var(--chart-secondary)',
  unknown: 'var(--arena-muted)',
  grid: 'var(--chart-grid)',
}

interface SelectFieldProps {
  label: string
  value: string
  onChange: (value: string) => void
  children: ReactNode
  disabled?: boolean
}

export function SelectField({ label, value, onChange, children, disabled }: SelectFieldProps) {
  const id = useId()
  return <label className="select-field" htmlFor={id}>
    <span>{label}</span>
    <span className="relative block">
      <select id={id} aria-label={label} className="input min-h-11 appearance-none !pr-10" value={value}
        disabled={disabled} onChange={event => onChange(event.currentTarget.value)}>
        {children}
      </select>
      <ChevronDown className="pointer-events-none absolute right-3 top-1/2 h-4 w-4 -translate-y-1/2 muted" aria-hidden="true" />
    </span>
  </label>
}

interface TooltipProps {
  title: string
  lines: { label: string; value: ReactNode }[]
}

export function ChartTooltip({ title, lines }: TooltipProps) {
  return <div className="chart-tooltip profile-chart-tooltip">
    <p className="mb-1 font-medium">{title}</p>
    <dl>{lines.map(({ label, value }, index) =>
      <div key={index} className="flex justify-between gap-3">
        <dt className="muted">{label}</dt>
        <dd className="text-right tabular-nums">{value ?? '—'}</dd>
      </div>)}</dl>
  </div>
}

interface ChartProps {
  title: string
  eyebrow?: string
  description?: ReactNode
  className?: string
  expandDescription?: boolean
  children: (expanded: boolean) => ReactNode
}

export function ChartCard({ title, eyebrow, description, className = '', expandDescription = true, children }: ChartProps) {
  const { t } = useI18n()
  const id = useId()
  const [open, setOpen] = useState(false)
  return <section className={`analysis-card arena-panel profile-chart ${className}`} aria-labelledby={id}
    aria-describedby={description ? `${id}-description` : undefined}>
    <div className="analysis-card-heading">
      <div className="min-w-0">
        {eyebrow && <p className="arena-kicker mb-1.5">{eyebrow}</p>}
        <h3 id={id} className="text-base font-semibold tracking-tight sm:text-lg">{title}</h3>
        {description && <p id={`${id}-description`} className="muted mt-1.5 text-xs leading-relaxed">{description}</p>}
      </div>
      <button type="button" className="btn-quiet profile-expand shrink-0 !p-0" onClick={() => setOpen(true)}
        aria-label={`${t('Expand chart', 'Ampliar gráfico', 'Espandi grafico')} · ${title}`} aria-haspopup="dialog">
        <Expand size={18} aria-hidden="true" />
      </button>
    </div>
    {children(false)}
    <Modal open={open} onClose={() => setOpen(false)} title={title} fullscreen>
      <div className="profile-expanded mx-auto w-full max-w-[1280px] space-y-4">
        {description && expandDescription && <p className="muted text-sm">{description}</p>}
        {open && children(true)}
      </div>
    </Modal>
  </section>
}

type ChartContext = MeasurementContext & Pick<AnalysisMetric, 'interval' | 'interval_kind'>

/** La dispersión entre clips y el intervalo declarado por la fuente tienen interpretaciones distintas. */
export function ReadChart({ context }: { context: ChartContext }) {
  const { t, text, term, number } = useI18n()
  const missing = t('Not supplied', 'No informado', 'Non fornito')
  const unit = typeof context.unit === 'string' ? unitLabel(context.unit) : ''
  const interval = intervalBounds(context.interval)
  const { dispersion, scale_provenance: scale } = context
  const rows: [string, string][] = [
    [t('Definition', 'Definición', 'Definizione'), text(context.definition) || text(context.label) || missing],
    [t('Unit', 'Unidad', 'Unità'), unit || missing],
    [t('Sample', 'Muestra', 'Campione'), [countLabel(context.n), text(context.sample_label)].filter(Boolean).join(' ')],
    [t('Method', 'Método', 'Metodo'), text(context.method) || missing],
  ]
  const origin = [context.source, context.status, context.value_kind]
    .filter((value): value is string => typeof value === 'string' && !!value.trim()).map(term)
  if (origin.length) rows.push([t('Source and status', 'Fuente y estado', 'Fonte e stato'), [...new Set(origin)].join(' · ')])
  if (context.time_range) rows.push([t('Time range', 'Periodo', 'Intervallo temporale'), text(context.time_range, missing)])
  if (context.reason) rows.push([t('Source note', 'Nota de la fuente', 'Nota della fonte'), text(context.reason, missing)])
  if (context.uncertainty) rows.push([t('Uncertainty', 'Incertidumbre', 'Incertezza'), text(context.uncertainty, missing)])
  if (interval) {
    const kind = typeof context.interval_kind === 'string' ? term(context.interval_kind) : ''
    rows.push([kind || t('Source interval', 'Intervalo de la fuente', 'Intervallo della fonte'),
      `${number(interval[0], 3)} – ${number(interval[1], 3)} ${unit}`])
  }
  if (dispersion) {
    const spread = []
    if (finite(dispersion.median)) spread.push(`${term('median')} ${number(dispersion.median, 3)} ${unit}`)
    if (finite(dispersion.mad) && dispersion.mad >= 0) spread.push(`MAD ${number(dispersion.mad, 3)} ${unit}`)
    if (finite(dispersion.p25) && finite(dispersion.p75) && dispersion.p25 <= dispersion.p75) {
      spread.push(`P25–P75 ${number(dispersion.p25, 3)} – ${number(dispersion.p75, 3)} ${unit}`)
    }
    if (spread.length) rows.push([
      t('Between-clip spread', 'Dispersión entre clips', 'Dispersione tra clip'),
      [...spread, `n = ${countLabel(dispersion.n)}`].join(' · '),
    ])
  }
  if (scale) {
    const status = scale.height_free === true
      ? t('Independent of assumed stature', 'Independiente de la altura supuesta', 'Indipendente dalla statura ipotizzata')
      : t('An assumed stature may affect the scale.', 'La estatura supuesta puede afectar a la escala.', 'La statura ipotizzata può influire sulla scala.')
    const sources = Object.entries(scale.sources ?? {}).filter(([, n]) => count(n))
      .map(([key, n]) => `${term(key)} (${countLabel(n)})`)
    const coverage = t('Height-free clips', 'Clips sin altura supuesta', 'Clip senza statura ipotizzata')
    rows.push([t('Metric scale', 'Escala métrica', 'Scala metrica'),
      [status, `${coverage} ${countLabel(scale.clips_height_free)} / ${countLabel(scale.clips)}`, ...sources].join(' · ')])
  }
  return <details className="chart-method profile-disclosure">
    <summary>
      <Info size={16} aria-hidden="true" />
      {t('Definition, sample & method', 'Definición, muestra y método', 'Definizione, campione e metodo')}
      <ChevronDown className="profile-chevron ml-auto h-4 w-4 shrink-0" aria-hidden="true" />
    </summary>
    <dl className="metadata-grid">{rows.map(([label, value], index) =>
      <div key={index}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
  </details>
}
