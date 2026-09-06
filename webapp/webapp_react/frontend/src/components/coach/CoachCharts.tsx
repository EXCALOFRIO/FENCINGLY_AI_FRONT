/* Marcas de la vista de entrenador. SVG a mano, sin dependencias nuevas: cada fila es DOM con sus números en texto y
   el dibujo va `aria-hidden`, así que el gráfico y su tabla son la misma cosa y el color nunca es la única codificación. */
import { useId } from 'react'
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { ChartTooltip } from '../analysis/AnalysisUI'
import { useI18n, numberLabel, percentLabel } from '../../lib/i18n'
import { countLabel } from '../../lib/evidence'
import { finite, metricUnitLabel, metricValueLabel, percentileLabel, plotPercent, plotX, referenceTicks, type CoachMetricPlus, type CoachResultRow, type DriftPoint, type DriftSeries, yearLabel } from './coach-model'

const span = (from: number, to: number) => `${Math.max(0, plotX(to) - plotX(from))}%`

/** Regla compartida por todas las filas: 0–100 con el centro de la referencia marcado en p50. */
export function PercentileScale({ caption, aligned = false }: { caption?: string; aligned?: boolean }) {
  const { t } = useI18n()
  return (
    <div className={`coach-scale${aligned ? ' is-aligned' : ''}`}>
      <div className="coach-scale-rule" aria-hidden="true">
        {[0, 25, 50, 75, 100].map(tick => (
          <span key={tick} className={`coach-scale-tick${tick === 50 ? ' is-centre' : ''}${tick === 25 || tick === 75 ? ' is-quarter' : ''}`} style={{ left: plotPercent(tick) }}>
            <i />
            <b>{numberLabel(tick, 0)}</b>
          </span>
        ))}
      </div>
      <p className="coach-scale-caption muted">{caption ?? t('Percentile inside its own reference set · 50 = the reference centre',
        'Percentil dentro de su propia referencia · 50 = el centro de la referencia',
        'Percentile all’interno del proprio riferimento · 50 = il centro del riferimento')}</p>
    </div>
  )
}

/** Una medida situada: pista de la referencia, mitad central sombreada, recorrido de remuestreo y el punto del tirador. */
export function PercentilePlot({ metric, height = 24 }: { metric: CoachMetricPlus; height?: number }) {
  const middle = height / 2
  const ticks = metric.pct_basis === 'reference_fencers' ? referenceTicks(metric.n_reference ?? 0) : null
  const spread = Array.isArray(metric.pct_spread) && finite(metric.pct_spread[0]) && finite(metric.pct_spread[1]) ? metric.pct_spread : null
  // Sensibilidad de la posición a la escala métrica: sólo existe en las medidas en metros, y se dibuja como corchete
  // (forma distinta, no color distinto) para que se vea a simple vista que ese número descansa sobre una estatura supuesta.
  const scale = Array.isArray(metric.pct_scale_band) && finite(metric.pct_scale_band[0]) && finite(metric.pct_scale_band[1]) ? metric.pct_scale_band : null
  const total = height + (scale ? 9 : 0)
  return (
    <svg className="coach-plot" width="100%" height={total} aria-hidden="true" focusable="false">
      <rect className="coach-plot-track" x={plotPercent(0)} width={span(0, 100)} y={middle - 2.5} height={5} rx={2.5} />
      {!ticks && <rect className="coach-plot-iqr" x={plotPercent(25)} width={span(25, 75)} y={middle - 2.5} height={5} rx={2.5} />}
      {ticks?.map(tick => <rect key={tick} className="coach-plot-ref-tick" x={plotPercent(tick)} width={1.5} y={middle - 6} height={12} rx={0.75} />)}
      <line className="coach-plot-centre" x1={plotPercent(50)} x2={plotPercent(50)} y1={1} y2={height - 1} />
      {spread && <rect className="coach-plot-spread" x={plotPercent(spread[0])} width={span(spread[0], spread[1])} y={middle - 5} height={10} rx={5} />}
      {finite(metric.pct) && <circle className="coach-plot-dot" cx={plotPercent(metric.pct)} cy={middle} r={5} />}
      {scale && <g className="coach-plot-scale">
        <line x1={plotPercent(scale[0])} x2={plotPercent(scale[1])} y1={middle + 8.5} y2={middle + 8.5} />
        <line x1={plotPercent(scale[0])} x2={plotPercent(scale[0])} y1={middle + 5.5} y2={middle + 11.5} />
        <line x1={plotPercent(scale[1])} x2={plotPercent(scale[1])} y1={middle + 5.5} y2={middle + 11.5} />
      </g>}
    </svg>
  )
}

/* ---- deriva por año ------------------------------------------------------------------------------------------------ */
/** Serie temporal pequeña sobre recharts (ya empaquetado). UN solo eje por gráfico: dos magnitudes distintas son dos
    gráficos, nunca dos escalas en el mismo plano. Los años sin muestra suficiente salen como punto hueco y sin unir. */
export function YearChart({ series, format, height = 150, ariaLabel, emptyLabel, title }:
  { series: DriftSeries[]; format: (value: number) => string; height?: number; ariaLabel: string; emptyLabel: string; title: string }) {
  const { t } = useI18n()
  const all = series.flatMap(line => line.points)
  if (all.length < 2) return <p className="coach-year-empty muted">{emptyLabel}</p>
  const years = [...new Set(all.map(point => point.year))].sort((a, b) => a - b)
  const rows = years.map(year => {
    const row: Record<string, number | null> = { year }
    series.forEach(line => {
      const point = line.points.find(item => item.year === year)
      row[line.key] = point && !point.weak ? point.value : null
      row[`${line.key}__weak`] = point && point.weak ? point.value : null
      row[`${line.key}__n`] = point ? point.n : null
    })
    return row
  })
  const values = all.map(point => point.value)
  const pad = (Math.max(...values) - Math.min(...values)) * 0.16 || Math.abs(Math.max(...values)) * 0.08 || 1
  const domain: [number, number] = [Math.min(...values) - pad, Math.max(...values) + pad]
  return (
    <figure className="coach-year">
      <figcaption className="coach-year-title">{title}</figcaption>
      <div className="chart-canvas" style={{ height }} role="img" aria-label={ariaLabel}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={rows} margin={{ top: 8, right: 14, left: 0, bottom: 2 }}>
            <CartesianGrid vertical={false} stroke="var(--chart-grid)" />
            <XAxis dataKey="year" axisLine={false} tickLine={false} tick={{ fontSize: 11 }} tickFormatter={value => yearLabel(Number(value))} />
            <YAxis domain={domain} width={58} tickCount={3} allowDecimals axisLine={false} tickLine={false} tick={{ fontSize: 11 }} tickFormatter={value => format(Number(value))} />
            <Tooltip isAnimationActive={false} cursor={{ stroke: 'var(--chart-grid)' }} content={({ active, label, payload }) => {
              if (!active || !payload?.length) return null
              const row = payload[0]?.payload as Record<string, number | null> | undefined
              return <ChartTooltip title={yearLabel(Number(label))} lines={series.flatMap(line => {
                const value = row?.[line.key] ?? row?.[`${line.key}__weak`]
                return finite(value) ? [{ label: line.label, value: `${format(value)} · n = ${countLabel(row?.[`${line.key}__n`])}` }] : []
              })} />
            }} />
            {series.map(line => [
              <Line key={line.key} type="linear" dataKey={line.key} name={line.label} stroke={line.tint} strokeWidth={2} connectNulls={false} isAnimationActive={false}
                dot={{ r: 4, fill: line.tint, stroke: 'var(--coach-surface)', strokeWidth: 2 }} activeDot={{ r: 5.5 }} />,
              <Line key={`${line.key}-weak`} type="linear" dataKey={`${line.key}__weak`} name={line.label} stroke="none" legendType="none" isAnimationActive={false}
                dot={{ r: 3.5, fill: 'var(--coach-surface)', stroke: line.tint, strokeWidth: 2 }} activeDot={{ r: 5 }} />,
            ])}
          </LineChart>
        </ResponsiveContainer>
      </div>
      <div className="chart-legend coach-legend">
        {series.map(line => <span key={line.key}><i style={{ background: line.tint }} />{line.label}</span>)}
        <span className="coach-legend-axis">{t('Hollow point = year below the minimum sample, left unjoined', 'Punto hueco = año por debajo de la muestra mínima, sin unir', 'Punto vuoto = anno sotto il campione minimo, non unito')}</span>
      </div>
    </figure>
  )
}

/** Trayectoria mínima para las tarjetas: insinúa la forma; los números exactos viven en la sección de deriva. */
export function Sparkline({ points, label }: { points: DriftPoint[]; label: string }) {
  if (points.length < 3) return null
  const values = points.map(point => point.value)
  const low = Math.min(...values)
  const range = (Math.max(...values) - low) || 1
  const step = 100 / (points.length - 1)
  const path = points.map((point, index) => `${(index * step).toFixed(2)},${(14 - ((point.value - low) / range) * 11).toFixed(2)}`).join(' ')
  return <svg className="coach-spark" width="100%" height={16} viewBox="0 0 100 16" preserveAspectRatio="none" role="img" aria-label={label}><polyline className="coach-spark-line" points={path} vectorEffect="non-scaling-stroke" /></svg>
}

/** Fila completa: etiqueta, valor con unidad, posición, muestra y el dibujo. Todo lo que dice el dibujo está también en texto. */
export function MetricRow({ metric, label, direction, selected, onSelect }:
  { metric: CoachMetricPlus; label: string; direction: string | null; selected: boolean; onSelect: () => void }) {
  const { t } = useI18n()
  const unit = metricUnitLabel(metric)
  const spread = Array.isArray(metric.pct_spread) ? metric.pct_spread : null
  const assumed = metric.scale_kind === 'assumed_stature_metres' && finite(metric.scale_relative)
  return (
    <li className="coach-row-item">
      <button type="button" className="coach-row" aria-pressed={selected} onClick={onSelect}>
        <span className="coach-row-name">
          <span className="coach-row-label">{label}</span>
          <span className="coach-row-word muted">{direction}{direction && assumed ? ' · ' : ''}{assumed && <span className="coach-scale-chip">{t('assumed scale', 'escala supuesta', 'scala presunta')} ±{percentLabel(metric.scale_relative, 0)}</span>}</span>
        </span>
        <span className="coach-row-value">
          {metric.estimated && finite(metric.value) && <span className="coach-row-tilde" aria-label={t('Estimated', 'Estimado', 'Stimato')}>~</span>}
          {metricValueLabel(metric, metric.value)}{unit && <span className="coach-row-unit muted"> {unit}</span>}
        </span>
        <span className="coach-row-plot">
          {finite(metric.pct)
            ? <PercentilePlot metric={metric} />
            : <span className="coach-row-unplaced muted">{t('No comparable reference', 'Sin referencia comparable', 'Nessun riferimento confrontabile')}</span>}
        </span>
        <span className="coach-row-pct">
          <b>{percentileLabel(metric.pct)}</b>
          {spread && <span className="muted"> {t('spread', 'recorrido', 'intervallo')} p{numberLabel(spread[0], 0)}–p{numberLabel(spread[1], 0)}</span>}
        </span>
        <span className="coach-row-n muted">n = {countLabel(metric.n_evaluable ?? metric.n)}</span>
      </button>
    </li>
  )
}

/** Situaciones: la cuota propia frente a la de la referencia, unidas para que se lea la diferencia y no dos barras sueltas. */
export function SituationChart({ rows, labelOf }: { rows: CoachResultRow[]; labelOf: (row: CoachResultRow) => string }) {
  const { t } = useI18n()
  const id = useId()
  if (!rows.length) return null
  return (
    <div className="coach-situations">
      <div className="chart-legend coach-legend" id={`${id}-legend`}>
        <span><i style={{ background: 'var(--coach-mark)' }} />{t('This fencer', 'Este tirador', 'Questo schermidore')}</span>
        <span><i style={{ background: 'var(--coach-reference)' }} />{t('Reference clips', 'Clips de referencia', 'Clip di riferimento')}</span>
        <span className="coach-legend-axis">{t('0 – 100 % of clips in that situation', '0 – 100 % de clips en esa situación', '0 – 100 % delle clip in quella situazione')}</span>
      </div>
      <ul className="coach-situation-list" aria-describedby={`${id}-legend`}>
        {rows.map(row => {
          const own = finite(row.rate) ? row.rate * 100 : null
          const reference = finite(row.pop_rate) ? row.pop_rate * 100 : null
          const lo = own != null && reference != null ? Math.min(own, reference) : null
          const hi = own != null && reference != null ? Math.max(own, reference) : null
          return (
            <li key={`${row.col}-${String(row.value)}`} className="coach-situation">
              <span className="coach-situation-name">{labelOf(row)}</span>
              <span className="coach-situation-plot">
                <svg className="coach-plot" width="100%" height={24} aria-hidden="true" focusable="false">
                  <rect className="coach-plot-track" x={plotPercent(0)} width={span(0, 100)} y={9.5} height={5} rx={2.5} />
                  <line className="coach-plot-centre" x1={plotPercent(50)} x2={plotPercent(50)} y1={1} y2={23} />
                  {lo != null && hi != null && <line className="coach-situation-link" x1={plotPercent(lo)} x2={plotPercent(hi)} y1={12} y2={12} />}
                  {reference != null && <circle className="coach-plot-dot is-reference" cx={plotPercent(reference)} cy={12} r={4.5} />}
                  {own != null && <circle className="coach-plot-dot" cx={plotPercent(own)} cy={12} r={5} />}
                </svg>
              </span>
              <span className="coach-situation-values">
                <b>{percentLabel(row.rate, 0)}</b>
                <span className="muted"> {t('vs', 'frente a', 'contro')} {finite(row.pop_rate) ? percentLabel(row.pop_rate, 0) : t('no reference', 'sin referencia', 'nessun riferimento')}</span>
              </span>
              <span className="coach-situation-n muted">n = {countLabel(row.n_evaluable ?? row.n)}</span>
            </li>
          )
        })}
      </ul>
    </div>
  )
}
