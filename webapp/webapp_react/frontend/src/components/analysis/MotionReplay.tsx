import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Pause, Play } from 'lucide-react'
import { urls } from '../../lib/api'
import { useSWR } from '../../lib/swr'
import { useI18n, unitLabel } from '../../lib/i18n'
import {
  finite, motionRuns, validMotion, type MotionData, type MotionSeries,
} from '../../lib/analysis'
import VideoPlayer from '../VideoPlayer'
import type { SeekVideo } from '../VideoTimeline'
import { ErrorBox, Skeleton } from '../ui'
import { inClip, positive } from '../review-time'
import { SelectField } from './AnalysisUI'
import { PoseView } from './PoseView'


type Range = { start: number; end: number }
function Plot({ series, range, time, fps }: { series: MotionSeries; range: Range; time: number; fps: number | null }) {
  const { t, number, text } = useI18n()
  const canvas = useRef<HTMLCanvasElement>(null)
  const runs = useMemo(() => motionRuns(series.points, fps), [series, fps])
  const values = runs.flatMap(run => run.points.map(p => p.value)).filter(finite)
  const min = Math.min(...values)
  const max = Math.max(...values)
  const span = range.end - range.start || 1
  const cursor = (time - range.start) / span
  const point = series.points.reduce<typeof series.points[number] | null>((near, p) =>
    near == null || Math.abs(time - p.t) < Math.abs(time - near.t) ? p : near, null)
  const valid = point?.supported && finite(point.value) && Math.abs(time - point.t) <= (positive(fps) ? Math.min(.1, .5 / fps + .001) : .025)
  useEffect(() => {
    const ctx = canvas.current?.getContext('2d')
    if (!ctx) return
    ctx.clearRect(0, 0, 960, 160)
    ctx.lineWidth = 3
    ctx.strokeStyle = ctx.fillStyle = '#67d7ed'
    for (const run of runs) {
      ctx.beginPath()
      ctx.setLineDash(run.interpolated ? [6, 8] : [])
      run.points.forEach((p, i) => {
        const x = 5 + 950 * (p.t - range.start) / span
        const y = max === min ? 80 : 152 - 144 * (Number(p.value) - min) / (max - min)
        if (run.points.length === 1) {
          ctx.arc(x, y, 3, 0, Math.PI * 2)
          if (!run.interpolated) ctx.fill()
        } else if (i === 0) ctx.moveTo(x, y)
        else ctx.lineTo(x, y)
      })
      ctx.stroke()
    }
  }, [runs, min, max, range.start, span])
  return <div className="space-y-2">
    <div className="flex flex-wrap justify-between gap-2 text-sm">
      <span>{text(series.label, series.key)} · {unitLabel(series.unit)}</span>
      <span>{valid && point ? <>{number(point.value, 3)} · {point.observed ? t('Observed', 'Observado', 'Osservato') : t('Interpolated', 'Interpolado', 'Interpolato')}</> : '—'}</span>
    </div>
    {values.length ? <>
      <div className="replay-plot">
        <canvas ref={canvas} width={960} height={160} aria-label={text(series.label, series.key)} />
        {cursor >= 0 && cursor <= 1 && <span style={{ left: (100 * (5 + cursor * 950) / 960) + '%' }} />}
      </div>
      <div className="muted flex flex-wrap justify-between gap-2 text-xs">
        <span>{number(min, 3)} – {number(max, 3)} {unitLabel(series.unit)}</span>
        <span>{t('Observed samples', 'Muestras observadas', 'Campioni osservati')} · {number(series.points.filter(p => p.observed && p.supported && finite(p.value)).length, 0)} / {number(series.points.length, 0)}</span>
      </div>
    </> : <p className="muted text-sm">{text(series.reason, t('Measurement unavailable', 'Medición no disponible', 'Misurazione non disponibile'))}</p>}
    {series.definition && <p className="muted text-xs">{text(series.definition)}</p>}
  </div>
}

function Replay({ data, videoUrl }: { data: MotionData; videoUrl: string | null }) {
  const { t, number, text } = useI18n()
  const [selected, setSelected] = useState('')
  const [playing, setPlaying] = useState(false)
  const [time, setTime] = useState(0)
  const [duration, setDuration] = useState<number | null>(null)
  const seek = useRef<SeekVideo | null>(null)
  const range = useMemo(() => {
    const times = [...(data.pose?.frames.map(f => f.t) ?? []), ...data.series.flatMap(s => s.points.map(p => p.t))]
    if (!times.length) return { start: 0, end: 0 }
    return { start: Math.min(...times), end: Math.max(...times) }
  }, [data])
  const origin = data.time_origin === 'touch' ? data.provenance?.touch_time_s : data.provenance?.window_start_time_s
  const offset = data.video_time_offset_s ?? origin
  const sync = videoUrl && videoUrl === data.video_url && inClip(offset, duration) ? offset : null
  const current = data.series.find(s => s.key === selected) ?? data.series.find(s => s.status !== 'unavailable') ?? data.series[0]
  const cursor = Math.min(range.end, Math.max(range.start, time))
  const onVideoTime = useCallback((seconds: number) => {
    if (sync != null) {
      setPlaying(false)
      setTime(seconds - sync)
    }
  }, [sync])

  useEffect(() => {
    if (!playing || sync != null) return
    let last = performance.now()
    let frame = requestAnimationFrame(tick)
    function tick(now: number) {
      const delta = (now - last) / 1000
      last = now
      setTime(value => Math.min(range.end, Math.max(range.start, value) + delta))
      frame = requestAnimationFrame(tick)
    }
    return () => cancelAnimationFrame(frame)
  }, [playing, sync, range])
  useEffect(() => { if (time >= range.end) setPlaying(false) }, [time, range.end])

  function move(value: number, focusVideo = true) {
    setPlaying(false)
    setTime(value)
    if (sync != null && inClip(sync + value, duration)) seek.current?.(sync + value, focusVideo)
  }

  return <div className="replay space-y-4">
    {videoUrl && <VideoPlayer src={videoUrl} title={data.clip_id} fps={data.source_fps} seekRef={seek}
      eventTime={data.time_origin === 'touch' ? sync : null} onDuration={setDuration} onTime={onVideoTime} />}
    <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
      <strong>{t('2D motion', 'Movimiento 2D', 'Movimento 2D')}</strong>
      <span>{text(data.time_origin_label, data.time_origin)} · {number(time, 3)} s</span>
    </div>
    {data.pose && <PoseView pose={data.pose} time={time} fps={data.fps} />}
    <div className="flex flex-wrap justify-between gap-2 text-xs">
      <span className="replay-left">{t('Left', 'Izquierda', 'Sinistra')}</span>
      <span>{t('Solid · observed. Dashed · interpolated.', 'Trazo continuo · observado. Discontinuo · interpolado.', 'Tratto continuo · osservato. Tratteggiato · interpolato.')}</span>
      <span className="replay-right">{t('Right', 'Derecha', 'Destra')}</span>
    </div>
    <div className="flex items-center gap-3">
      {sync == null && <button type="button" className="btn-ghost !px-3" disabled={range.start === range.end}
        aria-label={playing ? t('Pause replay', 'Pausar repetición', 'Pausa replay') : t('Play replay', 'Reproducir', 'Riproduci replay')}
        onClick={() => { if (cursor === range.end) setTime(range.start); setPlaying(!playing) }}>
        {playing ? <Pause size={16} /> : <Play size={16} />}
      </button>}
      <input className="min-h-9 min-w-0 flex-1 accent-[var(--arena-accent)]" type="range"
        aria-label={t('Replay time', 'Tiempo de repetición', 'Tempo replay')} min={range.start} max={range.end} step="any" value={cursor} onChange={e => move(Number(e.target.value), false)} />
    </div>
    <div className="muted flex flex-wrap justify-between gap-2 text-xs">
      <span>{number(range.start, 3)} s</span>
      <span>{sync == null ? t('Independent replay clock', 'Reloj independiente', 'Orologio indipendente') : t('Linked to video', 'Vinculado al vídeo', 'Collegato al video')}</span>
      <span>{number(range.end, 3)} s</span>
    </div>
    {current && <>
      <SelectField label={t('Measurement', 'Medición', 'Misurazione')} value={current.key} onChange={setSelected}>
        {data.series.map(s => <option key={s.key} value={s.key}>{text(s.label, s.key)} · {unitLabel(s.unit)}</option>)}
      </SelectField>
      <Plot series={current} range={range} time={time} fps={data.fps} />
    </>}
    {data.events.length > 0 && <div className="flex flex-wrap gap-2">
      {data.events.map((event, i) => finite(event.start) && finite(event.end) && event.start <= event.end &&
        <button type="button" key={i} className="btn-ghost !text-xs" disabled={event.start < range.start || event.start > range.end} onClick={() => move(event.start)}>
          {text(event.label)} · {event.side} · {number(event.start, 3)} – {number(event.end, 3)} s
        </button>)}
    </div>}
    {data.warnings?.length ? <details className="muted text-xs leading-relaxed">
      <summary>{t('Measurement limits', 'Límites de las mediciones', 'Limiti delle misurazioni')}</summary>
      <ul className="mt-2 list-disc space-y-1 pl-4">{data.warnings.map((warning, i) => <li key={i}>{text(warning.message, warning.code)}</li>)}</ul>
    </details> : null}
  </div>
}

export default function MotionReplay({ clipId, videoUrl }: { clipId: string; videoUrl: string | null }) {
  const { t } = useI18n()
  const { data, error, loading, reload } = useSWR<MotionData>(urls.motion(clipId))
  if (validMotion(data, clipId) && !error) return <Replay key={clipId} data={data} videoUrl={videoUrl} />
  const issue = error || (data && t('Invalid motion record', 'Registro de movimiento incompatible', 'Dati di movimento non validi'))
  return <div className="space-y-3">
    {videoUrl && <VideoPlayer src={videoUrl} title={clipId} />}
    {loading && <Skeleton className="h-28" />}
    {issue && <ErrorBox error={issue} onRetry={reload} />}
  </div>
}
