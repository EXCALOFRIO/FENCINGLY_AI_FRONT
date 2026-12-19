import { memo, useMemo, useState } from 'react'
import { ChevronLeft, ChevronRight, ChevronsLeft, ChevronsRight } from 'lucide-react'
import { clock } from '../components/review-time'
import { actionMarks, actionWindow, beforeLight, bladeFrames, type Clip } from '../lib/campaign'
import { useI18n } from '../lib/i18n'

type Props = {
  clip: Clip
  frame: number
  onJump: (frame: number) => void
}

const position = (k: number, start: number, end: number) =>
  `${100 * (k - start) / Math.max(1, end - start)}%`

// Mantener estática la capa de evidencia durante la reproducción del vídeo.
const Lanes = memo(function Lanes({ clip, start, end }: { clip: Clip; start: number; end: number }) {
  const inView = (k: number) => k >= start && k <= end
  const at = (k: number) => position(k, start, end)
  return <div aria-hidden="true" className="campaign-lanes">
    <div className="campaign-ticks">
      {clip.serie.map(([k]) => inView(k) && <i key={k} style={{ left: at(k) }} />)}
      {bladeFrames(clip).map(k => inView(k) && <i key={`trace-${k}`} className="campaign-trace" style={{ left: at(k) }} />)}
    </div>
    {[0, 1].map(side => {
      const light = clip.encendidos[side]
      return <div key={side} data-side={side}>
        {clip.movimientos?.map((move, i) => {
          if (move.lado !== side || move.fin < start || move.inicio > end) return null
          return <i key={i} className="campaign-interval" data-eligible={move.publicable}
            style={{ left: at(Math.max(move.inicio, start)), right: `calc(100% - ${at(Math.min(move.fin, end))})` }} />
        })}
        {light != null && inView(light) && <i className="campaign-light" style={{ left: at(light) }} />}
      </div>
    })}
    {clip.cortes?.map(k => k > 0 && inView(k) && <i key={k} className="campaign-cut" style={{ left: at(k) }} />)}
  </div>
})

export function CampaignTimeline({ clip, frame, onJump }: Props) {
  const { t, number, locale } = useI18n()
  const [zoom, setZoom] = useState(false)
  const marks = useMemo(() => actionMarks(clip), [clip])
  const steps = useMemo(() => [...(clip.movimientos ?? [])].sort((a, b) => a.inicio - b.inicio), [clip])
  const focus = actionWindow(clip)
  const focused = zoom && focus && frame >= focus.start && frame <= focus.end
  const { start, end } = focused ? focus : { start: 0, end: clip.cuadros - 1 }
  const prevIndex = marks.findIndex(k => k >= frame)
  const previous = marks[(prevIndex < 0 ? marks.length : prevIndex) - 1]
  const next = marks.find(k => k > frame)
  const sides = [t('Left', 'Izquierda', 'Sinistra'), t('Right', 'Derecha', 'Destra')]
  const labels = {
    marcha: t('Advance', 'Marcha', 'Passo avanti'),
    romper: t('Retreat', 'Romper', 'Passo indietro'),
    fondo: t('Lunge', 'Fondo', 'Affondo'),
    alto: t('Halt', 'Alto', 'Arresto'),
  }
  const eligibility = (ok: boolean) => ok
    ? t('Eligible', 'Apto', 'Idoneo') : t('Review only', 'Solo revisión', 'Solo revisione')
  const time = (k: number) => clock(k / clip.fps, locale)
  const delta = (k: number) => clip.ancla == null ? '' :
    `Δ ${number((k - clip.ancla) * 1000 / clip.fps, 1, { signDisplay: 'exceptZero' })} ms`
  const frameLabel = t('Report frame', 'Fotograma del informe', 'Fotogramma del rapporto')
  const onCut = frame > 0 && clip.cortes?.includes(frame)
  function control(k: number | undefined, label: string, icon: React.ReactNode) {
    const disabled = k == null || k < 0 || k >= clip.cuadros
    return <button type="button" title={label} aria-label={label} disabled={disabled}
      onClick={() => k != null && onJump(k)}>{icon}</button>
  }
  return <section className="campaign-timeline" aria-label={t('Action timeline', 'Cronología de la acción', 'Cronologia dell’azione')}>
    <div className="campaign-time-head">
      <h3 className="font-semibold">{t('Action timeline', 'Cronología de la acción', 'Cronologia dell’azione')}</h3>
      {focus && <button type="button" aria-pressed={!!focused} onClick={() => {
        setZoom(!focused)
        if (!focused && (frame < focus.start || frame > focus.end)) onJump(clip.ancla!)
      }}>{t('Zoom to lights', 'Ampliar luces', 'Ingrandisci luci')}</button>}
    </div>
    <div className="campaign-time-head">
      <b>{time(frame)}</b>
      <span>{frameLabel} · {number(frame, 0)}</span>
      {clip.ancla != null && <span>{delta(frame)}</span>}
    </div>
    <div className="campaign-rail">
      <div aria-hidden="true" className="campaign-key">
        <span>{t('Samples', 'Muestras', 'Campioni')}</span>
        {sides.map((side, i) => <span key={side} data-side={i}>{side}</span>)}
      </div>
      <div className="campaign-scale">
        <Lanes clip={clip} start={start} end={end} />
        <i aria-hidden="true" className="campaign-playhead" style={{ left: position(frame, start, end) }} />
        <input type="range" min={start} max={end} step="1" value={frame} disabled={start === end}
          aria-label={frameLabel} aria-valuetext={`${frame} · ${time(frame)} · ${delta(frame)}`}
          onChange={e => onJump(e.currentTarget.valueAsNumber)} />
      </div>
      <div className="campaign-axis muted"><span>{time(start)}</span><span>{time(end)}</span></div>
    </div>
    <div className="campaign-stepping">
      {control(previous, t('Previous event', 'Evento anterior', 'Evento precedente'), <ChevronsLeft size={18} />)}
      {control(frame - 1, t('Previous frame', 'Fotograma anterior', 'Fotogramma precedente'), <ChevronLeft size={18} />)}
      <span className="muted">{onCut ? t('Camera cut', 'Corte de plano', 'Cambio di inquadratura')
        : `${number(clip.fps, 3)} fps`}</span>
      {control(frame + 1, t('Next frame', 'Fotograma siguiente', 'Fotogramma successivo'), <ChevronRight size={18} />)}
      {control(next, t('Next event', 'Evento siguiente', 'Evento successivo'), <ChevronsRight size={18} />)}
    </div>
    <p className="muted">{t('« » Events: ◆ lights, dashed cuts and movement limits. Bars with dashed outlines are for review only.',
      '« » Eventos: ◆ luces, cortes discontinuos y límites de movimiento. Barras con borde discontinuo: solo revisión.',
      '« » Eventi: ◆ luci, tagli tratteggiati e limiti del movimento. Barre con bordo tratteggiato: solo revisione.')}</p>
    {clip.ancla != null && <div className="campaign-jumps">
      {[2, .5].map(seconds => {
        const target = beforeLight(clip, seconds)
        return target != null && <button type="button" key={seconds} onClick={() => onJump(target)}>≈ −{number(seconds * 1000, 0)} ms</button>
      })}
      {clip.encendidos.map((k, i) => k != null && <button type="button" key={i} data-side={i}
        aria-current={k === frame ? 'time' : undefined} onClick={() => onJump(k)}>
        ◆ {sides[i]} · {number(k, 0)} · {delta(k)}
      </button>)}
    </div>}
    <p className="muted">{clip.ancla == null
      ? t('No usable light reference.', 'Sin referencia de luz válida.', 'Nessun riferimento luce valido.')
      : t('Δ from the first detected light, not contact. Neither light order nor movement establishes priority.',
        'Δ desde la primera luz detectada, no desde el contacto. Ni el orden de las luces ni el movimiento determinan la prioridad.',
        'Δ dalla prima luce rilevata, non dal contatto. Né l’ordine delle luci né il movimento determinano la priorità.')}</p>
    {!!steps.length && <>
      <div className="campaign-current">
        {sides.map((side, i) => {
          const current = steps.filter(s => s.lado === i && s.inicio <= frame && frame <= s.fin)
          return <p key={side} data-side={i}><b>{side}</b> · {current.map(s =>
            `${labels[s.tipo]} (${s.inicio}–${s.fin}) · ${eligibility(s.publicable)}`).join(' / ') || '—'}</p>
        })}
      </div>
      <details className="campaign-quality">
        <summary>{t('Footwork intervals', 'Intervalos de pies', 'Intervalli dei piedi')} · {number(steps.length, 0)}</summary>
        <div className="max-h-72 overflow-y-auto">
          {steps.map((s, i) => <div key={i} className="campaign-step" data-side={s.lado}>
            <span>{sides[s.lado]} · {labels[s.tipo]}<br /><span className="muted">{eligibility(s.publicable)}</span></span>
            <div className="campaign-jumps">
              {([s.inicio, s.fin]).map((k, j) => <button type="button" key={j} onClick={() => onJump(k)}>
                {j ? t('End', 'Fin', 'Fine') : t('Start', 'Inicio', 'Inizio')} · {number(k, 0)}<br />{time(k)}
              </button>)}
            </div>
          </div>)}
        </div>
      </details>
    </>}
  </section>
}
