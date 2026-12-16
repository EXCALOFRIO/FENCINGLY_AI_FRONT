import { useCallback, useEffect, useId, useImperativeHandle, useRef, useState, type Ref, type RefObject } from 'react'
import { ChevronLeft, ChevronRight, Repeat2 } from 'lucide-react'
import { useI18n } from '../lib/i18n'
import { boundedStep, clock, inClip, loopRange, positive } from './review-time'

export type SeekVideo = (seconds: number, focusVideo?: boolean) => void

export type ReviewTools = {
  fps?: number | null
  eventTime?: number | null
  onDuration?: (seconds: number | null) => void
  onTime?: (seconds: number) => void
  seekRef?: Ref<SeekVideo>
}

type Props = ReviewTools & { media: RefObject<HTMLVideoElement | null> }
const speeds = [.25, .5, .75, 1, 1.25, 1.5, 2]

export default function VideoTimeline({ media, fps, eventTime, onDuration, onTime, seekRef }: Props) {
  const { t, locale, number } = useI18n()
  const slider = useRef<HTMLInputElement>(null)
  const hint = useId()
  const loopId = useId()
  const [duration, setDuration] = useState<number | null>(null)
  const [time, setTime] = useState(0)
  const [rate, setRate] = useState(1)
  const [size, setSize] = useState('')
  const [step, setStep] = useState('100')
  const [showLoop, setShowLoop] = useState(false)
  const [a, setA] = useState<number | null>(null)
  const [b, setB] = useState<number | null>(null)
  const [active, setActive] = useState<ReturnType<typeof loopRange>>(null)
  const [failed, setFailed] = useState(false)
  const interval = step === 'frame' && !positive(fps) ? '100' : step
  const delta = interval === 'frame' && positive(fps) ? 1 / fps : Number(interval) / 1000
  const range = loopRange(a, b, duration)
  const hasEvent = inClip(eventTime, duration)
  const label = (value: number | null) => clock(value, locale)
  const fail = useCallback(() => {
    setActive(null)
    setFailed(true)
  }, [])

  useEffect(() => {
    const video = media.current
    if (!video) return
    const sync = () => {
      setDuration(positive(video.duration) ? video.duration : null)
      setRate(video.playbackRate)
      setSize(video.videoWidth && video.videoHeight ? `${video.videoWidth} × ${video.videoHeight} px` : '')
    }
    const events = ['loadedmetadata', 'durationchange', 'emptied', 'resize', 'ratechange']
    events.forEach(name => video.addEventListener(name, sync))
    sync()
    return () => events.forEach(name => video.removeEventListener(name, sync))
  }, [media])

  useEffect(() => { onDuration?.(duration) }, [duration, onDuration])
  useEffect(() => { onTime?.(time) }, [time, onTime])
  useEffect(() => () => onDuration?.(null), [onDuration])
  useEffect(() => {
    if (a != null && (!duration || a >= duration)) setA(null)
    if (b != null && !inClip(b, duration)) setB(null)
    if (active && !inClip(active.end, duration)) setActive(null)
  }, [a, b, active, duration])

  const play = useCallback((video: HTMLVideoElement) => {
    setFailed(false)
    try {
      void video.play().catch(error => {
        if (media.current === video && error?.name !== 'AbortError') fail()
      })
    } catch { fail() }
  }, [media, fail])

  // El reloj sigue al elemento nativo. El bucle también vigila el límite entre eventos timeupdate.
  useEffect(() => {
    const video = media.current
    if (!video) return
    let frame = 0
    function sync() {
      if (!video) return
      if (active && !video.seeking && !video.paused && (video.currentTime >= active.end || video.currentTime < active.start)) {
        try { video.currentTime = active.start } catch { fail() }
      }
      setTime(Number.isFinite(video.currentTime) ? video.currentTime : 0)
    }
    const tick = () => {
      sync()
      if (!video.paused) frame = requestAnimationFrame(tick)
    }
    const watch = () => {
      cancelAnimationFrame(frame)
      tick()
    }
    const ended = () => {
      if (!active) return
      try {
        video.currentTime = active.start
        play(video)
      } catch { fail() }
    }
    const events = ['timeupdate', 'seeking', 'seeked', 'pause', 'loadedmetadata', 'emptied']
    events.forEach(name => video.addEventListener(name, sync))
    video.addEventListener('play', watch)
    video.addEventListener('ended', ended)
    watch()
    return () => {
      cancelAnimationFrame(frame)
      events.forEach(name => video.removeEventListener(name, sync))
      video.removeEventListener('play', watch)
      video.removeEventListener('ended', ended)
    }
  }, [media, active, fail, play])

  const seek = useCallback((target: number, focus = false) => {
    const video = media.current
    if (!video || !inClip(target, video.duration)) return
    setActive(null)
    setFailed(false)
    try {
      video.pause()
      video.currentTime = target
      setTime(video.currentTime)
      if (focus) {
        slider.current?.focus({ preventScroll: true })
        video.closest('.fencing-video')?.scrollIntoView({ block: 'nearest' })
      }
    } catch { fail() }
  }, [media, fail])
  useImperativeHandle(seekRef, () => (seconds, focusVideo = true) => seek(seconds, focusVideo), [seek])

  function move(by: number) {
    const video = media.current
    if (video && positive(video.duration)) seek(boundedStep(video.currentTime, by, video.duration))
  }

  function toggleLoop() {
    const video = media.current
    if (active) {
      setActive(null)
      return
    }
    if (!video || !range) return
    try {
      video.currentTime = range.start
      setActive(range)
      play(video)
    } catch { fail() }
  }

  const amount = `${number(1000 * delta, 2)} ms`
  const backward = `${t('Step back', 'Retroceder', 'Indietro')} ${amount}`
  const forward = `${t('Step forward', 'Avanzar', 'Avanti')} ${amount}`
  return <div className="video-tools" role="group" aria-label={t('Precision playback', 'Reproducción precisa', 'Riproduzione precisa')}>
    <div className="video-clock">
      <span><strong>{label(time)}</strong> / {label(duration)}</span>
      <span>{[size, positive(fps) && `${number(fps, 3)} fps`].filter(Boolean).join(' · ')}</span>
    </div>
    <div className="video-scrub">
      <button type="button" aria-label={backward} title={backward} disabled={!duration || time <= 0} onClick={() => move(-delta)}>
        <ChevronLeft size={18} aria-hidden="true" />
      </button>
      <div className="video-rail">
        <div aria-hidden="true">
          {duration && range && <span className="video-range" data-active={!!active}
            style={{ left: `${100 * range.start / duration}%`, width: `${100 * (range.end - range.start) / duration}%` }} />}
          {duration && hasEvent && <span className="video-event" style={{ left: `${100 * eventTime / duration}%` }} />}
        </div>
        <input ref={slider} type="range" min={0} max={duration ?? 1} step={.001} disabled={!duration}
          value={duration ? Math.min(time, duration) : 0} aria-describedby={hint}
          aria-label={t('Playback position', 'Posición del vídeo', 'Posizione del video')}
          aria-valuetext={`${label(time)} / ${label(duration)}`}
          aria-keyshortcuts="ArrowLeft ArrowRight Shift+ArrowLeft Shift+ArrowRight Space"
          onChange={event => seek(event.currentTarget.valueAsNumber)}
          onKeyDown={event => {
            if (event.altKey || event.metaKey || event.ctrlKey) return
            if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
              event.preventDefault()
              move((event.key === 'ArrowRight' ? 1 : -1) * (event.shiftKey ? 1 : delta))
            } else if (event.key === ' ') {
              event.preventDefault()
              const video = media.current
              if (!video || event.repeat) return
              if (video.paused) play(video)
              else video.pause()
            }
          }} />
      </div>
      <button type="button" aria-label={forward} title={forward} disabled={!duration || time >= duration} onClick={() => move(delta)}>
        <ChevronRight size={18} aria-hidden="true" />
      </button>
    </div>
    <span id={hint} className="video-keys">{t('Arrows step · Shift + arrows move 1 s · Space plays or pauses', 'Flechas para dar pasos · Mayús + flechas para saltar 1 s · Espacio para reproducir o pausar', 'Frecce per i passi · Maiusc + frecce per saltare 1 s · Spazio per riprodurre o mettere in pausa')}</span>
    <div className="video-settings">
      <label>{t('Speed', 'Velocidad', 'Velocità')}
        <select value={rate} onChange={event => {
          const video = media.current
          if (!video) return
          setFailed(false)
          try {
            video.playbackRate = Number(event.target.value)
            setRate(video.playbackRate)
          } catch { fail() }
        }}>
          {(speeds.includes(rate) ? speeds : [...speeds, rate]).map(value => <option key={value} value={value}>{number(value)}×</option>)}
        </select>
      </label>
      <label>{t('Step', 'Paso', 'Passo')}
        <select value={interval} onChange={event => setStep(event.target.value)}>
          {[10, 40, 100, 500, 1000].map(ms => <option value={ms} key={ms}>{number(ms, 0)} ms</option>)}
          {positive(fps) && <option value="frame">{t('≈ 1 frame', '≈ 1 fotograma', '≈ 1 fotogramma')}</option>}
        </select>
      </label>
      <button type="button" aria-expanded={showLoop} aria-controls={loopId} data-active={!!active} onClick={() => setShowLoop(!showLoop)}
        aria-label={active ? t('A–B loop active', 'Bucle A–B activo', 'Ciclo A–B attivo') : t('A–B loop controls', 'Controles del bucle A–B', 'Controlli del ciclo A–B')}>
        <Repeat2 size={16} aria-hidden="true" /> A–B{active && ' ✓'}
      </button>
    </div>
    <div id={loopId} className="video-loop" hidden={!showLoop}>
      <button type="button" disabled={!duration || time >= duration} onClick={() => {
        const value = media.current?.currentTime ?? time
        setActive(null)
        setA(value)
        if (b != null && b <= value) setB(null)
      }}>{t('Start', 'Inicio', 'Inizio')} A · {label(a)}</button>
      <button type="button" disabled={a == null || time <= a} onClick={() => {
        setActive(null)
        setB(media.current?.currentTime ?? time)
      }}>{t('End', 'Fin', 'Fine')} B · {label(b)}</button>
      <button type="button" aria-pressed={!!active} disabled={!range} onClick={toggleLoop}>
        {active ? t('Stop looping', 'Salir del bucle', 'Esci dal ciclo') : t('Play loop', 'Repetir tramo', 'Ripeti tratto')}
      </button>
      <button type="button" disabled={a == null && b == null} onClick={() => {
        setA(null)
        setB(null)
        setActive(null)
      }}>{t('Clear marks', 'Borrar marcas', 'Cancella marcatori')}</button>
    </div>
    {hasEvent && <div className="video-clock">
      <button type="button" onClick={() => seek(eventTime)}>{t('Event', 'Evento', 'Evento')} · {label(eventTime)}</button>
      <span>Δ {number((time - eventTime) * 1000, 0, { signDisplay: 'exceptZero' })} ms</span>
    </div>}
    {failed && <div className="video-fallback">
      <p role="alert">{t('Use the native controls or reload the clip.', 'Usa los controles nativos o recarga el clip.', 'Usa i controlli nativi o ricarica la clip.')}</p>
      <button type="button" onClick={() => { setFailed(false); media.current?.load() }}>
        {t('Reload video', 'Recargar vídeo', 'Ricarica video')}
      </button>
    </div>}
  </div>
}
