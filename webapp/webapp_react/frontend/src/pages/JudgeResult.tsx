import { useMemo, useState, type ReactNode } from 'react'
import { CircleAlert, Film, LocateFixed } from 'lucide-react'
import { Collapsible } from '../components/ui'
import { clock, inClip, positive, reviewTime } from '../components/review-time'
import { finite } from '../lib/analysis'
import { useI18n } from '../lib/i18n'
import type { JudgeResponse } from '../lib/api'
import { decodedWindow, evidenceFrames, failureDetails, frameTime, type Reading } from './judge-review'

type Playback = { duration: number | null; seek: (time: number, origin: HTMLButtonElement) => void }
type Props = Playback & { res: JudgeResponse; reading: Reading }
const sourceText = (value: unknown) => typeof value === 'string' && value.trim() ? value : null

export default function JudgeResult({ res, reading, duration, seek }: Props) {
  const { t, number, term } = useI18n()
  const { side, kind, disagreement, flags, lights, scores } = reading
  const left = t('Left', 'Izquierda', 'Sinistra')
  const right = t('Right', 'Derecha', 'Destra')
  const sideLabel = side === 'left' ? left : right
  const source = sourceText(res.diagnostics?.decision_source)
  const sourceLabel = source === 'detected_single_valid_light'
    ? t('Apparatus signal', 'Señal del aparato', 'Segnale dell’apparecchio')
    : source === 'two_light_model_hypothesis' ? t('Two-light model', 'Modelo de dos luces', 'Modello a due luci')
    : null
  const title = kind === 'signal' ? `${t('Single light', 'Luz única', 'Luce singola')} · ${sideLabel}`
    : kind === 'model' ? `${t('Model hypothesis', 'Hipótesis del modelo', 'Ipotesi del modello')} · ${sideLabel}`
    : kind === 'conflict' ? t('Inconsistent evidence', 'Evidencia incoherente', 'Evidenze incoerenti')
    : t('No decision', 'Sin decisión', 'Nessuna decisione')
  const explanation = kind === 'signal'
    ? t('The apparatus suggests one side. A referee must verify whether the signal counts.', 'El aparato señala un lado. El árbitro debe comprobar si la señal es válida.', 'L’apparecchio indica un lato. Spetta all’arbitro verificare la validità del segnale.')
    : kind === 'conflict'
    ? t('The source and the recorded evidence do not agree. Check the clip and the diagnostics.', 'La fuente y la evidencia registrada discrepan. Revisa el clip y el diagnóstico.', 'La fonte e le evidenze registrate discordano. Controlla la clip e la diagnostica.')
    : lights.count === 2 && res.weapon === 'epee'
    ? t('Two signals in épée require human review of the context.', 'Dos señales en espada requieren revisar el contexto de la acción.', 'Due segnali nella spada richiedono una verifica del contesto dell’azione.')
    : lights.count === 2
    ? t('Two lights. The order of the signals alone cannot establish priority.', 'Dos luces. El orden de las señales por sí solo no determina la prioridad.', 'Due luci. Il solo ordine dei segnali non stabilisce la priorità.')
    : lights.count === 0
    ? t('No valid light was detected. Check the original scoreboard.', 'No se detectó ninguna luz válida. Revisa el marcador original.', 'Nessuna luce valida rilevata. Controlla il tabellone originale.')
    : t('The server withheld a reading. Review the evidence manually.', 'El servidor se abstuvo. Revisa la evidencia manualmente.', 'Il server si è astenuto. Verifica manualmente le evidenze.')
  const audio = res.diagnostics?.audio_present
  const unavailable = t('Not reported', 'Sin datos', 'Non indicato')
  const rule = sourceText(res.reglas)
  const details = failureDetails(res)
  const bounds = decodedWindow(res.window)
  const percent = (value: number | null) => number(value, 1, { style: 'percent' })
  const timings = {
    luces_s: t('Lights', 'Luces', 'Luci'), poses_s: t('Poses', 'Poses', 'Pose'), audio_s: t('Audio', 'Audio', 'Audio'),
    modelo_s: t('Model', 'Modelo', 'Modello'), reglas_s: t('Rules', 'Reglas', 'Regole'),
  }

  return <div className="judge-result arena-panel" data-judge-result data-reading-source={source || 'unknown'}>
    <header className="judge-verdict" data-kind={kind}>
      <p className="arena-kicker">{t('Assisted reading · referee review required', 'Lectura asistida · requiere revisión arbitral', 'Lettura assistita · verifica arbitrale necessaria')}</p>
      <h2>{title}</h2>
      <p>{explanation}</p>
    </header>
    {disagreement && <p className="judge-warning"><CircleAlert size={17} aria-hidden="true" />
      {t('The experimental rules disagree with the reading. Compare the explanation with the original clip.', 'Las reglas experimentales discrepan de la lectura. Contrasta la explicación con el vídeo original.', 'Le regole sperimentali discordano dalla lettura. Confronta la spiegazione con il video originale.')}
    </p>}
    <section className="judge-block">
      <h3>{t('Evidence quality', 'Calidad de la evidencia', 'Qualità delle evidenze')}</h3>
      <p className="judge-hint judge-coverage">
        {t('Coverage measures the share of frames with a tracked fencer.', 'La cobertura indica en qué proporción de fotogramas se siguió a cada tirador.', 'La copertura indica in quale quota di fotogrammi è stato seguito ciascuno schermidore.')}
        {bounds && ` ${t('Window', 'Ventana', 'Finestra')} · ${number(bounds.end - bounds.start, 0)} ${t('frames', 'fotogramas', 'fotogrammi')}.`}
      </p>
      <dl className="judge-data">
        <Metric label={t('Left pose coverage', 'Cobertura izquierda', 'Copertura a sinistra')}>{percent(reading.coverage[0])}</Metric>
        <Metric label={t('Right pose coverage', 'Cobertura derecha', 'Copertura a destra')}>{percent(reading.coverage[1])}</Metric>
        <Metric label={t('Supported time samples', 'Muestras temporales con soporte', 'Campioni temporali supportati')}>{percent(reading.supported)}</Metric>
        <Metric label={t('Audio features', 'Rasgos de audio', 'Caratteristiche audio')}>
          {audio === true ? t('Available', 'Disponibles', 'Disponibili') : audio === false ? t('Unavailable', 'No disponibles', 'Non disponibili') : unavailable}
        </Metric>
      </dl>
      <QualityNotes reading={reading} res={res} />
      {flags.length > 0 && <details className="judge-record">
        <summary>{t('Source warnings', 'Avisos de la fuente', 'Avvisi della fonte')} · {number(flags.length, 0)}</summary>
        <ul>{flags.map(flag => <li key={flag}>{flag}</li>)}</ul>
      </details>}
    </section>
    <Signals res={res} reading={reading} duration={duration} seek={seek} />
    <Frames res={res} reading={reading} duration={duration} seek={seek} />
    <Collapsible title={t('Experimental FIE rules', 'Reglas FIE experimentales', 'Regole FIE sperimentali')}
      defaultOpen={disagreement} right={rule && <span>{term(rule)}</span>}>
      {res.diagnostics?.rules_signal_disagreement === false && !disagreement && <p className="judge-hint">
        {t('The rules agree with the signal. Both readings still require review.', 'Las reglas coinciden con la señal. Ambas lecturas requieren revisión.', 'Le regole concordano con il segnale. Entrambe le letture richiedono verifica.')}
      </p>}
      <p className="judge-hint">{t('Original source text. Timing overlap alone cannot establish simultaneity or priority.', 'Texto original de la fuente. El solapamiento temporal por sí solo no establece simultaneidad ni prioridad.', 'Testo originale della fonte. La sola sovrapposizione temporale non stabilisce simultaneità o priorità.')}</p>
      {sourceText(res.como) && <p className="judge-method">{res.como}</p>}
      <pre className="judge-source-text">{sourceText(res.explicacion_reglas) || t('No explanation supplied.', 'Sin explicación disponible.', 'Nessuna spiegazione disponibile.')}</pre>
      {sourceText(res.reglas_confianza) && <p className="judge-hint">{t('Uncalibrated source label', 'Etiqueta de la fuente sin calibrar', 'Etichetta della fonte non calibrata')} · {res.reglas_confianza}</p>}
    </Collapsible>
    {scores.some(finite) && <Collapsible title={t('Model scores', 'Puntuaciones del modelo', 'Punteggi del modello')}>
      <dl className="judge-data">
        <Metric label={`${left} · p_left`}>{number(scores[0], 4)}</Metric>
        <Metric label={`${right} · p_right`}>{number(scores[1], 4)}</Metric>
      </dl>
      <p className="judge-hint">{t('These uncalibrated scores cannot tell you how often this reading is correct.', 'Estas puntuaciones sin calibrar no indican la probabilidad de acierto de la lectura.', 'Questi punteggi non calibrati non indicano la probabilità che la lettura sia corretta.')}</p>
    </Collapsible>}
    {reading.samples.some(point => point.w != null) ? <Attention res={res} reading={reading} duration={duration} seek={seek} />
      : lights.count === 2 && <p className="judge-hint judge-block">{t('No temporal attention samples available.', 'Sin muestras de atención temporal disponibles.', 'Nessun campione di attenzione temporale disponibile.')}</p>}
    <Collapsible title={t('Technical evidence', 'Evidencia técnica', 'Evidenze tecniche')}>
      <dl className="judge-data">
        <Metric label={t('Source clip', 'Clip de la fuente', 'Clip della fonte')}>{sourceText(res.clip) || unavailable}</Metric>
        <Metric label={t('Declared weapon', 'Arma declarada', 'Arma dichiarata')}>
          {res.weapon === 'foil' ? t('Foil', 'Florete', 'Fioretto') : res.weapon === 'epee' ? t('Épée', 'Espada', 'Spada') : t('Sabre', 'Sable', 'Sciabola')}
        </Metric>
        <Metric label={t('Reading source', 'Origen de la lectura', 'Origine della lettura')}>{sourceLabel || source || unavailable}</Metric>
        <Metric label={t('Model', 'Modelo', 'Modello')}>
          {res.model_loaded === true ? t('Loaded', 'Cargado', 'Caricato') : res.model_loaded === false ? t('Unavailable', 'No disponible', 'Non disponibile') : unavailable}
        </Metric>
        {finite(res.elapsed_s) && res.elapsed_s >= 0 && <Metric label={t('Server time', 'Tiempo del servidor', 'Tempo del server')}>{number(res.elapsed_s)} s</Metric>}
        {Object.entries(timings).map(([key, label]) => {
          const seconds = res.timings?.[key]
          return finite(seconds) && seconds >= 0 ? <Metric key={key} label={label}>{number(seconds)} s</Metric> : null
        })}
      </dl>
      {details && <Diagnostics details={details} />}
      {kind === 'conflict' && <Original title={t('Inconsistent source values', 'Valores incoherentes de la fuente', 'Valori incoerenti della fonte')}
        value={{ decision: res.decision, luces: res.luces, t_touch_s: res.t_touch_s, p_left: res.p_left, p_right: res.p_right }} />}
      <Original title={t('Apparatus', 'Aparato', 'Apparecchio')} value={res.lights} />
      <Original title={t('Analysis window', 'Ventana de análisis', 'Finestra di analisi')} value={res.window} />
      <Original title={t('Model metadata', 'Metadatos del modelo', 'Metadati del modello')} value={res.model_meta} />
      <p className="judge-hint">{t('Historical model metrics cannot validate an individual reading.', 'Las métricas históricas del modelo no validan una lectura individual.', 'Le metriche storiche del modello non convalidano una singola lettura.')}</p>
    </Collapsible>
  </div>
}

function QualityNotes({ res, reading }: Pick<Props, 'res' | 'reading'>) {
  const { t } = useI18n()
  const { flags, unreliable } = reading
  const has = (...codes: string[]) => codes.some(code => flags.includes(code))
  const notes = [
    has('low_pose_coverage', 'pose_coverage_unknown')
      && t('Limited pose coverage. Check that both fencers stay in view.', 'Cobertura de poses insuficiente o desconocida. Comprueba que ambos tiradores sigan visibles.', 'Copertura delle pose insufficiente o sconosciuta. Verifica che entrambi gli schermidori restino visibili.'),
    has('model_skipped_no_usable_observations') && t('The model could not evaluate this clip. Inspect the frames manually.', 'El modelo no pudo evaluar este clip. Revisa los fotogramas manualmente.', 'Il modello non ha potuto valutare questa clip. Controlla i fotogrammi manualmente.'),
    unreliable && t('Timing is unreliable. Review the original video before comparing samples.', 'Los tiempos son poco fiables. Revisa el vídeo original antes de comparar muestras.', 'I tempi sono poco affidabili. Controlla il video originale prima di confrontare i campioni.'),
    (has('model_rejected') || res.diagnostics?.model_status === 'rejected') && t('The server rejected the model for this review. Check the diagnostics.', 'El servidor rechazó el modelo para esta revisión. Consulta el diagnóstico.', 'Il server ha rifiutato il modello per questa revisione. Controlla la diagnostica.'),
    (res.model_loaded === false || has('model_unavailable')) && t('No model loaded. Only the available signals and rules are shown.', 'Sin modelo cargado. Se muestran las señales y reglas disponibles.', 'Nessun modello caricato. Sono mostrati i segnali e le regole disponibili.'),
    has('model_tie_or_low_confidence') && t('The model tied or fell below its decision threshold.', 'El modelo empató o quedó por debajo del umbral de decisión.', 'Il modello ha dato un pareggio o è rimasto sotto la soglia decisionale.'),
    has('overlay_parcial_replay', 'cortes_de_plano', 'camera_cuts', 'cajas_por_geometria_prior') && t('Check the scoreboard for cuts, missing signals or misplaced overlays.', 'Revisa posibles cortes, señales ausentes o superposiciones desplazadas en el marcador.', 'Controlla eventuali tagli, segnali mancanti o sovrapposizioni spostate sul tabellone.'),
    flags.some(flag => /^dt_\d+ms_supera_bloqueo$/.test(flag)) && t('The detector flagged the gap between lights. Check whether both signals belong to this event.', 'El detector señala un intervalo anómalo entre luces. Comprueba si ambas señales pertenecen al mismo evento.', 'Il rilevatore indica un intervallo anomalo tra le luci. Verifica se entrambi i segnali appartengono allo stesso evento.'),
    has('tocado_en_el_primer_segundo') && t('The event is in the first second. Check whether the clip includes the start of the action.', 'El evento está en el primer segundo. Comprueba si el clip incluye el inicio de la acción.', 'L’evento cade nel primo secondo. Verifica che la clip includa l’inizio dell’azione.'),
    has('rules_unavailable') && t('Experimental rule output is unavailable.', 'Las reglas experimentales no devolvieron una lectura.', 'Le regole sperimentali non hanno restituito una lettura.'),
    has('post_window_truncated') && t('The analysis window ends early after the event.', 'La ventana de análisis se corta poco después del evento.', 'La finestra di analisi si interrompe poco dopo l’evento.'),
    res.diagnostics?.model_status === 'legacy_unverified' && t('The server used an unverified legacy model.', 'El servidor usó un modelo antiguo sin verificar.', 'Il server ha usato un vecchio modello non verificato.'),
  ].filter(Boolean)
  return notes.length ? <ul className="judge-quality">{notes.map(note => <li key={String(note)}>{note}</li>)}</ul> : null
}

function Metric({ label, children }: { label: string; children: ReactNode }) {
  return <div><dt>{label}</dt><dd>{children}</dd></div>
}

function Original({ title, value }: { title: string; value: unknown }) {
  const { t } = useI18n()
  return <details className="judge-record">
    <summary>{title}</summary>
    <pre>{value == null ? t('Not supplied by the source.', 'Sin datos de la fuente.', 'Nessun dato dalla fonte.') : JSON.stringify(value, null, 2)}</pre>
  </details>
}

export function Diagnostics({ details }: { details: NonNullable<ReturnType<typeof failureDetails>> }) {
  const { t } = useI18n()
  return <Original title={t('Original diagnostics', 'Diagnóstico original', 'Diagnostica originale')} value={details} />
}

function Jump({ seconds, seek, children }: { seconds: number; seek: Playback['seek']; children: ReactNode }) {
  return <button type="button" className="judge-jump" onClick={event => seek(seconds, event.currentTarget)}>
    <LocateFixed size={15} aria-hidden="true" />{children}
  </button>
}

function Signals({ res, reading, duration, seek }: Props) {
  const { t, locale, number, term } = useI18n()
  const { lights, event } = reading
  const first = sourceText(res.primera_luz)
  const at = (time: number | null, label: string) => {
    if (time == null) return t('Not reported', 'Sin datos', 'Non indicato')
    if (reading.unreliable || !inClip(time, duration)) return clock(time, locale)
    return <Jump seconds={time} seek={seek}><span className="sr-only">{label} · </span>{clock(time, locale)}</Jump>
  }
  const left = t('Left light · red', 'Luz izquierda · roja', 'Luce sinistra · rossa')
  const right = t('Right light · green', 'Luz derecha · verde', 'Luce destra · verde')
  const eventLabel = t('Declared event', 'Evento declarado', 'Evento dichiarato')
  return <section className="judge-block">
    <h3>{t('Apparatus timing', 'Tiempos del aparato', 'Tempi dell’apparecchio')}</h3>
    <dl className="judge-data">
      <Metric label={eventLabel}>{at(event, eventLabel)}</Metric>
      <Metric label={t('Valid lights', 'Luces válidas', 'Luci valide')}>{number(lights.invalid ? null : lights.count, 0)}</Metric>
      {!lights.invalid && lights.left != null && <Metric label={left}>{at(lights.left, left)}</Metric>}
      {!lights.invalid && lights.right != null && <Metric label={right}>{at(lights.right, right)}</Metric>}
      {!lights.invalid && lights.count === 2 && <>
        <Metric label={t('First light', 'Primera luz', 'Prima luce')}>
          {first === 'same_frame' ? t('Same frame', 'Mismo fotograma', 'Stesso fotogramma') : first ? term(first) : t('Not reported', 'Sin datos', 'Non indicato')}
        </Metric>
        <Metric label={t('Δt · green minus red', 'Δt · verde menos rojo', 'Δt · verde meno rosso')}>
          {finite(res.dt_ms) ? `${number(res.dt_ms, 1, { signDisplay: 'exceptZero' })} ms` : '—'}
        </Metric>
      </>}
    </dl>
    {duration && [event, lights.left, lights.right].some(time => time != null && !inClip(time, duration))
      && <p className="judge-warning">{t('Some signals fall outside this clip. Check the source times.', 'Hay señales fuera del clip. Comprueba los tiempos de la fuente.', 'Alcuni segnali sono fuori dalla clip. Controlla i tempi della fonte.')}</p>}
    <p className="judge-hint">{t('The event marks the detector time. Physical contact and display delay remain unverified.', 'El evento marca el tiempo del detector. El contacto físico y el retardo del marcador están sin verificar.', 'L’evento indica il tempo del rilevatore. Il contatto fisico e il ritardo del tabellone restano da verificare.')}</p>
    {reading.fps != null && <p className="judge-hint">{t('Frame steps use the nominal video rate and are approximate.', 'Los pasos por fotograma usan la frecuencia nominal del vídeo y son aproximados.', 'I passi per fotogramma usano la frequenza nominale del video e sono approssimativi.')}</p>}
  </section>
}

function Frames({ res, reading, duration, seek }: Props) {
  const { t, number, locale } = useI18n()
  const frames = useMemo(() => evidenceFrames(res), [res])
  const [index, setIndex] = useState(0)
  const [failed, setFailed] = useState(false)
  const selected = frames[index]
  const target = selected && frameTime(reading, selected.offset, res.window, duration)
  const label = (offset: number | null) => offset == null
    ? t('Primary frame', 'Fotograma principal', 'Fotogramma principale')
    : offset === 0 ? t('Event', 'Evento', 'Evento')
    : `${number(offset, 0, { signDisplay: 'exceptZero' })} ${t('frames', 'fotogramas', 'fotogrammi')}`
  return <section className="judge-block">
    <h3>{t('Source frames', 'Fotogramas de la fuente', 'Fotogrammi della fonte')}</h3>
    {selected && !failed ? <div className="judge-frame-stage">
      <img key={index} src={selected.png} onError={() => setFailed(true)} decoding="async"
        alt={`${label(selected.offset)} · ${t('Source image with pose overlay', 'Imagen original con poses superpuestas', 'Immagine originale con pose sovrapposte')}`} />
    </div> : <p className="judge-hint judge-frame-empty"><Film size={16} aria-hidden="true" />
      {failed ? t('Frame unavailable. Select another frame or check the original video.', 'Fotograma no disponible. Elige otro o revisa el vídeo original.', 'Fotogramma non disponibile. Scegline un altro o controlla il video originale.')
        : t('The server returned no usable frames.', 'El servidor no devolvió fotogramas utilizables.', 'Il server non ha restituito fotogrammi utilizzabili.')}
    </p>}
    {selected && !failed && <p className="judge-hint judge-overlay">
      {t('Pose overlay · green on the left, red on the right. The scoreboard uses the reverse colours.', 'Poses superpuestas · verde a la izquierda y rojo a la derecha. El marcador usa los colores inversos.', 'Pose sovrapposte · verde a sinistra e rosso a destra. Il tabellone usa i colori inversi.')}
    </p>}
    {frames.length > 1 && <div className="judge-frame-picker" role="group"
      aria-label={t('Frames relative to the event', 'Fotogramas respecto al evento', 'Fotogrammi rispetto all’evento')}>
      {frames.map((frame, position) => <button key={position} type="button" aria-pressed={index === position}
        onClick={() => { setFailed(false); setIndex(position) }}>{label(frame.offset)}</button>)}
    </div>}
    {target != null && !failed && <Jump seconds={target} seek={seek}>
      {t('Find in video', 'Localizar en el vídeo', 'Trova nel video')} · ≈ {clock(target, locale)}
    </Jump>}
    {selected?.offset != null && target == null && !failed && <p className="judge-hint">
      {t('The offset is the one requested from the server. Its position in the video could not be confirmed.', 'El desfase es el que se solicitó al servidor. No se pudo confirmar su posición en el vídeo.', 'Lo scarto è quello richiesto al server. Non è stato possibile confermarne la posizione nel video.')}
    </p>}
  </section>
}

function Attention({ res, reading, duration, seek }: Props) {
  const { t, number, locale } = useI18n()
  const { samples, event, unreliable } = reading
  const [index, setIndex] = useState(() => nearest(0))
  const [expanded, setExpanded] = useState(false)
  const point = samples[index]
  const first = samples[0].t
  const last = samples[samples.length - 1].t
  const valid = samples.filter(sample => sample.w != null)
  const max = valid.reduce((highest, sample) => Math.max(highest, sample.w ?? 0), 0)
  const peak = samples.findIndex(sample => sample.t === res.attention?.peak_t && sample.w === max)
  const position = (time: number) => first === last ? '50%' : `${100 * (time - first) / (last - first)}%`
  const relative = (time: number) => `${number(1000 * time, 0, { signDisplay: 'exceptZero' })} ms`
  const target = unreliable || point.w == null ? null : reviewTime(event, point.t, duration)
  const description = `${relative(point.t)} · ${t('Weight', 'Peso', 'Peso')} ${number(point.w, 4)}`
  const rate = res.attention?.fps

  function nearest(time: number) {
    let closest = 0
    for (let i = 1; i < samples.length; i++) {
      if (Math.abs(samples[i].t - time) < Math.abs(samples[closest].t - time)) closest = i
    }
    return closest
  }

  return <section className="judge-block judge-attention">
    <h3>{t('Temporal attention', 'Atención temporal', 'Attenzione temporale')}</h3>
    <p className="judge-hint">{t('Weights returned', 'Pesos devueltos', 'Pesi restituiti')} · {number(valid.length, 0)} / {number(samples.length, 0)}
      {positive(rate) && ` · ${number(rate, 2)} ${t('samples/s', 'muestras/s', 'campioni/s')}`}
    </p>
    <div className="judge-plot" data-expanded={expanded}>
      <div aria-hidden="true">
        {valid.map((sample, i) => <i key={i} style={{ left: position(sample.t), height: max > 0 ? `${100 * (sample.w ?? 0) / max}%` : 0 }} />)}
        {first <= 0 && last >= 0 && <span className="judge-origin" style={{ left: position(0) }} />}
        <span className="judge-cursor" style={{ left: position(point.t) }} />
      </div>
      <input type="range" min={first} max={last} step={.001} value={point.t} disabled={first === last}
        aria-label={t('Attention sample relative to event', 'Muestra de atención respecto al evento', 'Campione di attenzione rispetto all’evento')}
        aria-valuetext={description} onChange={event => setIndex(nearest(event.currentTarget.valueAsNumber))}
        onKeyDown={event => {
          const backwards = event.key === 'ArrowLeft' || event.key === 'ArrowDown'
          if (!backwards && event.key !== 'ArrowRight' && event.key !== 'ArrowUp') return
          event.preventDefault()
          setIndex(Math.max(0, Math.min(samples.length - 1, index + (backwards ? -1 : 1))))
        }} />
    </div>
    <div className="judge-axis" aria-hidden="true"><span>{relative(first)}</span><span>{relative(last)}</span></div>
    <output aria-live="off">{description}</output>
    <div className="judge-frame-picker">
      {target != null && <Jump seconds={target} seek={seek}>{t('Video', 'Vídeo', 'Video')} · {clock(target, locale)}</Jump>}
      {peak >= 0 && <button type="button" onClick={() => setIndex(peak)}>{t('Peak weight', 'Peso máximo', 'Peso massimo')}</button>}
      <button type="button" aria-pressed={expanded} onClick={() => setExpanded(!expanded)}>
        {expanded ? t('Collapse chart', 'Reducir gráfico', 'Riduci grafico') : t('Expand chart', 'Ampliar gráfico', 'Espandi grafico')}
      </button>
    </div>
    <p className="judge-hint">{t('Select a bar to inspect its time relative to the event. Heights show internal weights relative to the peak. Gaps stay empty.', 'Selecciona una barra para ver su tiempo respecto al evento. La altura muestra el peso interno respecto al máximo. Los huecos se dejan vacíos.', 'Seleziona una barra per vedere il tempo rispetto all’evento. L’altezza mostra il peso interno rispetto al massimo. Le lacune rimangono vuote.')}</p>
    <p className="judge-hint">{t('Weights are dimensionless. They measure neither confidence nor priority.', 'Los pesos son adimensionales. No miden la confianza ni la prioridad.', 'I pesi sono adimensionali. Non misurano la confidenza né la priorità.')}</p>
  </section>
}
