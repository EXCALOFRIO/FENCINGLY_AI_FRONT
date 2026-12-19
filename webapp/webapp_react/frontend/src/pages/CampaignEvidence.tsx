import { useMemo, useState } from 'react'
import { ChevronLeft, ChevronRight } from 'lucide-react'
import { useI18n } from '../lib/i18n'
import { PoseView } from '../components/analysis/PoseView'
import { clock } from '../components/review-time'
import { bladeFrames, bladeSegmentsAt, metricAvailable, type Clip, type Model } from '../lib/campaign'
import type { PoseData } from '../lib/analysis'

function poseData(clip: Clip): PoseData | null {
  if (!clip.pose) return null
  // Pares de hombros, codos, muñecas, caderas, rodillas y tobillos, en ese orden.
  return {
    space: 'image_pixels', width: clip.pose.width, height: clip.pose.height,
    links: [[0, 1], [0, 2], [2, 4], [1, 3], [3, 5], [0, 6], [1, 7], [6, 7], [6, 8], [8, 10], [7, 9], [9, 11]],
    frames: clip.pose.frames.map(([left, right], i) => {
      const k = clip.serie[i][0]
      const observed: [boolean, boolean] = [left.some(p => p[2] != null), right.some(p => p[2] != null)]
      return { t: k / clip.fps, left, right, observed, supported: observed, segment: clip.cortes?.filter(c => c <= k).length ?? 0 }
    }),
  }
}

type TrackProps = { clip: Clip; frame: number; onMove: (k: number) => void }

function BladeNavigator({ clip, frame, onMove }: TrackProps) {
  const { t, number, locale } = useI18n()
  const frames = useMemo(() => bladeFrames(clip), [clip])
  const h = clip.hoja
  if (!h) return null
  const current = frames.includes(frame)
  const next = frames.find(k => k > frame)
  const following = frames.findIndex(k => k >= frame)
  const previous = frames[(following < 0 ? frames.length : following) - 1]
  const sides = [t('Left', 'Izquierda', 'Sinistra'), t('Right', 'Derecha', 'Destra')]
  return <section className="campaign-blade space-y-2 text-xs">
    <h4 className="font-semibold">{current
      ? t('Experimental visual candidate · unconfirmed', 'Candidato visual experimental · sin confirmar', 'Candidato visivo sperimentale · non confermato')
      : t('Blade · experimental visual analysis', 'Hoja · análisis visual experimental', 'Lama · analisi visiva sperimentale')}</h4>
    {frames.length > 0 ? <>
      <p>{t('Hypothetical hand. Gold segments only in the exact frame. No attribution of ownership, tip, contact or priority.',
        'Mano hipotética. Trazos dorados solo en el fotograma exacto. No indican propiedad, punta, contacto ni prioridad.',
        'Mano ipotetica. Tratti dorati solo nel fotogramma esatto. Non indicano proprietà, punta, contatto o priorità.')}</p>
      {!current && <p className="muted">{t('No trace in this frame.', 'Sin trazo en este fotograma.', 'Nessun tratto in questo fotogramma.')}</p>}
      <div className="campaign-blade-nav">
        <button type="button" className="btn-ghost !p-2" aria-label={t('Previous trace', 'Trazo anterior', 'Tratto precedente')}
          disabled={previous == null} onClick={() => onMove(previous)}><ChevronLeft size={18} /></button>
        <select className="input" aria-label={t('Frames with traces', 'Fotogramas con trazos', 'Fotogrammi con tratti')}
          value={current ? frame : ''} onChange={event => onMove(Number(event.target.value))}>
          <option value="" disabled>{t('Go to trace', 'Ir a trazo', 'Vai al tratto')} · {number(frames.length, 0)}</option>
          {frames.map(k => <option key={k} value={k}>{number(k, 0)} · {clock(k / clip.fps, locale)}</option>)}
        </select>
        <button type="button" className="btn-ghost !p-2" aria-label={t('Next trace', 'Trazo siguiente', 'Tratto successivo')}
          disabled={next == null} onClick={() => next != null && onMove(next)}><ChevronRight size={18} /></button>
      </div>
    </> : <p>{h.desde == null
      ? t('No analysis window.', 'Sin ventana de análisis.', 'Nessuna finestra di analisi.')
      : t('No traces exported. This does not rule out a blade.', 'Sin trazos exportados. No descarta la presencia de una hoja.', 'Nessun tratto esportato. Non si esclude la presenza di una lama.')}</p>}
    {h.desde != null && <details className="muted">
      <summary>{t('Analysis window', 'Ventana de análisis', 'Finestra di analisi')} · {h.desde}–{h.hasta}</summary>
      <p>{t('Frames evaluated', 'Fotogramas evaluados', 'Fotogrammi valutati')}</p>
      {h.manos.map((hand, i) => <p key={i}>{sides[i]} · {number(h.evaluados[i], 0)} · {hand
        ? `${t('Hypothetical hand', 'Mano hipotética', 'Mano ipotetica')} ${hand.raiz}${hand.dudosa ? ` (${t('uncertain', 'dudosa', 'incerta')})` : ''}`
        : t('No hand hypothesis', 'Sin hipótesis de mano', 'Nessuna ipotesi sulla mano')}</p>)}
      <p>{t('Shared frames discarded', 'Cuadros compartidos descartados', 'Fotogrammi condivisi scartati')} · {number(h.compartidos, 0)}</p>
    </details>}
  </section>
}

export function Track({ clip, index, frame, onMove }: TrackProps & { index: number }) {
  const { t, number, locale } = useI18n()
  const [preferMetric, setMetric] = useState(clip.escala_publicable)
  const available = metricAvailable(clip, index)
  const metric = preferMetric && available
  const pose = useMemo(() => poseData(clip), [clip])
  const [showPose, setShowPose] = useState(true)
  const sample = clip.serie[index]
  const offset = sample[0] - frame
  const segments = useMemo(() => offset === 0 && clip.hoja ? bladeSegmentsAt(clip, frame) : undefined, [clip, frame, offset])
  const trace = clip.procedencia[index]
  const time = clock(sample[0] / clip.fps, locale)
  const sides = [t('Left', 'Izquierda', 'Sinistra'), t('Right', 'Derecha', 'Destra')]
  const unknown = t('Missing', 'Ausente', 'Assente')
  const measured = t('Measured', 'Medida', 'Misurata')
  const interpolated = t('Interpolated', 'Interpolada', 'Interpolata')
  const origin: Record<number, string> = {
    [-1]: unknown, 0: t('Observed', 'Observado', 'Osservato'), 1: interpolated,
    2: t('Held', 'Última pose retenida', 'Ultima posa mantenuta'),
    3: t('Re-detected', 'Redetectado', 'Rilevato di nuovo'),
    4: t('Box fallback', 'Respaldo de caja', 'Ripiego sul riquadro'),
  }
  return <div className="space-y-4">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h3 className="font-semibold">{t('Positions', 'Posiciones', 'Posizioni')}</h3>
      <div className="campaign-toggle">
        {pose && <button type="button" aria-pressed={showPose} onClick={() => setShowPose(!showPose)}>{t('Pose', 'Pose', 'Posa')}</button>}
        <button type="button" aria-pressed={!metric} onClick={() => setMetric(false)}>{t('Image', 'Imagen', 'Immagine')} · %</button>
        <button type="button" aria-pressed={metric} disabled={!available} onClick={() => setMetric(true)}>{t('Piste', 'Pista', 'Pedana')} · m</button>
      </div>
    </div>
    <div className="campaign-sample" data-exact={offset === 0}>
      <label className="block min-w-0 flex-1">
        <span className="text-xs">
          {t('Sample frame', 'Fotograma de la muestra', 'Fotogramma del campione')} {number(sample[0], 0)} · {time}
        </span>
        <input className="block min-h-11 w-full accent-[var(--arena-accent)]" type="range" min={0} max={clip.serie.length - 1}
          value={index} disabled={clip.serie.length < 2} aria-valuetext={`${sample[0]} · ${time}`}
          onChange={e => onMove(clip.serie[e.currentTarget.valueAsNumber][0])} />
      </label>
      {offset !== 0 && <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <span>{t('No exact sample. Showing nearest in this shot', 'Sin muestra exacta. Se muestra la más próxima del plano', 'Nessun campione esatto. Mostrato il più vicino nell’inquadratura')}
          {' · '}{number(offset * 1000 / clip.fps, 1, { signDisplay: 'exceptZero' })} ms</span>
        <button type="button" className="btn-ghost" onClick={() => onMove(sample[0])}>{t('Go to sample', 'Ir a la muestra', 'Vai al campione')}</button>
      </div>}
    </div>
    {pose && showPose && <div className="replay space-y-2">
      {clip.hoja && <BladeNavigator clip={clip} frame={frame} onMove={onMove} />}
      <PoseView pose={pose} time={sample[0] / clip.fps} fps={clip.fps} pixelSegments={segments} />
      <p className="muted text-xs">{t('Observed joints', 'Articulaciones observadas', 'Articolazioni osservate')} · {time}
        {!!segments?.length && <> · {t('Candidate segments', 'Segmentos candidatos', 'Segmenti candidati')}: {number(segments.length, 0)}</>}</p>
    </div>}
    {trace[4] && !clip.escala_publicable && <p className="campaign-note">{t('Experimental calibration. Positions use image width. See Sources and checks for details.', 'Calibración experimental. Las posiciones usan el ancho de imagen. Consulta Fuentes y controles para ver el detalle.', 'Calibrazione sperimentale. Le posizioni usano la larghezza dell’immagine. Consulta Fonti e controlli per i dettagli.')}</p>}
    {!trace[4] && <p className="muted text-xs">{t('No reliable homography in this sample', 'Sin homografía fiable en esta muestra', 'Omografia non affidabile in questo campione')}</p>}
    <div className="campaign-strip" aria-hidden="true">
      {(metric ? [-7, -5, -2, 0, 2, 5, 7] : [0, 25, 50, 75, 100]).map(value =>
        <div key={value} className="campaign-mark" style={{ left: (metric ? (value + 7) * 100 / 14 : value) + '%' }}><span>{value}</span></div>)}
      {sides.map((side, j) => {
        const x = sample[(metric ? 3 : 1) + j]
        if (x === null) return null
        const left = metric ? (x + 7) * 100 / 14 : x
        if (left < 0 || left > 100) return null
        return <span key={side} className="campaign-marker" data-side={j} data-fill={metric && sample[5 + j] === 1} style={{ left: left + '%' }}>
          {side[0]}
        </span>
      })}
    </div>
    <div className="grid gap-3 sm:grid-cols-2">
      {sides.map((side, j) => {
        const status = sample[5 + j]
        const value = sample[(metric ? 3 : 1) + j]
        const measurement = metric && status === 1 ? interpolated : measured
        return <div key={side} className="campaign-side" data-side={j}>
          <h4 className="text-sm font-semibold">{side} · {clip.tiradores[j] || '—'}</h4>
          <div className="my-1 text-sm">{value == null ? unknown : <><b>{number(value, metric ? 3 : 2)} {metric ? 'm' : '%'}</b> · {measurement}</>}</div>
          <p className="muted text-xs">{t('Pose', 'Pose', 'Posa')} · {origin[Number(trace[j])]}</p>
          <p className="muted text-xs">{t('Foot support', 'Apoyo', 'Appoggio')} · {origin[Number(trace[2 + j])]}</p>
          {!metric && (trace[4] || status === 1) && <p className="muted text-xs">{t('Piste position', 'Posición en pista', 'Posizione in pedana')} · {status === 1 ? interpolated : status === 0 ? measured : unknown}</p>}
        </div>
      })}
    </div>
    <p className="muted text-xs leading-relaxed">{metric
      ? t('Distance along the piste from its centre. A dashed marker is an interpolated position.', 'Distancia longitudinal desde el centro de la pista. El borde discontinuo indica interpolación.', 'Distanza longitudinale dal centro della pedana. Il bordo tratteggiato indica interpolazione.')
      : t('Centre of the observed body box as a percentage of image width.', 'Centro de la caja corporal observada en porcentaje del ancho de imagen.', 'Centro del riquadro del corpo osservato in percentuale della larghezza dell’immagine.')}</p>
  </div>
}

export function Estimate({ clip, model }: { clip: Clip; model: Model | null }) {
  const { t, number, term } = useI18n()
  const pred = clip.estimacion
  const test = model?.prueba
  const reasons: Record<string, string> = {
    sin_modelo: t('No model loaded', 'Sin modelo cargado', 'Nessun modello caricato'),
    una_luz: t('One light only', 'Una sola luz', 'Una sola luce'),
    movimiento_insuficiente: t('Insufficient observed motion', 'Movimiento observado insuficiente', 'Movimento osservato insufficiente'),
    baja_confianza: t('Below the confidence threshold', 'Confianza inferior al umbral', 'Confidenza sotto la soglia'),
    sin_luces: t('No lights detected', 'Sin luces detectadas', 'Nessuna luce rilevata'),
    ambiguas: t('Ambiguous signals', 'Señales ambiguas', 'Segnali ambigui'),
    validacion_insuficiente: t('Insufficient validation', 'Validación insuficiente', 'Validazione insufficiente'),
  }
  const left = t('Left', 'Izquierda', 'Sinistra')
  const right = t('Right', 'Derecha', 'Destra')
  const sides: Record<string, string> = {
    left, right, fotl: left, fotr: right, double: t('Double', 'Doble', 'Doppia'),
    neither: t('Neither', 'Ninguno', 'Nessuno'),
  }
  const splits: Record<string, string> = {
    entrenamiento: t('Training', 'Entrenamiento', 'Addestramento'),
    prueba: t('Test', 'Prueba', 'Test'),
    validacion: t('Validation', 'Validación', 'Validazione'),
  }
  const percent = (v: number) => number(v, 1, { style: 'percent' })
  return <section className="arena-panel campaign-card space-y-3 text-sm">
    <h3 className="font-semibold">{t('Catalogue and model', 'Catálogo y modelo', 'Catalogo e modello')}</h3>
    <div className="campaign-stats">
      <div><span>{t('Catalogue point', 'Punto del catálogo', 'Punto del catalogo')}</span><b>{clip.punto ? sides[clip.punto] : '—'}</b></div>
      <div><span>{t('Annotated start', 'Inicio anotado', 'Inizio annotato')}</span><b>{clip.inicio ? sides[clip.inicio] : '—'}</b></div>
      <div><span>{t('Annotated zone', 'Zona anotada', 'Zona annotata')}</span><b>{clip.zona_humana ? term(clip.zona_humana) : '—'}</b></div>
      <div><span>{t('Score L / R', 'Marcador I / D', 'Punteggio S / D')}</span><b>{clip.marcador.map(score => score == null ? '—' : number(score, 0)).join(' / ')}</b></div>
    </div>
    <h4 className="arena-kicker">{model?.objetivo === 'prioridad' ? t('Experimental priority estimate', 'Estimación experimental de prioridad', 'Stima sperimentale della priorità')
      : t('Experimental point estimate', 'Estimación experimental del punto', 'Stima sperimentale del punto')}</h4>
    <p>{pred.lado ? sides[pred.lado] : <>{t('Abstained', 'Abstención', 'Astensione')} · {reasons[pred.motivo] || pred.motivo}</>}</p>
    {pred.confianza != null && model && <p>{t('Confidence / threshold', 'Confianza / umbral', 'Confidenza / soglia')} · {percent(pred.confianza)} / {percent(model.umbral)}</p>}
    {model && test && <div className="muted space-y-1 text-xs">
      <p>{model.tipo === 'serie' ? t('Pose sequence', 'Secuencia de poses', 'Sequenza di pose') : t('Motion and lights · 500 ms', 'Movimiento y luces · 500 ms', 'Movimento e luci · 500 ms')}
        {clip.grupo && <> · {t('Tournament split', 'Partición del torneo', 'Partizione torneo')} · {splits[clip.grupo] ?? clip.grupo}</>}</p>
      <p>{t('Held-out correct predictions', 'Aciertos en prueba', 'Previsioni corrette nel test')} · {number(test.aciertos, 0)} / {number(test.n, 0)}</p>
      <p>{t('Coverage', 'Cobertura', 'Copertura')} · {number(test.aceptados, 0)} / {number(test.n, 0)} · {t('Correct among accepted', 'Aciertos entre aceptados', 'Corretti tra gli accettati')} · {number(test.aciertos_aceptados, 0)} / {number(test.aceptados, 0)}</p>
    </div>}
  </section>
}

export function ClipEvidence({ clip }: { clip: Clip }) {
  const { t, number } = useI18n()
  const readings = {
    dos: t('Two lights', 'Dos luces', 'Due luci'),
    left: t('Left light only', 'Solo luz izquierda', 'Solo luce sinistra'),
    right: t('Right light only', 'Solo luz derecha', 'Solo luce destra'),
    sin_luces: t('No lights', 'Sin luces', 'Nessuna luce'),
    ambiguas: t('Ambiguous lights', 'Luces ambiguas', 'Luci ambigue'),
  }
  const checks = clip.controles
  const labels = [t('Left', 'Izquierda', 'Sinistra'), t('Right', 'Derecha', 'Destra')]
  const observed = (count: number) => number(count, 0) + ' / ' + number(clip.utiles, 0)
  const percent = (value: number) => number(value, 1, { style: 'percent' })
  function check(value?: boolean | null) {
    if (value == null) return '—'
    return value ? t('Pass', 'Cumple', 'Superato') : t('Fail', 'Falla', 'Non superato')
  }
  return <>
    <section className="arena-panel campaign-card space-y-4 text-sm">
      <h3 className="font-semibold">{readings[clip.lectura]}</h3>
      <h4 className="arena-kicker">{t('Both fencers · previous 2 s', 'Ambos tiradores · 2 s previos', 'Entrambi gli schermidori · 2 s precedenti')}</h4>
      <div className="campaign-stats">
        <div><span>{t('Body coverage', 'Cobertura corporal', 'Copertura del corpo')}</span><b>{clip.ancla == null ? '—' : percent(clip.fraccion_observada)}</b></div>
        <div><span>{t('Hand coverage', 'Cobertura de manos', 'Copertura delle mani')}</span><b>{clip.ancla == null ? '—' : percent(clip.fraccion_manos)}</b></div>
      </div>
      {clip.ancla != null && clip.avance_anchos_s && <details className="campaign-quality">
        <summary>{t('Approach in the last 500 ms · image widths/s', 'Acercamiento en los últimos 500 ms · anchos de imagen/s', 'Avvicinamento negli ultimi 500 ms · larghezze immagine/s')}</summary>
        <p className="mt-1 font-medium">{clip.avance_anchos_s.map((speed, side) => labels[side] + ' ' + (speed == null ? '—' : number(speed, 3))).join(' · ')}</p>
      </details>}
      <h4 className="arena-kicker">{t('Usable frames · whole clip', 'Fotogramas útiles · clip completo', 'Fotogrammi utilizzabili · intero clip')}</h4>
      <div className="campaign-stats">
        <div><span>{t('Both poses', 'Ambas poses', 'Entrambe le pose')}</span><b>{observed(clip.poses_observadas)}</b></div>
        <div><span>{t('Homography', 'Homografía', 'Omografia')}</span><b>{observed(clip.con_homografia)}</b></div>
        <div><span>{t('Both measured', 'Ambos medidos', 'Entrambi misurati')}</span><b>{observed(clip.pista_medida)}</b></div>
        <div><span>{t('With interpolation', 'Con interpolación', 'Con interpolazione')}</span><b>{observed(clip.pista_interpolada)}</b></div>
      </div>
      <details className="campaign-quality">
        <summary>{t('Sources and checks', 'Fuentes y controles', 'Fonti e controlli')}</summary>
        <dl>
          <dt>{t('Light method', 'Método de luces', 'Metodo luci')}</dt><dd>{clip.via_luz || '—'}</dd>
          <dt>{t('Piste method', 'Método de pista', 'Metodo pedana')}</dt><dd>{clip.via_pista || '—'}</dd>
          <dt>{t('Camera cuts', 'Cortes de plano', 'Cambi di inquadratura')}</dt><dd>{clip.cortes?.filter(k => k > 0).join(', ') || (clip.cortes ? '0' : '—')}</dd>
          <dt>{t('Foot spacing', 'Separación entre pies', 'Distanza tra i piedi')}</dt><dd>{check(checks?.pasa_dpies)}</dd>
          <dt>{t('Transverse range', 'Rango transversal', 'Intervallo trasversale')}</dt><dd>{check(checks?.pasa_transv)}</dd>
          <dt>{t('Piste bounds', 'Límites de pista', 'Limiti della pedana')}</dt><dd>{check(checks?.pasa_fuera)}</dd>
          <dt>{t('Events with measured positions', 'Eventos con posición medida', 'Eventi con posizioni misurate')}</dt>
          <dd>{checks?.eventos_medidos ?? '—'} / {checks?.eventos ?? '—'}</dd>
          <dt>{t('Events eligible for statistics', 'Eventos aptos para estadísticas', 'Eventi idonei per le statistiche')}</dt>
          <dd>{checks?.eventos_publicables ?? '—'} / {checks?.eventos ?? '—'}</dd>
          <dt>{t('Audio', 'Audio', 'Audio')}</dt><dd>{t('Not evaluated', 'Sin evaluar', 'Non valutato')}</dd>
          <dt>SHA-256</dt><dd className="break-all font-mono">{clip.sha256_video || '—'}</dd>
        </dl>
      </details>
    </section>
  </>
}
