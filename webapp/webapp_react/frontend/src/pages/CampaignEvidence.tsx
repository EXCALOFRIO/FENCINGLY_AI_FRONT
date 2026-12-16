import { useMemo, useState } from 'react'
import { useI18n } from '../lib/i18n'
import { PoseView } from '../components/analysis/PoseView'
import { clock } from '../components/review-time'
import { metricAvailable, type Clip, type Model } from '../lib/campaign'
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

export function Track({ clip, index, onMove }: { clip: Clip; index: number; onMove: (index: number) => void }) {
  const { t, number, locale } = useI18n()
  const [preferMetric, setMetric] = useState(clip.escala_publicable)
  const available = metricAvailable(clip, index)
  const metric = preferMetric && available
  const pose = useMemo(() => poseData(clip), [clip])
  const [showPose, setShowPose] = useState(true)
  const sample = clip.serie[index]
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
    {pose && showPose && <div className="replay space-y-2">
      <PoseView pose={pose} time={sample[0] / clip.fps} fps={clip.fps} />
      <p className="muted text-xs">{t('Observed joints only', 'Solo articulaciones observadas', 'Solo articolazioni osservate')} · {time}</p>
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
    <label className="block">
      <span className="flex flex-wrap justify-between gap-2 text-xs">
        <span>{t('Sample frame', 'Fotograma de la muestra', 'Fotogramma del campione')} {number(sample[0], 0)} · {time}</span>
        <span className="muted">{number(clip.fps, 3)} fps</span>
      </span>
      <input className="block min-h-8 w-full accent-[var(--arena-accent)]" type="range" min={0} max={clip.serie.length - 1}
        value={index} aria-valuetext={time} onChange={e => onMove(Number(e.target.value))} />
    </label>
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

function Estimate({ clip, model }: { clip: Clip; model: Model | null }) {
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

export function ClipEvidence({ clip, model, onJump, visible }: {
  clip: Clip
  model: Model | null
  onJump: (frame: number) => void
  visible: boolean
}) {
  const { t, locale, number } = useI18n()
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
    {visible && <Estimate clip={clip} model={model} />}
    <section className="arena-panel campaign-card space-y-4 text-sm">
      <h3 className="font-semibold">{readings[clip.lectura]}</h3>
      <div className="flex flex-wrap gap-2">
        {clip.encendidos.map((frame, i) => frame != null && <button key={i} type="button" className="btn-ghost" onClick={() => onJump(frame)}>
          {labels[i]} · {clock(frame / clip.fps, locale)} · {number(frame, 0)}
        </button>)}
      </div>
      <p className="muted text-xs leading-relaxed">{t('The first visible light anchors the motion window. Contact time and priority require separate review.', 'La primera luz visible sitúa la ventana de movimiento. El instante de contacto y la prioridad requieren revisión aparte.', 'La prima luce visibile fissa la finestra del movimento. Il momento del contatto e la priorità richiedono una verifica distinta.')}</p>
      {!!clip.movimientos?.length && <Footwork clip={clip} onJump={onJump} />}
      <h4 className="arena-kicker">{t('Both fencers · previous 2 s', 'Ambos tiradores · 2 s previos', 'Entrambi gli schermidori · 2 s precedenti')}</h4>
      <div className="campaign-stats">
        <div><span>{t('Body coverage', 'Cobertura corporal', 'Copertura del corpo')}</span><b>{clip.ancla == null ? '—' : percent(clip.fraccion_observada)}</b></div>
        <div><span>{t('Hand coverage', 'Cobertura de manos', 'Copertura delle mani')}</span><b>{clip.ancla == null ? '—' : percent(clip.fraccion_manos)}</b></div>
      </div>
      {clip.avance_anchos_s && <div>
        <p>{t('Approach in the last 500 ms · image widths/s', 'Acercamiento en los últimos 500 ms · anchos de imagen/s', 'Avvicinamento negli ultimi 500 ms · larghezze immagine/s')}</p>
        <p className="mt-1 font-medium">{clip.avance_anchos_s.map((speed, side) => labels[side] + ' ' + (speed == null ? '—' : number(speed, 3))).join(' · ')}</p>
      </div>}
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

function Footwork({ clip, onJump }: { clip: Clip; onJump: (frame: number) => void }) {
  const { t, number, locale } = useI18n()
  const sides = [t('Left', 'Izquierda', 'Sinistra'), t('Right', 'Derecha', 'Destra')]
  const labels = {
    marcha: t('Advance', 'Marcha', 'Passo avanti'),
    romper: t('Retreat', 'Romper', 'Passo indietro'),
    fondo: t('Lunge', 'Fondo', 'Affondo'),
    alto: t('Halt', 'Alto', 'Arresto'),
  }
  return <details className="campaign-quality">
    <summary>{t('Footwork · jump to start', 'Movimientos de pies · ir al inicio', 'Movimenti dei piedi · vai all’inizio')} · {number(clip.movimientos?.length, 0)}</summary>
    <div className="max-h-72 space-y-1 overflow-y-auto py-2">
      {clip.movimientos?.map((step, i) => <button key={i} type="button" className="campaign-step" onClick={() => onJump(step.inicio)}>
        <span>{clock(step.inicio / clip.fps, locale)} · {sides[step.lado]} · {labels[step.tipo]}</span>
        <span className="muted text-xs">{number(step.inicio, 0)}–{number(step.fin, 0)} · {step.publicable
          ? t('Eligible', 'Apto', 'Idoneo') : t('Review only', 'Solo revisión', 'Solo revisione')}</span>
      </button>)}
    </div>
  </details>
}
