import { memo, useCallback, useEffect, useId, useMemo, useRef, useState } from 'react'
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion'
import { Link } from 'react-router-dom'
import { ArrowDown, Check, ChevronDown, CircleAlert, FileVideo, Film, Gavel, Info, Loader2, RotateCcw, ScanLine, ShieldCheck, Upload } from 'lucide-react'
import { ResponsiveContainer, BarChart, Bar, CartesianGrid, XAxis, YAxis, Tooltip, ReferenceLine } from 'recharts'
import { Page, Collapsible, ErrorBox, Note } from '../components/ui'
import VideoPlayer from '../components/VideoPlayer'
import { uploadFile, urls, type JudgeResponse, type JudgeWeapon } from '../lib/api'
import { useVersion } from '../lib/version'
import { useI18n, numberLabel } from '../lib/i18n'
import { finite, zeroBasedDomain } from '../lib/analysis'
import { ChartCard, ChartTooltip, ReadChart, SelectField, CHART_COLORS } from '../components/analysis/AnalysisUI'
import './Judge.css'

type Phase = 'idle' | 'uploading' | 'processing' | 'done' | 'error' | 'cancelled'

/** Arbitrar: subir clip -> resultado grande -> explicacion plegable. */
export default function Judge() {
  const { t } = useI18n()
  const { data: v } = useVersion()
  const resultId = useId()
  const requirementsId = useId()
  const [file, setFile] = useState<File | null>(null)
  const [weapon, setWeapon] = useState<JudgeWeapon | ''>('')
  const [phase, setPhase] = useState<Phase>('idle')
  const [prog, setProg] = useState<number | null>(null)
  const [res, setRes] = useState<JudgeResponse | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [dragging, setDragging] = useState(false)
  const [preview, setPreview] = useState<{ file: File; url: string } | null>(null)
  const abortRef = useRef<() => void>(() => {})
  const inFlight = useRef(false)
  const requestId = useRef(0)
  const inputRef = useRef<HTMLInputElement>(null)
  const chooseRef = useRef<HTMLButtonElement>(null)
  const resultRef = useRef<HTMLElement>(null)
  const previewUrl = preview?.file === file ? preview?.url ?? null : null
  useEffect(() => {
    if (!file) { setPreview(null); return }
    const url = URL.createObjectURL(file)
    setPreview({ file, url })
    return () => URL.revokeObjectURL(url)
  }, [file])
  useEffect(() => () => { requestId.current++; abortRef.current() }, [])

  const run = useCallback(() => {
    if (!file || !weapon || inFlight.current) return
    inFlight.current = true
    const id = ++requestId.current
    setPhase('uploading'); setProg(null); setRes(null); setErr(null)
    const { promise, abort } = uploadFile<JudgeResponse>(urls.judge(weapon), file, progress => {
      if (id === requestId.current && finite(progress)) setProg(Math.max(0, Math.min(1, progress)))
    }, () => { if (id === requestId.current) setPhase('processing') })
    abortRef.current = abort
    promise.then(response => {
      if (id !== requestId.current) return
      if (!response || typeof response.ok !== 'boolean') throw new Error(t('Judge response contract mismatch', 'La respuesta no coincide con el contrato de arbitraje', 'La risposta non corrisponde al contratto di arbitraggio'))
      if (response.weapon !== weapon) throw new Error(t('The returned weapon does not match this review.', 'El arma devuelta no coincide con esta revisión.', 'L’arma restituita non corrisponde a questa revisione.'))
      setRes(response)
      if (!response.ok) { setErr(response.error || t('Analysis failed', 'El análisis ha fallado', 'Analisi non riuscita')); setPhase('error') }
      else setPhase('done')
    }).catch(error => {
      if (id === requestId.current) { setErr(error.message || String(error)); setPhase('error') }
    }).finally(() => {
      if (id === requestId.current) { inFlight.current = false; abortRef.current = () => {} }
    })
  }, [file, t, weapon])
  const onFiles = useCallback((files: FileList | null) => {
    if (inFlight.current || !files?.length) return
    const next = files[0]
    setRes(null); setErr(null); setPhase('idle'); setProg(null); setWeapon('')
    if (files.length > 1) { setFile(null); setErr('one-file-only'); return }
    if (!/\.(mp4|mov|m4v|webm)$/i.test(next.name)) { setFile(null); setErr('unsupported-file'); return }
    if (next.size === 0) { setFile(null); setErr('empty-file'); return }
    setFile(next)
  }, [])
  const cancel = useCallback(() => {
    requestId.current++
    abortRef.current()
    abortRef.current = () => {}
    inFlight.current = false
    setPhase('cancelled'); setProg(null); setErr(null)
  }, [])
  const clear = useCallback(() => {
    if (inFlight.current) return
    setFile(null); setRes(null); setErr(null); setPhase('idle'); setProg(null); setWeapon('')
    if (inputRef.current) inputRef.current.value = ''
    chooseRef.current?.focus()
  }, [])
  const busy = phase === 'uploading' || phase === 'processing'
  const validationError = err === 'unsupported-file' ? t('Choose an MP4, MOV, M4V or WebM video.', 'Elige un vídeo MP4, MOV, M4V o WebM.', 'Scegli un video MP4, MOV, M4V o WebM.')
    : err === 'empty-file' ? t('This file is empty. Choose a video with content.', 'Este archivo está vacío. Elige un vídeo con contenido.', 'Questo file è vuoto. Scegli un video con contenuto.')
      : err === 'one-file-only' ? t('Choose one clip at a time.', 'Elige un clip cada vez.', 'Scegli una clip alla volta.') : null
  return <Page title={t('Referee review', 'Revisión arbitral', 'Revisione arbitrale')} subtitle={t('Declare the weapon, then inspect lights, source frames and reasoning before making your own call.', 'Indica el arma y revisa luces, fotogramas y razonamiento antes de tomar tu propia decisión.', 'Indica l’arma, poi esamina luci, fotogrammi e ragionamento prima di decidere.')} actions={<><Link to="/blade-lab" className="btn-quiet text-xs"><ScanLine size={14} aria-hidden="true" />{t('Blade image lab', 'Laboratorio de hojas', 'Laboratorio delle lame')}</Link><span className="judge-mode-badge"><Gavel size={14} aria-hidden="true" />{t('Assisted review', 'Revisión asistida', 'Revisione assistita')}</span></>}>
    <div className="judge-screen">
      <ol className="judge-workflow" aria-label={t('Review workflow', 'Proceso de revisión', 'Flusso di revisione')}>
        <li data-state={file && weapon ? 'complete' : 'current'} aria-current={!file || !weapon ? 'step' : undefined}><span>{file && weapon ? <Check size={13} aria-hidden="true" /> : '01'}</span>{t('Clip and weapon', 'Clip y arma', 'Clip e arma')}</li>
        <li data-state={phase === 'done' ? 'complete' : file && weapon ? 'current' : 'waiting'} aria-current={file && weapon && phase !== 'done' ? 'step' : undefined}><span>{phase === 'done' ? <Check size={13} aria-hidden="true" /> : '02'}</span>{t('Run review', 'Revisar', 'Analizza')}</li>
        <li data-state={phase === 'done' ? 'current' : 'waiting'} aria-current={phase === 'done' ? 'step' : undefined}><span>03</span>{t('Inspect evidence', 'Ver evidencia', 'Esamina evidenze')}</li>
      </ol>
      {/* subida */}
      <div className="judge-desk">
        <section className="judge-upload arena-panel" data-dragging={dragging} data-selected={!!file} onDragOver={event => { event.preventDefault(); if (!inFlight.current) setDragging(true) }} onDragLeave={event => { if (!(event.relatedTarget instanceof Node) || !event.currentTarget.contains(event.relatedTarget)) setDragging(false) }} onDrop={event => { event.preventDefault(); setDragging(false); onFiles(event.dataTransfer.files) }}>
          <div className="judge-section-heading"><div><p className="arena-kicker">{t('Your source', 'Tu fuente', 'La tua fonte')}</p><h2>{t('Prepare a clip', 'Prepara un clip', 'Prepara una clip')}</h2></div><FileVideo size={19} aria-hidden="true" /></div>
          <input ref={inputRef} type="file" accept=".mp4,.mov,.m4v,.webm,video/mp4,video/quicktime,video/x-m4v,video/webm" className="sr-only" tabIndex={-1} disabled={busy} aria-label={t('Choose a clip to review', 'Elegir clip para revisar', 'Scegli una clip da esaminare')} onChange={event => { onFiles(event.target.files); event.target.value = '' }} />
          <button ref={chooseRef} type="button" className="judge-dropzone" disabled={busy} aria-describedby={requirementsId} onClick={() => inputRef.current?.click()}>
            <span className="judge-upload-symbol">{file ? <Film size={24} strokeWidth={1.5} aria-hidden="true" /> : <Upload size={24} strokeWidth={1.5} aria-hidden="true" />}</span>
            <strong>{file ? file.name : t('Drop your clip here', 'Arrastra tu clip aquí', 'Trascina qui la clip')}</strong>
            <span>{file ? `${numberLabel(file.size / 2 ** 20, 1)} MB · ${t('Choose another file', 'Elegir otro archivo', 'Scegli un altro file')}` : t('or choose a video file', 'o elige un archivo de vídeo', 'oppure scegli un file video')}</span>
          </button>
          <div id={requirementsId} className="judge-requirements"><span>MP4 · MOV · M4V · WebM</span><p><ScanLine size={14} aria-hidden="true" />{t('Single touch · visible scoreboard', 'Un tocado · marcador visible', 'Una stoccata · tabellone visibile')}</p></div>
          <div className="mt-4" data-judge-weapon><SelectField label={t('Weapon in this clip', 'Arma de este clip', 'Arma in questa clip')} value={weapon} disabled={busy} onChange={value => { setWeapon(value as JudgeWeapon | ''); setRes(null); setErr(null); setPhase('idle'); setProg(null) }}><option value="">{t('Choose the weapon…', 'Elige el arma…', 'Scegli l’arma…')}</option><option value="foil">{t('Foil', 'Florete', 'Fioretto')}</option><option value="epee">{t('Épée', 'Espada', 'Spada')}</option><option value="sabre">{t('Sabre', 'Sable', 'Sciabola')}</option></SelectField><p className="muted mt-2 text-xs leading-relaxed">{t('The weapon is declared by you, not inferred from movement. Model compatibility is checked separately.', 'El arma la declaras tú, no se infiere del movimiento. La compatibilidad del modelo se comprueba aparte.', 'L’arma è dichiarata da te, non dedotta dal movimento. La compatibilità del modello viene verificata separatamente.')}</p></div>
          <div className="judge-actions"><button type="button" className="btn-primary judge-run" disabled={!file || !weapon || busy} onClick={run}>{busy ? <Loader2 size={17} className="judge-spinner" aria-hidden="true" /> : <Gavel size={17} aria-hidden="true" />}{busy ? t('Review in progress', 'Revisión en curso', 'Revisione in corso') : phase === 'error' ? t('Retry review', 'Reintentar revisión', 'Riprova la revisione') : t('Review clip', 'Revisar clip', 'Analizza clip')}</button>{busy ? <button type="button" className="judge-secondary" onClick={cancel}>{t('Cancel', 'Cancelar', 'Annulla')}</button> : file && <button type="button" className="judge-reset" onClick={clear} aria-label={t('Remove clip', 'Quitar clip', 'Rimuovi clip')}><RotateCcw size={17} aria-hidden="true" /></button>}</div>
          <p className="judge-upload-note"><ShieldCheck size={13} aria-hidden="true" />{t('The file is sent to the connected server only when you start a review.', 'El archivo se envía al servidor conectado sólo cuando inicias una revisión.', 'Il file viene inviato al server connesso solo quando avvii una revisione.')}</p>
          {busy && <div className="judge-progress">
            <div className="judge-progress-heading"><p role="status">{phase === 'uploading' ? t('Uploading your clip', 'Subiendo tu clip', 'Caricamento della clip') : t('Processing on the server', 'Procesando en el servidor', 'Elaborazione sul server')}</p>{phase === 'uploading' && prog != null && <span aria-live="off">{numberLabel(100 * prog, 0)}%</span>}</div>
            {phase === 'uploading' && prog != null && <progress value={prog} max={1} aria-label={t('File upload progress', 'Progreso de subida del archivo', 'Avanzamento caricamento file')} />}
            <p className="judge-progress-note">{phase === 'uploading' ? t('Only file-transfer progress is shown.', 'Sólo se muestra el avance de la transferencia.', 'È mostrato solo l’avanzamento del trasferimento.') : t('This server does not report live stages or a completion percentage. You can cancel the request.', 'Este servidor no informa de etapas ni porcentaje de proceso en directo. Puedes cancelar la solicitud.', 'Questo server non comunica fasi o percentuali di elaborazione in tempo reale. Puoi annullare la richiesta.')}</p>
          </div>}
          {phase === 'cancelled' && <p className="judge-cancelled" role="status">{t('Request cancelled. Processing already started on the server may continue.', 'Solicitud cancelada. El proceso ya iniciado en el servidor puede continuar.', 'Richiesta annullata. L’elaborazione già avviata sul server potrebbe continuare.')}</p>}
          {phase === 'done' && <div className="judge-complete"><p role="status"><Check size={15} aria-hidden="true" />{t('Review returned · human judgment required', 'Revisión recibida · requiere criterio humano', 'Revisione ricevuta · serve giudizio umano')}</p><button type="button" aria-controls={resultId} onClick={() => resultRef.current?.focus()}>{t('Inspect evidence', 'Ver evidencia', 'Esamina evidenze')}<ArrowDown size={14} aria-hidden="true" /></button></div>}
          {err && <div className="judge-error">{validationError ? <p role="alert" className="judge-validation"><CircleAlert size={17} aria-hidden="true" />{validationError}</p> : <ErrorBox error={err} />}</div>}
          {res && !res.ok && res.avisos && <details className="judge-source-warnings"><summary>{t('Original source warnings', 'Avisos originales de la fuente', 'Avvisi originali della fonte')}</summary><p>{Array.isArray(res.avisos) ? res.avisos.join(', ') : String(res.avisos)}</p></details>}
        </section>
        <section className="judge-preview arena-panel" aria-label={t('Selected clip preview', 'Vista previa del clip elegido', 'Anteprima della clip selezionata')}>
          <div className="judge-preview-heading"><h2><Film size={15} aria-hidden="true" />{t('Source preview', 'Vista de la fuente', 'Anteprima della fonte')}</h2><span>{file ? t('Local selection', 'Selección local', 'Selezione locale') : t('No clip selected', 'Sin clip seleccionado', 'Nessuna clip selezionata')}</span></div>
          {previewUrl ? <VideoPlayer src={previewUrl} title={t('Selected clip · original video', 'Clip elegido · vídeo original', 'Clip selezionata · video originale')} /> : <div className="judge-preview-empty"><span><ScanLine size={38} strokeWidth={1} aria-hidden="true" /></span><h3>{t('The action starts here', 'La acción empieza aquí', 'L’azione inizia qui')}</h3><p>{t('Choose a clip to inspect the original video before running the review.', 'Elige un clip para revisar el vídeo original antes de iniciar el análisis.', 'Scegli una clip per esaminare il video originale prima di avviare la revisione.')}</p></div>}
          <div className="judge-model-status"><Info size={14} aria-hidden="true" /><p>{v ? v.model.loaded ? t('Model loaded. Automatic lights, poses and rules support your review; they do not replace an official referee.', 'Modelo cargado. Luces, poses y reglas automáticas ayudan a revisar; no sustituyen a un árbitro oficial.', 'Modello caricato. Luci, pose e regole automatiche aiutano la revisione; non sostituiscono un arbitro ufficiale.') : t('No model loaded. Only apparatus and rule outputs may be available. Check Settings for model details.', 'Sin modelo cargado. Puede que sólo estén disponibles las salidas del aparato y las reglas. Revisa el modelo en Ajustes.', 'Nessun modello caricato. Potrebbero essere disponibili solo le letture dell’apparecchio e delle regole. Controlla il modello in Impostazioni.') : t('Model availability has not been confirmed by the server.', 'El servidor no ha confirmado la disponibilidad del modelo.', 'Il server non ha confermato la disponibilità del modello.')}</p></div>
        </section>
      </div>
      {/* resultado */}
      <section ref={resultRef} id={resultId} tabIndex={-1} className="judge-result-target" aria-label={t('Review result', 'Resultado de revisión', 'Risultato della revisione')}>
        <AnimatePresence mode="wait">{res && res.ok && <Result key={requestId.current} res={res} />}</AnimatePresence>
      </section>
    </div>
  </Page>
}

const Result = memo(function Result({ res }: { res: JudgeResponse }) {
  const { t, term } = useI18n()
  const reduce = useReducedMotion()
  const pr = finite(res.p_right) && res.p_right >= 0 && res.p_right <= 1 ? res.p_right : null
  const pl = finite(res.p_left) && res.p_left >= 0 && res.p_left <= 1 ? res.p_left : null
  const left = res.decision === 'izquierda'
  const none = !left && res.decision !== 'derecha'
  const att = useMemo(() => (res.attention?.t ?? []).map((time, index) => ({ t: time, w: finite(res.attention?.w?.[index]) ? res.attention!.w[index] : null })).filter(point => finite(point.t)).sort((a, b) => a.t - b.t), [res.attention])
  const frames = useMemo(() => [
    ...(res.frame_png ? [{ offset: null, png: res.frame_png }] : []),
    ...(res.frames_png ?? []).filter(frame => !!frame.png),
  ], [res.frame_png, res.frames_png])
  const [frameIdx, setFrameIdx] = useState(0)
  const frame = frames[frameIdx] ?? frames[0]
  const ruleSide = res.reglas === 'left' ? 'izquierda' : res.reglas === 'right' ? 'derecha' : null
  const agree = ruleSide && !none ? ruleSide === res.decision : null
  const modelScore = none ? null : left ? pl : pr
  const source = res.diagnostics?.decision_source
  const sourceLabel = source === 'detected_single_valid_light' ? t('Single valid-light signal · not ML', 'Una luz válida detectada · no ML', 'Una luce valida rilevata · non ML') : source === 'two_light_model_hypothesis' ? t('Two-light model hypothesis', 'Hipótesis del modelo · dos luces', 'Ipotesi del modello · due luci') : t('Not supplied', 'No informado', 'Non fornito')
  const weaponLabel = res.weapon === 'foil' ? t('Foil', 'Florete', 'Fioretto') : res.weapon === 'epee' ? t('Épée', 'Espada', 'Spada') : res.weapon === 'sabre' ? t('Sabre', 'Sable', 'Sciabola') : t('Not supplied', 'No informado', 'Non fornito')
  const audioLabel = res.diagnostics?.audio_present === true ? t('Audio features available', 'Rasgos de audio disponibles', 'Caratteristiche audio disponibili') : res.diagnostics?.audio_present === false ? t('Audio features unavailable', 'Rasgos de audio no disponibles', 'Caratteristiche audio non disponibili') : t('Not supplied', 'No informado', 'Non fornito')
  return <motion.div initial={reduce ? false : { opacity: 0, transform: 'translateY(8px)' }} animate={{ opacity: 1, transform: 'translateY(0)' }} exit={{ opacity: 0 }} transition={{ duration: reduce ? 0 : 0.2, ease: [0.22, 1, 0.36, 1] }} className="judge-result" data-judge-result>
    {/* veredicto grande */}
    <div className="judge-verdict arena-panel" data-side={none ? 'none' : left ? 'left' : 'right'}>
      <div className="judge-verdict-main"><span className="judge-verdict-icon"><Gavel size={24} strokeWidth={1.5} aria-hidden="true" /></span><div><p className="arena-kicker">{t('Automatic reading · review required', 'Lectura automática · requiere revisión', 'Lettura automatica · da verificare')}</p><h2>{none ? t('No decision', 'Sin decisión', 'Nessuna decisione') : left ? t('Left fencer', 'Tirador izquierdo', 'Schermidore a sinistra') : t('Right fencer', 'Tirador derecho', 'Schermidore a destra')}</h2><p className="judge-verdict-note">{t('A reading of this clip, not an official decision or a career prediction.', 'Una lectura de este clip, no una decisión oficial ni una predicción de carrera.', 'Una lettura di questa clip, non una decisione ufficiale né una previsione di carriera.')}</p></div></div>
      <div className="judge-verdict-meta"><span>{res.model_loaded ? t('Model available', 'Modelo disponible', 'Modello disponibile') : t('No model loaded', 'Sin modelo cargado', 'Nessun modello caricato')}</span><span>{numberLabel(res.elapsed_s, 1)} s · {t('server time', 'tiempo de servidor', 'tempo del server')}</span></div>
      <dl className="judge-evidence-stats" data-reading-source={source || 'unknown'}><Row k={t('Declared weapon', 'Arma declarada', 'Arma dichiarata')} v={weaponLabel} /><Row k={t('Reading source', 'Origen de la lectura', 'Origine della lettura')} v={sourceLabel} /><Row k={t('Audio availability', 'Disponibilidad de audio', 'Disponibilità audio')} v={audioLabel} /><Row k={t('Apparatus lights', 'Luces del aparato', 'Luci dell’apparecchio')} v={numberLabel(res.luces, 0)} /><Row k={t('First light', 'Primera luz', 'Prima luce')} v={res.primera_luz ? term(res.primera_luz) : t('Not supplied', 'No informada', 'Non fornita')} /><Row k={t('Δt · green − red', 'Δt · verde − rojo', 'Δt · verde − rosso')} v={finite(res.dt_ms) ? `${numberLabel(res.dt_ms, 0)} ms` : t('Not supplied', 'No informado', 'Non fornito')} /><Row k={t('FIE rule output', 'Salida de reglas FIE', 'Esito delle regole FIE')} v={res.reglas ? term(res.reglas) : t('Not supplied', 'No informada', 'Non fornito')} /></dl>
      {agree != null && <p className="judge-rule-agreement" data-agree={agree}>{agree ? <Check size={14} aria-hidden="true" /> : <CircleAlert size={14} aria-hidden="true" />}{agree ? t('Rule and decision outputs agree. Agreement is not validation.', 'Coinciden las salidas de reglas y decisión. La coincidencia no es validación.', 'Gli esiti di regole e decisione concordano. La concordanza non è una validazione.') : t('Rule and decision outputs disagree. Inspect the source reasoning.', 'Discrepan las salidas de reglas y decisión. Examina el razonamiento de la fuente.', 'Gli esiti di regole e decisione discordano. Esamina il ragionamento della fonte.')}</p>}
    </div>
    <div className="judge-result-body">
      <section className="judge-frames arena-panel" aria-label={t('Source frame evidence', 'Evidencia en fotogramas de la fuente', 'Evidenze nei fotogrammi della fonte')}>
        <div className="judge-section-heading"><div><p className="arena-kicker">{t('Visual evidence', 'Evidencia visual', 'Evidenza visiva')}</p><h3>{t('Inspect the source frames', 'Examina los fotogramas', 'Esamina i fotogrammi')}</h3></div><ScanLine size={18} aria-hidden="true" /></div>
        {frame ? <figure><div className="judge-frame-stage"><img src={frame.png} alt={t('Source frame with keypoint overlay', 'Fotograma de la fuente con keypoints', 'Fotogramma della fonte con punti articolari')} /></div><figcaption>{frame.offset == null ? t('Primary source frame', 'Fotograma principal de la fuente', 'Fotogramma principale della fonte') : `${numberLabel(frame.offset, 0)} ${t('frames from the declared anchor', 'fotogramas desde el ancla declarada', 'fotogrammi dal riferimento dichiarato')}`}</figcaption></figure> : <div className="judge-frame-empty"><Film size={26} aria-hidden="true" /><p>{t('No source frames were returned.', 'No se han devuelto fotogramas de la fuente.', 'Non sono stati restituiti fotogrammi della fonte.')}</p></div>}
        {frames.length > 1 && <div className="judge-frame-picker" role="group" aria-label={t('Inspect source frame', 'Examinar fotograma de la fuente', 'Esamina fotogramma della fonte')}>{frames.map((item, index) => <button type="button" key={`${item.offset}-${index}`} onClick={() => setFrameIdx(index)} aria-pressed={index === frameIdx}>{item.offset == null ? t('Primary frame', 'Fotograma principal', 'Fotogramma principale') : item.offset === 0 ? t('Declared anchor', 'Ancla declarada', 'Riferimento dichiarato') : `${numberLabel(item.offset, 0)} ${t('frames', 'fotogramas', 'fotogrammi')}`}</button>)}</div>}
        <p className="judge-anchor-note"><Info size={14} aria-hidden="true" /><span>{t('Declared event/light time', 'Tiempo declarado del evento/luz', 'Tempo dichiarato di evento/luce')}: {finite(res.t_touch_s) ? `${numberLabel(res.t_touch_s)} s` : t('not supplied', 'no informado', 'non fornito')}. {t('This is not a verified physical contact time. Apparatus and overlay delays are unknown.', 'No es un contacto físico verificado. Los retardos del aparato y del marcador son desconocidos.', 'Non è un istante di contatto fisico verificato. I ritardi dell’apparecchio e della sovrimpressione sono ignoti.')}</span></p>
      </section>
      <div className="judge-explanation arena-panel">
        {/* explicacion plegable */}
        <Collapsible title={t('FIE rule explanation · original source', 'Explicación por reglas FIE · fuente original', 'Spiegazione delle regole FIE · fonte originale')} defaultOpen right={<span>{term(res.reglas || '—')}</span>}>
          <p className="judge-source-note">{t('Original inference text is preserved in its source language. Temporal overlap alone does not establish FIE simultaneity or right of way.', 'El texto original de inferencia se conserva en su idioma de origen. El solapamiento temporal por sí solo no establece simultaneidad ni prioridad FIE.', 'Il testo originale di inferenza è conservato nella lingua della fonte. La sola sovrapposizione temporale non stabilisce simultaneità o priorità FIE.')}</p>
          {res.como && <p className="judge-source-method">{res.como}</p>}
          <pre className="judge-source-text">{res.explicacion_reglas || t('No explanation supplied.', 'No se ha informado una explicación.', 'Nessuna spiegazione fornita.')}</pre>
          {res.reglas_confianza && <p className="judge-source-note">{t('Source confidence label (not calibrated)', 'Etiqueta de confianza de la fuente (no calibrada)', 'Etichetta di confidenza della fonte (non calibrata')}: {res.reglas_confianza}</p>}
        </Collapsible>
        {/* barra izquierda / derecha */}
        <details className="judge-model-output"><summary><span>{t('Model numerical output', 'Salida numérica del modelo', 'Output numerico del modello')}</span><span className="judge-uncalibrated">{t('Uncalibrated', 'No calibrado', 'Non calibrato')}</span><ChevronDown size={14} aria-hidden="true" /></summary>
          <dl className="judge-model-scores"><Row k={`${t('Left', 'Izquierda', 'Sinistra')} · p_left`} v={numberLabel(pl, 3)} /><Row k={`${t('Right', 'Derecha', 'Destra')} · p_right`} v={numberLabel(pr, 3)} /></dl>
          <p className="judge-source-note">{t('These source scores have no accredited confidence calibration here. They are not accuracy, a reliable probability of being correct, or a forecast of future performance.', 'Estas puntuaciones de la fuente no tienen calibración de confianza acreditada aquí. No equivalen a precisión, probabilidad fiable de acierto ni previsión de rendimiento futuro.', 'Questi punteggi della fonte non hanno una calibrazione di confidenza accreditata qui. Non indicano accuratezza, probabilità affidabile di correttezza o rendimento futuro.')}{modelScore == null ? ` ${t('No score is available for this decision.', 'No hay puntuación para esta decisión.', 'Nessun punteggio disponibile per questa decisione.')}` : ''}</p>
        </details>
      </div>
    </div>
    <div className="judge-supporting-evidence">
      {att.some(point => finite(point.w)) ? <AttentionChart points={att} /> : <Note>{t('The model returned no supported temporal attention values.', 'El modelo no devolvió valores de atención temporal con soporte.', 'Il modello non ha restituito valori supportati di attenzione temporale.')}</Note>}
      <div className="judge-technical arena-panel"><Collapsible title={t('Technical evidence', 'Evidencia técnica', 'Evidenze tecniche')} right={<span>{res.model_loaded ? t('Model loaded', 'Modelo cargado', 'Modello caricato') : t('No model', 'Sin modelo', 'Nessun modello')}</span>}>
        <dl className="judge-technical-rows"><Row k={t('Source clip', 'Clip de la fuente', 'Clip della fonte')} v={res.clip || '—'} /><Row k={t('Pose coverage', 'Cobertura de poses', 'Copertura delle pose')} v={typeof res.cobertura === 'object' && res.cobertura ? Object.values(res.cobertura as Record<string, number>).map(value => finite(value) ? `${numberLabel(100 * value, 0)}%` : t('n/a', 'n/d', 'n/d')).join(' / ') : String(res.cobertura ?? '—')} />{res.timings && (['luces_s', 'poses_s', 'audio_s', 'modelo_s', 'reglas_s'] as const).filter(key => finite(res.timings![key])).map(key => <Row key={key} k={`${t('Processing time', 'Tiempo de proceso', 'Tempo di elaborazione')} · ${{ luces_s: t('lights', 'luces', 'luci'), poses_s: t('poses', 'poses', 'pose'), audio_s: t('audio', 'audio', 'audio'), modelo_s: t('model', 'modelo', 'modello'), reglas_s: t('rules', 'reglas', 'regole') }[key]}`} v={`${numberLabel(res.timings![key], 1)} s`} />)}</dl>
        <OriginalRecord title={t('Apparatus evidence · original payload', 'Evidencia del aparato · datos originales', 'Evidenze dell’apparecchio · dati originali')} value={res.lights} />
        <OriginalRecord title={t('Analysis window · original payload', 'Ventana de análisis · datos originales', 'Finestra di analisi · dati originali')} value={res.window} />
        <OriginalRecord title={t('Model metadata · original payload', 'Metadatos del modelo · datos originales', 'Metadati del modello · dati originali')} value={res.model_meta} />
        <p className="judge-source-note">{t('Metadata and historical model metrics do not validate the correctness of this review.', 'Los metadatos y las métricas históricas del modelo no validan el acierto de esta revisión.', 'Metadati e metriche storiche del modello non convalidano la correttezza di questa revisione.')}</p>
        {res.avisos && (Array.isArray(res.avisos) ? res.avisos.length > 0 : true) && <details className="judge-source-warnings"><summary>{t('Original source warnings', 'Avisos originales de la fuente', 'Avvisi originali della fonte')}</summary><ul>{(Array.isArray(res.avisos) ? res.avisos : [String(res.avisos)]).map((warning, index) => <li key={index}>{warning}</li>)}</ul></details>}
      </Collapsible></div>
    </div>
  </motion.div>
})

function OriginalRecord({ title, value }: { title: string; value: unknown }) {
  const { t } = useI18n()
  const source = useMemo(() => value == null ? null : JSON.stringify(value, null, 2), [value])
  return <details className="judge-original-record"><summary>{title}<ChevronDown size={14} aria-hidden="true" /></summary><pre>{source || t('Not supplied by the source.', 'No informado por la fuente.', 'Non fornito dalla fonte.')}</pre></details>
}

function AttentionChart({ points }: { points: { t: number; w: number | null }[] }) {
  const { t } = useI18n()
  const [index, setIndex] = useState(0)
  const selected = points[index] || points[0]
  const count = useMemo(() => points.filter(point => finite(point.w)).length, [points])
  const context = useMemo(() => ({ label: t('Model attention', 'Atención del modelo', 'Attenzione del modello'), unit: t('dimensionless model weight', 'peso del modelo sin dimensión', 'peso adimensionale del modello'), n: count, sample_label: t('returned attention weights', 'pesos de atención devueltos', 'pesi di attenzione restituiti'), definition: t('Relative internal attention weights for source clip samples. Separate bars do not interpolate across missing values. Attention is not causal importance.', 'Pesos internos relativos de atención para muestras del clip. Las barras separadas no interpolan entre valores ausentes. La atención no es importancia causal.', 'Pesi interni relativi di attenzione per i campioni della clip. Le barre separate non interpolano tra valori mancanti. L’attenzione non è importanza causale.'), status: 'derived', method: t('Returned by the loaded model for this clip only.', 'Devueltos por el modelo cargado sólo para este clip.', 'Restituiti dal modello caricato solo per questa clip.'), uncertainty: t('No uncertainty intervals or confidence calibration are supplied for these weights.', 'No se proporcionan intervalos de incertidumbre ni calibración de confianza para estos pesos.', 'Per questi pesi non sono forniti intervalli di incertezza né calibrazione della confidenza.'), time_range: `${numberLabel(points[0].t)}–${numberLabel(points[points.length - 1].t)} s` }), [points, count, t])
  return <ChartCard className="judge-attention" title={t('Model temporal attention', 'Atención temporal del modelo', 'Attenzione temporale del modello')} eyebrow={t('Internal model output', 'Salida interna del modelo', 'Output interno del modello')} description={t('Inspect the returned weights. These are not confidence, accuracy or a FIE priority decision.', 'Examina los pesos devueltos. No son confianza, precisión ni una decisión de prioridad FIE.', 'Esamina i pesi restituiti. Non sono confidenza, accuratezza o una decisione di priorità FIE.')}>
    {expanded => <><div className="chart-canvas judge-attention-canvas" style={{ height: expanded ? 'min(42dvh, 350px)' : 180 }}><ResponsiveContainer><BarChart accessibilityLayer data={points} margin={{ top: 8, right: 12, left: 0, bottom: 8 }} onClick={state => { if (typeof state?.activeTooltipIndex === 'number') setIndex(state.activeTooltipIndex) }}>
      <CartesianGrid vertical={false} stroke={CHART_COLORS.grid} strokeDasharray="3 5" />
      <XAxis type="number" domain={['dataMin', 'dataMax']} dataKey="t" tickFormatter={value => `${numberLabel(value, 1)} s`} tick={{ fontSize: 10 }} axisLine={false} tickLine={false} minTickGap={32} />
      <YAxis domain={zeroBasedDomain} width={42} tick={{ fontSize: 10 }} axisLine={false} tickLine={false} tickFormatter={value => numberLabel(value, 2)} />
      <Tooltip isAnimationActive={false} animationDuration={0} content={({ active, payload }) => active && payload?.[0] ? <ChartTooltip title={`${numberLabel(payload[0].payload.t)} s`} lines={[{ label: t('Weight', 'Peso', 'Peso'), value: numberLabel(payload[0].value as number, 4) }]} /> : null} />
      <ReferenceLine x={selected.t} stroke="var(--chart-ink)" />
      <Bar dataKey="w" fill={CHART_COLORS.primary} isAnimationActive={false} />
    </BarChart></ResponsiveContainer></div><label className="scrub-field judge-attention-scrub"><span><span>{t('Inspect attention sample', 'Examinar muestra de atención', 'Esamina campione di attenzione')}</span><output aria-live="off">{numberLabel(selected.t)} s · {numberLabel(selected.w, 4)}</output></span><input type="range" min={0} max={points.length - 1} step={1} value={index} disabled={points.length < 2} onChange={event => setIndex(Number(event.target.value))} aria-label={t('Attention sample', 'Muestra de atención', 'Campione di attenzione')} aria-valuetext={`${numberLabel(selected.t)} s · ${numberLabel(selected.w, 4)}`} /></label><ReadChart context={context} /></>}
  </ChartCard>
}

function Row({ k, v }: { k: string; v: string }) {
  return <div className="judge-data-row"><dt>{k}</dt><dd>{v}</dd></div>
}
