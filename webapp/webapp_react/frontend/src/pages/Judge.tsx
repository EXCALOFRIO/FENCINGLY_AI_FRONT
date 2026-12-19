import { useEffect, useId, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowDown, CircleAlert, CornerDownLeft, FileVideo, Film, Gavel, Info, RotateCcw, ScanLine, ShieldCheck, Upload, X } from 'lucide-react'
import { Page } from '../components/ui'
import VideoPlayer from '../components/VideoPlayer'
import { ApiError, uploadFile, urls, type JudgeResponse, type JudgeWeapon } from '../lib/api'
import { useVersion } from '../lib/version'
import { useI18n } from '../lib/i18n'
import { finite } from '../lib/analysis'
import JudgeResult, { Diagnostics } from './JudgeResult'
import { failureDetails, fileIssue, readout, responseIssue, reviewFlags } from './judge-review'
import './Judge.css'

type Failure = {
  reason: NonNullable<ReturnType<typeof responseIssue>> | 'network' | 'size' | 'server'
  details: ReturnType<typeof failureDetails>
  status?: number
}
type Review =
  | { phase: 'idle' | 'cancelled' | 'processing' }
  | { phase: 'uploading'; progress: number | null }
  | { phase: 'error'; failure: Failure }
  | { phase: 'done'; result: JudgeResponse }

export default function Judge() {
  const { t, number } = useI18n()
  const { data: version } = useVersion()
  const resultId = useId()
  const requirementsId = useId()
  const selectionErrorId = useId()
  const [file, setFile] = useState<File | null>(null)
  const [weapon, setWeapon] = useState<JudgeWeapon | ''>('')
  const [review, setReview] = useState<Review>({ phase: 'idle' })
  const [selectionError, setSelectionError] = useState<ReturnType<typeof fileIssue>>(null)
  const [dragging, setDragging] = useState(false)
  const [preview, setPreview] = useState<{ file: File; url: string | null } | null>(null)
  const [duration, setDuration] = useState<number | null>(null)
  const [returnTarget, setReturnTarget] = useState<HTMLButtonElement | null>(null)
  const request = useRef<{ abort: () => void } | null>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const chooseRef = useRef<HTMLButtonElement>(null)
  const resultRef = useRef<HTMLElement>(null)
  const seekRef = useRef<((seconds: number) => void) | null>(null)
  const busy = review.phase === 'uploading' || review.phase === 'processing'
  const result = review.phase === 'done' ? review.result : null
  const reading = useMemo(() => result && readout(result), [result])
  const previewUrl = preview?.file === file ? preview.url : null

  useEffect(() => { setReturnTarget(null) }, [result])

  function seekEvidence(seconds: number, origin: HTMLButtonElement) {
    if (!seekRef.current) return
    setReturnTarget(origin)
    seekRef.current(seconds)
  }

  useEffect(() => {
    if (!file) {
      setPreview(null)
      return
    }
    try {
      const url = URL.createObjectURL(file)
      setPreview({ file, url })
      return () => URL.revokeObjectURL(url)
    } catch {
      setPreview({ file, url: null })
    }
  }, [file])

  useEffect(() => () => {
    const pending = request.current
    request.current = null
    pending?.abort()
  }, [])

  async function run() {
    if (!file || !weapon || request.current) return
    const pending = { abort: () => {} }
    request.current = pending
    setSelectionError(null)
    setReview({ phase: 'uploading', progress: null })
    try {
      const upload = uploadFile<JudgeResponse>(urls.judge(weapon), file, progress => {
        if (request.current === pending && finite(progress)) {
          setReview(previous => previous.phase === 'uploading'
            ? { phase: 'uploading', progress: Math.max(0, Math.min(1, progress)) }
            : previous)
        }
      }, () => {
        if (request.current === pending) setReview({ phase: 'processing' })
      })
      pending.abort = upload.abort
      const response = await upload.promise
      if (request.current !== pending) return
      const reason = responseIssue(response, weapon)
      if (reason) setReview({ phase: 'error', failure: { reason, details: failureDetails(response) } })
      else setReview({ phase: 'done', result: response })
    } catch (error) {
      if (request.current !== pending) return
      const status = error instanceof ApiError ? error.status : undefined
      const reason = status === 0 ? 'network' : status === 413 ? 'size' : 'server'
      const details = failureDetails(error instanceof ApiError ? error.detail : null)
      setReview({ phase: 'error', failure: { reason, details, status } })
    } finally {
      if (request.current === pending) request.current = null
    }
  }

  function cancel() {
    const pending = request.current
    if (!pending) return
    request.current = null
    pending.abort()
    setReview({ phase: 'cancelled' })
  }

  function selectFile(next: File | null) {
    if (request.current) return
    setFile(next)
    setSelectionError(null)
    setWeapon('')
    setReview({ phase: 'idle' })
    if (file !== next) setDuration(null)
    if (!next) chooseRef.current?.focus()
  }

  function onFiles(files: FileList | null) {
    if (request.current || !files?.length) return
    const issue = fileIssue(files)
    if (issue) setSelectionError(issue)
    else selectFile(files[0])
  }

  const validation = selectionError === 'format' ? t('Choose an MP4, MOV, M4V or WebM file.', 'Elige un archivo MP4, MOV, M4V o WebM.', 'Scegli un file MP4, MOV, M4V o WebM.')
    : selectionError === 'empty' ? t('The file is empty. Choose a different clip.', 'El archivo está vacío. Elige otro clip.', 'Il file è vuoto. Scegli un’altra clip.')
    : selectionError === 'multiple' ? t('Choose one clip at a time.', 'Elige un clip cada vez.', 'Scegli una clip alla volta.') : null
  const size = file && (file.size < 1024 ? `${number(file.size, 0)} B`
    : file.size < 2 ** 20 ? `${number(file.size / 1024, 1)} KiB` : `${number(file.size / 2 ** 20, 1)} MiB`)
  const retry = review.phase === 'error' || review.phase === 'cancelled'
  const model = version?.model?.loaded

  return <Page title={t('Referee review', 'Revisión arbitral', 'Revisione arbitrale')}
    subtitle={t('Compare the original clip with the recorded signals. The final call is yours.', 'Contrasta el vídeo original con las señales registradas. La decisión final es tuya.', 'Confronta il video originale con i segnali registrati. La decisione finale è tua.')}
    actions={<Link to="/blade-lab" className="btn-quiet text-xs"><ScanLine size={14} aria-hidden="true" />{t('Blade image lab', 'Laboratorio de hojas', 'Laboratorio delle lame')}</Link>}>
    <div className="judge-screen" data-reviewed={!!result}>
      <section className="judge-upload arena-panel" data-dragging={dragging} data-selected={!!file}
        aria-label={t('Review settings', 'Ajustes de revisión', 'Impostazioni della revisione')}
        onDragOver={event => { event.preventDefault(); if (!busy) setDragging(true) }}
        onDragLeave={event => {
          if (!(event.relatedTarget instanceof Node) || !event.currentTarget.contains(event.relatedTarget)) setDragging(false)
        }}
        onDrop={event => { event.preventDefault(); setDragging(false); onFiles(event.dataTransfer.files) }}>
        <div className="judge-file">
          <input ref={inputRef} type="file" accept=".mp4,.mov,.m4v,.webm,video/mp4,video/quicktime,video/x-m4v,video/webm"
            hidden disabled={busy} aria-label={t('Choose a clip to review', 'Elegir clip para revisar', 'Scegli una clip da esaminare')}
            onChange={event => { onFiles(event.target.files); event.target.value = '' }} />
          <button ref={chooseRef} type="button" className="judge-dropzone" disabled={busy}
            aria-describedby={validation ? selectionErrorId : result ? undefined : requirementsId} onClick={() => inputRef.current?.click()}>
            {file ? <FileVideo size={22} aria-hidden="true" /> : <Upload size={24} aria-hidden="true" />}
            <strong>{file ? file.name : t('Choose or drop a clip', 'Elige o arrastra un clip', 'Scegli o trascina una clip')}</strong>
            <span>{file ? `${size} · ${t('Change clip', 'Cambiar clip', 'Cambia clip')}` : 'MP4 · MOV · M4V · WebM'}</span>
          </button>
          {!result && <p id={requirementsId} className="judge-hint">{t('Use one action with both fencers and the scoreboard in view.', 'Usa una sola acción con ambos tiradores y el marcador visibles.', 'Usa una sola azione con entrambi gli schermidori e il tabellone visibili.')}</p>}
          {validation && <p id={selectionErrorId} role="alert" className="judge-warning">{validation} {file && t('The previous clip is still selected.', 'Se mantiene el clip anterior.', 'La clip precedente è ancora selezionata.')}</p>}
        </div>
        <label data-judge-weapon>
          {t('Weapon in this clip', 'Arma de este clip', 'Arma in questa clip')}
          <select className="input" value={weapon} disabled={!file || busy}
            onChange={event => {
              setWeapon(event.target.value as JudgeWeapon | '')
              setReview({ phase: 'idle' })
            }}>
            <option value="">{t('Choose the weapon…', 'Elige el arma…', 'Scegli l’arma…')}</option>
            <option value="foil">{t('Foil', 'Florete', 'Fioretto')}</option>
            <option value="epee">{t('Épée', 'Espada', 'Spada')}</option>
            <option value="sabre">{t('Sabre', 'Sable', 'Sciabola')}</option>
          </select>
        </label>
        <div className="judge-actions">
          <button type="button" className={busy ? 'judge-secondary' : 'btn-primary judge-run'}
            disabled={!file || !weapon} onClick={busy ? cancel : run}>
            {busy ? <>
              <X size={17} aria-hidden="true" />{t('Cancel request', 'Cancelar solicitud', 'Annulla richiesta')}
            </> : <>
              {retry || result ? <RotateCcw size={16} aria-hidden="true" /> : <Gavel size={16} aria-hidden="true" />}
              {retry ? t('Retry review', 'Reintentar revisión', 'Riprova la revisione')
                : result ? t('Review again', 'Repetir revisión', 'Ripeti revisione') : t('Review clip', 'Revisar clip', 'Analizza clip')}
            </>}
          </button>
          {file && !busy && <button type="button" className="judge-secondary judge-reset" onClick={() => selectFile(null)}
            aria-label={t('Remove clip', 'Quitar clip', 'Rimuovi clip')} title={t('Remove clip', 'Quitar clip', 'Rimuovi clip')}>
            <X size={17} aria-hidden="true" />
          </button>}
        </div>
        {busy && <div className="judge-progress">
          <p role="status">{review.phase === 'uploading' ? t('Uploading your clip', 'Subiendo tu clip', 'Caricamento della clip') : t('Processing on the server', 'Procesando en el servidor', 'Elaborazione sul server')}</p>
          {review.phase === 'uploading' && review.progress != null && <div>
            <progress value={review.progress} max={1} aria-label={t('Upload progress', 'Progreso de subida', 'Avanzamento caricamento')} />
            <span>{number(review.progress, 0, { style: 'percent' })}</span>
          </div>}
          {review.phase === 'processing' && <ProcessingTime />}
        </div>}
        {review.phase === 'cancelled' && <p className="judge-hint" role="status">{t('Request cancelled. Work already started on the server may continue.', 'Solicitud cancelada. El trabajo ya iniciado en el servidor puede continuar.', 'Richiesta annullata. Il lavoro già avviato sul server può continuare.')}</p>}
        {review.phase === 'error' && <ReviewError failure={review.failure} />}
        {review.phase === 'idle' && <p className="judge-hint judge-privacy"><ShieldCheck size={15} aria-hidden="true" />
          {t('The clip stays on this device until you start a review.', 'El clip permanece en este dispositivo hasta que inicias la revisión.', 'La clip rimane sul dispositivo finché non avvii la revisione.')}
        </p>}
        {result && <div className="judge-complete">
          <span role="status">{t('Review ready', 'Revisión disponible', 'Revisione disponibile')}</span>
          <button type="button" aria-controls={resultId} onClick={() => resultRef.current?.focus()}>
            {t('Inspect evidence', 'Ver evidencia', 'Esamina evidenze')}<ArrowDown size={15} aria-hidden="true" />
          </button>
        </div>}
      </section>
      <section className="judge-preview arena-panel" aria-label={t('Original video', 'Vídeo original', 'Video originale')}>
        {previewUrl ? <VideoPlayer src={previewUrl} title={t('Original video', 'Vídeo original', 'Video originale')}
          fps={reading?.fps} eventTime={reading?.unreliable ? null : reading?.event} onDuration={setDuration} seekRef={seekRef} />
          : <div className="judge-preview-empty">
            <Film size={30} strokeWidth={1.5} aria-hidden="true" />
            <p>{file && preview?.file === file ? t('Preview unavailable. You can still send this clip for review.', 'Vista previa no disponible. Puedes enviar este clip a revisión.', 'Anteprima non disponibile. Puoi comunque inviare questa clip per la revisione.')
              : t('Choose a clip to check the original video before upload.', 'Elige un clip para revisar el vídeo original antes de subirlo.', 'Scegli una clip per controllare il video originale prima di caricarlo.')}</p>
          </div>}
        {result && returnTarget && <button type="button" className="judge-return btn-quiet" onClick={() => {
          const destination = returnTarget.isConnected ? returnTarget : resultRef.current
          destination?.focus()
        }}>
          <CornerDownLeft size={16} aria-hidden="true" />
          {t('Back to evidence', 'Volver a la evidencia', 'Torna alle evidenze')}
        </button>}
        {!result && <p className="judge-hint judge-model-status"><Info size={15} aria-hidden="true" />
          {model === true ? t('Model loaded. Compatibility is checked for each review.', 'Modelo cargado. La compatibilidad se comprueba en cada revisión.', 'Modello caricato. La compatibilità viene verificata a ogni revisione.')
            : model === false ? t('No model loaded. You can still review the apparatus signals and available rules.', 'Sin modelo cargado. Puedes revisar las señales del aparato y las reglas disponibles.', 'Nessun modello caricato. Puoi verificare i segnali dell’apparecchio e le regole disponibili.')
            : t('The server has yet to confirm model availability.', 'El servidor aún debe confirmar la disponibilidad del modelo.', 'Il server deve ancora confermare la disponibilità del modello.')}
        </p>}
      </section>
      {result && reading && <section ref={resultRef} id={resultId} tabIndex={-1} className="judge-result-target"
        aria-label={t('Review result', 'Resultado de revisión', 'Risultato della revisione')}>
        <JudgeResult res={result} reading={reading} duration={duration} seek={seekEvidence} />
      </section>}
    </div>
  </Page>
}

function ProcessingTime() {
  const { t, number } = useI18n()
  const [elapsed, setElapsed] = useState(0)
  useEffect(() => {
    const start = performance.now()
    const timer = window.setInterval(() => setElapsed(Math.floor((performance.now() - start) / 1000)), 1000)
    return () => window.clearInterval(timer)
  }, [])
  return <p className="judge-hint">{t('Waiting for a response', 'Esperando respuesta', 'In attesa della risposta')} · {number(elapsed, 0)} s</p>
}

function ReviewError({ failure }: { failure: Failure }) {
  const { t } = useI18n()
  const { reason, details, status } = failure
  const flags = reviewFlags(details)
  const message = {
    network: t('Connection lost. Check your network and retry.', 'Se perdió la conexión. Revisa la red y vuelve a intentarlo.', 'Connessione persa. Controlla la rete e riprova.'),
    size: t('This clip exceeds the upload limit. Choose a smaller file.', 'El clip supera el límite de subida. Elige un archivo más pequeño.', 'La clip supera il limite di caricamento. Scegli un file più piccolo.'),
    weapon: t('The returned weapon differs from your selection. Check your choice and retry.', 'El arma devuelta difiere de tu selección. Compruébala y reintenta.', 'L’arma restituita è diversa da quella selezionata. Controlla e riprova.'),
    contract: t('Incomplete review response. Retry to request a fresh reading.', 'Respuesta de revisión incompleta. Reintenta para pedir otra lectura.', 'Risposta della revisione incompleta. Riprova per richiedere una nuova lettura.'),
    analysis: flags.includes('no_touch_detected')
      ? t('No event detected. Choose a clip that shows the scoreboard throughout the action.', 'No se detectó el evento. Elige un clip con el marcador visible durante toda la acción.', 'Evento non rilevato. Scegli una clip con il tabellone visibile durante tutta l’azione.')
      : t('The server could not analyse the clip. Check playback or choose another file.', 'El servidor no pudo analizar el clip. Comprueba la reproducción o elige otro archivo.', 'Il server non ha potuto analizzare la clip. Verifica la riproduzione o scegli un altro file.'),
    server: t('The server could not complete this review. Retry with the selected clip.', 'El servidor no pudo completar la revisión. Reintenta con el clip elegido.', 'Il server non ha potuto completare la revisione. Riprova con la clip selezionata.'),
  }[reason === 'server' && flags.includes('no_touch_detected') ? 'analysis' : reason]
  return <div className="judge-error">
    <p role="alert" className="judge-warning"><CircleAlert size={17} aria-hidden="true" />
      <span>{message}{status ? ` (HTTP ${status})` : ''}</span>
    </p>
    {details && <Diagnostics details={details} />}
  </div>
}
