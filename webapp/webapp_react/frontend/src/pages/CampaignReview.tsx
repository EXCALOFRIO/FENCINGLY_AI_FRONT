import { useCallback, useEffect, useRef, useState } from 'react'
import { ChevronLeft, ChevronRight, Download, Eye, EyeOff, FileVideo, Import, Save } from 'lucide-react'
import { FileChoice } from '../components/FileChoice'
import VideoPlayer from '../components/VideoPlayer'
import type { SeekVideo } from '../components/VideoTimeline'
import { useI18n } from '../lib/i18n'
import {
  readReviews, reviewFile, sampleAt, validReview, videoHash,
  type Choice, type Clip, type Model, type Report, type Review,
} from '../lib/campaign'
import { ClipEvidence, Track } from './CampaignEvidence'

function ReviewForm({ clip, saved, ready, onSave }: {
  clip: Clip
  saved?: Review
  ready: boolean
  onSave: (review: Review) => void
}) {
  const { t } = useI18n()
  const [start, setStart] = useState<Choice>(saved?.inicio ?? null)
  const [priority, setPriority] = useState<Choice>(saved?.prioridad ?? null)
  const [tournament, setTournament] = useState(clip.torneo || saved?.torneo || '')
  const [changed, setChanged] = useState(false)
  const canReview = !!clip.ancla && !!clip.sha256_video
  const two = clip.lectura === 'dos'
  function choices(value: Choice, update: (x: Choice) => void, label: string) {
    return <label className="block text-sm font-medium">{label}
      <select className="input mt-1" value={value ?? ''} onChange={event => {
        update((event.target.value || null) as Choice)
        setChanged(true)
      }}>
        <option value="">{t('Unclear', 'Dudoso', 'Incerto')}</option>
        <option value="left">{t('Left', 'Izquierda', 'Sinistra')}</option>
        <option value="right">{t('Right', 'Derecha', 'Destra')}</option>
        <option value="neither">{t('Neither', 'Ninguno', 'Nessuno')}</option>
      </select>
    </label>
  }
  return <section className="arena-panel campaign-card space-y-3">
    <h3 className="font-semibold">{t('Your review', 'Tu revisión', 'La tua revisione')}</h3>
    {!canReview ? <p className="muted text-sm">{t('A verified video and a usable light anchor are required.', 'Hace falta un vídeo verificable y una referencia de luz válida.', 'Sono necessari un video verificabile e un riferimento luce valido.')}</p> :
      <form onSubmit={event => {
        event.preventDefault()
        const row = {
          id: clip.id, ancla: clip.ancla, sha256_video: clip.sha256_video, torneo: tournament.trim(),
          inicio: start, prioridad: two ? priority : null,
        }
        if (ready && validReview(row, clip)) { onSave(row); setChanged(false) }
      }}>
        <fieldset className="space-y-3" disabled={!ready}>
          {!clip.torneo && <label className="block text-sm">{t('Tournament ID', 'Identificador del torneo', 'ID torneo')}
            <input required className="input mt-1" value={tournament} onChange={event => { setTournament(event.target.value); setChanged(true) }} />
          </label>}
          {choices(start, setStart, t('Who initiated?', '¿Quién inició?', 'Chi ha iniziato?'))}
          {two ? choices(priority, setPriority, t('Who had priority?', '¿Quién tenía prioridad?', 'Chi aveva la priorità?')) :
            <p className="muted text-xs">{t('Priority labels require two lights.', 'La etiqueta de prioridad requiere dos luces.', 'L’etichetta di priorità richiede due luci.')}</p>}
          <button className="btn-primary w-full" disabled={!tournament.trim() || (!!saved && !changed)}>
            <Save size={16} aria-hidden="true" />
            {saved && !changed ? t('Review saved', 'Revisión guardada', 'Revisione salvata') : t('Save review', 'Guardar revisión', 'Salva revisione')}
          </button>
        </fieldset>
        <p className="muted mt-3 text-xs leading-relaxed">{ready
          ? t('Leave uncertain labels blank. Download your reviews before leaving.', 'Deja las etiquetas dudosas sin asignar. Descarga tus revisiones antes de salir.', 'Lascia vuote le etichette incerte. Scarica le revisioni prima di uscire.')
          : t('Open the matching MP4 to annotate.', 'Abre el MP4 correspondiente para anotar.', 'Apri il file MP4 corrispondente per annotare.')}</p>
      </form>}
  </section>
}

function ClipReview({ clip, saved, model, active, onSave }: {
  clip: Clip
  saved?: Review
  model: Model | null
  active: boolean
  onSave: (review: Review) => void
}) {
  const { t } = useI18n()
  const [source, setSource] = useState<string | null>(null)
  const [duration, setDuration] = useState<number | null>(null)
  const [state, setState] = useState<'idle' | 'checking' | 'mismatch' | 'failed'>('idle')
  const [visible, setVisible] = useState(false)
  const anchor = clip.ancla == null ? null : clip.ancla / clip.fps
  const [sample, setSample] = useState(() => sampleAt(clip, anchor ?? 0))
  const seek = useRef<SeekVideo | null>(null)
  const attempt = useRef(0)
  const sync = useCallback((time: number) => setSample(sampleAt(clip, time)), [clip])
  useEffect(() => () => { attempt.current++ }, [])
  useEffect(() => () => { if (source) URL.revokeObjectURL(source) }, [source])

  async function attach(file: File) {
    const id = ++attempt.current
    setState('checking')
    setSource(null)
    setDuration(null)
    try {
      const hash = await videoHash(file)
      if (id !== attempt.current) return
      if (hash !== clip.sha256_video) { setState('mismatch'); return }
      setSource(URL.createObjectURL(file))
      setState('idle')
    } catch {
      if (id === attempt.current) setState('failed')
    }
  }

  function move(index: number) {
    setSample(index)
    seek.current?.(clip.serie[index][0] / clip.fps, false)
  }
  const ready = !!source && !!duration && anchor != null && anchor < duration
  return <div className="campaign-review">
    <div className="min-w-0 space-y-4">
      <div className="arena-panel campaign-card space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="min-w-0 break-all text-sm font-semibold">{clip.id}.mp4</h3>
          {clip.sha256_video && <FileChoice accept="video/mp4,.mp4" onChoose={attach}><FileVideo size={16} aria-hidden="true" />
            {source ? t('Change video', 'Cambiar vídeo', 'Cambia video') : t('Open video', 'Abrir vídeo', 'Apri video')}
          </FileChoice>}
        </div>
        {state === 'checking' && <p role="status">{t('Checking video SHA-256…', 'Comprobando SHA-256 del vídeo…', 'Verifica SHA-256 del video…')}</p>}
        {state === 'failed' && <p role="alert">{t('Could not verify the file. Open the app locally or over HTTPS.', 'No se pudo verificar el archivo. Abre la aplicación en local o mediante HTTPS.', 'Verifica del file non riuscita. Apri l’app in locale o tramite HTTPS.')}</p>}
        {state === 'mismatch' && <p role="alert">{t('The video does not match the selected clip.', 'El vídeo no corresponde al clip seleccionado.', 'Il video non corrisponde al clip selezionato.')}</p>}
        {source && active && <VideoPlayer src={source} title={clip.id} fps={clip.fps} eventTime={anchor} onTime={sync} onDuration={setDuration} seekRef={seek} />}
        <Track clip={clip} index={sample} onMove={move} />
      </div>
      <ClipEvidence clip={clip} model={model} visible={visible} onJump={frame => {
        setSample(sampleAt(clip, frame / clip.fps))
        seek.current?.(frame / clip.fps)
      }} />
    </div>
    <aside className="min-w-0 space-y-4">
      <ReviewForm key={JSON.stringify(saved)} clip={clip} ready={ready} saved={saved} onSave={onSave} />
      <button type="button" className="btn-ghost w-full" aria-expanded={visible} onClick={() => setVisible(!visible)}>
        {visible ? <EyeOff size={18} /> : <Eye size={18} />}
        {visible ? t('Hide result and estimate', 'Ocultar resultado y estimación', 'Nascondi risultato e stima')
          : t('Reveal result and estimate', 'Ver resultado y estimación', 'Mostra risultato e stima')}
      </button>
    </aside>
  </div>
}

function download(reviews: Review[]) {
  const url = URL.createObjectURL(new Blob([reviewFile(reviews)], { type: 'application/json' }))
  const link = document.createElement('a')
  link.href = url
  link.download = 'revisiones.json'
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function ClipWorkspace({ report, active, onDirty }: { report: Report; active: boolean; onDirty: (dirty: boolean) => void }) {
  const { t, number } = useI18n()
  const [index, setIndex] = useState(0)
  const [reviews, setReviews] = useState<Review[]>([])
  const [error, setError] = useState(false)
  const [loading, setLoading] = useState(false)
  const clip = report.clips[index]
  const ids = new Set(reviews.map(r => r.id))

  async function restore(file: File) {
    setLoading(true)
    setError(false)
    try {
      const rows = readReviews(JSON.parse(await file.text()), report.clips)
      if (!rows) { setError(true); return }
      if (reviews.length && !window.confirm(t('Replace the reviews in this session?', '¿Sustituir las revisiones de esta sesión?', 'Sostituire le revisioni di questa sessione?'))) return
      setReviews(rows)
      onDirty(false)
    } catch { setError(true) }
    finally { setLoading(false) }
  }

  function save(row: Review) {
    if (reviews.some(r => r.sha256_video === row.sha256_video && r.id !== row.id)) { setError(true); return }
    setReviews([...reviews.filter(r => r.id !== row.id), row])
    setError(false)
    onDirty(true)
  }

  return <div className="space-y-4">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <p role="status" className="muted text-sm">{t('Reviewed', 'Revisados', 'Rivisti')} · {number(reviews.length, 0)} / {number(report.clips.length, 0)}</p>
      <fieldset className="flex flex-wrap gap-2" disabled={loading}>
        <FileChoice onChoose={restore} accept=".json,application/json"><Import size={16} />{t('Load reviews', 'Cargar revisiones', 'Carica revisioni')}</FileChoice>
        <button className="btn-ghost" type="button" disabled={!reviews.length} onClick={() => { download(reviews); onDirty(false) }}>
          <Download size={16} />{t('Save to file', 'Descargar revisiones', 'Scarica revisioni')}
        </button>
      </fieldset>
    </div>
    {report.clips.length < report.estado.completos && <p className="muted text-sm">{t('The export includes detailed tracks for a subset of the campaign.', 'La exportación incluye trayectorias de una parte de la campaña.', 'L’esportazione include le traiettorie di una parte della campagna.')}</p>}
    {error && <p role="alert">{t('Check for duplicate videos or a mismatch in clip, hash, tournament or light frame.', 'Comprueba si hay vídeos duplicados o diferencias de clip, huella, torneo o fotograma de luz.', 'Verifica eventuali duplicati o differenze di clip, hash, torneo o fotogramma della luce.')}</p>}
    <div className="flex items-center gap-2">
      <button type="button" className="btn-ghost !p-2" aria-label={t('Previous clip', 'Clip anterior', 'Clip precedente')} disabled={index === 0} onClick={() => setIndex(index - 1)}><ChevronLeft size={20} /></button>
      <select className="input min-w-0 flex-1" aria-label={t('Review clip', 'Clip para revisar', 'Clip da rivedere')} value={index} onChange={e => setIndex(Number(e.target.value))}>
        {report.clips.map((c, i) => <option key={c.id} value={i}>
          {i + 1} · {c.tiradores[0] && c.tiradores[1] ? c.tiradores.join(' / ') : c.id} {c.torneo && ' · ' + c.torneo}
          {ids.has(c.id) && ' · ' + t('Reviewed', 'Revisado', 'Rivisto')}
        </option>)}
      </select>
      <button type="button" className="btn-ghost !p-2" aria-label={t('Next clip', 'Clip siguiente', 'Clip successivo')} disabled={index === report.clips.length - 1} onClick={() => setIndex(index + 1)}><ChevronRight size={20} /></button>
    </div>
    <fieldset disabled={loading} className="min-w-0">
      <ClipReview key={clip.id} clip={clip} saved={reviews.find(r => r.id === clip.id)} model={report.modelo} active={active} onSave={save} />
    </fieldset>
  </div>
}
