import { memo, useEffect, useId, useMemo, useRef, useState } from 'react'
import { useReducedMotion } from 'framer-motion'
import { ExternalLink, Film, Play, RotateCcw, ShieldCheck, X } from 'lucide-react'
import { isLocalVideo, safeLink } from '../lib/evidence'
import { useI18n } from '../lib/i18n'
import VideoTimeline, { type ReviewTools } from './VideoTimeline'
import './VideoPlayer.css'

type VideoPlayerProps = ReviewTools & { src: string | null; local?: boolean; title?: string; autoPlay?: boolean; slow?: boolean }

/** Reproductor mp4 (local via /media o URL remota del manifiesto). Si el remoto no se puede reproducir, ofrece el enlace. */
export default memo(function VideoPlayer(props: VideoPlayerProps) {
  const safe = isLocalVideo(props.src) ? props.src : safeLink(props.src)
  return <VideoSource {...props} key={safe || 'unavailable'} src={safe} />
})

function VideoSource({ src, title, autoPlay = false, slow = false, fps, eventTime, seekRef, onDuration, onTime }: VideoPlayerProps) {
  const { t } = useI18n()
  const reduce = useReducedMotion()
  const descriptionId = useId()
  const ref = useRef<HTMLVideoElement>(null)
  const [failed, setFailed] = useState(false)
  const [authorized, setAuthorized] = useState(false)
  const [expanded, setExpanded] = useState(slow)
  const isLocal = isLocalVideo(src)
  const reviewing = !!seekRef || !!onDuration || !!onTime || !!src?.startsWith('blob:') || eventTime != null
  const tools = reviewing || expanded
  const host = useMemo(() => {
    if (!src || isLocal) return null
    try { return new URL(src, window.location.origin).host } catch { return null }
  }, [src, isLocal])
  useEffect(() => {
    const video = ref.current
    if (!video) return
    video.defaultPlaybackRate = slow ? .5 : 1
    video.playbackRate = video.defaultPlaybackRate
  }, [slow, src, authorized, failed])
  if (!src) return <div className="fencing-video fencing-video-empty"><Film size={25} strokeWidth={1.5} aria-hidden="true" /><p>{t('Video unavailable', 'Vídeo no disponible', 'Video non disponibile')}</p><span>{t('No playable source was supplied.', 'No se ha proporcionado una fuente reproducible.', 'Non è stata fornita una fonte riproducibile.')}</span></div>
  if (!isLocal && !authorized) return <div className="fencing-video fencing-video-empty fencing-video-consent">
    <span className="fencing-video-symbol"><ShieldCheck size={23} strokeWidth={1.5} aria-hidden="true" /></span>
    <div><p>{t('External video', 'Vídeo externo', 'Video esterno')}</p>{host && <span className="fencing-video-host">{host}</span>}</div>
    <span id={descriptionId}>{t('Nothing loads from this host until you choose to connect.', 'No se carga nada de este sitio hasta que elijas conectarte.', 'Non viene caricato nulla da questo sito finché non scegli di connetterti.')}</span>
    <button type="button" className="fencing-video-button" aria-describedby={descriptionId} onClick={() => setAuthorized(true)}><Play size={15} aria-hidden="true" />{t('Load remote video', 'Cargar vídeo remoto', 'Carica video remoto')}</button>
  </div>
  return <div className="fencing-video">
    <div className="fencing-video-stage" data-failed={failed}>
      {!failed ? <video ref={ref} src={src} controls preload={isLocal && !tools ? 'none' : 'metadata'} autoPlay={isLocal && !!autoPlay && !reduce} muted={isLocal && !!autoPlay} playsInline aria-label={title || t('Fencing video', 'Vídeo de esgrima', 'Video di scherma')} onError={() => setFailed(true)} /> : <div className="fencing-video-empty fencing-video-failed" role="status">
        <Film size={24} aria-hidden="true" />
        <p>{t('Playback unavailable', 'Reproducción no disponible', 'Riproduzione non disponibile')}</p>
        <span>{isLocal ? t('This browser could not play the local video.', 'Este navegador no ha podido reproducir el vídeo local.', 'Questo browser non ha potuto riprodurre il video locale.') : t('The external host may block playback in this player.', 'El sitio externo puede bloquear la reproducción en este visor.', 'Il sito esterno potrebbe bloccare la riproduzione in questo lettore.')}</span>
        <div className="fencing-video-actions"><button type="button" className="fencing-video-button" onClick={() => setFailed(false)}><RotateCcw size={14} aria-hidden="true" />{t('Retry', 'Reintentar', 'Riprova')}</button><a className="fencing-video-link" href={src} target="_blank" rel="noreferrer"><ExternalLink size={14} aria-hidden="true" />{t('Open source', 'Abrir fuente', 'Apri fonte')}</a></div>
      </div>}
    </div>
    {!failed && tools && <VideoTimeline media={ref} fps={fps} eventTime={eventTime} seekRef={seekRef} onDuration={onDuration} onTime={onTime} />}
    <div className="fencing-video-footer">
      <span className="fencing-video-caption">{title || (isLocal ? t('Original video · local source', 'Vídeo original · fuente local', 'Video originale · fonte locale') : host)}</span>
      <div>
        {!reviewing && !failed && <button type="button" className="fencing-video-expand" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
          {t('Precision controls', 'Controles de precisión', 'Controlli di precisione')}
        </button>}
        <span className="fencing-video-badge">{isLocal ? t('Local', 'Local', 'Locale') : t('Remote', 'Remoto', 'Remoto')}</span>
        {!isLocal && <button type="button" className="fencing-video-disconnect" onClick={() => { setAuthorized(false); setFailed(false) }}
          aria-label={t('Disconnect remote video', 'Desconectar vídeo remoto', 'Disconnetti video remoto')}
          title={t('Disconnect remote video', 'Desconectar vídeo remoto', 'Disconnetti video remoto')}>
          <X size={14} aria-hidden="true" />
        </button>}
      </div>
    </div>
  </div>
}
