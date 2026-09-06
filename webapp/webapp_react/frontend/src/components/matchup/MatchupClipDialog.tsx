import { lazy, Suspense, useState } from 'react'
import { ExternalLink, Film, Link2, Play } from 'lucide-react'
import { Modal, Skeleton } from '../ui'
import VideoPlayer from '../VideoPlayer'
import { isLocalVideo, safeLink } from '../../lib/evidence'
import { useI18n } from '../../lib/i18n'

const MotionReplay = lazy(() => import('../analysis/MotionReplay'))

export interface MatchupClip {
  url: string | null
  title: string
  id?: string
  boutId?: string
}

export type OpenMatchupClip = (url: string | null | undefined, title: string, id?: string, boutId?: string) => void

export default function MatchupClipDialog({ clip, onClose }: { clip: MatchupClip | null; onClose: () => void }) {
  const { t } = useI18n()
  return <Modal open={!!clip} onClose={onClose} title={clip?.title || t('Clip review', 'Revisión del clip', 'Analisi del clip')} wide>
    {clip && <ClipReview key={JSON.stringify([clip.id, clip.url, clip.boutId])} clip={clip} />}
  </Modal>
}

function ClipReview({ clip }: { clip: MatchupClip }) {
  const { t } = useI18n()
  const [mode, setMode] = useState<'replay' | 'original'>(clip.id ? 'replay' : 'original')
  const [localConsent, setLocalConsent] = useState(false)
  const source = safeLink(clip.url)
  const local = isLocalVideo(source)
  return <div className="matchup-viewer">
    <div className="matchup-viewer-context">
      <span className="matchup-badge"><Link2 className="matchup-icon" aria-hidden="true" />{clip.boutId ? t('Exact bout linked', 'Asalto exacto vinculado', 'Assalto esatto collegato') : t('Bout link not verified', 'Vínculo al asalto no verificado', 'Collegamento all’assalto non verificato')}</span>
      <span className="matchup-small">{source ? local ? t('Local video source', 'Fuente de vídeo local', 'Fonte video locale') : t('External video · consent required', 'Vídeo externo · requiere consentimiento', 'Video esterno · consenso richiesto') : t('No video URL supplied in this record', 'Sin URL de vídeo informada en este registro', 'URL video non indicato in questa registrazione')}</span>
    </div>
    <p className="matchup-small matchup-viewer-note">
      {clip.id
        ? t('Replay uses supported 2D source samples, not a 3D reconstruction. Original video playback is independent; a clip is not a final bout result.', 'El replay usa muestras 2D con soporte de la fuente, no una reconstrucción 3D. El vídeo original se reproduce de forma independiente; un clip no es el resultado final de un asalto.', 'Il replay usa campioni 2D supportati dalla fonte, non una ricostruzione 3D. Il video originale viene riprodotto separatamente; un clip non è il risultato finale di un assalto.')
        : clip.boutId
          ? t('This video has an exact bout link, but no clip ID was supplied. No motion replay is requested and a fragment is not treated as a final result.', 'Este vídeo tiene un vínculo al asalto exacto, pero no se proporcionó ID de clip. No se solicita replay de movimiento ni se trata un fragmento como resultado final.', 'Questo video ha un collegamento all’assalto esatto, ma non è stato fornito un ID clip. Non viene richiesto un replay del movimento e un frammento non viene trattato come risultato finale.')
          : t('This report link has no clip ID. No motion replay or exact-bout association is inferred.', 'Este enlace del informe no tiene ID de clip. No se deduce un replay de movimiento ni un vínculo a un asalto exacto.', 'Questo link del rapporto non ha un ID clip. Non viene dedotto un replay del movimento né un collegamento a un assalto esatto.')}
    </p>

    {clip.id && <label className="matchup-select matchup-viewer-mode">
      <span>{t('Review workspace', 'Espacio de revisión', 'Spazio di analisi')}</span>
      <select value={mode} onChange={event => setMode(event.target.value === 'original' ? 'original' : 'replay')}>
        <option value="replay">{t('2D replay & measurements', 'Replay 2D y mediciones', 'Replay 2D e misurazioni')}</option>
        <option value="original">{t('Linked original video', 'Vídeo original vinculado', 'Video originale collegato')}</option>
      </select>
    </label>}

    {mode === 'replay' && clip.id ? <div className="matchup-replay-content">
      <Suspense fallback={<div aria-busy="true"><Skeleton className="aspect-video" /><p className="matchup-small" role="status">{t('Opening the replay tools…', 'Abriendo las herramientas de replay…', 'Apertura degli strumenti di replay…')}</p></div>}>
        <MotionReplay clipId={clip.id} videoUrl={null} />
      </Suspense>
    </div> : source ? local && !localConsent ? <div className="matchup-video-consent">
      <Film aria-hidden="true" />
      <h3>{t('Review the original clip', 'Revisa el clip original', 'Esamina il clip originale')}</h3>
      <p className="matchup-small">{t('The video is loaded only after you choose to view it. No autoplay.', 'El vídeo sólo se carga cuando eliges verlo. Sin reproducción automática.', 'Il video viene caricato solo quando scegli di guardarlo. Nessuna riproduzione automatica.')}</p>
      <button type="button" className="matchup-button matchup-button-primary" onClick={() => setLocalConsent(true)}><Play className="matchup-icon" aria-hidden="true" />{t('Load original video', 'Cargar vídeo original', 'Carica video originale')}</button>
    </div> : <VideoPlayer src={source} local={local} title={clip.title} /> : <div className="matchup-empty">
      <Film className="matchup-empty-icon" aria-hidden="true" /><h3>{t('No original video link', 'Sin enlace al vídeo original', 'Nessun link al video originale')}</h3>
      <p className="matchup-small">{t('The source did not supply a supported video URL. No replacement clip is selected.', 'La fuente no proporcionó una URL de vídeo admitida. No se elige un clip de sustitución.', 'La fonte non ha fornito un URL video supportato. Non viene scelto un clip sostitutivo.')}</p>
    </div>}

    <details className="matchup-disclosure matchup-viewer-source">
      <summary><Link2 className="matchup-icon" aria-hidden="true" /><span>{t('Clip identity & original source', 'Identidad del clip y fuente original', 'Identità del clip e fonte originale')}</span></summary>
      <dl className="matchup-source-grid">
        <div><dt>{t('Clip ID', 'ID del clip', 'ID del clip')}</dt><dd>{clip.id || t('Not supplied', 'No informado', 'Non indicato')}</dd></div>
        <div><dt>{t('Bout ID', 'ID del asalto', 'ID dell’assalto')}</dt><dd>{clip.boutId || t('Not supplied', 'No informado', 'Non indicato')}</dd></div>
        {source && <div className="matchup-source-url"><dt>{t('Video URL · original source', 'URL del vídeo · fuente original', 'URL video · fonte originale')}</dt><dd>{source}</dd></div>}
      </dl>
    </details>
    {source && <div className="matchup-viewer-footer"><p className="matchup-small">{local ? t('Opens the linked local file.', 'Abre el archivo local vinculado.', 'Apre il file locale collegato.') : t('Opening the source contacts the external host.', 'Abrir la fuente contacta con el sitio externo.', 'L’apertura della fonte contatta il sito esterno.')}</p><a className="matchup-button" href={source} target="_blank" rel="noreferrer"><ExternalLink className="matchup-icon" aria-hidden="true" />{t('Open original source', 'Abrir fuente original', 'Apri fonte originale')}</a></div>}
  </div>
}
