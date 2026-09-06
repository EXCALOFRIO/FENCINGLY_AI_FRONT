import { useCallback, useMemo, useState, type MouseEvent } from 'react'
import { ExternalLink } from 'lucide-react'
import VideoPlayer from './VideoPlayer'
import { Modal } from './ui'
import { clipTitleFor, isVideoUrl, mdToHtml } from '../lib/format'
import { useI18n } from '../lib/i18n'

/**
 * Renderiza markdown (renderizador minimo propio, HTML escapado) y captura los clics en enlaces a video (.mp4):
 * con `onVideo` se abre en el reproductor; sin el (o con ctrl/cmd/shift) se deja el comportamiento normal (pestana nueva).
 */
export default function Markdown({ md, onVideo, className = '' }: { md: string; onVideo?: (url: string, title: string) => void; className?: string }) {
  const html = useMemo(() => mdToHtml(md), [md])
  const onClick = useCallback((e: MouseEvent<HTMLDivElement>) => {
    if (!onVideo) return
    const a = (e.target as HTMLElement).closest('a') as HTMLAnchorElement | null
    if (!a) return
    const href = a.getAttribute('href') ?? ''
    if (!isVideoUrl(href) || e.ctrlKey || e.metaKey || e.shiftKey || e.button !== 0) return
    e.preventDefault()
    onVideo(href, clipTitleFor(a))
  }, [onVideo])
  return <div className={`prose-md ${className}`} onClick={onClick} dangerouslySetInnerHTML={{ __html: html }} />
}

/** Markdown + reproductor modal para sus enlaces a clips (.mp4): el reproductor existente, con enlace para abrir en pestana nueva. */
export function MarkdownWithClips({ md, className = '' }: { md: string; className?: string }) {
  const { t } = useI18n()
  const [clip, setClip] = useState<{ url: string; title: string } | null>(null)
  const onVideo = useCallback((url: string, title: string) => setClip({ url, title }), [])
  const close = useCallback(() => setClip(null), [])
  return (
    <>
      <Markdown md={md} onVideo={onVideo} className={className} />
      <Modal open={!!clip} onClose={close} title={clip?.title}>
        {clip && (
          <div className="space-y-2">
            <VideoPlayer src={clip.url} local={clip.url.startsWith('/media/')} title={clip.title} />
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-zinc-500">
              <span>{t('Remote clips may take a moment to load. If playback fails, open the source in a new tab.', 'Los clips remotos pueden tardar en cargar. Si no se reproducen, abre la fuente en otra pestaña.')}</span>
              <a className="btn-ghost text-xs" href={clip.url} target="_blank" rel="noreferrer"><ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />{t('Open in a new tab', 'Abrir en otra pestaña')}</a>
            </div>
          </div>
        )}
      </Modal>
    </>
  )
}
