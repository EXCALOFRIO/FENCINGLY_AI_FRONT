import { memo, useState } from 'react'
import { useI18n } from '../lib/i18n'

function localImageSource(src?: string | null) {
  if (!src) return null
  try {
    const url = new URL(src, window.location.href)
    return ((url.protocol === 'http:' || url.protocol === 'https:' || url.protocol === 'blob:') && url.origin === window.location.origin) || /^data:image\/(png|jpeg|webp|gif|avif);/i.test(src) ? src : null
  } catch { return null }
}

/** Foto FIE via el backend (/api/fencers/{name}/photo, cache en disco). Mientras carga, skeleton; si no hay, iniciales con degradado. */
function Photo({ src, name, size = 96, className = '', rounded = 'rounded-2xl' }: { src?: string | null; name: string; size?: number; className?: string; rounded?: string }) {
  const { t } = useI18n()
  const source = localImageSource(src)
  const [result, setResult] = useState<{ src: string; state: 'ok' | 'err' } | null>(null)
  const state = result && result.src === source ? result.state : source ? 'loading' : 'err'
  const initials = name.split(/\s+/).filter(Boolean).map(x => Array.from(x)[0]?.toUpperCase()).slice(0, 2).join('')
  const dimension = Number.isFinite(size) && size > 0 ? size : 96
  const description = state === 'err' ? `${name} · ${t('Photo unavailable', 'Foto no disponible', 'Foto non disponibile')}` : `${t('FIE photo of', 'Foto FIE de', 'Foto FIE di')} ${name}`
  return (
    <div className={`arena-photo ${rounded} ${className}`} style={{ width: dimension, height: dimension }} role="img" aria-label={description} aria-busy={state === 'loading'}>
      {state !== 'ok' && <div className={`arena-photo-fallback ${state === 'loading' ? 'skeleton' : ''}`} style={{ fontSize: Math.max(10, dimension * 0.3) }} aria-hidden="true"><span className="relative z-10">{initials || '—'}</span></div>}
      {source && state !== 'err' && <img key={source} src={source} alt="" aria-hidden="true" width={dimension} height={dimension} loading="lazy" decoding="async"
        className={`arena-photo-image ${state === 'ok' ? 'opacity-100' : 'opacity-0'}`}
        onLoad={() => setResult({ src: source, state: 'ok' })} onError={() => setResult({ src: source, state: 'err' })} />}
    </div>
  )
}

export default memo(Photo)
