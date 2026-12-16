import { useEffect, useState } from 'react'
import { urls } from '../../lib/api'
import { validBladeReview, type BladeReview as LocalReview } from '../../lib/blades'
import { videoHash } from '../../lib/campaign'
import { useI18n } from '../../lib/i18n'
import { useSWR } from '../../lib/swr'
import { ErrorBox, Skeleton } from '../ui'

function Archive({ record }: { record: LocalReview }) {
  const { t, number } = useI18n()
  const [index, setIndex] = useState(0)
  const [loaded, setLoaded] = useState<{ key: string; url: string } | null>(null)
  const [failed, setFailed] = useState(false)
  const [retry, setRetry] = useState(0)
  const frame = record.frames[index]
  const [width, height] = record.image_size
  useEffect(() => {
    let temporary = ''
    const controller = new AbortController()
    async function open() {
      setLoaded(null)
      setFailed(false)
      try {
        const result = await fetch(frame.image_url, { signal: controller.signal, cache: 'no-store' })
        if (!result.ok) throw new Error()
        const source = await result.blob()
        if (await videoHash(source) !== frame.image_sha256 || controller.signal.aborted) throw new Error()
        temporary = URL.createObjectURL(source)
        const image = new Image()
        image.src = temporary
        await image.decode()
        if (image.naturalWidth !== width || image.naturalHeight !== height) throw new Error()
        if (!controller.signal.aborted) setLoaded({ key: frame.image_url, url: temporary })
      } catch {
        if (!controller.signal.aborted) setFailed(true)
      }
    }
    void open()
    return () => { controller.abort(); if (temporary) URL.revokeObjectURL(temporary) }
  }, [frame, width, height, retry])

  return <section className="space-y-4">
    <div className="flex flex-wrap justify-between gap-2 text-sm">
      <strong>{record.artifact_origin === 'reference_example'
        ? t('Reference example', 'Ejemplo de referencia', 'Esempio di riferimento')
        : t('Local workspace', 'Espacio local', 'Area locale')}</strong>
      <span>{width} × {height} px · {number(record.source.fps, 3)} fps</span>
    </div>
    {failed ? <ErrorBox error={t('Missing or inconsistent source frame', 'Fotograma original ausente o incompatible', 'Fotogramma originale mancante o incoerente')} onRetry={() => setRetry(retry + 1)} /> :
      loaded?.key === frame.image_url ? <img src={loaded.url} alt={t('Original frame', 'Fotograma original', 'Fotogramma originale')} className="max-h-[60vh] w-full rounded-lg bg-black object-contain" /> :
        <Skeleton className="aspect-video" />}
    <label className="block text-sm">
      {t('Source frame', 'Fotograma de origen', 'Fotogramma di origine')} {frame.frame_index} · {number(frame.time_s, 3)} s · {number(index + 1, 0)} / {number(record.frames.length, 0)}
      <input className="block min-h-8 w-full accent-[var(--arena-accent)]" type="range" min={0} max={record.frames.length - 1} value={index} onChange={e => setIndex(Number(e.target.value))} />
    </label>
    <p className="muted text-xs">{t('Experimental archive. Contact and priority are unverified.', 'Archivo experimental. Contacto y prioridad sin verificar.', 'Archivio sperimentale. Contatto e priorità non verificati.')}</p>
  </section>
}

export default function BladeReview({ clipId }: { clipId: string }) {
  const { t } = useI18n()
  const { data, error, loading, reload } = useSWR<unknown>(urls.blades(clipId))
  if (loading) return <Skeleton className="aspect-video" />
  if (error || !validBladeReview(data, clipId))
    return <ErrorBox error={error || t('Invalid or missing local review', 'Revisión local ausente o incompatible', 'Revisione locale non valida o mancante')} onRetry={reload} />
  return <Archive key={data.artifact_sha256} record={data} />
}
