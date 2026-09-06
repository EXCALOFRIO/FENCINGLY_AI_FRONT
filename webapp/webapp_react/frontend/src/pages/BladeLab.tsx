import { useSearchParams } from 'react-router-dom'
import { ScanLine } from 'lucide-react'
import { Page, Empty, ErrorBox, Skeleton } from '../components/ui'
import { SelectField } from '../components/analysis/AnalysisUI'
import BladeReview from '../components/analysis/BladeReview'
import { urls } from '../lib/api'
import { useSWR } from '../lib/swr'
import { useI18n } from '../lib/i18n'
import { validBladeListing, type BladeListing } from '../lib/blades'

export default function BladeLab() {
  const { t } = useI18n()
  const [params, setParams] = useSearchParams()
  const request = useSWR<BladeListing>(urls.bladeReviews)
  const listing = validBladeListing(request.data) ? request.data : null
  const error = request.error || (request.data && !listing ? t('Blade review list contract mismatch', 'La lista de revisiones de hojas no cumple el contrato', 'L’elenco delle revisioni delle lame non rispetta il contratto') : null)
  const reviews = listing?.reviews.filter(row => row.available) ?? []
  const clip = params.get('clip') || reviews[0]?.clip_id || ''
  return <Page title={t('Blade image laboratory', 'Laboratorio de hojas en imagen', 'Laboratorio delle lame nell’immagine')} subtitle={t('Inspect experimental line evidence, compare it with the original frame and keep unknown intervals visible.', 'Examina evidencia lineal experimental, compárala con el fotograma original y conserva visibles los intervalos desconocidos.', 'Esamina evidenze lineari sperimentali, confrontale con il fotogramma originale e mantieni visibili gli intervalli sconosciuti.')} actions={<span className="flex items-center gap-2 rounded-full border px-3 py-1 text-xs"><ScanLine size={14} aria-hidden="true" />{t('Research preview', 'Vista de investigación', 'Anteprima di ricerca')}</span>}>
    <div className="mx-auto max-w-6xl space-y-4">
      <p className="muted text-sm leading-relaxed">{t('Only precomputed local reviews are loaded. This page does not run a detector, download videos or assign right of way. The same viewer is available when inspecting a clip from a fencer or bout.', 'Sólo se cargan revisiones locales precalculadas. Esta página no ejecuta un detector, descarga vídeos ni asigna prioridad. El mismo visor está disponible al examinar un clip de un tirador o asalto.', 'Vengono caricate solo revisioni locali precalcolate. Questa pagina non esegue rilevatori, scarica video o assegna priorità. Lo stesso visualizzatore è disponibile esaminando una clip di uno schermidore o di un assalto.')}</p>
      {error && <ErrorBox error={error} onRetry={request.reload} />}
      {request.loading && !clip ? <Skeleton className="h-16" /> : <SelectField label={t('Exact source clip', 'Clip de origen exacto', 'Clip sorgente esatta')} value={clip} onChange={value => setParams({ clip: value })}>{!reviews.some(row => row.clip_id === clip) && <option value={clip}>{clip || t('No review available', 'Sin revisión disponible', 'Nessuna revisione disponibile')}</option>}{reviews.map(row => <option key={row.clip_id} value={row.clip_id}>{Array.isArray(row.actor_labels) && row.actor_labels.every(label => typeof label === 'string') && row.actor_labels.length ? row.actor_labels.join(' / ') : row.clip_id} · {row.clip_id}</option>)}</SelectField>}
      {clip ? <div className="arena-panel p-3 sm:p-5"><BladeReview key={clip} clipId={clip} /></div> : !request.loading && !error && <Empty>{t('No local blade artifacts are installed. They must be generated explicitly from an existing local video.', 'No hay artefactos locales de hojas instalados. Deben generarse explícitamente a partir de un vídeo local existente.', 'Non sono installati artefatti locali delle lame. Devono essere generati esplicitamente da un video locale esistente.')}</Empty>}
    </div>
  </Page>
}
