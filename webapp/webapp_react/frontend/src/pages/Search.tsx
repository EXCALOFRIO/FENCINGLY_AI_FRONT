import { lazy, Suspense, useCallback, useMemo, useState } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { Activity, ArrowUpRight, CalendarDays, Clock3, Film, Gavel, Swords, UsersRound } from 'lucide-react'
import FencerSearch, { clearRecent, pushRecent, readRecent } from '../components/FencerSearch'
import Flag from '../components/Flag'
import Photo from '../components/Photo'
import FencingDiagram from '../components/FencingDiagram'
import { Empty, ErrorBox, Skeleton, SkeletonCard } from '../components/ui'
import { useSWR, prefetch } from '../lib/swr'
import { urls, parseFencerResults, type FencerHit } from '../lib/api'
import { countryName } from '../lib/flags'
import { countLabel } from '../lib/evidence'
import { useI18n } from '../lib/i18n'
import { useVersion } from '../lib/version'

const FieExplorer = lazy(() => import('../components/analysis/FieExplorer'))

/** `/` = Buscar: logo pequeno, buscador grande centrado, recientes y 6 destacados. Nada mas. */
export default function Search() {
  const { t } = useI18n()
  const { data: version } = useVersion()
  const nav = useNavigate()
  const [sp, setSp] = useSearchParams()
  const fie = sp.get('view') === 'fie'
  const setView = (fie: boolean) => { const next = new URLSearchParams(sp); if (fie) next.set('view', 'fie'); else next.delete('view'); setSp(next); window.scrollTo({ top: 0, behavior: 'auto' }) }
  const top = useSWR<{ results: FencerHit[] }>(fie ? null : urls.fencers('', 12))
  const archive = useMemo(() => parseFencerResults(top.data), [top.data])
  const topError = top.error || (!top.loading && archive === null ? t('Archive profiles could not be read. Try again.', 'No se pudo interpretar la lista de perfiles. Reinténtalo.', 'Impossibile leggere l’elenco dei profili. Riprova.') : null)
  const [recent, setRecent] = useState(() => readRecent().slice(0, 6))
  const onSelect = useCallback((n: string) => nav(`/t/${encodeURIComponent(n)}`), [nav])
  const featured = useMemo(() => {
    const seen = new Set(recent.map(r => r.name))
    return (archive ?? []).filter(h => !seen.has(h.name)).slice(0, 6)
  }, [archive, recent])
  return (
    <div className="arena-page arena-search-page">
      <div className="arena-search-toolbar">
        <div className="arena-view-switch" role="group" aria-label={t('Search area', 'Área de búsqueda', 'Area di ricerca')}>
          <button type="button" aria-pressed={!fie} onClick={() => setView(false)}><UsersRound className="h-4 w-4 shrink-0" aria-hidden="true" />{t('Fencers', 'Tiradores', 'Schermidori')}</button>
          <button type="button" aria-pressed={fie} onClick={() => setView(true)}><CalendarDays className="h-4 w-4 shrink-0" aria-hidden="true" />{t('FIE events', 'Eventos FIE', 'Eventi FIE')}</button>
        </div>
        <span className="arena-kicker hidden lg:block">{t('Explore the evidence', 'Explora la evidencia', 'Esplora le evidenze')}</span>
      </div>
      {fie ? <div key="fie" className="arena-reveal mt-6"><Suspense fallback={<div className="arena-panel p-5"><SkeletonCard lines={6} /></div>}><FieExplorer /></Suspense></div> : <div key="fencers" className="arena-reveal">
        <section className="arena-search-hero" aria-labelledby="search-heading">
          <div className="arena-hero-copy">
            <p className="arena-kicker text-[var(--arena-accent)]">{t('Foil analysis workspace', 'Espacio de análisis de florete', 'Workspace di analisi del fioretto')}</p>
            <h1 id="search-heading" className="arena-hero-title">{t('Fencing.', 'Esgrima.', 'Scherma.')}<span>{t('In focus.', 'En detalle.', 'Da vicino.')}</span></h1>
            <p className="arena-hero-description">{t('Profiles, video and movement. A clearer view of the evidence available.', 'Perfiles, vídeo y movimiento. Una visión clara de la evidencia disponible.', 'Profili, video e movimento. Una lettura chiara delle evidenze disponibili.')}</p>
            {version?.manifest === null && archive?.length === 0 && !topError ? <div className="arena-search-field">
              <p className="muted mb-3 text-sm">{t('Open a local report to review clips and profiles.', 'Abre un informe local para revisar vídeos y perfiles.', 'Apri un rapporto locale per rivedere video e profili.')}</p>
              <Link className="btn-primary" to="/campanas"><Film className="h-4 w-4" aria-hidden="true" />{t('Open campaigns', 'Abrir campañas', 'Apri campagne')}</Link>
            </div> : <div className="arena-search-field">
              <div className="arena-search-field-heading"><p className="text-sm font-semibold">{t('Find a fencer', 'Busca un tirador', 'Cerca uno schermidore')}</p><span className="arena-key-hint" aria-hidden="true"><kbd>/</kbd>{t('to search', 'para buscar', 'per cercare')}</span></div>
              <FencerSearch onSelect={onSelect} large autoFocus placeholder={t('Name or surname…', 'Nombre o apellido…', 'Nome o cognome…')} />
              <p className="muted mt-2.5 text-xs leading-relaxed">{t('Type a name, then choose a profile from the active archive.', 'Escribe un nombre y elige un perfil del archivo activo.', 'Digita un nome e scegli un profilo dall’archivio attivo.')}</p>
            </div>}
          </div>
          <aside className="arena-panel arena-hero-visual" aria-label={t('Conceptual fencing illustration', 'Ilustración conceptual de esgrima', 'Illustrazione concettuale della scherma')}>
            <p className="arena-kicker">{t('Observe. Compare. Review.', 'Observa. Compara. Revisa.', 'Osserva. Confronta. Rivedi.')}</p>
            <div className="arena-hero-art"><FencingDiagram kind="fencer" /></div>
            <div className="arena-mode-tags"><span><Film className="h-4 w-4" aria-hidden="true" />{t('Video', 'Vídeo', 'Video')}</span><span><Activity className="h-4 w-4" aria-hidden="true" />{t('Movement', 'Movimiento', 'Movimento')}</span><span><Swords className="h-4 w-4" aria-hidden="true" />{t('Matchups', 'Duelos', 'Confronti')}</span></div>
          </aside>
        </section>

        {recent.length > 0 && <section className="arena-section" aria-labelledby="recent-heading">
          <div className="arena-section-heading"><h2 id="recent-heading" className="arena-kicker flex items-center gap-2"><Clock3 className="h-4 w-4" aria-hidden="true" />{t('Recently viewed', 'Vistos recientemente', 'Visualizzati di recente')}</h2><button type="button" className="btn-quiet text-xs" onClick={() => { clearRecent(); setRecent([]) }}>{t('Clear history', 'Limpiar historial', 'Cancella cronologia')}</button></div>
          <div className="flex flex-wrap gap-2">{recent.map(h => <Chip key={h.name} hit={h} />)}</div>
        </section>}

        <section className="arena-section" aria-labelledby="archive-heading">
          <div className="arena-section-heading"><div><p className="arena-kicker">{t('Start exploring', 'Empieza a explorar', 'Inizia a esplorare')}</p><h2 id="archive-heading" className="mt-1 text-lg font-semibold tracking-tight">{t('From the active archive', 'Del archivo activo', 'Dall’archivio attivo')}</h2></div><UsersRound className="h-5 w-5 shrink-0 text-[var(--arena-muted)]" strokeWidth={1.5} aria-hidden="true" /></div>
          {topError && <div className="mb-4"><ErrorBox error={topError} onRetry={top.reload} /><p className="muted mt-2 text-xs">{t('You can still try searching by name.', 'Puedes seguir buscando por nombre.', 'Puoi comunque provare a cercare per nome.')}</p></div>}
          {archive && featured.length > 0 && (
            <ul className="arena-profile-grid" aria-label={t('Archive profiles', 'Perfiles del archivo', 'Profili dell’archivio')}>
              {featured.map(hit => <li key={hit.name} className="min-w-0"><ProfileCard hit={hit} /></li>)}
            </ul>
          )}
          {archive && featured.length === 0 && (
            <Empty>
              {archive.length > 0 ? t('This selection is already in your recently viewed profiles.', 'Esta selección ya aparece en tus perfiles recientes.', 'Questa selezione è già presente nei profili visualizzati di recente.') : <>
                <p>{t('Choose a workspace with a manifest to search by name.', 'Elige un espacio de trabajo con manifiesto para buscar por nombre.', 'Scegli uno spazio di lavoro con un manifesto per cercare per nome.')}</p>
                <Link className="btn-ghost mt-4" to="/?ajustes=datos">{t('Open workspace settings', 'Abrir ajustes del workspace', 'Apri impostazioni del workspace')}</Link>
              </>}
            </Empty>
          )}
          {top.loading && !archive && (
            <div role="status" aria-label={t('Loading archive profiles', 'Cargando perfiles del archivo', 'Caricamento dei profili dell’archivio')} aria-busy="true">
              <span className="sr-only">{t('Loading profiles…', 'Cargando perfiles…', 'Caricamento dei profili…')}</span>
              <div className="arena-profile-grid">
                {Array.from({ length: 6 }).map((_, i) => <div key={i} className="arena-panel p-4">
                  <div className="flex items-center gap-3"><Skeleton className="h-11 w-11 shrink-0" /><div className="min-w-0 flex-1 space-y-2"><Skeleton className="h-3.5 w-3/4" /><Skeleton className="h-3 w-1/2" /></div></div>
                  <Skeleton className="mt-5 h-3 w-1/3" />
                </div>)}
              </div>
            </div>
          )}
        </section>

        <div className="arena-quick-routes">
          <Link to="/?view=fie" className="arena-route-card"><span className="arena-route-icon"><CalendarDays className="h-5 w-5" strokeWidth={1.75} aria-hidden="true" /></span><span className="min-w-0 flex-1"><span className="block text-sm font-semibold">{t('Event publications', 'Publicaciones de eventos', 'Pubblicazioni degli eventi')}</span><span className="muted mt-1 block text-xs leading-relaxed">{t('Explore FIE records by season and scope.', 'Explora registros FIE por temporada y ámbito.', 'Esplora i dati FIE per stagione e ambito.')}</span></span><ArrowUpRight className="h-4 w-4 shrink-0 muted" aria-hidden="true" /></Link>
          <Link to="/arbitrar" className="arena-route-card"><span className="arena-route-icon arena-route-icon-violet"><Gavel className="h-5 w-5" strokeWidth={1.75} aria-hidden="true" /></span><span className="min-w-0 flex-1"><span className="block text-sm font-semibold">{t('Review a clip', 'Revisar un clip', 'Rivedi un clip')}</span><span className="muted mt-1 block text-xs leading-relaxed">{t('Open the refereeing workspace.', 'Abre el espacio de revisión arbitral.', 'Apri il workspace di revisione arbitrale.')}</span></span><ArrowUpRight className="h-4 w-4 shrink-0 muted" aria-hidden="true" /></Link>
        </div>
      </div>}
    </div>
  )
}

function ProfileCard({ hit }: { hit: FencerHit }) {
  const { t } = useI18n()
  return <Link to={`/t/${encodeURIComponent(hit.name)}`} className="arena-profile-card" onClick={() => pushRecent(hit)} onFocus={() => prefetch(urls.header(hit.name))} onMouseEnter={() => prefetch(urls.header(hit.name))}>
    <div className="flex min-w-0 items-start gap-3"><Photo src={hit.has_photo ? urls.photo(hit.name) : null} name={hit.name} size={44} rounded="rounded-xl" /><div className="min-w-0 flex-1"><span className="block text-sm font-semibold leading-snug [overflow-wrap:anywhere]">{hit.name}</span><span className="muted mt-2 flex items-center gap-2 text-xs"><Flag code={hit.flag ?? hit.country} size={16} /><span className="min-w-0 break-words">{countryName(hit.flag ?? hit.country, hit.country) || t('Country not supplied', 'País no informado', 'Paese non indicato')}</span></span></div></div>
    <div className="arena-profile-card-footer"><span className="muted text-xs">{t('Indexed clips', 'Clips indexados', 'Clip indicizzati')} <span className="ml-1 font-semibold tabular-nums text-[var(--arena-text)]">{countLabel(hit.touches)}</span></span><ArrowUpRight className="h-4 w-4 shrink-0" aria-hidden="true" /></div>
  </Link>
}

/** Chip de tirador: foto pequena redonda + bandera + nombre. Prefetch del perfil al pasar el raton. */
export function Chip({ hit, sub, to }: { hit: FencerHit; sub?: string; to?: string }) {
  return (
    <Link to={to ?? `/t/${encodeURIComponent(hit.name)}`} className="fchip" onClick={() => pushRecent(hit)} onFocus={() => prefetch(urls.header(hit.name))} onMouseEnter={() => prefetch(urls.header(hit.name))}>
      <Photo src={hit.has_photo ? urls.photo(hit.name) : null} name={hit.name} size={28} rounded="rounded-full" />
      <Flag code={hit.flag ?? hit.country} size={14} />
      <span className="min-w-0 leading-tight">
        <span className="block break-words font-medium [overflow-wrap:anywhere]">{hit.name}</span>
        {sub && <span className="muted mt-0.5 block text-xs">{sub}</span>}
      </span>
    </Link>
  )
}
