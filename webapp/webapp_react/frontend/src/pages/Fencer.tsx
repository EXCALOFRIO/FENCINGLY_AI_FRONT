import { lazy, memo, Suspense, useCallback, useEffect, useId, useMemo, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { ArrowLeft, ArrowRight, ArrowUpRight, BarChart3, ChevronDown, ChevronRight, Film, FileDown, FileText, FilterX, Play, Search as SearchIcon, SlidersHorizontal, Smartphone, Swords } from 'lucide-react'
import Photo from '../components/Photo'
import Flag from '../components/Flag'
import { Chip } from './Search'
import Combat from './Combat'
import { Page, Skeleton, ErrorBox, Empty } from '../components/ui'
import { api, downloadFile, urls, type Clip, type ClipsResponse, type FencerProfileResponse, type SimilarResponse } from '../lib/api'
import { useSWR } from '../lib/swr'
import { countryName } from '../lib/flags'
import { RankingLine } from '../components/Evidence'
import { clipAction, clipOutcome, countLabel, dateLabel, declaredBoutFormat, formatLabel, isLocalVideo, outcomeLabel, scoreLabel, yearRange } from '../lib/evidence'
import { numberLabel, useI18n } from '../lib/i18n'
import { SelectField } from '../components/analysis/AnalysisUI'

const ProfileAnalysis = lazy(() => import('../components/analysis/ProfileAnalysis'))
const MotionReplay = lazy(() => import('../components/analysis/MotionReplay'))
type Tab = 'resumen' | 'videos' | 'ficha' | 'combate'
const TABS: { id: Tab; en: string; es: string; it: string; icon: typeof Film }[] = [
  { id: 'resumen', en: 'Overview', es: 'Resumen', it: 'Sintesi', icon: BarChart3 },
  { id: 'videos', en: 'Videos', es: 'Vídeos', it: 'Video', icon: Film },
  { id: 'ficha', en: 'Coach', es: 'Ficha', it: 'Coach', icon: FileText },
  { id: 'combate', en: 'Matchup', es: 'Duelo', it: 'Duello', icon: Swords },
]

/** `/t/<nombre>`: hero compacto + fila 'Parecidos' + 4 pestanas (?tab=resumen|videos|ficha|combate; combate con &vs=). */
export default function Fencer() {
  const { t } = useI18n()
  const { name = '' } = useParams()
  const decoded = name
  const tabsId = useId()
  const [sp, setSp] = useSearchParams()
  const tab = (['resumen', 'videos', 'ficha', 'combate'].includes(sp.get('tab') ?? '') ? sp.get('tab') : 'resumen') as Tab
  const vs = sp.get('vs') ?? ''
  const [focusedTab, setFocusedTab] = useState<Tab>(tab)
  useEffect(() => setFocusedTab(tab), [tab])
  const prof = useSWR<FencerProfileResponse>(urls.header(decoded))
  const similar = useSWR<SimilarResponse>(tab === 'combate' ? urls.similar(decoded, 6) : null)
  const setTab = useCallback((next: Tab, extra?: Record<string, string>) => {
    const n = new URLSearchParams(sp)
    if (next === 'resumen') n.delete('tab'); else n.set('tab', next)
    if (extra) for (const [key, value] of Object.entries(extra)) { if (value) n.set(key, value); else n.delete(key) }
    setSp(n)
    if (next !== tab) document.getElementById(`${tabsId}-${next}`)?.focus({ preventScroll: true })
  }, [sp, setSp, tab, tabsId])
  const d = prof.data
  return <Page>
    <div className="fencer-profile">
      <Link to="/" className="btn-quiet mb-3 !px-0 text-xs"><ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />{t('Find a fencer', 'Buscar tirador', 'Cerca uno schermidore')}</Link>
      <Hero d={d} loading={prof.loading} name={decoded} type={similar.data?.type?.cluster_name ?? null} onCombat={() => setTab('combate')} compact={tab !== 'resumen'} />
      {prof.error && <details className="profile-disclosure mt-2 text-xs"><summary className="cursor-pointer muted">{t('Identity details could not be loaded; analysis is independent.', 'No se pudieron cargar los datos de identidad; el análisis es independiente.', 'Non è stato possibile caricare i dati anagrafici; l’analisi è indipendente.')}</summary><ErrorBox error={prof.error} onRetry={prof.reload} /></details>}

      {/* pestanas (segmented control) */}
      <div className="profile-tabs mt-4" role="tablist" aria-label={t('Profile sections', 'Secciones del perfil', 'Sezioni del profilo')}>
        {TABS.map(({ id, en, es, it, icon: Icon }, index) => <button key={id} id={`${tabsId}-${id}`} role="tab" type="button" aria-selected={tab === id} aria-controls={`${tabsId}-${id}-panel`} tabIndex={focusedTab === id ? 0 : -1}
          onFocus={() => setFocusedTab(id)} onClick={() => setTab(id)}
          onKeyDown={event => {
            let next = index
            if (event.key === 'ArrowRight') next = (index + 1) % TABS.length
            else if (event.key === 'ArrowLeft') next = (index + TABS.length - 1) % TABS.length
            else if (event.key === 'Home') next = 0
            else if (event.key === 'End') next = TABS.length - 1
            else return
            event.preventDefault()
            document.getElementById(`${tabsId}-${TABS[next].id}`)?.focus()
          }}><Icon className="h-4 w-4 shrink-0" strokeWidth={1.75} aria-hidden="true" /><span>{t(en, es, it)}</span></button>)}
      </div>

      {TABS.map(({ id }) => <section key={id} id={`${tabsId}-${id}-panel`} aria-labelledby={`${tabsId}-${id}`} hidden={tab !== id} className="profile-tab-panel mt-5" role="tabpanel" tabIndex={0}>
        {tab === id && <div key={decoded}>
          {id === 'resumen' && <Resumen d={d} name={decoded} onCombat={b => setTab('combate', { vs: b })} onVideos={() => setTab('videos')} />}
          {id === 'videos' && <Videos name={decoded} />}
          {id === 'ficha' && <Ficha name={decoded} d={d} onVideos={() => setTab('videos')} onCombat={b => setTab('combate', { vs: b })} />}
          {id === 'combate' && <Combat a={decoded} b={vs} photoA={d?.photo_url ?? null} h2h={d?.profile?.h2h ?? []} similar={similar.data?.similar ?? []} onPick={b => setTab('combate', { vs: b })} />}
        </div>}
      </section>)}
      {tab === 'resumen' && <SimilarRow key={decoded} name={decoded} />}
    </div>
  </Page>
}

/* ------------------------------------------------------------------------------------------------------- hero */
function Hero({ d, loading, name, type, onCombat, compact = false }: { d: FencerProfileResponse | null; loading: boolean; name: string; type: string | null; onCombat: () => void; compact?: boolean }) {
  const { t } = useI18n()
  if (!d && !loading) return <header className="athlete-card arena-panel"><div className="athlete-main"><Photo src={null} name={name} size={72} /><div className="min-w-0"><p className="arena-kicker">{t('Fencer profile', 'Perfil del tirador', 'Profilo dello schermidore')}</p><h1 className="mt-1 break-words text-2xl font-semibold tracking-tight">{name}</h1><p className="muted mt-2 text-xs leading-relaxed">{t('Identity details unavailable. Visual analysis loads separately.', 'Datos de identidad no disponibles. El análisis visual carga por separado.', 'Dati anagrafici non disponibili. L’analisi visiva viene caricata separatamente.')}</p></div></div></header>
  if (!d) return <div className="athlete-card arena-panel" aria-busy="true" aria-label={`${t('Loading profile', 'Cargando perfil', 'Caricamento del profilo')} · ${name}`}><div className="athlete-main"><Skeleton className="h-24 w-20 shrink-0 rounded-xl" /><div className="min-w-0 flex-1 space-y-3"><Skeleton className="h-3 w-28" /><Skeleton className="h-8 w-64 max-w-full" /><Skeleton className="h-4 w-72 max-w-full" /></div></div></div>
  const fie = d.fie
  const meta = d.meta
  const flag = d.flag ?? fie?.flag ?? fie?.countryCode ?? meta?.country
  const country = countryName(flag, fie?.country ?? d.country ?? meta?.country)
  const hand = fie?.hand ?? meta?.hand
  const age = fie?.age ?? meta?.age
  const height = fie?.height ?? meta?.height
  const fieId = typeof fie?.id === 'number' && Number.isInteger(fie.id) && fie.id > 0 ? fie.id : null
  const line = [hand ? hand === 'R' ? t('Right-handed', 'Diestro/a', 'Destrorso/a') : hand === 'L' ? t('Left-handed', 'Zurdo/a', 'Mancino/a') : hand : null, age != null ? `${numberLabel(age, 0)} ${t('years', 'años', 'anni')}` : null, height ? `${numberLabel(height)} cm` : null].filter(Boolean)
  const stats = [
    { label: t('Archive clips', 'Clips del archivo', 'Clip in archivio'), value: d.clips_summary.n_touches },
    { label: t('Archive bouts', 'Asaltos del archivo', 'Assalti in archivio'), value: d.clips_summary.n_bouts },
    { label: t('Opponents', 'Rivales', 'Avversari'), value: d.clips_summary.n_opponents },
  ]
  return <header className={`athlete-card arena-panel ${compact ? 'athlete-card-compact' : ''}`}>
    <div className="athlete-decoration" aria-hidden="true" />
    <div className="athlete-topline"><span className="arena-kicker">{t('Fencer profile', 'Perfil del tirador', 'Profilo dello schermidore')}</span><span className="athlete-archive-period">{t('Archive', 'Archivo', 'Archivio')} · {yearRange(d.clips_summary.year_min, d.clips_summary.year_max)}</span></div>
    <div className="athlete-content">
      <div className="athlete-main"><div className="athlete-portrait"><Photo key={d.name} src={d.photo_url ?? null} name={d.name} size={88} rounded="rounded-xl" /></div><div className="min-w-0 flex-1"><h1>{d.name}</h1><div className="athlete-country"><Flag code={flag} size={18} title={country || undefined} /><span>{country || t('Country not supplied', 'País no informado', 'Paese non fornito')}</span></div>{line.length > 0 && <div className="athlete-bio">{line.map(value => <span key={value}>{value}</span>)}</div>}</div></div>
      {!compact && <dl className="athlete-stats" data-profile-archive>{stats.map(stat => <div key={stat.label} className="arena-stat"><dt>{stat.label}</dt><dd>{countLabel(stat.value)}</dd></div>)}</dl>}
    </div>
    <div className="athlete-footer">
      <details className="profile-disclosure athlete-context"><summary><span>{t('Identity & ranking', 'Identidad y ranking', 'Identità e ranking')}</span><ChevronDown className="profile-chevron h-3.5 w-3.5" aria-hidden="true" /></summary><div className="space-y-2 pb-3"><RankingLine context={d.ranking_context ?? d.profile?.ranking_context} legacyRank={fie?.rank ?? meta?.rank} /><p className="muted text-xs leading-relaxed">{t('The ranking snapshot does not describe this historical archive period.', 'La instantánea del ranking no describe este periodo histórico del archivo.', 'L’istantanea del ranking non descrive questo periodo storico dell’archivio.')}</p>{fieId && <a href={`https://fie.org/athletes/${fieId}`} target="_blank" rel="noreferrer" className="btn-quiet !px-0 text-xs">{t('Open FIE profile', 'Abrir perfil FIE', 'Apri il profilo FIE')}<ArrowUpRight className="h-4 w-4" aria-hidden="true" /></a>}{type && <p className="muted text-xs">{t('Legacy similarity descriptor · original source text', 'Descriptor de similitud heredado · texto original de la fuente', 'Descrittore di somiglianza pregresso · testo originale della fonte')}: {type}</p>}</div></details>
      {!compact && <button type="button" className="btn-quiet athlete-matchup text-xs" onClick={onCombat}><Swords className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" />{t('Prepare matchup', 'Preparar duelo', 'Prepara il duello')}<ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" /></button>}
    </div>
  </header>
}

/* ------------------------------------------------------------------------------------------------------- parecidos */
const SimilarRow = memo(function SimilarRow({ name }: { name: string }) {
  const { t } = useI18n()
  const [open, setOpen] = useState(false)
  const request = useSWR<SimilarResponse>(open ? urls.similar(name, 6) : null)
  return <details className="profile-similar profile-disclosure mt-4 text-xs" onToggle={event => setOpen(event.currentTarget.open)}><summary><span>{t('Similar profiles', 'Perfiles parecidos', 'Profili simili')}</span><span className="muted font-normal">{t('Estimated similarity, not a forecast', 'Semejanza estimada, no pronóstico', 'Somiglianza stimata, non una previsione')}</span><ChevronDown className="profile-chevron ml-auto h-4 w-4 shrink-0" aria-hidden="true" /></summary><div className="flex flex-wrap gap-2 pb-3">{request.loading ? <Skeleton className="h-11 w-full" /> : request.error ? <ErrorBox error={request.error} onRetry={request.reload} /> : request.data?.similar.length ? request.data.similar.map(fencer => <Chip key={fencer.name} hit={{ name: fencer.name, touches: fencer.touches, country: fencer.country, flag: fencer.flag, has_photo: fencer.has_photo }} sub={fencer.same_type ? t('Same estimated group', 'Mismo grupo estimado', 'Stesso gruppo stimato') : t('Similar profile', 'Perfil similar', 'Profilo simile')} />) : <p className="muted py-2">{t('No similar profiles are available.', 'No hay perfiles parecidos disponibles.', 'Non sono disponibili profili simili.')}</p>}</div></details>
})

/* ------------------------------------------------------------------------------------------------------- resumen */
function Resumen({ d, name, onCombat, onVideos }: { d: FencerProfileResponse | null; name: string; onCombat: (name: string) => void; onVideos: () => void }) {
  return <Suspense fallback={<Skeleton className="h-96" />}><ProfileAnalysis name={name} legacy={d} onCombat={onCombat} onVideos={onVideos} /></Suspense>
}

/* ------------------------------------------------------------------------------------------------------- videos */
const CLIP_PAGE = 60
const CLIP_AUTO_OPEN = 4
const CLIP_MAX_ROWS = 300
type ClipGroup ={ id: string; label: string; date: string | null; year: number | null; wins: number; losses: number; clips: Clip[] }
const isoDay = (value?: string | null) => typeof value === 'string' && /^\d{4}-\d{2}-\d{2}/.test(value) ? value.slice(0, 10) : null
const byRecency = (a: ClipGroup, b: ClipGroup) => (b.year ?? -1) - (a.year ?? -1) || (a.date === b.date ? 0 : !a.date ? 1 : !b.date ? -1 : a.date < b.date ? 1 : -1) || a.label.localeCompare(b.label)
/** Agrupa clips por torneo: mas reciente primero, sin fecha al final; no se inventa ninguna fecha ausente. */
function clipGroups(clips: Clip[]): ClipGroup[] {
  const groups = new Map<string, ClipGroup>()
  for (const clip of clips) {
    const id = clip.tournament_id || ''
    let group = groups.get(id)
    if (!group) { group = { id, label: clip.tournament_name || clip.tournament_id || '', date: null, year: null, wins: 0, losses: 0, clips: [] }; groups.set(id, group) }
    group.clips.push(clip)
    const outcome = clipOutcome(clip)
    if (outcome === 'win') group.wins += 1
    else if (outcome === 'lose') group.losses += 1
    const day = isoDay(clip.date)
    if (day && (!group.date || day > group.date)) group.date = day
    const year = Number.isInteger(clip.year) ? clip.year : day ? Number(day.slice(0, 4)) : null
    if (year != null && (group.year == null || year > group.year)) group.year = year
  }
  return [...groups.values()].sort(byRecency)
}

function Videos({ name }: { name: string }) {
  const { t, term, locale } = useI18n()
  const clips = useSWR<ClipsResponse>(urls.clips(name, 2000))
  const [sp, setSp] = useSearchParams()
  const outcome = sp.get('video_outcome') ?? ''
  const res = ['win', 'lose', 'unknown'].includes(outcome) ? outcome : 'all'
  const type = sp.get('video_action') ?? ''
  const tour = sp.get('video_tournament') ?? ''
  const format = sp.get('video_format') ?? ''
  const query = sp.get('video_search') ?? ''
  const selectedId = sp.get('video_clip') ?? ''
  const [limits, setLimits] = useState<Record<string, number>>({})
  const [groupState, setGroupState] = useState<Record<string, boolean>>({})
  const videoPaneId = useId()
  const setVideoParams = useCallback((values: Record<string, string>, replace = false) => {
    const next = new URLSearchParams(sp)
    for (const [key, value] of Object.entries(values)) { if (value) next.set(key, value); else next.delete(key) }
    if (next.toString() !== sp.toString()) setSp(next, { replace })
  }, [sp, setSp])
  const selectClip = (clip?: Clip) => { if (clip) setVideoParams({ video_clip: clip.clip_id }) }
  useEffect(() => { setLimits({}); setGroupState({}) }, [res, type, tour, format, query])
  const all = clips.data?.clips ?? []
  const types = useMemo(() => Array.from(new Set(all.map(clipAction).filter((value): value is string => !!value))).sort(), [all])
  const tours = useMemo(() => [...new Map(all.filter(clip => clip.tournament_id).map(clip => [clip.tournament_id, clip.tournament_name || clip.tournament_id])).entries()], [all])
  const formats = useMemo(() => Array.from(new Set(all.map(clip => declaredBoutFormat(clip) || 'unknown'))), [all])
  const rows = useMemo(() => all.filter(clip => (res === 'all' || clipOutcome(clip) === res) && (!type || clipAction(clip) === type) && (!tour || clip.tournament_id === tour) && (!format || (declaredBoutFormat(clip) || 'unknown') === format) && (!query.trim() || `${clip.opponent} ${clip.tournament_id} ${clip.tournament_name ?? ''} ${clip.year ?? ''} ${term(clipAction(clip) ?? '')}`.toLocaleLowerCase(locale).includes(query.trim().toLocaleLowerCase(locale)))), [all, res, type, tour, format, query, locale, term])
  const groups = useMemo(() => clipGroups(rows), [rows])
  const ordered = useMemo(() => groups.flatMap(group => group.clips), [groups])
  const selectedIndex = ordered.findIndex(clip => clip.clip_id === selectedId)
  const selected = selectedIndex >= 0 ? ordered[selectedIndex] : undefined
  const selectedGroup = selected ? selected.tournament_id || '' : null
  const autoOpen = useMemo(() => new Set([...(groups.length <= CLIP_AUTO_OPEN ? groups : groups.slice(0, 1)).map(group => group.id), ...(selectedGroup != null ? [selectedGroup] : [])]), [groups, selectedGroup])
  // Paginacion por torneo con techo global: un tirador con ~1000 clips nunca pinta mas de CLIP_MAX_ROWS filas.
  const shown: { group: ClipGroup; clips: Clip[]; open: boolean; more: number }[] = []
  let rendered = 0
  for (const group of groups) {
    const open = groupState[group.id] ?? autoOpen.has(group.id)
    const reach = group.id === selectedGroup && selected ? Math.ceil((group.clips.indexOf(selected) + 1) / CLIP_PAGE) * CLIP_PAGE : 0
    const room = open ? Math.max(0, Math.min(Math.max(limits[group.id] ?? CLIP_PAGE, reach), CLIP_MAX_ROWS - rendered)) : 0
    const clips = group.clips.slice(0, room)
    rendered += clips.length
    shown.push({ group, clips, open, more: group.clips.length - clips.length })
  }
  const shownCount = rendered
  const localCount = useMemo(() => rows.filter(clip => isLocalVideo(clip.video_url)).length, [rows])
  const filtered = res !== 'all' || !!type || !!tour || !!format || !!query
  const filterCount = [res !== 'all', !!type, !!tour, !!format].filter(Boolean).length
  if (clips.error) return <ErrorBox error={clips.error} onRetry={clips.reload} />
  if (clips.loading && !clips.data) return <div className="space-y-2" aria-busy="true" aria-label={t('Loading archive clips', 'Cargando clips del archivo', 'Caricamento dei clip in archivio')}><Skeleton className="h-11 w-full" />{Array.from({ length: 6 }).map((_, index) => <Skeleton key={index} className="h-14" />)}</div>
  return <div className="profile-video-lab space-y-4">
    <div className="profile-workspace-heading"><div><p className="arena-kicker">{t('Video & motion lab', 'Vídeo y movimiento', 'Video e movimento')}</p><h2 className="mt-1 text-xl font-semibold tracking-tight">{t('Look closer at each touch.', 'Mira cada tocado de cerca.', 'Osserva da vicino ogni stoccata.')}</h2></div><span className="profile-status"><Film className="h-3.5 w-3.5" aria-hidden="true" />{countLabel(rows.length)} {t('clips', 'clips', 'clip')}</span></div>
    <div className="relative"><SearchIcon className="pointer-events-none absolute left-3 top-3.5 h-4 w-4 text-zinc-500" aria-hidden="true" /><input type="search" className="input !pl-10" aria-label={t('Search videos by opponent, tournament or action', 'Buscar vídeos por rival, torneo o acción', 'Cerca video per avversario, torneo o azione')} placeholder={t('Opponent, tournament or action…', 'Rival, torneo o acción…', 'Avversario, torneo o azione…')} value={query} onChange={event => setVideoParams({ video_search: event.target.value }, true)} /></div>
    <details className="source-details profile-disclosure"><summary><SlidersHorizontal className="h-4 w-4" aria-hidden="true" /><span>{t('Filter clips', 'Filtrar clips', 'Filtra i clip')}</span>{filterCount > 0 && <span className="profile-filter-count">{filterCount}</span>}<ChevronDown className="profile-chevron ml-auto h-4 w-4" aria-hidden="true" /></summary><div className="grid grid-cols-1 gap-3 px-4 pb-4 min-[380px]:grid-cols-2 lg:grid-cols-4">
      <SelectField label={t('Touch outcome', 'Resultado del tocado', 'Esito della stoccata')} value={res} onChange={value => setVideoParams({ video_outcome: value === 'all' ? '' : value })}><option value="all">{t('All outcomes', 'Todos los resultados', 'Tutti gli esiti')}</option><option value="win">{t('For', 'A favor', 'A favore')}</option><option value="lose">{t('Against', 'En contra', 'Contro')}</option><option value="unknown">{t('Unknown', 'Desconocido', 'Sconosciuto')}</option></SelectField>
      <SelectField label={t('Estimated action', 'Acción estimada', 'Azione stimata')} value={type} onChange={value => setVideoParams({ video_action: value })}><option value="">{t('All actions', 'Todas las acciones', 'Tutte le azioni')}</option>{types.map(type => <option key={type} value={type}>{term(type)}</option>)}</SelectField>
      <SelectField label={t('Tournament', 'Torneo', 'Torneo')} value={tour} onChange={value => setVideoParams({ video_tournament: value })}><option value="">{t('All tournaments', 'Todos los torneos', 'Tutti i tornei')}</option>{tours.map(([id, label]) => <option key={id} value={id}>{label}</option>)}</SelectField>
      <SelectField label={t('Format', 'Formato', 'Formato')} value={format} onChange={value => setVideoParams({ video_format: value })}><option value="">{t('All formats', 'Todos los formatos', 'Tutti i formati')}</option>{formats.map(format => <option key={format} value={format}>{formatLabel(format)}</option>)}</SelectField>
    </div></details>
    <div className="flex flex-wrap items-center justify-between gap-2"><p className="muted text-xs leading-relaxed" role="status">{countLabel(rows.length)} {t('matching clips', 'clips coinciden', 'clip corrispondenti')} · {countLabel(localCount)} {t('local', 'locales', 'locali')} · {countLabel(clips.data?.n_total)} {t('in the archive', 'en el archivo', 'in archivio')}{all.length < (clips.data?.n_total ?? 0) ? ` · ${t('searching', 'buscando en', 'ricerca tra')} ${countLabel(all.length)} ${t('loaded', 'cargados', 'caricati')}` : ''}</p>{filtered && <button type="button" className="btn-quiet !px-0 text-xs" onClick={() => setVideoParams({ video_outcome: '', video_action: '', video_tournament: '', video_format: '', video_search: '' })}><FilterX className="h-4 w-4" aria-hidden="true" />{t('Clear filters', 'Limpiar filtros', 'Cancella i filtri')}</button>}</div>
    <div className="profile-video-grid">
      <div id={videoPaneId} className="profile-video-stage arena-panel">{selected ? <div className="space-y-3"><div className="flex items-center gap-2"><div className="min-w-0 flex-1"><p className="break-words text-sm font-semibold">{outcomeLabel(selected)} · {selected.opponent}</p><p className="muted mt-1 text-xs leading-relaxed">{selected.date ? dateLabel(selected.date) : selected.year ?? t('Date not supplied', 'Fecha no informada', 'Data non fornita')} · {formatLabel(declaredBoutFormat(selected))} · {t('L/R score', 'Marcador izq./der.', 'Punteggio sx/dx')} {scoreLabel(selected.left_score, selected.right_score)}</p></div><button type="button" className="btn-quiet !p-0" disabled={selectedIndex <= 0} onClick={() => selectClip(ordered[selectedIndex - 1])} aria-label={t('Previous clip', 'Clip anterior', 'Clip precedente')}><ArrowLeft className="h-4 w-4" aria-hidden="true" /></button><button type="button" className="btn-quiet !p-0" disabled={selectedIndex >= ordered.length - 1} onClick={() => selectClip(ordered[selectedIndex + 1])} aria-label={t('Next clip', 'Clip siguiente', 'Clip successivo')}><ArrowRight className="h-4 w-4" aria-hidden="true" /></button></div><Suspense fallback={<Skeleton className="h-80" />}><MotionReplay key={selected.clip_id} clipId={selected.clip_id} videoUrl={selected.video_url} /></Suspense></div> : <div className="profile-video-empty"><span className="profile-play-mark"><Play className="h-6 w-6" strokeWidth={1.5} aria-hidden="true" /></span><h3 className="mt-4 text-lg font-semibold">{t('Choose a clip to inspect.', 'Elige un clip para examinarlo.', 'Scegli un clip da esaminare.')}</h3><p className="muted mt-2 max-w-sm text-sm leading-relaxed">{t('Original video, 2D keypoints and synchronized measurements. Remote videos never load automatically.', 'Vídeo original, keypoints 2D y medidas sincronizadas. Los vídeos remotos no se cargan automáticamente.', 'Video originale, keypoint 2D e misure sincronizzate. I video remoti non vengono mai caricati automaticamente.')}</p></div>}</div>
      <div className="profile-video-list"><ul className="profile-clip-list" aria-label={t('Clips grouped by tournament', 'Clips agrupados por torneo', 'Clip raggruppati per torneo')}>
        {rows.length === 0 && <li><Empty>{t('No clips match these filters.', 'No hay clips con estos filtros.', 'Nessun clip corrisponde a questi filtri.')}</Empty></li>}
        {shown.map(({ group, clips, open, more }) => <li key={group.id} className="profile-clip-group"><details className="profile-disclosure" open={open} onToggle={event => { const next = event.currentTarget.open; setGroupState(state => state[group.id] === next ? state : { ...state, [group.id]: next }) }}>
          <summary className="profile-clip-group-summary"><span className="min-w-0 flex-1"><span className="profile-clip-group-title">{group.label || t('Tournament not supplied', 'Torneo no informado', 'Torneo non fornito')}</span><span className="profile-clip-group-meta">{group.date ? dateLabel(group.date) : group.year ?? t('Date not supplied', 'Fecha no informada', 'Data non fornita')} · {countLabel(group.clips.length)} {t('clips', 'clips', 'clip')}{group.wins + group.losses > 0 ? ` · ${t('touches for–against', 'tocados a favor–en contra', 'stoccate a favore–contro')} ${scoreLabel(group.wins, group.losses)}` : ''}</span></span><ChevronDown className="profile-chevron h-4 w-4 shrink-0 muted" aria-hidden="true" /></summary>
          {open && <ul className="profile-clip-group-list">
            {clips.map(clip => <li key={clip.clip_id}><button type="button" aria-controls={videoPaneId} onClick={event => { selectClip(clip); if (event.detail > 0 && window.matchMedia('(max-width: 1023px)').matches) requestAnimationFrame(() => document.getElementById(videoPaneId)?.scrollIntoView({ block: 'start', behavior: 'auto' })) }} aria-pressed={selected?.clip_id === clip.clip_id} className="profile-clip-button"><span className="profile-clip-play"><Play className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" /></span><span className="min-w-0 flex-1"><span className="block break-words text-sm font-medium">{outcomeLabel(clip)} · {clip.opponent}</span><span className="muted mt-1 block break-words text-xs leading-relaxed">{clip.date ? dateLabel(clip.date) : clip.year ?? t('Date not supplied', 'Fecha no informada', 'Data non fornita')}{clipAction(clip) ? ` · ${term(clipAction(clip)!)}` : ''}</span><span className="muted mt-1 block text-xs leading-relaxed">{formatLabel(declaredBoutFormat(clip))} · {!clip.video_url ? t('Video unavailable', 'Sin vídeo', 'Video non disponibile') : isLocalVideo(clip.video_url) ? t('Local video', 'Vídeo local', 'Video locale') : t('Remote video', 'Vídeo remoto', 'Video remoto')}</span></span><ChevronRight className="h-4 w-4 shrink-0 muted" strokeWidth={1.5} aria-hidden="true" /></button></li>)}
            {more > 0 && <li className="profile-clip-group-note">{rendered >= CLIP_MAX_ROWS ? `${countLabel(more)} ${t('more clips are not loaded. Collapse another tournament to make room.', 'clips más sin cargar. Cierra otro torneo para hacer sitio.', 'altri clip non caricati. Chiudi un altro torneo per fare spazio.')}` : <button type="button" className="btn-ghost w-full text-xs" onClick={() => setLimits(state => ({ ...state, [group.id]: clips.length + CLIP_PAGE }))}>{t('Show more clips', 'Ver más clips', 'Mostra altri clip')} ({clips.length} / {group.clips.length})</button>}</li>}
          </ul>}
        </details></li>)}
      </ul><p className="muted mt-2 text-xs leading-relaxed" role="status">{shownCount} / {rows.length} {t('clips loaded in this list', 'clips cargados en esta lista', 'clip caricati in questo elenco')} · {countLabel(groups.length)} {t('tournaments', 'torneos', 'tornei')}</p></div>
    </div>
  </div>
}

/* ------------------------------------------------------------------------------------------------------- ficha */
function Ficha({ name, d, onVideos, onCombat }: { name: string; d: FencerProfileResponse | null; onVideos: () => void; onCombat: (name: string) => void }) {
  const { t } = useI18n()
  const [sp] = useSearchParams()
  const [busy, setBusy] = useState<'ficha' | 'dossier' | null>(null)
  const [error, setError] = useState<string | null>(null)
  const dl = async (kind: 'ficha' | 'dossier') => {
    setBusy(kind); setError(null)
    try { await downloadFile(kind === 'ficha' ? api.fichaUrl(name, null, sp) : api.cardUrl(name, sp), `${kind}_${name.replace(/ /g, '_')}.pdf`) }
    catch (error) { setError(error instanceof Error ? error.message : String(error)) }
    finally { setBusy(null) }
  }
  return <div className="space-y-4">
    <Suspense fallback={<Skeleton className="h-96" />}><ProfileAnalysis name={name} legacy={d} mode="coach" onVideos={onVideos} onCombat={onCombat} /></Suspense>
    <section className="profile-export arena-toolbar" aria-label={t('Export this sample', 'Exportar esta muestra', 'Esporta questo campione')} aria-busy={busy != null}>
      <div><h2 className="text-sm font-semibold">{t('Take this sample with you', 'Llévate esta muestra', 'Porta con te questo campione')}</h2><p className="muted mt-1 text-xs leading-relaxed">{t('Active scope and sample filters are kept. PDFs: Spanish · dark layout.', 'Se conservan el ámbito activo y los filtros de muestra. PDF: español · diseño oscuro.', 'L’ambito attivo e i filtri del campione vengono mantenuti. PDF: spagnolo · layout scuro.')}</p></div>
      <div className="flex flex-wrap gap-2"><button type="button" className="btn-ghost text-xs" onClick={() => dl('ficha')} disabled={busy != null}>{busy === 'ficha' ? <span className="h-4 w-4 animate-spin rounded-full border-2 border-current border-t-transparent motion-reduce:animate-none" aria-hidden="true" /> : <Smartphone className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" />}{t('Coach PDF', 'Ficha PDF', 'Scheda PDF')}</button><button type="button" className="btn-ghost text-xs" onClick={() => dl('dossier')} disabled={busy != null}>{busy === 'dossier' ? <span className="h-4 w-4 animate-spin rounded-full border-2 border-current border-t-transparent motion-reduce:animate-none" aria-hidden="true" /> : <FileDown className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" />}{t('Dossier PDF', 'Dossier PDF', 'Dossier PDF')}</button></div>
      {busy && <p className="muted w-full text-xs" role="status">{t('Preparing your PDF…', 'Preparando tu PDF…', 'Preparazione del PDF…')}</p>}
      {error && <div className="w-full"><ErrorBox error={error} /></div>}
    </section>
  </div>
}
