import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { BarChart3, FileJson, Film, FolderOpen, LockKeyhole, Search } from 'lucide-react'
import { FileChoice } from '../components/FileChoice'
import { ErrorBox, Page } from '../components/ui'
import { useI18n } from '../lib/i18n'
import { groups, validReport, type Group, type Matchup, type Profile, type Report } from '../lib/campaign'
import { ClipWorkspace } from './CampaignReview'
import './Campaign.css'

function Breakdown({ row }: { row: Profile }) {
  const { t, number } = useI18n()
  const labels: Record<Group, string> = {
    inicio: t('Initiated', 'Inició', 'Ha iniziato'),
    rival_inicia: t('Opponent initiated', 'Inició el rival', 'Ha iniziato l’avversario'),
    neutro: t('Neither initiated', 'Sin iniciador', 'Nessun iniziatore'),
    campo_propio: t('Own half', 'Campo propio', 'Metà propria'),
    centro: t('Centre', 'Centro', 'Centro'),
    campo_rival: t('Opponent half', 'Campo rival', 'Metà avversaria'),
    ventaja: t('Ahead', 'Con ventaja', 'In vantaggio'),
    empate: t('Tied', 'En empate', 'In parità'),
    desventaja: t('Behind', 'En desventaja', 'In svantaggio'),
    marcha: t('Advance', 'Marcha', 'Passo avanti'),
    romper: t('Retreat', 'Romper', 'Passo indietro'),
    fondo: t('Lunge', 'Fondo', 'Affondo'),
    alto: t('Halt', 'Alto', 'Arresto'),
  }
  const sections: [string, Group[]][] = [
    [t('Annotated start', 'Inicio anotado', 'Inizio annotato'), ['inicio', 'rival_inicia', 'neutro']],
    [t('Annotated zone', 'Zona anotada', 'Zona annotata'), ['campo_propio', 'centro', 'campo_rival']],
    [t('Score before the point · individual', 'Marcador previo al punto · individual', 'Punteggio prima del punto · individuale'), ['ventaja', 'empate', 'desventaja']],
    [t('Last measured foot movement', 'Último movimiento de pies medido', 'Ultimo movimento dei piedi misurato'), ['marcha', 'romper', 'fondo', 'alto']],
  ]
  if (!groups.some(key => row[`n_${key}`] != null)) return null
  return <div>
    <div className="campaign-row muted text-xs">
      <span>{t('Context', 'Contexto', 'Contesto')}</span>
      <span>{t('Points / decided clips', 'Puntos / clips decididos', 'Punti / clip decisi')}</span>
      <span>%</span>
    </div>
    {sections.map(([title, keys]) => keys.some(key => row[`n_${key}`] != null) && <section key={title}>
      <h3 className="arena-kicker mb-2 mt-5">{title}</h3>
      {keys.map(group => {
        const won = row[`puntos_${group}`]
        const n = row[`n_${group}`]
        if (won == null || n == null) return null
        return <div key={group}>
          <div className="campaign-row">
            <span>{labels[group]}</span>
            <span>{number(won, 0)} / {number(n, 0)}</span>
            <strong>{n ? number(won / n, 1, { style: 'percent' }) : '—'}</strong>
          </div>
          {n > 0 && <div className="campaign-bar" aria-hidden="true"><span style={{ width: (100 * won / n) + '%' }} /></div>}
        </div>
      })}
    </section>)}
  </div>
}

function ProfileDetail({ profile, matches }: { profile: Profile; matches: Matchup[] }) {
  const { t, number } = useI18n()
  const [filter, setFilter] = useState('')
  const row = matches[Number(filter) - 1] ?? profile
  return <article className="arena-panel campaign-card space-y-5">
    <h2 className="text-xl font-semibold">{profile.tirador}</h2>
    <label className="block text-sm">
      {t('Opponent, tournament and format', 'Rival, torneo y modalidad', 'Avversario, torneo e formato')}
      <select className="input mt-1" value={filter} onChange={event => setFilter(event.target.value)}>
        <option value="">{t('All clips', 'Todos los clips', 'Tutti i clip')}</option>
        {matches.map((match, i) => <option key={i} value={i + 1}>
          {match.rival} · {match.torneo} · {match.modalidad === 'team' ? t('Team', 'Equipos', 'Squadre') :
            match.modalidad === 'individual' ? t('Individual', 'Individual', 'Individuale') : match.modalidad} · {number(match.clips, 0)}
        </option>)}
      </select>
    </label>
    <div className="campaign-stats">
      <div><span>{t('Decided / all clips', 'Decididos / total de clips', 'Decisi / totale clip')}</span><b>{number(row.decididos, 0)} / {number(row.clips, 0)}</b></div>
      <div><span>{t('Points for / against', 'Puntos a favor / en contra', 'Punti a favore / contro')}</span><b>{number(row.puntos, 0)} / {number(row.decididos - row.puntos, 0)}</b></div>
      <div><span>{t('Doubles', 'Dobles', 'Doppi')}</span><b>{number(row.dobles, 0)}</b></div>
      <div><span>{t('Point share', 'Tasa de puntos', 'Quota punti')}</span><b>{row.decididos ? number(row.puntos / row.decididos, 1, { style: 'percent' }) : '—'}</b></div>
    </div>
    <Breakdown row={row} />
    {row.con_pista != null && <p className="text-sm">{t('Median separation', 'Separación mediana', 'Separazione mediana')} · {row.separacion_mediana_m == null ? '—' : number(row.separacion_mediana_m) + ' m'} · n = {number(row.con_pista, 0)}</p>}
    <p className="muted text-xs leading-relaxed">{t('Each rate uses only decided clips with that observation. A pair can appear in several bouts within one tournament.', 'Cada tasa usa solo los clips decididos con esa observación. Una pareja puede disputar varios asaltos en el mismo torneo.', 'Ogni tasso usa solo i clip decisi con quella osservazione. Una coppia può disputare più assalti nello stesso torneo.')}</p>
  </article>
}

function Profiles({ report }: { report: Report }) {
  const { t, number } = useI18n()
  const [search, setSearch] = useState('')
  const [selected, setSelected] = useState('')
  const [limit, setLimit] = useState(40)
  const sorted = useMemo(() => [...report.tiradores].sort((a, b) => b.clips - a.clips || a.tirador.localeCompare(b.tirador)), [report])
  const rows = sorted.filter(row => row.tirador.toLowerCase().includes(search.trim().toLowerCase()))
  const row = rows.find(r => r.tirador === selected) ?? rows[0]
  const matches = report.asaltos.filter(match => match.tirador === row?.tirador)
  const initiated = sorted.reduce((n, r) => n + (r.n_inicio ?? 0), 0)
  const won = sorted.reduce((n, r) => n + (r.puntos_inicio ?? 0), 0)
  return <div className="campaign-profiles">
    <div className="space-y-4">
      {!!initiated && <section className="arena-panel campaign-card space-y-1">
        <h2 className="arena-kicker">{t('All profiles · annotated starts', 'Todos los perfiles · inicios anotados', 'Tutti i profili · inizi annotati')}</h2>
        <p className="text-3xl font-semibold text-[var(--arena-accent)]">{number(won / initiated, 1, { style: 'percent' })}</p>
        <p className="text-sm">{t('Points won by the annotated initiator', 'Puntos que ganó quien inició según la anotación', 'Punti vinti da chi ha iniziato secondo l’annotazione')}</p>
        <p className="muted text-xs">{number(won, 0)} / {number(initiated, 0)} {t('decided clips', 'clips decididos', 'clip decisi')}</p>
      </section>}
      <div className="arena-panel p-3">
        <div className="relative">
          <Search className="muted pointer-events-none absolute left-3 top-3" size={18} aria-hidden="true" />
          <input type="search" className="input !pl-10" placeholder={t('Search by name', 'Buscar por nombre', 'Cerca per nome')}
            aria-label={t('Find a fencer', 'Buscar tirador', 'Cerca schermidore')} value={search}
            onChange={event => { setSearch(event.target.value); setLimit(40); setSelected('') }} />
        </div>
        <div className="muted my-3 flex justify-between gap-3 px-2 text-xs">
          <span>{number(rows.length, 0)} {t('fencers', 'tiradores', 'schermidori')}</span>
          <span>{t('Clips', 'Clips', 'Clip')}</span>
        </div>
        <div key={search} className="campaign-roster">
          {rows.slice(0, limit).map(r => <button type="button" key={r.tirador} aria-pressed={r === row} onClick={() => setSelected(r.tirador)}>
            <span>{r.tirador}</span><b>{number(r.clips, 0)}</b>
          </button>)}
          {rows.length > limit && <button type="button" className="btn-ghost w-full" onClick={() => setLimit(limit + 40)}>{t('Show more', 'Mostrar más', 'Mostra altro')}</button>}
        </div>
      </div>
    </div>
    {row && <ProfileDetail key={row.tirador} profile={row} matches={matches} />}
  </div>
}

function Loaded({ report, onDirty }: { report: Report; onDirty: (dirty: boolean) => void }) {
  const { t, number } = useI18n()
  const [video, setVideo] = useState(!!report.clips.length)
  const sources = {
    campana: t('Processed videos', 'Vídeos procesados', 'Video elaborati'),
    historico: t('Historical sample', 'Muestra histórica', 'Campione storico'),
    catalogo: t('Catalogue', 'Catálogo', 'Catalogo'),
  }
  const skipped = ['errores', 'danados', 'pendientes', 'por_actualizar'].reduce((n, key) => n + (report.estado[key] ?? 0), 0)
  return <div className="campaign space-y-5">
    <div className="flex flex-wrap items-center justify-between gap-3">
      <div>
        <h2 className="font-semibold">{t('Foil', 'Florete', 'Fioretto')} · {sources[report.fuente]}</h2>
        <p className="muted text-sm">{number(report.estado.completos, 0)} {t('clips', 'clips', 'clip')} · {number(report.tiradores.length, 0)} {t('fencers', 'tiradores', 'schermidori')}</p>
      </div>
      {report.clips.length > 0 && report.tiradores.length > 0 && <div className="campaign-toggle">
        <button type="button" aria-pressed={video} onClick={() => setVideo(true)}><Film size={16} />{t('Review', 'Revisar', 'Esamina')}</button>
        <button type="button" aria-pressed={!video} onClick={() => setVideo(false)}><BarChart3 size={16} />{t('Profiles', 'Perfiles', 'Profili')}</button>
      </div>}
    </div>
    {skipped > 0 && <p role="status" className="text-sm">{t('Excluded or pending clips', 'Clips excluidos o pendientes', 'Clip esclusi o in attesa')} · {number(skipped, 0)}</p>}
    {report.estado.sin_identidad > 0 && <p className="muted text-sm">{t('Clips without two known names, excluded from profiles', 'Clips sin dos nombres conocidos, excluidos de los perfiles', 'Clip senza due nomi noti, esclusi dai profili')} · {number(report.estado.sin_identidad, 0)}</p>}
    {report.clips.length > 0 && <div hidden={!video}><ClipWorkspace report={report} active={video} onDirty={onDirty} /></div>}
    {report.tiradores.length > 0 && <div hidden={video}><Profiles report={report} /></div>}
  </div>
}

export default function Campaign({ exitPrompt }: { exitPrompt?: ReactNode }) {
  const { t } = useI18n()
  const [loaded, setLoaded] = useState<{ report: Report; id: number } | null>(null)
  const report = loaded?.report
  const [busy, setBusy] = useState(false)
  const [failed, setFailed] = useState(false)
  const [dirty, setDirty] = useState(false)
  const request = useRef(0)
  useEffect(() => {
    if (!dirty) return
    function warn(event: BeforeUnloadEvent) { event.preventDefault(); event.returnValue = true }
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [dirty])

  async function open(file: File) {
    if (dirty && !window.confirm(t('Replace the current report and discard unexported reviews?', '¿Cambiar de informe y descartar las revisiones sin descargar?', 'Sostituire il rapporto e scartare le revisioni non scaricate?'))) return
    const id = ++request.current
    setBusy(true)
    setFailed(false)
    try {
      const payload: unknown = JSON.parse(await file.text())
      if (request.current !== id) return
      if (!validReport(payload)) { setFailed(true); return }
      setLoaded({ report: payload, id })
      setDirty(false)
    } catch {
      if (request.current === id) setFailed(true)
    } finally {
      if (request.current === id) setBusy(false)
    }
  }
  const picker = <FileChoice accept=".json,application/json" primary onChoose={open}>
    <FolderOpen size={18} aria-hidden="true" />{report ? t('Change report', 'Cambiar informe', 'Cambia rapporto') : t('Open visor.json', 'Abrir visor.json', 'Apri visor.json')}
  </FileChoice>
  return <Page title={t('Campaigns', 'Campañas', 'Campagne')} actions={report && picker}
    subtitle={t('Review your Colab clips and explore how each fencer scores.', 'Revisa los clips de Colab y explora cómo consigue puntos cada tirador.', 'Esamina i clip di Colab e scopri come ogni schermidore conquista i punti.')}>
    {dirty && exitPrompt}
    {failed && <ErrorBox error={t('Invalid report. Open a complete visor.json export from FencingLy.', 'Informe incompatible. Abre una exportación completa de visor.json de FencingLy.', 'Rapporto non valido. Apri un’esportazione completa di visor.json da FencingLy.')} />}
    {busy && <p role="status">{t('Checking the report…', 'Comprobando el informe…', 'Verifica del rapporto…')}</p>}
    {report ? <Loaded key={loaded?.id} report={report} onDirty={setDirty} /> :
      <div className="arena-panel campaign-drop" onDragOver={e => e.preventDefault()} onDrop={e => {
        e.preventDefault()
        if (e.dataTransfer.files.length === 1) void open(e.dataTransfer.files[0])
        else setFailed(true)
      }}>
        <FileJson size={42} strokeWidth={1.5} className="text-[var(--arena-accent)]" aria-hidden="true" />
        <h2 className="text-xl font-semibold">{t('Drop your report here', 'Arrastra tu informe aquí', 'Trascina qui il rapporto')}</h2>
        <p className="muted max-w-md text-sm leading-relaxed">{t('Use the JSON from the last cell in the FencingLy notebook. Add the original MP4 when you want to review a clip.', 'Usa el JSON de la última celda del cuaderno de FencingLy. Añade el MP4 original cuando quieras revisar un clip.', 'Usa il JSON dell’ultima cella del notebook FencingLy. Aggiungi il file MP4 originale per rivedere un clip.')}</p>
        {picker}
        <span className="muted flex items-center gap-2 text-xs"><LockKeyhole size={14} aria-hidden="true" />{t('Files stay in this browser', 'Los archivos se procesan en este navegador', 'I file restano in questo browser')}</span>
      </div>}
  </Page>
}
