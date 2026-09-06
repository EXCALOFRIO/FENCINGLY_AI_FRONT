import { useMemo, useState } from 'react'
import { Activity, ArrowUpRight, ChevronDown, Film, Filter, Info, Swords } from 'lucide-react'
import type { DirectBout, DirectClip, MatchupResponse } from '../../lib/api'
import { clipsByBout, countLabel, dateLabel, declaredBoutFormat, formatLabel, isDecidedBout, isLocalVideo, isTeamFormat, safeLink, scoreLabel, sequenceStates } from '../../lib/evidence'
import { useI18n } from '../../lib/i18n'
import type { OpenMatchupClip } from './MatchupClipDialog'

const BOUT_PAGE = 8
const BOUT_AUTO_OPEN = 4
const BOUT_MAX_ROWS = 40
type BoutRow = { bout: DirectBout; key: string; index: number }
type BoutGroup = { id: string; label: string; date: string | null; year: number | null; winsA: number; winsB: number; rows: BoutRow[] }
const isoDay = (value?: string | null) => typeof value === 'string' && /^\d{4}-\d{2}-\d{2}/.test(value) ? value.slice(0, 10) : null
const byRecency = (a: BoutGroup, b: BoutGroup) => (b.year ?? -1) - (a.year ?? -1) || (a.date === b.date ? 0 : !a.date ? 1 : !b.date ? -1 : a.date < b.date ? 1 : -1) || a.label.localeCompare(b.label)
/** Agrupa registros por torneo: mas reciente primero, sin fecha al final. El balance solo suma resultados decididos; no se inventa ninguna fecha ausente. */
function boutGroups(bouts: DirectBout[], a: string, b: string): BoutGroup[] {
  const groups = new Map<string, BoutGroup>()
  bouts.forEach((bout, index) => {
    const key = bout.tournament_id || ''
    let group = groups.get(key)
    if (!group) { group = { id: key, label: bout.tournament_id || '', date: null, year: null, winsA: 0, winsB: 0, rows: [] }; groups.set(key, group) }
    group.rows.push({ bout, key: JSON.stringify([bout.bout_id, index]), index })
    if (isDecidedBout(bout, a, b)) { if (bout.winner === a) group.winsA += 1; else if (bout.winner === b) group.winsB += 1 }
    const day = isoDay(bout.date)
    if (day && (!group.date || day > group.date)) group.date = day
    const year = bout.year ?? (day ? Number(day.slice(0, 4)) : null)
    if (year != null && (group.year == null || year > group.year)) group.year = year
  })
  return [...groups.values()].sort(byRecency)
}

export default function MatchupBouts({ d, onClip, id }: { d: MatchupResponse; onClip: OpenMatchupClip; id: string }) {
  const { t } = useI18n()
  const [open, setOpen] = useState<string | null>(null)
  const [collapsed, setCollapsed] = useState<Record<string, boolean>>({})
  const [tournament, setTournament] = useState('')
  const [format, setFormat] = useState('')
  const [status, setStatus] = useState('')
  const [limits, setLimits] = useState<Record<string, number>>({})
  const bouts = d.direct.bouts
  const byBout = useMemo(() => clipsByBout(d.direct.clips), [d.direct.clips])
  const tournaments = useMemo(() => [...new Set(bouts.map(bout => bout.tournament_id))], [bouts])
  const formats = useMemo(() => [...new Set(bouts.map(bout => declaredBoutFormat(bout) ?? null))], [bouts])
  const activeTournament = tournaments.some(value => JSON.stringify(value) === tournament) ? tournament : ''
  const activeFormat = formats.some(value => JSON.stringify(value) === format) ? format : ''
  const filtered = useMemo(() => bouts.filter(bout => (!activeTournament || JSON.stringify(bout.tournament_id) === activeTournament) && (!activeFormat || JSON.stringify(declaredBoutFormat(bout) ?? null) === activeFormat) && (!status || (isDecidedBout(bout, d.a, d.b) ? status === 'decided' : status === 'unresolved'))), [bouts, activeTournament, activeFormat, status, d.a, d.b])
  const unlinked = useMemo(() => {
    const ids = new Set(bouts.map(bout => bout.bout_id))
    return d.direct.clips.filter(clip => !clip.bout_id || !ids.has(clip.bout_id)).length
  }, [bouts, d.direct.clips])
  const groups = useMemo(() => boutGroups(filtered, d.a, d.b), [filtered, d.a, d.b])
  // Paginacion por torneo con techo global: la lista larga nunca se pinta de golpe.
  const shown: { group: BoutGroup; rows: BoutRow[]; open: boolean; more: number }[] = []
  let rendered = 0
  for (const [position, group] of groups.entries()) {
    const groupOpen = collapsed[group.id] ?? (groups.length <= BOUT_AUTO_OPEN || position === 0 || group.rows.some(row => row.key === open))
    const room = groupOpen ? Math.max(0, Math.min(limits[group.id] ?? BOUT_PAGE, BOUT_MAX_ROWS - rendered)) : 0
    const rows = group.rows.slice(0, room)
    rendered += rows.length
    shown.push({ group, rows, open: groupOpen, more: group.rows.length - rows.length })
  }
  const shownCount = rendered
  const changeFilter = (setter: (value: string) => void, value: string) => { setter(value); setLimits({}); setOpen(null); setCollapsed({}) }
  const reset = () => { setTournament(''); setFormat(''); setStatus(''); setLimits({}); setOpen(null); setCollapsed({}) }

  return <section id={id} className="matchup-section arena-section" aria-labelledby={`${id}-heading`} tabIndex={-1}>
    <header className="matchup-section-heading"><div><p className="arena-kicker matchup-kicker">{t('02 / Inspect the archive', '02 / Revisa el archivo', '02 / Esamina l’archivio')}</p><h2 id={`${id}-heading`}>{t('Direct bouts, in detail', 'Asaltos directos, al detalle', 'Assalti diretti, nel dettaglio')}</h2></div><span className="matchup-badge"><Film className="matchup-icon" aria-hidden="true" />{t('Local archive only', 'Sólo archivo local', 'Solo archivio locale')}</span></header>
    <p className="matchup-small">{t('Every score stays in A–B orientation. Open a record to inspect its start, observed sequence and clips linked to that exact bout.', 'Todos los marcadores mantienen la orientación A–B. Abre un registro para revisar el inicio, la secuencia observada y los clips de ese asalto exacto.', 'Ogni punteggio resta orientato A–B. Apri una registrazione per esaminarne l’inizio, la sequenza osservata e i clip collegati a quell’assalto esatto.')}</p>
    {bouts.length > 0 && <div className="matchup-filter-bar arena-toolbar">
      <div className="matchup-filter-label"><Filter className="matchup-icon" aria-hidden="true" /><span>{t('Narrow the sample', 'Acota la muestra', 'Restringi il campione')}</span></div>
      <div className="matchup-filter-fields">
        <label className="matchup-select"><span>{t('Tournament', 'Torneo', 'Torneo')}</span><select value={activeTournament} onChange={event => changeFilter(setTournament, event.target.value)}><option value="">{t('All tournaments', 'Todos los torneos', 'Tutti i tornei')}</option>{tournaments.map(value => <option key={JSON.stringify(value)} value={JSON.stringify(value)}>{value || t('Tournament not supplied', 'Torneo no informado', 'Torneo non indicato')}</option>)}</select></label>
        <label className="matchup-select"><span>{t('Declared format', 'Formato declarado', 'Formato dichiarato')}</span><select value={activeFormat} onChange={event => changeFilter(setFormat, event.target.value)}><option value="">{t('All formats', 'Todos los formatos', 'Tutti i formati')}</option>{formats.map(value => <option key={JSON.stringify(value)} value={JSON.stringify(value)}>{formatLabel(value)}</option>)}</select></label>
        <label className="matchup-select"><span>{t('Result status', 'Estado del resultado', 'Stato del risultato')}</span><select value={status} onChange={event => changeFilter(setStatus, event.target.value)}><option value="">{t('All records', 'Todos los registros', 'Tutte le registrazioni')}</option><option value="decided">{t('Decided results', 'Resultados decididos', 'Risultati decisi')}</option><option value="unresolved">{t('Partial / no decision', 'Parciales / sin decisión', 'Parziali / senza decisione')}</option></select></label>
      </div>
      {(activeTournament || activeFormat || status) && <button type="button" className="matchup-text-link" onClick={reset}>{t('Reset filters', 'Restablecer filtros', 'Reimposta filtri')}</button>}
    </div>}
    <div className="matchup-list-caption"><p className="matchup-small" role="status">{countLabel(shownCount)} / {countLabel(filtered.length)} {t('matching records shown', 'registros coincidentes visibles', 'registrazioni corrispondenti visibili')} · {countLabel(groups.length)} {t('tournaments', 'torneos', 'tornei')} · {countLabel(bouts.length)} {t('returned in total', 'devueltos en total', 'restituite in totale')}</p><span className="matchup-small">{t('A = your fencer · B = opponent', 'A = tu tirador · B = rival', 'A = il tuo schermidore · B = avversario')}</span></div>

    {bouts.length === 0 ? <div className="matchup-empty"><Swords className="matchup-empty-icon" aria-hidden="true" /><h3>{t('No direct archive bouts', 'Sin asaltos directos en el archivo', 'Nessun assalto diretto nell’archivio')}</h3><p className="matchup-small">{t('There are no direct bouts in the queried archive. This does not prove that these fencers have never met. FIE history remains a separate source.', 'No hay asaltos directos en el archivo consultado. Esto no demuestra que estos tiradores nunca se hayan enfrentado. El historial FIE sigue siendo una fuente independiente.', 'Non ci sono assalti diretti nell’archivio consultato. Ciò non dimostra che questi schermidori non si siano mai affrontati. Lo storico FIE resta una fonte indipendente.')}</p></div> : filtered.length === 0 ? <div className="matchup-empty"><Filter className="matchup-empty-icon" aria-hidden="true" /><h3>{t('No records match these filters', 'Ningún registro coincide con estos filtros', 'Nessuna registrazione corrisponde ai filtri')}</h3><p className="matchup-small">{t('Broaden the filters to return to the supplied sample.', 'Amplía los filtros para volver a la muestra proporcionada.', 'Amplia i filtri per tornare al campione fornito.')}</p><button type="button" className="matchup-button" onClick={reset}>{t('Reset filters', 'Restablecer filtros', 'Reimposta filtri')}</button></div> : <ul className="matchup-bout-groups">
      {shown.map(({ group, rows, open: groupOpen, more }, position) => <li key={group.id} className="matchup-bout-group" data-expanded={groupOpen}>
        <button type="button" className="matchup-bout-group-summary" aria-expanded={groupOpen} aria-controls={`${id}-tournament-${position}`} onClick={() => setCollapsed(state => ({ ...state, [group.id]: !groupOpen }))}>
          <span className="matchup-bout-group-main"><span className="matchup-bout-group-title">{group.label || t('Tournament not supplied', 'Torneo no informado', 'Torneo non indicato')}</span><span className="matchup-bout-group-meta">{group.date ? dateLabel(group.date) : group.year ?? t('Date not supplied', 'Fecha no informada', 'Data non indicata')}<span aria-hidden="true"> · </span>{countLabel(group.rows.length)} {t('records', 'registros', 'registrazioni')}{group.winsA + group.winsB > 0 ? ` · ${t('decided A–B', 'decididos A–B', 'decisi A–B')} ${scoreLabel(group.winsA, group.winsB)}` : ''}</span></span>
          <ChevronDown className="matchup-chevron" aria-hidden="true" />
        </button>
        <div id={`${id}-tournament-${position}`} className="matchup-bout-group-body" hidden={!groupOpen}>{groupOpen && <ul className="matchup-bout-list">
          {rows.map(({ bout, key: rowKey, index }) => {
            const expanded = open === rowKey
            const clips = byBout.get(bout.bout_id) ?? []
            const decided = isDecidedBout(bout, d.a, d.b)
            const statusLabel = decided ? t('Decided result', 'Resultado decidido', 'Risultato deciso') : bout.complete === true ? t('Complete · no decision', 'Completo · sin decisión', 'Completo · senza decisione') : bout.complete === false ? t('Partial record', 'Registro parcial', 'Registrazione parziale') : t('Status unknown', 'Estado desconocido', 'Stato sconosciuto')
            return <li key={rowKey} className="matchup-bout" data-expanded={expanded}>
              <button type="button" className="matchup-bout-summary" aria-expanded={expanded} aria-controls={`${id}-record-${index}`} onClick={() => setOpen(expanded ? null : rowKey)}>
                <span className="matchup-bout-main"><span className="matchup-bout-title">{formatLabel(declaredBoutFormat(bout))}</span><span className="matchup-bout-meta">{bout.date ? dateLabel(bout.date) : bout.year ?? t('Date not supplied', 'Fecha no informada', 'Data non indicata')}</span><span className="matchup-bout-tail"><span className={`matchup-badge ${decided ? 'matchup-badge-decided' : ''}`}>{statusLabel}</span><span>{countLabel(clips.length)} {t('linked clips', 'clips vinculados', 'clip collegati')}</span></span></span>
                <span className="matchup-bout-result"><span className="matchup-small">A – B</span><span className="matchup-row-score">{scoreLabel(bout.score_a, bout.score_b)}</span><span className="matchup-small">{decided ? `${t('Recorded winner', 'Ganador registrado', 'Vincitore registrato')}: ${bout.winner}` : t('Not an inferred final result', 'No se deduce un resultado final', 'Nessun risultato finale dedotto')}</span></span>
                <ChevronDown className="matchup-chevron" aria-hidden="true" />
              </button>
              <div id={`${id}-record-${index}`} hidden={!expanded}>
                {expanded && <BoutDetail bout={bout} clips={clips} a={d.a} b={d.b} onClip={onClip} />}
              </div>
            </li>
          })}
          {more > 0 && <li className="matchup-bout-group-note">{rendered >= BOUT_MAX_ROWS ? <p className="matchup-small">{countLabel(more)} {t('more records are not loaded. Collapse another tournament to make room.', 'registros más sin cargar. Cierra otro torneo para hacer sitio.', 'altre registrazioni non caricate. Chiudi un altro torneo per fare spazio.')}</p> : <button type="button" className="matchup-button matchup-more" onClick={() => setLimits(state => ({ ...state, [group.id]: rows.length + BOUT_PAGE }))}>{t('Show more archive records', 'Ver más registros del archivo', 'Mostra altre registrazioni dell’archivio')} ({rows.length} / {group.rows.length})<ChevronDown className="matchup-icon" aria-hidden="true" /></button>}</li>}
        </ul>}</div>
      </li>)}
    </ul>}
    {unlinked > 0 && <p className="matchup-notice"><Info className="matchup-icon" aria-hidden="true" /><span>{countLabel(unlinked)} {t('clip records have no exact link to the returned bouts. They are not assigned by tournament or year.', 'registros de clip no tienen vínculo exacto con los asaltos devueltos. No se asignan por torneo ni por año.', 'registrazioni di clip non hanno un collegamento esatto agli assalti restituiti. Non vengono assegnate per torneo o anno.')}</span></p>}
  </section>
}

function BoutDetail({ bout, clips, a, b, onClip }: { bout: DirectBout; clips: DirectClip[]; a: string; b: string; onClip: OpenMatchupClip }) {
  const { t } = useI18n()
  const [limit, setLimit] = useState(8)
  const states = sequenceStates(bout, a).map(state => bout.sequence_left && bout.sequence_left !== a && bout.sequence_left !== b ? 'unknown' as const : state)
  const known = states.filter(state => state !== 'unknown').length
  const format = declaredBoutFormat(bout)
  const team = isTeamFormat(format)
  const relay = ['relay', 'team_relay', 'relevo'].includes(format?.toLowerCase() ?? '')
  return <div className="matchup-bout-detail">
    <dl className="matchup-observations">
      <div><dt>{t('Starting score · A–B', 'Marcador inicial · A–B', 'Punteggio iniziale · A–B')}</dt><dd>{scoreLabel(bout.start_score_a, bout.start_score_b)}</dd></div>
      <div><dt>{bout.complete === true ? t('Recorded close · A–B', 'Cierre registrado · A–B', 'Chiusura registrata · A–B') : t('Last observed score · A–B', 'Último marcador observado · A–B', 'Ultimo punteggio osservato · A–B')}</dt><dd>{scoreLabel(bout.score_a, bout.score_b)}</dd></div>
      {(team || bout.touches_a != null || bout.touches_b != null) && <div><dt>{relay ? t('Relay contribution · A–B', 'Aporte del relevo · A–B', 'Contributo della frazione · A–B') : t('Record touches · A–B', 'Tocados del registro · A–B', 'Stoccate della registrazione · A–B')}</dt><dd>{scoreLabel(bout.touches_a, bout.touches_b)}</dd></div>}
    </dl>
    {team && <p className="matchup-small">{t('Starting and closing scores are cumulative team totals, not the contribution of the touches in this record.', 'El inicio y el cierre son marcadores acumulados por equipos, no el aporte de los tocados de este registro.', 'I punteggi iniziale e finale sono totali cumulativi di squadra, non il contributo delle stoccate di questa registrazione.')}</p>}
    <div className="matchup-sequence-block"><div className="matchup-inline-heading"><h4>{t('Sequence coverage', 'Cobertura de la secuencia', 'Copertura della sequenza')}</h4><span className="matchup-small">{countLabel(known)} / {countLabel(states.length)} {t('positions with observed scorer', 'posiciones con autor observado', 'posizioni con autore osservato')}</span></div>
      {states.length > 0 ? <><div className="matchup-sequence" role="img" aria-label={`${t('Sequence', 'Secuencia', 'Sequenza')}: ${countLabel(known)} / ${countLabel(states.length)} ${t('positions with observed scorer', 'posiciones con autor observado', 'posizioni con autore osservato')}; ${countLabel(states.length - known)} ${t('unknown', 'desconocidas', 'sconosciute')}`}>
        {states.map((state, index) => <span key={index} aria-hidden="true" className={`matchup-touch matchup-touch-${state}`}>{state === 'a' ? 'A' : state === 'b' ? 'B' : '?'}</span>)}
      </div><p className="matchup-small">{bout.known != null || bout.sequence_is_observed === true ? `${countLabel(states.length - known)} ${t('unknown positions.', 'posiciones desconocidas.', 'posizioni sconosciute.')}` : t('Sequence coverage was not supplied; no scorer is assigned.', 'No se informó la cobertura de la secuencia; no se atribuyen tocados.', 'La copertura della sequenza non è stata indicata; non viene attribuita alcuna stoccata.')} {t('A: your fencer · B: opponent · ?: unknown, not an observed touch.', 'A: tu tirador · B: rival · ?: desconocido, no es un tocado observado.', 'A: il tuo schermidore · B: avversario · ?: sconosciuto, non una stoccata osservata.')}</p></> : <p className="matchup-small">{t('Sequence unavailable. No positions or scorers are reconstructed.', 'Secuencia no disponible. No se reconstruyen posiciones ni autores.', 'Sequenza non disponibile. Non si ricostruiscono posizioni né autori delle stoccate.')}</p>}
    </div>
    <div className="matchup-exact-clips"><div className="matchup-inline-heading"><h4>{t('Exact-bout clips', 'Clips del asalto exacto', 'Clip dell’assalto esatto')}</h4><span className="matchup-small">{countLabel(Math.min(limit, clips.length))} / {countLabel(clips.length)} {t('linked clips shown', 'clips vinculados visibles', 'clip collegati visibili')}</span></div>
      {clips.length > 0 ? <><ul className="matchup-clip-grid">{clips.slice(0, limit).map((clip, index) => {
        const score = orientedClipScore(clip, a, b)
        const scorer = clip.scorer ? `${t('Reported scorer', 'Autor informado', 'Autore indicato')}: ${clip.scorer}` : t('Unknown scorer', 'Autor desconocido', 'Autore sconosciuto')
        return <li key={clip.clip_id}><ClipTile url={clip.video_url} id={clip.clip_id} boutId={bout.bout_id} title={`${bout.tournament_id} · ${score ? `A–B ${score}` : t('Score orientation unknown', 'Marcador sin orientación', 'Orientamento del punteggio sconosciuto')} · ${scorer}`} score={score ? `A–B ${score}` : t('Score orientation unknown', 'Marcador sin orientación', 'Orientamento del punteggio sconosciuto')} caption={scorer} index={index} onClip={onClip} /></li>
      })}</ul>{clips.length > 8 && <button type="button" className="matchup-button matchup-more" aria-disabled={limit >= clips.length} onClick={() => { if (limit < clips.length) setLimit(value => value + 8) }}>{limit < clips.length ? t('Show more linked clips', 'Ver más clips vinculados', 'Mostra altri clip collegati') : t('All linked clips shown', 'Todos los clips vinculados visibles', 'Tutti i clip collegati sono visibili')}{limit < clips.length && <ChevronDown className="matchup-icon" aria-hidden="true" />}</button>}</> : <p className="matchup-small">{t('No clips are linked to this bout ID. Clips from other bouts in the same tournament are not substituted.', 'No hay clips vinculados a este ID de asalto. No se sustituyen por clips de otros asaltos del mismo torneo.', 'Nessun clip è collegato a questo ID di assalto. Non si usano clip di altri assalti dello stesso torneo in sostituzione.')}</p>}
    </div>
    <details className="matchup-disclosure"><summary><Info className="matchup-icon" aria-hidden="true" /><span>{t('Record scope & provenance', 'Ámbito y procedencia del registro', 'Ambito e provenienza della registrazione')}</span></summary><dl className="matchup-source-grid">
      <div><dt>{t('Bout ID', 'ID del asalto', 'ID dell’assalto')}</dt><dd>{bout.bout_id}</dd></div>
      <div><dt>{t('Statistics scope', 'Ámbito estadístico', 'Ambito statistico')}</dt><dd>{bout.statistics_scope || t('Not supplied', 'No informado', 'Non indicato')}</dd></div>
      <div><dt>{t('Format source', 'Fuente del formato', 'Fonte del formato')}</dt><dd>{bout.format_source || t('Not supplied', 'No informada', 'Non indicata')}</dd></div>
      <div><dt>{t('Completion source', 'Fuente del cierre', 'Fonte della completezza')}</dt><dd>{bout.completion_source || t('Not supplied', 'No informada', 'Non indicata')}</dd></div>
    </dl></details>
  </div>
}

export const orientedClipScore = (clip: DirectClip, a: string, b: string) => clip.left === a && clip.right === b ? scoreLabel(clip.left_score, clip.right_score) : clip.left === b && clip.right === a ? scoreLabel(clip.right_score, clip.left_score) : null

export function ClipTile({ url, id, boutId, title, score, caption, index, onClip }: { url?: string | null; id?: string; boutId: string; title: string; score?: string | null; caption?: string; index: number; onClip: OpenMatchupClip }) {
  const { t } = useI18n()
  const source = safeLink(url)
  return <button type="button" className="matchup-clip-tile" disabled={!source && !id} onClick={() => onClip(source, title, id, boutId)} aria-label={`${t('Review clip', 'Revisar clip', 'Esamina clip')} ${countLabel(index + 1)}: ${title}`}>
    <span className="matchup-clip-top">{id ? <Activity className="matchup-icon" aria-hidden="true" /> : <Film className="matchup-icon" aria-hidden="true" />}<span>{t('Review clip', 'Revisar clip', 'Esamina clip')} {countLabel(index + 1)}</span><ArrowUpRight className="matchup-icon" aria-hidden="true" /></span>
    {score && <span className="matchup-clip-score">{score}</span>}
    {caption && <span className="matchup-small">{caption}</span>}
    <span className="matchup-clip-source">{source ? isLocalVideo(source) ? t('Local video', 'Vídeo local', 'Video locale') : t('External video · consent required', 'Vídeo externo · requiere consentimiento', 'Video esterno · consenso richiesto') : id ? t('Replay link · no video URL supplied', 'Enlace al replay · sin URL de vídeo informada', 'Link al replay · URL video non indicato') : t('Clip unavailable', 'Clip no disponible', 'Clip non disponibile')}</span>
  </button>
}
