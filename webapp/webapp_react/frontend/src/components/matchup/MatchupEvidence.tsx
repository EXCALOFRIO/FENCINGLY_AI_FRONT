import { useId, useMemo, useState } from 'react'
import { ChevronDown, Database, ExternalLink, History, Info } from 'lucide-react'
import type { DirectBout, MatchupResponse, OfficialHistory, OfficialHistoryRecord } from '../../lib/api'
import { countLabel, dateLabel, declaredBoutFormat, directRecord, formatLabel, isDecidedBout, officialFormatLabel, officialGroupLabel, officialGroupRecord, officialScoreLabel, safeLink } from '../../lib/evidence'
import { useI18n } from '../../lib/i18n'

export function PublishedHistory({ history, a, b }: { history?: OfficialHistory | null; a: string; b: string }) {
  const { t } = useI18n()
  const id = useId()
  const summary = history?.summary
  const groups = history?.available === true && Array.isArray(summary?.groups) ? summary.groups : []
  const records = history?.available === true && Array.isArray(history.records) ? history.records : []
  const fetchedAt = summary?.source?.fetched_at ?? history?.source?.fetched_at
  const source = safeLink(summary?.source?.source_url ?? history?.source?.source_url)
  const warnings = summary?.warnings ?? []
  const completion = groups.length > 0 && summary?.complete === true ? t('Coverage declared complete', 'Cobertura declarada completa', 'Copertura dichiarata completa') : groups.length > 0 && summary?.complete === false ? t('Partial history', 'Histórico parcial', 'Storico parziale') : t('Completion unknown', 'Completitud desconocida', 'Completezza sconosciuta')

  return <section className="matchup-source-card matchup-source-fie" aria-labelledby={id}>
    <header className="matchup-source-heading">
      <span className="matchup-source-icon"><History aria-hidden="true" /></span>
      <div><p className="arena-kicker matchup-kicker">{t('Published source', 'Fuente publicada', 'Fonte pubblicata')}</p><h3 id={id}>{t('FIE history', 'Historial FIE', 'Storico FIE')}</h3></div>
      <span className="matchup-source-code" aria-hidden="true">FIE</span>
    </header>
    <p className="matchup-small">{t('Win records stay separated by category, weapon, gender and format.', 'Los balances se separan por categoría, arma, género y formato.', 'I bilanci restano separati per categoria, arma, genere e formato.')}</p>

    {groups.length > 0 ? <ul className="matchup-balance-list" aria-label={t('FIE-published groups', 'Grupos publicados por FIE', 'Gruppi pubblicati dalla FIE')}>
      {groups.map((group, index) => {
        const record = officialGroupRecord(group)
        return <li key={JSON.stringify([group.category, group.weapon, group.gender, group.type, index])}>
          <div className="matchup-balance-heading"><h4>{officialGroupLabel(group)}</h4><span className="matchup-badge">{officialFormatLabel(group.type)}</span></div>
          {record.hasBalance ? <div className="matchup-balance" aria-label={`${t('Published wins', 'Victorias publicadas', 'Vittorie pubblicate')}: ${a} ${record.winsA}, ${b} ${record.winsB}`}>
            <div><span className="matchup-score-a">{countLabel(record.winsA)}</span><span className="matchup-small">A</span></div>
            <p>{t('Published wins', 'Victorias publicadas', 'Vittorie pubblicate')}<span className="matchup-small">{t('A / B orientation', 'Orientación A / B', 'Orientamento A / B')}</span></p>
            <div><span className="matchup-score-b">{countLabel(record.winsB)}</span><span className="matchup-small">B</span></div>
          </div> : <p className="matchup-no-balance">{record.explicit === 0 ? t('No explicit results', 'Sin resultados explícitos', 'Nessun risultato esplicito') : t('Win record cannot be verified', 'Balance de victorias no verificable', 'Bilancio delle vittorie non verificabile')}</p>}
          <dl className="matchup-group-counts">
            <div><dt>{t('Records', 'Registros', 'Registrazioni')}</dt><dd>{countLabel(record.samples)}</dd></div>
            <div><dt>{t('Explicit results', 'Resultados explícitos', 'Risultati espliciti')}</dt><dd>{countLabel(record.explicit)}</dd></div>
            <div><dt>{t('No explicit result', 'Sin resultado explícito', 'Senza risultato esplicito')}</dt><dd>{countLabel(record.unknown)}</dd></div>
          </dl>
        </li>
      })}
    </ul> : <div className="matchup-source-empty"><History aria-hidden="true" /><h4>{t('No verifiable FIE win record', 'Sin balance FIE verificable', 'Nessun bilancio FIE verificabile')}</h4><p className="matchup-small">{records.length > 0 ? t('Published rows are available below, but no verified grouped balance was supplied. No winner is inferred from a score.', 'Hay registros publicados más abajo, pero no se proporcionó un balance agrupado verificable. No se deduce un ganador del marcador.', 'Le registrazioni pubblicate sono disponibili sotto, ma non è stato fornito un bilancio verificabile per gruppo. Non si deduce un vincitore dal punteggio.') : t('The connected source did not return verified history for this pair. This is not evidence that they have never met.', 'La fuente conectada no devolvió un historial verificado de esta pareja. Esto no demuestra que nunca se hayan enfrentado.', 'La fonte collegata non ha restituito uno storico verificato per questa coppia. Ciò non dimostra che non si siano mai affrontati.')}</p></div>}

    <div className="matchup-source-footnote"><span className="matchup-badge">{completion}</span><p className="matchup-small">{t('Independent source. Never added to local archive records.', 'Fuente independiente. Nunca se suma al balance del archivo local.', 'Fonte indipendente. Non viene mai sommata ai bilanci dell’archivio locale.')}</p></div>
    <div className="matchup-source-link"><span className="matchup-small">{fetchedAt ? `${t('Retrieved', 'Consultado', 'Consultato')}: ${dateLabel(fetchedAt)}` : t('Retrieval date not supplied', 'Fecha de consulta no informada', 'Data di consultazione non indicata')}</span>{source ? <a className="matchup-text-link" href={source} target="_blank" rel="noreferrer">{t('FIE source', 'Fuente FIE', 'Fonte FIE')}<ExternalLink className="matchup-icon" aria-hidden="true" /></a> : <span className="matchup-small">{t('Source not linked', 'Fuente no enlazada', 'Fonte non collegata')}</span>}</div>

    {records.length > 0 && <details className="matchup-disclosure matchup-published-details">
      <summary><span>{t('Published results', 'Resultados publicados', 'Risultati pubblicati')}</span><span className="matchup-count">{countLabel(records.length)}</span><ChevronDown className="matchup-chevron" aria-hidden="true" /></summary>
      <PublishedRecords records={records} a={a} b={b} />
    </details>}
    {(warnings.length > 0 || history?.note) && <details className="matchup-disclosure">
      <summary><Info className="matchup-icon" aria-hidden="true" /><span>{t('Original source notes', 'Notas originales de la fuente', 'Note originali della fonte')}</span></summary>
      <div className="matchup-source-notes">{warnings.length > 0 && <ul>{warnings.map((warning, index) => <li key={index}>{warning}</li>)}</ul>}{history?.note && <p>{history.note}</p>}</div>
    </details>}
  </section>
}

function PublishedRecords({ records, a, b }: { records: OfficialHistoryRecord[]; a: string; b: string }) {
  const { t } = useI18n()
  const [group, setGroup] = useState('')
  const [limit, setLimit] = useState(6)
  const keyFor = (record: OfficialHistoryRecord) => JSON.stringify([record.category ?? null, record.weapon ?? null, record.gender ?? null, record.eventType ?? null])
  const groups = useMemo(() => Array.from(new Map(records.map(record => [JSON.stringify([record.category ?? null, record.weapon ?? null, record.gender ?? null, record.eventType ?? null]), record])).entries()), [records])
  const activeGroup = groups.some(([key]) => key === group) ? group : ''
  const filtered = activeGroup ? records.filter(record => keyFor(record) === activeGroup) : records
  const shown = filtered.slice(0, limit)
  return <div className="matchup-published-content">
    <p className="matchup-small">{t('Published scores: A / B. No winner is inferred and no archive clip is assigned to these rows.', 'Marcadores publicados: A / B. No se infiere un ganador ni se asignan clips del archivo a estos registros.', 'Punteggi pubblicati: A / B. Non si deduce un vincitore e non si assegnano clip dell’archivio a queste righe.')}</p>
    <p className="matchup-small">A · {a}<br />B · {b}</p>
    {groups.length > 1 && <label className="matchup-select"><span>{t('Published category & format', 'Categoría y formato publicados', 'Categoria e formato pubblicati')}</span><select value={activeGroup} onChange={event => { setGroup(event.target.value); setLimit(6) }}><option value="">{t('All published groups', 'Todos los grupos publicados', 'Tutti i gruppi pubblicati')}</option>{groups.map(([key, record]) => <option key={key} value={key}>{officialGroupLabel(record)} · {officialFormatLabel(record.eventType)}</option>)}</select></label>}
    <p className="matchup-small" role="status">{countLabel(shown.length)} / {countLabel(filtered.length)} {t('matching published rows', 'registros publicados coincidentes', 'registrazioni pubblicate corrispondenti')} · {countLabel(records.length)} {t('returned in total', 'devueltos en total', 'restituite in totale')}</p>
    <ul className="matchup-published-rows">
      {shown.map((record, index) => <li key={JSON.stringify([keyFor(record), record.date, record.competitionName, index])}>
        <div><h4>{record.competitionName || t('Competition not published', 'Competición no publicada', 'Competizione non pubblicata')}</h4><p className="matchup-small">{dateLabel(record.date)}{record.location ? ` · ${record.location}` : ''}</p><p className="matchup-small">{officialGroupLabel(record)} · {officialFormatLabel(record.eventType)}</p></div>
        <dl className="matchup-published-score"><div><dt>A</dt><dd>{officialScoreLabel(record.score1)}</dd></div><div><dt>B</dt><dd>{officialScoreLabel(record.score2)}</dd></div></dl>
      </li>)}
    </ul>
    {filtered.length > 6 && <button type="button" className="matchup-button matchup-more" aria-disabled={shown.length >= filtered.length} onClick={() => { if (shown.length < filtered.length) setLimit(value => value + 6) }}>{shown.length < filtered.length ? t('Show more published rows', 'Ver más registros publicados', 'Mostra altre registrazioni pubblicate') : t('All matching published rows shown', 'Todos los registros publicados coincidentes visibles', 'Tutte le registrazioni pubblicate corrispondenti sono visibili')}{shown.length < filtered.length && <ChevronDown className="matchup-icon" aria-hidden="true" />}</button>}
  </div>
}

export function LocalHistory({ d }: { d: MatchupResponse }) {
  const { t } = useI18n()
  const id = useId()
  const record = directRecord(d.direct, d.a, d.b)
  const groups = useMemo(() => {
    const grouped = new Map<string, DirectBout[]>()
    for (const bout of d.direct.bouts) {
      const key = declaredBoutFormat(bout) ?? ''
      const rows = grouped.get(key) ?? []
      rows.push(bout)
      grouped.set(key, rows)
    }
    return Array.from(grouped.entries())
  }, [d.direct.bouts])
  return <section className="matchup-source-card matchup-source-local" aria-labelledby={id}>
    <header className="matchup-source-heading"><span className="matchup-source-icon"><Database aria-hidden="true" /></span><div><p className="arena-kicker matchup-kicker">{t('Archive source', 'Fuente de archivo', 'Fonte d’archivio')}</p><h3 id={id}>{t('Local archive', 'Archivo local', 'Archivio locale')}</h3></div><span className="matchup-source-code" aria-hidden="true">A / B</span></header>
    <p className="matchup-small">{t('A record may be a fragment, a relay or a complete bout. Only explicit, complete results count as decided.', 'Un registro puede ser un fragmento, un relevo o un asalto completo. Sólo cuentan como decididos los resultados completos y explícitos.', 'Una registrazione può essere un frammento, una frazione a squadre o un assalto completo. Contano come decisi solo i risultati completi ed espliciti.')}</p>
    <dl className="matchup-summary-counts">
      <div className="arena-stat"><dt>{t('Registered bouts', 'Asaltos registrados', 'Assalti registrati')}</dt><dd>{countLabel(record.total)}</dd></div>
      <div className="arena-stat"><dt>{t('Decided', 'Decididos', 'Decisi')}</dt><dd>{countLabel(record.nDecided)}</dd></div>
      <div className="arena-stat"><dt>{t('Partial / unknown', 'Parciales / desconocidos', 'Parziali / sconosciuti')}</dt><dd>{countLabel(record.unresolved)}</dd></div>
    </dl>
    <p className="matchup-small matchup-scope-note">{countLabel(d.direct.bouts.length)} / {countLabel(record.total)} {t('bout details returned. Balances below use only these rows, separated by declared format. Local category is not supplied.', 'detalles de asalto devueltos. Los balances de abajo usan sólo estas filas, separadas por formato declarado. La categoría local no está informada.', 'dettagli degli assalti restituiti. I bilanci sotto usano solo queste righe, separate per formato dichiarato. La categoria locale non è indicata.')}</p>
    {groups.length > 0 ? <ul className="matchup-balance-list" aria-label={t('Returned local records by format', 'Registros locales devueltos por formato', 'Registrazioni locali restituite per formato')}>
      {groups.map(([format, bouts]) => {
        const decided = bouts.filter(bout => isDecidedBout(bout, d.a, d.b))
        const winsA = decided.filter(bout => bout.winner === d.a).length
        const winsB = decided.filter(bout => bout.winner === d.b).length
        return <li key={format}>
          <div className="matchup-balance-heading"><h4>{formatLabel(format)}</h4><span className="matchup-badge">{countLabel(bouts.length)} {t('returned rows', 'filas devueltas', 'righe restituite')}</span></div>
          {decided.length > 0 ? <div className="matchup-balance" aria-label={`${t('Recorded wins in this format', 'Victorias registradas en este formato', 'Vittorie registrate in questo formato')}: ${d.a} ${winsA}, ${d.b} ${winsB}`}>
            <div><span className="matchup-score-a">{countLabel(winsA)}</span><span className="matchup-small">A</span></div>
            <p>{t('Recorded wins', 'Victorias registradas', 'Vittorie registrate')}<span className="matchup-small">{countLabel(decided.length)} {t('decided rows', 'filas decididas', 'righe decise')}</span></p>
            <div><span className="matchup-score-b">{countLabel(winsB)}</span><span className="matchup-small">B</span></div>
          </div> : <p className="matchup-no-balance">{t('No complete, decided results in these rows', 'Sin resultados completos y decididos en estas filas', 'Nessun risultato completo e deciso in queste righe')}</p>}
          <p className="matchup-small">{countLabel(bouts.length - decided.length)} / {countLabel(bouts.length)} {t('rows are partial or have no explicit decision. No final result is inferred.', 'filas son parciales o no tienen decisión explícita. No se deduce un resultado final.', 'righe sono parziali o senza decisione esplicita. Non si deduce un risultato finale.')}</p>
        </li>
      })}
    </ul> : <div className="matchup-source-empty"><Database aria-hidden="true" /><h4>{t('No bout detail returned', 'Sin detalles de asalto devueltos', 'Nessun dettaglio degli assalti restituito')}</h4><p className="matchup-small">{t('No local win record can be reconstructed from missing bout rows.', 'No se puede reconstruir un balance local de victorias sin los registros de asalto.', 'Non si può ricostruire un bilancio locale delle vittorie senza le registrazioni degli assalti.')}</p></div>}
    <div className="matchup-source-footnote"><p className="matchup-small">{t('Independent archive sample. Never merged with FIE history or treated as a full career record.', 'Muestra de archivo independiente. Nunca se mezcla con FIE ni se trata como el historial de toda una carrera.', 'Campione d’archivio indipendente. Non viene mai unito allo storico FIE né considerato l’intera carriera.')}</p></div>
    <details className="matchup-disclosure"><summary><Info className="matchup-icon" aria-hidden="true" /><span>{t('Archive source & notes', 'Fuente del archivo y notas', 'Fonte dell’archivio e note')}</span></summary><div className="matchup-source-notes"><p>{t('Response source', 'Fuente de la respuesta', 'Fonte della risposta')}: <span className="matchup-raw">{d.source || t('Not supplied', 'No informada', 'Non indicata')}</span></p>{d.direct.warnings && d.direct.warnings.length > 0 && <ul>{d.direct.warnings.map((warning, index) => <li key={index}>{warning}</li>)}</ul>}</div></details>
  </section>
}
