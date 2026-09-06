import { useCallback, useId, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { AlertTriangle, ArrowLeftRight, ArrowRight, ChevronDown, FileDown, Film, History, Info, RefreshCw, Search, Users } from 'lucide-react'
import Markdown from '../components/Markdown'
import { ErrorBox, Skeleton } from '../components/ui'
import { Coverage, RankingLine } from '../components/Evidence'
import MatchupArena, { type ArenaSuggestion } from '../components/matchup/MatchupArena'
import MatchupClipDialog, { type MatchupClip, type OpenMatchupClip } from '../components/matchup/MatchupClipDialog'
import { LocalHistory, PublishedHistory } from '../components/matchup/MatchupEvidence'
import MatchupBouts from '../components/matchup/MatchupBouts'
import ReferenceCards from '../components/matchup/MatchupReferences'
import { api, downloadFile, urls, type FencerProfileResponse, type FIEInfo, type H2H, type MatchupResponse, type MatchupSegment, type SimilarFencer } from '../lib/api'
import { countryName } from '../lib/flags'
import { useSWR, prefetch } from '../lib/swr'
import { pct } from '../lib/format'
import { comparableRankings, countLabel, countValue, directRecord, rankingSnapshot, safeLink } from '../lib/evidence'
import { useI18n } from '../lib/i18n'
import '../components/matchup/matchup.css'

type OpenClip = OpenMatchupClip

function fighterIdentity(fie?: FIEInfo | null, profile?: FencerProfileResponse | null, fallback?: SimilarFencer) {
  return { country: countryName(fie?.flag ?? fie?.countryCode ?? profile?.flag ?? fallback?.flag,
                                fie?.country ?? profile?.country ?? profile?.meta?.country ?? fallback?.country),
           hand: fie?.hand ?? profile?.fie?.hand ?? profile?.meta?.hand ?? fallback?.hand }
}

/**
 * Pestana COMBATE: 'TU: A vs RIVAL: <buscador>'. Al elegir B (?tab=combate&vs=B): marcador y asaltos directos (con clips),
 * como lo resolvieron tiradores de TU perfil contra el perfil de B (reference + what_worked), claves para ganar, PDF, invertir.
 */
export default function Combat({ a, b, photoA, h2h, similar, onPick }: { a: string; b: string; photoA: string | null; h2h: H2H[]; similar: SimilarFencer[]; onPick: (b: string) => void }) {
  const { t } = useI18n()
  const nav = useNavigate()
  const opp = b && b !== a ? b : ''
  const request = useSWR<MatchupResponse>(opp ? urls.matchup(a, opp) : null)
  const ownHeaderRequest = useSWR<FencerProfileResponse>(urls.header(a))
  const opponentHeaderRequest = useSWR<FencerProfileResponse>(opp ? urls.header(opp) : null)
  const ownHeader = ownHeaderRequest.data?.name === a ? ownHeaderRequest.data : null
  const opponentHeader = opponentHeaderRequest.data?.name === opp ? opponentHeaderRequest.data : null
  const contractError = request.data && (request.data.a !== a || request.data.b !== opp || !Array.isArray(request.data.direct?.bouts) || !Array.isArray(request.data.direct?.clips)) ? t('The response does not match the selected A/B pair or the direct-history contract. It is not displayed or remapped.', 'La respuesta no coincide con la pareja A/B elegida o con el contrato de historial directo. No se muestra ni se reorienta.', 'La risposta non corrisponde alla coppia A/B selezionata o al contratto dello storico diretto. Non viene mostrata né riorientata.') : null
  const data = contractError ? null : request.data
  const pick = useCallback((name: string) => { if (name && name !== a) { prefetch(urls.matchup(a, name)); onPick(name) } }, [a, onPick])
  const suggestions = useMemo(() => {
    const out: ArenaSuggestion[] = []
    const seen = new Set<string>([a])
    for (const h of h2h.slice(0, 3)) if (!seen.has(h.opponent)) {
      seen.add(h.opponent)
      const candidate = similar.find(item => item.name === h.opponent)
      out.push({ name: h.opponent, detail: `${countLabel(h.bouts)} ${t('registered local bouts', 'asaltos locales registrados', 'assalti locali registrati')}`, kind: 'history', photo: candidate?.has_photo ? urls.photo(h.opponent) : null })
    }
    for (const s of similar.slice(0, 3)) if (!seen.has(s.name) && out.length < 4) {
      seen.add(s.name)
      out.push({ name: s.name, detail: t('Estimated similarity · indirect reference', 'Semejanza estimada · referencia indirecta', 'Somiglianza stimata · riferimento indiretto'), kind: 'similar', photo: s.has_photo ? urls.photo(s.name) : null })
    }
    return out
  }, [h2h, similar, a, t])
  const selected = similar.find(item => item.name === opp)
  return <div className="matchup-page" data-matchup>
    {/* cabecera TU vs RIVAL */}
    <MatchupArena a={a} b={opp} photoA={photoA || ownHeader?.photo_url || null} photoB={opponentHeader?.photo_url ?? (selected?.has_photo ? urls.photo(opp) : null)} identityA={fighterIdentity(data?.summary_a?.fie, ownHeader)} identityB={fighterIdentity(data?.summary_b?.fie, opponentHeader, selected)} suggestions={suggestions} onPick={pick} onClear={() => onPick('')} />
    {b === a && b && <p className="matchup-notice" role="status"><Info className="matchup-icon" aria-hidden="true" /><span>{t('Choose a different opponent. A fencer is not compared with themselves.', 'Elige un rival distinto. No se compara un tirador consigo mismo.', 'Scegli un avversario diverso. Uno schermidore non viene confrontato con sé stesso.')}</span></p>}
    {opp && <Panel key={JSON.stringify([a, opp])} a={a} b={opp} d={data} error={contractError || request.error} onRetry={request.reload} onInvert={() => nav(`/t/${encodeURIComponent(opp)}?tab=combate&vs=${encodeURIComponent(a)}`)} />}
  </div>
}

function Panel({ a, b, d, error, onRetry, onInvert }: { a: string; b: string; d: MatchupResponse | null; error: string | null; onRetry: () => void; onInvert: () => void }) {
  const { t } = useI18n()
  const id = useId()
  const historyId = `${id}-history`
  const boutsId = `${id}-bouts`
  const referencesId = `${id}-references`
  const [clip, setClip] = useState<MatchupClip | null>(null)
  const [pdfBusy, setPdfBusy] = useState(false)
  const [pdfError, setPdfError] = useState<string | null>(null)
  const openClip = useCallback<OpenClip>((url, title, clipId, boutId) => { const safe = safeLink(url); if (safe || clipId) setClip({ url: safe, title, id: clipId, boutId }) }, [])
  const closeClip = useCallback(() => setClip(null), [])
  const pdf = async () => {
    if (pdfBusy || !d) return
    setPdfBusy(true); setPdfError(null)
    try { await downloadFile(api.fichaUrl(a, b), `combate_${a.replace(/ /g, '_')}_vs_${b.replace(/ /g, '_')}.pdf`) }
    catch (error) { setPdfError(error instanceof Error ? error.message : String(error)) }
    finally { setPdfBusy(false) }
  }
  const toolbar = <div className="matchup-toolbar arena-toolbar"><div><p className="matchup-field-label">{t('Your matchup brief', 'Tu ficha del duelo', 'La tua scheda del duello')}</p><p className="matchup-small">{t('Source by source. Scores stay A–B.', 'Fuente por fuente. Marcadores siempre A–B.', 'Fonte per fonte. Punteggi sempre A–B.')}</p></div><div className="matchup-actions"><button type="button" className="matchup-button" onClick={onInvert} aria-label={`${t('Swap sides: make', 'Intercambiar lados: pasar a', 'Scambia i lati: imposta')} ${b} ${t('your fencer (A)', 'tu tirador (A)', 'come tuo schermidore (A)')}`}><ArrowLeftRight className="matchup-icon" aria-hidden="true" />{t('Swap sides', 'Intercambiar', 'Scambia lati')}</button><button type="button" className="matchup-button matchup-button-primary" onClick={pdf} disabled={pdfBusy || !d} aria-busy={pdfBusy} aria-describedby={`${id}-pdf-scope`}><FileDown className="matchup-icon" aria-hidden="true" /><span role="status">{pdfBusy ? t('Preparing PDF…', 'Preparando PDF…', 'Preparazione PDF…') : t('Matchup PDF', 'Ficha PDF', 'Scheda PDF')}</span></button></div><p id={`${id}-pdf-scope`} className="matchup-small matchup-toolbar-scope">{t('PDF covers the selected pair, not the list filters below.', 'El PDF corresponde a la pareja elegida, no a los filtros de las listas inferiores.', 'Il PDF riguarda la coppia selezionata, non i filtri degli elenchi sottostanti.')}</p></div>
  if (!d) return <div className="matchup-panel">{toolbar}<MatchupState error={error} onRetry={onRetry} /></div>
  const record = directRecord(d.direct, a, b)
  const rankA = rankingSnapshot(d.ranking_context?.a)
  const rankB = rankingSnapshot(d.ranking_context?.b)
  const ranksComparable = d.ranking_context?.comparable !== false && comparableRankings(rankA, rankB)
  return <div className="matchup-panel">
    {toolbar}
    {pdfError && <ErrorBox error={pdfError} />}
    {error && <div className="matchup-notice" role="status"><AlertTriangle className="matchup-icon" aria-hidden="true" /><div><p>{t('The last stored response for this pair is shown; its refresh failed.', 'Se muestra la última respuesta guardada de esta pareja; falló su actualización.', 'Viene mostrata l’ultima risposta salvata per questa coppia; l’aggiornamento non è riuscito.')}</p><details className="matchup-disclosure"><summary>{t('Original error details', 'Detalles originales del error', 'Dettagli originali dell’errore')}</summary><p className="matchup-raw">{error}</p></details></div><button type="button" className="matchup-button" onClick={onRetry}>{t('Retry', 'Reintentar', 'Riprova')}</button></div>}
    <nav className="matchup-section-nav" aria-label={t('Matchup review sections', 'Secciones de revisión del duelo', 'Sezioni di analisi del duello')}><a href={`#${historyId}`}><span>01</span>{t('History', 'Historial', 'Storico')}<ArrowRight className="matchup-icon" aria-hidden="true" /></a><a href={`#${boutsId}`}><span>02</span>{t('Direct bouts', 'Asaltos directos', 'Assalti diretti')}<ArrowRight className="matchup-icon" aria-hidden="true" /></a><a href={`#${referencesId}`}><span>03</span>{t('References', 'Referencias', 'Riferimenti')}<ArrowRight className="matchup-icon" aria-hidden="true" /></a></nav>
    <section id={historyId} className="matchup-section arena-section" aria-labelledby={`${historyId}-heading`} tabIndex={-1}>
      <header className="matchup-section-heading"><div><p className="arena-kicker matchup-kicker">{t('01 / Read the record', '01 / Consulta el historial', '01 / Consulta lo storico')}</p><h2 id={`${historyId}-heading`}>{t('Two sources. Never one combined score.', 'Dos fuentes. Nunca un balance combinado.', 'Due fonti. Mai un bilancio combinato.')}</h2></div></header>
      <p className="matchup-small">{t('FIE publications and local archive clips have different coverage and denominators. Compare their context, not a merged total.', 'Las publicaciones FIE y los clips del archivo local tienen coberturas y denominadores distintos. Contrasta su contexto, no un total combinado.', 'Le pubblicazioni FIE e i clip dell’archivio locale hanno coperture e denominatori diversi. Confronta il contesto, non un totale unificato.')}</p>
      <div className="matchup-source-columns">
        <PublishedHistory history={d.official_history} a={a} b={b} />
        {/* marcador */}
        <LocalHistory d={d} />
      </div>
      <div className="matchup-coverage"><Coverage evidence={d.evidence} /></div>
    </section>

    {/* asaltos directos */}
    <DirectBouts d={d} onClip={openClip} id={boutsId} />

    {/* claves para ganar */}
    <section className="matchup-plan arena-panel" aria-labelledby={`${id}-plan`}>
      <header className="matchup-section-heading"><div><p className="arena-kicker matchup-kicker">{t('Your review route', 'Tu ruta de revisión', 'Il tuo percorso di analisi')}</p><h2 id={`${id}-plan`}>{t('Turn the record into a review plan.', 'Del historial al plan de revisión.', 'Dallo storico al piano di analisi.')}</h2></div></header>
      <p className="matchup-small">{t('A starting point for video review, not a recipe for winning.', 'Un punto de partida para revisar vídeo, no una receta para ganar.', 'Un punto di partenza per l’analisi video, non una ricetta per vincere.')}</p>
      <ol className="matchup-review-steps">
        <li><History className="matchup-step-icon" aria-hidden="true" /><a href={`#${historyId}`}><span className="matchup-step-number">1</span>{t('Check the result scope', 'Revisa el ámbito del resultado', 'Verifica l’ambito del risultato')}<ArrowRight className="matchup-icon" aria-hidden="true" /></a><p className="matchup-small">{d.official_history?.available && d.official_history.summary?.groups?.length ? t('Review each published category and format. Keep the local archive record separate.', 'Revisa cada categoría y formato publicados. Mantén aparte el balance del archivo local.', 'Esamina ogni categoria e formato pubblicati. Mantieni separato il bilancio dell’archivio locale.') : record.nDecided ? `${countLabel(record.nDecided)} / ${countLabel(record.total)} ${t('local records are decided. Check format and starting score before comparing.', 'registros locales están decididos. Revisa el formato y el marcador inicial antes de comparar.', 'registrazioni locali sono decise. Verifica formato e punteggio iniziale prima del confronto.')}` : `${countLabel(record.unresolved)} ${t('partial or unknown local records. No local win record can be inferred.', 'registros locales parciales o desconocidos. No se puede deducir un balance local de victorias.', 'registrazioni locali parziali o sconosciute. Non si può dedurre un bilancio locale delle vittorie.')}`}</p></li>
        <li><Film className="matchup-step-icon" aria-hidden="true" /><a href={`#${boutsId}`}><span className="matchup-step-number">2</span>{t('Inspect the exact clip', 'Revisa el clip exacto', 'Esamina il clip esatto')}<ArrowRight className="matchup-icon" aria-hidden="true" /></a><p className="matchup-small">{t('Use clips linked to the same bout ID. A “?” in the sequence is not an observed touch.', 'Usa clips vinculados al mismo ID de asalto. Un «?» en la secuencia no es un tocado observado.', 'Usa clip collegati allo stesso ID di assalto. Un «?» nella sequenza non è una stoccata osservata.')}</p></li>
        <li><Users className="matchup-step-icon" aria-hidden="true" /><a href={`#${referencesId}`}><span className="matchup-step-number">3</span>{t('Question the reference', 'Contrasta la referencia', 'Valuta il riferimento')}<ArrowRight className="matchup-icon" aria-hidden="true" /></a><p className="matchup-small">{t('Check the sample denominator. Similar profiles are indirect evidence, not a prediction of your result.', 'Revisa el denominador de la muestra. Los perfiles semejantes son evidencia indirecta, no una predicción de tu resultado.', 'Verifica il denominatore del campione. I profili simili sono evidenza indiretta, non una previsione del tuo risultato.')}</p></li>
      </ol>
    </section>

    {/* como lo resolvieron tiradores de TU perfil */}
    <ReferenceCards d={d} onVideo={openClip} id={referencesId} />
    {d.external_error && <div className="matchup-notice"><Info className="matchup-icon" aria-hidden="true" /><div><p>{t('The connected reference source is unavailable. Other returned sources remain separate.', 'La fuente de referencias conectada no está disponible. Las demás fuentes devueltas se mantienen separadas.', 'La fonte di riferimenti collegata non è disponibile. Le altre fonti restituite restano separate.')}</p><details className="matchup-disclosure"><summary>{t('Original source details', 'Detalles originales de la fuente', 'Dettagli originali della fonte')}</summary><p className="matchup-raw">{d.external_error}</p></details></div></div>}
    {(d.external?.a_vs_type_b || d.external?.b_vs_type_a) && <section className="matchup-type-context arena-panel" aria-labelledby={`${id}-types`}><header className="matchup-section-heading"><div><p className="arena-kicker matchup-kicker">{t('Indirect evidence', 'Evidencia indirecta', 'Evidenza indiretta')}</p><h2 id={`${id}-types`}>{t('Against an estimated profile type', 'Frente a un tipo de perfil estimado', 'Contro un tipo di profilo stimato')}</h2></div></header><p className="matchup-small">{t('The samples may differ in format, period and coverage. These retrospective touch shares are not win probabilities or a comparable performance rating.', 'Las muestras pueden diferir en formato, periodo y cobertura. Estos porcentajes retrospectivos de tocados no son probabilidades de victoria ni un rating de rendimiento comparable.', 'I campioni possono differire per formato, periodo e copertura. Queste quote retrospettive di stoccate non sono probabilità di vittoria né una valutazione comparabile delle prestazioni.')}</p><div className="matchup-type-grid"><VsLine who={a} seg={d.external?.a_vs_type_b} other={b} side="A" /><VsLine who={b} seg={d.external?.b_vs_type_a} other={a} side="B" /></div></section>}
    {(d.reference_markdown || d.what_worked_markdown) && <section className="matchup-legacy arena-panel" aria-label={t('Legacy reports in their original language', 'Informes heredados en su idioma original', 'Rapporti precedenti nella lingua originale')}>{d.reference_markdown && <Reference md={d.reference_markdown} onVideo={openClip} />}{d.what_worked_markdown && <WhatWorked md={d.what_worked_markdown} onVideo={openClip} />}</section>}
    <details className="matchup-disclosure matchup-ranking arena-panel"><summary><History className="matchup-icon" aria-hidden="true" /><span>{t('Ranking snapshots, not historical evidence', 'Instantáneas del ranking, no evidencia histórica', 'Istantanee della classifica, non evidenza storica')}</span><ChevronDown className="matchup-chevron" aria-hidden="true" /></summary><div className="matchup-ranking-grid"><RankingLine context={d.ranking_context?.a} name={`A · ${a}`} /><RankingLine context={d.ranking_context?.b} name={`B · ${b}`} /></div><p className="matchup-small">{ranksComparable ? t('Weapon, gender and category match. Dates apply only to the displayed snapshots.', 'Coinciden arma, género y categoría. Las fechas sólo corresponden a las instantáneas mostradas.', 'Arma, genere e categoria coincidono. Le date si riferiscono solo alle istantanee mostrate.') : t('Positions are not compared without confirming the same weapon, gender and category.', 'No se comparan posiciones sin confirmar la misma arma, género y categoría.', 'Le posizioni non vengono confrontate senza confermare la stessa arma, lo stesso genere e la stessa categoria.')} {t('A current ranking does not explain a bout from an earlier year.', 'Un ranking actual no explica un asalto de un año anterior.', 'Una classifica attuale non spiega un assalto di un anno precedente.')}</p>{d.ranking_context?.warning && <p className="matchup-small">{t('Original source note', 'Nota original de la fuente', 'Nota originale della fonte')}: {d.ranking_context.warning}</p>}</details>
    <MatchupClipDialog clip={clip} onClose={closeClip} />
  </div>
}

function MatchupState({ error, onRetry }: { error: string | null; onRetry: () => void }) {
  const { t } = useI18n()
  const unavailable = !!error && /404|not found|no encontrado|non trovato|unknown fencer/i.test(error)
  if (!error) return <div className="matchup-loading arena-panel" aria-busy="true"><div className="matchup-loading-sources" aria-hidden="true"><Skeleton className="h-36" /><Skeleton className="h-36" /></div><div className="matchup-loading-copy"><History className="matchup-icon" aria-hidden="true" /><div><h3>{t('Waiting for the source response', 'Esperando la respuesta de la fuente', 'In attesa della risposta della fonte')}</h3><p className="matchup-small" role="status">{t('Finding direct history and references for this pair. The first source request can take a moment. No result is filled in while waiting.', 'Buscando historial directo y referencias de esta pareja. La primera consulta a la fuente puede tardar un poco. No se completa ningún resultado durante la espera.', 'Ricerca dello storico diretto e dei riferimenti per questa coppia. La prima richiesta alla fonte può richiedere qualche istante. Nessun risultato viene compilato durante l’attesa.')}</p></div></div></div>
  return <div className="matchup-empty matchup-error arena-panel" role="alert">{unavailable ? <Search className="matchup-empty-icon" aria-hidden="true" /> : <AlertTriangle className="matchup-empty-icon" aria-hidden="true" />}<h3>{unavailable ? t('This matchup is not available yet', 'Este duelo todavía no está disponible', 'Questo duello non è ancora disponibile') : t('The matchup could not be loaded', 'No se pudo cargar el duelo', 'Impossibile caricare il duello')}</h3><p className="matchup-small">{t('Your two selections are kept. Retry, or choose another opponent above. Missing data is not a result and no other matchup is substituted.', 'Se mantienen tus dos selecciones. Reintenta o elige otro rival arriba. La ausencia de datos no es un resultado y no se sustituye por otro duelo.', 'Le due selezioni vengono mantenute. Riprova oppure scegli un altro avversario sopra. L’assenza di dati non è un risultato e non viene sostituita con un altro duello.')}</p><button type="button" className="matchup-button" onClick={onRetry}><RefreshCw className="matchup-icon" aria-hidden="true" />{t('Retry this pair', 'Reintentar esta pareja', 'Riprova questa coppia')}</button><details className="matchup-disclosure"><summary>{t('Original error details', 'Detalles originales del error', 'Dettagli originali dell’errore')}</summary><p className="matchup-raw">{error}</p></details></div>
}

/** 'A contra rivales del tipo de B: 55% de tocados (12G–4P, +3 pts vs su media)'. */
function VsLine({ who, seg, other, side }: { who: string; seg?: MatchupSegment | null; other: string; side: 'A' | 'B' }) {
  const { t } = useI18n()
  const scored = countValue(seg?.touches_for)
  const received = countValue(seg?.touches_against)
  const total = scored != null && received != null ? scored + received : null
  return <div className={`matchup-type-card matchup-type-${side.toLowerCase()}`}><span className="matchup-side">{side}</span><h3>{who}</h3><p className="matchup-small">{t('Against the estimated type of', 'Frente al tipo estimado de', 'Contro il tipo stimato di')} {other}</p>{seg ? <><p className="matchup-type-value">{total != null && total > 0 && scored != null ? pct(scored / total, 0) : t('n/a', 'n/d', 'n/d')}</p><p className="matchup-field-label">{t('Touch share in this group', 'Proporción de tocados en este grupo', 'Quota di stoccate in questo gruppo')}</p><p className="matchup-small">{countLabel(scored)} / {countLabel(total)} {t('touches for', 'tocados a favor', 'stoccate a favore')} · {countLabel(seg.bouts)} {t('bouts in this group', 'asaltos en este grupo', 'assalti in questo gruppo')}</p>{seg.type_name && <p className="matchup-small">{t('Source group', 'Grupo de la fuente', 'Gruppo della fonte')}: {seg.type_name}</p>}{(total == null || total === 0) && <p className="matchup-small">{t('No usable touch denominator was supplied.', 'No se proporcionó un denominador de tocados utilizable.', 'Non è stato fornito un denominatore di stoccate utilizzabile.')}</p>}</> : <p className="matchup-no-balance">{t('No type sample supplied for this side', 'No se proporcionó muestra por tipo para este lado', 'Nessun campione per tipo fornito per questo lato')}</p>}</div>
}

/** Asaltos directos: tarjeta por asalto con marcador, secuencia de tocados (A = acento, B = neutro) y clips. */
function DirectBouts({ d, onClip, id }: { d: MatchupResponse; onClip: OpenClip; id: string }) {
  return <MatchupBouts d={d} onClip={onClip} id={id} />
}

/** Asaltos de referencia (markdown con enlaces a clips) plegable. */
function Reference({ md, onVideo }: { md: string; onVideo: OpenClip }) {
  const { t } = useI18n()
  return <details className="matchup-disclosure"><summary><span>{t('Legacy reference report · original language', 'Informe de referencias heredado · idioma original', 'Rapporto di riferimenti precedente · lingua originale')}</span><ChevronDown className="matchup-chevron" aria-hidden="true" /></summary><p className="matchup-small">{t('Text generated by the previous version. It may select winning cases and mix coverage. It does not replace complete results or demonstrate effectiveness.', 'Texto generado por la versión anterior. Puede seleccionar casos ganadores y mezclar coberturas. No sustituye los resultados completos ni demuestra eficacia.', 'Testo generato dalla versione precedente. Può selezionare casi vincenti e mescolare coperture diverse. Non sostituisce risultati completi né dimostra efficacia.')}</p><div className="matchup-legacy-content" tabIndex={0} aria-label={t('Legacy report content', 'Contenido del informe heredado', 'Contenuto del rapporto precedente')}><Markdown md={md} onVideo={onVideo} className="prose-clips" /></div></details>
}

/** 'Que funciona': texto como markdown y las tablas de patrones con veredicto/delta. */
function WhatWorked({ md, onVideo }: { md: string; onVideo: OpenClip }) {
  const { t } = useI18n()
  return <details className="matchup-disclosure"><summary><span>{t('Legacy patterns by type · original language', 'Patrones heredados por tipo · idioma original', 'Schemi precedenti per tipo · lingua originale')}</span><ChevronDown className="matchup-chevron" aria-hidden="true" /></summary><p className="matchup-small">{t('Associations in the same data used to form these groups. Report verdicts are not causal effects or validated predictions.', 'Asociaciones en los mismos datos con los que se formaron los grupos. Los veredictos del informe no son efectos causales ni predicciones validadas.', 'Associazioni negli stessi dati usati per formare questi gruppi. I giudizi del rapporto non sono effetti causali né previsioni validate.')}</p><div className="matchup-legacy-content" tabIndex={0} aria-label={t('Legacy report patterns', 'Patrones del informe heredado', 'Schemi del rapporto precedente')}><Markdown md={md} onVideo={onVideo} /></div></details>
}
