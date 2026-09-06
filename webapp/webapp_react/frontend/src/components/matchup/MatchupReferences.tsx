import { useMemo, useState } from 'react'
import { ChevronDown, Info, Link2, Users } from 'lucide-react'
import type { DirectBout, DirectClip, MatchupReference, MatchupResponse, ReferenceClip } from '../../lib/api'
import { clipsByBout, countLabel, dateLabel, declaredBoutFormat, formatLabel, isDecidedBout } from '../../lib/evidence'
import { useI18n } from '../../lib/i18n'
import { Coverage } from '../Evidence'
import { ClipTile, orientedClipScore } from './MatchupBouts'
import type { OpenMatchupClip } from './MatchupClipDialog'

interface Candidate {
  ref: MatchupReference
  fallback: string
}

export default function ReferenceCards({ d, onVideo, id }: { d: MatchupResponse; onVideo: OpenMatchupClip; id: string }) {
  const { t } = useI18n()
  const [limit, setLimit] = useState(3)
  const directById = useMemo(() => new Map(d.direct.bouts.map(bout => [bout.bout_id, bout])), [d.direct.bouts])
  const directClips = useMemo(() => clipsByBout(d.direct.clips), [d.direct.clips])
  const selection = useMemo(() => {
    const sections = d.external?.reference_bouts?.sections ?? {}
    const fallback = t('Reference selected by estimated similarity.', 'Referencia seleccionada por semejanza estimada.', 'Riferimento selezionato per somiglianza stimata.')
    const reasons: Record<string, string> = {
      direct: t('A direct meeting between these fencers.', 'Un enfrentamiento directo entre estos tiradores.', 'Un incontro diretto tra questi schermidori.'),
      like_a_beat_b: t('A similar profile against your opponent.', 'Un perfil parecido al tuyo frente al rival.', 'Un profilo simile al tuo contro l’avversario.'),
      like_a_beat_type_b: t('A similar profile against the estimated opponent type.', 'Un perfil parecido al tuyo frente al tipo estimado del rival.', 'Un profilo simile al tuo contro il tipo stimato dell’avversario.'),
      a_lost_to_type_b: t('Your fencer against the estimated opponent type. A contrast, not a recipe.', 'Tu tirador frente al tipo estimado del rival. Un contraste, no una receta.', 'Il tuo schermidore contro il tipo stimato dell’avversario. Un confronto, non una ricetta.'),
    }
    const rows: Candidate[] = Array.isArray(d.references) ? d.references.map(ref => ({ ref, fallback })) : Object.entries(sections).flatMap(([key, refs]) => Array.isArray(refs) ? refs.map(ref => ({ ref, fallback: reasons[key] || fallback })) : [])
    const unique = new Map<string, Candidate>()
    let missingIds = 0
    let duplicates = 0
    for (const row of rows) {
      if (!row.ref.bout_id) { missingIds++; continue }
      if (unique.has(row.ref.bout_id)) { duplicates++; continue }
      unique.set(row.ref.bout_id, row)
    }
    const priority = ({ ref }: Candidate) => {
      const direct = directById.get(ref.bout_id)
      return direct && isDecidedBout(direct, d.a, d.b) ? 0 : (direct ? direct.complete : ref.complete) === true ? 1 : 2
    }
    return { candidates: Array.from(unique.values()).sort((a, b) => priority(a) - priority(b)), missingIds, duplicates }
  }, [d.references, d.external?.reference_bouts?.sections, directById, d.a, d.b, t])
  const shown = selection.candidates.slice(0, limit)

  return <section id={id} className="matchup-section arena-section" aria-labelledby={`${id}-heading`} tabIndex={-1}>
    <header className="matchup-section-heading"><div><p className="arena-kicker matchup-kicker">{t('03 / Study material', '03 / Material de estudio', '03 / Materiale di studio')}</p><h2 id={`${id}-heading`}>{t('References worth reviewing', 'Referencias para revisar', 'Riferimenti da esaminare')}</h2></div><span className="matchup-badge"><Users className="matchup-icon" aria-hidden="true" />{t('Selected cases', 'Casos seleccionados', 'Casi selezionati')}</span></header>
    <p className="matchup-small">{t('Complete direct records first. This selection is not representative and may favor selected outcomes. Similarity does not establish effectiveness or predict your next bout.', 'Primero los registros directos completos. Esta selección no es representativa y puede favorecer ciertos resultados. La semejanza no demuestra eficacia ni predice tu próximo asalto.', 'Prima le registrazioni dirette complete. Questa selezione non è rappresentativa e può favorire determinati risultati. La somiglianza non dimostra efficacia né prevede il prossimo assalto.')}</p>
    <p className="matchup-small matchup-list-caption" role="status">{countLabel(shown.length)} / {countLabel(selection.candidates.length)} {t('unique references with a bout ID shown', 'referencias únicas con ID de asalto visibles', 'riferimenti unici con ID di assalto visibili')}{selection.duplicates > 0 ? ` · ${countLabel(selection.duplicates)} ${t('repeated bout IDs displayed once', 'IDs de asalto repetidos mostrados una sola vez', 'ID di assalto ripetuti mostrati una sola volta')}` : ''}</p>
    {shown.length > 0 ? <ul className="matchup-reference-grid">{shown.map(candidate => <li key={candidate.ref.bout_id}><ReferenceCard candidate={candidate} direct={directById.get(candidate.ref.bout_id)} archivedClips={directClips.get(candidate.ref.bout_id) ?? []} a={d.a} b={d.b} onVideo={onVideo} /></li>)}</ul> : <div className="matchup-empty"><Users className="matchup-empty-icon" aria-hidden="true" /><h3>{t('No structured references supplied', 'No se proporcionaron referencias estructuradas', 'Nessun riferimento strutturato fornito')}</h3><p className="matchup-small">{t('There is no reference with a bout ID to show in this response. Review the available direct records without assuming a similar profile would repeat an outcome.', 'Esta respuesta no contiene referencias con ID de asalto para mostrar. Revisa los registros directos disponibles sin asumir que un perfil semejante repetiría un resultado.', 'Questa risposta non contiene riferimenti con ID di assalto da mostrare. Esamina le registrazioni dirette disponibili senza presumere che un profilo simile ripeta un risultato.')}</p></div>}
    {selection.candidates.length > 3 && <button type="button" className="matchup-button matchup-more" aria-disabled={shown.length >= selection.candidates.length} onClick={() => { if (shown.length < selection.candidates.length) setLimit(value => value + 3) }}>{shown.length < selection.candidates.length ? t('Show more references', 'Ver más referencias', 'Mostra altri riferimenti') : t('All references with a bout ID shown', 'Todas las referencias con ID de asalto visibles', 'Tutti i riferimenti con ID di assalto sono visibili')}{shown.length < selection.candidates.length && <ChevronDown className="matchup-icon" aria-hidden="true" />}</button>}
    {selection.missingIds > 0 && <p className="matchup-notice"><Info className="matchup-icon" aria-hidden="true" /><span>{countLabel(selection.missingIds)} {t('reference entries have no bout ID and are not attached to a bout or clip.', 'entradas de referencia no tienen ID de asalto y no se vinculan a un asalto ni a un clip.', 'voci di riferimento non hanno un ID di assalto e non vengono collegate a un assalto o a un clip.')}</span></p>}
  </section>
}

function ReferenceCard({ candidate, direct, archivedClips, a, b, onVideo }: { candidate: Candidate; direct?: DirectBout; archivedClips: DirectClip[]; a: string; b: string; onVideo: OpenMatchupClip }) {
  const { t } = useI18n()
  const [limit, setLimit] = useState(2)
  const ref = candidate.ref
  const nameA = ref.a || ref.x || ref.left || t('Fencer not supplied', 'Tirador no informado', 'Schermidore non indicato')
  const nameB = ref.b || ref.y || ref.right || t('Opponent not supplied', 'Rival no informado', 'Avversario non indicato')
  const title = `${nameA} · ${nameB}`
  const complete = direct ? direct.complete : ref.complete
  const embedded = ref.clips ?? []
  const unlinked = embedded.filter(clip => clip.bout_id !== ref.bout_id).length
  const exact = useMemo(() => {
    const clips: (DirectClip | ReferenceClip)[] = [...archivedClips.filter(clip => clip.bout_id === ref.bout_id), ...(ref.clips ?? []).filter(clip => clip.bout_id === ref.bout_id)]
    const unique = new Map<string, DirectClip | ReferenceClip>()
    clips.forEach((clip, index) => {
      const url = clip.video_url ?? ('url' in clip ? clip.url : null)
      const key = clip.clip_id ? `id:${clip.clip_id}` : url ? `url:${url}` : `missing:${index}`
      if (!unique.has(key)) unique.set(key, clip)
    })
    return Array.from(unique.entries())
  }, [archivedClips, ref.clips, ref.bout_id])
  return <article className="matchup-reference-card">
    <div className="matchup-reference-top"><span className={`matchup-badge ${direct ? 'matchup-badge-decided' : ''}`}>{direct ? t('Direct record', 'Registro directo', 'Registrazione diretta') : t('Indirect reference', 'Referencia indirecta', 'Riferimento indiretto')}</span><span className="matchup-small">{formatLabel(declaredBoutFormat(direct ?? ref))}</span></div>
    <h3 className="matchup-reference-pair"><span>{nameA}</span><span className="matchup-reference-vs">{t('versus', 'contra', 'contro')}</span><span>{nameB}</span></h3>
    <p className="matchup-small">{ref.date ? dateLabel(ref.date) : ref.year ?? t('Date not supplied', 'Fecha no informada', 'Data non indicata')} · {ref.tournament_name || ref.tournament?.name || ref.tournament_id || ref.tournament?.id || t('Tournament not supplied', 'Torneo no informado', 'Torneo non indicato')}</p>
    <p className="matchup-reference-status">{complete === true ? t('Complete record', 'Registro completo', 'Registrazione completa') : complete === false ? t('Partial record · not a final result', 'Registro parcial · no es resultado final', 'Registrazione parziale · non è un risultato finale') : t('Completion not verified', 'Cierre no verificado', 'Completezza non verificata')}</p>
    {ref.reason ? <details className="matchup-disclosure"><summary><Info className="matchup-icon" aria-hidden="true" /><span>{t('Selection note · original source', 'Nota de selección · fuente original', 'Nota di selezione · fonte originale')}</span></summary><p className="matchup-source-notes">{ref.reason}</p></details> : <p className="matchup-small matchup-reference-reason">{candidate.fallback}</p>}
    {ref.evidence && <Coverage evidence={ref.evidence} />}
    <div className="matchup-reference-media"><div className="matchup-inline-heading"><h4>{t('Linked review clips', 'Clips vinculados para revisar', 'Clip collegati da esaminare')}</h4><span className="matchup-small">{countLabel(Math.min(limit, exact.length))} / {countLabel(exact.length)}</span></div>
      {exact.length > 0 ? <><ul className="matchup-reference-clips">{exact.slice(0, limit).map(([key, clip], index) => {
        const url = clip.video_url ?? ('url' in clip ? clip.url : null)
        const directScore = 'left' in clip ? orientedClipScore(clip, a, b) : null
        const sourceScore = 'score' in clip ? clip.score : null
        const score = 'left' in clip ? directScore ? `A–B ${directScore}` : t('Score orientation unknown', 'Marcador sin orientación', 'Orientamento del punteggio sconosciuto') : sourceScore ? `${t('Source score', 'Marcador de la fuente', 'Punteggio della fonte')}: ${sourceScore}` : undefined
        const caption = 'left' in clip ? clip.scorer ? `${t('Reported scorer', 'Autor informado', 'Autore indicato')}: ${clip.scorer}` : t('Unknown scorer', 'Autor desconocido', 'Autore sconosciuto') : sourceScore ? t('Source orientation not supplied; not an A–B score.', 'Orientación de la fuente no informada; no es un marcador A–B.', 'Orientamento della fonte non indicato; non è un punteggio A–B.') : undefined
        return <li key={key}><ClipTile url={url} id={clip.clip_id || undefined} boutId={ref.bout_id} title={[title, score, caption].filter(Boolean).join(' · ')} score={score} caption={caption} index={index} onClip={onVideo} /></li>
      })}</ul>{exact.length > 2 && <button type="button" className="matchup-text-link matchup-more" aria-disabled={limit >= exact.length} onClick={() => { if (limit < exact.length) setLimit(value => value + 4) }}>{limit < exact.length ? t('Show more exact-bout clips', 'Ver más clips del asalto exacto', 'Mostra altri clip dell’assalto esatto') : t('All exact-bout clips shown', 'Todos los clips del asalto exacto visibles', 'Tutti i clip dell’assalto esatto sono visibili')}{limit < exact.length && <ChevronDown className="matchup-icon" aria-hidden="true" />}</button>}</> : <p className="matchup-small">{t('No clip has an explicit link to this exact bout ID. Nothing is substituted from another record.', 'Ningún clip tiene un vínculo explícito a este ID de asalto exacto. No se sustituye por material de otro registro.', 'Nessun clip ha un collegamento esplicito a questo esatto ID di assalto. Non si usa materiale di un’altra registrazione in sostituzione.')}</p>}
      {unlinked > 0 && <p className="matchup-small matchup-scope-note">{countLabel(unlinked)} {t('embedded clips omitted: missing or different bout ID.', 'clips incluidos omitidos: ID de asalto ausente o distinto.', 'clip incorporati omessi: ID di assalto assente o diverso.')}</p>}
    </div>
    <details className="matchup-disclosure matchup-reference-id"><summary><Link2 className="matchup-icon" aria-hidden="true" /><span>{t('Exact reference ID', 'ID exacto de la referencia', 'ID esatto del riferimento')}</span></summary><p className="matchup-source-notes matchup-raw">{ref.bout_id}</p></details>
  </article>
}
