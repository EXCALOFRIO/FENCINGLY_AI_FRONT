import { Info } from 'lucide-react'
import type { Evidence, RankingContext, RankingSnapshot } from '../lib/api'
import { countLabel, countValue, dateLabel, formatLabel, rankingSnapshot, safeLink } from '../lib/evidence'
import { useI18n } from '../lib/i18n'

export function Coverage({ evidence, clips, processed }: { evidence?: Evidence | null; clips?: number | null; processed?: number | null }) {
  const { t } = useI18n()
  const nClips = countValue(evidence?.n_clips ?? clips)
  const nProcessed = countValue(evidence?.n_processed ?? processed)
  const formats = Object.entries(evidence?.format_counts ?? {}).filter(([, n]) => countValue(n) != null)
  const warnings = evidence?.warnings ?? []
  return <details className="source-details" aria-label={t('Data coverage', 'Cobertura de los datos')}>
    <summary><Info aria-hidden="true" className="h-4 w-4 shrink-0" strokeWidth={1.75} /><span>{t('Archive coverage', 'Cobertura del archivo')}</span><span className="ml-auto text-xs font-normal muted">{nClips != null ? `${countLabel(nClips)} clips` : t('Retrospective sample', 'Muestra retrospectiva')}</span></summary>
    <div className="space-y-2 px-4 pb-4 text-xs leading-relaxed muted"><p>{t('This only describes the available material, not a whole career or a future bout.', 'Describe sólo el material disponible, no toda la carrera ni un próximo asalto.')}</p><p>{nClips != null ? `${countLabel(nClips)} ${t('registered clips', 'clips registrados')}. ` : `${t('Coverage not supplied.', 'Cobertura no informada.')} `}{nProcessed != null ? `${countLabel(nProcessed)} ${t('processed', 'procesados')}.` : ''}</p>{formats.length > 0 && <ul className="flex flex-wrap gap-x-4 gap-y-1">{formats.map(([format, n]) => <li key={format}>{formatLabel(format)}: {countLabel(n)}</li>)}</ul>}{(evidence?.scope_note || warnings.length > 0) && <div><p className="font-medium">{t('Original source notes', 'Notas originales de la fuente')}</p>{evidence?.scope_note && <p className="mt-1">{evidence.scope_note}</p>}{warnings.length > 0 && <ul className="mt-1 list-disc space-y-1 pl-4">{warnings.map((warning, i) => <li key={i}>{warning}</li>)}</ul>}</div>}</div>
  </details>
}

export function RankingLine({ context, legacyRank, name }: { context?: RankingContext | RankingSnapshot | null; legacyRank?: number | null; name?: string }) {
  const { t, term } = useI18n()
  const snapshot = rankingSnapshot(context)
  const rank = countValue(context ? snapshot?.rank : legacyRank)
  const source = safeLink(snapshot?.source_url)
  const meta = [snapshot?.weapon, snapshot?.gender, snapshot?.category].filter((value): value is string => !!value).map(term).join(' · ')
  return <div className="text-xs leading-relaxed text-zinc-600 dark:text-zinc-300">
    <p>{name && <span className="font-medium">{name} · </span>}{rank && rank > 0 ? <><span className="font-medium text-zinc-800 dark:text-zinc-100">{t('Ranking', 'Ranking')} #{rank}</span> · {snapshot?.as_of_date ? `${t('as of', 'a fecha')} ${dateLabel(snapshot.as_of_date)}` : t('date not supplied', 'fecha no informada')}</> : t('Ranking unavailable', 'Ranking no disponible')}{snapshot?.season ? ` · ${t('season', 'temporada')} ${snapshot.season}` : ''}</p>
    {rank || meta ? <p className="muted">{meta && `${meta} · `}{source ? <a href={source} target="_blank" rel="noreferrer" className="inline-flex min-h-11 items-center rounded-sm underline decoration-zinc-400 underline-offset-2">{t('Ranking source', 'Fuente del ranking')}</a> : t('Source not supplied', 'Fuente no informada')}{snapshot?.fetched_at ? ` · ${t('retrieved', 'consultado')} ${dateLabel(snapshot.fetched_at)}` : ''}</p> : null}
  </div>
}
