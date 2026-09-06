import type { Clip, DirectBout, DirectClip, MatchupResponse, OfficialHistoryGroup, RankingContext, RankingSnapshot } from './api'
import { dateTimeLabel, localeTag, tr } from './i18n'

export const countValue = (value: unknown): number | null => typeof value === 'number' && Number.isFinite(value) && value >= 0 && Number.isInteger(value) ? value : null
export const countLabel = (value: unknown) => countValue(value)?.toLocaleString(localeTag()) ?? tr('n/a', 'n/d')
export const scoreLabel = (a: unknown, b: unknown) => `${countLabel(a)}–${countLabel(b)}`
export const yearRange = (from: number | null | undefined, to: number | null | undefined) => from && to ? (from === to ? String(from) : `${from}–${to}`) : from || to ? String(from || to) : tr('period not supplied', 'periodo no informado')
export const dateLabel = (value?: string | null) => {
  if (!value) return tr('Date not supplied', 'Fecha no informada')
  const match = /^(\d{4})-(\d{2})-(\d{2})/.exec(value)
  if (!match) return value
  const date = `${match[1]}-${match[2]}-${match[3]}`
  const formatted = dateTimeLabel(date, { day: '2-digit', month: 'short', year: 'numeric', timeZone: 'UTC' })
  return formatted === date ? value : formatted
}
export const formatLabel = (value?: string | null) => {
  const individual = tr('Individual · 15 touches', 'Individual · 15 tocados')
  const pool = tr('Pool · 5 touches', 'Poule · 5 tocados')
  const team = tr('Team · 45 touches', 'Equipos · 45 tocados')
  const relay = tr('Team relay', 'Relevo de equipos')
  const partial = tr('Unknown format · partial', 'Formato desconocido · parcial')
  const unknown = tr('Unknown format', 'Formato desconocido')
  const labels: Record<string, string> = { a15: individual, individual_15: individual, individual15: individual, a5: pool, individual_5: pool, poule: pool, pool, team: tr('Team', 'Equipos'), team45: team, team_45: team, a45: team, relay, team_relay: relay, relevo: relay, team_match: tr('Team aggregate', 'Acumulado de equipos', 'Totale della squadra'), individual: tr('Individual', 'Individual', 'Individuale'), cumulative_unknown: tr('Cumulative score · scope unknown', 'Marcador acumulado · ámbito desconocido', 'Punteggio cumulativo · ambito sconosciuto'), unknown, unknown_partial: partial, partial }
  const label = value ? labels[value.toLowerCase()] : null
  return typeof label === 'string' ? label : value || unknown
}
export const safeLink = (value?: string | null) => value && (/^https?:\/\//i.test(value) || /^\/(?!\/)/.test(value)) ? value : null
export const isLocalVideo = (value?: string | null) => !!value && (/^\/(media|files)\//.test(value) || value.startsWith('blob:'))
export const clipOutcome = (clip: Pick<Clip, 'won'> & Partial<Pick<Clip, 'touch'>>): 'win' | 'lose' | 'unknown' => {
  if ('touch' in clip && !['left', 'right', 'L', 'R'].includes(clip.touch ?? '')) return 'unknown'
  return clip.won === true ? 'win' : clip.won === false ? 'lose' : 'unknown'
}
export const clipAction = (clip: Clip) => (clipOutcome(clip) === 'win' ? clip.v2_label_scorer : clipOutcome(clip) === 'lose' ? clip.v2_label_loser : null) || clip.action_type || (clip.cluster_name ? clip.cluster_name.split(' · ')[0].replace(/^C\d+:\s*/, '') : null)
export const outcomeLabel = (clip: Pick<Clip, 'won'> & Partial<Pick<Clip, 'touch'>>) => clipOutcome(clip) === 'win' ? tr('For', 'A favor') : clipOutcome(clip) === 'lose' ? tr('Against', 'En contra') : tr('Unknown outcome', 'Resultado desconocido')

export function rankingSnapshot(context?: RankingContext | RankingSnapshot | null): RankingSnapshot | null {
  if (!context) return null
  if ('available' in context && context.available === false) return null
  if ('current' in context) return context.current ?? null
  return 'rank' in context ? context as RankingSnapshot : null
}

export function comparableRankings(a?: RankingSnapshot | null, b?: RankingSnapshot | null) {
  if (!a || !b || !countValue(a.rank) || !countValue(b.rank)) return false
  const aliases: Record<string, Record<string, string>> = {
    weapon: { f: 'foil', e: 'epee', s: 'sabre', florete: 'foil', espada: 'epee', sable: 'sabre' },
    gender: { f: 'female', femenino: 'female', m: 'male', masculino: 'male' },
    category: { s: 'senior', j: 'junior', 'sénior': 'senior', 'júnior': 'junior' },
  }
  const norm = (key: string, value?: string | null) => { const v = value?.trim().toLowerCase(); return v ? aliases[key][v] ?? v : null }
  return (['weapon', 'gender', 'category'] as const).every(key => !!norm(key, a[key]) && norm(key, a[key]) === norm(key, b[key]))
}

export const declaredBoutFormat = (record: { bout_format?: string | null; format?: string | null }) => record.bout_format !== undefined ? record.bout_format : record.format
export const isTeamFormat = (value?: string | null) => ['team', 'team45', 'team_45', 'a45', 'relay', 'team_relay', 'relevo'].includes(value?.toLowerCase() ?? '')
export const officialFormatLabel = (value?: string | null) => value === 'I' ? tr('Individual', 'Individual', 'Individuale') : value === 'T' ? tr('Team', 'Equipos') : tr('Format not published', 'Formato no publicado')
export const officialGroupLabel = (group: Pick<OfficialHistoryGroup, 'category' | 'weapon' | 'gender'>) => {
  const category: Record<string, string> = { S: tr('Senior', 'Sénior'), J: tr('Junior', 'Júnior') }
  const weapon: Record<string, string> = { F: tr('Foil', 'Florete'), E: tr('Épée', 'Espada'), S: tr('Sabre', 'Sable') }
  const gender: Record<string, string> = { F: tr('Women', 'Femenino'), M: tr('Men', 'Masculino') }
  return [group.category ? category[group.category] ?? group.category : tr('Category not published', 'Categoría no publicada'), group.weapon ? weapon[group.weapon] ?? group.weapon : tr('Weapon not published', 'Arma no publicada'), group.gender ? gender[group.gender] ?? group.gender : tr('Gender not published', 'Género no publicado')].join(' · ')
}
export const officialScoreLabel = (value: unknown) => countLabel(typeof value === 'string' && /^\d+$/.test(value.trim()) ? Number(value.trim()) : value)
export function officialGroupRecord(group: OfficialHistoryGroup) {
  const samples = countValue(group.sample_count)
  const explicit = countValue(group.explicit_results)
  const unknown = countValue(group.unknown_results)
  const winsA = countValue(group.wins_a)
  const winsB = countValue(group.wins_b)
  const hasBalance = explicit != null && explicit > 0 && winsA != null && winsB != null && winsA + winsB === explicit && (samples == null || explicit <= samples) && (samples == null || unknown == null || explicit + unknown === samples)
  return { samples, explicit, unknown, winsA, winsB, hasBalance }
}

export const isDecidedBout = (bout: DirectBout, a: string, b: string) => bout.complete === true && (bout.winner === a || bout.winner === b) && countValue(bout.score_a) != null && countValue(bout.score_b) != null

export function directRecord(direct: MatchupResponse['direct'], a: string, b: string) {
  const bouts = direct.bouts ?? []
  const decided = bouts.filter(bout => isDecidedBout(bout, a, b))
  const winsA = decided.filter(bout => bout.winner === a).length
  const winsB = decided.filter(bout => bout.winner === b).length
  const declared = countValue(direct.n_decided)
  const useDeclared = declared != null && declared === (countValue(direct.wins_a) ?? -1) + (countValue(direct.wins_b) ?? -1)
  const nDecided = useDeclared ? declared : decided.length
  const total = Math.max(countValue(direct.n_bouts) ?? bouts.length, bouts.length, nDecided)
  const unresolved = Math.max(countValue(direct.n_unresolved) ?? 0, total - nDecided)
  return { nDecided, unresolved, total, winsA: useDeclared ? direct.wins_a : winsA, winsB: useDeclared ? direct.wins_b : winsB, decided }
}

export function clipsByBout(clips: DirectClip[]) {
  const grouped = new Map<string, DirectClip[]>()
  for (const clip of clips) {
    if (!clip.bout_id) continue
    const group = grouped.get(clip.bout_id) ?? []
    if (!group.some(item => item.clip_id === clip.clip_id)) group.push(clip)
    grouped.set(clip.bout_id, group)
  }
  return grouped
}

export function sequenceStates(bout: DirectBout, a: string): ('a' | 'b' | 'unknown')[] {
  const seq = bout.seq ?? ''
  const leftIsA = !bout.sequence_left || bout.sequence_left === a
  return Array.from(seq, (side, i) => {
    const mask = bout.known?.[i]
    const observed = bout.known != null ? mask === true || mask === 1 || mask === '1' : bout.sequence_is_observed === true
    if (!observed || (side !== 'L' && side !== 'R')) return 'unknown'
    return (side === 'L') === leftIsA ? 'a' : 'b'
  })
}
