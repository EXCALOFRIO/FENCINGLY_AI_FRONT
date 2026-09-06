import type { LocalizedText } from './i18n'

export type TextValue = LocalizedText | string
export interface AnalysisWarning { code: string; message: TextValue }
export type ScopeKey = 'weapon' | 'gender' | 'bout_format' | 'statistics_scope'
export type SpecificFilterKey = 'tournament_id' | 'opponent' | 'bout_id'
export type AnalysisFilters = Partial<Record<ScopeKey | SpecificFilterKey, string | null>>
export const SCOPE_KEYS: ScopeKey[] = ['weapon', 'gender', 'bout_format', 'statistics_scope']
export const SPECIFIC_FILTER_KEYS: SpecificFilterKey[] = ['tournament_id', 'opponent', 'bout_id']
export interface ReferenceHeight { name: string; height_m: number | null; source_kind: string; independently_verified_here: boolean; used_to_validate_own_estimate?: boolean; presentation?: string; role?: string }
export interface MetricDispersion { kind?: string; n?: number | null; median?: number | null; mad?: number | null; log_mad?: number | null; p25?: number | null; p75?: number | null }
export interface ScaleProvenance { sources?: Record<string, number>; clips?: number | null; clips_height_free?: number | null; height_free?: boolean; status?: string; meaning?: string }
export interface ReferenceComparison { status: string; reference_id?: string; reference_name?: string; reference_value?: number | null; reference_source_kind?: string | null; signed_deviation?: number | null; absolute_error?: number | null; ratio?: number | null; interpretation?: string; unit?: string; n?: number | null; coverage?: number | null }
export interface StatureEstimate {
  schema: 'fencingly.stature.v1'
  key?: string
  value: number | null
  unit: string
  n: number | null
  denominator?: number | null
  coverage?: number | null
  status?: string
  source?: string | null
  value_kind?: string | null
  reason?: string | null
  reference_ids?: string[]
  uncertainty?: { kind?: string; between_clip_log_mad?: number | null; bounds?: (number | null)[] | null; assumption_sensitivity?: { combined_factor?: number[]; bounds?: (number | null)[] | null; terms?: Record<string, { assumption?: string; range?: number[]; factor?: number[] }> } }
  clip_coverage?: { clips?: number | null; clips_height_free?: number | null; fraction_height_free?: number | null; denominator?: number | null; scale_sources?: string[]; clips_implausible?: number | null }
  circular_check?: { value?: number | null; n?: number | null; meaning?: string; note?: string; reference_comparison?: ReferenceComparison | null }
  leg_length_m?: { value: number | null; unit: string; n: number; denominator: number; coverage?: number; status?: string; uncertainty?: Record<string, unknown> }
  torso_length_m?: { value: number | null; unit: string; n: number; denominator: number; coverage?: number; status?: string; uncertainty?: Record<string, unknown> }
  label?: TextValue
  definition?: TextValue
  method?: TextValue
  reference?: ReferenceHeight | null
  reference_comparison?: ReferenceComparison | null
}
export interface AnchorSemantics { kind?: string; description?: TextValue; physical_contact_time_known?: boolean; physical_contact_time_s?: number | null; apparatus_delay_s?: number | null; overlay_delay_s?: number | null; delay_correction_applied?: boolean; constant_offset_applied_s?: number | null }
export interface Provenance {
  kind?: string
  source_version?: string | number | null
  generated_at?: string | null
  source_url?: string | null
  method?: TextValue | null
  time_range?: TextValue | null
  anchor_semantics?: AnchorSemantics
  reference_height?: ReferenceHeight
  [key: string]: unknown
}
export interface MeasurementContext {
  label: TextValue
  unit: string
  definition?: TextValue | null
  status?: string
  value_kind?: string | null
  source?: string | null
  method?: TextValue | null
  uncertainty?: TextValue | null
  reason?: TextValue | null
  time_range?: TextValue | null
  n?: number | null
  sample_label?: TextValue | null
  primary?: boolean
  scale_dependency?: string
  dispersion?: MetricDispersion | null
  scale_provenance?: ScaleProvenance | null
}
export type MeasurementInterval = [number | null, number | null] | { low?: number | null; high?: number | null; lower?: number | null; upper?: number | null }
export interface AnalysisMetric extends MeasurementContext {
  key: string
  value: number | null
  reference_value?: number | null
  percentile?: number | null
  reference_n?: number | null
  reference_label?: TextValue | null
  interval?: MeasurementInterval | null
  interval_kind?: string | null
  clip_ids?: string[]
}
export interface ActionCount {
  key: string
  label: TextValue
  for_count: number | null
  against_count: number | null
  unknown_count: number | null
  n: number | null
  definition?: TextValue | null
  method?: TextValue | null
  status?: string
}
export interface AnalysisBout {
  id: string
  opponent: string
  tournament_id: string
  tournament_name?: string | null
  year: number | null
  date?: string | null
  category?: string | null
  gender?: string | null
  weapon?: string | null
  format: string | null
  complete: boolean | null
  outcome_known: boolean
  result: string | null
  start_for: number | null
  start_against: number | null
  end_for: number | null
  end_against: number | null
  clip_count: number | null
  processed_count: number | null
}
export interface AnalysisScope {
  scope: Record<ScopeKey, string>
  selection_filters: Record<ScopeKey, string>
  registered_clips?: number | null
  processed_clips?: number | null
  available_metric_count: number
  selectable: boolean
  selection_reason?: TextValue | null
  metric_groups?: ProfileAnalysis['metric_groups']
  outcomes?: ProfileAnalysis['outcomes']
  stature?: StatureEstimate | null
}
export interface ProfileAnalysis {
  schema: 'fencingly.analysis.v1'
  name: string
  filters?: AnalysisFilters
  by_scope?: AnalysisScope[]
  filter_options?: Partial<Record<SpecificFilterKey, string[]>>
  metric_scope?: Partial<Record<ScopeKey, string>> | null
  stature?: StatureEstimate | null
  reference_height?: ReferenceHeight
  coverage: { registered_clips: number | null; processed_clips: number | null; bout_groups: number | null; complete_bouts: number | null }
  metric_groups: { id: string; label: TextValue; metrics: AnalysisMetric[] }[]
  actions: ActionCount[]
  bouts: AnalysisBout[]
  outcomes: { known: number | null; unknown: number | null; won: number | null; lost: number | null; touches_for: number | null; touches_against: number | null }
  warnings?: AnalysisWarning[]
  provenance?: Provenance
  time_range?: TextValue | null
}
export interface MotionPoint { t: number; value: number | null; observed: boolean; supported: boolean; segment: number | string; break_before?: boolean }
export interface MotionSeries extends MeasurementContext { key: string; points: MotionPoint[] }
export type Keypoint = [number | null, number | null, number | null]
export interface PoseFrame {
  t: number
  left: Keypoint[]
  right: Keypoint[]
  observed: [boolean, boolean]
  supported: [boolean, boolean]
  joint_observed?: boolean[][]
  joint_supported?: boolean[][]
  camera_segment?: number | string
  frame_index?: number
  segment: number | string
}
export interface PoseData { space: string; width: number; height: number; links: [number, number][]; frames: PoseFrame[]; keypoints?: string[]; confidence_min?: number | null; status?: string; reason?: TextValue | null }
export interface MotionData {
  schema: 'fencingly.motion.v1'
  clip_id: string
  video_url: string | null
  time_unit: string
  time_origin: string
  time_origin_label?: TextValue
  reference_height?: ReferenceHeight
  fps: number | null
  source_fps?: number | null
  video_time_offset_s?: number | null
  series: MotionSeries[]
  pose: PoseData | null
  events: { key: string; side: string; start: number; end: number; label: TextValue; status: string; definition?: TextValue | null }[]
  warnings?: AnalysisWarning[]
  provenance?: Provenance
}
export interface ScorePoint { index: number; for: number | null; against: number | null; known: boolean; kind: string; clip_id: string | null }
export interface BoutClip { clip_id: string; index: number; video_url: string | null; touch: string | null; processed: boolean }
export interface BoutSeries extends MeasurementContext { key: string; points: { index: number; value: number | null; clip_id: string; n: number | null }[] }
export interface BoutAnalysis {
  schema: 'fencingly.bout.v1'
  bout_id: string
  fencer: string
  opponent: string
  format: string | null
  complete: boolean | null
  outcome_known: boolean
  video_coverage: string
  axis: string
  score_points: ScorePoint[]
  clips: BoutClip[]
  series: BoutSeries[]
  warnings?: AnalysisWarning[]
  provenance?: Provenance
}
export const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value)
export const nonnegative = (value: unknown): value is number => finite(value) && value >= 0
export const count = (value: unknown): value is number => nonnegative(value) && Number.isInteger(value)
export const zeroBasedDomain = ([minimum, maximum]: [number, number]): [number, number] => [Math.min(0, minimum), Math.max(0, maximum)]
export function intervalBounds(interval?: MeasurementInterval | null): [number, number] | null {
  if (!interval) return null
  const low = Array.isArray(interval) ? interval[0] : interval.low ?? interval.lower
  const high = Array.isArray(interval) ? interval[1] : interval.high ?? interval.upper
  return finite(low) && finite(high) && low <= high ? [low, high] : null
}
export const scopeIdentity = (filters: AnalysisFilters) => JSON.stringify(SCOPE_KEYS.map(key => filters[key] ?? null))
export const validScope = (scope: AnalysisScope) => !!scope && !!scope.selection_filters && SCOPE_KEYS.every(key => typeof scope.selection_filters[key] === 'string')
export const preferredScope = (scopes: AnalysisScope[], choice: string | null) => choice === 'all' ? null : scopes.find(scope => scopeIdentity(scope.selection_filters) === choice) ?? scopes.find(scope => scope.selectable === true && scope.available_metric_count > 0) ?? null
export const scopeFilters = (specific: AnalysisFilters, scope: AnalysisScope): AnalysisFilters => ({ ...Object.fromEntries(SPECIFIC_FILTER_KEYS.filter(key => specific[key] != null && specific[key] !== '').map(key => [key, specific[key]])), ...scope.selection_filters })
export const filtersMatch = (data: ProfileAnalysis, requested: AnalysisFilters) => Object.entries(requested).every(([key, value]) => value == null || value === '' || data.filters?.[key as keyof AnalysisFilters] === value)
export function validProfile(data: ProfileAnalysis | null, name: string): data is ProfileAnalysis {
  return !!data && data.schema === 'fencingly.analysis.v1' && data.name === name && !!data.coverage && !!data.outcomes && Array.isArray(data.metric_groups) && data.metric_groups.every(group => !!group && typeof group.id === 'string' && Array.isArray(group.metrics) && group.metrics.every(metric => !!metric && typeof metric.key === 'string')) && Array.isArray(data.actions) && data.actions.every(action => !!action && typeof action.key === 'string') && Array.isArray(data.bouts) && data.bouts.every(bout => !!bout && typeof bout.id === 'string' && typeof bout.opponent === 'string')
}
export function validMotion(data: MotionData | null, clipId: string): data is MotionData {
  return !!data && data.schema === 'fencingly.motion.v1' && data.clip_id === clipId && data.time_unit === 's' && Array.isArray(data.series) && data.series.every(series => !!series && typeof series.key === 'string' && Array.isArray(series.points) && series.points.every(point => !!point && finite(point.t))) && Array.isArray(data.events) && data.events.every(event => !!event) && (!data.pose || Array.isArray(data.pose.frames) && data.pose.frames.every(frame => !!frame && finite(frame.t) && Array.isArray(frame.left) && Array.isArray(frame.right) && Array.isArray(frame.supported) && Array.isArray(frame.observed)) && Array.isArray(data.pose.links) && data.pose.links.every(link => Array.isArray(link) && link.length === 2))
}
export function validBout(data: BoutAnalysis | null, boutId: string, fencer: string): data is BoutAnalysis {
  return !!data && data.schema === 'fencingly.bout.v1' && data.bout_id === boutId && data.fencer === fencer && data.axis === 'observed_event_index' && Array.isArray(data.score_points) && data.score_points.every(point => !!point && count(point.index)) && Array.isArray(data.clips) && data.clips.every(clip => !!clip && typeof clip.clip_id === 'string') && Array.isArray(data.series) && data.series.every(series => !!series && typeof series.key === 'string' && Array.isArray(series.points) && series.points.every(point => !!point && count(point.index)))
}
export function motionRuns(points: MotionPoint[], fps: number | null): { points: MotionPoint[]; interpolated: boolean }[] {
  const runs: { points: MotionPoint[]; interpolated: boolean }[] = []
  const maxGap = finite(fps) && fps > 0 ? Math.min(0.15, 2.5 / fps) : 0.1
  let previous: MotionPoint | null = null
  let current: (typeof runs)[number] | null = null
  for (const point of [...points].filter(point => finite(point.t)).sort((a, b) => a.t - b.t)) {
    if (point.supported !== true || !finite(point.value)) { previous = null; current = null; continue }
    const continuous = previous && point.break_before !== true && point.segment === previous.segment && point.t > previous.t && point.t - previous.t <= maxGap
    const interpolated = point.observed !== true || (continuous && previous!.observed !== true) || false
    if (!continuous || !current) { current = { points: [point], interpolated }; runs.push(current) }
    else if (current.interpolated !== interpolated) { current = { points: [previous!, point], interpolated }; runs.push(current) }
    else current.points.push(point)
    previous = point
  }
  return runs
}
export function poseAt(frames: PoseFrame[], time: number, fps: number | null): PoseFrame | null {
  if (!frames.length || !finite(time)) return null
  let low = 0
  let high = frames.length - 1
  while (low < high) { const mid = Math.floor((low + high) / 2); if (frames[mid].t < time) low = mid + 1; else high = mid }
  const candidate = low > 0 && Math.abs(frames[low - 1].t - time) < Math.abs(frames[low].t - time) ? frames[low - 1] : frames[low]
  const tolerance = finite(fps) && fps > 0 ? Math.min(0.1, 0.5 / fps + 0.001) : 0.025
  return finite(candidate.t) && Math.abs(candidate.t - time) <= tolerance ? candidate : null
}
export function imagePoint(point: Keypoint | undefined, space: string, width: number, height: number): [number, number] | null {
  if (!point || !finite(point[0]) || !finite(point[1]) || !finite(point[2]) || point[2] <= 0 || !finite(width) || !finite(height) || width <= 0 || height <= 0) return null
  if (space === 'image_normalized') return [point[0] * width, point[1] * height]
  if (space === 'image_pixels' || space === 'image_pixel' || space === 'pixels') return [point[0], point[1]]
  return null
}
export const armJointIndices = (pose: PoseData | null) => new Set((pose?.keypoints ?? []).flatMap((name, index) => /shoulder|elbow|wrist/i.test(name) ? [index] : []))
export function poseJointPoint(pose: PoseData, frame: PoseFrame | null, side: 0 | 1, joint: number): [number, number] | null {
  if (!frame || frame.supported?.[side] !== true || (frame.joint_supported && frame.joint_supported[side]?.[joint] !== true)) return null
  const point = (side === 0 ? frame.left : frame.right)?.[joint]
  if (point && finite(pose.confidence_min) && (!finite(point[2]) || point[2] < pose.confidence_min)) return null
  return imagePoint(point, pose.space, pose.width, pose.height)
}
export const poseJointObserved = (frame: PoseFrame | null, side: 0 | 1, joint: number) => frame?.joint_observed ? frame.joint_observed[side]?.[joint] === true : frame?.observed?.[side] === true
export function armCrop(pose: PoseData | null, side: 0 | 1): [number, number, number, number] | null {
  if (!pose || !finite(pose.width) || !finite(pose.height) || pose.width <= 0 || pose.height <= 0) return null
  const joints = armJointIndices(pose)
  const links = pose.links.filter(([a, b]) => joints.has(a) && joints.has(b))
  const points: [number, number][] = []
  for (const frame of pose.frames) for (const [a, b] of links) {
    const from = poseJointPoint(pose, frame, side, a)
    const to = poseJointPoint(pose, frame, side, b)
    if (from && to) points.push(from, to)
  }
  if (!points.length) return null
  const padding = Math.min(pose.width, pose.height) * .1
  const x = Math.max(0, Math.min(...points.map(point => point[0])) - padding)
  const y = Math.max(0, Math.min(...points.map(point => point[1])) - padding)
  const right = Math.min(pose.width, Math.max(...points.map(point => point[0])) + padding)
  const bottom = Math.min(pose.height, Math.max(...points.map(point => point[1])) + padding)
  return right > x && bottom > y ? [x, y, right - x, bottom - y] : null
}
export function scoreRuns(points: ScorePoint[]): ScorePoint[][] {
  const runs: ScorePoint[][] = []
  let previous: ScorePoint | null = null
  for (const point of [...points].filter(point => count(point.index)).sort((a, b) => a.index - b.index)) {
    if (point.known !== true || point.kind === 'gap' || !count(point.for) || !count(point.against)) { previous = null; continue }
    if (!previous || point.index !== previous.index + 1) runs.push([point])
    else runs[runs.length - 1].push(point)
    previous = point
  }
  return runs
}
