import type { JudgeResponse, JudgeWeapon } from '../lib/api'
import { inClip, positive } from '../components/review-time.ts'

type Fields = Record<string, unknown>
const record = (value: unknown): value is Fields => !!value && typeof value === 'object' && !Array.isArray(value)
const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value)
const nonnegative = (value: unknown) => finite(value) && value >= 0 ? value : null
const fraction = (value: unknown) => finite(value) && value >= 0 && value <= 1 ? value : null

export function fileIssue(files: ArrayLike<Pick<File, 'name' | 'size'>>) {
  if (files.length !== 1) return 'multiple'
  if (!/\.(mp4|mov|m4v|webm)$/i.test(files[0].name)) return 'format'
  return files[0].size > 0 ? null : 'empty'
}

export function responseIssue(value: unknown, weapon: JudgeWeapon) {
  if (!record(value) || typeof value.ok !== 'boolean') return 'contract'
  if (value.weapon !== weapon) return 'weapon'
  if (!value.ok) return 'analysis'
  if (value.decision !== null && value.decision !== 'izquierda' && value.decision !== 'derecha') return 'contract'
  if (value.diagnostics != null) {
    if (!record(value.diagnostics)) return 'contract'
    if (value.diagnostics.weapon != null && value.diagnostics.weapon !== weapon) return 'weapon'
  }
  if (!('luces' in value) || (value.lights != null && !record(value.lights))) return 'contract'
  return null
}

export function reviewFlags(value: unknown) {
  const data = record(value) ? value : {}
  const diagnostics = record(data.diagnostics) ? data.diagnostics : {}
  const lights = record(data.lights) ? data.lights : {}
  const values = [data.avisos, diagnostics.flags, diagnostics.temporal_flags, lights.quality_flags].flat()
  return [...new Set(values.filter((flag): flag is string => typeof flag === 'string' && !!flag.trim()))]
}

export function failureDetails(value: unknown) {
  if (!record(value)) return null
  const source = record(value.detail) ? value.detail : value
  const details = {
    error: source.error ?? source.detail ?? value.error,
    diagnostics: source.diagnostics ?? value.diagnostics,
    avisos: source.avisos ?? value.avisos,
  }
  return Object.values(details).some(value => value != null) ? details : null
}

const invalidLights = ['invalid_light_count', 'lights_metadata_missing', 'invalid_light_onset', 'lights_count_mismatch']
const unreliableTime = ['temporal_evidence_unreliable', 'temporal_metadata_invalid', 'missing_time_origin', 'missing_touch_time',
  'camera_cuts', 'long_gap', 'unsupported_time_points', 'empty_sample', 'frame_count_mismatch', 'touch_outside_window']
const blockedModel = ['model_tie_or_low_confidence', 'model_rejected', 'model_skipped_no_usable_observations',
  'model_unavailable', 'low_pose_coverage', 'pose_coverage_unknown', 'epee_no_binary_priority']

function signals(res: JudgeResponse, flags: string[]) {
  const count = res.luces === 0 || res.luces === 1 || res.luces === 2 ? res.luces : null
  const raw = res.lights?.touch_lights
  const lamps = record(raw) ? raw : {}
  const left = nonnegative(lamps.red_L)
  const right = nonnegative(lamps.green_R)
  const reported = res.lights?.n_valid_lights
  const outcome = res.diagnostics?.apparatus_outcome
  const expected = count === 0 ? 'no_valid_signal' : count === 2 ? 'double_signal'
    : left != null ? 'left_signal' : 'right_signal'
  const invalid = count == null || (reported !== undefined && reported !== count)
    || (count > 0 && !record(raw)) || (lamps.red_L != null && left == null) || (lamps.green_R != null && right == null)
    || Number(left != null) + Number(right != null) !== count
    || (outcome != null && outcome !== expected) || (count !== 0 && flags.includes('no_valid_lights'))
    || flags.some(flag => invalidLights.includes(flag))
  return { count, left, right, invalid }
}

function sampling(res: JudgeResponse, flags: string[]) {
  const event = nonnegative(res.t_touch_s)
  const anchorMismatch = res.lights?.t_touch_s != null && res.lights.t_touch_s !== event
  const rate = res.window?.fps ?? res.lights?.fps
  const mismatch = res.lights?.fps != null && res.lights.fps !== rate
  // La cadencia del contenedor puede ser aproximada. attention.fps corresponde a otra escala.
  const fps = positive(rate) && !mismatch ? rate : null
  const unreliable = event == null || anchorMismatch || mismatch || flags.some(flag => unreliableTime.includes(flag))
  const weights = res.attention?.w
  const samples = Array.isArray(res.attention?.t) && Array.isArray(weights)
    ? res.attention.t.map((t, i) => ({ t, w: nonnegative(weights[i]) }))
      .filter(point => finite(point.t)).sort((a, b) => a.t - b.t)
    : []
  return { event: anchorMismatch ? null : event, fps, unreliable, samples }
}

// Sólo se muestra el lado declarado por el servidor si su procedencia y sus señales son coherentes.
export function readout(res: JudgeResponse) {
  const diagnostics = res.diagnostics ?? {}
  const flags = reviewFlags(res)
  const lights = signals(res, flags)
  const temporal = sampling(res, flags)
  const side = res.decision === 'izquierda' ? 'left' : res.decision === 'derecha' ? 'right' : null
  const single = lights.count === 1 && diagnostics.decision_source === 'detected_single_valid_light'
    && (side === 'left' ? lights.left != null : lights.right != null)
  const pl = fraction(res.p_left)
  const pr = fraction(res.p_right)
  const modelStatus = diagnostics.model_status
  const evaluated = modelStatus == null || modelStatus === 'evaluated' || modelStatus === 'legacy_unverified'
  const paired = lights.count === 2 && !lights.invalid && res.model_loaded === true
    && (res.weapon === 'foil' || res.weapon === 'sabre') && evaluated
    && (diagnostics.model_available == null || diagnostics.model_available === true)
    && !flags.includes('model_rejected') && !flags.includes('model_unavailable')
  const validScores = paired && pl != null && pr != null && Math.abs(pl + pr - 1) < 1e-6
  const model = validScores && diagnostics.decision_source === 'two_light_model_hypothesis'
    && !temporal.unreliable && Math.abs(pl - pr) > 1e-7
    && (side === 'left' ? pl > pr : pr > pl)
    && !flags.some(flag => blockedModel.includes(flag))
  const invalid = lights.invalid || (side && !(single || model))
    || (diagnostics.abstained != null && diagnostics.abstained !== (side == null))
  const kind = invalid ? 'conflict' : !side ? 'abstain' : single ? 'signal' : 'model'
  const rule = res.reglas === 'left' || res.reglas === 'izquierda' ? 'left'
    : res.reglas === 'right' || res.reglas === 'derecha' ? 'right' : null
  const disagreement = diagnostics.rules_signal_disagreement === true || flags.includes('rules_disagree_with_single_light')
    || (!!rule && !!side && rule !== side)
  const coverage = Array.isArray(res.cobertura) && res.cobertura.length === 2 ? res.cobertura : []
  return {
    kind, side: invalid ? null : side, flags, lights, disagreement, ...temporal,
    coverage: [fraction(coverage[0]), fraction(coverage[1])],
    supported: fraction(diagnostics.temporal_supported_fraction),
    scores: validScores ? [pl, pr] : [null, null],
  }
}

export type Reading = ReturnType<typeof readout>

function image(value: unknown): value is string {
  return typeof value === 'string' && /^data:image\/(?:jpeg|png);base64,[a-z0-9+/]+={0,2}$/i.test(value)
}

export function evidenceFrames(res: JudgeResponse) {
  const frames: { offset: number | null; png: string }[] = []
  if (image(res.frame_png)) frames.push({ offset: null, png: res.frame_png })
  if (Array.isArray(res.frames_png)) {
    for (const frame of res.frames_png) {
      if (image(frame?.png) && Number.isSafeInteger(frame.offset)) frames.push(frame)
    }
  }
  return frames
}

export function decodedWindow(window: JudgeResponse['window']) {
  const start = window?.f0
  const end = window?.f1
  if (!finite(start) || !finite(end) || !Number.isSafeInteger(start) || !Number.isSafeInteger(end)) return null
  return start >= 0 && end > start ? { start, end } : null
}

export function frameTime(reading: Reading, offset: number | null, window: JudgeResponse['window'], duration: number | null) {
  const { event, fps, unreliable } = reading
  const bounds = decodedWindow(window)
  if (!bounds || unreliable || !fps || !inClip(event, duration) || offset == null || !Number.isSafeInteger(offset)) return null
  const anchor = Math.round(event * fps)
  const index = anchor + offset
  // El servidor recorta la imagen a la ventana si el desplazamiento queda fuera.
  if (anchor < bounds.start || anchor >= bounds.end || index < bounds.start || index >= bounds.end) return null
  const time = index / fps
  return inClip(time, duration) ? time : null
}
