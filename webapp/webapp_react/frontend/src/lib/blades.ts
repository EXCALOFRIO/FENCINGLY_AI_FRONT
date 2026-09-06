import { urls } from './api'
import { finite } from './analysis'

export type BladePoint = [number, number]
export interface BladeCandidate {
  segments: [BladePoint, BladePoint][]
  anchor: BladePoint
  wrist: number
  score: number
  length: number
  support: number
  tip_verified: false
  status: 'image_supported_candidate_not_verified_blade'
}
export interface BladeFrame {
  frame_index: number
  time_s: number
  segment_id: number
  selected: [BladeCandidate | null, BladeCandidate | null]
  reasons: [string | null, string | null]
  image_url: string
  image_sha256: string
  priority: null
  confirmed_contact: null
}
export interface BladeReview {
  available: true
  schema: 'fencingly.blade-review.v1'
  clip_id: string
  status: 'experimental_unvalidated'
  human_verified: false
  artifact_origin: 'workspace' | 'reference_example'
  artifact_sha256: string
  image_size: [number, number]
  source: { video_sha256: string; video_name?: string; fps: number; actor_labels?: string[]; time_source?: string; pose_provider?: string }
  frames: BladeFrame[]
  priority_status: 'not_inferred'
  contact_status: 'not_verified'
  method?: { version?: string }
}
export interface BladeListing { reviews: { clip_id: string; available: boolean; artifact_origin: string; actor_labels?: string[]; n_frames?: number }[] }

const object = (value: unknown): value is Record<string, unknown> => !!value && typeof value === 'object' && !Array.isArray(value)
const integer = (value: unknown) => finite(value) && Number.isSafeInteger(value) && value >= 0
const hash = (value: unknown) => typeof value === 'string' && /^[a-f0-9]{64}$/.test(value)

export function validBladeListing(value: unknown): value is BladeListing {
  return object(value) && Array.isArray(value.reviews) && value.reviews.length <= 100 && value.reviews.every(row => object(row) && typeof row.clip_id === 'string' && /^[A-Za-z0-9_-]{1,120}$/.test(row.clip_id) && typeof row.available === 'boolean' && ['workspace', 'reference_example'].includes(String(row.artifact_origin)) && row.human_verified === false && (row.actor_labels == null || Array.isArray(row.actor_labels) && row.actor_labels.length <= 2 && row.actor_labels.every(label => typeof label === 'string' && label.length <= 200)))
}

export function validBladeReview(value: unknown, clipId: string): value is BladeReview {
  if (!object(value) || value.available !== true || value.schema !== 'fencingly.blade-review.v1' || value.clip_id !== clipId || value.status !== 'experimental_unvalidated' || value.human_verified !== false || !hash(value.artifact_sha256)) return false
  if (!['workspace', 'reference_example'].includes(String(value.artifact_origin)) || value.priority_status !== 'not_inferred' || value.contact_status !== 'not_verified') return false
  const size = value.image_size
  if (!Array.isArray(size) || size.length !== 2 || !size.every(item => integer(item) && item >= 8 && item <= 8192) || size[0] * size[1] > 3686400) return false
  if (!object(value.source) || !hash(value.source.video_sha256) || !finite(value.source.fps) || value.source.fps <= 0 || value.source.fps > 240) return false
  if (!Array.isArray(value.frames) || !value.frames.length || value.frames.length > 300) return false
  const point = (value: unknown) => Array.isArray(value) && value.length === 2 && value.every(finite) && value[0] >= 0 && value[0] < size[0] && value[1] >= 0 && value[1] < size[1]
  let previousIndex = -1
  let previousTime = -1
  for (const frame of value.frames) {
    if (!object(frame) || !integer(frame.frame_index) || !integer(frame.segment_id) || !finite(frame.time_s) || frame.time_s < 0 || (frame.frame_index as number) <= previousIndex || frame.time_s <= previousTime || !hash(frame.image_sha256)) return false
    if (frame.image_url !== urls.bladeFrame(clipId, frame.frame_index as number, value.artifact_sha256 as string) || frame.priority !== null || frame.confirmed_contact !== null) return false
    if (!Array.isArray(frame.selected) || frame.selected.length !== 2 || !Array.isArray(frame.reasons) || frame.reasons.length !== 2 || !frame.reasons.every(reason => reason === null || typeof reason === 'string' && reason.length <= 200)) return false
    for (const item of frame.selected) {
      if (item === null) continue
      if (!object(item) || item.tip_verified !== false || item.status !== 'image_supported_candidate_not_verified_blade' || !point(item.anchor)) return false
      if (!finite(item.score) || item.score <= 0 || item.score > 100 || !finite(item.length) || item.length <= 0 || item.length > 10000 || !finite(item.support) || item.support < 0 || item.support > 1) return false
      if (!Array.isArray(item.segments) || !item.segments.length || item.segments.length > 128 || !item.segments.every(segment => Array.isArray(segment) && segment.length === 2 && segment.every(point))) return false
    }
    previousIndex = frame.frame_index as number
    previousTime = frame.time_s
  }
  return true
}
