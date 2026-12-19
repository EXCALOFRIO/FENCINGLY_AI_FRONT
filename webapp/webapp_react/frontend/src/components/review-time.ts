export const positive = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value) && value > 0

export function inClip(time: unknown, duration: number | null): time is number {
  return positive(duration) && typeof time === 'number' && time >= 0 && time <= duration
}

export function boundedStep(time: number, delta: number, duration: number) {
  return Math.max(0, Math.min(duration, time + delta))
}

export function clock(seconds: number | null, locale: string) {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return '—'
  const ms = Math.round(1000 * seconds)
  if (!Number.isSafeInteger(ms)) return '—'
  const hours = Math.floor(ms / 3600000)
  const parts = [Math.floor(ms / 60000) % 60, Math.floor(ms / 1000) % 60]
  if (hours) parts.unshift(hours)
  const time = parts.map(value => String(value).padStart(2, '0')).join(':')
  return time + (locale === 'en' ? '.' : ',') + String(ms % 1000).padStart(3, '0')
}

// Un paso manual puede llegar al extremo. Un tiempo de evidencia fuera del clip es inválido.
export function reviewTime(anchor: unknown, offset: unknown, duration: number | null) {
  if (!inClip(anchor, duration) || typeof offset !== 'number') return null
  const target = anchor + offset
  return inClip(target, duration) ? target : null
}

export function loopRange(start: number | null, end: number | null, duration: number | null) {
  return inClip(start, duration) && inClip(end, duration) && end > start ? { start, end } : null
}
