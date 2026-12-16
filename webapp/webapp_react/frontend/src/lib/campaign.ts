import type { Keypoint } from './analysis'

// Contrato del informe local de FENCINGLY_PROYECTO. Ningún campo se interpreta como URL.
export const groups = ['inicio', 'rival_inicia', 'neutro', 'campo_propio', 'centro', 'campo_rival',
  'ventaja', 'empate', 'desventaja', 'marcha', 'romper', 'fondo', 'alto'] as const
export type Group = typeof groups[number]
export type Side = 'left' | 'right'
export type Choice = Side | 'neither' | null
export type Review = {
  id: string
  sha256_video: string
  ancla: number
  torneo: string
  inicio: Choice
  prioridad: Choice
}

export type Profile = {
  tirador: string
  clips: number
  decididos: number
  puntos: number
  dobles: number
  con_pista?: number
  separacion_mediana_m?: number | null
} & Partial<Record<`n_${Group}` | `puntos_${Group}`, number>>

export type Matchup = Profile & { rival: string; torneo: string; modalidad: string }
type Support = -1 | 0 | 1
type Origin = -1 | 0 | 1 | 2 | 3 | 4
type Value = number | null
type Sample = [number, Value, Value, Value, Value, Support, Support]
type Provenance = [Origin, Origin, Origin, Origin, boolean]
type PoseSamples = { width: number; height: number; frames: [Keypoint[], Keypoint[]][] }
type Movement = {
  tipo: 'marcha' | 'romper' | 'fondo' | 'alto'
  lado: 0 | 1
  inicio: number
  fin: number
  publicable: boolean
}
type Signal = 'left' | 'right' | 'dos' | 'ambiguas' | 'sin_luces'
type Objective = 'punto' | 'prioridad'
type Estimate = { lado: Side | null; motivo: string; confianza: Value; objetivo?: Objective | null }
type Checks = {
  eventos?: number
  eventos_medidos?: number
  eventos_publicables?: number
  pasa_dpies?: boolean | null
  pasa_transv?: boolean | null
  pasa_fuera?: boolean | null
  fisica_completa?: boolean | null
}
export type Clip = {
  id: string
  sha256_video?: string
  torneo: string | null
  tiradores: [string | null, string | null]
  fps: number
  cuadros: number
  utiles: number
  poses_observadas: number
  pista_medida: number
  pista_interpolada: number
  pista_interpolada_sin_homografia?: number
  con_homografia: number
  escala_publicable: boolean
  controles?: Checks
  via_pista: string | null
  via_luz: string | null
  serie: Sample[]
  procedencia: Provenance[]
  pose?: PoseSamples
  movimientos?: Movement[]
  cortes?: number[]
  lectura: Signal
  ancla: Value
  encendidos: [Value, Value]
  fraccion_observada: number
  fraccion_manos: number
  avance_anchos_s?: [Value, Value]
  punto: Side | 'double' | null
  marcador: [Value, Value]
  inicio: 'fotl' | 'fotr' | 'neither' | null
  zona_humana: string | null
  zona_estimada: string | null
  cuadro_zona: Value
  grupo: string | null
  estimacion: Estimate
}
type Evaluation = { n: number; aciertos: number; aceptados: number; aciertos_aceptados: number }
export type Model = {
  tipo: 'ventana' | 'serie'
  objetivo?: Objective
  umbral: number
  habilitado: boolean
  prueba: Evaluation
}
export type Report = {
  formato: 'fencingly.campana/1'
  arma: 'foil'
  fuente: 'campana' | 'historico' | 'catalogo'
  estado: Record<string, number>
  modelo: Model | null
  tiradores: Profile[]
  asaltos: Matchup[]
  clips: Clip[]
}

type Fields = Record<string, unknown>
const object = (v: unknown): v is Fields => v !== null && typeof v === 'object' && !Array.isArray(v)
const text = (v: unknown): v is string => typeof v === 'string' && !!v.trim()
const optionalText = (v: unknown) => v === null || typeof v === 'string'
const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)
const count = (v: unknown): v is number => finite(v) && Number.isSafeInteger(v) && v >= 0
const fraction = (v: unknown): v is number => finite(v) && v >= 0 && v <= 1
const pair = (v: unknown): v is unknown[] => Array.isArray(v) && v.length === 2
const side = (v: unknown): v is Side => v === 'left' || v === 'right'
const digest = (v: unknown): v is string => text(v) && /^[a-f0-9]{64}$/.test(v)

function validProfile(row: unknown): row is Profile {
  if (!object(row) || !text(row.tirador) || !count(row.clips) || !count(row.decididos)
    || !count(row.puntos) || !count(row.dobles) || row.puntos > row.decididos
    || row.decididos + row.dobles > row.clips) return false
  if (row.con_pista != null && (!count(row.con_pista) || row.con_pista > row.clips)) return false
  if (row.separacion_mediana_m != null && (!finite(row.separacion_mediana_m) || !row.con_pista)) return false
  const total = row.decididos
  return groups.every(group => {
    const n = row['n_' + group]
    const won = row['puntos_' + group]
    return (n === undefined && won === undefined) || (count(n) && n <= total && count(won) && won <= n)
  })
}

function validModel(m: unknown): m is Model {
  if (!object(m) || !object(m.prueba) || typeof m.habilitado !== 'boolean' || !fraction(m.umbral)
    || (m.tipo !== 'serie' && m.tipo !== 'ventana')
    || !(m.objetivo === undefined || m.objetivo === 'punto' || (m.objetivo === 'prioridad' && m.tipo === 'serie'))) return false
  const { n, aciertos, aceptados, aciertos_aceptados: correct } = m.prueba
  return count(n) && count(aciertos) && count(aceptados) && count(correct) && aciertos <= n && aceptados <= n
    && correct <= aceptados && correct <= aciertos && aciertos - correct <= n - aceptados
}

function validSamples(clip: Fields, total: number) {
  const { serie, procedencia } = clip
  if (!Array.isArray(serie) || !serie.length || !Array.isArray(procedencia) || serie.length !== procedencia.length) return false
  let previous = -1
  let gaps = 0
  for (const [i, sample] of serie.entries()) {
    const trace = procedencia[i]
    if (!Array.isArray(sample) || sample.length !== 7 || !count(sample[0]) || sample[0] <= previous || sample[0] >= total
      || !Array.isArray(trace) || trace.length !== 5 || typeof trace[4] !== 'boolean') return false
    previous = sample[0]
    for (const index of [0, 1]) {
      const image = sample[1 + index]
      const x = sample[3 + index]
      const state = sample[5 + index]
      if (![-1, 0, 1].includes(state) || ![-1, 0, 1, 2, 3].includes(trace[index])
        || ![-1, 0, 1, 3, 4].includes(trace[2 + index])) return false
      if (image !== null && (!finite(image) || image < 0 || image > 100 || ![0, 3].includes(trace[index]))) return false
      if (state === -1 ? x !== null : !finite(x)) return false
      if (state === 0 && (!trace[4] || ![0, 3].includes(trace[index]) || ![0, 3].includes(trace[2 + index]))) return false
    }
    if (!trace[4] && (sample[5] === 1 || sample[6] === 1)) {
      if (!count(clip.pista_interpolada_sin_homografia) || !count(clip.con_homografia) || clip.con_homografia < 2) return false
      if (sample[5] === 1 && sample[6] === 1) gaps++
      if (gaps > clip.pista_interpolada_sin_homografia) return false
    }
  }
  return clip.ancla === null || serie.some(row => row[0] === clip.ancla)
}

function validPose(pose: unknown, trace: Provenance[]) {
  if (pose === undefined) return true
  if (!object(pose) || !count(pose.width) || !pose.width || !count(pose.height) || !pose.height
    || !Array.isArray(pose.frames) || pose.frames.length !== trace.length) return false
  const { width, height } = pose
  return pose.frames.every((frame, i) => pair(frame) && frame.every((points, side) =>
    Array.isArray(points) && points.length === 12 && points.every(joint => {
      if (!Array.isArray(joint) || joint.length !== 3) return false
      if (joint.every(x => x === null)) return true
      const [x, y, score] = joint
      const origin = trace[i][side]
      return (origin === 0 || origin === 3) && finite(x) && x >= 0 && x <= width
        && finite(y) && y >= 0 && y <= height && finite(score) && score >= .3
    })))
}

function validSignal(clip: Fields, total: number, model: Model | null) {
  const { lectura, ancla, encendidos, estimacion: e } = clip
  if (!object(e) || !text(e.motivo) || !(e.confianza === null || fraction(e.confianza))
    || (e.objetivo !== undefined && e.objetivo !== (model?.objetivo ?? (model ? 'punto' : null)))
    || !pair(encendidos) || !encendidos.every(x => x === null || (count(x) && x > 0 && x < total))) return false
  if (lectura !== 'dos' && (e.lado !== null || e.confianza !== null || e.motivo !== (side(lectura) ? 'una_luz' : lectura))) return false
  if (lectura === 'dos') {
    if (!model && (e.motivo !== 'sin_modelo' || e.confianza !== null)) return false
    if (model && !model.habilitado && (e.motivo !== 'validacion_insuficiente' || e.confianza !== null)) return false
    if (model?.habilitado && !(e.motivo === 'estimacion' || (e.motivo === 'movimiento_insuficiente' && e.confianza === null)
      || (e.motivo === 'baja_confianza' && e.confianza !== null && e.confianza <= model.umbral))) return false
  }
  if (e.lado !== null) {
    if (!side(e.lado) || e.motivo !== 'estimacion' || lectura !== 'dos' || !model?.habilitado
      || e.confianza === null || e.confianza < model.umbral) return false
  } else if (e.motivo === 'estimacion') return false
  const [left, right] = encendidos
  if (lectura === 'sin_luces' || lectura === 'ambiguas') return ancla === null && left === null && right === null
  if (!count(ancla) || ancla >= total) return false
  if (lectura === 'left') return ancla === left && right === null
  if (lectura === 'right') return ancla === right && left === null
  return lectura === 'dos' && count(left) && count(right) && ancla === Math.min(left, right)
    && finite(clip.fps) && Math.abs(right - left) / clip.fps <= 0.30
}

function validClip(c: unknown, model: Model | null): c is Clip {
  if (!object(c) || !text(c.id) || (c.sha256_video !== undefined && !digest(c.sha256_video))
    || !pair(c.tiradores) || !c.tiradores.every(optionalText) || !pair(c.marcador)
    || !c.marcador.every(x => x === null || count(x)) || !finite(c.fps) || c.fps <= 0
    || !count(c.cuadros) || !count(c.utiles) || c.utiles > c.cuadros
    || !count(c.pista_medida) || !count(c.pista_interpolada) || (c.pista_medida + c.pista_interpolada > c.utiles)
    || !count(c.con_homografia) || c.con_homografia > c.utiles || c.pista_medida > c.con_homografia
    || !count(c.poses_observadas) || c.poses_observadas > c.utiles || typeof c.escala_publicable !== 'boolean'
    || !fraction(c.fraccion_observada) || !fraction(c.fraccion_manos) || c.fraccion_manos > c.fraccion_observada
    || ![c.via_luz, c.via_pista, c.torneo, c.grupo, c.zona_estimada, c.zona_humana].every(optionalText)
    || !(c.punto === null || side(c.punto) || c.punto === 'double')
    || !(c.inicio === null || c.inicio === 'fotl' || c.inicio === 'fotr' || c.inicio === 'neither')) return false
  const total = c.cuadros
  const gaps = c.pista_interpolada_sin_homografia === undefined ? 0 : c.pista_interpolada_sin_homografia
  if (!count(gaps) || gaps > c.pista_interpolada || (gaps > 0 && c.con_homografia < 2)
    || c.pista_medida + c.pista_interpolada - gaps > c.con_homografia || c.con_homografia + gaps > c.utiles) return false
  if (c.avance_anchos_s !== undefined && (!pair(c.avance_anchos_s) || !c.avance_anchos_s.every(x => x === null || finite(x)))) return false
  const cuts = c.cortes
  if (cuts !== undefined && (!Array.isArray(cuts) || !cuts.every((x, i) => count(x) && x < total && (!i || x > cuts[i - 1])))) return false
  if (c.cuadro_zona !== null && (!count(c.cuadro_zona) || c.cuadro_zona >= total)) return false
  if (c.escala_publicable && c.controles === undefined) return false
  if (c.controles !== undefined) {
    const checks = c.controles
    if (!object(checks) || !['pasa_dpies', 'pasa_transv', 'pasa_fuera', 'fisica_completa']
      .every(k => checks[k] == null || typeof checks[k] === 'boolean')) return false
    if (c.escala_publicable && (c.via_pista !== 'estricta' || !c.con_homografia || !c.pista_medida
      || !['pasa_dpies', 'pasa_transv', 'pasa_fuera', 'fisica_completa'].every(k => checks[k] === true))) return false
    if ([checks.eventos, checks.eventos_medidos, checks.eventos_publicables].some(v => v !== undefined)
      && (!count(checks.eventos) || !count(checks.eventos_medidos)
      || !count(checks.eventos_publicables) || checks.eventos_medidos > checks.eventos
      || checks.eventos_publicables > checks.eventos_medidos || (!c.escala_publicable && checks.eventos_publicables))) return false
  }
  if (!validSignal(c, total, model) || !validSamples(c, total)) return false
  const sampledFrames = new Set((c.serie as Sample[]).map(row => row[0]))
  if (cuts && !cuts.every(k => sampledFrames.has(k))) return false
  if (!validPose(c.pose, c.procedencia as Provenance[])) return false
  const moves = c.movimientos
  return moves === undefined || (Array.isArray(moves) && moves.every(move =>
    object(move) && text(move.tipo) && ['marcha', 'romper', 'fondo', 'alto'].includes(move.tipo)
    && (move.lado === 0 || move.lado === 1) && count(move.inicio) && count(move.fin)
    && move.inicio <= move.fin && move.fin < total && sampledFrames.has(move.inicio)
    && typeof move.publicable === 'boolean' && (!move.publicable || c.escala_publicable)
    && !cuts?.some(k => k > Number(move.inicio) && k <= Number(move.fin))))
}

export function validReport(report: unknown): report is Report {
  if (!object(report) || report.formato !== 'fencingly.campana/1' || report.arma !== 'foil'
    || !(report.fuente === 'campana' || report.fuente === 'historico' || report.fuente === 'catalogo')
    || !object(report.estado) || !Object.values(report.estado).every(count) || !count(report.estado.completos)
    || !report.estado.completos || !Array.isArray(report.tiradores) || !report.tiradores.every(validProfile)
    || !Array.isArray(report.asaltos) || !Array.isArray(report.clips) || report.clips.length > report.estado.completos) return false
  const model = report.modelo
  if (model !== null && !validModel(model)) return false
  if (report.fuente !== 'campana' && (model !== null || report.clips.length)) return false
  const names = new Set(report.tiradores.map(row => row.tirador))
  if (names.size !== report.tiradores.length || !report.asaltos.every(row => validProfile(row)
    && names.has(row.tirador) && 'rival' in row && text(row.rival) && 'torneo' in row && text(row.torneo)
    && 'modalidad' in row && text(row.modalidad))) return false
  return report.clips.every(c => validClip(c, model))
    && new Set(report.clips.map(c => c.id)).size === report.clips.length
}

export function metricAvailable(clip: Clip, index: number) {
  return clip.escala_publicable && clip.procedencia[index][4]
    && (clip.serie[index][5] !== -1 || clip.serie[index][6] !== -1)
}

// Nunca saltar al plano siguiente al aproximar el reloj a una muestra de pista.
export function sampleAt(clip: Clip, seconds: number) {
  const frame = Math.min(clip.cuadros - 1, Math.max(0, seconds * clip.fps))
  let best = 0
  for (let i = 1; i < clip.serie.length; i++) {
    const next = clip.serie[i][0]
    if (clip.cortes?.includes(next)) {
      if (seconds < next / clip.fps) break
      best = i
    }
    if (Math.abs(next - frame) < Math.abs(clip.serie[best][0] - frame)) best = i
    if (next >= frame) break
  }
  return best
}

export function validReview(row: unknown, clip: Clip): row is Review {
  return object(row) && row.id === clip.id && digest(row.sha256_video) && row.sha256_video === clip.sha256_video
    && count(row.ancla) && row.ancla > 0 && row.ancla === clip.ancla && text(row.torneo) && (!clip.torneo || row.torneo === clip.torneo)
    && (clip.lectura === 'dos' || row.prioridad === null)
    && [row.inicio, row.prioridad].every(v => v === null || side(v) || v === 'neither')
}

export function readReviews(file: unknown, clips: Clip[]): Review[] | null {
  if (!object(file) || file.formato !== 'fencingly.revisiones/1' || file.arma !== 'foil'
    || !Array.isArray(file.revisiones) || !file.revisiones.length) return null
  const byId = new Map(clips.map(c => [c.id, c]))
  const ids = new Set<string>()
  const videos = new Set<string>()
  const reviews: Review[] = []
  for (const row of file.revisiones) {
    const clip = object(row) && text(row.id) && byId.get(row.id)
    if (!clip || !validReview(row, clip) || ids.has(row.id) || videos.has(row.sha256_video)) return null
    ids.add(row.id)
    videos.add(row.sha256_video)
    const { id, ancla, sha256_video, torneo, inicio, prioridad } = row
    reviews.push({ id, ancla, sha256_video, torneo, inicio, prioridad })
  }
  return reviews
}

export function reviewFile(reviews: Review[]) {
  return JSON.stringify({ formato: 'fencingly.revisiones/1', arma: 'foil', revisiones: reviews }, null, 2)
}

export async function videoHash(file: Blob) {
  const bytes = await crypto.subtle.digest('SHA-256', await file.arrayBuffer())
  return Array.from(new Uint8Array(bytes), byte => byte.toString(16).padStart(2, '0')).join('')
}
