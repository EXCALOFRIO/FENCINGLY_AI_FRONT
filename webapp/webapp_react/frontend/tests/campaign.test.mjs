import { test } from 'node:test'
import assert from 'node:assert/strict'
import { metricAvailable, readReviews, reviewFile, sampleAt, validReport, videoHash } from '../src/lib/campaign.ts'

const hash = 'a'.repeat(64)
const clip = {
  id: 'prueba', torneo: 'torneo', sha256_video: hash, tiradores: [null, null],
  fps: 25, cuadros: 40, utiles: 30, poses_observadas: 28, pista_medida: 1,
  pista_interpolada: 1, con_homografia: 2, escala_publicable: false, via_pista: 'marcas_centrales',
  serie: [[0, null, null, null, null, -1, -1], [10, 15, 75, -2, 2, 0, 0], [19, 25, null, -1, 1, 0, 1]],
  procedencia: [[-1, -1, -1, -1, false], [0, 3, 0, 3, true], [0, 1, 0, 1, true]],
  cortes: [0, 10], lectura: 'dos', ancla: 19, encendidos: [19, 21],
  fraccion_observada: .8, fraccion_manos: .4, via_luz: 'manual', punto: null,
  marcador: [null, null], inicio: null, zona_humana: null, zona_estimada: null,
  grupo: null, cuadro_zona: null, estimacion: { lado: null, confianza: null, motivo: 'sin_modelo' },
}
const check = item => validReport({
  formato: 'fencingly.campana/1', arma: 'foil', fuente: 'campana',
  estado: { completos: 1 }, modelo: null, tiradores: [], asaltos: [], clips: [item],
})

test('campaign samples never jump to the next shot or fabricate missing measurements', () => {
  assert.ok(check(clip))
  assert.equal(sampleAt(clip, 9 / 25), 0)
  assert.equal(sampleAt(clip, 9.99 / 25), 0)
  assert.equal(sampleAt(clip, 10 / 25), 1)
  const fractional = { ...clip, fps: 30000 / 1001 }
  assert.equal(sampleAt(fractional, 10 / fractional.fps - 0.000001), 0)
  assert.equal(sampleAt(fractional, 10 / fractional.fps), 1)
  assert.equal(sampleAt(clip, 18 / 25), 2)
  const copy = structuredClone(clip)
  copy.procedencia[2][4] = false
  assert.equal(check(copy), false)
  assert.equal(check({ ...clip, marcador: [false, 2] }), false)
  assert.equal(check({ ...clip, estimacion: { lado: 'left', confianza: 1, motivo: 'estimacion' } }), false)
})

test('metres require the physical checks and a calibrated sample', () => {
  assert.equal(metricAvailable(clip, 1), false)
  const strict = { ...clip, via_pista: 'estricta', escala_publicable: true }
  assert.equal(check(strict), false)
  strict.controles = { pasa_dpies: true, pasa_transv: true, pasa_fuera: true, fisica_completa: true }
  assert.ok(check(strict))
  assert.equal(metricAvailable(strict, 0), false)
  assert.equal(metricAvailable(strict, 1), true)
  assert.equal(metricAvailable(strict, 2), true)
  assert.equal(check({ ...strict, via_pista: 'marcas_centrales' }), false)
  strict.controles.pasa_transv = false
  assert.equal(check(strict), false)
})

test('a gap between calibrations retains interpolated provenance without enabling metres', () => {
  const gap = structuredClone(clip)
  gap.via_pista = 'estricta'
  gap.escala_publicable = true
  gap.controles = { pasa_dpies: true, pasa_transv: true, pasa_fuera: true, fisica_completa: true }
  gap.serie[2][5] = 1
  gap.procedencia[2][4] = false
  gap.serie.push([22, 18, 77, -1, 1, 0, 0])
  gap.procedencia.push([0, 0, 0, 0, true])
  gap.pista_medida = 2
  gap.pista_interpolada_sin_homografia = 1
  assert.ok(check(gap))
  assert.equal(metricAvailable(gap, 2), false)
  assert.equal(metricAvailable(gap, 3), true)
  for (const count of [undefined, false, 0, 2]) {
    assert.equal(check({ ...gap, pista_interpolada_sin_homografia: count }), false)
  }
  gap.serie[2][5] = 0
  assert.equal(check(gap), false)
})

test('joint display and movements require matching observations and time ranges', () => {
  const frames = clip.serie.map(() => [0, 1].map(() => Array.from({ length: 12 }, () => [null, null, null])))
  const pose = { width: 1280, height: 720, frames }
  frames[1][1][3] = [900, 295, .65]
  assert.ok(check({ ...clip, pose }))
  frames[2][1][3] = [899, 295, .68]
  assert.equal(check({ ...clip, pose }), false)
  const step = { inicio: 10, fin: 19, tipo: 'marcha', lado: 1, publicable: false }
  assert.ok(check({ ...clip, movimientos: [step] }))
  for (const change of [{ publicable: true }, { inicio: 0 }, { fin: 40 }, { inicio: 11 }]) {
    assert.equal(check({ ...clip, movimientos: [{ ...step, ...change }] }), false)
  }
})

test('review round trip binds both labels to a specific video, tournament and anchor', async () => {
  const digest = await videoHash(new Blob(['abc']))
  assert.equal(digest, 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')
  const row = { id: clip.id, ancla: 19, sha256_video: hash, torneo: clip.torneo, inicio: 'right', prioridad: 'left' }
  const file = JSON.parse(reviewFile([row]))
  assert.deepEqual(readReviews(file, [clip]), [row])
  for (const change of [{ sha256_video: digest }, { torneo: 'otro' }, { ancla: 20 }, { lectura: 'left' }]) {
    assert.equal(readReviews(file, [{ ...clip, ...change }]), null)
  }
  assert.equal(readReviews({ ...file, revisiones: [row, row] }, [clip]), null)
})
