import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  actionMarks, actionWindow, beforeLight, bladeFrames, bladeSegmentsAt, mediaFrame, metricAvailable, readReviews,
  reviewFile, sampleAt, validReport, validReview, videoHash,
} from '../src/lib/campaign.ts'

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

test('video frame clock is independent of sparse pose samples, including a second light with no sample', () => {
  const fractional = { ...clip, fps: 30000 / 1001 }
  for (const c of [clip, fractional]) {
    for (let k = 0; k < c.cuadros; k++) {
      const seconds = k / c.fps
      assert.equal(mediaFrame(c, seconds), k)
      assert.equal(mediaFrame(c, Math.floor(seconds * 1e6) / 1e6), k)
      if (k) assert.equal(mediaFrame(c, seconds - 1e-6), k - 1)
    }
    assert.equal(mediaFrame(c, 21 / c.fps), 21)
    assert.equal(c.serie[sampleAt(c, 21 / c.fps)][0], 19)
    for (const t of [-1, NaN, false, Infinity, c.cuadros / c.fps, 10]) {
      assert.equal(mediaFrame(c, t), null)
      assert.equal(sampleAt(c, t), -1)
    }
  }
})

test('an empty shot has no nearest sample; equal distances choose the earlier sample', () => {
  const partial = { ...clip, serie: clip.serie.slice(1), procedencia: clip.procedencia.slice(1), cortes: [10] }
  assert.ok(check(partial))
  assert.equal(sampleAt(partial, 9 / clip.fps), -1)
  assert.equal(sampleAt(partial, 10 / clip.fps), 0)
  assert.equal(sampleAt(partial, 14.5 / clip.fps), 0)
  assert.equal(sampleAt(partial, 15 / clip.fps), 1)
})

test('marks preserve interval ends, camera cuts and both lights, not catalogue labels', () => {
  const c = { ...clip, cuadro_zona: 3, movimientos: [
    { lado: 0, inicio: 19, fin: 24, tipo: 'fondo', publicable: false },
    { lado: 1, inicio: 10, fin: 16, tipo: 'romper', publicable: false },
    { lado: 0, inicio: 0, fin: 0, tipo: 'alto', publicable: false },
  ] }
  assert.ok(check(c))
  assert.deepEqual(actionMarks(c), [0, 10, 16, 19, 21, 24])
  assert.deepEqual(actionMarks({ ...clip, encendidos: [19, 19] }), [10, 19])
  assert.deepEqual(actionMarks({ ...clip, cortes: undefined, encendidos: [null, null] }), [])
  assert.equal(check({ ...c, movimientos: [{ ...c.movimientos[2], fin: 10 }] }), false)
})

test('light-relative zoom and offsets never imply a missing anchor or a full pre-light window', () => {
  assert.deepEqual(actionWindow(clip), { start: 0, end: 21 })
  assert.equal(beforeLight(clip, 2), null)
  assert.equal(beforeLight(clip, .5), 7)
  const long = { ...clip, fps: 30000 / 1001, cuadros: 200, ancla: 101, encendidos: [106, 101] }
  assert.deepEqual(actionWindow(long), { start: 41, end: 106 })
  assert.equal(beforeLight(long, .5), 86)
  assert.equal(beforeLight(long, -1), null)
  const unlit = { ...clip, ancla: null, encendidos: [null, null] }
  assert.equal(actionWindow(unlit), null)
  assert.equal(beforeLight(unlit, .5), null)
  assert.deepEqual(actionWindow({ ...clip, encendidos: [null, 19] }), { start: 0, end: 19 })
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

test('equipment controls preserve valid light readings but never accept or restore sporting reviews', () => {
  const control = { ...clip, exclusion: 'prueba_material',
    estimacion: { lado: null, confianza: null, motivo: 'prueba_material', objetivo: null } }
  assert.ok(check(control))
  assert.ok(check({ ...control, lectura: 'left', encendidos: [19, null] }))
  assert.ok(check({ ...control, lectura: 'sin_luces', ancla: null, encendidos: [null, null] }))
  for (const change of [
    { exclusion: undefined }, { exclusion: 'unknown' }, { exclusion: null }, { punto: 'left' }, { inicio: 'neither' },
    { marcador: [0, 1] }, { tiradores: ['Name', null] }, { grupo: 'prueba' }, { zona_humana: 'middle' },
    { lectura: 'left' }, { ancla: 10 }, { encendidos: [19, 27] }, { encendidos: [19, false] },
  ]) assert.equal(check({ ...control, ...change }), false)
  for (const change of [{ motivo: 'sin_modelo' }, { lado: 'right' }, { confianza: 0 }, { objetivo: 'punto' }]) {
    assert.equal(check({ ...control, estimacion: { ...control.estimacion, ...change } }), false)
  }
  const row = { id: clip.id, ancla: 19, sha256_video: hash, torneo: clip.torneo, inicio: null, prioridad: null }
  assert.equal(validReview(row, clip), true)
  assert.equal(validReview(row, control), false)
  assert.equal(readReviews(JSON.parse(reviewFile([row])), [control]), null)
})

const tracedClip = () => {
  const frames = clip.serie.map(() => [0, 1].map(() => Array.from({ length: 12 }, () => [null, null, null])))
  frames[1][0][4] = [90, 110, .9]
  frames[1][1][4] = [310, 160, .8]
  return {
    ...clip, pose: { width: 640, height: 360, frames },
    hoja: {
      desde: 3, hasta: 18, manos: [{ raiz: 'A', dudosa: true }, { raiz: 'B', dudosa: false }],
      evaluados: [13, 6], compartidos: 1, trazos: [
        { cuadro: 10, lado: 0, segmentos: [[[100.1, 120], [110, 130]], [[120, 140], [130, 150]]] },
        { cuadro: 10, lado: 1, segmentos: [[[300, 150], [290, 143]]] },
      ],
    },
  }
}

test('blade traces are independent pixel segments on the exact frame, never on a nearby sample', () => {
  const c = tracedClip()
  assert.ok(check(c))
  assert.deepEqual(bladeFrames(c), [10])
  assert.deepEqual(bladeSegmentsAt(c, 10), c.hoja.trazos.flatMap(t => t.segmentos))
  assert.equal(sampleAt(c, 11 / c.fps), 1)
  for (const k of [9, 10.5, 11, 19]) assert.deepEqual(bladeSegmentsAt(c, k), [])
  assert.deepEqual(bladeFrames(clip), [])
  assert.deepEqual(bladeSegmentsAt(clip, 10), [])
  const empty = { desde: null, hasta: null, manos: [null, null], evaluados: [0, 0], compartidos: 0, trazos: [] }
  assert.ok(check({ ...c, hoja: empty }))
  assert.ok(check({ ...c, hoja: { ...c.hoja, trazos: [] } }))
  assert.equal(check({ ...c, hoja: { ...empty, trazos: c.hoja.trazos } }), false)
})

test('blade validation binds the pre-light window, source observations, hand metadata and count budgets', () => {
  const c = tracedClip()
  assert.equal(check({ ...c, pose: undefined }), false)
  assert.equal(check({ ...c, hoja: null }), false)
  const bad = change => assert.equal(check({ ...c, hoja: { ...c.hoja, ...change } }), false)
  for (const change of [
    { desde: null }, { desde: -1 }, { desde: 11 }, { hasta: 19 }, { hasta: 17 }, { hasta: null },
    { evaluados: [true, 2] }, { evaluados: [17, 3] }, { evaluados: [2, 1] },
    { compartidos: -1 }, { compartidos: 7 }, { compartidos: false }, { trazos: 'invalid' },
    { manos: [null, null] }, { manos: [{ raiz: 'C', dudosa: true }, c.hoja.manos[1]] },
    { manos: [{ raiz: 'A', dudosa: 1 }, c.hoja.manos[1]] },
    { trazos: [c.hoja.trazos[0], c.hoja.trazos[0]] },
  ]) bad(change)
  for (const change of [
    { cuadro: 11 }, { cuadro: true }, { cuadro: 19 }, { lado: false }, { lado: 2 }, { segmentos: [] },
    { segmentos: [[[1, 2]]] }, { segmentos: [[[0, 0], [0, 0]]] }, { segmentos: [[[10, 20], [1, 2, 3]]] },
    ...[[640, 50], [0, 360], [-1, 0], [true, 2], [NaN, 3], [3, null]].map(p => ({ segmentos: [[p, [9, 10]]] })),
  ]) bad({ trazos: [{ ...c.hoja.trazos[0], ...change }] })
  bad({ desde: 0, trazos: [{ ...c.hoja.trazos[0], cuadro: 0 }] })
})
