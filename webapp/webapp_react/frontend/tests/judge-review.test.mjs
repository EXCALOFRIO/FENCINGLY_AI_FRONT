import { test } from 'node:test'
import assert from 'node:assert/strict'
import { decodedWindow, evidenceFrames, failureDetails, fileIssue, frameTime, readout, responseIssue, reviewFlags } from '../src/pages/judge-review.ts'

const single = {
  ok: true, weapon: 'foil', decision: 'izquierda', luces: 1,
  lights: { touch_lights: { red_L: 0, green_R: null }, n_valid_lights: 1, fps: 25 },
  diagnostics: { decision_source: 'detected_single_valid_light', temporal_supported_fraction: 0 },
  cobertura: [0, null], t_touch_s: 0,
}
const pair = {
  ...single, luces: 2, lights: { touch_lights: { red_L: 1, green_R: .8 }, fps: 25 }, model_loaded: true,
  diagnostics: { decision_source: 'two_light_model_hypothesis' }, p_left: .55, p_right: .45, primera_luz: 'right',
  t_touch_s: .8, window: { fps: 25, f0: 5, f1: 26 },
}

test('one nonempty clip of a supported type', () => {
  const clip = { name: 'clip.MP4', size: 400 }
  for (const suffix of ['MP4', 'mov', 'M4v', 'webm']) assert.equal(fileIssue([{ ...clip, name: 'clip.' + suffix }]), null)
  assert.equal(fileIssue([{ ...clip, size: 0 }]), 'empty')
  assert.equal(fileIssue([{ ...clip, name: 'clip.mp4.html' }]), 'format')
  assert.equal(fileIssue([clip, clip]), 'multiple')
})

test('response identity and failure diagnostics', () => {
  assert.equal(responseIssue(single, 'foil'), null)
  assert.equal(responseIssue(single, 'sabre'), 'weapon')
  assert.equal(responseIssue({ ...single, diagnostics: { weapon: 'sabre' } }, 'foil'), 'weapon')
  assert.equal(responseIssue({ ...single, ok: false }, 'foil'), 'analysis')
  for (const response of [undefined, [], { ...single, ok: 1 }, { ...single, decision: undefined }, { ...single, diagnostics: [] }]) {
    assert.equal(responseIssue(response, 'foil'), 'contract')
  }
  const failure = { error: 'failure', avisos: ['low_pose_coverage'], diagnostics: { audio_present: false } }
  assert.deepEqual(failureDetails(failure), failure)
  assert.deepEqual(failureDetails({ detail: failure }), failure)
  assert.equal(failureDetails(null), null)
  assert.equal(failureDetails({}), null)
  assert.equal(responseIssue({ ok: true, weapon: 'foil', decision: null }, 'foil'), 'contract')
  assert.equal(responseIssue({ ...single, lights: true }, 'foil'), 'contract')
})

test('a single detected signal preserves zeros and cannot show model scores', () => {
  const result = readout({ ...single, p_left: 1, p_right: 0, avisos: ['model_unavailable', 'low_pose_coverage'] })
  assert.equal(result.kind, 'signal')
  assert.equal(result.lights.left, 0)
  assert.deepEqual(result.coverage, [0, null])
  assert.equal(result.supported, 0)
  assert.equal(result.event, 0)
  assert.deepEqual(result.scores, [null, null])
  assert.equal(readout({ ...single, reglas: 'right' }).disagreement, true)
  assert.equal(readout({ ...single, diagnostics: { ...single.diagnostics, rules_signal_disagreement: true } }).disagreement, true)
})

test('an invalid count, onset, missing provenance or inconsistent side withholds the reading', () => {
  for (const luces of [true, '1', 1.1, -1, undefined, null, 2, NaN, Infinity]) {
    assert.equal(readout({ ...single, luces }).kind, 'conflict')
  }
  for (const red_L of [true, -1, NaN, Infinity, '0', {}, null]) {
    assert.equal(readout({ ...single, lights: { touch_lights: { red_L } } }).side, null)
  }
  assert.equal(readout({ ...single, decision: 'derecha' }).side, null)
  assert.equal(readout({ ...single, diagnostics: null }).side, null)
  assert.equal(readout({ ...single, lights: { ...single.lights, n_valid_lights: true } }).side, null)
  assert.equal(readout({ ...single, avisos: 'invalid_light_onset' }).side, null)
  assert.equal(readout({ ...single, lights: { touch_lights: { red_L: 0, green_R: 0 } } }).side, null)
  assert.equal(readout({ ...single, diagnostics: { ...single.diagnostics, apparatus_outcome: 'right_signal' } }).side, null)
  assert.equal(readout({ ...single, avisos: ['no_valid_lights'] }).kind, 'conflict')
})

test('no valid signals and two signals without a decision remain explicit abstentions', () => {
  const none = { ...single, decision: null, luces: 0, diagnostics: { abstained: true, apparatus_outcome: 'no_valid_signal' },
    lights: { n_valid_lights: 0, touch_lights: { red_L: null, green_R: null } } }
  assert.equal(readout(none).kind, 'abstain')
  assert.equal(readout(none).lights.count, 0)
  const unresolved = { ...pair, weapon: 'epee', decision: null, diagnostics: { abstained: true, apparatus_outcome: 'double_signal' } }
  assert.equal(readout(unresolved).kind, 'abstain')
  assert.deepEqual(readout(unresolved).scores, [null, null])
  assert.equal(readout({ ...none, decision: 'derecha' }).side, null)
})

test('two lights require an explicit supported hypothesis, regardless of light order', () => {
  assert.equal(readout(pair).kind, 'model')
  assert.equal(readout(pair).side, 'left')
  assert.equal(readout({ ...pair, decision: null }).kind, 'abstain')
  assert.equal(readout({ ...pair, weapon: 'epee' }).side, null)
  assert.equal(readout({ ...pair, p_left: .5, p_right: .5 }).side, null)
  assert.equal(readout({ ...pair, p_left: true }).side, null)
  assert.deepEqual(readout({ ...pair, p_left: .7, p_right: .2 }).scores, [null, null])
  assert.equal(readout({ ...pair, p_left: .50000001, p_right: .49999999 }).side, null)
  assert.equal(readout({ ...pair, diagnostics: { ...pair.diagnostics, abstained: true } }).side, null)
  for (const flag of ['model_tie_or_low_confidence', 'model_rejected', 'low_pose_coverage', 'temporal_evidence_unreliable']) {
    assert.equal(readout({ ...pair, avisos: [flag] }).side, null)
  }
})

test('mismatched anchors, unreliable timing and rejected models cannot support a two-light reading', () => {
  const mismatch = readout({ ...pair, lights: { ...pair.lights, t_touch_s: .9 } })
  assert.equal(mismatch.event, null)
  assert.equal(mismatch.kind, 'conflict')
  assert.equal(readout({ ...pair, window: { fps: 30 } }).side, null)
  for (const value of [false, 0, 'true', 'false']) {
    const diagnostics = { ...pair.diagnostics, model_available: value }
    assert.equal(readout({ ...pair, diagnostics }).side, null)
  }
  for (const t_touch_s of [undefined, null, NaN, true, -.1, '0']) {
    const reading = readout({ ...pair, t_touch_s })
    assert.equal(reading.side, null)
    assert.equal(reading.unreliable, true)
  }
  for (const flag of ['camera_cuts', 'long_gap', 'unsupported_time_points', 'missing_time_origin', 'empty_sample']) {
    const reading = readout({ ...pair, diagnostics: { ...pair.diagnostics, temporal_flags: [flag] } })
    assert.equal(reading.side, null)
    assert.equal(frameTime(reading, 0, pair.window, 2), null)
  }
  for (const model_status of ['rejected', 'not_used', 'skipped_no_usable_observations']) {
    const reading = readout({ ...pair, diagnostics: { ...pair.diagnostics, model_status } })
    assert.deepEqual(reading.scores, [null, null])
    assert.equal(reading.kind, 'conflict')
  }
})

test('clip cadence, relative samples and unavailable weights remain distinct', () => {
  assert.equal(readout({ ...single, window: { fps: 60 } }).fps, null)
  assert.equal(readout({ ...single, attention: { fps: 60 } }).fps, 25)
  assert.equal(readout({ ...single, attention: { fps: 60 }, lights: {} }).fps, null)
  assert.deepEqual(readout({ ...pair, attention: { t: [.2, -.3, 0, 'bad'], w: [0, 1, null, .9] } }).samples,
    [{ t: -.3, w: 1 }, { t: 0, w: null }, { t: .2, w: 0 }])
  assert.deepEqual(readout({ ...pair, attention: { t: {}, w: true } }).samples, [])
  assert.deepEqual(reviewFlags({ avisos: 'flag', diagnostics: { flags: ['flag', null, false], temporal_flags: 'other' } }), ['flag', 'other'])
})

test('image navigation uses only supplied offsets inside the decoded window', () => {
  const reading = readout(pair)
  assert.deepEqual(decodedWindow(pair.window), { start: 5, end: 26 })
  assert.deepEqual(decodedWindow({ f0: 0, f1: 1 }), { start: 0, end: 1 })
  for (const f0 of [1, true, NaN, Infinity, 1.2, -1, '0', undefined]) assert.equal(decodedWindow({ f0, f1: 1 }), null)
  assert.equal(frameTime(reading, -15, pair.window, 2), .2)
  assert.equal(frameTime(reading, 0, pair.window, 2), .8)
  assert.equal(frameTime(reading, -16, pair.window, 2), null)
  assert.equal(frameTime(reading, 6, pair.window, 2), null)
  assert.equal(frameTime(reading, null, pair.window, 2), null)
  assert.equal(frameTime(reading, 0, pair.window, .4), null)
  assert.equal(frameTime(reading, -1, {}, 2), null)
  assert.equal(frameTime(reading, -2, { f0: 0, f1: 19 }, 2), null)
  assert.equal(frameTime(reading, 1, { f0: 21, f1: 24 }, 2), null)
  assert.equal(frameTime({ ...reading, unreliable: true }, -1, pair.window, 2), null)
  assert.deepEqual(evidenceFrames({ frame_png: 'data:image/jpeg;base64,?', frames_png: [{ offset: 1, png: 'data:image/svg+xml;base64,abcd' }] }), [])
  const png = 'data:image/jpeg;base64,test'
  assert.deepEqual(evidenceFrames({ frame_png: png, frames_png: [null, { offset: true, png }, { offset: 0, png }, { offset: 1, png: 'https://example.invalid/frame' }] }),
    [{ offset: null, png }, { offset: 0, png }])
})
