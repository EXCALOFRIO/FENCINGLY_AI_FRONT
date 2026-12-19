import { test } from 'node:test'
import assert from 'node:assert/strict'
import { boundedStep, clock, inClip, loopRange, positive, reviewTime } from '../src/components/review-time.ts'

test('media bounds and the localized millisecond clock', () => {
  for (const bad of [NaN, -1, 0, null, Infinity, true, '25', undefined]) assert.equal(positive(bad), false)
  for (const bad of [NaN, -1, 3.1, Infinity, true, '0', undefined]) assert.equal(inClip(bad, 3), false)
  assert.equal(inClip(0, 2), true)
  assert.equal(inClip(0, null), false)
  assert.equal(boundedStep(.01, -.04, 2), 0)
  assert.equal(boundedStep(1.98, .04, 2), 2)
  assert.equal(clock(null, 'it'), '—')
  assert.equal(clock(Number.MAX_VALUE, 'es'), '—')
  assert.equal(clock(0, 'it'), '00:00,000')
  assert.equal(clock(59.9997, 'en'), '01:00.000')
  assert.equal(clock(3600.125, 'es'), '01:00:00,125')
})

test('invalid evidence is never moved to a clip edge', () => {
  assert.equal(reviewTime(1, -.25, 2), .75)
  assert.equal(reviewTime(.1, -.25, 2), null)
  assert.equal(reviewTime(3, -2, 2), null)
  assert.equal(reviewTime(null, .5, 2), null)
  assert.equal(reviewTime(2, NaN, 3), null)
  assert.deepEqual(loopRange(0, 1, 1), { start: 0, end: 1 })
  assert.equal(loopRange(.5, .5, 1), null)
  assert.equal(loopRange(0, 2, 1), null)
})
