// node --test tests/analysis.test.mjs
// Renderizado estático con las dependencias del frontend, sin navegador, red ni archivos de deportistas.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, resolve } from 'node:path'
import { compileFunction } from 'node:vm'
import * as icons from 'lucide-react'

const require = createRequire(import.meta.url)
const ts = require('typescript')
const { createElement: h } = require('react')
const { renderToStaticMarkup } = require('react-dom/server')
const src = resolve(import.meta.dirname, '../src')
const modules = new Map()
let params
let response

// Sólo sustituimos el router, la petición y el portal, que necesita un documento.
function load(path) {
  if (path.endsWith('.css')) return {}
  if (path === resolve(src, 'lib/swr')) return {
    useSWR: url => ({ data: url ? response(new URL(url, 'https://local.invalid')) : null, loading: false, error: null }),
  }
  if (modules.has(path)) return modules.get(path)
  const filename = existsSync(path + '.tsx') ? path + '.tsx' : path + '.ts'
  const { outputText } = ts.transpileModule(readFileSync(filename, 'utf8'), {
    fileName: filename,
    compilerOptions: { jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 },
  })
  function dependency(id) {
    if (id === 'lucide-react') return icons
    if (id === 'react-router-dom') return { useSearchParams: () => [params] }
    return id.startsWith('.') ? load(resolve(dirname(filename), id)) : require(id)
  }
  const exports = {}
  modules.set(path, exports)
  compileFunction(outputText, ['require', 'exports'], { filename })(dependency, exports)
  if (path === resolve(src, 'components/ui')) exports.Modal = () => null
  return exports
}

const Profile = load(resolve(src, 'components/analysis/ProfileAnalysis')).default
const { default: Calendar, Records } = load(resolve(src, 'components/analysis/FieExplorer'))
const { ChartTooltip, SelectField } = load(resolve(src, 'components/analysis/AnalysisUI'))
const { api } = load(resolve(src, 'lib/api'))
const name = 'Sample A'
const sample = { opponent: 'Sample B', tournament_id: 'Series 1', bout_id: 'B01' }
const scope = { weapon: 'unknown', gender: 'unknown', bout_format: 'individual_15', statistics_scope: 'individual' }
const other = { ...scope, bout_format: 'individual_5' }
const scopes = [scope, other].map(selection_filters => ({ selection_filters, selectable: true, available_metric_count: 1 }))
const metric = { key: 'time', label: 'Interval', unit: 's', value: 0, n: 1, status: 'estimated' }
function profile(filters) {
  return {
    schema: 'fencingly.analysis.v1', name, filters, by_scope: scopes,
    coverage: { registered_clips: 2, processed_clips: 1, bout_groups: 1, complete_bouts: 0 },
    outcomes: { known: 0, unknown: 1, won: 0, lost: 0, touches_for: null, touches_against: null },
    metric_groups: [{ id: 'footwork', label: 'Movement', metrics: [metric] }],
    actions: [], bouts: [],
  }
}
function renderProfile(query, reply = profile) {
  const requests = []
  params = new URLSearchParams(query)
  response = url => {
    const filters = Object.fromEntries(url.searchParams)
    requests.push(filters)
    return reply(filters)
  }
  const html = renderToStaticMarkup(h(Profile, { name, legacy: null }))
  return { requests, html }
}

test('native select keeps its label, disabled state and selected value', () => {
  const html = renderToStaticMarkup(h(SelectField, { label: 'Selection', value: '0', disabled: true },
    h('option', { value: '0' }, 'Selected')))
  assert.match(html, /<label[^>]* for="([^"]+)"[^>]*>.*<select[^>]* id="\1"/)
  assert.match(html, /disabled=""/)
  assert.match(html, /selected=""/)
  const tooltip = renderToStaticMarkup(h(ChartTooltip, { title: 'Labels', lines: [{ label: 'Count', value: 0 }] }))
  assert.match(tooltip, /Count<\/dt><dd[^>]*>0<\/dd>/)
})

test('automatic and explicit scopes retain sample filters and isolate the video namespace', () => {
  for (const dimensions of [{}, other]) {
    const { requests, html } = renderProfile({ ...sample, ...dimensions, video_clip: 'separate' })
    assert.deepEqual(requests, [sample, { ...scope, ...dimensions, ...sample }])
    assert.match(html, /data-metric-detail="time"/)
    assert.match(html, /profile-estimate-mark[^>]*>≈<\/span>0 /)
    for (const path of [api.fichaUrl(name, null, params), api.cardUrl(name, params)]) {
      const pdf = new URL(path, 'https://local.invalid').searchParams
      assert.deepEqual(Object.fromEntries(pdf), {
        tournament_id: sample.tournament_id, sample_opponent: sample.opponent, sample_bout_id: sample.bout_id, ...dimensions,
      })
    }
  }
})

test('all scopes keeps only counts and passes the same selection to PDF', () => {
  const { html, requests } = renderProfile({ ...sample, analysis_scope: 'all' })
  assert.deepEqual(requests, [sample])
  assert.doesNotMatch(html, /data-metric-detail|data-stature-estimate/)
  assert.match(html, /Processed clips/)
  assert.match(api.cardUrl(name, params), /analysis_scope=all/)
})

test('invalid identities, ignored filters and missing explicit scopes are visible errors', () => {
  for (const reply of [
    filters => ({ ...profile(filters), name: 'Sample B' }),
    filters => ({ ...profile(filters), schema: 'old' }),
    filters => ({ ...profile(filters), coverage: [] }),
    filters => ({ ...profile(filters), outcomes: true }),
    filters => profile(filters.bout_format ? sample : filters),
    filters => ({ ...profile(filters), by_scope: [] }),
    filters => ({ ...profile(filters), metric_scope: scope }),
  ]) {
    const { html } = renderProfile({ ...sample, ...other }, reply)
    assert.match(html, /role="alert"/)
    assert.doesNotMatch(html, /data-metric-detail/)
  }
})

test('a calibration reference cannot fill a missing height estimate', () => {
  const { html } = renderProfile({}, filters => ({
    ...profile(filters),
    stature: { schema: 'fencingly.stature.v1', value: null, n: 0, unit: 'm', reason: 'no_height_free_scale_support' },
    reference_height: { height_m: 1.73, source_kind: 'unverified' },
  }))
  assert.match(html, /data-stature-estimate[^>]*>.*?profile-value-unavailable/)
  assert.equal(html.split('1.73').length, 2)
  assert.match(html, /data-reference-role="calibration".*?1.73/)
})

const event = { season: 2026, competition_id: 123, tournament_id: 321, calendar_id: 55, type: 'I', category: 'S', name: 'Sample event' }
const eventQuery = { season: 2026, competition_id: 123, tournament_id: 321 }
const page = {
  schema: 'fencingly.fie.v1', event, counts: { entries: 8, results: 7 },
  record_page: { collection: 'bouts', offset: 0, limit: 50, total: 0, has_more: false, items: [] },
}
function renderFie(query, payload) {
  params = new URLSearchParams({ view: 'fie', ...query })
  response = () => payload
  return renderToStaticMarkup(h(Calendar))
}

test('calendar preserves competition and calendar identifiers and rejects mismatched filters', () => {
  const calendar = { schema: 'fencingly.fie.v1', kind: 'calendar', items: [event] }
  const html = renderFie({ season: 2026 }, calendar)
  assert.match(html, /data-competition-id="123" data-calendar-id="55"/)
  assert.match(renderFie({ season: 2026, type: 'T' }, calendar), /role="alert"/)
  assert.match(renderFie({ season: 2026 }, { ...calendar, items: [null] }), /role="alert"/)
  assert.match(renderFie({ season: 2026 }, { ...calendar, items: [], filters: { season: 2025 } }), /role="alert"/)
})

test('wrong tournament, collection and inconsistent pagination never render as an empty event', () => {
  for (const invalid of [
    { ...page, event: { ...event, tournament_id: 11 } },
    { ...page, record_page: { ...page.record_page, collection: 'entries' } },
    { ...page, record_page: { ...page.record_page, total: 1 } },
    { ...page, record_page: { ...page.record_page, has_more: true } },
    { ...page, record_page: { ...page.record_page, total: 1, items: [{ competition_id: 99, is_bye: true }] } },
  ]) assert.match(renderFie(eventQuery, invalid), /role="alert"/)
})

test('pool standings show published identities, preserving the namespace and ID fallback', () => {
  const row = { name: 'Pool entrant', nationality: 'ESP', rank: 2, matches: 5, victory: 4 }
  const entrant = { participant_id: 7, participant_namespace: 'fie_fencer', fenced_pool: true, row }
  const items = [entrant, { ...entrant, participant_id: 8, row: { name: false } }]
  const html = renderToStaticMarkup(h(Records, { page: { collection: 'pool_results', offset: 0, items } }))
  assert.match(html, /data-participant-namespace="fie_fencer">Pool entrant · Spain</)
  assert.match(html, /fie_fencer #8/)
  assert.match(html, /4 \/ 5/)
})

test('publication counts remain separate and a bye or invalid score never becomes a regular result', () => {
  const score = { participant_a: { id: 7, namespace: 'fie_fencer', name: 'Sample A' }, state: 'result', score_usable: true, score_a: 15, score_b: 0 }
  const items = [score, { ...score, is_bye: true, outcome_known: true, winner: 'a' }, { ...score, score_b: false }]
  const html = renderFie(eventQuery, { ...page, record_page: { ...page.record_page, total: items.length, items } })
  assert.match(html, /data-fie-count-discrepancy/)
  assert.equal(html.split('15–0').length, 2)
  assert.doesNotMatch(html, /Published winner/)
  assert.match(html, /Bye · not fenced/)
})
