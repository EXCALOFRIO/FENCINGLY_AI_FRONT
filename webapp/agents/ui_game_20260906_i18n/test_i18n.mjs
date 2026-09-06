import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { stripTypeScriptTypes } from 'node:module'
import { dirname, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { spawnSync } from 'node:child_process'
import vm from 'node:vm'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..')
const src = resolve(root, 'webapp_react/frontend/src')
const compiled = new Map()
let assertions = 0
const eq = (actual, expected, message) => { assert.equal(actual, expected, message); assertions++ }
const ok = (value, message) => { assert.ok(value, message); assertions++ }

if (!vm.SourceTextModule || !stripTypeScriptTypes) {
  throw new Error('Run with Node 22.13+ and --experimental-vm-modules. No dependency installation is needed.')
}

async function environment(initial = null, options = {}) {
  const warnings = []
  const hooks = []
  const data = new Map(initial == null ? [] : [['fencingly-locale', initial]])
  const storage = {
    getItem(key) { if (options.readDenied) throw new Error('storage blocked'); return data.get(key) ?? null },
    setItem(key, value) { if (options.writeDenied) throw new Error('storage blocked'); data.set(key, String(value)) },
  }
  const eventListeners = new Map()
  const document = { documentElement: { lang: '' } }
  const globals = {
    console: { ...console, warn: (...args) => warnings.push(args.join(' ')) },
    Intl: options.intl ?? Intl,
    Date,
    URL,
    URLSearchParams,
    navigator: { language: 'es-ES', languages: ['es-ES', 'it-IT'] },
    fetch() { throw new Error('Network is forbidden in these tests') },
    XMLHttpRequest() { throw new Error('Network is forbidden in these tests') },
  }
  if (!options.server) {
    globals.document = document
    globals.window = { localStorage: storage, addEventListener: (event, listener) => eventListeners.set(event, listener) }
  }
  const context = vm.createContext(globals)
  const modules = new Map()
  const react = new vm.SyntheticModule(['useMemo', 'useSyncExternalStore'], function () {
    this.setExport('useMemo', factory => factory())
    this.setExport('useSyncExternalStore', (subscribe, getSnapshot, getServerSnapshot) => {
      hooks.push({ subscribe, getSnapshot, getServerSnapshot })
      return options.server ? getServerSnapshot() : getSnapshot()
    })
  }, { context, identifier: 'test:react-hooks' })

  async function load(path) {
    if (modules.has(path)) return modules.get(path)
    let code = compiled.get(path)
    if (!code) {
      code = stripTypeScriptTypes(await readFile(path, 'utf8'), { mode: 'strip', sourceUrl: pathToFileURL(path).href })
      compiled.set(path, code)
    }
    const module = new vm.SourceTextModule(code, { context, identifier: pathToFileURL(path).href })
    modules.set(path, module)
    await module.link(async (specifier, referencing) => {
      if (specifier === 'react') return react
      if (!specifier.startsWith('.')) throw new Error(`Unexpected dependency: ${specifier}`)
      const target = resolve(dirname(fileURLToPath(referencing.identifier)), specifier)
      return load(target.endsWith('.ts') ? target : `${target}.ts`)
    })
    return module
  }

  async function library(name) {
    const module = await load(resolve(src, `lib/${name}.ts`))
    if (module.status !== 'evaluated') await module.evaluate()
    return module.namespace
  }
  const api = await library('i18n')
  return { api, library, data, storage, document, warnings, hooks, options, dispatch: event => eventListeners.get('storage')?.(event) }
}

const defaultEnv = await environment()
eq(defaultEnv.api.getLocale(), 'en', 'A new browser defaults to English even when navigator prefers Spanish')
eq(defaultEnv.document.documentElement.lang, 'en')
eq(defaultEnv.api.localeTag(), 'en-GB')
for (const invalid of ['', 'fr', 'es-ES', 'it-IT', 'IT', 'undefined', '0']) {
  const env = await environment(invalid)
  eq(env.api.getLocale(), 'en', `Invalid stored locale: ${invalid}`)
  eq(env.document.documentElement.lang, 'en')
}
for (const [locale, tag] of [['en', 'en-GB'], ['es', 'es-ES'], ['it', 'it-IT']]) {
  const env = await environment(locale)
  eq(env.api.getLocale(), locale)
  eq(env.api.localeTag(), tag)
  eq(env.document.documentElement.lang, locale)
}

const { api, library } = defaultEnv
let notifications = 0
const unsubscribe = api.subscribeLocale(() => { notifications++ })
api.setLocale('it')
eq(api.getLocale(), 'it')
eq(defaultEnv.data.get(api.STORAGE_KEY), 'it')
eq(defaultEnv.document.documentElement.lang, 'it')
eq(notifications, 1)
api.setLocale('it')
eq(notifications, 1, 'Unchanged snapshots do not cause redundant renders')
defaultEnv.dispatch({ key: 'other', newValue: 'es', storageArea: defaultEnv.storage })
eq(api.getLocale(), 'it')
defaultEnv.dispatch({ key: api.STORAGE_KEY, newValue: 'es', storageArea: {} })
eq(api.getLocale(), 'it', 'sessionStorage events must not change the interface language')
defaultEnv.dispatch({ key: api.STORAGE_KEY, newValue: 'es', storageArea: defaultEnv.storage })
eq(api.getLocale(), 'es')
eq(defaultEnv.document.documentElement.lang, 'es')
defaultEnv.dispatch({ key: api.STORAGE_KEY, newValue: 'invalid', storageArea: defaultEnv.storage })
eq(api.getLocale(), 'en')
api.setLocale('it')
defaultEnv.dispatch({ key: null, newValue: null, storageArea: defaultEnv.storage })
eq(api.getLocale(), 'en', 'Clearing localStorage restores the English default')
api.setLocale('invalid-runtime-value')
eq(api.getLocale(), 'en')
eq(defaultEnv.data.get(api.STORAGE_KEY), 'en')
unsubscribe()
const oldNotifications = notifications
defaultEnv.dispatch({ key: api.STORAGE_KEY, newValue: 'it', storageArea: defaultEnv.storage })
eq(api.getLocale(), 'it', 'Storage synchronization does not depend on a mounted subscriber')
eq(notifications, oldNotifications)

const denied = await environment('es', { readDenied: true, writeDenied: true })
eq(denied.api.getLocale(), 'en')
eq(denied.api.getLocalePersistence(), false)
denied.api.setLocale('it')
eq(denied.api.getLocale(), 'it')
eq(denied.document.documentElement.lang, 'it')
eq(denied.api.useI18n().persistent, false)
eq(denied.warnings.length, 1, 'Storage failure is reported, not silently presented as saved')
denied.options.writeDenied = false
denied.api.setLocale('it')
eq(denied.api.useI18n().persistent, true)
const server = await environment(null, { server: true })
eq(server.api.getLocale(), 'en')
eq(server.api.useI18n().t('Settings', 'Ajustes'), 'Settings')

api.setLocale('en')
const enHook = api.useI18n()
eq(defaultEnv.hooks.at(-1).subscribe, api.subscribeLocale)
eq(defaultEnv.hooks.at(-1).getServerSnapshot().locale, 'en')
api.setLocale('it')
const itHook = api.useI18n()
eq(itHook.locale, 'it')
eq(itHook.t('Settings', 'Ajustes'), 'Impostazioni')
eq(itHook.t('Settings', 'Ajustes', 'Preferenze esplicite'), 'Preferenze esplicite', 'Explicit triples win over a legacy catalog entry')
eq(enHook.t('Settings', 'Ajustes'), 'Settings', 'Hook functions are bound to their reactive snapshot')
eq(enHook.text({ en: 'Guard width', es: 'Anchura de guardia' }), 'Guard width')
eq(itHook.text({ en: 'Guard width', es: 'Anchura de guardia' }), 'Ampiezza della guardia')

const inventory = spawnSync('python', ['-B', resolve(root, 'agents/ui_game_20260906_i18n/audit_i18n.py'), '--inventory', 'all', '--json', '--limit', '100000'], { encoding: 'utf8', cwd: root, maxBuffer: 8 * 1024 * 1024 })
if (inventory.status !== 0) throw new Error(inventory.stderr || inventory.stdout)
const entries = JSON.parse(inventory.stdout)
const frontend = entries.filter(entry => entry.kind !== 'backend')
const backend = entries.filter(entry => entry.kind === 'backend')
const catalog = await library('i18n/catalog')
const metrics = await library('i18n/analysis-metrics')
const texts = await library('i18n/analysis-messages')
const terms = await library('i18n/terms')
const evidence = await library('evidence')
const format = await library('format')
const fie = await library('fie')
const flags = await library('flags')
const countries = await library('i18n/countries')
const spanishWords = /\b(?:ajustes|buscar|tiradores?|tocados?|cargando|reintentar|fotogramas?|archivo|archivos|izquierda|derecha|desconocido|desconocida|subiendo|guardado|muestra\s+insuficiente|sin\s+(?:modelo|soporte|datos))\b/iu
api.clearMissingTranslations()

for (const language of ['en', 'es', 'it']) {
  api.setLocale(language)
  const hook = api.useI18n()
  for (const entry of frontend) {
    const { en, es, it, path, line } = entry
    const expected = language === 'en' ? en : language === 'es' ? es : it ?? catalog.catalogTranslation(en, 'it', es)
    ok(expected !== undefined && expected !== '', `${path}:${line}: missing ${language} text for ${en}`)
    eq(api.tr(en, es, it ?? undefined), expected, `${path}:${line}: tr`)
    eq(hook.t(en, es, it ?? undefined), expected, `${path}:${line}: hook t`)
    if (language === 'en') ok(!spanishWords.test(expected), `${path}:${line}: Spanish literal in English UI: ${expected}`)
  }
}
eq(api.getMissingTranslations().length, 0, 'All currently detected UI keys resolve without hiding missing-key errors')

const fill = (text, values) => text.replace(/\{(side|count|minimum)\}/g, (_, key) => values[key])
const numericTokens = text => (text.match(/\d+(?:[.,]\d+)?/g) ?? []).map(token => token.replace(',', '.')).sort()
for (const language of ['en', 'es', 'it']) {
  api.setLocale(language)
  for (const entry of backend) {
    for (const values of [{ side: 'L', count: '0', minimum: '30' }, { side: 'R', count: '1', minimum: '30' }, { side: 'L', count: '123456', minimum: '200000' }]) {
      const en = fill(entry.en, values)
      const es = fill(entry.es, values)
      const source = Object.freeze({ en, es, value: null, unit: 'm/s', key: 'metric_id_17', n: 0 })
      const result = api.localized(source)
      const expected = language === 'en' ? en : language === 'es' ? es : catalog.catalogTranslation(en, language, es)
      ok(expected !== undefined, `${entry.path}:${entry.line}: missing structured ${language}: ${en}`)
      eq(result, expected, `${entry.path}:${entry.line}: structured fallback`)
      eq(source.value, null)
      eq(source.n, 0)
      eq(source.unit, 'm/s')
      eq(source.key, 'metric_id_17')
      assert.deepEqual(numericTokens(result), numericTokens(en), `Numbers changed in ${en}`)
      assertions++
      if (language === 'en') {
        eq(api.localized({ es }), en, `${entry.path}:${entry.line}: Spanish-only structured source must resolve to English`)
        ok(!spanishWords.test(result), 'Spanish leaked from a known structured definition into English')
      }
    }
  }
}
eq(api.getMissingTranslations().length, 0, 'Metric definitions and deterministic templates have no unresolved keys')
eq(metrics.analysisMetricMessages.length, 102, 'All 49 metric labels and definitions plus four group labels are represented')
eq(texts.analysisTemplateMessages.length, 11)
for (const [key, message] of Object.entries(terms.termMessages)) {
  for (const [index, language] of ['en', 'es', 'it'].entries()) {
    api.setLocale(language)
    eq(api.term(key), message[index], `Term: ${key}`)
  }
}
for (const [key, message] of Object.entries(terms.unitMessages)) {
  for (const [index, language] of ['en', 'es', 'it'].entries()) {
    api.setLocale(language)
    eq(api.unitLabel(key), message[index], `Unit label: ${key}`)
  }
}

for (const [language, tag] of [['en', 'en-GB'], ['es', 'es-ES'], ['it', 'it-IT']]) {
  api.setLocale(language)
  for (const value of [0, -0, 1.5, -0.125, 12345.67]) eq(api.numberLabel(value, 2), new Intl.NumberFormat(tag, { maximumFractionDigits: 2 }).format(value))
  for (const value of [null, undefined, NaN, Infinity, -Infinity, '0']) eq(api.numberLabel(value), language === 'en' ? 'n/a' : 'n/d')
  eq(format.pct(0.125, 1), new Intl.NumberFormat(tag, { maximumFractionDigits: 1, style: 'percent' }).format(0.125))
  eq(format.pct(null), language === 'en' ? 'n/a' : 'n/d')
  eq(format.signed(-0.125, 1), `-${new Intl.NumberFormat(tag, { maximumFractionDigits: 1 }).format(12.5)} pts`)
  eq(evidence.countLabel(0), '0')
  eq(evidence.countLabel(-1), language === 'en' ? 'n/a' : 'n/d')
  eq(evidence.scoreLabel(null, 0), `${language === 'en' ? 'n/a' : 'n/d'}–0`)
  eq(evidence.officialScoreLabel(' 0 '), '0')
  eq(evidence.clipOutcome({ won: false, touch: null }), 'unknown', 'Unknown outcome is not a loss')
  for (const token of ['m', 'm/s', 's', 'deg', '°', '%', 'GiB', 'L', 'R', 'FIE', '0', '0–0', 'metric_id_17', '__proto__', 'constructor']) {
    eq(api.unitLabel(token), token, `Do not translate a symbol or unknown unit: ${token}`)
    eq(api.localized(token), token, `Do not translate a numeric literal, symbol or ID: ${token}`)
  }
  eq(api.unitLabel(null), '')
  eq(api.localized(null), '')
  eq(api.term('Alice VOLPI'), 'Alice VOLPI', 'A proper name is not invented or translated')
  const one = { en: 'clip', es: 'clip', it: 'clip' }
  const other = { en: 'clips', es: 'clips', it: 'clip' }
  eq(api.countedLabel(1, one, other), '1 clip')
  eq(api.countedLabel(0, one, other), language === 'it' ? '0 clip' : '0 clips')
  eq(api.countedLabel(null, one, other), `${language === 'en' ? 'n/a' : 'n/d'} ${language === 'it' ? 'clip' : 'clips'}`)
  eq(api.pluralLabel(1.5, 'single', 'multiple'), 'multiple')
  const validDate = '2024-02-29'
  const expectedDate = new Intl.DateTimeFormat(tag, { day: '2-digit', month: 'short', year: 'numeric', timeZone: 'UTC' }).format(new Date(`${validDate}T00:00:00Z`))
  eq(api.dateTimeLabel(validDate), expectedDate)
  eq(evidence.dateLabel(validDate), expectedDate)
  eq(evidence.dateLabel(`${validDate}T23:30:00-05:00`), expectedDate, 'A source calendar date must not move to the following day')
  eq(api.dateTimeLabel('2026-02-30'), '2026-02-30', 'An invalid source date is not normalized into an invented date')
  eq(evidence.dateLabel('2026-02-30T12:00:00Z'), '2026-02-30T12:00:00Z')
  eq(api.dateTimeLabel(null), api.tr('Date not supplied', 'Fecha no informada'))
  eq(api.monthYearLabel(2026, 9), new Intl.DateTimeFormat(tag, { month: 'long', year: 'numeric', timeZone: 'UTC' }).format(new Date('2026-09-01T00:00:00Z')))
  eq(api.monthYearLabel(2026, null), '2026', 'Missing month does not invent January')
  eq(api.monthYearLabel(2026, 13), api.tr('Not supplied', 'No informado'), 'Invalid month does not invent a later year')
  eq(api.monthYearLabel(2026, 0), api.tr('Not supplied', 'No informado'))
  eq(api.monthYearLabel(null, 9), api.tr('Not supplied', 'No informado'))
  eq(fie.fieLabel('phase', 'constructor'), 'constructor')
  eq(fie.fieLabel('constructor', 'phase'), 'phase')
  eq(fie.fieWarning('constructor'), `${api.tr('Source note', 'Nota de la fuente')}: constructor`)
  eq(fie.fieLabel('type', 'I'), api.tr('Individual', 'Individual'))
  eq(evidence.officialFormatLabel('I'), api.tr('Individual', 'Individual'))
  eq(evidence.formatLabel('constructor'), 'constructor')
  ok(fie.fieWarning('season_not_calendar_year').length > 0)
  eq(api.readableError('error de red'), api.term('workspace_network_error'))
  eq(api.readableError('cancelado'), api.term('workspace_request_cancelled'))
  eq(api.readableError('Model bundle exceeds the upload limit'), api.term('model_upload_too_large'))
  eq(api.readableError('Empty bundle'), api.term('empty_bundle'))
  ok(api.readableError('registered record rejected') !== api.term('workspace_network_error'), 'The substring red is not a network failure')
  eq(flags.countryName('ITA'), new Intl.DisplayNames([tag], { type: 'region' }).of('IT'))
  eq(flags.countryName('USA'), new Intl.DisplayNames([tag], { type: 'region' }).of('US'))
}

let formatterConstructions = 0
const countedIntl = Object.create(Intl)
Object.defineProperty(countedIntl, 'NumberFormat', { value: class extends Intl.NumberFormat { constructor(...args) { super(...args); formatterConstructions++ } } })
const formatterEnv = await environment('en', { intl: countedIntl })
for (let index = 0; index < 40; index++) eq(formatterEnv.api.numberLabel(1234.5), '1,234.5')
eq(formatterConstructions, 1, 'Chart readouts reuse a locale/options formatter instead of allocating each render')
formatterEnv.api.setLocale('it')
eq(formatterEnv.api.numberLabel(1234.5), new Intl.NumberFormat('it-IT', { maximumFractionDigits: 2 }).format(1234.5))
eq(formatterConstructions, 2, 'Locale changes get a separate formatter')
formatterEnv.api.numberLabel(1.2345, 3)
eq(formatterConstructions, 3, 'Precision remains part of the formatter key')
formatterEnv.api.numberLabel(null)
eq(formatterConstructions, 3, 'Missing values do not allocate or fabricate a formatter result')
for (let index = 0; index < 140; index++) formatterEnv.api.numberLabel(index, 8, { minimumIntegerDigits: 1 + index % 20, minimumFractionDigits: Math.floor(index / 20) })
const beforeEvictedRead = formatterConstructions
formatterEnv.api.numberLabel(1234.5)
eq(formatterConstructions, beforeEvictedRead + 1, 'Formatter storage is bounded and evicts old configurations')

const withoutDisplayNames = Object.create(Intl)
Object.defineProperty(withoutDisplayNames, 'DisplayNames', { value: undefined })
const fallbackCountries = await environment('en', { intl: withoutDisplayNames })
const fallbackFlags = await fallbackCountries.library('flags')
for (const [index, language] of ['en', 'es', 'it'].entries()) {
  fallbackCountries.api.setLocale(language)
  for (const [code, names] of Object.entries(countries.countryMessages)) eq(fallbackFlags.countryName(code), names[index], `${code}: offline DisplayNames fallback`)
}
eq(fallbackFlags.countryName('unrecognized', 'Published identity'), 'Published identity')

api.setLocale('en')
api.clearMissingTranslations()
const opaque = 'Nota inédita de una fuente original'
const original = api.localizedInfo({ es: opaque })
ok(original.original)
eq(original.language, 'es')
eq(original.text, `Original source text (Spanish): ${opaque}`)
eq(api.localizedInfo('Literal source document').original, true)
eq(api.localized(opaque), opaque, 'Unlabelled source strings stay verbatim; their renderer must identify the original source')
eq(api.sourceText(opaque, 'es'), `Original source text (Spanish): ${opaque}`)
eq(api.localizedInfo('FIE').original, false)
eq(api.term('masculino'), 'Men')
eq(api.term('FEMENINO'), 'Women')
eq(api.localized({ es: 'Ajustes' }), 'Settings')
eq(api.localized({ it: 'Impostazioni' }), 'Settings')
api.setLocale('it')
eq(api.localized({ en: 'Opaque source sentence', es: opaque }), 'Testo originale della fonte (inglese): Opaque source sentence')
const beforeMissing = api.getMissingTranslations().length
eq(api.tr('Deliberately missing audit key', 'Clave ausente de auditoría'), 'Deliberately missing audit key')
eq(api.getMissingTranslations().length, beforeMissing + 1)
api.tr('Deliberately missing audit key', 'Clave ausente de auditoría')
eq(api.getMissingTranslations().length, beforeMissing + 1, 'A missing UI key is recorded once, not suppressed')
ok(defaultEnv.warnings.some(message => message.includes('Missing it translation (ui): Deliberately missing audit key')))

const settings = await readFile(resolve(src, 'components/Settings.tsx'), 'utf8')
const client = await readFile(resolve(src, 'lib/api.ts'), 'utf8')
const workspace = await readFile(resolve(src, 'lib/workspace.ts'), 'utf8')
const importer = await readFile(resolve(src, 'components/WorkspaceImporter.tsx'), 'utf8')
const transfers = await readFile(resolve(root, 'webapp_react/transfers.py'), 'utf8')
ok(settings.includes('LOCALES.map(language =>'))
ok(settings.includes('type="radio"') && settings.includes('checked={locale === language}') && settings.includes('onChange={() => setLocale(language)}'))
ok(settings.includes('<fieldset') && settings.includes('<legend') && settings.includes('lang={language}'))
ok(settings.includes('LANGUAGE_NAMES[language]') && settings.includes('aria-describedby={`${id}-language-note`}'))
ok(settings.includes('busy || workspaceBusy || activationPending'), 'Model controls retain the activation lock')
ok(settings.includes("uploadFile<ModelResponse>('/api/bundle', file, setProg"), 'Model uses the existing FormData upload client')
ok(client.includes('new FormData()') && client.includes("fd.append('file', file, file.name)"))
ok(workspace.includes('MAX_WORKSPACE_BYTES = 1024 ** 3'))
ok(workspace.includes('xhr.send(file)') && workspace.includes("'application/octet-stream'"))
ok(transfers.includes('MAX_MODEL_UPLOAD = 128 * 1024 ** 2') && transfers.includes('MAX_WORKSPACE_UPLOAD = 1024 ** 3'))
ok(importer.includes('prepareWorkspace(file') && importer.includes('activateWorkspace(prepared.import_id)'), 'Prepare and explicit activation remain separate')
ok(settings.includes('128 MiB (134,217,728 bytes)'), 'The model hint matches the server byte limit')
ok(settings.includes('role="status"') && settings.includes('disabled={modelLocked}'))

console.log(`PASS: ${assertions} focused i18n assertions; ${frontend.length} frontend pairs; ${backend.length} structured pairs; ${Object.keys(countries.countryMessages).length} country fallbacks.`)
console.log('Executed source modules in memory with an isolated React-hook adapter. No network, server, browser, build, installed dependencies or numerical backend imports were used.')
console.log('Structured cross-language fallbacks are marked as original. Opaque documents and plain metadata stay verbatim; callers must retain their source labels. DOM/focus/visual verification is deferred.')
