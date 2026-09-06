import { useMemo, useSyncExternalStore } from 'react'
import { catalogTranslation, knownTextTranslation } from './i18n/catalog'
import { termAliases, termMessages, unitMessages } from './i18n/terms'
import type { Locale, LocalizedText, Message } from './i18n/types'

export type { Locale, LocalizedText } from './i18n/types'
export const LOCALES = ['en', 'es', 'it'] as const
export const LANGUAGE_NAMES: Readonly<Record<Locale, string>> = { en: 'English', es: 'Español', it: 'Italiano' }
export const STORAGE_KEY = 'fencingly-locale'
const TAGS: Readonly<Record<Locale, string>> = { en: 'en-GB', es: 'es-ES', it: 'it-IT' }
export const isLocale = (value: unknown): value is Locale => value === 'en' || value === 'es' || value === 'it'
export const normalizeLocale = (value: unknown): Locale => isLocale(value) ? value : 'en'

type Snapshot = Readonly<{ locale: Locale; persistent: boolean }>
const serverSnapshot: Snapshot = { locale: 'en', persistent: true }
const listeners = new Set<() => void>()
let snapshot: Snapshot = serverSnapshot
let storageWarningReported = false

function storageUnavailable() {
  if (storageWarningReported) return
  storageWarningReported = true
  console.warn('[FENCINGLY i18n] Language storage is unavailable. The selection will last only for this session.')
}

if (typeof window !== 'undefined') {
  try { snapshot = { locale: normalizeLocale(window.localStorage.getItem(STORAGE_KEY)), persistent: true } }
  catch { snapshot = { locale: 'en', persistent: false }; storageUnavailable() }
}

function applyLocale() {
  if (typeof document !== 'undefined') document.documentElement.lang = snapshot.locale
}

function publish(next: Locale, persistent: boolean) {
  const changed = snapshot.locale !== next || snapshot.persistent !== persistent
  if (changed) snapshot = { locale: next, persistent }
  applyLocale()
  if (changed) listeners.forEach(listener => listener())
}

applyLocale()
export const getLocale = (): Locale => snapshot.locale
export const getLocalePersistence = () => snapshot.persistent
export const localeTag = (language: Locale = getLocale()) => TAGS[normalizeLocale(language)]

export function setLocale(next: Locale) {
  const selected = normalizeLocale(next)
  let persistent = false
  if (typeof window !== 'undefined') {
    try { window.localStorage.setItem(STORAGE_KEY, selected); persistent = true }
    catch { storageUnavailable() }
  }
  publish(selected, persistent)
}

function onStorage(event: StorageEvent) {
  if (event.key !== STORAGE_KEY && event.key !== null) return
  try { if (event.storageArea && event.storageArea !== window.localStorage) return }
  catch { storageUnavailable(); publish(snapshot.locale, false); return }
  publish(normalizeLocale(event.key === null ? null : event.newValue), true)
}

if (typeof window !== 'undefined') window.addEventListener('storage', onStorage)

export function subscribeLocale(listener: () => void) {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}

export interface MissingTranslation { locale: Locale; en: string; es?: string | null; kind: 'ui' | 'source' }
const missingTranslations = new Map<string, MissingTranslation>()
export const getMissingTranslations = (): MissingTranslation[] => [...missingTranslations.values()]
export const clearMissingTranslations = () => missingTranslations.clear()

function missing(entry: MissingTranslation) {
  const key = `${entry.locale}\0${entry.kind}\0${entry.en}\0${entry.es ?? ''}`
  if (missingTranslations.has(key)) return
  missingTranslations.set(key, entry)
  console.warn(`[FENCINGLY i18n] Missing ${entry.locale} translation (${entry.kind}): ${entry.en}`)
}

function translate(language: Locale, en: string, es: string, it?: string): string {
  if (language === 'en') return en
  if (language === 'es') return es
  if (it !== undefined && it !== '') return it
  const translated = catalogTranslation(en, language, es)
  if (translated !== undefined) return translated
  missing({ locale: language, en, es, kind: 'ui' })
  return en
}

export const tr = (en: string, es: string, it?: string): string => translate(getLocale(), en, es, it)
const select = (message: Message, language: Locale) => message[language === 'en' ? 0 : language === 'es' ? 1 : 2]

const owns = (object: object, key: string) => Object.prototype.hasOwnProperty.call(object, key)
const normalizeTerm = (value: string) => value.normalize('NFC').trim().toLowerCase()
const termIndex = new Map<string, Message>()
for (const [key, message] of Object.entries(termMessages)) {
  termIndex.set(key, message)
  for (const text of message) termIndex.set(normalizeTerm(text), message)
}

function knownTerm(value: string, language: Locale): string | undefined {
  const rawKey = normalizeTerm(value)
  const key = owns(termAliases, rawKey) ? termAliases[rawKey] : rawKey
  const message = termIndex.get(key)
  return message ? select(message, language) : knownTextTranslation(value, language)
}

export const term = (value: string): string => knownTerm(value, getLocale()) ?? value
const hasText = (value: unknown): value is string => typeof value === 'string' && value.length > 0
const neutralText = (value: string) => /^[\d\s.,:+\-−–—/()%=<>×°²³]*$/u.test(value) || /^(?:m|cm|mm|s|ms|min|h|kg|Hz|fps|px|deg|rad|m\/s|m\/s²|s\/clip|B|KiB|MiB|GiB)$/u.test(value) || /^[A-Z\d_-]+$/.test(value) || /^(?:https?:\/\/|\/|[A-Za-z]:[\\/])/.test(value) || /^[A-Za-z0-9_.:/\\-]+$/.test(value)

function originalText(value: string, sourceLanguage: Locale | undefined, language: Locale): string {
  const prefix = translate(language, 'Original source text', 'Texto original de la fuente', 'Testo originale della fonte')
  const names: Record<Locale, Message> = {
    en: ['English', 'inglés', 'inglese'], es: ['Spanish', 'español', 'spagnolo'], it: ['Italian', 'italiano', 'italiano'],
  }
  return `${prefix}${sourceLanguage ? ` (${select(names[sourceLanguage], language)})` : ''}: ${value}`
}

export interface LocalizedResult { text: string; original: boolean; language?: Locale }

function resolveText(value: LocalizedText | string | null | undefined, fallback: string, language: Locale): LocalizedResult {
  if (typeof value === 'string') {
    const translated = knownTerm(value, language)
    if (translated !== undefined) return { text: translated, original: false, language }
    return { text: value, original: !neutralText(value) }
  }
  const selected = value?.[language]
  if (hasText(selected)) return { text: selected, original: false, language }
  const english = value?.en
  if (hasText(english)) {
    const translated = catalogTranslation(english, language, value?.es) ?? knownTerm(english, language)
    if (translated !== undefined) return { text: translated, original: false, language }
  }
  for (const sourceLanguage of LOCALES) {
    const source = value?.[sourceLanguage]
    if (!hasText(source)) continue
    const translated = knownTerm(source, language)
    if (translated !== undefined) return { text: translated, original: false, language }
  }
  for (const sourceLanguage of LOCALES) {
    const source = value?.[sourceLanguage]
    if (!hasText(source)) continue
    if (neutralText(source)) return { text: source, original: false }
    missing({ locale: language, en: value?.en ?? source, es: value?.es, kind: 'source' })
    return { text: originalText(source, sourceLanguage, language), original: true, language: sourceLanguage }
  }
  return { text: knownTerm(fallback, language) ?? fallback, original: false }
}

export const localizedInfo = (value: LocalizedText | string | null | undefined, fallback = ''): LocalizedResult => resolveText(value, fallback, getLocale())
export const localized = (value: LocalizedText | string | null | undefined, fallback = ''): string => localizedInfo(value, fallback).text
export const sourceText = (value: string, sourceLanguage?: Locale): string => originalText(value, sourceLanguage, getLocale())
export const unitLabel = (unit?: string | null): string => unit && owns(unitMessages, unit) ? select(unitMessages[unit], getLocale()) : unit ?? ''

const fractionDigits = (value: number) => Number.isFinite(value) ? Math.max(0, Math.min(20, Math.trunc(value))) : 2
const numberFormatters = new Map<string, Intl.NumberFormat>()
function formatNumber(value: number | null | undefined, digits: number, language: Locale, options?: Intl.NumberFormatOptions): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return translate(language, 'n/a', 'n/d', 'n/d')
  const settings = { maximumFractionDigits: fractionDigits(digits), ...options }
  const key = JSON.stringify([language, Object.keys(settings).sort().map(name => [name, settings[name as keyof Intl.NumberFormatOptions]])])
  let formatter = numberFormatters.get(key)
  if (!formatter) {
    formatter = new Intl.NumberFormat(localeTag(language), settings)
    if (numberFormatters.size >= 128) numberFormatters.delete(numberFormatters.keys().next().value!)
    numberFormatters.set(key, formatter)
  }
  return formatter.format(value)
}

export const numberLabel = (value: number | null | undefined, digits = 2, options?: Intl.NumberFormatOptions): string => formatNumber(value, digits, getLocale(), options)
export const percentLabel = (value: number | null | undefined, digits = 1): string => numberLabel(value, digits, { style: 'percent' })

function pluralText(value: number | null | undefined, one: LocalizedText | string, other: LocalizedText | string, language: Locale): string {
  const singular = typeof value === 'number' && Number.isFinite(value) && new Intl.PluralRules(localeTag(language)).select(value) === 'one'
  const form = singular ? one : other
  return typeof form === 'string' ? knownTerm(form, language) ?? form : resolveText(form, '', language).text
}

export const pluralLabel = (value: number | null | undefined, one: LocalizedText | string, other: LocalizedText | string): string => pluralText(value, one, other, getLocale())
export const countedLabel = (value: number | null | undefined, one: LocalizedText | string, other: LocalizedText | string): string => `${numberLabel(value, 0)} ${pluralLabel(value, one, other)}`

function formatDate(value: string | number | Date | null | undefined, options: Intl.DateTimeFormatOptions | undefined, language: Locale): string {
  if (value == null || value === '') return translate(language, 'Date not supplied', 'Fecha no informada', 'Data non fornita')
  const dateOnly = typeof value === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(value)
  if (typeof value === 'string') {
    const match = /^(\d{4})-(\d{2})-(\d{2})(?:$|[T ])/.exec(value)
    if (match) {
      const check = new Date(`${match[1]}-${match[2]}-${match[3]}T00:00:00Z`)
      if (!Number.isFinite(check.getTime()) || check.getUTCFullYear() !== Number(match[1]) || check.getUTCMonth() + 1 !== Number(match[2]) || check.getUTCDate() !== Number(match[3])) return value
    }
  }
  const date = value instanceof Date ? value : new Date(value)
  if (!Number.isFinite(date.getTime())) return typeof value === 'string' ? value : translate(language, 'Date not supplied', 'Fecha no informada', 'Data non fornita')
  return new Intl.DateTimeFormat(localeTag(language), { ...(options ?? { day: '2-digit', month: 'short', year: 'numeric' }), ...(dateOnly ? { timeZone: 'UTC' } : {}) }).format(date)
}

export const dateTimeLabel = (value: string | number | Date | null | undefined, options?: Intl.DateTimeFormatOptions): string => formatDate(value, options, getLocale())
export function monthYearLabel(year?: number | null, month?: number | null): string {
  if (typeof year !== 'number' || !Number.isInteger(year) || year < 1 || year > 9999 || month != null && (!Number.isInteger(month) || month < 1 || month > 12)) return tr('Not supplied', 'No informado', 'Non fornito')
  if (month == null) return String(year)
  return dateTimeLabel(`${String(year).padStart(4, '0')}-${String(month).padStart(2, '0')}-01`, { month: 'long', year: 'numeric', timeZone: 'UTC' })
}

export function readableError(error: string): string {
  const exact = knownTerm(error, getLocale())
  if (exact !== undefined) return exact
  if (/\b(?:413|too[_ -]?large|exceeds?[^.]*limit|demasiado grande)\b/i.test(error)) return tr('The file exceeds the allowed upload size. Choose a smaller archive.', 'El archivo supera el tamaño de subida permitido. Elige un archivo más pequeño.', 'Il file supera la dimensione di caricamento consentita. Scegli un archivio più piccolo.')
  if (/\b(?:404|not found|no encontrad[oa])\b/i.test(error)) return tr('This analysis is not available on the connected server yet.', 'Este análisis todavía no está disponible en el servidor conectado.', 'Questa analisi non è ancora disponibile sul server collegato.')
  if (/abort|cancel/i.test(error)) return tr('The request was cancelled.', 'Se canceló la solicitud.', 'La richiesta è stata annullata.')
  if (/schema|contract|contrato|payload/i.test(error)) return tr('The server returned data that does not match the analysis contract.', 'El servidor devolvió datos que no coinciden con el contrato de análisis.', 'Il server ha restituito dati non conformi al contratto dell’analisi.')
  if (/network|failed to fetch|fetch failed|fetcherror|error de red|connection|conexión|workspace_network_error/i.test(error)) return tr('The server could not be reached. Check your connection and try again.', 'No se pudo conectar con el servidor. Comprueba la conexión y reinténtalo.', 'Impossibile raggiungere il server. Controlla la connessione e riprova.')
  return tr('The request could not be completed. Try again or inspect the source details.', 'No se pudo completar la solicitud. Reinténtalo o consulta los detalles de la fuente.', 'Impossibile completare la richiesta. Riprova o consulta i dettagli della fonte.')
}

export function useI18n() {
  const current = useSyncExternalStore(subscribeLocale, () => snapshot, () => serverSnapshot)
  return useMemo(() => ({
    locale: current.locale,
    persistent: current.persistent,
    t: (en: string, es: string, it?: string) => translate(current.locale, en, es, it),
    text: (value: LocalizedText | string | null | undefined, fallback = '') => resolveText(value, fallback, current.locale).text,
    textInfo: (value: LocalizedText | string | null | undefined, fallback = '') => resolveText(value, fallback, current.locale),
    term: (value: string) => knownTerm(value, current.locale) ?? value,
    number: (value: number | null | undefined, digits = 2, options?: Intl.NumberFormatOptions) => formatNumber(value, digits, current.locale, options),
    date: (value: string | number | Date | null | undefined, options?: Intl.DateTimeFormatOptions) => formatDate(value, options, current.locale),
    plural: (value: number | null | undefined, one: LocalizedText | string, other: LocalizedText | string) => pluralText(value, one, other, current.locale),
    setLocale,
  }), [current])
}
