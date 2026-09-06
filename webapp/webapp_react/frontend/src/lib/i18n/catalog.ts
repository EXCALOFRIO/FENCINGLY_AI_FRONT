import { analysisUiMessages } from './ui-analysis'
import { fieUiMessages } from './ui-fie'
import { shellUiMessages } from './ui-shell'
import { matchupUiMessages } from './ui-matchup'
import { profileUiMessages } from './ui-profile'
import { coachUiMessages } from './ui-coach'
import { termMessages, unitMessages } from './terms'
import { analysisMetricMessages } from './analysis-metrics'
import { analysisTextMessages, analysisTemplateMessages } from './analysis-messages'
import type { ItalianMessage, Locale, Message } from './types'

export const catalogMessages: ReadonlyArray<ItalianMessage | Message> = [
  ...analysisUiMessages,
  ...fieUiMessages,
  ...shellUiMessages,
  ...matchupUiMessages,
  ...profileUiMessages,
  ...coachUiMessages,
  ...analysisMetricMessages,
  ...analysisTextMessages,
  ...analysisTemplateMessages,
  ...Object.values(termMessages),
  ...Object.values(unitMessages),
  ['n/a', 'n/d', 'n/d'],
]

const english = new Map<string, Partial<Record<Locale, string>>>()
const sourceTexts = new Map<string, Set<string>>()
const contextual = new Map<string, Message>()

for (const message of catalogMessages) {
  const en = message[0]
  const values = english.get(en) ?? { en }
  values.it = message.length === 3 ? message[2] : message[1]
  if (message.length === 3) {
    values.es = message[1]
    contextual.set(`${en}\0${message[1]}`, message)
  }
  english.set(en, values)
  for (const source of message) {
    const matches = sourceTexts.get(source) ?? new Set<string>()
    matches.add(en)
    sourceTexts.set(source, matches)
  }
}

const escapePattern = (value: string) => value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
const templateMatchers = analysisTemplateMessages.flatMap(message => message.map(source => {
  const slots: string[] = []
  const pattern = source.split(/(\{(?:side|count|minimum)\})/g).map(part => {
    if (!/^\{(?:side|count|minimum)\}$/.test(part)) return escapePattern(part)
    const name = part.slice(1, -1)
    slots.push(name)
    return name === 'side' ? '([LR])' : '(0|[1-9]\\d*)'
  }).join('')
  return { pattern: new RegExp(`^${pattern}$`), slots, message }
}))

function templateTranslation(value: string, language: Locale): string | undefined {
  for (const { pattern, slots, message } of templateMatchers) {
    const match = pattern.exec(value)
    if (!match) continue
    const values = new Map(slots.map((slot, index) => [slot, match[index + 1]]))
    return message[language === 'en' ? 0 : language === 'es' ? 1 : 2].replace(/\{(side|count|minimum)\}/g, (_, slot: string) => values.get(slot)!)
  }
  return undefined
}

export function catalogTranslation(en: string, language: Locale, es?: string | null): string | undefined {
  const exact = es == null ? undefined : contextual.get(`${en}\0${es}`)
  if (exact) return exact[language === 'en' ? 0 : language === 'es' ? 1 : 2]
  return english.get(en)?.[language] ?? templateTranslation(en, language)
}

export function knownTextTranslation(value: string, language: Locale): string | undefined {
  const direct = english.get(value)?.[language]
  if (direct !== undefined) return direct
  const matches = sourceTexts.get(value)
  if (!matches) return templateTranslation(value, language)
  const translations = new Set([...matches].map(en => english.get(en)?.[language]).filter((text): text is string => text !== undefined))
  return translations.size === 1 ? [...translations][0] : undefined
}
