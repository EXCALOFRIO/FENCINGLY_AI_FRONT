export type Locale = 'en' | 'es' | 'it'
export type LocalizedText = { en?: string | null; es?: string | null; it?: string | null }
export type Message = readonly [en: string, es: string, it: string]
export type ItalianMessage = readonly [en: string, it: string]
