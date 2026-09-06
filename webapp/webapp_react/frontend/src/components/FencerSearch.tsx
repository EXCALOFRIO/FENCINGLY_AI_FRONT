import { memo, useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { Clock, Search, X, CornerDownLeft, SearchX, RefreshCw } from 'lucide-react'
import { type FencerHit, parseFencerHit, parseFencerResults, urls } from '../lib/api'
import { useDebounce } from '../lib/hooks'
import { fetchCached, invalidate, prefetch, retainRequest } from '../lib/swr'
import { countryName } from '../lib/flags'
import { countLabel, dateLabel } from '../lib/evidence'
import { useI18n } from '../lib/i18n'
import Flag from './Flag'

const RECENT_KEY = 'fencingly-recent-fencers'
const MAX_RECENT = 8

export function readRecent(): FencerHit[] {
  try {
    const values = JSON.parse(localStorage.getItem(RECENT_KEY) || '[]')
    if (!Array.isArray(values)) return []
    const hits: FencerHit[] = []
    const names = new Set<string>()
    for (const value of values) {
      const hit = parseFencerHit(value)
      if (hit && !names.has(hit.name)) { hits.push(hit); names.add(hit.name) }
      if (hits.length === MAX_RECENT) break
    }
    return hits
  } catch { return [] }
}
export function clearRecent() {
  try { localStorage.removeItem(RECENT_KEY) } catch {}
}
export function pushRecent(value: FencerHit) {
  const h = parseFencerHit(value)
  if (!h) return
  try {
    const cur = readRecent().filter(x => x.name !== h.name)
    localStorage.setItem(RECENT_KEY, JSON.stringify([{ name: h.name, touches: h.touches, country: h.country ?? null, flag: h.flag ?? null, has_photo: !!h.has_photo }, ...cur].slice(0, MAX_RECENT)))
  } catch { /* sin localStorage */ }
}

/** Normaliza (sin acentos, minusculas) para resaltar el texto buscado dentro del nombre. */
const norm = (s: string) => s.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase()

/** Resalta las partes del nombre que coinciden con los tokens de la consulta. */
export function Highlight({ text, q }: { text: string; q: string }) {
  const toks = norm(q).split(/\s+/).filter(Boolean)
  if (!toks.length) return <>{text}</>
  const n = norm(text)
  const marks = new Array(text.length).fill(false)
  for (const token of toks) {
    let i = n.indexOf(token)
    while (i >= 0) { for (let k = i; k < i + token.length; k++) marks[k] = true; i = n.indexOf(token, i + 1) }
  }
  const out: ReactNode[] = []
  let i = 0
  while (i < text.length) {
    const m = marks[i]; let j = i
    while (j < text.length && marks[j] === m) j++
    out.push(m ? <mark key={i} className="rounded-sm bg-brand-500/20 px-0 text-inherit dark:bg-brand-500/30">{text.slice(i, j)}</mark> : <span key={i}>{text.slice(i, j)}</span>)
    i = j
  }
  return <>{out}</>
}

/**
 * Buscador de tiradores con autocompletado mientras escribes (GET /api/fencers?q=, debounce 150 ms, cache SWR por URL),
 * teclado (arriba/abajo/enter/escape), resaltado del texto, bandera + pais + nº de tocados por sugerencia,
 * historial reciente (localStorage) al enfocar vacio y prefetch del perfil al pasar el raton.
 */
function FencerSearch({ value, onSelect, onClear, placeholder, label, autoFocus = false, compact = false, large = false, exclude, showRecent = true, prefetchProfile = true }:
  { value?: string; onSelect: (name: string, hit?: FencerHit) => void; onClear?: () => void; placeholder?: string; label?: string; autoFocus?: boolean; compact?: boolean; large?: boolean; exclude?: string | null; showRecent?: boolean; prefetchProfile?: boolean }) {
  const { t } = useI18n()
  const fieldLabel = label || t('Find a fencer', 'Buscar tirador', 'Cerca uno schermidore')
  const [q, setQ] = useState(value ?? '')
  const [result, setResult] = useState<{ query: string; hits: FencerHit[]; error: boolean; loading: boolean }>({ query: '', hits: [], error: false, loading: false })
  const [open, setOpen] = useState(false)
  const [idx, setIdx] = useState(-1)
  const [recent, setRecent] = useState<FencerHit[]>([])
  const [attempt, setAttempt] = useState(0)
  const [menu, setMenu] = useState<{ placement: 'top' | 'bottom'; maxHeight: number }>({ placement: 'bottom', maxHeight: 352 })
  const dq = useDebounce(q, 150)
  const box = useRef<HTMLDivElement>(null)
  const input = useRef<HTMLInputElement>(null)
  const popup = useRef<HTMLDivElement>(null)
  const listId = useId()
  const previousValue = useRef(value)

  useEffect(() => { if (previousValue.current === value) return; previousValue.current = value; setQ(value ?? ''); setIdx(-1); setOpen(false) }, [value])
  useEffect(() => { if (showRecent) setRecent(readRecent()) }, [showRecent])
  useEffect(() => {
    const query = dq.trim()
    if (!query || dq === value) return
    let active = true
    const url = urls.fencers(query, 10)
    const release = retainRequest(url)
    setResult({ query, hits: [], error: false, loading: true })
    fetchCached<{ results: FencerHit[] }>(url)
      .then(response => {
        const hits = parseFencerResults(response)
        if (active) setResult({ query, hits: hits ?? [], error: hits === null, loading: false })
      })
      .catch(() => { if (active) setResult({ query, hits: [], error: true, loading: false }) })
    return () => { active = false; release() }
  }, [dq, value, attempt])
  useEffect(() => {
    const closeOutside = (event: PointerEvent) => { if (box.current && !box.current.contains(event.target as Node)) { setOpen(false); setIdx(-1) } }
    document.addEventListener('pointerdown', closeOutside)
    return () => document.removeEventListener('pointerdown', closeOutside)
  }, [])
  const shown = useMemo(() => {
    const list = q.trim() ? result.query === q.trim() ? result.hits : [] : showRecent ? recent : []
    return exclude ? list.filter(hit => hit.name !== exclude) : list
  }, [q, result, recent, exclude, showRecent])
  const isRecent = !q.trim()
  const searching = !!q.trim() && q !== value
  const loading = searching && (result.query !== q.trim() || result.loading)
  const visible = open && (shown.length > 0 || searching)
  const error = result.query === q.trim() && result.error ? t('Search failed. Please try again.', 'No se pudo buscar. Vuelve a intentarlo.', 'Ricerca non riuscita. Riprova.') : null
  const pick = useCallback((hit: FencerHit) => {
    setQ(hit.name); setOpen(false); setIdx(-1)
    pushRecent(hit); setRecent(readRecent())
    onSelect(hit.name, hit)
  }, [onSelect])

  // prefetch del perfil al resaltar (teclado o raton): al elegir, la ficha ya esta en cache
  useEffect(() => {
    if (!prefetchProfile || !open) return
    const hit = shown[idx]
    if (!hit) return
    const timer = setTimeout(() => prefetch(urls.header(hit.name)), 120)
    return () => clearTimeout(timer)
  }, [idx, shown, open, prefetchProfile])
  useLayoutEffect(() => {
    if (!visible) return
    const measure = () => {
      const rect = input.current?.getBoundingClientRect()
      if (!rect) return
      const viewport = window.visualViewport
      const top = viewport?.offsetTop ?? 0
      const bottom = top + (viewport?.height ?? window.innerHeight)
      const dialog = input.current?.closest('[data-dialog-panel]')
      const bounds = dialog?.getBoundingClientRect()
      const headerBottom = (dialog?.querySelector('.arena-dialog-heading') || document.querySelector('.arena-topbar'))?.getBoundingClientRect().bottom ?? 0
      const navigation = dialog ? null : document.querySelector('.arena-mobile-nav')?.getBoundingClientRect()
      const safeBottom = Math.min(bottom, bounds?.bottom ?? (navigation?.height ? navigation.top : bottom))
      const below = safeBottom - rect.bottom - 12
      const above = rect.top - Math.max(top + 16, headerBottom + 12, (bounds?.top ?? top) + 12)
      const placement = below < 180 && above > below ? 'top' : 'bottom'
      const maxHeight = Math.max(44, Math.min(352, placement === 'top' ? above : below))
      setMenu(previous => previous.placement === placement && previous.maxHeight === maxHeight ? previous : { placement, maxHeight })
    }
    measure()
    window.addEventListener('resize', measure)
    window.addEventListener('scroll', measure, true)
    window.visualViewport?.addEventListener('resize', measure)
    window.visualViewport?.addEventListener('scroll', measure)
    return () => {
      window.removeEventListener('resize', measure)
      window.removeEventListener('scroll', measure, true)
      window.visualViewport?.removeEventListener('resize', measure)
      window.visualViewport?.removeEventListener('scroll', measure)
    }
  }, [visible])
  useLayoutEffect(() => {
    const option = visible && idx >= 0 ? document.getElementById(`${listId}-${idx}`) : null
    const container = popup.current
    if (!option || !container) return
    const item = option.getBoundingClientRect()
    const bounds = container.getBoundingClientRect()
    if (item.top < bounds.top + 6) container.scrollTop += item.top - bounds.top - 6
    else if (item.bottom > bounds.bottom - 6) container.scrollTop += item.bottom - bounds.bottom + 6
  }, [idx, visible, listId])
  return (
    <div ref={box} className="arena-search-control" onBlur={event => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) { setOpen(false); setIdx(-1) } }}>
      <div className="relative">
        {loading ? <span aria-hidden="true" className="arena-search-icon"><span className="block h-4 w-4 animate-spin rounded-full border-2 border-[var(--arena-accent)] border-t-transparent" /></span> : <span className="arena-search-icon"><Search className={large ? 'h-5 w-5' : 'h-4 w-4'} strokeWidth={1.75} aria-hidden="true" /></span>}
        <input ref={input} className={`input arena-search-input ${large ? 'arena-search-input-large' : compact ? 'arena-search-input-compact' : ''}`} value={q} type="search" data-fencer-search={large ? 'primary' : 'secondary'}
          autoFocus={autoFocus && !window.matchMedia('(pointer: coarse)').matches} placeholder={placeholder || t('Name or surname…', 'Nombre o apellido…', 'Nome o cognome…')}
          onChange={event => { setQ(event.target.value); setIdx(-1); setOpen(true) }} onFocus={() => { if (showRecent) setRecent(readRecent()); setOpen(true) }}
          onKeyDown={event => {
            if (event.nativeEvent.isComposing) return
            if (event.key === 'ArrowDown' || event.key === 'ArrowUp') { event.preventDefault(); setOpen(true); setIdx(i => !shown.length ? -1 : event.key === 'ArrowDown' ? (i + 1) % shown.length : (i <= 0 ? shown.length - 1 : i - 1)) }
            else if (visible && idx >= 0 && shown.length && (event.key === 'Home' || event.key === 'End')) { event.preventDefault(); setIdx(event.key === 'Home' ? 0 : shown.length - 1) }
            else if (visible && event.key === 'Enter' && shown[idx]) { event.preventDefault(); pick(shown[idx]) }
            else if (open && event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); setOpen(false); setIdx(-1) }
            else if (event.key === 'Tab') setOpen(false)
          }}
          role="combobox" aria-label={fieldLabel} aria-autocomplete="list" aria-haspopup="listbox" aria-expanded={visible} aria-controls={visible ? listId : undefined} aria-describedby={`${listId}-help`}
          aria-activedescendant={visible && shown[idx] ? `${listId}-${idx}` : undefined} aria-keyshortcuts={large ? '/' : undefined} autoComplete="off" autoCapitalize="none" spellCheck={false} />
        {q && <button type="button" className="arena-search-clear" onClick={() => { setQ(''); setIdx(-1); onClear?.(); input.current?.focus({ preventScroll: true }); setOpen(true) }} aria-label={`${t('Clear', 'Limpiar', 'Cancella')} ${fieldLabel}`}><X className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" /></button>}
      </div>
      <span id={`${listId}-help`} className="sr-only">{t('Use arrow keys to browse suggestions and Enter to select. Escape closes the list.', 'Usa las flechas para recorrer sugerencias y Enter para elegir. Escape cierra la lista.', 'Usa le frecce per scorrere i suggerimenti e Invio per selezionare. Esc chiude la lista.')}</span>
      <span className="sr-only" role="status" aria-atomic="true">{visible ? loading ? t('Searching…', 'Buscando…', 'Ricerca…') : error || `${shown.length} ${t('suggestions available', 'sugerencias disponibles', 'suggerimenti disponibili')}` : ''}</span>
      {visible && <div ref={popup} className={`arena-search-menu ${compact ? 'arena-search-menu-compact' : ''}`} data-placement={menu.placement} style={{ maxHeight: menu.maxHeight }}>
        <div className="arena-search-menu-label">{isRecent ? <><Clock className="h-3.5 w-3.5" aria-hidden="true" />{t('Recently viewed', 'Vistos recientemente', 'Visualizzati di recente')}</> : <><Search className="h-3.5 w-3.5" aria-hidden="true" />{t('Matching profiles', 'Perfiles coincidentes', 'Profili corrispondenti')}</>}</div>
        <ul id={listId} role="listbox" aria-label={t('Fencer suggestions', 'Sugerencias de tiradores', 'Suggerimenti di schermidori')} aria-busy={loading}>
          {shown.map((hit, i) => <li key={hit.name} id={`${listId}-${i}`} role="option" aria-selected={i === idx} onPointerMove={event => { if (event.pointerType === 'mouse') setIdx(i) }} onPointerDown={event => event.preventDefault()} onClick={() => pick(hit)} className="arena-search-option">
            <Flag code={hit.flag ?? hit.country} size={compact ? 18 : 22} className="shrink-0" />
            <span className="min-w-0 flex-1"><span className="block break-words font-semibold [overflow-wrap:anywhere]"><Highlight text={hit.name} q={isRecent ? '' : q} /></span><span className="muted mt-1 block text-xs leading-relaxed">{countryName(hit.flag ?? hit.country, hit.country) || t('Country not supplied', 'País no informado', 'Paese non indicato')}{hit.hand ? ` · ${hit.hand === 'L' ? t('Left-handed', 'Zurdo/a', 'Mancino/a') : hit.hand === 'R' ? t('Right-handed', 'Diestro/a', 'Destrimano/a') : hit.hand}` : ''}{hit.ranking_context?.current?.rank && hit.ranking_context.current.as_of_date ? ` · #${hit.ranking_context.current.rank} (${dateLabel(hit.ranking_context.current.as_of_date)})` : ''}</span></span>
            <span className="shrink-0 text-right"><span className="block text-xs font-semibold tabular-nums">{countLabel(hit.touches)}</span><span className="muted block text-[11px]">{t('clips', 'clips', 'clip')}</span></span><CornerDownLeft className={`hidden h-3.5 w-3.5 shrink-0 sm:block ${i === idx ? 'text-[var(--arena-accent)]' : 'opacity-0'}`} aria-hidden="true" />
          </li>)}
        </ul>
        {shown.length === 0 && <div className="arena-search-empty">{!loading && <SearchX className="mx-auto mb-2 h-6 w-6" strokeWidth={1.5} aria-hidden="true" />}<p>{loading ? t('Searching the active archive…', 'Buscando en el archivo activo…', 'Ricerca nell’archivio attivo…') : error || t('No matches. Try another name.', 'No hay coincidencias. Prueba otro nombre.', 'Nessuna corrispondenza. Prova un altro nome.')}</p>{error && !loading && <button type="button" className="btn-ghost mt-3 text-xs" onClick={() => { invalidate(urls.fencers(q.trim(), 10)); setAttempt(value => value + 1); input.current?.focus({ preventScroll: true }); setOpen(true) }}><RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />{t('Try again', 'Volver a intentar', 'Riprova')}</button>}</div>}
      </div>}
    </div>
  )
}

export default memo(FencerSearch)
