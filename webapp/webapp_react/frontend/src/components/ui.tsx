import { AnimatePresence, motion, useIsPresent, useReducedMotion, type Transition, type Variants } from 'framer-motion'
import { createContext, useContext, useId, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { AlertTriangle, ArrowUpRight, ChevronDown, Info, X } from 'lucide-react'
import { useI18n, numberLabel, readableError } from '../lib/i18n'

const instantMotion = () => typeof window === 'undefined' || window.matchMedia('(prefers-reduced-motion: reduce)').matches || document.documentElement.dataset.inputModality === 'keyboard'

/* v4: animaciones sutiles (fade + 6 px, 200 ms) */
export const fadeUp: Variants = {
  hidden: { opacity: 0, transform: 'translateY(6px)' },
  show: () => ({ opacity: 1, transform: 'translateY(0px)', transition: { duration: instantMotion() ? 0 : 0.18, ease: [0.22, 1, 0.36, 1] } }),
}
export const stagger: Variants = { hidden: {}, show: { transition: { staggerChildren: 0 } } }

/** Contenedor de pagina: mobile-first, ancho maximo 1100 px centrado en escritorio. */
export function Page({ title, subtitle, actions, children, narrow = false }: { title?: string; subtitle?: ReactNode; actions?: ReactNode; children: ReactNode; narrow?: boolean }) {
  return (
    <motion.div initial={false} animate="show" variants={stagger} className={`arena-page ${narrow ? 'arena-page-narrow' : ''}`}>
      {(title || subtitle || actions) && (
        <header className="arena-page-heading">
          <div className="min-w-0">
            {title && <h1 className="text-2xl font-semibold tracking-tight sm:text-3xl">{title}</h1>}
            {subtitle && <p className="muted mt-2 max-w-2xl text-sm leading-relaxed">{subtitle}</p>}
          </div>
          {actions && <div className="arena-toolbar">{actions}</div>}
        </header>
      )}
      {children}
    </motion.div>
  )
}

/** Seccion: titulo pequeno en mayusculas + separador fino arriba (sin tarjeta). */
export function Section({ title, children, right, className = '' }: { title?: ReactNode; children: ReactNode; right?: ReactNode; className?: string }) {
  return (
    <motion.section variants={fadeUp} className={`arena-section ${className}`}>
      {(title || right) && (
        <div className="mb-4 flex min-w-0 flex-wrap items-center justify-between gap-3">
          {title && <h2 className="arena-kicker flex min-w-0 items-center gap-2">{title}</h2>}
          {right && <div className="muted min-w-0 text-xs">{right}</div>}
        </div>
      )}
      {children}
    </motion.section>
  )
}

/** KPI: numero grande, etiqueta debajo; sin caja. */
export function Kpi({ label, value, hint, format = 'int', tone = 'default', suffix = '' }:
  { label: string; value: number | null | undefined; hint?: ReactNode; format?: 'int' | 'pct' | 'num1' | 'num2'; tone?: 'default' | 'good' | 'bad' | 'brand'; suffix?: string }) {
  useI18n()
  const v = value == null ? null : format === 'pct' ? value * 100 : value
  const valid = v != null && Number.isFinite(v)
  const txt = numberLabel(v, format === 'int' ? 0 : format === 'num2' ? 2 : 1) + (valid && format === 'pct' ? '%' : '')
  const tones = { default: '', good: 'text-brand-700 dark:text-brand-400', bad: 'muted', brand: 'text-brand-700 dark:text-brand-400' }
  return (
    <motion.div variants={fadeUp} className="arena-stat">
      <div className={`arena-stat-value ${tones[tone]}`}>{txt}{valid && suffix}</div>
      <div className="mt-1 text-xs font-medium">{label}</div>
      {hint && <div className="muted mt-1 text-xs leading-relaxed">{hint}</div>}
    </motion.div>
  )
}

export function Skeleton({ className = '' }: { className?: string }) {
  return <div className={`skeleton ${className}`} aria-hidden="true" />
}

export function SkeletonCard({ lines = 3 }: { lines?: number }) {
  const { t } = useI18n()
  return (
    <div className="space-y-3 py-2" role="status" aria-label={t('Loading data', 'Cargando datos', 'Caricamento dei dati')} aria-busy="true">
      <span className="sr-only">{t('Loading data…', 'Cargando datos…', 'Caricamento dei dati…')}</span>
      <Skeleton className="h-4 w-1/3" />
      {Array.from({ length: lines }).map((_, i) => <Skeleton key={i} className={`h-3 ${i % 2 ? 'w-5/6' : 'w-full'}`} />)}
    </div>
  )
}

export function ErrorBox({ error, onRetry }: { error: string; onRetry?: () => void }) {
  const { t } = useI18n()
  return (
    <div className="arena-message arena-message-error" role="alert">
      <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-700 dark:text-amber-300" strokeWidth={1.75} aria-hidden="true" />
      <div className="min-w-0 flex-1">
        <div className="font-semibold">{t('Unable to load this data', 'No se pudieron cargar estos datos', 'Impossibile caricare questi dati')}</div>
        <div className="muted mt-1 break-words leading-relaxed">{readableError(error)}</div>
        <details className="mt-1 text-xs"><summary className="cursor-pointer font-medium">{t('Source details', 'Detalles de la fuente', 'Dettagli della fonte')}</summary><p className="muted break-words pb-2 [overflow-wrap:anywhere]">{error}</p></details>
      </div>
      {onRetry && <button type="button" className="btn-ghost text-xs" onClick={onRetry}>{t('Retry', 'Reintentar', 'Riprova')}</button>}
    </div>
  )
}

export function Note({ children }: { children: ReactNode }) {
  return (
    <div className="arena-message text-xs">
      <Info className="mt-0.5 h-4 w-4 shrink-0 text-[var(--arena-cyan)]" strokeWidth={1.75} aria-hidden="true" />
      <div className="muted min-w-0 flex-1 leading-relaxed">{children}</div>
    </div>
  )
}

/** Barra fina (0..max). Color por defecto: acento. */
export function Bar({ value, max = 1, color = 'bg-brand-500', label }: { value: number; max?: number; color?: string; label?: string }) {
  const valid = Number.isFinite(value) && Number.isFinite(max) && max > 0
  const w = valid ? Math.max(0, Math.min(100, (100 * value) / max)) : null
  return (
    <div className="flex min-w-0 items-center gap-2">
      <div className="h-1.5 min-w-0 flex-1 overflow-hidden rounded-full bg-zinc-100 dark:bg-white/10" aria-hidden="true">
        {w != null && <div style={{ width: `${w}%` }} className={`h-full rounded-full ${color}`} />}
      </div>
      {label && <span className="muted shrink-0 text-right text-xs tabular-nums">{label}</span>}
    </div>
  )
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="arena-empty" role="status">{children}</div>
}

/** Bloque plegable (cabecera clicable, chevron, altura animada 200 ms). */
export function Collapsible({ title, children, defaultOpen = false, right, tone = 'default' }:
  { title: ReactNode; children: ReactNode; defaultOpen?: boolean; right?: ReactNode; tone?: 'default' | 'good' | 'bad' | 'brand' }) {
  const [open, setOpen] = useState(defaultOpen)
  const [keyboard, setKeyboard] = useState(false)
  const id = useId()
  const reduce = useReducedMotion() || keyboard || instantMotion()
  const tones = { default: '', good: 'text-brand-700 dark:text-brand-300', bad: 'muted', brand: 'text-brand-700 dark:text-brand-300' }
  return (
    <div className="min-w-0 border-t border-[var(--arena-line)]">
      <button type="button" id={`${id}-trigger`} onClick={event => { setKeyboard(event.detail === 0); setOpen(o => !o) }} aria-expanded={open} aria-controls={`${id}-panel`}
        className={`arena-collapse-trigger ${tones[tone]}`}>
        <span className="flex min-w-0 items-center gap-2">{title}</span>
        <span className="muted flex shrink-0 items-center gap-2 text-xs font-normal">{right}<motion.span animate={{ transform: open ? 'rotate(180deg)' : 'rotate(0deg)' }} transition={{ duration: reduce ? 0 : 0.14 }} className="inline-flex"><ChevronDown className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" /></motion.span></span>
      </button>
      <div id={`${id}-panel`} role="region" aria-labelledby={`${id}-trigger`} hidden={!open}>
        {open && <motion.div initial={reduce ? false : { opacity: 0, transform: 'translateY(4px)' }} animate={{ opacity: 1, transform: 'translateY(0px)' }} transition={{ duration: reduce ? 0 : 0.18, ease: [0.22, 1, 0.36, 1] }} className="min-w-0 pb-4">{children}</motion.div>}
      </div>
    </div>
  )
}

type DialogEntry = { id: string; parentId: string | null; panel: HTMLDivElement; layer: HTMLElement; opener: HTMLElement | null; close: () => void }
const DialogParent = createContext<string | null>(null)
const dialogStack: DialogEntry[] = []
const inertBefore = new Map<HTMLElement, boolean>()
const bodyProperties = ['overflow', 'position', 'top', 'left', 'width', 'padding-right'] as const
let scrollBefore: { x: number; y: number; styles: { property: string; value: string; priority: string }[] } | null = null
let dialogObserver: MutationObserver | null = null
const topDialog = () => dialogStack[dialogStack.length - 1]
const focusableIn = (panel: HTMLElement) => Array.from(panel.querySelectorAll<HTMLElement>('a[href], button, input, select, textarea, summary, video[controls], audio[controls], iframe, [tabindex], [contenteditable="true"]'))
  .filter(element => element.tabIndex >= 0 && !element.matches(':disabled') && !element.closest('[hidden], [inert], [aria-hidden="true"]') && element.getClientRects().length > 0 && getComputedStyle(element).visibility !== 'hidden')
  .sort((a, b) => (a.tabIndex || Infinity) - (b.tabIndex || Infinity))
const focusFirst = (entry: DialogEntry) => (focusableIn(entry.panel)[0] ?? entry.panel).focus({ preventScroll: true })

function syncDialogLayers() {
  const top = topDialog()
  if (!top) return
  Array.from(document.body.children).forEach(element => {
    if (!(element instanceof HTMLElement)) return
    if (!inertBefore.has(element)) inertBefore.set(element, element.inert)
    element.inert = element !== top.layer && !element.contains(top.panel)
  })
  dialogStack.forEach((entry, index) => { entry.layer.style.zIndex = String(60 + index * 2) })
}

function onDialogKey(event: KeyboardEvent) {
  const top = topDialog()
  if (!top || event.defaultPrevented || event.isComposing) return
  if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); top.close(); return }
  if (event.key !== 'Tab') return
  const items = focusableIn(top.panel)
  const first = items[0]
  const last = items[items.length - 1]
  if (!first) { event.preventDefault(); top.panel.focus({ preventScroll: true }); return }
  const active = document.activeElement
  if (event.shiftKey && (active === first || active === top.panel || !top.panel.contains(active))) { event.preventDefault(); last.focus({ preventScroll: true }) }
  else if (!event.shiftKey && (active === last || active === top.panel || !top.panel.contains(active))) { event.preventDefault(); first.focus({ preventScroll: true }) }
}

function onDialogFocus(event: FocusEvent) {
  const top = topDialog()
  if (top && !top.panel.contains(event.target as Node)) focusFirst(top)
}

function lockDialogBackground() {
  const body = document.body
  const gap = Math.max(0, window.innerWidth - document.documentElement.clientWidth)
  const padding = Number.parseFloat(getComputedStyle(body).paddingRight) || 0
  scrollBefore = { x: window.scrollX, y: window.scrollY, styles: bodyProperties.map(property => ({ property, value: body.style.getPropertyValue(property), priority: body.style.getPropertyPriority(property) })) }
  body.style.overflow = 'hidden'
  body.style.position = 'fixed'
  body.style.top = `${-scrollBefore.y}px`
  body.style.left = `${-scrollBefore.x}px`
  body.style.width = '100%'
  if (gap) body.style.paddingRight = `${padding + gap}px`
  document.addEventListener('keydown', onDialogKey)
  document.addEventListener('focusin', onDialogFocus)
  dialogObserver = new MutationObserver(syncDialogLayers)
  dialogObserver.observe(body, { childList: true })
}

function unlockDialogBackground() {
  dialogObserver?.disconnect()
  dialogObserver = null
  document.removeEventListener('keydown', onDialogKey)
  document.removeEventListener('focusin', onDialogFocus)
  inertBefore.forEach((inert, element) => { element.inert = inert })
  inertBefore.clear()
  if (scrollBefore) {
    const { x, y, styles } = scrollBefore
    styles.forEach(({ property, value, priority }) => { if (value) document.body.style.setProperty(property, value, priority); else document.body.style.removeProperty(property) })
    scrollBefore = null
    window.scrollTo({ left: x, top: y, behavior: 'auto' })
  }
}

function useDialogFocus(open: boolean, onClose: () => void, id: string, parentId: string | null) {
  const ref = useRef<HTMLDivElement>(null)
  const close = useRef(onClose)
  const openerAtMount = useRef<HTMLElement | null>(document.activeElement instanceof HTMLElement && document.activeElement !== document.body ? document.activeElement : null)
  close.current = onClose
  useLayoutEffect(() => {
    const panel = ref.current
    const layer = panel?.closest<HTMLElement>('[data-dialog-layer]')
    if (!open || !panel || !layer) return
    const active = document.activeElement instanceof HTMLElement && document.activeElement !== document.body ? document.activeElement : null
    const opener = openerAtMount.current?.isConnected ? openerAtMount.current : active && !active.closest('[data-dialog-panel]') ? active : dialogStack.find(entry => entry.id === parentId)?.panel ?? null
    const entry: DialogEntry = { id, parentId, panel, layer, opener, close: () => close.current() }
    if (!dialogStack.length) lockDialogBackground()
    const descendant = dialogStack.findIndex(dialog => dialog.parentId === id)
    if (descendant < 0) dialogStack.push(entry)
    else dialogStack.splice(descendant, 0, entry)
    syncDialogLayers()
    if (topDialog() === entry) focusFirst(entry)
    return () => {
      const wasTop = topDialog() === entry
      const index = dialogStack.indexOf(entry)
      if (index < 0) return
      dialogStack.splice(index, 1)
      dialogStack.forEach(other => { if (other.opener && entry.panel.contains(other.opener)) other.opener = entry.opener })
      if (dialogStack.length) syncDialogLayers()
      else unlockDialogBackground()
      if (!wasTop) return
      const top = topDialog()
      if (entry.opener?.isConnected && entry.opener.getClientRects().length > 0 && !entry.opener.closest('[inert], [hidden]') && (!top || top.panel.contains(entry.opener))) entry.opener.focus({ preventScroll: true })
      else if (top) focusFirst(top)
      else document.getElementById('main-content')?.focus({ preventScroll: true })
    }
  }, [open, id, parentId])
  return ref
}

function DialogSurface({ onClose, title, children, kind, wide = false, fullscreen = false }: { onClose: () => void; title?: ReactNode; children: ReactNode; kind: 'modal' | 'sheet'; wide?: boolean; fullscreen?: boolean }) {
  const { t } = useI18n()
  const present = useIsPresent()
  const id = useId()
  const parentId = useContext(DialogParent)
  const ref = useDialogFocus(true, () => { if (present) onClose() }, id, parentId)
  const reduce = useReducedMotion() || instantMotion()
  const sheet = kind === 'sheet'
  const transition: Transition = { duration: reduce ? 0 : present ? 0.2 : 0.14, ease: [0.22, 1, 0.36, 1] }
  const desktopSheet = sheet && window.matchMedia('(min-width: 640px)').matches
  const shifted = sheet ? desktopSheet ? 'translateX(16px)' : 'translateY(16px)' : fullscreen ? 'translateY(6px)' : 'translateY(6px) scale(0.985)'
  const resting = sheet || fullscreen ? desktopSheet ? 'translateX(0px)' : 'translateY(0px)' : 'translateY(0px) scale(1)'
  return (
    <DialogParent.Provider value={id}>
      <motion.div data-dialog-layer data-dialog-state={present ? 'open' : 'closing'} className={`arena-dialog-layer ${sheet ? 'arena-sheet-layer' : fullscreen ? 'arena-fullscreen-layer' : ''}`}
        initial={reduce ? false : { opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={transition}
        onPointerDown={event => { if (present && event.button === 0 && event.target === event.currentTarget && topDialog()?.panel === ref.current) onClose() }}>
        <motion.div ref={ref} data-dialog-panel role="dialog" aria-modal="true" aria-labelledby={id} tabIndex={-1}
          initial={reduce ? false : { transform: shifted }} animate={{ transform: resting }} exit={{ transform: shifted }} transition={transition}
          className={`arena-dialog-panel ${sheet ? 'arena-sheet-panel' : fullscreen ? 'analysis-fullscreen arena-fullscreen-panel' : wide ? 'arena-dialog-wide' : ''}`}>
          <div className="arena-dialog-heading">
            <h2 id={id} className="min-w-0 break-words py-2 text-lg font-semibold tracking-tight">{title || (sheet ? t('Settings', 'Ajustes', 'Impostazioni') : t('Expanded view', 'Vista ampliada', 'Vista estesa'))}</h2>
            <button type="button" className="btn-quiet h-11 w-11 shrink-0 !p-0" onClick={onClose} aria-label={sheet ? t('Close settings', 'Cerrar ajustes', 'Chiudi impostazioni') : t('Close window', 'Cerrar ventana', 'Chiudi finestra')}><X className="h-5 w-5" strokeWidth={1.75} aria-hidden="true" /></button>
          </div>
          {children}
        </motion.div>
      </motion.div>
    </DialogParent.Provider>
  )
}

/** Ventana modal (zoom, reproductor): cierra con clic fuera, X o Escape. */
export function Modal({ open, onClose, title, children, wide = false, fullscreen = false }: { open: boolean; onClose: () => void; title?: ReactNode; children: ReactNode; wide?: boolean; fullscreen?: boolean }) {
  return createPortal(<AnimatePresence>{open && <DialogSurface key="modal" kind="modal" onClose={onClose} title={title} wide={wide} fullscreen={fullscreen}>{children}</DialogSurface>}</AnimatePresence>, document.body)
}

/** Hoja lateral / inferior (Ajustes): en movil sube desde abajo, en escritorio entra por la derecha. */
export function Sheet({ open, onClose, title, children }: { open: boolean; onClose: () => void; title?: ReactNode; children: ReactNode }) {
  return createPortal(<AnimatePresence>{open && <DialogSurface key="sheet" kind="sheet" onClose={onClose} title={title}>{children}</DialogSurface>}</AnimatePresence>, document.body)
}

/** Tabla generica. */
export function DataTable<T extends Record<string, any>>({ rows, cols, max = 200, empty, onRow, dense = false }:
  { rows: T[]; cols: { key: string; label: string; fmt?: (v: any, r: T) => ReactNode; align?: 'left' | 'right' }[]; max?: number; empty?: string; onRow?: (r: T) => void; dense?: boolean }) {
  const { t } = useI18n()
  if (!rows?.length) return <Empty>{empty ?? t('No data available', 'Sin datos disponibles', 'Nessun dato disponibile')}</Empty>
  return (
    <div className="max-h-[28rem] min-w-0 overflow-auto rounded-xl border border-[var(--arena-line)]" role="region" aria-label={t('Data table', 'Tabla de datos', 'Tabella dei dati')} tabIndex={0}>
      <table className={`table-base ${dense ? '[&_td]:py-1 [&_td]:text-xs' : ''}`}>
        <thead>
          <tr>{cols.map(c => <th key={c.key} scope="col" className={c.align === 'right' ? 'text-right' : ''}>{c.label}</th>)}{onRow && <th scope="col"><span className="sr-only">{t('Details', 'Detalles', 'Dettagli')}</span></th>}</tr>
        </thead>
        <tbody>
          {rows.slice(0, max).map((r, i) => (
            <tr key={i} onClick={onRow ? event => { if (!event.defaultPrevented && event.target instanceof Element && !event.target.closest('a, button, input, select, textarea, summary, label')) onRow(r) } : undefined} className={onRow ? 'cursor-pointer' : ''}>
              {cols.map(c => <td key={c.key} className={`${c.align === 'right' ? 'text-right tabular-nums' : ''} whitespace-nowrap`}>{c.fmt ? c.fmt(r[c.key], r) : (r[c.key] ?? '—')}</td>)}
              {onRow && <td><button type="button" className="btn-quiet !p-0" onClick={() => onRow(r)} aria-label={`${t('Open row', 'Abrir fila', 'Apri riga')} ${numberLabel(i + 1, 0)}`}><ArrowUpRight className="h-4 w-4" aria-hidden="true" /></button></td>}
            </tr>
          ))}
        </tbody>
      </table>
      {rows.length > max && <div className="muted px-3 py-3 text-xs">{numberLabel(rows.length - max, 0)} {t('more rows', 'filas más', 'altre righe')}</div>}
    </div>
  )
}
