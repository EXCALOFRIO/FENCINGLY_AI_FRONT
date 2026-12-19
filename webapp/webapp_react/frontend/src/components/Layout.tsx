import { lazy, Suspense, useCallback, useEffect, useState } from 'react'
import { Link, Outlet, useLocation, useMatch, useNavigate, useSearchParams } from 'react-router-dom'
import { Search, Gavel, PanelsTopLeft, Settings as SettingsIcon, CheckCircle2, X } from 'lucide-react'
import Logo from './Logo'
import { clearRecent } from './FencerSearch'
import { Sheet, SkeletonCard } from './ui'
import type { WorkspaceActivation } from '../lib/workspace'
import { invalidate, prefetch } from '../lib/swr'
import { urls } from '../lib/api'
import { useI18n } from '../lib/i18n'

const Settings = lazy(() => import('./Settings'))

const NAV = [
  { to: '/', en: 'Search', es: 'Buscar', it: 'Cerca', icon: Search, end: false, match: (p: string) => p === '/' || p.startsWith('/t/') },
  { to: '/arbitrar', en: 'Referee', es: 'Arbitrar', it: 'Arbitra', icon: Gavel, end: true, match: (p: string) => p.startsWith('/arbitrar') },
  { to: '/campanas', en: 'Campaigns', es: 'Campañas', it: 'Campagne', icon: PanelsTopLeft, end: true, match: (p: string) => p === '/campanas' },
]

export default function Layout() {
  const { t, locale } = useI18n()
  const loc = useLocation()
  const campaign = useMatch('/campanas')
  const navPath = campaign?.pattern.path ?? loc.pathname
  const navigate = useNavigate()
  const [sp, setSp] = useSearchParams()
  const [settings, setSettings] = useState(false)
  const [workspaceEpoch, setWorkspaceEpoch] = useState(0)
  const [activation, setActivation] = useState<WorkspaceActivation | null>(null)
  const [activationPending, setActivationPending] = useState(false)
  const workspaceActivated = useCallback((result: WorkspaceActivation) => {
    invalidate()
    clearRecent()
    setWorkspaceEpoch(epoch => epoch + 1)
    setActivation(result)
    setSettings(false)
    navigate('/', { replace: true })
  }, [navigate])
  useEffect(() => { if (workspaceEpoch > 0) document.getElementById('main-content')?.focus({ preventScroll: true }) }, [workspaceEpoch])
  // ?ajustes=modelo|datos abre la hoja directamente (redirecciones de /modelo y /datos)
  const ajustes = sp.get('ajustes')
  useEffect(() => { if (ajustes) setSettings(true) }, [ajustes])
  const closeSettings = useCallback(() => {
    setSettings(false)
    if (sp.has('ajustes')) { const n = new URLSearchParams(sp); n.delete('ajustes'); setSp(n, { replace: true }) }
  }, [sp, setSp])

  // prefetch: tiradores mas frecuentes (el buscador ya tiene datos al primer foco)
  useEffect(() => { prefetch(urls.fencers('', 12)) }, [])

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: 'auto' })
    if (loc.pathname !== '/') document.getElementById('main-content')?.focus({ preventScroll: true })
  }, [loc.pathname])

  useEffect(() => {
    const root = document.documentElement
    root.dataset.inputModality = 'pointer'
    const onPointer = () => { root.dataset.inputModality = 'pointer' }
    const onKey = (event: KeyboardEvent) => {
      if (['Shift', 'Control', 'Alt', 'Meta'].includes(event.key)) return
      root.dataset.inputModality = 'keyboard'
      if (event.key !== '/' || event.ctrlKey || event.metaKey || event.altKey || event.isComposing || event.defaultPrevented || document.querySelector('[data-dialog-panel]')) return
      const target = event.target
      if (target instanceof Element && target.closest('input, textarea, select, [contenteditable="true"], [role="textbox"], [role="combobox"]')) return
      const field = document.querySelector<HTMLInputElement>('[data-fencer-search="primary"]') || document.querySelector<HTMLInputElement>('[data-fencer-search]')
      if (!field || field.closest('[inert], [hidden]') || !field.getClientRects().length) return
      event.preventDefault()
      field.focus()
    }
    document.addEventListener('pointerdown', onPointer, true)
    document.addEventListener('keydown', onKey, true)
    return () => {
      document.removeEventListener('pointerdown', onPointer, true)
      document.removeEventListener('keydown', onKey, true)
      delete root.dataset.inputModality
    }
  }, [])

  return (
    <div className="arena-shell">
      <a href="#main-content" className="arena-skip">{t('Skip to content', 'Saltar al contenido', 'Vai al contenuto')}</a>
      {/* ------------------------------------------------------------------ barra superior fina */}
      <header className="arena-topbar">
        <div className="arena-wrap arena-topbar-inner">
          <Link to="/" className="arena-brand" aria-label={`FENCINGLY · ${t('Search', 'Buscar', 'Cerca')}`}>
            <Logo size={34} glow={false} className="shrink-0" />
            <span className="arena-wordmark">FENCINGLY</span>
          </Link>
          <nav className="arena-desktop-nav" aria-label={t('Primary navigation', 'Navegación principal', 'Navigazione principale')}>
            {NAV.map(({ to, en, es, it, icon: Icon, match }) => (
              <Link key={to} to={to} className={`nav-link ${match(navPath) ? 'active' : ''}`} aria-current={match(navPath) ? 'page' : undefined}>
                <Icon className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" />{t(en, es, it)}
              </Link>
            ))}
          </nav>
          <button type="button" className="btn-ghost arena-settings-trigger" onClick={() => setSettings(true)} aria-label={t('Settings and language', 'Ajustes e idioma', 'Impostazioni e lingua')} aria-haspopup="dialog" aria-expanded={settings} title={t('Settings and language', 'Ajustes e idioma', 'Impostazioni e lingua')}>
            <span className="text-[11px] font-semibold uppercase muted" aria-hidden="true">{locale}</span><SettingsIcon className="h-[18px] w-[18px]" strokeWidth={1.75} aria-hidden="true" />
          </button>
        </div>
      </header>

      {/* ------------------------------------------------------------------ contenido */}
      <main id="main-content" tabIndex={-1} className="arena-main">
        {activation && <div className="arena-workspace-toast" role="status"><CheckCircle2 className="mt-3 h-5 w-5 shrink-0 text-brand-700 dark:text-brand-300" aria-hidden="true" /><div className="min-w-0 flex-1 py-2 text-sm"><p className="font-semibold">{t('Workspace activated', 'Workspace activado', 'Workspace attivato')} · {t('generation', 'generación', 'generazione')} {activation.generation}</p><p className="muted mt-1 text-xs leading-relaxed">{t('Cached analysis and recent-fencer metadata cleared. Search now uses the active dataset.', 'Caché de análisis y metadatos de tiradores recientes vaciados. Buscar utiliza ahora el conjunto activo.', 'Cache delle analisi e metadati degli schermidori recenti cancellati. La ricerca usa ora il dataset attivo.')}{activation.previous_data_preserved === true && ` ${t('Previous files are preserved.', 'Se conservan los archivos anteriores.', 'I file precedenti sono conservati.')}`}</p></div><button type="button" className="btn-quiet shrink-0 !p-0" onClick={() => setActivation(null)} aria-label={t('Dismiss activation confirmation', 'Cerrar confirmación de activación', 'Chiudi la conferma di attivazione')}><X className="h-4 w-4" aria-hidden="true" /></button></div>}
        {/* Los informes locales son independientes del espacio de trabajo del servidor. */}
        <Outlet key={campaign ? 'campaign' : workspaceEpoch} />
      </main>

      {/* ------------------------------------------------------------------ barra inferior (movil): 2 entradas */}
      <nav className="arena-mobile-nav" aria-label={t('Primary navigation', 'Navegación principal', 'Navigazione principale')}>
        {NAV.map(({ to, en, es, it, icon: Icon, match }) => {
          const active = match(navPath)
          return (
            <Link key={to} to={to} aria-current={active ? 'page' : undefined} className="arena-mobile-link">
              <Icon className="h-5 w-5" strokeWidth={1.75} aria-hidden="true" /><span>{t(en, es, it)}</span>
            </Link>
          )
        })}
      </nav>

      <Suspense fallback={settings ? <Sheet open onClose={closeSettings} title={t('Settings', 'Ajustes', 'Impostazioni')}><SkeletonCard lines={5} /></Sheet> : null}>{settings && <Settings open={settings} onClose={closeSettings} section={ajustes} onWorkspaceActivated={workspaceActivated} activationPending={activationPending} onActivationPendingChange={setActivationPending} />}</Suspense>
    </div>
  )
}
