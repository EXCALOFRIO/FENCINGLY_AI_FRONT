import { lazy, Suspense } from 'react'
import {
  createBrowserRouter, createRoutesFromElements, Route, Navigate, RouterProvider,
  unstable_usePrompt as usePrompt, useParams, useSearchParams,
} from 'react-router-dom'
import { MotionConfig } from 'framer-motion'
import Layout from './components/Layout'
import { VersionProvider } from './lib/version'
import { useI18n } from './lib/i18n'

const Search = lazy(() => import('./pages/Search'))
const Campaign = lazy(() => import('./pages/Campaign'))
const Fencer = lazy(() => import('./pages/Fencer'))
const Judge = lazy(() => import('./pages/Judge'))
const BladeLab = lazy(() => import('./pages/BladeLab'))

function Fallback() {
  const { t } = useI18n()
  return (
    <div className="arena-page" role="status" aria-label={t('Loading view', 'Cargando vista', 'Caricamento della vista')} aria-busy="true">
      <span className="sr-only">{t('Loading view…', 'Cargando vista…', 'Caricamento della vista…')}</span>
      <div aria-hidden="true">
        <div className="flex items-center gap-4"><div className="skeleton h-16 w-16 shrink-0 rounded-2xl" /><div className="min-w-0 flex-1 space-y-2"><div className="skeleton h-6 w-56 max-w-full" /><div className="skeleton h-3 w-72 max-w-full" /></div></div>
        <div className="mt-8 skeleton h-12 w-full" />
        <div className="mt-6 grid grid-cols-2 gap-4 sm:grid-cols-4">{Array.from({ length: 4 }).map((_, i) => <div key={i} className="skeleton h-20" />)}</div>
      </div>
    </div>
  )
}

/** /duelo?a=&b=  ->  /t/<a>?tab=combate&vs=<b> (compatibilidad con enlaces antiguos). */
function DuelRedirect() {
  const [sp] = useSearchParams()
  const a = sp.get('a') ?? ''
  const b = sp.get('b') ?? ''
  if (!a) return <Navigate to="/" replace />
  return <Navigate to={`/t/${encodeURIComponent(a)}${b ? `?tab=combate&vs=${encodeURIComponent(b)}` : ''}`} replace />
}

/** /tiradores/<nombre>[?vs=]  ->  /t/<nombre>[?tab=combate&vs=] */
function LegacyFencerRedirect() {
  const { name } = useParams()
  const [sp] = useSearchParams()
  if (!name) return <Navigate to="/" replace />
  const vs = sp.get('vs')
  return <Navigate to={`/t/${encodeURIComponent(name)}${vs ? `?tab=combate&vs=${encodeURIComponent(vs)}` : ''}`} replace />
}

function CampaignExitPrompt() {
  const { t } = useI18n()
  usePrompt({
    when: ({ currentLocation, nextLocation }) => currentLocation.pathname !== nextLocation.pathname,
    message: t('Leave Campaigns and discard unexported reviews?', '¿Salir de Campañas y descartar las revisiones sin descargar?', 'Uscire da Campagne e scartare le revisioni non scaricate?'),
  })
  return null
}

const router = createBrowserRouter(createRoutesFromElements(
  <Route element={<Layout />}>
    <Route path="/" element={<Suspense fallback={<Fallback />}><Search /></Suspense>} />
    <Route path="/t/:name" element={<Suspense fallback={<Fallback />}><Fencer /></Suspense>} />
    <Route path="/arbitrar" element={<Suspense fallback={<Fallback />}><Judge /></Suspense>} />
    <Route path="/campanas" element={<Suspense fallback={<Fallback />}><Campaign exitPrompt={<CampaignExitPrompt />} /></Suspense>} />
    <Route path="/blade-lab" element={<Suspense fallback={<Fallback />}><BladeLab /></Suspense>} />
    {/* rutas antiguas -> nuevas */}
    <Route path="/duelo" element={<DuelRedirect />} />
    <Route path="/tiradores/:name" element={<LegacyFencerRedirect />} />
    <Route path="/tiradores" element={<Navigate to="/" replace />} />
    <Route path="/modelo" element={<Navigate to="/?ajustes=modelo" replace />} />
    <Route path="/datos" element={<Navigate to="/?ajustes=datos" replace />} />
    <Route path="/tipos" element={<Navigate to="/" replace />} />
    <Route path="*" element={<Navigate to="/" replace />} />
  </Route>
))

export default function App() {
  return (
    <MotionConfig reducedMotion="user">
      <VersionProvider>
        <RouterProvider router={router} />
      </VersionProvider>
    </MotionConfig>
  )
}
