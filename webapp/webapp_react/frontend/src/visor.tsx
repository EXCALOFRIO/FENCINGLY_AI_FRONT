import { createRoot } from 'react-dom/client'
import './index.css'
import Logo from './components/Logo'
import { isLocale, LANGUAGE_NAMES, LOCALES, useI18n } from './lib/i18n'
import Campaign from './pages/Campaign'

function Viewer() {
  const { locale, setLocale, t } = useI18n()
  return <>
    <header className="arena-topbar">
      <div className="arena-wrap arena-topbar-inner">
        <div className="arena-brand">
          <Logo size={34} glow={false} />
          <span className="arena-wordmark">FENCINGLY</span>
        </div>
        <select className="input !w-auto" aria-label={t('Language', 'Idioma', 'Lingua')} value={locale}
          onChange={e => { if (isLocale(e.target.value)) setLocale(e.target.value) }}>
          {LOCALES.map(code => <option key={code} value={code}>{LANGUAGE_NAMES[code]}</option>)}
        </select>
      </div>
    </header>
    <main><Campaign /></main>
  </>
}

createRoot(document.getElementById('root')!).render(<Viewer />)
