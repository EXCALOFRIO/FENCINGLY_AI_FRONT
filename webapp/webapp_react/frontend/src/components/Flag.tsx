import { memo } from 'react'
import { countryName, flagArt, iso2 } from '../lib/flags'
import { useI18n } from '../lib/i18n'

/** Bandera: SVG incrustado en el paquete (sin red, sin CDN y sin emoji, que en Windows no tiene glifo). Un codigo
    desconocido o neutral pinta el marcador neutro, nunca una imagen rota; el nombre traducido va en aria-label/title. */
function Flag({ code, size = 20, className = '', title }: { code?: string | null; size?: number; className?: string; title?: string }) {
  const { t } = useI18n()
  const normalized = iso2(code)
  const c = normalized && /^[A-Z]{2}$/.test(normalized) ? normalized : null
  const label = title || countryName(c, code) || t('Country not supplied', 'País no informado', 'Paese non indicato')
  const dimension = Number.isFinite(size) && size > 0 ? size : 20
  const art = flagArt(c)
  return <span className={`arena-country-badge ${className}`} role="img" aria-label={label} title={label}
    style={{ width: Math.max(24, dimension * 1.3), height: Math.max(18, dimension * 0.8), overflow: 'hidden', padding: 0 }}>
    <svg viewBox={art.viewBox} preserveAspectRatio="xMidYMid slice" focusable="false" aria-hidden="true"
      style={{ display: 'block', width: '100%', height: '100%', borderRadius: 'inherit' }}
      dangerouslySetInnerHTML={{ __html: art.markup }} /></span>
}

export default memo(Flag)
