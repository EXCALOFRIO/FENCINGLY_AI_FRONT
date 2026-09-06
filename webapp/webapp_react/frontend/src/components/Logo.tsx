import { useId } from 'react'
import { useI18n } from '../lib/i18n'

/** Logo FENCINGLY: dos floretes cruzados (hojas finas con cazoleta) y un punto de luz de tocado (verde/rojo). SVG propio. */
export default function Logo({ size = 32, className = '', glow = true }: { size?: number; className?: string; glow?: boolean }) {
  const id = useId().replace(/:/g, '')
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" className={className} role="img" aria-label="FENCINGLY" focusable="false">
      <defs>
        <linearGradient id={`${id}-bg`} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#111d2b" />
          <stop offset="1" stopColor="#070b12" />
        </linearGradient>
        <linearGradient id={`${id}-blade`} x1="0" y1="1" x2="1" y2="0">
          <stop offset="0" stopColor="#99a9bc" />
          <stop offset="0.5" stopColor="#e7edf7" />
          <stop offset="1" stopColor="#e7edf7" />
        </linearGradient>
        <radialGradient id={`${id}-light`} cx="0.5" cy="0.5" r="0.5">
          <stop offset="0" stopColor="#5ef0c0" stopOpacity="0.5" />
          <stop offset="1" stopColor="#5ef0c0" stopOpacity="0" />
        </radialGradient>
      </defs>
      <rect width="64" height="64" rx="16" fill={`url(#${id}-bg)`} />
      <rect x="0.75" y="0.75" width="62.5" height="62.5" rx="15.25" fill="none" stroke="#99a9bc" strokeOpacity="0.24" />
      {/* florete 1: de abajo-izquierda a arriba-derecha */}
      <path d="M13 51 L47 17" stroke={`url(#${id}-blade)`} strokeWidth="3.2" strokeLinecap="round" />
      <path d="M13 51 L9 55" stroke="#99a9bc" strokeWidth="4" strokeLinecap="round" />
      <circle cx="16.5" cy="47.5" r="4.6" fill="none" stroke="#e7edf7" strokeWidth="2.2" />
      {/* florete 2: de abajo-derecha a arriba-izquierda */}
      <path d="M51 51 L17 17" stroke={`url(#${id}-blade)`} strokeWidth="3.2" strokeLinecap="round" />
      <path d="M51 51 L55 55" stroke="#99a9bc" strokeWidth="4" strokeLinecap="round" />
      <circle cx="47.5" cy="47.5" r="4.6" fill="none" stroke="#e7edf7" strokeWidth="2.2" />
      {/* punto de luz (tocado valido) en el cruce */}
      {glow && <circle cx="32" cy="32" r="9" fill={`url(#${id}-light)`} />}
      <circle cx="32" cy="32" r="4.2" fill="#5ef0c0" />
      <circle cx="32" cy="32" r="1.6" fill="#effdf7" />
      {/* luz roja pequena (segunda luz) */}
      <circle cx="49" cy="14" r="2.6" fill="#fb7185" />
    </svg>
  )
}

/** Marca con texto (cabecera / sidebar). */
export function Brand({ compact = false }: { compact?: boolean }) {
  const { t } = useI18n()
  return (
    <span className="arena-brand">
      <Logo size={compact ? 30 : 36} className="shrink-0" glow={false} />
      <span className="min-w-0 leading-none">
        <span className="arena-wordmark">FENCINGLY</span>
        {!compact && <span className="muted mt-1.5 block text-[11px] font-medium">{t('foil · analysis & refereeing', 'florete · análisis y arbitraje', 'fioretto · analisi e arbitraggio')}</span>}
      </span>
    </span>
  )
}
