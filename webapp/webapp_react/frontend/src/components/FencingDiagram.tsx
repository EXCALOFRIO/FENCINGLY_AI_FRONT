import { useId } from 'react'
import { ChevronDown, Compass } from 'lucide-react'
import { useI18n } from '../lib/i18n'
import './analysis/ProfileArena.css'

type DiagramKind = 'piste' | 'fencer' | 'arm'
export default function FencingDiagram({ kind = 'piste', compact = false }: { kind?: DiagramKind; compact?: boolean }) {
  const { t } = useI18n()
  const id = useId().replace(/:/g, '')
  const title = kind === 'piste' ? t('Piste orientation', 'Orientación de la pista', 'Orientamento della pedana') : kind === 'arm' ? t('Shoulder, elbow and wrist', 'Hombro, codo y muñeca', 'Spalla, gomito e polso') : t('Fencer orientation', 'Orientación del tirador', 'Orientamento dello schermidore')
  return <figure className={`fencing-diagram profile-diagram ${compact ? 'compact' : ''}`} data-conceptual-diagram={kind}>
    <svg viewBox={kind === 'piste' ? '0 0 640 150' : '0 0 320 190'} fill="none" role="img" aria-labelledby={`${id}-title ${id}-desc`} preserveAspectRatio="xMidYMid meet">
      <title id={`${id}-title`}>{title}</title><desc id={`${id}-desc`}>{t('Original conceptual illustration, not measured pose, weapon position or trajectory.', 'Ilustración conceptual original, no pose, posición de arma ni trayectoria medidas.', 'Illustrazione concettuale originale, non una posa, posizione dell’arma o traiettoria misurata.')}</desc>
      <defs><linearGradient id={`${id}-ink`} x1="0" y1="0" x2="1" y2="1"><stop stopColor="var(--hud-mint)" /><stop offset="0.6" stopColor="var(--hud-cyan)" /><stop offset="1" stopColor="var(--hud-violet)" /></linearGradient><pattern id={`${id}-mesh`} width="8" height="8" patternUnits="userSpaceOnUse"><path d="M0 8 8 0" stroke="var(--hud-cyan)" strokeOpacity=".28" strokeWidth=".7" /></pattern></defs>
      {kind === 'piste' ? <>
        <path d="M28 109H612M65 55H575L596 101H44Z" stroke="var(--hud-cyan)" strokeOpacity=".3" />
        <path d="M68 58H572L589 96H51Z" fill="var(--hud-cyan)" fillOpacity=".035" stroke={`url(#${id}-ink)`} strokeWidth="1.7" />
        <path d="M121 58 113 96M519 58 527 96M320 58V96M244 58 242 96M396 58 398 96" stroke="var(--hud-cyan)" strokeOpacity=".55" strokeDasharray="3 5" />
        <path d="M70 60H119L112 94H55ZM521 60H570L585 94H528Z" fill={`url(#${id}-mesh)`} />
        <path d="M30 48V35H66M574 35H610V48M30 111V124H66M574 124H610V111" stroke={`url(#${id}-ink)`} strokeWidth="1.6" />
        <path d="M289 33H351M302 27V39M338 27V39" stroke="var(--hud-violet)" strokeOpacity=".65" />
        <circle cx="320" cy="77" r="3" stroke="var(--hud-mint)" /><path d="M180 112H230M410 112H460" stroke="var(--hud-mint)" strokeOpacity=".6" />
      </> : kind === 'arm' ? <>
        <path d="M28 31V20H56M264 20H292V31M28 159V171H56M264 171H292V159" stroke="var(--hud-cyan)" strokeOpacity=".45" />
        <path d="M80 158V66M80 66 141 109 241 76" stroke={`url(#${id}-ink)`} strokeWidth="6" strokeLinecap="round" strokeLinejoin="round" />
        <path d="M52 76 80 66 103 74M60 141 80 158 100 144" stroke="var(--hud-cyan)" strokeOpacity=".3" strokeWidth="2" />
        <circle cx="80" cy="66" r="11" fill="var(--hud-mint)" fillOpacity=".1" stroke="var(--hud-mint)" strokeWidth="1.6" /><circle cx="141" cy="109" r="9" fill="var(--hud-cyan)" fillOpacity=".09" stroke="var(--hud-cyan)" strokeWidth="1.6" /><circle cx="241" cy="76" r="7" fill="var(--hud-violet)" fillOpacity=".12" stroke="var(--hud-violet)" strokeWidth="1.6" />
        <path d="M247 75 260 71 268 74M80 44V33M151 126 160 138M247 60 256 43" stroke="var(--hud-cyan)" strokeOpacity=".45" strokeLinecap="round" />
      </> : <>
        <path d="M28 31V20H56M264 20H292V31M28 159V171H56M264 171H292V159" stroke="var(--hud-cyan)" strokeOpacity=".45" />
        <path d="M125 63 159 67 163 112 128 115 118 85Z" fill="var(--hud-mint)" fillOpacity=".11" stroke="var(--hud-mint)" strokeWidth="1.8" />
        <path d="M133 61V53M123 40C120 28 128 19 141 20 154 21 161 31 158 43L149 53 129 51Z" fill={`url(#${id}-mesh)`} stroke="var(--hud-cyan)" strokeWidth="1.6" />
        <path d="M126 73 101 97 78 78M157 74 191 87 236 63M131 114 113 144 70 158M158 113 191 139 223 161M65 162H88M214 165H240" stroke={`url(#${id}-ink)`} strokeWidth="4" strokeLinecap="round" strokeLinejoin="round" />
        {[ [126, 73], [157, 74], [101, 97], [191, 87], [113, 144], [191, 139] ].map(([x, y]) => <circle key={`${x}-${y}`} cx={x} cy={y} r="4" fill="var(--hud-mint)" />)}
        <circle cx="239" cy="62" r="6" stroke="var(--hud-violet)" strokeWidth="1.5" /><path d="M242 59 283 40" stroke="var(--hud-cyan)" strokeWidth="1.2" strokeLinecap="round" />
        <path d="M47 173H274" stroke="var(--hud-violet)" strokeOpacity=".35" />
      </>}
    </svg>
    <figcaption><span>{title}</span><span className="muted">{t('Conceptual · not measured', 'Conceptual · no medido', 'Concettuale · non misurato')}</span></figcaption>
  </figure>
}

export function FencingOrientationGuide() {
  const { t } = useI18n()
  return <details className="source-details profile-disclosure profile-orientation-guide"><summary><Compass className="h-4 w-4 shrink-0" aria-hidden="true" /><span>{t('Fencing orientation guide', 'Guía de orientación de esgrima', 'Guida all’orientamento nella scherma')}</span><span className="ml-auto muted">{t('Conceptual', 'Conceptual', 'Concettuale')}</span><ChevronDown className="profile-chevron h-4 w-4 shrink-0" aria-hidden="true" /></summary><div className="grid gap-3 px-4 pb-4 sm:grid-cols-3"><FencingDiagram kind="piste" /><FencingDiagram kind="fencer" /><FencingDiagram kind="arm" /><p className="muted text-xs leading-relaxed sm:col-span-3">{t('These original diagrams explain orientation only. Replay views use supplied keypoints instead; no weapon path, physical contact or FIE ruling is inferred from these illustrations.', 'Estos diagramas originales sólo explican la orientación. Las vistas del replay usan los keypoints proporcionados; no se infieren trayectorias de arma, contacto físico ni decisiones FIE de estas ilustraciones.', 'Questi diagrammi originali spiegano soltanto l’orientamento. Le viste replay usano invece i keypoint forniti; da queste illustrazioni non si deducono traiettorie dell’arma, contatti fisici o decisioni FIE.')}</p></div></details>
}
