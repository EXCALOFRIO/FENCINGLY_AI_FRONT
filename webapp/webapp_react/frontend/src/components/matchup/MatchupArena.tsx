import { useRef } from 'react'
import { ArrowUpRight, Crosshair, Film, Search, ShieldCheck, Swords, UserRound, Users } from 'lucide-react'
import FencerSearch from '../FencerSearch'
import Photo from '../Photo'
import { useI18n } from '../../lib/i18n'

export interface ArenaSuggestion {
  name: string
  detail: string
  kind: 'history' | 'similar'
  photo?: string | null
}

interface FighterIdentity {
  country?: string | null
  hand?: string | null
}

interface MatchupArenaProps {
  a: string
  b: string
  photoA: string | null
  photoB?: string | null
  identityA?: FighterIdentity
  identityB?: FighterIdentity
  suggestions: ArenaSuggestion[]
  onPick: (name: string) => void
  onClear: () => void
}

export default function MatchupArena({ a, b, photoA, photoB, identityA, identityB, suggestions, onPick, onClear }: MatchupArenaProps) {
  const { t } = useI18n()
  const search = useRef<HTMLDivElement>(null)
  const focusSearch = () => search.current?.querySelector('input')?.focus()
  const picks = suggestions.length > 0 ? <div className="matchup-picks">
    <p className="matchup-small">{t('Up to four picks from this profile. These are shortcuts, not a ranking.', 'Hasta cuatro opciones de este perfil. Son accesos directos, no un ranking.', 'Fino a quattro scelte da questo profilo. Sono scorciatoie, non una classifica.')}</p>
    <ul className="matchup-pick-grid">
      {suggestions.map(suggestion => <li key={suggestion.name}>
        <button type="button" className="matchup-pick" onClick={() => { onPick(suggestion.name); focusSearch() }} aria-pressed={b === suggestion.name}>
          <Photo src={suggestion.photo} name={suggestion.name} size={40} rounded="rounded-xl" />
          <span className="matchup-pick-copy">
            <span className="matchup-pick-name">{suggestion.name}</span>
            <span className="matchup-small">{suggestion.detail}</span>
          </span>
          {suggestion.kind === 'history' ? <Swords className="matchup-icon" aria-hidden="true" /> : <Users className="matchup-icon" aria-hidden="true" />}
        </button>
      </li>)}
    </ul>
  </div> : null

  return <section className="matchup-arena arena-panel" aria-label={t('Matchup arena', 'Arena del duelo', 'Arena del duello')}>
    <header className="matchup-arena-heading">
      <div>
        <p className="arena-kicker matchup-kicker"><Swords className="matchup-icon" aria-hidden="true" />{t('Matchup room', 'Sala de duelos', 'Sala dei duelli')}</p>
        <h2>{b ? t('Two fencers. One clear brief.', 'Dos tiradores. Un plan claro.', 'Due schermidori. Un piano chiaro.') : t('Set up your next matchup.', 'Prepara tu próximo duelo.', 'Prepara il tuo prossimo duello.')}</h2>
      </div>
      <span className="matchup-badge"><span className={`matchup-status-dot ${b ? 'is-selected' : ''}`} aria-hidden="true" />{b ? t('Pair selected', 'Pareja elegida', 'Coppia selezionata') : t('Awaiting opponent', 'Esperando rival', 'In attesa dell’avversario')}</span>
    </header>

    <div className="matchup-fighters">
      <FighterCard side="A" name={a} photo={photoA} identity={identityA} />
      <div className="matchup-versus" aria-hidden="true"><span>VS</span><Swords /></div>
      <FighterCard side="B" name={b} photo={photoB} identity={identityB} onChoose={focusSearch} />
    </div>

    <div className="matchup-search-row">
      <div className="matchup-search-intro">
        <p className="matchup-field-label">{t('Opponent selection', 'Selección del rival', 'Selezione dell’avversario')}</p>
        <p className="matchup-small">{t('Search by name. Your fencer stays on side A.', 'Busca por nombre. Tu tirador permanece en el lado A.', 'Cerca per nome. Il tuo schermidore resta sul lato A.')}</p>
      </div>
      <div ref={search} className="matchup-search">
        <FencerSearch value={b} onSelect={onPick} onClear={onClear} exclude={a} placeholder={t('Find an opponent…', 'Buscar un rival…', 'Cerca un avversario…')} label={t('Find opponent (B)', 'Buscar rival (B)', 'Cerca avversario (B)')} showRecent={false} prefetchProfile={false} />
      </div>
    </div>

    {b ? picks && <details className="matchup-disclosure matchup-picks-disclosure">
      <summary><Users className="matchup-icon" aria-hidden="true" /><span>{t('Quick opponent picks', 'Rivales a un toque', 'Scelta rapida dell’avversario')}</span></summary>
      {picks}
    </details> : <div className="matchup-setup">
      <div className="matchup-setup-heading">
        <Crosshair className="matchup-icon" aria-hidden="true" />
        <div><h3>{t('Start with the evidence.', 'Empieza por la evidencia.', 'Parti dai dati disponibili.')}</h3><p className="matchup-small">{t('Choose an opponent to reveal direct history, exact-bout clips and references worth reviewing.', 'Elige un rival para ver el historial directo, los clips de cada asalto exacto y las referencias para revisar.', 'Scegli un avversario per vedere gli scontri diretti, i clip dell’assalto esatto e i riferimenti da esaminare.')}</p></div>
      </div>
      {picks}
      <ul className="matchup-route-preview">
        <li><ShieldCheck className="matchup-icon" aria-hidden="true" /><span>{t('Results by source', 'Resultados por fuente', 'Risultati per fonte')}</span></li>
        <li><Film className="matchup-icon" aria-hidden="true" /><span>{t('Clips with context', 'Clips con contexto', 'Clip con contesto')}</span></li>
        <li><Users className="matchup-icon" aria-hidden="true" /><span>{t('References, not predictions', 'Referencias, no predicciones', 'Riferimenti, non previsioni')}</span></li>
      </ul>
    </div>}
  </section>
}

function FighterCard({ side, name, photo, identity, onChoose }: { side: 'A' | 'B'; name: string; photo?: string | null; identity?: FighterIdentity; onChoose?: () => void }) {
  const { t } = useI18n()
  const hand = identity?.hand === 'L' ? t('Left-handed', 'Zurdo/a', 'Mancino/a') : identity?.hand === 'R' ? t('Right-handed', 'Diestro/a', 'Destrorso/a') : identity?.hand
  return <div className={`matchup-fighter matchup-fighter-${side.toLowerCase()} ${!name ? 'is-empty' : ''}`}>
    <div className="matchup-fighter-label"><span className="matchup-side">{side}</span><span>{side === 'A' ? t('Your fencer', 'Tu tirador', 'Il tuo schermidore') : t('Opponent', 'Rival', 'Avversario')}</span></div>
    {name ? <div className="matchup-fighter-content">
      <div className="matchup-portrait"><Photo src={photo} name={name} size={64} rounded="rounded-2xl" /></div>
      <div className="matchup-fighter-copy">
        <h3 className="matchup-player-name">{name}</h3>
        <p className="matchup-player-meta">{identity?.country || t('Country not supplied', 'País no informado', 'Paese non indicato')}{hand ? ` · ${hand}` : ''}</p>
      </div>
    </div> : <button type="button" className="matchup-fighter-placeholder" onClick={onChoose}>
      <span className="matchup-empty-portrait" aria-hidden="true"><UserRound /></span>
      <span className="matchup-player-name">{t('Choose opponent', 'Elige rival', 'Scegli avversario')}</span>
      <span className="matchup-player-meta"><Search className="matchup-icon" aria-hidden="true" />{t('Find a fencer', 'Buscar tirador', 'Cerca schermidore')}<ArrowUpRight className="matchup-icon" aria-hidden="true" /></span>
    </button>}
  </div>
}
