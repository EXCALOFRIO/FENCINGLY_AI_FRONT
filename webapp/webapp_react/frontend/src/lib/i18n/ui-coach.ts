import type { Message } from './types'

/* Vista de entrenador. El payload de `coach_panel` viaja con etiquetas en español sin acentos; aquí se traduce por CLAVE
   estable, y las cadenas del payload se añaden además al catálogo para que `term()` siga resolviéndolas si algún día
   aparece una medida nueva antes que su traducción. Ninguna cadena visible sale de aquí sin sus tres idiomas. */

type Pair = readonly [high: Message, low: Message]

/** Temas de entrenamiento: derivados del significado de cada medida, no del prefijo del módulo. */
export const coachThemeLabels: Readonly<Record<string, Message>> = {
  footwork: ['Footwork', 'Juego de piernas', 'Movimenti di gambe'],
  blade: ['Blade & arm', 'Hoja y brazo', 'Lama e braccio'],
  distance: ['Distance', 'Distancia', 'Distanza'],
  tempo: ['Tempo & pressure', 'Tempo y presión', 'Tempo e pressione'],
  attack: ['Attack continuity', 'Continuidad del ataque', 'Continuità dell’attacco'],
  other: ['Other measures', 'Otras medidas', 'Altre misure'],
}

export const coachThemeBlurbs: Readonly<Record<string, Message>> = {
  footwork: ['Guard geometry, steps and the lunge.', 'Geometría de la guardia, pasos y fondo.', 'Geometria della guardia, passi e affondo.'],
  blade: ['Hand height, extension, feints and parries.', 'Altura de la mano, extensión, fintas y paradas.', 'Altezza della mano, estensione, finte e parate.'],
  distance: ['Where the phrase lives and who closes it.', 'Dónde vive la frase y quién la cierra.', 'Dove vive la frase e chi la chiude.'],
  tempo: ['Cadence, changes of pace and pressure both ways.', 'Cadencia, cambios de ritmo y presión en los dos sentidos.', 'Cadenza, cambi di ritmo e pressione nei due sensi.'],
  attack: ['Whether the attack keeps going once it starts.', 'Si el ataque sigue una vez arranca.', 'Se l’attacco prosegue una volta iniziato.'],
  other: ['Measures with no assigned theme.', 'Medidas sin tema asignado.', 'Misure senza tema assegnato.'],
}

/** clave de medida -> etiqueta legible. */
export const coachMetricLabels: Readonly<Record<string, Message>> = {
  fw_g_stance_width: ['Guard stance width', 'Anchura de la guardia', 'Ampiezza della guardia'],
  fw_g_hip_height: ['Hip height in guard', 'Altura de la cadera en guardia', 'Altezza dell’anca in guardia'],
  fw_g_knee_front: ['Front knee in guard', 'Rodilla delantera en guardia', 'Ginocchio anteriore in guardia'],
  fw_g_bounce: ['Guard bounce', 'Bote en guardia', 'Oscillazione in guardia'],
  fw_step_len_fwd: ['Forward step length', 'Longitud del paso adelante', 'Lunghezza del passo avanti'],
  fw_cadence: ['Step cadence', 'Cadencia de pasos', 'Cadenza dei passi'],
  fw_n_accel: ['Changes of pace', 'Cambios de ritmo', 'Cambi di ritmo'],
  fw_lunge_len: ['Lunge length', 'Longitud del fondo', 'Lunghezza dell’affondo'],
  fw_lunge_v_foot: ['Lunge speed at the front foot', 'Velocidad del fondo en el pie', 'Velocità dell’affondo al piede'],
  fw_lunge_recov_s: ['Time to recover the lunge', 'Tiempo hasta recuperar el fondo', 'Tempo per recuperare l’affondo'],
  fw_is_carrera: ['Share of running actions', 'Proporción de acciones en carrera', 'Quota di azioni in corsa'],
  fw_is_paso_fondo: ['Share of step-lunges', 'Proporción de paso-fondo', 'Quota di passo-affondo'],
  fw_is_balestra: ['Share of balestras', 'Proporción de balestra', 'Quota di balestra'],
  aw_h_sho_guard: ['Hand height in guard', 'Altura de la mano en guardia', 'Altezza della mano in guardia'],
  aw_still_guard: ['Hand movement in guard', 'Movimiento de la mano en guardia', 'Movimento della mano in guardia'],
  aw_n_feints: ['Feints per action', 'Fintas por acción', 'Finte per azione'],
  aw_n_pumps: ['Pumps per action', 'Bombeos por acción', 'Pompaggi per azione'],
  aw_arm_first: ['Share of arm-first actions', 'Proporción de acciones con el brazo primero', 'Quota di azioni con il braccio prima'],
  aw_frac_threat: ['Time with the point threatening', 'Tiempo con la punta amenazando', 'Tempo con la punta in minaccia'],
  aw_speed_max: ['Peak hand speed', 'Velocidad máxima de la mano', 'Velocità massima della mano'],
  aw_ext_hold_s: ['Time holding the extension', 'Tiempo manteniendo la extensión', 'Tempo mantenendo l’estensione'],
  aw_parry: ['Share of clips with a parry candidate', 'Proporción de clips con candidato a parada', 'Quota di clip con un candidato parata'],
  cs_is_attack: ['Share of attacking actions', 'Proporción de acciones de ataque', 'Quota di azioni d’attacco'],
  ac_continuo: ['Share of uninterrupted attacks', 'Proporción de ataques continuos', 'Quota di attacchi continui'],
  ac_se_para: ['Share of attacks with a stop', 'Proporción de ataques con detención', 'Quota di attacchi con arresto'],
  ac_attack_len: ['Attack duration', 'Duración del ataque', 'Durata dell’attacco'],
  dc_dist_guard_m: ['Guard distance', 'Distancia de guardia', 'Distanza in guardia'],
  dc_dist_action_m: ['Distance when the final action starts', 'Distancia al iniciar la acción final', 'Distanza all’inizio dell’azione finale'],
  dc_dist_touch_m: ['Distance at the touch', 'Distancia en el tocado', 'Distanza alla stoccata'],
  dc_control_share: ['Share of distance control', 'Cuota de control de la distancia', 'Quota di controllo della distanza'],
  dc_final_close_share: ['Final-closing share', 'Cuota del cierre final', 'Quota di avvicinamento finale'],
  dc_pressure_dur_s: ['Pressure applied', 'Presión ejercida', 'Pressione esercitata'],
  dc_pressure_recv_dur_s: ['Pressure received', 'Presión recibida', 'Pressione subita'],
  dc_break_n: ['Breaks the distance', 'Rompe la distancia', 'Rompe la distanza'],
  dc_tempo_n: ['Enters on the tempo', 'Entra en tempo', 'Entra in tempo'],
  dc_tempo_recv_n: ['Opponents enter on the tempo', 'Le entran en tempo', 'Gli avversari entrano in tempo'],
  dc_touch_in_cq: ['Touches at close quarters', 'Tocados en cuerpo a cuerpo', 'Stoccate in corpo a corpo'],
  dc_v_close_max_ms: ['Maximum closing speed', 'Velocidad máxima de cierre', 'Velocità massima di avvicinamento'],
}

/** clave de medida -> [palabra si está por encima de la referencia, palabra si está por debajo]. Descriptivas: nunca «mejor» ni «peor». */
export const coachMetricWords: Readonly<Record<string, Pair>> = {
  fw_g_stance_width: [['wider guard', 'guardia más ancha', 'guardia più ampia'], ['narrower guard', 'guardia más estrecha', 'guardia più stretta']],
  fw_g_hip_height: [['higher guard, less deep', 'guardia más alta, menos profunda', 'guardia più alta, meno profonda'], ['lower guard, deeper', 'guardia más baja, más profunda', 'guardia più bassa, più profonda']],
  fw_g_knee_front: [['straighter front knee', 'rodilla delantera más estirada', 'ginocchio anteriore più disteso'], ['more bent front knee', 'rodilla delantera más flexionada', 'ginocchio anteriore più flesso']],
  fw_g_bounce: [['more bounce', 'más bote', 'più rimbalzo'], ['less bounce, more settled', 'menos bote, más asentada', 'meno rimbalzo, più stabile']],
  fw_step_len_fwd: [['longer steps', 'pasos más largos', 'passi più lunghi'], ['shorter steps', 'pasos más cortos', 'passi più corti']],
  fw_cadence: [['faster cadence', 'más cadencia', 'più cadenza'], ['slower cadence', 'menos cadencia', 'meno cadenza']],
  fw_n_accel: [['more changes of pace', 'más cambios de ritmo', 'più cambi di ritmo'], ['fewer changes of pace', 'menos cambios de ritmo', 'meno cambi di ritmo']],
  fw_lunge_len: [['longer lunge', 'fondo más largo', 'affondo più lungo'], ['shorter lunge', 'fondo más corto', 'affondo più corto']],
  fw_lunge_v_foot: [['faster lunge', 'fondo más rápido', 'affondo più rapido'], ['slower lunge', 'fondo más lento', 'affondo più lento']],
  fw_lunge_recov_s: [['recovers later', 'recupera más tarde', 'recupera più tardi'], ['recovers sooner', 'recupera antes', 'recupera prima']],
  fw_is_carrera: [['more running actions', 'más acciones en carrera', 'più azioni in corsa'], ['fewer running actions', 'menos acciones en carrera', 'meno azioni in corsa']],
  fw_is_paso_fondo: [['more step-lunges', 'más paso-fondo', 'più passo-affondo'], ['fewer step-lunges', 'menos paso-fondo', 'meno passo-affondo']],
  fw_is_balestra: [['more balestras', 'más balestras', 'più balestre'], ['fewer balestras', 'menos balestras', 'meno balestre']],
  aw_h_sho_guard: [['higher hand', 'mano más alta', 'mano più alta'], ['lower hand', 'mano más baja', 'mano più bassa']],
  aw_still_guard: [['busier hand', 'mano más inquieta', 'mano più irrequieta'], ['stiller hand', 'mano más quieta', 'mano più ferma']],
  aw_n_feints: [['more feints', 'más fintas', 'più finte'], ['fewer feints', 'menos fintas', 'meno finte']],
  aw_n_pumps: [['more pumping', 'más bombeo', 'più pompaggio'], ['less pumping', 'menos bombeo', 'meno pompaggio']],
  aw_arm_first: [['arm before foot more often', 'brazo antes que el pie más a menudo', 'braccio prima del piede più spesso'], ['arm before foot less often', 'brazo antes que el pie menos a menudo', 'braccio prima del piede meno spesso']],
  aw_frac_threat: [['more time threatening', 'más tiempo amenazando', 'più tempo in minaccia'], ['less time threatening', 'menos tiempo amenazando', 'meno tempo in minaccia']],
  aw_speed_max: [['faster hand', 'mano más rápida', 'mano più rapida'], ['slower hand', 'mano más lenta', 'mano più lenta']],
  aw_ext_hold_s: [['holds the extension longer', 'mantiene más la extensión', 'mantiene più a lungo l’estensione'], ['holds the extension less', 'mantiene menos la extensión', 'mantiene meno l’estensione']],
  aw_parry: [['more parry candidates', 'más candidatos a parada', 'più candidati parata'], ['fewer parry candidates', 'menos candidatos a parada', 'meno candidati parata']],
  cs_is_attack: [['attacks more often', 'ataca más a menudo', 'attacca più spesso'], ['attacks less often', 'ataca menos a menudo', 'attacca meno spesso']],
  ac_continuo: [['attacks run on more', 'ataques más continuos', 'attacchi più continui'], ['attacks break up more', 'ataques más interrumpidos', 'attacchi più interrotti']],
  ac_se_para: [['stops more while attacking', 'se detiene más al atacar', 'si ferma di più attaccando'], ['stops less while attacking', 'se detiene menos al atacar', 'si ferma meno attaccando']],
  ac_attack_len: [['longer attacks', 'ataques más largos', 'attacchi più lunghi'], ['shorter attacks', 'ataques más cortos', 'attacchi più corti']],
  dc_dist_guard_m: [['guards further out', 'guardia más lejana', 'guardia più lontana'], ['guards closer in', 'guardia más cercana', 'guardia più vicina']],
  dc_dist_action_m: [['starts from further away', 'arranca desde más lejos', 'parte da più lontano'], ['starts from closer in', 'arranca desde más cerca', 'parte da più vicino']],
  dc_dist_touch_m: [['longer touches', 'tocados más largos', 'stoccate più lunghe'], ['shorter touches', 'tocados más cortos', 'stoccate più corte']],
  dc_control_share: [['controls the distance more', 'controla más la distancia', 'controlla di più la distanza'], ['controls the distance less', 'controla menos la distancia', 'controlla meno la distanza']],
  dc_final_close_share: [['closes the final action more', 'cierra más la acción final', 'chiude di più l’azione finale'], ['lets the final action come more', 'deja venir más la acción final', 'lascia venire di più l’azione finale']],
  dc_pressure_dur_s: [['presses more', 'presiona más', 'pressa di più'], ['presses less', 'presiona menos', 'pressa di meno']],
  dc_pressure_recv_dur_s: [['takes more pressure', 'recibe más presión', 'subisce più pressione'], ['takes less pressure', 'recibe menos presión', 'subisce meno pressione']],
  dc_break_n: [['breaks distance more often', 'rompe más la distancia', 'rompe più spesso la distanza'], ['breaks distance less often', 'rompe menos la distancia', 'rompe meno spesso la distanza']],
  dc_tempo_n: [['enters on the tempo more', 'entra más en tempo', 'entra più spesso in tempo'], ['enters on the tempo less', 'entra menos en tempo', 'entra meno spesso in tempo']],
  dc_tempo_recv_n: [['is caught on the tempo more', 'le entran más en tempo', 'viene preso in tempo più spesso'], ['is caught on the tempo less', 'le entran menos en tempo', 'viene preso in tempo meno spesso']],
  dc_touch_in_cq: [['more close quarters', 'más cuerpo a cuerpo', 'più corpo a corpo'], ['less close quarters', 'menos cuerpo a cuerpo', 'meno corpo a corpo']],
  dc_v_close_max_ms: [['faster closings', 'cierres más rápidos', 'chiusure più rapide'], ['slower closings', 'cierres más lentos', 'chiusure più lente']],
}

/** `${col}|${value}` de RESULT_CONDS -> situación legible. */
export const coachSituationLabels: Readonly<Record<string, Message>> = {
  'fw_touch_in_lunge|1': ['Touch arrives in a lunge', 'El tocado llega en fondo', 'La stoccata arriva in affondo'],
  'fw_touch_in_lunge|0': ['Touch arrives out of a lunge', 'El tocado llega fuera del fondo', 'La stoccata arriva fuori dall’affondo'],
  'fw_is_carrera|1': ['Running action', 'Acción en carrera', 'Azione in corsa'],
  'fw_is_paso_fondo|1': ['Step-lunge', 'Paso-fondo', 'Passo-affondo'],
  'dc_pressing|1': ['Applying pressure', 'Ejerciendo presión', 'Esercitando pressione'],
  'dc_pressured|1': ['Under pressure', 'Bajo presión', 'Sotto pressione'],
  'dc_tempo_b|1': ['Enters on the tempo', 'Entra en tempo', 'Entra in tempo'],
  'dc_tempo_recv_b|1': ['Opponent enters on the tempo', 'El rival entra en tempo', 'L’avversario entra in tempo'],
  'dc_break_b|1': ['Breaks the distance', 'Rompe la distancia', 'Rompe la distanza'],
  'dc_break_recv_b|1': ['Opponent breaks the distance', 'El rival rompe la distancia', 'L’avversario rompe la distanza'],
  'dc_touch_in_cq_b|1': ['Ends at close quarters', 'Acaba en cuerpo a cuerpo', 'Finisce in corpo a corpo'],
  'dc_touch_dist_cat|corto': ['Short touch', 'Tocado corto', 'Stoccata corta'],
  'dc_touch_dist_cat|medio': ['Medium touch', 'Tocado medio', 'Stoccata media'],
  'dc_touch_dist_cat|largo': ['Long touch', 'Tocado largo', 'Stoccata lunga'],
  'dc_control_cat|domina': ['Dominates the distance', 'Domina la distancia', 'Domina la distanza'],
  'dc_control_cat|cede': ['Yields the distance', 'Cede la distancia', 'Cede la distanza'],
  'aw_arm_first_b|1': ['Arm before foot', 'Brazo antes que el pie', 'Braccio prima del piede'],
  'aw_arm_first_b|0': ['Foot before arm', 'Pie antes que el brazo', 'Piede prima del braccio'],
  'aw_parry_b|1': ['With a parry candidate', 'Con candidato a parada', 'Con un candidato parata'],
  'ac_continuo_b|1': ['Uninterrupted attack', 'Ataque continuo', 'Attacco continuo'],
  'ac_se_para_b|1': ['Attack with a stop', 'Ataque con detención', 'Attacco con arresto'],
  'ac_atras_b|1': ['Attack with a step back', 'Ataque con marcha atrás', 'Attacco con marcia indietro'],
  'aw_n_feints_use|pos': ['With feints', 'Con fintas', 'Con finte'],
  'cs_is_attack|1': ['Attacking action', 'Acción de ataque', 'Azione d’attacco'],
  'cs_is_parry|1': ['Parry or parry-riposte', 'Parada o parada-respuesta', 'Parata o parata-risposta'],
  'cs_is_counter|1': ['Counter-attack', 'Contraataque', 'Contrattacco'],
  'cs_initiative_b|1': ['Holds the initiative', 'Tiene la iniciativa', 'Ha l’iniziativa'],
  'cs_initiative_b|0': ['Without the initiative', 'Sin la iniciativa', 'Senza l’iniziativa'],
  'lights2|1': ['Two lights', 'Dos luces', 'Due luci'],
  'lights2|0': ['One light', 'Una luz', 'Una luce'],
}

/** `how_touched[].kind` -> familia de evidencia. */
export const coachEvidenceKinds: Readonly<Record<string, Message>> = {
  'accion estimada del rival': ['Opponent’s estimated action', 'Acción estimada del rival', 'Azione stimata dell’avversario'],
  'pies estimados del rival': ['Opponent’s estimated footwork', 'Pies estimados del rival', 'Gioco di gambe stimato dell’avversario'],
  'mano estimada del rival al tocar': ['Opponent’s estimated hand at the touch', 'Mano estimada del rival al tocar', 'Mano stimata dell’avversario alla stoccata'],
  'patron estimado': ['Estimated pattern', 'Patrón estimado', 'Schema stimato'],
  'distancia del tocado': ['Touch distance', 'Distancia del tocado', 'Distanza della stoccata'],
}

/** `how_touched[].cat` -> categoría legible. Lo que falte cae en `text({ es })`, que la marca como cita de la fuente. */
export const coachEvidenceCategories: Readonly<Record<string, Message>> = {
  'fondo en carrera': ['Lunge out of a run', 'Fondo en carrera', 'Affondo in corsa'],
  'en marcha (pasos)': ['On the march (steps)', 'En marcha (pasos)', 'In marcia (passi)'],
  'mano alta': ['High hand', 'Mano alta', 'Mano alta'],
  'mano media': ['Middle hand', 'Mano media', 'Mano media'],
  'mano baja': ['Low hand', 'Mano baja', 'Mano bassa'],
  'tocado corto': ['Short touch', 'Tocado corto', 'Stoccata corta'],
  'tocado medio': ['Medium touch', 'Tocado medio', 'Stoccata media'],
  'tocado largo': ['Long touch', 'Tocado largo', 'Stoccata lunga'],
  'es presionada': ['Under pressure', 'Bajo presión', 'Sotto pressione'],
  'ella presiona': ['Applying pressure', 'Ejerciendo presión', 'Esercitando pressione'],
  'le entran en tempo': ['Opponent enters on the tempo', 'El rival entra en tempo', 'L’avversario entra in tempo'],
  'rompe la distancia': ['Breaks the distance', 'Rompe la distancia', 'Rompe la distanza'],
  'le rompen la distancia': ['Opponent breaks the distance', 'El rival rompe la distancia', 'L’avversario rompe la distanza'],
  'cuerpo a cuerpo': ['Close quarters', 'Cuerpo a cuerpo', 'Corpo a corpo'],
  'ataque (fondo)': ['Attack with a lunge', 'Ataque con fondo', 'Attacco con affondo'],
  'ataque (extension)': ['Attack by extension', 'Ataque por extensión', 'Attacco per estensione'],
  'fondo brazo doblado': ['Lunge with a bent arm', 'Fondo con el brazo doblado', 'Affondo con braccio piegato'],
  'parada-respuesta': ['Parry-riposte', 'Parada-respuesta', 'Parata-risposta'],
  parada: ['Parry', 'Parada', 'Parata'],
  contraataque: ['Counter-attack', 'Contraataque', 'Contrattacco'],
  'punta en linea': ['Point in line', 'Punta en línea', 'Punta in linea'],
  'extension parado': ['Extension while stationary', 'Extensión parado', 'Estensione da fermo'],
  avance: ['Advance', 'Avance', 'Passo avanti'],
  'sin accion': ['No action detected', 'Sin acción detectada', 'Nessuna azione rilevata'],
  paso_fondo: ['Step-lunge', 'Paso-fondo', 'Passo-affondo'],
  fondo_carrera: ['Lunge out of a run', 'Fondo en carrera', 'Affondo in corsa'],
  balestra_fondo: ['Balestra-lunge', 'Balestra-fondo', 'Balestra-affondo'],
  flecha: ['Flèche', 'Flecha', 'Flèche'],
  fondo: ['Lunge', 'Fondo', 'Affondo'],
  carrera: ['Running', 'Carrera', 'Corsa'],
  pasos: ['Steps', 'Pasos', 'Passi'],
  retroceso: ['Retreat', 'Retroceso', 'Passo indietro'],
  parado: ['Stationary', 'Parado', 'Fermo'],
}

/** Unidad del payload -> clave de `unitMessages`, para no duplicar el catálogo de unidades ya existente. */
export const coachUnitKeys: Readonly<Record<string, string>> = {
  L: 'leg_length', 'L/s': 'leg_length/s', torsos: 'torso_length', 'torsos/s': 'torso_length/s',
  'pasos/s': 'steps/s', 'n/clip': 'count/clip', frac: 'fraction', deg: 'deg', m: 'm', 'm/s': 'm/s',
}

export const coachUnitExtras: Readonly<Record<string, Message>> = {
  s: ['s', 's', 's'],
  'n': ['per action', 'por acción', 'per azione'],
  's/clip': ['s per clip', 's por clip', 's per clip'],
  '%': ['% of clips', '% de clips', '% di clip'],
}

const values = <T,>(record: Readonly<Record<string, T>>) => Object.values(record)
/* Las etiquetas crudas del payload (español sin acentos) entran también al catálogo: si mañana se añade una medida a
   METRICS antes que su traducción, `term(metric.label)` sigue devolviendo inglés o italiano en vez de dejar español. */
const payloadSourceMessages: ReadonlyArray<Message> = [
  ['Guard stance width', 'anchura de guardia', 'Ampiezza della guardia'],
  ['Hip height in guard', 'altura de cadera en guardia', 'Altezza dell’anca in guardia'],
  ['Front knee in guard', 'rodilla delantera en guardia', 'Ginocchio anteriore in guardia'],
  ['Bounce in guard', 'bote en guardia', 'Rimbalzo in guardia'],
  ['Forward step length', 'longitud del paso adelante', 'Lunghezza del passo avanti'],
  ['Step cadence', 'cadencia de pasos', 'Cadenza dei passi'],
  ['Changes of pace', 'cambios de ritmo (aceleraciones)', 'Cambi di ritmo'],
  ['Lunge length', 'longitud del fondo', 'Lunghezza dell’affondo'],
  ['Lunge speed at the front foot', 'velocidad del fondo (pie)', 'Velocità dell’affondo al piede'],
  ['Time to recover the lunge', 'tiempo hasta recuperar el fondo', 'Tempo per recuperare l’affondo'],
  ['Share of running actions', '% acciones en carrera', 'Quota di azioni in corsa'],
  ['Share of step-lunges', '% paso-fondo', 'Quota di passo-affondo'],
  ['Share of balestras', '% balestra', 'Quota di balestra'],
  ['Hand height in guard', 'altura de la mano en guardia', 'Altezza della mano in guardia'],
  ['Hand movement in guard', 'variacion estimada de la mano en guardia', 'Movimento della mano in guardia'],
  ['Feints per action', 'fintas por accion', 'Finte per azione'],
  ['Pumps per action', 'bombeos por accion', 'Pompaggi per azione'],
  ['Share of arm-first actions', '% brazo primero (brazo antes que el pie)', 'Quota di azioni con il braccio prima'],
  ['Time with the point threatening', 'tiempo con la punta amenazando', 'Tempo con la punta in minaccia'],
  ['Peak hand speed', 'velocidad maxima de la mano', 'Velocità massima della mano'],
  ['Time holding the extension', 'mantiene la extension', 'Tempo mantenendo l’estensione'],
  ['Share of clips with a parry candidate', '% clips con candidato a parada', 'Quota di clip con un candidato parata'],
  ['Share of attacking actions', '% acciones de ataque', 'Quota di azioni d’attacco'],
  ['Share of uninterrupted attacks', '% ataques continuos (sin detenerse)', 'Quota di attacchi continui'],
  ['Share of attacks with a stop', '% ataques con detencion', 'Quota di attacchi con arresto'],
  ['Attack duration', 'duracion del ataque', 'Durata dell’attacco'],
  ['Guard distance', 'distancia de guardia', 'Distanza in guardia'],
  ['Distance when the final action starts', 'distancia al iniciar la accion final', 'Distanza all’inizio dell’azione finale'],
  ['Distance at the touch', 'distancia en el tocado', 'Distanza alla stoccata'],
  ['Share of distance control', 'control de la distancia (cuota)', 'Quota di controllo della distanza'],
  ['Share of the final closing', 'cuota del cierre final', 'Quota della chiusura finale'],
  ['Pressure applied', 'presion ejercida', 'Pressione esercitata'],
  ['Pressure received', 'presion recibida', 'Pressione subita'],
  ['Breaks the distance', 'rompe la distancia', 'Rompe la distanza'],
  ['Enters on the tempo', 'entra en tempo', 'Entra in tempo'],
  ['Opponents enter on the tempo', 'le entran en tempo', 'Gli avversari entrano in tempo'],
  ['Touches at close quarters', 'tocados en cuerpo a cuerpo', 'Stoccate in corpo a corpo'],
  ['Peak closing speed', 'velocidad maxima de cierre', 'Velocità massima di chiusura'],
]

/** Cadenas de interfaz escritas con `t('en','es','it')` no necesitan catálogo; aquí van las que se resuelven por dato. */
export const coachUiMessages: ReadonlyArray<Message> = [
  ...values(coachThemeLabels), ...values(coachThemeBlurbs), ...values(coachMetricLabels),
  ...values(coachMetricWords).flatMap(pair => [pair[0], pair[1]]),
  ...values(coachSituationLabels), ...values(coachEvidenceKinds), ...values(coachEvidenceCategories),
  ...values(coachUnitExtras), ...payloadSourceMessages,
]
