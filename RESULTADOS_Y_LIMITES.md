# Resultados, errores y límites de la entrega

Este documento es un índice de cierre práctico. El desarrollo matemático, las técnicas consideradas, las figuras y la bibliografía están en `study/paper/en`, `study/paper/es` y `study/paper/it`. Es un informe técnico privado, no una publicación revisada por pares ni una certificación arbitral.

## Revisión actual: hojas en imagen — resultado parcial, no precisión validada

Se ensayaron detectores de líneas junto a muñecas, contraste a ambos lados, unión de fragmentos curvos, exclusión de bordes anchos/fondo, registro de cámara mediante flujo óptico, hipótesis temporal de mano, selección de candidatos y ambigüedad de autoría. Una proximidad radial no bastaba: el eje inicial debe pasar cerca de la mano. Ese control rechaza una falsa línea de fondo que la primera versión seleccionaba.

El resultado conservado es un **generador/visor experimental de candidatos**, no detección perfecta de los dos floretes. Puede recuperar fragmentos claros y oscuros de ambas hojas en un fotograma nítido, pero pierde muchas observaciones. En dos ventanas de 36 frames, los candidatos seleccionados por lado son 1/36 y 4/36 en la primera, y 6/36 y 2/36 en la segunda. No son recall ni precisión: faltan anotaciones independientes de visibilidad y propiedad. La revisión visual asistida identifica además un posible candidato del rival atribuido al lado izquierdo en el frame 297 de la segunda referencia. Se conserva como fallo conocido, no se oculta ni se transforma en etiqueta fiable.

El visor permite alternar original/superposición, desplazarse por frames, abrir la imagen nativa y exportar JSON. Se comparte con la inspección de clips de tiradores/asaltos. Verifica revisión, huellas e imagen/tamaño; un hueco no mantiene una hoja fantasma. Los ejemplos empaquetados se distinguen de un análisis del workspace activo. La lectura web no lanza procesamiento ni descarga recursos. El productor CLI exige vídeo y pesos locales, limita memoria/frames y rechaza sobrescribir revisiones.

Pasan **1.006 pruebas CPU**, 24 casos de navegador, 28 invariantes, 20 controles de workspace y 23.732 aserciones de idiomas, además de typecheck/build. Los ensayos gráficos y API comprueban contratos/controles, no acierto arbitral. La primera carga del catálogo completo de clips superó la espera inicial de 30 s de QA; ya inicializado respondió en 684 ms y la integración se verificó. No se presenta como una mejora de rendimiento del detector. También se ejecutó la ruta de pose nativa sobre 15 frames, sin rellenar huecos. La capa es independiente del audio y **no alimenta F78 ni cambia pesos, reglas, prioridad, paradas, respuesta o estadísticas deportivas**. Hace falta gold humano de hojas/oclusiones/identidad y fases tácticas para validar cualquier integración de esas variables. Véanse `verification/blade_review_verified.json`, `verification/blade_visual_limitations.json` y `GUIA_COLAB.md`.

## Revisión anterior: luces, audio y dos luces

| Problema comprobado | Cambio | Límite |
|---|---|---|
| Conteos de luces booleanos/no enteros, encendidos inválidos o conteos contradictorios podían pasar sin bloquear | Validación explícita y bloqueo de incoherencias, sin cambiar `y` | Un desacuerdo de señal y marcador exige revisión, no una etiqueta fabricada |
| La pérdida global podía favorecer un candidato que falla en dos luces | Receta opcional con el mismo subconjunto de dos luces para early stopping, poda y selección | Requiere datos adecuados; no sustituye test ni inventa un conjunto difícil |
| La web omitía el arma y los diagnósticos del motor | Arma elegida por el usuario, comprobada y enviada; diagnóstico y audio visibles | No se aplica florete por defecto a un arma desconocida |
| El medidor web sustituía la función neural y anulaba la validación portable | Se preserva el callable verificado; no se publica un tiempo de modelo que no se haya medido | Gate intacto; carga y ejecución neural verificadas en un puente con extracción controlada |
| Disponibilidad de una/dos luces y audio poco visible en la evaluación | Estratos completos, denominadores, abstenciones y conflictos por clip | La etiqueta de ganador de la fuente no es gold humano de prioridad |

Pasan **979 pruebas CPU**, **36 casos de navegador con respuestas controladas**, 25 invariantes, 20 controles de workspace, 23.332 aserciones de idiomas, typecheck y build. Se ha comprobado la inferencia de una señal derecha pese a hipótesis izquierda, dos luces sin premiar automáticamente la primera y espada sin prioridad binaria. Las pruebas API comprueban que el arma y los diagnósticos llegan al destinatario correcto; el navegador no se presenta como una nueva evaluación de vídeo real.

Los seis ajustes controlados comparan tres perfiles y dos semillas; se agrega la pérdida por perfil y la semilla final queda fijada a cero, no se elige la más favorable. Dos trials nativos adicionales y la exportación/recarga/reanudación prueban el mecanismo, no un nuevo óptimo deportivo. **No se despliega el modelo sintético.**

Sobre dos clips reales de entrenamiento, veinte transformaciones por perfil conservaron el 97,5 % de los frames utilizables con la aumentación conservadora, frente al 35,8 % con una configuración agresiva sólo diagnóstica; ésta produjo cinco variantes sin frames utilizables. Estos porcentajes son soporte de observaciones, no accuracy. Un tono de zumbador sintético afecta a los siete rasgos de audio existentes y la normalización usa la señal completa: no se afirma detección pura de contacto ni causalidad anticipada.

Un censo de candidatos históricos encontró 202/17/22 ejemplos heredados de train/val/test, con 46/7/0 de dos luces y 123/0/0 con valores de audio. Ninguno aporta todos los marcadores temporales actuales. No se promocionan a corpus verificado ni se redistribuyen para crear un holdout aparente. La prioridad es ampliar y anotar material independiente de dos luces con audio, no multiplicar copias ni buscar hiperparámetros sobre una validación sin esa modalidad.

Se preservan las doce fuentes nucleares verificadas de rasgos/modelo/trainer, el esquema F78, los cuadernos 01 y 03 y los 98 archivos del artículo. El cuaderno 02 y la capa de receta/QC/inferencia web sí cambian de forma declarada. El Store antiguo que no pasa el contrato sigue intacto. No se ejecuta Colab/CUDA real ni se compila el PDF del artículo. Evidencia: `verification/signal_review_verified.json`.

## Revisión anterior: fiabilidad y continuidad de la web

| Antes | Después | Comprobación |
|---|---|---|
| Un país no textual en recientes podía dejar la web en blanco | Identidad recuperable; metadatos opcionales inválidos quedan desconocidos | Inicio, historial y búsqueda sin excepciones; el original almacenado se conserva |
| Una lista de perfiles inválida podía romper el inicio | Error visible y reintento recuperable | Respuesta mal formada seguida de válida |
| Reintentar la búsqueda reutilizaba la respuesta mal formada de caché | Se invalida esa búsqueda antes de solicitar de nuevo | Dos solicitudes y recuperación de sugerencias |
| Salir de Vídeos perdía filtros y selección | URL con parámetros `video_*`, historial y restauración de paginación | Cambio de pestaña, recarga, atrás/adelante y limpieza de filtros |
| Un formateador de país por llamada | Un formateador por idioma | 12.000 llamadas: mediana 173,34 → 26,47 ms; etiquetas idénticas |

Pasan 81 casos de navegador, 25 invariantes, 20 pruebas de workspace, typecheck, build y 23.222 aserciones de idiomas. Los casos se distinguen: 45 usan la API local real; 30 introducen condiciones de error/datos controlados; seis verifican teclado, foco, idiomas y temas. La medida de formato excluye red, React y composición de la página. Los clips sin vídeo o evidencia de pose siguen declarándose no disponibles, y el contenido remoto sigue requiriendo consentimiento.

Esta revisión no modifica algoritmos, cuadernos ni el estudio trilingüe. La ejecución Colab/CUDA real y la compilación del PDF del artículo conservan sus límites anteriores. Evidencia: `verification/web_review_verified.json`.

## Revisión anterior: mejora medible y tercera edición italiana

- **Evaluación agrupada:** 4.000 predicciones sintéticas, 800 asaltos, tres repeticiones por método. Mediana 1,370 s frente a 0,352 s; ratio 3,895. Las filas aportadas a las métricas bajan de 3.308.000 a 28.000 y el informe conserva el mismo SHA-256 numérico. No mide entrenamiento, inferencia, extracción ni GPU.
- **Marcadores booleanos:** ocho casos controlados antes aceptados como 0/1 pasan a inválidos. Se conserva el valor original y no se fabrica una cadena de tocados. Si el tipo ya se perdió convirtiéndose en un número en un archivo histórico, no puede recuperarse por conjetura.
- **Regresiones:** 959 pruebas CPU, cero fallos/errores/omisiones; incluye ajuste local pequeño, continuidad y exportación. No es una ejecución de Colab real.
- **Web:** 45 casos EN/ES/IT contra el backend nuevo, sin errores JavaScript/API, desbordamientos ni peticiones externas; también se repitieron typecheck y 41 invariantes de datos/workspace. No se ha cambiado el diseño para aparentar una mejora deportiva.
- **Estudio:** italiano completo, 28 fuentes LaTeX entre tres idiomas, 49 medidas y 48 figuras. Citas, estructura y cantidades contrastadas; no se ha compilado el PDF montado ni certificado su composición página a página.

Se mantiene TemporalNet d64 y la receta conservadora explicada en `GUIA_COLAB.md`. La mejora no demuestra que sea la mejor arquitectura ni establece nueva precisión física/arbitral. Evidencia actual: `verification/improvements_verified.json` y `verification/trilingual_review.json`.

## Revisión editorial anterior del estudio científico

El artículo EN/ES ha sido reorganizado alrededor de entidades y observaciones: tiradores, asaltos/relevos, estados de tanteo, clips, segmentos y poses. Se explican de forma explícita orden ordinal frente a tiempo físico, incrementos simples/dobles/huecos, identidad de actor y agregación con denominadores propios. Se han eliminado las secciones y entradas de apéndice sobre peticiones, recuperación técnica de datos, interfaces y despliegue.

Se conservan exactamente el catálogo de 49 medidas, los datos numéricos de figuras y la bibliografía. Los apéndices científicos son regenerables sin restaurar el contenido retirado. La figura conceptual 01 se ha actualizado en ambos idiomas; las otras 30 figuras conservan sus bytes. La revisión estática no sustituye una compilación ni acredita maquetación final; el PDF del artículo permanece aplazado. La aplicación y los cuadernos no se han modificado por esta revisión.

## Revisión de interfaz Arena EN/ES/IT

Se ha rediseñado el frontend, no los algoritmos ni los cuadernos. La nueva interfaz incorpora perfiles compactos, laboratorio de medidas, arena de duelo A/VS/B, replay de pose/gráficos y controles comunes. El inglés es el valor inicial; español e italiano se eligen en Ajustes. Los catálogos son locales, con unidades y números intactos.

Se revisaron desbordamientos móviles, foco y scroll de diálogos, selecciones de medidas, contraste del modo claro, nombres/países en el duelo y actualizaciones de gráficos. Se corrigió un desbordamiento causado por relación de aspecto/altura mínima en arbitraje; el entrenador usa cabecera compacta y los formateadores numéricos se reutilizan con caché limitada. Una espera excesiva de la prueba de duelo era causada por esperar imágenes diferidas fuera de pantalla, no por falta de resultados.

Las insignias de país ya no solicitan el CDN que había quedado pendiente en la revisión anterior. No se descargaron imágenes, fuentes o librerías nuevas. Se conservan consentimiento del vídeo original, procedencia, cuarentena, máscaras y separación de historiales. Textos opacos de la fuente y publicaciones literales no se convierten en traducciones inventadas.

Los resultados actuales se detallan en `verification/ui_verification.json`. Las tablas siguientes y los JSON anteriores describen sus pasadas históricas: no se cuentan otra vez como pruebas nuevas. Las revisiones de navegador no garantizan ausencia de defectos en todo dispositivo físico; GPU/Colab real y exactitud deportiva independiente continúan con sus límites declarados.

## Qué se entregó y probó en las pasadas anteriores

| Área | Evidencia disponible | Alcance real |
|---|---|---|
| Algoritmos, contratos y cuadernos | Suite completa anterior: 953 pruebas CPU, 0 fallos, 0 errores y 0 omisiones | Regresiones, máscaras, unidades, integridad, selección, entrenamiento pequeño y portabilidad; no precisión deportiva independiente |
| Frontend | 20 invariantes y build TypeScript/Vite válido | React compilado, recursos referenciados y controles de interfaz |
| Navegador con API real | 27 comprobaciones; perfiles, gráficos, replay, vídeo local, FIE EN/ES | Pruebas locales de escritorio/móvil; no todos los dispositivos físicos |
| Importación de workspace/modelo | 12 controles con datos y modelo de ingeniería identificados | Preparar sin activar, comprobar contrato, activar expresamente, conservar originales y reutilizar medidas |
| Reinicio | 4 comprobaciones reales del servidor | Recuperación del workspace y verificación del modelo al volver a arrancar |
| Aplicación reubicada | 7 comprobaciones de API, caché y assets | Seis NPZ reales de demostración, caché FIE y foto local sin red; ningún modelo sintético activo |
| PDF de la web | Tres documentos reales, 18 páginas renderizadas y revisadas | Diseño oscuro en español, ámbito explícito, sin texto fuera de página ni valores técnicos de ausencia en las medidas |
| Artículo científico | LaTeX EN/ES, bibliografía, 32 figuras PDF, imágenes y controles estáticos | El PDF montado del artículo sigue pendiente por decisión del usuario |

Los JSON detallados se conservan en `verification/`. La revisión compacta añade su propia comprobación sin nuevas descargas en `offline_verification.json`; no vuelve a etiquetar las pruebas anteriores como si fueran pruebas nuevas de GPU.

## Qué mejoró, qué falló y cómo se resolvió

| Hallazgo | Corrección o decisión | Lo que sigue sin demostrarse |
|---|---|---|
| Muestreos a 29,99/50/60 fps y conversiones temporales podían confundirse con observaciones nuevas | Tiempos, máscaras y linaje explícitos; separación de observado, interpolado y ausente; cortes no unidos artificialmente | Mayor resolución física por interpolar; no se sintetizan fotogramas de vídeo |
| Geometría anisótropa y referencias de cámara podían distorsionar desplazamientos | Cálculos coherentes con coordenadas y unidades; corrección de dirección del paneo y rechazo de calibraciones no respaldadas | Distancias/velocidades métricas independientes de escala corporal o perspectiva |
| Algunas poses seguían a un árbitro o tenían articulaciones mal situadas | Selección revisada y cuarentena conservadora de hashes concretos; replay diagnóstico y escalares retenidos | Corrección completa de todos los fotogramas o exactitud anatómica global |
| Luces y señales acústicas no son un reloj de contacto físico | Anclas declaradas, soporte temporal y retardos desconocidos explícitos; no se impone una constante universal | Latencia calibrada del aparato/overlay y simultaneidad arbitral certificada |
| Metadatos de FIE, fragmentos locales, individuales, relevos y equipos podían mezclarse | Identidades, formatos, alcances y denominadores separados; resultados finales no inferidos de clips incompletos | Vinculación automática de cualquier vídeo con cualquier publicación FIE |
| El índice antiguo ocultaba cambios del manifiesto y podía producir falsos hits | Overlay semántico autoritativo, respeto a missing explícito e invalidación; puente completo productor → ZIP → web probado | Equivalencia de una extracción antigua con una extracción nueva por compartir nombre |
| Recalcular todo al mover datos hacía más lenta la importación | Medidas y replay materializados con hashes, método, unidades y procedencia; lectura histórica distinguida de recálculo | Que un hash válido certifique la calidad deportiva del detector |
| La UI esperaba una versión de modelo textual y la API devolvía `3` numérico | Contrato de presentación corregido y regresión con la respuesta real | Aceptación de modelos sin pasar los validadores del backend |
| Una prueba leía el estado antes de terminar la activación | El test espera la confirmación de la respuesta y el cierre de la interfaz | No era un fallo del algoritmo ni evidencia de una activación incorrecta |
| Los PDF perdían el ámbito de la muestra y mostraban medidas bloqueadas por mezcla | Propagación de filtros, selección explícita y ámbito en portada; comparación sólo cuando es compatible | Mezclar todos los ámbitos o generar percentiles sin población válida |
| Una foto cacheada se anunciaba pero no se servía sin conexión FIE | Lectura del fichero local sin pedir perfil online; identidades ambiguas no se escogen arbitrariamente | Vigencia actual de la foto o de un ranking histórico |
| Rutas profundas de Windows provocaban errores de archivo al añadir hashes/checkpoints | Verificación y uso recomendados en rutas cortas; sin cambiar políticas del sistema | Soporte de cualquier profundidad de ruta en todas las configuraciones Windows |
| Cuadernos/modelos podían depender del ordenador de origen | Contratos de features/máscaras/normalizador, bundle portable v3 y pruebas numéricas de conformidad CPU | Ejecución real Colab/CUDA en este equipo o instalación limpia en cada SO |
| Interrumpir el entrenamiento podía perder trayectoria y estado | Checkpoints de época con pesos, optimizador, historia y RNG; continuidad CPU contrastada | Identidad bit a bit en CUDA, otro entorno o una receta cambiada |
| El conjunto histórico de 81 etiquetas se había descrito como gold humano | Se corrige expresamente: son etiquetas LLM/pseudo-gold; no certifican exactitud | Evaluación independiente humana de los detectores |
| Acceso a recursos externos/herramientas restringido | No nuevos intentos en esta revisión; recursos pendientes para una decisión futura | PDF del artículo compilado o dependencias descargadas sin acceso autorizado |
| Dependencia opcional de una bandera en `flagcdn.com` durante la prueba sin red | Petición bloqueada antes de transferir el recurso; sin reintento. El componente dispone de fallback local | No se declara disponibilidad offline de todas las banderas. El informe bruto conserva el control de «cero errores de recursos» como fallido, no se maquilla como aprobado |

## Decisiones de entrenamiento

- Referencia: TemporalNet pequeña, híbrida TCN + Transformer, d64 y 78 features temporales, hasta 135 pasos. El tamaño no significa que sea la arquitectura óptima.
- Objetivo supervisado actual: izquierda/derecha para el ganador del tocado de florete a posteriori. No es un pronóstico previo del asalto.
- Entradas numéricas y máscaras, no entrenamiento sobre píxeles RGB. Se conserva el contrato de unidades, observaciones y contexto.
- Normalización ajustada en train; controles de separación de particiones y de procedencia. No sustituir test por validación.
- Optuna desactivado por defecto; sin búsqueda masiva ni modelos grandes por defecto.
- Sin time-warp ni tareas auxiliares no validadas en la receta conservadora.
- No se promueven técnicas de interpolación o fusión de señales sólo porque parezcan más suaves. Se conserva el resultado que la evidencia permite, incluidos desconocido y abstención.
- La exportación portable no ejecuta Python arbitrario ni modifica fingerprints para hacer pasar un modelo incompatible.

## Pendientes explícitos

1. Ejecutar una primera prueba real en el runtime Colab/GPU elegido por el usuario, cuando estén disponibles los recursos locales/autorizados.
2. Revisar el QC de un lote pequeño antes de ampliar al catálogo. Los 140.739 registros no equivalen a vídeos descargables ni ejemplos entrenables.
3. Obtener anotación humana independiente y una evaluación separada antes de afirmar precisión deportiva.
4. Calibrar escala, perspectiva y latencias con referencias físicas apropiadas si se necesitan magnitudes físicas más precisas.
5. Reextraer y revisar los casos puestos en cuarentena. No basta con ver un fotograma mejor.
6. Compilar y revisar todas las páginas de los artículos LaTeX cuando se autorice y exista un entorno TeX accesible.

## Qué se quitó para aligerar

No se incluyen node_modules, entornos virtuales, bytecode, mapas de código, cachés TeX, builds viejos ni vídeos originales. La distribución web conserva 24 archivos referenciados por el build actual: quitarlos impediría arrancar la interfaz.

Se sustituyen los PNG individuales redundantes de las páginas de los informes por sus PDF originales y atlas compactos. Los JSON históricos pueden nombrar aquellos PNG como evidencia de la pasada anterior; esta revisión conserva los documentos completos y las vistas conjuntas. La entrega anterior no se ha borrado.

El fuente TypeScript, los algoritmos, las pruebas y los cuadernos sí se conservan: son material de mantenimiento y reproducibilidad, no cachés de compilación.

## Política para recursos restringidos

No reintentar descargas ni cambiar mirrors, autenticación, certificados, TLS o políticas para sortear un acceso restringido. Registrar el recurso y el paso bloqueado, mantener el resto de la entrega utilizable y dejarlo pendiente. En esta revisión no se consulta ni descarga nada nuevo de servicios externos.
