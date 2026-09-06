# Primera prueba de los cuadernos

## Estado exacto

Los tres `.ipynb` se entregan completos, con celdas Python comprobadas y pruebas locales de su flujo. Un notebook no necesita un ejecutable «compilado»: se conserva el código editable; los tests comprueban sintaxis, contratos y ejecución local.

Hay pruebas de ingeniería con fixtures controladas y una demo de seis extracciones reales. **No se afirma que se haya ejecutado esta entrega en una GPU real de Colab, montado Drive ni instalado un entorno limpio en otro ordenador.** Esas comprobaciones se hacen en tu primer runtime real, sin saltarse los errores.

El flujo normal tiene dos partes:

1. `colab/notebooks/01_Data_and_Evidence.ipynb` — preparar datos, poses, señales, calidad y Store.
2. `colab/notebooks/02_Training.ipynb` — entrenar, evaluar y exportar el workspace con modelo.
3. `colab/notebooks/03_Shared_Web_App.ipynb` — opcional; abre la misma web si no la usas en el PC.

## Qué fichero corresponde a cada cosa

| Fichero/carpeta | Uso |
|---|---|
| `FENCINGLY.zip` de esta entrega | Release de código de confianza, con la misma web y los mismos helpers |
| `webapp/` ya descomprimido | `RELEASE_ROOT` en Jupyter local o en un runtime que ya tenga el código |
| ZIP exportado por 01/02 | Workspace de datos/modelo; no sustituye el ZIP del release |
| `webapp/data/all_gfy_info.json` | Fuente del catálogo, no todos los vídeos |
| `GLOBAL_REGISTRY` | Registro persistente de particiones que debes conservar |
| Fichero de pesos de pose y vídeos propios | Entradas locales/autorizadas; no están incluidos los vídeos ni pesos YOLO |

No uses los notebooks bajo `webapp/tests/fixtures/legacy_notebooks`: sólo sostienen regresiones históricas.

## Paso A — apertura segura, sin descargas

1. Abre 01 en Jupyter o súbelo a Colab cuando decidas hacer la prueba en ese servicio.
2. En un PC, fija `RELEASE_ROOT` a la carpeta `webapp` de la entrega, usando una ruta corta. En Colab puedes proporcionar el ZIP de release que ya tienes; **no hace falta clonar nada de GitHub**. Si prefieres clonar, la celda 2 admite además una tercera vía opcional descrita más abajo.
3. Si dispones del SHA-256 entregado junto al ZIP, úsalo en `EXPECTED_RELEASE_SHA256`. El hash del helper fijado dentro del notebook debe coincidir: **no lo cambies para eludir un error**.
4. Mantén `INSTALL_MISSING=False`. Revisa el informe de dependencias. Si falta alguna, apunta su nombre y detén esa parte; no intentes descargarla en esta revisión.
5. Para una primera pasada sin servicios externos, usa `USE_DRIVE=False`, `DOWNLOAD_MISSING=False`, `RUN_FIE_PREFETCH=False` y `FIE_ONLINE=False`. Deja `RUN_DATA=False` y `RUN_TRAINING=False` hasta revisar rutas y recursos.
6. No actives el montaje de Drive, descargas o enlaces externos si no quieres usar esos servicios. Una ruta local que contiene la palabra «Drive» no garantiza persistencia.

**Resultado esperado:** el release se reconoce y el informe describe las dependencias disponibles. Un entorno incompleto se informa, no se disfraza como listo.

### Las tres vías de la celda 2, y sus variables

La celda 2 es idéntica en los tres notebooks y admite exactamente tres orígenes, en este orden de prioridad. Todas dejan
`ROOT` apuntando a la misma carpeta `webapp` y todas registran su procedencia en `RELEASE_PROVENANCE`.

| Variable de entorno | Vía | Por defecto | Para qué sirve |
|---|---|---|---|
| `FENCINGLY_RELEASE_ROOT` | 1. carpeta ya extraída | vacía | Ruta al `webapp` del release. En PC es la opción normal. |
| `FENCINGLY_RELEASE_ZIP` | 2. ZIP privado | vacía | Ruta al ZIP. En Colab, si está vacía se abre `files.upload()`. |
| `FENCINGLY_RELEASE_SHA256` | 2. ZIP privado | vacía | SHA-256 del ZIP completo. Opcional; si falta, la procedencia queda como `user_must_trust_release_source`. |
| `FENCINGLY_RELEASE_GIT` | 3. clon | vacía | URL **HTTPS** del repositorio. Vacía = no se clona nada. |
| `FENCINGLY_RELEASE_GIT_REF` | 3. clon | `main` | Rama o etiqueta del clon superficial. |
| `FENCINGLY_RELEASE_COMMIT` | 3. clon | vacía | Commit completo de **40 hex**. **Obligatorio al clonar.** |

La vía 3 no sustituye a las otras dos: si `FENCINGLY_RELEASE_GIT` está vacía, el comportamiento es exactamente el
anterior y el flujo del ZIP subido a mano sigue siendo el predeterminado. Publicar el código es decisión tuya.

Al clonar se hace `git clone --depth 1 --branch <ref>` sobre una carpeta nueva y **no se relaja la integridad**:

1. La rama es móvil, por eso el pin de commit es obligatorio. Si `HEAD` no es exactamente `FENCINGLY_RELEASE_COMMIT`,
   la celda se detiene. Obtén el valor con `git ls-remote <url> refs/heads/<rama>` y revísalo antes de fijarlo.
2. Después se comprueba el SHA-256 de `fencingly_v2/artifact_bundle.py` contra `HELPER_SHA256`, igual que en la vía del ZIP.
3. Un commit fijado prueba **qué** árbol se ejecuta, no **quién** lo escribió. No actualices el pin sin leer el diff.

El repositorio debe exponer el `webapp` en **una sola** de estas tres formas, las mismas que acepta el ZIP:

```
<raíz>/FENCINGLY/webapp/{fencingly_v2/, webapp_react/}     ó
<raíz>/webapp/{fencingly_v2/, webapp_react/}               ó
<raíz>/{fencingly_v2/, webapp_react/}
```

Dentro tienen que existir `fencingly_v2/colab_workflow.py`, `training_recipe.py`, `epoch_checkpoint.py`,
`measurement_artifacts.py`, `webapp_react/server.py` y `webapp_react/frontend/dist/index.html` **ya compilado**.
Sin ese `dist` la celda se detiene: el notebook no ejecuta un build de Node ni arranca otro frontend.
Si el repositorio expone dos de esas formas a la vez, la celda también se detiene por ambigüedad.

## Paso B — una sola variable

En Colab, la celda de configuración del notebook 01 tiene **una sola variable visible**:

```python
PERCENT_OF_FOIL_CLIPS = 1.0
```

Empieza con `1.0` (ensayo rápido y representativo) y sube a `100.0` para el corpus completo. Después,
Entorno de ejecución → Ejecutar todo. No hay nada más que rellenar: el notebook descarga el catálogo público y
los pesos YOLO-pose si no los tiene, elige el registro GLOBAL en Drive, deduce el perfil de pose, los hilos,
la paralelización de descarga, el presupuesto de ventana decodificada, cada cuánto guarda un snapshot y el
borrado de los MP4 ya procesados, y arranca.

**Qué significa el porcentaje.** No son «los primeros N». `stratified_percent_sample` reparte la muestra de
forma **proporcional por torneo** (reparto por mayor resto) y dentro de cada torneo alterna los asaltos,
ordenando ambos por SHA-256 de «semilla|clave». Como las particiones están congeladas por torneo, la
proporción train/val/test de la muestra coincide con la del corpus: medido sobre los 25.139 clips de florete
elegibles, un 1% (252 clips) reproduce las proporciones del 100% con una desviación máxima de 0,22 puntos y
cubre los 21 torneos, 252 asaltos y 219 tiradores. La semilla es fija: la misma petición da los mismos clips.
Por debajo del 0,1% hay menos clips que torneos y la cobertura ya no es completa.

**Antes de trabajar, el notebook juzga el runtime.** Se imprime dispositivo, vCPU, RAM libre, segundos por
clip estimados y horas estimadas. Si no hay GPU y pides más clips de los que admite el modo CPU, se detiene
con el camino exacto del menú de Colab. Los clips que fallen se cuentan **por motivo** y se imprimen: nunca
desaparecen en silencio.

### Si prefieres el control manual

Todas las variables de entorno `FENCINGLY_*` siguen mandando sobre cualquier valor derivado:
`FENCINGLY_PERCENT`, `FENCINGLY_N_CLIPS` (recupera la selección por número exacto), `FENCINGLY_SOURCE_JSON`,
`FENCINGLY_POSE_WEIGHTS`, `FENCINGLY_SPLIT_REGISTRY`, `FENCINGLY_LOCAL_CLIPS_DIRS`, `FENCINGLY_WEAPON`,
`FENCINGLY_RUN_DATA`. Fuera de Colab, `SOURCE_JSON` y `POSE_WEIGHTS` no se descargan solos: fíjalos tú.
El registro GLOBAL debe ser persistente y el mismo para todas las armas y ejecuciones; perderlo rompe la
separación train/test de todo lo anterior. `FIE_CACHE_SOURCE` sigue disponible para reutilizar la caché FIE
entregada sin consultar la red.

### Qué revisar antes de ampliar

- Hay un estado por clip: procesado, reutilizado, fallido o no elegible, sin confundirlos.
- NPZ, calidad, medidas y replay existen para los éxitos declarados.
- Tiempos, fps, cortes y máscaras tienen procedencia. Ausente no se ha convertido en cero observado.
- Identidades, arma, género, formato y marcador no cambian por recuperar un caché antiguo.
- El Store derivado y sus particiones pasan el contrato antes de entrenar.
- Los clips que fallen conservan información para diagnosticarlos; no se «completan» con medidas inventadas.

Si una URL o servicio exige autenticación, devuelve acceso restringido o no está disponible, deja ese recurso pendiente y sigue sólo con las entradas locales que sí cumplan los controles. No repitas intentos ni cambies vías de acceso.

## Paso C — entrenamiento pequeño y exportación

### Receta real y límites

El objetivo supervisado actual es **florete, lado premiado después del tocado**, no anticipación ni explicación arbitral independiente. TemporalNet d64 tiene 188.063 parámetros: proyección de 78 rasgos, cuatro bloques TCN con dilataciones 1/2/4/8, dos capas Transformer de cuatro cabezas, agregación temporal enmascarada y dos clases. Luces y audio pueden aportar atajos; por eso se comparan baselines y no se interpreta el acierto como comprensión del reglamento.

| Parámetro de la receta inicial | Valor |
|---|---|
| Ventana / representación | Hasta 135 instantes; 78 rasgos |
| Épocas / paciencia | 12 / 4 |
| Lote inicial | 8, sujeto al plan de recursos |
| Optimizador / máximo de OneCycle | AdamW / 0,001 |
| Weight decay / label smoothing | 0,01 / 0,05 |
| Dropout / norma máxima del gradiente | 0,15 / 1 |
| Semilla / búsqueda Optuna | 7 / desactivada |
| Auxiliares / deformación temporal | Peso cero / desactivada |

En una ejecución nueva **sin CUDA**, el cuaderno reduce a un máximo de dos épocas, paciencia dos y lote cuatro. Ese modo sirve para una prueba local acotada. El presupuesto por defecto de la receta es de 2 GiB; el cuaderno calcula su presupuesto a partir de la mitad de la RAM libre. La reanudación selecciona explícitamente la configuración guardada y no altera lote o plan para acomodar otra máquina. CUDA contempla precisión mixta y una prueba previa de capacidad; su disponibilidad y continuidad reales no están demostradas aquí.

La aumentación conservadora permite espejo con probabilidad 0,5 y perturbaciones pequeñas de inicio, cámara y articulaciones. Son hipótesis de invariancia que deben evaluarse, no garantías físicas. El modelo se selecciona por pérdida de validación; test no participa en esa selección. La calibración exige suficientes ejemplos utilizables y no transforma una muestra pequeña o sesgada en evidencia independiente.

La revisión posterior conserva esta arquitectura y receta. Optimiza la agregación por grupos sin modificar sus resultados y rechaza marcadores booleanos antes de que se conviertan en puntos o etiquetas coherentes. La mejora medida de unas 3,9 veces corresponde sólo a la agregación de 4.000 predicciones sintéticas; no a toda la ejecución ni a precisión deportiva.

### Opcional: selección centrada en dos luces

El cuaderno 02 incorpora la opción `SIGNAL_EXPERIMENT`, desactivada por defecto; ponla en `True` sólo para un experimento nuevo. Con `VALIDATION_FOCUS="two_valid_lights"`, el trainer recibe sólo esos casos de validación para early stopping, poda y selección. El conjunto de entrenamiento no se reetiqueta ni se cambia silenciosamente. Si no hay casos utilizables, se para, sin recurrir a una luz o a test. Los informes finales conservan `signal_strata`, `audio_strata` y `signal_evidence`, incluidos denominadores y abstenciones.

`AUGMENTATION_PROFILE` permite `none`, `flip` o `conservative`. Si activas Optuna, `SEARCH_AUGMENTATION` añade ese perfil y `SEARCH_REGULARIZATION` añade weight decay (0,0001–0,03) y label smoothing (0/0,05/0,1). El límite de trials no aumenta. Compara varias semillas como repeticiones y su estabilidad, no elijas sólo la más favorable. Cambiar de experimento requiere otro workspace de 01; reanudar conserva la configuración elegida.

La representación sigue siendo F78: ya contiene señales luminosas/tiempos, siete rasgos de audio, disponibilidad, velocidades, extensión y descriptores de mano y distancia. Mano adelantada no es identificación verificada de mano armada; un transitorio no es contacto demostrado; velocidad o primera luz no son prioridad arbitral. No se insertan etiquetas de ganador/prioridad como variables de entrada ni columnas nuevas en pesos antiguos.

### Datos que faltan antes de afirmar una mejora

Un censo local adicional de dos carpetas históricas de florete, después de filtrar incoherencias de metadatos, encontró lo siguiente. **Son candidatos, no el corpus validado de los experimentos anteriores ni nuevos holdouts independientes.**

| Split heredado | Candidatos | Dos luces | Audio con valores | Dos luces + audio |
|---|---:|---:|---:|---:|
| train | 202 | 46 | 123 | 24 |
| val | 17 | 7 | 0 | 0 |
| test | 22 | 0 | 0 | 0 |

Ninguno incorpora todos los marcadores temporales actuales. No se han añadido esos marcadores por conjetura ni se ha relajado la compatibilidad de Store. La demo de seis extracciones tampoco sirve como evaluación multimodal: tiene cero audio, una muestra de dos luces en val y ninguna en test. Aumentar copias de train o hacer más trials no corrige esa carencia de evaluación.

El siguiente paso científico es obtener material autorizado de **dos luces y audio** en grupos nuevos, con ambos resultados, distintos tiradores y retransmisiones; verificar reloj/identidad de manos y anotar señal, contacto, interpretación de prioridad y punto concedido por separado. Conserva el registro global y el historial de uso: reorganizar o renombrar lo ya examinado no crea independencia. Compara pose, pose+luces, pose+audio y combinación completa sobre el mismo protocolo antes de añadir una variable o promover un modelo.

En controles sobre dos clips reales de **train**, la aumentación conservadora retuvo aproximadamente el 97,5 % de los frames utilizables; una configuración agresiva sólo diagnóstica retuvo el 35,8 % y produjo cinco variantes vacías de veinte. No es una comparación de precisión. Un zumbador sintético afectó a los siete canales de audio existentes: no son variables puras de hoja, y la normalización de señal completa es retrospectiva. Los ajustes CPU, trials y recarga portable de esta revisión son controles sintéticos, no una mejora deportiva demostrada. Evidencia: `verification/signal_review_verified.json`.

1. Abre 02 con el mismo release.
2. Proporciona el workspace de 01 mediante la configuración de entrada del cuaderno. No mezcles archivos de varios releases ni reutilices a ciegas una carpeta histórica.
3. Comprueba que existen train, val y test válidos y separados. Cuatro clips pueden no bastar para formar un corpus entrenable: el error de elegibilidad es correcto y no se resuelve duplicando ejemplos.
4. Mantén `N_TRIALS=0` para la primera ejecución. La receta de referencia usa TemporalNet d64/78 features y un lote pequeño; no es una competición de modelos ni un resultado óptimo demostrado.
5. Activa `RUN_TRAINING=True` cuando los contratos y el presupuesto de memoria pasen.
6. Revisa pérdidas, número de ejemplos, abstenciones, selección y evaluación. Una ejecución que termina no demuestra precisión deportiva.
7. Exporta el workspace completo con `model_bundle.zip`, no sólo un fichero de pesos. Comprueba el ZIP y conserva el registro global.
8. En la web local: Ajustes → Workspace de Colab → Preparar → revisar → Activar.
9. En Arbitrar, elige explícitamente el arma de cada clip. La pantalla conserva la procedencia de la lectura y la disponibilidad de audio. Una señal válida única no consulta el modelo; dos luces de florete requieren modelo compatible y evidencia suficiente. El cronómetro web no sustituye la función neural protegida ni modifica su recibo portable. `verification/judge_native_bridge_verified.json` prueba carga y llamada neural nativas con una frontera de extracción controlada, no precisión deportiva.

**Resultado esperado:** un modelo compatible se verifica y carga; un modelo incompatible se rechaza sin modificar su fingerprint ni borrar la selección anterior.

## Laboratorio de hojas en imagen — experimental

Desde **Arbitrar → Laboratorio de hojas** puedes comparar fotogramas originales y candidatos superpuestos. El mismo visor aparece en el desplegable de revisión de hojas al examinar un clip desde un tirador o un asalto. Sólo lee artefactos locales precalculados: abrir la página no descarga vídeos ni ejecuta detección. Los ejemplos incluidos se identifican como referencias, no como análisis nuevos del workspace activo.

El método combina líneas finas claras/oscuras, contraste a ambos lados, rechazo de bordes anchos y líneas de fondo, unión de fragmentos con curvatura limitada, hipótesis temporal de mano armada y selección de candidatos a lo largo de la secuencia. El eje del segmento inicial debe pasar cerca de la mano: proximidad por sí sola admitía bordes de pista o cables. Los candidatos del rival pueden hacer ambigua la atribución, incluso si son menos fuertes. No se rellenan huecos ni se dibuja una punta no observada.

**No se ha logrado detección completa, continua y sin errores.** Hay falsos candidatos y pérdidas. En la primera ventana conserva candidatos no verificados en 1 de 36 fotogramas para el lado izquierdo y 4 de 36 para el derecho; en la segunda, 6 de 36 y 2 de 36 respectivamente. Esos conteos no son precisión, recall ni calidad técnica. En la revisión visual del fotograma 297 de la segunda referencia persiste una posible atribución al tirador equivocado. No se deriva prioridad, contacto, parada, respuesta ni una estadística deportiva a partir de estas líneas. El audio continúa siendo opcional en la arquitectura anterior; esta capa visual no lo exige ni lo usa para confirmar contactos.

Para generar una revisión propia con pesos de pose **ya existentes** y un vídeo local:

```powershell
python -B tools/build_blade_review.py --video "C:/mis_datos/clip.mp4" --start-frame 210 --end-frame 246 --weights "C:/mis_modelos/yolo11m-pose.pt" --output "C:/mi_workspace/analysis/blades"
```

El intervalo usa frames originales y final exclusivo. Hay un máximo de 300 fotogramas y un presupuesto de 512 MiB para el RGB de la ventana. No es un límite de RAM total: pose, pesos, copias temporales y otras estructuras necesitan memoria adicional. Un directorio de revisión existente se rechaza, no se sobrescribe: para otro experimento usa una derivación/workspace nuevos. La opción `--anchors` acepta anclas de pose externas explícitamente **no verificadas**, no reconstruye certeza ni sustituye una referencia humana.

La salida liga el vídeo, los fotogramas JPEG, la configuración y el algoritmo mediante huellas. El visor no superpone líneas si falta la imagen, cambia su revisión o no coinciden sus dimensiones. El resultado lleva `human_verified=false`, punta no verificada, prioridad nula y contacto no verificado. Las coordenadas y longitudes están en píxeles de imagen, no en metros ni longitud física completa del florete. Los tiempos dependen de fps declarados, no de un sensor de contacto calibrado.

Para validar una mejora real hacen falta anotaciones independientes por secuencia: mano/cazoleta, partes visibles de cada hoja, oclusiones, identidad, contacto confirmado y fases de parada–respuesta/prioridad por separado. Deben medirse falsas detecciones, cambios de identidad y cobertura, no premiar que el algoritmo dibuje siempre algo. Las revisiones visuales del asistente y los controles sintéticos no son ese gold humano. Evidencia de esta entrega: `verification/blade_review_verified.json`.

## Reanudar sin falsear continuidad

- Usa un checkpoint/workspace correspondiente a los mismos datos, selección y código.
- `USE_SAVED_TRAIN_CONFIG=True` conserva la receta registrada. No cambies hiperparámetros y lo llames continuación idéntica.
- La trayectoria exacta se contrastó en un caso CPU con optimizador/RNG y `num_workers=0`.
- `EXPERIMENTAL_CUDA_RESUME` está desactivado por defecto. La continuidad CUDA exige una decisión explícita y pruebas reales; no se garantiza equivalencia bit a bit.
- Antes de cerrar Colab, guarda y verifica el snapshot por una vía autorizada. Lo que sólo está en `/content` puede perderse al terminar la VM.

## Probar la web sin rehacer builds

Con dependencias ya disponibles, desde `webapp`:

```powershell
python -B webapp_react/launch.py --no-fie
```

No necesitas Node.js ni `npm install` para abrir la web compilada. La carpeta `frontend/dist` es parte del runtime: no debe borrarse. Los sources y ficheros pequeños de configuración se conservan para futuras modificaciones, no son cachés ni builds antiguos.

Para el notebook 03, conserva `FIE_ONLINE=False` e `INSTALL_MISSING=False`, configura el workspace y activa `RUN_WEB` sólo cuando quieras iniciar el servidor. La web local del PC sigue siendo la opción recomendada.

## Repetir comprobaciones locales

Desde `webapp`, usando únicamente dependencias ya instaladas:

```powershell
python -B run_checks.py --pattern test_portable_notebooks.py
python -B run_checks.py --pattern test_training_recipe.py
python -B run_checks.py --pattern test_resume_workflow.py
python -B run_checks.py --pattern test_interop_web_bridge.py
```

El paquete conserva también la suite completa mediante `python -B run_checks.py`. Los tests distinguen datos reales, fixtures sintéticas y controles de presentación. Consulta `verification/` para los resultados registrados; no interpretes estos tests como una ejecución real en GPU o como arbitraje humano independiente.
