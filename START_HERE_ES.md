# FENCINGLY — entrega privada

## Revisión actual: hojas en imagen, con incertidumbre explícita

**Arbitrar → Laboratorio de hojas** abre una revisión fotograma a fotograma, con original, superposición, acceso al fotograma nativo y JSON. El mismo desplegable está en el visor de clips de tiradores/asaltos. Se leen revisiones locales precalculadas; no se ejecuta un detector ni se descargan vídeos al abrir la pantalla. Los ejemplos incluidos están identificados como referencias, no como análisis nuevos del workspace.

El método combina fragmentos curvos, contraste de líneas claras/oscuras, rechazo de fondo, hipótesis de mano, coherencia del eje con la muñeca y selección temporal. Recupera partes visibles de ambas hojas en un ejemplo claro, pero **no consigue seguimiento completo, continuo y sin errores**. Hay pérdidas y falsos candidatos, incluida una atribución dudosa al tirador equivocado en un cruce. No se convierten en punta verificada, contacto, parada, respuesta, prioridad ni valoración técnica. No cambian F78, la red, sus pesos ni las decisiones del motor anterior.

Se han generado dos ventanas reales de 36 fotogramas y probado además el productor nativo de pose sobre 15 fotogramas. Los conteos de candidatos no son precisión deportiva ni porcentaje de uso del florete. Pasan **1.006 regresiones CPU**, 24 controles de navegador, 28 invariantes, 20 controles de workspace, 23.732 aserciones de idiomas, typecheck y build. Son controles de software, no precisión deportiva; los límites están en `verification/blade_review_verified.json`. `GUIA_COLAB.md` explica la ejecución local acotada, sin descarga de pesos y sin sobrescritura. Siguen pendientes las anotaciones humanas independientes de hoja/contacto/prioridad y los PDF del artículo.

## Revisión anterior: luces, audio y casos difíciles

La lectura distingue una sola luz válida de dos luces. Una única señal derecha no se cambia por una hipótesis de movimiento izquierda; una luz blanca no cuenta como segunda luz válida. En dos luces, la primera señal o la mayor velocidad no se convierten automáticamente en prioridad. Se rechazan metadatos de luces contradictorios, sin reetiquetar el ganador por conjetura.

La web pide el arma del clip y la envía al motor; antes esa información no llegaba y el motor se abstenía correctamente en casos de dos luces con arma desconocida. La respuesta conserva diagnósticos y muestra origen de la lectura y disponibilidad de rasgos de audio. También se elimina la sustitución de la función neural por el medidor de tiempos, que invalidaba correctamente el recibo portable; se conserva el control y se verifica la ruta con carga y llamada neural nativas.

El cuaderno 02 añade la receta opcional `SignalTrainingRecipe`: validación centrada en dos luces, perfiles `none / flip / conservative` y búsqueda limitada de aumentación/regularización. La receta de referencia, TemporalNet y F78 no se sustituyen por un supuesto óptimo. El artículo EN/ES/IT y las definiciones nativas de rasgos permanecen intactos. Los siete rasgos de audio ya existían y pueden captar también el zumbador; no equivalen a contacto demostrado.

**Verificación de esa revisión:** 979 pruebas CPU, 36 casos de interfaz con respuestas controladas, 25 invariantes, 20 controles de workspace, 23.332 aserciones de idiomas, typecheck y build. Los ajustes y trials adicionales son controles sintéticos, no precisión deportiva. El censo local sigue careciendo de audio en validación/test y de dos luces en test; más copias aumentadas no corrigen esa carencia. Véase `GUIA_COLAB.md` y `verification/signal_review_verified.json`.

## Revisión anterior: fiabilidad de la web

Se han corregido páginas en blanco causadas por metadatos recientes/listas de perfiles mal formados y el reintento de búsqueda que reutilizaba una respuesta inválida. Se conservan los nombres válidos y los datos desconocidos no se convierten en ceros. Leer el historial no borra ni modifica su copia almacenada.

Vídeos conserva búsqueda, filtros y clip mediante parámetros `video_*` de la URL: funcionan al cambiar de pestaña, recargar y usar atrás/adelante. Son filtros de la videoteca, separados de los del análisis/PDF. El clip seleccionado se incluye en la lista aunque estuviera más allá de los primeros 60. Se reutiliza un formateador de países por idioma: 173,34 ms frente a 26,47 ms para 12.000 llamadas controladas, no una medida de carga completa de página.

La revisión pasó **81 casos de navegador**: 45 con la API local real, 30 de recuperación/historial con fixtures y seis de controles, foco, idiomas y temas. También pasan 25 invariantes, 20 controles de workspace, typecheck, build y 23.222 aserciones de idiomas. Los 91 archivos backend/algoritmos, los tres cuadernos y los 98 archivos del estudio conservan sus bytes respecto a la entrega anterior. Evidencia actual: `verification/web_review_verified.json`. No se garantiza ausencia de fallos en todos los dispositivos, motores o datos posibles.

## Revisión anterior: mejoras medibles y estudio EN/ES/IT

El estudio está completo en `study/paper/es/main.tex`, `study/paper/en/main.tex` y `study/paper/it/main.tex`: 28 fuentes LaTeX, 49 medidas, 21 temas metodológicos y 48 figuras, 16 por idioma. Se conservan cifras, estructura y citas; el artículo sigue centrado en tiradores, asaltos, tanteos, poses, métodos y evaluación, sin documentación de la web. Los PDF montados permanecen pendientes.

La agregación de evaluación de 4.000 predicciones sintéticas y 800 asaltos pasó de mediana 1,370 s a 0,352 s, unas 3,9 veces más rápida, con el informe numérico idéntico. Esto no equivale a acelerar todo el entrenamiento. También se rechazan marcadores booleanos sin convertirlos en puntos ni etiquetas coherentes; los valores numéricos legítimos no cambian. La arquitectura y los módulos de rasgos/entrenamiento nativo se conservan.

La revisión actual pasó 959 pruebas CPU y 45 casos de navegador con API local. No hubo ejecución real Colab/CUDA/Drive ni nueva referencia deportiva humana. La configuración efectiva, las mejoras y los límites están en `verification/improvements_verified.json`; el estudio trilingüe en `verification/trilingual_review.json`. Los informes anteriores conservados son evidencia histórica, no se cuentan como ejecuciones nuevas. Consulta `GUIA_COLAB.md` para los parámetros y el modo CPU acotado.

## Interfaz Arena · EN / ES / IT

La web se abre en inglés en un navegador nuevo. Ajustes permite elegir español o italiano; la elección se guarda en el dispositivo y se sincroniza entre pestañas. Las traducciones, etiquetas de gráficos y formatos numéricos son locales, sin servicios externos. Nombres propios y documentos originales mantienen su identidad; los textos de fuente no traducibles determinísticamente se identifican como originales. Los PDF de la aplicación siguen en español y lo indican sus controles.

La ficha de atleta, la vista de entrenador, el duelo A/VS/B y el laboratorio de replay comparten superficies, tipografía, botones, selectores y estados de foco. La ficha permite explorar dimensiones y medidas con su unidad y su propio n; los gráficos se amplían. El duelo separa los historiales FIE y local y conserva la orientación A/B. El replay ofrece vista completa/brazos, tiempo compartido con los gráficos y vídeo original independiente.

El estilo deportivo no añade ratings, probabilidades ni valores inventados. Se respetan reducciones de movimiento, teclado, foco de diálogos, huecos sin soporte y cuarentena. La nueva evidencia visual/funcional está en `verification/ui_verification.json`; los informes anteriores siguen siendo históricos, no una certificación nueva de esta interfaz.

## Revisión sin nuevas descargas

Esta revisión usa únicamente los archivos y dependencias ya disponibles. No se han instalado paquetes ni descargado vídeos, pesos, datos FIE o herramientas TeX. Ante acceso restringido, autenticación requerida o una respuesta de denegación, el recurso se deja pendiente: no se reintenta ni se busca otra vía sin una nueva decisión del usuario.

- Primera prueba de los cuadernos: `GUIA_COLAB.md`.
- Aciertos, errores corregidos y límites pendientes: `RESULTADOS_Y_LIMITES.md`.
- Evidencia anterior: `verification/verification_summary.json`.
- Comprobación local de la revisión anterior: `verification/offline_verification.json`.
- Incidencias históricas sin red: `verification/offline_delivery_assessment.json`. La petición opcional de bandera se bloqueó entonces y no se reintentó. En la nueva interfaz, las insignias de país son locales y el componente ya no solicita el CDN.

Si ya tienes las dependencias, abre una terminal en `webapp` y ejecuta `python -B webapp_react/launch.py --no-fie`. No pulses «cargar vídeo remoto» ni enlaces externos durante una prueba sin red. Los comandos de instalación que aparecen más abajo son instrucciones para una preparación futura autorizada, no acciones ejecutadas en esta revisión. Si falta un paquete o un peso, anótalo y detén esa parte.

## Qué contiene

- `webapp/`: aplicación FastAPI + React compilada y código editable. No necesita Node.js para ejecutarse.
- `colab/notebooks/`: los tres cuadernos actuales completos. El flujo habitual necesita **01 y 02**; el 03 sólo abre la misma web desde un notebook.
- `study/paper/`: estudio técnico extenso en inglés y español, bibliografía, 32 figuras PDF y tres imágenes reales identificadas. **Los PDF montados del artículo están aplazados por tu decisión**; las figuras PDF no son el artículo compilado.
- `verification/`: resultados de pruebas, capturas y ejemplos de informes oscuros de la aplicación. Estos informes sí son PDF completos y son distintos del artículo.
- `MANIFEST.json` y `verify_delivery.py`: inventario SHA-256 del contenido inicial.

No se ha publicado nada en GitHub. No se incluyen node_modules, entornos virtuales, ejecutables de dependencias, pesos YOLO, vídeos originales ni un modelo deportivo supuestamente entrenado a partir de la pequeña demo. Los modelos sintéticos bajo las carpetas de pruebas son fixtures de ingeniería y no se activan en la aplicación.

## Inicio en otro PC

Descomprime en una carpeta permanente **de ruta corta**, por ejemplo `C:/FENCINGLY`, y abre una terminal en `FENCINGLY/webapp`. En Windows, las rutas muy anidadas pueden alcanzar el límite de longitud al generar nombres de caché/checkpoints; no cambies políticas del sistema para resolverlo: usa una ubicación corta. La verificación del paquete se realiza fuera del árbol profundo de la auditoría.

1. Instala un Python de 64 bits y crea un entorno virtual. El entorno local efectivamente probado se documenta en `verification/environment.json`; no se presupone que cualquier versión sea equivalente.
2. Instala **PyTorch CPU** desde su distribución oficial, apropiada para tu Python y sistema. La versión usada localmente fue `2.14.0`. No copies un entorno Windows a Colab ni instales un stack CUDA por defecto en el PC.
3. Instala las dependencias fijadas y arranca:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements_web.txt
.venv\Scripts\python -B webapp_react/launch.py
```

Abre `http://127.0.0.1:8000`. En Linux/macOS, sustituye `.venv\Scripts\python` por `.venv/bin/python`. Estas instrucciones no afirman que se haya instalado y probado un entorno limpio en cada sistema operativo: los contratos del modelo se verifican al cargarlo.

Para extraer poses/arbitrar vídeos nuevos en el PC, instala también `requirements_processing.txt` y proporciona pesos de pose legítimos:

```powershell
.venv\Scripts\python -m pip install -r requirements_processing.txt
.venv\Scripts\python -B webapp_react/launch.py --pose-weights "RUTA_LOCAL/yolo11s-pose.pt" --clips-dir "RUTA_LOCAL/mis_videos"
```

No se descarga YOLO al abrir un perfil. Los vídeos remotos sólo se solicitan tras una acción explícita. La inferencia de pose y la clasificación temporal son tareas distintas: un workspace con modelo temporal no incluye automáticamente los pesos del detector de pose.

`--port 8001` cambia el puerto. `--no-fie` trabaja sin nuevas peticiones FIE y permite reutilizar los registros locales disponibles. No expongas esta aplicación local directamente a Internet: no se entrega como servicio multiusuario autenticado.

### Datos incluidos y primera visita

`webapp/data/all_gfy_info.json` conserva la fuente de 140.739 registros, no 140.739 vídeos disponibles. El manifiesto de navegación conserva ese catálogo; la demo sólo incluye **seis NPZ reales de la integración CPU**, sus medidas y replay materializados, y una selección de cachés FIE ya obtenidas. Los recuentos de clips registrados y procesados son deliberadamente distintos. No se han generado medidas para los vídeos ausentes.

La caché FIE no es todo el historial de la federación. Conserva origen, fecha de consulta e integridad; copiarla no la convierte en una consulta nueva. Las fotos y metadatos disponibles pueden ser instantáneas antiguas. Las rutas históricas que aparezcan en procedencia no son instrucciones que debas reutilizar en otro ordenador.

### Importar lo producido en Colab

1. Abre Ajustes → **Workspace de Colab** y elige el ZIP de datos exportado por 02, no este ZIP de código.
2. Pulsa **Preparar workspace**. Se verifican rutas, tamaños, hashes, NPZ y contrato del modelo. Preparar no cambia los datos ni el modelo activos.
3. Revisa el resumen y pulsa **Activar workspace**. Cambian datos y modelo juntos; se conservan las carpetas anteriores y se vacía la caché de interfaz.
4. El lanzador recuerda la selección activada en `webapp/local_state/active_workspace.json`. Las importaciones propias usan rutas relativas a esa carpeta y pueden moverse junto con la aplicación. Los recursos externos requieren rutas válidas en el nuevo PC.

El upload de workspace está limitado a **1 GiB**. Para conjuntos mayores, utiliza un workspace local previamente restaurado y verificado con el helper de artefactos y `--work-dir`, o exporta selecciones por fases; no alteres los límites para hacer pasar un archivo desconocido. El transporte seguro general también tiene presupuestos explícitos de tamaño, número de miembros y expansión.

```powershell
.venv\Scripts\python -B webapp_react/launch.py --work-dir "RUTA_LOCAL/workspace_verificado"
```

`--fresh` vuelve a los datos de demostración sin borrar la selección anterior ni sus archivos. `--check` muestra la configuración de arranque sin lanzar el servidor. Una ruta o modelo guardado desaparecido causa un error explícito; no se elige silenciosamente otro modelo.

## Colab: dos fases efectivas

### 01 — Data and Evidence

Abre `01_Data_and_Evidence.ipynb` en Colab. Selecciona GPU si está disponible y sube el ZIP completo de esta entrega cuando el bootstrap lo solicite. `ROOT` pasa a ser el contenido de `webapp/`; el helper verifica su hash antes de ejecutar código del release. Usa el SHA-256 externo de la entrega en `EXPECTED_RELEASE_SHA256` si dispones de esa referencia de confianza. No cambies el hash del helper para saltarte una incompatibilidad.

Configura la celda de datos antes de activar `RUN_DATA=True`:

- `SOURCE_JSON = str(ROOT / "data" / "all_gfy_info.json")` para la fuente entregada.
- `GLOBAL_REGISTRY`: ruta persistente del registro global de particiones. Si es realmente tu primer registro, autoriza expresamente `CREATE_NEW_GLOBAL_REGISTRY=True`; después conserva ese mismo registro.
- `POSE_WEIGHTS`: fichero local de pesos de pose. `POSE_PROFILE="balanced960"` es la configuración de referencia; no promete una mejora universal frente a 640.
- `LOCAL_CLIPS_DIRS`/`LOCAL_PATHS` para tus vídeos locales, o `DOWNLOAD_MISSING=True` sólo si autorizas la descarga desde los enlaces de la fuente.
- Empieza con `N_CLIPS=4`, comprueba QC y crece por lotes. La disponibilidad de URLs, disco, GPU y etiquetas limita lo que puede procesarse; un catálogo no garantiza descargas válidas.
- Para reutilizar FIE: `FIE_CACHE_SOURCE = str(ROOT / "data" / "fie_tournaments_cache")`. Para ampliar, activa `RUN_FIE_PREFETCH` y `FIE_ONLINE`, con `FIE_EVENTS` e IDs revisados. No se emparejan torneos/personas sólo por nombres parecidos.

Se conservan poses, tiempos, máscaras de observado/interpolado/ausente, calidad, medidas, movimientos y procedencia. Las medidas materializadas evitan repetir el análisis al importar el workspace. Un cambio incompatible en el manifiesto, NPZ o método provoca rechazo/recomputación explícita, no un falso hit.

Se trabaja sobre disco local y se publican snapshots ZIP a Drive. Montar Drive requiere tu autorización; una carpeta con apariencia de Drive no prueba persistencia. Verifica los snapshots antes de cerrar el runtime. Los originales no se modifican y las eliminaciones de descargas propias son opt-in.

### 02 — Training

Abre `02_Training.ipynb`, utiliza el mismo release y restaura el workspace de 01. Revisa las comprobaciones de Store, etiquetas, registro global y particiones antes de activar `RUN_TRAINING=True`.

La receta de referencia es **TemporalNet híbrida TCN + Transformer pequeña**, d64, 78 características, máximo 135 pasos temporales y dos clases izquierda/derecha. No entrena sobre píxeles RGB. Combina pose relativa, distancias/velocidades, brazos/pies, luces y contexto definido en el contrato; las máscaras y unidades acompañan la secuencia. El objetivo supervisado actual es el ganador del tocado de **florete, a posteriori**: no es predicción previa del ganador del asalto ni un sustituto del reglamento o del árbitro.

Los valores iniciales son conservadores: 12 épocas máximas, paciencia 4, lote 8, AdamW y cero trials Optuna por defecto. La anchura d64 y el número de parámetros no demuestran superioridad. Las tareas auxiliares no validadas y el time-warp están desactivados. Las particiones por unidades de competición y la normalización de entrenamiento se validan; no se sustituye test por validación cuando faltan datos.

La reanudación guarda pesos, optimizador, época, historia y RNG. La continuidad exacta se contrastó en un caso CPU interrumpido, con mismo entorno/datos/configuración y `num_workers=0`; **CUDA sigue experimental y no se ha ejecutado realmente aquí**. Cambiar entorno o recetas no se disfraza como continuación idéntica.

La exportación portable v3 conserva datos binarios de pesos, arquitectura soportada, normalizador, contrato semántico y pruebas de conformidad CPU FP32. La web no importa código arbitrario del ZIP. No se modifica el fingerprint ni se activa `allow_legacy` para forzar la carga. La exportación incluye el workspace completo, no sólo los pesos.

### 03 — opcional

`03_Shared_Web_App.ipynb` lanza la misma aplicación React/FastAPI de este release. No es necesario si usas la web local del PC.

## Cómo interpretar los resultados

- Interpolar poses no crea nuevos fotogramas observados ni más precisión física. No se hace interpolación de píxeles de vídeo.
- El cero temporal es un ancla declarada del evento/luz o del inicio de ventana. Los retardos del aparato y del overlay no están calibrados con un valor fijo.
- Metros y m/s derivados de pose son estimaciones cuando dependen de altura/escala asumida. Las referencias 1,77 m y 1,96 m son aportadas por el usuario, no ground truth independiente.
- Formatos individuales, relevos, totales de equipos y tramos desconocidos no se promedian indiscriminadamente. El PDF conserva el ámbito seleccionado; el valor por defecto usa el primer ámbito disponible como la web.
- Los NPZ concretos con problemas revisados pueden ponerse en cuarentena por su hash: sus escalares se retienen y el replay se identifica como diagnóstico, sin afirmar que se haya corregido la extracción.
- Los 81 pseudo-gold históricos fueron etiquetados por LLM. No son un gold humano y los antiguos porcentajes de acuerdo no certifican precisión deportiva.

## Pruebas e integridad

Desde `FENCINGLY`:

```powershell
python -B verify_delivery.py
```

Desde `webapp`, con PyTorch CPU y las dependencias de QA instaladas:

```powershell
.venv\Scripts\python -m pip install -r requirements_qa.txt
.venv\Scripts\python -B run_checks.py
```

El runner limita los hilos, separa el workspace de prueba y usa fixtures identificadas. Las pruebas de contrato, CPU, UI y PDF no sustituyen una evaluación humana independiente ni una prueba real Colab/CUDA. Los informes de `verification/` distinguen esas capas. No se ha rehecho una instalación limpia en cada SO.

Para editar React, usa `npm ci` y `npm run build` en `webapp/webapp_react/frontend`; no hace falta para usar la entrega compilada. La carpeta de distribución contiene sólo los assets referenciados por su manifiesto, no los cientos de builds anteriores.

Para compilar posteriormente el artículo, consulta `study/paper/shared/README.md`. Se requiere un entorno TeX legítimo disponible y una decisión explícita de construirlo. No se ha creado ningún artículo PDF falso ni desactivado TLS para obtener herramientas.
