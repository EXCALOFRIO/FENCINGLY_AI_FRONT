# FENCINGLY AI

Análisis de esgrima a partir de vídeo: extracción de pose, medidas con unidades reales, cruce con la ficha
FIE y una aplicación web (React + FastAPI) para explorar tiradores, asaltos y evidencia clip a clip.

Este repositorio contiene **solo código**. Los datos pesados se regeneran; ver
[`webapp/data/DATA_README.md`](webapp/data/DATA_README.md).

---

## Estructura

```
webapp/                       aplicación y librería de análisis
  fencingly_v2/               pipeline: pose, calibración, métricas, FIE, entrenamiento
  webapp_react/
    server.py                 API FastAPI
    frontend/dist/            frontend YA COMPILADO  <- se versiona a propósito
  data/                       datos ligeros embebidos (banderas, alturas, atributos FIE)
  tests/                      pruebas de regresión
colab/notebooks/              las tres fases
```

`webapp_react/frontend/dist/` **se versiona deliberadamente**: permite arrancar la web sin instalar Node, que
es lo que hace posible la fase 3 en Colab. No lo añadas al `.gitignore`.

---

## Abrir una campaña de Colab

El [proyecto de extracción y entrenamiento](https://github.com/EXCALOFRIO/FENCINGLY_PROYECTO)
exporta un `visor.json`. En la web, abre **Campañas** y selecciona ese informe.
También puedes crear una copia autónoma desde `webapp/webapp_react/frontend/`
con Node 22 y `npm ci` seguido de `npm run visor`. Abre `webapp/test_output/FencingLy.html`
en el navegador. Puedes copiar ese HTML a otro ordenador y abrir allí tus informes sin instalar Python ni Node.

1. En **Revisar**, arrastra la **Cronología de la acción** o usa las flechas para recorrer los fotogramas del
   informe, incluso sin MP4. Las flechas dobles saltan entre cortes, luces y extremos de movimientos.
   **Ampliar luces** muestra las luces y hasta dos segundos previos a la primera.
   El desfase Δ usa la primera luz detectada como referencia: no mide el contacto ni decide la prioridad.
2. Abre el MP4 del clip seleccionado. Su huella SHA-256 debe coincidir. El visor conserva el fotograma elegido.
   El tiempo se calcula con los fps del informe; el navegador no garantiza una búsqueda exacta en el MP4.
   Anota inicio y, en dos luces, prioridad antes de revelar resultado y estimación. Deja dudosas las
   decisiones que el vídeo no permite tomar.
3. Pulsa **Descargar revisiones** antes de cambiar de informe o salir. Para continuar, abre el mismo
   informe y usa **Cargar revisiones**. El entrenamiento de prioridad acepta esta descarga con `--revisiones`.
4. En **Perfiles**, busca por nombre y filtra por rival, torneo o modalidad. Las tasas muestran
   el número de fragmentos que las sustentan. El marcador previo solo cubre puntos individuales con marcador compatible.

**Muestras y vídeo no son equivalentes.** Las marcas de la primera fila corresponden a muestras exportadas,
no necesariamente a observaciones completas. En **Posiciones** se indica si la muestra pertenece a otro fotograma
y su desfase; **Ir a la muestra** ajusta el cursor. No se cruza un corte declarado para buscar una muestra.
La vista métrica requiere que la escala supere los controles. Las observaciones y los rellenos tienen procedencia propia.

**Controles y trazos opcionales.** Un clip marcado como **Control** es una prueba de material, no un asalto.
Se puede inspeccionar, pero no etiquetar, importar como revisión ni usar en perfiles. Si el informe incluye
trazos, en **Posiciones → Pose** usa **Ir a trazo** o las flechas contiguas. Las marcas doradas de la fila
de muestras señalan fotogramas con candidatos visuales experimentales. Solo se dibujan los segmentos
exportados del fotograma exacto, sin unir huecos. La mano es hipotética: no se confirman la hoja, su
propiedad, la punta, el contacto ni la prioridad. La ausencia de trazo no demuestra ausencia de hoja.

## Arranque rápido (local)

```bash
python -m venv .venv && .venv/Scripts/activate     # Linux/macOS: source .venv/bin/activate
pip install -r webapp/requirements_web.txt
# torch se instala aparte según el entorno

cd webapp
python -B webapp_react/launch.py --fresh --no-fie
```

`--no-fie` usa la referencia local para consultar nacionalidades, banderas, mano hábil y fecha de nacimiento.
Una copia limpia permite acceder directamente a **Campañas**. Para activar el buscador del archivo,
genera un manifiesto según [la guía de datos](webapp/data/DATA_README.md) o selecciona en Ajustes un espacio ya preparado.
El lanzador recuerda el último espacio activado. Usa `--fresh` para abrir los datos incluidos en la instalación.

Para procesar vídeo hacen falta además `webapp/requirements_processing.txt` y una GPU.

---

## Las tres fases

| | qué hace | qué configuras |
|---|---|---|
| **01 Data and Evidence** | descarga clips, extrae pose, mide, borra el mp4, encadena checkpoints | **un número**: `PERCENT_OF_FOIL_CLIPS` |
| **02 Training** | entrena y evalúa a partir del zip de la fase 1 | nada, se adapta al hardware |
| **03 Shared Web App** | sirve la web desde el zip de la fase 2 | nada (opcional: se puede levantar en local) |

Cada fase produce un zip que consume la siguiente. Detalle completo en
[`GUIA_COLAB.md`](GUIA_COLAB.md).

Los notebooks abren el código de tres formas, en este orden: subida de un ZIP de release (por defecto),
`FENCINGLY_RELEASE_ROOT` (ruta local), o clonado de este repositorio con
`FENCINGLY_RELEASE_GIT` + `FENCINGLY_RELEASE_COMMIT` (**el commit es obligatorio**: una rama es mutable y la
verificación de integridad no se relaja al clonar).

---

## Qué establece esto, y qué no

El proyecto es deliberadamente escrupuloso con lo que afirma. Merece la pena saber esto antes de leer
cualquier número que produzca:

- Toda medida lleva **unidad, procedencia, cobertura y dispersión**. La dispersión es dispersión, no un
  intervalo de confianza calibrado.
- La **escala métrica** es el limitante real. Con la altura del tirador conocida el error de escala es
  ~1,1%; sin ella se recurre a la media poblacional por sexo y sube a ~3,5%. Toda distancia en metros
  hereda ese error de forma proporcional.
- **La estatura estimada desde vídeo no se publica.** Se midió contra 335 atletas con altura publicada,
  agrupando por atleta: es peor que predecir la media, así que la aplicación dice «no disponible» en vez de
  enseñar un número. Las alturas conocidas se usan para *fijar* la escala, nunca para «recuperarse» a sí
  mismas — eso sería circular, y el código lo rechaza explícitamente.
- Ángulos, ratios y tiempos son **adimensionales**: no dependen de la escala y no mejoran al mejorarla.
- Los tests son de regresión y contrato en CPU. **No** validan acierto arbitral ni utilidad táctica.

---

## Licencia y datos de terceros

Las alturas y fichas de atletas provienen de fuentes publicadas por terceros (censo público de fie.org y
Wikidata) y **no están verificadas aquí**; cada registro conserva su procedencia. Las banderas son SVG de
`country-flag-icons` (MIT), iconos simplificados, no reproducciones heráldicas verificadas.
