# Datos excluidos de este ZIP de código

Este paquete contiene **solo código fuente** (`webapp/` + `colab/`). Los datos pesados y las cachés de
ejecuciones previas se han quitado de `webapp/data/`. Aquí se describe qué había, su formato y cómo obtenerlo.
Una copia de código permite abrir informes de Colab en **Campañas** desde el primer arranque.
El buscador de perfiles del archivo local requiere un manifiesto. Si se activa un espacio de trabajo
o se indica `--work-dir`, su manifiesto es obligatorio.

| Ruta (relativa a `webapp/`) | Tamaño orig. | Qué es | Cómo se obtiene |
|---|---|---|---|
| `data/all_gfy_info.json` | 42 MB | Catálogo fuente de 140.739 clips (todas las armas). Lista JSON de objetos `{gfycat_gfy_id, tournament_id, weapon, gender, fotl_name, fotr_name, left_score, right_score, touch, download_url}`. | Descarga pública: `https://clips.fencingdatabase.com/all_gfy_info.json` (ver `fencingly_v2/data_source.py`, `REMOTE_JSON`). El notebook 01 lo apunta con `SOURCE_JSON`. |
| `data/manifest_all.csv` | 47 MB | Manifiesto de navegación derivado del JSON anterior: una fila por clip con identidad de asalto, coherencia de marcador, `split`, `label_ok`, `identity_confidence`, etc. (24 columnas; ver `manifest.build_manifest`). | Se regenera con `fencingly_v2.manifest.build_manifest(json_path, weapon=None, out_csv=...)` o desde el notebook 01. |
| `data/data_version.json` | <1 KB | Versión de los datos (fecha del JSON, hash, recuentos por arma). | `fencingly_v2.dataset_update.stamp(work_dir)`. Se conserva en este ZIP como referencia de la versión usada. |
| `data/npz/*.npz` + `index.csv` | 0,2 MB | Seis extracciones reales de pose (demo de integración CPU). Arrays NumPy comprimidos + índice CSV. | Salida del pipeline de pose (`fencingly_v2.pipeline` / `pose`) sobre los MP4 de `download_url` con pesos YOLO-pose locales. Notebook 01. |
| `data/analysis/measurements/`, `moments/`, `measurement_reviews.json` | 2,9 MB | Medidas y replay materializados para los seis NPZ de demo. | Los genera la web/`analysis_service.py` a partir de los NPZ; se recalculan al activar un workspace. |
| `data/fie_cache/` | 10 MB | Caché de respuestas JSON de la API interna de fie.org (`fencers_all_*`, `fencers_ranking_*`, `fencer_<id>_*`, head-to-head, `*.meta.json` con procedencia) y `photos/` con fotos de perfil. | La rellena `fencingly_v2/fie_client.py` al usar la web con red. `--no-fie` evita nuevas peticiones. Los `.meta.json` guardan origen y fecha de consulta. Ya no hace falta para resolver identidad/nacionalidad: eso lo cubre `data/fie_reference.json`. |
| `data/fie_tournaments_cache/` | 1,4 MB | Caché de torneos FIE (`objects/`, `responses/`). | Mismo cliente FIE; el notebook 01 puede sembrarla con `colab_workflow.seed_fie_cache(...)`. |
| `data/fie_attributes.csv` | 40 KB | Cruce nombre del dataset ↔ ficha FIE (id, país, fecha, mano, ranking). | Derivado de `fie_cache` + catálogo. Se conserva en este ZIP por su tamaño pequeño. |
| `data/fie_reference.json` | 2,5 MB | **Se incluye.** Instantánea offline de lo que publicaba fie.org el 2026-09-06: 19.030 tiradores (identidad, país CIO+ISO2, género, mano, nacimiento, altura cuando la FIE la publica, foto y ranking 2026 por arma/categoría), la tabla de 147 federaciones CIO↔ISO2↔nombre y la procedencia por campo. La lee `fencingly_v2/fie_reference.py`; `fie_client.py` la consulta antes de salir a la red. | `python -B -m fencingly_v2.fie_reference --build --season 2026 --max-profiles 600` (necesita red; 19 peticiones de ranking + 14 del censo de florete + 387 fichas individuales ≈ 7 min con `min_delay >= 0.6 s`). Con `--max-profiles 0` bastan 33 peticiones (~25 s), pero los tiradores del conjunto de datos se quedan sin mano ni altura. |
| `data/reference_heights.json` | <1 KB | Alturas de referencia aportadas por el usuario (no verificadas). | Manual. Se conserva. |
| `data/demo_info.json` | 2 KB | Hashes SHA-256 de los seis NPZ/medidas de demo. | Generado al empaquetar la demo. Se conserva. |
| `data/blade_examples_v2/` | 26 MB | Dos revisiones de hoja de referencia (36 fotogramas cada una): JPG originales, superposiciones y JSON de candidatos. | `python -B tools/build_blade_review.py --video <mp4 local> --start-frame a --end-frame b --weights <pesos locales> --output <carpeta>`. |
| `agents/deep_fie_20260905/` | 5,5 MB | Volcado crudo (HTML/JS/JSON) de la inspección de la API FIE por un agente. No lo usa ningún código. | No hace falta regenerarlo. |

También se ha omitido `webapp_react/frontend/dist/.vite/manifest.json` (autogenerado por Vite; el servidor no lo lee).
`webapp_react/frontend/dist/` **sí** se incluye: es el frontend compilado y permite arrancar sin Node.js.

## Reconstruir un `data/` mínimo para el buscador de perfiles

```powershell
# en webapp/
python - <<'EOF'
import urllib.request
from fencingly_v2 import manifest as M
urllib.request.urlretrieve("https://clips.fencingdatabase.com/all_gfy_info.json", "data/all_gfy_info.json")
M.build_manifest("data/all_gfy_info.json", weapon=None, out_csv="data/manifest_all.csv")
EOF
python -B webapp_react/launch.py --fresh --no-fie
```

Los NPZ, medidas, cachés FIE y ejemplos de hoja se generan con los notebooks de `../colab/notebooks/` (01 y 02) o
al usar la aplicación con red, según se explica en `GUIA_COLAB.md` y `START_HERE_ES.md`.
