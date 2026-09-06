"""FENCINGLY v2: pipeline de arbitraje asistido para florete a partir de clips de fencingdatabase.

Modulos:
  manifest  - limpieza de etiquetas por deltas de marcador, asaltos, anos y splits por torneo
  video     - descarga con cabeceras, lectura de frames, recorte del overlay (anti-fuga)
  lights    - detector de luces v2 (overlay FIE) + reloj + ventana temporal anclada al tocado
  pose      - YOLO-pose + tracking + seleccion geometrica de tiradores + normalizacion
  features  - rasgos cinematicos, vista canonica, aumentacion por simetria
  dataset   - construccion de muestras (NPZ) y carga para entrenamiento
  models    - TCN + Transformer temporal ligero (PyTorch)
  train     - entrenamiento, evaluacion estratificada por luces, calibracion y abstencion
  audio     - extraccion de audio y rasgos de transitorios (solo clips con audio)
  analytics - P(primera luz gana | dt), duracion de frase, perfiles por tirador
"""
__version__ = "2.0.0"
