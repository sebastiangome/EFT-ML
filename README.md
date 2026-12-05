# EFT — Spotify Tracks: inteligencia musical y predicción de hits

Proyecto de la asignatura **MLY1101 Machine Learning** (Evaluación Final Transversal, Caso C). Clasifica canciones como *hit* (popularidad ≥ P80 de train) para priorizar una campaña de promoción de presupuesto fijo, y compara modelos supervisados, ensambles y una segmentación no supervisada (K-Means).

El documento principal es **[`informe_tecnico.md`](docs/informe_tecnico.md)**: problema, objetivos, KPIs, fuentes, EDA, metodología CRISP-DM, modelos, optimización, evaluación, sesgos y recomendaciones. Todas sus cifras salen de las tablas de `output/tablas/`.

## Instalación

Requiere Python 3.12. Elige **una** de las dos opciones; no las mezcles.

### Opción A: conda (recomendada)

```bash
conda env create -f environment.yml
conda activate ml_spotify_ev3
```

Los paquetes científicos se instalan desde conda-forge y solo `lazypredict`, que no existe allí, se instala con pip dentro del mismo entorno.

### Opción B: venv + pip

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` y `environment.yml` fijan las mismas versiones. Si cambias una, cámbiala también en el otro archivo. Con otras versiones de las librerías las cifras pueden variar en el tercer decimal.

## Ejecución

1. El notebook 01 usa `data/raw/Spotify_Tracks_Dataset.csv`. Si falta, descarga una copia desde [Hugging Face](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) y la guarda en esa ruta. También puedes colocar allí el CSV de [Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset).
2. Con el entorno activado, ejecutar los notebooks **en orden** (*Restart Kernel & Run All*, eligiendo el kernel del entorno creado), o todos de una vez desde la raíz del proyecto: `python main.py notebooks` (acepta números para ejecutar solo algunos, por ejemplo `python main.py notebooks 03 04`).
3. La búsqueda de hiperparámetros del notebook 04 adapta su paralelismo al equipo (núcleos físicos menos uno y 2 GB de RAM libre por trabajador, máximo 8). Se puede fijar con la variable de entorno `EV3_N_JOBS`, por ejemplo `EV3_N_JOBS=4`. Cambia solo el tiempo (unos 14 minutos en un Ryzen 7 5700X con 7 trabajadores; 23 minutos en serie), no los resultados.

## Advertencia conocida

Con el entorno de conda, el notebook 02 puede mostrar un `RuntimeWarning` de `threadpoolctl` ("Found Intel OpenMP ('libiomp') and LLVM OpenMP ('libomp') loaded at the same time"). Las dos librerías vienen de paquetes distintos del entorno. En las ejecuciones del proyecto en Windows no produjo fallos ni cambió los resultados, así que se puede ignorar. Si en otro equipo la ejecución se bloquea o se cierra, una alternativa (no probada en este proyecto) es agregar `nomkl` a las dependencias de conda de `environment.yml` y recrear el entorno.

## Estructura

```
data/raw/            dataset original; train/ y test/ guardan la partición generada
data/processed/      matrices de referencia exportadas por el EDA
notebooks/           los seis notebooks numerados (el 06 reúne las mejoras del docente)
src/pipeline.py      limpieza, partición agrupada y exportación
src/modelado.py      pipelines sin fuga, CV agrupada, métricas, catálogo de modelos
src/benchmark.py     benchmark exploratorio (LazyPredict)
src/graficos.py      gráficos del EDA
src/mejoras.py       mejoras del docente: matriz de confusión, PCA, umbral de hit, SVD, K-Means coseno
tests/               pruebas de humo de src/mejoras.py (python tests/test_mejoras.py)
images/<etapa>/    figuras · output/tablas/<etapa>/  cifras de cada etapa
models/            modelo final (modelo_final.joblib) y metadatos
docs/                informe técnico y notas por etapa: 1_eda, 2_modelo, 3_evaluacion
```

## Principios de validación

- La partición train/test agrupa por `song_key` (artista + título normalizados): ninguna versión de una canción queda en ambos conjuntos.
- LazyPredict usa una sola partición interna agrupada por `song_key` (`GroupShuffleSplit`). El notebook 04 usa `StratifiedGroupKFold` sobre el mismo train para buscar hiperparámetros (3 pliegues) y reevaluar los modelos (5 pliegues).
- Vocabulario de géneros, imputación, escalado, PCA y K-Means se ajustan dentro de cada fold (objeto `Pipeline`).
- El test reservado durante EV3 se usa, en el notebook 05, después de fijar la regla de selección.
- La partición principal y la reevaluación usan semilla 42. La búsqueda usa pliegues generados con semilla 7.

## Limitaciones conocidas

La definición de hit es relativa al dataset; el split es por canción, no por artista ni por tiempo; y el test histórico ya se examinó en EV2. El detalle y el análisis de sesgos por género están en el informe (secciones 10.2 y 10.3).
