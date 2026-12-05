# 2 · Modelado — benchmark, género y PCA, K-Means, ensambles y optimización

Reúne las notas metodológicas de los notebooks `02_benchmark_lazypredict`, `03_genero_pca_segmentacion` y `04_modelos_optimizacion`. Todas las cifras salen de `output/tablas/02_benchmark/`, `03_genero_pca/` y `04_optimizacion/` (tablas 10 a 37). El detalle completo está en [`informe_tecnico.md`](informe_tecnico.md), secciones 7 y 8.

## Cómo ejecutar

Instalar desde la raíz con `pip install -r requirements.txt` (versiones fijadas; con otras versiones de las librerías las cifras pueden variar en el tercer decimal, por ejemplo el lift@10 % de HistGradientBoosting: 3,41 con las versiones fijadas y 3,45 con scikit-learn 1.9.1). Ejecutar primero `01_datos_eda` y luego los notebooks 02, 03 y 04 en orden, de principio a fin. Ninguno lee `X_test`, `y_test` ni `raw_test`: el test solo se usa en el notebook 05.

## 02 · Benchmark exploratorio (LazyPredict)

- Siete clasificadores con configuración inicial sobre **una sola partición interna** de train (`GroupShuffleSplit`, agrupada por `song_key`): 57.423 canciones de entrenamiento interno y 14.283 de validación interna, sin grupos compartidos. Semilla 42.
- La CV y el tuning automáticos de LazyPredict están desactivados para no usar validaciones no agrupadas. El vocabulario de géneros y el one-hot de `key` y `time_signature` se ajustan solo con el entrenamiento interno; LazyPredict añade su propia imputación y escalado.
- Ranking por AUC: ExtraTrees 0,875, RandomForest 0,869, HistGradientBoosting 0,864, LogisticRegression 0,843, GaussianNB 0,755, DecisionTree 0,695 y Dummy 0,500. El árbol individual sobreajusta (brecha 0,305).
- Candidatos conservados: regresión logística, Random Forest, ExtraTrees e HistGradientBoosting. Es una sola partición: la generalización se confirma con CV agrupada en el notebook 04.
- Los siete modelos terminaron sin errores en unos 57 s (depende del equipo).

## 03 · Género, PCA y segmentación

- **Representación del género** (CV agrupada, regresión logística e HistGradientBoosting): AP medio de 0,358 sin género y 0,610 con el multi-hot completo; la regla fijada (mayor AP medio, y la opción más simple si cae dentro de una desviación estándar) elige **completo**. Solo para HistGradientBoosting la mejor opción es `pca_40` (AP 0,664 frente a 0,640), pero la regresión logística pierde mucho con PCA (0,517 frente a 0,580).
- **PCA:** 10 componentes explican 16,5 % de la varianza del multi-hot y 40 explican 46,6 %. Los géneros casi no se comprimen. La regla promedia regresión logística e HistGradientBoosting, pero los modelos finales son de árboles (Random Forest y ExtraTrees no se probaron con PCA).
- **K-Means** sobre variables de audio: k = 8 (mayor silueta entre 3 y 8, silueta 0,166) y estabilidad ARI media 0,831. El segmento S6 tiene la mayor tasa de hit (25,0 %, lift 1,19) y S0 la menor (2,0 %).
- Como variable predictiva, el segmento aporta −0,0008 de AP (desviación 0,0026): **no se incorpora** al modelo. Los segmentos son descriptivos; con silueta baja se solapan y no prueban causalidad.

## 04 · Modelos, ensambles y optimización

- **Ensambles (IE10):** con hiperparámetros por defecto, el árbol logra AUC 0,689 (brecha 0,311); Random Forest 0,867, ExtraTrees 0,872 e HistGradientBoosting 0,864. Bagging sube de AUC 0,647 con 1 árbol a 0,868 con 200. En boosting el AUC de validación llega a 0,871 con 400 iteraciones mientras el de entrenamiento alcanza 0,949.
- **Optimización (IE9):** `GridSearchCV` en los modelos baratos y `RandomizedSearchCV` en los ensambles, con 3 pliegues y average precision. Efecto en AP: logística +0,0009, árbol +0,2324, Random Forest +0,0069, ExtraTrees +0,0108 e HistGradientBoosting +0,0177. Las búsquedas tardaron 13,8 min en total, con 7 trabajadores en paralelo en un Ryzen 7 5700X (23,0 min en serie); el tiempo depende del equipo, los resultados no.
- **Alcance de la validación:** la búsqueda (3 pliegues) y la reevaluación (5 pliegues) usan el mismo train, así que la validación no es anidada. Además, cada pliegue ajusta con fracciones distintas (67 % y 80 %), de modo que la diferencia de AP mezcla más datos de entrenamiento con el posible optimismo de la selección.
- **Generalización (IE11):** CV agrupada de 5 pliegues. El mejor AP medio es EnsambleMixto (0,679 ± 0,010; AUC 0,880 ± 0,003; lift@10 % 3,61; brecha 0,082).
- **Rangos de búsqueda:** varios óptimos quedaron en el borde (árbol `min_samples_leaf` = 50, regresión logística C = 10, HistGradientBoosting `learning_rate` = 0,03, `max_iter` = 500 y 63 hojas, Random Forest `max_features` = 0,4); ampliar los rangos podría mejorar el resultado y no se hizo por costo.
- **Variables:** por permutación (calculada sobre ExtraTrees en el pliegue 0, no sobre el Random Forest seleccionado), las más influyentes son `track_genre`, `instrumentalness_log` y `explicit`.
- La selección final, con equidad, latencia y test, se hace en el notebook 05 (ver [`3_evaluacion.md`](3_evaluacion.md)).
