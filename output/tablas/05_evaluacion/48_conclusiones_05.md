
**Conclusiones**

- **Solución seleccionada: RandomForest** (regla fijada antes del test). En CV agrupada logra lift@10 % 3.57 ± 0.08, AUC 0.871 ± 0.004 y brecha 0.127. En el test: AUC **0.868** [0.861, 0.876], average precision 0.650, lift@10 % **3.56** [3.41, 3.73] y precisión@10 % 73.2% frente a una tasa base de 20.5%.
- **Impacto:** por cada 1.000 canciones promocionadas con la política top-10 %, se esperan 732 hits frente a 205 al azar (**+526**); se recupera 36% de todos los hits promocionando el 10 % del catálogo.
- **Empate técnico:** EnsambleMixto, ExtraTrees, RandomForest quedan dentro de una desviación estándar en lift@10 % (3.54 a 3.61); la regla fijada elige RandomForest por el orden de simplicidad predefinido (una convención del equipo; Random Forest y ExtraTrees tienen complejidad similar), pero EnsambleMixto tiene la menor brecha (0.082 frente a 0.127) y ExtraTrees el menor tiempo de ajuste (43 s frente a 81 s): son alternativas igualmente defendibles.
- **Contraste con los KPI heredados de EV2:** AUC ≥ 0,80 → 0.868 (cumple); lift@10 % ≥ 2,0 → 3.56 (cumple); gap AUC < 0,05 → 0.127 entre train y validación en CV (**no cumple**: probablemente los ensambles de árboles ajustan mejor el train; no se midió la causa); recall ≥ 0,75 → 0.701 con el umbral F1 y 0.357 con la política top-10 % (**no cumple**: no se calibró un umbral para ese recall; el uso recomendado es priorizar por ranking).
- **Referencias:** el piso (Dummy) tiene AUC 0.500; la regresión logística optimizada AUC 0.839 y lift 3.12.

**Limitaciones y sesgos**

- **Artistas:** 90% de las canciones del test tienen su primer artista listado también como primer artista en train (AUC 0.872); para el resto el AUC es 0.833. El split por canción no garantiza generalización a artistas inéditos.
- **Género:** con género el AUC global es 0.868 y sin género 0.713. La correlación entre tasa de hit del género y tasa de promoción es 0.91 (sin género 0.62); el recall de hits entre géneros va del percentil 10 al 90 de 0.00 a 0.60 (sin género 0.04 a 0.38), y 12 géneros no tienen ningún hit promocionado. Usar el género tiende a favorecer a los géneros ya populares.
- **Definición de hit:** es relativa al dataset (popularidad ≥ P80 de train, 21 % de hits) y no garantiza éxito comercial; la popularidad cero (10 %) puede ser baja popularidad real o ausencia de dato.
- **Datos y ética:** son variables públicas de audio y metadatos; no hay datos personales. El riesgo ético es de **asignación de oportunidades**: un modelo que reproduce la popularidad histórica puede reforzar la exposición de lo ya popular y dejar fuera artistas o géneros de nicho.
- **Test ya observado en EV2** y modelo entrenado sobre un solo snapshot sin dimensión temporal: no se puede afirmar éxito futuro.

**Recomendaciones para el negocio**

1. Usar el modelo como **priorizador** (no como veredicto): lista top-10 % por lote, con revisión editorial.
2. **Reservar una cuota** de la campaña para géneros o artistas con bajo recall, o usar la versión sin género cuando el objetivo sea descubrir talento, a costa de un AUC menor (0,713 frente a 0,868); medir el recall por género en cada campaña.
3. **Reentrenar y re-ejecutar la búsqueda** de hiperparámetros periódicamente y vigilar el lift@10 % y la deriva de las variables de audio.
4. Validar con un **split por artista y/o temporal** antes de prometer desempeño en artistas inéditos.
5. Medir en piloto (A/B) el efecto real de la promoción sobre popularidad antes de escalar.
