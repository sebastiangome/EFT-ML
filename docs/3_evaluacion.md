# 3 · Evaluación — selección, test, sesgos y recomendaciones

Resume el notebook `05_evaluacion_conclusiones`. Cifras de `output/tablas/05_evaluacion/` (38 a 48). El detalle está en [`informe_tecnico.md`](informe_tecnico.md), secciones 9 y 10.

## Selección de la solución (IE12)

- Regla fijada **antes** de abrir el test: KPI principal lift@10 %; elegibles los modelos con desviación del AUC ≤ 0,01, brecha ≤ 0,15 y latencia ≤ 250 ms por 1.000 canciones. Entre los que quedan dentro de una desviación estándar del mejor, se aplica el orden predefinido `ORDEN_SIMPLICIDAD`.
- Los seis modelos son elegibles. EnsambleMixto, RandomForest y ExtraTrees quedan en **empate técnico** (lift@10 % entre 3,54 y 3,61). El orden predefinido, que es una convención del equipo, sitúa a RandomForest primero, y por eso es el seleccionado.
- ExtraTrees tiene menor brecha (0,083 frente a 0,127) y menor tiempo de ajuste (43 s frente a 81 s): es una alternativa igualmente defendible. El ensamble mixto exige ajustar y mantener tres modelos.

## Resultado en el test reservado

- Random Forest optimizado: AUC **0,868** [0,861; 0,876], average precision 0,650, lift@10 % **3,56** [3,41; 3,73] y precisión@10 % 73,2 % frente a una tasa base de 20,5 %. Es coherente con la CV (AUC 0,871 ± 0,004).
- Con la política top-10 %, por cada 1.000 canciones promocionadas se esperan 732 hits frente a 205 al azar, y se recupera 36 % de todos los hits promocionando el 10 % del catálogo.
- Referencias: Dummy con AUC 0,500; regresión logística optimizada con AUC 0,839 y lift 3,12.
- El test estuvo reservado durante EV3 y se evaluó una sola vez, después de fijar la regla de selección. Ya se había examinado en EV2, así que no es un conjunto totalmente desconocido.

## Contraste con los KPI heredados de EV2

| KPI | Meta | Resultado | Estado |
|---|---|---|---|
| AUC-ROC | ≥ 0,80 | 0,868 (test) | Cumplida |
| Lift@10 % | ≥ 2,0 | 3,56 (test) | Cumplida |
| Gap AUC | < 0,05 | 0,127 (train − validación, CV) | **No cumplida** |
| Recall | ≥ 0,75 | 0,701 (umbral F1) · 0,357 (top-10 %) | **No cumplida** |

No se calibró un umbral para recall ≥ 0,75; el uso recomendado es priorizar por ranking.

## Sesgos y limitaciones

- **Género:** con género el AUC es 0,868 y sin género 0,713. La correlación entre la tasa de hit de cada género y su tasa de promoción es 0,91 (sin género 0,62). 12 de 85 géneros no tienen ningún hit promocionado, y el KPI de equidad (100 %) no se cumple (86 %).
- **Artistas:** en el 90 % de las canciones de test, el primer artista listado también figura como primer artista en train (AUC 0,872); en el resto el AUC es 0,833. El cálculo solo considera la primera posición de los créditos.
- **Definición de hit:** relativa al dataset (popularidad ≥ P80 de train); la popularidad cero (10 %) mezcla baja popularidad real con datos ausentes.
- **Datos y ética:** sin datos personales; el riesgo es de asignación de oportunidades. Un solo snapshot, sin dimensión temporal, y probabilidades de los bosques sin calibrar.

## Recomendaciones

1. Usar el modelo como priorizador del 10 % superior por lote, con revisión editorial.
2. Reservar una cuota de la campaña para géneros o artistas con bajo recall, o usar la versión sin género para descubrir talento; medir el recall por género.
3. Reentrenar y re-ejecutar la búsqueda periódicamente; vigilar el lift@10 % y la deriva de las variables de audio.
4. Validar con split por artista y/o temporal antes de prometer desempeño con artistas inéditos.
5. Medir con un piloto A/B el efecto real de la promoción antes de escalar.
