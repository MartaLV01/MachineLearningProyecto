# Predicción del rendimiento a un mes

**¿Mejoran los indicadores económicos la predicción frente a repetir el rendimiento del mes anterior?** En cupón cero, Ridge con inflación reduce el RMSE de 0,4792 a 0,4700 (1,92 %). Al omitir Dinamarca de la evaluación, la ventaja se invierte. En el bono a diez años gana la persistencia. Cada serie tiene 433 filas de validación entre agosto de 2023 y diciembre de 2024.

- **Objetivo principal, cupón cero.** La columna `Rendimiento cupon 0` del CSV actual coincide con `Rendimiento BCE` del Excel. Ese nombre antiguo identificaba la misma serie. Queda por documentar su vencimiento a partir de la fuente original.
- **Análisis complementario, bono soberano a diez años.** La columna `Bono soberano 10 años (% anual)` es una serie distinta. Cada predicción usa el rendimiento anterior del propio bono.

## RMSE de validación

Para estimar el mes t se usan el rendimiento y los indicadores de t−1. La persistencia copia directamente el rendimiento anterior. La regresión con solo ese rendimiento estima un intercepto y una pendiente con los datos de entrenamiento.

| Objetivo | Indicadores | Lineal | Ridge | Random Forest |
|---|---|---:|---:|---:|
| Cupón cero | Solo rendimiento anterior | 0,4886 | 0,4721 | — |
| Cupón cero | 2Var | 0,5051 | 0,4828 | 0,6013 |
| Cupón cero | 4Var_Inflacion | 0,4860 | 0,4700 | 0,5385 |
| Cupón cero | 4Var_Produccion | 0,5047 | 0,4827 | 0,6338 |
| Cupón cero | 6Var | 0,4869 | 0,4703 | 0,6292 |
| Bono a diez años | Solo rendimiento anterior | 0,2137 | 0,2015 | — |
| Bono a diez años | 2Var | 0,2121 | 0,2121 | 0,2265 |
| Bono a diez años | 4Var_Inflacion | 0,2027 | 0,2017 | 0,2252 |
| Bono a diez años | 4Var_Produccion | 0,2121 | 0,2121 | 0,2306 |
| Bono a diez años | 6Var | 0,2034 | 0,2018 | 0,2267 |

**RMSE de persistencia** de 0,4792 para el cupón cero y 0,1997 para el bono a diez años. Un valor menor indica menos error. Las comparaciones se hacen dentro de cada serie.

1. **¿Basta ajustar el rendimiento anterior?** La regresión ordinaria con un único predictor no mejora la persistencia. Ridge con ese predictor sí la mejora en cupón cero.
2. **¿Qué añaden los indicadores?** En cupón cero, el grupo de inflación reduce el RMSE de Ridge de 0,472097 a 0,469995, una mejora adicional del 0,45 %. En el bono a diez años ninguno de los grupos de Ridge supera al ajuste regularizado con solo el rendimiento previo.
3. **¿Aporta algo la no linealidad?** En las ocho comparaciones, las regresiones ordinarias obtienen menor RMSE que el bosque con los mismos predictores.

### Criterio económico y selección de Ridge

El RMSE es la raíz de la media de los errores al cuadrado. Da mayor peso a desviaciones grandes que pueden comprometer la planificación de los intereses de una emisión. Un error de 50 puntos básicos contribuye 25 veces más a la suma de cuadrados que uno de 10. Esto representa una preferencia por evitar errores grandes. El RMSE conserva las unidades del rendimiento y no equivale al coste en euros.

Para cada objetivo y grupo, incluido el control con solo el rendimiento anterior, GridSearchCV prueba 41 valores de α de 0,000001 a 10.000. PredefinedSplit reserva las 433 filas de validación para elegir el menor RMSE. MAE y R² quedan como diagnósticos. El escalado y los coeficientes se ajustan solo con entrenamiento. La validación utilizada para elegir α puede favorecer a Ridge frente al bosque, que se optimiza internamente.

Para cupón cero, α = 56,2341 en todos los grupos. Para el bono, α = 31,6228 con solo el rendimiento anterior, 10 con inflación y seis variables y 0,000001 con esenciales y producción.

### Diferencias entre países

Ridge con inflación supera a la persistencia en 17 de 26 países para cupón cero y en 16 para el bono. Las 17 filas danesas aportan el 70,3 % de la suma de errores cuadrados de persistencia del cupón cero. Manteniendo el ajuste original, sin Dinamarca el RMSE de Ridge es 0,2671 frente a 0,2663 de persistencia. Conviene verificar el salto de enero de 2024 en la fuente. La muestra principal incluye todas las filas.

## Diseño

- **2Var** incluye títulos públicos sobre PIB y Euríbor a 12 meses.
- **4Var_Inflacion** añade a 2Var la inflación HICP y el IPP.
- **4Var_Produccion** añade a 2Var el desempleo y la variación interanual del IPI.
- **6Var** reúne los seis indicadores.

La función `dividir_datos` de [particiones_temporales.py](../particiones_temporales.py) define una sola división a partir de las seis variables y del rendimiento de cupón cero anterior, igual que en los modelos originales. Reserva los meses desde enero de 2025 y selecciona meses completos anteriores para aproximarse al 20 % de las filas totales en validación. Las fechas de la tabla son el resultado para el CSV actual.

Los dos objetivos y todos los grupos comparten las mismas claves de país y fecha en validación y la misma reserva de test. Los retardos se calculan por país y mes natural con el historial hasta el final de validación. El bono a diez años pierde tres observaciones de entrenamiento por falta de datos, sin mover los cortes. Cada configuración ajusta un modelo común para todos los países.

| Conjunto | Periodo | Cupón cero | Bono a diez años |
|---|---|---:|---:|
| Entrenamiento | Julio de 2010 a julio de 2023 | 1.255 | 1.252 |
| Validación | Agosto de 2023 a diciembre de 2024 | 433 | 433 |


### Selección temporal de Random Forest

Solo Random Forest usa `folds_temporales` para seleccionar hiperparámetros. Los cortes se aplican por mes completo y cada evaluación utiliza los bloques anteriores como entrenamiento. La selección minimiza el RMSE medio de las cuatro evaluaciones. El modelo elegido se vuelve a ajustar con todo el entrenamiento antes de predecir la validación externa.

| Bloque | Periodo | Cupón cero | Bono a diez años |
|---|---|---:|---:|
| 1 | Julio de 2010 a febrero de 2020 | 258 | 258 |
| 2 | Marzo de 2020 a enero de 2021 | 254 | 251 |
| 3 | Febrero a noviembre de 2021 | 249 | 249 |
| 4 | Diciembre de 2021 a septiembre de 2022 | 242 | 242 |
| 5 | Octubre de 2022 a julio de 2023 | 252 | 252 |

En el análisis de t−1, la [cuadrícula de Random Forest](busqueda_bosque.py) evalúa 16 combinaciones de la cuadrícula histórica para acotar el coste de cálculo. Compara 200 o 400 árboles, profundidad máxima de 5 o sin límite, 1 o 10 observaciones mínimas por hoja y 2 o 50 para dividir un nodo. Se utiliza la semilla 42. Las métricas se refieren a esta selección. El histórico de la carpeta RandomForest usaba también la validación externa para seleccionar hiperparámetros.

**Reserva del test.** La división común aparta el test antes de calcular los retardos. Hasta después de la entrega se utilizan únicamente entrenamiento para el ajuste y validación para la evaluación. Una versión anterior ya calculó resultados de ese periodo, por lo que habrá que comunicar esta limitación al interpretar la evaluación final.

Todos los predictores de los tres CSV corresponden a t−1, incluido el rendimiento anterior. El grupo `Solo_rendimiento_anterior` omite los indicadores económicos. Se supone que el dato de t−1 se conoce al predecir t.

## Antes de presentar el trabajo

1. Localizar la ficha de la serie original del BCE y documentar instrumento, unidad y vencimiento.
2. Verificar el calendario de publicación de los seis indicadores. Si un dato de t−1 todavía no se conocía, usar el último disponible en la fecha del pronóstico y volver a evaluar. El CSV no basta para reconstruir todas las fechas de publicación y revisiones.
3. Justificar el uso del IPP en nivel frente al HICP interanual. Si se estudian cambios de rendimiento, usar la diferencia en puntos porcentuales y reconstruir el nivel para compararlo con la persistencia.
4. Presentar primero el cupón cero y las tres preguntas anteriores. Dejar el bono a diez años y el diagnóstico de residuos de las regresiones como análisis complementarios. Explicar la diferencia de Ridge frente a mínimos cuadrados y compararla con la persistencia.

## Cómo leer el código

1. [ejecutar_todos.py](ejecutar_todos.py) lanza el análisis y guarda los resultados. Los scripts de cada grupo llaman al mismo código con un filtro de modelo y grupo.
2. En [comun.py](comun.py), `preparar_datos` obtiene los cortes de [particiones_temporales.py](../particiones_temporales.py) y construye los retardos de cada país. `predictores` indica qué columnas usa cada modelo.
3. `ajustar` entrena la regresión lineal o llama a la búsqueda de [Ridge](../modelos_regularizados/busqueda_ridge.py) o del [bosque](busqueda_bosque.py). La primera selecciona α en validación. La segunda compara combinaciones en bloques de entrenamiento.
4. `comparar` calcula las predicciones de validación una vez. `evaluar` mide el error global y por país frente a la persistencia.

## Ejecución desde la raíz

```bash
.venv/bin/python src/machinelearningproyecto/economicas_lag1/ejecutar_todos.py
.venv/bin/python src/machinelearningproyecto/economicas_lag1/LinearRegression/Model_LinearRegression_6Var.py
.venv/bin/python src/machinelearningproyecto/modelos_regularizados/Ridge_RendimientoBCE_4Var_Inflacion.py
.venv/bin/python src/machinelearningproyecto/economicas_lag1/RandomForest/RandomTree_6Var.py
.venv/bin/python -m unittest discover -s tests
```

Para actualizar los coeficientes y la sensibilidad al omitir países tras regenerar las métricas, ejecutar `.venv/bin/python src/machinelearningproyecto/economicas_lag1/diagnostico_validacion.py`. Los cálculos alimentan el [informe en Word](../../../Informe_rendimientos_deuda_europea.docx).

El primer comando regenera los CSV de validación y el detalle de las búsquedas. Los scripts individuales imprimen las dos series para el grupo elegido.

- [Búsqueda de Random Forest](bosque_cv.csv) muestra los parámetros, los errores internos y la combinación elegida para cada objetivo y grupo.
- [Búsqueda de Ridge](ridge_criterios_validacion.csv) incluye los errores de validación de cada α y el mínimo RMSE por serie y grupo.
- [Métricas globales](metricas.csv) incluye RMSE, MAE, R² y la referencia de persistencia. Una `diferencia_persistencia` negativa indica que el modelo mejora la referencia.
- [Comparación con persistencia](comparacion_RMSE.csv) ordena los modelos de menor a mayor RMSE dentro de cada objetivo.
- [Métricas por país](metricas_por_pais.csv) desglosa las predicciones de validación del modelo común con información del mes anterior.

## ¿Depende el resultado de un país?

Ejecutar desde la raíz después de generar las métricas.

```bash
.venv/bin/python src/machinelearningproyecto/economicas_lag1/ridge_por_pais.py
```

[Resultados por país](ridge_por_pais.csv) para Ridge con inflación y cupón cero en t−1.
Se mantienen las fechas y el α seleccionado en la validación completa (56,2341).
Cada fila identifica el país retirado. Las filas están ordenadas por el cambio absoluto
del RMSE al omitir ese país de la evaluación.

1. Se evalúa el modelo común sobre los otros países. El cambio frente al RMSE global
   es `cambio_por_exclusion`.
2. Se vuelven a ajustar el escalado y Ridge sin ese país. Se evalúan las mismas filas
   del resto. El cambio frente al paso 1 es `cambio_por_reentrenar`.
   Si `diferencia_persistencia_resto` es negativa, gana Ridge.
3. Las tres columnas finales comparan, solo en el país retirado, el modelo completo,
   el ajustado sin él y la persistencia. El país no interviene en ese segundo ajuste,
   aunque sí participó en la elección original de α. Es un análisis de sensibilidad.

| País retirado | RMSE resto con ajuste original | RMSE resto tras reentrenar | Persistencia del resto |
|---|---:|---:|---:|
| Ninguno | 0,469995 | 0,469995 | 0,479191 |
| Dinamarca | 0,267081 | 0,266554 | 0,266274 |
| Hungría | 0,476926 | 0,482220 | 0,480433 |

Con Dinamarca cambia principalmente la composición de la validación. Enero y febrero
de 2024 concentran el 70,04 % de la suma de errores cuadrados de persistencia.
El [BCE](https://data.ecb.europa.eu/data/datasets/GFS/GFS.M.N.DK.W0.S13.S1.N.L.LE.F3C.T._Z.RT._T.F.V.A1._T)
confirma el salto y la caída. Con Hungría la clasificación cambia solo al reentrenar.
En las otras 24 exclusiones Ridge sigue superando la persistencia tras el reajuste.
Se conserva la muestra completa como resultado principal. La influencia de un país
justifica presentar una comparación sin él, pero por sí sola no demuestra un error.
