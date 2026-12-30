# Predicción del rendimiento a un mes

**¿Mejoran los indicadores la predicción a un mes?** Entre los modelos de nivel de la tabla, en las 433 filas de agosto de 2023 a diciembre de 2024, persistencia obtiene el menor RMSE en ambos objetivos. Al promediar las cuatro evaluaciones temporales de cupón cero, Ridge con inflación mejora ligeramente la referencia.

- **Objetivo principal, cupón cero.** La columna `Rendimiento cupon 0` del CSV actual coincide con `Rendimiento BCE` del Excel. Ese nombre antiguo identificaba la misma serie. Queda por documentar su vencimiento a partir de la fuente original.
- **Análisis complementario, bono soberano a diez años.** La columna `Bono soberano 10 años (% anual)` es una serie distinta. Cada predicción usa el rendimiento anterior del propio bono.

La [extensión sobre cambios mensuales](#cambios-mensuales) mejora el RMSE de cupón cero en validación y en la media de los cortes. La persistencia conserva el menor MAE de validación.

## RMSE de validación

Para estimar el mes t se usan el rendimiento y los indicadores de t−1. La persistencia copia directamente el rendimiento anterior. La regresión con solo ese rendimiento estima un intercepto y una pendiente con los datos de entrenamiento.

| Objetivo | Indicadores | Lineal | Ridge | Random Forest |
|---|---|---:|---:|---:|
| Cupón cero | Solo rendimiento anterior | 0,4886 | 0,4886 | — |
| Cupón cero | 2Var | 0,5051 | 0,5051 | 0,6013 |
| Cupón cero | 4Var_Inflacion | 0,4860 | 0,4860 | 0,5084 |
| Cupón cero | 4Var_Produccion | 0,5047 | 0,5047 | 0,6057 |
| Cupón cero | 6Var | 0,4869 | 0,4869 | 0,5095 |
| Bono a diez años | Solo rendimiento anterior | 0,2137 | 0,2118 | — |
| Bono a diez años | 2Var | 0,2121 | 0,2121 | 0,2267 |
| Bono a diez años | 4Var_Inflacion | 0,2027 | 0,2018 | 0,2253 |
| Bono a diez años | 4Var_Produccion | 0,2121 | 0,2121 | 0,2308 |
| Bono a diez años | 6Var | 0,2034 | 0,2022 | 0,2259 |

**RMSE de persistencia** de 0,4792 para el cupón cero y 0,1997 para el bono a diez años. Un valor menor indica menos error. Las comparaciones se hacen dentro de cada serie.

1. **¿Basta ajustar el rendimiento anterior?** Ni la regresión ordinaria ni Ridge con ese único predictor superan la persistencia en las 433 filas.
2. **¿Qué añaden los indicadores?** Con inflación, Ridge pasa de 0,488587 a 0,486029 para cupón cero y de 0,211785 a 0,201825 para el bono. Las dos cifras siguen por encima de persistencia.
3. **¿Aporta algo la no linealidad?** En las ocho comparaciones, las regresiones ordinarias obtienen menor RMSE que el bosque con los mismos predictores.

### Criterio económico y selección de Ridge

El RMSE es la raíz de la media de los errores al cuadrado. Da mayor peso a desviaciones grandes que pueden comprometer la planificación de los intereses de una emisión. Un error de 50 puntos básicos contribuye 25 veces más a la suma de cuadrados que uno de 10. Esto representa una preferencia por evitar errores grandes. El RMSE conserva las unidades del rendimiento y no equivale al coste en euros.

Solo Ridge utiliza [estandarizacion_ridge.py](modelos_regularizados/estandarizacion_ridge.py). Para cada predictor, incluido el rendimiento anterior, se calcula `z = (x - media) / desviación` con desviación poblacional (`ddof=0`). Una columna constante se centra con divisor 1. El rendimiento objetivo conserva sus unidades. Cada bloque de evaluación usa la media y la desviación aprendidas en los bloques anteriores. El ajuste final las recalcula solo en entrenamiento.

GridSearchCV compara 41 valores de α entre 0,000001 y 10.000. Cada ajuste estandariza solo con las filas anteriores al bloque evaluado. Se minimiza la media simple de cuatro RMSE. MAE y R² quedan como diagnósticos.

Para cupón cero se elige α = 0,000001 salvo con seis variables (0,017783). Para el bono se elige 3,162278 con solo el rendimiento, 5,623413 con inflación o seis variables y 0,000001 con esenciales o producción.

| Cupón cero con inflación | Bloque 2 | Bloque 3 | Bloque 4 | Bloque 5 | Media |
|---|---:|---:|---:|---:|---:|
| Persistencia | 0,34433 | 0,22186 | 0,36132 | 0,52874 | 0,36406 |
| Ridge α = 0,000001 | 0,33877 | 0,24403 | 0,33499 | 0,53072 | 0,36213 |
| Ridge α = 56,2341 (criterio anterior) | 0,35405 | 0,33290 | 0,39471 | 0,51826 | 0,39998 |

La media de los bloques cubre otros meses y distintos tamaños de entrenamiento. Debe compararse con la persistencia en esos mismos bloques. No equivale al RMSE calculado sobre las 433 filas.

### Diferencias entre países

Ridge con inflación supera la persistencia en 7 de 26 países para cupón cero y en 13 para el bono. La muestra principal incluye todas las filas.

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


### Selección temporal de Ridge y Random Forest

Ridge y Random Forest usan `folds_temporales` para seleccionar hiperparámetros. Los cortes se aplican por mes completo y cada evaluación utiliza los bloques anteriores como entrenamiento. La selección minimiza el RMSE medio de las cuatro evaluaciones. El modelo elegido se vuelve a ajustar con todo el entrenamiento antes de predecir las 433 filas de validación. Estas filas ya participan en los bloques 4 y 5. El test permanece fuera de la búsqueda.

| Bloque | Periodo | Cupón cero | Bono a diez años |
|---|---|---:|---:|
| 1 | Julio de 2010 a mayo de 2020 | 328 | 326 |
| 2 | Junio de 2020 a agosto de 2021 | 358 | 357 |
| 3 | Septiembre de 2021 a septiembre de 2022 | 317 | 317 |
| 4 | Octubre de 2022 a noviembre de 2023 | 356 | 356 |
| 5 | Diciembre de 2023 a diciembre de 2024 | 329 | 329 |
| Total | Entrenamiento y validación | 1.688 | 1.685 |

[Tablas en LaTeX](folds_temporales.tex). Los cinco bloques generan cuatro evaluaciones con ventana expansiva.

En el análisis de t−1, la [cuadrícula de Random Forest](busqueda_bosque.py) evalúa 16 combinaciones de la cuadrícula histórica para acotar el coste de cálculo. Compara 200 o 400 árboles, profundidad máxima de 5 o sin límite, 1 o 10 observaciones mínimas por hoja y 2 o 50 para dividir un nodo. Se utiliza la semilla 42. Las métricas se refieren a esta selección. La división recupera el criterio original de la carpeta RandomForest.

**Reserva del test.** En este análisis los datos desde enero de 2025 quedan fuera del ajuste y la selección. Se reservan para la evaluación final tras la entrega. El [análisis histórico de autocorrelación](../autocorrelacion/AR1_resultados.md) ya documentaba una evaluación de ese periodo con otros modelos.

Todos los predictores de los tres CSV corresponden a t−1, incluido el rendimiento anterior. El grupo `Solo_rendimiento_anterior` omite los indicadores económicos. Se supone que el dato de t−1 se conoce al predecir t.

## Antes de presentar el trabajo

1. Localizar la ficha de la serie original del BCE y documentar instrumento, unidad y vencimiento.
2. Verificar el calendario de publicación de los seis indicadores. Si un dato de t−1 todavía no se conocía, usar el último disponible en la fecha del pronóstico y volver a evaluar. El CSV no basta para reconstruir todas las fechas de publicación y revisiones.
3. Justificar el uso del IPP en nivel frente al HICP interanual. Si se estudian cambios de rendimiento, usar la diferencia en puntos porcentuales y reconstruir el nivel para compararlo con la persistencia.
4. Presentar primero el cupón cero y las tres preguntas anteriores. Dejar el bono a diez años y el diagnóstico de residuos de las regresiones como análisis complementarios. Explicar la diferencia de Ridge frente a mínimos cuadrados y compararla con la persistencia.

## Cómo leer el código

1. [ejecutar_todos.py](ejecutar_todos.py) lanza el análisis y guarda los resultados. Los scripts de cada grupo llaman al mismo código con un filtro de modelo y grupo.
2. En [comun.py](comun.py), `preparar_datos` obtiene los cortes de [particiones_temporales.py](../particiones_temporales.py) y construye los retardos de cada país. `predictores` indica qué columnas usa cada modelo.
3. `ajustar` entrena la regresión lineal o llama a la búsqueda de [Ridge](modelos_regularizados/busqueda_ridge.py) o del [bosque](busqueda_bosque.py). Ambas usan los mismos bloques de entrenamiento y validación.
4. `comparar` calcula las predicciones de validación una vez. `evaluar` mide el error global y por país frente a la persistencia.

## Ejecución desde la raíz

```bash
.venv/bin/python src/machinelearningproyecto/economicas_lag1/ejecutar_todos.py
.venv/bin/python src/machinelearningproyecto/economicas_lag1/LinearRegression/Model_LinearRegression_6Var.py
.venv/bin/python src/machinelearningproyecto/economicas_lag1/modelos_regularizados/Ridge_RendimientoBCE_4Var_Inflacion.py
.venv/bin/python src/machinelearningproyecto/economicas_lag1/RandomForest/RandomTree_6Var.py
.venv/bin/python -m unittest discover -s tests
```

Para actualizar los coeficientes y la sensibilidad al omitir países tras regenerar las métricas, ejecutar `.venv/bin/python src/machinelearningproyecto/economicas_lag1/diagnostico_validacion.py`.

El primer comando regenera los CSV de validación y el detalle de las búsquedas. Los scripts individuales imprimen las dos series para el grupo elegido.

- [Búsqueda de Random Forest](bosque_cv.csv) muestra los parámetros, los errores internos y la combinación elegida para cada objetivo y grupo.
- [Búsqueda de Ridge](ridge_criterios_validacion.csv) incluye los cuatro errores de cada α y el mínimo RMSE medio por serie y grupo.
- [Métricas globales](metricas.csv) incluye RMSE, MAE, R² y la referencia de persistencia. Una `diferencia_persistencia` negativa indica que el modelo mejora la referencia.
- [Comparación con persistencia](comparacion_RMSE.csv) ordena los modelos de menor a mayor RMSE dentro de cada objetivo.
- [Métricas por país](metricas_por_pais.csv) desglosa las predicciones de validación del modelo común con información del mes anterior.

## ¿Depende el resultado de un país?

Ejecutar desde la raíz después de generar las métricas.

```bash
.venv/bin/python src/machinelearningproyecto/economicas_lag1/ridge_por_pais.py
```

[Resultados por país](ridge_por_pais.csv) para Ridge con inflación y cupón cero en t−1.
Se mantienen las fechas y el α seleccionado por bloques (0,000001).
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
| Ninguno | 0,486029 | 0,486029 | 0,479191 |
| Dinamarca | 0,281342 | 0,277719 | 0,266274 |
| Hungría | 0,485049 | 0,481703 | 0,480433 |

Con Dinamarca cambia principalmente la composición de la validación. Enero y febrero
de 2024 concentran el 70,04 % de la suma de errores cuadrados de persistencia.
El [BCE](https://data.ecb.europa.eu/data/datasets/GFS/GFS.M.N.DK.W0.S13.S1.N.L.LE.F3C.T._Z.RT._T.F.V.A1._T)
confirma el salto y la caída. Tras cada una de las 26 exclusiones, el RMSE de Ridge reajustado supera al de persistencia en los países restantes.
Se conserva la muestra completa como resultado principal. La influencia de un país
justifica presentar una comparación sin él, pero por sí sola no demuestra un error.

## Cambios mensuales

Ejecutar desde la raíz con `.venv/bin/python src/machinelearningproyecto/economicas_lag1/cambios_mensuales.py`.
El análisis es exploratorio. Se planteó después de revisar los resultados de modelos anteriores, incluido un contraste previo sobre el test. No se volvió a evaluar ese periodo. Haría falta una muestra futura sin consultar para confirmar la mejora.

Se estima por mínimos cuadrados el cambio en puntos porcentuales y se suma al rendimiento anterior. Se prueban los cuatro grupos originales, el cambio ya observado en t−1, el diferencial Euríbor menos rendimiento, su combinación y el diferencial sin constante. Si falta t−2, solo las variantes que requieren el cambio previo recurren a persistencia en esa fila. No se imputan los demás indicadores. Las variantes del diferencial solo necesitan t−1.

La variante sin constante predice `y(t−1) + β × (Euríbor(t−1) − y(t−1))`. Cuando coinciden los tipos predice cambio cero. La hipótesis es que el rendimiento medio de la deuda en circulación se ajusta gradualmente a las condiciones monetarias. El Euríbor es una aproximación imperfecta, especialmente fuera de la zona euro. La relación estimada no implica causalidad. Se necesita comprobar el calendario de publicación del rendimiento anterior.

| Cupón cero | RMSE medio de cuatro cortes | RMSE de validación | MAE de validación | RMSE tras reajustar sin Dinamarca |
|---|---:|---:|---:|---:|
| Persistencia | 0,364064 | 0,479191 | 0,153724 | 0,266274 |
| Diferencial con constante | 0,361651 | 0,474178 | 0,178907 | 0,264586 |
| Diferencial sin constante | 0,362414 | 0,470955 | 0,162440 | 0,258854 |

La versión con constante minimiza el RMSE medio de los cortes entre estas alternativas. Sin constante se obtiene el mínimo en las 433 filas recientes. Las dos superan la referencia en tres cortes y conservan la ventaja en RMSE al reentrenar excluyendo cada país por separado. La segunda mejora en 18 de 26 países evaluados individualmente. En el bono a diez años ninguna variante reduce el RMSE de las 433 filas frente a persistencia. Los cortes y la validación se solapan.

- [Todas las alternativas](cambios_validacion.csv) incluye la referencia, las métricas de validación y la media de RMSE de los cortes.
- [Resultados temporales](cambios_folds.csv) detalla cada evaluación con ventana expansiva.
- [Resultados por país](cambios_paises.csv) separa las métricas individuales del modelo común y las del resto al retirar un país del ajuste y la evaluación.
