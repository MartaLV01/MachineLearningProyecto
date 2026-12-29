# Resultados de la corrección AR(1)

Se estima un phi común a todos los países por cada modelo base, exclusivamente con pares de errores consecutivos de entrenamiento. El retardo pertenece siempre al mismo país y al mes inmediatamente anterior. No se reestiman los modelos base ni se usan validación o test para ajustar phi.

**Escenario: predicción a un mes con el resultado del mes anterior ya observado.** En validación se actualiza el error anterior observado, pero no los parámetros. Esto no equivale a pronosticar todo el período de una sola vez. Los errores de entrenamiento son residuos del ajuste, por lo que sus métricas son descriptivas y optimistas.

## Coeficientes

| Modelo | Phi | Pares de entrenamiento |
|---|---:|---:|
| 2Var | 0.9980 | 1218 |
| 4Var_Inflacion | 0.9945 | 1218 |
| 4Var_Produccion | 0.9975 | 1218 |
| 6Var | 0.9943 | 1218 |

## Comparación en las mismas filas con mes anterior disponible

| Conjunto | Modelo | N | RMSE original | RMSE AR1 | Mejora RMSE | MAE original | MAE AR1 | Mejora MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| validacion | 2Var | 432 | 2.2494 | 0.4887 | 78.3% | 1.8486 | 0.1813 | 90.2% |
| validacion | 4Var_Inflacion | 432 | 2.6627 | 0.5124 | 80.8% | 2.1415 | 0.2226 | 89.6% |
| validacion | 4Var_Produccion | 432 | 2.2394 | 0.4885 | 78.2% | 1.8431 | 0.1809 | 90.2% |
| validacion | 6Var | 432 | 2.6508 | 0.5119 | 80.7% | 2.1335 | 0.2234 | 89.5% |

Un porcentaje positivo indica reducción del error; uno negativo, empeoramiento. Los promedios ponderan observaciones, no países. Las muestras pueden diferir entre modelos por valores ausentes.

AR1_comparacion.csv incluye también todas las filas: si falta el mes anterior se utiliza el modelo original sin corrección. AR1_por_pais.csv permite comprobar excepciones por país. AR1_predicciones.csv conserva cada predicción, el retardo y su disponibilidad.

El test ya se había inspeccionado al recomendar el retardo: estos resultados son retrospectivos y no una confirmación independiente de la elección. Para confirmar la mejora conviene una evaluación temporal nueva. No se ha comparado AR(2) ni seleccionado otro orden.

## Métricas equivalentes a los modelos originales

AR1_coeficientes.csv: b, error estándar, t, p-valor, intervalo al 95 % y significación del coeficiente phi. Son inferencias OLS convencionales, condicionales a los residuos estimados del modelo base; no incorporan la incertidumbre de esa primera etapa.

AR1_metricas_ajuste.csv: N, R² y R² ajustado no centrados (regresión sin constante), F, p-valor F, RMSE, MAE, AIC y BIC del ajuste error_t = phi × error_(t−1) en entrenamiento. No son el R², AIC o BIC del modelo completo sobre Rendimiento cupon 0 ni se deben comparar con los AIC/BIC de los OLS originales.

AR1_metricas_prediccion.csv: R² centrado, RMSE y MAE sobre Rendimiento cupon 0, para original y AR1 en validación; tanto en pares consecutivos como en todas las filas. Estas son las métricas para comparar predicciones finales.

AR1_durbin_watson_por_pais.csv: Durbin–Watson de los errores originales y corregidos por país, conjunto y tramo mensual continuo; no se concatenan países para calcularlo.
