# Variables económicas del mes anterior

Para predecir el rendimiento del cupón cero en el mes t, la regresión lineal con
4Var_Inflacion en t−1 obtiene el menor RMSE tanto en validación (0,4860) como
en prueba (0,2592). La regresión con las seis variables en t−1 queda cerca
(0,2603 en prueba). La diferencia es pequeña y no se ha evaluado su significación.

## Comparación de los modelos actuales

Las dos versiones incluyen el rendimiento observado en t−1. Solo cambia el mes
de los indicadores económicos. Cada par utiliza los mismos países, meses e
hiperparámetros. Un RMSE menor indica menos error.

| Modelo | Grupo | Validación t | Validación t−1 | Prueba t | Prueba t−1 |
|---|---|---:|---:|---:|---:|
| Regresión lineal | 2Var | 0,5015 | 0,5051 | 0,2803 | 0,2831 |
| Regresión lineal | 4Var_Inflacion | 0,4880 | 0,4860 | 0,2637 | **0,2592** |
| Regresión lineal | 4Var_Produccion | 0,5015 | 0,5047 | 0,2804 | 0,2828 |
| Regresión lineal | 6Var | 0,4886 | 0,4869 | 0,2645 | 0,2603 |
| Random Forest | 2Var | 0,5837 | 0,5852 | 0,3510 | 0,3514 |
| Random Forest | 4Var_Inflacion | 0,5547 | 0,5385 | 0,4814 | 0,3638 |
| Random Forest | 4Var_Produccion | 0,5796 | 0,5818 | 0,3499 | 0,3444 |
| Random Forest | 6Var | 0,5491 | 0,5027 | 0,5251 | 0,3901 |

- **2Var** incluye títulos públicos sobre PIB y Euríbor a 12 meses.
- **4Var_Inflacion** añade a 2Var la inflación HICP y el IPP.
- **4Var_Produccion** añade a 2Var el desempleo y la variación interanual del IPI.
- **6Var** reúne los seis indicadores.

## Método

Se usa el archivo `data/euribor_datos_variacion_1.csv`. El cruce por país ISO y mes
natural se hace antes de filtrar. Se excluyen 44 de 2.193 filas sin mes previo,
las mismas que ya carecían del rendimiento anterior. El ajuste usa 1.255 filas
hasta julio de 2023, la validación usa 433 de agosto de 2023 a diciembre de 2024
y la prueba usa 461 de enero de 2025 a julio de 2026.

La regresión lineal usa mínimos cuadrados con intercepto. Random Forest conserva
los parámetros elegidos en [el análisis original](../RandomForest/README.md)
sin repetir la búsqueda. Los ocho RMSE de validación en t coinciden con los
publicados a seis decimales. Los bloques usados en la selección original
incluyen la validación. La prueba ya se ha consultado para esta comparación.

Las predicciones son sucesivas a un mes. Se supone que los datos del mes
anterior ya están disponibles. El CSV no permite verificar las fechas reales
de publicación de todos los indicadores.

## Modelos históricos

Los CSV también comparan el árbol, Ridge y el árbol podado sobre el rendimiento
BCE y los cuatro métodos históricos sobre su variación mensual. Estos modelos
usan solo indicadores económicos. La serie de rendimiento coincide con la del
cupón cero, pero aquí se omite el rendimiento previo como predictor. Los modelos
históricos se reajustan sobre las mismas 2.149 filas que sus variantes t−1,
por lo que sus métricas pueden diferir de las antiguas.

Los scripts antiguos llaman a una versión anterior de la API. Se reconstruyen
sus ajustes en `comun.py` con los parámetros publicados de Model_Tree, Ridge
estandarizado con alpha 1, árbol podado con ccp_alpha 0,01 y árbol de variación
con parámetros por defecto. Los árboles usan semilla 42. Con seis indicadores
el RMSE de prueba aumenta en los siete modelos históricos. La variación
porcentual tiene otra escala y debe compararse por separado.

## Ejecución desde la raíz

```bash
.venv/bin/python src/machinelearningproyecto/economicas_lag1/ejecutar_todos.py
.venv/bin/python src/machinelearningproyecto/economicas_lag1/LinearRegression/Model_LinearRegression_6Var.py
.venv/bin/python src/machinelearningproyecto/economicas_lag1/RandomForest/RandomTree_6Var.py
.venv/bin/python -m unittest discover -s tests
```

El primer comando regenera [las métricas de RMSE, MAE y R²](metricas.csv)
y [la comparación de RMSE](comparacion_RMSE.csv). Una diferencia negativa
indica mejora con t−1. Los scripts individuales imprimen ambas variantes.
