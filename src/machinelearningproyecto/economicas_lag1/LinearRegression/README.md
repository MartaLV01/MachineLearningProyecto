# Modelo Regresion Lineal
En esta carpeta estamos viendo que resultados obtenermos si hacemos un modelo de Regresioin Lineal

No estan regularizados

Cada file se runea con `uv run nombrefile.py` (estando en el directorio correspondiente)

## `Model_LinearRegression_2Var.py`
**Variables usadas:**

```python
'Títulos públicos (% PIB, mensual)', 'Euríbor 12M (% anual)'

archivo =  'euribor_datos_variacion_1.csv'
```

**Resultados**

```text
objetivo           modelo                     grupo   conjunto periodo   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
Rendimiento cupon 0 LinearRegression Solo_rendimiento_anterior validacion     t-1 433 0.488587 0.180592 0.945613           0.479191                 0.009396
Rendimiento cupon 0 LinearRegression                      2Var validacion     t-1 433 0.505062 0.250929 0.941883           0.479191                 0.025871
Bono soberano 10 años (% anual) LinearRegression Solo_rendimiento_anterior validacion     t-1 433 0.213686 0.143431 0.964145           0.199685                 0.014001
Bono soberano 10 años (% anual) LinearRegression                      2Var validacion     t-1 433 0.212109 0.143481 0.964672           0.199685                 0.012424
```

## `Model_LinearRegression_4Var_Inflacion.py`
**Variables usadas:**

```python
'Títulos públicos (% PIB, mensual)', 'Euríbor 12M (% anual)', 'Inflación HICP interanual (%)', 'IPP país (2021=100)'

archivo =  'euribor_datos_variacion_1.csv'
```

**Resultados**

```text
objetivo           modelo                     grupo   conjunto periodo   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
Rendimiento cupon 0 LinearRegression Solo_rendimiento_anterior validacion     t-1 433 0.488587 0.180592 0.945613           0.479191                 0.009396
Rendimiento cupon 0 LinearRegression            4Var_Inflacion validacion     t-1 433 0.486029 0.198175 0.946181           0.479191                 0.006838
Bono soberano 10 años (% anual) LinearRegression Solo_rendimiento_anterior validacion     t-1 433 0.213686 0.143431 0.964145           0.199685                 0.014001
Bono soberano 10 años (% anual) LinearRegression            4Var_Inflacion validacion     t-1 433 0.202671 0.149588 0.967746           0.199685                 0.002986
```

## `Model_LinearRegression_4Var_Produccion.py`
**Variables usadas:**

```python
'Títulos públicos (% PIB, mensual)', 'Euríbor 12M (% anual)', 'Desempleo país (%)', 'IPI variación interanual (%)',

archivo =  'euribor_datos_variacion_1.csv'
```

**Resultados**

```text
objetivo           modelo                     grupo   conjunto periodo   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
Rendimiento cupon 0 LinearRegression Solo_rendimiento_anterior validacion     t-1 433 0.488587 0.180592 0.945613           0.479191                 0.009396
Rendimiento cupon 0 LinearRegression           4Var_Produccion validacion     t-1 433 0.504723 0.249717 0.941961           0.479191                 0.025531
Bono soberano 10 años (% anual) LinearRegression Solo_rendimiento_anterior validacion     t-1 433 0.213686 0.143431 0.964145           0.199685                 0.014001
Bono soberano 10 años (% anual) LinearRegression           4Var_Produccion validacion     t-1 433 0.212061 0.143327 0.964688           0.199685                 0.012376
```

## `Model_LinearRegression_6Var.py`
**Variables usadas:**

```python
'Inflación HICP interanual (%)', 'IPP país (2021=100)', 'Desempleo país (%)', 'Títulos públicos (% PIB, mensual)', 'Euríbor 12M (% anual)', 'IPI variación interanual (%)'

archivo =  'euribor_datos_variacion_1.csv'
```

**Resultados**

```text
objetivo           modelo                     grupo   conjunto periodo   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
Rendimiento cupon 0 LinearRegression Solo_rendimiento_anterior validacion     t-1 433 0.488587 0.180592 0.945613           0.479191                 0.009396
Rendimiento cupon 0 LinearRegression                      6Var validacion     t-1 433 0.486891 0.200588 0.945990           0.479191                 0.007699
Bono soberano 10 años (% anual) LinearRegression Solo_rendimiento_anterior validacion     t-1 433 0.213686 0.143431 0.964145           0.199685                 0.014001
Bono soberano 10 años (% anual) LinearRegression                      6Var validacion     t-1 433 0.203446 0.148360 0.967499           0.199685                 0.003762
```

