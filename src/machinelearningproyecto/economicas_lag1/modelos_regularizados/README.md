# Mmodelos Regualrizados
En esta carpeta estamos viendo que resultados obtenemos si aplicamos Ridge

Cada file se runea con `uv run nombrefile.py` (estando en el directorio correspondiente)

## `Ridge_RendimientoBCE_2Var.py`
**Variables usadas:**

```python
'Títulos públicos (% PIB, mensual)', 'Euríbor 12M (% anual)'

archivo =  'euribor_datos_variacion_1.csv'
```

**Resultados**

```text
$ uv run Ridge_RendimientoBCE_2Var.py 
objetivo modelo                     grupo   conjunto periodo    alpha   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
Rendimiento cupon 0  Ridge Solo_rendimiento_anterior validacion     t-1 0.000001 433 0.488587 0.180592 0.945613           0.479191                 0.009396
Rendimiento cupon 0  Ridge                      2Var validacion     t-1 0.000001 433 0.505062 0.250929 0.941883           0.479191                 0.025871
Bono soberano 10 años (% anual)  Ridge Solo_rendimiento_anterior validacion     t-1 3.162278 433 0.211785 0.142123 0.964780           0.199685                 0.012101
Bono soberano 10 años (% anual)  Ridge                      2Var validacion     t-1 0.000001 433 0.212109 0.143481 0.964672           0.199685                 0.012424

```

## `Ridge_RendimientoBCE_4Var_Inflacion.py`
**Variables usadas:**

```python
'Títulos públicos (% PIB, mensual)', 'Euríbor 12M (% anual)', 'Inflación HICP interanual (%)', 'IPP país (2021=100)'

archivo =  'euribor_datos_variacion_1.csv'
```

**Resultados**

```text
$ uv run Ridge_RendimientoBCE_4Var_Inflacion.py 
objetivo modelo                     grupo   conjunto periodo    alpha   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
Rendimiento cupon 0  Ridge Solo_rendimiento_anterior validacion     t-1 0.000001 433 0.488587 0.180592 0.945613           0.479191                 0.009396
Rendimiento cupon 0  Ridge            4Var_Inflacion validacion     t-1 0.000001 433 0.486029 0.198175 0.946181           0.479191                 0.006838
Bono soberano 10 años (% anual)  Ridge Solo_rendimiento_anterior validacion     t-1 3.162278 433 0.211785 0.142123 0.964780           0.199685                 0.012101
Bono soberano 10 años (% anual)  Ridge            4Var_Inflacion validacion     t-1 5.623413 433 0.201825 0.149795 0.968015           0.199685                 0.002141
```

## `Ridge_RendimientoBCE_4Var_Produccion.py`
**Variables usadas:**

```python
'Títulos públicos (% PIB, mensual)', 'Euríbor 12M (% anual)', 'Desempleo país (%)', 'IPI variación interanual (%)',

archivo =  'euribor_datos_variacion_1.csv'
```

**Resultados**

```text
$ uv run Ridge_RendimientoBCE_4Var_Produccion.py 
objetivo modelo                     grupo   conjunto periodo    alpha   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
Rendimiento cupon 0  Ridge Solo_rendimiento_anterior validacion     t-1 0.000001 433 0.488587 0.180592 0.945613           0.479191                 0.009396
Rendimiento cupon 0  Ridge           4Var_Produccion validacion     t-1 0.000001 433 0.504723 0.249717 0.941961           0.479191                 0.025531
Bono soberano 10 años (% anual)  Ridge Solo_rendimiento_anterior validacion     t-1 3.162278 433 0.211785 0.142123 0.964780           0.199685                 0.012101
Bono soberano 10 años (% anual)  Ridge           4Var_Produccion validacion     t-1 0.000001 433 0.212061 0.143327 0.964688           0.199685                 0.012376
```

## `Ridge_RendimientoBCE_6Var.py`
**Variables usadas:**

```python
'Inflación HICP interanual (%)', 'IPP país (2021=100)', 'Desempleo país (%)', 'Títulos públicos (% PIB, mensual)', 'Euríbor 12M (% anual)', 'IPI variación interanual (%)'

archivo =  'euribor_datos_variacion_1.csv'
```

**Resultados**

```text
$ uv run Ridge_RendimientoBCE_6Var.py 
objetivo modelo                     grupo   conjunto periodo    alpha   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
Rendimiento cupon 0  Ridge Solo_rendimiento_anterior validacion     t-1 0.000001 433 0.488587 0.180592 0.945613           0.479191                 0.009396
Rendimiento cupon 0  Ridge                      6Var validacion     t-1 0.017783 433 0.486879 0.200571 0.945992           0.479191                 0.007687
Bono soberano 10 años (% anual)  Ridge Solo_rendimiento_anterior validacion     t-1 3.162278 433 0.211785 0.142123 0.964780           0.199685                 0.012101
Bono soberano 10 años (% anual)  Ridge                      6Var validacion     t-1 5.623413 433 0.202179 0.148343 0.967902           0.199685                 0.002494
```

