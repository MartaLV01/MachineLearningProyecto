# Modelo Bosques Aleatorios (Random Forest)
En esta carpeta estamos viendo que resultados obtenermos si hacemos un modelo Random Forest

No estan regularizados

Cada file se runea con `uv run nombrefile.py` (estando en el directorio correspondiente)

## `Model_RandomTree_2Var.py`
**Variables usadas:**

```python
'Títulos públicos (% PIB, mensual)', 'Euríbor 12M (% anual)'

archivo =  'euribor_datos_variacion_1.csv'
```

**Resultados**

```text
Mejores hiperparámetros: {'max_depth': 5, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 400}
Mejor RMSE de validación cruzada: 0.6370841752158038
Mejores hiperparámetros: {'max_depth': 5, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 200}
Mejor RMSE de validación cruzada: 0.4328201081453949

objetivo       modelo grupo   conjunto periodo   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
Rendimiento cupon 0 RandomForest  2Var validacion     t-1 433 0.601342 0.225642 0.917613           0.479191                 0.122151
Bono soberano 10 años (% anual) RandomForest  2Var validacion     t-1 433 0.226734 0.164647 0.959632           0.199685                 0.027050

```

## `Model_RandomTree_4Var_Inflacion.py`
**Variables usadas:**

```python
'Títulos públicos (% PIB, mensual)', 'Euríbor 12M (% anual)', 'Inflación HICP interanual (%)', 'IPP país (2021=100)'

archivo =  'euribor_datos_variacion_1.csv'
```

**Resultados**

```text
Mejores hiperparámetros: {'max_depth': None, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 400}
Mejor RMSE de validación cruzada: 0.6267186410629473
Mejores hiperparámetros: {'max_depth': 5, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 200}
Mejor RMSE de validación cruzada: 0.43402805060777827

objetivo       modelo          grupo   conjunto periodo   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
Rendimiento cupon 0 RandomForest 4Var_Inflacion validacion     t-1 433 0.508434 0.211047 0.941104           0.479191                 0.029243
Bono soberano 10 años (% anual) RandomForest 4Var_Inflacion validacion     t-1 433 0.225307 0.163844 0.960139           0.199685                 0.025622

```

## `Model_RandomTree_4Var_Produccion.py`
**Variables usadas:**

```python
'Títulos públicos (% PIB, mensual)', 'Euríbor 12M (% anual)', 'Desempleo país (%)', 'IPI variación interanual (%)',

archivo =  'euribor_datos_variacion_1.csv'
```

**Resultados**

```text
Mejores hiperparámetros: {'max_depth': 5, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 400}
Mejor RMSE de validación cruzada: 0.6261726489100113
Mejores hiperparámetros: {'max_depth': 5, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 200}
Mejor RMSE de validación cruzada: 0.4373186364667577

objetivo       modelo           grupo   conjunto periodo   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
Rendimiento cupon 0 RandomForest 4Var_Produccion validacion     t-1 433 0.605710 0.230305 0.916412           0.479191                 0.126518
Bono soberano 10 años (% anual) RandomForest 4Var_Produccion validacion     t-1 433 0.230849 0.168246 0.958154           0.199685                 0.031164
```

## `Model_RandomTree_6Var.py`
**Variables usadas:**

```python
'Inflación HICP interanual (%)', 'IPP país (2021=100)', 'Desempleo país (%)', 'Títulos públicos (% PIB, mensual)', 'Euríbor 12M (% anual)', 'IPI variación interanual (%)'

archivo =  'euribor_datos_variacion_1.csv'
```

**Resultados**

```text
Mejores hiperparámetros: {'max_depth': None, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 400}
Mejor RMSE de validación cruzada: 0.6215690423292289
Mejores hiperparámetros: {'max_depth': 5, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 200}
Mejor RMSE de validación cruzada: 0.4394357668850921

objetivo       modelo grupo   conjunto periodo   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
Rendimiento cupon 0 RandomForest  6Var validacion     t-1 433 0.509478 0.217208 0.940862           0.479191                 0.030286
Bono soberano 10 años (% anual) RandomForest  6Var validacion     t-1 433 0.225873 0.164913 0.959938           0.199685                 0.026188
```

