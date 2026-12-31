import pandas as pd
import numpy as np
import statsmodels.api as sm

from sklearn.linear_model import LinearRegression
from machinelearningproyecto import particiones_temporales
from statsmodels.stats.stattools import durbin_watson

from machinelearningproyecto import modelos


features = [
    'Títulos públicos (% PIB, mensual)',
    'Euríbor 12M (% anual)',
]
target = 'Variación mensual Rendimiento BCE (%)'
variables_pais = features + ['País ISO']


X_train, y_train, X_val, y_val, X_test, y_test, X_cv, y_cv = particiones_temporales.separacion_variables_entrenamiento(
    'euribor_datos_variacion.csv', features, target, variables_pais)


"""
Usando OLS para usar metricas y calcular coef ya que desde linear regression no se puede
HECHO PARA EL TRAIN
"""
modelos.model_OLS(X_train, y_train, X_val, y_val, X_test, y_test, X_cv, y_cv)


"""

DIVISIÓN TEMPORAL TRAIN / VALIDACIÓN / TEST
  Conjunto  Filas     Inicio        Fin
     Train   1255 2010-07-31 2023-07-31
Validación    433 2023-08-31 2024-12-31
      Test    461 2025-01-31 2026-07-31

CINCO BLOQUES DE ENTRENAMIENTO Y VALIDACIÓN
         Inicio        Fin  Filas  Meses
Fold                                    
1    2010-07-31 2020-05-31    328     92
2    2020-06-30 2021-08-31    358     15
3    2021-09-30 2022-09-30    317     13
4    2022-10-31 2023-11-30    356     14
5    2023-12-31 2024-12-31    329     13
Tabla de coeficientes:
                                         b  Error estándar       t  p-valor  IC 95% inferior  IC 95% superior  Significativo al 5%
Variable                                                                                                                          
const                             -31.7756         18.5426 -1.7137   0.0868         -68.1537           4.6024                False
Títulos públicos (% PIB, mensual)   0.5331          0.2982  1.7876   0.0741          -0.0520           1.1181                False
Euríbor 12M (% anual)               6.2505          4.7923  1.3043   0.1924          -3.1513          15.6523                False

Métricas del modelo:
                           Valor
Métrica                         
N.º de observaciones   1255.0000
R² entrenamiento          0.0036
R² ajustado               0.0020
F                         2.2498
p-valor de F              0.1059
Durbin-Watson             1.9895
RMSE entrenamiento      268.7066
MAE entrenamiento        50.9600
AIC                   17607.5218
BIC                   17622.9264

Tabla de validacion
                      Valor
R² validación     -0.000426
RMSE validación  569.951720
MAE validación    46.603972
"""