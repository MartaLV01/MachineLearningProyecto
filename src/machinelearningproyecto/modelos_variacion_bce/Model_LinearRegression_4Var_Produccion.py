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
    'Desempleo país (%)',
    'IPI variación interanual (%)',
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
const                             -43.8463         22.8651 -1.9176   0.0554         -88.7045           1.0119                False
Títulos públicos (% PIB, mensual)   0.4361          0.3190  1.3673   0.1718          -0.1896           1.0618                False
Euríbor 12M (% anual)               6.8367          4.8693  1.4040   0.1606          -2.7162          16.3896                False
Desempleo país (%)                  2.5826          2.8740  0.8986   0.3690          -3.0559           8.2210                False
IPI variación interanual (%)        0.1159          0.6678  0.1735   0.8623          -1.1942           1.4259                False

Métricas del modelo:
                           Valor
Métrica                         
N.º de observaciones   1255.0000
R² entrenamiento          0.0042
R² ajustado               0.0011
F                         1.3301
p-valor de F              0.2566
Durbin-Watson             1.9904
RMSE entrenamiento      268.6179
MAE entrenamiento        51.8928
AIC                   17610.6935
BIC                   17636.3680

Tabla de validacion
                      Valor
R² validación     -0.000164
RMSE validación  569.877070
MAE validación    46.190732
"""