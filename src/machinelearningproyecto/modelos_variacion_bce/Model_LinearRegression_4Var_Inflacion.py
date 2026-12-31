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
    'Inflación HICP interanual (%)',
    'IPP país (2021=100)',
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
const                             -15.5960         61.8315 -0.2522   0.8009        -136.9010         105.7090                False
Títulos públicos (% PIB, mensual)   0.5620          0.3018  1.8623   0.0628          -0.0300           1.1541                False
Euríbor 12M (% anual)               5.3418          6.6293  0.8058   0.4205          -7.6641          18.3477                False
Inflación HICP interanual (%)       1.9200          3.0266  0.6344   0.5259          -4.0177           7.8577                False
IPP país (2021=100)                -0.2412          0.6619 -0.3644   0.7156          -1.5399           1.0574                False

Métricas del modelo:
                           Valor
Métrica                         
N.º de observaciones   1255.0000
R² entrenamiento          0.0039
R² ajustado               0.0007
F                         1.2306
p-valor de F              0.2960
Durbin-Watson             1.9903
RMSE entrenamiento      268.6605
MAE entrenamiento        51.5437
AIC                   17611.0918
BIC                   17636.7662

Tabla de validacion
                      Valor
R² validación     -0.001974
RMSE validación  570.392560
MAE validación    42.895435
"""