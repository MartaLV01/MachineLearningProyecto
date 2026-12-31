
import pandas as pd
import numpy as np
import statsmodels.api as sm

from machinelearningproyecto import particiones_temporales
from statsmodels.stats.stattools import durbin_watson

from machinelearningproyecto import modelos


features = [
    'Inflación HICP interanual (%)',
    'IPP país (2021=100)',
    'Desempleo país (%)',
    'Títulos públicos (% PIB, mensual)',
    'Euríbor 12M (% anual)',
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
const                             -23.4958         62.3411 -0.3769   0.7063        -145.8008          98.8092                False
Inflación HICP interanual (%)       2.9836          3.1867  0.9363   0.3493          -3.2682           9.2355                False
IPP país (2021=100)                -0.3635          0.6711 -0.5417   0.5881          -1.6801           0.9530                False
Desempleo país (%)                  3.4818          3.0225  1.1520   0.2496          -2.4480           9.4116                False
Títulos públicos (% PIB, mensual)   0.4443          0.3192  1.3916   0.1643          -0.1820           1.0706                False
Euríbor 12M (% anual)               5.4004          6.7082  0.8051   0.4209          -7.7601          18.5609                False
IPI variación interanual (%)        0.0407          0.6731  0.0605   0.9518          -1.2799           1.3613                False

Métricas del modelo:
                           Valor
Métrica                         
N.º de observaciones   1255.0000
R² entrenamiento          0.0050
R² ajustado               0.0002
F                         1.0416
p-valor de F              0.3964
Durbin-Watson             1.9922
RMSE entrenamiento      268.5175
MAE entrenamiento        52.7570
AIC                   17613.7551
BIC                   17649.6994

Tabla de validacion
                      Valor
R² validación     -0.003014
RMSE validación  570.688443
MAE validación    44.279335
"""