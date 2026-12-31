"""Usa las variables del mes anterior para 6Var."""
from machinelearningproyecto.economicas_lag1.comun import ejecutar


if __name__ == '__main__':
    ejecutar('6Var', familia='RandomForest')

"""
$ uv run RandomTree_6Var.py 
Mejores hiperparámetros: {'max_depth': None, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 400}
Mejor RMSE de validación cruzada: 0.6215690423292289
Mejores hiperparámetros: {'max_depth': 5, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 200}
Mejor RMSE de validación cruzada: 0.4394357668850921

objetivo       modelo grupo   conjunto periodo   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
Rendimiento cupon 0 RandomForest  6Var validacion     t-1 433 0.509478 0.217208 0.940862           0.479191                 0.030286
Bono soberano 10 años (% anual) RandomForest  6Var validacion     t-1 433 0.225873 0.164913 0.959938           0.199685                 0.026188
"""
