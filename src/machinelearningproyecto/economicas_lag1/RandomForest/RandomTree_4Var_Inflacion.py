"""Usa las variables del mes anterior para 4Var_Inflacion."""
from machinelearningproyecto.economicas_lag1.comun import ejecutar


if __name__ == '__main__':
    ejecutar('4Var_Inflacion', familia='RandomForest')


"""
$ uv run RandomTree_4Var_Inflacion.py
Mejores hiperparámetros: {'max_depth': None, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 400}
Mejor RMSE de validación cruzada: 0.6267186410629473
Mejores hiperparámetros: {'max_depth': 5, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 200}
Mejor RMSE de validación cruzada: 0.43402805060777827

objetivo       modelo          grupo   conjunto periodo   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
Rendimiento cupon 0 RandomForest 4Var_Inflacion validacion     t-1 433 0.508434 0.211047 0.941104           0.479191                 0.029243
Bono soberano 10 años (% anual) RandomForest 4Var_Inflacion validacion     t-1 433 0.225307 0.163844 0.960139           0.199685                 0.025622
"""