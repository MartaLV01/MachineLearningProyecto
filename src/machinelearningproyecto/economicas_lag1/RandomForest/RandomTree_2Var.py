"""Usa las variables del mes anterior para 2Var."""
from machinelearningproyecto.economicas_lag1.comun import ejecutar


if __name__ == '__main__':
    ejecutar('2Var', familia='RandomForest')

"""
$ uv run RandomTree_2Var.py 
Mejores hiperparámetros: {'max_depth': 5, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 400}
Mejor RMSE de validación cruzada: 0.6370841752158038
Mejores hiperparámetros: {'max_depth': 5, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 200}
Mejor RMSE de validación cruzada: 0.4328201081453949

objetivo       modelo grupo   conjunto periodo   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
Rendimiento cupon 0 RandomForest  2Var validacion     t-1 433 0.601342 0.225642 0.917613           0.479191                 0.122151
Bono soberano 10 años (% anual) RandomForest  2Var validacion     t-1 433 0.226734 0.164647 0.959632           0.199685                 0.027050 
"""