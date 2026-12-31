"""Usa las variables del mes anterior para 4Var_Produccion."""
from machinelearningproyecto.economicas_lag1.comun import ejecutar


if __name__ == '__main__':
    ejecutar('4Var_Produccion', familia='RandomForest')

"""
$ uv run RandomTree_4Var_Produccion.py 
Mejores hiperparámetros: {'max_depth': 5, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 400}
Mejor RMSE de validación cruzada: 0.6261726489100113
Mejores hiperparámetros: {'max_depth': 5, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 200}
Mejor RMSE de validación cruzada: 0.4373186364667577

objetivo       modelo           grupo   conjunto periodo   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
Rendimiento cupon 0 RandomForest 4Var_Produccion validacion     t-1 433 0.605710 0.230305 0.916412           0.479191                 0.126518
Bono soberano 10 años (% anual) RandomForest 4Var_Produccion validacion     t-1 433 0.230849 0.168246 0.958154           0.199685                 0.031164
"""