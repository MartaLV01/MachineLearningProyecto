"""Usa las variables del mes anterior para 6Var."""
from machinelearningproyecto.economicas_lag1.comun import ejecutar


if __name__ == '__main__':
    ejecutar('6Var', familia='LinearRegression')

"""
$ uv run Model_LinearRegression_6Var.py 
objetivo           modelo                     grupo   conjunto periodo   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
Rendimiento cupon 0 LinearRegression Solo_rendimiento_anterior validacion     t-1 433 0.488587 0.180592 0.945613           0.479191                 0.009396
Rendimiento cupon 0 LinearRegression                      6Var validacion     t-1 433 0.486891 0.200588 0.945990           0.479191                 0.007699
Bono soberano 10 años (% anual) LinearRegression Solo_rendimiento_anterior validacion     t-1 433 0.213686 0.143431 0.964145           0.199685                 0.014001
Bono soberano 10 años (% anual) LinearRegression                      6Var validacion     t-1 433 0.203446 0.148360 0.967499           0.199685                 0.003762
"""