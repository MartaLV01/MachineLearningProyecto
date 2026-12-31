"""Usa las variables del mes anterior para 2Var."""
from machinelearningproyecto.economicas_lag1.comun import ejecutar


if __name__ == '__main__':
    ejecutar('2Var', familia='LinearRegression')

"""
$ uv run Model_LinearRegression_2Var.py
                       objetivo           modelo                     grupo   conjunto periodo   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
            Rendimiento cupon 0 LinearRegression Solo_rendimiento_anterior validacion     t-1 433 0.488587 0.180592 0.945613           0.479191                 0.009396
            Rendimiento cupon 0 LinearRegression                      2Var validacion     t-1 433 0.505062 0.250929 0.941883           0.479191                 0.025871
Bono soberano 10 años (% anual) LinearRegression Solo_rendimiento_anterior validacion     t-1 433 0.213686 0.143431 0.964145           0.199685                 0.014001
Bono soberano 10 años (% anual) LinearRegression                      2Var validacion     t-1 433 0.212109 0.143481 0.964672           0.199685                 0.012424
"""