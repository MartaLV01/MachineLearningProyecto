"""Usa las variables del mes anterior para 4Var_Produccion."""
from machinelearningproyecto.economicas_lag1.comun import ejecutar


if __name__ == '__main__':
    ejecutar('4Var_Produccion', familia='LinearRegression')

"""
$ uv run Model_LinearRegression_4Var_Produccion.py 
                       objetivo           modelo                     grupo   conjunto periodo   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
            Rendimiento cupon 0 LinearRegression Solo_rendimiento_anterior validacion     t-1 433 0.488587 0.180592 0.945613           0.479191                 0.009396
            Rendimiento cupon 0 LinearRegression           4Var_Produccion validacion     t-1 433 0.504723 0.249717 0.941961           0.479191                 0.025531
Bono soberano 10 años (% anual) LinearRegression Solo_rendimiento_anterior validacion     t-1 433 0.213686 0.143431 0.964145           0.199685                 0.014001
Bono soberano 10 años (% anual) LinearRegression           4Var_Produccion validacion     t-1 433 0.212061 0.143327 0.964688           0.199685                 0.012376
"""