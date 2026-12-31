"""Usa las variables del mes anterior para 4Var_Inflacion."""
from machinelearningproyecto.economicas_lag1.comun import ejecutar


if __name__ == '__main__':
    ejecutar('4Var_Inflacion', familia='LinearRegression')

"""
$ uv run Model_LinearRegression_4Var_Inflacion.py 
                       objetivo           modelo                     grupo   conjunto periodo   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
            Rendimiento cupon 0 LinearRegression Solo_rendimiento_anterior validacion     t-1 433 0.488587 0.180592 0.945613           0.479191                 0.009396
            Rendimiento cupon 0 LinearRegression            4Var_Inflacion validacion     t-1 433 0.486029 0.198175 0.946181           0.479191                 0.006838
Bono soberano 10 años (% anual) LinearRegression Solo_rendimiento_anterior validacion     t-1 433 0.213686 0.143431 0.964145           0.199685                 0.014001
Bono soberano 10 años (% anual) LinearRegression            4Var_Inflacion validacion     t-1 433 0.202671 0.149588 0.967746           0.199685                 0.002986
"""