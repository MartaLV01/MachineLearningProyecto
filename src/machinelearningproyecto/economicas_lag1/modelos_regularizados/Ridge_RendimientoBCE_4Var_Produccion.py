"""Ridge con predictores del mes anterior para el grupo 4Var_Produccion."""
from machinelearningproyecto.economicas_lag1.comun import ejecutar


if __name__ == '__main__':
    ejecutar('4Var_Produccion', familia='Ridge')

"""
$ uv run python -m  Ridge_RendimientoBCE_4Var_Produccion
                       objetivo modelo                     grupo   conjunto periodo     alpha   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
            Rendimiento cupon 0  Ridge Solo_rendimiento_anterior validacion     t-1 56.234133 433 0.472097 0.170030 0.949222           0.479191                -0.007094
            Rendimiento cupon 0  Ridge           4Var_Produccion validacion     t-1 56.234133 433 0.482714 0.216175 0.946912           0.479191                 0.003523
Bono soberano 10 años (% anual)  Ridge Solo_rendimiento_anterior validacion     t-1 31.622777 433 0.201539 0.136510 0.968105           0.199685                 0.001854
Bono soberano 10 años (% anual)  Ridge           4Var_Produccion validacion     t-1  0.000001 433 0.212061 0.143327 0.964688           0.199685                 0.012376
"""