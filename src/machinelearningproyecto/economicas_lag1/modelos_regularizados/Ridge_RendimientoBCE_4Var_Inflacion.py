"""Ridge con predictores del mes anterior para el grupo 4Var_Inflacion."""
from machinelearningproyecto.economicas_lag1.comun import ejecutar


if __name__ == '__main__':
    ejecutar('4Var_Inflacion', familia='Ridge')


"""
$ uv run python -m  Ridge_RendimientoBCE_4Var_Inflacion
                       objetivo modelo                     grupo   conjunto periodo     alpha   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
            Rendimiento cupon 0  Ridge Solo_rendimiento_anterior validacion     t-1 56.234133 433 0.472097 0.170030 0.949222           0.479191                -0.007094
            Rendimiento cupon 0  Ridge            4Var_Inflacion validacion     t-1 56.234133 433 0.469995 0.180060 0.949673           0.479191                -0.009196
Bono soberano 10 años (% anual)  Ridge Solo_rendimiento_anterior validacion     t-1 31.622777 433 0.201539 0.136510 0.968105           0.199685                 0.001854
Bono soberano 10 años (% anual)  Ridge            4Var_Inflacion validacion     t-1 10.000000 433 0.201742 0.150449 0.968041           0.199685                 0.002058
"""