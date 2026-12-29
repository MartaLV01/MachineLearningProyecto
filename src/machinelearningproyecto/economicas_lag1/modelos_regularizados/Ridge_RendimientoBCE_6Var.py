"""Ridge con predictores del mes anterior para el grupo 6Var."""
from machinelearningproyecto.economicas_lag1.comun import ejecutar


if __name__ == '__main__':
    ejecutar('6Var', familia='Ridge')

"""
$ uv run python -m  Ridge_RendimientoBCE_6Var
                       objetivo modelo                     grupo   conjunto periodo     alpha   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
            Rendimiento cupon 0  Ridge Solo_rendimiento_anterior validacion     t-1 56.234133 433 0.472097 0.170030 0.949222           0.479191                -0.007094
            Rendimiento cupon 0  Ridge                      6Var validacion     t-1 56.234133 433 0.470307 0.180198 0.949606           0.479191                -0.008885
Bono soberano 10 años (% anual)  Ridge Solo_rendimiento_anterior validacion     t-1 31.622777 433 0.201539 0.136510 0.968105           0.199685                 0.001854
Bono soberano 10 años (% anual)  Ridge                      6Var validacion     t-1 10.000000 433 0.201791 0.148865 0.968025           0.199685                 0.002107
"""