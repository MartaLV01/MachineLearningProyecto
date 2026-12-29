"""Ridge con predictores del mes anterior para el grupo 2Var."""
from machinelearningproyecto.economicas_lag1.comun import ejecutar


if __name__ == '__main__':
    ejecutar('2Var', familia='Ridge')


"""
$ uv run python -m  Ridge_RendimientoBCE_2Var
                       objetivo modelo                     grupo   conjunto periodo     alpha   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
            Rendimiento cupon 0  Ridge Solo_rendimiento_anterior validacion     t-1 56.234133 433 0.472097 0.170030 0.949222           0.479191                -0.007094
            Rendimiento cupon 0  Ridge                      2Var validacion     t-1 56.234133 433 0.482762 0.217009 0.946902           0.479191                 0.003571
Bono soberano 10 años (% anual)  Ridge Solo_rendimiento_anterior validacion     t-1 31.622777 433 0.201539 0.136510 0.968105           0.199685                 0.001854
Bono soberano 10 años (% anual)  Ridge                      2Var validacion     t-1  0.000001 433 0.212109 0.143481 0.964672           0.199685                 0.012424
(machinelearningproyecto) 

"""