"""Ridge con predictores del mes anterior para el grupo 2Var."""
from machinelearningproyecto.economicas_lag1.comun import ejecutar


if __name__ == '__main__':
    ejecutar('2Var', familia='Ridge')

"""
$ uv run Ridge_RendimientoBCE_2Var.py 
objetivo modelo                     grupo   conjunto periodo    alpha   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
Rendimiento cupon 0  Ridge Solo_rendimiento_anterior validacion     t-1 0.000001 433 0.488587 0.180592 0.945613           0.479191                 0.009396
Rendimiento cupon 0  Ridge                      2Var validacion     t-1 0.000001 433 0.505062 0.250929 0.941883           0.479191                 0.025871
Bono soberano 10 años (% anual)  Ridge Solo_rendimiento_anterior validacion     t-1 3.162278 433 0.211785 0.142123 0.964780           0.199685                 0.012101
Bono soberano 10 años (% anual)  Ridge                      2Var validacion     t-1 0.000001 433 0.212109 0.143481 0.964672           0.199685                 0.012424
"""