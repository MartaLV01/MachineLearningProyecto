"""Ridge con predictores del mes anterior para el grupo 6Var."""
from machinelearningproyecto.economicas_lag1.comun import ejecutar


if __name__ == '__main__':
    ejecutar('6Var', familia='Ridge')

"""
$ uv run Ridge_RendimientoBCE_6Var.py 
objetivo modelo                     grupo   conjunto periodo    alpha   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
Rendimiento cupon 0  Ridge Solo_rendimiento_anterior validacion     t-1 0.000001 433 0.488587 0.180592 0.945613           0.479191                 0.009396
Rendimiento cupon 0  Ridge                      6Var validacion     t-1 0.017783 433 0.486879 0.200571 0.945992           0.479191                 0.007687
Bono soberano 10 años (% anual)  Ridge Solo_rendimiento_anterior validacion     t-1 3.162278 433 0.211785 0.142123 0.964780           0.199685                 0.012101
Bono soberano 10 años (% anual)  Ridge                      6Var validacion     t-1 5.623413 433 0.202179 0.148343 0.967902           0.199685                 0.002494
"""