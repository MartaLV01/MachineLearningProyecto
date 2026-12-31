"""Ridge con predictores del mes anterior para el grupo 4Var_Produccion."""
from machinelearningproyecto.economicas_lag1.comun import ejecutar


if __name__ == '__main__':
    ejecutar('4Var_Produccion', familia='Ridge')

"""
$ uv run Ridge_RendimientoBCE_4Var_Produccion.py 
objetivo modelo                     grupo   conjunto periodo    alpha   n     RMSE      MAE       R2  RMSE_persistencia  diferencia_persistencia
Rendimiento cupon 0  Ridge Solo_rendimiento_anterior validacion     t-1 0.000001 433 0.488587 0.180592 0.945613           0.479191                 0.009396
Rendimiento cupon 0  Ridge           4Var_Produccion validacion     t-1 0.000001 433 0.504723 0.249717 0.941961           0.479191                 0.025531
Bono soberano 10 años (% anual)  Ridge Solo_rendimiento_anterior validacion     t-1 3.162278 433 0.211785 0.142123 0.964780           0.199685                 0.012101
Bono soberano 10 años (% anual)  Ridge           4Var_Produccion validacion     t-1 0.000001 433 0.212061 0.143327 0.964688           0.199685                 0.012376
"""