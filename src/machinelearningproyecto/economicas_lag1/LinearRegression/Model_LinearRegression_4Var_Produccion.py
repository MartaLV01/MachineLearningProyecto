"""Compara las variables de este mes y del anterior para 4Var_Produccion."""
from machinelearningproyecto.economicas_lag1.comun import CUPON, ejecutar


if __name__ == '__main__':
    ejecutar('4Var_Produccion', CUPON, 'LinearRegression')
