"""Compara las variables de este mes y del anterior para 6Var."""
from machinelearningproyecto.economicas_lag1.comun import CUPON, ejecutar


if __name__ == '__main__':
    ejecutar('6Var', CUPON, 'LinearRegression')
