"""Usa las variables del mes anterior para 6Var."""
from machinelearningproyecto.economicas_lag1.comun import ejecutar


if __name__ == '__main__':
    ejecutar('6Var', familia='LinearRegression')
