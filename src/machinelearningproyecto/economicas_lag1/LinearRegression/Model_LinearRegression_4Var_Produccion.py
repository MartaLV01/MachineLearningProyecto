"""Usa las variables del mes anterior para 4Var_Produccion."""
from machinelearningproyecto.economicas_lag1.comun import ejecutar


if __name__ == '__main__':
    ejecutar('4Var_Produccion', familia='LinearRegression')
