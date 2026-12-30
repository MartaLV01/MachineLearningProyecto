"""Ridge con predictores del mes anterior para el grupo 2Var."""
from machinelearningproyecto.economicas_lag1.comun import ejecutar


if __name__ == '__main__':
    ejecutar('2Var', familia='Ridge')
