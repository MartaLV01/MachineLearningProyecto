"""Ridge con predictores del mes anterior para el grupo 6Var."""
from machinelearningproyecto.economicas_lag1.comun import ejecutar


if __name__ == '__main__':
    ejecutar('6Var', familia='Ridge')
