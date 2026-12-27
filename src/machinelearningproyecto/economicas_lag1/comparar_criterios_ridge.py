"""Muestra los alpha que minimizan el RMSE de validación por objetivo y grupo."""
import pandas as pd

from machinelearningproyecto.economicas_lag1.comun import BASE


def main():
    tabla = pd.read_csv(BASE / 'ridge_criterios_validacion.csv')
    columnas = ['objetivo', 'grupo', 'alpha', 'RMSE']
    print(tabla.loc[tabla.seleccionado, columnas].to_string(index=False))


if __name__ == '__main__':
    main()
