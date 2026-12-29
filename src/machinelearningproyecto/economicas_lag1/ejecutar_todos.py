"""Regenera las comparaciones de cupón cero y del bono soberano a diez años."""
import pandas as pd

from machinelearningproyecto.economicas_lag1.comun import BASE, ejecutar


def main():
    busquedas = {}
    resultados, paises = ejecutar(busquedas=busquedas)
    guardar(resultados, paises, busquedas)


def guardar(resultados, paises, busquedas):
    archivos = {'Ridge': 'ridge_criterios_validacion.csv', 'RandomForest': 'bosque_cv.csv'}
    for familia in busquedas:
        archivo = archivos[familia]
        pd.concat(busquedas[familia], ignore_index=True).to_csv(
            BASE / archivo, index=False, float_format='%.12g')
    resultados.drop(columns="conjunto").to_csv(BASE / 'metricas.csv', index=False, float_format='%.12g')
    paises.drop(columns="conjunto").to_csv(BASE / 'metricas_por_pais.csv', index=False, float_format='%.12g')
    columnas = ['objetivo', 'modelo', 'grupo', 'conjunto', 'periodo', 'n', 'alpha',
                'RMSE', 'RMSE_persistencia', 'diferencia_persistencia']
    tabla = resultados[columnas].sort_values(['objetivo', 'RMSE'])
    tabla.to_csv(BASE / 'comparacion_RMSE.csv', index=False, float_format='%.12g')


if __name__ == '__main__':
    main()
