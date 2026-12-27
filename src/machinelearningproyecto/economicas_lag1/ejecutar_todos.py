"""Regenera las métricas por modelo y la comparación de RMSE."""
import pandas as pd

from machinelearningproyecto.economicas_lag1.comun import BASE, GRUPOS, ejecutar


def main():
    resultados = pd.concat([ejecutar(grupo) for grupo in GRUPOS], ignore_index=True)
    resultados.to_csv(BASE / 'metricas.csv', index=False, float_format='%.9f')
    tabla = resultados.pivot(index=['objetivo', 'modelo', 'grupo', 'conjunto', 'n'],
                             columns='periodo', values='RMSE')
    tabla['diferencia'] = tabla['t-1'] - tabla['t']
    tabla.to_csv(BASE / 'comparacion_RMSE.csv', float_format='%.9f')


if __name__ == '__main__':
    main()
