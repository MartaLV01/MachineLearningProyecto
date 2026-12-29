"""Diagnóstico descriptivo de Ridge con inflación en validación. No cambia la selección."""
import pandas as pd

from machinelearningproyecto.economicas_lag1.comun import (
    BASE, OBJETIVOS, crear_ridge, particiones, predictores, preparar_datos, temporal,
)

GRUPO = '4Var_Inflacion'


def main():
    datos = preparar_datos(temporal.leer_csv('euribor_datos_variacion_1.csv'))
    metricas = pd.read_csv(BASE / 'metricas.csv')
    paises, coeficientes = [], []
    for objetivo, anterior in OBJETIVOS.items():
        train, val = particiones(datos, objetivo)
        seleccionado = metricas[(metricas.objetivo == objetivo) & (metricas.modelo == 'Ridge')
                                & (metricas.grupo == GRUPO)].iloc[0]
        columnas = predictores(GRUPO, anterior)
        modelo = crear_ridge(seleccionado.alpha)
        modelo.fit(train[columnas], train[objetivo])
        pred = modelo.predict(val[columnas])
        for variable, coef in zip(columnas, modelo.named_steps['ridge'].coef_, strict=True):
            coeficientes.append(dict(objetivo=objetivo, variable=variable, coeficiente_por_desviacion=coef))
        errores = pd.DataFrame({'pais': val['País ISO'], 'ridge': (val[objetivo]-pred)**2,
                                'persistencia': (val[objetivo]-val[anterior])**2})
        # Se omite cada país solo al medir el error, sin volver a entrenar.
        for pais, bloque in errores.groupby('pais'):
            resto = errores[errores.pais != pais]
            paises.append(dict(objetivo=objetivo, pais=pais, n=len(bloque),
                               cuota_error_persistencia=bloque.persistencia.sum()/errores.persistencia.sum(),
                               RMSE_Ridge_sin_pais=resto.ridge.mean()**0.5,
                               RMSE_persistencia_sin_pais=resto.persistencia.mean()**0.5))
    for nombre, filas in [('sensibilidad_pais', paises), ('coeficientes_ridge', coeficientes)]:
        pd.DataFrame(filas).to_csv(BASE / f'{nombre}.csv', index=False, float_format='%.12g')


if __name__ == '__main__':
    main()
