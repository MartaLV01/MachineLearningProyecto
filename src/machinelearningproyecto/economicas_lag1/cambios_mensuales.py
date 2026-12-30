"""Exploración del cambio mensual en puntos porcentuales, sin usar el test."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from machinelearningproyecto.economicas_lag1.comun import (
    BASE, EURIBOR, GRUPOS, OBJETIVOS, evaluar, particiones, preparar_datos, temporal,
)

DIFERENCIAL = 'Euribor_menos_rendimiento'
CAMBIO = 'Cambio_anterior'
PAIS = 'País ISO'


def preparar_panel(fuente, datos, objetivo):
    train, val = particiones(datos, objetivo)
    panel = pd.concat([train, val], ignore_index=True)
    anterior = OBJETIVOS[objetivo]
    panel[DIFERENCIAL] = panel[EURIBOR + '_lag1'] - panel[anterior]

    # El cambio ya observado en t−1 requiere el rendimiento de t−2.
    previo = fuente[['Fecha', PAIS, objetivo]].copy()
    previo['mes'] = pd.to_datetime(previo.Fecha).dt.to_period('M') + 2
    panel['mes'] = panel.Fecha.dt.to_period('M')
    panel = panel.merge(previo[['mes', PAIS, objetivo]].rename(columns={objetivo: 'lag2'}),
                        on=['mes', PAIS], how='left', validate='one_to_one')
    panel[CAMBIO] = panel[anterior] - panel.lag2
    return panel, len(train)


def variantes():
    yield 'Persistencia', [], False
    for grupo, indicadores in GRUPOS.items():
        yield grupo, [c + '_lag1' for c in indicadores], True
    yield 'Cambio anterior', [CAMBIO], True
    yield 'Diferencial', [DIFERENCIAL], True
    yield 'Cambio y diferencial', [CAMBIO, DIFERENCIAL], True
    yield 'Diferencial sin constante', [DIFERENCIAL], False


def predecir(train, val, objetivo, columnas, constante):
    """Estimar el cambio y reconstruir el nivel en la escala original."""
    anterior = OBJETIVOS[objetivo]
    pred = val[anterior].copy()
    if not columnas:
        return pred, np.nan, 0
    ajuste = train.dropna(subset=columnas)
    modelo = LinearRegression(fit_intercept=constante)
    modelo.fit(ajuste[columnas], ajuste[objetivo] - ajuste[anterior])
    # Sin t−2 se mantiene persistencia para las variantes que lo necesitan.
    ok = val[columnas].notna().all(axis=1)
    if ok.any():
        pred.loc[ok] += modelo.predict(val.loc[ok, columnas])
    beta = modelo.coef_[0] if columnas == [DIFERENCIAL] else np.nan
    return pred, beta, int((~ok).sum())


def comparar(panel, corte, objetivo):
    anterior = OBJETIVOS[objetivo]
    _, folds = temporal.folds_temporales(panel.Fecha)
    resumen, detalle, paises = [], [], []
    for nombre, columnas, constante in variantes():
        claves = dict(objetivo=objetivo, modelo=nombre)
        errores, victorias = [], 0
        for i, (tr, va) in enumerate(folds, 1):
            bloque = panel.iloc[va]
            pred, beta, faltan = predecir(panel.iloc[tr], bloque, objetivo, columnas, constante)
            met = evaluar(bloque[objetivo], pred, bloque[anterior])
            errores.append(met['RMSE'])
            victorias += int(met['diferencia_persistencia'] < 0)
            detalle.append(dict(**claves, corte=i, inicio=bloque.Fecha.min(), fin=bloque.Fecha.max(),
                                beta_diferencial=beta, sin_historial=faltan, **met))

        train, val = panel.iloc[:corte], panel.iloc[corte:]
        pred, beta, faltan = predecir(train, val, objetivo, columnas, constante)
        met = evaluar(val[objetivo], pred, val[anterior])
        resumen.append(dict(**claves, RMSE_CV=np.mean(errores), cortes_mejores=victorias,
                            beta_diferencial=beta, sin_historial=faltan, **met))

        # Comparar con y sin cada país, manteniendo las fechas y la especificación.
        if columnas == [DIFERENCIAL]:
            for pais, propio in val.groupby(PAIS):
                resto = val[val[PAIS] != pais]
                reajuste, _, _ = predecir(train[train[PAIS] != pais], resto, objetivo,
                                          columnas, constante)
                individual = evaluar(propio[objetivo], pred.loc[propio.index], propio[anterior])
                sin = evaluar(resto[objetivo], reajuste, resto[anterior])
                paises.append(dict(**claves, pais=pais, RMSE_pais=individual['RMSE'],
                                   persistencia_pais=individual['RMSE_persistencia'],
                                   RMSE_sin_pais=sin['RMSE'],
                                   persistencia_sin_pais=sin['RMSE_persistencia']))
    return resumen, detalle, paises


def main():
    fuente = temporal.leer_csv('euribor_datos_variacion_1.csv')
    datos = preparar_datos(fuente)
    tablas = {'cambios_validacion': [], 'cambios_folds': [], 'cambios_paises': []}
    for objetivo in OBJETIVOS:
        panel, corte = preparar_panel(fuente, datos, objetivo)
        for filas, resultados in zip(tablas.values(), comparar(panel, corte, objetivo), strict=True):
            filas.extend(resultados)
    for nombre, filas in tablas.items():
        pd.DataFrame(filas).to_csv(BASE / f'{nombre}.csv', index=False, float_format='%.12g')
    print(pd.DataFrame(tablas['cambios_validacion']).round(6).to_string(index=False))


if __name__ == '__main__':
    main()
