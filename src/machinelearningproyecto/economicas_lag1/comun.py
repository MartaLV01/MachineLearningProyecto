"""Comparación emparejada de predictores económicos en t y t-1."""
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from machinelearningproyecto import particiones_temporales as temporal
from machinelearningproyecto.variacion_rendimiento_bce import COLUMNA

BASE = Path(__file__).resolve().parent
CUPON = 'Rendimiento cupon 0'
ANTERIOR = 'Rendimiento cupon 0 mes anterior'
BCE = 'Rendimiento BCE'
INFLACION, IPP, PARO, DEUDA, EURIBOR, IPI = temporal.features
GRUPOS = {
    '2Var': [DEUDA, EURIBOR],
    '4Var_Inflacion': [DEUDA, EURIBOR, INFLACION, IPP],
    '4Var_Produccion': [DEUDA, EURIBOR, PARO, IPI],
    '6Var': temporal.features,
}
# Profundidad, mínimo para dividir y (en Random Forest) número de árboles.
# Parámetros elegidos en los README de Model_Tree y RandomForest.
BOSQUES = {
    '2Var': (5, 30, 200), '4Var_Inflacion': (5, 2, 400),
    '4Var_Produccion': (10, 30, 200), '6Var': (15, 2, 200),
}
ARBOLES = {
    '2Var': (15, 30), '4Var_Inflacion': (15, 15),
    '4Var_Produccion': (5, 10), '6Var': (None, 2),
}


def añadir_retardos(df):
    """Empareja por país y mes natural antes de filtrar valores ausentes."""
    datos = df.copy()
    datos['Fecha'] = pd.to_datetime(datos['Fecha'], format='ISO8601')
    datos['País ISO'] = datos['País ISO'].astype('string').str.strip().replace('', pd.NA)
    datos['Mes'] = datos['Fecha'].dt.to_period('M')
    claves = ['País ISO', 'Mes']
    if datos[claves].isna().any().any() or datos.duplicated(claves).any():
        raise ValueError('Se requiere una clave válida y única por país y mes.')
    previos = datos[claves + GRUPOS['6Var']].copy()
    previos['Mes'] += 1
    return datos.join(previos.set_index(claves), on=claves, rsuffix='_lag1',
                      validate='one_to_one').drop(columns='Mes')


def modelos(grupo):
    profundidad, minimo, n = BOSQUES[grupo]
    bosque = RandomForestRegressor(n_estimators=n, max_depth=profundidad,
                                   min_samples_split=minimo, random_state=42)
    profundidad, minimo = ARBOLES[grupo]
    arbol = DecisionTreeRegressor(max_depth=profundidad, min_samples_split=minimo,
                                  random_state=42)
    return {
        CUPON: {'LinearRegression': LinearRegression(), 'RandomForest': bosque},
        BCE: {'Model_Tree': arbol},
        COLUMNA: {'LinearRegression': LinearRegression(),
                  'DecisionTree': DecisionTreeRegressor(random_state=42)},
    }


def comparar(grupo, objetivo, estimadores, datos):
    actuales = GRUPOS[grupo]
    anteriores = [c + '_lag1' for c in actuales]
    comunes = [ANTERIOR] if objetivo == CUPON else []
    columnas = actuales + anteriores + comunes
    # Una sola división para ambos ajustes. País y fecha nunca son predictores.
    xt, yt, xv, yv, xp, yp, _, _ = temporal.separar_dataframe(
        datos, columnas, objetivo, columnas + ['País ISO'])
    filas = []
    for nombre, modelo in estimadores.items():
        for periodo, variables in [('t', actuales), ('t-1', anteriores)]:
            x = variables + comunes
            modelo.fit(xt[x], yt)
            for conjunto, X, y in [('train', xt, yt), ('validacion', xv, yv), ('test', xp, yp)]:
                pred = modelo.predict(X[x])
                filas.append(dict(objetivo=objetivo, modelo=nombre, grupo=grupo,
                                  conjunto=conjunto, periodo=periodo, n=len(y),
                                  RMSE=root_mean_squared_error(y, pred),
                                  MAE=mean_absolute_error(y, pred), R2=r2_score(y, pred)))
    return pd.DataFrame(filas)


def ejecutar(grupo, objetivo=None, familia=None):
    datos = añadir_retardos(temporal.leer_csv('euribor_datos_variacion_1.csv'))
    datos[BCE] = datos[CUPON]  # Misma serie en euribor_datos_variacion.csv.
    tablas = []
    for target, estimadores in modelos(grupo).items():
        if objetivo and objetivo != target:
            continue
        if target != CUPON:
            estimadores.update(Ridge=make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
                               ArbolPodado=DecisionTreeRegressor(ccp_alpha=0.01, random_state=42))
        if familia:
            estimadores = {familia: estimadores[familia]}
        tablas.append(comparar(grupo, target, estimadores, datos))
    resultado = pd.concat(tablas, ignore_index=True)
    print(resultado.round(6).to_string(index=False))
    return resultado
