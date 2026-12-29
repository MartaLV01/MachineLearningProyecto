"""Indicadores de t−1 para explicar el rendimiento de t."""
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from machinelearningproyecto import particiones_temporales as temporal
from machinelearningproyecto.economicas_lag1.busqueda_bosque import optimizar_bosque
from machinelearningproyecto.economicas_lag1.modelos_regularizados.busqueda_ridge import crear_ridge, optimizar_ridge

BASE = Path(__file__).resolve().parent
CUPON = 'Rendimiento cupon 0'
BONO = 'Bono soberano 10 años (% anual)'
ANTERIOR = 'Rendimiento cupon 0 mes anterior'
OBJETIVOS = {CUPON: ANTERIOR, BONO: 'Bono soberano 10 años mes anterior'}
INFLACION, IPP, PARO, DEUDA, EURIBOR, IPI = temporal.features
GRUPOS = {
    '2Var': [DEUDA, EURIBOR],
    '4Var_Inflacion': [DEUDA, EURIBOR, INFLACION, IPP],
    '4Var_Produccion': [DEUDA, EURIBOR, PARO, IPI],
    '6Var': temporal.features,
}


def añadir_retardos(df):
    """Calcula cada retardo por país y mes natural, antes de filtrar ausencias."""
    datos = df.copy()
    datos['Fecha'] = pd.to_datetime(datos['Fecha'], format='ISO8601')
    datos['País ISO'] = datos['País ISO'].astype('string').str.strip().replace('', pd.NA)
    datos['Mes'] = datos['Fecha'].dt.to_period('M')
    claves = ['País ISO', 'Mes']
    if datos[claves].isna().any().any() or datos.duplicated(claves).any():
        raise ValueError('Se requiere una clave válida y única por país y mes.')
    nombres = {c: c + '_lag1' for c in GRUPOS['6Var']}
    nombres.update({c: lag for c, lag in OBJETIVOS.items() if c in datos})
    previos = datos[claves + list(nombres)].rename(columns=nombres)
    # Mover la clave de enero a febrero permite usar enero para predecir febrero.
    # Si falta enero, no se usa diciembre como sustituto.
    previos['Mes'] += 1
    # Recalcular también el retardo del cupón que ya viene en el CSV.
    datos = datos.drop(columns=list(nombres.values()), errors='ignore')
    return datos.join(previos.set_index(claves), on=claves,
                      validate='one_to_one').drop(columns='Mes')


def preparar_datos(df):
    """Usar una sola división de referencia para todos los grupos y objetivos."""
    datos = df.copy()
    datos['Fecha'] = pd.to_datetime(datos['Fecha'], format='ISO8601')
    # La misma muestra y función que usan los modelos originales de seis variables.
    columnas = GRUPOS['6Var'] + [ANTERIOR]
    train, val, _ = temporal.dividir_datos(datos, columnas, CUPON, columnas + ['País ISO'])

    # Incluir el historial previo al primer mes elegible para calcular sus retardos.
    # El test reservado por dividir_datos queda fuera de esta preparación.
    disponibles = añadir_retardos(datos.loc[datos.Fecha <= val.Fecha.max()])
    claves = ['Fecha', 'País ISO']
    bloques = []
    for bloque in (train, val):
        seleccion = bloque[claves].merge(disponibles, on=claves, how='left', validate='one_to_one')
        bloques.append(seleccion)
    return tuple(bloques)


def particiones(datos, objetivo):
    """Filtrar ausencias de entrenamiento sin cambiar los cortes temporales."""
    train, val = datos
    # Todos los grupos usan las mismas filas, aunque necesiten menos indicadores.
    requeridas = [objetivo] + predictores('6Var', OBJETIVOS[objetivo])
    if val[requeridas].isna().any().any():
        raise ValueError(f'Faltan datos de {objetivo} en la validación común.')
    return train.dropna(subset=requeridas), val


def predictores(grupo, anterior):
    """Cada serie usa su propio rendimiento anterior y los indicadores de t−1."""
    indicadores = [] if grupo == 'Solo_rendimiento_anterior' else GRUPOS[grupo]
    return [c + '_lag1' for c in indicadores] + [anterior]


def configuraciones(grupos, anterior, familia):
    """Crear un estimador nuevo para cada combinación de modelo y predictores."""
    # El control sin indicadores permite medir cuánto añade la información económica.
    for grupo in ['Solo_rendimiento_anterior', *grupos]:
        columnas = predictores(grupo, anterior)
        if familia in (None, 'LinearRegression'):
            yield 'LinearRegression', grupo, columnas, LinearRegression()
        if familia in (None, 'Ridge'):
            yield 'Ridge', grupo, columnas, crear_ridge()
        if grupo != 'Solo_rendimiento_anterior' and familia in (None, 'RandomForest'):
            yield 'RandomForest', grupo, columnas, RandomForestRegressor(random_state=42, n_jobs=1)


def ajustar(nombre, modelo, columnas, objetivo, train, val, folds):
    """Devolver el modelo ajustado y, si hay búsqueda, la tabla de candidatos."""
    X, y = train[columnas], train[objetivo]
    if nombre == 'Ridge':
        # Solo el RMSE de validación decide la penalización.
        ajuste, tabla = optimizar_ridge(modelo, X, y, val[columnas], val[objetivo])
        return ajuste, tabla.assign(conjunto='validacion', periodo='t-1', n=len(val))
    if nombre == 'RandomForest':
        # El bosque elige sus parámetros con los bloques internos de entrenamiento.
        return optimizar_bosque(modelo, X, y, folds)
    return modelo.fit(X, y), None


def evaluar(y, pred, previo):
    """Una diferencia negativa indica que el modelo mejora la persistencia."""
    rmse = root_mean_squared_error(y, pred)
    referencia = root_mean_squared_error(y, previo)
    return dict(n=len(y), RMSE=rmse, MAE=mean_absolute_error(y, pred),
                R2=r2_score(y, pred) if len(y) > 1 else float('nan'),
                RMSE_persistencia=referencia, diferencia_persistencia=rmse - referencia)


def comparar(datos, objetivo, grupos=GRUPOS, familia=None, busquedas=None):
    train, val = particiones(datos, objetivo)
    anterior = OBJETIVOS[objetivo]
    filas, paises = [], []
    folds = None
    if familia in (None, 'RandomForest'):
        _, folds = temporal.folds_temporales(train['Fecha'])

    for nombre, grupo, columnas, modelo in configuraciones(grupos, anterior, familia):
        modelo, historial = ajustar(nombre, modelo, columnas, objetivo, train, val, folds)
        if busquedas is not None and historial is not None:
            busquedas.setdefault(nombre, []).append(historial.assign(objetivo=objetivo, grupo=grupo))

        claves = dict(objetivo=objetivo, modelo=nombre, grupo=grupo,
                      conjunto='validacion', periodo='t-1')
        if nombre == 'Ridge':
            claves['alpha'] = modelo.named_steps['ridge'].alpha

        # Se predice una vez para todos los países. El índice identifica cada fila.
        pred = pd.Series(modelo.predict(val[columnas]), index=val.index)
        filas.append({**claves, **evaluar(val[objetivo], pred, val[anterior])})
        for pais, sub in val.groupby('País ISO'):
            medidas = evaluar(sub[objetivo], pred.loc[sub.index], sub[anterior])
            paises.append({**claves, 'pais': pais, **medidas})
    return pd.DataFrame(filas), pd.DataFrame(paises)


def ejecutar(grupo=None, objetivo=None, familia=None, *, busquedas=None):
    """Ejecuta un grupo desde los scripts individuales o todos los grupos."""
    datos = preparar_datos(temporal.leer_csv('euribor_datos_variacion_1.csv'))
    grupos = [grupo] if grupo else GRUPOS
    objetivos = [objetivo] if objetivo else OBJETIVOS
    tablas, paises = [], []
    for target in objetivos:
        tabla, detalle = comparar(datos, target, grupos, familia, busquedas)
        tablas.append(tabla)
        paises.append(detalle)
    resultado = pd.concat(tablas, ignore_index=True)
    print(resultado.round(6).to_string(index=False))
    return resultado, pd.concat(paises, ignore_index=True)
