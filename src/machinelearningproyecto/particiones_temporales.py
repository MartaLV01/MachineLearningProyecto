"""Ejecutar después de cargar el Excel en df y antes de las regresiones.

Requiere: pandas y numpy.
Reserva el test desde enero de 2025. Los cinco bloques internos usan solo entrenamiento.
Configura features y target para que coincidan con tu regresión.
"""
import numpy as np
import pandas as pd
from pathlib import Path

from machinelearningproyecto.variacion_rendimiento_bce import COLUMNA, añadir_variacion

# TODO 1: organizarlo en funciones
# TODO 2: que cada una de las files que haga un modelo importe estas funciones

def leer_excel(nombre_archivo):
    # Leer el archivo especificando la hoja correcta: 'Regresion'
    #df = pd.read_excel(Path(__file__).resolve().parents[2] / 'data' / 'euribor_datos.xlsx', sheet_name='Regresion', header=5)
    df = pd.read_excel(Path(__file__).resolve().parents[2] / 'data' / nombre_archivo, sheet_name='Regresion', header=5)
    return df
    #df.head(10)
    #print(df.head(5))

def leer_csv(nombre_archivo):
    # Leer el archivo especificando la hoja correcta: 'Regresion'
    #df = pd.read_excel(Path(__file__).resolve().parents[2] / 'data' / 'euribor_datos_variacion_1.csv', sheet_name='Regresion', header=5)
    df = pd.read_csv(Path(__file__).resolve().parents[2] / 'data' / nombre_archivo)
    return df
    #df.head(10)
    #print(df.head(5))

"""
No harua falta ya que esas varibales no se meten en la division de los datos
#copiamos el daframe en uno sobre el que trabajaremos
df_model = df.copy()
drop_columns = ["Estado bonos", "Estado IPC", "Estado IPP Eurostat", "Estado deuda BCE"]
df_model = df_model.drop(columns=drop_columns, errors="ignore")
"""


features = [
    'Inflación HICP interanual (%)',
    'IPP país (2021=100)',
    'Desempleo país (%)',
    'Títulos públicos (% PIB, mensual)',
    'Euríbor 12M (% anual)',
    'IPI variación interanual (%)',
]
target = 'Rendimiento BCE'  # O: 'Bono soberano 10 años (% anual)'
variables_pais = features + ['País ISO']

# En modelos_variacopn_bce no se deculven 
def separacion_variables_entrenamiento(nombre_archivo, features, target, variables_pais, *, devolver_folds=False):
    extension_archivo = Path(nombre_archivo).suffix.lower()
    if extension_archivo == ".xlsx":
        df = leer_excel(nombre_archivo) # esto se usa para el archivo de aturocorrelacion/
    elif extension_archivo == ".csv":
        df = leer_csv(nombre_archivo) # esto es para los archivos de las otras carpetas
    else:
        raise ValueError(f"Formato de archivo no soportado: {extension_archivo}")
    
    if target == COLUMNA:
        df = añadir_variacion(df)
    return separar_dataframe(df, features, target, variables_pais, devolver_folds=devolver_folds)


def dividir_datos(df, features, target, variables_pais):
    """Conserva las claves de país y fecha para evaluar las mismas filas por país."""
    # 1. Preparación: conservar juntos todos los países del mismo mes.
    datos = df[['Fecha'] + variables_pais + [target]].copy()
    datos['Fecha'] = pd.to_datetime(datos['Fecha'], dayfirst=True, errors='coerce')
    datos['País ISO'] = datos['País ISO'].astype('string').str.strip().replace('', pd.NA)
    for columna in features + [target]:
        datos[columna] = pd.to_numeric(datos[columna], errors='coerce')
    datos[features + [target]] = datos[features + [target]].replace([np.inf, -np.inf], np.nan)
    datos = datos.dropna(subset=['Fecha'] + variables_pais + [target])
    datos = datos.sort_values(['Fecha', 'País ISO'], kind='stable').reset_index(drop=True)
    datos['Mes'] = datos['Fecha'].dt.to_period('M')

    # 2. Test original: desde enero de 2025, sin solapamiento.
    train_val = datos.loc[datos['Fecha'] < '2025-01-01'].copy().reset_index(drop=True)
    test = datos.loc[datos['Fecha'] >= '2025-01-01'].copy()

    # 3. División train / validación temporal original.
    # El objetivo es aproximadamente el 20 % de FILAS DE TODA LA MUESTRA,
    # como en la última celda del notebook, respetando meses completos.
    conteo = train_val.groupby('Mes', sort=True).size()
    if len(conteo) < 5:
        raise ValueError('Se necesitan al menos cinco meses anteriores al test.')
    objetivo_val = round(len(datos) * 0.20)
    acumulado_inverso = conteo.iloc[::-1].cumsum().iloc[::-1]
    candidatos_val = acumulado_inverso[acumulado_inverso < len(train_val)]
    mes_corte = (candidatos_val - objetivo_val).abs().idxmin()

    train = train_val.loc[train_val['Mes'] < mes_corte].copy()
    val = train_val.loc[train_val['Mes'] >= mes_corte].copy()
    assert train['Fecha'].max() < val['Fecha'].min()
    if not test.empty:
        assert val['Fecha'].max() < test['Fecha'].min()

    return train, val, test


def folds_temporales(fechas):
    """Cinco bloques de meses completos y cuatro evaluaciones con ventana expansiva."""
    meses = fechas.dt.to_period('M')
    conteo = meses.value_counts().sort_index()
    if meses.isna().any() or len(conteo) < 5:
        raise ValueError('Se requieren fechas válidas y al menos cinco meses distintos.')
    n_splits = 5
    acumulado = conteo.cumsum().to_numpy()
    cortes = []
    anterior = 0
    for k in range(1, n_splits):
        candidatos = np.arange(anterior + 1, len(conteo) - (n_splits - k) + 1)
        errores = np.abs(acumulado[candidatos - 1] - k * len(meses) / n_splits)
        corte = int(candidatos[np.argmin(errores)])
        cortes.append(corte)
        anterior = corte

    bloques = np.split(conteo.index.to_numpy(), cortes)
    mapa_folds = {
        mes: numero
        for numero, meses in enumerate(bloques, start=1)
        for mes in meses
    }
    numeros = meses.map(mapa_folds)

    # Índices POSICIONALES para usar con iloc o cv=folds en scikit-learn.
    folds = []
    for numero in range(2, n_splits + 1):
        entrenamiento = numeros.lt(numero).to_numpy()
        validacion = numeros.eq(numero).to_numpy()
        folds.append((np.flatnonzero(entrenamiento), np.flatnonzero(validacion)))

    return numeros, folds


def separar_dataframe(df, features, target, variables_pais, *, devolver_folds=False):
    """Aplica las mismas particiones a datos ya preparados en memoria."""
    train, val, test = dividir_datos(df, features, target, variables_pais)
    # Para las regresiones numéricas; País ISO no se introduce sin codificar.
    X_train, y_train = train[features], train[target]
    X_val, y_val = val[features], val[target]
    X_test, y_test = test[features], test[target]
    # Si tu modelo codifica País ISO, usa train/val/test[variables_pais].

    # 4. La validación externa nunca participa en la búsqueda de hiperparámetros.
    train['Fold'], folds = folds_temporales(train['Fecha'])
    X_cv, y_cv = X_train, y_train

    # 5. Mostrar claramente las divisiones, sin guardar archivos ni ajustar modelos.
    resumen_division = pd.DataFrame([
        {'Conjunto': nombre, 'Filas': len(d), 'Inicio': d['Fecha'].min(),
        'Fin': d['Fecha'].max()}
        for nombre, d in [('Train', train), ('Validación', val), ('Test', test)]
    ])
    resumen_folds = train.groupby('Fold').agg(
        Inicio=('Fecha', 'min'), Fin=('Fecha', 'max'),
        Filas=('Fecha', 'size'), Meses=('Mes', 'nunique'),
    )
    print('\nDIVISIÓN TEMPORAL TRAIN / VALIDACIÓN / TEST')
    print(resumen_division.to_string(index=False))
    print('\nCINCO BLOQUES INTERNOS DE ENTRENAMIENTO')
    print(resumen_folds.to_string())


    resultado = (X_train, y_train, X_val, y_val, X_test, y_test, X_cv, y_cv)
    return (*resultado, folds) if devolver_folds else resultado
