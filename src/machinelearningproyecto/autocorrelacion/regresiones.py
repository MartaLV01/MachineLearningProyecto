"""Comparación de indicadores solos, indicadores con rendimiento anterior y persistencia."""
import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
from statsmodels.stats.stattools import durbin_watson

from machinelearningproyecto.economicas_lag1.comun import (
    GRUPOS, OBJETIVOS, particiones, predictores, preparar_datos, temporal,
)


def modelo_base(modelo, objetivo):
    """OLS con indicadores de t−1 sobre la misma muestra que el modelo ampliado."""
    fuente = temporal.leer_csv('euribor_datos_variacion_1.csv')
    train, val = particiones(preparar_datos(fuente), objetivo)
    indicadores = predictores(modelo, OBJETIVOS[objetivo])[:-1]
    columnas = ['Fecha', 'País ISO', objetivo, *indicadores, OBJETIVOS[objetivo]]
    datos = pd.concat([train[columnas].assign(conjunto='train'),
                       val[columnas].assign(conjunto='validacion')], ignore_index=True)
    datos['Mes'] = datos.Fecha.dt.to_period('M')
    datos['mes'] = datos.Mes.astype('int64')
    ajuste = OLS(train[objetivo], add_constant(train[indicadores], has_constant='add')).fit()
    datos['prediccion_original'] = ajuste.predict(add_constant(datos[indicadores], has_constant='add'))
    return datos


def evaluar(filas, columna, objetivo):
    y = filas[objetivo].to_numpy()
    e = y - filas[columna].to_numpy()
    sst = np.sum((y-y.mean())**2)
    return dict(n=len(filas), R2=float(1-np.sum(e**2)/sst) if sst > 0 else np.nan,
                RMSE=float(np.sqrt(np.mean(e**2))), MAE=float(np.mean(np.abs(e))))


def ejecutar(modelo, objetivo, carpeta):
    carpeta.mkdir(exist_ok=True)
    datos = modelo_base(modelo, objetivo)
    variables = predictores(modelo, OBJETIVOS[objetivo])
    anterior = OBJETIVOS[objetivo]
    train = datos.loc[datos.conjunto == 'train']
    if train.empty:
        raise ValueError('No hay entrenamiento disponible.')
    ajuste = OLS(train[objetivo], add_constant(train[variables], has_constant='add'), missing='raise').fit()
    datos['prediccion_lag1'] = ajuste.predict(add_constant(datos[variables], has_constant='add'))
    # Referencia de persistencia: predecir directamente el bono del mes anterior.
    datos['prediccion_persistencia'] = datos[anterior]
    datos['error_lag1'] = datos[objetivo] - datos.prediccion_lag1
    ic = ajuste.conf_int()
    coef = pd.DataFrame({'b': ajuste.params, 'error_estandar': ajuste.bse,
        't': ajuste.tvalues, 'p_valor': ajuste.pvalues,
        'IC95_inferior': ic.iloc[:, 0], 'IC95_superior': ic.iloc[:, 1],
        'significativo_5pct': ajuste.pvalues < .05})
    coef.index.name = 'variable'
    coef.to_csv(carpeta / f'{modelo}_coeficientes.csv')
    entrenamiento = pd.Series({'n': int(ajuste.nobs), 'R2': ajuste.rsquared,
        'R2_ajustado': ajuste.rsquared_adj, 'F': ajuste.fvalue,
        'p_valor_F': ajuste.f_pvalue, 'RMSE': np.sqrt(np.mean(ajuste.resid**2)),
        'MAE': np.mean(np.abs(ajuste.resid)), 'AIC': ajuste.aic, 'BIC': ajuste.bic})
    entrenamiento.rename_axis('metrica').to_csv(carpeta / f'{modelo}_ajuste_train.csv', header=['valor'])
    metricas, particiones, paises, dw = [], [], [], []
    for conjunto in ('validacion',):
        bloque = datos.loc[datos.conjunto == conjunto]
        particiones.append(dict(conjunto=conjunto, n=len(bloque),
                                inicio=bloque.Fecha.min(), fin=bloque.Fecha.max()))
        for variante in ('original', 'lag1', 'persistencia'):
            metricas.append(dict(modelo=modelo, conjunto=conjunto, variante=variante,
                **evaluar(bloque, f'prediccion_{variante}', objetivo)))
        for pais, grupo in bloque.groupby('País ISO'):
            for variante in ('original', 'lag1', 'persistencia'):
                paises.append(dict(modelo=modelo, pais=pais, conjunto=conjunto, variante=variante,
                    **evaluar(grupo, f'prediccion_{variante}', objetivo)))
            grupo = grupo.sort_values('mes')
            for tramo, serie in grupo.groupby(grupo.mes.diff().ne(1).cumsum()):
                if len(serie) >= 2:
                    dw.append(dict(pais=pais, conjunto=conjunto, tramo=tramo, n=len(serie),
                        inicio=serie.Fecha.min(), fin=serie.Fecha.max(),
                        DW_original=durbin_watson(serie[objetivo]-serie.prediccion_original),
                        DW_lag1=durbin_watson(serie.error_lag1)))
    pd.DataFrame(particiones).to_csv(carpeta / f'{modelo}_particiones.csv', index=False)
    pd.DataFrame(metricas).to_csv(carpeta / f'{modelo}_metricas.csv', index=False)
    pd.DataFrame(paises).to_csv(carpeta / f'{modelo}_metricas_por_pais.csv', index=False)
    pd.DataFrame(dw).to_csv(carpeta / f'{modelo}_durbin_watson.csv', index=False)
    datos.to_csv(carpeta / f'{modelo}_predicciones.csv', index=False)
    print(f'\n{modelo}: {len(variables)} predictores más constante')
    print(pd.DataFrame(metricas).round(4).to_string(index=False))
    return pd.DataFrame(metricas), coef.loc[anterior, 'b']


def ejecutar_todos(objetivo, carpeta):
    tablas, coeficientes = [], {}
    for modelo in GRUPOS:
        tabla, coeficientes[modelo] = ejecutar(modelo, objetivo, carpeta)
        tablas.append(tabla)
    resumen = pd.concat(tablas, ignore_index=True)
    resumen.to_csv(carpeta / 'comparacion_general.csv', index=False)
    lineas = [f'# {objetivo}', '',
        'Los indicadores económicos corresponden al mes anterior. Original usa solo esos indicadores. '
        'Lag1 añade el rendimiento anterior del mismo país. Persistencia repite ese rendimiento.', '',
        '## RMSE de validación', '',
        '| Grupo | Original | Lag1 | Persistencia | Coeficiente del rendimiento anterior |',
        '|---|---:|---:|---:|---:|']
    for modelo, coef in coeficientes.items():
        rmse = resumen.loc[resumen.modelo == modelo].set_index('variante').RMSE
        lineas.append(f'| {modelo} | {rmse.original:.4f} | {rmse.lag1:.4f} | {rmse.persistencia:.4f} | {coef:.4f} |')
    (carpeta / 'README.md').write_text('\n'.join(lineas) + '\n', encoding='utf-8')
