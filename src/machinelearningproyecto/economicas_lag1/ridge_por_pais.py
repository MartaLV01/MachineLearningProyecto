"""Sensibilidad del Ridge con inflación de cupón cero, sin cambiar el alpha elegido."""
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import root_mean_squared_error as rmse

from machinelearningproyecto.economicas_lag1.comun import (
    ANTERIOR, BASE, CUPON, crear_ridge, evaluar, particiones, predictores, preparar_datos, temporal,
)

GRUPO = '4Var_Inflacion'
PAIS = 'País ISO'


def analizar(train, val, alpha):
    """Reajusta también el escalado cada vez que se excluye un país."""
    columnas = predictores(GRUPO, ANTERIOR)
    y = val[CUPON]
    persistencia = val[ANTERIOR]

    def predecir(muestra):
        modelo = crear_ridge(alpha)
        modelo.fit(muestra[columnas], muestra[CUPON])
        return pd.Series(modelo.predict(val[columnas]), index=val.index)

    completo = predecir(train)
    base = rmse(y, completo)
    referencia = rmse(y, persistencia)
    filas = []
    for pais in sorted(val[PAIS].unique()):
        propio = val[PAIS].eq(pais)
        resto = ~propio
        reducido = train.loc[train[PAIS] != pais]
        sin_pais = predecir(reducido)

        # Mismas filas del resto: separar el efecto de quitar observaciones
        # al evaluar del efecto de volver a estimar los coeficientes.
        fijo = rmse(y[resto], completo[resto])
        reajustado = rmse(y[resto], sin_pais[resto])
        anterior = rmse(y[resto], persistencia[resto])
        filas.append(dict(
            pais=pais, alpha=alpha, n_train_resto=len(reducido),
            n_val_resto=int(resto.sum()), n_val_pais=int(propio.sum()),
            RMSE_global=base, RMSE_persistencia_global=referencia,
            RMSE_resto_modelo_completo=fijo, RMSE_resto_reentrenado=reajustado,
            RMSE_resto_persistencia=anterior,
            cambio_por_exclusion=fijo-base, cambio_por_reentrenar=reajustado-fijo,
            diferencia_persistencia_resto=reajustado-anterior,
            # ¿Cómo funciona el modelo en un país ausente del entrenamiento?
            RMSE_pais_modelo_completo=rmse(y[propio], completo[propio]),
            RMSE_pais_excluido_del_ajuste=rmse(y[propio], sin_pais[propio]),
            RMSE_pais_persistencia=rmse(y[propio], persistencia[propio]),
        ))
    return pd.DataFrame(filas).sort_values('cambio_por_exclusion', key=abs, ascending=False)


def detalle_sin_dinamarca(train, val, alpha):
    """Betas en unidades originales. Los valores p corresponden solo a OLS."""
    t = train.loc[train[PAIS] != 'DK']
    v = val.loc[val[PAIS] != 'DK']
    columnas = predictores(GRUPO, ANTERIOR)
    modelo = crear_ridge(alpha).fit(t[columnas], t[CUPON])
    escala = modelo.named_steps['standardscaler']
    ridge = modelo.named_steps['ridge']
    beta = ridge.coef_ / escala.scale_
    constante = ridge.intercept_ - escala.mean_ @ beta

    ols = sm.OLS(t[CUPON], sm.add_constant(t[columnas])).fit()
    agrupado = ols.get_robustcov_results(
        cov_type='cluster', groups=t[PAIS].astype('category').cat.codes, use_t=True)
    coef = pd.DataFrame({
        'variable': ['Constante', *columnas],
        'beta_Ridge': [constante, *beta],
        'beta_OLS': ols.params.to_numpy(),
        'p_OLS_clasico': ols.pvalues.to_numpy(),
        'p_OLS_agrupado_por_pais': agrupado.pvalues,
    })
    predicciones = {
        'Ridge': modelo.predict(v[columnas]),
        'Persistencia': v[ANTERIOR],
        'OLS': ols.predict(sm.add_constant(v[columnas])),
    }
    metricas = pd.DataFrame([
        dict(modelo=nombre, n_train=len(t), **evaluar(v[CUPON], pred, v[ANTERIOR]))
        for nombre, pred in predicciones.items()
    ])
    return coef, metricas


def main():
    datos = preparar_datos(temporal.leer_csv('euribor_datos_variacion_1.csv'))
    train, val = particiones(datos, CUPON)
    metricas = pd.read_csv(BASE / 'metricas.csv')
    elegido = metricas.query("objetivo == @CUPON and modelo == 'Ridge' and grupo == @GRUPO")
    tabla = analizar(train, val, elegido.alpha.item())
    coef, resumen = detalle_sin_dinamarca(train, val, elegido.alpha.item())
    coef.to_csv(BASE / 'betas_sin_dinamarca.csv', index=False)
    resumen.to_csv(BASE / 'metricas_sin_dinamarca.csv', index=False)
    tabla.to_csv(BASE / 'ridge_por_pais.csv', index=False, float_format='%.12g')
    print(tabla[['pais', 'RMSE_resto_modelo_completo', 'RMSE_resto_reentrenado',
                 'RMSE_resto_persistencia', 'diferencia_persistencia_resto']].round(6).to_string(index=False))


if __name__ == '__main__':
    main()
