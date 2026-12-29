import unittest
from unittest.mock import patch

import pandas as pd

from machinelearningproyecto.economicas_lag1.comun import (
    ANTERIOR, BASE, BONO, CUPON, GRUPOS, OBJETIVOS, añadir_retardos,
    configuraciones, particiones, preparar_datos, temporal,
)


class RetardosTest(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            'País ISO': ['ES', 'FR', 'ES', 'ES', 'FR'],
            'Fecha': ['2024-01-31', '2023-12-31', '2023-12-31', '2024-03-31', '2024-01-31'],
            CUPON: range(5), ANTERIOR: [2, None, None, None, 1],
            **{c: range(i, i + 5) for i, c in enumerate(GRUPOS['6Var'])},
        })

    def test_pais_cambio_de_año_y_huecos(self):
        datos = añadir_retardos(self.df)
        for c in GRUPOS['6Var']:
            lag = datos[c + '_lag1']
            self.assertEqual(lag[0], self.df[c][2])
            self.assertEqual(lag[4], self.df[c][1])
            self.assertTrue(lag.iloc[[1, 2, 3]].isna().all())
        for c in (CUPON, ANTERIOR):
            pd.testing.assert_series_equal(datos[c], self.df[c])

    def test_rendimiento_propio_de_cada_serie(self):
        self.df[BONO] = [10., 11., 12., 13., 14.]
        self.df[ANTERIOR] = -999
        datos = añadir_retardos(self.df)
        self.assertEqual(datos.loc[0, OBJETIVOS[BONO]], 12)
        self.assertEqual(datos.loc[0, ANTERIOR], 2)
        self.assertTrue(pd.isna(datos.loc[3, OBJETIVOS[BONO]]))
        self.assertTrue(pd.isna(datos.loc[3, ANTERIOR]))

    def test_duplicado(self):
        with self.assertRaises(ValueError):
            añadir_retardos(pd.concat([self.df, self.df.iloc[:1]]))


class MetricasTest(unittest.TestCase):
    def test_particiones_comunes(self):
        df = temporal.leer_csv('euribor_datos_variacion_1.csv')
        df['Fecha'] = pd.to_datetime(df.Fecha, format='ISO8601')
        datos = preparar_datos(df)
        claves = ['Fecha', 'País ISO']
        referencia = GRUPOS['6Var'] + [ANTERIOR]
        train_ref, val_ref, reservado = temporal.dividir_datos(
            df, referencia, CUPON, referencia + ['País ISO'])
        for grupo, indicadores in GRUPOS.items():
            with self.subTest(grupo=grupo):
                variables = indicadores + [ANTERIOR]
                _, val, test = temporal.dividir_datos(df, variables, CUPON, variables + ['País ISO'])
                pd.testing.assert_frame_equal(val[claves], val_ref[claves])
                pd.testing.assert_frame_equal(test[claves], reservado[claves])
        pd.testing.assert_frame_equal(datos[0][claves], train_ref[claves])
        for objetivo in OBJETIVOS:
            train, val = particiones(datos, objetivo)
            pd.testing.assert_frame_equal(val[claves], val_ref[claves].reset_index(drop=True))
            self.assertLess(train.Fecha.max(), val.Fecha.min())
            self.assertLess(val.Fecha.max(), reservado.Fecha.min())
            self.assertEqual(len(val), 433)

    def test_corte_dinamico_y_exclusion_del_test(self):
        # El ejemplo usa otros años para detectar fechas duplicadas en el análisis.
        fechas = pd.date_range('2022-01-31', periods=40, freq='ME')
        df = pd.DataFrame({'Fecha': fechas, 'País ISO': 'ES', CUPON: range(len(fechas)),
                           **{c: 1.0 for c in GRUPOS['6Var']}})
        df[ANTERIOR] = df[CUPON].shift()
        columnas = GRUPOS['6Var'] + [ANTERIOR]
        _, esperado, reservado = temporal.dividir_datos(df, columnas, CUPON, columnas + ['País ISO'])
        _, val = preparar_datos(df)
        self.assertEqual(list(val.Fecha), list(esperado.Fecha))
        self.assertTrue(set(reservado.Fecha).isdisjoint(val.Fecha))
        self.assertEqual(val.iloc[0][ANTERIOR], val.iloc[0][CUPON] - 1)

    def test_solo_predictores_del_mes_anterior(self):
        for anterior in OBJETIVOS.values():
            ajustes = list(configuraciones(GRUPOS, anterior, None))
            self.assertEqual(len(ajustes), 2 + 3 * len(GRUPOS))
            for nombre, grupo, columnas, modelo in ajustes:
                indicadores = [] if grupo == 'Solo_rendimiento_anterior' else GRUPOS[grupo]
                self.assertEqual(columnas, [c + '_lag1' for c in indicadores] + [anterior])
                if nombre == 'Ridge':
                    self.assertEqual(list(modelo.named_steps), ['standardscaler', 'ridge'])
                    self.assertEqual(modelo.named_steps['ridge'].alpha, 1.0)
                    self.assertFalse(hasattr(modelo.named_steps['standardscaler'], 'mean_'))

    def test_folds_bosque_solo_en_entrenamiento(self):
        datos = preparar_datos(temporal.leer_csv('euribor_datos_variacion_1.csv'))
        for objetivo in OBJETIVOS:
            train, val = particiones(datos, objetivo)
            bloques, folds = temporal.folds_temporales(train.Fecha)
            self.assertEqual(len(folds), 4)
            self.assertEqual(bloques.groupby(train.Fecha.dt.to_period('M')).nunique().max(), 1)
            for i, (ajuste, interno) in enumerate(folds, start=2):
                self.assertEqual(set(bloques.iloc[ajuste]), set(range(1, i)))
                self.assertEqual(set(bloques.iloc[interno]), {i})
                self.assertLess(train.iloc[ajuste].Fecha.max(), train.iloc[interno].Fecha.min())
                self.assertLess(train.iloc[interno].Fecha.max(), val.Fecha.min())

    def test_api_original_reserva_validacion(self):
        df = temporal.leer_csv('euribor_datos_variacion_1.csv')
        df['Fecha'] = pd.to_datetime(df.Fecha, format='ISO8601')
        columnas = GRUPOS['6Var'] + [ANTERIOR]
        X, y, X_val, _, _, _, X_cv, y_cv, folds = temporal.separar_dataframe(
            df, columnas, CUPON, columnas + ['País ISO'], devolver_folds=True)
        pd.testing.assert_frame_equal(X_cv, X)
        pd.testing.assert_series_equal(y_cv, y)
        self.assertTrue(X_cv.index.intersection(X_val.index).empty)
        train, _ = particiones(preparar_datos(df), CUPON)
        _, comunes = temporal.folds_temporales(train.Fecha)
        for actual, esperado in zip(folds, comunes, strict=True):
            for indices, referencia in zip(actual, esperado, strict=True):
                self.assertEqual(indices.tolist(), referencia.tolist())

    def test_ridge_usa_validacion_y_ajusta_solo_con_train(self):
        from machinelearningproyecto.modelos_regularizados.busqueda_ridge import optimizar_ridge

        train, val = (pd.DataFrame({'x': x}) for x in ([1., 2., 3., 4.], [10., 20.]))
        _, _, _, modelo = next(configuraciones(['2Var'], ANTERIOR, 'Ridge'))
        with patch.dict('machinelearningproyecto.modelos_regularizados.busqueda_ridge.ridge_param_grid',
                        {'ridge__alpha': [0.001, 1000.0]}):
            for y_val, esperado in [(val.x, 0.001), (pd.Series([2.5, 2.5]), 1000.0)]:
                ajuste, tabla = optimizar_ridge(modelo, train, train.x, val, y_val)
                self.assertEqual(ajuste.named_steps['ridge'].alpha, esperado)
                self.assertEqual(ajuste.named_steps['standardscaler'].mean_[0], train.x.mean())
                self.assertEqual(tabla.loc[tabla.seleccionado, 'alpha'].item(), esperado)

    def test_bosque_minimiza_rmse_interno(self):
        cv = pd.read_csv(BASE / 'bosque_cv.csv')
        for objetivo in OBJETIVOS:
            for grupo in GRUPOS:
                tabla = cv[(cv.objetivo == objetivo) & (cv.grupo == grupo)]
                self.assertEqual(len(tabla), 16)
                self.assertEqual(tabla.seleccionado.sum(), 1)
                medias = tabla.filter(regex='^RMSE_fold_').mean(axis=1)
                self.assertTrue(((tabla.RMSE_CV - medias).abs() < 1e-10).all())
                self.assertAlmostEqual(tabla.loc[tabla.seleccionado, 'RMSE_CV'].item(), medias.min())

    def test_alpha_minimiza_rmse_de_validacion(self):
        grid = pd.read_csv(BASE / 'ridge_criterios_validacion.csv')
        tabla = pd.read_csv(BASE / 'metricas.csv')
        ridge = tabla[tabla.modelo == 'Ridge'].set_index(['objetivo', 'grupo'])
        self.assertEqual(len(ridge), len(OBJETIVOS) * (len(GRUPOS) + 1))
        self.assertEqual(set(grid.conjunto), {'validacion'})
        self.assertEqual(set(grid.periodo), {'t-1'})
        for clave, fila in ridge.iterrows():
            grupo = grid[(grid.objetivo == clave[0]) & (grid.grupo == clave[1])]
            self.assertEqual(grupo.alpha.nunique(), 41)
            self.assertEqual(grupo.seleccionado.sum(), 1)
            elegido = grupo[grupo.seleccionado].iloc[0]
            self.assertEqual(elegido.alpha, fila.alpha)
            self.assertEqual(elegido.n, fila.n)
            self.assertEqual(elegido.RMSE, grupo.RMSE.min())
            self.assertAlmostEqual(elegido.RMSE, fila.RMSE)
            self.assertNotIn('media_errores', grupo.columns)

    def test_resultados_publicados(self):
        tabla = pd.read_csv(BASE / 'metricas.csv')
        paises = pd.read_csv(BASE / 'metricas_por_pais.csv')
        pares = pd.read_csv(BASE / 'comparacion_RMSE.csv')
        self.assertNotIn('conjunto', tabla.columns)
        self.assertNotIn('conjunto', paises.columns)
        self.assertEqual(set(pares.conjunto), {'validacion'})
        for archivo in (tabla, paises, pares):
            self.assertEqual(set(archivo.periodo), {'t-1'})
        self.assertEqual(set(tabla.objetivo), {CUPON, BONO})
        self.assertEqual(set(tabla.modelo), {'LinearRegression', 'RandomForest', 'Ridge'})
        datos = preparar_datos(temporal.leer_csv('euribor_datos_variacion_1.csv'))
        for objetivo, anterior in OBJETIVOS.items():
            _, val = particiones(datos, objetivo)
            resultados = tabla[tabla.objetivo == objetivo]
            self.assertEqual(len(resultados), 14)
            self.assertTrue((resultados.n == len(val)).all())
            rmse = ((val[objetivo] - val[anterior]) ** 2).mean() ** 0.5
            self.assertTrue((abs(resultados.RMSE_persistencia - rmse) < 1e-8).all())
            for nombre in ('RandomForest', 'Ridge', 'LinearRegression'):
                grupos = set(resultados.loc[resultados.modelo == nombre, 'grupo'])
                self.assertTrue(set(GRUPOS).issubset(grupos))
            for fila in resultados.itertuples():
                detalle = paises[(paises.objetivo == objetivo) &
                                 (paises.modelo == fila.modelo) & (paises.grupo == fila.grupo)]
                self.assertEqual(detalle.n.sum(), len(val))
                combinado = ((detalle.n * detalle.RMSE ** 2).sum() / len(val)) ** 0.5
                self.assertAlmostEqual(combinado, fila.RMSE, places=7)


if __name__ == '__main__':
    unittest.main()
