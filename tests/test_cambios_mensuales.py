import unittest

import pandas as pd

from machinelearningproyecto.economicas_lag1.cambios_mensuales import (
    BASE, DIFERENCIAL, OBJETIVOS, predecir, preparar_datos, preparar_panel, temporal,
)


class CambiosTest(unittest.TestCase):
    def test_diferencial_y_fechas(self):
        fuente = temporal.leer_csv('euribor_datos_variacion_1.csv')
        datos = preparar_datos(fuente)
        tabla = pd.read_csv(BASE / 'cambios_validacion.csv')
        for objetivo, anterior in OBJETIVOS.items():
            panel, corte = preparar_panel(fuente, datos, objetivo)
            train, val = panel.iloc[:corte], panel.iloc[corte:]
            self.assertLess(train.Fecha.max(), val.Fecha.min())
            self.assertLess(val.Fecha.max(), pd.Timestamp('2025-01-01'))
            self.assertEqual(len(val), 433)
            x = train[DIFERENCIAL]
            beta = x.dot(train[objetivo] - train[anterior]) / x.dot(x)
            pred, coef, faltan = predecir(train, val, objetivo, [DIFERENCIAL], False)
            self.assertEqual(faltan, 0)
            self.assertAlmostEqual(beta, coef)
            esperado = val[anterior] + beta * val[DIFERENCIAL]
            self.assertTrue(((esperado - pred).abs() < 1e-10).all())
            fila = tabla[(tabla.objetivo == objetivo) & (tabla.modelo == 'Diferencial sin constante')]
            self.assertAlmostEqual(fila.RMSE.item(), ((val[objetivo]-esperado)**2).mean()**0.5)

    def test_folds_publicados(self):
        detalle = pd.read_csv(BASE / 'cambios_folds.csv')
        resumen = pd.read_csv(BASE / 'cambios_validacion.csv')
        for r in resumen.itertuples():
            filas = detalle[(detalle.objetivo == r.objetivo) & (detalle.modelo == r.modelo)]
            self.assertEqual(len(filas), 4)
            self.assertAlmostEqual(filas.RMSE.mean(), r.RMSE_CV)
            self.assertEqual((filas.RMSE < filas.RMSE_persistencia).sum(), r.cortes_mejores)
