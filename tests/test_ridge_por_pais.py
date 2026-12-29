import unittest

import pandas as pd

from machinelearningproyecto.economicas_lag1.ridge_por_pais import (
    BASE, CUPON, PAIS, analizar, particiones, preparar_datos, temporal,
)


class SensibilidadRidgeTest(unittest.TestCase):
    def test_exclusiones(self):
        datos = preparar_datos(temporal.leer_csv('euribor_datos_variacion_1.csv'))
        train, val = particiones(datos, CUPON)
        publicado = pd.read_csv(BASE / 'ridge_por_pais.csv').set_index('pais')
        tabla = analizar(train, val, publicado.alpha.unique().item()).set_index('pais')
        pd.testing.assert_frame_equal(tabla, publicado, rtol=1e-8, atol=1e-10)
        self.assertEqual(set(tabla.index), set(val[PAIS]))
        anterior = pd.read_csv(BASE / 'sensibilidad_pais.csv')
        anterior = anterior[anterior.objetivo == CUPON].set_index('pais')
        for pais, fila in tabla.iterrows():
            self.assertEqual(fila.n_train_resto, (train[PAIS] != pais).sum())
            self.assertEqual(fila.n_val_resto + fila.n_val_pais, len(val))
            self.assertAlmostEqual(fila.RMSE_resto_modelo_completo,
                                   anterior.loc[pais, 'RMSE_Ridge_sin_pais'])
            self.assertAlmostEqual(fila.RMSE_resto_persistencia,
                                   anterior.loc[pais, 'RMSE_persistencia_sin_pais'])
