import unittest

import pandas as pd

from machinelearningproyecto.economicas_lag1.comun import (
    ANTERIOR, CUPON, GRUPOS, añadir_retardos, temporal,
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

    def test_duplicado(self):
        with self.assertRaises(ValueError):
            añadir_retardos(pd.concat([self.df, self.df.iloc[:1]]))

    def test_muestra_original(self):
        datos = añadir_retardos(temporal.leer_csv('euribor_datos_variacion_1.csv'))
        columnas = [c + '_lag1' for c in GRUPOS['6Var']]
        validas = datos[columnas].notna().all(axis=1)
        self.assertTrue(validas.equals(datos[ANTERIOR].notna()))
        self.assertEqual(validas.sum(), 2149)


if __name__ == '__main__':
    unittest.main()
