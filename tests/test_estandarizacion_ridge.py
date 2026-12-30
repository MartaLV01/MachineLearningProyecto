import unittest

import numpy as np
import pandas as pd

from machinelearningproyecto.economicas_lag1.modelos_regularizados.busqueda_ridge import crear_ridge


class EstandarizacionRidgeTest(unittest.TestCase):
    def test_estandariza_por_columna_sin_usar_validacion(self):
        train = pd.DataFrame({'a': [1., 3., 5.], 'b': [20., 60., 10.], 'fija': [2.] * 3})
        val = pd.DataFrame({'a': [9.], 'b': [80.], 'fija': [2.]})
        modelo = crear_ridge().fit(train, [2., 4., 1.])
        escala = modelo.named_steps['standardscaler']
        z = escala.transform(train)
        np.testing.assert_allclose(z.mean(axis=0), [0, 0, 0], atol=1e-12)
        np.testing.assert_allclose(z.std(axis=0), [1, 1, 0])
        esperado = (val - train.mean()) / train.std(ddof=0).replace(0, 1)
        np.testing.assert_allclose(escala.transform(val), esperado)
        self.assertAlmostEqual(modelo.named_steps['ridge'].intercept_, 7 / 3)
