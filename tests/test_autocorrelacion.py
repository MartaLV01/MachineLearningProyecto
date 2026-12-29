"""Comprobar que los scripts históricos reproducen las regresiones de t−1."""
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from machinelearningproyecto.autocorrelacion import regresiones
from machinelearningproyecto.economicas_lag1.comun import BASE, GRUPOS, OBJETIVOS


class RegresionesHistoricas(unittest.TestCase):
    def test_validacion_comun(self):
        referencia = pd.read_csv(BASE / 'metricas.csv')
        referencia = referencia.loc[referencia.modelo == 'LinearRegression']
        for objetivo in OBJETIVOS:
            with TemporaryDirectory() as carpeta, redirect_stdout(StringIO()):
                regresiones.ejecutar_todos(objetivo, Path(carpeta))
                tabla = pd.read_csv(Path(carpeta) / 'comparacion_general.csv')
            self.assertEqual(set(tabla.conjunto), {'validacion'})
            for grupo in GRUPOS:
                with self.subTest(objetivo=objetivo, grupo=grupo):
                    actual = tabla.loc[tabla.modelo == grupo].set_index('variante')
                    esperada = referencia.loc[(referencia.objetivo == objetivo) &
                                              (referencia.grupo == grupo)].iloc[0]
                    self.assertTrue((actual.n == esperada.n).all())
                    for medida in ['RMSE', 'MAE', 'R2']:
                        self.assertAlmostEqual(actual.loc['lag1', medida], esperada[medida])
                    self.assertAlmostEqual(actual.loc['persistencia', 'RMSE'], esperada.RMSE_persistencia)
