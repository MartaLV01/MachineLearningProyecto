"""Punto de entrada para las regresiones históricas con datos de t−1."""
from functools import partial
from pathlib import Path

from machinelearningproyecto.autocorrelacion import regresiones
from machinelearningproyecto.economicas_lag1.comun import BONO

BASE = Path(__file__).resolve().parent / 'validacion'
ejecutar = partial(regresiones.ejecutar, objetivo=BONO, carpeta=BASE)
ejecutar_todos = partial(regresiones.ejecutar_todos, objetivo=BONO, carpeta=BASE)
