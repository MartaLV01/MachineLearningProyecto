"""Estandarización de los predictores de Ridge, sin modificar el rendimiento objetivo."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data


def estandarizar_ridge(X, media, desviacion):
    """Aplicar por columna la media y la desviación aprendidas en entrenamiento."""
    # Si la columna es constante, centrarla basta para que valga cero en train.
    return (X - media) / np.where(desviacion == 0, 1.0, desviacion)


class EstandarizadorRidge(TransformerMixin, BaseEstimator):
    """GridSearchCV crea un escalador nuevo para cada ajuste temporal."""

    def fit(self, X, y=None):
        X = validate_data(self, X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0, ddof=0)
        # La misma escala se usa para recuperar las betas en unidades originales.
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, dtype=float, reset=False)
        return estandarizar_ridge(X, self.mean_, self.scale_)
