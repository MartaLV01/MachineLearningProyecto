"""Selección de alpha por RMSE medio de los cuatro cortes temporales."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

from .estandarizacion_ridge import EstandarizadorRidge

ridge_param_grid = {'ridge__alpha': np.logspace(-6, 4, 41)}


def crear_ridge(alpha=1.0):
    """Estandarizar dentro del pipeline evita calcular medias con la validación."""
    return Pipeline([
        ('standardscaler', EstandarizadorRidge()),
        ('ridge', Ridge(alpha=alpha)),
    ])


def optimizar_ridge(modelo, X_train, y_train, X_val, y_val, folds):
    # Cada partición ajusta su propio escalador dentro del pipeline.
    busqueda = GridSearchCV(
        estimator=modelo, param_grid=ridge_param_grid, cv=folds,
        scoring='neg_root_mean_squared_error',
        refit=False, return_train_score=False, error_score='raise',
    )
    busqueda.fit(pd.concat([X_train, X_val], ignore_index=True),
                 pd.concat([y_train, y_val], ignore_index=True))
    # Scikit-learn maximiza la puntuación y por eso devuelve el RMSE negativo.
    resultados = busqueda.cv_results_
    tabla = pd.DataFrame({
        'alpha': resultados['param_ridge__alpha'],
        'RMSE_CV': -resultados['mean_test_score'],
        'desviacion_CV': resultados['std_test_score'],
    })
    for i in range(len(folds)):
        tabla[f'RMSE_fold_{i + 1}'] = -resultados[f'split{i}_test_score']
    tabla['seleccionado'] = tabla.index == busqueda.best_index_
    # El refit automático incluiría la validación. Reajustar solo en entrenamiento.
    mejor = modelo.set_params(**busqueda.best_params_)
    return mejor.fit(X_train, y_train), tabla
