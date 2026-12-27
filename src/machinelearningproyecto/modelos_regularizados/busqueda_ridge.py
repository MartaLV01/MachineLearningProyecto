"""Selección de alpha en la validación temporal común, minimizando solo el RMSE."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, PredefinedSplit

ridge_param_grid = {'ridge__alpha': np.logspace(-6, 4, 41)}


def optimizar_ridge(modelo, X_train, y_train, X_val, y_val):
    # -1 identifica las filas que solo se usan para ajustar. 0 es la única validación.
    division = PredefinedSplit(np.r_[-np.ones(len(X_train), dtype=int),
                                     np.zeros(len(X_val), dtype=int)])
    busqueda = GridSearchCV(
        estimator=modelo, param_grid=ridge_param_grid, cv=division,
        scoring='neg_root_mean_squared_error',
        refit=False, return_train_score=False, error_score='raise',
    )
    busqueda.fit(pd.concat([X_train, X_val], ignore_index=True),
                 pd.concat([y_train, y_val], ignore_index=True))
    resultados = busqueda.cv_results_
    tabla = pd.DataFrame({
        'alpha': resultados['param_ridge__alpha'],
        'RMSE': -resultados['mean_test_score'],
    })
    ganador = busqueda.best_index_
    tabla['seleccionado'] = tabla.index == ganador
    # El refit automático incluiría la validación. Reajustar solo en entrenamiento.
    mejor = clone(modelo).set_params(**resultados['params'][ganador])
    return mejor.fit(X_train, y_train), tabla
