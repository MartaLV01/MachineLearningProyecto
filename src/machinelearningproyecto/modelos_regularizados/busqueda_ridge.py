"""Selección de alpha en la validación temporal común, minimizando solo el RMSE."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, PredefinedSplit

ridge_param_grid = {'ridge__alpha': np.logspace(-6, 4, 41)}


def crear_ridge(alpha=1.0):
    """Estandarizar dentro del pipeline evita calcular medias con la validación."""
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def optimizar_ridge(modelo, X_train, y_train, X_val, y_val):
    # -1 identifica las filas que solo se usan para ajustar. 0 es la única validación.
    division = PredefinedSplit([-1] * len(X_train) + [0] * len(X_val))
    busqueda = GridSearchCV(
        estimator=modelo, param_grid=ridge_param_grid, cv=division,
        scoring='neg_root_mean_squared_error',
        refit=False, return_train_score=False, error_score='raise',
    )
    busqueda.fit(pd.concat([X_train, X_val], ignore_index=True),
                 pd.concat([y_train, y_val], ignore_index=True))
    # Scikit-learn maximiza la puntuación y por eso devuelve el RMSE negativo.
    resultados = busqueda.cv_results_
    tabla = pd.DataFrame({
        'alpha': resultados['param_ridge__alpha'],
        'RMSE': -resultados['mean_test_score'],
    })
    tabla['seleccionado'] = tabla.index == busqueda.best_index_
    # El refit automático incluiría la validación. Reajustar solo en entrenamiento.
    mejor = modelo.set_params(**busqueda.best_params_)
    return mejor.fit(X_train, y_train), tabla
