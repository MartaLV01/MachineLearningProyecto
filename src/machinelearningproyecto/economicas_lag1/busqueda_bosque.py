"""Selección del bosque por RMSE medio en los bloques de entrenamiento y validación."""
import pandas as pd
from sklearn.model_selection import GridSearchCV

# Cuadrícula reducida de la búsqueda original de RandomForest.
PARAMETROS = {
    'n_estimators': [200, 400],
    'max_depth': [5, None],
    'min_samples_leaf': [1, 10],
    'min_samples_split': [2, 50],
}


def optimizar_bosque(modelo, X_train, y_train, X_val, y_val, folds):
    busqueda = GridSearchCV(
        estimator=modelo, param_grid=PARAMETROS,
        scoring='neg_root_mean_squared_error', cv=folds,
        n_jobs=4, refit=False, error_score='raise',
    )
    # Los índices de los folds siguen el orden cronológico de ambas muestras.
    X_cv = pd.concat([X_train, X_val], ignore_index=True)
    y_cv = pd.concat([y_train, y_val], ignore_index=True)
    busqueda.fit(X_cv, y_cv)
    # Convertir la puntuación negativa de scikit-learn en RMSE positivo.
    resultados = busqueda.cv_results_
    tabla = pd.DataFrame(resultados['params'])
    tabla['max_depth'] = tabla['max_depth'].fillna('sin_limite')
    tabla['RMSE_CV'] = -resultados['mean_test_score']
    tabla['desviacion_CV'] = resultados['std_test_score']
    tabla['seleccionado'] = tabla.index == busqueda.best_index_
    for i in range(len(folds)):
        tabla[f'RMSE_fold_{i + 1}'] = -resultados[f'split{i}_test_score']
    print('Mejores hiperparámetros:', busqueda.best_params_)
    print('Mejor RMSE de validación cruzada:', -busqueda.best_score_, flush=True)
    # El modelo que se puntúa en validación se ajusta solo con train.
    elegido = modelo.set_params(**busqueda.best_params_)
    return elegido.fit(X_train, y_train), tabla
