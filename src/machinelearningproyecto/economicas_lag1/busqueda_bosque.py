"""Selección del bosque por RMSE medio en los bloques de entrenamiento."""
import pandas as pd
from sklearn.model_selection import GridSearchCV

# Cuadrícula reducida de la búsqueda original de RandomForest.
PARAMETROS = {
    'n_estimators': [200, 400],
    'max_depth': [5, None],
    'min_samples_leaf': [1, 10],
    'min_samples_split': [2, 50],
}


def optimizar_bosque(modelo, X_train, y_train, folds):
    busqueda = GridSearchCV(
        estimator=modelo, param_grid=PARAMETROS,
        scoring='neg_root_mean_squared_error', cv=folds,
        n_jobs=4, refit=True, error_score='raise',
    )
    busqueda.fit(X_train, y_train)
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
    return busqueda.best_estimator_, tabla
