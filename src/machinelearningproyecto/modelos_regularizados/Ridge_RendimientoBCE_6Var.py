"""Regresión Ridge para el rendimiento BCE."""
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

features = [
    'Inflación HICP interanual (%)',
    'IPP país (2021=100)',
    'Desempleo país (%)',
    'Títulos públicos (% PIB, mensual)',
    'Euríbor 12M (% anual)',
    'IPI variación interanual (%)',
]


def crear_modelo():
    """Estimador original de main. GridSearchCV sustituye alpha en cada ajuste."""
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def main():
    from machinelearningproyecto.economicas_lag1.comun import ejecutar

    ejecutar('6Var', familia='Ridge')


if __name__ == '__main__':
    main()
