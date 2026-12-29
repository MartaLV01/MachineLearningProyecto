"""Ejecutar con Python que disponga de pandas, openpyxl y statsmodels."""
from machinelearningproyecto.autocorrelacion.regresiones import modelo_base, GRUPOS
from machinelearningproyecto.economicas_lag1.comun import CUPON
from pathlib import Path
import numpy as np
import pandas as pd

from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.stattools import durbin_watson

BASE = Path(__file__).resolve().parent / 'validacion'

def main():
    BASE.mkdir(exist_ok=True)
    resumen = []
    target = CUPON
    for nombre in GRUPOS:
        datos = modelo_base(nombre, target).rename(columns={'prediccion_original': 'prediccion'})
        datos['error'] = datos[target] - datos.prediccion
        for pais, grupo in datos.groupby('País ISO'):
            grupo = grupo.sort_values('Fecha')
            grupo[['Fecha', 'País ISO', 'conjunto', target, 'prediccion', 'error']].to_csv(BASE / f'{pais}_{nombre}.csv', index=False)
            for conjunto, bloque in grupo.groupby('conjunto'):
                # Los retardos sólo representan meses si la secuencia es continua.
                meses = bloque.Mes.astype('int64').to_numpy()
                continuo = len(set(meses)) == len(meses) and np.all(np.diff(meses) == 1)
                errores = bloque.error.to_numpy()
                lag = min(12, len(errores) // 5)
                fila = dict(pais=pais, modelo=nombre, conjunto=conjunto, n=len(bloque), inicio=str(bloque.Fecha.min().date()), fin=str(bloque.Fecha.max().date()), meses_continuos=bool(continuo), retardo=lag, durbin_watson=float(durbin_watson(errores)), p_ljung_box=np.nan)
                if continuo and lag >= 1 and np.std(errores) > 0:
                    fila['p_ljung_box'] = float(acorr_ljungbox(errores, lags=[lag], model_df=0).lb_pvalue.iloc[0])
                resumen.append(fila)
    tabla = pd.DataFrame(resumen)
    validos = tabla.p_ljung_box.notna()
    tabla['p_ajustado_holm'] = np.nan
    tabla.loc[validos, 'p_ajustado_holm'] = multipletests(tabla.loc[validos, 'p_ljung_box'], method='holm')[1]
    tabla['diagnostico'] = np.where(~validos, 'No evaluable: serie corta, constante o meses discontinuos', np.where(tabla.p_ajustado_holm < .05, 'Evidencia de autocorrelacion', 'Sin evidencia suficiente'))
    tabla.to_csv(BASE / 'resumen_autocorrelacion.csv', index=False)
    for (pais, modelo), filas in tabla.groupby(['pais', 'modelo']):
        (BASE / f'{pais}_{modelo}.md').write_text(f'# {pais} — {modelo}\n\n' + filas.to_string(index=False) + '\n', encoding='utf-8')
    print(tabla.diagnostico.value_counts().to_string())

if __name__ == '__main__':
    main()
