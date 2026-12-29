# Resumen de autocorrelación por país y modelo

Hay evidencia de autocorrelación en **124 de 208 casos** (país × modelo × conjunto). Se usa Ljung–Box con p ajustado por Holm < 0,05.

**Cómo leer las tablas:** cada celda muestra las autocorrelaciones de los errores en los retardos **1 / 2 / 12 meses**, respectivamente. Por ejemplo, `0,80 / 0,60 / −0,10` significa ρ(1)=0,80, ρ(2)=0,60 y ρ(12)=−0,10. El signo indica correlación positiva o negativa. «—» significa que el contraste global no detectó evidencia suficiente o no pudo evaluarse; consulta el CSV para distinguirlos.

**AR y retardos:** la notación habitual es AR(1), AR(2) o AR(12); los errores anteriores son e(t−1), e(t−2), e(t−12). Las cifras de estas tablas son ACF (correlaciones), no coeficientes de una regresión AR ni una selección del orden AR. El contraste global tampoco demuestra que cada retardo individual sea significativo. Para determinar un orden AR habría que estudiar PACF y comparar ajustes AR.

Los retardos de 12 meses en validación son descriptivos y poco precisos por el tamaño reducido de esas muestras. Se usa la ACF muestral centrada, con denominador común Σ(e−media)².

## Entrenamiento

| País | 2 variables | 4: inflación | 4: producción | 6 variables |
|---|---|---|---|---|
| Austria (AT) | 0,93 / 0,88 / 0,45 | 0,92 / 0,87 / 0,41 | 0,92 / 0,88 / 0,46 | 0,92 / 0,86 / 0,41 |
| Bulgaria (BG) | 0,92 / 0,84 / -0,23 | 0,92 / 0,82 / -0,18 | 0,92 / 0,84 / -0,23 | 0,92 / 0,82 / -0,19 |
| Dinamarca (DK) | 0,83 / 0,63 / -0,19 | 0,80 / 0,59 / -0,03 | 0,83 / 0,64 / -0,19 | 0,80 / 0,59 / -0,02 |
| España (ES) | 0,81 / 0,65 / -0,15 | 0,74 / 0,55 / -0,15 | 0,84 / 0,71 / -0,15 | 0,74 / 0,55 / -0,17 |
| Finlandia (FI) | 0,83 / 0,65 / -0,20 | 0,81 / 0,63 / -0,24 | 0,84 / 0,66 / -0,22 | 0,81 / 0,63 / -0,25 |
| Francia (FR) | 0,96 / 0,92 / 0,52 | 0,96 / 0,92 / 0,52 | 0,96 / 0,92 / 0,52 | 0,96 / 0,92 / 0,52 |
| Grecia (GR) | 0,81 / 0,64 / -0,25 | 0,83 / 0,66 / -0,29 | 0,83 / 0,69 / -0,26 | 0,84 / 0,67 / -0,30 |
| Croacia (HR) | 0,89 / 0,73 / -0,13 | 0,92 / 0,80 / -0,12 | 0,89 / 0,74 / -0,11 | 0,92 / 0,80 / -0,12 |
| Hungría (HU) | 0,93 / 0,86 / 0,10 | 0,93 / 0,85 / 0,13 | 0,93 / 0,86 / 0,10 | 0,93 / 0,85 / 0,13 |
| Irlanda (IE) | 0,73 / 0,48 / 0,06 | 0,71 / 0,44 / 0,03 | 0,74 / 0,48 / 0,06 | 0,71 / 0,44 / 0,04 |
| Luxemburgo (LU) | 0,93 / 0,86 / -0,04 | 0,58 / 0,37 / -0,00 | 0,93 / 0,86 / -0,01 | 0,61 / 0,41 / -0,01 |
| Malta (MT) | 0,85 / 0,71 / -0,14 | 0,85 / 0,72 / -0,38 | 0,85 / 0,71 / -0,15 | 0,86 / 0,72 / -0,39 |
| Polonia (PL) | 0,94 / 0,88 / 0,05 | 0,94 / 0,87 / 0,03 | 0,94 / 0,88 / 0,05 | 0,94 / 0,87 / 0,03 |
| Portugal (PT) | 0,77 / 0,64 / -0,30 | 0,85 / 0,73 / -0,42 | 0,77 / 0,64 / -0,29 | 0,85 / 0,72 / -0,41 |
| Rumanía (RO) | 0,88 / 0,68 / -0,21 | 0,90 / 0,74 / -0,14 | 0,88 / 0,69 / -0,21 | 0,90 / 0,74 / -0,14 |
| Suecia (SE) | 0,85 / 0,65 / -0,09 | 0,82 / 0,60 / -0,15 | 0,84 / 0,65 / -0,11 | 0,82 / 0,61 / -0,16 |
| Eslovenia (SI) | 0,86 / 0,67 / -0,30 | 0,87 / 0,70 / -0,30 | 0,86 / 0,67 / -0,30 | 0,87 / 0,71 / -0,31 |
| Eslovaquia (SK) | 0,93 / 0,86 / 0,12 | 0,94 / 0,87 / 0,11 | 0,93 / 0,87 / 0,13 | 0,94 / 0,87 / 0,09 |

## Validación

| País | 2 variables | 4: inflación | 4: producción | 6 variables |
|---|---|---|---|---|
| Bulgaria (BG) | 0,78 / 0,51 / -0,39 | 0,79 / 0,57 / -0,41 | 0,78 / 0,50 / -0,40 | 0,78 / 0,57 / -0,41 |
| Chipre (CY) | 0,78 / 0,59 / -0,39 | 0,80 / 0,55 / -0,44 | 0,77 / 0,57 / -0,39 | 0,80 / 0,54 / -0,43 |
| Alemania (DE) | 0,79 / 0,57 / -0,34 | 0,76 / 0,49 / -0,29 | 0,80 / 0,57 / -0,34 | 0,76 / 0,49 / -0,29 |
| España (ES) | 0,78 / 0,52 / -0,33 | 0,79 / 0,51 / -0,41 | 0,78 / 0,52 / -0,32 | 0,79 / 0,51 / -0,40 |
| Finlandia (FI) | 0,74 / 0,49 / -0,33 | 0,70 / 0,48 / -0,25 | 0,74 / 0,50 / -0,35 | 0,70 / 0,49 / -0,27 |
| Francia (FR) | 0,68 / 0,63 / -0,36 | 0,72 / 0,56 / -0,34 | 0,67 / 0,63 / -0,36 | 0,72 / 0,56 / -0,34 |
| Croacia (HR) | 0,80 / 0,53 / -0,38 | 0,80 / 0,51 / -0,39 | 0,79 / 0,52 / -0,38 | 0,80 / 0,51 / -0,39 |
| Hungría (HU) | 0,86 / 0,69 / -0,41 | 0,89 / 0,74 / -0,38 | 0,86 / 0,69 / -0,41 | 0,89 / 0,74 / -0,38 |
| Irlanda (IE) | 0,78 / 0,51 / -0,39 | 0,77 / 0,53 / -0,33 | 0,78 / 0,51 / -0,40 | 0,79 / 0,54 / -0,34 |
| Italia (IT) | 0,77 / 0,47 / -0,32 | — | 0,76 / 0,44 / -0,27 | — |
| Lituania (LT) | 0,81 / 0,59 / -0,41 | 0,77 / 0,51 / -0,37 | 0,81 / 0,60 / -0,42 | 0,77 / 0,51 / -0,37 |
| Luxemburgo (LU) | 0,78 / 0,51 / -0,39 | — | 0,79 / 0,53 / -0,40 | — |
| Malta (MT) | — | 0,75 / 0,47 / -0,22 | — | 0,75 / 0,46 / -0,21 |
| Polonia (PL) | 0,81 / 0,62 / -0,40 | 0,80 / 0,60 / -0,37 | 0,81 / 0,62 / -0,40 | 0,80 / 0,60 / -0,37 |
| Eslovenia (SI) | — | 0,82 / 0,56 / -0,43 | — | 0,83 / 0,56 / -0,43 |

## Archivos y reproducción

- `resumen_autocorrelacion.csv`: diagnóstico y p-valores por país, modelo y conjunto.
- `<PAIS>_<MODELO>.csv`: errores, observaciones y predicciones ordenados por fecha.
- `<PAIS>_<MODELO>.md`: diagnóstico individual.
- Ejecutar `python analizar.py` y después `python resumir_readme.py` desde la carpeta autocorrelacion con el entorno del proyecto.

Se reproducen los modelos OLS originales agrupando todos los países y ajustando únicamente con entrenamiento. Los errores se separan por país y conjunto para analizarlos. Las configuraciones y el Excel externos se leen sin modificarlos. Las series con huecos mensuales, duplicados, pocos datos o errores constantes quedan sin diagnóstico inferencial. No detectar autocorrelación no demuestra independencia.
