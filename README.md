# PSPC-FP: Prueba Situada de Pensamiento Crítico para la Formación Policial

Código y resultados agregados de la validación de la PSPC-FP con la Cohorte 15 de aspirantes
de las Escuelas de Formación Policial del Ecuador (mediciones T0 y T1).

## Contenido

- `seccionA/`: calificación de las respuestas abiertas de la Sección A con un modelo de lenguaje
  (BETO, seis cabezas de cuatro niveles), en Python.
  - Consolidación de formularios: `consolidar_v2.py`, `revisar_archivos.py`, `calidad_datos.py`.
  - Entrenamiento con validación cruzada anidada: `preparar_entrenamiento_anidado.py`,
    `entrenamiento_anidado.py` (`config_anidado.yaml`).
  - Calificación de T0 y T1: `predecir_v2.py`, `incorporar_oof.py` (predicción fuera de partición
    para las pruebas con codificación humana) y `calificar_ai2.py` (ítem de clave objetiva).
  - Comparación con la codificación humana: `comparar_modelo_humano_A.py`, `comparar_anidado.py`.
  - Base de análisis: `construir_base.py`.
  - `resultados/`: acuerdo con el codificador humano (agregado por dimensión, longitud e ítem).
- `seccionB/`: análisis psicométrico de la Sección B en R (guiones `00` a `10`, en orden), con las
  salidas agregadas en `salidas/` y los guiones de derivación del re-piloto en `repiloto/`.
- `docs/`: rúbrica de la Sección A y plan de análisis preespecificado de la Sección B.

## Datos

Los datos no se incluyen porque contienen información personal de los aspirantes (formularios,
códigos de enlace y respuestas). Los guiones esperan esos archivos con los nombres que indica cada
uno; `.gitignore` impide subirlos por error.

## Requisitos

- Python 3.10 con los paquetes de `requirements.txt` (`pip install -r requirements.txt`).
- R 4.6.2 con lavaan, semTools, psych, mirt, careless, GPArotation, BifactorIndicesCalculator
  y pbivnorm. Cada guion instala lo que le falta y registra `sessionInfo()`.

## Modelo entrenado

El modelo entrenado no se publica por ahora.

## Licencia

El código se distribuye con licencia MIT (`LICENSE`).
