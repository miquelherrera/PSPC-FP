# Pipeline PSPC-FP · Sección A (versión 3, noviembre de 2026)

Calificación automática de las respuestas abiertas de la Sección A del
PSPC-FP con un modelo BETO multitarea (una salida por dimensión de la
rúbrica), y construcción de la base de análisis longitudinal.

Las instrucciones de uso están en **GUIA_PASO_A_PASO.md**. Este archivo
resume qué hace cada pieza y qué reglas aplica. El historial de la versión 2
está en `HISTORIAL_v2.md` (algunas de sus afirmaciones ya no son válidas;
manda lo que dice este README).

## Archivos

| Archivo | Función |
|---|---|
| `items_metadata.py` | Fuente única: ítems, campos, dimensiones activas, clave de A-I.2 y **regla de validez** |
| `config.py` | Configuración (YAML, línea de órdenes y variables de entorno), registro y semillas |
| `config_piloto.yaml`, `config_t0.yaml`, `config_t1.yaml` | Configuración de cada momento |
| `config_anidado.yaml` | Configuración del entrenamiento con validación cruzada anidada |
| `revisar_archivos.py` | Inventario de los CSV de una carpeta, sin modificar nada |
| `consolidar_v2.py` | Formularios individuales → matriz consolidada y respuestas crudas |
| `convertir_codificacion.py` | Libro de codificación (matriz ancha .xlsx) → CSV largo |
| `preparar_entrenamiento_v2.py` | Textos + calificaciones humanas → regla de oro |
| `entrenamiento_v2.py` | Entrenamiento con validación cruzada agrupada por cadete |
| `preparar_entrenamiento_anidado.py` | Une el piloto y las muestras codificadas de T0 y T1 en un solo conjunto de entrenamiento |
| `entrenamiento_anidado.py` | Entrenamiento con validación cruzada anidada (la época se elige sin la partición evaluada) |
| `modelo.py` | Arquitectura del modelo y lectura de datos, compartidas |
| `predecir_v2.py` | Calificación de una cohorte con el conjunto de cinco modelos |
| `incorporar_oof.py` | Asigna a las pruebas codificadas su predicción fuera de partición |
| `comparar_modelo_humano_A.py`, `comparar_anidado.py` | Acuerdo del modelo con la codificación humana de las muestras de T0 y T1 |
| `calificar_ai2.py` | Calificación de A-I.2 con su clave objetiva |
| `construir_base.py` | Base de análisis T0-T1 (y T2), con la validez de cada prueba |
| `acuerdo_codificadores.py` | Acuerdo entre dos codificaciones (QWK por dimensión e ítem) |
| `calidad_datos.py` | Validaciones y reportes de calidad |

Los datos (formularios, libros de codificación y registro de limpieza) no se
incluyen en el repositorio porque contienen información personal de los
aspirantes. La rúbrica está en `docs/Rubrica_Aplicada_SeccionA_v2.docx`.

## Reglas vigentes (decididas en noviembre de 2026)

1. **Un ítem en blanco es un dato ausente.** No recibe nota, nunca 0. El 0 es
   el nivel más bajo de la rúbrica para una respuesta escrita.
2. **A-I.2 cuenta como respondido solo si se clasifican las seis
   afirmaciones.** Con menos, la tabla de conversión no es comparable y el
   ítem queda ausente. Clave confirmada: H, H, I, I, I, H.
3. **Prueba válida:** al menos 15 de los 18 ítems respondidos (falta como
   máximo el 20 %; Downey y King, 1998). **Prueba completa:** los 18.
4. **Puntuación principal:** media por celda (0 a 3) de los ítems
   respondidos, global, por dimensión y por constructo. El total prorrateado
   (media x 50) es solo una referencia en la escala de 0 a 150.
5. **Entrenamiento del modelo definitivo:** todas las respuestas codificadas
   del piloto (`regla_oro: todas`) y las muestras codificadas de T0 y T1, con
   validación cruzada anidada (`entrenamiento_anidado.py`). Las pruebas
   codificadas conservan su predicción fuera de partición (`incorporar_oof.py`).
   El modelo anterior se entrenó solo con las pruebas completas del piloto.
6. **Códigos compartidos por cadetes distintos:** cada cadete lleva un código
   único. En el piloto, cuatro formularios con un código compartido
   recibieron un sufijo (`_B`, `_C`) según su fila en el libro de codificación,
   y se quitaron dos copias idénticas.

La definición de «ítem respondido» está en un solo lugar
(`items_metadata.item_respondido`) y la usan todos los scripts.

## Datos del piloto tras la limpieza

184 cadetes: 114 con la prueba completa, 58 válidas (15 a 17 ítems) y 12 no
válidas. El modelo anterior se entrenó con los 114 de prueba completa (1938
respuestas); el definitivo, con las 2966 respuestas de los 184, más 1079 de
la muestra de T0 y 526 de la de T1. En el libro de codificación se vaciaron
230 celdas con 0 que correspondían a ítems sin respuesta.

Dos valores fuera de escala del libro de codificación (A-II.1, razonamiento =
11; A-III.1, razonamiento = 4) se tratan como celdas sin calificar.

## Salidas principales

| Archivo | Contenido |
|---|---|
| `modelos/metricas_entrenamiento.json` | QWK por dimensión y partición |
| `modelos/exclusiones_regla_oro.csv` | Cadetes que no entran en la regla de oro y por qué |
| `modelos_anidado/oof_anidado.csv` | Predicciones fuera de partición del entrenamiento anidado |
| `<m>_calificado.csv` | Una fila por cadete e ítem, con la nota de cada dimensión (vacía si el ítem está en blanco) |
| `<m>_calificado_por_estudiante.csv` | Medias por celda de los ítems abiertos respondidos |
| `<m>_calificacion_ai2.csv` | Aciertos de A-I.2, si está respondido y su nota |
| `base_larga.csv`, `base_ancha.csv` | Base de análisis: ítems respondidos, validez, medias y datos del formulario |

## Requisitos

Python 3.10 o superior y `torch transformers scikit-learn pandas numpy pyyaml
openpyxl`. El entrenamiento y la calificación con el modelo necesitan
`torch`; el resto de los scripts funciona sin él.
