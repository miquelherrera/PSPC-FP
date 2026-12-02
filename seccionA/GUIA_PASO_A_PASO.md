# PSPC-FP · Guía paso a paso (versión 3)

Todos los comandos se ejecutan en una terminal abierta **dentro de la carpeta
`PSPC_pipeline`**.

## Antes de empezar (una sola vez)

1. Descomprime `PSPC_pipeline.zip` donde quieras.
2. La carpeta `respuestas_piloto` ya trae los 184 formularios del piloto
   corregidos. Copia los CSV de **T0** en `respuestas_T0` y los de **T1** en
   `respuestas_T1`.
3. Instala las librerías:

   ```bash
   pip install torch transformers scikit-learn pandas numpy pyyaml openpyxl
   ```

   Con una tarjeta NVIDIA de la serie RTX 50, torch se instala así:

   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu128
   ```

## Parte 0 · Revisar los CSV antes de consolidar

1. **Guarda una copia intacta** de los CSV originales de cada momento y no la
   toques. Todo lo que sigue se hace sobre una copia.
2. **Haz el inventario** (no modifica nada):

   ```bash
   python revisar_archivos.py respuestas_T0
   ```

3. **Resuelve lo que marque:**

   | Problema | Qué hacer |
   |---|---|
   | ilegible o no es un formulario | Ábrelo con un editor de texto. Si no se puede recuperar, sácalo de la carpeta. |
   | sin código · parece una prueba · Sección A vacía | Sácalo de la carpeta. |
   | código repetido | Compara los archivos. Si son idénticos, deja uno. Si son de cadetes distintos (otra edad, provincia o escuela, otras respuestas), da a uno un código único (por ejemplo, con el sufijo `_B`). Si es la misma persona que envió dos veces, conserva el envío válido. |
   | código con longitud distinta | Probable errata: corrige el código. |
   | guardado con otro separador | Nada: se lee igual. |

4. **Anota cada decisión** en el registro de limpieza (archivo, problema, qué
   hiciste y por qué). El del piloto está en `registro_limpieza/`.

**No saques de la carpeta pruebas incompletas de cadetes reales.** Los
scripts deciden después si la prueba es válida (al menos 15 de 18 ítems) y
tratan los ítems en blanco como ausentes, sin nota.

**Si hay que cambiar un código**, abre el CSV con un editor de texto (Bloc de
notas o VS Code), cambia solo el código y guarda en UTF-8. **No abras ni
guardes los CSV con Excel**: cambia el separador, la codificación y las
fechas.

## Parte 1 · Entrenar el modelo con el piloto

| Paso | Comando | Genera |
|---|---|---|
| 1 | `python convertir_codificacion.py --xlsx codificacion_humana_piloto.xlsx --salida calificacion_seccionA_humana.csv` | `calificacion_seccionA_humana.csv` |
| 2 | `python consolidar_v2.py --config config_piloto.yaml` | `piloto_consolidado.csv` y `piloto_consolidado_crudas.csv` |
| 3 | `python preparar_entrenamiento_v2.py --config config_piloto.yaml` | `dataset_entrenamiento_piloto.csv` y `modelos/exclusiones_regla_oro.csv` |
| 4 | `python entrenamiento_v2.py --config config_piloto.yaml` | carpeta `modelos/` con el modelo y sus métricas |

Comprobaciones esperadas en el paso 3: «Regla de oro 'completas': entran 114
de 184 cadetes» y «Dataset listo: 1938 ejemplos».

El paso 4 tarda (minutos con GPU, horas sin ella). Las métricas quedan en
`modelos/metricas_entrenamiento.json`.

**Comprobación con todos los casos** (para mostrar que la regla de oro no
cambia los resultados), en otra carpeta de salida:

```bash
python preparar_entrenamiento_v2.py --config config_piloto.yaml --regla-oro todas --dir-salida modelos_todas --archivo-dataset dataset_todas.csv
python entrenamiento_v2.py --config config_piloto.yaml --dir-salida modelos_todas --archivo-dataset dataset_todas.csv
```

## Parte 2 · Calificar T0 y T1

Para T0 (para T1, cambia `t0` por `t1` en todos los nombres):

| Paso | Comando | Genera |
|---|---|---|
| 5 | `python consolidar_v2.py --config config_t0.yaml` | `t0_consolidado.csv` y `t0_consolidado_crudas.csv` |
| 6 | `python predecir_v2.py --config config_t0.yaml` | `t0_calificado.csv`, resumen por estudiante y cola de revisión |
| 7 | `python calificar_ai2.py --entrada t0_consolidado_crudas.csv --salida t0_calificacion_ai2.csv --auditar-clave` | `t0_calificacion_ai2.csv` |

En el paso 6 los ítems en blanco quedan sin nota y marcados con
`en_blanco = True`. En el paso 7, A-I.2 queda sin nota si faltan
afirmaciones (`respondido = False`).

## Parte 3 · Base de análisis

| Paso | Comando | Genera |
|---|---|---|
| 8 | `python construir_base.py --informe informe_T1.xlsx` | `base_larga.csv` y `base_ancha.csv` |

La base indica para cada cadete y momento los ítems respondidos, si la prueba
es válida (`prueba_valida`) o completa (`prueba_completa`) y la media por
celda (`media_celda`). El análisis principal usa las pruebas válidas y el de
sensibilidad, las completas. Las parejas T0-T1 se enlazan por código idéntico
y por las marcadas con «sí» en el informe de T1.

## Opcional · Acuerdo entre dos codificaciones

```bash
python convertir_codificacion.py --xlsx codificacion_IA_piloto.xlsx --salida calificacion_seccionA_IA.csv
python acuerdo_codificadores.py --a calificacion_seccionA_humana.csv --b calificacion_seccionA_IA.csv
```

Genera `acuerdo_codificadores.xlsx`.

## Si algo falla

Cada script escribe un registro en la carpeta `logs/`. El mensaje de error
suele indicar qué archivo falta y qué paso lo genera.
