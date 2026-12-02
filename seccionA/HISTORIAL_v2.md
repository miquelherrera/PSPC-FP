# Pipeline PSPC-FP v2

Calificación automática de la Sección A del instrumento PSPC-FP con un
encoder BETO multitarea (una cabeza por dimensión de la rúbrica).

## Estructura

| Archivo | Rol |
|---|---|
| `items_metadata.py` | **Fuente única de verdad**: ítems, campos, enunciados, dimensiones activas, clave de A-I.2 |
| `convertir_codificacion.py` | Libro de codificación (matriz ancha .xlsx) → CSV largo |
| `calificar_ai2.py` | Calificación determinista de A-I.2 por clave objetiva |
| `config.py` | Configuración centralizada (YAML / CLI / entorno), logging, semillas |
| `calidad_datos.py` | Validaciones y reportes de calidad |
| `modelo.py` | Arquitectura `MultiHeadBETO` y `PSPCDataset` compartidos |
| `consolidar_v2.py` | Formularios individuales → matriz consolidada |
| `preparar_entrenamiento_v2.py` | Textos + calificaciones → gold standard |
| `entrenamiento_v2.py` | Entrenamiento, validación cruzada, métricas |
| `predecir_v2.py` | Inferencia sobre la cohorte + cola de revisión humana |
| `config_piloto.yaml`, `config_t0.yaml` | Configuración para el piloto y para T0 |

## Uso

Las instrucciones de uso están en **GUIA_PASO_A_PASO.md**. Este README
documenta las decisiones técnicas y el historial de cambios.

Cualquier parámetro se puede sobrescribir sin tocar el YAML:

```bash
python entrenamiento_v2.py --config config_piloto.yaml --epochs 10 --cv-completa true
PSPC_BATCH_SIZE=8 python entrenamiento_v2.py --config config_piloto.yaml
```

Precedencia: **CLI > variables de entorno > YAML > valores por defecto**.

## Bugs de la v1 corregidos

1. **Mapeo de ítems triplicado y divergente.** El ítem `A-I.2` estaba en el
   dataset de entrenamiento pero no en `consolidar.py`: el modelo aprendía un
   ítem que nunca se le pedía calificar.
2. **Train/serve skew en las etiquetas de campo.** `preparar_entrenamiento.py`
   escribía `[a) Orden]:` y `[a) Elementos]:` donde `consolidar.py` escribía
   `[a) Jerarquización y justificación]:` y `[a) Elementos a verificar]:`. El
   modelo veía cadenas distintas en entrenamiento y en inferencia.
3. **Nombre de archivo inconsistente.** `consolidar.py` escribía
   `matriz_consolidada_709.csv`; `predecir.py` leía `consolidado.csv`.
4. **`loss = 0.0` como float.** Si un batch no tenía ninguna etiqueta activa,
   `loss.backward()` fallaba con `AttributeError`. Además, la comprobación
   `torch.isnan(dim_loss)` llegaba tarde: el NaN ya había contaminado el
   grafo.
5. **Validación cruzada aparente.** `next(gkf.split(...))` entrenaba **un solo
   fold** de cinco y su métrica se reportaba como si fuera validación cruzada.
6. **QWK sin `labels` fijas.** Si el batch de validación no contenía las cuatro
   clases, el kappa se calculaba sobre un espacio distinto y no era comparable
   entre épocas. Y una dimensión sin varianza en el gold standard devolvía
   `nan`/`0.0`, hundiendo el promedio y provocando que se descartaran
   checkpoints buenos.
7. **`fillna(-100)` indiscriminado.** Una celda que el codificador olvidó
   rellenar quedaba indistinguible de una dimensión que la rúbrica no evalúa.
8. **Solo se leía la primera fila de cada archivo** (`df.iloc[0]`): un
   formulario con varios envíos perdía todos menos uno, en silencio.
9. **Desduplicación no reproducible.** `keep="last"` sobre el orden de `glob`
   depende del sistema de archivos. Ahora desempata por marca temporal.
10. **`MultiHeadBETO` definida dos veces** con firmas distintas (con y sin
    dropout), una en entrenamiento y otra en inferencia.
11. **Excepciones tragadas** en `leer_archivo`: los archivos ilegibles
    desaparecían sin dejar rastro en el conteo final.
12. **`truncation=True` truncaba indistintamente**; ahora
    `truncation="only_second"` protege el enunciado del ítem y se avisa del
    porcentaje de respuestas truncadas.

## Mejoras funcionales

- Semillas fijas y configuración serializada en el checkpoint → reproducible.
- Early stopping, AMP (mixed precision), acumulación de gradiente.
- Pesos de clase por dimensión, con recorte a [0.2, 5.0] para que una clase de
  dos ejemplos no desestabilice el entrenamiento.
- Learning rates discriminativos: encoder `2e-5`, cabezas nuevas `1e-4`.
- Tokenización cacheada una sola vez (no una por época).
- Métricas ampliadas: QWK, macro-F1, exactitud, **exactitud adyacente (±1)**,
  matrices de confusión y exactitud por ítem y constructo.
- Inferencia con **entropía normalizada** además de probabilidad máxima, y
  **cola de revisión humana** con las celdas por debajo del umbral.
- Salidas agregadas por estudiante y por constructo, que es lo que se necesita
  para devolver resultados.

## Corrección de la rúbrica (revisión contra las fuentes oficiales)

Contrastado con `Rubrica_Aplicada_SeccionA.docx`, la hoja «Leyenda y
estructura» del libro de codificación y el propio formulario:

- **A-I.2 tiene una sola dimensión activa (Razonamiento) y clave objetiva.**
  La suposición anterior (`evidencia` + `razonamiento`) era incorrecta. Ahora
  el ítem sale del flujo neuronal y se califica con `calificar_ai2.py`.
- **A-IV.2 pierde Supuestos por decisión del equipo** (25-08-2026): queda en
  Evid. + Alt. + Raz., 9 puntos. La tarea corresponde a las subdestrezas de
  Inferencia de Facione y Supuestos ya se evalúa en los ítems de Análisis.
  El motivo queda registrado en `DIMS_RETIRADAS`, y el conversor descarta esa
  columna del libro histórico con aviso en lugar de fallar.
- **Las 51 celdas activas declaradas coinciden exactamente** con las 51 que
  codifica el libro del piloto. `convertir_codificacion.py` verifica esta
  correspondencia en cada ejecución y falla si divergen.

## Hallazgos sobre los datos del piloto (n=185)

- **A-IV.2 / Supuestos estaba sin codificar en 180 de 185 casos (97%).** Ya
  retirada de la rúbrica; la columna del libro histórico se descarta.
- La última fila del libro lleva la etiqueta `MEDIA` en la columna de código y
  está vacía. Se descarta automáticamente para que no entre como participante.
- Cinco códigos llevan el sufijo `_b`, presumiblemente reintentos. Se auditan
  pero no se modifican: es decisión del equipo.
- 358 celdas activas sin codificar en total (además de A-IV.2/Supuestos), entre
  el 1% y el 4% por ítem. Ahora se excluyen de la pérdida en lugar de
  confundirse con «no aplica».
- Ninguna calificación fuera del rango 0-3. Las cuatro clases están presentes
  en todas las dimensiones; la más desbalanceada es `alternativas` (40.6% en 0).

## Piloto (v2) frente a T0 (v3)

La Sección A es **idéntica**: mismos enunciados (similitud 1.00 en los 18
ítems), mismos `id` de campo y mismas columnas exportadas. Entrenar con el
piloto y calificar T0 es válido a nivel de contenido. Diferencias reales:

- v3 elimina la Sección B (disposiciones, `BI1`–`BVII3`).
- **El código de participante cambia de 6 a 10 caracteres** (v3 lo genera a
  partir de apellidos, día, mes y nombre). Los códigos del piloto y los de T0
  no son comparables: no se pueden enlazar los mismos sujetos entre momentos.
- **Ambos formularios exportan `momento:'T0'` y `grupo:'Piloto'` fijos.** Los
  archivos de T0 saldrán etiquetados como «Piloto» y los del piloto como «T0».
  Conviene corregirlo en el HTML antes de aplicar T0, o la procedencia de cada
  archivo dependerá solo de en qué carpeta se guardó.

## Discrepancias documentales a resolver

- RESUELTO: las descripciones de «Tarea» se han reescrito desde el formulario
  en `Rubrica_Aplicada_SeccionA_v2.docx`. Seis ítems tenían la tarea cambiada
  (A-I.2, A-III.1, A-IV.1, A-V.2, A-VI.1, A-VI.2) y tres diferían en detalles
  de cantidad (A-I.3, A-II.2, A-IV.3). Las dimensiones activas se verificaron
  ítem por ítem y son correctas.
- PENDIENTE: verificar con los codificadores si trabajaron desde el documento
  antiguo, en particular en A-IV.1 (podría haberse penalizado un cálculo que
  el ítem nunca pidió) y A-I.2 (una reescritura que el formulario no recoge).
- La tabla de conversión de A-I.2 pondera «calidad de la reescritura», pero el
  formulario **no recoge la reescritura**: solo los seis radios H/I. La
  conversión implementada usa únicamente aciertos (0-1→0, 2-3→1, 4→2, 5-6→3).

## Validación pendiente antes de usar en producción

- **Confirmar la clave de A-I.2.** `CLAVE_AI2` propone H,H,I,I,I,H a partir del
  fragmento del informe. Ejecuta `calificar_ai2.py --auditar-clave` sobre el
  piloto: si una afirmación la acierta menos del 25%, la clave puede estar
  invertida.
- Decidir qué hacer con A-IV.2 / Supuestos: completar la codificación del
  piloto o retirarla formalmente de la rúbrica.
- Reentrenar desde cero: los checkpoints v1 usaban etiquetas de campo
  distintas y una máscara de rúbrica incorrecta.

## Nota metodológica

El QWK contra un único codificador humano mide acuerdo con **ese** codificador,
no validez de la medida. Para publicar, conviene reportar además la
fiabilidad inter-codificador humana como techo de referencia: un QWK máquina-
humano de 0.70 significa cosas muy distintas si el acuerdo humano-humano es
0.85 o si es 0.65.


## Cambios de noviembre de 2026

- El entrenamiento usa la **codificación humana** (Carlos Castro). La
  codificación IA queda como segundo codificador para medir el acuerdo
  (`acuerdo_codificadores.py`): QWK global 0.79, entre 0.72 y 0.81 por
  dimensión, r = 0.92 en el puntaje total.
- Dos archivos de configuración (`config_piloto.yaml`, `config_t0.yaml`)
  sustituyen a `config.yaml`, de modo que cada comando solo lleva `--config`.
- `consolidar_v2.py` guarda además `<nombre>_crudas.csv` con las columnas
  originales del formulario (una fila por participante). Lo usan
  `preparar_entrenamiento_v2.py` y `calificar_ai2.py`.
- `preparar_entrenamiento_v2.py` excluye a los participantes con envíos
  repetidos (códigos con sufijo `_b`, `_c` en el libro) y ya no informa A-I.2
  como calificación huérfana.
- Dos valores fuera de rango en el libro de codificación (A-II.1,
  razonamiento = 11; A-III.1, razonamiento = 4) se tratan como celdas sin
  codificar. Conviene corregirlos en el Excel.
