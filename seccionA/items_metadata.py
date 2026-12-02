"""Fuente única de verdad del instrumento PSPC-FP (Sección A) — v2.1.

ACTUALIZADO contra las fuentes autorizadas
------------------------------------------
* `Rubrica_Aplicada_SeccionA.docx` (tabla resumen de la sección 3)
* `Codificacion_IA_SeccionA_Piloto.xlsx` (hoja «Leyenda y estructura» y la
  cabecera real de la matriz codificada del piloto)
* `PSPC_FP_T0_v3.html` (enunciados y campos reales del formulario)

Las tres coinciden entre sí. `Esquema_rúbrica.docx` discrepa en un punto
(omite Supuestos en A-IV.2) y no se ha seguido.

DISCREPANCIAS DETECTADAS — requieren decisión del equipo
--------------------------------------------------------
1. A-IV.2 · Supuestos: activa según la rúbrica aplicada, la leyenda del libro
   de codificación y la matriz; ausente en `Esquema_rúbrica.docx`. Además, en
   el piloto quedó SIN CODIFICAR en 181 de 186 casos (97%). Se marca activa
   pero con `sin_datos_piloto`, y el pipeline la excluye del entrenamiento.
2. A-I.2 se puntúa con CLAVE OBJETIVA (H/I), no con la rúbrica analítica. No
   debe pasar por el transformer: se califica de forma determinista.
3. La tabla de conversión de A-I.2 pondera «calidad de la reescritura», pero
   el formulario NO recoge ese campo (solo seis radios H/I). La conversión
   implementada usa únicamente aciertos.
4. Las descripciones de «Tarea» de la rúbrica aplicada NO coinciden con los
   enunciados reales del formulario en A-III.1, A-IV.1, A-V.2, A-VI.1, A-VI.2
   y A-VI.3; y describen cuatro afirmaciones en A-II.2 cuando el formulario
   recoge tres. Los `prompt` de este módulo se han tomado del FORMULARIO, que
   es lo que el cadete efectivamente respondió.

La Sección A es IDÉNTICA en el piloto (v2) y en T0 (v3): mismos enunciados,
mismos ids de campo y mismas columnas exportadas. La transferencia del modelo
entre ambos momentos es válida a nivel de contenido.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Dimensiones de la rúbrica y escala
# ---------------------------------------------------------------------------

ALL_DIMS: list[str] = [
    "claridad",
    "evidencia",
    "supuestos",
    "alternativas",
    "razonamiento",
    "metacognicion",
]

# Escala ordinal de la rúbrica (0-3). NIVELES es solo para reportes legibles.
# Abreviaturas tal como aparecen en el libro de codificación del piloto.
ABREV_DIMS: dict[str, str] = {
    "Clar.": "claridad",
    "Evid.": "evidencia",
    "Sup.": "supuestos",
    "Alt.": "alternativas",
    "Raz.": "razonamiento",
    "Meta.": "metacognicion",
}

NUM_CLASSES: int = 4
# Descriptores literales de la rúbrica analítica aplicada.
NIVELES: dict[int, str] = {
    0: "Ausente",
    1: "Incipiente",
    2: "En desarrollo",
    3: "Consolidado",
}

# Valor centinela para celdas inactivas (dimensión no aplicable a ese ítem).
# Coincide con el ignore_index por defecto de nn.CrossEntropyLoss.
IGNORE_INDEX: int = -100


@dataclass(frozen=True)
class Item:
  """Definición completa de un ítem del instrumento."""

  item_id: str
  constructo: str
  enunciado: str  # texto largo, para el informe humano
  prompt: str  # texto corto, es lo que consume el encoder
  campos: list[tuple[str, str]]  # (etiqueta visible, columna del formulario)
  dims_activas: list[str] = field(default_factory=list)
  # Dimensiones formalmente activas pero sin datos utilizables en el piloto.
  dims_sin_datos_piloto: list[str] = field(default_factory=list)
  # True si el ítem se puntúa con clave objetiva, no con la rúbrica analítica.
  clave_objetiva: bool = False

  def __post_init__(self):
    desconocidas = set(self.dims_activas) - set(ALL_DIMS)
    if desconocidas:
      raise ValueError(
          f"{self.item_id}: dimensiones no reconocidas: {sorted(desconocidas)}"
      )
    if not self.dims_activas:
      raise ValueError(f"{self.item_id}: no tiene dimensiones activas")
    if not self.campos:
      raise ValueError(f"{self.item_id}: no tiene campos")
    huerfanas = set(self.dims_sin_datos_piloto) - set(self.dims_activas)
    if huerfanas:
      raise ValueError(
          f"{self.item_id}: dims_sin_datos_piloto no activas: {sorted(huerfanas)}"
      )

  @property
  def dims_entrenables(self) -> list[str]:
    """Dimensiones que el modelo puede aprender con los datos del piloto."""
    if self.clave_objetiva:
      return []
    return [d for d in self.dims_activas if d not in self.dims_sin_datos_piloto]

  @property
  def puntaje_maximo(self) -> int:
    return len(self.dims_activas) * (NUM_CLASSES - 1)


# ---------------------------------------------------------------------------
# Registro de ítems
# ---------------------------------------------------------------------------

ITEMS: dict[str, Item] = {
    it.item_id: it
    for it in [
        Item(
            item_id="A-I.1",
            constructo="Interpretación",
            enunciado=(
                "Norma: 'Durante el servicio, los efectivos deberán mantener"
                " una actitud razonable de cooperación con la ciudadanía,"
                " salvo que circunstancias excepcionales lo desaconsejen.'"
                " ¿Cuál lectura es más sólida y por qué? ¿Qué expresión genera"
                " ambigüedad?"
            ),
            prompt=(
                "Norma sobre actitud razonable de cooperación en servicio."
                " Identificar la lectura más sólida y la expresión ambigua."
            ),
            campos=[
                ("Opción elegida", "AI1_opcion"),
                ("Justificación", "AI1_justificacion"),
            ],
            dims_activas=["claridad", "evidencia", "razonamiento"],
        ),
        # CONFIRMADO contra la rúbrica y el libro de codificación: única
        # dimensión activa = Razonamiento, y se puntúa con clave objetiva.
        Item(
            item_id="A-I.2",
            constructo="Interpretación",
            enunciado=(
                "Hechos observables vs. inferencias: clasificar seis"
                " afirmaciones extraídas de un fragmento de informe como hecho"
                " observable (H) o inferencia (I)."
            ),
            prompt=(
                "Clasificar seis afirmaciones de un informe policial como"
                " hecho observable (H) o inferencia (I)."
            ),
            campos=[
                ("HI1", "AI2_hi1"),
                ("HI2", "AI2_hi2"),
                ("HI3", "AI2_hi3"),
                ("HI4", "AI2_hi4"),
                ("HI5", "AI2_hi5"),
                ("HI6", "AI2_hi6"),
            ],
            dims_activas=["razonamiento"],
            clave_objetiva=True,
        ),
        Item(
            item_id="A-I.3",
            constructo="Interpretación",
            enunciado=(
                "Testimonio coloquial con referencias ambiguas. Identifique"
                " elementos a verificar y explique por qué."
            ),
            prompt=(
                "Testimonio con referencias ambiguas. Identificar elementos a"
                " verificar y por qué requieren verificación."
            ),
            campos=[
                ("a) Elementos a verificar", "AI3a"),
                ("b) Explicación", "AI3b"),
            ],
            dims_activas=["claridad", "evidencia", "razonamiento"],
        ),
        Item(
            item_id="A-II.1",
            constructo="Análisis",
            enunciado=(
                "Mapeo de argumento institucional: delitos vs patrullajes."
            ),
            prompt=(
                "Mapeo argumental: delitos vs patrullajes. Conclusión,"
                " premisas, supuestos y evaluación lógica."
            ),
            campos=[
                ("a) Conclusión", "AII1a"),
                ("b) Premisas", "AII1b"),
                ("c) Supuesto implícito", "AII1c"),
                ("d) Evaluación", "AII1d"),
            ],
            dims_activas=[
                "claridad",
                "evidencia",
                "supuestos",
                "razonamiento",
            ],
        ),
        Item(
            item_id="A-II.2",
            constructo="Análisis",
            enunciado=(
                "Identifique la idea implícita en tres afirmaciones"
                " cotidianas."
            ),
            prompt=(
                "Identificar supuestos implícitos en afirmaciones policiales"
                " cotidianas."
            ),
            campos=[
                ("Afirmación 1", "AII2_af1"),
                ("Afirmación 2", "AII2_af2"),
                ("Afirmación 3", "AII2_af3"),
            ],
            dims_activas=["supuestos", "razonamiento"],
        ),
        Item(
            item_id="A-II.3",
            constructo="Análisis",
            enunciado=(
                "Debate sobre presencia nocturna: tipos de razón y problema"
                " lógico."
            ),
            prompt=(
                "Debate de presencia nocturna: tipos de razón y falacia de"
                " autoridad."
            ),
            campos=[
                ("a) Tipos de razón", "AII3a"),
                ("b) Problema argumento C", "AII3b"),
            ],
            dims_activas=["claridad", "razonamiento"],
        ),
        Item(
            item_id="A-III.1",
            constructo="Evaluación",
            enunciado=(
                "Testimonios contradictorios. Evalúe credibilidad y factores."
            ),
            prompt=(
                "Evaluar credibilidad de testimonios contradictorios (15m vs"
                " 40m)."
            ),
            campos=[
                ("Opción", "AIII1_opcion"),
                ("Justificación", "AIII1_just"),
            ],
            dims_activas=["claridad", "evidencia", "razonamiento"],
        ),
        Item(
            item_id="A-III.2",
            constructo="Evaluación",
            enunciado=(
                "Jerarquice fuentes de información y defina 4 criterios."
            ),
            prompt=(
                "Jerarquizar fuentes (WhatsApp, colega, comandante) y definir"
                " criterios de credibilidad."
            ),
            campos=[
                ("a) Jerarquización y justificación", "AIII2a"),
                ("b) Criterios", "AIII2b"),
            ],
            dims_activas=["claridad", "evidencia", "razonamiento"],
        ),
        Item(
            item_id="A-III.3",
            constructo="Evaluación",
            enunciado=(
                "Detección de falacias y estereotipos. Reescriba el argumento."
            ),
            prompt=(
                "Detectar falacias y reescribir argumento eliminando"
                " estereotipos."
            ),
            campos=[("Análisis y reescritura", "AIII3")],
            dims_activas=["claridad", "alternativas", "razonamiento"],
        ),
        Item(
            item_id="A-IV.1",
            constructo="Inferencia",
            enunciado=(
                "Operativo y tasas base. Problema de ignorar probabilidades."
            ),
            prompt=(
                "Razonamiento con descripción general vs específica y tasas"
                " base en operativos."
            ),
            campos=[
                ("a) Problema", "AIV1a"),
                ("b) Elementos adicionales", "AIV1b"),
                ("c) Descripción específica", "AIV1c"),
            ],
            dims_activas=[
                "claridad",
                "supuestos",
                "razonamiento",
                "metacognicion",
            ],
        ),
        Item(
            item_id="A-IV.2",
            constructo="Inferencia",
            enunciado=(
                "Pico de incidentes en marzo: explicaciones alternativas."
            ),
            prompt=(
                "Generar al menos 4 hipótesis alternativas ante pico de"
                " incidentes en marzo."
            ),
            campos=[("Hipótesis alternativas", "AIV2")],
            # Supuestos RETIRADA por decisión del equipo (ver DIMS_RETIRADAS).
            dims_activas=["evidencia", "alternativas", "razonamiento"],
        ),
        Item(
            item_id="A-IV.3",
            constructo="Inferencia",
            enunciado=(
                "Integración de contraevidencia y actualización de hipótesis."
            ),
            prompt=(
                "Reinterpretar sospecha inicial tras contraevidencia del"
                " administrador."
            ),
            campos=[
                ("a) Información nueva", "AIV3a"),
                ("b) Reinterpretación", "AIV3b"),
            ],
            dims_activas=["claridad", "razonamiento", "metacognicion"],
        ),
        Item(
            item_id="A-V.1",
            constructo="Explicación",
            enunciado="Justificación de detención preventiva y liberación.",
            prompt=(
                "Justificación técnica y legal de detención preventiva y"
                " liberación posterior."
            ),
            campos=[("Justificación", "AV1")],
            dims_activas=["claridad", "evidencia", "razonamiento"],
        ),
        Item(
            item_id="A-V.2",
            constructo="Explicación",
            enunciado=(
                "Procedimiento técnico ante disparos y vehículo sin placas."
            ),
            prompt=(
                "Procedimiento técnico ante reporte de disparos y vehículo sin"
                " placas."
            ),
            campos=[("Procedimiento", "AV2")],
            dims_activas=["claridad", "razonamiento"],
        ),
        Item(
            item_id="A-V.3",
            constructo="Explicación",
            enunciado=(
                "Elección entre ingresar de inmediato o esperar refuerzos."
            ),
            prompt=(
                "Justificar elección operativa entre ingresar de inmediato o"
                " solicitar refuerzos."
            ),
            campos=[("Elección y fundamentación", "AV3")],
            dims_activas=[
                "claridad",
                "alternativas",
                "razonamiento",
                "metacognicion",
            ],
        ),
        Item(
            item_id="A-VI.1",
            constructo="Autorregulación",
            enunciado="Detección y mitigación del sesgo de confirmación.",
            prompt=(
                "Detección de sesgo de confirmación al revisar grabaciones y"
                " cómo corregirlo."
            ),
            campos=[
                ("a) Qué ocurre", "AVI1a"),
                ("b) Señales", "AVI1b"),
                ("c) Acciones", "AVI1c"),
            ],
            dims_activas=["razonamiento", "metacognicion"],
        ),
        Item(
            item_id="A-VI.2",
            constructo="Autorregulación",
            enunciado=(
                "Autoevaluación crítica de un informe policial redactado."
            ),
            prompt=(
                "Cinco preguntas críticas de autoevaluación al redactar un"
                " informe policial."
            ),
            campos=[("5 preguntas de revisión", "AVI2")],
            dims_activas=["razonamiento", "metacognicion"],
        ),
        Item(
            item_id="A-VI.3",
            constructo="Autorregulación",
            enunciado=(
                "Reconocer cuándo aplazar una decisión por cierre prematuro."
            ),
            prompt=(
                "Reconocer cuándo aplazar una decisión ante presión y cierre"
                " cognitivo prematuro."
            ),
            campos=[
                ("a) Señales", "AVI3a"),
                ("b) Espera vs retraso", "AVI3b"),
                ("c) Justificación", "AVI3c"),
            ],
            dims_activas=[
                "alternativas",
                "razonamiento",
                "metacognicion",
            ],
        ),
    ]
}


# ---------------------------------------------------------------------------
# Dimensiones retiradas de la rúbrica
# ---------------------------------------------------------------------------

# Celdas (ítem, dimensión) que el libro de codificación del piloto todavía
# contiene como columna pero que YA NO forman parte de la rúbrica. El
# conversor las descarta con aviso en lugar de fallar por discrepancia
# estructural. No borrar esta tabla: documenta por qué el libro histórico
# tiene una columna más que la rúbrica vigente.
DIMS_RETIRADAS: dict[tuple[str, str], str] = {
    ("A-IV.2", "supuestos"): (
        "Retirada el 2026-08-25. La tarea corresponde a las subdestrezas de"
        " Inferencia de Facione (conjecturing alternatives + querying"
        " evidence); la identificación de supuestos pertenece a Análisis y ya"
        " se evalúa en A-II.1 y A-II.2. Empíricamente quedó sin codificar en"
        " 180/185 casos del piloto. A-IV.2 pasa de 12 a 9 puntos."
    ),
}


# ---------------------------------------------------------------------------
# Clave objetiva de A-I.2
# ---------------------------------------------------------------------------

# Clave CONFIRMADA por el equipo (revisada de nuevo en nov. 2026 contra el
# enunciado del ítem): el informe dice "saliendo apresuradamente" (no
# "huyendo"); "claramente nervioso", "trataba de ocultar información" y "se
# dirigía a cometer un nuevo delito" son interpretaciones; la afirmación 6
# está reformulada en términos verificables.
CLAVE_AI2: dict[str, str] = {
    "AI2_hi1": "H",  # "A las 22:47 se observó a un hombre salir del local."
    "AI2_hi2": "H",  # estatura aproximada y leva oscura
    "AI2_hi3": "I",  # "Salía huyendo del local."
    "AI2_hi4": "I",  # "estaba alterado y trataba de ocultar información"
    "AI2_hi5": "I",  # "Se dirigía a cometer un nuevo delito."
    "AI2_hi6": "H",  # bolsa con objetos de procedencia no verificada
}


def convertir_aciertos_ai2(aciertos: int) -> int:
  """Tabla de conversión aciertos -> puntuación 0-3 (rúbrica aplicada).

  ADVERTENCIA: la rúbrica pondera además la calidad de la reescritura del
  fragmento, pero el formulario NO recoge ese campo (solo seis radios H/I).
  Esta conversión usa únicamente los aciertos de clasificación; si se añade
  la reescritura al instrumento, hay que revisar esta función.
  """
  if aciertos <= 1:
    return 0
  if aciertos <= 3:
    return 1
  if aciertos == 4:
    return 2
  return 3


# ---------------------------------------------------------------------------
# Utilidades compartidas por todo el pipeline
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Regla de validez de la Sección A (decidida en noviembre de 2026)
# ---------------------------------------------------------------------------
# Fundamento:
#   * Puntuación con ítems ausentes: la media de los ítems respondidos se
#     considera aceptable si falta como máximo el 20 % de los ítems
#     (Downey y King, 1998). Con 18 ítems, al menos 15 respondidos.
#   * Un ítem en blanco NO se califica con 0: el 0 es el nivel más bajo de la
#     rúbrica («Ausente» como calidad de respuesta) y confundirlo con «sin
#     respuesta» sesga las puntuaciones y el entrenamiento. Se trata como dato
#     ausente.
#   * A-I.2 (seis afirmaciones H/I con tabla de conversión pensada para seis)
#     solo cuenta como respondido si se clasifican las SEIS afirmaciones; con
#     menos, la nota no es comparable y el ítem se trata como ausente.
# La puntuación principal es la media por celda (0 a 3) de los ítems
# respondidos; el total prorrateado (media por celda x 50) es solo referencia.

N_ITEMS_SECCION_A = 18
MIN_ITEMS_PRUEBA_VALIDA = 15


def normalizar_marca_ai2(valor) -> str | None:
  """Normaliza la marca de un radio de A-I.2 a 'H', 'I' o None (sin marcar)."""
  if valor is None:
    return None
  txt = str(valor).strip().upper()
  if not txt or txt in {"NAN", "NONE", "<NA>", "-"}:
    return None
  if txt.startswith("H"):
    return "H"
  if txt.startswith("I"):
    return "I"
  return None


def item_respondido(row, item_id: str) -> bool:
  """Indica si el cadete respondió el ítem, según la regla de validez.

  Ítems abiertos: respondido si tiene algún texto en sus campos.
  Ítems de clave objetiva (A-I.2): respondido solo si están marcadas TODAS
  sus afirmaciones.
  """
  item = ITEMS[item_id]
  if item.clave_objetiva:
    return all(normalizar_marca_ai2(row.get(col)) is not None for col in CLAVE_AI2)
  return bool(ensamblar_respuesta(row, item))


def items_respondidos(row) -> list[str]:
  """Lista de ítems respondidos por un cadete (fila de respuestas crudas)."""
  return [iid for iid in ITEMS if item_respondido(row, iid)]


def estado_prueba(n_items_respondidos: int) -> str:
  """'completa' (18), 'valida' (15 a 17) o 'no_valida' (menos de 15)."""
  if n_items_respondidos >= N_ITEMS_SECCION_A:
    return "completa"
  if n_items_respondidos >= MIN_ITEMS_PRUEBA_VALIDA:
    return "valida"
  return "no_valida"




def ensamblar_respuesta(row, item: Item) -> str:
  """Concatena los campos de un ítem en el formato canónico.

  Esta función es la ÚNICA forma autorizada de construir el texto de la
  respuesta. Usarla en consolidación, entrenamiento e inferencia garantiza que
  el modelo vea exactamente el mismo formato en las tres fases.
  """
  partes = []
  for etiqueta, col in item.campos:
    valor = row.get(col, "")
    valor = "" if valor is None else str(valor).strip()
    if valor and valor.lower() not in {"nan", "none", "<na>"}:
      partes.append(f"[{etiqueta}]: {valor}")
  return "\n".join(partes)


def construir_prompt(item_id: str) -> str:
  """Texto de contexto que se pasa como primer segmento al tokenizador."""
  item = ITEMS.get(item_id)
  contexto = item.prompt if item else f"Ítem {item_id}"
  return f"Ítem {item_id}: {contexto}"


def columnas_esperadas() -> list[str]:
  """Todas las columnas de respuesta que debería traer un formulario."""
  cols = []
  for item in ITEMS.values():
    cols.extend(col for _, col in item.campos)
  return cols


def items_para_transformer() -> list[str]:
  """Ítems que califica el modelo neuronal (excluye los de clave objetiva)."""
  return [k for k, it in ITEMS.items() if not it.clave_objetiva]


def items_clave_objetiva() -> list[str]:
  return [k for k, it in ITEMS.items() if it.clave_objetiva]


def celdas_excluidas_entrenamiento() -> list[tuple[str, str]]:
  """Pares (ítem, dimensión) activos que no pueden entrenarse con el piloto."""
  fuera = []
  for k, it in ITEMS.items():
    for d in it.dims_sin_datos_piloto:
      fuera.append((k, d))
  return fuera


def resumen_instrumento() -> str:
  """Resumen legible para el log de arranque."""
  activas = sum(len(i.dims_activas) for i in ITEMS.values())
  entrenables = sum(len(i.dims_entrenables) for i in ITEMS.values())
  total = sum(i.puntaje_maximo for i in ITEMS.values())
  lineas = [
      f"Instrumento: {len(ITEMS)} ítems | {len(ALL_DIMS)} dimensiones |"
      f" escala 0-{NUM_CLASSES - 1}",
      f"Celdas activas: {activas} | entrenables con el piloto: {entrenables}"
      f" | puntaje máximo total: {total}",
  ]
  for dim in ALL_DIMS:
    n = sum(1 for i in ITEMS.values() if dim in i.dims_activas)
    lineas.append(f"  - {dim:<14} activa en {n:>2} ítems")
  if items_clave_objetiva():
    lineas.append(
        f"Clave objetiva (fuera del transformer): {items_clave_objetiva()}"
    )
  if celdas_excluidas_entrenamiento():
    lineas.append(
        f"Activas sin datos en el piloto: {celdas_excluidas_entrenamiento()}"
    )
  return "\n".join(lineas)


if __name__ == "__main__":
  print(resumen_instrumento())
