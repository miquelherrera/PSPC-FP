"""Validación y control de calidad de los datos del pipeline PSPC-FP.

En la v1 los errores de datos eran silenciosos: una calificación fuera de
rango, una columna ausente en el formulario o una respuesta de relleno pasaban
directamente al entrenamiento. Aquí se detectan y se reportan antes.
"""

from __future__ import annotations

from collections import Counter
import logging
import re

import numpy as np
import pandas as pd

from items_metadata import (
    ALL_DIMS,
    IGNORE_INDEX,
    ITEMS,
    NUM_CLASSES,
    columnas_esperadas,
)

logger = logging.getLogger("pspc.calidad")


class ErrorDeDatos(Exception):
  """Problema de datos que impide continuar de forma segura."""


# ---------------------------------------------------------------------------
# Validación estructural
# ---------------------------------------------------------------------------


def validar_columnas(df: pd.DataFrame, requeridas: list[str], origen: str):
  """Falla temprano si faltan columnas imprescindibles."""
  faltantes = [c for c in requeridas if c not in df.columns]
  if faltantes:
    raise ErrorDeDatos(
        f"{origen}: faltan columnas requeridas: {faltantes}. "
        f"Columnas presentes: {list(df.columns)[:20]}..."
    )


def auditar_cobertura_formulario(df: pd.DataFrame, origen: str) -> None:
  """Informa qué columnas del instrumento no aparecen en el archivo."""
  esperadas = set(columnas_esperadas())
  presentes = set(df.columns)
  ausentes = sorted(esperadas - presentes)
  if ausentes:
    logger.warning(
        "%s: %d columnas del instrumento no están en el archivo: %s",
        origen,
        len(ausentes),
        ausentes,
    )
  extra = sorted(presentes - esperadas)
  if extra:
    logger.debug("%s: columnas no mapeadas (metadatos u otras): %s", origen, extra)


# ---------------------------------------------------------------------------
# Validación de calificaciones
# ---------------------------------------------------------------------------


def validar_calificaciones(
    df: pd.DataFrame, dims: list[str] = ALL_DIMS, estricto: bool = True
) -> pd.DataFrame:
  """Comprueba que las notas estén en {0..NUM_CLASSES-1} o sean inactivas.

  Devuelve el DataFrame con las dimensiones convertidas a numérico. Si
  `estricto`, un valor fuera de rango detiene el proceso; si no, se convierte
  en celda inactiva y se registra.
  """
  df = df.copy()
  validos = set(range(NUM_CLASSES))

  for dim in dims:
    if dim not in df.columns:
      logger.warning("Dimensión '%s' ausente del archivo de calificaciones", dim)
      df[dim] = IGNORE_INDEX
      continue

    df[dim] = pd.to_numeric(df[dim], errors="coerce")
    activos = df[dim].notna() & (df[dim] != IGNORE_INDEX)
    fuera = df.loc[activos & ~df[dim].isin(validos)]

    if len(fuera):
      detalle = fuera[dim].value_counts().to_dict()
      msg = (
          f"'{dim}': {len(fuera)} calificaciones fuera del rango"
          f" 0-{NUM_CLASSES - 1} -> {detalle}"
      )
      if estricto:
        raise ErrorDeDatos(msg)
      logger.error("%s. Se marcan como inactivas.", msg)
      df.loc[fuera.index, dim] = np.nan

  return df


def validar_coherencia_rubrica(df: pd.DataFrame) -> None:
  """Detecta notas asignadas a dimensiones que el ítem no evalúa.

  Un valor en una celda que la rúbrica declara inactiva suele indicar un
  desplazamiento de columnas en la hoja de codificación.
  """
  incidencias = 0
  for item_id, item in ITEMS.items():
    sub = df[df["item_id"] == item_id]
    if sub.empty:
      continue
    inactivas = [d for d in ALL_DIMS if d not in item.dims_activas]
    for dim in inactivas:
      if dim not in sub.columns:
        continue
      valores = pd.to_numeric(sub[dim], errors="coerce")
      con_nota = valores.notna() & (valores != IGNORE_INDEX)
      if con_nota.any():
        incidencias += int(con_nota.sum())
        logger.warning(
            "%s: %d notas en la dimensión inactiva '%s' (posible"
            " desplazamiento de columnas)",
            item_id,
            int(con_nota.sum()),
            dim,
        )
  if incidencias == 0:
    logger.info("Coherencia rúbrica x calificaciones: sin incidencias.")


# ---------------------------------------------------------------------------
# Calidad del texto de las respuestas
# ---------------------------------------------------------------------------

_RE_PALABRA = re.compile(r"\w+", re.UNICODE)


def _es_relleno(texto: str) -> bool:
  """Heurística para detectar respuestas basura ('aaaa', 'xxx', 'no sé')."""
  limpio = re.sub(r"\[[^\]]*\]:", " ", texto).strip().lower()
  palabras = _RE_PALABRA.findall(limpio)
  if not palabras:
    return True
  # Un solo carácter repetido
  sin_espacios = re.sub(r"\s+", "", limpio)
  if len(set(sin_espacios)) <= 2 and len(sin_espacios) > 3:
    return True
  # Alta repetición de la misma palabra
  if len(palabras) >= 4:
    mas_comun = Counter(palabras).most_common(1)[0][1]
    if mas_comun / len(palabras) > 0.8:
      return True
  return limpio in {"no se", "no sé", "n/a", "na", "nada", "ninguno", "-", "."}


def auditar_respuestas(
    df: pd.DataFrame, min_caracteres: int = 15, col: str = "respuesta_estudiante"
) -> pd.DataFrame:
  """Añade banderas de calidad al DataFrame y registra un resumen."""
  df = df.copy()
  textos = df[col].astype(str)

  df["n_caracteres"] = textos.str.len()
  df["n_palabras"] = textos.apply(lambda t: len(_RE_PALABRA.findall(t)))
  df["flag_corta"] = df["n_caracteres"] < min_caracteres
  df["flag_relleno"] = textos.apply(_es_relleno)
  df["flag_revisar"] = df["flag_corta"] | df["flag_relleno"]

  n_corta = int(df["flag_corta"].sum())
  n_relleno = int(df["flag_relleno"].sum())
  logger.info(
      "Calidad textual: %d respuestas cortas (<%d car.), %d posibles rellenos,"
      " sobre %d registros (mediana %d palabras)",
      n_corta,
      min_caracteres,
      n_relleno,
      len(df),
      int(df["n_palabras"].median()) if len(df) else 0,
  )
  if n_corta or n_relleno:
    muestra = df.loc[df["flag_revisar"], ["codigo", "item_id"]].head(10)
    logger.debug("Ejemplos a revisar:\n%s", muestra.to_string(index=False))
  return df


# ---------------------------------------------------------------------------
# Reporte de distribución
# ---------------------------------------------------------------------------


def reporte_distribucion(df: pd.DataFrame, dims: list[str] = ALL_DIMS) -> dict:
  """Resume N, distribución de clases y desbalance por dimensión."""
  reporte: dict[str, dict] = {}
  logger.info("=" * 70)
  logger.info("REPORTE DE DISTRIBUCIÓN DE CLASES")
  logger.info("=" * 70)

  for dim in dims:
    if dim not in df.columns:
      continue
    valores = pd.to_numeric(df[dim], errors="coerce")
    activos = valores[(valores.notna()) & (valores != IGNORE_INDEX)]
    if activos.empty:
      logger.warning("  %-14s sin datos etiquetados", dim)
      reporte[dim] = {"n": 0}
      continue

    dist = activos.astype(int).value_counts().sort_index()
    pct = (dist / dist.sum() * 100).round(1)
    ausentes = [c for c in range(NUM_CLASSES) if c not in dist.index]
    reporte[dim] = {
        "n": int(dist.sum()),
        "distribucion": {int(k): int(v) for k, v in dist.items()},
        "porcentajes": {int(k): float(v) for k, v in pct.items()},
        "clases_ausentes": ausentes,
        "clase_mayoritaria_pct": float(pct.max()),
    }
    detalle = " ".join(f"{c}:{n}({pct[c]}%)" for c, n in dist.items())
    logger.info("  %-14s N=%-4d %s", dim, int(dist.sum()), detalle)
    if ausentes:
      logger.warning(
          "    -> clases sin ejemplos: %s. El QWK será inestable y el modelo"
          " nunca podrá predecirlas.",
          ausentes,
      )
    if pct.max() > 80:
      logger.warning(
          "    -> desbalance severo (%.1f%% en una sola clase). Considera"
          " class_weights o agrupar niveles.",
          pct.max(),
      )
  logger.info("=" * 70)
  return reporte


def reporte_cobertura(df: pd.DataFrame) -> dict:
  """Cuántos estudiantes e ítems hay y cuántas respuestas faltan."""
  n_est = df["codigo"].nunique()
  n_items = df["item_id"].nunique()
  esperado = n_est * len(ITEMS)
  cobertura = len(df) / esperado * 100 if esperado else 0.0

  logger.info(
      "Cobertura: %d estudiantes x %d ítems del instrumento = %d respuestas"
      " esperadas; hay %d (%.1f%%).",
      n_est,
      len(ITEMS),
      esperado,
      len(df),
      cobertura,
  )

  faltan = df.groupby("item_id")["codigo"].nunique()
  incompletos = faltan[faltan < n_est]
  if len(incompletos):
    logger.warning(
        "Ítems con respuestas faltantes:\n%s",
        (n_est - incompletos).to_string(),
    )

  items_no_vistos = sorted(set(ITEMS) - set(df["item_id"].unique()))
  if items_no_vistos:
    logger.warning(
        "Ítems del instrumento sin ninguna respuesta: %s", items_no_vistos
    )

  return {
      "n_estudiantes": int(n_est),
      "n_items_presentes": int(n_items),
      "n_registros": int(len(df)),
      "cobertura_pct": round(cobertura, 2),
      "items_sin_respuestas": items_no_vistos,
  }
