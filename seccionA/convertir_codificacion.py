"""Convierte el libro de codificación (matriz ancha) al formato largo.

POR QUÉ EXISTE ESTE SCRIPT
--------------------------
El pipeline asumía un CSV largo `calificacion_seccionA_IA.csv` con columnas
`codigo, item, claridad, ...`. La codificación real
(`Codificacion_IA_SeccionA_Piloto.xlsx`) es una MATRIZ ANCHA con dos filas de
cabecera (ítem y abreviatura de dimensión), columnas de subtotales
intercaladas y una fila final de medias. Ese CSV largo tenía que producirse a
mano, que es exactamente donde se cuelan los desplazamientos de columna.

Este script lo genera de forma reproducible y verifica que la estructura de
la matriz coincida con la rúbrica declarada en `items_metadata`.

Uso:
    python convertir_codificacion.py --xlsx Codificacion_IA_SeccionA_Piloto.xlsx
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from config import configurar_logging
from items_metadata import (
    ABREV_DIMS,
    ALL_DIMS,
    DIMS_RETIRADAS,
    ITEMS,
    NUM_CLASSES,
)

logger = logging.getLogger("pspc.convertir")

# Etiquetas de columna que no son celdas de rúbrica.
NO_RUBRICA = ("Sub", "Σ", "TOTAL", "Código", "Obs", "MEDIA", "nan")


def localizar_cabeceras(raw: pd.DataFrame) -> tuple[int, int, int]:
  """Encuentra la fila de ítems, la de dimensiones y la primera de datos.

  No se asume que estén en las filas 1 y 2: si el libro gana un renglón de
  título, las posiciones fijas dejan de servir y el error es silencioso.
  """
  fila_dim = None
  for i in range(min(10, len(raw))):
    valores = {str(v).strip() for v in raw.iloc[i]}
    if len(valores & set(ABREV_DIMS)) >= 4:
      fila_dim = i
      break
  if fila_dim is None:
    raise ValueError(
        "No se encontró la fila de abreviaturas de dimensión (Clar., Evid.,"
        " ...). ¿Cambió el formato del libro?"
    )

  fila_item = None
  for i in range(fila_dim - 1, -1, -1):
    if any(str(v).strip().startswith("A-") for v in raw.iloc[i]):
      fila_item = i
      break
  if fila_item is None:
    raise ValueError("No se encontró la fila con los códigos de ítem (A-I.1, ...)")

  return fila_item, fila_dim, fila_dim + 1


def mapear_celdas(raw: pd.DataFrame, fila_item: int, fila_dim: int):
  """Devuelve [(columna, item_id, dimension)] propagando el ítem a la derecha."""
  item_actual = None
  celdas = []
  for j in range(raw.shape[1]):
    etiqueta_item = str(raw.iloc[fila_item, j]).strip()
    if etiqueta_item.startswith("A-"):
      item_actual = etiqueta_item
    elif etiqueta_item.startswith(NO_RUBRICA):
      pass  # subtotales: no reinician el ítem actual

    abrev = str(raw.iloc[fila_dim, j]).strip()
    if item_actual and abrev in ABREV_DIMS:
      celdas.append((j, item_actual, ABREV_DIMS[abrev]))
  return celdas


def descartar_retiradas(celdas):
  """Quita del mapeo las celdas cuya dimensión ya no está en la rúbrica.

  El libro histórico del piloto conserva columnas de dimensiones retiradas.
  Descartarlas aquí evita que la verificación estructural falle y deja
  constancia en el log de por qué el libro tiene más columnas que la rúbrica.
  """
  if not DIMS_RETIRADAS:
    return celdas
  conservadas, descartadas = [], []
  for j, item_id, dim in celdas:
    if (item_id, dim) in DIMS_RETIRADAS:
      descartadas.append((item_id, dim))
    else:
      conservadas.append((j, item_id, dim))
  for item_id, dim in descartadas:
    logger.warning(
        "Columna descartada — %s / %s está retirada de la rúbrica: %s",
        item_id, dim, DIMS_RETIRADAS[(item_id, dim)],
    )
  return conservadas


def verificar_contra_rubrica(celdas) -> None:
  """Contrasta la estructura del libro con las dimensiones declaradas."""
  observado = defaultdict(set)
  for _, item_id, dim in celdas:
    observado[item_id].add(dim)

  problemas = 0
  for item_id, item in ITEMS.items():
    esperado = set(item.dims_activas)
    real = observado.get(item_id, set())
    if real != esperado:
      problemas += 1
      logger.error(
          "%s: el libro codifica %s pero la rúbrica declara %s",
          item_id, sorted(real), sorted(esperado),
      )
  sobrantes = set(observado) - set(ITEMS)
  if sobrantes:
    problemas += 1
    logger.error("Ítems en el libro que no existen en el instrumento: %s", sorted(sobrantes))

  if problemas == 0:
    logger.info(
        "Estructura verificada: %d celdas del libro coinciden exactamente con"
        " la rúbrica declarada.", len(celdas)
    )
  else:
    raise ValueError(
        f"{problemas} discrepancias entre el libro de codificación y la"
        " rúbrica. Corrige items_metadata.py o el libro antes de continuar."
    )


def convertir(
    ruta_xlsx: str,
    salida: str = "calificacion_seccionA_IA.csv",
    hoja: int | str = 0,
) -> pd.DataFrame:
  raw = pd.read_excel(ruta_xlsx, sheet_name=hoja, header=None)
  logger.info("Libro leído: %s (%d x %d)", ruta_xlsx, *raw.shape)

  fila_item, fila_dim, fila_datos = localizar_cabeceras(raw)
  logger.info(
      "Cabeceras: ítems en fila %d, dimensiones en fila %d, datos desde la %d",
      fila_item, fila_dim, fila_datos,
  )

  celdas = mapear_celdas(raw, fila_item, fila_dim)
  celdas = descartar_retiradas(celdas)
  verificar_contra_rubrica(celdas)

  datos = raw.iloc[fila_datos:].reset_index(drop=True)
  codigos = datos.iloc[:, 0].astype(str).str.strip()

  # Descartar filas agregadas (MEDIA, TOTAL, promedios) que no son personas.
  es_agregado = codigos.str.upper().isin(
      {"MEDIA", "MEDIANA", "TOTAL", "PROMEDIO", "NAN", ""}
  )
  if es_agregado.any():
    logger.warning(
        "Descartadas %d filas de resumen (etiqueta en la primera columna, no"
        " son participantes): %s",
        int(es_agregado.sum()), codigos[es_agregado].tolist(),
    )
  datos, codigos = datos[~es_agregado], codigos[~es_agregado]

  # Auditar códigos anómalos sin modificarlos: los sufijos tipo "_b" suelen
  # marcar un segundo intento y son decisión del equipo, no del script.
  longitudes = codigos.str.len().value_counts().to_dict()
  logger.info("Participantes: %d | longitudes de código: %s", len(codigos), longitudes)
  modal = codigos.str.len().mode()[0]
  raros = codigos[codigos.str.len() != modal]
  if len(raros):
    logger.warning(
        "%d códigos con longitud distinta de %d (revisar si son reintentos o"
        " erratas): %s", len(raros), modal, raros.tolist(),
    )
  duplicados = codigos[codigos.duplicated()].tolist()
  if duplicados:
    logger.warning("Códigos duplicados en el libro: %s", duplicados)

  # --- Volcado a formato largo ---
  registros = []
  for i, codigo in enumerate(codigos):
    fila = {"codigo": codigo, "item": None}
    por_item: dict[str, dict] = {}
    for j, item_id, dim in celdas:
      por_item.setdefault(item_id, {})[dim] = datos.iloc[i, j]
    for item_id, valores in por_item.items():
      registro = {"codigo": codigo, "item": item_id}
      for dim in ALL_DIMS:
        registro[dim] = valores.get(dim, np.nan)
      registros.append(registro)

  largo = pd.DataFrame(registros)
  for dim in ALL_DIMS:
    largo[dim] = pd.to_numeric(largo[dim], errors="coerce")

  # --- Auditoría de contenido ---
  fuera = largo[ALL_DIMS].stack()
  fuera = fuera[(fuera.notna()) & (~fuera.isin(range(NUM_CLASSES)))]
  if len(fuera):
    logger.error("Valores fuera del rango 0-%d: %d celdas", NUM_CLASSES - 1, len(fuera))

  logger.info("=" * 70)
  logger.info("CELDAS ACTIVAS SIN CODIFICAR (por ítem y dimensión)")
  vacias_totales = 0
  for item_id, item in ITEMS.items():
    sub = largo[largo["item"] == item_id]
    for dim in item.dims_activas:
      n_vacias = int(sub[dim].isna().sum())
      vacias_totales += n_vacias
      pct = 100 * n_vacias / len(sub) if len(sub) else 0
      if pct >= 50:
        logger.error(
            "  %-9s %-14s %d/%d vacías (%.0f%%) -> inutilizable para entrenar",
            item_id, dim, n_vacias, len(sub), pct,
        )
      elif n_vacias:
        logger.info("  %-9s %-14s %d/%d vacías (%.0f%%)", item_id, dim, n_vacias, len(sub), pct)
  logger.info("Total de celdas activas sin codificar: %d", vacias_totales)
  logger.info("=" * 70)

  ruta = Path(salida)
  largo.to_csv(ruta, index=False, encoding="utf-8")
  logger.info(
      "Formato largo escrito: %d filas (%d participantes x %d ítems) -> '%s'",
      len(largo), codigos.nunique(), len(ITEMS), ruta,
  )
  return largo


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Convierte el libro de codificación ancho a formato largo"
  )
  parser.add_argument("--xlsx", required=True, help="Ruta al libro de codificación")
  parser.add_argument("--salida", default="calificacion_seccionA_IA.csv")
  parser.add_argument("--hoja", default=0, help="Nombre o índice de la hoja")
  args = parser.parse_args()

  configurar_logging()
  hoja = int(args.hoja) if str(args.hoja).isdigit() else args.hoja
  convertir(args.xlsx, args.salida, hoja)


if __name__ == "__main__":
  main()
