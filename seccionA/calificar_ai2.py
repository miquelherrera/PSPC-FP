"""Calificación determinista de A-I.2 (clave objetiva H/I).

POR QUÉ NO LO CALIFICA EL TRANSFORMER
-------------------------------------
A-I.2 no se puntúa con la rúbrica analítica: tiene clave objetiva. La
respuesta del cadete son seis radios H/I, y la puntuación 0-3 sale de una
tabla de conversión sobre el número de aciertos. Pasar eso por BETO es
sustituir una función de tres líneas —exacta, auditable y gratuita— por una
predicción aproximada. Peor aún: al entrenar, esas etiquetas enseñan al
modelo a mapear cadenas "H"/"I" a puntuaciones, ruido que no transfiere a
ningún otro ítem y que compite con la señal real en la cabeza compartida de
razonamiento.

Este script califica A-I.2 aparte y produce un CSV que se fusiona con la
salida del transformer.

Uso:
    python calificar_ai2.py --entrada matriz_consolidada.csv
    python calificar_ai2.py --entrada respuestas_crudas.csv --auditar-clave
"""

from __future__ import annotations

import argparse
from collections import Counter
import logging
from pathlib import Path

import pandas as pd

from config import configurar_logging
from items_metadata import CLAVE_AI2, convertir_aciertos_ai2, normalizar_marca_ai2

logger = logging.getLogger("pspc.ai2")

ITEM_ID = "A-I.2"


def _normalizar(valor) -> str | None:
  """Normaliza la marca del radio a 'H' o 'I' (definición única en items_metadata)."""
  return normalizar_marca_ai2(valor)


def calificar_fila(row, clave: dict[str, str]) -> dict:
  aciertos, respondidas, detalle = 0, 0, {}
  for col, correcta in clave.items():
    marcada = _normalizar(row.get(col))
    detalle[col] = marcada
    if marcada is None:
      continue
    respondidas += 1
    if marcada == correcta:
      aciertos += 1

  # Regla de validez: A-I.2 solo cuenta como respondido con las seis
  # afirmaciones clasificadas; con menos, el ítem es AUSENTE (sin nota), no 0.
  completo = respondidas == len(clave)
  return {
      "aciertos": aciertos,
      "respondidas": respondidas,
      "respondido": completo,
      "razonamiento": convertir_aciertos_ai2(aciertos) if completo else None,
      "detalle": detalle,
  }


def auditar_clave(df: pd.DataFrame, clave: dict[str, str]) -> None:
  """Comprueba la plausibilidad de la clave contra el patrón de respuesta.

  Si una afirmación la acierta casi nadie mientras el resto se acierta
  ampliamente, lo más probable no es que sea dificilísima sino que la clave
  esté invertida. Esto es un aviso para revisión humana, no una corrección
  automática: la clave la decide el equipo, no los datos.
  """
  logger.info("=" * 70)
  logger.info("AUDITORÍA DE LA CLAVE A-I.2 (n=%d)", len(df))
  for col, correcta in clave.items():
    marcas = [_normalizar(v) for v in df[col]]
    validas = [m for m in marcas if m]
    if not validas:
      logger.warning("  %-9s sin respuestas válidas", col)
      continue
    conteo = Counter(validas)
    p_acierto = conteo[correcta] / len(validas)
    mayoritaria = conteo.most_common(1)[0][0]
    aviso = ""
    if p_acierto < 0.25:
      aviso = "  <-- REVISAR: ¿clave invertida?"
    elif p_acierto > 0.95:
      aviso = "  (ítem sin poder discriminativo)"
    logger.info(
        "  %-9s clave=%s | aciertos=%.0f%% | mayoritaria=%s | H:%d I:%d%s",
        col, correcta, 100 * p_acierto, mayoritaria,
        conteo.get("H", 0), conteo.get("I", 0), aviso,
    )
  logger.info("=" * 70)


def calificar(
    entrada: str,
    salida: str = "calificacion_ai2.csv",
    auditar: bool = False,
) -> pd.DataFrame:
  ruta = Path(entrada)
  if not ruta.exists():
    raise FileNotFoundError(f"No se encuentra '{entrada}'")

  df = pd.read_csv(ruta, encoding="utf-8-sig")
  df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]

  faltantes = [c for c in CLAVE_AI2 if c not in df.columns]
  if faltantes:
    raise ValueError(
        f"El archivo no tiene las columnas de A-I.2: {faltantes}. Este script"
        " necesita las respuestas CRUDAS del formulario (AI2_hi1..AI2_hi6),"
        " no la matriz consolidada en texto."
    )
  if "codigo" not in df.columns:
    raise ValueError("El archivo no tiene columna 'codigo'")

  # Un formulario por participante: quedarse con el último envío.
  antes = len(df)
  df = df.drop_duplicates(subset=["codigo"], keep="last")
  if antes != len(df):
    logger.info("Duplicados por código eliminados: %d", antes - len(df))

  if auditar:
    auditar_clave(df, CLAVE_AI2)

  filas = []
  for _, row in df.iterrows():
    res = calificar_fila(row, CLAVE_AI2)
    filas.append({
        "codigo": str(row["codigo"]).strip().upper(),
        "item": ITEM_ID,
        "aciertos": res["aciertos"],
        "afirmaciones_respondidas": res["respondidas"],
        "respondido": res["respondido"],
        "razonamiento": res["razonamiento"],
        "metodo": "clave_objetiva",
    })

  out = pd.DataFrame(filas)

  ausentes = out[~out["respondido"]]
  if len(ausentes):
    logger.warning(
        "%d participantes no clasificaron las 6 afirmaciones: A-I.2 queda como"
        " ítem AUSENTE (sin nota), según la regla de validez.", len(ausentes),
    )

  validos = out[out["respondido"]]
  dist_ac = validos["aciertos"].value_counts().sort_index().to_dict()
  dist_pt = validos["razonamiento"].astype(int).value_counts().sort_index().to_dict()
  logger.info("Con A-I.2 respondido: %d participantes", len(validos))
  logger.info("Distribución de aciertos (0-6): %s", dist_ac)
  logger.info("Distribución de puntuación (0-3): %s", dist_pt)
  if len(validos):
    logger.info("Media de aciertos: %.2f/6", validos["aciertos"].mean())

  out.to_csv(salida, index=False, encoding="utf-8")
  logger.info("Calificación de A-I.2 escrita: %d filas -> '%s'", len(out), salida)
  return out


def main() -> None:
  parser = argparse.ArgumentParser(description="Califica A-I.2 por clave objetiva")
  parser.add_argument(
      "--entrada", required=True,
      help="CSV con las respuestas crudas del formulario (columnas AI2_hi1..6)",
  )
  parser.add_argument("--salida", default="calificacion_ai2.csv")
  parser.add_argument(
      "--auditar-clave", action="store_true",
      help="Comprueba la plausibilidad de la clave contra el patrón de respuesta",
  )
  args = parser.parse_args()

  configurar_logging()
  calificar(args.entrada, args.salida, args.auditar_clave)


if __name__ == "__main__":
  main()
