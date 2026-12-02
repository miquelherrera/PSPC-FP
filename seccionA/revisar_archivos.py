"""Inventario de los CSV de una carpeta, ANTES de consolidar.

No modifica ningún archivo. Lee cada formulario y genera un Excel con una
fila por archivo y una columna «problema» para decidir qué limpiar a mano.

Uso:
    python revisar_archivos.py respuestas_piloto
    python revisar_archivos.py respuestas_T0
"""

from __future__ import annotations

import glob
import logging
import os
import sys

import pandas as pd

from consolidar_v2 import _detectar_separador, _limpiar_codigo, _timestamp, leer_archivo
from items_metadata import ITEMS, columnas_esperadas

logging.basicConfig(level=logging.ERROR)

CAMPOS_TEXTO = [
    col for it in ITEMS.values() if not it.clave_objetiva
    for _, col in it.campos if not col.endswith("_opcion")
]
PALABRAS_PRUEBA = ("PRUEBA", "TEST", "DEMO", "XXX", "ASDF")


def separador(ruta: str) -> str:
  for enc in ("utf-8-sig", "latin1"):
    try:
      return {",": "coma", ";": "punto y coma", "\t": "tabulador"}[_detectar_separador(ruta, enc)]
    except Exception:
      continue
  return "?"


def revisar(carpeta: str) -> pd.DataFrame:
  rutas = sorted(
      f for ext in ("*.csv", "*.xlsx", "*.xls")
      for f in glob.glob(os.path.join(carpeta, "**", ext), recursive=True)
  )
  filas = []
  for ruta in rutas:
    nombre = os.path.relpath(ruta, carpeta)
    df = leer_archivo(ruta)
    if df is None or df.empty or not set(columnas_esperadas()) & set(df.columns):
      filas.append({"archivo": nombre, "problema": "ilegible o no es un formulario"})
      continue
    for n, (_, row) in enumerate(df.iterrows()):
      vacios = sum(
          1 for c in CAMPOS_TEXTO
          if str(row.get(c, "")).strip().lower() in {"", "nan", "none"}
      )
      filas.append({
          "archivo": nombre,
          "fila": n + 1,
          "codigo_original": row.get("codigo", ""),
          "codigo": _limpiar_codigo(row.get("codigo", "")),
          "timestamp": _timestamp(row),
          "momento_declarado": row.get("momento", ""),
          "separador": separador(ruta) if ruta.endswith(".csv") else "excel",
          "campos_vacios": vacios,
          "filas_en_archivo": len(df),
      })

  inv = pd.DataFrame(filas)
  if inv.empty:
    return inv

  problemas = []
  repetidos = inv["codigo"].value_counts()
  longitud_modal = inv["codigo"].str.len().mode()[0] if "codigo" in inv else None
  for _, r in inv.iterrows():
    p = []
    if isinstance(r.get("problema"), str) and r["problema"]:
      p.append(r["problema"])
    else:
      if r["codigo"] == "SIN_CODIGO":
        p.append("sin código")
      elif any(w in r["codigo"] for w in PALABRAS_PRUEBA):
        p.append("parece una prueba")
      elif len(r["codigo"]) != longitud_modal:
        p.append(f"código de {len(r['codigo'])} caracteres (lo habitual es {longitud_modal})")
      if repetidos.get(r["codigo"], 0) > 1 and r["codigo"] != "SIN_CODIGO":
        p.append(f"código repetido ({repetidos[r['codigo']]} envíos)")
      if r["campos_vacios"] == len(CAMPOS_TEXTO):
        p.append("Sección A vacía")
      elif r["campos_vacios"] > len(CAMPOS_TEXTO) / 2:
        p.append(f"{int(r['campos_vacios'])} de {len(CAMPOS_TEXTO)} campos vacíos")
      if r["separador"] not in ("coma", "excel"):
        p.append("guardado con otro separador (se lee igual)")
    problemas.append("; ".join(p))
  inv["problema"] = problemas
  return inv.sort_values(["problema", "codigo"], ascending=[False, True])


def main() -> None:
  if len(sys.argv) != 2:
    print(__doc__)
    sys.exit(1)
  carpeta = sys.argv[1].rstrip("/\\")
  inv = revisar(carpeta)
  if inv.empty:
    print(f"No hay archivos en '{carpeta}'.")
    return

  con_problema = inv[inv["problema"] != ""]
  salida = f"inventario_{os.path.basename(carpeta)}.xlsx"
  inv.to_excel(salida, index=False)

  print(f"Archivos revisados: {inv['archivo'].nunique()} | envíos: {len(inv)}"
        f" | participantes distintos: {inv['codigo'].nunique()}")
  if "timestamp" in inv:
    ts = pd.to_datetime(inv["timestamp"], errors="coerce").dropna()
    if len(ts):
      print(f"Fechas de envío: del {ts.min():%d/%m/%Y} al {ts.max():%d/%m/%Y}")
  print(f"Envíos con algún problema: {len(con_problema)}\n")
  if len(con_problema):
    print(con_problema[["archivo", "codigo", "problema"]].to_string(index=False))
  print(f"\nInventario completo en '{salida}'")


if __name__ == "__main__":
  main()
