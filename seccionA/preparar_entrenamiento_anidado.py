"""Reúne en un solo archivo todas las respuestas de la Sección A calificadas por el codificador.

Fuentes:
  * Piloto: dataset_entrenamiento_piloto_todas.csv (preparar_entrenamiento_v2.py con
    regla_oro=todas): todas las respuestas no vacías que calificó el codificador.
  * T0 y T1: los cuadernos de la muestra devueltos por el codificador, su clave y el archivo
    calificado por el pipeline (t0_calificado.csv, t1_calificado.csv), del que se toma el
    texto de cada respuesta tal como lo ve el modelo.

Reglas:
  * Solo entran las respuestas que el codificador calificó (celdas amarillas). A-I.2 no entra.
  * Si el texto del cuaderno no coincide con el del archivo calificado, la respuesta se
    excluye: la nota humana corresponde a otro texto. El guion informa cuáles son.
  * Las dimensiones no activas del ítem valen -100 (IGNORE_INDEX), como en el piloto.
  * Columna `grupo`: identifica a la persona. Los aspirantes del piloto (Cohorte 14) llevan el
    prefijo P:, y los de la Cohorte 15, C15:, de modo que quien está en las muestras de T0 y T1
    forma un solo grupo.
  * Columna `origen`: piloto, T0 o T1. Columna `estrato`: origen y escuela (en el piloto,
    solo el origen, porque el archivo no trae la escuela).

Uso:
  python preparar_entrenamiento_anidado.py --piloto dataset_entrenamiento_piloto_todas.csv \
      --t0-cuaderno Codificacion_A_muestra_T0.xlsx --t0-clave clave_muestra_A_T0_66.csv \
      --t0-calificado t0_calificado.csv \
      --t1-cuaderno Codificacion_A_muestra_T1.xlsx --t1-clave clave_muestra_A_T1.csv \
      --t1-calificado t1_calificado.csv \
      --salida dataset_entrenamiento_anidado.csv
"""

from __future__ import annotations

import argparse
import csv
import sys

import openpyxl
import pandas as pd

from items_metadata import ABREV_DIMS, ALL_DIMS, IGNORE_INDEX, ITEMS

COLUMNAS = ["codigo", "grupo", "origen", "estrato", "item_id"] + ALL_DIMS + [
    "respuesta_estudiante", "n_caracteres", "n_palabras"]


def leer_cuaderno(ruta: str) -> tuple[pd.DataFrame, dict]:
  wb = openpyxl.load_workbook(ruta, data_only=True)
  ws = wb.worksheets[1]  # hoja de codificación (el codificador puede haberla renombrado)
  columnas, item = {}, None
  for c in range(2, ws.max_column + 1):
    if ws.cell(2, c).value and ws.cell(2, c).value != "TOTAL":
      item = ws.cell(2, c).value
    if ws.cell(3, c).value in ABREV_DIMS and item:
      columnas[c] = (item, ABREV_DIMS[ws.cell(3, c).value])
  filas = []
  for r in range(4, ws.max_row + 1):
    pid = ws.cell(r, 1).value
    if not pid:
      continue
    for c, (it, dim) in columnas.items():
      v = ws.cell(r, c).value
      if it == "A-I.2" or v is None or v == "":
        continue
      if v not in (0, 1, 2, 3):
        sys.exit(f"{ruta}: valor fuera de 0-3 en {pid} {it} {dim}: {v!r}")
      filas.append({"ID": pid, "item_id": it, "dim": dim, "nota": int(v)})
  textos = {(r[0], r[1]): str(r[4]) for r in wb["Respuestas"].iter_rows(min_row=2, values_only=True) if r[0]}
  return pd.DataFrame(filas), textos


def muestra(momento: str, ruta_cuaderno: str, ruta_clave: str, ruta_calificado: str) -> pd.DataFrame:
  notas, textos = leer_cuaderno(ruta_cuaderno)
  clave = {r["ID"]: r for r in csv.DictReader(open(ruta_clave, encoding="utf-8-sig"))}
  notas["codigo"] = notas["ID"].map(lambda i: clave[i]["codigo"])
  cal = pd.read_csv(ruta_calificado).set_index(["codigo", "item_id"])
  norm = lambda t: " ".join(str(t).split())

  filas, excluidas = [], []
  for (pid, it), g in notas.groupby(["ID", "item_id"]):
    cod = clave[pid]["codigo"]
    fila_cal = cal.loc[(cod, it)]
    if norm(fila_cal["respuesta_estudiante"]) != norm(textos[(pid, it)]):
      excluidas.append((cod, it))
      continue
    activas = set(ITEMS[it].dims_activas)
    if set(g["dim"]) != activas:
      sys.exit(f"{momento} {pid} {it}: dimensiones calificadas {sorted(g['dim'])} distintas de las activas {sorted(activas)}")
    registro = {
        "codigo": cod, "grupo": f"C15:{cod}", "origen": momento,
        "estrato": f"{momento}|{clave[pid]['escuela']}", "item_id": it,
        "respuesta_estudiante": fila_cal["respuesta_estudiante"],
        "n_caracteres": fila_cal["n_caracteres"], "n_palabras": fila_cal["n_palabras"],
    }
    for dim in ALL_DIMS:
      registro[dim] = IGNORE_INDEX
    for _, n in g.iterrows():
      registro[n["dim"]] = n["nota"]
    filas.append(registro)
  print(f"{momento}: {len(filas)} respuestas de {len({f['codigo'] for f in filas})} aspirantes"
        f" | excluidas por texto distinto: {len(excluidas)} {excluidas}")
  return pd.DataFrame(filas)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument("--piloto", required=True)
  for m in ("t0", "t1"):
    ap.add_argument(f"--{m}-cuaderno", required=True)
    ap.add_argument(f"--{m}-clave", required=True)
    ap.add_argument(f"--{m}-calificado", required=True)
  ap.add_argument("--salida", default="dataset_entrenamiento_anidado.csv")
  a = ap.parse_args()

  p = pd.read_csv(a.piloto)
  p["grupo"] = "P:" + p["codigo"].astype(str)
  p["origen"] = "piloto"
  p["estrato"] = "piloto"
  print(f"piloto: {len(p)} respuestas de {p['codigo'].nunique()} aspirantes")

  t0 = muestra("T0", a.t0_cuaderno, a.t0_clave, a.t0_calificado)
  t1 = muestra("T1", a.t1_cuaderno, a.t1_clave, a.t1_calificado)
  d = pd.concat([p[COLUMNAS], t0[COLUMNAS], t1[COLUMNAS]], ignore_index=True)
  if d.duplicated(["grupo", "origen", "item_id"]).any():
    sys.exit("Hay respuestas repetidas por persona, momento e ítem.")
  en_dos = sorted(set(t0["grupo"]) & set(t1["grupo"]))
  print(f"Total: {len(d)} respuestas | {d['grupo'].nunique()} personas | en T0 y T1: {len(en_dos)} {en_dos}")
  d.to_csv(a.salida, index=False, encoding="utf-8")
  print(f"Guardado en {a.salida}")


if __name__ == "__main__":
  main()
