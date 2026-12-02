"""Acuerdo entre la codificación humana de una muestra y las notas del modelo (Sección A).

Requisitos: Python 3 con pandas, numpy, openpyxl y scikit-learn.

Entradas:
  --cuaderno  cuaderno devuelto por el codificador (xlsx; la hoja de codificación es la segunda)
  --clave     clave del cuaderno (ID -> código del aspirante)
  --modelo    archivo de celdas calificadas por el pipeline (p. ej., t0_calificado.csv)
  --salida    prefijo de los archivos de salida

Reglas:
  * Solo entran las celdas que el codificador calificó (amarillas). A-I.2 y los ítems en
    blanco quedan fuera.
  * La nota del modelo es la columna pred_<dimensión> del pipeline (nota esperada redondeada).
  * Antes de calcular, se comprueba que el texto de cada respuesta del cuaderno es el mismo
    que calificó el modelo. Si alguno no coincide, el guion se detiene, salvo que se indique
    --excluir-discrepancias: entonces esas respuestas quedan fuera y se informa cuáles son.
  * Por dimensión: n de celdas, QWK con IC del 95 % por bootstrap de aspirantes (2000
    réplicas, semilla 54923), acuerdo exacto, acuerdo adyacente (diferencia de 1 punto como
    máximo), medias y diferencia de medias estandarizada (modelo menos humano, con la
    desviación típica combinada).
  * Por aspirante: media por celda (0 a 3) de las celdas comparadas, r de Pearson y CCI(2,1)
    de acuerdo absoluto entre las dos puntuaciones.
  * Diferencia modelo menos humano por cuartiles de longitud de la respuesta (n_palabras del
    archivo del modelo) y por ítem.
  * Criterios del artículo (apartado 2.7): QWK >= .70 y |DME| <= .15 por dimensión. La
    pérdida respecto al acuerdo entre humanos (<= .10) se evalúa aparte, con el acuerdo del
    piloto.
"""

import argparse
import csv
import sys

import numpy as np
import openpyxl
import pandas as pd
from sklearn.metrics import cohen_kappa_score

DIMS = ["claridad", "evidencia", "supuestos", "alternativas", "razonamiento", "metacognicion"]
ABREV = {"Clar.": "claridad", "Evid.": "evidencia", "Sup.": "supuestos", "Alt.": "alternativas",
         "Raz.": "razonamiento", "Meta.": "metacognicion"}
SEMILLA, REPLICAS = 54923, 2000


def leer_cuaderno(ruta):
  wb = openpyxl.load_workbook(ruta, data_only=True)
  ws = wb.worksheets[1]
  columnas, item = {}, None
  for c in range(2, ws.max_column + 1):
    if ws.cell(2, c).value and ws.cell(2, c).value != "TOTAL":
      item = ws.cell(2, c).value
    if ws.cell(3, c).value in ABREV and item:
      columnas[c] = (item, ABREV[ws.cell(3, c).value])
  filas = []
  for r in range(4, ws.max_row + 1):
    pid = ws.cell(r, 1).value
    if not pid:
      continue
    for c, (it, dim) in columnas.items():
      if it == "A-I.2":
        continue
      v = ws.cell(r, c).value
      if v is None or v == "":
        continue
      filas.append({"ID": pid, "item_id": it, "dim": dim, "humano": int(v)})
  textos = {(r[0], r[1]): str(r[4]) for r in wb["Respuestas"].iter_rows(min_row=2, values_only=True) if r[0]}
  return pd.DataFrame(filas), textos


def qwk(a, b):
  return cohen_kappa_score(a, b, weights="quadratic", labels=[0, 1, 2, 3])


def qwk_ic(df):
  rng = np.random.default_rng(SEMILLA)
  ids = df["codigo"].unique()
  grupos = {i: g for i, g in df.groupby("codigo")}
  vals = []
  for _ in range(REPLICAS):
    m = pd.concat([grupos[i] for i in rng.choice(ids, size=len(ids), replace=True)])
    if m["humano"].nunique() > 1 or m["modelo"].nunique() > 1:
      vals.append(qwk(m["humano"], m["modelo"]))
  return np.percentile(vals, [2.5, 97.5])


def cci_2_1(x, y):
  """CCI(2,1), dos vías, efectos aleatorios, acuerdo absoluto (Shrout y Fleiss, 1979)."""
  d = np.column_stack([x, y]).astype(float)
  n, k = d.shape
  gm = d.mean()
  msr = k * ((d.mean(axis=1) - gm) ** 2).sum() / (n - 1)
  msc = n * ((d.mean(axis=0) - gm) ** 2).sum() / (k - 1)
  sse = ((d - d.mean(axis=1, keepdims=True) - d.mean(axis=0, keepdims=True) + gm) ** 2).sum()
  mse = sse / ((n - 1) * (k - 1))
  return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--cuaderno", required=True)
  ap.add_argument("--clave", required=True)
  ap.add_argument("--modelo", required=True)
  ap.add_argument("--salida", required=True)
  ap.add_argument("--excluir-discrepancias", action="store_true",
                  help="Excluir las respuestas cuyo texto en el cuaderno no coincide con el que calificó el modelo")
  a = ap.parse_args()

  hum, textos = leer_cuaderno(a.cuaderno)
  clave = {r["ID"]: r["codigo"] for r in csv.DictReader(open(a.clave, encoding="utf-8-sig"))}
  hum["codigo"] = hum["ID"].map(clave)
  if hum["codigo"].isna().any():
    sys.exit(f"Identificadores sin clave: {sorted(hum.loc[hum.codigo.isna(), 'ID'].unique())}")

  mod = pd.read_csv(a.modelo)
  mod = mod[mod["codigo"].isin(set(clave.values()))]
  if mod.duplicated(["codigo", "item_id"]).any():
    sys.exit("El archivo del modelo tiene filas repetidas por aspirante e ítem.")

  # Comprobación de textos: el cuaderno y el modelo deben referirse a la misma respuesta
  idx = mod.set_index(["codigo", "item_id"])
  norm = lambda t: " ".join(str(t).split())
  distintos, sin_modelo = [], []
  for (pid, it), t in textos.items():
    k = (clave[pid], it)
    if k not in idx.index:
      sin_modelo.append(k)
    elif norm(idx.loc[k, "respuesta_estudiante"]) != norm(t):
      distintos.append(k)
  print(f"Textos del cuaderno: {len(textos)} | idénticos a los que calificó el modelo: "
        f"{len(textos) - len(distintos) - len(sin_modelo)} | distintos: {len(distintos)} | sin fila en el modelo: {len(sin_modelo)}")
  if sin_modelo:
    sys.exit(f"Respuestas del cuaderno sin fila en el modelo: {sin_modelo[:10]}")
  if distintos:
    if not a.excluir_discrepancias:
      sys.exit(f"Discrepancias de texto: {distintos[:10]}. Usa --excluir-discrepancias para dejarlas fuera.")
    fuera = hum[[(c, i) in set(distintos) for c, i in zip(hum["codigo"], hum["item_id"])]]
    print(f"Se excluyen {len(fuera)} celdas de {len(distintos)} respuestas cuyo texto no coincide: {distintos}")
    hum = hum.drop(fuera.index)

  largo = []
  for _, r in hum.iterrows():
    fila = idx.loc[(r["codigo"], r["item_id"])]
    if bool(fila["en_blanco"]):
      sys.exit(f"{r['codigo']} {r['item_id']}: calificado por el humano pero en blanco para el modelo")
    largo.append(fila[f"pred_{r['dim']}"])
  hum["modelo"] = pd.Series(largo, index=hum.index)
  if hum["modelo"].isna().any():
    sys.exit(f"Celdas sin nota del modelo: {hum[hum.modelo.isna()][['codigo','item_id','dim']].head().values.tolist()}")
  hum["modelo"] = hum["modelo"].astype(int)
  hum.to_csv(f"{a.salida}_celdas.csv", index=False, encoding="utf-8")

  res = []
  for dim in DIMS + ["todas"]:
    s = hum if dim == "todas" else hum[hum["dim"] == dim]
    dif = (s["modelo"] - s["humano"]).abs()
    sd = np.sqrt((s["humano"].var() + s["modelo"].var()) / 2)
    lo, hi = qwk_ic(s)
    dme = (s["modelo"].mean() - s["humano"].mean()) / sd
    res.append({
        "dimension": dim, "celdas": len(s), "aspirantes": s["codigo"].nunique(),
        "QWK": round(qwk(s["humano"], s["modelo"]), 3), "QWK_IC95_inf": round(lo, 3), "QWK_IC95_sup": round(hi, 3),
        "exacto": round((dif == 0).mean(), 3), "adyacente": round((dif <= 1).mean(), 3),
        "media_humano": round(s["humano"].mean(), 3), "media_modelo": round(s["modelo"].mean(), 3),
        "DME": round(dme, 3),
        "cumple_QWK_70": bool(qwk(s["humano"], s["modelo"]) >= 0.70) if dim != "todas" else "",
        "cumple_DME_15": bool(abs(dme) <= 0.15) if dim != "todas" else "",
    })
  tabla = pd.DataFrame(res)
  tabla.to_csv(f"{a.salida}_por_dimension.csv", index=False, encoding="utf-8")
  print(tabla.to_string(index=False))

  # Diferencia según la longitud de la respuesta (cuartiles de palabras) y por ítem
  palabras = mod.set_index(["codigo", "item_id"])["n_palabras"]
  hum["n_palabras"] = [palabras.loc[(c, i)] for c, i in zip(hum["codigo"], hum["item_id"])]
  hum["dif"] = hum["modelo"] - hum["humano"]
  hum["cuartil_palabras"] = pd.qcut(hum["n_palabras"], 4, labels=["Q1 (más cortas)", "Q2", "Q3", "Q4 (más largas)"])
  lon = hum.groupby("cuartil_palabras", observed=True).agg(
      celdas=("dif", "size"), mediana_palabras=("n_palabras", "median"),
      media_humano=("humano", "mean"), media_modelo=("modelo", "mean"), diferencia=("dif", "mean")).round(2)
  lon.to_csv(f"{a.salida}_por_longitud.csv", encoding="utf-8")
  print("\nDiferencia modelo - humano según la longitud de la respuesta:")
  print(lon.to_string())
  item = hum.groupby("item_id").agg(celdas=("dif", "size"), diferencia=("dif", "mean")).round(2).sort_values("diferencia")
  item.to_csv(f"{a.salida}_por_item.csv", encoding="utf-8")

  asp = hum.groupby("codigo")[["humano", "modelo"]].mean()
  r = np.corrcoef(asp["humano"], asp["modelo"])[0, 1]
  c = cci_2_1(asp["humano"].values, asp["modelo"].values)
  dm = (asp["modelo"] - asp["humano"]).mean()
  asp.to_csv(f"{a.salida}_por_aspirante.csv", encoding="utf-8")
  print(f"\nPor aspirante (media por celda, n = {len(asp)}): r = {r:.3f} | CCI(2,1) = {c:.3f} | "
        f"diferencia media modelo - humano = {dm:.3f} | media humano {asp.humano.mean():.3f}, modelo {asp.modelo.mean():.3f}")


if __name__ == "__main__":
  main()
