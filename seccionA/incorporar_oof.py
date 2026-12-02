"""Sustituye las notas de las pruebas codificadas por sus predicciones fuera de partición.

Las pruebas de T0 y T1 que codificó el experto entraron en el entrenamiento anidado. Si se
califican con el conjunto de los cinco modelos, los modelos que las vieron intervienen en su
nota. Este guion toma la salida de predecir_v2.py con el modelo anidado y, en esas pruebas,
pone en cada celda la predicción del modelo que no las vio (oof_anidado.csv). Recalcula las
columnas conf_, entropia_, esperada_, nivel_ y revisar_ igual que predecir_v2.py y vuelve a
generar el resumen por estudiante y la cola de revisión.

Uso:
  python incorporar_oof.py --calificado t0_calificado_ensamble.csv --oof modelos_anidado/oof_anidado.csv
                           --momento T0 --salida t0_calificado_anidado.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from items_metadata import ALL_DIMS, NIVELES, NUM_CLASSES
from predecir_v2 import agregar_por_estudiante, cola_revision


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--calificado", required=True, help="Salida de predecir_v2.py con el modelo anidado")
  ap.add_argument("--oof", required=True, help="oof_anidado.csv")
  ap.add_argument("--momento", required=True, choices=["T0", "T1"])
  ap.add_argument("--salida", required=True)
  ap.add_argument("--umbral", type=float, default=0.60, help="umbral_confianza de la config")
  a = ap.parse_args()

  df = pd.read_csv(a.calificado)
  oof = pd.read_csv(a.oof)
  oof = oof[oof["origen"] == a.momento].copy()
  if oof.empty:
    raise SystemExit(f"No hay predicciones fuera de partición de {a.momento} en {a.oof}")

  df["codigo"] = df["codigo"].astype(str)
  oof["codigo"] = oof["codigo"].astype(str)
  abiertas = ~df["en_blanco"].fillna(False).astype(bool)
  indice = {}
  for i, (c, it) in df.loc[abiertas, ["codigo", "item_id"]].iterrows():
    if (c, it) in indice:
      raise SystemExit(f"Fila repetida en {a.calificado}: {c} {it}")
    indice[(c, it)] = i

  sin_fila = oof[[(c, it) not in indice for c, it in zip(oof["codigo"], oof["item_id"])]]
  if len(sin_fila):
    raise SystemExit(f"{len(sin_fila)} celdas de oof sin respuesta en {a.calificado}:\n"
                     f"{sin_fila[['codigo', 'item_id', 'dim']].head(10)}")

  probs = oof[[f"p{k}" for k in range(NUM_CLASSES)]].to_numpy()
  notas = oof["pred"].to_numpy().astype(int)
  conf = probs[np.arange(len(notas)), notas]
  entropia = -(probs * np.log(np.clip(probs, 1e-12, None))).sum(axis=1) / np.log(NUM_CLASSES)
  esperada = probs @ np.arange(NUM_CLASSES)

  df["fuera_de_particion"] = False
  inactivas = []
  for j, (c, it, dim) in enumerate(zip(oof["codigo"], oof["item_id"], oof["dim"])):
    i = indice[(c, it)]
    if pd.isna(df.at[i, f"pred_{dim}"]):
      inactivas.append((c, it, dim))
      continue
    df.at[i, f"pred_{dim}"] = float(notas[j])
    df.at[i, f"conf_{dim}"] = round(float(conf[j]), 4)
    df.at[i, f"entropia_{dim}"] = round(float(entropia[j]), 4)
    df.at[i, f"esperada_{dim}"] = round(float(esperada[j]), 3)
    df.at[i, f"nivel_{dim}"] = NIVELES[int(notas[j])]
    df.at[i, f"revisar_{dim}"] = bool(conf[j] < a.umbral)
    df.at[i, "fuera_de_particion"] = True
  if inactivas:
    raise SystemExit(f"{len(inactivas)} celdas de oof que el modelo no califica: {inactivas[:5]}")

  # Celdas de las pruebas codificadas que no tienen predicción fuera de partición (conservan la del conjunto).
  codificados = set(oof["codigo"])
  hechas = set(zip(oof["codigo"], oof["item_id"], oof["dim"]))
  restantes = [(c, it, d) for i, (c, it) in df.loc[abiertas & df["codigo"].isin(codificados), ["codigo", "item_id"]].iterrows()
               for d in ALL_DIMS if pd.notna(df.at[i, f"pred_{d}"]) and (c, it, d) not in hechas]

  salida = Path(a.salida)
  df.to_csv(salida, index=False, encoding="utf-8")
  agregar_por_estudiante(df).to_csv(salida.with_name(salida.stem + "_por_estudiante.csv"), index=False, encoding="utf-8")
  cola = cola_revision(df)
  if len(cola):
    cola.to_csv(salida.with_name(salida.stem + "_cola_revision.csv"), index=False, encoding="utf-8")

  print(f"{a.momento}: {len(oof)} celdas sustituidas en {len(codificados)} pruebas codificadas "
        f"({int(df['fuera_de_particion'].sum())} respuestas).")
  print(f"Celdas de esas pruebas que conservan la nota del conjunto (sin predicción fuera de partición): {len(restantes)}")
  for r in restantes:
    print("  ", r)
  print(f"Archivo final: {salida}")


if __name__ == "__main__":
  main()
