"""Acuerdo entre dos codificaciones de la Sección A (p. ej. humana e IA).

Compara los dos CSV largos que genera convertir_codificacion.py y calcula,
por dimensión, por ítem y en global: QWK, acuerdo exacto, acuerdo adyacente
(±1) y medias. Escribe además un Excel con todas las tablas.

Uso:
    python acuerdo_codificadores.py --a calificacion_seccionA_humana.csv --b calificacion_seccionA_IA.csv
"""

from __future__ import annotations

import argparse

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from items_metadata import ALL_DIMS, NUM_CLASSES

ETIQUETAS = list(range(NUM_CLASSES))


def a_largo(ruta: str) -> pd.DataFrame:
  df = pd.read_csv(ruta)
  df["codigo"] = df["codigo"].astype(str).str.strip().str.upper()
  return df.melt(
      id_vars=["codigo", "item"], value_vars=ALL_DIMS, var_name="dimension",
      value_name="nota",
  )


def resumen(g: pd.DataFrame) -> pd.Series:
  return pd.Series({
      "N": len(g),
      "QWK": cohen_kappa_score(g.nota_a, g.nota_b, weights="quadratic", labels=ETIQUETAS),
      "acuerdo_exacto_%": 100 * (g.nota_a == g.nota_b).mean(),
      "acuerdo_±1_%": 100 * ((g.nota_a - g.nota_b).abs() <= 1).mean(),
      "media_a": g.nota_a.mean(),
      "media_b": g.nota_b.mean(),
  })


def main() -> None:
  ap = argparse.ArgumentParser(description="Acuerdo entre dos codificaciones")
  ap.add_argument("--a", required=True, help="CSV largo de la codificación A (humana)")
  ap.add_argument("--b", required=True, help="CSV largo de la codificación B (IA)")
  ap.add_argument("--salida", default="acuerdo_codificadores.xlsx")
  args = ap.parse_args()

  a, b = a_largo(args.a), a_largo(args.b)
  solo_a = sorted(set(a.codigo) - set(b.codigo))
  solo_b = sorted(set(b.codigo) - set(a.codigo))
  if solo_a or solo_b:
    print(f"Códigos solo en A: {solo_a}")
    print(f"Códigos solo en B: {solo_b}")
    print("(No entran en la comparación. Si alguno es una errata, corrígelo en el Excel.)\n")

  m = a.merge(b, on=["codigo", "item", "dimension"], suffixes=("_a", "_b"))
  m = m.dropna(subset=["nota_a", "nota_b"])
  fuera = m[~m.nota_a.isin(ETIQUETAS) | ~m.nota_b.isin(ETIQUETAS)]
  if len(fuera):
    print("Celdas excluidas por valor fuera de 0-3:")
    print(fuera.to_string(index=False), "\n")
  m = m.drop(fuera.index)

  global_ = resumen(m).to_frame("global").T
  por_dim = m.groupby("dimension").apply(resumen)
  por_item = m.groupby("item").apply(resumen).sort_values("QWK")
  totales = m.groupby("codigo")[["nota_a", "nota_b"]].sum()
  confusion = pd.crosstab(m.nota_a.astype(int), m.nota_b.astype(int),
                          rownames=["A"], colnames=["B"])

  pd.set_option("display.width", 140)
  print(f"Pares comparados: {len(m)} | participantes: {m.codigo.nunique()}\n")
  print("GLOBAL\n", global_.round(2).to_string(), "\n")
  print("POR DIMENSIÓN\n", por_dim.round(2).to_string(), "\n")
  print("POR ÍTEM (de menor a mayor QWK)\n", por_item.round(2).to_string(), "\n")
  print(f"Puntaje total por participante: r = {totales.nota_a.corr(totales.nota_b):.3f}\n")
  print("MATRIZ DE CONFUSIÓN (filas A, columnas B)\n", confusion.to_string())

  with pd.ExcelWriter(args.salida) as xw:
    global_.round(3).to_excel(xw, sheet_name="Global")
    por_dim.round(3).to_excel(xw, sheet_name="Por dimensión")
    por_item.round(3).to_excel(xw, sheet_name="Por ítem")
    confusion.to_excel(xw, sheet_name="Confusión")
    totales.to_excel(xw, sheet_name="Totales por participante")
  print(f"\nTablas guardadas en '{args.salida}'")


if __name__ == "__main__":
  main()
