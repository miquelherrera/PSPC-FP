"""Base de análisis longitudinal (T0, T1 y, cuando exista, T2).

Une, para cada momento, las notas del modelo (`<m>_calificado.csv`), la nota
de A-I.2 (`<m>_calificacion_ai2.csv`) y los datos del formulario
(`<m>_consolidado_crudas.csv`), y enlaza a cada cadete entre momentos.

Enlace entre momentos
---------------------
* Por defecto, solo los códigos idénticos.
* Además, las parejas marcadas con «sí» en la columna «confirmado (sí/no)» de
  la hoja «Correspondencia T0-T1» del informe de T1. Al confirmar más parejas,
  basta con volver a ejecutar el script.

Grupo y escuela
---------------
La escuela se toma del formulario (coincide con la carpeta de entrega, salvo
las excepciones de `CORRECCIONES_ESCUELA`). El grupo sigue el documento
«Diseño muestral y aleatorización v1.0».

Regla de validez (items_metadata, decidida en noviembre de 2026)
---------------------------------------------------------------
* Un ítem en blanco es un dato ausente: no tiene nota (nunca 0).
* A-I.2 cuenta como respondido solo con las seis afirmaciones clasificadas.
* Prueba válida: al menos 15 de los 18 ítems respondidos (`prueba_valida`);
  prueba completa: los 18 (`prueba_completa`). El análisis principal usa las
  válidas y el de sensibilidad, las completas.
* Puntuación principal: `media_celda`, la media (0 a 3) de las celdas de los
  ítems respondidos; también por dimensión (`media_<dimensión>`) y por
  constructo (`media_<constructo>`). `total_prorrateado` (media x 50) es solo
  una referencia en la escala 0-150.

Salidas
-------
* `base_larga.csv`: una fila por cadete y momento.
* `base_ancha.csv`: una fila por cadete, con las columnas de cada momento
  (`T0_…`, `T1_…`). Es la que se usa para el ANCOVA.

Uso:
    python construir_base.py
    python construir_base.py --momentos T0 T1 T2 --informe informe_T1.xlsx
    python construir_base.py --sufijo _anidado
        lee `<m>_calificado_anidado.csv` y escribe `base_larga_anidado.csv` y
        `base_ancha_anidado.csv`, sin tocar las bases anteriores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from items_metadata import (
    ALL_DIMS,
    CLAVE_AI2,
    ITEMS,
    MIN_ITEMS_PRUEBA_VALIDA,
    N_ITEMS_SECCION_A,
    columnas_esperadas,
    estado_prueba,
)

# Escuela -> (clave, grupo) según el diseño muestral. El orden importa: se
# usa la primera palabra clave que aparezca en el nombre declarado.
ESCUELAS = [
    (("medio ambiente", "upma"), "UPMA", "intervención"),
    (("armijos", "atahualpa"), "Atahualpa", "comparación"),
    (("catamayo",), "Catamayo", "comparación"),
    (("alquinga", "chambo"), "Chambo", "comparación"),
    (("rosero", "esperanza"), "La Esperanza", "comparación"),
    (("anrango", "san pablo"), "San Pablo del Lago", "comparación"),
    (("santo domingo",), "Santo Domingo", "comparación"),
    (("usca", "chimbo"), "Chimbo", "referencia normativa"),
    (("álava", "alava", "chone"), "Chone", "referencia normativa"),
    (("san diego",), "San Diego", "referencia normativa"),
    (("tungurahua", "viñas"), "Tungurahua", "referencia normativa"),
    (("froil",), "Froilán Jiménez Granda", "referencia normativa"),
    (("ramos basantes", "san miguel"), "San Miguel", "referencia normativa"),
    (("castillo sol", "tambillo"), "Tambillo", "referencia normativa"),
]

# Casos en que la escuela declarada no coincide con la carpeta de entrega.
# Casos en que la escuela declarada no coincide con la carpeta de entrega. Llevan el
# código del aspirante, así que se guardan en un archivo local que no se publica
# (correcciones_escuela.json, junto a este guion). Sin él, no se corrige ninguna escuela.
_RUTA_CORRECCIONES = Path(__file__).with_name("correcciones_escuela.json")
CORRECCIONES_ESCUELA = (
    json.loads(_RUTA_CORRECCIONES.read_text(encoding="utf-8"))
    if _RUTA_CORRECCIONES.exists() else {}
)

PATRON_IA = re.compile(
    r"\\\(|\\text\{|\*\*[^*]{2,}\*\*|(?:^|\s)#{2,}\s|"
    r"\b(?:aqu[ií] tienes|claro[,!]|espero que (?:esto|te) |en resumen,|como modelo de lenguaje)\b",
    flags=re.I,
)


def escuela_y_grupo(nombre: str) -> tuple[str, str]:
  bajo = re.sub(r'"+', "", str(nombre)).lower()
  for claves, clave, grupo in ESCUELAS:
    if any(k in bajo for k in claves):
      return clave, grupo
  return "sin identificar", "sin identificar"


def puntajes_momento(prefijo: str, sufijo: str = "") -> pd.DataFrame:
  """Una fila por cadete con sus puntajes en un momento."""
  larga = pd.read_csv(f"{prefijo}_calificado{sufijo}.csv", low_memory=False)
  ai2 = pd.read_csv(f"{prefijo}_calificacion_ai2.csv")
  crudas = pd.read_csv(f"{prefijo}_consolidado_crudas.csv", dtype=str, keep_default_na=False)

  larga = larga[larga["codigo"] != "SIN_CODIGO"]
  ai2 = ai2[ai2["codigo"] != "SIN_CODIGO"]
  crudas = crudas[crudas["codigo"] != "SIN_CODIGO"]
  larga["en_blanco"] = larga["en_blanco"].astype(str).str.lower().eq("true")

  # Celdas con nota (formato largo). Los ítems en blanco no tienen nota: la
  # regla de validez los trata como ausentes, nunca como 0.
  celdas = []
  for dim in ALL_DIMS:
    col = f"pred_{dim}"
    sub = larga[["codigo", "item_id", "constructo", col]].dropna(subset=[col])
    sub = sub.rename(columns={col: "nota"}).assign(dimension=dim)
    celdas.append(sub)
  if "respondido" in ai2.columns:
    ai2_resp = ai2["respondido"].astype(str).str.lower().eq("true")
  else:  # salidas antiguas de calificar_ai2.py
    ai2_resp = ai2["afirmaciones_respondidas"].eq(len(CLAVE_AI2))
  ai2_celdas = ai2.loc[ai2_resp, ["codigo", "item", "razonamiento"]].rename(
      columns={"item": "item_id", "razonamiento": "nota"}
  ).assign(constructo=ITEMS["A-I.2"].constructo, dimension="razonamiento")
  celdas = pd.concat(celdas + [ai2_celdas], ignore_index=True)
  celdas["nota"] = pd.to_numeric(celdas["nota"], errors="coerce")
  celdas = celdas.dropna(subset=["nota"])

  # Ítems respondidos: 17 abiertos (en_blanco=False) + A-I.2 con las 6 marcas.
  abiertos = larga.groupby("codigo")["en_blanco"].apply(lambda b: int((~b).sum()))
  ai2_ok = pd.Series(ai2_resp.values, index=ai2["codigo"]).groupby(level=0).last().astype(int)
  codigos = sorted(set(abiertos.index) | set(ai2_ok.index))
  n_resp = abiertos.reindex(codigos, fill_value=0) + ai2_ok.reindex(codigos, fill_value=0)

  fila = pd.DataFrame(index=pd.Index(codigos, name="codigo"))
  fila["items_respondidos"] = n_resp
  fila["items_ausentes"] = N_ITEMS_SECCION_A - fila["items_respondidos"]
  fila["estado_prueba"] = fila["items_respondidos"].map(estado_prueba)
  fila["prueba_valida"] = fila["items_respondidos"] >= MIN_ITEMS_PRUEBA_VALIDA
  fila["prueba_completa"] = fila["items_respondidos"] >= N_ITEMS_SECCION_A
  g = celdas.groupby("codigo")["nota"]
  fila["celdas_con_nota"] = g.size()
  fila["celdas_con_nota"] = fila["celdas_con_nota"].fillna(0).astype(int)
  # Puntuación principal: media por celda (0 a 3) de los ítems respondidos.
  fila["media_celda"] = g.mean()
  # Solo como referencia: media por celda llevada a la escala 0-150.
  fila["total_prorrateado"] = fila["media_celda"] * 50
  for dim, sub in celdas.groupby("dimension"):
    fila[f"media_{dim}"] = sub.groupby("codigo")["nota"].mean()
  for constructo, sub in celdas.groupby("constructo"):
    fila[f"media_{constructo.lower()}"] = sub.groupby("codigo")["nota"].mean()
  fila["aciertos_AI2"] = ai2.drop_duplicates("codigo", keep="last").set_index("codigo")["aciertos"]
  fila["AI2_respondido"] = ai2_ok.reindex(codigos, fill_value=0).astype(bool)

  # Datos del formulario
  textos = crudas[[c for c in columnas_esperadas() if c in crudas.columns]].astype(str).agg(" ".join, axis=1)
  meta = pd.DataFrame({
      "codigo": crudas["codigo"],
      "escuela_declarada": crudas.get("escuela", ""),
      "sexo": crudas.get("sexo", ""),
      "edad": pd.to_numeric(crudas.get("edad", ""), errors="coerce"),
      "duracion_min": (pd.to_numeric(crudas.get("duracion_seg", ""), errors="coerce") / 60).round(1),
      "senal_ia": textos.str.contains(PATRON_IA).values,
      "fecha": crudas.get("timestamp", ""),
  }).drop_duplicates("codigo").set_index("codigo")
  base = meta.join(fila, how="inner")
  eg = base["escuela_declarada"].map(escuela_y_grupo)
  base["escuela"] = [e for e, _ in eg]
  base["grupo"] = [gr for _, gr in eg]
  for codigo, escuela in CORRECCIONES_ESCUELA.items():
    if codigo in base.index:
      base.loc[codigo, "escuela"] = escuela
      base.loc[codigo, "grupo"] = next(gr for _, cl, gr in ESCUELAS if cl == escuela)
  return base.reset_index()


def leer_parejas(ruta_informe: str | None) -> dict[str, str]:
  """codigo_T1 -> codigo_T0 para las parejas confirmadas con «sí»."""
  if not ruta_informe or not Path(ruta_informe).exists():
    return {}
  tabla = pd.read_excel(ruta_informe, sheet_name="Correspondencia T0-T1", dtype=str).fillna("")
  si = tabla["confirmado (sí/no)"].str.strip().str.lower().str.startswith("s")
  tabla = tabla[si & tabla["candidato_T0"].ne("")]
  return dict(zip(tabla["codigo_T1"], tabla["candidato_T0"]))


def main() -> None:
  ap = argparse.ArgumentParser(description="Construye la base de análisis longitudinal")
  ap.add_argument("--momentos", nargs="+", default=["T0", "T1"])
  ap.add_argument("--informe", default="informe_T1.xlsx",
                  help="Informe con la hoja «Correspondencia T0-T1»")
  ap.add_argument("--sufijo", default="",
                  help="Sufijo del archivo calificado y de las bases (p. ej. _anidado)")
  args = ap.parse_args()
  suf = args.sufijo

  parejas = leer_parejas(args.informe)
  partes = []
  for m in args.momentos:
    prefijo = m.lower()
    if not Path(f"{prefijo}_calificado{suf}.csv").exists():
      print(f"Aviso: falta {prefijo}_calificado{suf}.csv; se omite {m}.")
      continue
    b = puntajes_momento(prefijo, suf).assign(momento=m)
    b["id_cadete"] = b["codigo"].map(lambda c: parejas.get(c, c)) if m != "T0" else b["codigo"]
    partes.append(b)

  larga = pd.concat(partes, ignore_index=True)
  primeras = ["id_cadete", "momento", "codigo", "grupo", "escuela", "sexo", "edad"]
  larga = larga[primeras + [c for c in larga.columns if c not in primeras]]
  larga.to_csv(f"base_larga{suf}.csv", index=False, encoding="utf-8")

  # Base ancha: datos fijos del cadete + columnas por momento
  fijas = larga.sort_values("momento").drop_duplicates("id_cadete")[["id_cadete", "grupo", "escuela", "sexo"]]
  variables = [c for c in larga.columns if c not in ("id_cadete", "momento", "grupo", "escuela", "sexo", "escuela_declarada")]
  ancha = larga.pivot(index="id_cadete", columns="momento", values=variables)
  ancha.columns = [f"{m}_{v}" for v, m in ancha.columns]
  ancha = fijas.set_index("id_cadete").join(ancha).reset_index()
  for m in args.momentos:
    if f"{m}_codigo" in ancha:
      ancha[f"tiene_{m}"] = ancha[f"{m}_codigo"].notna()
  ancha.to_csv(f"base_ancha{suf}.csv", index=False, encoding="utf-8")

  # Resumen
  print(f"Parejas confirmadas en el informe: {len(parejas)}")
  print("\nCadetes por grupo y momento:")
  print(pd.crosstab(larga["grupo"], larga["momento"]).to_string())
  if {"tiene_T0", "tiene_T1"} <= set(ancha.columns):
    ambos = ancha[ancha["tiene_T0"] & ancha["tiene_T1"]]
    print("\nCadetes con T0 y T1 (enlazados):")
    print(ambos.groupby("grupo").size().to_string())
    solo_t1 = ancha[~ancha["tiene_T0"] & ancha["tiene_T1"]]
    print(f"Cadetes con T1 sin T0: {len(solo_t1)}")
  print("\nPruebas válidas (al menos 15 de 18 ítems) y completas (18), por grupo y momento:")
  print(larga.groupby(["grupo", "momento"]).agg(
      cadetes=("codigo", "size"),
      validas=("prueba_valida", "sum"),
      completas=("prueba_completa", "sum"),
  ).to_string())
  if {"T0_prueba_valida", "T1_prueba_valida"} <= set(ancha.columns):
    ambos = ancha[ancha["tiene_T0"] & ancha["tiene_T1"]]
    val = ambos[ambos["T0_prueba_valida"].eq(True) & ambos["T1_prueba_valida"].eq(True)]
    comp = ambos[ambos["T0_prueba_completa"].eq(True) & ambos["T1_prueba_completa"].eq(True)]
    print(f"\nEnlazados T0-T1: {len(ambos)} | válidos en ambos: {len(val)} | completos en ambos: {len(comp)}")
  sin_escuela = larga[larga["grupo"] == "sin identificar"]
  if len(sin_escuela):
    print(f"\nAviso: {len(sin_escuela)} filas con escuela no identificada:",
          sin_escuela["escuela_declarada"].unique()[:5])
  print(f"\nArchivos escritos: base_larga{suf}.csv, base_ancha{suf}.csv")


if __name__ == "__main__":
  main()
