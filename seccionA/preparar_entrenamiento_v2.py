"""Construcción del gold standard de entrenamiento (v2).

Cambios respecto a v1
---------------------
* Usa `items_metadata` en lugar de un segundo mapeo divergente: las etiquetas
  de campo ahora coinciden exactamente con las de consolidación e inferencia
  (en v1 diferían, p. ej. "[a) Orden]" vs "[a) Jerarquización y
  justificación]", lo que introducía train/serve skew).
* Valida existencia de archivos y columnas antes de trabajar.
* Diagnostica el `merge`: informa cuántas calificaciones quedaron huérfanas y
  cuántos textos sin calificar, en vez de perderlos en silencio con un
  `how="inner"` sin control.
* Valida el rango de las calificaciones y su coherencia con la rúbrica.
* Marca inactivas (-100) solo las dimensiones que la rúbrica declara
  inactivas; un NaN en una dimensión ACTIVA es un hueco de codificación y se
  reporta, no se disfraza de "no aplica" como hacía v1.
* Emite un reporte de distribución de clases (clave para decidir si el QWK es
  interpretable).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from calidad_datos import (
    ErrorDeDatos,
    auditar_cobertura_formulario,
    auditar_respuestas,
    reporte_cobertura,
    reporte_distribucion,
    validar_calificaciones,
    validar_coherencia_rubrica,
    validar_columnas,
)
from config import Config, configurar_logging, fijar_semilla
from items_metadata import (
    ALL_DIMS,
    IGNORE_INDEX,
    ITEMS,
    ensamblar_respuesta,
    items_clave_objetiva,
    MIN_ITEMS_PRUEBA_VALIDA,
    N_ITEMS_SECCION_A,
    estado_prueba,
    items_respondidos,
)

logger = logging.getLogger("pspc.preparar")


def _cargar(ruta: str, etiqueta: str) -> pd.DataFrame:
  p = Path(ruta)
  if not p.exists():
    raise FileNotFoundError(f"{etiqueta}: no se encuentra '{ruta}'")
  df = pd.read_csv(p, encoding="utf-8-sig")
  df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
  logger.info("%s: %d filas, %d columnas ('%s')", etiqueta, len(df), df.shape[1], ruta)
  return df


def extraer_textos(df_textos: pd.DataFrame) -> pd.DataFrame:
  """Convierte el formulario ancho en filas (codigo, item_id, texto).

  Los ítems de clave objetiva se excluyen: no los califica el transformer.
  """
  omitidos = items_clave_objetiva()
  if omitidos:
    logger.info("Excluidos del entrenamiento por clave objetiva: %s", omitidos)
  registros = []
  for _, row in df_textos.iterrows():
    codigo = str(row["codigo"]).strip().upper()
    for item_id, item in ITEMS.items():
      if item.clave_objetiva:
        continue
      texto = ensamblar_respuesta(row, item)
      if texto:
        registros.append({
            "codigo": codigo,
            "item_id": item_id,
            "respuesta_estudiante": texto,
        })
  df = pd.DataFrame(registros)
  logger.info(
      "Textos extraídos: %d respuestas de %d participantes",
      len(df),
      df["codigo"].nunique() if len(df) else 0,
  )
  return df


def diagnosticar_merge(
    df_calif: pd.DataFrame, df_textos: pd.DataFrame, df_merge: pd.DataFrame
) -> dict:
  """Explica qué se perdió en el cruce, en vez de aceptarlo en silencio."""
  # Los ítems de clave objetiva se excluyen a propósito: no son huérfanos.
  objetivos = set(items_clave_objetiva())
  df_calif = df_calif[~df_calif["item_id"].isin(objetivos)]
  claves_calif = set(zip(df_calif["codigo"], df_calif["item_id"]))
  claves_texto = set(zip(df_textos["codigo"], df_textos["item_id"]))

  huerfanas = claves_calif - claves_texto
  sin_calificar = claves_texto - claves_calif

  logger.info(
      "Cruce textos x calificaciones: %d emparejadas | %d calificaciones sin"
      " texto | %d textos sin calificar",
      len(df_merge),
      len(huerfanas),
      len(sin_calificar),
  )
  if huerfanas:
    logger.warning(
        "Calificaciones huérfanas (revisa códigos mal escritos): %s",
        sorted(huerfanas)[:10],
    )
    codigos_hu = {c for c, _ in huerfanas}
    if codigos_hu - set(df_textos["codigo"]):
      logger.warning(
          "Códigos presentes en calificaciones pero no en el piloto: %s",
          sorted(codigos_hu - set(df_textos["codigo"]))[:10],
      )
  if len(df_merge) == 0:
    raise ErrorDeDatos(
        "El cruce quedó vacío. Causa habitual: los códigos no coinciden"
        " (mayúsculas, espacios) o 'item' no se renombró a 'item_id'."
    )
  return {
      "emparejadas": len(df_merge),
      "calificaciones_huerfanas": len(huerfanas),
      "textos_sin_calificar": len(sin_calificar),
  }


def marcar_inactivas(df: pd.DataFrame) -> pd.DataFrame:
  """Aplica la máscara de la rúbrica y reporta huecos de codificación.

  v1 hacía `fillna(-100)` sobre todas las dimensiones: un ítem que el
  codificador dejó en blanco por descuido se volvía indistinguible de una
  dimensión que la rúbrica no evalúa. Aquí se separan los dos casos.
  """
  df = df.copy()
  huecos = 0

  for dim in ALL_DIMS:
    if dim not in df.columns:
      df[dim] = IGNORE_INDEX
      continue
    for item_id, item in ITEMS.items():
      mask_item = df["item_id"] == item_id
      if dim in item.dims_sin_datos_piloto:
        n = int(mask_item.sum())
        if n:
          logger.warning(
              "%s / %s: dimensión activa en la rúbrica pero sin datos"
              " utilizables en el piloto; se excluye del entrenamiento (%d"
              " filas).", item_id, dim, n,
          )
        df.loc[mask_item, dim] = IGNORE_INDEX
      elif dim in item.dims_activas:
        vacias = mask_item & df[dim].isna()
        if vacias.any():
          huecos += int(vacias.sum())
          logger.warning(
              "%s: %d respuestas sin calificar en la dimensión activa '%s';"
              " se excluyen de la pérdida.",
              item_id,
              int(vacias.sum()),
              dim,
          )
          df.loc[vacias, dim] = IGNORE_INDEX
      else:
        df.loc[mask_item, dim] = IGNORE_INDEX

    df[dim] = df[dim].fillna(IGNORE_INDEX).astype(int)

  if huecos:
    logger.warning(
        "TOTAL de huecos de codificación: %d celdas activas sin nota. Si la"
        " cifra es alta, completa la codificación antes de entrenar.",
        huecos,
    )
  return df


REGLAS_ORO = {"completas", "validas", "todas"}


def aplicar_regla_oro(
    df_textos_raw: pd.DataFrame, regla: str, dir_salida: str
) -> tuple[set[str], dict]:
  """Devuelve los códigos que entran en la regla de oro y un resumen.

  La completitud se calcula sobre las respuestas CRUDAS del formulario, con
  la definición única de items_metadata.item_respondido (A-I.2 solo cuenta si
  están las seis afirmaciones). Los excluidos se guardan con su motivo en
  <dir_salida>/exclusiones_regla_oro.csv.
  """
  if regla not in REGLAS_ORO:
    raise ValueError(f"regla_oro='{regla}' no válida; usa una de {sorted(REGLAS_ORO)}")

  crudas = df_textos_raw.copy()
  crudas["codigo"] = crudas["codigo"].astype(str).str.strip().str.upper()
  crudas = crudas.drop_duplicates(subset=["codigo"], keep="last")
  filas = []
  for _, row in crudas.iterrows():
    resp = items_respondidos(row)
    n = len(resp)
    filas.append({
        "codigo": row["codigo"],
        "n_items_respondidos": n,
        "estado_prueba": estado_prueba(n),
        "items_ausentes": ";".join(i for i in ITEMS if i not in resp),
    })
  tabla = pd.DataFrame(filas)

  if regla == "completas":
    entra = tabla["n_items_respondidos"] >= N_ITEMS_SECCION_A
  elif regla == "validas":
    entra = tabla["n_items_respondidos"] >= MIN_ITEMS_PRUEBA_VALIDA
  else:
    entra = tabla["n_items_respondidos"] > 0

  excluidos = tabla[~entra].copy()
  excluidos["motivo"] = f"no cumple la regla_oro='{regla}'"
  ruta = Path(dir_salida) / "exclusiones_regla_oro.csv"
  excluidos.to_csv(ruta, index=False, encoding="utf-8")

  resumen = {
      "regla_oro": regla,
      "cadetes_con_respuestas": int(len(tabla)),
      "completas_18": int((tabla["estado_prueba"] == "completa").sum()),
      "validas_15_a_17": int((tabla["estado_prueba"] == "valida").sum()),
      "no_validas": int((tabla["estado_prueba"] == "no_valida").sum()),
      "cadetes_que_entran": int(entra.sum()),
      "archivo_exclusiones": str(ruta),
  }
  logger.info(
      "Regla de oro '%s': entran %d de %d cadetes (completas=%d, válidas 15-17=%d,"
      " no válidas=%d). Excluidos y motivo -> '%s'",
      regla, resumen["cadetes_que_entran"], resumen["cadetes_con_respuestas"],
      resumen["completas_18"], resumen["validas_15_a_17"], resumen["no_validas"], ruta,
  )
  return set(tabla.loc[entra, "codigo"]), resumen


def preparar(cfg: Config) -> pd.DataFrame:
  df_textos_raw = _cargar(cfg.archivo_piloto, "Piloto (textos)")
  df_calif = _cargar(cfg.archivo_calificaciones, "Calificaciones")

  validar_columnas(df_textos_raw, ["codigo"], "Piloto")
  auditar_cobertura_formulario(df_textos_raw, "Piloto")

  if "item" in df_calif.columns and "item_id" not in df_calif.columns:
    df_calif = df_calif.rename(columns={"item": "item_id"})
  validar_columnas(df_calif, ["codigo", "item_id"], "Calificaciones")

  df_calif["codigo"] = df_calif["codigo"].astype(str).str.strip().str.upper()
  df_calif["item_id"] = df_calif["item_id"].astype(str).str.strip()

  # Códigos con sufijo (_B, _C): son cadetes DISTINTOS que
  # escribieron el mismo código. En la carpeta corregida del piloto cada
  # archivo lleva ya su código único (ver correcciones_piloto.csv), así que se
  # tratan como cualquier otro cadete. Las filas del libro que no tienen
  # archivo de respuestas (p. ej., codificaciones repetidas de una copia
  # idéntica) quedan fuera en el cruce y se informan en el
  # diagnóstico.

  codigos_oro, resumen_oro = aplicar_regla_oro(
      df_textos_raw, cfg.regla_oro, cfg.dir_salida
  )
  antes = df_calif["codigo"].nunique()
  df_calif = df_calif[df_calif["codigo"].isin(codigos_oro)].reset_index(drop=True)
  logger.info(
      "Calificaciones tras la regla de oro: %d de %d cadetes codificados",
      df_calif["codigo"].nunique(), antes,
  )

  desconocidos = sorted(set(df_calif["item_id"]) - set(ITEMS))
  if desconocidos:
    logger.warning(
        "Ítems calificados que no existen en el instrumento: %s", desconocidos
    )

  df_calif = validar_calificaciones(df_calif, estricto=False)
  validar_coherencia_rubrica(df_calif)

  df_textos = extraer_textos(df_textos_raw)

  df = pd.merge(df_calif, df_textos, on=["codigo", "item_id"], how="inner")
  diag = diagnosticar_merge(df_calif, df_textos, df)

  duplicados = df.duplicated(subset=["codigo", "item_id"]).sum()
  if duplicados:
    logger.warning(
        "%d pares (codigo, item_id) duplicados tras el cruce; se conserva el"
        " último.",
        duplicados,
    )
    df = df.drop_duplicates(subset=["codigo", "item_id"], keep="last")

  df = marcar_inactivas(df)
  df = auditar_respuestas(df, cfg.min_caracteres_respuesta)

  cobertura = reporte_cobertura(df)
  distribucion = reporte_distribucion(df)

  n_grupos = df["codigo"].nunique()
  if n_grupos < cfg.n_splits:
    logger.error(
        "Solo hay %d participantes y n_splits=%d: GroupKFold fallará. Reduce"
        " --n-splits.",
        n_grupos,
        cfg.n_splits,
    )

  salida = Path(cfg.archivo_dataset)
  df.to_csv(salida, index=False, encoding="utf-8")

  reporte = {
      "dataset": str(salida),
      "n_ejemplos": len(df),
      "regla_oro": resumen_oro,
      "merge": diag,
      "cobertura": cobertura,
      "distribucion": distribucion,
  }
  ruta_reporte = Path(cfg.dir_salida) / "reporte_dataset.json"
  ruta_reporte.write_text(
      json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8"
  )

  logger.info(
      "Dataset listo: %d ejemplos codificados en '%s' (reporte: %s)",
      len(df),
      salida,
      ruta_reporte,
  )
  return df


def main() -> None:
  cfg = Config.desde_cli("Prepara el gold standard de entrenamiento PSPC-FP")
  cfg.crear_directorios()
  configurar_logging(archivo=Path(cfg.dir_logs) / "preparar.log")
  fijar_semilla(cfg.seed)
  preparar(cfg)


if __name__ == "__main__":
  main()
