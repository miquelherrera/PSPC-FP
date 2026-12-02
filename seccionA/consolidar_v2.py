"""Consolidación de formularios individuales en una matriz única (v2).

Cambios respecto a v1
---------------------
* El mapeo de ítems se importa de `items_metadata` (fuente única de verdad),
  con lo que se incorpora A-I.2, que faltaba.
* El texto se ensambla con `ensamblar_respuesta()`, idéntica a la usada en
  entrenamiento e inferencia.
* Lee TODAS las filas de cada archivo, no solo la primera: si un archivo trae
  varios envíos, ya no se pierden silenciosamente.
* Desduplicación por marca temporal cuando existe, no por orden de glob (que
  depende del sistema de archivos y no es reproducible).
* Registra procedencia (`archivo_origen`) para poder auditar cada fila.
* Normaliza metadatos (código, edad, sexo, provincia) y valida rangos.
* Logging estructurado y reporte de calidad al final.
"""

from __future__ import annotations

import csv
import glob
import io
import logging
import os
import re
from pathlib import Path
import unicodedata

import pandas as pd

from calidad_datos import (
    auditar_cobertura_formulario,
    auditar_respuestas,
    reporte_cobertura,
)
from config import Config, configurar_logging, fijar_semilla
from items_metadata import (
    ALL_DIMS,
    IGNORE_INDEX,
    ITEMS,
    columnas_esperadas,
    ensamblar_respuesta,
)

logger = logging.getLogger("pspc.consolidar")

ENCODINGS = ("utf-8-sig", "utf-8", "latin1", "cp1252", "iso-8859-1")
COLS_TIMESTAMP = ("timestamp", "marca temporal", "fecha", "fecha_envio", "hora")


# ---------------------------------------------------------------------------
# Lectura robusta
# ---------------------------------------------------------------------------


def _normalizar_columnas(df: pd.DataFrame) -> pd.DataFrame:
  """Quita espacios y BOM de los nombres de columna sin alterar mayúsculas."""
  # Además de BOM y espacios, quita comillas y «;» que Excel o el rescate
  # tolerante dejan pegados al nombre (p. ej. 'AVI3c;;;' en lugar de 'AVI3c').
  df.columns = [str(c).replace("\ufeff", "").strip().strip(';"\' ').strip() for c in df.columns]
  return df


def _detectar_separador(ruta: str, enc: str) -> str:
  """Coma (formulario) o punto y coma (CSV vuelto a guardar con Excel en español)."""
  with open(ruta, "r", encoding=enc) as f:
    cabecera = f.readline()
  candidatos = {",": cabecera.count(","), ";": cabecera.count(";"), "\t": cabecera.count("\t")}
  return max(candidatos, key=candidatos.get)


def _filas_reparadas(lineas: list[str]) -> pd.DataFrame | None:
  """Interpreta líneas que vuelven a ser el CSV original del formulario."""
  filas = list(csv.reader(lineas, delimiter=","))
  if len(filas) < 2 or not filas[0] or not filas[0][0].strip().lower().endswith("timestamp"):
    return None
  cabecera = [c.replace("\ufeff", "").strip() for c in filas[0]]
  datos = []
  for fila in filas[1:]:
    # Excel suele añadir filas sobrantes (";;;;" o celdas sueltas): una fila
    # real del formulario tiene tantos campos como la cabecera.
    if len(fila) < len(cabecera) // 2 or not any(c.strip(" ;\t") for c in fila):
      continue
    fila = (fila + [""] * len(cabecera))[: len(cabecera)]
    datos.append(fila)
  return _normalizar_columnas(pd.DataFrame(datos, columns=cabecera)) if datos else None


def reparar_guardado_excel(ruta: str) -> pd.DataFrame | None:
  """Recupera un formulario que se abrió y se volvió a guardar con Excel.

  Excel en español espera «;» como separador: al abrir el CSV del formulario
  (separado por comas) mete cada línea entera en la columna A y solo la parte
  donde una respuesta contiene «;». Al guardar, cada línea queda envuelta
  como un único texto. Volver a unir las celdas con «;» reconstruye la línea
  original, que después se lee como un CSV normal.
  """
  ext = os.path.splitext(ruta)[1].lower()
  lineas: list[str] = []
  try:
    if ext in (".xlsx", ".xls"):
      bruto = pd.read_excel(ruta, header=None, dtype=str)
      for _, fila in bruto.iterrows():
        celdas = ["" if pd.isna(c) else str(c) for c in fila]
        while celdas and celdas[-1] == "":
          celdas.pop()
        if celdas:
          lineas.append(";".join(celdas))
    else:
      for enc in ENCODINGS:
        try:
          with open(ruta, "r", encoding=enc, newline="") as f:
            texto = f.read()
          break
        except UnicodeDecodeError:
          continue
      else:
        return None
      for fila in csv.reader(io.StringIO(texto.lstrip("\ufeff")), delimiter=";"):
        while fila and fila[-1] == "":
          fila.pop()  # Excel rellena las filas cortas con «;» al final
        if fila:
          lineas.append(";".join(fila))
  except Exception as e:
    logger.debug("%s: reparación fallida (%s)", ruta, e)
    return None
  return _filas_reparadas(lineas)


def leer_archivo(ruta: str) -> pd.DataFrame | None:
  """Lee CSV/XLSX/XLS con niveles sucesivos de rescate.

  A diferencia de v1, informa por qué falló cada intento en lugar de tragarse
  la excepción, y devuelve todas las filas del archivo.
  """
  ext = os.path.splitext(ruta)[1].lower()

  if ext in (".xlsx", ".xls"):
    try:
      return _normalizar_columnas(pd.read_excel(ruta))
    except Exception as e:  # extensión falseada: seguimos con CSV
      logger.debug("%s: lectura Excel falló (%s); se intenta como CSV", ruta, e)

  for enc in ENCODINGS:
    try:
      sep = _detectar_separador(ruta, enc)
      if sep != ",":
        logger.warning(
            "%s: separador '%s' (archivo vuelto a guardar fuera del formulario)",
            os.path.basename(ruta), sep,
        )
      return _normalizar_columnas(pd.read_csv(ruta, encoding=enc, sep=sep))
    except UnicodeDecodeError:
      continue
    except Exception:
      try:
        df = pd.read_csv(
            ruta,
            encoding=enc,
            sep=sep,
            engine="python",
            on_bad_lines="skip",
            quoting=csv.QUOTE_MINIMAL,
        )
        logger.warning("%s: leído en modo tolerante (líneas malas omitidas)", ruta)
        return _normalizar_columnas(df)
      except Exception:
        continue

  # Rescate final para comillas rotas / EOF corrupto
  for enc in ENCODINGS:
    try:
      with open(ruta, "r", encoding=enc, errors="ignore") as f:
        lineas = f.read().splitlines()
      if len(lineas) < 2:
        continue
      filas = list(
          csv.reader(lineas, delimiter=",", quoting=csv.QUOTE_NONE, escapechar="\\")
      )
      headers = [h.strip("\"' ") for h in filas[0]]
      datos = []
      for fila in filas[1:]:
        fila = [d.strip("\"' ") for d in fila]
        if len(fila) < len(headers):
          fila += [""] * (len(headers) - len(fila))
        datos.append(fila[: len(headers)])
      if datos:
        logger.warning("%s: recuperado por rescate tolerante", ruta)
        return _normalizar_columnas(pd.DataFrame(datos, columns=headers))
    except Exception:
      continue

  logger.error("No se pudo recuperar el archivo: %s", ruta)
  return None


# ---------------------------------------------------------------------------
# Normalización de metadatos
# ---------------------------------------------------------------------------


def _limpiar_codigo(valor) -> str:
  """Normaliza el código de participante (mayúsculas, sin acentos ni espacios)."""
  txt = str(valor).strip()
  if not txt or txt.lower() in {"nan", "none"}:
    return "SIN_CODIGO"
  txt = unicodedata.normalize("NFKD", txt).encode("ascii", "ignore").decode()
  return txt.upper().replace(" ", "")


def _numero_o_nan(valor, minimo=None, maximo=None, etiqueta="") -> float:
  try:
    n = float(str(valor).strip().replace(",", "."))
  except (TypeError, ValueError):
    return float("nan")
  if minimo is not None and n < minimo:
    logger.warning("Valor fuera de rango en %s: %s", etiqueta, valor)
    return float("nan")
  if maximo is not None and n > maximo:
    logger.warning("Valor fuera de rango en %s: %s", etiqueta, valor)
    return float("nan")
  return n


def _limpiar_escuela(valor) -> str | None:
  """Unifica el nombre de la escuela.

  Los archivos que pasaron por Excel o por el rescate tolerante pueden traer
  las comillas multiplicadas (EFP \"\"\"\"Froilán...\"\"\"\"), y la misma escuela se
  contaría como dos distintas al agrupar.
  """
  txt = str(valor).strip()
  if not txt or txt.lower() in {"nan", "none"}:
    return None
  txt = re.sub(r'"{2,}', '"', txt)
  return re.sub(r"\s+", " ", txt).strip()


def _extraer_metadatos(row: pd.Series) -> dict:
  return {
      "codigo": _limpiar_codigo(row.get("codigo", "SIN_CODIGO")),
      "edad": _numero_o_nan(row.get("edad"), 16, 75, "edad"),
      "sexo": str(row.get("sexo", "")).strip() or None,
      "provincia": str(row.get("provincia", "")).strip() or None,
      "escuela": _limpiar_escuela(row.get("escuela", "")),
      "meses_formacion": _numero_o_nan(
          row.get("meses_formacion"), 0, 120, "meses_formacion"
      ),
  }


def _timestamp(row: pd.Series):
  for col in COLS_TIMESTAMP:
    for candidata in row.index:
      if str(candidata).strip().lower() == col:
        valor = str(row[candidata]).strip()
        # El formulario exporta en formato ISO (2026-09-15 10:00:00); si el
        # archivo pasó por Excel puede venir como 15/09/2026 10:00.
        ts = pd.to_datetime(valor, errors="coerce", format="ISO8601")
        if pd.isna(ts):
          ts = pd.to_datetime(valor, errors="coerce", dayfirst=True)
        return ts
  return pd.NaT


# ---------------------------------------------------------------------------
# Consolidación
# ---------------------------------------------------------------------------


def ruta_crudas(cfg: Config) -> Path:
  """`t0_consolidado.csv` -> `t0_consolidado_crudas.csv`."""
  base = Path(cfg.archivo_consolidado)
  return base.with_name(f"{base.stem}_crudas{base.suffix}")


def construir_matriz_unificada(cfg: Config) -> pd.DataFrame:
  carpeta = cfg.carpeta_respuestas
  archivos: list[str] = []
  for ext in ("*.csv", "*.xlsx", "*.xls"):
    archivos.extend(glob.glob(os.path.join(carpeta, "**", ext), recursive=True))

  archivos = sorted(
      f
      for f in archivos
      if not os.path.basename(f).startswith(("matriz_consolidada", "~$", "."))
      and "_consolidado" not in os.path.basename(f)
  )

  if not archivos:
    raise FileNotFoundError(
        f"No hay archivos CSV/Excel en '{carpeta}'. Revisa"
        " --carpeta-respuestas."
    )

  logger.info("Ruta: '%s' | %d archivos a procesar", carpeta, len(archivos))

  filas: list[dict] = []
  crudas: list[dict] = []  # una fila por envío, con todas las columnas originales
  ok, fallidos, sin_codigo, reparados = 0, [], 0, 0
  filas_vacias, archivos_sin_codigo = 0, []
  cobertura_auditada = False

  for ruta in archivos:
    try:
      df = leer_archivo(ruta)
      if df is None or df.empty:
        fallidos.append(ruta)
        continue

      # Archivo abierto y guardado con Excel: la línea entera quedó en una celda.
      if not set(columnas_esperadas()) & set(df.columns):
        reparado = reparar_guardado_excel(ruta)
        if reparado is not None and set(columnas_esperadas()) & set(reparado.columns):
          logger.warning(
              "%s: recuperado (se había abierto y guardado con Excel)",
              os.path.basename(ruta),
          )
          df = reparado
          reparados += 1

      if not cobertura_auditada:
        auditar_cobertura_formulario(df, os.path.basename(ruta))
        cobertura_auditada = True

      # Un archivo sin ninguna columna del instrumento no es un formulario
      # legible: mejor rechazarlo con nombre que dejar un participante fantasma.
      if not set(columnas_esperadas()) & set(df.columns) or "codigo" not in df.columns:
        logger.error(
            "%s: no se reconocen las columnas del formulario; archivo descartado."
            " Ábrelo con un editor de texto para ver qué le pasó.",
            os.path.basename(ruta),
        )
        fallidos.append(ruta)
        continue

      # v1 leía solo df.iloc[0]; aquí procesamos todas las filas.
      for _, row in df.iterrows():
        meta = _extraer_metadatos(row)
        tiene_respuestas = any(ensamblar_respuesta(row, it) for it in ITEMS.values())
        if not tiene_respuestas and meta["codigo"] == "SIN_CODIGO":
          # Fila sin código y sin respuestas (p. ej., línea sobrante de Excel).
          filas_vacias += 1
          continue
        if meta["codigo"] == "SIN_CODIGO":
          sin_codigo += 1
          archivos_sin_codigo.append(os.path.basename(ruta))
        ts = _timestamp(row)
        crudas.append({
            **row.to_dict(),
            "codigo": meta["codigo"],
            "archivo_origen": os.path.basename(ruta),
            "timestamp": ts,
        })

        for item_id, item in ITEMS.items():
          texto = ensamblar_respuesta(row, item)
          if not texto:
            continue

          registro = {
              **meta,
              "item_id": item_id,
              "constructo": item.constructo,
              "enunciado_item": item.enunciado,
              "respuesta_estudiante": texto,
              "archivo_origen": os.path.basename(ruta),
              "timestamp": ts,
          }
          for dim in ALL_DIMS:
            registro[dim] = None if dim in item.dims_activas else IGNORE_INDEX
          filas.append(registro)

      ok += 1
    except Exception as e:
      logger.exception("Error procesando %s: %s", ruta, e)
      fallidos.append(ruta)

  if not filas:
    raise RuntimeError("No se extrajo ninguna respuesta. Revisa el mapeo de columnas.")

  df_master = pd.DataFrame(filas)

  # Desduplicación reproducible: el envío más reciente gana; si no hay
  # timestamp, gana el de respuesta más extensa (proxy de envío completo).
  antes = len(df_master)
  df_master["_len"] = df_master["respuesta_estudiante"].str.len()
  df_master = (
      df_master.sort_values(
          ["codigo", "item_id", "timestamp", "_len"], na_position="first"
      )
      .drop_duplicates(subset=["codigo", "item_id"], keep="last")
      .drop(columns="_len")
      .reset_index(drop=True)
  )
  if antes != len(df_master):
    logger.info("Duplicados eliminados: %d (%d -> %d)", antes - len(df_master), antes, len(df_master))

  if filas_vacias:
    logger.info("Filas vacías descartadas (sin código ni respuestas): %d", filas_vacias)
  if sin_codigo:
    logger.warning(
        "%d filas con respuestas pero sin código de participante: quedarán"
        " agrupadas bajo 'SIN_CODIGO'. Archivos: %s",
        sin_codigo, archivos_sin_codigo,
    )
  if reparados:
    logger.warning("%d archivos recuperados tras haber pasado por Excel.", reparados)
  if fallidos:
    logger.warning("%d archivos no procesados: %s", len(fallidos), [os.path.basename(f) for f in fallidos])

  df_master = auditar_respuestas(df_master, cfg.min_caracteres_respuesta)
  reporte_cobertura(df_master)

  salida = Path(cfg.archivo_consolidado)
  df_master.to_csv(salida, index=False, encoding="utf-8")

  # Respuestas crudas en formato ancho (una fila por participante, columnas
  # originales del formulario). Las necesitan preparar_entrenamiento_v2.py
  # (piloto) y calificar_ai2.py (radios H/I de A-I.2).
  df_crudas = pd.DataFrame(crudas)
  if "escuela" in df_crudas.columns:
    df_crudas["escuela"] = df_crudas["escuela"].map(_limpiar_escuela)
  df_crudas = (
      df_crudas.sort_values(["codigo", "timestamp"], na_position="first")
      .drop_duplicates(subset=["codigo"], keep="last")
      .reset_index(drop=True)
  )
  salida_crudas = ruta_crudas(cfg)
  df_crudas.to_csv(salida_crudas, index=False, encoding="utf-8")
  logger.info(
      "Respuestas crudas: %d participantes -> '%s'", len(df_crudas), salida_crudas
  )
  logger.info(
      "Consolidación finalizada: %d archivos, %d filas únicas -> '%s'",
      ok,
      len(df_master),
      salida,
  )
  return df_master


def main() -> None:
  cfg = Config.desde_cli("Consolida formularios PSPC-FP en una matriz única")
  cfg.crear_directorios()
  configurar_logging(archivo=Path(cfg.dir_logs) / "consolidar.log")
  fijar_semilla(cfg.seed)
  construir_matriz_unificada(cfg)


if __name__ == "__main__":
  main()
