"""Calificación automática de la cohorte con el modelo entrenado (v2).

Cambios respecto a v1
---------------------
* Importa arquitectura y prompts de los módulos compartidos: se acabó el
  riesgo de que inferencia y entrenamiento vean textos distintos.
* Comprueba que el checkpoint y el tokenizer existan y avisa si el modelo se
  entrenó con una configuración distinta a la actual.
* Verifica que la matriz a calificar traiga las columnas de máscara; si no,
  las reconstruye desde la rúbrica en vez de fallar a mitad de camino.
* Añade entropía normalizada además de la probabilidad máxima: es mejor señal
  de duda del modelo que el simple máximo.
* Marca para revisión humana las celdas por debajo del umbral de confianza y
  produce un CSV separado con la cola de revisión.
* Agrega puntuaciones por estudiante y por constructo (lo que realmente se
  necesita para devolver resultados), no solo la matriz cruda.
* Barra de progreso, batching configurable y `torch.inference_mode`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from config import Config, configurar_logging, fijar_semilla
from items_metadata import (
    ALL_DIMS,
    IGNORE_INDEX,
    ITEMS,
    NIVELES,
    NUM_CLASSES,
    items_clave_objetiva,
    items_para_transformer,
)
from modelo import PSPCDataset, autocast, cargar_ensamble, decodificar

logger = logging.getLogger("pspc.predecir")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Preparación de la matriz
# ---------------------------------------------------------------------------


def preparar_matriz(df: pd.DataFrame) -> pd.DataFrame:
  """Garantiza columnas de máscara coherentes con la rúbrica vigente."""
  df = df.copy()
  requeridas = ["codigo", "item_id", "respuesta_estudiante"]
  faltantes = [c for c in requeridas if c not in df.columns]
  if faltantes:
    raise ValueError(f"La matriz no tiene las columnas {faltantes}")

  desconocidos = sorted(set(df["item_id"]) - set(ITEMS))
  if desconocidos:
    logger.warning(
        "Ítems no reconocidos (se calificarán con prompt genérico): %s",
        desconocidos,
    )

  # Los ítems con clave objetiva salen del flujo neuronal: se califican con
  # calificar_ai2.py y se fusionan después.
  objetivos = items_clave_objetiva()
  n_obj = int(df["item_id"].isin(objetivos).sum())
  if n_obj:
    logger.info(
        "Excluidos %d registros de ítems con clave objetiva %s: califícalos"
        " con calificar_ai2.py.", n_obj, objetivos,
    )
    df = df[~df["item_id"].isin(objetivos)].reset_index(drop=True)

  # Las celdas activas sin datos en el piloto no se pueden predecir: el modelo
  # nunca vio ejemplos etiquetados de esa combinación ítem/dimensión.
  for item_id, item in ITEMS.items():
    for dim in item.dims_sin_datos_piloto:
      mask = df["item_id"] == item_id
      if mask.any() and dim in df.columns:
        logger.warning(
            "%s / %s: sin datos de entrenamiento; se deja sin calificar.",
            item_id, dim,
        )
        df.loc[mask, dim] = IGNORE_INDEX

  for dim in ALL_DIMS:
    if dim not in df.columns:
      logger.warning("Columna de máscara '%s' ausente: se reconstruye desde la rúbrica.", dim)
      df[dim] = df["item_id"].map(
          lambda i: None if i in ITEMS and dim in ITEMS[i].dims_activas else IGNORE_INDEX
      )
    else:
      df[dim] = pd.to_numeric(df[dim], errors="coerce")

  return df


def mascara_activa(df: pd.DataFrame, dim: str) -> np.ndarray:
  """True donde la celda debe calificarse."""
  valores = pd.to_numeric(df[dim], errors="coerce")
  return (valores.isna() | (valores != IGNORE_INDEX)).to_numpy()


# ---------------------------------------------------------------------------
# Inferencia
# ---------------------------------------------------------------------------


@torch.inference_mode()
def predecir_probs(model, loader, n_total: int, etiqueta: str = "") -> dict:
  """Probabilidades (n, NUM_CLASSES) por dimensión para un modelo."""
  probs = {d: [] for d in ALL_DIMS}
  procesados = 0
  model.eval()
  for paso, batch in enumerate(loader, start=1):
    input_ids = batch["input_ids"].to(DEVICE)
    attention_mask = batch["attention_mask"].to(DEVICE)
    with autocast(DEVICE.type == "cuda"):
      logits = model(input_ids, attention_mask)["logits"]
    for dim in ALL_DIMS:
      probs[dim].append(F.softmax(logits[dim].float(), dim=-1).cpu().numpy())
    procesados += input_ids.size(0)
    if paso % 20 == 0 or procesados >= n_total:
      logger.info("  %s%d/%d registros (%.0f%%)", etiqueta, procesados, n_total,
                  100 * procesados / n_total)
  return {d: np.concatenate(v) for d, v in probs.items()}


def predecir_ensamble(model, estados, loader, n_total: int, decodificacion: str):
  """Promedia las probabilidades de todos los modelos y decodifica.

  Devuelve, por dimensión: nota, probabilidad de esa nota, entropía
  normalizada de la distribución promedio y nota esperada sin redondear.
  """
  suma = None
  for i, estado in enumerate(estados, start=1):
    model.load_state_dict(estado)
    probs = predecir_probs(model, loader, n_total, etiqueta=f"modelo {i}/{len(estados)}: ")
    suma = probs if suma is None else {d: suma[d] + probs[d] for d in ALL_DIMS}

  max_entropia = float(np.log(NUM_CLASSES))
  salida = {}
  for dim in ALL_DIMS:
    media = suma[dim] / len(estados)
    nota = decodificar(media, decodificacion)
    salida[dim] = {
        "pred": nota,
        "conf": media[np.arange(len(nota)), nota],
        "entropia": -(media * np.log(np.clip(media, 1e-12, None))).sum(axis=1) / max_entropia,
        "esperada": media @ np.arange(NUM_CLASSES),
    }
  return salida


def filas_en_blanco(df: pd.DataFrame, codigos: list[str]) -> pd.DataFrame:
  """Una fila por cada ítem que el cadete dejó vacío, marcada como AUSENTE.

  La consolidación solo genera filas para ítems con texto; aquí se añaden las
  que faltan. Los blancos no pasan por el modelo y NO reciben 0: según la
  regla de validez (items_metadata), un ítem sin respuesta es un dato ausente,
  y el 0 queda reservado para respuestas escritas de nivel «Ausente».
  """
  presentes = set(zip(df["codigo"], df["item_id"]))
  filas = []
  for codigo in codigos:
    for item_id in items_para_transformer():
      if (codigo, item_id) in presentes:
        continue
      item = ITEMS[item_id]
      fila = {
          "codigo": codigo,
          "item_id": item_id,
          "constructo": item.constructo,
          "respuesta_estudiante": "",
          "en_blanco": True,
      }
      for dim in ALL_DIMS:
        activa = dim in item.dims_activas and dim not in item.dims_sin_datos_piloto
        fila[f"pred_{dim}"] = np.nan
        fila[f"nivel_{dim}"] = None
        fila[f"conf_{dim}"] = np.nan
        fila[f"entropia_{dim}"] = np.nan
        fila[f"esperada_{dim}"] = np.nan
        fila[f"revisar_{dim}"] = False
      filas.append(fila)
  return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Agregación de resultados
# ---------------------------------------------------------------------------


def agregar_por_estudiante(df: pd.DataFrame) -> pd.DataFrame:
  """Medias por celda (0 a 3) por dimensión y por constructo, por participante.

  Solo cuentan los ítems respondidos: los ítems en blanco no tienen nota. Las
  cifras de este archivo cubren los 17 ítems abiertos; A-I.2 se califica con
  calificar_ai2.py, y la validez de la prueba (al menos 15 de 18 ítems) se
  calcula en construir_base.py, que reúne ambas fuentes.
  """
  filas = []
  for codigo, sub in df.groupby("codigo"):
    blancos = sub["en_blanco"].fillna(False).astype(bool)
    fila = {
        "codigo": codigo,
        "n_items_abiertos_respondidos": int((~blancos).sum()),
        "n_items_abiertos_en_blanco": int(blancos.sum()),
    }
    valores_globales = []
    for dim in ALL_DIMS:
      serie = pd.to_numeric(sub[f"pred_{dim}"], errors="coerce").dropna()
      fila[f"media_{dim}"] = round(float(serie.mean()), 3) if len(serie) else None
      fila[f"n_{dim}"] = len(serie)
      valores_globales.extend(serie.tolist())

    if "constructo" in sub.columns:
      for constructo, sc in sub.groupby("constructo"):
        vals = [
            v
            for dim in ALL_DIMS
            for v in pd.to_numeric(sc[f"pred_{dim}"], errors="coerce").dropna()
        ]
        clave = f"constructo_{str(constructo).lower().replace(' ', '_')}"
        fila[clave] = round(float(np.mean(vals)), 3) if vals else None

    # Media por celda de los ítems abiertos respondidos (sin A-I.2).
    fila["media_celda_abiertos"] = (
        round(float(np.mean(valores_globales)), 3) if valores_globales else None
    )
    fila["celdas_baja_confianza"] = int(
        sum(int(sub[f"revisar_{d}"].fillna(False).sum()) for d in ALL_DIMS)
    )
    filas.append(fila)

  return pd.DataFrame(filas).sort_values("codigo")


def cola_revision(df: pd.DataFrame) -> pd.DataFrame:
  """Celdas que conviene que revise un evaluador humano."""
  filas = []
  for _, row in df.iterrows():
    for dim in ALL_DIMS:
      if bool(row.get(f"revisar_{dim}", False)):
        filas.append({
            "codigo": row["codigo"],
            "item_id": row["item_id"],
            "dimension": dim,
            "prediccion": row[f"pred_{dim}"],
            "nivel": NIVELES.get(int(row[f"pred_{dim}"]), "?")
            if pd.notna(row[f"pred_{dim}"])
            else None,
            "confianza": row[f"conf_{dim}"],
            "entropia": row[f"entropia_{dim}"],
            "respuesta_estudiante": row["respuesta_estudiante"],
        })
  cola = pd.DataFrame(filas)
  return cola.sort_values("confianza") if len(cola) else cola


# ---------------------------------------------------------------------------
# Orquestación
# ---------------------------------------------------------------------------


def calificar_cohorte(cfg: Config) -> pd.DataFrame:
  matriz = Path(cfg.archivo_consolidado)
  if not matriz.exists():
    raise FileNotFoundError(
        f"No existe la matriz '{matriz}'. Ejecuta antes consolidar_v2.py"
    )
  if not cfg.ruta_modelo.exists():
    raise FileNotFoundError(
        f"No existe el modelo '{cfg.ruta_modelo}'. Ejecuta antes"
        " entrenamiento_v2.py"
    )

  logger.info("Cargando matriz '%s'...", matriz)
  df = preparar_matriz(pd.read_csv(matriz))
  logger.info("Registros a calificar: %d (%d participantes)", len(df), df["codigo"].nunique())

  model, estados, meta = cargar_ensamble(cfg.ruta_modelo, DEVICE, cfg.model_name)
  logger.info("Modelos en el ensamble: %d | decodificación: %s", len(estados), cfg.decodificacion)
  if meta:
    logger.info(
        "Checkpoint: entrenado %s | %s (validación cruzada) = %.3f | épocas %s | torch %s",
        meta.get("timestamp", "?"),
        meta.get("metrica_seleccion", "?"),
        meta.get("metrica_valor", float("nan")),
        meta.get("epoca", "?"),
        meta.get("versiones", {}).get("torch", "?"),
    )
    entrenado_con = meta.get("config", {}).get("model_name")
    if entrenado_con and entrenado_con != cfg.model_name:
      raise ValueError(
          f"El checkpoint se entrenó con '{entrenado_con}' pero la config"
          f" actual usa '{cfg.model_name}'."
      )
    max_len_train = meta.get("config", {}).get("max_len")
    if max_len_train and max_len_train != cfg.max_len:
      logger.warning(
          "max_len de entrenamiento (%s) distinto del actual (%s): puede"
          " degradar las predicciones.",
          max_len_train, cfg.max_len,
      )

  ruta_tok = cfg.ruta_tokenizer if cfg.ruta_tokenizer.exists() else cfg.model_name
  tokenizer = AutoTokenizer.from_pretrained(str(ruta_tok))

  loader = DataLoader(
      PSPCDataset(df, tokenizer, cfg.max_len, con_etiquetas=False),
      batch_size=cfg.batch_size_eval,
      shuffle=False,
  )

  logger.info("Ejecutando inferencia en %s...", DEVICE)
  res = predecir_ensamble(model, estados, loader, len(df), cfg.decodificacion)

  df_final = df.copy()
  df_final["en_blanco"] = False
  for dim in ALL_DIMS:
    activa = mascara_activa(df_final, dim)
    p = np.where(activa, res[dim]["pred"].astype(float), np.nan)
    c = np.where(activa, np.round(res[dim]["conf"], 4), np.nan)
    e = np.where(activa, np.round(res[dim]["entropia"], 4), np.nan)

    df_final[f"pred_{dim}"] = p
    df_final[f"conf_{dim}"] = c
    df_final[f"entropia_{dim}"] = e
    df_final[f"esperada_{dim}"] = np.where(activa, np.round(res[dim]["esperada"], 3), np.nan)
    df_final[f"nivel_{dim}"] = [
        NIVELES[int(v)] if not np.isnan(v) else None for v in p
    ]
    df_final[f"revisar_{dim}"] = np.where(
        activa, c < cfg.umbral_confianza, False
    )

  # --- Ítems en blanco: marcados como ausentes, sin nota ---
  ruta_crudas = Path(cfg.archivo_consolidado)
  ruta_crudas = ruta_crudas.with_name(f"{ruta_crudas.stem}_crudas{ruta_crudas.suffix}")
  if ruta_crudas.exists():
    codigos = (
        pd.read_csv(ruta_crudas, usecols=["codigo"])["codigo"].astype(str).str.strip().unique().tolist()
    )
  else:
    logger.warning("No existe '%s': los blancos se calculan solo para los cadetes con alguna respuesta.", ruta_crudas)
    codigos = df_final["codigo"].unique().tolist()
  codigos = [c for c in codigos if c != "SIN_CODIGO"]
  blancos = filas_en_blanco(df_final, codigos)
  if len(blancos):
    df_final = pd.concat([df_final, blancos], ignore_index=True)
  df_final = df_final.sort_values(["codigo", "item_id"]).reset_index(drop=True)
  logger.info(
      "Ítems en blanco marcados como ausentes, sin nota (en_blanco=True): %d, de %d cadetes",
      len(blancos), blancos["codigo"].nunique() if len(blancos) else 0,
  )

  salida = Path(cfg.archivo_predicciones)
  df_final.to_csv(salida, index=False, encoding="utf-8")

  resumen_est = agregar_por_estudiante(df_final)
  ruta_est = salida.with_name(salida.stem + "_por_estudiante.csv")
  resumen_est.to_csv(ruta_est, index=False, encoding="utf-8")

  cola = cola_revision(df_final)
  ruta_cola = salida.with_name(salida.stem + "_cola_revision.csv")
  if len(cola):
    cola.to_csv(ruta_cola, index=False, encoding="utf-8")

  # --- Resumen ---
  total_celdas = sum(int(df_final[f"pred_{d}"].notna().sum()) for d in ALL_DIMS)
  logger.info("=" * 70)
  logger.info("Celdas calificadas: %d", total_celdas)
  for dim in ALL_DIMS:
    serie = pd.to_numeric(df_final[f"pred_{dim}"], errors="coerce").dropna()
    if serie.empty:
      continue
    conf_media = pd.to_numeric(df_final[f"conf_{dim}"], errors="coerce").mean()
    n_rev = int(df_final[f"revisar_{dim}"].sum())
    dist = serie.astype(int).value_counts().sort_index().to_dict()
    logger.info(
        "  %-14s N=%-5d media=%.2f conf=%.2f revisar=%d %s",
        dim, len(serie), serie.mean(), conf_media, n_rev, dist,
    )
  logger.info(
      "Cola de revisión humana: %d celdas (%.1f%% del total) con confianza <"
      " %.2f",
      len(cola), 100 * len(cola) / total_celdas if total_celdas else 0,
      cfg.umbral_confianza,
  )
  logger.info("=" * 70)
  logger.info("Matriz calificada  -> '%s'", salida)
  logger.info("Resumen estudiante -> '%s'", ruta_est)
  if len(cola):
    logger.info("Cola de revisión   -> '%s'", ruta_cola)

  (Path(cfg.dir_salida) / "resumen_inferencia.json").write_text(
      json.dumps(
          {
              "n_registros": len(df_final),
              "n_estudiantes": int(df_final["codigo"].nunique()),
              "celdas_calificadas": total_celdas,
              "celdas_para_revision": int(len(cola)),
              "umbral_confianza": cfg.umbral_confianza,
              "decodificacion": cfg.decodificacion,
              "n_modelos_ensamble": len(estados),
              "items_en_blanco": int(len(blancos)),
              "checkpoint": {k: meta.get(k) for k in ("timestamp", "metrica_valor")},
          },
          indent=2,
          ensure_ascii=False,
      ),
      encoding="utf-8",
  )
  return df_final


def main() -> None:
  cfg = Config.desde_cli("Califica la cohorte con el modelo PSPC-FP entrenado")
  cfg.crear_directorios()
  configurar_logging(archivo=Path(cfg.dir_logs) / "predecir.log")
  fijar_semilla(cfg.seed)
  calificar_cohorte(cfg)


if __name__ == "__main__":
  main()
