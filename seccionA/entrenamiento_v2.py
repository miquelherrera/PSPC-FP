"""Entrenamiento multitarea BETO para la rúbrica PSPC-FP (v2).

Cambios respecto a v1
---------------------
* Semilla fija y configuración serializada: los resultados son reproducibles.
* Validación cruzada COMPLETA por GroupKFold (v1 declaraba n_splits=5 pero
  entrenaba un solo fold con `next(...)`, y reportaba ese fold como si fuera
  la validación del modelo).
* Early stopping por paciencia + selección de checkpoint por métrica.
* Mixed precision (AMP) y acumulación de gradiente.
* Pesos de clase por dimensión para el desbalance de la rúbrica.
* Learning rates discriminativos (encoder vs cabezas nuevas).
* Métrica de selección honesta: QWK macro sobre dimensiones CON varianza; una
  dimensión donde todo el gold standard vale lo mismo da QWK=0 o NaN y en v1
  arrastraba el promedio hacia abajo sin avisar.
* Matrices de confusión, análisis por ítem y por constructo.
* Checkpoint con metadatos: config, métricas, versiones, fecha, splits.
* Corrige el bug de pérdida: v1 inicializaba `loss = 0.0` y sumaba solo los
  términos no-NaN; si un batch no tenía ninguna etiqueta activa, `loss`
  seguía siendo un float y `.backward()` lanzaba AttributeError.
"""

from __future__ import annotations

from collections import defaultdict
import json
import logging
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.utils.class_weight import compute_class_weight
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from calidad_datos import reporte_distribucion
from config import Config, configurar_logging, fijar_semilla
from items_metadata import ALL_DIMS, IGNORE_INDEX, ITEMS, NIVELES, NUM_CLASSES
from modelo import (
    MODOS_DECODIFICACION,
    MultiHeadBETO,
    PSPCDataset,
    autocast,
    crear_scaler,
    decodificar,
)

logger = logging.getLogger("pspc.entrenamiento")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Pesos de clase
# ---------------------------------------------------------------------------


def calcular_class_weights(df: pd.DataFrame) -> dict[str, torch.Tensor]:
  """Pesos balanceados por dimensión, robustos a clases ausentes."""
  pesos = {}
  for dim in ALL_DIMS:
    valores = pd.to_numeric(df[dim], errors="coerce")
    activos = valores[(valores.notna()) & (valores != IGNORE_INDEX)].astype(int)
    if activos.empty:
      continue
    clases = np.unique(activos)
    if len(clases) < 2:
      continue
    w = compute_class_weight("balanced", classes=clases, y=activos.to_numpy())
    vector = np.ones(NUM_CLASSES, dtype=np.float32)
    for c, valor in zip(clases, w):
      vector[c] = valor
    # Recorte: sin esto, una clase con 2 ejemplos recibe un peso enorme y
    # desestabiliza el entrenamiento.
    vector = np.clip(vector, 0.2, 5.0)
    pesos[dim] = torch.tensor(vector, dtype=torch.float32, device=DEVICE)
    logger.debug("Pesos %s: %s", dim, np.round(vector, 2).tolist())
  return pesos


# ---------------------------------------------------------------------------
# Evaluación
# ---------------------------------------------------------------------------


def _qwk_seguro(y_true, y_pred) -> float | None:
  """QWK con etiquetas fijas 0..3; None si el gold standard no tiene varianza.

  Si todas las notas verdaderas son iguales, el kappa no está definido
  (denominador 0) y sklearn devuelve NaN o 0.0 según el caso. Reportarlo como
  0.0, que es lo que hacía v1, hunde el promedio y hace que se descarten
  checkpoints buenos.
  """
  if len(set(y_true)) < 2:
    return None
  valor = cohen_kappa_score(
      y_true, y_pred, weights="quadratic", labels=list(range(NUM_CLASSES))
  )
  return None if np.isnan(valor) else float(valor)


def _calcular_metricas(reales: dict, preds: dict, indices: dict, df_ref) -> dict:
  metricas: dict[str, dict] = {}
  for dim in ALL_DIMS:
    if not reales[dim]:
      continue
    r, p = np.array(reales[dim]), np.array(preds[dim])
    metricas[dim] = {
        "QWK": _qwk_seguro(r, p),
        "Macro_F1": float(f1_score(r, p, average="macro", zero_division=0)),
        "Exactitud": float(np.mean(r == p)),
        "Exactitud_adyacente": float(np.mean(np.abs(r - p) <= 1)),
        "N": len(r),
        "confusion": confusion_matrix(r, p, labels=list(range(NUM_CLASSES))).tolist(),
    }

  qwks = [m["QWK"] for m in metricas.values() if m["QWK"] is not None]
  ns = [m["N"] for m in metricas.values() if m["QWK"] is not None]
  resumen = {
      "qwk_macro": float(np.mean(qwks)) if qwks else 0.0,
      "qwk_ponderado": float(np.average(qwks, weights=ns)) if qwks else 0.0,
      "f1_macro": float(np.mean([m["Macro_F1"] for m in metricas.values()])) if metricas else 0.0,
      "dims_evaluables": len(qwks),
      "dims_sin_varianza": len(metricas) - len(qwks),
  }

  detalle_items = {}
  if df_ref is not None:
    acumulado = defaultdict(lambda: {"aciertos": 0, "n": 0})
    for dim in ALL_DIMS:
      for idx, real, pred in zip(indices[dim], reales[dim], preds[dim]):
        item_id = df_ref.iloc[idx]["item_id"]
        acumulado[item_id]["n"] += 1
        acumulado[item_id]["aciertos"] += int(real == pred)
    detalle_items = {
        k: {
            "n": v["n"],
            "aciertos": v["aciertos"],
            "exactitud": round(v["aciertos"] / v["n"], 3) if v["n"] else None,
            "constructo": ITEMS[k].constructo if k in ITEMS else "?",
        }
        for k, v in sorted(acumulado.items())
    }
  return {"por_dimension": metricas, "resumen": resumen, "por_item": detalle_items}


@torch.no_grad()
def evaluar(model, dataloader, df_ref: pd.DataFrame | None = None,
            decodificacion: str = "esperada") -> dict:
  """Evalúa con la decodificación elegida y registra también la alternativa.

  Las dos decodificaciones se calculan sobre las MISMAS probabilidades, así la
  comparación entre ellas no depende del azar del entrenamiento.
  """
  model.eval()
  probs = {dim: [] for dim in ALL_DIMS}
  reales = {dim: [] for dim in ALL_DIMS}
  indices = {dim: [] for dim in ALL_DIMS}
  offset = 0

  for batch in dataloader:
    input_ids = batch["input_ids"].to(DEVICE)
    attention_mask = batch["attention_mask"].to(DEVICE)
    salida = model(input_ids, attention_mask)
    n = input_ids.size(0)

    for dim in ALL_DIMS:
      objetivo = batch["labels"][dim].numpy()
      p = F.softmax(salida["logits"][dim].float(), dim=-1).cpu().numpy()
      mask = objetivo != IGNORE_INDEX
      probs[dim].extend(p[mask].tolist())
      reales[dim].extend(objetivo[mask].tolist())
      indices[dim].extend((np.arange(offset, offset + n)[mask]).tolist())
    offset += n

  por_modo = {}
  for modo in MODOS_DECODIFICACION:
    preds = {
        dim: decodificar(np.array(probs[dim]), modo).tolist() if probs[dim] else []
        for dim in ALL_DIMS
    }
    por_modo[modo] = _calcular_metricas(reales, preds, indices, df_ref)

  resultado = por_modo[decodificacion]
  for modo in MODOS_DECODIFICACION:
    resultado["resumen"][f"qwk_macro_{modo}"] = por_modo[modo]["resumen"]["qwk_macro"]
  return resultado


def log_metricas(resultado: dict, prefijo: str = "") -> None:
  for dim, m in resultado["por_dimension"].items():
    qwk = "  n/d" if m["QWK"] is None else f"{m['QWK']:.3f}"
    logger.info(
        "%s  • %-14s N=%-4d QWK: %s | F1: %.3f | Exac: %.3f | ±1: %.3f",
        prefijo,
        dim,
        m["N"],
        qwk,
        m["Macro_F1"],
        m["Exactitud"],
        m["Exactitud_adyacente"],
    )
  r = resultado["resumen"]
  logger.info(
      "%s  --> QWK macro: %.3f | QWK ponderado: %.3f | F1: %.3f (%d dims"
      " evaluables, %d sin varianza)",
      prefijo,
      r["qwk_macro"],
      r["qwk_ponderado"],
      r["f1_macro"],
      r["dims_evaluables"],
      r["dims_sin_varianza"],
  )


def log_confusiones(resultado: dict) -> None:
  etiquetas = [NIVELES[i][:4] for i in range(NUM_CLASSES)]
  for dim, m in resultado["por_dimension"].items():
    cm = np.array(m["confusion"])
    if cm.sum() == 0:
      continue
    cabecera = "real/pred"
    filas = [f"    {cabecera:<10}" + "".join(f"{e:>6}" for e in etiquetas)]
    for i, fila in enumerate(cm):
      filas.append(f"    {etiquetas[i]:<10}" + "".join(f"{v:>6}" for v in fila))
    logger.info("Matriz de confusión — %s:\n%s", dim, "\n".join(filas))


# ---------------------------------------------------------------------------
# Entrenamiento de un fold
# ---------------------------------------------------------------------------


def entrenar_fold(cfg, train_df, val_df, tokenizer, class_weights, fold: int):
  train_ds = PSPCDataset(train_df, tokenizer, cfg.max_len)
  val_ds = PSPCDataset(val_df, tokenizer, cfg.max_len)

  train_loader = DataLoader(
      train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False
  )
  val_loader = DataLoader(val_ds, batch_size=cfg.batch_size_eval, shuffle=False)

  model = MultiHeadBETO(
      model_name=cfg.model_name,
      dropout_rate=cfg.dropout_rate,
      class_weights=class_weights if cfg.usar_class_weights else None,
      label_smoothing=cfg.label_smoothing,
      congelar_capas=cfg.congelar_capas,
  ).to(DEVICE)

  optimizer = AdamW(
      model.grupos_parametros(
          cfg.learning_rate, cfg.learning_rate_heads, cfg.weight_decay
      )
  )
  pasos_por_epoca = max(1, len(train_loader) // cfg.gradient_accumulation_steps)
  total_steps = pasos_por_epoca * cfg.epochs
  scheduler = get_linear_schedule_with_warmup(
      optimizer,
      num_warmup_steps=int(total_steps * cfg.warmup_ratio),
      num_training_steps=total_steps,
  )

  usar_amp = cfg.usar_amp and DEVICE.type == "cuda"
  scaler = crear_scaler(usar_amp)

  mejor, mejor_epoca, sin_mejora = -np.inf, 0, 0
  mejor_estado, mejor_resultado = None, None
  mejor_por_modo = {modo: -np.inf for modo in MODOS_DECODIFICACION}
  historial = []

  for epoca in range(1, cfg.epochs + 1):
    model.train()
    total_loss, t0 = 0.0, time.time()
    optimizer.zero_grad(set_to_none=True)

    for paso, batch in enumerate(train_loader, start=1):
      input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
      attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
      labels = {d: batch["labels"][d].to(DEVICE) for d in ALL_DIMS}

      with autocast(usar_amp):
        salida = model(input_ids, attention_mask, labels=labels)
        loss = salida["loss"] / cfg.gradient_accumulation_steps

      if not torch.isfinite(loss):
        logger.warning("Fold %d época %d paso %d: pérdida no finita; batch omitido.", fold, epoca, paso)
        optimizer.zero_grad(set_to_none=True)
        continue

      scaler.scale(loss).backward()

      if paso % cfg.gradient_accumulation_steps == 0 or paso == len(train_loader):
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

      total_loss += float(loss.detach()) * cfg.gradient_accumulation_steps

    avg_loss = total_loss / max(1, len(train_loader))
    resultado = evaluar(model, val_loader, val_df, cfg.decodificacion)
    metrica = resultado["resumen"][cfg.metrica_seleccion]
    for modo in MODOS_DECODIFICACION:
      mejor_por_modo[modo] = max(mejor_por_modo[modo], resultado["resumen"][f"qwk_macro_{modo}"])

    logger.info(
        "── Fold %d | Época %d/%d | loss %.4f | %s %.3f | %.0fs ──",
        fold, epoca, cfg.epochs, avg_loss, cfg.metrica_seleccion, metrica,
        time.time() - t0,
    )
    log_metricas(resultado, prefijo=" ")
    logger.info(
        "     QWK macro según decodificación: esperada %.3f | argmax %.3f",
        resultado["resumen"]["qwk_macro_esperada"], resultado["resumen"]["qwk_macro_argmax"],
    )
    historial.append({
        "epoca": epoca,
        "loss": avg_loss,
        **{k: v for k, v in resultado["resumen"].items()},
    })

    if metrica > mejor:
      mejor, mejor_epoca, sin_mejora = metrica, epoca, 0
      mejor_estado = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
      mejor_resultado = resultado
      logger.info("   [✓] Nuevo mejor (%s = %.3f)", cfg.metrica_seleccion, metrica)
    else:
      sin_mejora += 1
      if sin_mejora >= cfg.early_stopping_patience:
        logger.info(
            "   Early stopping en la época %d (sin mejora desde la %d).",
            epoca, mejor_epoca,
        )
        break

  return {
      "mejor_metrica": mejor,
      "mejor_por_modo": mejor_por_modo,
      "mejor_epoca": mejor_epoca,
      "estado": mejor_estado,
      "resultado": mejor_resultado,
      "historial": historial,
      "n_train": len(train_df),
      "n_val": len(val_df),
  }


# ---------------------------------------------------------------------------
# Ejecución principal
# ---------------------------------------------------------------------------


def entrenar(cfg: Config) -> dict:
  logger.info("Dispositivo: %s", DEVICE)
  if DEVICE.type == "cpu":
    logger.warning(
        "Sin GPU: el entrenamiento de BETO en CPU puede tardar horas. AMP"
        " queda desactivado."
    )

  ruta = Path(cfg.archivo_dataset)
  if not ruta.exists():
    raise FileNotFoundError(
        f"No existe '{ruta}'. Ejecuta antes preparar_entrenamiento_v2.py"
    )
  df = pd.read_csv(ruta)

  faltantes = [c for c in ["codigo", "item_id", "respuesta_estudiante"] if c not in df.columns]
  if faltantes:
    raise ValueError(f"Dataset sin columnas requeridas: {faltantes}")

  logger.info("Dataset: %d ejemplos | %d participantes", len(df), df["codigo"].nunique())
  reporte_distribucion(df)

  n_grupos = df["codigo"].nunique()
  n_splits = min(cfg.n_splits, n_grupos)
  if n_splits < cfg.n_splits:
    logger.warning("n_splits reducido a %d (solo hay %d participantes)", n_splits, n_grupos)

  tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
  class_weights = calcular_class_weights(df) if cfg.usar_class_weights else None

  gkf = GroupKFold(n_splits=n_splits)
  splits = list(gkf.split(df, groups=df["codigo"]))
  if not cfg.cv_completa:
    splits = splits[:1]
    logger.warning(
        "cv_completa=False: se entrena 1 fold de %d. La métrica resultante es"
        " una estimación de un solo split, NO validación cruzada; no la"
        " reportes como tal.",
        n_splits,
    )

  folds = []
  for i, (idx_train, idx_val) in enumerate(splits, start=1):
    train_df, val_df = df.iloc[idx_train], df.iloc[idx_val]
    solapamiento = set(train_df["codigo"]) & set(val_df["codigo"])
    assert not solapamiento, f"Fuga de participantes entre splits: {solapamiento}"

    logger.info(
        "\n===== FOLD %d/%d | train: %d ej. (%d part.) | val: %d ej. (%d part.) =====",
        i, len(splits), len(train_df), train_df["codigo"].nunique(),
        len(val_df), val_df["codigo"].nunique(),
    )
    fijar_semilla(cfg.seed + i)
    folds.append(entrenar_fold(cfg, train_df, val_df, tokenizer, class_weights, i))

  metricas_folds = [f["mejor_metrica"] for f in folds]
  media, desv = float(np.mean(metricas_folds)), float(np.std(metricas_folds))
  logger.info(
      "\n%s\nRESULTADO GLOBAL: %s = %.3f ± %.3f (n=%d folds)\n%s",
      "=" * 70, cfg.metrica_seleccion, media, desv, len(folds), "=" * 70,
  )
  if len(folds) > 1 and desv > 0.10:
    logger.warning(
        "Varianza alta entre folds (±%.3f): con esta muestra el resultado"
        " depende mucho de qué participantes caen en validación.",
        desv,
    )

  # Comparación de decodificaciones: mejor época de cada partición con cada
  # una, de modo que ninguna sale favorecida por la elección de la época.
  logger.info("Comparación de decodificaciones (media ± desv. de las particiones):")
  for modo in MODOS_DECODIFICACION:
    vals = [f["mejor_por_modo"][modo] for f in folds]
    marca = "  <- en uso" if modo == cfg.decodificacion else ""
    logger.info("   %-9s qwk_macro = %.3f ± %.3f%s", modo, np.mean(vals), np.std(vals), marca)

  # Matrices de confusión y acierto por ítem sumando TODAS las particiones:
  # cada cadete aparece exactamente una vez en validación.
  confusion_total = {}
  for dim in ALL_DIMS:
    mats = [np.array(f["resultado"]["por_dimension"][dim]["confusion"])
            for f in folds if dim in f["resultado"]["por_dimension"]]
    if mats:
      confusion_total[dim] = np.sum(mats, axis=0)

  metricas_agrupadas = {}
  for dim, cm in confusion_total.items():
    reales = np.repeat(np.arange(NUM_CLASSES), cm.sum(axis=1))
    predichas = np.concatenate([np.repeat(np.arange(NUM_CLASSES), fila) for fila in cm])
    metricas_agrupadas[dim] = {
        "QWK": _qwk_seguro(reales, predichas),
        "N": int(cm.sum()),
        "Exactitud": float(np.trace(cm) / cm.sum()),
        "Exactitud_adyacente": float(np.mean(np.abs(reales - predichas) <= 1)),
        "media_real": float(reales.mean()),
        "media_predicha": float(predichas.mean()),
        "confusion": cm.tolist(),
    }

  logger.info("Métricas con las %d particiones juntas (todos los cadetes en validación):", len(folds))
  for dim, m in metricas_agrupadas.items():
    logger.info(
        "   • %-14s N=%-5d QWK: %s | Exac: %.3f | ±1: %.3f | media real %.2f, predicha %.2f",
        dim, m["N"], "  n/d" if m["QWK"] is None else f"{m['QWK']:.3f}",
        m["Exactitud"], m["Exactitud_adyacente"], m["media_real"], m["media_predicha"],
    )
  log_confusiones({"por_dimension": metricas_agrupadas})

  items_total = defaultdict(lambda: {"aciertos": 0, "n": 0, "constructo": "?"})
  for f in folds:
    for item_id, v in f["resultado"]["por_item"].items():
      items_total[item_id]["aciertos"] += v["aciertos"]
      items_total[item_id]["n"] += v["n"]
      items_total[item_id]["constructo"] = v["constructo"]
  peores = sorted(items_total.items(), key=lambda kv: kv[1]["aciertos"] / max(1, kv[1]["n"]))[:5]
  if peores:
    logger.info("Ítems con peor exactitud, todas las particiones (candidatos a revisar rúbrica):")
    for item_id, m in peores:
      logger.info("   %-9s %-16s N=%-4d exactitud=%.3f", item_id, m["constructo"], m["n"],
                  m["aciertos"] / max(1, m["n"]))

  # --- Checkpoint: ensamble de los modelos de todas las particiones ---
  # Cada modelo vio el 80 % de los cadetes; juntos han visto a todos. Se
  # guardan en media precisión para reducir el tamaño a la mitad.
  import transformers

  estados = [{k: v.half() if v.is_floating_point() else v for k, v in f["estado"].items()}
             for f in folds]
  checkpoint = {
      "model_states": estados,
      "ensamble": True,
      "n_modelos": len(estados),
      "config": cfg.to_dict(),
      "decodificacion": cfg.decodificacion,
      "metrica_seleccion": cfg.metrica_seleccion,
      "metrica_valor": media,
      "metricas_cv": {"media": media, "desv": desv, "folds": metricas_folds},
      "comparacion_decodificacion": {
          modo: {"media": float(np.mean([f["mejor_por_modo"][modo] for f in folds])),
                 "desv": float(np.std([f["mejor_por_modo"][modo] for f in folds]))}
          for modo in MODOS_DECODIFICACION
      },
      "metricas_detalle": metricas_agrupadas,
      "epoca": [f["mejor_epoca"] for f in folds],
      "dimensiones": ALL_DIMS,
      "n_items_instrumento": len(ITEMS),
      "timestamp": pd.Timestamp.now().isoformat(),
      "versiones": {
          "torch": torch.__version__,
          "transformers": transformers.__version__,
          "numpy": np.__version__,
          "pandas": pd.__version__,
      },
  }
  cfg.crear_directorios()
  torch.save(checkpoint, cfg.ruta_modelo)
  tokenizer.save_pretrained(cfg.ruta_tokenizer)

  serializable = {k: v for k, v in checkpoint.items() if k != "model_states"}
  serializable["historial"] = [f["historial"] for f in folds]
  cfg.ruta_metricas.write_text(
      json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8"
  )

  logger.info(
      "Ensamble de %d modelos guardado en '%s' (métricas en '%s')",
      len(estados), cfg.ruta_modelo, cfg.ruta_metricas,
  )
  return serializable


def main() -> None:
  cfg = Config.desde_cli("Entrena el calificador multitarea PSPC-FP")
  cfg.crear_directorios()
  configurar_logging(archivo=Path(cfg.dir_logs) / "entrenamiento.log")
  fijar_semilla(cfg.seed)
  logger.info(cfg.resumen())
  entrenar(cfg)


if __name__ == "__main__":
  main()
