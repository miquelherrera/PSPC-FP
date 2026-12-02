"""Validación cruzada anidada del calificador de la Sección A con el piloto, T0 y T1.

Diferencias con entrenamiento_v2.py
-----------------------------------
* Datos: dataset_entrenamiento_anidado.csv (preparar_entrenamiento_anidado.py), con todas las
  respuestas calificadas por el codificador en el piloto y en las muestras de T0 y T1.
* Particiones externas: StratifiedGroupKFold por persona (columna `grupo`), equilibradas por
  `estrato` (origen y escuela). Una persona que está en T0 y en T1 cae entera en la misma
  partición.
* Selección de la época sin tocar la partición evaluada: dentro de las cuatro particiones de
  entrenamiento se reserva una quinta parte de las personas (también agrupada y equilibrada)
  para la parada temprana y la elección de la mejor época. El modelo se entrena con el resto y
  después califica la partición externa, que no ha intervenido en nada.
* Salida principal: las predicciones fuera de partición de cada celda (oof_anidado.csv), con
  el origen, para calcular el acuerdo por separado en el piloto, T0 y T1.
* El modelo final es el conjunto de los cinco modelos, en el mismo formato que el de
  entrenamiento_v2.py, de modo que predecir_v2.py lo carga sin cambios. Se guarda en
  dir_salida (config_anidado.yaml usa ./modelos_anidado para no sobrescribir el modelo actual).

El entrenamiento de cada modelo es el de entrenamiento_v2.py (misma función entrenar_fold, con
los mismos hiperparámetros, pesos de clase, AMP y decodificación).

Uso:
  python entrenamiento_anidado.py --config config_anidado.yaml
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from config import Config, configurar_logging, fijar_semilla
from entrenamiento_v2 import DEVICE, _qwk_seguro, calcular_class_weights, entrenar_fold
from items_metadata import ALL_DIMS, IGNORE_INDEX, ITEMS, NUM_CLASSES
from modelo import MultiHeadBETO, PSPCDataset, _solo_inferencia, autocast, decodificar

logger = logging.getLogger("pspc.anidado")

N_PARTICIONES_INTERNAS = 5  # se reserva 1 de 5 para elegir la época
COLUMNAS = ["codigo", "grupo", "origen", "estrato", "item_id", "respuesta_estudiante"]


def particiones(df: pd.DataFrame, n: int, semilla: int) -> list[tuple[np.ndarray, np.ndarray]]:
  sgkf = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=semilla)
  return list(sgkf.split(df, y=df["estrato"], groups=df["grupo"]))


@torch.no_grad()
def predecir_probs(cfg: Config, estado: dict, df: pd.DataFrame, tokenizer) -> dict[str, np.ndarray]:
  modelo = MultiHeadBETO(model_name=cfg.model_name, dropout_rate=cfg.dropout_rate).to(DEVICE)
  modelo.load_state_dict(_solo_inferencia(estado))
  modelo.eval()
  cargador = DataLoader(PSPCDataset(df, tokenizer, cfg.max_len), batch_size=cfg.batch_size_eval, shuffle=False)
  usar_amp = cfg.usar_amp and DEVICE.type == "cuda"
  probs = {d: [] for d in ALL_DIMS}
  for lote in cargador:
    with autocast(usar_amp):
      salida = modelo(lote["input_ids"].to(DEVICE), lote["attention_mask"].to(DEVICE))
    for d in ALL_DIMS:
      probs[d].append(F.softmax(salida["logits"][d].float(), dim=-1).cpu().numpy())
  del modelo
  if DEVICE.type == "cuda":
    torch.cuda.empty_cache()
  return {d: np.concatenate(v) for d, v in probs.items()}


def metricas(oof: pd.DataFrame) -> dict:
  """Acuerdo por dimensión y en total entre la nota del codificador y la del modelo."""
  res = {}
  for dim in ALL_DIMS + ["todas"]:
    s = oof if dim == "todas" else oof[oof["dim"] == dim]
    if s.empty:
      continue
    r, p = s["real"].to_numpy(), s["pred"].to_numpy()
    sd = np.sqrt((r.var(ddof=1) + p.var(ddof=1)) / 2) if len(s) > 1 else np.nan
    res[dim] = {
        "N": int(len(s)),
        "QWK": _qwk_seguro(r, p),
        "exacto": float(np.mean(r == p)),
        "adyacente": float(np.mean(np.abs(r - p) <= 1)),
        "media_real": float(r.mean()),
        "media_pred": float(p.mean()),
        "DME": float((p.mean() - r.mean()) / sd) if sd and sd > 0 else None,
    }
  return res


def entrenar_anidado(cfg: Config) -> dict:
  logger.info("Dispositivo: %s", DEVICE)
  df = pd.read_csv(cfg.archivo_dataset)
  faltan = [c for c in COLUMNAS + ALL_DIMS if c not in df.columns]
  if faltan:
    raise ValueError(f"Faltan columnas en {cfg.archivo_dataset}: {faltan}. "
                     "Genera el archivo con preparar_entrenamiento_anidado.py")
  df = df.reset_index(drop=True)
  logger.info("Datos: %d respuestas de %d personas", len(df), df["grupo"].nunique())
  for origen, g in df.groupby("origen"):
    logger.info("   %-7s %5d respuestas | %3d personas", origen, len(g), g["grupo"].nunique())

  tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
  externas = particiones(df, cfg.n_splits, cfg.seed)
  asignacion = np.full(len(df), -1)
  for i, (_, idx_test) in enumerate(externas, start=1):
    asignacion[idx_test] = i
  df["particion"] = asignacion
  logger.info("Personas por partición y origen:\n%s",
              df.groupby(["particion", "origen"])["grupo"].nunique().unstack(fill_value=0).to_string())

  oof_filas, estados, epocas, resumen_folds = [], [], [], []
  for i, (idx_ent, idx_test) in enumerate(externas, start=1):
    ent, test = df.iloc[idx_ent].reset_index(drop=True), df.iloc[idx_test].reset_index(drop=True)
    idx_ii, idx_iv = particiones(ent, N_PARTICIONES_INTERNAS, cfg.seed + i)[0]
    ent_int, val_int = ent.iloc[idx_ii].reset_index(drop=True), ent.iloc[idx_iv].reset_index(drop=True)
    for a, b, nombre in ((ent_int, val_int, "interna"), (ent, test, "externa")):
      solape = set(a["grupo"]) & set(b["grupo"])
      assert not solape, f"Partición {i}: personas en los dos lados ({nombre}): {sorted(solape)[:5]}"
    logger.info("\n===== PARTICIÓN %d/%d | entrenamiento %d resp. (%d pers.) | elección de época %d resp. "
                "(%d pers.) | evaluación %d resp. (%d pers.) =====",
                i, len(externas), len(ent_int), ent_int["grupo"].nunique(), len(val_int),
                val_int["grupo"].nunique(), len(test), test["grupo"].nunique())

    fijar_semilla(cfg.seed + i)
    pesos = calcular_class_weights(ent_int) if cfg.usar_class_weights else None
    fold = entrenar_fold(cfg, ent_int, val_int, tokenizer, pesos, i)
    epocas.append(fold["mejor_epoca"])

    probs = predecir_probs(cfg, fold["estado"], test, tokenizer)
    for dim in ALL_DIMS:
      reales = pd.to_numeric(test[dim], errors="coerce").fillna(IGNORE_INDEX).astype(int).to_numpy()
      activas = reales != IGNORE_INDEX
      if not activas.any():
        continue
      p = probs[dim][activas]
      pred = decodificar(p, cfg.decodificacion)
      sub = test.loc[activas, ["codigo", "grupo", "origen", "estrato", "item_id"]].copy()
      sub["dim"], sub["real"], sub["pred"] = dim, reales[activas], pred
      sub["esperada"] = p @ np.arange(NUM_CLASSES)
      for k in range(NUM_CLASSES):
        sub[f"p{k}"] = p[:, k]
      sub["particion"] = i
      oof_filas.append(sub)

    m = metricas(pd.concat([s for s in oof_filas if s["particion"].iloc[0] == i]))
    resumen_folds.append({"particion": i, "mejor_epoca": fold["mejor_epoca"],
                          "qwk_macro_eleccion": fold["mejor_metrica"], "evaluacion": m})
    logger.info("Partición %d: mejor época %d | QWK total en la partición evaluada: %s", i,
                fold["mejor_epoca"], "n/d" if m["todas"]["QWK"] is None else f"{m['todas']['QWK']:.3f}")
    estados.append({k: v.half() if v.is_floating_point() else v for k, v in fold["estado"].items()})
    del fold

  oof = pd.concat(oof_filas, ignore_index=True)
  dir_salida = Path(cfg.dir_salida)
  dir_salida.mkdir(parents=True, exist_ok=True)
  oof.to_csv(dir_salida / "oof_anidado.csv", index=False, encoding="utf-8")
  df[["grupo", "origen", "item_id", "particion"]].to_csv(dir_salida / "particiones_anidado.csv",
                                                       index=False, encoding="utf-8")

  por_origen = {o: metricas(g) for o, g in oof.groupby("origen")}
  por_origen["todos"] = metricas(oof)
  logger.info("\n%s\nACUERDO FUERA DE PARTICIÓN (época elegida sin la partición evaluada)\n%s", "=" * 70, "=" * 70)
  for origen, res in por_origen.items():
    for dim, v in res.items():
      logger.info("   %-7s %-14s N=%-5d QWK %s | exacto %.3f | ±1 %.3f | media real %.2f, modelo %.2f | DME %s",
                  origen, dim, v["N"], "n/d" if v["QWK"] is None else f"{v['QWK']:.3f}", v["exacto"],
                  v["adyacente"], v["media_real"], v["media_pred"],
                  "n/d" if v["DME"] is None else f"{v['DME']:+.3f}")

  import transformers
  checkpoint = {
      "model_states": estados,
      "ensamble": True,
      "n_modelos": len(estados),
      "validacion": "cruzada_anidada",
      "config": cfg.to_dict(),
      "decodificacion": cfg.decodificacion,
      "metrica_seleccion": cfg.metrica_seleccion,
      "epoca": epocas,
      "acuerdo_fuera_de_particion": por_origen,
      "particiones": resumen_folds,
      "dimensiones": ALL_DIMS,
      "n_items_instrumento": len(ITEMS),
      "timestamp": pd.Timestamp.now().isoformat(),
      "versiones": {"torch": torch.__version__, "transformers": transformers.__version__,
                    "numpy": np.__version__, "pandas": pd.__version__},
  }
  cfg.crear_directorios()
  torch.save(checkpoint, cfg.ruta_modelo)
  tokenizer.save_pretrained(cfg.ruta_tokenizer)
  serializable = {k: v for k, v in checkpoint.items() if k != "model_states"}
  cfg.ruta_metricas.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")
  logger.info("Conjunto de %d modelos guardado en '%s'. Predicciones fuera de partición en '%s'.",
              len(estados), cfg.ruta_modelo, dir_salida / "oof_anidado.csv")
  return serializable


def main() -> None:
  cfg = Config.desde_cli("Validación cruzada anidada del calificador PSPC-FP (piloto, T0 y T1)")
  cfg.crear_directorios()
  configurar_logging(archivo=Path(cfg.dir_logs) / "entrenamiento_anidado.log")
  fijar_semilla(cfg.seed)
  logger.info(cfg.resumen())
  entrenar_anidado(cfg)


if __name__ == "__main__":
  main()
