"""Arquitectura multitarea BETO y Dataset, compartidos por train e inferencia.

En v1 la clase `MultiHeadBETO` estaba definida dos veces (entrenamiento e
inferencia) con firmas distintas. Cualquier cambio en una tenía que
replicarse a mano en la otra; si se olvidaba, la carga de pesos fallaba o —
peor — cargaba mal en silencio. Aquí hay una sola definición.
"""

from __future__ import annotations

import logging

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import AutoModel

from items_metadata import (
    ALL_DIMS,
    IGNORE_INDEX,
    NUM_CLASSES,
    construir_prompt,
)

logger = logging.getLogger("pspc.modelo")


# ---------------------------------------------------------------------------
# Mixed precision compatible con torch 2.0 - 2.6+
# ---------------------------------------------------------------------------


def crear_scaler(activo: bool):
  """GradScaler independiente de la versión de torch."""
  try:
    return torch.amp.GradScaler("cuda", enabled=activo)
  except (AttributeError, TypeError):  # torch < 2.4
    return torch.cuda.amp.GradScaler(enabled=activo)


def autocast(activo: bool):
  """Contexto de autocast independiente de la versión de torch."""
  try:
    return torch.amp.autocast("cuda", enabled=activo)
  except (AttributeError, TypeError):  # torch < 2.4
    return torch.cuda.amp.autocast(enabled=activo)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class PSPCDataset(Dataset):
  """Dataset de pares (enunciado del ítem, respuesta del estudiante).

  Optimización respecto a v1: la tokenización se hace UNA vez en el
  constructor y se cachea, en lugar de repetirse en cada época. Con 5 épocas
  eso elimina el 80% del trabajo de tokenización.
  """

  def __init__(self, df: pd.DataFrame, tokenizer, max_len: int = 350,
               con_etiquetas: bool = True):
    self.df = df.reset_index(drop=True)
    self.con_etiquetas = con_etiquetas

    prompts = [construir_prompt(str(r)) for r in self.df["item_id"]]
    respuestas = [str(r) for r in self.df["respuesta_estudiante"]]

    self.encodings = tokenizer(
        prompts,
        respuestas,
        padding="max_length",
        truncation="only_second",  # nunca truncar el enunciado del ítem
        max_length=max_len,
        return_tensors="pt",
    )

    n_truncadas = int(
        (self.encodings["attention_mask"].sum(dim=1) >= max_len).sum()
    )
    if n_truncadas:
      logger.warning(
          "%d de %d respuestas (%.1f%%) alcanzan max_len=%d y se truncan."
          " Considera subir max_len si el cierre metacognitivo va al final.",
          n_truncadas,
          len(self.df),
          100 * n_truncadas / len(self.df),
          max_len,
      )

    if con_etiquetas:
      self.labels = {}
      for dim in ALL_DIMS:
        if dim in self.df.columns:
          serie = pd.to_numeric(self.df[dim], errors="coerce").fillna(
              IGNORE_INDEX
          )
        else:
          serie = pd.Series([IGNORE_INDEX] * len(self.df))
        self.labels[dim] = torch.tensor(serie.to_numpy(), dtype=torch.long)

  def __len__(self) -> int:
    return len(self.df)

  def __getitem__(self, idx: int) -> dict:
    muestra = {
        "input_ids": self.encodings["input_ids"][idx],
        "attention_mask": self.encodings["attention_mask"][idx],
    }
    if self.con_etiquetas:
      muestra["labels"] = {dim: self.labels[dim][idx] for dim in ALL_DIMS}
    return muestra


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------


class MultiHeadBETO(nn.Module):
  """Encoder BETO compartido + una cabeza lineal por dimensión de la rúbrica."""

  def __init__(
      self,
      model_name: str = "dccuchile/bert-base-spanish-wwm-uncased",
      num_classes: int = NUM_CLASSES,
      dropout_rate: float = 0.2,
      class_weights: dict[str, torch.Tensor] | None = None,
      label_smoothing: float = 0.0,
      congelar_capas: int = 0,
  ):
    super().__init__()
    self.encoder = AutoModel.from_pretrained(model_name)
    hidden = self.encoder.config.hidden_size
    self.dropout = nn.Dropout(dropout_rate)
    self.heads = nn.ModuleDict(
        {dim: nn.Linear(hidden, num_classes) for dim in ALL_DIMS}
    )

    if congelar_capas > 0:
      self._congelar(congelar_capas)

    # Una función de pérdida por dimensión permite ponderar clases distinto
    # en cada rúbrica (el desbalance no es igual en claridad que en
    # metacognición).
    self.losses = nn.ModuleDict({
        dim: nn.CrossEntropyLoss(
            weight=(class_weights or {}).get(dim),
            ignore_index=IGNORE_INDEX,
            label_smoothing=label_smoothing,
        )
        for dim in ALL_DIMS
    })

  def _congelar(self, n: int) -> None:
    for p in self.encoder.embeddings.parameters():
      p.requires_grad = False
    for capa in self.encoder.encoder.layer[:n]:
      for p in capa.parameters():
        p.requires_grad = False
    logger.info("Congeladas embeddings + %d capas inferiores del encoder", n)

  def forward(self, input_ids, attention_mask, labels=None):
    salida = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
    cls = self.dropout(salida.last_hidden_state[:, 0, :])
    logits = {dim: self.heads[dim](cls) for dim in ALL_DIMS}

    loss = None
    detalle: dict[str, float] = {}
    if labels is not None:
      # Iniciar en tensor (no en float 0.0): si ningún término contribuye,
      # v1 llamaba a .backward() sobre un float y reventaba.
      loss = torch.zeros((), device=input_ids.device, dtype=logits[ALL_DIMS[0]].dtype)
      for dim in ALL_DIMS:
        objetivo = labels[dim]
        if (objetivo != IGNORE_INDEX).any():  # evita el NaN de v1
          dim_loss = self.losses[dim](logits[dim], objetivo)
          loss = loss + dim_loss
          detalle[dim] = float(dim_loss.detach())

    return {"loss": loss, "logits": logits, "loss_por_dim": detalle}

  def grupos_parametros(self, lr_encoder: float, lr_heads: float, weight_decay: float):
    """Learning rates discriminativos: encoder preentrenado bajo, cabezas alto.

    Las cabezas se inicializan de cero; con el LR del encoder aprenden
    demasiado despacio en datasets pequeños como este piloto.
    """
    sin_decay = ("bias", "LayerNorm.weight")

    def _split(modulo, lr):
      decay, no_decay = [], []
      for nombre, p in modulo.named_parameters():
        if not p.requires_grad:
          continue
        (no_decay if any(s in nombre for s in sin_decay) else decay).append(p)
      return [
          {"params": decay, "lr": lr, "weight_decay": weight_decay},
          {"params": no_decay, "lr": lr, "weight_decay": 0.0},
      ]

    return _split(self.encoder, lr_encoder) + _split(self.heads, lr_heads)


MODOS_DECODIFICACION = ("esperada", "argmax")


def decodificar(probs: np.ndarray, modo: str = "esperada") -> np.ndarray:
  """Convierte probabilidades (n, NUM_CLASSES) en notas enteras 0..NUM_CLASSES-1.

  * "argmax": la clase más probable. Trata 0-3 como categorías sin orden: si el
    modelo duda entre 1 y 3 con probabilidades parecidas, elige un extremo.
  * "esperada": la nota esperada sum(p_k * k), redondeada. Respeta el orden de
    la escala, que es justo lo que premia el QWK.
  """
  probs = np.asarray(probs, dtype=float)
  if modo == "argmax":
    return probs.argmax(axis=1)
  if modo == "esperada":
    esperada = probs @ np.arange(probs.shape[1])
    return np.clip(np.floor(esperada + 0.5), 0, probs.shape[1] - 1).astype(int)
  raise ValueError(f"Decodificación desconocida '{modo}'. Usa: {MODOS_DECODIFICACION}")


def _solo_inferencia(estado: dict) -> dict:
  """Quita del estado lo que solo sirve para entrenar.

  Si el modelo se entrenó con pesos de clase, la función de pérdida guarda
  esos pesos (`losses.<dimensión>.weight`). Para calificar no se usan, y el
  modelo de inferencia, construido sin pérdida, no los admite.
  """
  return {
      k: (v.float() if v.is_floating_point() else v)
      for k, v in estado.items()
      if not k.startswith("losses.")
  }


def cargar_ensamble(ruta, device, model_name=None):
  """Carga el checkpoint y devuelve (modelo, lista_de_estados, metadatos).

  Un checkpoint con `model_states` contiene los modelos de las particiones de
  la validación cruzada: la predicción final es el promedio de sus
  probabilidades. Un checkpoint antiguo con `model_state` es un ensamble de 1.
  """
  bruto = torch.load(ruta, map_location="cpu", weights_only=False)
  if not (isinstance(bruto, dict) and ("model_states" in bruto or "model_state" in bruto)):
    modelo, meta = cargar_checkpoint(ruta, device, model_name)
    return modelo, [modelo.state_dict()], meta

  cfg = bruto.get("config", {})
  estados = bruto.get("model_states") or [bruto["model_state"]]
  estados = [_solo_inferencia(e) for e in estados]
  modelo = MultiHeadBETO(
      model_name=model_name or cfg.get("model_name", "dccuchile/bert-base-spanish-wwm-uncased"),
      dropout_rate=cfg.get("dropout_rate", 0.2),
  )
  modelo.load_state_dict(estados[0])
  meta = {k: v for k, v in bruto.items() if k not in ("model_state", "model_states")}
  return modelo.to(device), estados, meta


def cargar_checkpoint(ruta, device, model_name=None):
  """Carga un checkpoint v2 (dict con metadatos) o un state_dict v1 pelado."""
  bruto = torch.load(ruta, map_location=device, weights_only=False)

  if isinstance(bruto, dict) and "model_state" in bruto:
    cfg = bruto.get("config", {})
    modelo = MultiHeadBETO(
        model_name=model_name or cfg.get("model_name", "dccuchile/bert-base-spanish-wwm-uncased"),
        dropout_rate=cfg.get("dropout_rate", 0.2),
    )
    modelo.load_state_dict(_solo_inferencia(bruto["model_state"]))
    meta = {k: v for k, v in bruto.items() if k != "model_state"}
  else:  # compatibilidad con checkpoints de la v1
    logger.warning("Checkpoint sin metadatos (formato v1): se asumen defaults.")
    modelo = MultiHeadBETO(model_name=model_name or "dccuchile/bert-base-spanish-wwm-uncased")
    modelo.load_state_dict(_solo_inferencia(bruto))
    meta = {}

  return modelo.to(device), meta
