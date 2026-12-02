"""Configuración centralizada del pipeline PSPC-FP.

Todos los hiperparámetros y rutas viven aquí. Se pueden sobrescribir con un
archivo YAML (`--config config.yaml`) o por variable de entorno (`PSPC_*`),
sin tocar el código. Esto es lo que hace reproducible un experimento: el
checkpoint guarda la configuración exacta con la que se entrenó.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
import logging
import os
from pathlib import Path
import random
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def configurar_logging(
    nivel: str = "INFO", archivo: str | os.PathLike | None = None
) -> logging.Logger:
  """Configura logging a consola y, opcionalmente, a archivo."""
  handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
  if archivo:
    Path(archivo).parent.mkdir(parents=True, exist_ok=True)
    handlers.append(logging.FileHandler(archivo, encoding="utf-8"))

  logging.basicConfig(
      level=getattr(logging, nivel.upper(), logging.INFO),
      format="%(asctime)s | %(levelname)-7s | %(name)-22s | %(message)s",
      datefmt="%H:%M:%S",
      handlers=handlers,
      force=True,
  )
  # Silenciar el ruido de transformers salvo advertencias reales.
  logging.getLogger("transformers").setLevel(logging.WARNING)
  return logging.getLogger("pspc")


# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------


def _a_bool(valor: str) -> bool:
  return str(valor).strip().lower() in {"1", "true", "t", "yes", "y", "sí", "si"}


def _conversor(tipo):
  """Devuelve el conversor adecuado para un tipo de campo del dataclass.

  Acepta tanto la clase (`int`) como su nombre en cadena (`"int"`), porque
  `from __future__ import annotations` convierte las anotaciones en strings.
  """
  nombre = tipo if isinstance(tipo, str) else getattr(tipo, "__name__", "str")
  return {"bool": _a_bool, "int": int, "float": float}.get(nombre, str)


@dataclass
class Config:
  """Parámetros del pipeline completo."""

  # --- Rutas ---
  carpeta_respuestas: str = "./respuestas"
  archivo_piloto: str = "piloto.csv"
  archivo_calificaciones: str = "calificacion_seccionA_IA.csv"
  archivo_consolidado: str = "matriz_consolidada.csv"
  archivo_dataset: str = "dataset_entrenamiento_piloto.csv"
  archivo_predicciones: str = "matriz_calificada_por_transformer.csv"
  dir_salida: str = "./modelos"
  dir_logs: str = "./logs"

  # --- Modelo ---
  model_name: str = "dccuchile/bert-base-spanish-wwm-uncased"
  max_len: int = 350
  dropout_rate: float = 0.2
  congelar_capas: int = 0  # nº de capas inferiores del encoder a congelar

  # --- Entrenamiento ---
  batch_size: int = 16
  batch_size_eval: int = 32
  epochs: int = 5
  learning_rate: float = 2e-5
  learning_rate_heads: float = 1e-4  # LR mayor para las cabezas nuevas
  weight_decay: float = 0.01
  warmup_ratio: float = 0.1
  max_grad_norm: float = 1.0
  gradient_accumulation_steps: int = 1
  usar_amp: bool = True  # mixed precision (solo tiene efecto en CUDA)
  usar_class_weights: bool = True  # compensa el desbalance de la rúbrica
  label_smoothing: float = 0.0

  # --- Validación ---
  n_splits: int = 5
  cv_completa: bool = False  # True = recorre los 5 folds; False = solo el 1º
  early_stopping_patience: int = 3
  metrica_seleccion: str = "qwk_macro"  # qwk_macro | qwk_ponderado | f1_macro

  # --- Inferencia ---
  umbral_confianza: float = 0.60  # por debajo -> marcar para revisión humana
  # Cómo se convierte la distribución de probabilidad en una nota 0-3:
  #   "esperada": nota esperada (sum p_k * k) redondeada; respeta el orden de la escala
  #   "argmax":   la nota más probable, como si fueran categorías sin orden
  decodificacion: str = "esperada"

  # --- Calidad de datos ---
  min_caracteres_respuesta: int = 15
  # Qué cadetes del piloto entran en la regla de oro (entrenamiento):
  #   "completas": solo pruebas con los 18 ítems respondidos (criterio adoptado)
  #   "validas":   pruebas con al menos 15 ítems respondidos
  #   "todas":     todos los cadetes con alguna respuesta (comprobación)
  # La definición de «ítem respondido» está en items_metadata.item_respondido.
  regla_oro: str = "completas"
  seed: int = 42

  # -----------------------------------------------------------------------

  @property
  def ruta_modelo(self) -> Path:
    return Path(self.dir_salida) / "modelo_beto_pspc.pt"

  @property
  def ruta_tokenizer(self) -> Path:
    return Path(self.dir_salida) / "tokenizer_beto_pspc"

  @property
  def ruta_metricas(self) -> Path:
    return Path(self.dir_salida) / "metricas_entrenamiento.json"

  def crear_directorios(self) -> None:
    Path(self.dir_salida).mkdir(parents=True, exist_ok=True)
    Path(self.dir_logs).mkdir(parents=True, exist_ok=True)

  # -----------------------------------------------------------------------

  @classmethod
  def desde_yaml(cls, ruta: str | os.PathLike) -> "Config":
    import yaml  # dependencia opcional

    with open(ruta, "r", encoding="utf-8") as f:
      datos = yaml.safe_load(f) or {}
    validos = {f.name for f in fields(cls)}
    desconocidos = set(datos) - validos
    if desconocidos:
      raise ValueError(
          f"Claves no reconocidas en {ruta}: {sorted(desconocidos)}"
      )
    return cls(**datos)

  @classmethod
  def desde_entorno(cls, base: "Config | None" = None) -> "Config":
    """Sobrescribe con variables PSPC_<CAMPO> si existen."""
    cfg = base or cls()
    for f in fields(cls):
      valor = os.environ.get(f"PSPC_{f.name.upper()}")
      if valor is None:
        continue
      setattr(cfg, f.name, _conversor(f.type)(valor))
    return cfg

  @classmethod
  def desde_cli(cls, descripcion: str = "Pipeline PSPC-FP") -> "Config":
    parser = argparse.ArgumentParser(description=descripcion)
    parser.add_argument("--config", help="Ruta a un YAML de configuración")
    for f in fields(cls):
      # Con `from __future__ import annotations` los tipos llegan como
      # cadenas ("int", "bool"...), no como clases.
      parser.add_argument(
          f"--{f.name.replace('_', '-')}",
          type=_conversor(f.type),
          help=f"(por defecto: {f.default})",
      )
    args = parser.parse_args()

    cfg = cls.desde_yaml(args.config) if args.config else cls()
    cfg = cls.desde_entorno(cfg)
    for f in fields(cls):
      valor = getattr(args, f.name, None)
      if valor is not None:
        setattr(cfg, f.name, valor)
    return cfg

  def to_dict(self) -> dict:
    return asdict(self)

  def resumen(self) -> str:
    lineas = ["Configuración activa:"]
    for k, v in sorted(self.to_dict().items()):
      lineas.append(f"  {k:<32} = {v}")
    return "\n".join(lineas)


# ---------------------------------------------------------------------------
# Reproducibilidad
# ---------------------------------------------------------------------------


def fijar_semilla(seed: int = 42, determinista: bool = True) -> None:
  """Fija las semillas de random, numpy y torch.

  Sin esto, dos ejecuciones del mismo script dan métricas distintas y no se
  puede afirmar que una mejora venga del cambio y no del azar.
  """
  random.seed(seed)
  np.random.seed(seed)
  os.environ["PYTHONHASHSEED"] = str(seed)
  try:
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if determinista:
      torch.backends.cudnn.deterministic = True
      torch.backends.cudnn.benchmark = False
  except ImportError:
    pass
