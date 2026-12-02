"""Comparación del modelo con validación cruzada anidada frente al codificador humano y al modelo actual.

Entradas:
  --oof        oof_anidado.csv (predicciones fuera de partición del entrenamiento anidado)
  --dataset    dataset_entrenamiento_anidado.csv (para el número de palabras)
  --actual-t0  T0_celdas.csv del modelo actual (comparar_modelo_humano_A.py)
  --actual-t1  T1_celdas.csv del modelo actual
  --salida     carpeta de salida

Salidas:
  anidado_por_dimension.csv   QWK (IC 95 % por bootstrap de personas), acuerdo, DME y pérdida por origen y dimensión
  anidado_vs_actual.csv       T0 y T1: QWK y DME de ambos modelos sobre las mismas celdas y diferencia pareada
  anidado_por_aspirante.csv   r y CCI(2,1) de la media por persona
  anidado_por_longitud.csv    media humana y del modelo por cuartil de palabras
  anidado_sesgo_por_momento.csv  sesgo medio (modelo - humano) en T0 y T1 y su diferencia
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

SEMILLA, REPLICAS = 54923, 2000
DIMS = ["claridad", "evidencia", "supuestos", "alternativas", "razonamiento", "metacognicion"]
QWK_HUMANOS = {"claridad": .636, "evidencia": .653, "supuestos": .585,
               "alternativas": .801, "razonamiento": .749, "metacognicion": .801}


def qwk(a, b):
  return cohen_kappa_score(a, b, weights="quadratic", labels=[0, 1, 2, 3])


def dme(h, m):
  s = np.sqrt((np.var(h, ddof=1) + np.var(m, ddof=1)) / 2)
  return (np.mean(m) - np.mean(h)) / s


def bootstrap(df, fun, clave="grupo"):
  rng = np.random.default_rng(SEMILLA)
  grupos = {k: g for k, g in df.groupby(clave)}
  ids = np.array(list(grupos))
  vals = []
  for _ in range(REPLICAS):
    m = pd.concat([grupos[i] for i in rng.choice(ids, size=len(ids), replace=True)])
    vals.append(fun(m))
  return np.percentile(vals, [2.5, 97.5])


def cci_2_1(x, y):
  d = np.column_stack([x, y]).astype(float)
  n, k = d.shape
  gm = d.mean()
  msr = k * ((d.mean(axis=1) - gm) ** 2).sum() / (n - 1)
  msc = n * ((d.mean(axis=0) - gm) ** 2).sum() / (k - 1)
  sse = ((d - d.mean(axis=1, keepdims=True) - d.mean(axis=0, keepdims=True) + gm) ** 2).sum()
  mse = sse / ((n - 1) * (k - 1))
  return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--oof", required=True)
  ap.add_argument("--dataset", required=True)
  ap.add_argument("--actual-t0", required=True)
  ap.add_argument("--actual-t1", required=True)
  ap.add_argument("--salida", required=True)
  a = ap.parse_args()
  sal = Path(a.salida)
  sal.mkdir(parents=True, exist_ok=True)

  oof = pd.read_csv(a.oof)
  ds = pd.read_csv(a.dataset, usecols=["grupo", "origen", "item_id", "n_palabras"])
  oof = oof.merge(ds, on=["grupo", "origen", "item_id"], how="left", validate="many_to_one")
  assert oof["n_palabras"].notna().all()

  # 1. Por origen y dimensión
  filas = []
  for origen in ["piloto", "T0", "T1"]:
    for dim in DIMS + ["todas"]:
      d = oof[oof["origen"] == origen]
      if dim != "todas":
        d = d[d["dim"] == dim]
      q = qwk(d["real"], d["pred"])
      ic = bootstrap(d, lambda m: qwk(m["real"], m["pred"]))
      e = dme(d["real"], d["pred"])
      perdida = QWK_HUMANOS[dim] - q if dim != "todas" else np.nan
      filas.append({
          "origen": origen, "dimension": dim, "celdas": len(d), "personas": d["grupo"].nunique(),
          "QWK": q, "IC_inf": ic[0], "IC_sup": ic[1],
          "exacto": (d["real"] == d["pred"]).mean(), "adyacente": ((d["real"] - d["pred"]).abs() <= 1).mean(),
          "media_humano": d["real"].mean(), "media_modelo": d["pred"].mean(), "DME": e,
          "QWK_humanos": QWK_HUMANOS.get(dim, np.nan), "perdida": perdida,
          "cumple_QWK": q >= .70 if dim != "todas" else np.nan,
          "cumple_perdida": perdida <= .10 if dim != "todas" else np.nan,
          "cumple_DME": abs(e) <= .15 if dim != "todas" else np.nan,
      })
  pd.DataFrame(filas).round(3).to_csv(sal / "anidado_por_dimension.csv", index=False)

  # 2. Mismas celdas de T0 y T1: anidado frente a modelo actual
  filas, celdas_comunes = [], {}
  for origen, ruta in [("T0", a.actual_t0), ("T1", a.actual_t1)]:
    act = pd.read_csv(ruta)[["codigo", "item_id", "dim", "humano", "modelo"]]
    d = oof[oof["origen"] == origen].merge(act, on=["codigo", "item_id", "dim"], how="inner", validate="one_to_one")
    assert (d["humano"] == d["real"]).all(), f"{origen}: la nota humana no coincide"
    celdas_comunes[origen] = (len(d), (oof["origen"] == origen).sum(), len(act))
    for dim in DIMS + ["todas"]:
      x = d if dim == "todas" else d[d["dim"] == dim]
      dif = lambda m: qwk(m["real"], m["pred"]) - qwk(m["real"], m["modelo"])
      ic = bootstrap(x, dif)
      filas.append({
          "origen": origen, "dimension": dim, "celdas": len(x),
          "QWK_actual": qwk(x["real"], x["modelo"]), "QWK_anidado": qwk(x["real"], x["pred"]),
          "dif_QWK": dif(x), "dif_IC_inf": ic[0], "dif_IC_sup": ic[1],
          "DME_actual": dme(x["real"], x["modelo"]), "DME_anidado": dme(x["real"], x["pred"]),
      })
  pd.DataFrame(filas).round(3).to_csv(sal / "anidado_vs_actual.csv", index=False)

  # 3. Por aspirante (media de sus celdas)
  filas = []
  for origen in ["piloto", "T0", "T1"]:
    d = oof[oof["origen"] == origen].groupby("grupo")[["real", "pred"]].mean()
    filas.append({"origen": origen, "modelo": "anidado", "personas": len(d),
                  "r": d["real"].corr(d["pred"]), "CCI_2_1": cci_2_1(d["real"], d["pred"])})
  for origen, ruta in [("T0", a.actual_t0), ("T1", a.actual_t1)]:
    d = pd.read_csv(ruta).groupby("codigo")[["humano", "modelo"]].mean()
    filas.append({"origen": origen, "modelo": "actual", "personas": len(d),
                  "r": d["humano"].corr(d["modelo"]), "CCI_2_1": cci_2_1(d["humano"], d["modelo"])})
  pd.DataFrame(filas).round(3).to_csv(sal / "anidado_por_aspirante.csv", index=False)

  # 4. Por longitud (cuartiles de palabras dentro de cada origen)
  filas = []
  for origen in ["piloto", "T0", "T1"]:
    d = oof[oof["origen"] == origen].copy()
    if origen != "piloto":
      act = pd.read_csv(a.actual_t0 if origen == "T0" else a.actual_t1)[["codigo", "item_id", "dim", "modelo"]]
      d = d.merge(act, on=["codigo", "item_id", "dim"], how="left")
    d["cuartil"] = pd.qcut(d["n_palabras"].rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"])
    for c, g in d.groupby("cuartil", observed=True):
      fila = {"origen": origen, "cuartil": c, "celdas": len(g), "mediana_palabras": g["n_palabras"].median(),
              "media_humano": g["real"].mean(), "media_anidado": g["pred"].mean(),
              "dif_anidado": g["pred"].mean() - g["real"].mean()}
      if origen != "piloto":
        fila["media_actual"] = g["modelo"].mean()
        fila["dif_actual"] = g["modelo"].mean() - g["real"].mean()
      filas.append(fila)
  pd.DataFrame(filas).round(3).to_csv(sal / "anidado_por_longitud.csv", index=False)

  # 5. Sesgo medio (modelo - humano) por momento y diferencia T1 - T0 (bootstrap de personas en cada muestra)
  rng = np.random.default_rng(SEMILLA)
  sesgo_persona = {}
  for origen in ["T0", "T1"]:
    d = oof[oof["origen"] == origen]
    g = d.assign(dif=d["pred"] - d["real"]).groupby("grupo")["dif"].agg(["sum", "size"])
    sesgo_persona[origen] = g
  def sesgo(g, idx):
    return g["sum"].to_numpy()[idx].sum() / g["size"].to_numpy()[idx].sum()
  obs = {o: sesgo(g, np.arange(len(g))) for o, g in sesgo_persona.items()}
  boot = {o: [] for o in obs}
  for _ in range(REPLICAS):
    for o, g in sesgo_persona.items():
      boot[o].append(sesgo(g, rng.integers(0, len(g), len(g))))
  dif_boot = np.array(boot["T1"]) - np.array(boot["T0"])
  filas = [{"medida": f"sesgo_{o}", "valor": obs[o], "IC_inf": np.percentile(boot[o], 2.5),
            "IC_sup": np.percentile(boot[o], 97.5)} for o in obs]
  filas.append({"medida": "sesgo_T1_menos_T0", "valor": obs["T1"] - obs["T0"],
                "IC_inf": np.percentile(dif_boot, 2.5), "IC_sup": np.percentile(dif_boot, 97.5)})
  pd.DataFrame(filas).round(3).to_csv(sal / "anidado_sesgo_por_momento.csv", index=False)

  for o,(n, n_oof, n_act) in celdas_comunes.items():
    print(f"{o}: {n} celdas comunes (anidado {n_oof}, actual {n_act})")


if __name__ == "__main__":
  main()
