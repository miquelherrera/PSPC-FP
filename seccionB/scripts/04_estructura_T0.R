###############################################################################
# PSPC-FP · Sección B · Estudio 2 (T0, Cohorte 15)
# 04_estructura_T0.R
#
# Estructura interna en T0 según el plan preespecificado (apartados 4.1 y 4.2)
# y análisis de sensibilidad de T0 (apartado 7):
#   Principal: cinco categorías originales.
#   S1: sin los cadetes de variabilidad nula.
#   S2: categorías 1 a 3 fusionadas.
#   S3: correlación intraclase de la puntuación total por escuela.
#
# Modelos (Tabla 2 del plan): M1 unidimensional; M2 Curiosidad y general;
# M7 siete factores de Facione; MB7 bifactor con siete específicos; MBC
# bifactor con Curiosidad como único específico.
# Reglas D1 a D7: se aplican tal como están escritas en el plan.
#
# Entrada: salidas/datos_01.rds y funciones_estructura.R (en esta carpeta)
# Salidas: salidas/04_*.csv y salidas/decisiones_04.rds (los usan 05 y 07)
###############################################################################

rm(list = ls())
pkgs <- c("lavaan", "psych", "BifactorIndicesCalculator")
inst <- pkgs[!(pkgs %in% rownames(installed.packages()))]
if (length(inst)) install.packages(inst)
suppressPackageStartupMessages(invisible(lapply(pkgs, library, character.only = TRUE)))
source("scripts/funciones_estructura.R", encoding = "UTF-8")
cat("R:", R.version.string,
    "| lavaan:", as.character(packageVersion("lavaan")),
    "| psych:", as.character(packageVersion("psych")),
    "| BifactorIndicesCalculator:", as.character(packageVersion("BifactorIndicesCalculator")), "\n")

datos <- readRDS("salidas/datos_01.rds")
ITEMS <- datos$ITEMS; CURIOSIDAD <- datos$CURIOSIDAD; ENMIENDA <- datos$ENMIENDA
t0 <- datos$t0
sv <- sin_variabilidad(t0, ITEMS)
cat("T0: n =", nrow(t0), "| cadetes sin variabilidad (fuera en S1):", sum(sv), "\n")

## ─────────────────────────────────────────────────────────────────────────────
## 1. AJUSTE DE LOS MODELOS
## ─────────────────────────────────────────────────────────────────────────────
principal <- analizar(t0, ITEMS, CURIOSIDAD, "Principal")
s1 <- analizar(t0[!sv, ], ITEMS, CURIOSIDAD, "S1 sin variabilidad nula")
s2 <- analizar(tres_categorias(t0, ITEMS), ITEMS, CURIOSIDAD, "S2 tres categorías")

ajuste <- rbind(principal$tabla, s1$tabla, s2$tabla)
cat("\n================= Ajuste de los modelos (WLSMV, índices escalados) =================\n")
num <- c(MEDIDAS, "r_max_factores")
print(cbind(ajuste[c("analisis", "modelo")], round(ajuste[num], 3),
            ajuste[c("convergio", "admisible")]), row.names = FALSE)
cat("\nAvisos y notas de admisibilidad:\n")
notas <- ajuste[nzchar(ajuste$nota), c("analisis", "modelo", "nota")]
if (nrow(notas)) {
  for (i in seq_len(nrow(notas))) cat("  ", notas$analisis[i], "·", notas$modelo[i], ":", notas$nota[i], "\n")
} else cat("   ninguno\n")

if (estado(principal$ajustes$M2)$convergio) {
  cat("\nCorrelación entre Curiosidad y el factor general (M2, principal):",
      round(lavInspect(principal$ajustes$M2$fit, "cor.lv")[1, 2], 3), "\n")
}
if (estado(principal$ajustes$M7)$convergio) {
  cat("\nCorrelaciones entre los siete factores (M7, principal):\n")
  print(round(lavInspect(principal$ajustes$M7$fit, "cor.lv"), 3))
}

## ─────────────────────────────────────────────────────────────────────────────
## 2. DECISIONES D1 A D4 Y ROBUSTEZ
## ─────────────────────────────────────────────────────────────────────────────
cat("\n================= Decisiones (análisis principal) =================\n")
print(principal$decision$tabla[c("regla", "criterio", "valor", "resultado")], row.names = FALSE)

cat("\n================= Sensibilidad: ¿cambian las decisiones? =================\n")
comp <- data.frame(regla = principal$decision$tabla$regla,
                   Principal = principal$decision$tabla$resultado,
                   S1 = s1$decision$tabla$resultado,
                   S2 = s2$decision$tabla$resultado)
comp$coinciden <- comp$Principal == comp$S1 & comp$Principal == comp$S2
print(comp, row.names = FALSE)
cat(if (all(comp$coinciden)) "\nLas conclusiones son robustas: D1 a D4 no cambian.\n"
    else "\nAlguna decisión cambia: se informan ambos resultados (plan, apartado 7).\n")

## ─────────────────────────────────────────────────────────────────────────────
## 3. ÍNDICES BIFACTORIALES (análisis principal)
## ─────────────────────────────────────────────────────────────────────────────
bif_modelo <- NULL; bif_factores <- NULL
for (m in c("MB7", "MBC")) {
  bi <- principal$decision[[paste0("bifactor_", m)]]
  cat("\n---", m, "---\n")
  if (is.null(bi)) { cat("   sin índices (modelo inadmisible)\n"); next }
  cat("Nivel del modelo:\n"); print(round(bi$ModelLevelIndices, 3))
  fl <- bi$FactorLevelIndices
  cat("Nivel de los factores (OmegaH de los específicos = ωHS):\n"); print(round(fl, 3))
  bif_modelo   <- rbind(bif_modelo, data.frame(modelo = m, t(bi$ModelLevelIndices)))
  bif_factores <- rbind(bif_factores, data.frame(modelo = m, factor = rownames(fl), fl,
                                                 row.names = NULL))
}

## ─────────────────────────────────────────────────────────────────────────────
## 4. D5 A D7 (modelo retenido y M1, análisis principal)
## ─────────────────────────────────────────────────────────────────────────────
ret <- principal$decision$retenido
cat("\n================= Modelo retenido por D1:", ret, "=================\n")
res <- residuos(principal$ajustes[[ret]])

cat("\nD5. Correlaciones residuales entre los ítems de la enmienda (se documentan si > .20):\n")
enm <- res[res$item1 %in% ENMIENDA & res$item2 %in% ENMIENDA, ]
enm$supera_020 <- abs(enm$residuo) > .20
print(cbind(enm[1:2], residuo = round(enm$residuo, 3), supera_020 = enm$supera_020),
      row.names = FALSE)

cat("\nD6. Cargas estandarizadas en M1 (candidatos a revisión si < .40):\n")
cm1 <- cargas(principal$ajustes$M1)
cm1$revisar <- cm1$carga < .40
print(cbind(cm1["item"], carga = round(cm1$carga, 3), revisar = cm1$revisar), row.names = FALSE)
cat("Ítems por debajo de .40:", if (any(cm1$revisar)) paste(cm1$item[cm1$revisar], collapse = ", ")
    else "ninguno", "\n")

cat("\nD7. Ajuste local del modelo retenido (sin modificaciones):\n")
cat("   Correlaciones residuales con valor absoluto > .10:", sum(abs(res$residuo) > .10),
    "de", nrow(res), "\n   Las diez mayores:\n")
print(cbind(head(res[1:2], 10), residuo = round(head(res$residuo, 10), 3)), row.names = FALSE)

## ─────────────────────────────────────────────────────────────────────────────
## 5. S3: CORRELACIÓN INTRACLASE DEL TOTAL POR ESCUELA
## ─────────────────────────────────────────────────────────────────────────────
total <- rowMeans(t0[ITEMS], na.rm = TRUE)
cat("\nS3. Correlación intraclase de la puntuación total por escuela (T0, 14 escuelas):",
    round(icc1(total, t0$escuela), 3), "\n")

## ─────────────────────────────────────────────────────────────────────────────
## 6. GUARDAR
## ─────────────────────────────────────────────────────────────────────────────
write.csv(ajuste, "salidas/04_ajuste_T0.csv", row.names = FALSE, fileEncoding = "UTF-8")
write.csv(rbind(principal$decision$tabla, s1$decision$tabla, s2$decision$tabla),
          "salidas/04_decisiones_T0.csv", row.names = FALSE, fileEncoding = "UTF-8")
write.csv(cm1, "salidas/04_cargas_M1_T0.csv", row.names = FALSE, fileEncoding = "UTF-8")
write.csv(res, "salidas/04_residuos_T0.csv", row.names = FALSE, fileEncoding = "UTF-8")
if (!is.null(bif_modelo)) {
  write.csv(bif_modelo, "salidas/04_bifactor_modelo_T0.csv", row.names = FALSE, fileEncoding = "UTF-8")
  write.csv(bif_factores, "salidas/04_bifactor_factores_T0.csv", row.names = FALSE, fileEncoding = "UTF-8")
}
saveRDS(list(retenido = ret, decisiones = comp,
             sintaxis = sintaxis_modelos(ITEMS, CURIOSIDAD)[[ret]]),
        "salidas/decisiones_04.rds")
cat("\nGuardado: salidas/04_*.csv y salidas/decisiones_04.rds\n")
sessionInfo()
