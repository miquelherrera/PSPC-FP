###############################################################################
# PSPC-FP · Sección B · Estudio principal (Cohorte 15)
# 02_descriptivos.R
#
# Descriptivos de ítems en las muestras depuradas y diagnóstico de categorías
# con pocos casos, necesario para los modelos con WLSMV (umbrales por categoría)
# y para la invarianza (cada categoría debe tener casos en cada grupo).
#
# No toma decisiones: informa. La regla de fusión de categorías se fija en el
# plan preespecificado antes de ejecutar el 04.
#
# Entrada:  salidas/datos_01.rds
# Salidas:  salidas/02_items_T0.csv, salidas/02_items_T1.csv
# Solo usa R base.
###############################################################################

rm(list = ls())
datos <- readRDS("salidas/datos_01.rds")
ITEMS <- datos$ITEMS
t0 <- datos$t0; t1 <- datos$t1

asimetria <- function(x) { x <- x[!is.na(x)]; m <- mean(x); mean((x - m)^3) / sd(x)^3 }

descriptivos <- function(d, nombre) {
  X <- d[ITEMS]
  frec <- t(sapply(X, function(x) table(factor(x, levels = 1:5))))
  pct  <- round(100 * frec / rowSums(frec), 1)
  tab <- data.frame(item = ITEMS,
                    n = colSums(!is.na(X)),
                    media = round(colMeans(X, na.rm = TRUE), 2),
                    de = round(sapply(X, sd, na.rm = TRUE), 2),
                    asimetria = round(sapply(X, asimetria), 2),
                    pct = pct, min_categoria = apply(frec, 1, min))
  names(tab) <- sub("^pct\\.", "pct_", names(tab))
  cat("\n=================", nombre, "(n =", nrow(d), ") =================\n")
  print(tab, row.names = FALSE)
  cat("\nPorcentaje medio de respuestas en 5 (techo):", round(mean(pct[, "5"]), 1), "\n")
  cat("Ítems con más del 50 % en la categoría 5:", sum(pct[, "5"] > 50), "\n")
  cat("Ítems con alguna categoría vacía en la muestra total:", sum(frec == 0 & TRUE) > 0,
      "| número de celdas vacías:", sum(frec == 0), "\n")
  tab
}

# Celdas vacías o escasas por grupo (para invarianza)
categorias_por_grupo <- function(d, grupo, nombre) {
  cat("\n---", nombre, "por", grupo, "---\n")
  res <- do.call(rbind, lapply(split(d, d[[grupo]]), function(g) {
    frec <- t(sapply(g[ITEMS], function(x) table(factor(x, levels = 1:5))))
    data.frame(grupo = g[[grupo]][1], n = nrow(g),
               celdas_vacias = sum(frec == 0),
               items_con_vacias = sum(rowSums(frec == 0) > 0),
               celdas_menos_5 = sum(frec < 5),
               vacias_en_cat1 = sum(frec[, "1"] == 0),
               vacias_en_cat2 = sum(frec[, "2"] == 0))
  }))
  print(res, row.names = FALSE)
  invisible(res)
}

# Respuesta sin variabilidad (mismo valor en todos los ítems respondidos)
sin_variabilidad <- function(d, nombre) {
  X <- d[ITEMS]
  sd_i <- apply(X, 1, sd, na.rm = TRUE)
  cero <- !is.na(sd_i) & sd_i == 0
  valor <- apply(X[cero, , drop = FALSE], 1, function(r) unique(r[!is.na(r)]))
  cat("\n---", nombre, ": casos sin variabilidad ---\n")
  cat("Total:", sum(cero), "(", round(100 * mean(cero), 1), "% )\n")
  cat("Valor repetido:\n"); print(table(factor(valor, levels = 1:5)))
  cat("Por escuela:\n"); print(table(d$escuela[cero]))
  invisible(cero)
}

d0 <- descriptivos(t0, "T0")
d1 <- descriptivos(t1, "T1")

categorias_por_grupo(t0, "sexo",   "T0")
categorias_por_grupo(t0, "region", "T0")
categorias_por_grupo(t0, "grupo",  "T0")
categorias_por_grupo(t1, "grupo",  "T1")

# Muestra longitudinal (válidos en ambas tomas)
L0 <- t0[t0$codigo %in% datos$vinculados, ]
L1 <- t1[t1$codigo %in% datos$vinculados, ]
L0$toma <- "T0"; L1$toma <- "T1"
categorias_por_grupo(rbind(L0[c(ITEMS, "toma")], L1[c(ITEMS, "toma")]), "toma", "Vinculados")

sv0 <- sin_variabilidad(t0, "T0")
sv1 <- sin_variabilidad(t1, "T1")

# Puntuación total descriptiva (media de los 31 ítems respondidos)
cat("\n--- Puntuación media por cadete (escala 1 a 5) ---\n")
for (x in list(list(t0, "T0"), list(t1, "T1"))) {
  m <- rowMeans(x[[1]][ITEMS], na.rm = TRUE)
  cat(x[[2]], ": media", round(mean(m), 2), "| DE", round(sd(m), 2),
      "| asimetría", round(asimetria(m), 2),
      "| cadetes con media >= 4,5:", round(100 * mean(m >= 4.5), 1), "%\n")
}

write.csv(d0, "salidas/02_items_T0.csv", row.names = FALSE, fileEncoding = "UTF-8")
write.csv(d1, "salidas/02_items_T1.csv", row.names = FALSE, fileEncoding = "UTF-8")
cat("\nGuardado: salidas/02_items_T0.csv y salidas/02_items_T1.csv\n")
sessionInfo()
