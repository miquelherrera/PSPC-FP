###############################################################################
# PSPC-FP · Sección B · Estudio principal (Cohorte 15)
# 01_depuracion.R
#
# Detección de respuesta descuidada con el mismo protocolo del re-piloto
# (Meade y Craig, 2012): cinco índices y exclusión con dos o más señales.
#
# Reglas declaradas antes de ver los resultados:
#   1. Longstring: cadena máxima de respuestas idénticas consecutivas, en el
#      ORDEN EN QUE SE PRESENTARON los ítems a cada cadete. Umbral >= 15
#      (equivale al umbral del re-piloto, 20 de 42, en un banco de 31).
#   2. Variabilidad intraindividual (IRV): desviación típica de las respuestas
#      del cadete; señal si está por debajo del percentil 5 de su toma.
#   3. Distancia de Mahalanobis: señal si supera el percentil 99,9 de la
#      chi-cuadrado con 31 grados de libertad (solo casos completos).
#   4. Control de atención: señal si la respuesta se aleja 2 o más puntos del
#      valor esperado. Solo existe en T0.
#   5. Duración: señal si la sesión está por debajo del percentil 5 de su toma.
#   Exclusión: 2 o más señales. En T1 hay cuatro índices (sin control de
#   atención) y se mantiene la misma regla.
#   Las respuestas ausentes no son motivo de exclusión (máximo 4 de 31).
#   Un cadete excluido en una toma conserva su registro válido de la otra; la
#   muestra longitudinal la forman quienes son válidos en ambas.
#
# Entrada:  salidas/datos_00.rds
# Salidas:  salidas/datos_01.rds
#           salidas/01_banderas_T0.csv, salidas/01_banderas_T1.csv
# Solo usa R base.
###############################################################################

rm(list = ls())
datos <- readRDS("salidas/datos_00.rds")
ITEMS <- datos$ITEMS

UMBRAL_LONGSTRING <- 15
P_IRV             <- 0.05
P_MAHAL           <- 0.999
DIST_CONTROL      <- 2
P_DURACION        <- 0.05
MIN_SENALES       <- 2

# --- Respuestas reordenadas según el orden de presentación ---------------------
en_orden <- function(d) {
  t(vapply(seq_len(nrow(d)), function(i) {
    orden <- strsplit(d$orden_presentacion[i], "|", fixed = TRUE)[[1]]
    as.numeric(unlist(d[i, orden]))
  }, numeric(length(ITEMS))))
}

longstring <- function(fila) {
  r <- rle(fila[!is.na(fila)])
  max(r$lengths)
}

senales <- function(d, nombre) {
  X  <- as.matrix(d[ITEMS])
  Xo <- en_orden(d)
  completos <- complete.cases(X)
  d2 <- rep(NA_real_, nrow(X))
  d2[completos] <- mahalanobis(X[completos, ], colMeans(X[completos, ]),
                               cov(X[completos, ]))

  f <- data.frame(codigo = d$codigo, escuela = d$escuela, grupo = d$grupo,
                  longstring = apply(Xo, 1, longstring),
                  irv        = apply(X, 1, sd, na.rm = TRUE),
                  mahal      = d2,
                  duracion   = d$duracion_seg)
  f$s_longstring <- f$longstring >= UMBRAL_LONGSTRING
  f$s_irv        <- f$irv < quantile(f$irv, P_IRV, na.rm = TRUE)
  f$s_mahal      <- !is.na(f$mahal) & f$mahal > qchisq(P_MAHAL, df = length(ITEMS))
  f$s_duracion   <- !is.na(f$duracion) &
                    f$duracion < quantile(f$duracion, P_DURACION, na.rm = TRUE)
  if ("control_atencion" %in% names(d)) {
    f$control_dist <- abs(as.numeric(d$control_atencion) - as.numeric(d$control_esperado))
    f$s_control    <- !is.na(f$control_dist) & f$control_dist >= DIST_CONTROL
  } else {
    f$control_dist <- NA
    f$s_control    <- NA
  }
  cols <- c("s_longstring", "s_irv", "s_mahal", "s_control", "s_duracion")
  f$n_senales <- rowSums(f[cols], na.rm = TRUE)
  f$excluir   <- f$n_senales >= MIN_SENALES

  cat("\n=================", nombre, "=================\n")
  cat("Casos:", nrow(f), "\n")
  cat("Umbrales empíricos: IRV <", round(quantile(f$irv, P_IRV, na.rm = TRUE), 3),
      "| duración <", quantile(f$duracion, P_DURACION, na.rm = TRUE), "s",
      "| Mahalanobis >", round(qchisq(P_MAHAL, length(ITEMS)), 1), "\n")
  cat("\nCasos con cada señal:\n")
  print(colSums(f[cols], na.rm = TRUE))
  cat("\nNúmero de señales por caso:\n"); print(table(f$n_senales))
  cat("\nExcluidos (", MIN_SENALES, " o más señales): ", sum(f$excluir),
      " (", round(100 * mean(f$excluir), 1), " %)\n", sep = "")
  cat("\nExclusión por escuela (%):\n")
  print(round(100 * tapply(f$excluir, f$escuela, mean), 1))
  cat("\nExclusión por grupo:\n"); print(table(f$grupo, f$excluir))
  f
}

b0 <- senales(datos$t0, "T0")
b1 <- senales(datos$t1, "T1")

t0 <- datos$t0[!b0$excluir, ]
t1 <- datos$t1[!b1$excluir, ]
vinculados <- intersect(t0$codigo, t1$codigo)

cat("\n================= Muestras analíticas =================\n")
cat("T0:", nrow(t0), "| T1:", nrow(t1), "| válidos en ambas tomas:", length(vinculados), "\n")
cat("\nT0 por grupo:\n"); print(table(t0$grupo))
cat("\nT0 por sexo y región:\n"); print(table(t0$sexo, t0$region))

write.csv(b0, "salidas/01_banderas_T0.csv", row.names = FALSE, fileEncoding = "UTF-8")
write.csv(b1, "salidas/01_banderas_T1.csv", row.names = FALSE, fileEncoding = "UTF-8")
saveRDS(c(list(t0 = t0, t1 = t1, vinculados = vinculados),
          datos[c("ITEMS", "CURIOSIDAD", "ENMIENDA", "GENERAL")]),
        "salidas/datos_01.rds")
cat("\nGuardado: salidas/datos_01.rds y tablas de señales\n")
sessionInfo()
