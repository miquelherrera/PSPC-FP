###############################################################################
# PSPC-FP · Sección B · Estudios 1 a 3
# 08b_simulacion_intervalos.R
#
# Respaldo de la desviación sobre el intervalo de confianza del ω categórico
# (registro de desviaciones, 20 de noviembre de 2026). En el total, la
# estimación quedó cerca del límite inferior del intervalo percentil en los
# tres estudios. Este guion comprueba, en las condiciones de cada muestra, si
# el estimador tiene sesgo, si las réplicas bootstrap lo reproducen y qué
# cobertura tienen los intervalos percentil y básico.
#
# Simulación paramétrica. Para cada muestra (Estudio 1, T0 y T1) y escala
# (total y Curiosidad) se ajusta el modelo de un factor (M1) a los datos
# reales, con cinco categorías, y sus cargas y umbrales se toman como
# población:
#   1. Valor poblacional: ω categórico implicado por esas cargas y umbrales
#      (Green y Yang, 2009). Se comprueba con una muestra simulada de 20.000
#      casos, que debe dar casi el mismo valor.
#   2. Sesgo del estimador: R_SIM muestras simuladas del tamaño real, con el
#      mismo estimador que el 03 y el 08.
#   3. Bootstrap: en K_BOOT de esas muestras, B_SIM réplicas por muestra;
#      desplazamiento medio de las réplicas respecto de la estimación y
#      cobertura de los intervalos del 95 % percentil y básico (proporción de
#      muestras cuyo intervalo contiene el valor poblacional).
#
# Entrada: salidas/datos_03.rds (guion 03) y salidas/datos_01.rds
# Salidas: salidas/08b_simulacion.csv y salidas/08b_simulacion.rds
# Tiempo: es el guion más lento (unos 19.000 ajustes del total); según el
# equipo, entre media hora y una hora. Va informando del avance. Cada tarea
# tiene su propia semilla, así que el resultado no depende del número de
# núcleos.
###############################################################################

rm(list = ls())
pkgs <- c("lavaan", "semTools", "pbivnorm")
inst <- pkgs[!(pkgs %in% rownames(installed.packages()))]
if (length(inst)) install.packages(inst)
if (packageVersion("semTools") < "0.5.9")
  stop("Actualiza semTools: install.packages(c(\"lavaan\", \"semTools\")) y reinicia R.")
suppressPackageStartupMessages(invisible(lapply(pkgs, library, character.only = TRUE)))
cat("R:", R.version.string, "| lavaan:", as.character(packageVersion("lavaan")),
    "| semTools:", as.character(packageVersion("semTools")), "\n")

SEED     <- 14500
R_SIM    <- 200     # muestras simuladas para estimar el sesgo
K_BOOT   <- 40      # muestras simuladas en las que se hace bootstrap
B_SIM    <- 150     # réplicas bootstrap por muestra simulada
N_GRANDE <- 20000   # tamaño de la muestra que comprueba el valor poblacional
inicio <- Sys.time()
hora <- function() format(Sys.time(), "%H:%M:%S")

d03 <- readRDS("salidas/datos_03.rds")
d01 <- readRDS("salidas/datos_01.rds")
ITEMS <- d01$ITEMS; CURIOSIDAD <- d01$CURIOSIDAD
stopifnot(setequal(d03$ITEMS, ITEMS), setequal(d03$CURIOSIDAD, CURIOSIDAD))
MUESTRAS <- list("Estudio 1" = d03$datos, "T0" = d01$t0, "T1" = d01$t1)
ESCALAS  <- list("Total" = ITEMS, "Curiosidad" = CURIOSIDAD)
cat("Muestras:", paste(sprintf("%s (n = %d)", names(MUESTRAS), sapply(MUESTRAS, nrow)),
                       collapse = ", "), "\n")

## ─────────────────────────────────────────────────────────────────────────────
## FUNCIONES
## ─────────────────────────────────────────────────────────────────────────────
# Estimador: el mismo del 03 y el 08 (M1, WLSMV, ω categórico de compRelSEM)
ajustar_1f <- function(datos, its) {
  d <- datos[, its]
  d[] <- lapply(d, ordered)
  lavaan::cfa(paste("F =~", paste(its, collapse = " + ")), data = d, ordered = its,
              estimator = "WLSMV", std.lv = TRUE, missing = "pairwise",
              se = "none", test = "none")
}
omega_categorico <- function(fit) as.numeric(unlist(semTools::compRelSEM(fit, ord.scale = TRUE)))[1]
omega_de <- function(d, its) tryCatch({
  f <- suppressWarnings(ajustar_1f(d, its))
  if (lavaan::lavInspect(f, "converged")) omega_categorico(f) else NA_real_
}, error = function(e) NA_real_)

# Población: cargas y umbrales de M1 ajustado a los datos reales
poblacion <- function(d, its) {
  f <- ajustar_1f(d, its)
  if (!lavaan::lavInspect(f, "converged")) stop("M1 no convergió con los datos reales")
  est <- lavaan::lavInspect(f, "est")
  lam <- setNames(as.numeric(est$lambda), rownames(est$lambda))[its]
  item_tau <- sub("\\|t[0-9]+$", "", rownames(est$tau))
  tau <- lapply(its, function(i) sort(as.numeric(est$tau[item_tau == i, 1])))
  if (any(!is.finite(lam)) || any(abs(lam) >= 1))
    stop("Alguna carga de M1 no es válida para simular (|carga| de 1 o más)")
  list(lam = unname(lam), tau = tau, omega_real = omega_categorico(f))
}

# ω categórico poblacional (Green y Yang, 2009): varianza verdadera y total de
# la suma de las puntuaciones observadas, a partir de la normal bivariada.
cov_obs <- function(ti, tj, r) {
  g <- expand.grid(a = ti, b = tj)
  sum(pbivnorm::pbivnorm(g$a, g$b, rep(r, nrow(g))) - pnorm(g$a) * pnorm(g$b))
}
var_obs <- function(ti) {
  g <- expand.grid(a = ti, b = ti)
  sum(pnorm(pmin(g$a, g$b)) - pnorm(g$a) * pnorm(g$b))
}
omega_poblacional <- function(p) {
  k <- length(p$lam); num <- 0; den <- 0
  for (i in seq_len(k)) for (j in seq_len(k)) {
    vt <- cov_obs(p$tau[[i]], p$tau[[j]], p$lam[i] * p$lam[j])
    num <- num + vt
    den <- den + if (i == j) var_obs(p$tau[[i]]) else vt
  }
  num / den
}

# Datos simulados con la población p (categorías 1, 2, ...)
generar <- function(n, p, its) {
  eta <- rnorm(n)
  x <- vapply(seq_along(its), function(i)
    findInterval(p$lam[i] * eta + sqrt(1 - p$lam[i]^2) * rnorm(n), p$tau[[i]]) + 1L,
    integer(n))
  x <- as.data.frame(x); names(x) <- its; x
}
# Tareas para los núcleos: cada una fija su semilla
tarea_estimacion <- function(semilla, n, p, its) {
  set.seed(semilla); omega_de(generar(n, p, its), its)
}
tarea_bootstrap <- function(semillas, n, p, its, B) {
  set.seed(semillas[1]); d <- generar(n, p, its)   # la misma muestra que en la estimación
  set.seed(semillas[2])
  vapply(seq_len(B), function(b) omega_de(d[sample(n, replace = TRUE), ], its), numeric(1))
}

# Resumen de una combinación de muestra y escala
resumir <- function(objetivo, est, boots) {
  porK <- t(vapply(seq_along(boots), function(k) {
    w <- est[k]; b <- boots[[k]]; b <- b[!is.na(b)]
    if (is.na(w) || length(b) < 20) return(rep(NA_real_, 4))
    q <- unname(quantile(b, c(.025, .975)))
    c(mean(b) - w, sd(b),
      q[1] <= objetivo && objetivo <= q[2],
      2 * w - q[2] <= objetivo && objetivo <= 2 * w - q[1])
  }, numeric(4)))
  ok <- !is.na(est)
  data.frame(media_estimaciones = mean(est[ok]), sesgo = mean(est[ok]) - objetivo,
             dt_estimaciones = sd(est[ok]),
             sesgo_en_dt = (mean(est[ok]) - objetivo) / sd(est[ok]),
             desplazamiento_replicas = mean(porK[, 1], na.rm = TRUE),
             dt_replicas = mean(porK[, 2], na.rm = TRUE),
             cobertura_percentil = mean(porK[, 3], na.rm = TRUE),
             cobertura_basico = mean(porK[, 4], na.rm = TRUE),
             R = sum(ok), K = sum(!is.na(porK[, 3])))
}

## ─────────────────────────────────────────────────────────────────────────────
## SIMULACIÓN
## ─────────────────────────────────────────────────────────────────────────────
combos <- expand.grid(escala = names(ESCALAS), muestra = names(MUESTRAS),
                      stringsAsFactors = FALSE)[, c("muestra", "escala")]
set.seed(SEED)
semillas <- lapply(seq_len(nrow(combos)), function(i)
  list(est = sample.int(.Machine$integer.max, R_SIM),
       boot = sample.int(.Machine$integer.max, K_BOOT),
       grande = sample.int(.Machine$integer.max, 1)))

nucleos <- max(1, parallel::detectCores() - 1)
cat("Núcleos:", nucleos, "| R =", R_SIM, "| K =", K_BOOT, "| B =", B_SIM, "\n")
cl <- parallel::makePSOCKcluster(nucleos)
resultado <- tryCatch({
  parallel::clusterEvalQ(cl, suppressPackageStartupMessages({library(lavaan); library(semTools)}))
  parallel::clusterExport(cl, c("ajustar_1f", "omega_categorico", "omega_de", "generar"),
                          envir = environment())
  filas <- list(); detalle <- list()
  for (i in seq_len(nrow(combos))) {
    m <- combos$muestra[i]; e <- combos$escala[i]
    d <- MUESTRAS[[m]]; its <- ESCALAS[[e]]; n <- nrow(d); s <- semillas[[i]]
    cat(sprintf("\n[%s] %s · %s (n = %d)\n", hora(), m, e, n))
    p <- poblacion(d, its)
    objetivo <- omega_poblacional(p)
    set.seed(s$grande)
    w_grande <- omega_de(generar(N_GRANDE, p, its), its)
    cat(sprintf("   ω real %.3f | ω poblacional %.4f | ω con %d casos simulados %.4f\n",
                p$omega_real, objetivo, N_GRANDE, w_grande))
    est <- unlist(parallel::parLapply(cl, s$est, tarea_estimacion, n = n, p = p, its = its))
    cat(sprintf("   [%s] %d muestras simuladas estimadas\n", hora(), sum(!is.na(est))))
    tareas <- lapply(seq_len(K_BOOT), function(k) c(s$est[k], s$boot[k]))
    boots <- parallel::parLapplyLB(cl, tareas, tarea_bootstrap, n = n, p = p, its = its, B = B_SIM)
    cat(sprintf("   [%s] bootstrap terminado en %d muestras\n", hora(), K_BOOT))
    filas[[i]] <- data.frame(muestra = m, escala = e, n = n, omega_real = p$omega_real,
                             omega_poblacional = objetivo, omega_n_grande = w_grande,
                             resumir(objetivo, est, boots), B = B_SIM)
    detalle[[paste(m, e)]] <- list(poblacion = p, estimaciones = est, replicas = boots)
  }
  list(tabla = do.call(rbind, filas), detalle = detalle)
}, finally = parallel::stopCluster(cl))

## ─────────────────────────────────────────────────────────────────────────────
## RESULTADOS
## ─────────────────────────────────────────────────────────────────────────────
tab <- resultado$tabla
cat("\n================= Valor poblacional y sesgo del estimador =================\n")
print(cbind(tab[c("muestra", "escala", "n")],
            round(tab[c("omega_real", "omega_poblacional", "omega_n_grande",
                        "media_estimaciones", "sesgo", "dt_estimaciones")], 4),
            sesgo_en_dt = round(tab$sesgo_en_dt, 2), R = tab$R), row.names = FALSE)
cat("\nomega_real: ω categórico de los datos reales (debe coincidir con el 03 y el 08).",
    "\nomega_poblacional: valor de la población simulada (cargas y umbrales de M1).",
    "\nomega_n_grande: ω en una muestra simulada de", N_GRANDE, "casos; debe quedar muy cerca del poblacional.",
    "\nsesgo: media de las estimaciones menos el valor poblacional; sesgo_en_dt: en desviaciones",
    "\ntípicas de la distribución muestral del estimador.\n")

cat("\n================= Bootstrap: desplazamiento de las réplicas y cobertura =================\n")
print(cbind(tab[c("muestra", "escala")],
            round(tab[c("sesgo", "desplazamiento_replicas", "dt_estimaciones", "dt_replicas")], 4),
            round(tab[c("cobertura_percentil", "cobertura_basico")], 3),
            K = tab$K, B = tab$B), row.names = FALSE)
cat("\ndesplazamiento_replicas: media de las réplicas menos la estimación de su muestra; si se",
    "\nparece al sesgo, el bootstrap reproduce el sesgo del estimador.",
    "\ndt_replicas: dispersión media de las réplicas; debe parecerse a dt_estimaciones.",
    "\ncobertura: proporción de las K muestras cuyo intervalo del 95 % contiene el valor poblacional.\n")

write.csv(tab, "salidas/08b_simulacion.csv", row.names = FALSE, fileEncoding = "UTF-8")
saveRDS(list(tabla = tab, detalle = resultado$detalle,
             parametros = list(SEED = SEED, R_SIM = R_SIM, K_BOOT = K_BOOT, B_SIM = B_SIM,
                               N_GRANDE = N_GRANDE)),
        "salidas/08b_simulacion.rds")
cat("\nGuardado: salidas/08b_simulacion.csv y salidas/08b_simulacion.rds\n")
cat("Tiempo total:", round(as.numeric(difftime(Sys.time(), inicio, units = "mins")), 1), "minutos\n")
sessionInfo()
