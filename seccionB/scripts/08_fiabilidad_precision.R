###############################################################################
# PSPC-FP · Sección B · Estudios 2 y 3 (T0 y T1, Cohorte 15)
# 08_fiabilidad_precision.R
#
# Fiabilidad y precisión (plan preespecificado, apartado 6), en T0 y en T1,
# con las cinco categorías originales (las de la puntuación que se usará):
#   - Total (31 ítems): ω categórico de Green y Yang (2009) a partir de M1,
#     con IC 95 % por bootstrap (1.000 réplicas, semilla 14500); ω jerárquico
#     y α de Cronbach. MB7 fue inadmisible en T0 y en T1, así que el ω
#     jerárquico procede de la solución de Schmid-Leiman, como en D3.
#   - Curiosidad (4 ítems): ω categórico con IC y α, solo a título
#     descriptivo (D4 concluyó que no tiene entidad propia).
#   - S1 (apartado 7): α y ω categórico sin los cadetes de variabilidad nula.
#   - Precisión condicional: modelo de respuesta graduada unidimensional
#     (mirt); información del test a lo largo del rasgo, intervalo con
#     fiabilidad condicional de .80 o más y porcentaje de cadetes fuera de él.
#
# Intervalo de confianza (desviación registrada el 20 de noviembre de 2026):
# el intervalo principal es el básico, [2ω - q.975, 2ω - q.025], que corrige
# el desplazamiento de las réplicas bootstrap respecto de la estimación. El
# percentil, previsto en el plan, se calcula con las mismas réplicas y se
# conserva para el material suplementario. Las réplicas son las mismas de la
# corrida anterior (misma semilla), y el guion comprueba que el percentil
# coincide con ella.
#
# Entrada: salidas/datos_01.rds y funciones_estructura.R
# Salidas: salidas/08_fiabilidad.csv, salidas/08_precision.csv,
#          salidas/08_replicas.rds y salidas/08_informacion.png
# Tiempo: el bootstrap se reparte entre los núcleos del equipo.
###############################################################################

rm(list = ls())
pkgs <- c("psych", "lavaan", "semTools", "GPArotation", "mirt")
inst <- pkgs[!(pkgs %in% rownames(installed.packages()))]
if (length(inst)) install.packages(inst)
if (packageVersion("semTools") < "0.5.9")
  stop("Actualiza semTools: install.packages(c(\"lavaan\", \"semTools\")) y reinicia R.")
suppressPackageStartupMessages(invisible(lapply(pkgs, library, character.only = TRUE)))
f_fun <- c("funciones_estructura.R", "scripts/funciones_estructura.R")
f_fun <- f_fun[file.exists(f_fun)][1]
if (is.na(f_fun)) stop("No encuentro funciones_estructura.R: ponlo en la carpeta de trabajo o en scripts/.")
source(f_fun, encoding = "UTF-8")
cat("R:", R.version.string, "| lavaan:", as.character(packageVersion("lavaan")),
    "| semTools:", as.character(packageVersion("semTools")),
    "| psych:", as.character(packageVersion("psych")),
    "| mirt:", as.character(packageVersion("mirt")), "\n")

SEED   <- 14500
B_BOOT <- 1000
datos <- readRDS("salidas/datos_01.rds")
ITEMS <- datos$ITEMS; CURIOSIDAD <- datos$CURIOSIDAD

## ─────────────────────────────────────────────────────────────────────────────
## FUNCIONES (las mismas del guion 03)
## ─────────────────────────────────────────────────────────────────────────────
alfa <- function(d, its) psych::alpha(d[, its], check.keys = FALSE, warnings = FALSE)$total$raw_alpha

ajustar_1f <- function(datos, its, rapido = FALSE) {
  d <- datos[, its]
  d[] <- lapply(d, ordered)
  mod <- paste("F =~", paste(its, collapse = " + "))
  if (rapido) {
    lavaan::cfa(mod, data = d, ordered = its, estimator = "WLSMV", std.lv = TRUE,
                missing = "pairwise", se = "none", test = "none")
  } else {
    lavaan::cfa(mod, data = d, ordered = its, estimator = "WLSMV", std.lv = TRUE,
                missing = "pairwise")
  }
}
omega_categorico <- function(fit) as.numeric(unlist(semTools::compRelSEM(fit, ord.scale = TRUE)))[1]

una_replica <- function(idx, datos, its) {
  tryCatch({
    f <- suppressWarnings(ajustar_1f(datos[idx, ], its, rapido = TRUE))
    if (lavaan::lavInspect(f, "converged")) omega_categorico(f) else NA_real_
  }, error = function(e) NA_real_)
}
# Índices de las réplicas generados antes, con la semilla: el resultado es
# idéntico con cualquier número de núcleos.
boot_omega <- function(datos, its, B = B_BOOT) {
  set.seed(SEED)
  indices <- lapply(seq_len(B), function(b) sample(nrow(datos), replace = TRUE))
  nucleos <- max(1, parallel::detectCores() - 1)
  est <- tryCatch({
    cl <- parallel::makePSOCKcluster(nucleos)
    on.exit(parallel::stopCluster(cl), add = TRUE)
    parallel::clusterEvalQ(cl, suppressPackageStartupMessages({library(lavaan); library(semTools)}))
    parallel::clusterExport(cl, c("ajustar_1f", "omega_categorico"), envir = environment())
    unlist(parallel::parLapply(cl, indices, una_replica, datos = datos, its = its))
  }, error = function(e) {
    cat("   sin paralelo (", conditionMessage(e), "); en secuencia\n")
    vapply(indices, una_replica, numeric(1), datos = datos, its = its)
  })
  est                                # réplicas (NA si alguna no convergió)
}
# Intervalos del 95 % con las mismas réplicas. Básico (principal): refleja el
# percentil alrededor de la estimación (Davison y Hinkley, 1997). Percentil:
# el previsto en el plan.
intervalos <- function(w, est) {
  est <- est[!is.na(est)]
  q <- unname(quantile(est, c(.025, .975)))
  c(basico_inf = 2 * w - q[2], basico_sup = 2 * w - q[1],
    percentil_inf = q[1], percentil_sup = q[2],
    desplazamiento = mean(est) - w, pct_mayores = 100 * mean(est > w),
    validas = length(est))
}
SIN_IC <- c(basico_inf = NA, basico_sup = NA, percentil_inf = NA, percentil_sup = NA,
            desplazamiento = NA, pct_mayores = NA, validas = NA)

fiabilidad <- function(d, its, escala, toma, analisis, con_ic) {
  cat("  ", toma, "·", analisis, "·", escala, "(n =", nrow(d), ")\n")
  fit <- ajustar_1f(d, its)
  if (!isTRUE(lavaan::lavInspect(fit, "converged"))) stop("M1 no convergió: ", toma, " ", escala)
  w   <- omega_categorico(fit)
  est <- if (con_ic) boot_omega(d, its) else NULL
  ic  <- if (con_ic) intervalos(w, est) else SIN_IC
  omh <- if (escala == "Total") unname(schmid_leiman(d, its)["omegaH"]) else NA_real_
  list(replicas = est,
       tabla = data.frame(toma = toma, analisis = analisis, escala = escala, k = length(its),
                          n = nrow(d), alfa = alfa(d, its), omega_categorico = w,
                          ic95_basico_inf = ic[["basico_inf"]], ic95_basico_sup = ic[["basico_sup"]],
                          ic95_percentil_inf = ic[["percentil_inf"]],
                          ic95_percentil_sup = ic[["percentil_sup"]],
                          desplazamiento_replicas = ic[["desplazamiento"]],
                          pct_replicas_mayores = ic[["pct_mayores"]],
                          replicas_validas = ic[["validas"]], omega_jerarquico_SL = omh))
}

## ─────────────────────────────────────────────────────────────────────────────
## 1. FIABILIDAD
## ─────────────────────────────────────────────────────────────────────────────
cat("\n================= Fiabilidad (cinco categorías) =================\n")
filas <- list(); replicas <- list()
for (tm in c("T0", "T1")) {
  d  <- if (tm == "T0") datos$t0 else datos$t1
  sv <- sin_variabilidad(d, ITEMS)
  r_tot <- fiabilidad(d, ITEMS, "Total", tm, "Principal", TRUE)
  r_cur <- fiabilidad(d, CURIOSIDAD, "Curiosidad", tm, "Principal", TRUE)
  s_tot <- fiabilidad(d[!sv, ], ITEMS, "Total", tm, "S1 sin variabilidad nula", FALSE)
  s_cur <- fiabilidad(d[!sv, ], CURIOSIDAD, "Curiosidad", tm, "S1 sin variabilidad nula", FALSE)
  filas <- c(filas, list(r_tot$tabla, r_cur$tabla, s_tot$tabla, s_cur$tabla))
  replicas[[paste(tm, "Total")]]      <- r_tot$replicas
  replicas[[paste(tm, "Curiosidad")]] <- r_cur$replicas
}
fia <- do.call(rbind, filas)
cat("\n")
print(cbind(fia[c("toma", "analisis", "escala", "k", "n")],
            round(fia[c("alfa", "omega_categorico", "ic95_basico_inf", "ic95_basico_sup")], 3),
            omegaH_SL = round(fia$omega_jerarquico_SL, 3)), row.names = FALSE)
cat("\nω categórico: fiabilidad de la puntuación observada (Green y Yang, 2009).",
    "\nIntervalo principal: bootstrap básico (desviación del 20 de noviembre de 2026).",
    "\nω jerárquico: Schmid-Leiman con siete factores de grupo (MB7 inadmisible).",
    "\nReferencias del plan: .80 o más para el total; .70 o más para una subescala.\n")

cat("\nIntervalo percentil (previsto en el plan; para el material suplementario) y réplicas:\n")
pri <- fia$analisis == "Principal"
print(cbind(fia[pri, c("toma", "escala")],
            round(fia[pri, c("omega_categorico", "ic95_percentil_inf", "ic95_percentil_sup",
                             "desplazamiento_replicas")], 3),
            pct_replicas_mayores = round(fia$pct_replicas_mayores[pri], 1),
            replicas = fia$replicas_validas[pri]), row.names = FALSE)
cat("desplazamiento_replicas: media de las réplicas menos la estimación.\n",
    "pct_replicas_mayores: porcentaje de réplicas por encima de la estimación.\n")

# Las réplicas son las de la corrida del 20 de noviembre (misma semilla): la
# estimación y el percentil deben coincidir con los de entonces.
anterior <- data.frame(omega = c(.935, .704, .951, .717),
                       inf = c(.928, .654, .947, .650), sup = c(.948, .746, .972, .779))
igual <- function(x, y) abs(round(x, 3) - y) < 1e-8
coinciden <- igual(fia$omega_categorico[pri], anterior$omega) &
  igual(fia$ic95_percentil_inf[pri], anterior$inf) & igual(fia$ic95_percentil_sup[pri], anterior$sup)
cat(if (all(coinciden))
  "\nComprobación: la estimación y el percentil coinciden con la corrida del 20 de noviembre.\n"
  else "\nAVISO: la estimación o el percentil no coinciden con la corrida del 20 de noviembre. Anótalo y avísame.\n")

## ─────────────────────────────────────────────────────────────────────────────
## 2. PRECISIÓN CONDICIONAL (modelo de respuesta graduada, mirt)
## ─────────────────────────────────────────────────────────────────────────────
cat("\n================= Precisión condicional (modelo de respuesta graduada) =================\n")
theta <- seq(-6, 6, by = .01)
precision <- function(d, tm) {
  x <- d[ITEMS]
  # mirt necesita categorías consecutivas: se numeran las observadas en orden
  x[] <- lapply(x, function(v) as.integer(factor(v)))
  m <- mirt::mirt(x, 1, itemtype = "graded", verbose = FALSE)
  info <- as.numeric(mirt::testinfo(m, Theta = matrix(theta)))
  rel  <- info / (info + 1)
  dentro <- which(rel >= .80)
  lim <- if (length(dentro)) theta[range(dentro)] else c(NA_real_, NA_real_)
  contiguo <- length(dentro) == 0 || all(diff(dentro) == 1)
  eap <- as.numeric(mirt::fscores(m, method = "EAP")[, 1])
  list(info = info, rel = rel, eap = eap,
       tabla = data.frame(toma = tm, n = nrow(d), theta_inf = lim[1], theta_sup = lim[2],
                          intervalo_contiguo = contiguo,
                          inferior_en_borde = isTRUE(lim[1] == min(theta)),
                          superior_en_borde = isTRUE(lim[2] == max(theta)),
                          pct_por_debajo = 100 * mean(eap < lim[1]),
                          pct_por_encima = 100 * mean(eap > lim[2]),
                          informacion_maxima = max(info), theta_en_maximo = theta[which.max(info)],
                          fiabilidad_marginal = unname(mirt::marginal_rxx(m))))
}
p0 <- precision(datos$t0, "T0")
p1 <- precision(datos$t1, "T1")
pre <- rbind(p0$tabla, p1$tabla)
print(cbind(pre[c("toma", "n")], round(pre[c("theta_inf", "theta_sup")], 2),
            contiguo = pre$intervalo_contiguo,
            round(pre[c("pct_por_debajo", "pct_por_encima")], 1),
            round(pre[c("informacion_maxima", "theta_en_maximo", "fiabilidad_marginal")], 3)),
      row.names = FALSE)
cat("\nIntervalo del rasgo (θ, media 0 y desviación 1) con fiabilidad condicional de .80 o más",
    "\n(información del test de 4 o más). Porcentajes: cadetes cuya estimación EAP queda fuera.\n")
if (any(pre$inferior_en_borde | pre$superior_en_borde))
  cat("Un límite igual a -6 o 6 significa que la precisión se mantiene hasta el borde de la rejilla.\n")

ok_png <- tryCatch({
  png("salidas/08_informacion.png", width = 2000, height = 900, res = 200)
  op <- par(mfrow = c(1, 2), mar = c(4.5, 4.5, 2, 1))
  plot(theta, p0$rel, type = "l", lwd = 2, ylim = c(0, 1), xlim = c(-5, 5), xlab = expression(theta),
       ylab = "Fiabilidad condicional", main = "Precisión a lo largo del rasgo")
  lines(theta, p1$rel, lwd = 2, lty = 2)
  abline(h = .80, col = "grey50", lty = 3)
  legend("bottomleft", c("T0", "T1"), lty = c(1, 2), lwd = 2, bty = "n")
  h0 <- hist(p0$eap, breaks = seq(-5, 5, by = .25), plot = FALSE)
  h1 <- hist(p1$eap, breaks = seq(-5, 5, by = .25), plot = FALSE)
  plot(h0$mids, h0$density, type = "s", lwd = 2, xlim = c(-5, 5),
       ylim = c(0, max(h0$density, h1$density)), xlab = expression(theta ~ "(EAP)"),
       ylab = "Densidad", main = "Distribución de los cadetes")
  lines(h1$mids, h1$density, type = "s", lwd = 2, lty = 2)
  abline(v = p0$tabla$theta_sup, col = "grey50", lty = 1)
  abline(v = p1$tabla$theta_sup, col = "grey50", lty = 2)
  legend("topleft", c("T0", "T1", "límite superior de\nfiabilidad .80"), lty = c(1, 2, 1),
         lwd = c(2, 2, 1), col = c("black", "black", "grey50"), bty = "n")
  par(op); dev.off(); TRUE
}, error = function(e) { cat("No se pudo crear el gráfico:", conditionMessage(e), "\n"); FALSE })

## ─────────────────────────────────────────────────────────────────────────────
## 3. GUARDAR
## ─────────────────────────────────────────────────────────────────────────────
write.csv(fia, "salidas/08_fiabilidad.csv", row.names = FALSE, fileEncoding = "UTF-8")
write.csv(pre, "salidas/08_precision.csv", row.names = FALSE, fileEncoding = "UTF-8")
saveRDS(replicas, "salidas/08_replicas.rds")
cat("\nGuardado: salidas/08_fiabilidad.csv, salidas/08_precision.csv, salidas/08_replicas.rds",
    if (ok_png) "y salidas/08_informacion.png" else "", "\n")
sessionInfo()
