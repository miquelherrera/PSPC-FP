###############################################################################
# PSPC-FP · Sección B · Estudio 1 (re-piloto, Cohorte 14)
# 03_congelacion_repiloto.R
#
# Corrida de congelación de la versión 2.3 (31 ítems) sobre la base de julio.
#
#   1. Reproduce la depuración canónica de julio, con el mismo código de
#      derivacion_y_contraste_definitivo.R, y comprueba que la muestra
#      analítica es la misma (n = 475).
#   2. Comprueba que se reproducen los valores de fiabilidad de julio
#      (factor general de 24 ítems, Curiosidad y banco de 28 ítems).
#   3. Calcula la fiabilidad del banco aplicado (31 ítems) y de Curiosidad
#      con los estimadores del plan preespecificado (apartado 6), los mismos
#      que en T0 y T1:
#        - ω categórico de Green y Yang (2009): fiabilidad de la puntuación
#          observada, a partir de un modelo de un factor (WLSMV), con IC 95 %
#          por bootstrap (1.000 réplicas, semilla 14500).
#        - α de Cronbach.
#      Se añade el ω ordinal (método de julio), que se refiere a la suma de
#      las respuestas latentes y no es comparable con el ω categórico; sirve
#      solo para enlazar con los valores de julio (Flora, 2020).
#
# Intervalo de confianza (desviación registrada el 20 de noviembre de 2026):
# el intervalo principal es el básico, [2ω - q.975, 2ω - q.025], que corrige
# el desplazamiento de las réplicas bootstrap respecto de la estimación. El
# percentil, previsto en el plan, se calcula con las mismas réplicas y se
# conserva para el material suplementario. Las réplicas son las mismas de la
# corrida anterior (misma semilla), y el guion comprueba que el percentil
# coincide con ella.
#
# Entrada: datos/Consolidado_RepilotoC2_COMPLETO.csv (la base de julio, sin
#          modificar)
# Salidas: salidas/03_congelacion.csv, salidas/03_replicas.rds y
#          salidas/datos_03.rds (muestra analítica con los 31 ítems, para el
#          guion 08b)
#
# Tiempo: el bootstrap del total (31 ítems) es la parte lenta. Se reparte
# entre los núcleos del equipo (todos menos uno); en secuencia tardaría en
# torno a una hora.
###############################################################################

rm(list = ls())
pkgs <- c("psych", "careless", "lavaan", "semTools", "GPArotation")
inst <- pkgs[!(pkgs %in% rownames(installed.packages()))]
if (length(inst)) install.packages(inst)
if (packageVersion("semTools") < "0.5.9")
  stop("semTools ", packageVersion("semTools"), " tiene un fallo en compRelSEM() con ",
       "ítems ordinales (corregido en la 0.5-9). Actualiza con:\n",
       '  install.packages(c("lavaan", "semTools"))\n',
       "y reinicia R antes de volver a ejecutar el guion.")
suppressPackageStartupMessages(invisible(lapply(pkgs, library, character.only = TRUE)))
dir.create("salidas", showWarnings = FALSE)

SEED   <- 14500
B_BOOT <- 1000
cat("R:", R.version.string,
    "| psych:", as.character(packageVersion("psych")),
    "| careless:", as.character(packageVersion("careless")),
    "| lavaan:", as.character(packageVersion("lavaan")),
    "| semTools:", as.character(packageVersion("semTools")), "\n\n")

## ─────────────────────────────────────────────────────────────────────────────
## 1. BASE Y DEPURACIÓN DE JULIO (código idéntico al canónico)
## ─────────────────────────────────────────────────────────────────────────────
dat <- read.csv(file.path("datos", "Consolidado_RepilotoC2_COMPLETO.csv"),
                fileEncoding = "UTF-8-BOM", stringsAsFactors = FALSE, check.names = FALSE)

items_B <- c("BI1","BI2","BI3","BI4","BI5","BI6",
             "BII1","BII2","BII3","BII4","BII5","BII6",
             "BIII1","BIII2","BIII3","BIII4","BIII5","BIII6",
             "BIV1","BIV2","BIV3","BIV4","BIV5","BIV6",
             "BV1","BV2","BV3","BV4","BV5","BV6",
             "BVI1","BVI2","BVI3","BVI4","BVI5","BVI6",
             "BVII1","BVII2","BVII3","BVII4","BVII5","BVII6")

B <- dat[, items_B]
B[] <- lapply(B, function(x) suppressWarnings(as.numeric(x)))
ls_idx  <- careless::longstring(B)
irv_idx <- careless::irv(B)
mah <- rep(NA_real_, nrow(B)); cc <- complete.cases(B)
mah[cc] <- careless::mahad(B[cc, ], flag = FALSE, plot = FALSE)
ctrl <- abs(suppressWarnings(as.numeric(dat$control_atencion)) -
            suppressWarnings(as.numeric(dat$control_esperado)))
dur  <- suppressWarnings(as.numeric(dat$duracion_seg))
flags <- rowSums(cbind(ls_idx >= 20,
                       irv_idx < quantile(irv_idx, .05, na.rm = TRUE),
                       !is.na(mah) & mah > qchisq(.999, ncol(B)),
                       !is.na(ctrl) & ctrl >= 2,
                       !is.na(dur) & dur < quantile(dur, .05, na.rm = TRUE)), na.rm = TRUE)
keep <- flags < 2
Bclean <- B[keep, ]

cat(sprintf("1 · Base: %d casos | excluidos: %d | muestra analítica: %d\n",
            nrow(B), sum(!keep), nrow(Bclean)))
if (nrow(Bclean) != 475)
  stop("La muestra analítica no es la de julio (475). Comprueba que la base sea ",
       "Consolidado_RepilotoC2_COMPLETO.csv sin modificar.")

## ─────────────────────────────────────────────────────────────────────────────
## 2. ÍTEMS DE LA VERSIÓN 2.3
## ─────────────────────────────────────────────────────────────────────────────
ITEMS <- c("BI1","BI2","BI3","BI5","BI6",
           "BII1","BII2","BII3","BII5","BII6",
           "BIII3","BIII5",
           "BIV2","BIV3","BIV4","BIV5","BIV6",
           "BV1","BV2","BV3","BV4","BV5",
           "BVI1","BVI3","BVI4","BVI6",
           "BVII1","BVII3","BVII4","BVII5","BVII6")
CURIOSIDAD <- c("BI1","BI2","BI6","BII3")
ENMIENDA   <- c("BII6","BIII5","BVII6")
GENERAL    <- setdiff(ITEMS, c(CURIOSIDAD, ENMIENDA))
BANCO28    <- c(GENERAL, CURIOSIDAD)
stopifnot(length(ITEMS) == 31, length(GENERAL) == 24, length(BANCO28) == 28)

## ─────────────────────────────────────────────────────────────────────────────
## 3. REPRODUCCIÓN DE LOS VALORES DE JULIO (mismo método que entonces)
## ─────────────────────────────────────────────────────────────────────────────
alfa <- function(its) psych::alpha(Bclean[, its], check.keys = FALSE,
                                   warnings = FALSE)$total$raw_alpha
omega_ordinal <- function(its) tryCatch(suppressMessages(suppressWarnings(
  psych::omega(Bclean[, its], nfactors = 1, plot = FALSE, poly = TRUE)$omega.tot)),
  error = function(e) NA_real_)

julio <- data.frame(escala = c("Factor general (24)", "Curiosidad (4)", "Banco de la derivación (28)"),
                    alfa_julio  = c(.919, .720, .923),
                    omega_julio = c(.960, .806, NA))
conj <- list(GENERAL, CURIOSIDAD, BANCO28)
julio$alfa_ahora  <- sapply(conj, alfa)
julio$omega_ahora <- c(omega_ordinal(GENERAL), omega_ordinal(CURIOSIDAD), NA)

cat("\n2 · Reproducción de los valores de julio:\n")
print(within(julio, { alfa_ahora <- round(alfa_ahora, 3); omega_ahora <- round(omega_ahora, 3) }),
      row.names = FALSE)
if (any(round(julio$alfa_ahora, 3) != julio$alfa_julio))
  stop("El alfa no reproduce los valores de julio: la base o la depuración no son las mismas.")
dif_omega <- abs(round(julio$omega_ahora, 3) - julio$omega_julio)
if (any(dif_omega > .001, na.rm = TRUE)) {
  cat("AVISO: el ω ordinal difiere de julio en más de .001. El alfa coincide, así que la\n",
      "base es la misma; la diferencia procede de la versión de psych. Anótalo.\n")
} else cat("Los valores de julio se reproducen.\n")

## ─────────────────────────────────────────────────────────────────────────────
## 4. CONGELACIÓN: FIABILIDAD DEL BANCO APLICADO Y DE CURIOSIDAD
## ─────────────────────────────────────────────────────────────────────────────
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
omega_categorico <- function(fit) {
  as.numeric(unlist(semTools::compRelSEM(fit, ord.scale = TRUE)))[1]
}
# Bootstrap reproducible y en paralelo: los índices de todas las réplicas se
# generan antes, con la semilla, y después se reparten entre los núcleos.
# El resultado es idéntico con cualquier número de núcleos.
una_replica <- function(idx, datos, its) {
  tryCatch({
    f <- suppressWarnings(ajustar_1f(datos[idx, ], its, rapido = TRUE))
    if (lavaan::lavInspect(f, "converged")) omega_categorico(f) else NA_real_
  }, error = function(e) NA_real_)
}
boot_omega <- function(its, B = B_BOOT) {
  set.seed(SEED)                     # misma semilla para cada escala
  indices <- lapply(seq_len(B), function(b) sample(nrow(Bclean), replace = TRUE))
  nucleos <- max(1, parallel::detectCores() - 1)
  est <- tryCatch({
    cl <- parallel::makePSOCKcluster(nucleos)
    on.exit(parallel::stopCluster(cl), add = TRUE)
    parallel::clusterEvalQ(cl, suppressPackageStartupMessages({library(lavaan); library(semTools)}))
    parallel::clusterExport(cl, c("ajustar_1f", "omega_categorico"), envir = environment())
    cat("   en", nucleos, "núcleos\n")
    unlist(parallel::parLapply(cl, indices, una_replica, datos = Bclean, its = its))
  }, error = function(e) {
    cat("   sin paralelo (", conditionMessage(e), "); en secuencia\n")
    vapply(indices, una_replica, numeric(1), datos = Bclean, its = its)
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

congelar <- function(its, nombre) {
  cat("\n3 ·", nombre, "\n")
  fit <- ajustar_1f(Bclean, its)
  conv <- lavaan::lavInspect(fit, "converged")
  adm  <- tryCatch(lavaan::lavInspect(fit, "post.check"), error = function(e) FALSE)
  cat("   Modelo de un factor: convergió =", conv, "| solución admisible =", adm, "\n")
  if (!conv) stop("El modelo de un factor no convergió para ", nombre)
  w <- omega_categorico(fit)
  cat("   Bootstrap del ω categórico (", B_BOOT, " réplicas)...\n", sep = "")
  est <- boot_omega(its)
  ic <- intervalos(w, est)
  list(replicas = est,
       tabla = data.frame(escala = nombre, k = length(its), n = nrow(Bclean),
                          alfa = alfa(its), omega_categorico = w,
                          ic95_basico_inf = ic[["basico_inf"]], ic95_basico_sup = ic[["basico_sup"]],
                          ic95_percentil_inf = ic[["percentil_inf"]],
                          ic95_percentil_sup = ic[["percentil_sup"]],
                          desplazamiento_replicas = ic[["desplazamiento"]],
                          pct_replicas_mayores = ic[["pct_mayores"]],
                          replicas_validas = ic[["validas"]],
                          omega_ordinal_julio = omega_ordinal(its)))
}

c_total <- congelar(ITEMS, "Total v2.3 (31 ítems)")
c_curio <- congelar(CURIOSIDAD, "Curiosidad (4 ítems)")
res <- rbind(c_total$tabla, c_curio$tabla)
replicas <- list(Total = c_total$replicas, Curiosidad = c_curio$replicas)

cat("\n================= Congelación de la versión 2.3 (re-piloto, n = ",
    nrow(Bclean), ") =================\n", sep = "")
print(cbind(res[c("escala", "k", "n")],
            round(res[c("alfa", "omega_categorico", "ic95_basico_inf", "ic95_basico_sup",
                        "omega_ordinal_julio")], 3)), row.names = FALSE)
cat("\nω categórico: fiabilidad de la puntuación observada (Green y Yang, 2009); es el\n",
    "estimador del plan para los tres estudios. ω ordinal: método de julio, solo para enlazar.\n",
    "Intervalo principal: bootstrap básico (desviación del 20 de noviembre de 2026).\n")

cat("\nIntervalo percentil (previsto en el plan; para el material suplementario) y réplicas:\n")
print(cbind(res["escala"],
            round(res[c("omega_categorico", "ic95_percentil_inf", "ic95_percentil_sup",
                        "desplazamiento_replicas")], 3),
            pct_replicas_mayores = round(res$pct_replicas_mayores, 1),
            replicas = res$replicas_validas), row.names = FALSE)
cat("desplazamiento_replicas: media de las réplicas menos la estimación.\n",
    "pct_replicas_mayores: porcentaje de réplicas por encima de la estimación.\n")

# Las réplicas son las de la corrida del 20 de noviembre (misma semilla): la
# estimación y el percentil deben coincidir con los de entonces.
anterior <- data.frame(omega = c(.938, .750), inf = c(.931, .707), sup = c(.952, .792))
igual <- function(x, y) abs(round(x, 3) - y) < 1e-8
coinciden <- igual(res$omega_categorico, anterior$omega) &
  igual(res$ic95_percentil_inf, anterior$inf) & igual(res$ic95_percentil_sup, anterior$sup)
cat(if (all(coinciden))
  "\nComprobación: la estimación y el percentil coinciden con la corrida del 20 de noviembre.\n"
  else "\nAVISO: la estimación o el percentil no coinciden con la corrida del 20 de noviembre. Anótalo y avísame.\n")

write.csv(res, "salidas/03_congelacion.csv", row.names = FALSE, fileEncoding = "UTF-8")
saveRDS(replicas, "salidas/03_replicas.rds")
saveRDS(list(datos = Bclean[, ITEMS], ITEMS = ITEMS, CURIOSIDAD = CURIOSIDAD),
        "salidas/datos_03.rds")
cat("\nGuardado: salidas/03_congelacion.csv, salidas/03_replicas.rds y salidas/datos_03.rds\n")
sessionInfo()
