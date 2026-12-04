###############################################################################
# PSPC-FP · Sección A · T1 (Cohorte 15)
# 15_sensibilidad_A_T1.R
#
# Análisis de sensibilidad, NO preespecificado (4 de diciembre de 2026).
# El guion 14 mostró que los aspirantes excluidos de la Sección C por la regla
# R7 (indicios de texto no escrito en el formulario) no diferían de los
# incluidos en la Sección A de T0, pero en T1 puntuaron más alto en la Sección A
# y escribieron más deprisa. Este guion repite los análisis de la Sección A en
# T1 sin esos aspirantes, con los mismos modelos, reglas y funciones del guion
# 11 (anexo 3), para ver si cambian las decisiones:
#   1. Descriptivos de la puntuación total.
#   2. Estructura interna (MA1, MA6, MAB6; reglas DA1 y DA2).
#   3. Fiabilidad (ω de MA1 con bootstrap básico, 1.000 réplicas, semilla 14500; α).
#   4. Acuerdo del modelo con el codificador en la muestra codificada a mano de
#      T1 (QWK y DME sobre las celdas, como en comparar_anidado.py).
# No cambia ningún resultado anterior.
#
# Entrada: datos/t0_ y t1_calificado_anidado.csv, t0_ y t1_calificacion_ai2.csv,
#          datos/oof_anidado.csv, <CARPETA_C>/resultados/C_excluidos.csv y, si
#          existe, salidas/11_decisiones_A.csv
# Salidas: salidas/15_descriptivos_A_T1.csv, 15_ajuste_A_T1.csv,
#          15_decisiones_A_T1.csv, 15_fiabilidad_A_T1.csv, 15_acuerdo_A_T1.csv y
#          15_schmid_leiman_A.csv
# Se ejecuta en el proyecto de R de la Sección B. Tarda unos minutos (bootstrap).
###############################################################################

rm(list = ls())
CARPETA_PIPELINE <- "C:/ProyectosDL/PSPC_pipeline"
CARPETA_C <- "../PSPC_SeccionC"   # carpeta del proyecto de R de la Sección C

pkgs <- c("lavaan", "psych", "GPArotation")
inst <- pkgs[!(pkgs %in% rownames(installed.packages()))]
if (length(inst)) install.packages(inst)
suppressPackageStartupMessages(invisible(lapply(pkgs, library, character.only = TRUE)))
dir.create("salidas", showWarnings = FALSE)
cat("R:", R.version.string, "| lavaan:", as.character(packageVersion("lavaan")),
    "| psych:", as.character(packageVersion("psych")), "\n")

SEED   <- 14500
B_BOOT <- 1000
DIMS <- c("claridad", "evidencia", "supuestos", "alternativas", "razonamiento", "metacognicion")
HABILIDADES <- c(I = "Interpretación", II = "Análisis", III = "Evaluación",
                 IV = "Inferencia", V = "Explicación", VI = "Autorregulación")
ITEMS_ID <- paste0("A-", rep(names(HABILIDADES), each = 3), ".", rep(1:3, 6))   # A-I.1 ... A-VI.3
ITEMS    <- gsub("[^A-Za-z0-9]", "", ITEMS_ID)                                  # AI1 ... AVI3
BLOQUE   <- setNames(rep(names(HABILIDADES), each = 3), ITEMS)

## ─────────────────────────────────────────────────────────────────────────────
## 0. ARCHIVOS (los apartados 0 a 2 y las funciones de fiabilidad son los del guion 11)
## ─────────────────────────────────────────────────────────────────────────────
NECESARIOS <- c("t0_calificado_anidado.csv", "t0_calificacion_ai2.csv",
                "t1_calificado_anidado.csv", "t1_calificacion_ai2.csv", "oof_anidado.csv")
dir.create("datos", showWarnings = FALSE)
for (f in NECESARIOS) {
  destino <- file.path("datos", f)
  if (file.exists(destino)) next
  origen <- file.path(CARPETA_PIPELINE, c(f, file.path("modelos_anidado", f)))
  origen <- origen[file.exists(origen)][1]
  if (is.na(origen)) stop("No encuentro ", f, " en datos/ ni en ", CARPETA_PIPELINE,
                          ": copia el archivo en la carpeta datos/.")
  file.copy(origen, destino)
  cat("Copiado a datos/:", origen, "\n")
}
leer_csv <- function(f) read.csv(file.path("datos", f), fileEncoding = "UTF-8-BOM",
                                 stringsAsFactors = FALSE, check.names = FALSE,
                                 na.strings = c("", "NA", "NaN"))
es_verdad <- function(x) toupper(trimws(as.character(x))) == "TRUE"

## ─────────────────────────────────────────────────────────────────────────────
## 1. PUNTUACIONES POR ÍTEM (igual que el guion 09)
## ─────────────────────────────────────────────────────────────────────────────
leer_A <- function(toma) {
  pre <- tolower(toma)
  abiertos <- leer_csv(paste0(pre, "_calificado_anidado.csv"))
  ai2      <- leer_csv(paste0(pre, "_calificacion_ai2.csv"))
  abiertos$en_blanco <- es_verdad(abiertos$en_blanco)
  ai2$respondido     <- es_verdad(ai2$respondido)
  notas <- sapply(DIMS, function(dm) suppressWarnings(as.numeric(abiertos[[paste0("pred_", dm)]])))
  stopifnot(length(unique(abiertos$item_id)) == 17,
            !anyDuplicated(abiertos[c("codigo", "item_id")]),
            !anyDuplicated(ai2$codigo),
            setequal(abiertos$codigo, ai2$codigo),
            all(rowSums(!is.na(notas[abiertos$en_blanco, , drop = FALSE])) == 0),
            all(rowSums(!is.na(notas[!abiertos$en_blanco, , drop = FALSE])) > 0),
            all(notas[!is.na(notas)] %in% 0:3))
  celdas <- do.call(rbind, lapply(DIMS, function(dm) {
    v <- notas[, dm]
    data.frame(codigo = abiertos$codigo, item = abiertos$item_id, nota = v)[!is.na(v), ]
  }))
  nota_ai2 <- suppressWarnings(as.numeric(ai2$razonamiento))
  stopifnot(all(!is.na(nota_ai2[ai2$respondido])), all(nota_ai2[ai2$respondido] %in% 0:3))
  celdas <- rbind(celdas, data.frame(codigo = ai2$codigo, item = "A-I.2",
                                     nota = nota_ai2)[ai2$respondido, ])
  A <- data.frame(codigo = sort(unique(ai2$codigo)), stringsAsFactors = FALSE)
  abiertos_resp <- tapply(!abiertos$en_blanco, abiertos$codigo, sum)
  A$items_respondidos <- as.integer(abiertos_resp[A$codigo] +
                                      ai2$respondido[match(A$codigo, ai2$codigo)])
  A$valida   <- A$items_respondidos >= 15
  A$completa <- A$items_respondidos == 18
  item <- tapply(celdas$nota, list(celdas$codigo, celdas$item), mean)
  stopifnot(setequal(colnames(item), ITEMS_ID))
  X <- as.data.frame(item[A$codigo[A$valida], ITEMS_ID, drop = FALSE])
  names(X) <- ITEMS
  stopifnot(rowSums(!is.na(X)) == A$items_respondidos[A$valida])
  cat(sprintf("%s: %d aspirantes | pruebas válidas: %d | completas: %d\n",
              toma, nrow(A), sum(A$valida), sum(A$completa)))
  list(X = X, completa = A$completa[A$valida],
       n = c(total = nrow(A), validas = sum(A$valida), completas = sum(A$completa)))
}
cat("\n================= Sección A: pruebas =================\n")
D <- list(T0 = leer_A("T0"), T1 = leer_A("T1"))
ESPERADO <- list(T0 = c(702, 661, 430), T1 = c(329, 318, 238))
for (tm in names(D)) if (!all(D[[tm]]$n == ESPERADO[[tm]]))
  cat("AVISO:", tm, "no coincide con las cifras del manuscrito (",
      paste(ESPERADO[[tm]], collapse = ", "), "). Anótalo y avísame antes de usar los resultados.\n")

## ─────────────────────────────────────────────────────────────────────────────
## 2. MODELOS Y FIABILIDAD (funciones del guion 11)
## ─────────────────────────────────────────────────────────────────────────────
sintaxis_A <- function(items) {
  lin <- function(f, its) paste0(f, " =~ ", paste(its, collapse = " + "))
  bl <- split(items, factor(BLOQUE[items], levels = names(HABILIDADES)))
  especificos <- vapply(names(bl), function(b) {
    its <- bl[[b]]
    if (length(its) == 2) paste0("S_", b, " =~ c", b, "*", its[1], " + c", b, "*", its[2])
    else lin(paste0("S_", b), its)
  }, character(1))
  list(MA1  = lin("G", items),
       MA6  = paste(vapply(names(bl), function(b) lin(paste0("F_", b), bl[[b]]), character(1)),
                    collapse = "\n"),
       MAB6 = paste(c(lin("G", items), especificos), collapse = "\n"))
}
ajustar <- function(mod, d, ortogonal = FALSE) {
  avisos <- character(0)
  fit <- tryCatch(withCallingHandlers(
    lavaan::cfa(mod, data = d, estimator = "MLR", missing = "fiml", std.lv = TRUE,
                orthogonal = ortogonal),
    warning = function(w) {
      avisos <<- c(avisos, gsub("\\s+", " ", conditionMessage(w)))
      invokeRestart("muffleWarning")
    }), error = function(e) e)
  list(fit = fit, avisos = unique(avisos))
}
estado <- function(a) {
  f <- a$fit
  if (inherits(f, "error"))
    return(list(convergio = FALSE, admisible = FALSE, rmax = NA_real_,
                nota = paste("error:", conditionMessage(f))))
  if (!isTRUE(lavaan::lavInspect(f, "converged")))
    return(list(convergio = FALSE, admisible = FALSE, rmax = NA_real_, nota = "no convergió"))
  pc  <- isTRUE(tryCatch(suppressWarnings(lavaan::lavInspect(f, "post.check")),
                         error = function(e) FALSE))
  th  <- diag(lavaan::lavInspect(f, "est")$theta)
  th_ok <- all(is.finite(th)) && all(th > 0)
  psi <- suppressWarnings(lavaan::lavInspect(f, "cor.lv"))
  correlacionados <- any(abs(psi[upper.tri(psi)]) > 1e-8)
  if (ncol(psi) > 1 && correlacionados) {
    rmax <- suppressWarnings(max(abs(psi[upper.tri(psi)])))
    r_ok <- is.finite(rmax) && rmax < 1
  } else { rmax <- NA_real_; r_ok <- TRUE }
  nota <- c(if (!pc) "post.check fallido", if (!th_ok) "varianza residual negativa o no calculable",
            if (!r_ok) "correlación entre factores de 1 o más", a$avisos)
  list(convergio = TRUE, admisible = pc && th_ok && r_ok, rmax = rmax,
       nota = paste(nota, collapse = " | "))
}
MEDIDAS <- c("chisq.scaled", "df.scaled", "cfi.robust", "tli.robust", "rmsea.robust",
             "rmsea.ci.lower.robust", "rmsea.ci.upper.robust", "srmr", "cfi.scaled", "rmsea.scaled")
tabla_ajuste <- function(ajustes, toma, analisis, n) {
  do.call(rbind, lapply(names(ajustes), function(m) {
    e <- estado(ajustes[[m]])
    v <- setNames(rep(NA_real_, length(MEDIDAS)), MEDIDAS)
    if (e$convergio) {
      fm <- suppressWarnings(lavaan::fitMeasures(ajustes[[m]]$fit))
      comunes <- intersect(MEDIDAS, names(fm)); v[comunes] <- fm[comunes]
    }
    data.frame(toma = toma, analisis = analisis, n = n, modelo = m, t(v),
               convergio = e$convergio, admisible = e$admisible, r_max_factores = e$rmax,
               nota = e$nota, row.names = NULL)
  }))
}
# Índices bifactoriales con las cargas estandarizadas de MAB6
indices_bifactor <- function(fit) {
  s <- lavaan::standardizedSolution(fit)
  L <- s[s$op == "=~", ]
  g <- L[L$lhs == "G", ]; e <- L[L$lhs != "G", ]
  th <- s$est.std[s$op == "~~" & s$lhs == s$rhs & s$lhs %in% g$rhs]
  num <- sum(g$est.std)^2
  c(ECV = sum(g$est.std^2) / (sum(g$est.std^2) + sum(e$est.std^2)),
    omegaH = num / (num + sum(tapply(e$est.std, e$lhs, function(x) sum(x)^2)) + sum(th)))
}
schmid_leiman <- function(d, k = 6) {
  om <- NULL
  invisible(capture.output(om <- suppressMessages(suppressWarnings(
    psych::omega(d, nfactors = k, plot = FALSE)))))
  c(ECV = unname(om$ECV), omegaH = unname(om$omega_h))
}

analizar <- function(d, toma, analisis) {
  items <- names(d)
  cat("\n---", toma, "·", analisis, "(n =", nrow(d), "; ítems =", length(items), ") ---\n")
  mods <- sintaxis_A(items)
  ajustes <- lapply(names(mods), function(m) {
    cat("   ajustando", m, "\n"); ajustar(mods[[m]], d, ortogonal = m == "MAB6")
  })
  names(ajustes) <- names(mods)
  tab <- tabla_ajuste(ajustes, toma, analisis, nrow(d))
  g <- function(m, col) tab[[col]][tab$modelo == m]
  adm <- function(m) isTRUE(g(m, "admisible"))
  # El CFI robusto decide; si lavaan no lo calcula, se usa el escalado y se anota
  col_cfi <- if (all(is.finite(c(g("MA1", "cfi.robust"), g("MA6", "cfi.robust"))))) "cfi.robust" else "cfi.scaled"
  dcfi <- g("MA6", col_cfi) - g("MA1", col_cfi)
  r6 <- g("MA6", "r_max_factores")
  da1 <- adm("MA1") && adm("MA6") && isTRUE(dcfi >= .010) && isTRUE(r6 < .85)
  if (adm("MAB6")) { ib <- indices_bifactor(ajustes$MAB6$fit); fuente <- "MAB6" }
  else { ib <- schmid_leiman(d); fuente <- "Schmid-Leiman (MAB6 inadmisible)" }
  da2 <- isTRUE(ib[["ECV"]] >= .60) && isTRUE(ib[["omegaH"]] >= .70)
  dec <- data.frame(
    toma = toma, analisis = analisis, regla = c("DA1", "DA2"),
    criterio = c("MA6 admisible, dCFI >= .010 frente a MA1 y r < .85", "ECV >= .60 y ω jerárquico >= .70"),
    valor = c(sprintf("admisible = %s; dCFI (%s) = %.3f; r máxima = %.3f", adm("MA6"), col_cfi, dcfi, r6),
              sprintf("%s: ECV = %.3f; ωH = %.3f", fuente, ib[["ECV"]], ib[["omegaH"]])),
    resultado = c(if (da1) "Las seis habilidades se distinguen" else "Las seis habilidades no se distinguen",
                  if (da2) "Total esencialmente unidimensional" else "No se acepta la unidimensionalidad esencial"))
  list(ajustes = ajustes, tabla = tab, decision = dec)
}

omega_1f <- function(fit) {
  e <- lavaan::lavInspect(fit, "est"); l <- sum(e$lambda)
  l^2 / (l^2 + sum(diag(e$theta)))
}
una_replica <- function(idx, d, mod) tryCatch({
  f <- suppressWarnings(lavaan::cfa(mod, data = d[idx, ], estimator = "ML", missing = "fiml",
                                    std.lv = TRUE, se = "none", test = "none"))
  if (lavaan::lavInspect(f, "converged")) omega_1f(f) else NA_real_
}, error = function(e) NA_real_)
boot_omega <- function(d, mod, B = B_BOOT) {
  set.seed(SEED)
  indices <- lapply(seq_len(B), function(b) sample(nrow(d), replace = TRUE))
  nucleos <- max(1, parallel::detectCores() - 1)
  tryCatch({
    cl <- parallel::makePSOCKcluster(nucleos)
    on.exit(parallel::stopCluster(cl), add = TRUE)
    parallel::clusterEvalQ(cl, suppressPackageStartupMessages(library(lavaan)))
    parallel::clusterExport(cl, "omega_1f", envir = environment())
    unlist(parallel::parLapply(cl, indices, una_replica, d = d, mod = mod))
  }, error = function(e) {
    cat("   sin paralelo (", conditionMessage(e), "); en secuencia\n")
    vapply(indices, una_replica, numeric(1), d = d, mod = mod)
  })
}
alfa <- function(x) {
  a <- NULL
  invisible(capture.output(a <- suppressMessages(suppressWarnings(
    psych::alpha(as.data.frame(x), check.keys = FALSE, warnings = FALSE)$total$raw_alpha))))
  a
}

## ─────────────────────────────────────────────────────────────────────────────
## A. ASPIRANTES EXCLUIDOS DE LA SECCIÓN C POR R7
## ─────────────────────────────────────────────────────────────────────────────
ruta_ex <- file.path(CARPETA_C, "resultados", "C_excluidos.csv")
if (!file.exists(ruta_ex)) stop("Falta ", ruta_ex)
ex <- read.csv(ruta_ex, fileEncoding = "UTF-8-BOM", stringsAsFactors = FALSE, check.names = FALSE)
r7 <- unique(toupper(trimws(ex$codigo[substr(ex$motivo, 1, 2) == "R7"])))
X1 <- D$T1$X
fuera <- rownames(X1) %in% r7
cat("\n================= Sensibilidad: Sección A en T1 sin los excluidos de C (R7) =================\n")
cat("Excluidos de C por R7:", length(r7), "| con prueba válida de A en T1:", sum(fuera),
    "| quedan:", sum(!fuera), "de", nrow(X1), "\n")
if (length(r7) != 114 || sum(fuera) != 102)
  cat("AVISO: se esperaban 114 excluidos por R7 y 102 con prueba válida de A en T1. Avísame.\n")

## ─────────────────────────────────────────────────────────────────────────────
## B. DESCRIPTIVOS DE LA PUNTUACIÓN TOTAL (media por celda)
## ─────────────────────────────────────────────────────────────────────────────
total_A <- function(toma) {
  pre <- tolower(toma)
  abiertos <- leer_csv(paste0(pre, "_calificado_anidado.csv"))
  ai2      <- leer_csv(paste0(pre, "_calificacion_ai2.csv"))
  abiertos$en_blanco <- es_verdad(abiertos$en_blanco)
  ai2$respondido     <- es_verdad(ai2$respondido)
  notas <- sapply(DIMS, function(dm) suppressWarnings(as.numeric(abiertos[[paste0("pred_", dm)]])))
  stopifnot(length(unique(abiertos$item_id)) == 17, !anyDuplicated(abiertos[c("codigo", "item_id")]),
            !anyDuplicated(ai2$codigo), setequal(abiertos$codigo, ai2$codigo),
            all(notas[!is.na(notas)] %in% 0:3))
  celdas <- do.call(rbind, lapply(DIMS, function(dm) {
    v <- notas[, dm]
    data.frame(codigo = abiertos$codigo, nota = v, stringsAsFactors = FALSE)[!is.na(v), ]
  }))
  nota_ai2 <- suppressWarnings(as.numeric(ai2$razonamiento))
  stopifnot(all(nota_ai2[ai2$respondido] %in% 0:3))
  celdas <- rbind(celdas, data.frame(codigo = ai2$codigo, nota = nota_ai2,
                                     stringsAsFactors = FALSE)[ai2$respondido, ])
  codigos <- sort(unique(ai2$codigo))
  respondidos <- as.integer(tapply(!abiertos$en_blanco, abiertos$codigo, sum)[codigos] +
                              ai2$respondido[match(codigos, ai2$codigo)])
  validos <- codigos[respondidos >= 15]
  media <- tapply(celdas$nota, celdas$codigo, mean)[validos]
  stopifnot(!anyNA(media))
  media
}
tot <- total_A("T1")
stopifnot(setequal(names(tot), rownames(X1)))
fila_d <- function(nombre, x) data.frame(grupo = nombre, n = length(x), media = mean(x), dt = sd(x),
                                          minimo = min(x), maximo = max(x))
descriptivos <- rbind(fila_d("T1, todas las pruebas válidas", tot),
                      fila_d("T1, sin los excluidos de C (R7)", tot[!(names(tot) %in% r7)]),
                      fila_d("T1, solo los excluidos de C (R7)", tot[names(tot) %in% r7]))
cat("\n--- Puntuación total (0 a 3) ---\n")
imp <- descriptivos; imp[3:6] <- round(imp[3:6], 3); print(imp, row.names = FALSE)

## ─────────────────────────────────────────────────────────────────────────────
## C. ESTRUCTURA INTERNA (mismos modelos y reglas del guion 11)
## ─────────────────────────────────────────────────────────────────────────────
Xs <- X1[!fuera, ]
r <- analizar(Xs, "T1", "Sin excluidos de C (R7)")
ajuste <- r$tabla; decisiones <- r$decision
cat("\n--- Ajuste (MLR, índices robustos) ---\n")
print(cbind(ajuste[c("n", "modelo")],
            round(ajuste[c("chisq.scaled", "df.scaled", "cfi.robust", "tli.robust", "rmsea.robust", "srmr",
                           "r_max_factores")], 3), ajuste[c("convergio", "admisible")]), row.names = FALSE)
notas <- ajuste[nzchar(ajuste$nota), c("modelo", "nota")]
if (nrow(notas)) for (i in seq_len(nrow(notas))) cat("   nota ·", notas$modelo[i], ":", notas$nota[i], "\n")
cat("\n--- Decisiones ---\n")
for (i in seq_len(nrow(decisiones)))
  cat(sprintf("%s: %s\n      %s\n", decisiones$regla[i], decisiones$resultado[i], decisiones$valor[i]))
if (file.exists("salidas/11_decisiones_A.csv")) {
  d11 <- read.csv("salidas/11_decisiones_A.csv", fileEncoding = "UTF-8", stringsAsFactors = FALSE)
  d11 <- d11[d11$toma == "T1" & d11$analisis == "Principal", ]
  cat("\n--- Comparación con el análisis principal de T1 (guion 11) ---\n")
  for (rg in c("DA1", "DA2")) {
    p <- d11$resultado[d11$regla == rg]; s <- decisiones$resultado[decisiones$regla == rg]
    cat(sprintf("%s: %s\n      Principal: %s (%s)\n      Sin excluidos de C: %s\n", rg,
                if (identical(p, s)) "no cambia" else "CAMBIA", p, d11$valor[d11$regla == rg], s))
  }
} else cat("\nNo encuentro salidas/11_decisiones_A.csv: compara a mano con la salida del guion 11.\n")
# Informativo: la regla DA2 usa el modelo bifactorial si es admisible y, si no, la solución de
# Schmid-Leiman. Para comparar con el mismo método, se calcula Schmid-Leiman en las tres muestras.
sl <- rbind(data.frame(muestra = "T0, todas las pruebas válidas", n = nrow(D$T0$X), t(schmid_leiman(D$T0$X))),
            data.frame(muestra = "T1, todas las pruebas válidas", n = nrow(X1), t(schmid_leiman(X1))),
            data.frame(muestra = "T1, sin los excluidos de C (R7)", n = nrow(Xs), t(schmid_leiman(Xs))))
cat("\n--- Informativo: ECV y ω jerárquico con Schmid-Leiman en las tres muestras ---\n")
imp <- sl; imp[3:4] <- round(imp[3:4], 3); print(imp, row.names = FALSE)
s1 <- lavaan::standardizedSolution(r$ajustes$MA1$fit); s1 <- s1[s1$op == "=~", ]
cat("\nCargas estandarizadas en MA1: de", round(min(s1$est.std), 3), "a", round(max(s1$est.std), 3),
    "| menores que .40:", paste(ITEMS_ID[match(s1$rhs[s1$est.std < .40], ITEMS)], collapse = ", "), "\n")

## ─────────────────────────────────────────────────────────────────────────────
## D. FIABILIDAD
## ─────────────────────────────────────────────────────────────────────────────
w <- omega_1f(r$ajustes$MA1$fit)
cat("\n--- Fiabilidad: bootstrap del ω (", B_BOOT, " réplicas), ", format(Sys.time(), "%H:%M:%S"), "...\n", sep = "")
est <- boot_omega(Xs, sintaxis_A(ITEMS)$MA1); est <- est[!is.na(est)]
q <- unname(quantile(est, c(.025, .975)))
fia <- data.frame(analisis = "T1, sin los excluidos de C (R7)", k = 18, n = nrow(Xs), alfa = alfa(Xs), omega = w,
                  ic95_basico_inf = 2 * w - q[2], ic95_basico_sup = 2 * w - q[1], replicas_validas = length(est))
print(cbind(fia[1:3], round(fia[4:7], 3), replicas = fia$replicas_validas), row.names = FALSE)

## ─────────────────────────────────────────────────────────────────────────────
## E. ACUERDO DEL MODELO CON EL CODIFICADOR EN LA MUESTRA DE T1
## ─────────────────────────────────────────────────────────────────────────────
qwk <- function(a, b, k = 4) {
  o <- table(factor(a, levels = 0:(k - 1)), factor(b, levels = 0:(k - 1)))
  p <- outer(0:(k - 1), 0:(k - 1), function(i, j) (i - j)^2) / (k - 1)^2
  e <- outer(rowSums(o), colSums(o)) / sum(o)
  if (sum(p * e) == 0) return(NA_real_)
  1 - sum(p * o) / sum(p * e)
}
dme <- function(h, m) (mean(m) - mean(h)) / sqrt((var(h) + var(m)) / 2)
oof <- leer_csv("oof_anidado.csv")
o1 <- oof[oof$origen == "T1", ]
o1$codigo <- toupper(trimws(o1$codigo))
fila_a <- function(nombre, d) {
  if (!nrow(d)) return(NULL)
  data.frame(grupo = nombre, aspirantes = length(unique(d$codigo)), celdas = nrow(d),
             media_codificador = mean(d$real), media_modelo = mean(d$pred),
             QWK = qwk(d$real, d$pred), DME = dme(d$real, d$pred))
}
acuerdo <- rbind(fila_a("Muestra de T1 completa", o1),
                 fila_a("Sin los excluidos de C (R7)", o1[!(o1$codigo %in% r7), ]),
                 fila_a("Solo los excluidos de C (R7)", o1[o1$codigo %in% r7, ]))
cat("\n--- Acuerdo del modelo con el codificador en la muestra codificada a mano de T1 ---\n")
imp <- acuerdo; imp[4:7] <- round(imp[4:7], 3); print(imp, row.names = FALSE)
cat("DME: media del modelo menos media del codificador, en desviaciones típicas (celdas).\n")

## ─────────────────────────────────────────────────────────────────────────────
## F. GUARDAR
## ─────────────────────────────────────────────────────────────────────────────
g <- function(x, f) write.csv(x, file.path("salidas", f), row.names = FALSE, fileEncoding = "UTF-8")
g(descriptivos, "15_descriptivos_A_T1.csv"); g(ajuste, "15_ajuste_A_T1.csv"); g(decisiones, "15_decisiones_A_T1.csv")
g(fia, "15_fiabilidad_A_T1.csv"); g(acuerdo, "15_acuerdo_A_T1.csv"); g(sl, "15_schmid_leiman_A.csv")
cat("\nGuardado en salidas/: 15_descriptivos_A_T1.csv, 15_ajuste_A_T1.csv, 15_decisiones_A_T1.csv,",
    "15_fiabilidad_A_T1.csv, 15_acuerdo_A_T1.csv y 15_schmid_leiman_A.csv\n")
