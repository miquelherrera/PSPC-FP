###############################################################################
# PSPC-FP · Sección B · Funciones comunes de los guiones 04 (T0) y 06 (T1)
#
# Modelos de una sola muestra y reglas de decisión D1 a D7 del plan
# preespecificado (versión 1.0, aprobada el 20 de noviembre de 2026).
# No se ejecuta solo: lo cargan 04_estructura_T0.R y 06_replica_T1.R.
###############################################################################

## --- Datos ------------------------------------------------------------------

# Bloques de Facione según el prefijo del código (BI, BII, ..., BVII)
bloques <- function(items) split(items, sub("[0-9]+$", "", items))

# Plan, apartado 3.1: fusión de las categorías 1, 2 y 3 (S2 y análisis multigrupo)
tres_categorias <- function(d, items) {
  d[items] <- lapply(d[items], function(x) ifelse(x <= 3, 1L, as.integer(x) - 2L))
  d
}

# Cadetes con la misma respuesta en todos los ítems respondidos (S1)
sin_variabilidad <- function(d, items) {
  s <- apply(d[items], 1, sd, na.rm = TRUE)
  !is.na(s) & s == 0
}

## --- Modelos (plan, Tabla 2) --------------------------------------------------

sintaxis_modelos <- function(items, curiosidad) {
  lin <- function(f, its) paste0(f, " =~ ", paste(its, collapse = " + "))
  bl <- bloques(items)
  especificos <- vapply(names(bl), function(b) {
    its <- bl[[b]]
    if (length(its) == 2) {   # bloque de dos ítems: cargas iguales
      paste0("S_", b, " =~ c", b, "*", its[1], " + c", b, "*", its[2])
    } else lin(paste0("S_", b), its)
  }, character(1))
  list(
    M1  = lin("G", items),
    M2  = paste(lin("Curiosidad", curiosidad),
                lin("General", setdiff(items, curiosidad)), sep = "\n"),
    M7  = paste(vapply(names(bl), function(b) lin(paste0("F_", b), bl[[b]]),
                       character(1)), collapse = "\n"),
    MB7 = paste(c(lin("G", items), especificos), collapse = "\n"),
    MBC = paste(lin("G", items), lin("S_Curiosidad", curiosidad), sep = "\n")
  )
}
BIFACTORES <- c("MB7", "MBC")

# Ajuste con WLSMV, eliminación por pares y varianza de los factores fijada en 1.
# Devuelve el modelo (o el error) y los avisos de lavaan, que se informan.
ajustar <- function(mod, d, items, ortogonal = FALSE) {
  x <- d[items]
  x[] <- lapply(x, ordered)
  avisos <- character(0)
  fit <- tryCatch(withCallingHandlers(
    lavaan::cfa(mod, data = x, ordered = items, estimator = "WLSMV",
                std.lv = TRUE, missing = "pairwise", orthogonal = ortogonal),
    warning = function(w) {
      avisos <<- c(avisos, gsub("\\s+", " ", conditionMessage(w)))
      invokeRestart("muffleWarning")
    }), error = function(e) e)
  list(fit = fit, avisos = unique(avisos))
}

# Admisibilidad: convergencia, post.check de lavaan, varianzas residuales
# positivas y correlaciones entre factores menores que 1
estado <- function(a) {
  f <- a$fit
  if (inherits(f, "error"))
    return(list(convergio = FALSE, admisible = FALSE, rmax = NA_real_,
                nota = paste("error:", conditionMessage(f))))
  if (!isTRUE(lavaan::lavInspect(f, "converged")))
    return(list(convergio = FALSE, admisible = FALSE, rmax = NA_real_, nota = "no convergió"))
  pc  <- isTRUE(tryCatch(suppressWarnings(lavaan::lavInspect(f, "post.check")),
                         error = function(e) FALSE))
  r2  <- suppressWarnings(lavaan::lavInspect(f, "rsquare"))
  psi <- suppressWarnings(lavaan::lavInspect(f, "cor.lv"))
  r2_ok <- all(is.finite(r2)) && all(r2 < 1)
  if (ncol(psi) > 1) {
    rmax <- suppressWarnings(max(abs(psi[upper.tri(psi)])))
    r_ok <- is.finite(rmax) && rmax < 1
  } else {
    rmax <- NA_real_; r_ok <- TRUE
  }
  adm <- pc && r2_ok && r_ok
  nota <- c(if (!pc) "post.check fallido",
            if (!r2_ok) "varianza residual negativa o no calculable",
            if (!r_ok) "correlación entre factores de 1 o más",
            a$avisos)
  list(convergio = TRUE, admisible = adm, rmax = rmax, nota = paste(nota, collapse = " | "))
}

MEDIDAS <- c("chisq.scaled", "df.scaled", "cfi.scaled", "tli.scaled", "rmsea.scaled",
             "rmsea.ci.lower.scaled", "rmsea.ci.upper.scaled", "srmr",
             "cfi.robust", "rmsea.robust")

tabla_ajuste <- function(ajustes, analisis) {
  do.call(rbind, lapply(names(ajustes), function(m) {
    e <- estado(ajustes[[m]])
    v <- setNames(rep(NA_real_, length(MEDIDAS)), MEDIDAS)
    if (e$convergio) {
      fm <- lavaan::fitMeasures(ajustes[[m]]$fit)
      comunes <- intersect(MEDIDAS, names(fm))
      v[comunes] <- fm[comunes]
    }
    data.frame(analisis = analisis, modelo = m, t(v), convergio = e$convergio,
               admisible = e$admisible, r_max_factores = e$rmax, nota = e$nota,
               row.names = NULL)
  }))
}

## --- Índices bifactoriales (plan, D3 y D4) -------------------------------------
# BifactorIndicesCalculator: ECV, PUC y H con cargas estandarizadas; ω y ω
# jerárquico (general y de cada factor específico) con el método de Green y
# Yang (2009) para ítems ordinales, es decir, sobre la puntuación observada.
indices_bifactor <- function(a) {
  if (!estado(a)$admisible) return(NULL)
  tryCatch(suppressMessages(BifactorIndicesCalculator::bifactorIndices(a$fit)),
           error = function(e) {
             cat("   error al calcular los índices bifactoriales:", conditionMessage(e), "\n")
             NULL
           })
}

# Alternativa del plan si MB7 no es admisible: bifactor exploratorio de
# Schmid-Leiman con siete factores de grupo (ω jerárquico sobre las
# correlaciones policóricas)
schmid_leiman <- function(d, items, k = 7) {
  om <- suppressMessages(suppressWarnings(
    psych::omega(d[items], nfactors = k, poly = TRUE, plot = FALSE)))
  c(ECV = unname(om$ECV), omegaH = unname(om$omega_h))
}

## --- Reglas de decisión D1 a D4 ------------------------------------------------

decidir <- function(ajustes, tab, d, items, curiosidad) {
  g <- function(m, col) tab[[col]][tab$modelo == m]
  adm <- function(m) isTRUE(g(m, "admisible"))
  res <- list()

  # D1. Curiosidad como factor distinguible
  dcfi21 <- g("M2", "cfi.scaled") - g("M1", "cfi.scaled")
  d1 <- adm("M1") && adm("M2") && isTRUE(dcfi21 >= .010)
  res$D1 <- data.frame(regla = "D1", criterio = "M2 mejora a M1 en CFI >= .010",
                       valor = sprintf("dCFI = %.3f%s", dcfi21,
                                       if (!adm("M2")) " (M2 inadmisible)" else ""),
                       resultado = if (d1) "Se retiene M2" else "Se retiene M1")
  retenido <- if (d1) "M2" else "M1"

  # D2. Siete disposiciones
  dcfi71 <- g("M7", "cfi.scaled") - g("M1", "cfi.scaled")
  r7 <- g("M7", "r_max_factores")
  d2 <- adm("M7") && isTRUE(dcfi71 >= .010) && isTRUE(r7 < .85)
  res$D2 <- data.frame(regla = "D2",
                       criterio = "M7 admisible, dCFI >= .010 frente a M1 y r < .85",
                       valor = sprintf("admisible = %s; dCFI = %.3f; r máxima = %.3f",
                                       adm("M7"), dcfi71, r7),
                       resultado = if (d2) "Las siete disposiciones se distinguen"
                                   else "Las siete disposiciones no se distinguen")

  # D3. Unidimensionalidad esencial de la puntuación total
  bi7 <- indices_bifactor(ajustes$MB7)
  ecv <- omh <- puc <- NA_real_
  if (!adm("MB7")) {
    sl <- schmid_leiman(d, items)
    ecv <- unname(sl["ECV"]); omh <- unname(sl["omegaH"])
    fuente <- "Schmid-Leiman (MB7 inadmisible)"
  } else if (!is.null(bi7)) {
    mli <- bi7$ModelLevelIndices      # nombres: ECV.G, PUC, Omega.G, OmegaH.G
    ecv <- unname(mli[grep("^ECV", names(mli))][1])
    omh <- unname(mli[grep("^OmegaH", names(mli))][1])
    puc <- unname(mli["PUC"])
    fuente <- "MB7"
  } else fuente <- "MB7 (error al calcular los índices)"
  d3 <- isTRUE(ecv >= .60) && isTRUE(omh >= .70)
  res$D3 <- data.frame(regla = "D3", criterio = "ECV >= .60 y ω jerárquico >= .70",
                       valor = sprintf("%s: ECV = %.3f; ωH = %.3f; PUC = %.3f",
                                       fuente, ecv, omh, puc),
                       resultado = if (is.na(ecv)) "Pendiente: índices no calculables"
                                   else if (d3) "Total esencialmente unidimensional"
                                   else "No se acepta la unidimensionalidad esencial")

  # D4. Curiosidad como subescala
  biC <- indices_bifactor(ajustes$MBC)
  omhs <- if (!is.null(biC)) biC$FactorLevelIndices["S_Curiosidad", "OmegaH"] else NA_real_
  d4 <- if (!d1) "c) Sin entidad propia (D1 no retiene M2)"
        else if (is.na(omhs)) "Pendiente: MBC inadmisible (registrar como desviación)"
        else if (omhs >= .50) "a) Subescala reportable"
        else "b) Faceta descrita sin puntuación propia"
  res$D4 <- data.frame(regla = "D4", criterio = "D1 retiene M2 y ωHS de Curiosidad >= .50",
                       valor = sprintf("ωHS = %.3f", omhs), resultado = d4)

  list(tabla = do.call(rbind, res), retenido = retenido,
       bifactor_MB7 = bi7, bifactor_MBC = biC)
}

## --- D5 a D7: cargas y ajuste local ---------------------------------------------

cargas <- function(a) {
  s <- lavaan::standardizedSolution(a$fit)
  s <- s[s$op == "=~", c("lhs", "rhs", "est.std", "se", "pvalue")]
  names(s) <- c("factor", "item", "carga", "ee", "p")
  s
}

residuos <- function(a) {
  R <- lavaan::lavResiduals(a$fit, type = "cor")$cov
  R[lower.tri(R, diag = TRUE)] <- NA
  i <- which(!is.na(R), arr.ind = TRUE)
  out <- data.frame(item1 = rownames(R)[i[, 1]], item2 = colnames(R)[i[, 2]],
                    residuo = R[i])
  out[order(-abs(out$residuo)), ]
}

## --- Análisis completo de una muestra -------------------------------------------

analizar <- function(d, items, curiosidad, etiqueta) {
  cat("\n---", etiqueta, "(n =", nrow(d), ") ---\n")
  mods <- sintaxis_modelos(items, curiosidad)
  ajustes <- lapply(names(mods), function(m) {
    cat("   ajustando", m, "\n")
    ajustar(mods[[m]], d, items, ortogonal = m %in% BIFACTORES)
  })
  names(ajustes) <- names(mods)
  tab <- tabla_ajuste(ajustes, etiqueta)
  dec <- decidir(ajustes, tab, d, items, curiosidad)
  dec$tabla$analisis <- etiqueta
  list(ajustes = ajustes, tabla = tab, decision = dec)
}

## --- Correlación intraclase del total por escuela (S3) -----------------------------

icc1 <- function(y, grupo) {
  ok <- !is.na(y) & !is.na(grupo)
  y <- y[ok]; grupo <- factor(grupo[ok])
  a <- anova(lm(y ~ grupo))
  msb <- a[1, "Mean Sq"]; msw <- a[2, "Mean Sq"]
  n <- table(grupo); N <- sum(n); k <- length(n)
  n0 <- (N - sum(n^2) / N) / (k - 1)
  (msb - msw) / (msb + (n0 - 1) * msw)
}
