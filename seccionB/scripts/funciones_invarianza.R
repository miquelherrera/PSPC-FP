###############################################################################
# PSPC-FP · Sección B · Funciones de invarianza (guiones 05 y 07)
#
# Plan preespecificado, apartados 4.3 y 5.2:
#   - Identificación de Wu y Estabrook (2016) con semTools::measEq.syntax(),
#     parametrización theta y varianza del factor fijada en 1.
#   - Un nivel se acepta si el CFI no empeora más de .010 y el RMSEA no
#     aumenta más de .015 respecto al nivel anterior (Chen, 2007). La
#     diferencia de chi-cuadrado escalada se informa, pero no decide.
#   - Si un nivel no se cumple, se liberan de uno en uno los parámetros con
#     mayor contraste de puntuación (lavTestScore) hasta cumplirlo. La
#     invarianza parcial se acepta si se liberan como máximo los de 6 ítems.
#   - Si un nivel no se acepta, los siguientes no se contrastan.
# Con tres categorías, la invarianza de umbrales equivale al modelo
# configural (Wu y Estabrook, 2016) y no es contrastable.
###############################################################################

PASOS <- list(configural  = character(0),
              umbrales    = "thresholds",
              cargas      = c("thresholds", "loadings"),
              interceptos = c("thresholds", "loadings", "intercepts"),
              residuales  = c("thresholds", "loadings", "intercepts", "residuals"))
OPERADOR <- c(umbrales = "|", cargas = "=~", interceptos = "~1", residuales = "~~")
MAX_ITEMS_LIBERADOS <- 6
MEDIDAS_MG <- c("chisq.scaled", "df.scaled", "cfi.scaled", "tli.scaled", "rmsea.scaled",
                "srmr", "cfi.robust", "rmsea.robust")

ajustar_mg <- function(sintaxis, d, items, grupo, equal, partial) {
  args <- list(configural.model = sintaxis, data = d, ordered = items,
               parameterization = "theta", ID.fac = "std.lv",
               ID.cat = "Wu.Estabrook.2016", group = grupo, return.fit = TRUE,
               estimator = "WLSMV", missing = "pairwise")
  if (length(equal))   args$group.equal   <- equal
  if (length(partial)) args$group.partial <- partial
  avisos <- character(0)
  fit <- tryCatch(withCallingHandlers(do.call(semTools::measEq.syntax, args),
    warning = function(w) {
      avisos <<- c(avisos, gsub("\\s+", " ", conditionMessage(w)))
      invokeRestart("muffleWarning")
    }), error = function(e) e)
  list(fit = fit, avisos = unique(avisos))
}

# Admisibilidad en modelos multigrupo
estado_mg <- function(a) {
  f <- a$fit
  if (inherits(f, "error")) return(list(ok = FALSE, nota = paste("error:", conditionMessage(f))))
  if (!isTRUE(lavaan::lavInspect(f, "converged"))) return(list(ok = FALSE, nota = "no convergió"))
  pc <- isTRUE(tryCatch(suppressWarnings(lavaan::lavInspect(f, "post.check")),
                        error = function(e) FALSE))
  r2 <- unlist(suppressWarnings(lavaan::lavInspect(f, "rsquare")))
  r2_ok <- all(is.finite(r2)) && all(r2 < 1)
  nota <- c(if (!pc) "post.check fallido", if (!r2_ok) "varianza residual negativa o no calculable",
            a$avisos)
  list(ok = pc && r2_ok, nota = paste(nota, collapse = " | "))
}

medidas_mg <- function(a) {
  v <- setNames(rep(NA_real_, length(MEDIDAS_MG)), MEDIDAS_MG)
  if (!inherits(a$fit, "error") && isTRUE(lavaan::lavInspect(a$fit, "converged"))) {
    fm <- lavaan::fitMeasures(a$fit)
    comunes <- intersect(MEDIDAS_MG, names(fm)); v[comunes] <- fm[comunes]
  }
  v
}

item_de <- function(cadena) {
  ifelse(grepl("=~", cadena, fixed = TRUE), sub(".*=~", "", cadena),
         sub("(\\|.*|~~.*|~1)$", "", cadena))
}

# Restricción del tipo del paso con mayor contraste de puntuación (prueba del
# multiplicador de Lagrange). Con la identificación de Wu y Estabrook, cargas y
# umbrales se igualan entre grupos (restricciones de igualdad: lavTestScore),
# mientras que interceptos y varianzas residuales se fijan a 0 y 1 en todos
# los grupos (parámetros fijos: índices de modificación, que son la misma
# prueba para un parámetro fijo). Solo se consideran los grupos distintos del
# de referencia, donde esos valores son restricciones de invarianza y no de
# identificación.
candidato <- function(fit, op, items) {
  if (op %in% c("=~", "|")) {
    sc <- tryCatch(suppressWarnings(lavaan::lavTestScore(fit)$uni), error = function(e) NULL)
    if (is.null(sc) || !nrow(sc)) return(NULL)
    pt <- lavaan::parTable(fit)
    p  <- pt[match(sc$lhs, pt$plabel), c("lhs", "op", "rhs")]
    x2 <- if ("X2.scaled" %in% names(sc)) sc$X2.scaled else sc$X2
  } else {
    mi <- tryCatch(suppressWarnings(lavaan::modindices(fit, op = op, sort. = FALSE)),
                   error = function(e) NULL)
    if (is.null(mi) || !nrow(mi)) return(NULL)
    grp <- if ("group" %in% names(mi)) mi$group else mi$block
    mi  <- mi[grp > 1, ]
    p   <- mi[c("lhs", "op", "rhs")]
    x2  <- if ("mi.scaled" %in% names(mi)) mi$mi.scaled else mi$mi
  }
  item <- ifelse(p$op == "=~", p$rhs, p$lhs)
  ok <- p$op == op & item %in% items
  if (op == "~~") ok <- ok & p$lhs == p$rhs
  ok[is.na(ok) | is.na(x2)] <- FALSE
  if (!any(ok)) return(NULL)
  i <- which(ok)[which.max(x2[ok])]
  r <- p[i, ]
  cadena <- switch(op, "=~" = paste0(r$lhs, "=~", r$rhs), "|" = paste0(r$lhs, "|", r$rhs),
                   "~1" = paste0(r$lhs, "~1"), "~~" = paste0(r$lhs, "~~", r$rhs))
  list(cadena = cadena, item = item[i], x2 = x2[i])
}

diferencia_chi <- function(a0, a1) {
  out <- c(dchi = NA_real_, ddf = NA_real_, p = NA_real_)
  t <- tryCatch(suppressWarnings(lavaan::lavTestLRT(a0$fit, a1$fit)), error = function(e) NULL)
  if (!is.null(t) && nrow(t) == 2) {
    out[] <- c(t[2, "Chisq diff"], t[2, "Df diff"], t[2, "Pr(>Chisq)"])
  }
  out
}

# Secuencia completa para una variable de agrupación
invarianza_grupos <- function(sintaxis, d, items, grupo) {
  cat("\n================= Invarianza por", grupo, "=================\n")
  print(table(d[[grupo]]))
  partial <- character(0); prev <- NULL; seguir <- TRUE; filas <- list()
  for (paso in names(PASOS)) {
    if (!seguir) {
      filas[[paso]] <- data.frame(grupo = grupo, paso = paso, t(rep(NA_real_, length(MEDIDAS_MG))),
                                  dCFI = NA, dRMSEA = NA, dchi = NA, ddf = NA, p = NA,
                                  liberados = "", decision = "No se contrasta (falló el nivel anterior)",
                                  nota = "")
      names(filas[[paso]])[3:(2 + length(MEDIDAS_MG))] <- MEDIDAS_MG
      next
    }
    nuevos <- character(0)
    repeat {
      cat("   ajustando", paso, if (length(nuevos)) paste0("(liberados: ", paste(nuevos, collapse = ", "), ")"), "\n")
      a <- ajustar_mg(sintaxis, d, items, grupo, PASOS[[paso]], partial)
      e <- estado_mg(a); v <- medidas_mg(a)
      if (is.null(prev)) {
        dc <- c(NA, NA, NA); dcfi <- drm <- NA
        if (e$ok) decision <- "Modelo base" else { decision <- "Modelo base inadmisible"; seguir <- FALSE }
        break
      }
      dcfi <- v["cfi.scaled"] - prev$v["cfi.scaled"]
      drm  <- v["rmsea.scaled"] - prev$v["rmsea.scaled"]
      dc   <- diferencia_chi(prev$a, a)
      if (!e$ok) { decision <- "No se acepta (modelo inadmisible)"; seguir <- FALSE; break }
      if (isTRUE(abs(v["df.scaled"] - prev$v["df.scaled"]) < .5)) {
        decision <- "Equivalente al nivel anterior (no contrastable)"; break
      }
      if (isTRUE(dcfi >= -.010) && isTRUE(drm <= .015)) {
        decision <- if (length(nuevos)) "Se acepta (invarianza parcial)" else "Se acepta"; break
      }
      cand <- candidato(a$fit, OPERADOR[[paso]], items)
      if (!is.null(cand) && cand$cadena %in% partial) {
        decision <- paste("No se acepta (no se pudo liberar", cand$cadena, ")"); seguir <- FALSE; break
      }
      n_items <- length(unique(item_de(c(partial, cand$cadena))))
      if (is.null(cand) || n_items > MAX_ITEMS_LIBERADOS) {
        decision <- sprintf("No se acepta (haría falta liberar más de %d ítems)", MAX_ITEMS_LIBERADOS)
        seguir <- FALSE; break
      }
      partial <- c(partial, cand$cadena); nuevos <- c(nuevos, cand$cadena)
    }
    filas[[paso]] <- data.frame(grupo = grupo, paso = paso, t(v), dCFI = unname(dcfi),
                                dRMSEA = unname(drm), dchi = unname(dc[1]), ddf = unname(dc[2]),
                                p = unname(dc[3]), liberados = paste(nuevos, collapse = ", "),
                                decision = decision, nota = e$nota, row.names = NULL)
    if (seguir) prev <- list(a = a, v = v)
  }
  tab <- do.call(rbind, filas)
  rownames(tab) <- NULL
  list(tabla = tab, liberados = partial)
}

## =============================================================================
## INVARIANZA LONGITUDINAL (guion 07; plan, apartado 5.2)
## Mismo procedimiento con las dos tomas en un solo modelo: cada ítem de T0
## correlaciona su residuo con el mismo ítem en T1 (lo añade measEq.syntax).
## Cargas y umbrales se igualan entre tomas; interceptos y varianzas
## residuales se fijan, y en la invarianza parcial se liberan en T1.
## =============================================================================

# "G =~ BI1 + BI2" -> "G_T0 =~ BI1_T0 + BI2_T0"
sintaxis_toma <- function(sintaxis, sufijo) {
  lineas <- strsplit(sintaxis, "\n")[[1]]
  paste(vapply(lineas, function(l) {
    partes <- strsplit(l, "=~", fixed = TRUE)[[1]]
    its <- trimws(strsplit(partes[2], "+", fixed = TRUE)[[1]])
    paste0(trimws(partes[1]), sufijo, " =~ ", paste0(its, sufijo, collapse = " + "))
  }, character(1)), collapse = "\n")
}
factores_de <- function(sintaxis) trimws(sub("=~.*$", "", strsplit(sintaxis, "\n")[[1]]))

ajustar_long <- function(sintaxis, w, items, equal, partial) {
  fac <- factores_de(sintaxis)
  args <- list(configural.model = paste(sintaxis_toma(sintaxis, "_T0"),
                                        sintaxis_toma(sintaxis, "_T1"), sep = "\n"),
               data = w, ordered = c(paste0(items, "_T0"), paste0(items, "_T1")),
               parameterization = "theta", ID.fac = "std.lv", ID.cat = "Wu.Estabrook.2016",
               longFacNames = setNames(lapply(fac, function(f) paste0(f, c("_T0", "_T1"))), fac),
               longIndNames = setNames(lapply(items, function(i) paste0(i, c("_T0", "_T1"))), items),
               return.fit = TRUE, estimator = "WLSMV", missing = "pairwise")
  if (length(equal))   args$long.equal   <- equal
  if (length(partial)) args$long.partial <- partial
  avisos <- character(0)
  fit <- tryCatch(withCallingHandlers(do.call(semTools::measEq.syntax, args),
    warning = function(w) {
      avisos <<- c(avisos, gsub("\\s+", " ", conditionMessage(w)))
      invokeRestart("muffleWarning")
    }), error = function(e) e)
  list(fit = fit, avisos = unique(avisos))
}

candidato_long <- function(fit, op, items) {
  gen <- function(x) sub("_T[01]$", "", x)
  if (op %in% c("=~", "|")) {
    sc <- tryCatch(suppressWarnings(lavaan::lavTestScore(fit)$uni), error = function(e) NULL)
    if (is.null(sc) || !nrow(sc)) return(NULL)
    pt <- lavaan::parTable(fit)
    p  <- pt[match(sc$lhs, pt$plabel), c("lhs", "op", "rhs")]
    x2 <- if ("X2.scaled" %in% names(sc)) sc$X2.scaled else sc$X2
  } else {
    mi <- tryCatch(suppressWarnings(lavaan::modindices(fit, op = op, sort. = FALSE)),
                   error = function(e) NULL)
    if (is.null(mi) || !nrow(mi)) return(NULL)
    mi <- mi[grepl("_T1$", mi$lhs), ]
    p  <- mi[c("lhs", "op", "rhs")]
    x2 <- if ("mi.scaled" %in% names(mi)) mi$mi.scaled else mi$mi
  }
  item <- gen(ifelse(p$op == "=~", p$rhs, p$lhs))
  ok <- p$op == op & item %in% items
  if (op == "~~") ok <- ok & p$lhs == p$rhs
  ok[is.na(ok) | is.na(x2)] <- FALSE
  if (!any(ok)) return(NULL)
  i <- which(ok)[which.max(x2[ok])]
  r <- p[i, ]
  cadena <- switch(op, "=~" = paste0(gen(r$lhs), "=~", gen(r$rhs)),
                   "|" = paste0(gen(r$lhs), "|", r$rhs),
                   "~1" = paste0(gen(r$lhs), "~1"),
                   "~~" = paste0(gen(r$lhs), "~~", gen(r$rhs)))
  list(cadena = cadena, item = item[i], x2 = x2[i])
}

# Secuencia genérica (mismas reglas que invarianza_grupos)
secuencia_invarianza <- function(etiqueta, ajustar_paso, candidato_paso) {
  partial <- character(0); prev <- NULL; seguir <- TRUE; filas <- list(); conf <- NULL
  for (paso in names(PASOS)) {
    if (!seguir) {
      v <- setNames(rep(NA_real_, length(MEDIDAS_MG)), MEDIDAS_MG)
      filas[[paso]] <- data.frame(grupo = etiqueta, paso = paso, t(v), dCFI = NA, dRMSEA = NA,
                                  dchi = NA, ddf = NA, p = NA, liberados = "",
                                  decision = "No se contrasta (falló el nivel anterior)",
                                  nota = "", row.names = NULL)
      next
    }
    nuevos <- character(0)
    repeat {
      cat("   ajustando", paso, if (length(nuevos)) paste0("(liberados: ", paste(nuevos, collapse = ", "), ")"), "\n")
      a <- ajustar_paso(PASOS[[paso]], partial)
      e <- estado_mg(a); v <- medidas_mg(a)
      if (is.null(prev)) {
        dc <- c(NA, NA, NA); dcfi <- drm <- NA; conf <- a
        if (e$ok) decision <- "Modelo base" else { decision <- "Modelo base inadmisible"; seguir <- FALSE }
        break
      }
      dcfi <- v["cfi.scaled"] - prev$v["cfi.scaled"]
      drm  <- v["rmsea.scaled"] - prev$v["rmsea.scaled"]
      dc   <- diferencia_chi(prev$a, a)
      if (!e$ok) { decision <- "No se acepta (modelo inadmisible)"; seguir <- FALSE; break }
      if (isTRUE(abs(v["df.scaled"] - prev$v["df.scaled"]) < .5)) {
        decision <- "Equivalente al nivel anterior (no contrastable)"; break
      }
      if (isTRUE(dcfi >= -.010) && isTRUE(drm <= .015)) {
        decision <- if (length(nuevos)) "Se acepta (invarianza parcial)" else "Se acepta"; break
      }
      cand <- candidato_paso(a$fit, OPERADOR[[paso]])
      if (!is.null(cand) && cand$cadena %in% partial) {
        decision <- paste("No se acepta (no se pudo liberar", cand$cadena, ")"); seguir <- FALSE; break
      }
      n_items <- length(unique(item_de(c(partial, cand$cadena))))
      if (is.null(cand) || n_items > MAX_ITEMS_LIBERADOS) {
        decision <- sprintf("No se acepta (haría falta liberar más de %d ítems)", MAX_ITEMS_LIBERADOS)
        seguir <- FALSE; break
      }
      partial <- c(partial, cand$cadena); nuevos <- c(nuevos, cand$cadena)
    }
    filas[[paso]] <- data.frame(grupo = etiqueta, paso = paso, t(v), dCFI = unname(dcfi),
                                dRMSEA = unname(drm), dchi = unname(dc[1]), ddf = unname(dc[2]),
                                p = unname(dc[3]), liberados = paste(nuevos, collapse = ", "),
                                decision = decision, nota = e$nota, row.names = NULL)
    if (seguir) prev <- list(a = a, v = v)
  }
  tab <- do.call(rbind, filas); rownames(tab) <- NULL
  list(tabla = tab, liberados = partial, configural = conf)
}

invarianza_longitudinal <- function(sintaxis, w, items) {
  cat("\n================= Invarianza longitudinal (T0 y T1, n =", nrow(w), ") =================\n")
  secuencia_invarianza("longitudinal",
                       function(eq, pa) ajustar_long(sintaxis, w, items, eq, pa),
                       function(fit, op) candidato_long(fit, op, items))
}
