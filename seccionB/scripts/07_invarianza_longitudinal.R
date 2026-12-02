###############################################################################
# PSPC-FP · Sección B · Estudio 3 (T0 y T1, Cohorte 15)
# 07_invarianza_longitudinal.R
#
# Invarianza longitudinal con los cadetes válidos en ambas tomas (plan
# preespecificado, apartado 5.2): modelo retenido en T0 y T1 a la vez, con
# la correlación entre los residuos de cada ítem en las dos tomas y las
# categorías 1 a 3 fusionadas. Secuencia y criterios del apartado 4.3
# (Liu et al., 2017). Con tres categorías, el paso de umbrales equivale al
# configural y no es contrastable.
#
# Alternativas del plan si el modelo no converge o es inadmisible: usar M1
# (ya es el retenido) y, si aun así falla, comparar T0 y T1 como grupos
# independientes, informándolo como aproximación.
#
# La correlación latente entre tomas del modelo configural se informa como
# estabilidad del orden de los cadetes, no como fiabilidad (entre las tomas
# hubo un curso completo y, en UPMA, la intervención).
#
# Entrada: salidas/datos_01.rds, salidas/decisiones_04.rds,
#          funciones_estructura.R y funciones_invarianza.R
# Salidas: salidas/07_invarianza_longitudinal.csv y salidas/invarianza_07.rds
###############################################################################

rm(list = ls())
pkgs <- c("lavaan", "semTools")
inst <- pkgs[!(pkgs %in% rownames(installed.packages()))]
if (length(inst)) install.packages(inst)
if (packageVersion("semTools") < "0.5.9")
  stop("Actualiza semTools: install.packages(c(\"lavaan\", \"semTools\")) y reinicia R.")
suppressPackageStartupMessages(invisible(lapply(pkgs, library, character.only = TRUE)))
for (f in c("funciones_estructura.R", "funciones_invarianza.R")) {
  ruta <- c(f, file.path("scripts", f)); ruta <- ruta[file.exists(ruta)][1]
  if (is.na(ruta)) stop("No encuentro ", f, ": ponlo en la carpeta de trabajo o en scripts/.")
  source(ruta, encoding = "UTF-8")
}
cat("R:", R.version.string, "| lavaan:", as.character(packageVersion("lavaan")),
    "| semTools:", as.character(packageVersion("semTools")), "\n")

datos <- readRDS("salidas/datos_01.rds")
dec04 <- readRDS("salidas/decisiones_04.rds")
ITEMS <- datos$ITEMS
vinc  <- datos$vinculados
cat("Modelo retenido en el 04:", dec04$retenido, "| cadetes válidos en ambas tomas:", length(vinc), "\n")

## ─────────────────────────────────────────────────────────────────────────────
## 1. DATOS EN FORMATO ANCHO (tres categorías)
## ─────────────────────────────────────────────────────────────────────────────
toma <- function(d, sufijo) {
  x <- tres_categorias(d[d$codigo %in% vinc, c("codigo", ITEMS)], ITEMS)
  names(x)[-1] <- paste0(ITEMS, sufijo)
  x
}
w <- merge(toma(datos$t0, "_T0"), toma(datos$t1, "_T1"), by = "codigo")
stopifnot(nrow(w) == length(vinc), !anyDuplicated(w$codigo))
vars <- c(paste0(ITEMS, "_T0"), paste0(ITEMS, "_T1"))
w[vars] <- lapply(w[vars], ordered)

## ─────────────────────────────────────────────────────────────────────────────
## 2. SECUENCIA DE INVARIANZA (con las alternativas del plan)
## ─────────────────────────────────────────────────────────────────────────────
modelo <- dec04$retenido
sintaxis <- dec04$sintaxis
res <- invarianza_longitudinal(sintaxis, w, ITEMS)
aproximacion <- FALSE

if (res$tabla$decision[1] != "Modelo base" && modelo != "M1") {
  cat("\nEl modelo longitudinal con", modelo, "no es admisible: se usa M1 (plan, apartado 5.2).\n")
  modelo <- "M1"; sintaxis <- paste("G =~", paste(ITEMS, collapse = " + "))
  res <- invarianza_longitudinal(sintaxis, w, ITEMS)
}
if (res$tabla$decision[1] != "Modelo base") {
  cat("\nEl modelo longitudinal no es admisible: se comparan T0 y T1 como grupos",
      "independientes (aproximación del plan, apartado 5.2).\n")
  aproximacion <- TRUE
  apilar <- function(d, etiqueta) {
    x <- tres_categorias(d[d$codigo %in% vinc, c("codigo", ITEMS)], ITEMS); x$toma <- etiqueta; x
  }
  L <- rbind(apilar(datos$t0, "T0"), apilar(datos$t1, "T1"))
  L[ITEMS] <- lapply(L[ITEMS], ordered)
  res <- invarianza_grupos(sintaxis, L, ITEMS, "toma")
}

## ─────────────────────────────────────────────────────────────────────────────
## 3. RESULTADOS
## ─────────────────────────────────────────────────────────────────────────────
tabla <- res$tabla
cat("\n================= Resultados de invarianza longitudinal (tres categorías) =================\n")
if (aproximacion) cat("APROXIMACIÓN: T0 y T1 tratados como grupos independientes.\n")
num <- c("chisq.scaled", "df.scaled", "cfi.scaled", "rmsea.scaled", "srmr",
         "dCFI", "dRMSEA", "dchi", "ddf", "p")
print(cbind(tabla["paso"], round(tabla[num], 3)), row.names = FALSE)
cat("\nDecisiones:\n")
for (i in seq_len(nrow(tabla))) {
  cat(sprintf("   %-12s %s%s\n", tabla$paso[i], tabla$decision[i],
              if (nzchar(tabla$liberados[i])) paste0(" | liberados: ", tabla$liberados[i]) else ""))
}
cat("\nÍndices robustos (informativos):\n")
print(cbind(tabla["paso"], round(tabla[c("cfi.robust", "rmsea.robust")], 3)), row.names = FALSE)
notas <- tabla[nzchar(tabla$nota), c("paso", "nota")]
if (nrow(notas)) {
  cat("\nAvisos de lavaan:\n")
  for (i in seq_len(nrow(notas))) cat("  ", notas$paso[i], ":", notas$nota[i], "\n")
}

r_lat <- NA_real_
if (!aproximacion && !is.null(res$configural) && estado_mg(res$configural)$ok) {
  # En el configural nada fija el signo de cada factor: se orienta con el
  # signo de la suma de sus cargas para que la correlación sea interpretable.
  fac <- factores_de(sintaxis)[1]
  cl  <- lavInspect(res$configural$fit, "cor.lv")
  lam <- lavInspect(res$configural$fit, "std")$lambda
  s0  <- sign(sum(lam[grepl("_T0$", rownames(lam)), paste0(fac, "_T0")]))
  s1  <- sign(sum(lam[grepl("_T1$", rownames(lam)), paste0(fac, "_T1")]))
  r_lat <- cl[paste0(fac, "_T0"), paste0(fac, "_T1")] * s0 * s1
  cat("\nCorrelación latente entre T0 y T1 (modelo configural, orientada con las cargas):",
      round(r_lat, 3),
      "\n   Se informa como estabilidad del orden de los cadetes, no como fiabilidad.\n")
}

write.csv(tabla, "salidas/07_invarianza_longitudinal.csv", row.names = FALSE, fileEncoding = "UTF-8")
saveRDS(list(resultado = res, modelo = modelo, aproximacion = aproximacion,
             correlacion_latente = r_lat, n = nrow(w)), "salidas/invarianza_07.rds")
cat("\nGuardado: salidas/07_invarianza_longitudinal.csv y salidas/invarianza_07.rds\n")
sessionInfo()
