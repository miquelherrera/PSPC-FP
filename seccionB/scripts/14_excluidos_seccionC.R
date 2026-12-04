###############################################################################
# PSPC-FP · Sección C · T1 (Cohorte 15)
# 14_excluidos_seccionC.R
#
# Análisis descriptivo, NO preespecificado (4 de diciembre de 2026). Compara a
# los aspirantes excluidos de la Sección C por la regla R7 (indicios de texto no
# escrito en el formulario) con los 209 incluidos:
#   1. Distribución por escuela.
#   2. Puntuación de la Sección A en T1 (pruebas válidas, media por celda con
#      las notas del modelo anidado, como en los guiones 09, 11 y 12).
#   3. Puntuación de la Sección B en T1 (muestra analítica, media de los 31 ítems).
#   4. Puntuación de la Sección A en T0 de los mismos aspirantes.
#   5. Ritmo de escritura en la Sección A (caracteres de las respuestas abiertas
#      por segundo de formulario abierto), en T0 y en T1.
# Las comparaciones se repiten solo en Atahualpa, donde se concentra la exclusión.
# La escuela de cada aspirante se toma de la Sección A de T1.
# Diferencia estandarizada: d = (media de excluidos - media de incluidos) / DT
# combinada, con intervalo del 95 % por la aproximación normal.
# El enlace entre secciones es por código exacto. No estima modelos ni toma
# decisiones, y no cambia ningún resultado anterior.
#
# Entrada: <CARPETA_C>/resultados/C_excluidos.csv, datos/C_puntuaciones.csv,
#          datos/t0_ y t1_calificado_anidado.csv, datos/t0_ y t1_calificacion_ai2.csv,
#          t0_ y t1_consolidado_crudas.csv (en datos/ o en CARPETA_PIPELINE) y
#          salidas/datos_01.rds
# Salida:  salidas/14_excluidos_C_escuelas.csv, 14_excluidos_C_comparacion.csv y
#          14_excluidos_C_ritmo.csv
# Solo usa R base. Se ejecuta en el proyecto de R de la Sección B.
###############################################################################

rm(list = ls())
CARPETA_C <- "../PSPC_SeccionC"   # carpeta del proyecto de R de la Sección C
CARPETA_PIPELINE <- "C:/ProyectosDL/PSPC_pipeline"
DIMS <- c("claridad", "evidencia", "supuestos", "alternativas", "razonamiento", "metacognicion")
leer <- function(ruta) {
  if (!file.exists(ruta)) stop("Falta ", ruta)
  read.csv(ruta, fileEncoding = "UTF-8-BOM", stringsAsFactors = FALSE, check.names = FALSE,
           na.strings = c("", "NA", "NaN"))
}
es_verdad <- function(x) toupper(trimws(as.character(x))) == "TRUE"

## 1. Incluidos y excluidos
pc <- leer(file.path("datos", "C_puntuaciones.csv"))
ex <- leer(file.path(CARPETA_C, "resultados", "C_excluidos.csv"))
cat("Columnas de C_excluidos.csv:", paste(names(ex), collapse = ", "), "\n")
if (!all(c("codigo", "motivo") %in% names(ex)))
  stop("C_excluidos.csv no tiene las columnas 'codigo' y 'motivo'. Pégame la línea anterior.")
cat("\nMotivos de exclusión:\n"); print(table(substr(ex$motivo, 1, 2)))
r7 <- ex[substr(ex$motivo, 1, 2) == "R7", ]
r7$codigo <- toupper(trimws(r7$codigo))
if (nrow(pc) != 209 || nrow(r7) != 114 || anyDuplicated(r7$codigo) || length(intersect(r7$codigo, pc$codigo)))
  cat("AVISO: se esperaban 209 incluidos y 114 excluidos por R7, sin códigos repetidos ni comunes. Hay",
      nrow(pc), "y", nrow(r7), "(repetidos:", sum(duplicated(r7$codigo)), "| comunes:",
      length(intersect(r7$codigo, pc$codigo)), "). Avísame antes de usar los resultados.\n")
cat("\nDetalle de R7:\n"); print(table(r7$motivo))

## 2. Sección A (igual que los guiones 09 y 11) y ritmo de escritura
leer_A <- function(pre) {
  abiertos <- leer(file.path("datos", paste0(pre, "_calificado_anidado.csv")))
  ai2      <- leer(file.path("datos", paste0(pre, "_calificacion_ai2.csv")))
  abiertos$en_blanco <- es_verdad(abiertos$en_blanco); ai2$respondido <- es_verdad(ai2$respondido)
  notas <- sapply(DIMS, function(dm) suppressWarnings(as.numeric(abiertos[[paste0("pred_", dm)]])))
  celdas <- do.call(rbind, lapply(DIMS, function(dm) {
    v <- notas[, dm]; data.frame(codigo = abiertos$codigo, nota = v, stringsAsFactors = FALSE)[!is.na(v), ]
  }))
  nota_ai2 <- suppressWarnings(as.numeric(ai2$razonamiento))
  celdas <- rbind(celdas, data.frame(codigo = ai2$codigo, nota = nota_ai2, stringsAsFactors = FALSE)[ai2$respondido, ])
  codigos <- sort(unique(ai2$codigo))
  respondidos <- as.integer(tapply(!abiertos$en_blanco, abiertos$codigo, sum)[codigos] +
                              ai2$respondido[match(codigos, ai2$codigo)])
  validos <- codigos[respondidos >= 15]
  total <- tapply(celdas$nota, celdas$codigo, mean)[validos]
  escuela <- tapply(abiertos$escuela, abiertos$codigo, function(x) x[1])
  # Ritmo: caracteres de las respuestas abiertas / segundos de formulario abierto
  ritmo <- NULL
  ruta <- c(file.path("datos", paste0(pre, "_consolidado_crudas.csv")),
            file.path(CARPETA_PIPELINE, paste0(pre, "_consolidado_crudas.csv")))
  ruta <- ruta[file.exists(ruta)][1]
  if (is.na(ruta) || !("n_caracteres" %in% names(abiertos))) {
    cat("No se calcula el ritmo de", toupper(pre), ": falta el consolidado de crudas o la columna n_caracteres.\n")
  } else {
    cr <- leer(ruta)
    car <- tapply(suppressWarnings(as.numeric(abiertos$n_caracteres)), abiertos$codigo, sum, na.rm = TRUE)
    seg <- suppressWarnings(as.numeric(cr$duracion_seg[match(names(car), cr$codigo)]))
    ritmo <- ifelse(!is.na(seg) & seg > 0, car / seg, NA)
    names(ritmo) <- names(car)
    ritmo <- ritmo[names(ritmo) %in% validos & !is.na(ritmo)]
  }
  list(total = total, escuela = escuela, ritmo = ritmo)
}
A0 <- leer_A("t0"); A1 <- leer_A("t1")
A <- A1$total
if (length(A) != 318) cat("AVISO: se esperaban 318 pruebas válidas de A en T1 y hay", length(A), ". Avísame.\n")
if (length(A0$total) != 661) cat("AVISO: se esperaban 661 pruebas válidas de A en T0 y hay", length(A0$total), ". Avísame.\n")

## 3. Por escuela (según la Sección A de T1)
esc_de <- function(cod) { e <- A1$escuela[cod]; e[is.na(e)] <- "Sin Sección A en T1"; unname(e) }
niveles <- sort(unique(c(esc_de(pc$codigo), esc_de(r7$codigo))))
escuelas <- data.frame(escuela = niveles,
                       incluidos = as.integer(table(factor(esc_de(pc$codigo), niveles))),
                       excluidos = as.integer(table(factor(esc_de(r7$codigo), niveles))))
escuelas$pct_excluidos <- round(100 * escuelas$excluidos / (escuelas$incluidos + escuelas$excluidos), 1)
cat("\n================= Por escuela =================\n"); print(escuelas, row.names = FALSE)

## 4. Sección B en T1 (muestra analítica)
d01 <- readRDS("salidas/datos_01.rds")
B <- setNames(rowMeans(d01$t1[d01$ITEMS], na.rm = TRUE), d01$t1$codigo)
if (length(B) != 310) cat("AVISO: se esperaban 310 casos de B en T1 y hay", length(B), ". Avísame.\n")

## 5. Comparación
comparar <- function(x, seccion, grupo, cod_in, cod_ex) {
  a <- x[names(x) %in% cod_ex]; b <- x[names(x) %in% cod_in]
  n1 <- length(a); n0 <- length(b)
  if (n1 < 2 || n0 < 2) return(data.frame(seccion = seccion, grupo = grupo, n_excluidos = n1, media_excluidos = NA,
                                          dt_excluidos = NA, n_incluidos = n0, media_incluidos = NA,
                                          dt_incluidos = NA, d = NA, ic95_inf = NA, ic95_sup = NA))
  dt <- sqrt(((n1 - 1) * var(a) + (n0 - 1) * var(b)) / (n1 + n0 - 2))
  d <- (mean(a) - mean(b)) / dt
  et <- sqrt((n1 + n0) / (n1 * n0) + d^2 / (2 * (n1 + n0)))
  data.frame(seccion = seccion, grupo = grupo, n_excluidos = n1, media_excluidos = mean(a), dt_excluidos = sd(a),
             n_incluidos = n0, media_incluidos = mean(b), dt_incluidos = sd(b),
             d = d, ic95_inf = d - 1.96 * et, ic95_sup = d + 1.96 * et)
}
at_in <- pc$codigo[grepl("Atahualpa", esc_de(pc$codigo), fixed = TRUE)]
at_ex <- r7$codigo[grepl("Atahualpa", esc_de(r7$codigo), fixed = TRUE)]
filas <- list()
for (g in list(list("Todas las escuelas", pc$codigo, r7$codigo), list("Solo Atahualpa", at_in, at_ex)))
  filas <- c(filas, list(comparar(A0$total, "A (T0)", g[[1]], g[[2]], g[[3]]),
                         comparar(A,        "A (T1)", g[[1]], g[[2]], g[[3]]),
                         comparar(B,        "B (T1)", g[[1]], g[[2]], g[[3]])))
comparacion <- do.call(rbind, filas)
cat("\n================= Excluidos por R7 frente a incluidos =================\n")
imp <- comparacion; num <- sapply(imp, is.numeric); imp[num] <- lapply(imp[num], round, 3)
print(imp, row.names = FALSE)
cat("\nd: media de los excluidos menos media de los incluidos, en desviaciones típicas combinadas.\n",
    "Un d negativo indica que los excluidos puntuaron más bajo.\n", sep = "")

## 6. Ritmo de escritura en la Sección A
resumen_ritmo <- function(x, toma, grupo, cod) {
  v <- x[names(x) %in% cod]
  if (!length(v)) return(NULL)
  data.frame(toma = toma, grupo = grupo, n = length(v), mediana = median(v),
             p25 = unname(quantile(v, .25)), p75 = unname(quantile(v, .75)),
             pct_mas_de_3 = 100 * mean(v > 3), pct_mas_de_5 = 100 * mean(v > 5))
}
ritmo <- rbind(resumen_ritmo(A0$ritmo, "A (T0)", "Incluidos en C", pc$codigo),
               resumen_ritmo(A0$ritmo, "A (T0)", "Excluidos de C (R7)", r7$codigo),
               resumen_ritmo(A1$ritmo, "A (T1)", "Incluidos en C", pc$codigo),
               resumen_ritmo(A1$ritmo, "A (T1)", "Excluidos de C (R7)", r7$codigo))
if (!is.null(ritmo)) {
  cat("\n================= Ritmo de escritura en la Sección A (caracteres por segundo) =================\n")
  imp <- ritmo; num <- sapply(imp, is.numeric); imp[num] <- lapply(imp[num], round, 2); print(imp, row.names = FALSE)
}

dir.create("salidas", showWarnings = FALSE)
write.csv(escuelas, "salidas/14_excluidos_C_escuelas.csv", row.names = FALSE, fileEncoding = "UTF-8")
write.csv(comparacion, "salidas/14_excluidos_C_comparacion.csv", row.names = FALSE, fileEncoding = "UTF-8")
if (!is.null(ritmo)) write.csv(ritmo, "salidas/14_excluidos_C_ritmo.csv", row.names = FALSE, fileEncoding = "UTF-8")
cat("Guardado en salidas/: 14_excluidos_C_escuelas.csv, 14_excluidos_C_comparacion.csv y 14_excluidos_C_ritmo.csv\n")
