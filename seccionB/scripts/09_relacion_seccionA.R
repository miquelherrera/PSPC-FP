###############################################################################
# PSPC-FP · Sección B · Estudio 2 (T0, Cohorte 15)
# 09_relacion_seccionA.R
#
# Relación de la puntuación total de la Sección B con la Sección A en T0
# (plan preespecificado, apartado 8, y anexo 1 del 21 de noviembre de 2026).
# La Sección C queda fuera de este artículo (registro de desviaciones).
#
#   Puntuación de B: media de los 31 ítems (1 a 5) con los ítems respondidos,
#     en la muestra analítica de T0 (guion 01).
#   Puntuación de A: media por celda (0 a 3) de los ítems respondidos, solo en
#     pruebas válidas (al menos 15 de 18 ítems), según la regla de validez de
#     noviembre de 2026. Se calcula igual que construir_base.py a partir de
#     t0_calificado.csv (17 ítems abiertos; los ítems en blanco no tienen nota)
#     y t0_calificacion_ai2.csv (A-I.2, que cuenta solo si se clasificaron las
#     seis afirmaciones).
#   Enlace: por código y, como en la consolidación de T0 y T1, por códigos que
#     difieren en un solo carácter dentro de la misma escuela, si la pareja es
#     única.
#   Análisis principal: correlación de Pearson con IC 95 % (z de Fisher).
#   Criterio: la hipótesis se apoya si el límite inferior es mayor que 0 y la
#     correlación no supera .40, el valor más alto de los que recogen
#     Facione et al. (2000) entre disposición y habilidad.
#   Informativo: correlación corregida por atenuación (ω categórico de B del
#     guion 08 y α de A en la misma muestra).
#   Sensibilidad: Spearman (IC de Bonett y Wright, 2000); S1, sin variabilidad
#     nula en B; solo pruebas completas de A; dentro de las escuelas; sin UPMA.
#
# Entrada: salidas/datos_00.rds, salidas/datos_01.rds, salidas/08_fiabilidad.csv,
#          datos/<ARCHIVO_A> y datos/t0_calificacion_ai2.csv
# Salidas: salidas/09_relacion_A<SUFIJO>.csv, salidas/09_enlace_A<SUFIJO>.csv,
#          salidas/09_seleccion<SUFIJO>.csv, salidas/09_puntuaciones<SUFIJO>.csv y
#          salidas/09_dispersion<SUFIJO>.png
#
# Modelo de calificación de la Sección A (2 de diciembre de 2026): ARCHIVO_A y
# SUFIJO eligen las notas. Con "t0_calificado.csv" y "" se reproduce la corrida
# del 21 de noviembre (modelo anterior); con "t0_calificado_anidado.csv" y
# "_anidado" se usan las notas del modelo de validación cruzada anidada, sin
# sobrescribir las salidas anteriores.
###############################################################################

rm(list = ls())
ARCHIVO_A <- "t0_calificado_anidado.csv"
SUFIJO    <- "_anidado"
cat("Notas de la Sección A:", ARCHIVO_A, "| sufijo de las salidas:", if (nzchar(SUFIJO)) SUFIJO else "(ninguno)", "\n")
pkgs <- c("psych")
inst <- pkgs[!(pkgs %in% rownames(installed.packages()))]
if (length(inst)) install.packages(inst)
suppressPackageStartupMessages(library(psych))
cat("R:", R.version.string, "| psych:", as.character(packageVersion("psych")), "\n")

## ─────────────────────────────────────────────────────────────────────────────
## 1. SECCIÓN B (muestra analítica de T0)
## ─────────────────────────────────────────────────────────────────────────────
d00 <- readRDS("salidas/datos_00.rds")   # T0 completo (669 casos), para el enlace
d01 <- readRDS("salidas/datos_01.rds")   # muestra analítica tras la depuración
ITEMS <- d01$ITEMS
b <- d01$t0
stopifnot(nrow(d00$t0) == 669, nrow(b) == 627)
b$B <- rowMeans(b[ITEMS], na.rm = TRUE)
s <- apply(b[ITEMS], 1, sd, na.rm = TRUE)
b$sin_variabilidad <- !is.na(s) & s == 0           # la misma definición que en S1

## ─────────────────────────────────────────────────────────────────────────────
## 2. SECCIÓN A: ítems respondidos, validez y media por celda
## ─────────────────────────────────────────────────────────────────────────────
leer_csv <- function(f) {
  ruta <- file.path("datos", f)
  if (!file.exists(ruta)) stop("No encuentro ", ruta, ": copia el archivo en la carpeta datos/.")
  read.csv(ruta, fileEncoding = "UTF-8-BOM", stringsAsFactors = FALSE, check.names = FALSE,
           na.strings = c("", "NA", "NaN"))
}
abiertos <- leer_csv(ARCHIVO_A)
ai2      <- leer_csv("t0_calificacion_ai2.csv")
DIMS <- c("claridad", "evidencia", "supuestos", "alternativas", "razonamiento", "metacognicion")
es_verdad <- function(x) toupper(trimws(as.character(x))) == "TRUE"
abiertos$en_blanco <- es_verdad(abiertos$en_blanco)
ai2$respondido     <- es_verdad(ai2$respondido)
notas <- sapply(DIMS, function(dm) suppressWarnings(as.numeric(abiertos[[paste0("pred_", dm)]])))

# Comprobaciones de la estructura de los archivos de A
stopifnot(length(unique(abiertos$item_id)) == 17,
          !anyDuplicated(abiertos[c("codigo", "item_id")]),
          !anyDuplicated(ai2$codigo),
          setequal(abiertos$codigo, ai2$codigo),
          all(rowSums(!is.na(notas[abiertos$en_blanco, , drop = FALSE])) == 0),  # blancos sin nota
          all(rowSums(!is.na(notas[!abiertos$en_blanco, , drop = FALSE])) > 0),  # respondidos con nota
          all(notas[!is.na(notas)] %in% 0:3))

# Celdas con nota: dimensiones activas de los ítems abiertos respondidos y
# A-I.2 cuando se clasificaron las seis afirmaciones (como construir_base.py)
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
A$prueba_valida   <- A$items_respondidos >= 15
A$prueba_completa <- A$items_respondidos == 18
A$A <- as.numeric(tapply(celdas$nota, celdas$codigo, mean)[A$codigo])
# Puntuación de cada ítem (media de sus celdas), solo para el α de A
item_A <- tapply(celdas$nota, list(celdas$codigo, celdas$item), mean)
stopifnot(ncol(item_A) == 18)

# Escuela y fecha de A (la escuela sirve para el enlace por un carácter). Las
# filas de los ítems en blanco no traen los datos del formulario, así que se
# toman de la primera fila respondida de cada cadete.
fila1 <- abiertos[!abiertos$en_blanco, ]
fila1 <- fila1[!duplicated(fila1$codigo), ]
esc <- fila1$escuela[match(A$codigo, fila1$codigo)]
esc <- ifelse(grepl("\\(.*\\)\\s*$", esc), sub(".*\\((.*)\\)\\s*$", "\\1", esc), gsub('EFP |"', "", esc))
esc <- trimws(esc); esc[esc == "Cuenca"] <- "Froilán Jiménez Granda"
A$escuela <- esc
desconocidas <- setdiff(unique(A$escuela[!is.na(A$escuela) & nzchar(A$escuela)]), unique(d00$t0$escuela))
if (length(desconocidas)) stop("Escuelas de A sin equivalente en B: ", paste(desconocidas, collapse = ", "))
A$fecha <- as.Date(substr(fila1$timestamp[match(A$codigo, fila1$codigo)], 1, 10))

cat("\n================= Sección A en T0 =================\n")
cat("Cadetes:", nrow(A), "| pruebas válidas (15 o más de 18 ítems):", sum(A$prueba_valida),
    "| completas (18):", sum(A$prueba_completa), "| no válidas:", sum(!A$prueba_valida), "\n")

## ─────────────────────────────────────────────────────────────────────────────
## 3. ENLACE ENTRE A Y B
## ─────────────────────────────────────────────────────────────────────────────
hamming <- function(x, y) if (nchar(x) != nchar(y)) Inf else sum(utf8ToInt(x) != utf8ToInt(y))
todos_B  <- d00$t0[c("codigo", "escuela")]
sin_par  <- todos_B[!todos_B$codigo %in% A$codigo, ]          # códigos de B sin pareja exacta
libres_A <- A[!A$codigo %in% todos_B$codigo, ]                # códigos de A sin pareja exacta
pares <- do.call(rbind, lapply(seq_len(nrow(sin_par)), function(i) {
  cand <- libres_A$codigo[!is.na(libres_A$escuela) & libres_A$escuela == sin_par$escuela[i]]
  if (!length(cand)) return(NULL)
  h <- vapply(cand, hamming, numeric(1), y = sin_par$codigo[i])
  if (!any(h == 1)) return(NULL)
  data.frame(codigo_B = sin_par$codigo[i], codigo_A = cand[h == 1], escuela = sin_par$escuela[i],
             stringsAsFactors = FALSE)
}))
if (is.null(pares)) pares <- data.frame(codigo_B = character(0), codigo_A = character(0), escuela = character(0))
unico <- function(x) !(duplicated(x) | duplicated(x, fromLast = TRUE))
pares$pareja_unica <- unico(pares$codigo_B) & unico(pares$codigo_A)
enlace <- pares[pares$pareja_unica, ]

b$codigo_A <- ifelse(b$codigo %in% A$codigo, b$codigo, enlace$codigo_A[match(b$codigo, enlace$codigo_B)])
b$enlace <- ifelse(b$codigo %in% A$codigo, "exacto", ifelse(is.na(b$codigo_A), "sin A", "un carácter"))
deA <- A[match(b$codigo_A, A$codigo), c("items_respondidos", "prueba_valida", "prueba_completa", "A", "fecha")]
rownames(deA) <- NULL
m <- cbind(b[c("codigo", "codigo_A", "enlace", "escuela", "grupo", "B", "sin_variabilidad", "timestamp")], deA)
rownames(m) <- NULL
m$prueba_valida[is.na(m$prueba_valida)] <- FALSE

cat("\n================= Enlace con la muestra analítica de B (n = ", nrow(b), ") =================\n", sep = "")
cat("Por código exacto:", sum(m$enlace == "exacto"),
    "| por un carácter (misma escuela, pareja única):", sum(m$enlace == "un carácter"),
    "| sin Sección A:", sum(m$enlace == "sin A"), "\n")
cat("Parejas por un carácter en todo T0:", nrow(enlace),
    "| descartadas por no ser únicas:", sum(!pares$pareja_unica), "\n")
cat("Enlazados con prueba de A no válida:", sum(m$enlace != "sin A" & !m$prueba_valida),
    "| muestra del análisis (prueba válida):", sum(m$prueba_valida), "\n")
an <- m[m$prueba_valida, ]
cat("Fechas de aplicación en la muestra del análisis: A del", format(min(an$fecha, na.rm = TRUE)), "al",
    format(max(an$fecha, na.rm = TRUE)),
    "| B del", min(substr(an$timestamp, 1, 10)), "al", max(substr(an$timestamp, 1, 10)), "\n")

## ─────────────────────────────────────────────────────────────────────────────
## 4. SELECCIÓN: B de los cadetes con y sin prueba válida de A
## ─────────────────────────────────────────────────────────────────────────────
g1 <- m$B[m$prueba_valida]; g0 <- m$B[!m$prueba_valida]
dt_comb <- sqrt(((length(g1) - 1) * var(g1) + (length(g0) - 1) * var(g0)) / (length(g1) + length(g0) - 2))
seleccion <- data.frame(grupo = c("Con prueba válida de A", "Sin prueba válida de A"),
                        n = c(length(g1), length(g0)), media_B = c(mean(g1), mean(g0)),
                        dt_B = c(sd(g1), sd(g0)))
seleccion$d_estandarizada <- c((mean(g1) - mean(g0)) / dt_comb, NA)
cat("\n================= Selección (puntuación de B) =================\n")
print(cbind(seleccion[1:2], round(seleccion[3:5], 3)), row.names = FALSE)

## ─────────────────────────────────────────────────────────────────────────────
## 5. CORRELACIONES
## ─────────────────────────────────────────────────────────────────────────────
# IC 95 % con la z de Fisher. Pearson: EE = 1/sqrt(n - 3 - k), con k variables
# parcializadas (en el análisis dentro de las escuelas, k = escuelas - 1).
# Spearman: EE de Bonett y Wright (2000), sqrt((1 + r^2/2)/(n - 3)).
correlacion <- function(x, y, metodo = "pearson", k = 0) {
  ok <- complete.cases(x, y); n <- sum(ok)
  r  <- cor(x[ok], y[ok], method = metodo)
  ee <- if (metodo == "spearman") sqrt((1 + r^2 / 2) / (n - 3)) else 1 / sqrt(n - 3 - k)
  z  <- atanh(r)
  c(n = n, r = r, ic95_inf = tanh(z - qnorm(.975) * ee), ic95_sup = tanh(z + qnorm(.975) * ee))
}
decision <- function(inf, sup, r) {
  if (sup < 0) "No apoyada (relación negativa)"
  else if (inf <= 0) "No apoyada (el intervalo incluye 0)"
  else if (r > .40) "Relación más fuerte de lo esperado (r > .40)"
  else "Apoyada (positiva y modesta)"
}
centrar <- function(y, g) y - ave(y, g)

filas <- list(
  "Principal (Pearson)"            = correlacion(an$A, an$B),
  "Spearman"                       = correlacion(an$A, an$B, "spearman"),
  "S1 sin variabilidad nula en B"  = with(an[!an$sin_variabilidad, ], correlacion(A, B)),
  "Solo pruebas completas de A"    = with(an[an$prueba_completa, ], correlacion(A, B)),
  "Dentro de las escuelas"         = correlacion(centrar(an$A, an$escuela), centrar(an$B, an$escuela),
                                                 k = length(unique(an$escuela)) - 1),
  "Sin UPMA"                       = with(an[an$escuela != "UPMA", ], correlacion(A, B))
)
res <- data.frame(analisis = names(filas), do.call(rbind, filas), row.names = NULL)
res$decision <- mapply(decision, res$ic95_inf, res$ic95_sup, res$r)

cat("\n================= Relación entre B y A en T0 =================\n")
print(cbind(res["analisis"], n = res$n, round(res[c("r", "ic95_inf", "ic95_sup")], 3),
            decision = res$decision), row.names = FALSE)
cat("\nCriterio (anexo 1): apoyada si el límite inferior es mayor que 0 y r no supera .40.\n")
cat(if (all(res$decision == res$decision[1]))
  "Las conclusiones son robustas: los cinco análisis de sensibilidad llevan a la misma decisión.\n"
  else "Alguna decisión cambia en los análisis de sensibilidad: se informan todos.\n")

# Informativo: corrección por atenuación
fia08 <- read.csv("salidas/08_fiabilidad.csv", stringsAsFactors = FALSE)
omega_B <- fia08$omega_categorico[fia08$toma == "T0" & fia08$analisis == "Principal" & fia08$escala == "Total"]
stopifnot(length(omega_B) == 1)
alfa_A <- suppressMessages(suppressWarnings(
  psych::alpha(as.data.frame(item_A[an$codigo_A, ]), check.keys = FALSE, warnings = FALSE)$total$raw_alpha))
r_corr <- res$r[1] / sqrt(omega_B * alfa_A)
cat("\nInformativo: correlación corregida por atenuación =", round(r_corr, 3),
    "(ω categórico de B en T0 =", round(omega_B, 3), "| α de A en la muestra del análisis =",
    round(alfa_A, 3), ")\n")

cat("\nDescriptivos en la muestra del análisis (n =", nrow(an), "):\n")
desc <- data.frame(puntuacion = c("B (1 a 5)", "A (0 a 3)"),
                   media = c(mean(an$B), mean(an$A)), dt = c(sd(an$B), sd(an$A)),
                   minimo = c(min(an$B), min(an$A)), maximo = c(max(an$B), max(an$A)))
print(cbind(desc[1], round(desc[-1], 3)), row.names = FALSE)

## ─────────────────────────────────────────────────────────────────────────────
## 6. FIGURA Y GUARDAR
## ─────────────────────────────────────────────────────────────────────────────
ok_png <- tryCatch({
  png(paste0("salidas/09_dispersion", SUFIJO, ".png"), width = 1400, height = 1200, res = 200)
  set.seed(14500)
  plot(an$A, jitter(an$B, amount = .02), pch = 16, cex = .6, col = grDevices::adjustcolor("black", .45),
       xlab = "Sección A (media por celda, 0 a 3)", ylab = "Sección B (media de los 31 ítems, 1 a 5)",
       main = "Disposición y habilidad de pensamiento crítico (T0)", xlim = c(0, 3), ylim = c(1, 5))
  abline(lm(B ~ A, data = an), lwd = 2)
  dev.off(); TRUE
}, error = function(e) { cat("No se pudo crear el gráfico:", conditionMessage(e), "\n"); FALSE })

write.csv(cbind(res, r_corregida_atenuacion = c(r_corr, rep(NA, nrow(res) - 1)),
                omega_B = c(omega_B, rep(NA, nrow(res) - 1)), alfa_A = c(alfa_A, rep(NA, nrow(res) - 1))),
          paste0("salidas/09_relacion_A", SUFIJO, ".csv"), row.names = FALSE, fileEncoding = "UTF-8")
write.csv(pares, paste0("salidas/09_enlace_A", SUFIJO, ".csv"), row.names = FALSE, fileEncoding = "UTF-8")
write.csv(seleccion, paste0("salidas/09_seleccion", SUFIJO, ".csv"), row.names = FALSE, fileEncoding = "UTF-8")
write.csv(m[c("codigo", "codigo_A", "enlace", "escuela", "grupo", "B", "sin_variabilidad",
              "items_respondidos", "prueba_valida", "prueba_completa", "A")],
          paste0("salidas/09_puntuaciones", SUFIJO, ".csv"), row.names = FALSE, fileEncoding = "UTF-8")
cat("\nGuardado en salidas/: 09_relacion_A, 09_enlace_A, 09_seleccion y 09_puntuaciones",
    if (ok_png) "y 09_dispersion" else "", "con el sufijo", if (nzchar(SUFIJO)) SUFIJO else "(ninguno)", "\n")
sessionInfo()
