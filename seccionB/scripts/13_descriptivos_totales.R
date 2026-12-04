###############################################################################
# PSPC-FP · Cohorte 15
# 13_descriptivos_totales.R
#
# Descriptivos de la puntuación total de cada sección en cada medición, para la
# tabla de casos y muestras del artículo. No estima modelos ni toma decisiones.
#
#   Sección A: pruebas válidas (al menos 15 de 18 ítems); media por celda (0 a 3)
#     con las notas del modelo de validación cruzada anidada, como en los
#     guiones 09 y 11.
#   Sección B: muestra analítica (salidas/datos_01.rds); media de los 31 ítems
#     respondidos (1 a 5), como en los guiones 02 y 09.
#   Sección C: los 209 aspirantes de C_puntuaciones.csv; media por celda (0 a 3).
#
# Entrada: datos/t0_calificado_anidado.csv, t0_calificacion_ai2.csv,
#          t1_calificado_anidado.csv, t1_calificacion_ai2.csv, C_puntuaciones.csv
#          y salidas/datos_01.rds
# Salida:  salidas/13_descriptivos_totales.csv
# Solo usa R base. Se ejecuta en el proyecto de R de la Sección B.
###############################################################################

rm(list = ls())
DIMS <- c("claridad", "evidencia", "supuestos", "alternativas", "razonamiento", "metacognicion")
leer_csv <- function(f) {
  ruta <- file.path("datos", f)
  if (!file.exists(ruta)) stop("Falta ", ruta)
  read.csv(ruta, fileEncoding = "UTF-8-BOM", stringsAsFactors = FALSE, check.names = FALSE,
           na.strings = c("", "NA", "NaN"))
}
es_verdad <- function(x) toupper(trimws(as.character(x))) == "TRUE"
fila <- function(seccion, toma, muestra, x) data.frame(
  seccion = seccion, toma = toma, muestra = muestra, n = length(x), media = mean(x), dt = sd(x),
  minimo = min(x), maximo = max(x), stringsAsFactors = FALSE)

## Sección A (igual que los guiones 09 y 11)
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
a0 <- total_A("T0"); a1 <- total_A("T1")

## Sección B (muestra analítica)
datos <- readRDS("salidas/datos_01.rds")
b0 <- rowMeans(datos$t0[datos$ITEMS], na.rm = TRUE)
b1 <- rowMeans(datos$t1[datos$ITEMS], na.rm = TRUE)

## Sección C
pc <- leer_csv("C_puntuaciones.csv")
c1 <- as.numeric(pc$media_celda)

tabla <- rbind(fila("A", "T0", "pruebas_validas", a0), fila("A", "T1", "pruebas_validas", a1),
               fila("B", "T0", "muestra_analitica", b0), fila("B", "T1", "muestra_analitica", b1),
               fila("C", "T1", "pruebas_validas", c1))

ESPERADO <- c(661, 318, 627, 310, 209)
if (!all(tabla$n == ESPERADO))
  cat("AVISO: los n no coinciden con los del manuscrito (", paste(ESPERADO, collapse = ", "),
      "). Anótalo y avísame antes de usar los resultados.\n")
cat("\n================= Puntuación total por sección y medición =================\n")
imp <- tabla; imp[5:8] <- round(imp[5:8], 3)
print(imp, row.names = FALSE)
cat("\nEscalas: Secciones A y C, de 0 a 3 (media por celda); Sección B, de 1 a 5 (media de los ítems).\n")
dir.create("salidas", showWarnings = FALSE)
write.csv(tabla, "salidas/13_descriptivos_totales.csv", row.names = FALSE, fileEncoding = "UTF-8")
cat("Guardado en salidas/13_descriptivos_totales.csv\n")
