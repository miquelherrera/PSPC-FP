###############################################################################
# PSPC-FP · Sección B · Estudio principal (Cohorte 15)
# 10_edad_fechas.R  (versión 2, 21 de noviembre de 2026)
#
# Datos del apartado de participantes del artículo:
#   1. Cotejo de la edad declarada entre T0 y T1 en los cadetes que
#      respondieron la Sección B en las dos tomas (bases consolidadas, guion 00).
#   2. Edad declarada (cadetes con dato, media, desviación típica y rango) en
#      las muestras analíticas de la Sección B en T0 y T1 (guion 01), en total
#      y por sexo.
#   3. Fechas de aplicación (primera y última) de la Sección B en T0 y T1, en
#      total y por escuela.
#   4. Si está datos/t1_calificado.csv (salida del pipeline de la Sección A
#      para T1): fechas de aplicación de la Sección A en T1, en total y por
#      escuela, y cadetes por sexo.
#   5. Si está datos/C_consolidado.csv (salida de 01_consolidar.R del
#      proyecto PSPC_SeccionC): fechas de aplicación de la Sección C, en
#      total y por escuela, y cadetes por sexo en la muestra analítica.
#
# Reglas declaradas antes de la corrida:
#   - La edad es la que el cadete declaró en el formulario (columna edad).
#   - Una edad menor de 18 años es un error de registro, porque el ingreso a la
#     Policía exige 18 años, y se trata como dato ausente (decisión de Miguel,
#     21 de noviembre de 2026). El resumen informa cuántas hay en cada muestra.
#   - En el cotejo entre tomas se espera la misma edad o un año más en T1
#     (cumpleaños entre las dos tomas). Se listan los cadetes con otra
#     diferencia y los que tienen alguna edad ausente o menor de 18, junto con
#     la edad de la otra toma. El guion no sustituye ninguna edad.
#   - La fecha son los diez primeros caracteres del timestamp (AAAA-MM-DD).
#   - En la Sección A, la fecha de cada cadete se toma de su primera fila
#     respondida, como en el guion 09.
#   - En las Secciones A y C, el sexo se asigna por escuela con la regla del
#     guion 00 (las escuelas están segregadas por sexo).
#
# Entrada: salidas/datos_00.rds, salidas/datos_01.rds y, si existen,
#          datos/t1_calificado.csv y datos/C_consolidado.csv
# Salida:  salidas/10_edad_fechas.txt (copia de lo que sale en consola)
# Solo usa R base.
###############################################################################

rm(list = ls())
base  <- readRDS("salidas/datos_00.rds")
datos <- readRDS("salidas/datos_01.rds")
stopifnot(nrow(base$t0) == 669, nrow(base$t1) == 325,
          !anyDuplicated(base$t0$codigo), !anyDuplicated(base$t1$codigo),
          nrow(datos$t0) == 627, nrow(datos$t1) == 310)

con <- file("salidas/10_edad_fechas.txt", open = "wt", encoding = "UTF-8")
sink(con, split = TRUE)

EDAD_MIN <- 18
a_num <- function(e) suppressWarnings(as.numeric(e))
es_valida <- function(e) !is.na(e) & e >= EDAD_MIN

# Regla del guion 00: escuelas de mujeres (en la Sección A, la escuela de
# Cuenca figura como «Cuenca»; es Froilán Jiménez Granda, como en el guion 09)
ESC_MUJERES <- c("Atahualpa", "Chambo", "Froilán Jiménez Granda", "Cuenca",
                 "San Miguel", "San Pablo del Lago", "Tambillo")
sexo_por_escuela <- function(escuela) {
  ifelse(grepl(paste(ESC_MUJERES, collapse = "|"), escuela), "Mujer", "Hombre")
}

## ─────────────────────────────────────────────────────────────────────────────
## 1. COTEJO DE LA EDAD ENTRE T0 Y T1
## ─────────────────────────────────────────────────────────────────────────────
e0 <- data.frame(codigo = base$t0$codigo, escuela = base$t0$escuela,
                 edad_T0 = a_num(base$t0$edad), stringsAsFactors = FALSE)
e1 <- data.frame(codigo = base$t1$codigo, edad_T1 = a_num(base$t1$edad),
                 stringsAsFactors = FALSE)
v <- merge(e0, e1, by = "codigo")
stopifnot(nrow(v) == 282)
v$diferencia <- v$edad_T1 - v$edad_T0
ambas <- es_valida(v$edad_T0) & es_valida(v$edad_T1)
CLASES <- c("misma edad", "un año más en T1", "otra diferencia",
            "edad ausente o menor de 18 en alguna toma")
v$clase <- ifelse(!ambas, CLASES[4],
           ifelse(v$diferencia == 0, CLASES[1],
           ifelse(v$diferencia == 1, CLASES[2], CLASES[3])))

cat("\n================= Cotejo de la edad entre T0 y T1 (bases consolidadas de la Sección B) =================\n")
cat("Cadetes con T0 y T1:", nrow(v), "\n\n")
print(table(factor(v$clase, levels = CLASES), dnn = NULL))

columnas <- c("codigo", "escuela", "edad_T0", "edad_T1")
otra <- v[v$clase == CLASES[3], columnas]
cat("\nCadetes con otra diferencia:\n")
if (nrow(otra)) print(otra[order(otra$codigo), ], row.names = FALSE) else cat("ninguno\n")
inval <- v[v$clase == CLASES[4], columnas]
cat("\nCadetes con alguna edad ausente o menor de 18 (NA = sin dato):\n")
if (nrow(inval)) print(inval[order(inval$codigo), ], row.names = FALSE) else cat("ninguno\n")

menores_una_toma <- function(d, toma) {
  d <- d[!d$codigo %in% v$codigo, ]
  e <- a_num(d$edad)
  m <- d[!is.na(e) & e < EDAD_MIN, c("codigo", "escuela", "edad")]
  if (nrow(m)) cbind(toma = toma, m[order(m$codigo), ]) else NULL
}
m <- rbind(menores_una_toma(base$t0, "T0"), menores_una_toma(base$t1, "T1"))
cat("\nCadetes de una sola toma con edad menor de 18:\n")
if (!is.null(m)) print(m, row.names = FALSE) else cat("ninguno\n")

## ─────────────────────────────────────────────────────────────────────────────
## 2. EDAD EN LAS MUESTRAS ANALÍTICAS
## ─────────────────────────────────────────────────────────────────────────────
resumen_edad <- function(e, muestra, grupo) {
  e <- a_num(e)
  menor <- !is.na(e) & e < EDAD_MIN
  e[menor] <- NA
  ok <- !is.na(e)
  data.frame(muestra = muestra, grupo = grupo, cadetes = length(e),
             menor_18 = sum(menor), con_edad = sum(ok),
             media = if (any(ok)) mean(e[ok]) else NA_real_,
             dt = if (sum(ok) > 1) sd(e[ok]) else NA_real_,
             minimo = if (any(ok)) min(e[ok]) else NA_real_,
             maximo = if (any(ok)) max(e[ok]) else NA_real_)
}
edad <- do.call(rbind, lapply(c("T0", "T1"), function(tm) {
  d <- if (tm == "T0") datos$t0 else datos$t1
  rbind(resumen_edad(d$edad, tm, "Total"),
        do.call(rbind, lapply(sort(unique(d$sexo)), function(s)
          resumen_edad(d$edad[d$sexo == s], tm, s))))
}))
cat("\n================= Edad declarada (muestras analíticas de la Sección B) =================\n")
cat("Las edades menores de 18 (columna menor_18) se tratan como dato ausente.\n\n")
print(cbind(edad[c("muestra", "grupo", "cadetes", "menor_18", "con_edad")],
            round(edad[c("media", "dt")], 2), edad[c("minimo", "maximo")]),
      row.names = FALSE)

## ─────────────────────────────────────────────────────────────────────────────
## 3. FECHAS DE LA SECCIÓN B
## ─────────────────────────────────────────────────────────────────────────────
rango_fechas <- function(f, etiqueta) {
  f <- as.Date(substr(f, 1, 10))
  data.frame(grupo = etiqueta, cadetes = length(f), con_fecha = sum(!is.na(f)),
             primera = if (any(!is.na(f))) format(min(f, na.rm = TRUE)) else NA,
             ultima  = if (any(!is.na(f))) format(max(f, na.rm = TRUE)) else NA)
}
fechas_por_escuela <- function(f, escuela) {
  rbind(rango_fechas(f, "Total"),
        do.call(rbind, lapply(sort(unique(escuela)), function(e)
          rango_fechas(f[escuela == e], e))))
}
for (tm in c("T0", "T1")) {
  d <- if (tm == "T0") datos$t0 else datos$t1
  cat("\n================= Fechas de aplicación de la Sección B,", tm, "=================\n")
  print(fechas_por_escuela(d$timestamp, d$escuela), row.names = FALSE)
}

## ─────────────────────────────────────────────────────────────────────────────
## 4. FECHAS DE LA SECCIÓN A EN T1 (opcional)
## ─────────────────────────────────────────────────────────────────────────────
ruta_A <- file.path("datos", "t1_calificado.csv")
if (file.exists(ruta_A)) {
  a <- read.csv(ruta_A, fileEncoding = "UTF-8-BOM", stringsAsFactors = FALSE,
                check.names = FALSE, na.strings = c("", "NA", "NaN"))
  a$en_blanco <- toupper(trimws(as.character(a$en_blanco))) == "TRUE"
  fila1 <- a[!a$en_blanco, ]
  fila1 <- fila1[!duplicated(fila1$codigo), ]
  cat("\n================= Fechas de aplicación de la Sección A, T1 =================\n")
  print(fechas_por_escuela(fila1$timestamp, fila1$escuela), row.names = FALSE)
  cat("\nCadetes de la Sección A en T1 por sexo:\n")
  print(table(sexo_por_escuela(fila1$escuela)))
} else {
  cat("\nNo está datos/t1_calificado.csv: se omite la Sección A en T1.\n")
}

## ─────────────────────────────────────────────────────────────────────────────
## 5. SECCIÓN C (opcional)
## ─────────────────────────────────────────────────────────────────────────────
ruta_C <- file.path("datos", "C_consolidado.csv")
if (file.exists(ruta_C)) {
  cc <- read.csv(ruta_C, fileEncoding = "UTF-8-BOM", stringsAsFactors = FALSE,
                 check.names = FALSE, colClasses = "character")
  stopifnot(all(c("codigo", "escuela", "timestamp") %in% names(cc)))
  cat("\n================= Fechas de aplicación de la Sección C, T1 =================\n")
  print(fechas_por_escuela(cc$timestamp, cc$escuela), row.names = FALSE)
  cat("\nCadetes de la muestra analítica de la Sección C por sexo:\n")
  print(table(sexo_por_escuela(cc$escuela)))
} else {
  cat("\nNo está datos/C_consolidado.csv: se omite la Sección C.\n")
}

cat("\n")
print(sessionInfo())
sink()
close(con)
cat("Guardado: salidas/10_edad_fechas.txt\n")
