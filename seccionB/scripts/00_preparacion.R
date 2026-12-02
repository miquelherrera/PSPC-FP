###############################################################################
# PSPC-FP · Sección B · Estudio principal (Cohorte 15)
# 00_preparacion.R
#
# Lee los CSV consolidados de T0 y T1, fija las listas de ítems, asigna región
# y sexo con reglas declaradas, comprueba la integridad de los datos y guarda
# el objeto de trabajo para los guiones siguientes.
#
# Estructura de carpetas esperada (directorio de trabajo = carpeta del proyecto):
#   datos/SeccionB_T0_C15_consolidado.csv
#   datos/SeccionB_T1_C15_consolidado.csv
#   salidas/                      (se crea si no existe)
#
# Solo usa R base.
###############################################################################

rm(list = ls())
dir.create("salidas", showWarnings = FALSE)

# --- 1. Ítems de la versión 2.3 (31 ítems) ---------------------------------
ITEMS <- c("BI1","BI2","BI3","BI5","BI6",
           "BII1","BII2","BII3","BII5","BII6",
           "BIII3","BIII5",
           "BIV2","BIV3","BIV4","BIV5","BIV6",
           "BV1","BV2","BV3","BV4","BV5",
           "BVI1","BVI3","BVI4","BVI6",
           "BVII1","BVII3","BVII4","BVII5","BVII6")
CURIOSIDAD <- c("BI1","BI2","BI6","BII3")          # subescala de la derivación
ENMIENDA   <- c("BII6","BIII5","BVII6")            # enmienda a R3: solo puntúan en el total
GENERAL    <- setdiff(ITEMS, c(CURIOSIDAD, ENMIENDA))  # 24 ítems del factor general
stopifnot(length(ITEMS) == 31, length(GENERAL) == 24, !anyDuplicated(ITEMS))

# --- 2. Reglas declaradas para región y sexo --------------------------------
# Región: Costa por ubicación y cultura (Santo Domingo se cuenta como Costa).
COSTA <- c("Atahualpa", "Chone", "La Esperanza", "Santo Domingo")
# Las escuelas están segregadas por sexo; el sexo se asigna por escuela
# (en T1 no se preguntó; en T0 ya está corregido con esta misma regla).
ESC_MUJERES <- c("Atahualpa", "Chambo", "Froil\u00e1n Jim\u00e9nez Granda",  # Froilán Jiménez Granda
                 "San Miguel", "San Pablo del Lago", "Tambillo")

# --- 3. Lectura ---------------------------------------------------------------
leer <- function(archivo) {
  # Lectura en UTF-8 independiente de la configuración regional del equipo
  d <- read.csv(file.path("datos", archivo), colClasses = "character",
                encoding = "UTF-8", na.strings = c("", "NA"), check.names = FALSE)
  names(d)[1] <- "codigo"   # la primera columna es siempre el código (evita la marca BOM)
  stopifnot(names(d)[2] == "escuela")
  d[ITEMS] <- lapply(d[ITEMS], as.integer)
  d$edad         <- as.numeric(d$edad)
  d$duracion_seg <- as.numeric(d$duracion_seg)
  d$region <- ifelse(d$escuela %in% COSTA, "Costa", "Sierra")
  sexo_escuela <- ifelse(d$escuela %in% ESC_MUJERES, "Mujer", "Hombre")
  if ("sexo" %in% names(d)) {
    stopifnot(all(d$sexo == sexo_escuela))      # T0: debe coincidir ya
  }
  d$sexo <- sexo_escuela
  d
}
t0 <- leer("SeccionB_T0_C15_consolidado.csv")
t1 <- leer("SeccionB_T1_C15_consolidado.csv")

# --- 4. Comprobaciones de integridad ------------------------------------------
comprobar <- function(d, nombre, n_esperado) {
  cat("\n==", nombre, "==\n")
  stopifnot(nrow(d) == n_esperado)
  stopifnot(!anyDuplicated(d$codigo))
  v <- unlist(d[ITEMS])
  stopifnot(all(is.na(v) | v %in% 1:5))
  stopifnot(all(lengths(strsplit(d$orden_presentacion, "|", fixed = TRUE)) == 31))
  cat("Casos:", nrow(d), "\n")
  cat("Respuestas ausentes por caso:\n"); print(table(rowSums(is.na(d[ITEMS]))))
  cat("\nPor grupo:\n");  print(table(d$grupo))
  cat("\nPor región y sexo:\n"); print(table(d$region, d$sexo))
  cat("\nPor escuela:\n"); print(table(d$escuela))
}
comprobar(t0, "T0", 669)
comprobar(t1, "T1", 325)

vinculados <- intersect(t0$codigo, t1$codigo)
cat("\nCadetes con T0 y T1:", length(vinculados), "\n")
stopifnot(length(vinculados) == 282)

# --- 5. Guardar ----------------------------------------------------------------
saveRDS(list(t0 = t0, t1 = t1, ITEMS = ITEMS, CURIOSIDAD = CURIOSIDAD,
             ENMIENDA = ENMIENDA, GENERAL = GENERAL),
        "salidas/datos_00.rds")
cat("\nGuardado: salidas/datos_00.rds\n")
sessionInfo()
