###############################################################################
# PSPC-FP · Sección B · Estudio 2 (T0, Cohorte 15)
# 05_invarianza_T0.R
#
# Invarianza de medida en T0 por sexo y por región (plan preespecificado,
# apartado 4.3), sobre el modelo retenido por D1 en el guion 04 y con las
# categorías 1 a 3 fusionadas (apartado 3.1).
#
# Secuencia: configural, umbrales, cargas, interceptos y varianzas
# residuales (identificación de Wu y Estabrook, 2016). Con tres categorías,
# el paso de umbrales equivale al configural y no es contrastable.
# Interpretación: el sexo coincide con el tipo de escuela, y todas las
# mujeres de la Costa son de Atahualpa.
#
# Entrada: salidas/datos_01.rds, salidas/decisiones_04.rds,
#          funciones_estructura.R y funciones_invarianza.R
# Salidas: salidas/05_invarianza_T0.csv y salidas/invarianza_05.rds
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
cat("Modelo retenido en el 04:", dec04$retenido, "\n")

d3 <- tres_categorias(datos$t0, ITEMS)
d3[ITEMS] <- lapply(d3[ITEMS], ordered)

res_sexo   <- invarianza_grupos(dec04$sintaxis, d3, ITEMS, "sexo")
res_region <- invarianza_grupos(dec04$sintaxis, d3, ITEMS, "region")

tabla <- rbind(res_sexo$tabla, res_region$tabla)
cat("\n================= Resultados de invarianza (T0, tres categorías) =================\n")
num <- c("chisq.scaled", "df.scaled", "cfi.scaled", "rmsea.scaled", "srmr",
         "dCFI", "dRMSEA", "dchi", "ddf", "p")
print(cbind(tabla[c("grupo", "paso")], round(tabla[num], 3)), row.names = FALSE)
cat("\nDecisiones:\n")
for (i in seq_len(nrow(tabla))) {
  cat(sprintf("   %-7s %-12s %s%s\n", tabla$grupo[i], tabla$paso[i], tabla$decision[i],
              if (nzchar(tabla$liberados[i])) paste0(" | liberados: ", tabla$liberados[i]) else ""))
}
cat("\nÍndices robustos (informativos):\n")
print(cbind(tabla[c("grupo", "paso")], round(tabla[c("cfi.robust", "rmsea.robust")], 3)),
      row.names = FALSE)
notas <- tabla[nzchar(tabla$nota), c("grupo", "paso", "nota")]
if (nrow(notas)) {
  cat("\nAvisos de lavaan:\n")
  for (i in seq_len(nrow(notas))) cat("  ", notas$grupo[i], "·", notas$paso[i], ":", notas$nota[i], "\n")
}

write.csv(tabla, "salidas/05_invarianza_T0.csv", row.names = FALSE, fileEncoding = "UTF-8")
saveRDS(list(sexo = res_sexo, region = res_region), "salidas/invarianza_05.rds")
cat("\nGuardado: salidas/05_invarianza_T0.csv y salidas/invarianza_05.rds\n")
sessionInfo()
