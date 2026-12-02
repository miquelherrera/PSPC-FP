###############################################################################
# PSPC-FP · SECCIÓN B · CONTRASTE ANIDADO SOBRE LA ESTRUCTURA A (24 ítems)
#
# Pregunta: ¿los 4 factores de la Estructura A se justifican frente a
# alternativas más simples (3F, 2F, 1F) sobre sus propios 24 ítems?
#
# 100% determinista salvo la división muestral (semilla 14500).
#
# REGLAS (idénticas al script de derivación, declaradas a priori):
#  R4. Fusión mecánica: en cada nivel se fusiona el par de factores con la
#      correlación latente más alta del modelo anterior.
#  R5. Se prefiere el modelo con menos factores salvo que el de más factores
#      lo supere en DCFI >= .01 (Cheung & Rensvold, 2002).
#  R6. La decisión se toma sobre n completo; la submuestra de validación
#      arbitra solo si KMO >= .70 y el modelo pasa post-check.
###############################################################################

pkgs <- c("psych","careless","lavaan")
inst <- pkgs[!(pkgs %in% installed.packages()[,"Package"])]
if (length(inst)) install.packages(inst)
invisible(lapply(pkgs, library, character.only=TRUE))

SEED <- 14500
dat <- read.csv("Consolidado_RepilotoC2_COMPLETO.csv",
                fileEncoding="UTF-8-BOM", stringsAsFactors=FALSE, check.names=FALSE)

items_B <- c("BI1","BI2","BI3","BI4","BI5","BI6",
             "BII1","BII2","BII3","BII4","BII5","BII6",
             "BIII1","BIII2","BIII3","BIII4","BIII5","BIII6",
             "BIV1","BIV2","BIV3","BIV4","BIV5","BIV6",
             "BV1","BV2","BV3","BV4","BV5","BV6",
             "BVI1","BVI2","BVI3","BVI4","BVI5","BVI6",
             "BVII1","BVII2","BVII3","BVII4","BVII5","BVII6")

# Estructura A (24 ítems) tal como fue construida y verificada
estructura_A <- list(
  F1_Curiosidad = c("BI1","BI2","BI4","BI5","BI6","BII3"),
  F2_Apertura   = c("BII4","BII5","BII6","BIII2","BIII3","BIII5"),
  F3_Rigor      = c("BV4","BVI1","BVI3","BVI6","BVII3","BVII4"),
  F4_Confianza  = c("BVI2","BVI5","BVII1","BVII2","BVII5","BVII6")
)
items_24 <- unlist(estructura_A, use.names=FALSE)

## PASO 0 · Depuración (protocolo fijado) ─────────────────────────────────────
B <- dat[, items_B]
B[] <- lapply(B, function(x) suppressWarnings(as.numeric(x)))
ls_idx  <- careless::longstring(B)
irv_idx <- careless::irv(B)
mah <- rep(NA_real_, nrow(B)); cc <- complete.cases(B)
mah[cc] <- careless::mahad(B[cc,], flag=FALSE, plot=FALSE)
ctrl <- abs(suppressWarnings(as.numeric(dat$control_atencion)) -
            suppressWarnings(as.numeric(dat$control_esperado)))
dur  <- suppressWarnings(as.numeric(dat$duracion_seg))
flags <- rowSums(cbind(ls_idx>=20,
                        irv_idx < quantile(irv_idx,.05,na.rm=TRUE),
                        !is.na(mah) & mah > qchisq(.999, ncol(B)),
                        !is.na(ctrl) & ctrl>=2,
                        !is.na(dur) & dur < quantile(dur,.05,na.rm=TRUE)), na.rm=TRUE)
keep <- flags < 2
Bclean <- B[keep,]; datclean <- dat[keep,]
cat(sprintf("PASO 0 · n analítico: %d\n\n", nrow(Bclean)))

B24 <- Bclean[, items_24]
for (cl in names(B24)) B24[[cl]] <- ordered(B24[[cl]])

## Funciones ──────────────────────────────────────────────────────────────────
fit_est <- function(est, datos) {
  mod <- paste(sapply(names(est), function(f)
    paste0(f," =~ ",paste(est[[f]],collapse=" + "))), collapse="\n")
  tryCatch(lavaan::cfa(mod, data=datos, estimator="WLSMV",
                       ordered=names(datos), std.lv=TRUE),
           error=function(e) NULL)
}
fm_of <- function(fit) if (is.null(fit)||!lavaan::lavInspect(fit,"converged")) NULL else
  lavaan::fitMeasures(fit, c("cfi.scaled","tli.scaled","rmsea.scaled","srmr"))

## PASO 1 · Secuencia anidada 4F → 3F → 2F → 1F ──────────────────────────────
cat("PASO 1 · Secuencia anidada sobre los 24 ítems de la Estructura A:\n")
resultados <- list()
est_actual <- estructura_A
repeat {
  nombre <- sprintf("%dF", length(est_actual))
  fit <- fit_est(est_actual, B24)
  fm  <- fm_of(fit)
  co  <- NULL
  if (is.null(fm)) {
    cat(sprintf("  %s: NO CONVERGIÓ\n", nombre))
  } else {
    postok <- tryCatch(lavaan::lavInspect(fit,"post.check"), error=function(e) FALSE)
    cat(sprintf("  %s: CFI=%.3f TLI=%.3f RMSEA=%.3f SRMR=%.3f%s\n",
                nombre, fm[1], fm[2], fm[3], fm[4],
                ifelse(postok,""," [post-check FALLIDO]")))
    if (length(est_actual) > 1) {
      std <- lavaan::standardizedSolution(fit)
      co <- std[std$op=="~~" & std$lhs!=std$rhs &
                std$lhs %in% names(est_actual) & std$rhs %in% names(est_actual),]
      for (i in seq_len(nrow(co)))
        cat(sprintf("      %s~~%s: %.3f%s\n", co$lhs[i], co$rhs[i], co$est.std[i],
                    ifelse(abs(co$est.std[i])>=.95," <<<","")))
    }
  }
  resultados[[nombre]] <- list(fm=fm, estructura=est_actual)
  if (length(est_actual) == 1) break
  # Fusión mecánica del par más correlacionado (R4)
  if (!is.null(co) && nrow(co) > 0) {
    par <- co[which.max(abs(co$est.std)),]
    f1 <- par$lhs; f2 <- par$rhs
    cat(sprintf("      → Fusión: %s + %s (r=%.3f)\n", f1, f2, par$est.std))
  } else {
    ns <- names(est_actual); f1 <- ns[1]; f2 <- ns[2]
    cat(sprintf("      → Fusión por defecto (no conv.): %s + %s\n", f1, f2))
  }
  nueva <- est_actual
  nueva[[paste0(f1,"_",f2)]] <- c(nueva[[f1]], nueva[[f2]])
  nueva[[f1]] <- NULL; nueva[[f2]] <- NULL
  est_actual <- nueva
}

## PASO 2 · Decisión por DCFI (R5) ────────────────────────────────────────────
cat("\nPASO 2 · Decisión (preferir menos factores salvo DCFI >= .01):\n")
nm <- names(resultados)
for (i in seq_len(length(nm)-1)) {
  a <- resultados[[nm[i]]]$fm; b <- resultados[[nm[i+1]]]$fm
  if (!is.null(a) && !is.null(b)) {
    d <- a["cfi.scaled"] - b["cfi.scaled"]
    cat(sprintf("  DCFI(%s - %s) = %+.3f → %s\n", nm[i], nm[i+1], d,
                ifelse(d >= .01,
                       sprintf("%s SE JUSTIFICA sobre %s", nm[i], nm[i+1]),
                       sprintf("%s no mejora sustantivamente a %s", nm[i], nm[i+1]))))
  }
}

## PASO 3 · Robustez condicionada en submuestra (R6) ──────────────────────────
set.seed(SEED)
esc <- as.character(datclean$escuela); esc[is.na(esc)|esc==""] <- "S"
sx  <- as.character(datclean$sexo);    sx[is.na(sx)|sx==""]   <- "S"
estr <- paste(esc, sx, sep="_")
gr <- rep(NA_character_, nrow(Bclean))
for (e in unique(estr)) {
  i <- sample(which(estr==e)); m <- floor(length(i)/2)
  if (length(i)>=2) { gr[i[1:m]]<-"cal"; gr[i[(m+1):length(i)]]<-"val" }
  else gr[i] <- sample(c("cal","val"),1)
}
Bval <- Bclean[gr=="val", items_24]
kmo_val <- psych::KMO(psych::polychoric(Bval)$rho)$MSA
cat(sprintf("\nPASO 3 · KMO validación (n=%d): %.3f\n", nrow(Bval), kmo_val))
if (kmo_val >= .70) {
  for (cl in names(Bval)) Bval[[cl]] <- ordered(Bval[[cl]])
  for (nombre in names(resultados)) {
    fitv <- fit_est(resultados[[nombre]]$estructura, Bval)
    fmv <- fm_of(fitv)
    postv <- if(!is.null(fitv)) tryCatch(lavaan::lavInspect(fitv,"post.check"),
                                          error=function(e) FALSE) else FALSE
    if (!is.null(fmv))
      cat(sprintf("  %s (validación): CFI=%.3f RMSEA=%.3f%s\n",
                  nombre, fmv[1], fmv[3],
                  ifelse(postv,""," [post-check FALLIDO — no arbitra]")))
    else cat(sprintf("  %s (validación): no convergió — no arbitra\n", nombre))
  }
} else cat("  KMO < .70: la submuestra no arbitra.\n")

## PASO 4 · Fiabilidad de las estructuras candidatas ──────────────────────────
cat("\nPASO 4 · Fiabilidad de cada estructura de la secuencia:\n")
for (nombre in names(resultados)) {
  est <- resultados[[nombre]]$estructura
  cat(sprintf("  %s:\n", nombre))
  for (f in names(est)) {
    a <- psych::alpha(Bclean[,est[[f]]], check.keys=FALSE, warnings=FALSE)$total$raw_alpha
    cat(sprintf("    %-28s k=%-2d alfa=%.3f\n", f, length(est[[f]]), a))
  }
}
cat(sprintf("  TOTAL 24 ítems: alfa=%.3f\n",
    psych::alpha(Bclean[,items_24],check.keys=FALSE,warnings=FALSE)$total$raw_alpha))

cat("\n===== FIN CONTRASTE ANIDADO ESTRUCTURA A =====\n")
