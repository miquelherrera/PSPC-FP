###############################################################################
# PSPC-FP · SECCIÓN B · DERIVACIÓN AUTOMÁTICA + CONTRASTE DE MODELOS ANIDADOS
#
# Script 100% auditable. Componentes estocásticos: SOLO el análisis paralelo
# y la división muestral, ambos con semilla fija (14500). Todo lo demás
# (AFE oblimin, asignación, CFA, fiabilidad) es DETERMINISTA: la misma
# corrida en cualquier máquina produce exactamente los mismos números.
#
# REGLAS DECLARADAS A PRIORI (no se ajustan al ver resultados):
#  R1. Número de factores del AFE: el indicado por análisis paralelo.
#  R2. Asignación de ítems (mecánica, sin excepciones):
#      - Se asigna al factor de su carga máxima si |carga máx| >= .40
#        y ninguna otra carga alcanza |.30|.
#      - En cualquier otro caso el ítem queda EXCLUIDO.
#  R3. Factores con < 3 ítems asignados no entran al CFA (no identificables);
#      se reportan.
#  R4. Contraste anidado sobre la estructura derivada:
#      4F (o el nº que resulte) → 3F → 2F → 1F.
#      Fusión mecánica: en cada paso se fusiona el par de factores con la
#      correlación latente más alta del modelo anterior.
#  R5. Decisión entre modelos: se prefiere el de menos factores salvo que el
#      modelo con más factores lo supere en ΔCFI >= .01 (Cheung & Rensvold, 2002).
#  R6. La decisión se toma sobre n completo. La submuestra de validación se usa
#      como robustez SOLO si su KMO >= .70 y el modelo pasa post-check; si no,
#      se reporta y no arbitra.
###############################################################################

pkgs <- c("psych","careless","lavaan","GPArotation")
inst <- pkgs[!(pkgs %in% installed.packages()[,"Package"])]
if (length(inst)) install.packages(inst)
invisible(lapply(pkgs, library, character.only=TRUE))
cat("R:", R.version.string, "| psych:", as.character(packageVersion("psych")),
    "| lavaan:", as.character(packageVersion("lavaan")), "\n\n")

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

## ─────────────────────────────────────────────────────────────────────────────
## PASO 0 · DEPURACIÓN (determinista, protocolo fijado)
## ─────────────────────────────────────────────────────────────────────────────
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
cat(sprintf("PASO 0 · n analítico: %d (excluidos %d)\n\n", nrow(Bclean), sum(!keep)))

## ─────────────────────────────────────────────────────────────────────────────
## PASO 1 · NÚMERO DE FACTORES (R1)
## ─────────────────────────────────────────────────────────────────────────────
set.seed(SEED)
fp <- psych::fa.parallel(Bclean, fm="wls", fa="fa", cor="poly", n.iter=100)
K <- fp$nfact
cat(sprintf("PASO 1 · Análisis paralelo: %d factores → K = %d\n\n", fp$nfact, K))

## ─────────────────────────────────────────────────────────────────────────────
## PASO 2 · AFE DETERMINISTA (WLS, policórica, oblimin) Y ASIGNACIÓN MECÁNICA (R2)
## ─────────────────────────────────────────────────────────────────────────────
afe <- psych::fa(Bclean, nfactors=K, fm="wls", cor="poly", rotate="oblimin")
cargas <- as.data.frame(unclass(afe$loadings))
cat("PASO 2 · Matriz de cargas AFE (oblimin) — auditable:\n")
cat(sprintf("%-8s", "Ítem"))
for (f in colnames(cargas)) cat(sprintf("%9s", f))
cat("   Regla\n")

asign <- setNames(vector("list", K), colnames(cargas))
excluidos <- data.frame(item=character(), razon=character())
for (it in rownames(cargas)) {
  v <- as.numeric(cargas[it,]); names(v) <- colnames(cargas)
  o <- order(abs(v), decreasing=TRUE)
  vmax <- abs(v[o[1]]); v2 <- abs(v[o[2]]); fmax <- names(v)[o[1]]
  cat(sprintf("%-8s", it))
  for (f in colnames(cargas)) cat(sprintf("%9.3f", v[f]))
  if (vmax >= .40 && v2 < .30) {
    asign[[fmax]] <- c(asign[[fmax]], it)
    cat(sprintf("   → %s\n", fmax))
  } else if (vmax < .40) {
    excluidos <- rbind(excluidos, data.frame(item=it, razon=sprintf("carga máx %.3f < .40", vmax)))
    cat("   → EXCLUIDO (carga insuficiente)\n")
  } else {
    excluidos <- rbind(excluidos, data.frame(item=it, razon=sprintf("cruzada %.3f >= .30", v2)))
    cat("   → EXCLUIDO (carga cruzada)\n")
  }
}

cat("\nPASO 2 · Asignación resultante:\n")
for (f in names(asign))
  cat(sprintf("  %s (%d): %s\n", f, length(asign[[f]]),
              if(length(asign[[f]])==0) "—" else paste(asign[[f]], collapse=", ")))
cat(sprintf("  Excluidos (%d): %s\n", nrow(excluidos), paste(excluidos$item, collapse=", ")))

# R3: factores viables
fviables <- names(asign)[sapply(asign, length) >= 3]
cat(sprintf("\nPASO 2 · Factores viables (>=3 ítems): %s\n", paste(fviables, collapse=", ")))
estructura <- asign[fviables]
items_sel  <- unlist(estructura, use.names=FALSE)
cat(sprintf("PASO 2 · Estructura derivada: %d factores, %d ítems\n\n",
            length(estructura), length(items_sel)))
if (length(estructura) < 2) stop("Menos de 2 factores viables: revisar antes de continuar.")

## ─────────────────────────────────────────────────────────────────────────────
## PASO 3 · CONTRASTE DE MODELOS ANIDADOS (R4, R5) SOBRE n COMPLETO
## ─────────────────────────────────────────────────────────────────────────────
Bsel <- Bclean[, items_sel]
for (cl in names(Bsel)) Bsel[[cl]] <- ordered(Bsel[[cl]])

fit_estructura <- function(est, datos) {
  mod <- paste(sapply(names(est), function(f)
    paste0(f," =~ ",paste(est[[f]],collapse=" + "))), collapse="\n")
  tryCatch(lavaan::cfa(mod, data=datos, estimator="WLSMV",
                       ordered=names(datos), std.lv=TRUE),
           error=function(e) NULL)
}
fm_of <- function(fit) if (is.null(fit)||!lavaan::lavInspect(fit,"converged")) NULL else
  lavaan::fitMeasures(fit, c("cfi.scaled","tli.scaled","rmsea.scaled","srmr"))
max_cor <- function(fit) {
  std <- lavaan::standardizedSolution(fit)
  co <- std[std$op=="~~" & std$lhs!=std$rhs & std$lhs %in% names(estructura_actual),]
  co <- std[std$op=="~~" & std$lhs!=std$rhs,]
  co <- co[co$lhs != co$rhs & !grepl("^B", co$lhs),]
  if (nrow(co)==0) return(NULL)
  co[which.max(abs(co$est.std)), c("lhs","rhs","est.std")]
}

resultados <- list()
estructura_actual <- estructura
nivel <- length(estructura_actual)
cat("PASO 3 · Secuencia anidada de modelos:\n")
repeat {
  nombre <- sprintf("%dF", length(estructura_actual))
  fit <- fit_estructura(estructura_actual, Bsel)
  fm  <- fm_of(fit)
  if (is.null(fm)) {
    cat(sprintf("  %s: NO CONVERGIÓ\n", nombre))
    resultados[[nombre]] <- list(fm=NULL, estructura=estructura_actual)
  } else {
    postok <- tryCatch(lavaan::lavInspect(fit,"post.check"), error=function(e) FALSE)
    cat(sprintf("  %s: CFI=%.3f TLI=%.3f RMSEA=%.3f SRMR=%.3f%s\n",
                nombre, fm[1], fm[2], fm[3], fm[4],
                ifelse(postok,""," [post-check FALLIDO]")))
    # correlaciones interfactoriales
    if (length(estructura_actual) > 1) {
      std <- lavaan::standardizedSolution(fit)
      co <- std[std$op=="~~" & std$lhs!=std$rhs &
                std$lhs %in% names(estructura_actual) &
                std$rhs %in% names(estructura_actual),]
      for (i in seq_len(nrow(co)))
        cat(sprintf("      %s~~%s: %.3f%s\n", co$lhs[i], co$rhs[i], co$est.std[i],
                    ifelse(abs(co$est.std[i])>=.95," <<<","")))
    }
    resultados[[nombre]] <- list(fm=fm, estructura=estructura_actual,
                                  cor=if(length(estructura_actual)>1) co else NULL)
  }
  if (length(estructura_actual) == 1) break
  # R4: fusionar el par con correlación más alta
  if (!is.null(fm) && length(estructura_actual) > 1 && nrow(co) > 0) {
    par <- co[which.max(abs(co$est.std)),]
    f1 <- par$lhs; f2 <- par$rhs
    nuevo <- paste0(f1,"_",f2)
    cat(sprintf("      → Fusión siguiente: %s + %s (r=%.3f)\n", f1, f2, par$est.std))
    est_nueva <- estructura_actual
    est_nueva[[nuevo]] <- c(est_nueva[[f1]], est_nueva[[f2]])
    est_nueva[[f1]] <- NULL; est_nueva[[f2]] <- NULL
    estructura_actual <- est_nueva
  } else if (length(estructura_actual) > 1) {
    # si no convergió, fusionar los dos primeros por defecto (se reporta)
    ns <- names(estructura_actual)
    cat(sprintf("      → (no conv.) Fusión por defecto: %s + %s\n", ns[1], ns[2]))
    est_nueva <- estructura_actual
    est_nueva[[paste0(ns[1],"_",ns[2])]] <- c(est_nueva[[ns[1]]], est_nueva[[ns[2]]])
    est_nueva[[ns[1]]] <- NULL; est_nueva[[ns[2]]] <- NULL
    estructura_actual <- est_nueva
  }
}

# R5: decisión por ΔCFI
cat("\nPASO 3 · Decisión (R5: preferir menos factores salvo ΔCFI >= .01):\n")
nombres <- names(resultados)
for (i in seq_along(nombres)) {
  if (i == length(nombres)) break
  a <- resultados[[nombres[i]]]$fm; b <- resultados[[nombres[i+1]]]$fm
  if (!is.null(a) && !is.null(b)) {
    d <- a["cfi.scaled"] - b["cfi.scaled"]
    cat(sprintf("  ΔCFI(%s − %s) = %+.3f → %s\n", nombres[i], nombres[i+1], d,
                ifelse(d >= .01,
                       sprintf("%s se justifica sobre %s", nombres[i], nombres[i+1]),
                       sprintf("%s NO mejora sustantivamente a %s", nombres[i], nombres[i+1]))))
  }
}

## ─────────────────────────────────────────────────────────────────────────────
## PASO 4 · ROBUSTEZ CONDICIONADA EN SUBMUESTRA (R6)
## ─────────────────────────────────────────────────────────────────────────────
set.seed(SEED)
esc <- as.character(datclean$escuela); esc[is.na(esc)|esc==""] <- "S"
sx  <- as.character(datclean$sexo);    sx[is.na(sx)|sx==""]   <- "S"
est <- paste(esc, sx, sep="_")
gr <- rep(NA_character_, nrow(Bclean))
for (e in unique(est)) {
  i <- sample(which(est==e)); m <- floor(length(i)/2)
  if (length(i)>=2) { gr[i[1:m]]<-"cal"; gr[i[(m+1):length(i)]]<-"val" }
  else gr[i] <- sample(c("cal","val"),1)
}
Bval <- Bclean[gr=="val", items_sel]
kmo_val <- psych::KMO(psych::polychoric(Bval)$rho)$MSA
cat(sprintf("\nPASO 4 · KMO submuestra validación (n=%d): %.3f\n", nrow(Bval), kmo_val))
if (kmo_val >= .70) {
  for (cl in names(Bval)) Bval[[cl]] <- ordered(Bval[[cl]])
  for (nombre in names(resultados)) {
    estv <- resultados[[nombre]]$estructura
    fitv <- fit_estructura(estv, Bval)
    fmv <- fm_of(fitv)
    postv <- if(!is.null(fitv)) tryCatch(lavaan::lavInspect(fitv,"post.check"),
                                          error=function(e) FALSE) else FALSE
    if (!is.null(fmv))
      cat(sprintf("  %s (validación): CFI=%.3f RMSEA=%.3f%s\n",
                  nombre, fmv[1], fmv[3],
                  ifelse(postv,""," [post-check FALLIDO — no arbitra]")))
    else cat(sprintf("  %s (validación): no convergió — no arbitra\n", nombre))
  }
} else cat("  KMO < .70: la submuestra no arbitra (R6).\n")

## ─────────────────────────────────────────────────────────────────────────────
## PASO 5 · FIABILIDAD DE LA ESTRUCTURA DERIVADA
## ─────────────────────────────────────────────────────────────────────────────
cat("\nPASO 5 · Fiabilidad (estructura derivada, n completo):\n")
for (f in names(estructura)) {
  its <- estructura[[f]]
  a  <- psych::alpha(Bclean[,its], check.keys=FALSE, warnings=FALSE)$total$raw_alpha
  om <- tryCatch(psych::omega(Bclean[,its], nfactors=1, plot=FALSE, poly=TRUE)$omega.tot,
                 error=function(e) NA)
  cat(sprintf("  %-10s k=%-2d alfa=%.3f omega=%.3f\n", f, length(its), a, om))
}
cat(sprintf("  %-10s k=%-2d alfa=%.3f\n","TOTAL", length(items_sel),
    psych::alpha(Bclean[,items_sel],check.keys=FALSE,warnings=FALSE)$total$raw_alpha))

cat("\n===== FIN — la salida de esta corrida es la fuente única de la decisión =====\n")
