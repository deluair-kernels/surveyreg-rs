suppressPackageStartupMessages(library(survey))
d <- data.table::fread("nhanes.csv", data.table=FALSE, nThread=1)
design <- svydesign(ids=~psu, strata=~h, weights=~weight, nest=TRUE, data=d)
start <- proc.time()[["elapsed"]]
model <- svyglm(female ~ age10, design)
elapsed <- (proc.time()[["elapsed"]] - start) * 1000
V <- vcov(model)
cat(sprintf("%.17g", c(elapsed, coef(model), sqrt(diag(V)), V[1,2], nobs(model))), "\n")
