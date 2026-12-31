clear all
set more off
display "VERSION " c(stata_version) " " "SE=" c(SE) " MP=" c(MP) " " c(born_date)
import delimited using nhanes.csv, clear asdouble
egen cluster = group(h psu)
svyset cluster [pweight=weight], strata(h)
timer clear
timer on 1
quietly svy: regress female age10
timer off 1
timer list 1
scalar elapsed = r(t1)*1000
matrix V = e(V)
file open result using stata.txt, write replace
file write result %24.17g (elapsed) " " %24.17g (_b[_cons]) " " %24.17g (_b[age10]) " " %24.17g (_se[_cons]) " " %24.17g (_se[age10]) " " %24.17g (V[1,2]) " " %12.0f (e(N)) _n
file close result
