# surveyreg-rs

Complex survey estimation in Rust. The library and JSON/CSV command line use only the standard library and forbid unsafe code. They cover selected analyses from SAS/STAT SURVEYREG, SURVEYLOGISTIC, SURVEYPHREG and SURVEYFREQ. No SAS installation is required.

## Empirical results

The [data manifest](data/MANIFEST.md) lists the original releases, transformations and SHA-256 hashes. Full precision estimates are in [results.json](benchmarks/results.json).

| Sample and model | Estimate | Standard error |
|---|---:|---:|
| NHANES 1999–2018, intercept in female indicator regression | 0.47491649 | 0.00343319 |
| NHANES, coefficient per decade of age | 0.00992122 | 0.00073552 |
| Olmsted County flchain, Cox log hazard coefficient per year of age | 0.10852360 | 0.00222570 |

**NHANES.** Among 101,316 interviews the fitted female share increased by 0.9921 percentage points per decade of age (SE 0.0736 points). This is a pooled descriptive linear association with age capped at 80. The model uses interview weights, 301 masked PSUs nested in 148 strata, Taylor covariance and 153 design degrees of freedom. The weighted R² was 0.001951.

**Survival.** The age-only Efron fit used all 7,874 records and 2,169 deaths, including three events at day zero. This is an unweighted sample analysis. The coefficient and robust SE agreed with R `survival::coxph` within 7.78e-16 after applying the same n/(n−1) variance correction. Concordance was 0.778816 across 13,413,961 strictly time-ordered comparable pairs. Direct pair enumeration matched the rank-tree result exactly.

**SIPP 1991.** Of 9,915 records, 3,682 reported 401(k) eligibility and 2,594 reported participation. The extract has no survey design fields. An unweighted regression of participation on eligibility and education checks all eight alternative covariances against statsmodels and independent SVD and deletion calculations. Maximum absolute error across coefficients and covariance entries was 2.09e-14. Age groups for cluster checks and file order for HAC are numerical checks only.

## Same-host timing

Apple M4, 10 logical CPUs, 16 GiB, macOS 26.7.5. Measured 2026-12-31 with rustc 1.101.0, Apple Clang 21.0.0, Python 3.12.13 with NumPy 2.6.0, R 4.6.2 with survey 4.5, and StataNow 19.5 SE.

Each entry is the median of nine fresh processes fitting the NHANES linear model above. Ratios divide the engine median by the specialized Rust median. Maximum absolute differences compare both coefficients, both SEs and their cross-covariance against that kernel across all runs.

| Engine | Compute ms | Wall ms | Compute / Rust | Wall / Rust | Max abs. diff. |
|---|---:|---:|---:|---:|---:|
| Rust | 0.034708 | 14.911 | 1.00× | 1.00× | 0.000e+00 |
| Rust QR | 2.897167 | 13.271 | 83.47× | 0.89× | 7.216e-15 |
| Clang | 0.056416 | 14.995 | 1.63× | 1.01× | 5.551e-17 |
| NumPy | 0.561667 | 158.336 | 16.18× | 10.62× | 3.164e-15 |
| R survey | 114.000000 | 677.889 | 3284.55× | 45.46× | 6.141e-16 |
| StataNow SE | 169.000000 | 928.904 | 4869.19× | 62.30× | 3.997e-15 |

**Scope matters.** Rust and C use the same five per-PSU moments, eight accumulation lanes and a second sweep over PSU totals. The specialized Rust library entry point is `simple::SimpleTaylor`. It needs sorted stratum/PSU keys, an intercept, one predictor, multiple PSUs per stratum and no FPC. C uses `-O3 -mcpu=native`. Rust uses native release code with fat LTO and one codegen unit. Both compute kernels run on one thread. Their wall times were effectively tied.

**Rust QR** measures the general `fit_surveyreg` path used by the CLI, including rank detection, diagnostics and tests. It took longer than NumPy on this problem. NumPy computes the sandwich from observation residuals. R runs `survey::svyglm` and Stata runs `svy: regress`, both of which produce more than the five compared outputs. These timings do not establish speedups for other estimators or against SAS.

Compute timers start after CSV import and design setup. They include the fit and covariance. Stata uses `timer on 1`. Wall time includes process startup, loading the same decompressed CSV, design construction, estimation and exit. Each Rust driver uses the library CSV reader with four scoped workers for this file. C reads serially. BLAS thread limits and R fread are set to one. The runner rotates launch order. Independent medians and startup variation can reverse the ordering of short wall times.

## Run locally

```sh
cargo build --release -p surveyreg-cli
gzip -dc data/nhanes.csv.gz > target/nhanes.csv

target/release/surveyreg reg --data target/nhanes.csv <<'JSON'
{"design":{"weights":"weight","strata":"h","psu":"psu"},
 "model":{"y":"female","x":["age10"]}}
JSON

target/release/surveyreg surveyphreg --data data/flchain.csv <<'JSON'
{"model":{"time":"futime","status":"death","x":["age"],"ties":"efron"}}
JSON

target/release/surveyreg surveyfreq --data data/sipp1991_401k.csv <<'JSON'
{"model":{"row":"e401","col":"p401"}}
JSON
```

Use `--input spec.json` to read the specification from disk. Omit `--data` to supply a JSON `data.columns` object of equal-length arrays. The CLI accepts plain CSV. Numeric regression fields accept JSON null and CSV blanks, dot, NA, N/A, null or NaN. Incomplete regression rows contribute zero scores while retaining their PSUs. Inspect `missing`, `rank`, `omitted` and `max_leverage`. Invalid design fields and missing nonlinear model fields raise errors.

## Estimators and conventions

- **Design.** Supply `weights`, `strata`, `psu`, optional `fpc` and `fpc_mode` (population or fraction) in `design`. Add `stage2_psu` and `stage2_fpc` for nested SSUs. The second-stage Taylor contribution requires positive first-stage sampling fractions. Set a top-level `domain` column or a selector such as `{"column":"e401","value":1}` to retain zero-score PSUs. Single-PSU policies are fail, certainty (default), remove, adjust and average.
- **Replication.** Set `design.vce` to `brr`, `fay_brr` with `fay_rho`, `jk1`, `jkn` or `bootstrap`. Set `model.n_boot` and `model.seed` for the rescaled bootstrap. BRR needs two PSUs per stratum. JK1 requires a single stratum. Generated BRR and jackknife weights perturb PSUs. The Rao-Wu-Yue-Beaumont bootstrap supports up to two equal-probability stages with FPC. For other schemes supply replicate weights and appropriate scales. Replicate storage grows with rows times replicate count. Use `--threads 1` to serialize refits.
- **Linear regression.** Weighted pivoted QR drops aliased columns. A change of retained columns in a replicate is an error. Taylor or replicate covariance is the default. For alternative inference set `model.covariance` to `hc0`, `hc1`, `hc2`, `hc3`, `crv1`, `crv2`, `crv3` or `hac` with integer `lags`. These replace design variance. Cluster estimators group by nested PSU and use active clusters minus one degrees of freedom. CRV2 uses an identity target after weighting. CRV3 centers on the full fit. HAC uses Bartlett weights in complete-case order.
- **Logistic and survival.** `surveylogistic` accepts binary, multinomial and ordinal families with consecutive outcome codes starting at zero. Ordinal links include logit, probit and cloglog. `surveyphreg` supports Efron or Breslow ties, nonnegative follow-up, binary status and separate Cox strata. Nonlinear fits need full-rank predictors. Inspect `converged` before interpreting estimates.
- **Tables and calibration.** `surveyfreq` reports weighted totals, proportions and first- and second-order Rao-Scott tests. Two-way tables include Wald tests. Singular joint Wald statistics serialize as null. `calibrate` supports linear GREG, raking, bounded logit and IPF. The library's `calibrate_design` recalibrates explicitly attached replicates.

## Verification

```sh
./scripts/verify.sh
```

Verification runs locally. The full gate requires the tools above, R data.table, survival, MASS and nnet, Python pandas, SciPy and statsmodels, plus uv and Ruff. Set `SURVEY_PYTHON` to the scientific environment's Python and `STATA` to the SE batch executable if their paths differ from the benchmark host. Put Rscript on PATH.

The gate reruns the nine-round comparison without overwriting the receipt. It checks empirical parity at 1e-10 and retains separate untimed generated fixtures for FPC, domain, frequency, calibration and nonlinear checks. The latter produced maximum differences of 3.83e-11 against analytical Python references and 4.29e-7 against R iterative optimizers (tolerance 1e-6). See the [codebase ledger](docs/CODEBASE_LEDGER.md) for remaining limits.
