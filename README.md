# surveyreg-rs

Production-grade complex probability-survey estimation suite in pure `std` Rust (`#![forbid(unsafe_code)]`, zero external runtime dependencies), covering SAS `PROC SURVEYREG`, `PROC SURVEYLOGISTIC`, `PROC SURVEYPHREG`, and `PROC SURVEYFREQ` with multi-stage Taylor linearization, replicate weights, `DOMAIN` subpopulation inference, and GREG/raking calibration.

## Capabilities

- **Complex Survey Designs (`SurveyDesign`)**:
  - Multi-stage stratified cluster Taylor-series linearization (Stage 1 + Stage 2 sub-sampling), finite-population correction (`FPC` via population sizes `N_h` or sampling fractions `f_h`), and lonely-PSU policies (`fail`, `certainty`, `remove`, `adjust`, `average`).
  - Replicate-weight variance estimation parallelized across replicates via `std::thread::scope` (configurable `--threads 1` or auto):
    - **Balanced Repeated Replication (`BRR`)** and **Fay's BRR (`rho in [0, 1)`)** with Sylvester/Paley Hadamard generation.
    - **Delete-1 Jackknife** (`JK1` unstratified and `JKn` stratified with FPC).
    - **Rao-Wu-Yue-Beaumont** rescaled survey bootstrap replicate weights (`lambda >= 0`, `Xoshiro256++` deterministic seeding).
  - **Unconditional `DOMAIN` Subpopulation Variance**: strictly zeros out-of-domain estimation scores/weights while retaining **all** PSUs and strata so degrees of freedom (`n_psus - n_strata`) and between-PSU variance remain exact.
- **Estimators**:
  - **`PROC SURVEYREG` (`surveyreg`)**: Design-weighted linear regression, t-stats, p-values (`df = n_psus - n_strata`), `R^2`, RMSE, design effects (`DEFF`), and joint Wald F tests.
  - **`PROC SURVEYLOGISTIC` (`surveylogistic`)**: Binary logistic regression, multinomial generalized logit (with configurable reference category), and cumulative ordinal models (`logit`, `probit`, `cloglog`) with exact analytical observed Hessians, odds ratios, Wald CIs, and `DEFF`.
  - **`PROC SURVEYPHREG` (`surveyphreg`)**: Design-weighted Cox proportional hazards regression supporting **Efron** and **Breslow** tie handling, Cox stratification, exact **Lin-Wei-Ying (1989)** score residuals for Taylor linearization, hazard ratios, and Harrell's C-index.
  - **`PROC SURVEYFREQ` (`surveyfreq`)**: 1-way and 2-way cross-tabulations with weighted totals, cell/row/column proportions, `DEFF`, **1st-order & 2nd-order Satterthwaite Rao-Scott** chi-square and F tests (via generalized design-effect eigenvalues), and adjusted **Wald F** tests.
  - **Weight Calibration (`calibrate`)**: Deville-Särndal Generalized Regression (`GREG`: linear, multiplicative raking, bounded logit) and Iterative Proportional Fitting (`IPF`) marginal raking, with automatic propagation across replicate weights.

## Workspace Layout

- `crates/surveyreg-core`: Pure `std` library (`[dependencies]` empty, `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`)
- `crates/surveyreg-cli`: Zero-dependency `surveyreg` CLI accepting JSON and CSV (`--data`) inputs
- `benchmarks/`: Seeded data generator (`generate_data.py`), non-circular R/Python parity & scale benchmark runner (`run_benchmarks.py`), and measured receipt (`results.json`)
- `scripts/verify.sh`: Local CI gate (zero `.github/workflows`, zero-leakage & purity checks, `fmt`, `clippy -D warnings`, `cargo test --release`, `ruff`, live parity/scale benchmark)

## CLI Usage

```bash
cargo build --release -p surveyreg-cli

# Weighted linear regression with FPC & unconditional DOMAIN
./target/release/surveyreg surveyreg --data survey.csv --input reg_spec.json

# Binary / multinomial / ordinal logistic regression with Fay-BRR replicates
./target/release/surveyreg surveylogistic --input fay_logit.json --threads 10

# Cox PH survival (Efron ties + Lin-Wei-Ying Taylor SEs)
./target/release/surveyreg surveyphreg --input cox_spec.json

# 2-way cross-tabulation with Rao-Scott 1st/2nd-order & Wald F tests
./target/release/surveyreg surveyfreq --input freq_spec.json

# GREG (linear/raking/logit) & IPF raking calibration
./target/release/surveyreg calibrate --input cal_spec.json
```

## Measured Parity & Scale Benchmarks

Measured on Apple M5 (`10` hardware threads available):

1. **Numerical Parity (`N = 1,000`, `20` strata × `2` PSUs)**:
   - vs. independent NumPy/SciPy analytical references (`SURVEYREG` + FPC + `DOMAIN`, `SURVEYFREQ` Rao-Scott 1st/2nd-order & Wald F, `SURVEYPHREG` Efron + Lin-Wei-Ying Taylor SEs, `GREG` raking): **`max_abs_diff = 3.830e-11`** (`max_rel_diff = 1.473e-12`).
   - vs. R (`stats::glm`, `survival::coxph`, `MASS::polr`, `nnet::multinom`): **`r_models_max_abs_diff = 4.293e-7`** (`glm`: `1.15e-12`, `coxph`: `1.75e-10`).

2. **Workload A — Fay-BRR(`rho=0.3`) Replicate `DOMAIN` Binary `SURVEYLOGISTIC` (`N = 20,000`, `44` replicates)**:

| Engine | Threads | Median Time (ms) | Peak RSS (MiB) | Speedup vs Python |
|---|---:|---:|---:|---:|
| `surveyreg` (`rust_m5`, `std::thread::scope`) | 10 | 153.919 | 79.062 | 3.39x |
| `surveyreg` (`rust_1t_m5`, `--threads 1`) | 1 | 357.044 | 78.938 | 1.46x |
| Python (`numpy` IRLS) | 1 | 521.860 | 98.250 | 1.00x |

3. **Workload B — `SURVEYPHREG` Efron Cox PH + Lin-Wei-Ying Taylor SEs (`N = 20,000`)**:

| Engine | Threads | Median Time (ms) | Peak RSS (MiB) | Speedup vs R |
|---|---:|---:|---:|---:|
| `surveyreg` (`rust_cox_m5`) | 1 | 50.669 | 20.609 | 35.61x |
| R (`survival::coxph`, `ties="efron"`, `cluster(psu)`) | 1 | 1804.155 | 207.266 | 1.00x |

## Local Verification

```bash
./scripts/verify.sh
```
