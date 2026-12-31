# Codebase ledger

## 2026-12-31 | Architecture and conventions

- Rust workspace with a dependency-free core and CLI. The root release profile already used optimization level 3, fat LTO and one codegen unit. Native CPU selection applies to the timing example.
- `design.rs` nests PSU keys within strata and SSUs within PSUs. Taylor scores are weighted. Domain exclusions contribute zero. The second stage uses f1 × (1 − f2) and vanishes without a positive stage-one sampling fraction. FPC auto mode interprets values above one as population sizes. Use population mode explicitly when N equals one.
- `qr.rs` scales columns, pivots on residual norm and reorthogonalizes. The retained indices are sorted back into input order. The triangular transform acts on orthonormal scores for Taylor and robust covariance. A different estimable set in a replicate fails the fit.
- `simple.rs` is a separate single-regressor estimator. For each PSU it accumulates sum w, wx, wy, wx² and wxy with x shifted by the first value. The second sweep uses PSU moments to compute centered coefficient influences. Its timing excludes group discovery and includes rebuilding all moments.
- `benchmarks/results.json` records the six timing paths. Fields are ordered as intercept, slope, their two SEs and the off-diagonal covariance. `benchmarks/parity.py` retains the earlier generated numerical fixture outside timed work. Source files and units are in [the manifest](../data/MANIFEST.md).

## 2026-12-31 | Resolved and checked

- Replaced normal equations in full and replicate linear fits. On the SIPP extract with education masked at age 35 and twice education added, CSV NaN and JSON null produced identical results. Rank was three, 338 rows were excluded, all 40 age groups remained and the retained solution agreed with NumPy least squares within 1e-10.
- Added HC, cluster and HAC covariances. Verification uses statsmodels, independent SVD adjustment and explicit leave-cluster-out fits. CRV2 uses the identity working covariance in weighted coordinates. These alternatives replace design covariance.
- Cached SSU membership, checked within-PSU FPC consistency and stopped cloning supplied replicate matrices during variance evaluation. BRR perturbations now include the square root of the sampling complement. JK1 rejects multiple strata. The two-stage rescaled bootstrap uses independent within-PSU draws with conditional perturbation scaled by sqrt(f1 × (1 − f2) / (2 − f1)) for multiple first-stage PSUs.
- Removed the Cox constant concordance return above 4,000 records. The weighted rank tree omits equal follow-up times and gives half credit for tied scores. Verified against direct pair enumeration on flchain. The Cox model accepts zero-day outcomes. Centering within Cox strata replaces predictor clipping, and score blocks use a contiguous workspace.
- Invalid model status codes, duplicate JSON keys, missing design identifiers and nonconverged nonlinear replicates fail explicitly. Singular joint Wald statistics serialize as null.
- Replaced the synthetic-only timing runner and host-specific labels. Local verification reruns the empirical benchmark, checks medians against observations, compares estimates, validates source hashes and checks the README timing table.

## 2026-12-31 | Open limits

- High for extrapolation. No direct SAS run. Timing supports only the stated linear model. The nonlinear R optimizers have a separate 1e-6 comparison tolerance.
- Medium. Generated BRR and delete-one replicates operate on PSUs. The two-stage bootstrap covers equal-probability sampling within stages. Unequal-probability without-replacement schemes require externally constructed replicates. Replicate columns are materialized in memory.
- Medium. Single-PSU strata default to certainty. Configure fail when the design does not justify this. The legacy design degrees-of-freedom helper floors the value at one. Avoid inference on designs with no residual survey degrees of freedom.
- Medium. Nonlinear fits require full-rank predictors. Inspect convergence before inference. The CLI rejects missing nonlinear model fields. No multiple imputation or nonresponse model is fitted.
