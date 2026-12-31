//! `PROC SURVEYREG`: Design-weighted linear regression with multi-stage stratified cluster
//! Taylor linearization, replicate VCEs (BRR, Fay-BRR, JK1, JKn, Rao-Wu-Yue-Beaumont bootstrap),
//! exact unconditional `DOMAIN` subpopulation variance, design effects (DEFF), and Wald F tests.

use crate::design::{SurveyDesign, VceMethod};
use crate::error::{Result, SurveyError};
use crate::math::{f_sf, invert_matrix, sandwich_sym, solve_linear, t_two_sided_p};

/// Specification for [`fit_surveyreg`].
#[derive(Debug, Clone)]
pub struct SurveyRegSpec {
    /// Whether to prepend an intercept column of `1.0` to `x`.
    pub add_intercept: bool,
    /// Optional feature names (must match `n_features`, excluding auto-added intercept).
    pub feature_names: Vec<String>,
    /// Default bootstrap replicates if `VceMethod::BootstrapRaoWu` is used without pre-supplied weights.
    pub n_boot: usize,
    /// Seed for deterministic bootstrap replicate generation.
    pub seed: u64,
}

impl Default for SurveyRegSpec {
    fn default() -> Self {
        Self {
            add_intercept: true,
            feature_names: Vec::new(),
            n_boot: 200,
            seed: 2026_1231,
        }
    }
}

/// Fitted result from `PROC SURVEYREG`.
#[derive(Debug, Clone)]
pub struct SurveyRegResult {
    /// Parameter names (`(Intercept)` + features).
    pub names: Vec<String>,
    /// Estimated regression coefficients `beta_hat`.
    pub coefficients: Vec<f64>,
    /// Design-based standard errors.
    pub std_errors: Vec<f64>,
    /// Design-based t-statistics (`beta_hat / se`).
    pub t_stats: Vec<f64>,
    /// Two-sided p-values using design degrees of freedom `df`.
    pub p_values: Vec<f64>,
    /// Design effects (`V_complex / V_SRS`) per parameter.
    pub deff: Vec<f64>,
    /// Full `p x p` design-based variance-covariance matrix (row-major).
    pub vcov: Vec<f64>,
    /// Weighted `R^2`.
    pub r_squared: f64,
    /// Weighted root mean squared error.
    pub root_mse: f64,
    /// Total observations in full survey design.
    pub n_obs: usize,
    /// In-domain observations used in the subpopulation fit.
    pub n_domain: usize,
    /// Sum of weights in the domain.
    pub sum_weights_domain: f64,
    /// Number of strata in the full design (retained unconditionally for DOMAIN).
    pub n_strata: usize,
    /// Number of PSUs in the full design (retained unconditionally for DOMAIN).
    pub n_psus: usize,
    /// Design degrees of freedom (`n_psus - n_strata`, or replicate count).
    pub df: usize,
    /// Joint Wald chi-square statistic for all non-intercept coefficients (or all if no intercept).
    pub wald_chi2: f64,
    /// Joint Wald F statistic (`wald_chi2 / df1`).
    pub wald_f: f64,
    /// Numerator degrees of freedom for joint Wald test.
    pub wald_df1: usize,
    /// P-value of joint Wald F test (`F(wald_df1, df)`).
    pub wald_p_value: f64,
}

/// Fits a design-weighted linear regression (`PROC SURVEYREG`), optionally over an unconditional `domain`.
///
/// When `domain` is `Some(mask)`, observations with `mask[i] == false` receive zero estimation weight
/// while **all** PSUs and strata in `design` are strictly retained for exact unconditional subpopulation variance.
pub fn fit_surveyreg(
    design: &SurveyDesign,
    y: &[f64],
    x: &[f64],
    n_features: usize,
    domain: Option<&[bool]>,
    spec: &SurveyRegSpec,
) -> Result<SurveyRegResult> {
    let n_obs = design.n_obs();
    if y.len() != n_obs {
        return Err(SurveyError::DimensionMismatch(format!(
            "y len {} != n_obs {n_obs}",
            y.len()
        )));
    }
    if x.len() != n_obs * n_features {
        return Err(SurveyError::DimensionMismatch(format!(
            "x len {} != {n_obs} * {n_features}",
            x.len()
        )));
    }
    if let Some(d) = domain {
        if d.len() != n_obs {
            return Err(SurveyError::DimensionMismatch(format!(
                "domain len {} != n_obs {n_obs}",
                d.len()
            )));
        }
    }

    let p = if spec.add_intercept {
        n_features + 1
    } else {
        n_features
    };
    if p == 0 {
        return Err(SurveyError::InvalidSpec(
            "SURVEYREG requires at least one regressor or intercept".into(),
        ));
    }

    let mut names = Vec::with_capacity(p);
    if spec.add_intercept {
        names.push("(Intercept)".to_string());
    }
    if !spec.feature_names.is_empty() {
        if spec.feature_names.len() != n_features {
            return Err(SurveyError::DimensionMismatch(format!(
                "feature_names len {} != n_features {n_features}",
                spec.feature_names.len()
            )));
        }
        names.extend(spec.feature_names.iter().cloned());
    } else {
        for j in 0..n_features {
            names.push(format!("x{}", j + 1));
        }
    }

    // Build contiguous design matrix X (n_obs x p)
    let mut x_full = Vec::with_capacity(n_obs * p);
    for i in 0..n_obs {
        if spec.add_intercept {
            x_full.push(1.0);
        }
        let row = &x[i * n_features..(i + 1) * n_features];
        x_full.extend_from_slice(row);
    }

    let w_full = design.weights();
    let mut n_domain = 0usize;
    let mut sum_w_dom = 0.0;
    for i in 0..n_obs {
        let in_dom = domain.map(|d| d[i]).unwrap_or(true);
        if in_dom && w_full[i] > 0.0 {
            n_domain += 1;
            sum_w_dom += w_full[i];
        }
    }
    if n_domain <= p {
        return Err(SurveyError::InvalidDesign(format!(
            "domain observations ({n_domain}) must exceed parameter count ({p})"
        )));
    }

    let (beta, inv_xtx) = solve_wls(w_full, &x_full, y, n_obs, p, domain)?;

    // Residuals, weighted R^2, root MSE, and SRS score matrix for DEFF
    let mut y_mean = 0.0;
    for i in 0..n_obs {
        let in_dom = domain.map(|d| d[i]).unwrap_or(true);
        if in_dom {
            y_mean += w_full[i] * y[i];
        }
    }
    y_mean /= sum_w_dom;

    let mut sse_w = 0.0;
    let mut sst_w = 0.0;
    let mut scores = vec![0.0; n_obs * p];
    for i in 0..n_obs {
        let in_dom = domain.map(|d| d[i]).unwrap_or(true);
        if !in_dom || w_full[i] == 0.0 {
            continue;
        }
        let xi = &x_full[i * p..(i + 1) * p];
        let mut yhat = 0.0;
        for j in 0..p {
            yhat += xi[j] * beta[j];
        }
        let resid = y[i] - yhat;
        let wi = w_full[i];
        sse_w += wi * resid * resid;
        let dy = y[i] - y_mean;
        sst_w += wi * dy * dy;

        let wr = wi * resid;
        let s_row = &mut scores[i * p..(i + 1) * p];
        for j in 0..p {
            s_row[j] = wr * xi[j];
        }
    }
    let r_squared = if sst_w > 0.0 {
        (1.0 - sse_w / sst_w).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let root_mse = (sse_w / (sum_w_dom * ((n_domain - p) as f64) / (n_domain as f64))).sqrt();

    // Design-based VCE
    let vcov = match design.vce() {
        VceMethod::Taylor => {
            let meat = design.taylor_variance_of_totals(&scores, p)?;
            sandwich_sym(&inv_xtx, &meat, p)?
        }
        _ => design.replicate_variance(&beta, spec.n_boot, spec.seed, |w_rep| {
            let (b_r, _) = solve_wls(w_rep, &x_full, y, n_obs, p, domain)?;
            Ok(b_r)
        })?,
    };

    // SRS variance for DEFF (unclustered unequal-weight SRS sandwich)
    let vcov_srs = srs_sandwich_from_scores(&scores, &inv_xtx, domain, n_obs, p)?;

    let df = design.design_df();
    let df_f = df as f64;
    let mut std_errors = Vec::with_capacity(p);
    let mut t_stats = Vec::with_capacity(p);
    let mut p_values = Vec::with_capacity(p);
    let mut deff = Vec::with_capacity(p);

    for j in 0..p {
        let var_j = vcov[j * p + j].max(0.0);
        let se_j = var_j.sqrt();
        let t_j = if se_j > 0.0 { beta[j] / se_j } else { 0.0 };
        let p_j = if se_j > 0.0 {
            t_two_sided_p(t_j, df_f)
        } else {
            1.0
        };
        let vsrs_j = vcov_srs[j * p + j];
        let deff_j = if vsrs_j > 1e-30 { var_j / vsrs_j } else { 1.0 };
        std_errors.push(se_j);
        t_stats.push(t_j);
        p_values.push(p_j);
        deff.push(deff_j);
    }

    let (wald_chi2, wald_f, wald_df1, wald_p_value) =
        compute_joint_wald(&beta, &vcov, p, spec.add_intercept, df)?;

    Ok(SurveyRegResult {
        names,
        coefficients: beta,
        std_errors,
        t_stats,
        p_values,
        deff,
        vcov,
        r_squared,
        root_mse,
        n_obs,
        n_domain,
        sum_weights_domain: sum_w_dom,
        n_strata: design.n_strata(),
        n_psus: design.n_psus(),
        df,
        wald_chi2,
        wald_f,
        wald_df1,
        wald_p_value,
    })
}

fn solve_wls(
    weights: &[f64],
    x_full: &[f64],
    y: &[f64],
    n_obs: usize,
    p: usize,
    domain: Option<&[bool]>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut xtx = vec![0.0; p * p];
    let mut xty = vec![0.0; p];
    for i in 0..n_obs {
        let in_dom = domain.map(|d| d[i]).unwrap_or(true);
        if !in_dom {
            continue;
        }
        let wi = weights[i];
        if wi <= 0.0 {
            continue;
        }
        let xi = &x_full[i * p..(i + 1) * p];
        let wy = wi * y[i];
        for a in 0..p {
            let wxa = wi * xi[a];
            xty[a] += wy * xi[a];
            for b in a..p {
                xtx[a * p + b] += wxa * xi[b];
            }
        }
    }
    for a in 0..p {
        for b in (a + 1)..p {
            xtx[b * p + a] = xtx[a * p + b];
        }
    }
    let beta = solve_linear(&xtx, &xty, p)?;
    let inv_xtx = invert_matrix(&xtx, p)?;
    Ok((beta, inv_xtx))
}

/// Computes SRS unequal-weight sandwich variance `B * M_SRS * B` from observation scores.
pub(crate) fn srs_sandwich_from_scores(
    scores: &[f64],
    inv_hess: &[f64],
    domain: Option<&[bool]>,
    n_obs: usize,
    p: usize,
) -> Result<Vec<f64>> {
    let mut count = 0usize;
    let mut mean = vec![0.0; p];
    for i in 0..n_obs {
        let in_dom = domain.map(|d| d[i]).unwrap_or(true);
        if !in_dom {
            continue;
        }
        count += 1;
        let row = &scores[i * p..(i + 1) * p];
        for j in 0..p {
            mean[j] += row[j];
        }
    }
    if count < 2 {
        return Ok(vec![0.0; p * p]);
    }
    let inv_n = 1.0 / (count as f64);
    for m in mean.iter_mut().take(p) {
        *m *= inv_n;
    }
    let factor = (count as f64) / ((count - 1) as f64);
    let mut meat = vec![0.0; p * p];
    for i in 0..n_obs {
        let in_dom = domain.map(|d| d[i]).unwrap_or(true);
        if !in_dom {
            continue;
        }
        let row = &scores[i * p..(i + 1) * p];
        for a in 0..p {
            let da = row[a] - mean[a];
            for b in a..p {
                let db = row[b] - mean[b];
                meat[a * p + b] += factor * da * db;
            }
        }
    }
    for a in 0..p {
        for b in (a + 1)..p {
            meat[b * p + a] = meat[a * p + b];
        }
    }
    sandwich_sym(inv_hess, &meat, p)
}

/// Computes joint Wald chi2 and F test across non-intercept coefficients (or all if no intercept).
pub(crate) fn compute_joint_wald(
    beta: &[f64],
    vcov: &[f64],
    p: usize,
    has_intercept: bool,
    df_design: usize,
) -> Result<(f64, f64, usize, f64)> {
    let start = if has_intercept && p > 1 { 1 } else { 0 };
    let k = p - start;
    if k == 0 {
        return Ok((0.0, 0.0, 0, 1.0));
    }
    let mut sub_b = Vec::with_capacity(k);
    let mut sub_v = Vec::with_capacity(k * k);
    for i in start..p {
        sub_b.push(beta[i]);
        for j in start..p {
            sub_v.push(vcov[i * p + j]);
        }
    }
    let sol = solve_linear(&sub_v, &sub_b, k).unwrap_or_else(|_| vec![0.0; k]);
    let chi2: f64 = sub_b.iter().zip(sol.iter()).map(|(b, s)| b * s).sum();
    let chi2 = chi2.max(0.0);
    let f_stat = chi2 / (k as f64);
    let p_val = f_sf(f_stat, k as f64, df_design.max(1) as f64);
    Ok((chi2, f_stat, k, p_val))
}
