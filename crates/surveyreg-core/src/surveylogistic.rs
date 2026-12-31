//! `PROC SURVEYLOGISTIC`: Design-weighted binary, multinomial generalized logit, and
//! cumulative ordinal (logit/probit/cloglog) regression with Taylor linearization,
//! replicate VCEs (BRR, Fay-BRR, JK1, JKn, Rao-Wu-Yue-Beaumont bootstrap), and exact `DOMAIN` inference.

use crate::design::{SurveyDesign, VceMethod};
use crate::error::{Result, SurveyError};
use crate::math::{
    invert_matrix, normal_cdf, normal_ppf, sandwich_sym, solve_linear, t_two_sided_p,
};
use crate::surveyreg::{compute_joint_wald, srs_sandwich_from_scores};

/// Link function for cumulative ordinal models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OrdinalLink {
    /// Proportional odds cumulative logit (`F(u) = 1 / (1 + exp(-u))`).
    #[default]
    Logit,
    /// Cumulative probit (`F(u) = Phi(u)`).
    Probit,
    /// Cumulative complementary log-log (`F(u) = 1 - exp(-exp(u))`).
    CLogLog,
}

impl OrdinalLink {
    /// Parses a link name (`"logit"`, `"probit"`, `"cloglog"`).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "logit" | "logistic" => Ok(Self::Logit),
            "probit" => Ok(Self::Probit),
            "cloglog" | "complementary_log_log" => Ok(Self::CLogLog),
            other => Err(SurveyError::InvalidSpec(format!(
                "unknown ordinal link '{other}'"
            ))),
        }
    }
}

/// Model family for `PROC SURVEYLOGISTIC`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LogisticFamily {
    /// Binary logistic regression (`y in {0, 1}`).
    #[default]
    Binary,
    /// Multinomial generalized logit (`y in {0, ..., K-1}` with reference category).
    Multinomial {
        /// Reference (baseline) outcome category index `0..K`.
        ref_category: usize,
    },
    /// Cumulative ordinal model (`y in {0, ..., K-1}` ordered).
    Ordinal {
        /// Cumulative link function (`Logit`, `Probit`, `CLogLog`).
        link: OrdinalLink,
        /// If `true` (default, matching `MASS::polr` / Stata `ologit` / SAS `DESCENDING`),
        /// linear predictor is `alpha_k - x^T beta`; if `false`, `alpha_k + x^T beta`.
        descending: bool,
    },
}

/// Specification for [`fit_surveylogistic`].
#[derive(Debug, Clone)]
pub struct SurveyLogisticSpec {
    /// Model family (`Binary`, `Multinomial`, `Ordinal`).
    pub family: LogisticFamily,
    /// Whether to include an intercept column in `Binary` and `Multinomial` models
    /// (ignored for `Ordinal`, which always estimates `K - 1` threshold intercepts).
    pub add_intercept: bool,
    /// Optional feature names (`n_features`).
    pub feature_names: Vec<String>,
    /// Optional outcome category names (`K` categories).
    pub category_names: Vec<String>,
    /// Convergence tolerance on gradient / parameter step.
    pub tol: f64,
    /// Maximum Newton-Raphson iterations.
    pub max_iter: usize,
    /// Default bootstrap replicate count if not pre-supplied.
    pub n_boot: usize,
    /// Seed for deterministic bootstrap replicate generation.
    pub seed: u64,
}

impl Default for SurveyLogisticSpec {
    fn default() -> Self {
        Self {
            family: LogisticFamily::Binary,
            add_intercept: true,
            feature_names: Vec::new(),
            category_names: Vec::new(),
            tol: 1e-10,
            max_iter: 100,
            n_boot: 200,
            seed: 2026_1231,
        }
    }
}

/// Fitted result from `PROC SURVEYLOGISTIC`.
#[derive(Debug, Clone)]
pub struct SurveyLogisticResult {
    /// Parameter names.
    pub names: Vec<String>,
    /// Estimated parameters (`beta` / thresholds + slopes).
    pub coefficients: Vec<f64>,
    /// Design-based standard errors.
    pub std_errors: Vec<f64>,
    /// Design-based t-statistics (`coef / se`).
    pub t_stats: Vec<f64>,
    /// Two-sided p-values using design degrees of freedom `df`.
    pub p_values: Vec<f64>,
    /// Odds ratios (`exp(coef)` for logit links).
    pub odds_ratios: Vec<f64>,
    /// Lower 95% confidence limits on odds ratios (`exp(coef - t_{0.025, df} * se)`).
    pub or_ci_lower: Vec<f64>,
    /// Upper 95% confidence limits on odds ratios.
    pub or_ci_upper: Vec<f64>,
    /// Design effects (`V_complex / V_SRS`).
    pub deff: Vec<f64>,
    /// Full parameter covariance matrix (`dim x dim`, row-major).
    pub vcov: Vec<f64>,
    /// Weighted pseudo-log-likelihood at convergence.
    pub pseudo_log_likelihood: f64,
    /// Null (intercept/thresholds-only) weighted pseudo-log-likelihood.
    pub null_log_likelihood: f64,
    /// McFadden pseudo-`R^2` (`1 - ll / ll_null`).
    pub pseudo_r2: f64,
    /// Number of distinct outcome categories `K`.
    pub n_categories: usize,
    /// Total observations in full survey design.
    pub n_obs: usize,
    /// In-domain observations.
    pub n_domain: usize,
    /// Sum of weights in the domain.
    pub sum_weights_domain: f64,
    /// Number of strata (retained unconditionally).
    pub n_strata: usize,
    /// Number of PSUs (retained unconditionally).
    pub n_psus: usize,
    /// Design degrees of freedom.
    pub df: usize,
    /// Newton-Raphson iterations run.
    pub iterations: usize,
    /// Whether the optimizer converged cleanly.
    pub converged: bool,
    /// Joint Wald chi-square statistic.
    pub wald_chi2: f64,
    /// Joint Wald F statistic.
    pub wald_f: f64,
    /// Numerator df for joint Wald test.
    pub wald_df1: usize,
    /// P-value of joint Wald F test.
    pub wald_p_value: f64,
}

/// Fits `PROC SURVEYLOGISTIC` (Binary, Multinomial generalized logit, or Cumulative Ordinal),
/// optionally restricted to an unconditional `domain` while retaining all PSUs and strata.
pub fn fit_surveylogistic(
    design: &SurveyDesign,
    y_cat: &[usize],
    x: &[f64],
    n_features: usize,
    domain: Option<&[bool]>,
    spec: &SurveyLogisticSpec,
) -> Result<SurveyLogisticResult> {
    let n_obs = design.n_obs();
    if y_cat.len() != n_obs {
        return Err(SurveyError::DimensionMismatch(format!(
            "y len {} != n_obs {n_obs}",
            y_cat.len()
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

    let w_full = design.weights();
    let mut n_domain = 0usize;
    let mut sum_w_dom = 0.0;
    let mut max_cat = 0usize;
    for i in 0..n_obs {
        let in_dom = domain.map(|d| d[i]).unwrap_or(true);
        if in_dom && w_full[i] > 0.0 {
            if x[i * n_features..(i + 1) * n_features]
                .iter()
                .any(|v| !v.is_finite())
            {
                return Err(SurveyError::InvalidValue(
                    "nonfinite logistic predictor".into(),
                ));
            }
            n_domain += 1;
            sum_w_dom += w_full[i];
            if y_cat[i] > max_cat {
                max_cat = y_cat[i];
            }
        }
    }
    if n_domain < 2 {
        return Err(SurveyError::InvalidDesign(
            "SURVEYLOGISTIC requires at least 2 in-domain observations".into(),
        ));
    }
    if max_cat >= n_domain {
        return Err(SurveyError::InvalidValue(
            "outcome codes must be contiguous from zero".into(),
        ));
    }
    let n_categories = (max_cat + 1).max(2);
    let mut counts = vec![0usize; n_categories];
    for i in 0..n_obs {
        let in_dom = domain.map(|d| d[i]).unwrap_or(true);
        if in_dom && w_full[i] > 0.0 {
            counts[y_cat[i]] += 1;
        }
    }
    for (c, &cnt) in counts.iter().enumerate() {
        if cnt == 0 {
            return Err(SurveyError::InvalidValue(format!(
                "outcome category {c} has 0 in-domain observations"
            )));
        }
    }

    let feat_names: Vec<String> = if !spec.feature_names.is_empty() {
        if spec.feature_names.len() != n_features {
            return Err(SurveyError::DimensionMismatch(format!(
                "feature_names len {} != n_features {n_features}",
                spec.feature_names.len()
            )));
        }
        spec.feature_names.clone()
    } else {
        (0..n_features).map(|j| format!("x{}", j + 1)).collect()
    };

    let cat_names: Vec<String> = if !spec.category_names.is_empty() {
        if spec.category_names.len() != n_categories {
            return Err(SurveyError::DimensionMismatch(format!(
                "category_names len {} != n_categories {n_categories}",
                spec.category_names.len()
            )));
        }
        spec.category_names.clone()
    } else {
        (0..n_categories).map(|c| format!("{c}")).collect()
    };

    match spec.family {
        LogisticFamily::Binary => {
            if n_categories != 2 {
                return Err(SurveyError::InvalidSpec(format!(
                    "binary logistic requires 2 categories (0/1), found {n_categories}"
                )));
            }
            fit_binary_impl(
                design,
                y_cat,
                x,
                n_features,
                domain,
                spec,
                &feat_names,
                n_domain,
                sum_w_dom,
            )
        }
        LogisticFamily::Multinomial { ref_category } => {
            if ref_category >= n_categories {
                return Err(SurveyError::InvalidSpec(format!(
                    "multinomial ref_category {ref_category} >= n_categories {n_categories}"
                )));
            }
            fit_multinomial_impl(
                design,
                y_cat,
                x,
                n_features,
                n_categories,
                ref_category,
                domain,
                spec,
                &feat_names,
                &cat_names,
                n_domain,
                sum_w_dom,
            )
        }
        LogisticFamily::Ordinal { link, descending } => {
            if n_categories < 2 {
                return Err(SurveyError::InvalidSpec(
                    "ordinal model requires at least 2 categories".into(),
                ));
            }
            if n_features == 0 {
                return Err(SurveyError::InvalidSpec(
                    "ordinal model requires at least 1 covariate".into(),
                ));
            }
            fit_ordinal_impl(
                design,
                y_cat,
                x,
                n_features,
                n_categories,
                link,
                descending,
                domain,
                spec,
                &feat_names,
                &cat_names,
                n_domain,
                sum_w_dom,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fit_binary_impl(
    design: &SurveyDesign,
    y_cat: &[usize],
    x: &[f64],
    n_features: usize,
    domain: Option<&[bool]>,
    spec: &SurveyLogisticSpec,
    feat_names: &[String],
    n_domain: usize,
    sum_w_dom: f64,
) -> Result<SurveyLogisticResult> {
    let n_obs = design.n_obs();
    let p = if spec.add_intercept {
        n_features + 1
    } else {
        n_features
    };
    if p == 0 {
        return Err(SurveyError::InvalidSpec(
            "binary logistic requires at least one parameter".into(),
        ));
    }
    let mut names = Vec::with_capacity(p);
    if spec.add_intercept {
        names.push("(Intercept)".to_string());
    }
    names.extend(feat_names.iter().cloned());

    let mut x_full = Vec::with_capacity(n_obs * p);
    for i in 0..n_obs {
        if spec.add_intercept {
            x_full.push(1.0);
        }
        x_full.extend_from_slice(&x[i * n_features..(i + 1) * n_features]);
    }

    let solve_binary = |weights: &[f64], init: Option<&[f64]>| -> Result<FitCore> {
        let mut beta = init.map(|s| s.to_vec()).unwrap_or_else(|| vec![0.0; p]);
        let mut converged = false;
        let mut iters = 0usize;

        let eval = |b: &[f64]| -> (f64, Vec<f64>, Vec<f64>) {
            let mut ll = 0.0;
            let mut grad = vec![0.0; p];
            let mut info = vec![0.0; p * p];
            for i in 0..n_obs {
                if !domain.map(|d| d[i]).unwrap_or(true) || weights[i] <= 0.0 {
                    continue;
                }
                let wi = weights[i];
                let xi = &x_full[i * p..(i + 1) * p];
                let mut eta = 0.0;
                for j in 0..p {
                    eta += xi[j] * b[j];
                }
                let prob = expit(eta);
                let y_i = if y_cat[i] > 0 { 1.0 } else { 0.0 };
                ll += wi * (y_i * eta - log1p_exp(eta));
                let diff = wi * (y_i - prob);
                let w_pq = wi * prob * (1.0 - prob);
                for a in 0..p {
                    grad[a] += diff * xi[a];
                    let wxa = w_pq * xi[a];
                    for c in a..p {
                        info[a * p + c] += wxa * xi[c];
                    }
                }
            }
            for a in 0..p {
                for c in (a + 1)..p {
                    info[c * p + a] = info[a * p + c];
                }
            }
            (ll, grad, info)
        };

        for iter in 0..spec.max_iter.max(1) {
            iters = iter + 1;
            let (ll, grad, info) = eval(&beta);
            let g_inf = grad.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            if g_inf <= spec.tol * sum_w_dom.max(1.0) {
                converged = true;
                break;
            }
            let step = solve_linear(&info, &grad, p)?;
            let step_inf = step.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let mut alpha = 1.0;
            let mut accepted = false;
            for _ in 0..25 {
                let cand: Vec<f64> = beta
                    .iter()
                    .zip(step.iter())
                    .map(|(b, s)| b + alpha * s)
                    .collect();
                let (ll_cand, _, _) = eval(&cand);
                if ll_cand.is_finite() && ll_cand >= ll - 1e-12 * ll.abs().max(1.0) {
                    beta = cand;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                break;
            }
            if step_inf * alpha <= spec.tol {
                converged = true;
                break;
            }
        }
        let (ll, _, info) = eval(&beta);
        let inv_hess = invert_matrix(&info, p)?;
        Ok(FitCore {
            params: beta,
            inv_hess,
            log_lik: ll,
            iterations: iters,
            converged,
        })
    };

    let w_full = design.weights();
    let fit = solve_binary(w_full, None)?;

    // Null log-likelihood (weighted proportion)
    let mut sum_wy = 0.0;
    for i in 0..n_obs {
        if domain.map(|d| d[i]).unwrap_or(true) && w_full[i] > 0.0 && y_cat[i] > 0 {
            sum_wy += w_full[i];
        }
    }
    let p_bar = (sum_wy / sum_w_dom).clamp(1e-15, 1.0 - 1e-15);
    let null_ll = sum_wy * p_bar.ln() + (sum_w_dom - sum_wy) * (1.0 - p_bar).ln();

    // Scores for Taylor + SRS DEFF
    let mut scores = vec![0.0; n_obs * p];
    for i in 0..n_obs {
        if !domain.map(|d| d[i]).unwrap_or(true) || w_full[i] <= 0.0 {
            continue;
        }
        let xi = &x_full[i * p..(i + 1) * p];
        let mut eta = 0.0;
        for (j, &xij) in xi.iter().enumerate().take(p) {
            eta += xij * fit.params[j];
        }
        let prob = expit(eta);
        let y_i = if y_cat[i] > 0 { 1.0 } else { 0.0 };
        let diff = w_full[i] * (y_i - prob);
        let row = &mut scores[i * p..(i + 1) * p];
        for j in 0..p {
            row[j] = diff * xi[j];
        }
    }

    let vcov = match design.vce() {
        VceMethod::Taylor => {
            let meat = design.taylor_variance_of_totals(&scores, p)?;
            sandwich_sym(&fit.inv_hess, &meat, p)?
        }
        _ => design.replicate_variance(&fit.params, spec.n_boot, spec.seed, |w_rep| {
            let r = solve_binary(w_rep, Some(&fit.params))?;
            if !r.converged {
                return Err(SurveyError::ConvergenceFailure("logistic replicate".into()));
            }
            Ok(r.params)
        })?,
    };
    let vcov_srs = srs_sandwich_from_scores(&scores, &fit.inv_hess, domain, n_obs, p)?;

    finalize_logistic_result(
        design,
        names,
        fit,
        vcov,
        vcov_srs,
        null_ll,
        2,
        n_domain,
        sum_w_dom,
        if spec.add_intercept { 1 } else { 0 },
        spec.add_intercept,
    )
}

#[allow(clippy::too_many_arguments)]
fn fit_multinomial_impl(
    design: &SurveyDesign,
    y_cat: &[usize],
    x: &[f64],
    n_features: usize,
    n_categories: usize,
    ref_category: usize,
    domain: Option<&[bool]>,
    spec: &SurveyLogisticSpec,
    feat_names: &[String],
    cat_names: &[String],
    n_domain: usize,
    sum_w_dom: f64,
) -> Result<SurveyLogisticResult> {
    let n_obs = design.n_obs();
    let p = if spec.add_intercept {
        n_features + 1
    } else {
        n_features
    };
    if p == 0 {
        return Err(SurveyError::InvalidSpec(
            "multinomial logit requires at least one regressor or intercept".into(),
        ));
    }
    let active_cats: Vec<usize> = (0..n_categories).filter(|&c| c != ref_category).collect();
    let k_act = active_cats.len();
    let dim = k_act * p;

    let mut names = Vec::with_capacity(dim);
    for &c in &active_cats {
        if spec.add_intercept {
            names.push(format!("{}::(Intercept)", cat_names[c]));
        }
        for fname in feat_names {
            names.push(format!("{}::{fname}", cat_names[c]));
        }
    }

    let mut x_full = Vec::with_capacity(n_obs * p);
    for i in 0..n_obs {
        if spec.add_intercept {
            x_full.push(1.0);
        }
        x_full.extend_from_slice(&x[i * n_features..(i + 1) * n_features]);
    }

    let solve_multinom = |weights: &[f64], init: Option<&[f64]>| -> Result<FitCore> {
        let mut theta = init.map(|s| s.to_vec()).unwrap_or_else(|| vec![0.0; dim]);
        let mut converged = false;
        let mut iters = 0usize;

        let eval = |th: &[f64]| -> (f64, Vec<f64>, Vec<f64>) {
            let mut ll = 0.0;
            let mut grad = vec![0.0; dim];
            let mut info = vec![0.0; dim * dim];
            let mut etas = vec![0.0; k_act];
            let mut probs = vec![0.0; k_act];

            for i in 0..n_obs {
                if !domain.map(|d| d[i]).unwrap_or(true) || weights[i] <= 0.0 {
                    continue;
                }
                let wi = weights[i];
                let xi = &x_full[i * p..(i + 1) * p];
                let mut max_eta = 0.0_f64;
                for (a, &cat_a) in active_cats.iter().enumerate() {
                    let _ = cat_a;
                    let b_a = &th[a * p..(a + 1) * p];
                    let mut eta = 0.0;
                    for j in 0..p {
                        eta += xi[j] * b_a[j];
                    }
                    etas[a] = eta;
                    if eta > max_eta {
                        max_eta = eta;
                    }
                }
                let mut sum_exp = (-max_eta).exp();
                for &eta_a in etas.iter().take(k_act) {
                    sum_exp += (eta_a - max_eta).exp();
                }
                let log_denom = max_eta + sum_exp.ln();
                let mut y_eta = 0.0;
                for (a, &cat_a) in active_cats.iter().enumerate() {
                    probs[a] = (etas[a] - log_denom).exp();
                    if y_cat[i] == cat_a {
                        y_eta = etas[a];
                    }
                }
                ll += wi * (y_eta - log_denom);

                for (a, &cat_a) in active_cats.iter().enumerate() {
                    let ind = if y_cat[i] == cat_a { 1.0 } else { 0.0 };
                    let diff = wi * (ind - probs[a]);
                    let pa = probs[a];
                    for j in 0..p {
                        grad[a * p + j] += diff * xi[j];
                    }
                    for b in a..k_act {
                        let mult = if a == b {
                            wi * pa * (1.0 - pa)
                        } else {
                            -wi * pa * probs[b]
                        };
                        for r in 0..p {
                            let m_xr = mult * xi[r];
                            let row_off = (a * p + r) * dim;
                            for c in 0..p {
                                info[row_off + b * p + c] += m_xr * xi[c];
                            }
                        }
                    }
                }
            }
            for r in 0..dim {
                for c in (r + 1)..dim {
                    info[c * dim + r] = info[r * dim + c];
                }
            }
            (ll, grad, info)
        };

        for iter in 0..spec.max_iter.max(1) {
            iters = iter + 1;
            let (ll, grad, info) = eval(&theta);
            let g_inf = grad.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            if g_inf <= spec.tol * sum_w_dom.max(1.0) {
                converged = true;
                break;
            }
            let step = solve_linear(&info, &grad, dim)?;
            let step_inf = step.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let mut alpha = 1.0;
            let mut accepted = false;
            for _ in 0..25 {
                let cand: Vec<f64> = theta
                    .iter()
                    .zip(step.iter())
                    .map(|(b, s)| b + alpha * s)
                    .collect();
                let (ll_cand, _, _) = eval(&cand);
                if ll_cand.is_finite() && ll_cand >= ll - 1e-12 * ll.abs().max(1.0) {
                    theta = cand;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                break;
            }
            if step_inf * alpha <= spec.tol {
                converged = true;
                break;
            }
        }

        let (ll, _, info) = eval(&theta);
        let inv_hess = invert_matrix(&info, dim)?;
        Ok(FitCore {
            params: theta,
            inv_hess,
            log_lik: ll,
            iterations: iters,
            converged,
        })
    };

    let w_full = design.weights();
    let fit = solve_multinom(w_full, None)?;

    // Null log-likelihood
    let mut sum_wc = vec![0.0; n_categories];
    for i in 0..n_obs {
        if domain.map(|d| d[i]).unwrap_or(true) && w_full[i] > 0.0 {
            sum_wc[y_cat[i]] += w_full[i];
        }
    }
    let mut null_ll = 0.0;
    for &sw in &sum_wc {
        if sw > 0.0 {
            null_ll += sw * (sw / sum_w_dom).ln();
        }
    }

    // Observation score matrix (n_obs x dim)
    let mut scores = vec![0.0; n_obs * dim];
    let mut etas = vec![0.0; k_act];
    for i in 0..n_obs {
        if !domain.map(|d| d[i]).unwrap_or(true) || w_full[i] <= 0.0 {
            continue;
        }
        let xi = &x_full[i * p..(i + 1) * p];
        let mut max_eta = 0.0_f64;
        for (a, eta_slot) in etas.iter_mut().enumerate().take(k_act) {
            let b_a = &fit.params[a * p..(a + 1) * p];
            let mut eta = 0.0;
            for j in 0..p {
                eta += xi[j] * b_a[j];
            }
            *eta_slot = eta;
            if eta > max_eta {
                max_eta = eta;
            }
        }
        let mut sum_exp = (-max_eta).exp();
        for &eta_a in etas.iter().take(k_act) {
            sum_exp += (eta_a - max_eta).exp();
        }
        let log_denom = max_eta + sum_exp.ln();
        let row = &mut scores[i * dim..(i + 1) * dim];
        for (a, &cat_a) in active_cats.iter().enumerate() {
            let prob = (etas[a] - log_denom).exp();
            let ind = if y_cat[i] == cat_a { 1.0 } else { 0.0 };
            let diff = w_full[i] * (ind - prob);
            for j in 0..p {
                row[a * p + j] = diff * xi[j];
            }
        }
    }

    let vcov = match design.vce() {
        VceMethod::Taylor => {
            let meat = design.taylor_variance_of_totals(&scores, dim)?;
            sandwich_sym(&fit.inv_hess, &meat, dim)?
        }
        _ => design.replicate_variance(&fit.params, spec.n_boot, spec.seed, |w_rep| {
            let r = solve_multinom(w_rep, Some(&fit.params))?;
            if !r.converged {
                return Err(SurveyError::ConvergenceFailure("logistic replicate".into()));
            }
            Ok(r.params)
        })?,
    };
    let vcov_srs = srs_sandwich_from_scores(&scores, &fit.inv_hess, domain, n_obs, dim)?;

    // Test all slope coefficients (excluding intercepts if add_intercept)
    let mut slope_indices = Vec::new();
    for a in 0..k_act {
        let off = a * p + if spec.add_intercept { 1 } else { 0 };
        let len = n_features;
        for j in 0..len {
            slope_indices.push(off + j);
        }
    }
    finalize_logistic_result_with_wald_indices(
        design,
        names,
        fit,
        vcov,
        vcov_srs,
        null_ll,
        n_categories,
        n_domain,
        sum_w_dom,
        &slope_indices,
    )
}

#[allow(clippy::too_many_arguments)]
fn fit_ordinal_impl(
    design: &SurveyDesign,
    y_cat: &[usize],
    x: &[f64],
    n_features: usize,
    n_categories: usize,
    link: OrdinalLink,
    descending: bool,
    domain: Option<&[bool]>,
    spec: &SurveyLogisticSpec,
    feat_names: &[String],
    cat_names: &[String],
    n_domain: usize,
    sum_w_dom: f64,
) -> Result<SurveyLogisticResult> {
    let n_obs = design.n_obs();
    let n_thresh = n_categories - 1;
    let dim = n_thresh + n_features;
    let sign = if descending { -1.0 } else { 1.0 };

    let mut names = Vec::with_capacity(dim);
    for k in 0..n_thresh {
        names.push(format!("{}|{}", cat_names[k], cat_names[k + 1]));
    }
    names.extend(feat_names.iter().cloned());

    // Initial thresholds from empirical cumulative weighted proportions
    let w_full = design.weights();
    let mut cum_w = vec![0.0; n_categories];
    for i in 0..n_obs {
        if domain.map(|d| d[i]).unwrap_or(true) && w_full[i] > 0.0 {
            cum_w[y_cat[i]] += w_full[i];
        }
    }
    let mut null_ll = 0.0;
    for &wc in &cum_w {
        if wc > 0.0 {
            null_ll += wc * (wc / sum_w_dom).ln();
        }
    }
    let mut init_theta = vec![0.0; dim];
    let mut run_w = 0.0;
    for k in 0..n_thresh {
        run_w += cum_w[k];
        let p_cum = (run_w / sum_w_dom).clamp(1e-6, 1.0 - 1e-6);
        init_theta[k] = link_inv(link, p_cum);
    }

    let solve_ordinal = |weights: &[f64], start_theta: &[f64]| -> Result<FitCore> {
        let mut theta = start_theta.to_vec();
        let mut converged = false;
        let mut iters = 0usize;

        let eval = |th: &[f64]| -> Option<(f64, Vec<f64>, Vec<f64>)> {
            for k in 1..n_thresh {
                if th[k] <= th[k - 1] + 1e-12 {
                    return None;
                }
            }
            let mut ll = 0.0;
            let mut grad = vec![0.0; dim];
            let mut hess_neg = vec![0.0; dim * dim];

            for i in 0..n_obs {
                if !domain.map(|d| d[i]).unwrap_or(true) || weights[i] <= 0.0 {
                    continue;
                }
                let wi = weights[i];
                let xi = &x[i * n_features..(i + 1) * n_features];
                let y = y_cat[i];
                let mut xb = 0.0;
                for j in 0..n_features {
                    xb += xi[j] * th[n_thresh + j];
                }

                let (gu, fu, dfu) = if y < n_thresh {
                    let eta_u = th[y] + sign * xb;
                    link_eval(link, eta_u)
                } else {
                    (1.0, 0.0, 0.0)
                };
                let (gl, fl, dfl) = if y > 0 {
                    let eta_l = th[y - 1] + sign * xb;
                    link_eval(link, eta_l)
                } else {
                    (0.0, 0.0, 0.0)
                };
                let prob = gu - gl;
                if !prob.is_finite() || prob <= 1e-300 {
                    return None;
                }
                ll += wi * prob.ln();

                // First and second derivatives wrt eta_u and eta_l
                let d_u = fu / prob;
                let d_l = -fl / prob;
                let d2_uu = dfu / prob - d_u * d_u;
                let d2_ll = -dfl / prob - d_l * d_l;
                let d2_ul = (fu * fl) / (prob * prob);

                // Gradient
                if y < n_thresh {
                    grad[y] += wi * d_u;
                }
                if y > 0 {
                    grad[y - 1] += wi * d_l;
                }
                let d_xb = wi * sign * (d_u + d_l);
                for j in 0..n_features {
                    grad[n_thresh + j] += d_xb * xi[j];
                }

                // Negative observed Hessian contributions (add -w * d^2 ll / d theta^2)
                if y < n_thresh {
                    hess_neg[y * dim + y] -= wi * d2_uu;
                }
                if y > 0 {
                    hess_neg[(y - 1) * dim + (y - 1)] -= wi * d2_ll;
                }
                if y < n_thresh && y > 0 {
                    let val = -wi * d2_ul;
                    hess_neg[y * dim + (y - 1)] += val;
                    hess_neg[(y - 1) * dim + y] += val;
                }
                // Cross terms threshold x beta
                if y < n_thresh {
                    let factor = -wi * sign * (d2_uu + d2_ul);
                    for j in 0..n_features {
                        let v = factor * xi[j];
                        hess_neg[y * dim + (n_thresh + j)] += v;
                        hess_neg[(n_thresh + j) * dim + y] += v;
                    }
                }
                if y > 0 {
                    let factor = -wi * sign * (d2_ll + d2_ul);
                    for j in 0..n_features {
                        let v = factor * xi[j];
                        hess_neg[(y - 1) * dim + (n_thresh + j)] += v;
                        hess_neg[(n_thresh + j) * dim + (y - 1)] += v;
                    }
                }
                // Beta x beta block
                let d2_xb = -wi * (d2_uu + 2.0 * d2_ul + d2_ll);
                for a in 0..n_features {
                    let v_a = d2_xb * xi[a];
                    for b in a..n_features {
                        hess_neg[(n_thresh + a) * dim + (n_thresh + b)] += v_a * xi[b];
                    }
                }
            }
            for a in 0..n_features {
                for b in (a + 1)..n_features {
                    hess_neg[(n_thresh + b) * dim + (n_thresh + a)] =
                        hess_neg[(n_thresh + a) * dim + (n_thresh + b)];
                }
            }
            Some((ll, grad, hess_neg))
        };

        for iter in 0..spec.max_iter.max(1) {
            iters = iter + 1;
            let Some((ll, grad, mut hess_neg)) = eval(&theta) else {
                return Err(SurveyError::ConvergenceFailure(
                    "ordinal model evaluated at invalid threshold ordering or zero cell prob"
                        .into(),
                ));
            };
            let g_inf = grad.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            if g_inf <= spec.tol * sum_w_dom.max(1.0) {
                converged = true;
                break;
            }
            // Ensure positive-definite step direction via Levenberg-Marquardt damping if needed
            let step = match solve_linear(&hess_neg, &grad, dim) {
                Ok(s)
                    if s.iter()
                        .zip(grad.iter())
                        .map(|(si, gi)| si * gi)
                        .sum::<f64>()
                        > 0.0 =>
                {
                    s
                }
                _ => {
                    let mut damp = 1e-4 * sum_w_dom.max(1.0);
                    let mut solved = None;
                    for _ in 0..12 {
                        for k in 0..dim {
                            hess_neg[k * dim + k] += damp;
                        }
                        if let Ok(s) = solve_linear(&hess_neg, &grad, dim) {
                            if s.iter()
                                .zip(grad.iter())
                                .map(|(si, gi)| si * gi)
                                .sum::<f64>()
                                > 0.0
                            {
                                solved = Some(s);
                                break;
                            }
                        }
                        damp *= 10.0;
                    }
                    solved.unwrap_or_else(|| grad.iter().map(|g| g / sum_w_dom.max(1.0)).collect())
                }
            };

            let step_inf = step.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let mut alpha = 1.0;
            let mut accepted = false;
            for _ in 0..35 {
                let cand: Vec<f64> = theta
                    .iter()
                    .zip(step.iter())
                    .map(|(t, s)| t + alpha * s)
                    .collect();
                if let Some((ll_cand, _, _)) = eval(&cand) {
                    if ll_cand >= ll - 1e-12 * ll.abs().max(1.0) {
                        theta = cand;
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if !accepted {
                break;
            }
            if step_inf * alpha <= spec.tol {
                converged = true;
                break;
            }
        }

        let (ll, _, hess_neg) = eval(&theta).ok_or_else(|| {
            SurveyError::ConvergenceFailure("ordinal model final evaluation failed".into())
        })?;
        let inv_hess = invert_matrix(&hess_neg, dim)?;
        Ok(FitCore {
            params: theta,
            inv_hess,
            log_lik: ll,
            iterations: iters,
            converged,
        })
    };

    let fit = solve_ordinal(w_full, &init_theta)?;

    // Exact per-observation score matrix (n_obs x dim)
    let mut scores = vec![0.0; n_obs * dim];
    for i in 0..n_obs {
        if !domain.map(|d| d[i]).unwrap_or(true) || w_full[i] <= 0.0 {
            continue;
        }
        let wi = w_full[i];
        let xi = &x[i * n_features..(i + 1) * n_features];
        let y = y_cat[i];
        let mut xb = 0.0;
        for (j, &xij) in xi.iter().enumerate().take(n_features) {
            xb += xij * fit.params[n_thresh + j];
        }
        let (gu, fu, _) = if y < n_thresh {
            link_eval(link, fit.params[y] + sign * xb)
        } else {
            (1.0, 0.0, 0.0)
        };
        let (gl, fl, _) = if y > 0 {
            link_eval(link, fit.params[y - 1] + sign * xb)
        } else {
            (0.0, 0.0, 0.0)
        };
        let prob = (gu - gl).max(1e-300);
        let d_u = fu / prob;
        let d_l = -fl / prob;
        let row = &mut scores[i * dim..(i + 1) * dim];
        if y < n_thresh {
            row[y] = wi * d_u;
        }
        if y > 0 {
            row[y - 1] = wi * d_l;
        }
        let d_xb = wi * sign * (d_u + d_l);
        for j in 0..n_features {
            row[n_thresh + j] = d_xb * xi[j];
        }
    }

    let vcov = match design.vce() {
        VceMethod::Taylor => {
            let meat = design.taylor_variance_of_totals(&scores, dim)?;
            sandwich_sym(&fit.inv_hess, &meat, dim)?
        }
        _ => design.replicate_variance(&fit.params, spec.n_boot, spec.seed, |w_rep| {
            let r = solve_ordinal(w_rep, &fit.params)?;
            if !r.converged {
                return Err(SurveyError::ConvergenceFailure("logistic replicate".into()));
            }
            Ok(r.params)
        })?,
    };
    let vcov_srs = srs_sandwich_from_scores(&scores, &fit.inv_hess, domain, n_obs, dim)?;

    let slope_indices: Vec<usize> = (n_thresh..dim).collect();
    finalize_logistic_result_with_wald_indices(
        design,
        names,
        fit,
        vcov,
        vcov_srs,
        null_ll,
        n_categories,
        n_domain,
        sum_w_dom,
        &slope_indices,
    )
}

struct FitCore {
    params: Vec<f64>,
    inv_hess: Vec<f64>,
    log_lik: f64,
    iterations: usize,
    converged: bool,
}

#[allow(clippy::too_many_arguments)]
fn finalize_logistic_result(
    design: &SurveyDesign,
    names: Vec<String>,
    fit: FitCore,
    vcov: Vec<f64>,
    vcov_srs: Vec<f64>,
    null_ll: f64,
    n_categories: usize,
    n_domain: usize,
    sum_w_dom: f64,
    _n_intercepts: usize,
    has_intercept: bool,
) -> Result<SurveyLogisticResult> {
    let dim = fit.params.len();
    let df = design.design_df();
    let (wald_chi2, wald_f, wald_df1, wald_p_value) =
        compute_joint_wald(&fit.params, &vcov, dim, has_intercept, df)?;
    build_logistic_output(
        design,
        names,
        fit,
        vcov,
        vcov_srs,
        null_ll,
        n_categories,
        n_domain,
        sum_w_dom,
        (wald_chi2, wald_f, wald_df1, wald_p_value),
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_logistic_result_with_wald_indices(
    design: &SurveyDesign,
    names: Vec<String>,
    fit: FitCore,
    vcov: Vec<f64>,
    vcov_srs: Vec<f64>,
    null_ll: f64,
    n_categories: usize,
    n_domain: usize,
    sum_w_dom: f64,
    wald_indices: &[usize],
) -> Result<SurveyLogisticResult> {
    let dim = fit.params.len();
    let df = design.design_df();
    let k = wald_indices.len();
    let wald = if k == 0 {
        (0.0, 0.0, 0, 1.0)
    } else {
        let mut sub_b = Vec::with_capacity(k);
        let mut sub_v = Vec::with_capacity(k * k);
        for &i in wald_indices {
            sub_b.push(fit.params[i]);
            for &j in wald_indices {
                sub_v.push(vcov[i * dim + j]);
            }
        }
        if let Ok(sol) = solve_linear(&sub_v, &sub_b, k) {
            let chi2: f64 = sub_b.iter().zip(sol.iter()).map(|(b, s)| b * s).sum();
            let chi2 = chi2.max(0.0);
            let f_stat = chi2 / (k as f64);
            let p_val = crate::math::f_sf(f_stat, k as f64, df.max(1) as f64);
            (chi2, f_stat, k, p_val)
        } else {
            (f64::NAN, f64::NAN, k, f64::NAN)
        }
    };
    build_logistic_output(
        design,
        names,
        fit,
        vcov,
        vcov_srs,
        null_ll,
        n_categories,
        n_domain,
        sum_w_dom,
        wald,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_logistic_output(
    design: &SurveyDesign,
    names: Vec<String>,
    fit: FitCore,
    vcov: Vec<f64>,
    vcov_srs: Vec<f64>,
    null_ll: f64,
    n_categories: usize,
    n_domain: usize,
    sum_w_dom: f64,
    wald: (f64, f64, usize, f64),
) -> Result<SurveyLogisticResult> {
    let dim = fit.params.len();
    let df = design.design_df();
    let df_f = df as f64;
    let z_975 = inv_t_approx_975(df);

    let mut std_errors = Vec::with_capacity(dim);
    let mut t_stats = Vec::with_capacity(dim);
    let mut p_values = Vec::with_capacity(dim);
    let mut odds_ratios = Vec::with_capacity(dim);
    let mut or_ci_lower = Vec::with_capacity(dim);
    let mut or_ci_upper = Vec::with_capacity(dim);
    let mut deff = Vec::with_capacity(dim);

    for j in 0..dim {
        let var_j = vcov[j * dim + j].max(0.0);
        let se_j = var_j.sqrt();
        let t_j = if se_j > 0.0 {
            fit.params[j] / se_j
        } else {
            0.0
        };
        let p_j = if se_j > 0.0 {
            t_two_sided_p(t_j, df_f)
        } else {
            1.0
        };
        let vsrs_j = vcov_srs[j * dim + j];
        let deff_j = if vsrs_j > 1e-30 { var_j / vsrs_j } else { 1.0 };
        let b_j = fit.params[j];
        std_errors.push(se_j);
        t_stats.push(t_j);
        p_values.push(p_j);
        odds_ratios.push(b_j.clamp(-500.0, 500.0).exp());
        or_ci_lower.push((b_j - z_975 * se_j).clamp(-500.0, 500.0).exp());
        or_ci_upper.push((b_j + z_975 * se_j).clamp(-500.0, 500.0).exp());
        deff.push(deff_j);
    }

    let pseudo_r2 = if null_ll.abs() > 1e-30 {
        1.0 - fit.log_lik / null_ll
    } else {
        0.0
    };

    Ok(SurveyLogisticResult {
        names,
        coefficients: fit.params,
        std_errors,
        t_stats,
        p_values,
        odds_ratios,
        or_ci_lower,
        or_ci_upper,
        deff,
        vcov,
        pseudo_log_likelihood: fit.log_lik,
        null_log_likelihood: null_ll,
        pseudo_r2,
        n_categories,
        n_obs: design.n_obs(),
        n_domain,
        sum_weights_domain: sum_w_dom,
        n_strata: design.n_strata(),
        n_psus: design.n_psus(),
        df,
        iterations: fit.iterations,
        converged: fit.converged,
        wald_chi2: wald.0,
        wald_f: wald.1,
        wald_df1: wald.2,
        wald_p_value: wald.3,
    })
}

fn expit(eta: f64) -> f64 {
    if eta >= 0.0 {
        let e = (-eta).exp();
        1.0 / (1.0 + e)
    } else {
        let e = eta.exp();
        e / (1.0 + e)
    }
}

fn log1p_exp(eta: f64) -> f64 {
    if eta >= 0.0 {
        eta + (-eta).exp().ln_1p()
    } else {
        eta.exp().ln_1p()
    }
}

fn link_eval(link: OrdinalLink, eta: f64) -> (f64, f64, f64) {
    match link {
        OrdinalLink::Logit => {
            let p = expit(eta);
            let f = p * (1.0 - p);
            let df = f * (1.0 - 2.0 * p);
            (p, f, df)
        }
        OrdinalLink::Probit => {
            let p = normal_cdf(eta);
            let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
            let f = inv_sqrt_2pi * (-0.5 * eta * eta).exp();
            let df = -eta * f;
            (p, f, df)
        }
        OrdinalLink::CLogLog => {
            let e_eta = eta.clamp(-50.0, 30.0).exp();
            let s = (-e_eta).exp();
            let p = 1.0 - s;
            let f = e_eta * s;
            let df = f * (1.0 - e_eta);
            (p, f, df)
        }
    }
}

fn link_inv(link: OrdinalLink, p: f64) -> f64 {
    match link {
        OrdinalLink::Logit => (p / (1.0 - p)).ln(),
        OrdinalLink::Probit => normal_ppf(p),
        OrdinalLink::CLogLog => (-(1.0 - p).ln()).ln(),
    }
}

/// Computes exact two-sided 95% Student's t critical value via bisection on `t_two_sided_p`.
pub(crate) fn inv_t_approx_975(df: usize) -> f64 {
    let df_f = (df.max(1)) as f64;
    let mut lo = 1.0;
    let mut hi = 65.0;
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if t_two_sided_p(mid, df_f) > 0.05 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}
