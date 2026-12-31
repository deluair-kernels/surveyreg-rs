//! `PROC SURVEYPHREG`: Design-weighted Cox proportional hazards regression with Breslow and
//! Efron tie handling, Cox stratification, exact Lin-Wei-Ying (1989) score residuals for
//! Taylor linearization, replicate VCEs (BRR, Fay-BRR, JK1, JKn, Rao-Wu-Yue-Beaumont bootstrap),
//! and unconditional `DOMAIN` subpopulation variance.

use crate::design::{SurveyDesign, VceMethod};
use crate::error::{Result, SurveyError};
use crate::math::{invert_matrix, sandwich_sym, solve_linear, t_two_sided_p};
use crate::surveylogistic::inv_t_approx_975;
use crate::surveyreg::{compute_joint_wald, srs_sandwich_from_scores};
use std::collections::BTreeMap;

/// Tie-handling method for Cox partial likelihood.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TieMethod {
    /// Efron's approximation for tied event times (default).
    #[default]
    Efron,
    /// Breslow's approximation for tied event times.
    Breslow,
}

impl TieMethod {
    /// Parses `"efron"` or `"breslow"`.
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "efron" => Ok(Self::Efron),
            "breslow" => Ok(Self::Breslow),
            other => Err(SurveyError::InvalidSpec(format!(
                "unknown Cox tie method '{other}'"
            ))),
        }
    }
}

/// Specification for [`fit_surveyphreg`].
#[derive(Debug, Clone)]
pub struct SurveyPhregSpec {
    /// Tie-handling method (`Efron` or `Breslow`).
    pub ties: TieMethod,
    /// Optional feature names (`n_features`).
    pub feature_names: Vec<String>,
    /// Optional Cox model strata (distinct from survey design strata).
    pub cox_strata: Option<Vec<usize>>,
    /// Convergence tolerance on gradient / Newton step.
    pub tol: f64,
    /// Maximum Newton-Raphson iterations.
    pub max_iter: usize,
    /// Default bootstrap replicates if not pre-supplied.
    pub n_boot: usize,
    /// Seed for deterministic bootstrap replicate generation.
    pub seed: u64,
}

impl Default for SurveyPhregSpec {
    fn default() -> Self {
        Self {
            ties: TieMethod::Efron,
            feature_names: Vec::new(),
            cox_strata: None,
            tol: 1e-10,
            max_iter: 60,
            n_boot: 200,
            seed: 2026_1231,
        }
    }
}

/// Fitted result from `PROC SURVEYPHREG`.
#[derive(Debug, Clone)]
pub struct SurveyPhregResult {
    /// Covariate names.
    pub names: Vec<String>,
    /// Estimated log-hazard ratios `beta_hat`.
    pub coefficients: Vec<f64>,
    /// Design-based standard errors.
    pub std_errors: Vec<f64>,
    /// Design-based t-statistics (`beta_hat / se`).
    pub t_stats: Vec<f64>,
    /// Two-sided p-values using design degrees of freedom `df`.
    pub p_values: Vec<f64>,
    /// Hazard ratios (`exp(beta_hat)`).
    pub hazard_ratios: Vec<f64>,
    /// Lower 95% confidence limits on hazard ratios.
    pub hr_ci_lower: Vec<f64>,
    /// Upper 95% confidence limits on hazard ratios.
    pub hr_ci_upper: Vec<f64>,
    /// Design effects (`V_complex / V_SRS`).
    pub deff: Vec<f64>,
    /// Full parameter variance-covariance matrix (`p x p`, row-major).
    pub vcov: Vec<f64>,
    /// Weighted partial log-likelihood at convergence.
    pub log_likelihood: f64,
    /// Weighted partial log-likelihood at `beta = 0`.
    pub null_log_likelihood: f64,
    /// Weighted Harrell's C-index (concordance) on in-domain observations.
    pub concordance: f64,
    /// Total observations in full survey design.
    pub n_obs: usize,
    /// In-domain observations.
    pub n_domain: usize,
    /// Number of in-domain events.
    pub n_events_domain: usize,
    /// Sum of weights in the domain.
    pub sum_weights_domain: f64,
    /// Number of survey design strata (retained unconditionally).
    pub n_strata: usize,
    /// Number of survey design PSUs (retained unconditionally).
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
    /// Numerator degrees of freedom for joint Wald test.
    pub wald_df1: usize,
    /// P-value of joint Wald F test.
    pub wald_p_value: f64,
}

/// Fits a design-weighted Cox proportional hazards regression (`PROC SURVEYPHREG`),
/// using Efron/Breslow ties and Lin-Wei-Ying (1989) score residuals for Taylor variance,
/// or parallel replicate weights, with exact unconditional `DOMAIN` variance.
pub fn fit_surveyphreg(
    design: &SurveyDesign,
    time: &[f64],
    status: &[bool],
    x: &[f64],
    n_features: usize,
    domain: Option<&[bool]>,
    spec: &SurveyPhregSpec,
) -> Result<SurveyPhregResult> {
    let n_obs = design.n_obs();
    if time.len() != n_obs || status.len() != n_obs {
        return Err(SurveyError::DimensionMismatch(
            "time/status lengths must match survey design n_obs".into(),
        ));
    }
    if x.len() != n_obs * n_features {
        return Err(SurveyError::DimensionMismatch(format!(
            "x len {} != {n_obs} * {n_features}",
            x.len()
        )));
    }
    if n_features == 0 {
        return Err(SurveyError::InvalidSpec(
            "SURVEYPHREG requires at least 1 covariate".into(),
        ));
    }
    if let Some(d) = domain {
        if d.len() != n_obs {
            return Err(SurveyError::DimensionMismatch(format!(
                "domain len {} != n_obs {n_obs}",
                d.len()
            )));
        }
    }
    if let Some(ref cs) = spec.cox_strata {
        if cs.len() != n_obs {
            return Err(SurveyError::DimensionMismatch(format!(
                "cox_strata len {} != n_obs {n_obs}",
                cs.len()
            )));
        }
    }
    for (i, &t) in time.iter().enumerate() {
        if !t.is_finite() || t < 0.0 {
            let in_dom = domain.map(|d| d[i]).unwrap_or(true);
            if in_dom {
                return Err(SurveyError::InvalidValue(format!(
                    "time[{i}]={t} must be finite and >= 0"
                )));
            }
        }
    }

    let names: Vec<String> = if !spec.feature_names.is_empty() {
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

    // Group in-domain observations by Cox stratum and sort each stratum by descending time
    // (with events before censorings on ties for stable traversal)
    let w_full = design.weights();
    let mut n_domain = 0usize;
    let mut n_events_domain = 0usize;
    let mut sum_w_dom = 0.0;
    let mut stratum_groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

    for i in 0..n_obs {
        let in_dom = domain.map(|d| d[i]).unwrap_or(true);
        if !in_dom || w_full[i] <= 0.0 {
            continue;
        }
        if x[i * n_features..(i + 1) * n_features]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err(SurveyError::InvalidValue("nonfinite Cox predictor".into()));
        }
        n_domain += 1;
        sum_w_dom += w_full[i];
        if status[i] {
            n_events_domain += 1;
        }
        let c_stratum = spec.cox_strata.as_ref().map(|v| v[i]).unwrap_or(0);
        stratum_groups.entry(c_stratum).or_default().push(i);
    }

    if n_domain < 2 || n_events_domain == 0 {
        return Err(SurveyError::InvalidDesign(
            "SURVEYPHREG requires at least 2 domain observations and 1 event".into(),
        ));
    }

    // Build sorted descending index lists per Cox stratum
    let mut sorted_strata: Vec<Vec<usize>> = Vec::with_capacity(stratum_groups.len());
    for (_, mut idxs) in stratum_groups {
        idxs.sort_by(|&a, &b| {
            time[b]
                .total_cmp(&time[a])
                .then_with(|| status[b].cmp(&status[a]))
        });
        sorted_strata.push(idxs);
    }

    let p = n_features;

    // A stratum-specific shift cancels from every partial likelihood term.
    let mut centered = x.to_vec();
    for indices in &sorted_strata {
        for &i in indices {
            for j in 0..p {
                centered[i * p + j] -= x[indices[0] * p + j];
            }
        }
    }
    let x = centered.as_slice();

    // Fit full sample
    let eval_cox = |beta: &[f64], weights: &[f64]| -> (f64, Vec<f64>, Vec<f64>) {
        let mut ll = 0.0;
        let mut grad = vec![0.0; p];
        let mut info = vec![0.0; p * p];

        for idxs in &sorted_strata {
            let mut s0 = 0.0;
            let mut s1 = vec![0.0; p];
            let mut s2 = vec![0.0; p * p];
            let mut d1 = vec![0.; p];
            let mut d2 = vec![0.; p * p];
            let mut xbar = vec![0.; p];

            let mut pos = 0usize;
            while pos < idxs.len() {
                let t_cur = time[idxs[pos]];
                let mut end = pos + 1;
                while end < idxs.len() && (time[idxs[end]] - t_cur).abs() <= 1e-14 {
                    end += 1;
                }

                // Add entire block [pos..end) into risk set (all obs with time >= t_cur)
                // and accumulate tied event totals D0, D1, D2
                let mut d_count = 0usize;
                let mut w_ev_sum = 0.0;
                let mut d0 = 0.0;
                d1.fill(0.);
                d2.fill(0.);

                for &i in &idxs[pos..end] {
                    let wi = weights[i];
                    if wi <= 0.0 {
                        continue;
                    }
                    let xi = &x[i * p..(i + 1) * p];
                    let mut eta = 0.0;
                    for j in 0..p {
                        eta += xi[j] * beta[j];
                    }
                    if !eta.is_finite() || eta.abs() > 300. {
                        return (f64::NEG_INFINITY, grad, info);
                    }
                    let ri = eta.exp();
                    let wri = wi * ri;

                    s0 += wri;
                    for a in 0..p {
                        let wria = wri * xi[a];
                        s1[a] += wria;
                        for b in a..p {
                            s2[a * p + b] += wria * xi[b];
                        }
                    }

                    if status[i] {
                        d_count += 1;
                        w_ev_sum += wi;
                        ll += wi * eta;
                        for a in 0..p {
                            grad[a] += wi * xi[a];
                        }
                        d0 += wri;
                        for a in 0..p {
                            let wria = wri * xi[a];
                            d1[a] += wria;
                            for b in a..p {
                                d2[a * p + b] += wria * xi[b];
                            }
                        }
                    }
                }

                if d_count > 0 && s0 > 0.0 {
                    let w_bar = w_ev_sum / (d_count as f64);
                    for k in 0..d_count {
                        let ck = match spec.ties {
                            TieMethod::Efron => (k as f64) / (d_count as f64),
                            TieMethod::Breslow => 0.0,
                        };
                        let sk0 = (s0 - ck * d0).max(1e-300);
                        ll -= w_bar * sk0.ln();

                        for a in 0..p {
                            xbar[a] = (s1[a] - ck * d1[a]) / sk0;
                            grad[a] -= w_bar * xbar[a];
                        }
                        for a in 0..p {
                            for b in a..p {
                                let sk2_ab = s2[a * p + b] - ck * d2[a * p + b];
                                info[a * p + b] += w_bar * (sk2_ab / sk0 - xbar[a] * xbar[b]);
                            }
                        }
                    }
                }

                pos = end;
            }
        }
        for a in 0..p {
            for b in (a + 1)..p {
                info[b * p + a] = info[a * p + b];
            }
        }
        (ll, grad, info)
    };

    type CoxFitTuple = (Vec<f64>, Vec<f64>, f64, usize, bool);
    let solve_cox = |weights: &[f64], init: Option<&[f64]>| -> Result<CoxFitTuple> {
        let mut beta = init.map(|s| s.to_vec()).unwrap_or_else(|| vec![0.0; p]);
        let mut converged = false;
        let mut iters = 0usize;

        for iter in 0..spec.max_iter.max(1) {
            iters = iter + 1;
            let (ll, grad, info) = eval_cox(&beta, weights);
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
                let (ll_cand, _, _) = eval_cox(&cand, weights);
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
        let (ll, _, info) = eval_cox(&beta, weights);
        if !ll.is_finite() {
            return Err(SurveyError::ConvergenceFailure(
                "nonfinite Cox likelihood".into(),
            ));
        }
        let inv_hess = invert_matrix(&info, p)?;
        Ok((beta, inv_hess, ll, iters, converged))
    };

    let (null_ll, _, _) = eval_cox(&vec![0.0; p], w_full);
    let (beta, inv_hess, log_likelihood, iterations, converged) = solve_cox(w_full, None)?;

    // Exact Lin-Wei-Ying (1989) score residuals L_i (weighted: w_i * L_i) in O(N log N)
    let weighted_scores = compute_lin_wei_ying_weighted_scores(
        n_obs,
        p,
        x,
        time,
        status,
        w_full,
        &sorted_strata,
        &beta,
        spec.ties,
    );

    let vcov = match design.vce() {
        VceMethod::Taylor => {
            let meat = design.taylor_variance_of_totals(&weighted_scores, p)?;
            sandwich_sym(&inv_hess, &meat, p)?
        }
        _ => design.replicate_variance(&beta, spec.n_boot, spec.seed, |w_rep| {
            let (b_r, _, _, _, ok) = solve_cox(w_rep, Some(&beta))?;
            if !ok {
                return Err(SurveyError::ConvergenceFailure("Cox replicate".into()));
            }
            Ok(b_r)
        })?,
    };

    let vcov_srs = srs_sandwich_from_scores(&weighted_scores, &inv_hess, domain, n_obs, p)?;

    let df = design.design_df();
    let df_f = df as f64;
    let t_crit = inv_t_approx_975(df);

    let mut std_errors = Vec::with_capacity(p);
    let mut t_stats = Vec::with_capacity(p);
    let mut p_values = Vec::with_capacity(p);
    let mut hazard_ratios = Vec::with_capacity(p);
    let mut hr_ci_lower = Vec::with_capacity(p);
    let mut hr_ci_upper = Vec::with_capacity(p);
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
        let b_j = beta[j];
        std_errors.push(se_j);
        t_stats.push(t_j);
        p_values.push(p_j);
        hazard_ratios.push(b_j.clamp(-500.0, 500.0).exp());
        hr_ci_lower.push((b_j - t_crit * se_j).clamp(-500.0, 500.0).exp());
        hr_ci_upper.push((b_j + t_crit * se_j).clamp(-500.0, 500.0).exp());
        deff.push(deff_j);
    }

    let (wald_chi2, wald_f, wald_df1, wald_p_value) =
        compute_joint_wald(&beta, &vcov, p, false, df)?;
    let concordance =
        compute_weighted_concordance(&sorted_strata, time, status, w_full, x, &beta, p);

    Ok(SurveyPhregResult {
        names,
        coefficients: beta,
        std_errors,
        t_stats,
        p_values,
        hazard_ratios,
        hr_ci_lower,
        hr_ci_upper,
        deff,
        vcov,
        log_likelihood,
        null_log_likelihood: null_ll,
        concordance,
        n_obs,
        n_domain,
        n_events_domain,
        sum_weights_domain: sum_w_dom,
        n_strata: design.n_strata(),
        n_psus: design.n_psus(),
        df,
        iterations,
        converged,
        wald_chi2,
        wald_f,
        wald_df1,
        wald_p_value,
    })
}

/// Computes `w_i * L_i` (Lin-Wei-Ying 1989 score residuals) in O(N p) per Cox stratum
/// using a descending risk-set sweep followed by an ascending cumulative-hazard sweep.
#[allow(clippy::too_many_arguments)]
fn compute_lin_wei_ying_weighted_scores(
    n_obs: usize,
    p: usize,
    x: &[f64],
    time: &[f64],
    status: &[bool],
    weights: &[f64],
    sorted_strata: &[Vec<usize>],
    beta: &[f64],
    ties: TieMethod,
) -> Vec<f64> {
    let mut scores = vec![0.0; n_obs * p];

    struct TimeBlock {
        start: usize,
        end: usize,
        d_count: usize,
        offset: usize,
        h_sum: f64,

        ev_a: f64,
    }

    for idxs in sorted_strata {
        let mut s0 = 0.0;
        let mut s1 = vec![0.0; p];
        let mut blocks: Vec<TimeBlock> = Vec::with_capacity(idxs.len());
        let mut terms = Vec::with_capacity(3 * p * idxs.len());
        let mut d1 = vec![0.; p];

        // 1. Descending time sweep (idxs is sorted descending by time) to gather S0, S1 and blocks
        let mut pos = 0usize;
        while pos < idxs.len() {
            let t_cur = time[idxs[pos]];
            let mut end = pos + 1;
            while end < idxs.len() && (time[idxs[end]] - t_cur).abs() <= 1e-14 {
                end += 1;
            }
            let mut d_count = 0usize;
            let mut w_ev_sum = 0.0;
            let mut d0 = 0.0;
            d1.fill(0.);

            for &i in &idxs[pos..end] {
                let wi = weights[i];
                if wi <= 0.0 {
                    continue;
                }
                let xi = &x[i * p..(i + 1) * p];
                let mut eta = 0.0;
                for j in 0..p {
                    eta += xi[j] * beta[j];
                }
                let ri = eta.exp();
                let wri = wi * ri;
                s0 += wri;
                for j in 0..p {
                    s1[j] += wri * xi[j];
                }
                if status[i] {
                    d_count += 1;
                    w_ev_sum += wi;
                    d0 += wri;
                    for j in 0..p {
                        d1[j] += wri * xi[j];
                    }
                }
            }

            let offset = terms.len();
            terms.resize(offset + 3 * p, 0.);
            let (xbar_avg, other) = terms[offset..].split_at_mut(p);
            let (hx_sum, ev_b) = other.split_at_mut(p);
            let mut h_sum = 0.0;

            let mut ev_a = 0.0;

            if d_count > 0 && s0 > 0.0 {
                let w_bar = w_ev_sum / (d_count as f64);
                let inv_dm = 1.0 / (d_count as f64);
                for k in 0..d_count {
                    let ck = match ties {
                        TieMethod::Efron => (k as f64) * inv_dm,
                        TieMethod::Breslow => 0.0,
                    };
                    let sk0 = (s0 - ck * d0).max(1e-300);
                    let hmk = w_bar / sk0;
                    h_sum += hmk;
                    ev_a += (1.0 - ck) * hmk;
                    for j in 0..p {
                        let xbar_j = (s1[j] - ck * d1[j]) / sk0;
                        xbar_avg[j] += inv_dm * xbar_j;
                        hx_sum[j] += hmk * xbar_j;
                        ev_b[j] += (1.0 - ck) * hmk * xbar_j;
                    }
                }
            }

            blocks.push(TimeBlock {
                start: pos,
                end,
                d_count,
                offset,
                h_sum,

                ev_a,
            });
            pos = end;
        }

        // 2. Ascending time sweep (reverse over blocks) accumulating H0(t_m) and H1(t_m)
        let mut cum_h0 = 0.0;
        let mut cum_h1 = vec![0.0; p];
        let mut prev_h1 = vec![0.; p];
        for blk in blocks.iter().rev() {
            let (xbar_avg, other) = terms[blk.offset..].split_at(p);
            let (hx_sum, ev_b) = other.split_at(p);
            let prev_h0 = cum_h0;
            prev_h1.copy_from_slice(&cum_h1);
            cum_h0 += blk.h_sum;
            for (j, ch1) in cum_h1.iter_mut().enumerate().take(p) {
                *ch1 += hx_sum[j];
            }

            for &i in &idxs[blk.start..blk.end] {
                let wi = weights[i];
                if wi <= 0.0 {
                    continue;
                }
                let xi = &x[i * p..(i + 1) * p];
                let mut eta = 0.0;
                for j in 0..p {
                    eta += xi[j] * beta[j];
                }
                let ri = eta.exp();
                let row = &mut scores[i * p..(i + 1) * p];

                if status[i] && blk.d_count > 0 {
                    // Event at t_m: strictly prior times use (prev_h0, prev_h1); current block uses (xbar_avg, ev_a, ev_b)
                    for j in 0..p {
                        let l_ij = (xi[j] - xbar_avg[j])
                            - ri * ((prev_h0 + blk.ev_a) * xi[j] - (prev_h1[j] + ev_b[j]));
                        row[j] = wi * l_ij;
                    }
                } else {
                    // Censored at t_m (or non-event block): at risk for all t_m <= t_i including t_m itself
                    for j in 0..p {
                        let l_ij = -ri * (cum_h0 * xi[j] - cum_h1[j]);
                        row[j] = wi * l_ij;
                    }
                }
            }
        }
    }

    scores
}

fn compute_weighted_concordance(
    sorted_strata: &[Vec<usize>],
    time: &[f64],
    status: &[bool],
    weights: &[f64],
    x: &[f64],
    beta: &[f64],
    p: usize,
) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for idxs in sorted_strata {
        // idxs is descending by time
        let m = idxs.len();
        let mut etas = Vec::with_capacity(m);
        for &i in idxs {
            let xi = &x[i * p..(i + 1) * p];
            let mut e = 0.0;
            for j in 0..p {
                e += xi[j] * beta[j];
            }
            etas.push(e);
        }
        // A Fenwick tree contains only strictly later observations. Query all
        // events in a tied time block before inserting any member of the block.
        let mut levels = etas.clone();
        levels.sort_unstable_by(f64::total_cmp);
        levels.dedup();
        let ranks: Vec<_> = etas
            .iter()
            .map(|e| levels.partition_point(|x| x < e) + 1)
            .collect();
        let mut tree = vec![0.; levels.len() + 1];
        let mut later = 0.;
        let mut start = 0;
        while start < m {
            let mut end = start + 1;
            while end < m && time[idxs[start]] == time[idxs[end]] {
                end += 1;
            }
            let prefix = |mut k: usize| {
                let mut sum = 0.;
                while k > 0 {
                    sum += tree[k];
                    k &= k - 1;
                }
                sum
            };
            for j in start..end {
                let i = idxs[j];
                if status[i] {
                    den += weights[i] * later;
                    num += weights[i] * 0.5 * (prefix(ranks[j] - 1) + prefix(ranks[j]));
                }
            }
            for j in start..end {
                let mut k = ranks[j];
                let w = weights[idxs[j]];
                later += w;
                while k < tree.len() {
                    tree[k] += w;
                    k += k.isolate_lowest_one();
                }
            }
            start = end;
        }
    }
    if den > 0. {
        num / den
    } else {
        f64::NAN
    }
}
