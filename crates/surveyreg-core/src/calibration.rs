//! Generalized Regression (GREG) weight calibration (Linear, Raking, Logit)
//! and Iterative Proportional Fitting (IPF) marginal raking.

use crate::design::{ReplicateWeights, SurveyDesign};
use crate::error::{Result, SurveyError};
use crate::math::solve_linear;
use std::thread;

/// Distance function for Deville-Särndal (1992) GREG calibration.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum CalibrationMethod {
    /// Linear (chi-square) distance: `g_i = 1 + x_i^T lambda`, optionally clipped to `(lower, upper)`.
    #[default]
    Linear,
    /// Multiplicative raking (exponential / KL divergence): `g_i = exp(x_i^T lambda)`.
    Raking,
    /// Bounded logit distance strictly keeping `lower < g_i < upper` (`0 <= lower < 1 < upper`).
    Logit {
        /// Lower bound `L` on calibration g-weights (`0 <= L < 1`).
        lower: f64,
        /// Upper bound `U` on calibration g-weights (`U > 1`).
        upper: f64,
    },
}

/// Output of GREG calibration.
#[derive(Debug, Clone)]
pub struct CalibrationResult {
    /// Calibrated weights `w_i = d_i * g_i`.
    pub weights: Vec<f64>,
    /// Calibration adjustment factors `g_i = w_i / d_i`.
    pub g_weights: Vec<f64>,
    /// Solved Lagrange multipliers `lambda`.
    pub lambda: Vec<f64>,
    /// Maximum absolute calibration error `max_k |sum(w_i x_{ik}) - T_k|`.
    pub max_residual: f64,
    /// Number of Newton iterations used.
    pub iterations: usize,
    /// Whether convergence tolerance was achieved.
    pub converged: bool,
}

/// Calibrates initial weights `d` so that `sum_i w_i * x_i == population_totals`
/// using Deville & Särndal (1992) GREG calibration (`Linear`, `Raking`, or bounded `Logit`).
#[allow(clippy::too_many_arguments)]
pub fn calibrate_greg(
    initial_weights: &[f64],
    x_matrix: &[f64],
    n_obs: usize,
    n_aux: usize,
    population_totals: &[f64],
    method: CalibrationMethod,
    tol: f64,
    max_iter: usize,
) -> Result<CalibrationResult> {
    if !tol.is_finite()
        || tol <= 0.
        || initial_weights.iter().any(|w| !w.is_finite() || *w < 0.)
        || !initial_weights.iter().any(|w| *w > 0.)
    {
        return Err(SurveyError::InvalidValue(
            "invalid calibration weights or tolerance".into(),
        ));
    }
    if x_matrix
        .iter()
        .chain(population_totals)
        .any(|v| !v.is_finite())
    {
        return Err(SurveyError::InvalidValue(
            "nonfinite calibration input".into(),
        ));
    }
    if initial_weights.len() != n_obs {
        return Err(SurveyError::DimensionMismatch(format!(
            "initial_weights len {} != n_obs {n_obs}",
            initial_weights.len()
        )));
    }
    if x_matrix.len() != n_obs * n_aux {
        return Err(SurveyError::DimensionMismatch(format!(
            "x_matrix len {} != {n_obs} * {n_aux}",
            x_matrix.len()
        )));
    }
    if population_totals.len() != n_aux {
        return Err(SurveyError::DimensionMismatch(format!(
            "population_totals len {} != n_aux {n_aux}",
            population_totals.len()
        )));
    }
    if n_aux == 0 {
        return Err(SurveyError::InvalidSpec(
            "calibration requires at least 1 auxiliary variable".into(),
        ));
    }
    if let CalibrationMethod::Logit { lower, upper } = method {
        if !(0.0..1.0).contains(&lower) || upper <= 1.0 || !upper.is_finite() {
            return Err(SurveyError::InvalidSpec(format!(
                "logit calibration bounds must satisfy 0 <= lower < 1 < upper (got {lower}, {upper})"
            )));
        }
    }

    let mut lambda = vec![0.0; n_aux];
    let mut converged = false;
    let mut iters = 0usize;

    let eval_f_and_jac = |lam: &[f64]| -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut g = vec![1.0; n_obs];
        let mut resid = vec![0.0; n_aux];
        let mut jac = vec![0.0; n_aux * n_aux];

        for j in 0..n_aux {
            resid[j] = -population_totals[j];
        }

        for i in 0..n_obs {
            let d_i = initial_weights[i];
            if d_i <= 0.0 {
                g[i] = 1.0;
                continue;
            }
            let xi = &x_matrix[i * n_aux..(i + 1) * n_aux];
            let mut u = 0.0;
            for k in 0..n_aux {
                u += xi[k] * lam[k];
            }
            let (gi, dgi) = match method {
                CalibrationMethod::Linear => (1.0 + u, 1.0),
                CalibrationMethod::Raking => {
                    let eu = u.clamp(-40.0, 40.0).exp();
                    (eu, eu)
                }
                CalibrationMethod::Logit { lower, upper } => {
                    let a = (upper - lower) / ((1.0 - lower) * (upper - 1.0));
                    let arg = (a * u).clamp(-40.0, 40.0);
                    let e = arg.exp();
                    let num = lower * (upper - 1.0) + upper * (1.0 - lower) * e;
                    let den = (upper - 1.0) + (1.0 - lower) * e;
                    let g_val = num / den;
                    let dg_val = a * (upper - g_val) * (g_val - lower) / (upper - lower);
                    (g_val, dg_val)
                }
            };
            g[i] = gi;
            let wi = d_i * gi;
            let dwi = d_i * dgi;
            for a in 0..n_aux {
                resid[a] += wi * xi[a];
                let dw_xa = dwi * xi[a];
                for b in a..n_aux {
                    jac[a * n_aux + b] += dw_xa * xi[b];
                }
            }
        }
        for a in 0..n_aux {
            for b in (a + 1)..n_aux {
                jac[b * n_aux + a] = jac[a * n_aux + b];
            }
        }
        Ok((g, resid, jac))
    };

    let scale_ref = population_totals
        .iter()
        .map(|v| v.abs())
        .fold(1.0_f64, f64::max);

    for iter in 0..max_iter.max(1) {
        iters = iter + 1;
        let (_g, resid, jac) = eval_f_and_jac(&lambda)?;
        let max_err = resid.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if max_err <= tol * scale_ref {
            converged = true;
            break;
        }
        let neg_resid: Vec<f64> = resid.iter().map(|v| -v).collect();
        let step = solve_linear(&jac, &neg_resid, n_aux)?;

        // Backtracking line search ensuring L2 residual decreases
        let norm0: f64 = resid.iter().map(|v| v * v).sum();
        let mut alpha = 1.0;
        let mut accepted = false;
        for _ in 0..25 {
            let cand: Vec<f64> = lambda
                .iter()
                .zip(step.iter())
                .map(|(l, s)| l + alpha * s)
                .collect();
            let (_, cand_res, _) = eval_f_and_jac(&cand)?;
            let norm1: f64 = cand_res.iter().map(|v| v * v).sum();
            if norm1.is_finite() && (norm1 < norm0 || norm1 <= (tol * scale_ref).powi(2)) {
                lambda = cand;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            return Err(SurveyError::ConvergenceFailure(
                "GREG calibration line search failed to decrease residual".into(),
            ));
        }

        // For pure linear calibration, one exact Newton step solves it to machine precision
        if method == CalibrationMethod::Linear {
            let (_g_fin, res_fin, _) = eval_f_and_jac(&lambda)?;
            let err_fin = res_fin.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            if err_fin <= tol * scale_ref {
                converged = true;
                break;
            }
        }
    }

    let (g_weights, res_fin, _) = eval_f_and_jac(&lambda)?;
    let max_residual = res_fin.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if max_residual <= tol * scale_ref {
        converged = true;
    }

    let weights: Vec<f64> = initial_weights
        .iter()
        .zip(g_weights.iter())
        .map(|(d, g)| d * g)
        .collect();
    for (i, &w) in weights.iter().enumerate() {
        if !w.is_finite() || w < 0.0 {
            return Err(SurveyError::ConvergenceFailure(format!(
                "calibrated weight[{i}]={w} became negative or non-finite; try Raking or Logit bounds"
            )));
        }
    }

    Ok(CalibrationResult {
        weights,
        g_weights,
        lambda,
        max_residual,
        iterations: iters,
        converged,
    })
}

/// Categorical margin constraint for Iterative Proportional Fitting (IPF) raking.
#[derive(Debug, Clone)]
pub struct RakingMargin {
    /// Category index `0..targets.len()` for each observation (`len == n_obs`).
    pub categories: Vec<usize>,
    /// Known population totals for each category (`len >= 1`).
    pub targets: Vec<f64>,
}

/// Output of IPF marginal raking.
#[derive(Debug, Clone)]
pub struct RakingResult {
    /// Raked weights `w_i`.
    pub weights: Vec<f64>,
    /// Adjustment factors `g_i = w_i / d_i`.
    pub g_weights: Vec<f64>,
    /// Maximum relative marginal error across all dimensions and categories.
    pub max_rel_error: f64,
    /// Number of full IPF sweeps performed.
    pub iterations: usize,
    /// Whether convergence tolerance was achieved.
    pub converged: bool,
}

/// Iterative Proportional Fitting (raking) across one or more categorical marginal constraints.
pub fn rake_margins(
    initial_weights: &[f64],
    margins: &[RakingMargin],
    tol: f64,
    max_iter: usize,
) -> Result<RakingResult> {
    if !tol.is_finite()
        || tol <= 0.
        || initial_weights.iter().any(|w| !w.is_finite() || *w < 0.)
        || !initial_weights.iter().any(|w| *w > 0.)
    {
        return Err(SurveyError::InvalidValue(
            "invalid calibration weights or tolerance".into(),
        ));
    }
    let n_obs = initial_weights.len();
    if n_obs == 0 {
        return Err(SurveyError::InvalidDesign(
            "cannot rake empty weights".into(),
        ));
    }
    if margins.is_empty() {
        return Err(SurveyError::InvalidSpec(
            "rake_margins requires at least one margin".into(),
        ));
    }
    for (m_idx, m) in margins.iter().enumerate() {
        if m.categories.len() != n_obs {
            return Err(SurveyError::DimensionMismatch(format!(
                "margin {m_idx} categories len {} != n_obs {n_obs}",
                m.categories.len()
            )));
        }
        if m.targets.is_empty() {
            return Err(SurveyError::InvalidSpec(format!(
                "margin {m_idx} has empty targets"
            )));
        }
        for &c in &m.categories {
            if c >= m.targets.len() {
                return Err(SurveyError::InvalidValue(format!(
                    "margin {m_idx} category {c} >= targets len {}",
                    m.targets.len()
                )));
            }
        }
        for &t in &m.targets {
            if !t.is_finite() || t <= 0.0 {
                return Err(SurveyError::InvalidValue(format!(
                    "margin {m_idx} target {t} must be finite and > 0"
                )));
            }
        }
    }

    let mut w = initial_weights.to_vec();
    let mut converged = false;
    let mut iters = 0usize;
    let mut max_rel_error = f64::INFINITY;

    for iter in 0..max_iter.max(1) {
        iters = iter + 1;
        for m in margins {
            let k_len = m.targets.len();
            let mut sums = vec![0.0; k_len];
            for (i, &c) in m.categories.iter().enumerate() {
                sums[c] += w[i];
            }
            for (k, &s) in sums.iter().enumerate() {
                if s <= 0.0 {
                    return Err(SurveyError::ConvergenceFailure(format!(
                        "zero sample weight sum in raking category {k}"
                    )));
                }
            }
            for (i, &c) in m.categories.iter().enumerate() {
                w[i] *= m.targets[c] / sums[c];
            }
        }

        max_rel_error = 0.0;
        for m in margins {
            let k_len = m.targets.len();
            let mut sums = vec![0.0; k_len];
            for (i, &c) in m.categories.iter().enumerate() {
                sums[c] += w[i];
            }
            for (k, &t) in m.targets.iter().enumerate() {
                let rel = (sums[k] - t).abs() / t;
                if rel > max_rel_error {
                    max_rel_error = rel;
                }
            }
        }
        if max_rel_error <= tol {
            converged = true;
            break;
        }
    }

    let g_weights: Vec<f64> = w
        .iter()
        .zip(initial_weights.iter())
        .map(|(&wi, &di)| if di > 0.0 { wi / di } else { 1.0 })
        .collect();

    Ok(RakingResult {
        weights: w,
        g_weights,
        max_rel_error,
        iterations: iters,
        converged,
    })
}

/// Applies GREG calibration to both full-sample weights and (when present) replicate weights
/// in parallel using `std::thread::scope`.
pub fn calibrate_design(
    design: &SurveyDesign,
    x_matrix: &[f64],
    n_aux: usize,
    population_totals: &[f64],
    method: CalibrationMethod,
    tol: f64,
    max_iter: usize,
) -> Result<(SurveyDesign, CalibrationResult)> {
    let n_obs = design.n_obs();
    let cal_full = calibrate_greg(
        design.weights(),
        x_matrix,
        n_obs,
        n_aux,
        population_totals,
        method,
        tol,
        max_iter,
    )?;

    if !cal_full.converged {
        return Err(SurveyError::ConvergenceFailure("full calibration".into()));
    }
    let cal_reps = if let Some(rep) = design.replicate_weights() {
        let r_count = rep.n_replicates();
        let n_threads = design.effective_threads().min(r_count).max(1);
        let mut new_cols = vec![Vec::new(); r_count];
        if n_threads == 1 {
            for (r, w_col) in rep.weights.iter().enumerate() {
                let res = calibrate_greg(
                    w_col,
                    x_matrix,
                    n_obs,
                    n_aux,
                    population_totals,
                    method,
                    tol,
                    max_iter,
                )?;
                if !res.converged {
                    return Err(SurveyError::ConvergenceFailure(
                        "replicate calibration".into(),
                    ));
                }
                new_cols[r] = res.weights;
            }
        } else {
            let chunk_size = r_count.div_ceil(n_threads);
            type RepChunk = Result<Vec<(usize, Vec<f64>)>>;
            let mut results: Vec<RepChunk> = Vec::new();
            thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                for (t_idx, w_chunk) in rep.weights.chunks(chunk_size).enumerate() {
                    let start_r = t_idx * chunk_size;
                    handles.push(s.spawn(move || {
                        let mut local = Vec::with_capacity(w_chunk.len());
                        for (off, w_col) in w_chunk.iter().enumerate() {
                            let res = calibrate_greg(
                                w_col,
                                x_matrix,
                                n_obs,
                                n_aux,
                                population_totals,
                                method,
                                tol,
                                max_iter,
                            )?;
                            if !res.converged {
                                return Err(SurveyError::ConvergenceFailure(
                                    "replicate calibration".into(),
                                ));
                            }
                            local.push((start_r + off, res.weights));
                        }
                        Ok(local)
                    }));
                }
                for h in handles {
                    match h.join() {
                        Ok(r) => results.push(r),
                        Err(_) => results.push(Err(SurveyError::ConvergenceFailure(
                            "worker thread failed during replicate calibration".into(),
                        ))),
                    }
                }
            });
            for res in results {
                for (idx, w) in res? {
                    new_cols[idx] = w;
                }
            }
        }
        Some(ReplicateWeights::new(
            new_cols,
            rep.scale,
            rep.r_scales.clone(),
            rep.mse,
        )?)
    } else {
        None
    };

    let out_design = design
        .clone()
        .with_calibrated_weights(cal_full.weights.clone(), cal_reps)?;
    Ok((out_design, cal_full))
}
