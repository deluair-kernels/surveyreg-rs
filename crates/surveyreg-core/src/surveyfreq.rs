//! `PROC SURVEYFREQ`: One-way and multi-way survey cross-tabulations with weighted totals,
//! row/column/cell proportions, Taylor or replicate standard errors, design effects (DEFF),
//! Rao-Scott 1st-order and 2nd-order Satterthwaite chi-square & F tests, and Wald F tests.

use crate::design::{SurveyDesign, VceMethod};
use crate::error::{Result, SurveyError};
use crate::math::{
    chi2_sf, f_sf, invert_matrix, mat_mul, sandwich_ava_t, solve_linear, symmetric_eigenvalues,
};
use std::collections::BTreeMap;

/// Specification for [`surveyfreq_oneway`] and [`surveyfreq_twoway`].
#[derive(Debug, Clone)]
pub struct SurveyFreqSpec {
    /// Default bootstrap replicate count if not pre-supplied.
    pub n_boot: usize,
    /// Seed for deterministic bootstrap replicate generation.
    pub seed: u64,
}

impl Default for SurveyFreqSpec {
    fn default() -> Self {
        Self {
            n_boot: 200,
            seed: 2026_1231,
        }
    }
}

/// One cell in a 1-way `SURVEYFREQ` table.
#[derive(Debug, Clone)]
pub struct OneWayCell {
    /// Category level label.
    pub level: String,
    /// Unweighted sample count in domain.
    pub count: usize,
    /// Weighted population total estimate.
    pub weighted_total: f64,
    /// Standard error of weighted total.
    pub total_se: f64,
    /// Weighted proportion estimate (`0..1`).
    pub proportion: f64,
    /// Design-based standard error of proportion.
    pub proportion_se: f64,
    /// Design effect (`V_design(p) / V_SRS(p)`).
    pub deff: f64,
}

/// Result of a 1-way `PROC SURVEYFREQ` analysis.
#[derive(Debug, Clone)]
pub struct OneWayFreqResult {
    /// Rows for each observed category.
    pub cells: Vec<OneWayCell>,
    /// Total in-domain observations.
    pub n_domain: usize,
    /// Sum of weights in domain.
    pub sum_weights_domain: f64,
    /// Design degrees of freedom (retained unconditionally for DOMAIN).
    pub df: usize,
    /// Pearson chi-square against uniform (or specified null) proportions.
    pub pearson_chi2: f64,
    /// First-order Rao-Scott chi-square for goodness-of-fit.
    pub rao_scott_first_chi2: f64,
    /// First-order Rao-Scott p-value.
    pub rao_scott_first_p: f64,
    /// Second-order Rao-Scott Satterthwaite chi-square.
    pub rao_scott_second_chi2: f64,
    /// Effective Satterthwaite degrees of freedom.
    pub satterthwaite_df: f64,
    /// Second-order Rao-Scott F statistic.
    pub rao_scott_second_f: f64,
    /// Second-order Rao-Scott F p-value.
    pub rao_scott_second_p: f64,
}

/// One cell in a 2-way `SURVEYFREQ` cross-tabulation.
#[derive(Debug, Clone)]
pub struct TwoWayCell {
    /// Row level index.
    pub row_idx: usize,
    /// Column level index.
    pub col_idx: usize,
    /// Row label.
    pub row_level: String,
    /// Column label.
    pub col_level: String,
    /// Unweighted sample count.
    pub count: usize,
    /// Weighted cell total.
    pub weighted_total: f64,
    /// Standard error of weighted cell total.
    pub total_se: f64,
    /// Cell proportion of grand domain total.
    pub cell_proportion: f64,
    /// Standard error of cell proportion.
    pub cell_se: f64,
    /// Row proportion (`N_{rc} / N_{r.}`).
    pub row_proportion: f64,
    /// Column proportion (`N_{rc} / N_{.c}`).
    pub col_proportion: f64,
    /// Design effect of cell proportion.
    pub deff: f64,
}

/// Independence test suite for a 2-way `PROC SURVEYFREQ` cross-tabulation.
#[derive(Debug, Clone)]
pub struct RaoScottTests {
    /// Uncorrected Pearson chi-square statistic (`X^2_P`).
    pub pearson_chi2: f64,
    /// Likelihood-ratio chi-square (`G^2`).
    pub likelihood_ratio_g2: f64,
    /// Nominal independence degrees of freedom `(R - 1) * (C - 1)`.
    pub df_nominal: usize,
    /// Design degrees of freedom.
    pub df_design: usize,
    /// Mean generalized design effect `delta_bar`.
    pub mean_deff: f64,
    /// Generalized design-effect CV squared `a^2`.
    pub cv_deff_sq: f64,
    /// 1st-order Rao-Scott chi-square `X^2_P / delta_bar`.
    pub rao_scott_1_chi2: f64,
    /// 1st-order Rao-Scott chi-square p-value.
    pub rao_scott_1_p: f64,
    /// 2nd-order Satterthwaite Rao-Scott chi-square `X^2_P / (delta_bar * (1 + a^2))`.
    pub rao_scott_2_chi2: f64,
    /// Effective Satterthwaite numerator df `q / (1 + a^2)`.
    pub satterthwaite_df1: f64,
    /// Effective Satterthwaite denominator df `df1 * df_design`.
    pub satterthwaite_df2: f64,
    /// 2nd-order Rao-Scott chi-square p-value.
    pub rao_scott_2_chi2_p: f64,
    /// 2nd-order Rao-Scott F statistic `X^2_P / (q * delta_bar)`.
    pub rao_scott_f: f64,
    /// 2nd-order Rao-Scott F p-value (`F(df1, df2)`).
    pub rao_scott_f_p: f64,
    /// Wald chi-square statistic `h^T V_h^{-1} h`.
    pub wald_chi2: f64,
    /// Wald chi-square p-value (`Chi2(q)`).
    pub wald_chi2_p: f64,
    /// Unadjusted Wald F statistic `wald_chi2 / q`.
    pub wald_f: f64,
    /// Adjusted Wald F statistic `(df_design - q + 1) / (q * df_design) * wald_chi2`.
    pub wald_f_adj: f64,
    /// Adjusted Wald F p-value (`F(q, df_design - q + 1)`).
    pub wald_f_adj_p: f64,
}

/// Result of a 2-way `PROC SURVEYFREQ` cross-tabulation.
#[derive(Debug, Clone)]
pub struct TwoWayFreqResult {
    /// Distinct row levels.
    pub row_levels: Vec<String>,
    /// Distinct column levels.
    pub col_levels: Vec<String>,
    /// Row-major cells (`row_levels.len() * col_levels.len()`).
    pub cells: Vec<TwoWayCell>,
    /// In-domain observations.
    pub n_domain: usize,
    /// Sum of domain weights.
    pub sum_weights_domain: f64,
    /// Number of strata (retained unconditionally).
    pub n_strata: usize,
    /// Number of PSUs (retained unconditionally).
    pub n_psus: usize,
    /// Independence hypothesis test suite (Rao-Scott 1st/2nd order + Wald F).
    pub tests: RaoScottTests,
}

/// Computes a 1-way `PROC SURVEYFREQ` frequency table with optional null proportions `null_probs`.
pub fn surveyfreq_oneway(
    design: &SurveyDesign,
    cat_labels: &[String],
    null_probs: Option<&[f64]>,
    domain: Option<&[bool]>,
    spec: &SurveyFreqSpec,
) -> Result<OneWayFreqResult> {
    let n_obs = design.n_obs();
    if cat_labels.len() != n_obs {
        return Err(SurveyError::DimensionMismatch(format!(
            "cat_labels len {} != n_obs {n_obs}",
            cat_labels.len()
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
    let mut level_map: BTreeMap<String, usize> = BTreeMap::new();
    let mut levels: Vec<String> = Vec::new();
    let mut obs_cat: Vec<Option<usize>> = vec![None; n_obs];
    let mut n_domain = 0usize;
    let mut sum_w = 0.0;

    for i in 0..n_obs {
        let in_dom = domain.map(|d| d[i]).unwrap_or(true);
        if !in_dom || w_full[i] <= 0.0 {
            continue;
        }
        n_domain += 1;
        sum_w += w_full[i];
        let lbl = &cat_labels[i];
        let cid = if let Some(&id) = level_map.get(lbl) {
            id
        } else {
            let next = levels.len();
            level_map.insert(lbl.clone(), next);
            levels.push(lbl.clone());
            next
        };
        obs_cat[i] = Some(cid);
    }

    let k = levels.len();
    if k == 0 || n_domain == 0 {
        return Err(SurveyError::InvalidDesign(
            "SURVEYFREQ 1-way requires at least 1 in-domain observation".into(),
        ));
    }

    let p0: Vec<f64> = if let Some(np) = null_probs {
        if np.len() != k {
            return Err(SurveyError::DimensionMismatch(format!(
                "null_probs len {} != categories {k}",
                np.len()
            )));
        }
        if np.iter().any(|v| !v.is_finite() || *v <= 0.) {
            return Err(SurveyError::InvalidSpec(
                "null probabilities must be positive and finite".into(),
            ));
        }
        let s: f64 = np.iter().sum();
        if (s - 1.0).abs() > 1e-6 {
            return Err(SurveyError::InvalidSpec(
                "null_probs must sum to 1.0".into(),
            ));
        }
        np.to_vec()
    } else {
        vec![1.0 / (k as f64); k]
    };

    let mut counts = vec![0usize; k];
    let mut tot_w = vec![0.0; k];
    for i in 0..n_obs {
        if let Some(c) = obs_cat[i] {
            counts[c] += 1;
            tot_w[c] += w_full[i];
        }
    }
    let props: Vec<f64> = tot_w.iter().map(|&t| t / sum_w).collect();

    // Taylor scores for totals (first K cols) and proportions (next K cols)
    let (vcov_tot, vcov_prop) = match design.vce() {
        VceMethod::Taylor => {
            let mut scores_t = vec![0.0; n_obs * k];
            let mut scores_p = vec![0.0; n_obs * k];
            let inv_sum_w = 1.0 / sum_w;
            for i in 0..n_obs {
                if let Some(c) = obs_cat[i] {
                    let wi = w_full[i];
                    scores_t[i * k + c] = wi;
                    let row_p = &mut scores_p[i * k..(i + 1) * k];
                    for j in 0..k {
                        let ind = if j == c { 1.0 } else { 0.0 };
                        row_p[j] = wi * inv_sum_w * (ind - props[j]);
                    }
                }
            }
            (
                design.taylor_variance_of_totals(&scores_t, k)?,
                design.taylor_variance_of_totals(&scores_p, k)?,
            )
        }
        _ => {
            let mut full_tp = Vec::with_capacity(2 * k);
            full_tp.extend_from_slice(&tot_w);
            full_tp.extend_from_slice(&props);
            let vcov_all =
                design.replicate_variance(&full_tp, spec.n_boot, spec.seed, |w_rep| {
                    let mut t_r = vec![0.0; k];
                    let mut sw_r = 0.0;
                    for i in 0..n_obs {
                        if let Some(c) = obs_cat[i] {
                            t_r[c] += w_rep[i];
                            sw_r += w_rep[i];
                        }
                    }
                    let mut out = Vec::with_capacity(2 * k);
                    out.extend_from_slice(&t_r);
                    let inv_sw = if sw_r > 0.0 { 1.0 / sw_r } else { 0.0 };
                    for &tr in &t_r {
                        out.push(tr * inv_sw);
                    }
                    Ok(out)
                })?;
            let mut vt = vec![0.0; k * k];
            let mut vp = vec![0.0; k * k];
            let dim2 = 2 * k;
            for a in 0..k {
                for b in 0..k {
                    vt[a * k + b] = vcov_all[a * dim2 + b];
                    vp[a * k + b] = vcov_all[(k + a) * dim2 + (k + b)];
                }
            }
            (vt, vp)
        }
    };

    let n_dom_f = n_domain as f64;
    let mut cells = Vec::with_capacity(k);
    for j in 0..k {
        let vp = vcov_prop[j * k + j].max(0.0);
        let vsrs = if n_domain > 1 {
            props[j] * (1.0 - props[j]) / (n_dom_f - 1.0)
        } else {
            vp
        };
        let deff = if vsrs > 1e-30 { vp / vsrs } else { 1.0 };
        cells.push(OneWayCell {
            level: levels[j].clone(),
            count: counts[j],
            weighted_total: tot_w[j],
            total_se: vcov_tot[j * k + j].max(0.0).sqrt(),
            proportion: props[j],
            proportion_se: vp.sqrt(),
            deff,
        });
    }

    // 1-way Rao-Scott goodness-of-fit test on q = k - 1 dimensions
    let df_design = design.design_df();
    let (pearson_chi2, rs1_chi2, rs1_p, rs2_chi2, satt_df, rs2_f, rs2_p) = if k >= 2 {
        let mut x2 = 0.0;
        for j in 0..k {
            let d = props[j] - p0[j];
            x2 += n_dom_f * d * d / p0[j].max(1e-30);
        }
        let q = k - 1;
        let mut v_sub = vec![0.0; q * q];
        let mut v0_sub = vec![0.0; q * q];
        for a in 0..q {
            for b in 0..q {
                v_sub[a * q + b] = vcov_prop[a * k + b];
                let d_ab = if a == b { p0[a] } else { 0.0 };
                v0_sub[a * q + b] = (d_ab - p0[a] * p0[b]) / n_dom_f;
            }
        }
        let (mean_d, a2) = generalized_deff_moments(&v_sub, &v0_sub, q)?;
        let rs1 = x2 / mean_d.max(1e-30);
        let rs1_p = chi2_sf(rs1, q as f64);
        let df_eff = (q as f64) / (1.0 + a2);
        let rs2 = rs1 / (1.0 + a2);
        let rs2_f = rs1 / (q as f64);
        let rs2_p = f_sf(rs2_f, df_eff, df_eff * (df_design.max(1) as f64));
        (x2, rs1, rs1_p, rs2, df_eff, rs2_f, rs2_p)
    } else {
        (0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    };

    Ok(OneWayFreqResult {
        cells,
        n_domain,
        sum_weights_domain: sum_w,
        df: df_design,
        pearson_chi2,
        rao_scott_first_chi2: rs1_chi2,
        rao_scott_first_p: rs1_p,
        rao_scott_second_chi2: rs2_chi2,
        satterthwaite_df: satt_df,
        rao_scott_second_f: rs2_f,
        rao_scott_second_p: rs2_p,
    })
}

/// Computes a 2-way `PROC SURVEYFREQ` cross-tabulation with Rao-Scott 1st/2nd-order and Wald F tests.
pub fn surveyfreq_twoway(
    design: &SurveyDesign,
    row_labels: &[String],
    col_labels: &[String],
    domain: Option<&[bool]>,
    spec: &SurveyFreqSpec,
) -> Result<TwoWayFreqResult> {
    let n_obs = design.n_obs();
    if row_labels.len() != n_obs || col_labels.len() != n_obs {
        return Err(SurveyError::DimensionMismatch(
            "row_labels and col_labels must match design n_obs".into(),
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

    let w_full = design.weights();
    let mut row_map: BTreeMap<String, usize> = BTreeMap::new();
    let mut col_map: BTreeMap<String, usize> = BTreeMap::new();
    let mut row_levels = Vec::new();
    let mut col_levels = Vec::new();
    let mut obs_rc: Vec<Option<(usize, usize)>> = vec![None; n_obs];
    let mut n_domain = 0usize;
    let mut sum_w = 0.0;

    for i in 0..n_obs {
        let in_dom = domain.map(|d| d[i]).unwrap_or(true);
        if !in_dom || w_full[i] <= 0.0 {
            continue;
        }
        n_domain += 1;
        sum_w += w_full[i];

        let r_lbl = &row_labels[i];
        let rid = if let Some(&id) = row_map.get(r_lbl) {
            id
        } else {
            let next = row_levels.len();
            row_map.insert(r_lbl.clone(), next);
            row_levels.push(r_lbl.clone());
            next
        };
        let c_lbl = &col_labels[i];
        let cid = if let Some(&id) = col_map.get(c_lbl) {
            id
        } else {
            let next = col_levels.len();
            col_map.insert(c_lbl.clone(), next);
            col_levels.push(c_lbl.clone());
            next
        };
        obs_rc[i] = Some((rid, cid));
    }

    let r_len = row_levels.len();
    let c_len = col_levels.len();
    if r_len < 2 || c_len < 2 {
        return Err(SurveyError::InvalidSpec(format!(
            "2-way SURVEYFREQ requires >= 2 row and >= 2 col categories (got {r_len} x {c_len})"
        )));
    }
    let m_len = r_len * c_len;

    let mut counts = vec![0usize; m_len];
    let mut tot_w = vec![0.0; m_len];
    for i in 0..n_obs {
        if let Some((r, c)) = obs_rc[i] {
            let idx = r * c_len + c;
            counts[idx] += 1;
            tot_w[idx] += w_full[i];
        }
    }
    let props: Vec<f64> = tot_w.iter().map(|&t| t / sum_w).collect();

    let mut row_props = vec![0.0; r_len];
    let mut col_props = vec![0.0; c_len];
    for r in 0..r_len {
        for c in 0..c_len {
            let p_rc = props[r * c_len + c];
            row_props[r] += p_rc;
            col_props[c] += p_rc;
        }
    }

    let (vcov_tot, vcov_prop) = match design.vce() {
        VceMethod::Taylor => {
            let mut scores_t = vec![0.0; n_obs * m_len];
            let mut scores_p = vec![0.0; n_obs * m_len];
            let inv_sum_w = 1.0 / sum_w;
            for i in 0..n_obs {
                if let Some((r, c)) = obs_rc[i] {
                    let wi = w_full[i];
                    let cell_idx = r * c_len + c;
                    scores_t[i * m_len + cell_idx] = wi;
                    let row_p = &mut scores_p[i * m_len..(i + 1) * m_len];
                    for m in 0..m_len {
                        let ind = if m == cell_idx { 1.0 } else { 0.0 };
                        row_p[m] = wi * inv_sum_w * (ind - props[m]);
                    }
                }
            }
            (
                design.taylor_variance_of_totals(&scores_t, m_len)?,
                design.taylor_variance_of_totals(&scores_p, m_len)?,
            )
        }
        _ => {
            let mut full_tp = Vec::with_capacity(2 * m_len);
            full_tp.extend_from_slice(&tot_w);
            full_tp.extend_from_slice(&props);
            let vcov_all =
                design.replicate_variance(&full_tp, spec.n_boot, spec.seed, |w_rep| {
                    let mut t_r = vec![0.0; m_len];
                    let mut sw_r = 0.0;
                    for i in 0..n_obs {
                        if let Some((r, c)) = obs_rc[i] {
                            let wi = w_rep[i];
                            t_r[r * c_len + c] += wi;
                            sw_r += wi;
                        }
                    }
                    let mut out = Vec::with_capacity(2 * m_len);
                    out.extend_from_slice(&t_r);
                    let inv_sw = if sw_r > 0.0 { 1.0 / sw_r } else { 0.0 };
                    for &tr in &t_r {
                        out.push(tr * inv_sw);
                    }
                    Ok(out)
                })?;
            let mut vt = vec![0.0; m_len * m_len];
            let mut vp = vec![0.0; m_len * m_len];
            let dim2 = 2 * m_len;
            for a in 0..m_len {
                for b in 0..m_len {
                    vt[a * m_len + b] = vcov_all[a * dim2 + b];
                    vp[a * m_len + b] = vcov_all[(m_len + a) * dim2 + (m_len + b)];
                }
            }
            (vt, vp)
        }
    };

    let n_dom_f = n_domain as f64;
    let mut cells = Vec::with_capacity(m_len);
    for r in 0..r_len {
        for c in 0..c_len {
            let idx = r * c_len + c;
            let p_rc = props[idx];
            let vp = vcov_prop[idx * m_len + idx].max(0.0);
            let vsrs = if n_domain > 1 {
                p_rc * (1.0 - p_rc) / (n_dom_f - 1.0)
            } else {
                vp
            };
            let deff = if vsrs > 1e-30 { vp / vsrs } else { 1.0 };
            cells.push(TwoWayCell {
                row_idx: r,
                col_idx: c,
                row_level: row_levels[r].clone(),
                col_level: col_levels[c].clone(),
                count: counts[idx],
                weighted_total: tot_w[idx],
                total_se: vcov_tot[idx * m_len + idx].max(0.0).sqrt(),
                cell_proportion: p_rc,
                cell_se: vp.sqrt(),
                row_proportion: if row_props[r] > 0.0 {
                    p_rc / row_props[r]
                } else {
                    0.0
                },
                col_proportion: if col_props[c] > 0.0 {
                    p_rc / col_props[c]
                } else {
                    0.0
                },
                deff,
            });
        }
    }

    // Rao-Scott 1st/2nd-order & Wald tests
    let q = (r_len - 1) * (c_len - 1);
    let mut p0 = vec![0.0; m_len];
    let mut pearson_chi2 = 0.0;
    let mut g2 = 0.0;
    for (r, &rp) in row_props.iter().enumerate().take(r_len) {
        for (c, &cp) in col_props.iter().enumerate().take(c_len) {
            let idx = r * c_len + c;
            let e_rc = rp * cp;
            p0[idx] = e_rc;
            let diff = props[idx] - e_rc;
            if e_rc > 0.0 {
                pearson_chi2 += n_dom_f * diff * diff / e_rc;
                if props[idx] > 0.0 {
                    g2 += 2.0 * n_dom_f * props[idx] * (props[idx] / e_rc).ln();
                }
            }
        }
    }

    // Contrast Jacobian C_mat (q x m_len) of h_{rc} = p_{rc} - p_{r.} * p_{.c} for r < R-1, c < C-1
    let mut c_mat = vec![0.0; q * m_len];
    let mut h_vec = vec![0.0; q];
    let mut row_i = 0usize;
    for (r, &rp) in row_props.iter().enumerate().take(r_len - 1) {
        for (c, &cp) in col_props.iter().enumerate().take(c_len - 1) {
            let idx = r * c_len + c;
            h_vec[row_i] = props[idx] - rp * cp;
            for r_p in 0..r_len {
                for c_p in 0..c_len {
                    let col_j = r_p * c_len + c_p;
                    let mut val = 0.0;
                    if r_p == r && c_p == c {
                        val += 1.0;
                    }
                    if r_p == r {
                        val -= col_props[c];
                    }
                    if c_p == c {
                        val -= row_props[r];
                    }
                    c_mat[row_i * m_len + col_j] = val;
                }
            }
            row_i += 1;
        }
    }

    // SRS covariance matrix under independence: Sigma_0 = (diag(p0) - p0 p0^T) / n_domain
    let mut sigma_srs = vec![0.0; m_len * m_len];
    for a in 0..m_len {
        for b in 0..m_len {
            let d = if a == b { p0[a] } else { 0.0 };
            sigma_srs[a * m_len + b] = (d - p0[a] * p0[b]) / n_dom_f;
        }
    }

    let v_h = sandwich_ava_t(&c_mat, &vcov_prop, q, m_len)?;
    let v0_h = sandwich_ava_t(&c_mat, &sigma_srs, q, m_len)?;

    let (mean_deff, cv_deff_sq) = generalized_deff_moments(&v_h, &v0_h, q)?;
    let df_design = design.design_df();

    let rs1_chi2 = pearson_chi2 / mean_deff.max(1e-30);
    let rs1_p = chi2_sf(rs1_chi2, q as f64);

    let satt_df1 = (q as f64) / (1.0 + cv_deff_sq);
    let satt_df2 = satt_df1 * (df_design.max(1) as f64);
    let rs2_chi2 = rs1_chi2 / (1.0 + cv_deff_sq);
    let rs2_chi2_p = chi2_sf(rs2_chi2, satt_df1);
    let rs_f = rs1_chi2 / (q as f64);
    let rs_f_p = f_sf(rs_f, satt_df1, satt_df2);

    // Wald chi2 & Wald F
    let wald_chi2 = match solve_linear(&v_h, &h_vec, q) {
        Ok(sol) => h_vec
            .iter()
            .zip(sol.iter())
            .map(|(a, b)| a * b)
            .sum::<f64>()
            .max(0.0),
        Err(_) => f64::NAN,
    };
    let wald_chi2_p = chi2_sf(wald_chi2, q as f64);
    let wald_f = wald_chi2 / (q as f64);
    let df_denom = df_design.saturating_sub(q).saturating_add(1).max(1);
    let wald_f_adj = if df_design >= q {
        ((df_design - q + 1) as f64) / ((q as f64) * (df_design as f64)) * wald_chi2
    } else {
        f64::NAN
    };
    let wald_f_adj_p = f_sf(wald_f_adj, q as f64, df_denom as f64);

    Ok(TwoWayFreqResult {
        row_levels,
        col_levels,
        cells,
        n_domain,
        sum_weights_domain: sum_w,
        n_strata: design.n_strata(),
        n_psus: design.n_psus(),
        tests: RaoScottTests {
            pearson_chi2,
            likelihood_ratio_g2: g2,
            df_nominal: q,
            df_design,
            mean_deff,
            cv_deff_sq,
            rao_scott_1_chi2: rs1_chi2,
            rao_scott_1_p: rs1_p,
            rao_scott_2_chi2: rs2_chi2,
            satterthwaite_df1: satt_df1,
            satterthwaite_df2: satt_df2,
            rao_scott_2_chi2_p: rs2_chi2_p,
            rao_scott_f: rs_f,
            rao_scott_f_p: rs_f_p,
            wald_chi2,
            wald_chi2_p,
            wald_f,
            wald_f_adj,
            wald_f_adj_p,
        },
    })
}

/// Computes `(mean_delta, cv_delta_sq)` from eigenvalues of `V0^{-1} V_design`.
fn generalized_deff_moments(v_design: &[f64], v0: &[f64], q: usize) -> Result<(f64, f64)> {
    if q == 0 {
        return Ok((1.0, 0.0));
    }
    if q == 1 {
        let d = if v0[0] > 1e-30 {
            (v_design[0] / v0[0]).max(1e-12)
        } else {
            1.0
        };
        return Ok((d, 0.0));
    }
    // Symmetrized generalized eigenvalue problem via Cholesky L of v0:
    // L^{-1} * V_design * L^{-T} has identical eigenvalues to V0^{-1} V_design.
    let mut l = vec![0.0; q * q];
    for i in 0..q {
        for j in 0..=i {
            let mut sum = v0[i * q + j];
            for k in 0..j {
                sum -= l[i * q + k] * l[j * q + k];
            }
            if i == j {
                if sum <= 1e-30 {
                    // Degenerate zero-count marginal cell fallback
                    let v0_inv = invert_matrix(v0, q)?;
                    let prod = mat_mul(&v0_inv, v_design, q, q, q)?;
                    let mut tr = 0.0;
                    for r in 0..q {
                        tr += prod[r * q + r];
                    }
                    let prod2 = mat_mul(&prod, &prod, q, q, q)?;
                    let mut tr2 = 0.0;
                    for r in 0..q {
                        tr2 += prod2[r * q + r];
                    }
                    let mean_d = (tr / (q as f64)).max(1e-12);
                    let a2 = ((tr2 / (q as f64)) / (mean_d * mean_d) - 1.0).max(0.0);
                    return Ok((mean_d, a2));
                }
                l[i * q + j] = sum.sqrt();
            } else {
                l[i * q + j] = sum / l[j * q + j];
            }
        }
    }
    let l_inv = invert_matrix(&l, q)?;
    let sim = sandwich_ava_t(&l_inv, v_design, q, q)?;
    let eigs = symmetric_eigenvalues(&sim, q)?;
    let q_f = q as f64;
    let sum1: f64 = eigs.iter().map(|&e| e.max(0.0)).sum();
    let sum2: f64 = eigs.iter().map(|&e| e.max(0.0).powi(2)).sum();
    let mean_d = (sum1 / q_f).max(1e-12);
    let a2 = ((sum2 / q_f) / (mean_d * mean_d) - 1.0).max(0.0);
    Ok((mean_d, a2))
}
