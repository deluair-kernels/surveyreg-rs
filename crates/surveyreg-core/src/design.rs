//! Complex probability-survey design representation, Taylor linearization variance,
//! replicate weight generation (BRR, Fay-BRR, JK1, JKn, Rao-Wu-Yue-Beaumont bootstrap),
//! finite-population correction (FPC), and unconditional `DOMAIN` variance handling.

use crate::error::{Result, SurveyError};
use crate::json::JsonValue;
use std::collections::BTreeMap;
use std::thread;

/// Policy for handling strata containing a single PSU (`n_h == 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LonelyPsuPolicy {
    /// Return an error if any stratum has only one PSU.
    #[default]
    Fail,
    /// Treat single-PSU strata as certainty strata (`0` variance contribution).
    Certainty,
    /// Remove single-PSU strata from variance calculation (`0` variance contribution).
    Remove,
    /// Adjust single-PSU variance by centering at the grand stratum mean across all strata.
    Adjust,
    /// Substitute the average variance of multi-PSU strata for each single-PSU stratum.
    Average,
}

impl LonelyPsuPolicy {
    /// Parses a policy string (`"fail"`, `"certainty"`, `"remove"`, `"adjust"`, `"average"`).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fail" | "error" => Ok(Self::Fail),
            "certainty" => Ok(Self::Certainty),
            "remove" => Ok(Self::Remove),
            "adjust" => Ok(Self::Adjust),
            "average" | "avg" => Ok(Self::Average),
            other => Err(SurveyError::InvalidDesign(format!(
                "unknown lonely_psu policy '{other}'"
            ))),
        }
    }
}

/// Finite-population correction specification per observation.
#[derive(Debug, Clone, PartialEq)]
pub enum FpcSpec {
    /// Stratum population size `N_h >= n_h` (sampling fraction `f_h = n_h / N_h`).
    PopulationSize(Vec<f64>),
    /// Stratum sampling fraction `0 <= f_h <= 1`.
    SamplingFraction(Vec<f64>),
    /// Auto-detect per stratum: values `> 1` are `N_h`, values in `[0, 1]` are `f_h`.
    Auto(Vec<f64>),
}

/// Variance-covariance estimation (VCE) method.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum VceMethod {
    /// Multi-stage stratified cluster Taylor-series linearization.
    #[default]
    Taylor,
    /// Balanced Repeated Replication (BRR, `rho = 0`).
    Brr,
    /// Fay's modified BRR (`0 <= rho < 1`).
    FayBrr {
        /// Fay's perturbation coefficient `rho` (`0 <= rho < 1`).
        rho: f64,
    },
    /// Unstratified Delete-1 Jackknife (`JK1`).
    Jackknife1,
    /// Stratified Delete-1 Jackknife (`JKn`).
    JackknifeN,
    /// Rao-Wu-Yue-Beaumont rescaled survey bootstrap.
    BootstrapRaoWu,
}

/// Precomputed or user-supplied replicate weights and variance scaling factors.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplicateWeights {
    /// Replicate weight columns (`R` columns, each of length `n_obs`).
    pub weights: Vec<Vec<f64>>,
    /// Global variance multiplier (e.g., `1/R`, `1/(R*(1-rho)^2)`, `(R-1)/R`).
    pub scale: f64,
    /// Optional per-replicate multiplier `c_r` (e.g., `(1 - f_h)*(n_h - 1)/n_h` for JKn).
    pub r_scales: Option<Vec<f64>>,
    /// If `true`, center deviations around full-sample estimate `theta_hat`; otherwise replicate mean.
    pub mse: bool,
}

impl ReplicateWeights {
    /// Creates a new validated [`ReplicateWeights`] container.
    pub fn new(
        weights: Vec<Vec<f64>>,
        scale: f64,
        r_scales: Option<Vec<f64>>,
        mse: bool,
    ) -> Result<Self> {
        if weights.is_empty() {
            return Err(SurveyError::InvalidDesign(
                "replicate weights must contain at least one replicate".into(),
            ));
        }
        let n = weights[0].len();
        for (r, col) in weights.iter().enumerate() {
            if col.len() != n {
                return Err(SurveyError::DimensionMismatch(format!(
                    "replicate {r} length {} != {n}",
                    col.len()
                )));
            }
            for &w in col {
                if !w.is_finite() || w < 0.0 {
                    return Err(SurveyError::InvalidValue(format!(
                        "replicate weight in column {r} must be finite and >= 0 (got {w})"
                    )));
                }
            }
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(SurveyError::InvalidDesign(format!(
                "replicate scale must be positive and finite (got {scale})"
            )));
        }
        if let Some(ref rs) = r_scales {
            if rs.len() != weights.len() {
                return Err(SurveyError::DimensionMismatch(format!(
                    "r_scales length {} != replicate count {}",
                    rs.len(),
                    weights.len()
                )));
            }
            for &v in rs {
                if !v.is_finite() || v < 0.0 {
                    return Err(SurveyError::InvalidValue(
                        "r_scales entries must be finite and >= 0".into(),
                    ));
                }
            }
        }
        Ok(Self {
            weights,
            scale,
            r_scales,
            mse,
        })
    }

    /// Number of replicates `R`.
    pub fn n_replicates(&self) -> usize {
        self.weights.len()
    }
}

/// Complete complex probability-survey design specification.
#[derive(Debug, Clone)]
pub struct SurveyDesign {
    n_obs: usize,
    weights: Vec<f64>,
    psu_ids: Vec<usize>,
    stage2_groups: Option<Vec<Vec<Vec<usize>>>>,
    strata_psus: Vec<Vec<usize>>,
    pub(crate) psu_obs: Vec<Vec<usize>>,
    psu_stratum: Vec<usize>,
    fpc_per_stratum: Vec<f64>,
    stage2_fpc_per_psu: Option<Vec<f64>>,
    lonely_psu: LonelyPsuPolicy,
    vce: VceMethod,
    replicate_weights: Option<ReplicateWeights>,
    threads: Option<usize>,
}

impl SurveyDesign {
    /// Constructs a [`SurveyDesign`] from observation weights and optional strata, PSU, and FPC.
    pub fn new(
        weights: Vec<f64>,
        strata: Option<Vec<usize>>,
        psu: Option<Vec<usize>>,
        fpc: Option<FpcSpec>,
        lonely_psu: LonelyPsuPolicy,
    ) -> Result<Self> {
        let n_obs = weights.len();
        if n_obs == 0 {
            return Err(SurveyError::InvalidDesign(
                "survey dataset cannot be empty".into(),
            ));
        }
        let mut sum_w = 0.0;
        for (i, &w) in weights.iter().enumerate() {
            if !w.is_finite() || w < 0.0 {
                return Err(SurveyError::InvalidValue(format!(
                    "weight[{i}]={w} must be finite and non-negative"
                )));
            }
            sum_w += w;
        }
        if !sum_w.is_finite() || sum_w <= 0.0 {
            return Err(SurveyError::InvalidDesign(
                "sum of survey weights must be strictly positive".into(),
            ));
        }

        let raw_strata = match strata {
            Some(s) => {
                if s.len() != n_obs {
                    return Err(SurveyError::DimensionMismatch(format!(
                        "strata len {} != n_obs {n_obs}",
                        s.len()
                    )));
                }
                s
            }
            None => vec![0; n_obs],
        };

        let raw_psu = match psu {
            Some(p) => {
                if p.len() != n_obs {
                    return Err(SurveyError::DimensionMismatch(format!(
                        "psu len {} != n_obs {n_obs}",
                        p.len()
                    )));
                }
                p
            }
            None => (0..n_obs).collect(),
        };

        // Normalize strata IDs preserving first appearance
        let mut stratum_map: BTreeMap<usize, usize> = BTreeMap::new();
        let mut strata_ids = Vec::with_capacity(n_obs);
        for &s in &raw_strata {
            let sid = if let Some(&existing) = stratum_map.get(&s) {
                existing
            } else {
                let next = stratum_map.len();
                stratum_map.insert(s, next);
                next
            };
            strata_ids.push(sid);
        }
        let n_strata = stratum_map.len();

        // Nest PSUs within strata: (stratum_id, raw_psu) -> global psu_id
        let mut psu_map: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut psu_ids = Vec::with_capacity(n_obs);
        let mut strata_psus: Vec<Vec<usize>> = vec![Vec::new(); n_strata];
        let mut psu_obs: Vec<Vec<usize>> = Vec::new();
        let mut psu_stratum: Vec<usize> = Vec::new();

        for i in 0..n_obs {
            let sid = strata_ids[i];
            let key = (sid, raw_psu[i]);
            let pid = if let Some(&existing) = psu_map.get(&key) {
                existing
            } else {
                let next = psu_obs.len();
                psu_map.insert(key, next);
                strata_psus[sid].push(next);
                psu_obs.push(Vec::new());
                psu_stratum.push(sid);
                next
            };
            psu_ids.push(pid);
            psu_obs[pid].push(i);
        }

        // Validate lonely PSUs early when Fail policy is active
        if lonely_psu == LonelyPsuPolicy::Fail {
            for (h, psus) in strata_psus.iter().enumerate() {
                if psus.len() == 1 {
                    return Err(SurveyError::InvalidDesign(format!(
                        "stratum index {h} has only 1 PSU and lonely_psu=fail"
                    )));
                }
            }
        }

        // Resolve per-stratum FPC sampling fraction f_h in [0, 1]
        let mut fpc_per_stratum = vec![0.0; n_strata];
        if let Some(spec) = fpc {
            let (vals, is_pop_opt) = match spec {
                FpcSpec::PopulationSize(v) => (v, Some(true)),
                FpcSpec::SamplingFraction(v) => (v, Some(false)),
                FpcSpec::Auto(v) => (v, None),
            };
            if vals.len() != n_obs {
                return Err(SurveyError::DimensionMismatch(format!(
                    "fpc len {} != n_obs {n_obs}",
                    vals.len()
                )));
            }
            let mut seen = vec![None::<f64>; n_strata];
            for i in 0..n_obs {
                let h = strata_ids[i];
                let val = vals[i];
                if !val.is_finite() || val < 0.0 {
                    return Err(SurveyError::InvalidValue(format!(
                        "fpc[{i}]={val} must be finite and >= 0"
                    )));
                }
                if let Some(prev) = seen[h] {
                    if (prev - val).abs() > 1e-10 {
                        return Err(SurveyError::InvalidDesign(format!(
                            "inconsistent FPC values within stratum index {h}: {prev} vs {val}"
                        )));
                    }
                } else {
                    seen[h] = Some(val);
                }
            }
            for h in 0..n_strata {
                let raw = seen[h].unwrap_or(0.0);
                let n_h = strata_psus[h].len() as f64;
                let as_pop = match is_pop_opt {
                    Some(b) => b,
                    None => raw > 1.0,
                };
                let f_h = if as_pop {
                    if raw < n_h {
                        return Err(SurveyError::InvalidDesign(format!(
                            "population size N_h={raw} < sample PSUs n_h={n_h} in stratum {h}"
                        )));
                    }
                    if raw == 0.0 {
                        0.0
                    } else {
                        n_h / raw
                    }
                } else {
                    if raw > 1.0 {
                        return Err(SurveyError::InvalidDesign(format!(
                            "sampling fraction f_h={raw} > 1.0 in stratum {h}"
                        )));
                    }
                    raw
                };
                fpc_per_stratum[h] = f_h;
            }
        }

        Ok(Self {
            n_obs,
            weights,
            psu_ids,
            stage2_groups: None,
            strata_psus,
            psu_obs,
            psu_stratum,
            fpc_per_stratum,
            stage2_fpc_per_psu: None,
            lonely_psu,
            vce: VceMethod::Taylor,
            replicate_weights: None,
            threads: None,
        })
    }

    /// Attaches Stage-2 sub-sampling cluster IDs and optional Stage-2 FPC (`N_2hj` or `f_2hj`).
    pub fn with_stage2(
        mut self,
        stage2_psu: Vec<usize>,
        stage2_fpc: Option<Vec<f64>>,
    ) -> Result<Self> {
        if stage2_psu.len() != self.n_obs {
            return Err(SurveyError::DimensionMismatch(format!(
                "stage2_psu len {} != n_obs {}",
                stage2_psu.len(),
                self.n_obs
            )));
        }
        let n_psus = self.psu_obs.len();
        let mut ssu_map: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut s2_ids = Vec::with_capacity(self.n_obs);
        let mut psu_ssu_counts = vec![0usize; n_psus];
        for (i, &s2_raw) in stage2_psu.iter().enumerate().take(self.n_obs) {
            let pid = self.psu_ids[i];
            let key = (pid, s2_raw);
            let sid = if let Some(&existing) = ssu_map.get(&key) {
                existing
            } else {
                let next = ssu_map.len();
                ssu_map.insert(key, next);
                psu_ssu_counts[pid] += 1;
                next
            };
            s2_ids.push(sid);
        }

        let s2_fpc_per_psu = if let Some(vals) = stage2_fpc {
            if vals.len() != self.n_obs {
                return Err(SurveyError::DimensionMismatch(format!(
                    "stage2_fpc len {} != n_obs {}",
                    vals.len(),
                    self.n_obs
                )));
            }
            let mut out = vec![0.0; n_psus];
            for pid in 0..n_psus {
                let first_obs = self.psu_obs[pid][0];
                let raw = vals[first_obs];
                if !raw.is_finite() || raw < 0.0 {
                    return Err(SurveyError::InvalidValue(
                        "stage2_fpc must be finite >= 0".into(),
                    ));
                }
                if self.psu_obs[pid].iter().any(|&i| vals[i] != raw) {
                    return Err(SurveyError::InvalidDesign(
                        "inconsistent stage two FPC within PSU".into(),
                    ));
                }
                let m_hj = psu_ssu_counts[pid] as f64;
                out[pid] = if raw > 1.0 {
                    if raw < m_hj {
                        return Err(SurveyError::InvalidDesign(format!(
                            "stage2 N_2={raw} < m_hj={m_hj}"
                        )));
                    }
                    m_hj / raw
                } else {
                    raw
                };
            }
            Some(out)
        } else {
            None
        };

        let mut groups = vec![Vec::new(); n_psus];
        let mut units = vec![Vec::new(); ssu_map.len()];
        for (i, id) in s2_ids.into_iter().enumerate() {
            units[id].push(i);
        }
        for unit in units {
            groups[self.psu_ids[unit[0]]].push(unit);
        }
        self.stage2_groups = Some(groups);
        self.stage2_fpc_per_psu = s2_fpc_per_psu;
        Ok(self)
    }

    /// Sets the variance-covariance estimation method and optional pre-supplied replicate weights.
    pub fn with_vce(
        mut self,
        vce: VceMethod,
        replicates: Option<ReplicateWeights>,
    ) -> Result<Self> {
        if let VceMethod::FayBrr { rho } = vce {
            if !(0.0..1.0).contains(&rho) {
                return Err(SurveyError::InvalidDesign(format!(
                    "Fay BRR rho must be in [0, 1), got {rho}"
                )));
            }
        }
        if let Some(ref rep) = replicates {
            if rep.weights[0].len() != self.n_obs {
                return Err(SurveyError::DimensionMismatch(format!(
                    "replicate weight length {} != n_obs {}",
                    rep.weights[0].len(),
                    self.n_obs
                )));
            }
        }
        self.vce = vce;
        self.replicate_weights = replicates;
        Ok(self)
    }

    /// Configures explicit thread count (`None` = `available_parallelism`, `Some(1)` = single-threaded).
    pub fn with_threads(mut self, threads: Option<usize>) -> Self {
        self.threads = threads.map(|t| t.max(1));
        self
    }

    /// Replaces observation weights (and optionally replicate weights) while preserving
    /// strata, PSUs, Stage-2 structure, FPC, lonely-PSU policy, VCE, and thread configuration.
    pub fn with_calibrated_weights(
        mut self,
        new_weights: Vec<f64>,
        new_replicates: Option<ReplicateWeights>,
    ) -> Result<Self> {
        if new_weights.len() != self.n_obs {
            return Err(SurveyError::DimensionMismatch(format!(
                "calibrated weights len {} != n_obs {}",
                new_weights.len(),
                self.n_obs
            )));
        }
        let mut sum_w = 0.0;
        for (i, &w) in new_weights.iter().enumerate() {
            if !w.is_finite() || w < 0.0 {
                return Err(SurveyError::InvalidValue(format!(
                    "calibrated weight[{i}]={w} must be finite and >= 0"
                )));
            }
            sum_w += w;
        }
        if !sum_w.is_finite() || sum_w <= 0.0 {
            return Err(SurveyError::InvalidDesign(
                "sum of calibrated weights must be strictly positive".into(),
            ));
        }
        if let Some(ref rep) = new_replicates {
            if rep.weights[0].len() != self.n_obs {
                return Err(SurveyError::DimensionMismatch(format!(
                    "calibrated replicate weights len {} != n_obs {}",
                    rep.weights[0].len(),
                    self.n_obs
                )));
            }
        }
        self.weights = new_weights;
        if let Some(rep) = new_replicates {
            self.replicate_weights = Some(rep);
        }
        Ok(self)
    }

    /// Returns number of observations.
    pub fn n_obs(&self) -> usize {
        self.n_obs
    }

    /// Returns full-sample observation weights.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Returns number of strata.
    pub fn n_strata(&self) -> usize {
        self.strata_psus.len()
    }

    /// Returns total number of primary sampling units (PSUs).
    pub fn n_psus(&self) -> usize {
        self.psu_obs.len()
    }

    /// Returns design degrees of freedom (`n_psus - n_strata`, or replicate count when unclustered).
    pub fn design_df(&self) -> usize {
        let taylor_df = self.n_psus().saturating_sub(self.n_strata());
        match self.vce {
            VceMethod::Taylor => taylor_df.max(1),
            _ => {
                if taylor_df > 0 {
                    taylor_df
                } else if let Some(ref rep) = self.replicate_weights {
                    rep.n_replicates().max(1)
                } else {
                    1
                }
            }
        }
    }

    /// Returns the configured VCE method.
    pub fn vce(&self) -> VceMethod {
        self.vce
    }

    /// Returns the configured lonely-PSU policy.
    pub fn lonely_psu(&self) -> LonelyPsuPolicy {
        self.lonely_psu
    }

    /// Returns configured thread count (`None` means auto).
    pub fn threads(&self) -> Option<usize> {
        self.threads
    }

    /// Returns effective worker threads used for parallel replicate evaluation.
    pub fn effective_threads(&self) -> usize {
        self.threads.unwrap_or_else(|| {
            thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        })
    }

    /// Returns a reference to attached replicate weights if present.
    pub fn replicate_weights(&self) -> Option<&ReplicateWeights> {
        self.replicate_weights.as_ref()
    }

    /// Ensures replicate weights are available for the configured [`VceMethod`], generating them
    /// automatically from the survey design if not explicitly supplied.
    pub fn ensure_replicates(&self, n_boot: usize, seed: u64) -> Result<ReplicateWeights> {
        if let Some(ref rep) = self.replicate_weights {
            return Ok(rep.clone());
        }
        match self.vce {
            VceMethod::Taylor => Err(SurveyError::InvalidSpec(
                "Taylor VCE does not use replicate weights".into(),
            )),
            VceMethod::Brr => self.generate_brr_weights(0.0),
            VceMethod::FayBrr { rho } => self.generate_brr_weights(rho),
            VceMethod::Jackknife1 => self.generate_jk1_weights(),
            VceMethod::JackknifeN => self.generate_jkn_weights(),
            VceMethod::BootstrapRaoWu => self.generate_bootstrap_weights(n_boot, seed),
        }
    }

    /// Generates Balanced Repeated Replication (BRR / Fay-BRR) replicate weights using a
    /// Hadamard matrix of order `R` (`R = 4 * ceil((H + 1) / 4)` or next power of 2).
    ///
    /// Requires every stratum to have exactly 2 PSUs.
    pub fn generate_brr_weights(&self, rho: f64) -> Result<ReplicateWeights> {
        if !(0.0..1.0).contains(&rho) {
            return Err(SurveyError::InvalidDesign(format!(
                "Fay BRR rho must be in [0, 1), got {rho}"
            )));
        }
        let h_count = self.n_strata();
        for (h, psus) in self.strata_psus.iter().enumerate() {
            if psus.len() != 2 {
                return Err(SurveyError::InvalidDesign(format!(
                    "BRR requires exactly 2 PSUs per stratum, but stratum {h} has {}",
                    psus.len()
                )));
            }
        }
        let hadamard = build_hadamard(h_count + 1)?;
        let r_count = hadamard.len();
        let mut rep_cols = vec![vec![0.0; self.n_obs]; r_count];
        let delta = 1.0 - rho;

        for (r, h_row) in hadamard.iter().enumerate() {
            for (h, psus) in self.strata_psus.iter().enumerate() {
                let perturb = delta * (1. - self.fpc_per_stratum[h]).sqrt();
                let (plus_factor, minus_factor) = (1. + perturb, 1. - perturb);
                let sign = h_row[h + 1];
                let (f0, f1) = if sign > 0 {
                    (plus_factor, minus_factor)
                } else {
                    (minus_factor, plus_factor)
                };
                for &i in &self.psu_obs[psus[0]] {
                    rep_cols[r][i] = self.weights[i] * f0;
                }
                for &i in &self.psu_obs[psus[1]] {
                    rep_cols[r][i] = self.weights[i] * f1;
                }
            }
        }

        let scale = 1.0 / ((r_count as f64) * delta * delta);
        ReplicateWeights::new(rep_cols, scale, None, true)
    }

    /// Generates unstratified Delete-1 PSU Jackknife (`JK1`) replicate weights.
    pub fn generate_jk1_weights(&self) -> Result<ReplicateWeights> {
        if self.n_strata() != 1 {
            return Err(SurveyError::InvalidDesign(
                "use JKn for multiple strata".into(),
            ));
        }
        let r_count = self.n_psus();
        if r_count < 2 {
            return Err(SurveyError::InvalidDesign(
                "JK1 jackknife requires at least 2 PSUs".into(),
            ));
        }
        let mult = (r_count as f64) / ((r_count - 1) as f64);
        let mut rep_cols = Vec::with_capacity(r_count);
        for del_psu in 0..r_count {
            let mut col = self.weights.clone();
            for &i in &self.psu_obs[del_psu] {
                col[i] = 0.0;
            }
            for (pid, obs_list) in self.psu_obs.iter().enumerate() {
                if pid != del_psu {
                    for &i in obs_list {
                        col[i] *= mult;
                    }
                }
            }
            rep_cols.push(col);
        }
        let scale = ((r_count - 1) as f64) / (r_count as f64);
        ReplicateWeights::new(
            rep_cols,
            scale,
            Some(vec![1. - self.fpc_per_stratum[0]; r_count]),
            true,
        )
    }

    /// Generates stratified Delete-1 PSU Jackknife (`JKn`) replicate weights with FPC adjustment.
    pub fn generate_jkn_weights(&self) -> Result<ReplicateWeights> {
        let mut rep_cols = Vec::new();
        let mut r_scales = Vec::new();
        for (h, psus) in self.strata_psus.iter().enumerate() {
            let n_h = psus.len();
            if n_h < 2 {
                if self.lonely_psu == LonelyPsuPolicy::Fail {
                    return Err(SurveyError::InvalidDesign(format!(
                        "JKn requires >= 2 PSUs in stratum {h}"
                    )));
                }
                continue;
            }
            let mult = (n_h as f64) / ((n_h - 1) as f64);
            let f_h = self.fpc_per_stratum[h];
            let c_r = (1.0 - f_h) * ((n_h - 1) as f64) / (n_h as f64);
            for &del_psu in psus {
                let mut col = self.weights.clone();
                for &i in &self.psu_obs[del_psu] {
                    col[i] = 0.0;
                }
                for &pid in psus {
                    if pid != del_psu {
                        for &i in &self.psu_obs[pid] {
                            col[i] *= mult;
                        }
                    }
                }
                rep_cols.push(col);
                r_scales.push(c_r);
            }
        }
        if rep_cols.is_empty() {
            return Err(SurveyError::InvalidDesign(
                "JKn produced zero valid replicate weights".into(),
            ));
        }
        ReplicateWeights::new(rep_cols, 1.0, Some(r_scales), true)
    }

    /// Generates Rao-Wu-Yue-Beaumont rescaled survey bootstrap replicate weights.
    ///
    /// Uses `m_h = n_h - 1` draws with replacement per stratum (`lambda_{hj} >= 0` always)
    /// and deterministic `Xoshiro256++` seeded PRNG so replicate weights are reproducible.
    pub fn generate_bootstrap_weights(&self, n_rep: usize, seed: u64) -> Result<ReplicateWeights> {
        if n_rep < 2 {
            return Err(SurveyError::InvalidDesign(
                "bootstrap replicate count must be >= 2".into(),
            ));
        }
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut rep_cols = vec![self.weights.clone(); n_rep];

        let mut counts = Vec::new();
        let mut sub_counts = Vec::new();
        for col in &mut rep_cols {
            for (h, psus) in self.strata_psus.iter().enumerate() {
                let n_h = psus.len();
                let m_h = n_h - 1;
                let f_h = self.fpc_per_stratum[h];
                let scale_factor = (1. - f_h).sqrt();
                counts.clear();
                counts.resize(n_h, 0usize);
                for _ in 0..m_h {
                    let pick = (rng.next_u64() as usize) % n_h;
                    counts[pick] += 1;
                }
                let ratio = (n_h as f64) / (m_h.max(1) as f64);
                for (j, &pid) in psus.iter().enumerate() {
                    let lambda = if n_h == 1 {
                        1.
                    } else {
                        1.0 - scale_factor + scale_factor * ratio * (counts[j] as f64)
                    };
                    for &i in &self.psu_obs[pid] {
                        col[i] *= lambda;
                    }
                    if let Some(groups) = &self.stage2_groups {
                        let units = &groups[pid];
                        let m = units.len();
                        if m < 2 || f_h == 0. {
                            continue;
                        }
                        let f2 = self.stage2_fpc_per_psu.as_ref().map_or(0., |v| v[pid]);
                        // E(lambda^2)=2-f1 under first-stage SRSWOR. Normalize
                        // the independent SSU perturbation to variance f1*(1-f2).
                        let second_moment = if n_h == 1 { 1. } else { 2. - f_h };
                        let a = (f_h * (1. - f2) / second_moment).sqrt();
                        sub_counts.clear();
                        sub_counts.resize(m, 0usize);
                        for _ in 1..m {
                            sub_counts[rng.next_u64() as usize % m] += 1;
                        }
                        for (unit, &hits) in units.iter().zip(&sub_counts) {
                            let factor = 1. - a + a * m as f64 * hits as f64 / (m - 1) as f64;
                            for &i in unit {
                                col[i] *= factor;
                            }
                        }
                    }
                }
            }
        }
        ReplicateWeights::new(rep_cols, 1.0 / (n_rep as f64), None, true)
    }

    /// Computes multi-stage stratified cluster Taylor linearization variance of vector totals
    /// `V(sum_i z_i)` where `scores` is row-major `n_obs x dim` (already weighted and zeroed
    /// outside the `DOMAIN`).
    ///
    /// Strictly retains ALL PSUs and ALL strata (including PSUs with `z_{hj} == 0`).
    pub fn taylor_variance_of_totals(&self, scores: &[f64], dim: usize) -> Result<Vec<f64>> {
        if scores.len() != self.n_obs * dim {
            return Err(SurveyError::DimensionMismatch(format!(
                "scores length {} != {} * {dim}",
                scores.len(),
                self.n_obs
            )));
        }
        if dim == 0 {
            return Ok(Vec::new());
        }

        // Aggregate z_{hj} per PSU (retaining zeroed PSUs for exact DOMAIN variance)
        let n_psus = self.psu_obs.len();
        let mut psu_totals = vec![0.0; n_psus * dim];
        for (i, &pid) in self.psu_ids.iter().enumerate() {
            let row = &scores[i * dim..(i + 1) * dim];
            let acc = &mut psu_totals[pid * dim..(pid + 1) * dim];
            for k in 0..dim {
                acc[k] += row[k];
            }
        }

        let n_strata = self.strata_psus.len();
        let mut var = vec![0.0; dim * dim];
        let mut multi_psu_strata = 0usize;
        let mut lonely_strata = Vec::new();
        let mut grand_mean = vec![0.0; dim];
        let mut total_psus_counted = 0usize;

        for (h, psus) in self.strata_psus.iter().enumerate() {
            let n_h = psus.len();
            if n_h == 1 {
                lonely_strata.push(h);
                if self.lonely_psu == LonelyPsuPolicy::Adjust {
                    let pid = psus[0];
                    for k in 0..dim {
                        grand_mean[k] += psu_totals[pid * dim + k];
                    }
                    total_psus_counted += 1;
                }
                continue;
            }
            multi_psu_strata += 1;
            let mut mean_h = vec![0.0; dim];
            for &pid in psus {
                for k in 0..dim {
                    mean_h[k] += psu_totals[pid * dim + k];
                }
            }
            let inv_nh = 1.0 / (n_h as f64);
            for k in 0..dim {
                if self.lonely_psu == LonelyPsuPolicy::Adjust {
                    grand_mean[k] += mean_h[k];
                }
                mean_h[k] *= inv_nh;
            }
            if self.lonely_psu == LonelyPsuPolicy::Adjust {
                total_psus_counted += n_h;
            }

            let f_h = self.fpc_per_stratum[h];
            let factor = (1.0 - f_h) * (n_h as f64) / ((n_h - 1) as f64);
            if factor == 0.0 {
                continue;
            }
            for &pid in psus {
                let z = &psu_totals[pid * dim..(pid + 1) * dim];
                for a in 0..dim {
                    let da = z[a] - mean_h[a];
                    for b in a..dim {
                        let db = z[b] - mean_h[b];
                        var[a * dim + b] += factor * da * db;
                    }
                }
            }
        }

        // Lonely PSU policies
        if !lonely_strata.is_empty() {
            match self.lonely_psu {
                LonelyPsuPolicy::Fail => {
                    return Err(SurveyError::InvalidDesign(
                        "stratum with single PSU encountered".into(),
                    ));
                }
                LonelyPsuPolicy::Certainty | LonelyPsuPolicy::Remove => {}
                LonelyPsuPolicy::Average => {
                    if multi_psu_strata > 0 {
                        let mult = (n_strata as f64) / (multi_psu_strata as f64);
                        for v in &mut var {
                            *v *= mult;
                        }
                    }
                }
                LonelyPsuPolicy::Adjust => {
                    if total_psus_counted > 0 {
                        let inv_tot = 1.0 / (total_psus_counted as f64);
                        for v in &mut grand_mean {
                            *v *= inv_tot;
                        }
                    }
                    for h in lonely_strata {
                        let pid = self.strata_psus[h][0];
                        let z = &psu_totals[pid * dim..(pid + 1) * dim];
                        let factor = 1.0 - self.fpc_per_stratum[h];
                        for a in 0..dim {
                            let da = z[a] - grand_mean[a];
                            for b in a..dim {
                                let db = z[b] - grand_mean[b];
                                var[a * dim + b] += factor * da * db;
                            }
                        }
                    }
                }
            }
        }

        // Stage-2 contribution when present and stage-1 FPC > 0
        if let Some(psu_ssus) = &self.stage2_groups {
            for (pid, ssus) in psu_ssus.iter().enumerate() {
                let h = self.psu_stratum[pid];
                let f1 = self.fpc_per_stratum[h];
                let m_hj = ssus.len();
                if f1 <= 0.0 || m_hj < 2 {
                    continue;
                }
                let f2 = self
                    .stage2_fpc_per_psu
                    .as_ref()
                    .map(|v| v[pid])
                    .unwrap_or(0.0);
                let factor = f1 * (1.0 - f2) * (m_hj as f64) / ((m_hj - 1) as f64);
                let mut ssu_totals = vec![0.0; m_hj * dim];
                let mut mean_hj = vec![0.0; dim];
                for (idx, obs_list) in ssus.iter().enumerate() {
                    for &i in obs_list {
                        for k in 0..dim {
                            let v = scores[i * dim + k];
                            ssu_totals[idx * dim + k] += v;
                            mean_hj[k] += v;
                        }
                    }
                }
                let inv_m = 1.0 / (m_hj as f64);
                for val in mean_hj.iter_mut().take(dim) {
                    *val *= inv_m;
                }
                for idx in 0..m_hj {
                    for a in 0..dim {
                        let da = ssu_totals[idx * dim + a] - mean_hj[a];
                        for b in a..dim {
                            let db = ssu_totals[idx * dim + b] - mean_hj[b];
                            var[a * dim + b] += factor * da * db;
                        }
                    }
                }
            }
        }

        // Symmetrize lower triangle
        for a in 0..dim {
            for b in (a + 1)..dim {
                var[b * dim + a] = var[a * dim + b];
            }
        }
        Ok(var)
    }

    /// Evaluates replicate-weight variance in parallel using `std::thread::scope`.
    pub fn replicate_variance<F>(
        &self,
        full_theta: &[f64],
        n_boot_default: usize,
        seed: u64,
        eval_rep: F,
    ) -> Result<Vec<f64>>
    where
        F: Fn(&[f64]) -> Result<Vec<f64>> + Sync,
    {
        let generated;
        let rep = if let Some(saved) = self.replicate_weights.as_ref() {
            saved
        } else {
            generated = self.ensure_replicates(n_boot_default, seed)?;
            &generated
        };
        let r_count = rep.n_replicates();
        let dim = full_theta.len();
        let n_threads = self.effective_threads().min(r_count).max(1);

        let mut rep_thetas: Vec<Vec<f64>> = vec![Vec::new(); r_count];
        if n_threads == 1 {
            for (r, w_col) in rep.weights.iter().enumerate() {
                let th = eval_rep(w_col)?;
                if th.len() != dim {
                    return Err(SurveyError::DimensionMismatch(format!(
                        "replicate {r} returned {} params, expected {dim}",
                        th.len()
                    )));
                }
                rep_thetas[r] = th;
            }
        } else {
            let chunk_size = r_count.div_ceil(n_threads);
            type RepThetaChunk = Result<Vec<(usize, Vec<f64>)>>;
            let mut results: Vec<RepThetaChunk> = Vec::new();
            thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                for (t_idx, w_chunk) in rep.weights.chunks(chunk_size).enumerate() {
                    let start_r = t_idx * chunk_size;
                    let eval_ref = &eval_rep;
                    handles.push(s.spawn(move || {
                        let mut local = Vec::with_capacity(w_chunk.len());
                        for (offset, w_col) in w_chunk.iter().enumerate() {
                            let th = eval_ref(w_col)?;
                            if th.len() != dim {
                                return Err(SurveyError::DimensionMismatch(format!(
                                    "replicate {} returned {} params, expected {dim}",
                                    start_r + offset,
                                    th.len()
                                )));
                            }
                            local.push((start_r + offset, th));
                        }
                        Ok(local)
                    }));
                }
                for h in handles {
                    match h.join() {
                        Ok(r) => results.push(r),
                        Err(_) => results.push(Err(SurveyError::ConvergenceFailure(
                            "worker thread terminated abnormally during replicate estimation"
                                .into(),
                        ))),
                    }
                }
            });
            for res in results {
                for (idx, th) in res? {
                    rep_thetas[idx] = th;
                }
            }
        }

        let center: Vec<f64> = if rep.mse {
            full_theta.to_vec()
        } else {
            let mut mean = vec![0.0; dim];
            for th in &rep_thetas {
                for k in 0..dim {
                    mean[k] += th[k];
                }
            }
            let inv_r = 1.0 / (r_count as f64);
            for val in mean.iter_mut().take(dim) {
                *val *= inv_r;
            }
            mean
        };

        let mut vce = vec![0.0; dim * dim];
        for (r, th) in rep_thetas.iter().enumerate() {
            let c_r = rep.r_scales.as_ref().map(|v| v[r]).unwrap_or(1.0);
            let factor = rep.scale * c_r;
            for a in 0..dim {
                let da = th[a] - center[a];
                for b in a..dim {
                    let db = th[b] - center[b];
                    vce[a * dim + b] += factor * da * db;
                }
            }
        }
        for a in 0..dim {
            for b in (a + 1)..dim {
                vce[b * dim + a] = vce[a * dim + b];
            }
        }
        Ok(vce)
    }

    /// Parses a [`SurveyDesign`] from a [`crate::data::Dataset`] and a JSON `"design"` config object.
    pub fn from_dataset_and_json(
        ds: &crate::data::Dataset,
        design_val: Option<&JsonValue>,
    ) -> Result<Self> {
        let obj = match design_val {
            Some(v) => v.as_object().ok_or_else(|| {
                SurveyError::ParseError("'design' specification must be a JSON object".into())
            })?,
            None => {
                return Self::new(
                    vec![1.0; ds.n_rows()],
                    None,
                    None,
                    None,
                    LonelyPsuPolicy::Certainty,
                );
            }
        };

        for key in ["strata", "psu", "stage2_psu", "fpc", "stage2_fpc", "vce"] {
            if obj.get(key).is_some_and(|v| v.as_str().is_none()) {
                return Err(SurveyError::InvalidDesign(format!(
                    "{key} must be a string"
                )));
            }
        }
        if obj.contains_key("stage2_fpc") && !obj.contains_key("stage2_psu") {
            return Err(SurveyError::InvalidDesign(
                "stage2_fpc requires stage2_psu".into(),
            ));
        }
        let weights = if let Some(w_name) = obj.get("weights").and_then(|v| v.as_str()) {
            ds.numeric(w_name)?.to_vec()
        } else if let Some(w_arr) = obj.get("weights").and_then(|v| v.as_array()) {
            parse_f64_array(w_arr, "design.weights")?
        } else if obj.contains_key("weights") {
            return Err(SurveyError::InvalidDesign(
                "weights must be a column or array".into(),
            ));
        } else {
            vec![1.0; ds.n_rows()]
        };

        if weights.len() != ds.n_rows() {
            return Err(SurveyError::DimensionMismatch(
                "design weights must match data rows".into(),
            ));
        }
        let strata = if let Some(s_name) = obj.get("strata").and_then(|v| v.as_str()) {
            let (ids, _) = ds.column(s_name)?.to_group_ids();
            Some(ids)
        } else {
            None
        };

        let psu = if let Some(p_name) = obj.get("psu").and_then(|v| v.as_str()) {
            let (ids, _) = ds.column(p_name)?.to_group_ids();
            Some(ids)
        } else {
            None
        };

        let fpc = if let Some(fpc_name) = obj.get("fpc").and_then(|v| v.as_str()) {
            let vals = ds.numeric(fpc_name)?.to_vec();
            let mode = obj
                .get("fpc_mode")
                .and_then(|v| v.as_str())
                .unwrap_or("auto");
            match mode.to_ascii_lowercase().as_str() {
                "population" | "pop" | "n" => Some(FpcSpec::PopulationSize(vals)),
                "fraction" | "rate" | "f" => Some(FpcSpec::SamplingFraction(vals)),
                "auto" => Some(FpcSpec::Auto(vals)),
                other => {
                    return Err(SurveyError::InvalidDesign(format!(
                        "unknown fpc_mode '{other}'"
                    )));
                }
            }
        } else {
            None
        };

        let lonely_psu = match obj.get("lonely_psu").and_then(|v| v.as_str()) {
            Some(s) => LonelyPsuPolicy::parse(s)?,
            None => LonelyPsuPolicy::Certainty,
        };

        let mut design = Self::new(weights, strata, psu, fpc, lonely_psu)?;

        if let Some(s2_name) = obj.get("stage2_psu").and_then(|v| v.as_str()) {
            let (s2_ids, _) = ds.column(s2_name)?.to_group_ids();
            let s2_fpc = if let Some(s2f_name) = obj.get("stage2_fpc").and_then(|v| v.as_str()) {
                Some(ds.numeric(s2f_name)?.to_vec())
            } else {
                None
            };
            design = design.with_stage2(s2_ids, s2_fpc)?;
        }

        let vce_str = obj
            .get("vce")
            .and_then(|v| v.as_str())
            .unwrap_or("taylor")
            .to_ascii_lowercase();
        let rho = obj.get("fay_rho").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let vce = match vce_str.as_str() {
            "taylor" | "linearization" => VceMethod::Taylor,
            "brr" => VceMethod::Brr,
            "fay" | "fay_brr" | "fay-brr" => VceMethod::FayBrr { rho },
            "jk1" | "jackknife1" => VceMethod::Jackknife1,
            "jkn" | "jackknife" | "jackknifen" => VceMethod::JackknifeN,
            "bootstrap" | "rw" | "raowu" | "rao_wu" | "rao-wu-yue-beaumont" => {
                VceMethod::BootstrapRaoWu
            }
            other => {
                return Err(SurveyError::InvalidDesign(format!(
                    "unknown vce method '{other}'"
                )));
            }
        };

        let rep_weights = if let Some(rep_cols_val) = obj.get("rep_weights") {
            let cols = match rep_cols_val {
                JsonValue::Array(arr) => {
                    // Either array of column names OR 2D array [R][N]
                    if arr.first().is_some_and(|v| v.as_str().is_some()) {
                        let mut out = Vec::with_capacity(arr.len());
                        for item in arr {
                            let cname = item.as_str().ok_or_else(|| {
                                SurveyError::ParseError("rep_weights names must be strings".into())
                            })?;
                            out.push(ds.numeric(cname)?.to_vec());
                        }
                        out
                    } else {
                        let mut out = Vec::with_capacity(arr.len());
                        for row_v in arr {
                            let row = row_v.as_array().ok_or_else(|| {
                                SurveyError::ParseError(
                                    "rep_weights matrix must contain arrays".into(),
                                )
                            })?;
                            out.push(parse_f64_array(row, "rep_weights")?);
                        }
                        out
                    }
                }
                _ => {
                    return Err(SurveyError::ParseError(
                        "'rep_weights' must be an array of column names or numeric vectors".into(),
                    ));
                }
            };
            let r_count = cols.len() as f64;
            let default_scale = match vce {
                VceMethod::Brr => 1.0 / r_count,
                VceMethod::FayBrr { rho: r } => 1.0 / (r_count * (1.0 - r) * (1.0 - r)),
                VceMethod::Jackknife1 => (r_count - 1.0) / r_count,
                VceMethod::JackknifeN => 1.0,
                VceMethod::BootstrapRaoWu | VceMethod::Taylor => 1.0 / r_count,
            };
            let scale = obj
                .get("rep_scale")
                .and_then(|v| v.as_f64())
                .unwrap_or(default_scale);
            let r_scales = if let Some(rs_arr) = obj.get("r_scales").and_then(|v| v.as_array()) {
                Some(parse_f64_array(rs_arr, "r_scales")?)
            } else {
                None
            };
            let mse = obj.get("mse").and_then(|v| v.as_bool()).unwrap_or(true);
            Some(ReplicateWeights::new(cols, scale, r_scales, mse)?)
        } else {
            None
        };

        design = design.with_vce(vce, rep_weights)?;
        if let Some(t) = obj.get("threads").and_then(|v| v.as_f64()) {
            if t >= 1.0 {
                design = design.with_threads(Some(t.round() as usize));
            }
        }
        Ok(design)
    }
}

/// Parses a `domain` mask from dataset and JSON spec (`"domain": "col"` or `{"column": "c", "value": "1"}`).
pub fn parse_domain_mask(
    ds: &crate::data::Dataset,
    domain_val: Option<&JsonValue>,
) -> Result<Option<Vec<bool>>> {
    let Some(val) = domain_val else {
        return Ok(None);
    };
    match val {
        JsonValue::Null => Ok(None),
        JsonValue::String(col_name) => {
            let col = ds.column(col_name)?;
            match col {
                crate::data::Column::Numeric(v) => Ok(Some(v.iter().map(|&x| x != 0.0).collect())),
                crate::data::Column::Categorical(v) => Ok(Some(
                    v.iter()
                        .map(|s| !s.is_empty() && s != "0" && !s.eq_ignore_ascii_case("false"))
                        .collect(),
                )),
            }
        }
        JsonValue::Object(obj) => {
            let col_name = obj
                .get("column")
                .and_then(|v| v.as_str())
                .ok_or_else(|| SurveyError::InvalidSpec("domain object needs 'column'".into()))?;
            let target = obj
                .get("value")
                .ok_or_else(|| SurveyError::InvalidSpec("domain object needs 'value'".into()))?;
            let col = ds.column(col_name)?;
            match (col, target) {
                (crate::data::Column::Numeric(v), JsonValue::Number(t)) => {
                    Ok(Some(v.iter().map(|&x| (x - *t).abs() <= 1e-12).collect()))
                }
                (crate::data::Column::Numeric(v), JsonValue::String(t_str)) => {
                    let t: f64 = t_str.parse().map_err(|_| {
                        SurveyError::InvalidSpec(format!("cannot parse domain value '{t_str}'"))
                    })?;
                    Ok(Some(v.iter().map(|&x| (x - t).abs() <= 1e-12).collect()))
                }
                (crate::data::Column::Categorical(v), JsonValue::String(t_str)) => {
                    Ok(Some(v.iter().map(|s| s == t_str).collect()))
                }
                (crate::data::Column::Categorical(v), JsonValue::Number(t)) => {
                    let s_t = if (t - t.round()).abs() <= 1e-12 {
                        format!("{}", t.round() as i64)
                    } else {
                        format!("{t}")
                    };
                    Ok(Some(v.iter().map(|s| s == &s_t).collect()))
                }
                _ => Err(SurveyError::InvalidSpec(
                    "incompatible column and domain value types".into(),
                )),
            }
        }
        JsonValue::Array(arr) => {
            if arr.len() != ds.n_rows() {
                return Err(SurveyError::DimensionMismatch(format!(
                    "domain array length {} != n_rows {}",
                    arr.len(),
                    ds.n_rows()
                )));
            }
            let mut mask = Vec::with_capacity(arr.len());
            for item in arr {
                match item {
                    JsonValue::Bool(b) => mask.push(*b),
                    JsonValue::Number(x) => mask.push(*x != 0.0),
                    _ => {
                        return Err(SurveyError::InvalidSpec(
                            "domain array elements must be booleans or 0/1 numbers".into(),
                        ));
                    }
                }
            }
            Ok(Some(mask))
        }
        _ => Err(SurveyError::InvalidSpec(
            "invalid 'domain' specification".into(),
        )),
    }
}

fn parse_f64_array(arr: &[JsonValue], label: &str) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let v = item
            .as_f64()
            .ok_or_else(|| SurveyError::ParseError(format!("non-numeric entry in {label}")))?;
        if !v.is_finite() {
            return Err(SurveyError::InvalidValue(format!(
                "non-finite value in {label}"
            )));
        }
        out.push(v);
    }
    Ok(out)
}

/// Builds a Hadamard matrix of order `R >= min_order` (`1` or `-1` entries) via Sylvester
/// or Paley construction so BRR works for any number of strata `H`.
pub fn build_hadamard(min_order: usize) -> Result<Vec<Vec<i8>>> {
    let target = min_order.max(2);
    // Try power-of-2 Sylvester first if small or exact
    let mut pow2 = 2usize;
    while pow2 < target {
        pow2 = pow2
            .checked_mul(2)
            .ok_or_else(|| SurveyError::InvalidDesign("Hadamard order overflow".into()))?;
    }
    // Also check multiples of 4 via Paley Type I (q + 1 where q = p^k ≡ 3 mod 4)
    let mult4 = target.div_ceil(4) * 4;
    if mult4 == target || (mult4 < pow2 && is_prime(mult4 - 1) && (mult4 - 1) % 4 == 3) {
        if let Some(paley) = try_paley_hadamard(mult4) {
            return Ok(paley);
        }
    }
    // Check if any prime q = m - 1 ≡ 3 mod 4 exists between target and pow2
    let mut m = mult4;
    while m < pow2 {
        if let Some(paley) = try_paley_hadamard(m) {
            return Ok(paley);
        }
        m += 4;
    }
    Ok(sylvester_hadamard(pow2))
}

fn sylvester_hadamard(n: usize) -> Vec<Vec<i8>> {
    let mut h = vec![vec![1i8]];
    let mut cur = 1usize;
    while cur < n {
        let mut next = vec![vec![0i8; cur * 2]; cur * 2];
        for i in 0..cur {
            for j in 0..cur {
                let v = h[i][j];
                next[i][j] = v;
                next[i][j + cur] = v;
                next[i + cur][j] = v;
                next[i + cur][j + cur] = -v;
            }
        }
        h = next;
        cur *= 2;
    }
    h
}

fn is_prime(n: usize) -> bool {
    if n < 2 {
        return false;
    }
    if n.is_multiple_of(2) {
        return n == 2;
    }
    let mut d = 3usize;
    while d * d <= n {
        if n.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

fn try_paley_hadamard(n: usize) -> Option<Vec<Vec<i8>>> {
    if n < 4 || !n.is_multiple_of(4) {
        return None;
    }
    let q = n - 1;
    if !is_prime(q) || q % 4 != 3 {
        return None;
    }
    // Quadratic residues mod q
    let mut is_qr = vec![false; q];
    for a in 1..q {
        is_qr[(a * a) % q] = true;
    }
    let mut h = vec![vec![1i8; n]; n];
    for i in 0..q {
        for j in 0..q {
            if i == j {
                h[i + 1][j + 1] = -1;
            } else {
                let diff = (i + q - j) % q;
                h[i + 1][j + 1] = if is_qr[diff] { 1 } else { -1 };
            }
        }
    }
    Some(h)
}

/// Deterministic Xoshiro256++ PRNG for Rao-Wu-Yue-Beaumont bootstrap weights.
struct Xoshiro256PlusPlus {
    s: [u64; 4],
}

impl Xoshiro256PlusPlus {
    fn seed_from_u64(seed: u64) -> Self {
        let mut z = seed;
        let mut s = [0u64; 4];
        for slot in &mut s {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *slot = x ^ (x >> 31);
        }
        Self { s }
    }

    fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }
}
