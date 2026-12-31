//! Alternative sandwich estimators for weighted least squares.
use crate::{math::symmetric_eigen, qr::Fit, Result, SurveyDesign, SurveyError};

/// Linear regression covariance estimator. Alternatives replace the survey design variance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Covariance {
    /// Configured Taylor or replicate estimator.
    Design,
    /// Independent observation sandwich.
    Hc0,
    /// HC0 times n/(n-p).
    Hc1,
    /// Leverage adjustment by 1/(1-h).
    Hc2,
    /// Leverage adjustment by 1/(1-h)^2.
    Hc3,
    /// PSU sandwich with G/(G-1) and (n-1)/(n-p).
    Crv1,
    /// Bias-reduced cluster sandwich, identity target on whitened observations.
    Crv2,
    /// Delete-cluster deviations from full estimate, scaled by (G-1)/G.
    Crv3,
    /// Bartlett Newey-West in estimation row order, maximum lag.
    Hac(usize),
}

fn outer(m: &mut [f64], a: &[f64], b: &[f64], scale: f64) {
    for (row, &x) in m.chunks_exact_mut(a.len()).zip(a) {
        for (v, &y) in row.iter_mut().zip(b) {
            *v += scale * x * y;
        }
    }
}

pub(crate) fn estimate(
    method: Covariance,
    design: &SurveyDesign,
    fit: &Fit,
    mask: &[bool],
    resid: &[f64],
    scores: &[f64],
) -> Result<(Vec<f64>, usize)> {
    use Covariance::*;
    let p = fit.beta.len();
    let ids: Vec<_> = (0..mask.len()).filter(|&i| mask[i]).collect();
    let n = ids.len();
    let mut m = vec![0.; p * p];
    let mut df = n - p;
    let row = |i: usize| &scores[i * p..(i + 1) * p];
    let singular =
        || SurveyError::SingularMatrix("unit leverage prevents variance adjustment".into());
    match method {
        Crv1 | Crv2 | Crv3 => {
            let mut g = 0;
            let mut gram = vec![0.; p * p];
            let mut u = vec![0.; p];
            let mut adj = vec![0.; p];
            let mut b = vec![0.; p];
            for group in &design.psu_obs {
                if !group.iter().any(|&i| mask[i]) {
                    continue;
                }
                g += 1;
                gram.fill(0.);
                u.fill(0.);
                for &i in group {
                    if !mask[i] {
                        continue;
                    }
                    for j in 0..p {
                        u[j] += fit.q[j][i] * resid[i];
                        if method != Crv1 {
                            for k in 0..p {
                                gram[j * p + k] += fit.q[j][i] * fit.q[k][i];
                            }
                        }
                    }
                }
                if method != Crv1 {
                    // Qg' f(Qg Qg') = f(Qg' Qg) Qg' avoids a cluster-sized inverse.
                    let (eig, v) = symmetric_eigen(&gram, p)?;
                    adj.fill(0.);
                    for k in 0..p {
                        let d = 1. - eig[k];
                        if d <= 1e-12 {
                            return Err(singular());
                        }
                        let a = (0..p).map(|j| v[j * p + k] * u[j]).sum::<f64>()
                            / if method == Crv2 { d.sqrt() } else { d };
                        for j in 0..p {
                            adj[j] += v[j * p + k] * a;
                        }
                    }
                    u.copy_from_slice(&adj);
                }
                for (v, t) in b.iter_mut().zip(fit.transform.chunks_exact(p)) {
                    *v = t.iter().zip(&u).map(|(x, y)| x * y).sum();
                }
                outer(&mut m, &b, &b, 1.);
            }
            if g < 2 {
                return Err(SurveyError::InvalidDesign(
                    "need two active clusters".into(),
                ));
            }
            df = g - 1;
            let factor = match method {
                Crv1 => g as f64 / df as f64 * (n - 1) as f64 / (n - p) as f64,
                Crv3 => df as f64 / g as f64,
                _ => 1.,
            };
            for v in &mut m {
                *v *= factor;
            }
        }
        Hac(lags) => {
            if lags >= n {
                return Err(SurveyError::InvalidSpec(
                    "HAC lags must be below sample size".into(),
                ));
            }
            for (j, &i) in ids.iter().enumerate() {
                outer(&mut m, row(i), row(i), 1.);
                for lag in 1..=j.min(lags) {
                    let a = 1. - lag as f64 / (lags + 1) as f64;
                    let prev = row(ids[j - lag]);
                    outer(&mut m, row(i), prev, a);
                    outer(&mut m, prev, row(i), a);
                }
            }
        }
        _ => {
            for i in ids {
                let scale = match method {
                    Hc1 => n as f64 / df as f64,
                    Hc2 | Hc3 => {
                        let d = 1. - fit.q.iter().map(|q| q[i] * q[i]).sum::<f64>();
                        if d <= 1e-12 {
                            return Err(singular());
                        }
                        if method == Hc2 {
                            1. / d
                        } else {
                            1. / (d * d)
                        }
                    }
                    _ => 1.,
                };
                outer(&mut m, row(i), row(i), scale);
            }
        }
    }
    Ok((m, df))
}
