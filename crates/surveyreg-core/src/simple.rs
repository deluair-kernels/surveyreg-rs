//! Single-predictor Taylor regression for sorted survey columns.
use crate::{Result, SurveyError};

/// Reusable single-stage design with one regressor, an intercept and no FPC.
pub struct SimpleTaylor<'a> {
    w: &'a [f64],
    x: &'a [f64],
    y: &'a [f64],
    ends: Vec<usize>,
    strata: Vec<usize>,
    sums: Vec<[f64; 5]>,
}

/// Regression coefficients and upper triangle of the Taylor covariance.
pub struct SimpleFit {
    /// Intercept and slope.
    pub beta: [f64; 2],
    /// Intercept variance, covariance, slope variance.
    pub covariance: [f64; 3],
}

impl<'a> SimpleTaylor<'a> {
    /// Validate sorted (stratum, PSU) keys and finite columns. Zero weights retain PSUs.
    pub fn new(keys: &[(usize, usize)], w: &'a [f64], x: &'a [f64], y: &'a [f64]) -> Result<Self> {
        let n = w.len();
        if n < 3 || keys.len() != n || x.len() != n || y.len() != n {
            return Err(SurveyError::DimensionMismatch(
                "expected equal lengths >= 3".into(),
            ));
        }
        if !keys.is_sorted()
            || w.iter().any(|v| !v.is_finite() || *v < 0.)
            || x.iter().chain(y).any(|v| !v.is_finite())
        {
            return Err(SurveyError::InvalidValue(
                "need sorted keys, nonnegative weights and finite columns".into(),
            ));
        }
        let mut ends = vec![0];
        let mut strata = vec![0];
        for i in 1..=n {
            if i == n || keys[i] != keys[i - 1] {
                ends.push(i);
            }
            if i == n || keys[i].0 != keys[i - 1].0 {
                if ends.len() - 1 - strata[strata.len() - 1] < 2 {
                    return Err(SurveyError::InvalidDesign(
                        "need multiple PSUs per stratum".into(),
                    ));
                }
                strata.push(ends.len() - 1);
            }
        }
        let sums = vec![[0.; 5]; ends.len() - 1];
        Ok(Self {
            w,
            x,
            y,
            ends,
            strata,
            sums,
        })
    }

    /// Recompute all weighted moments and Taylor influences, reusing the workspace.
    pub fn fit(&mut self) -> Result<SimpleFit> {
        let mut total = [0.; 5];
        let origin = self.x[0];
        for (s, e) in self.sums.iter_mut().zip(self.ends.windows(2)) {
            let r = e[0]..e[1];
            *s = moments(&self.w[r.clone()], &self.x[r.clone()], &self.y[r], origin);
            for j in 0..5 {
                total[j] += s[j];
            }
        }
        let [w, x, y, xx, xy] = total;
        let mu = x / w;
        let ss = xx - mu * x;
        if !ss.is_finite() || ss <= f64::EPSILON.sqrt() * xx {
            return Err(SurveyError::SingularMatrix(
                "ill-conditioned moments, use fit_surveyreg".into(),
            ));
        }
        let b = (xy - mu * y) / ss;
        let a = y / w - b * mu;
        let mut covariance = [0.; 3];
        for h in self.strata.windows(2) {
            let psus = &self.sums[h[0]..h[1]];
            let (mut m0, mut m1) = (0., 0.);
            for (i, &[sw, sx, sy, sxx, sxy]) in psus.iter().enumerate() {
                let u = sy - a * sw - b * sx;
                let v = (sxy - a * sx - b * sxx - mu * u) / ss;
                let d0 = u / w - (origin + mu) * v - m0;
                let d1 = v - m1;
                let k = (i + 1) as f64;
                m0 += d0 / k;
                m1 += d1 / k;
                let f = i as f64 / k * psus.len() as f64 / (psus.len() - 1) as f64;
                covariance[0] += f * d0 * d0;
                covariance[1] += f * d0 * d1;
                covariance[2] += f * d1 * d1;
            }
        }
        let beta = [a - b * origin, b];
        if beta.iter().chain(&covariance).any(|v| !v.is_finite()) {
            return Err(SurveyError::InvalidValue(
                "nonfinite regression result".into(),
            ));
        }
        Ok(SimpleFit { beta, covariance })
    }
}

fn moments(w: &[f64], x: &[f64], y: &[f64], origin: f64) -> [f64; 5] {
    let mut lanes = [[0.; 8]; 5];
    let (chunks, tail) = w.as_chunks::<8>();
    for ((ws, xs), ys) in chunks
        .iter()
        .zip(x.as_chunks::<8>().0)
        .zip(y.as_chunks::<8>().0)
    {
        for j in 0..8 {
            let t = xs[j] - origin;
            let wx = ws[j] * t;
            lanes[0][j] += ws[j];
            lanes[1][j] += wx;
            lanes[2][j] = ws[j].mul_add(ys[j], lanes[2][j]);
            lanes[3][j] = wx.mul_add(t, lanes[3][j]);
            lanes[4][j] = wx.mul_add(ys[j], lanes[4][j]);
        }
    }
    let mut s = lanes.map(|v| v.iter().sum::<f64>());
    for i in w.len() - tail.len()..w.len() {
        let t = x[i] - origin;
        let wx = w[i] * t;
        s[0] += w[i];
        s[1] += wx;
        s[2] += w[i] * y[i];
        s[3] += wx * t;
        s[4] += wx * y[i];
    }
    s
}
