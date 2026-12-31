//! Column-scaled weighted QR with pivoting and reorthogonalization.
use crate::{Result, SurveyError};

pub(crate) struct Fit {
    pub beta: Vec<f64>,
    pub keep: Vec<usize>,
    // Maps orthonormal coordinates to retained coefficients in input order.
    pub transform: Vec<f64>,
    pub q: Vec<Vec<f64>>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub(crate) fn fit(w: &[f64], x: &[f64], y: &[f64], p: usize, mask: &[bool]) -> Result<Fit> {
    let n = w.len();
    let mut q = vec![vec![0.; n]; p];
    let mut z = vec![0.; n];
    for i in 0..n {
        if mask[i] && w[i] > 0. {
            let s = w[i].sqrt();
            z[i] = s * y[i];
            for j in 0..p {
                q[j][i] = s * x[i * p + j];
            }
        }
    }
    let mut scale = vec![0.; p];
    for (j, col) in q.iter_mut().enumerate() {
        let norm = dot(col, col).sqrt();
        if !norm.is_finite() {
            return Err(SurveyError::InvalidValue(
                "rescale overflowing predictor".into(),
            ));
        }
        scale[j] = norm;
        if norm > 0. {
            for v in col {
                *v /= norm;
            }
        }
    }
    let mut perm: Vec<_> = (0..p).collect();
    let mut r = vec![0.; p * p];
    let tol = f64::EPSILON * n.max(p) as f64;
    let mut rank = 0;
    for k in 0..p {
        let mut pivot = k;
        let mut best = 0.;
        for (j, col) in q.iter().enumerate().skip(k) {
            let norm = dot(col, col).sqrt();
            if norm > best + tol {
                best = norm;
                pivot = j;
            }
        }
        if best <= tol {
            break;
        }
        q.swap(k, pivot);
        perm.swap(k, pivot);
        for i in 0..k {
            r.swap(i * p + k, i * p + pivot);
        }
        r[k * p + k] = best;
        let (left, right) = q.split_at_mut(k + 1);
        let u = &mut left[k];
        for v in u.iter_mut() {
            *v /= best;
        }
        for (j, col) in right.iter_mut().enumerate() {
            for _ in 0..2 {
                let a = dot(u, col);
                r[k * p + k + 1 + j] += a;
                for (v, b) in col.iter_mut().zip(u.iter()) {
                    *v -= a * b;
                }
            }
        }
        rank += 1;
    }
    if rank == 0 {
        return Err(SurveyError::SingularMatrix("zero weighted rank".into()));
    }
    q.truncate(rank);
    let mut keep = perm[..rank].to_vec();
    keep.sort_unstable();
    let mut t = vec![0.; rank * rank];
    for i in (0..rank).rev() {
        for j in i..rank {
            let v: f64 = (i + 1..=j).map(|k| r[i * p + k] * t[k * rank + j]).sum();
            t[i * rank + j] = (f64::from(i == j) - v) / r[i * p + i];
        }
    }
    let mut transform = vec![0.; rank * rank];
    for i in 0..rank {
        let row = keep.partition_point(|&j| j < perm[i]);
        for j in 0..rank {
            transform[row * rank + j] = t[i * rank + j] / scale[perm[i]];
        }
    }
    let qty: Vec<_> = q.iter().map(|col| dot(col, &z)).collect();
    let beta: Vec<_> = transform
        .chunks_exact(rank)
        .map(|row| dot(row, &qty))
        .collect();
    if beta.iter().any(|v| !v.is_finite()) {
        return Err(SurveyError::InvalidValue("nonfinite QR solution".into()));
    }
    Ok(Fit {
        beta,
        keep,
        transform,
        q,
    })
}
