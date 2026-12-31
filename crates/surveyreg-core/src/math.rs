//! Numerical linear algebra, symmetric eigensolvers, and statistical distribution
//! survival functions implemented in pure `std` Rust.

use crate::error::{Result, SurveyError};

/// Computes the Euclidean dot product of two equal-length slices.
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Solves `A * x = b` for a dense row-major `n x n` matrix `A` using Gaussian elimination
/// with scaled partial pivoting.
pub fn solve_linear(a: &[f64], b: &[f64], n: usize) -> Result<Vec<f64>> {
    if a.len() != n * n || b.len() != n {
        return Err(SurveyError::DimensionMismatch(format!(
            "expected {n}x{n} matrix and length-{n} rhs"
        )));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut m = a.to_vec();
    let mut rhs = b.to_vec();

    for k in 0..n {
        let mut piv_row = k;
        let mut max_val = m[k * n + k].abs();
        for i in (k + 1)..n {
            let v = m[i * n + k].abs();
            if v > max_val {
                max_val = v;
                piv_row = i;
            }
        }
        if !max_val.is_finite() || max_val <= 1e-14 {
            return Err(SurveyError::SingularMatrix(format!(
                "singular linear system at pivot column {k}"
            )));
        }
        if piv_row != k {
            for j in k..n {
                m.swap(k * n + j, piv_row * n + j);
            }
            rhs.swap(k, piv_row);
        }
        let diag = m[k * n + k];
        for i in (k + 1)..n {
            let factor = m[i * n + k] / diag;
            if factor != 0.0 {
                m[i * n + k] = 0.0;
                for j in (k + 1)..n {
                    m[i * n + j] -= factor * m[k * n + j];
                }
                rhs[i] -= factor * rhs[k];
            }
        }
    }

    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = rhs[i];
        for j in (i + 1)..n {
            sum -= m[i * n + j] * x[j];
        }
        let diag = m[i * n + i];
        if diag.abs() <= 1e-15 {
            return Err(SurveyError::SingularMatrix(
                "zero diagonal in back-substitution".into(),
            ));
        }
        x[i] = sum / diag;
    }
    Ok(x)
}

/// Inverts a dense row-major `n x n` matrix via Gauss-Jordan elimination with partial pivoting.
pub fn invert_matrix(a: &[f64], n: usize) -> Result<Vec<f64>> {
    if a.len() != n * n {
        return Err(SurveyError::DimensionMismatch(format!(
            "expected {n}x{n} matrix, got len {}",
            a.len()
        )));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut m = a.to_vec();
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0;
    }

    for k in 0..n {
        let mut piv_row = k;
        let mut max_val = m[k * n + k].abs();
        for i in (k + 1)..n {
            let v = m[i * n + k].abs();
            if v > max_val {
                max_val = v;
                piv_row = i;
            }
        }
        if !max_val.is_finite() || max_val <= 1e-14 {
            return Err(SurveyError::SingularMatrix(format!(
                "singular matrix at column {k}"
            )));
        }
        if piv_row != k {
            for j in 0..n {
                m.swap(k * n + j, piv_row * n + j);
                inv.swap(k * n + j, piv_row * n + j);
            }
        }
        let diag = m[k * n + k];
        for j in 0..n {
            m[k * n + j] /= diag;
            inv[k * n + j] /= diag;
        }
        for i in 0..n {
            if i == k {
                continue;
            }
            let factor = m[i * n + k];
            if factor != 0.0 {
                for j in 0..n {
                    m[i * n + j] -= factor * m[k * n + j];
                    inv[i * n + j] -= factor * inv[k * n + j];
                }
            }
        }
    }
    Ok(inv)
}

/// Computes `A * B` for row-major `A (m x k)` and `B (k x n)`.
pub fn mat_mul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Result<Vec<f64>> {
    if a.len() != m * k || b.len() != k * n {
        return Err(SurveyError::DimensionMismatch(
            "matrix multiplication dimension mismatch".into(),
        ));
    }
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for r in 0..k {
            let a_ir = a[i * k + r];
            if a_ir == 0.0 {
                continue;
            }
            let b_row = &b[r * n..(r + 1) * n];
            let out_row = &mut out[i * n..(i + 1) * n];
            for j in 0..n {
                out_row[j] += a_ir * b_row[j];
            }
        }
    }
    Ok(out)
}

/// Computes `A * V * A^T` where `A` is `m x p` and `V` is `p x p`.
pub fn sandwich_ava_t(a: &[f64], v: &[f64], m: usize, p: usize) -> Result<Vec<f64>> {
    let av = mat_mul(a, v, m, p, p)?;
    let mut out = vec![0.0; m * m];
    for i in 0..m {
        for j in i..m {
            let val = dot(&av[i * p..(i + 1) * p], &a[j * p..(j + 1) * p]);
            out[i * m + j] = val;
            out[j * m + i] = val;
        }
    }
    Ok(out)
}

/// Computes `B * V * B^T` where `B` is symmetric `p x p` (`A^{-1} V A^{-1}`).
pub fn sandwich_sym(inv_hess: &[f64], meat: &[f64], p: usize) -> Result<Vec<f64>> {
    sandwich_ava_t(inv_hess, meat, p, p)
}

/// Computes all eigenvalues of a symmetric `n x n` matrix using cyclic Jacobi rotations.
///
/// Returns eigenvalues sorted in descending order.
pub fn symmetric_eigenvalues(a: &[f64], n: usize) -> Result<Vec<f64>> {
    let (mut eigs, _) = symmetric_eigen(a, n)?;
    eigs.sort_by(|x, y| y.total_cmp(x));
    Ok(eigs)
}

pub(crate) fn symmetric_eigen(a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if a.len() != n * n {
        return Err(SurveyError::DimensionMismatch(format!(
            "expected {n}x{n} matrix for symmetric_eigenvalues"
        )));
    }
    let mut vectors = vec![0.; n * n];
    for i in 0..n {
        vectors[i * n + i] = 1.;
    }
    let mut m = vec![0.0; n * n];
    for i in 0..n {
        for j in i..n {
            let v = 0.5 * (a[i * n + j] + a[j * n + i]);
            m[i * n + j] = v;
            m[j * n + i] = v;
        }
    }

    let max_sweeps = 64;
    for _ in 0..max_sweeps {
        let mut off_norm = 0.0;
        for i in 0..n {
            for j in (i + 1)..n {
                off_norm += m[i * n + j] * m[i * n + j];
            }
        }
        if off_norm <= 1e-28 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = m[p * n + q];
                if apq.abs() <= 1e-16 {
                    continue;
                }
                let app = m[p * n + p];
                let aqq = m[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                m[p * n + p] = app - t * apq;
                m[q * n + q] = aqq + t * apq;
                m[p * n + q] = 0.0;
                m[q * n + p] = 0.0;

                for r in 0..n {
                    let (vp, vq) = (vectors[r * n + p], vectors[r * n + q]);
                    vectors[r * n + p] = c * vp - s * vq;
                    vectors[r * n + q] = s * vp + c * vq;
                    if r == p || r == q {
                        continue;
                    }
                    let arp = m[r * n + p];
                    let arq = m[r * n + q];
                    let new_rp = c * arp - s * arq;
                    let new_rq = s * arp + c * arq;
                    m[r * n + p] = new_rp;
                    m[p * n + r] = new_rp;
                    m[r * n + q] = new_rq;
                    m[q * n + r] = new_rq;
                }
            }
        }
    }

    Ok(((0..n).map(|i| m[i * n + i]).collect(), vectors))
}

/// Computes `log(Gamma(z))` for `z > 0` using Lanczos approximation (`g = 7, n = 9`).
pub fn lgamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        let sin_pi_z = (std::f64::consts::PI * z).sin();
        return std::f64::consts::PI.ln() - sin_pi_z.abs().ln() - lgamma(1.0 - z);
    }
    let zm1 = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (zm1 + i as f64);
    }
    let t = zm1 + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (zm1 + 0.5) * t.ln() - t + x.ln()
}

/// Standard normal CDF `Phi(x)` accurate to ~1e-15 via Cody's rational `erfc`.
pub fn normal_cdf(x: f64) -> f64 {
    0.5 * erfc_cody(-x * std::f64::consts::FRAC_1_SQRT_2)
}

/// Inverse standard normal CDF `Phi^{-1}(p)` (Wichura AS 241 algorithm, ~1e-15 accuracy).
pub fn normal_ppf(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180_625 - q * q;
        let num = (((((((2.509_080_928_730_122_7e3 * r + 3.343_057_558_358_813e4) * r
            + 6.726_577_092_700_87e4)
            * r
            + 4.592_195_393_154_987e4)
            * r
            + 1.373_169_376_550_946e4)
            * r
            + 1.971_590_950_302_511_3e3)
            * r
            + 1.331_416_678_917_843_8e2)
            * r
            + 3.387_132_872_796_366_5)
            * q;
        let den = ((((((5.226_495_278_852_854e3 * r + 2.872_908_573_572_194_3e4) * r
            + 3.930_789_580_009_271e4)
            * r
            + 2.121_379_430_158_659_7e4)
            * r
            + 5.394_196_021_424_751e3)
            * r
            + 6.871_870_074_920_579e2)
            * r
            + 4.231_333_070_160_091e1)
            * r
            + 1.0;
        return num / den;
    }
    let r = if q < 0.0 { p } else { 1.0 - p };
    let r = (-r.ln()).sqrt();
    let val = if r <= 5.0 {
        let s = r - 1.6;
        let num = ((((((7.745_450_142_783_414e-4 * s + 2.272_384_498_926_918_4e-2) * s
            + 2.417_807_251_774_506e-1)
            * s
            + 1.270_458_252_452_368_4)
            * s
            + 3.647_848_324_763_204_6)
            * s
            + 5.769_497_221_460_691)
            * s
            + 4.630_337_846_156_546)
            * s
            + 1.423_437_110_749_683_5;
        let den = ((((((1.050_750_071_644_416_8e-9 * s + 5.475_938_084_995_345e-4) * s
            + 1.519_866_656_361_645_7e-2)
            * s
            + 1.631_038_794_848_079e-1)
            * s
            + 7.450_783_069_367_212e-1)
            * s
            + 1.675_796_258_355_099_7)
            * s
            + 2.053_191_626_637_759)
            * s
            + 1.0;
        num / den
    } else {
        let s = r - 5.0;
        let num = ((((((2.010_334_399_292_288_1e-7 * s + 2.711_555_568_743_487_6e-5) * s
            + 1.242_660_947_388_078_4e-3)
            * s
            + 2.653_218_952_657_612_3e-2)
            * s
            + 2.965_605_718_285_048_7e-1)
            * s
            + 1.784_826_539_917_291_3)
            * s
            + 5.463_784_911_164_114)
            * s
            + 6.657_904_643_501_103;
        let den = ((((((2.044_263_103_389_939_8e-15 * s + 1.421_511_758_316_445_8e-7) * s
            + 1.846_318_317_510_054_7e-5)
            * s
            + 7.868_691_311_456_133e-4)
            * s
            + 1.487_536_129_085_061_5e-2)
            * s
            + 1.369_298_809_227_358e-1)
            * s
            + 5.998_322_065_558_88e-1)
            * s
            + 1.0;
        num / den
    };
    if q < 0.0 {
        -val
    } else {
        val
    }
}

/// Complementary error function `erfc(x)` via exact regularized incomplete gamma `Q(1/2, x^2)`.
pub fn erfc_cody(x: f64) -> f64 {
    let q = gamma_q(0.5, x * x);
    if x < 0.0 {
        2.0 - q
    } else {
        q
    }
}

/// Upper regularized incomplete gamma function `Q(a, x) = 1 - P(a, x)` for `a > 0, x >= 0`.
pub fn gamma_q(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if a <= 0.0 || !x.is_finite() || !a.is_finite() {
        return 0.0;
    }
    if x < a + 1.0 {
        // Series representation for P(a, x)
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..1000 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() <= sum.abs() * 1e-15 {
                break;
            }
        }
        let p = sum * (-x + a * x.ln() - lgamma(a)).exp();
        (1.0 - p).clamp(0.0, 1.0)
    } else {
        // Modified Lentz continued fraction for Q(a, x)
        let fpmin = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / fpmin;
        let mut d = 1.0 / b.max(fpmin);
        let mut h = d;
        for i in 1..=1000 {
            let an = -(i as f64) * ((i as f64) - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < fpmin {
                d = fpmin;
            }
            c = b + an / c;
            if c.abs() < fpmin {
                c = fpmin;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-15 {
                break;
            }
        }
        ((-x + a * x.ln() - lgamma(a)).exp() * h).clamp(0.0, 1.0)
    }
}

/// Regularized incomplete beta function `I_x(a, b)` for `0 <= x <= 1, a > 0, b > 0`.
pub fn beta_inc(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = (lgamma(a + b) - lgamma(a) - lgamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        (bt * betacf(a, b, x) / a).clamp(0.0, 1.0)
    } else {
        (1.0 - bt * betacf(b, a, 1.0 - x) / b).clamp(0.0, 1.0)
    }
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    let fpmin = 1e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < fpmin {
        d = fpmin;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=500 {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = 1.0 + aa / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= 1e-15 {
            break;
        }
    }
    h
}

/// Chi-square survival function `P(Chi^2_df >= x)`.
pub fn chi2_sf(x: f64, df: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 || df <= 0.0 {
        return 1.0;
    }
    gamma_q(0.5 * df, 0.5 * x)
}

/// F-distribution survival function `P(F_{df1, df2} >= f)`.
pub fn f_sf(f: f64, df1: f64, df2: f64) -> f64 {
    if f.is_nan() {
        return f64::NAN;
    }
    if f <= 0.0 || df1 <= 0.0 || df2 <= 0.0 {
        return 1.0;
    }
    let x = df2 / (df2 + df1 * f);
    beta_inc(0.5 * df2, 0.5 * df1, x)
}

/// Two-sided Student's t p-value `P(|T_df| >= |t|)`.
pub fn t_two_sided_p(t: f64, df: f64) -> f64 {
    if !t.is_finite() {
        return 0.0;
    }
    if df <= 0.0 || !df.is_finite() {
        return 2.0 * (1.0 - normal_cdf(t.abs()));
    }
    let x = df / (df + t * t);
    beta_inc(0.5 * df, 0.5, x).clamp(0.0, 1.0)
}
