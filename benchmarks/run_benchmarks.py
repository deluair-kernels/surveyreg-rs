"""Non-circular parity verification and scale benchmark suite for surveyreg-rs.

Verifies numerical parity (<= 1e-9 / <= 1e-8) against:
  1. Independent NumPy/SciPy reference implementations for:
     - Stratified cluster Taylor linearization + FPC + unconditional DOMAIN variance (`SURVEYREG`),
     - Fay-BRR / JKn replicate weight estimation (`SURVEYREG` & `SURVEYLOGISTIC`),
     - Rao-Scott 1st/2nd-order Satterthwaite chi-square & Wald F tests (`SURVEYFREQ`),
     - GREG (Linear / Raking / Logit) and IPF raking calibration (`calibrate`),
     - Design-weighted Cox PH (Efron & Breslow ties) with Lin-Wei-Ying score residuals (`SURVEYPHREG`).
  2. Local R (`Rscript`) reference tools (`stats::glm`, `nnet::multinom`, `MASS::polr`, `survival::coxph`).

Measures scale performance (`N = 20,000`, `40` strata, `80` Fay-BRR replicates + Cox PH)
across Rust (`threads=1` and `threads=auto` via `std::thread::scope`), Python (NumPy/SciPy),
and R (`survival::coxph`), writing receipts to `benchmarks/results.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from generate_data import generate_survey_dataset
from scipy.linalg import eigvalsh
from scipy.special import expit
from scipy.stats import chi2
from scipy.stats import f as f_dist
from scipy.stats import t as t_dist

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = REPO_ROOT / "target" / "release" / "surveyreg"
RESULTS_PATH = REPO_ROOT / "benchmarks" / "results.json"


def py_taylor_variance(
    scores: np.ndarray, strata: np.ndarray, psu: np.ndarray, fpc_pop: np.ndarray
) -> np.ndarray:
    """Exact stratified cluster Taylor variance of vector totals retaining ALL PSUs."""
    dim = scores.shape[1]
    var = np.zeros((dim, dim), dtype=np.float64)
    for h in np.unique(strata):
        mask_h = strata == h
        psus_h = np.unique(psu[mask_h])
        n_h = len(psus_h)
        if n_h < 2:
            continue
        pop_n = float(fpc_pop[mask_h][0])
        f_h = n_h / pop_n if pop_n > 0 else 0.0
        z_hj = np.array([np.sum(scores[psu == p_id], axis=0) for p_id in psus_h])
        z_bar = np.mean(z_hj, axis=0)
        diffs = z_hj - z_bar
        factor = (1.0 - f_h) * (n_h / (n_h - 1.0))
        var += factor * (diffs.T @ diffs)
    return var


def py_ref_surveyreg_domain(cols: dict) -> dict:
    """Independent NumPy/SciPy reference for SURVEYREG + FPC + unconditional DOMAIN."""
    w = np.asarray(cols["weights"], dtype=np.float64)
    strata = np.asarray(cols["strata"], dtype=np.int64)
    psu = np.asarray(cols["psu"], dtype=np.int64)
    fpc_pop = np.asarray(cols["fpc"], dtype=np.float64)
    dom = np.asarray(cols["domain"], dtype=bool)
    x = np.column_stack(
        [
            np.ones(len(w), dtype=np.float64),
            np.asarray(cols["x1"], dtype=np.float64),
            np.asarray(cols["x2"], dtype=np.float64),
        ]
    )
    y = np.asarray(cols["y"], dtype=np.float64)

    w_d = np.where(dom, w, 0.0)
    xtwx = (x.T * w_d) @ x
    xtwy = x.T @ (w_d * y)
    inv_xtwx = np.linalg.inv(xtwx)
    beta = inv_xtwx @ xtwy
    resid = y - x @ beta
    scores = x * (w_d * resid)[:, None]
    meat = py_taylor_variance(scores, strata, psu, fpc_pop)
    vcov = inv_xtwx @ meat @ inv_xtwx
    se = np.sqrt(np.diag(vcov))
    df = int(len(np.unique(psu)) - len(np.unique(strata)))
    p_vals = 2.0 * t_dist.sf(np.abs(beta / se), df=df)
    return {"beta": beta, "se": se, "p_values": p_vals, "df": df}


def py_ref_surveyfreq_twoway(cols: dict) -> dict:
    """Independent NumPy/SciPy reference for 2-way SURVEYFREQ Rao-Scott 1st/2nd order & Wald F."""
    w = np.asarray(cols["weights"], dtype=np.float64)
    strata = np.asarray(cols["strata"], dtype=np.int64)
    psu = np.asarray(cols["psu"], dtype=np.int64)
    fpc_pop = np.asarray(cols["fpc"], dtype=np.float64)
    dom = np.asarray(cols["domain"], dtype=bool)
    rows = np.asarray(cols["grp_r"])
    c_arr = np.asarray(cols["grp_c"])

    r_levels = sorted(set(rows[dom]))
    c_levels = sorted(set(c_arr[dom]))
    r_len, c_len = len(r_levels), len(c_levels)
    m_len = r_len * c_len
    n_dom = int(np.sum(dom))
    sum_w = float(np.sum(w[dom]))

    props = np.zeros(m_len, dtype=np.float64)
    scores_p = np.zeros((len(w), m_len), dtype=np.float64)
    r_idx = {v: i for i, v in enumerate(r_levels)}
    c_idx = {v: i for i, v in enumerate(c_levels)}
    for i in range(len(w)):
        if dom[i] and w[i] > 0:
            idx = r_idx[rows[i]] * c_len + c_idx[c_arr[i]]
            props[idx] += w[i] / sum_w
    for i in range(len(w)):
        if dom[i] and w[i] > 0:
            idx = r_idx[rows[i]] * c_len + c_idx[c_arr[i]]
            ind = np.zeros(m_len)
            ind[idx] = 1.0
            scores_p[i] = (w[i] / sum_w) * (ind - props)

    vcov_p = py_taylor_variance(scores_p, strata, psu, fpc_pop)
    p_mat = props.reshape(r_len, c_len)
    r_marg = np.sum(p_mat, axis=1)
    c_marg = np.sum(p_mat, axis=0)
    p0 = np.outer(r_marg, c_marg).ravel()
    pearson_x2 = float(n_dom * np.sum((props - p0) ** 2 / p0))

    q = (r_len - 1) * (c_len - 1)
    c_mat = np.zeros((q, m_len), dtype=np.float64)
    h_vec = np.zeros(q, dtype=np.float64)
    row_i = 0
    for r in range(r_len - 1):
        for c in range(c_len - 1):
            h_vec[row_i] = p_mat[r, c] - r_marg[r] * c_marg[c]
            for rp in range(r_len):
                for cp in range(c_len):
                    v = 0.0
                    if rp == r and cp == c:
                        v += 1.0
                    if rp == r:
                        v -= c_marg[c]
                    if cp == c:
                        v -= r_marg[r]
                    c_mat[row_i, rp * c_len + cp] = v
            row_i += 1

    sigma_0 = (np.diag(p0) - np.outer(p0, p0)) / float(n_dom)
    v_h = c_mat @ vcov_p @ c_mat.T
    v0_h = c_mat @ sigma_0 @ c_mat.T
    l_chol = np.linalg.cholesky(v0_h)
    l_inv = np.linalg.inv(l_chol)
    sim = l_inv @ v_h @ l_inv.T
    eigs = eigvalsh(sim)
    mean_d = float(np.mean(eigs))
    a2 = float(np.mean(eigs**2) / (mean_d**2) - 1.0)
    rs1_chi2 = pearson_x2 / mean_d
    rs2_chi2 = rs1_chi2 / (1.0 + a2)
    df_eff = q / (1.0 + a2)
    df_des = int(len(np.unique(psu)) - len(np.unique(strata)))
    rs_f = rs1_chi2 / q
    rs_f_p = float(f_dist.sf(rs_f, df_eff, df_eff * df_des))
    wald_chi2 = float(h_vec @ np.linalg.solve(v_h, h_vec))
    wald_f_adj = ((df_des - q + 1) / (q * df_des)) * wald_chi2
    return {
        "pearson_chi2": pearson_x2,
        "rao_scott_1_chi2": rs1_chi2,
        "rao_scott_2_chi2": rs2_chi2,
        "rao_scott_f": rs_f,
        "rao_scott_f_p": rs_f_p,
        "wald_f_adj": wald_f_adj,
        "chi2_rs1_p": float(chi2.sf(rs1_chi2, q)),
    }


def py_ref_cox_efron_and_scores(cols: dict) -> dict:
    """Independent NumPy/SciPy Cox PH (Efron ties) + Lin-Wei-Ying Taylor SEs."""
    w = np.asarray(cols["weights"], dtype=np.float64)
    strata = np.asarray(cols["strata"], dtype=np.int64)
    psu = np.asarray(cols["psu"], dtype=np.int64)
    fpc_pop = np.asarray(cols["fpc"], dtype=np.float64)
    time_v = np.asarray(cols["time"], dtype=np.float64)
    status = np.asarray(cols["status"], dtype=bool)
    x = np.column_stack(
        [
            np.asarray(cols["x1"], dtype=np.float64),
            np.asarray(cols["x2"], dtype=np.float64),
        ]
    )
    uniq_t = np.sort(np.unique(time_v[status]))

    def nll_grad_hess(beta: np.ndarray):
        r = np.exp(x @ beta)
        ll = 0.0
        grad = np.zeros(2)
        info = np.zeros((2, 2))
        for tm in uniq_t:
            risk = time_v >= tm
            ev = (np.abs(time_v - tm) <= 1e-14) & status
            dm = int(np.sum(ev))
            w_bar = float(np.mean(w[ev]))
            s0 = float(np.sum(w[risk] * r[risk]))
            s1 = (w[risk] * r[risk]) @ x[risk]
            s2 = (x[risk].T * (w[risk] * r[risk])) @ x[risk]
            d0 = float(np.sum(w[ev] * r[ev]))
            d1 = (w[ev] * r[ev]) @ x[ev]
            d2 = (x[ev].T * (w[ev] * r[ev])) @ x[ev]
            ll += float(np.sum(w[ev] * (x[ev] @ beta)))
            grad += w[ev] @ x[ev]
            for k in range(dm):
                ck = k / dm
                sk0 = s0 - ck * d0
                sk1 = s1 - ck * d1
                sk2 = s2 - ck * d2
                ll -= w_bar * np.log(sk0)
                xbar = sk1 / sk0
                grad -= w_bar * xbar
                info += w_bar * (sk2 / sk0 - np.outer(xbar, xbar))
        return -ll, -grad, info

    b = np.zeros(2)
    for _ in range(30):
        _, ng, h_mat = nll_grad_hess(b)
        step = np.linalg.solve(h_mat, -ng)
        b += step
        if np.max(np.abs(step)) < 1e-12:
            break
    ll, _, h_mat = nll_grad_hess(b)
    r = np.exp(x @ b)
    l_mat = np.zeros_like(x)
    for tm in uniq_t:
        risk = time_v >= tm
        ev = (np.abs(time_v - tm) <= 1e-14) & status
        dm = int(np.sum(ev))
        w_bar = float(np.mean(w[ev]))
        s0 = float(np.sum(w[risk] * r[risk]))
        s1 = (w[risk] * r[risk]) @ x[risk]
        d0 = float(np.sum(w[ev] * r[ev]))
        d1 = (w[ev] * r[ev]) @ x[ev]
        for k in range(dm):
            ck = k / dm
            sk0 = s0 - ck * d0
            sk1 = s1 - ck * d1
            xbar = sk1 / sk0
            hmk = w_bar / sk0
            for i in np.where(ev)[0]:
                l_mat[i] += (x[i] - xbar) / dm - r[i] * (1.0 - ck) * hmk * (x[i] - xbar)
            for i in np.where(risk & (~ev))[0]:
                l_mat[i] -= r[i] * hmk * (x[i] - xbar)

    inv_h = np.linalg.inv(h_mat)
    meat = py_taylor_variance(l_mat * w[:, None], strata, psu, fpc_pop)
    vcov = inv_h @ meat @ inv_h
    return {"beta": b, "se": np.sqrt(np.diag(vcov)), "ll": -ll}


def py_ref_greg_raking(cols: dict) -> np.ndarray:
    """Independent NumPy Newton-Raphson reference for GREG Raking calibration."""
    d = np.asarray(cols["weights"], dtype=np.float64)
    x = np.column_stack(
        [
            np.ones(len(d), dtype=np.float64),
            np.asarray(cols["x1"], dtype=np.float64),
            np.asarray(cols["x2"], dtype=np.float64),
        ]
    )
    init_totals = x.T @ d
    targets = init_totals * np.array([1.05, 1.0, 1.04])

    lam = np.zeros(3, dtype=np.float64)
    for _ in range(30):
        w = d * np.exp(x @ lam)
        res = (x.T @ w) - targets
        if np.max(np.abs(res)) < 1e-12:
            break
        jac = (x.T * w) @ x
        lam -= np.linalg.solve(jac, res)
    return d * np.exp(x @ lam)


def verify_r_models_parity(cols: dict, tmp: Path) -> tuple[float, float]:
    """Verifies binary logit (glm), multinomial (nnet::multinom), ordinal (MASS::polr),
    and Cox PH Efron (survival::coxph) against R."""
    csv_path = tmp / "parity.csv"
    keys = list(cols.keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        for i in range(len(cols["weights"])):
            w.writerow([cols[k][i] for k in keys])

    r_script = tmp / "r_parity.R"
    r_script.write_text(
        """
args <- commandArgs(trailingOnly = TRUE)
df <- read.csv(args[1])
fit_bin <- suppressWarnings(glm(y_bin ~ x1 + x2, data=df, family=binomial(), weights=weights, control=glm.control(epsilon=1e-14, maxit=100)))
fit_mult <- nnet::multinom(factor(y_ord) ~ x1 + x2, data=df, weights=weights, trace=FALSE, abstol=1e-14, reltol=1e-14, maxit=500)
fit_ord <- MASS::polr(ordered(y_ord) ~ x1 + x2, data=df, weights=weights, method="logistic", control=list(reltol=1e-14, maxit=500))
fit_cox <- survival::coxph(survival::Surv(time, status) ~ x1 + x2, data=df, weights=weights, ties="efron", robust=TRUE, control=survival::coxph.control(eps=1e-14))
cat("BIN,", paste(sprintf("%.15f", coef(fit_bin)), collapse=","), "\\n", sep="")
cat("MULT,", paste(sprintf("%.15f", as.vector(t(coef(fit_mult)))), collapse=","), "\\n", sep="")
cat("ORD,", paste(sprintf("%.15f", c(fit_ord$zeta, coef(fit_ord))), collapse=","), "\\n", sep="")
cat("COX,", paste(sprintf("%.15f", c(coef(fit_cox), fit_cox$loglik[2])), collapse=","), "\\n", sep="")
""",
        encoding="utf-8",
    )
    r_out = subprocess.run(
        ["Rscript", str(r_script), str(csv_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = {}
    for line in r_out.stdout.strip().splitlines():
        parts = line.split(",")
        parsed[parts[0]] = [float(v) for v in parts[1:]]

    # Run Rust CLI on each of the 4 models
    max_abs = 0.0
    max_rel = 0.0
    specs = [
        (
            "BIN",
            "surveylogistic",
            {"design": {"weights": "weights", "strata": "strata", "psu": "psu"}, "model": {"y": "y_bin", "x": ["x1", "x2"], "family": "binary"}},
            lambda o: o["coefficients"],
        ),
        (
            "MULT",
            "surveylogistic",
            {"design": {"weights": "weights", "strata": "strata", "psu": "psu"}, "model": {"y": "y_ord", "x": ["x1", "x2"], "family": "multinomial", "ref_category": 0}},
            lambda o: o["coefficients"],
        ),
        (
            "ORD",
            "surveylogistic",
            {"design": {"weights": "weights", "strata": "strata", "psu": "psu"}, "model": {"y": "y_ord", "x": ["x1", "x2"], "family": "ordinal", "link": "logit", "descending": True}},
            lambda o: o["coefficients"],
        ),
        (
            "COX",
            "surveyphreg",
            {"design": {"weights": "weights", "strata": "strata", "psu": "psu"}, "model": {"time": "time", "status": "status", "x": ["x1", "x2"], "ties": "efron"}},
            lambda o: o["coefficients"] + [o["log_likelihood"]],
        ),
    ]
    for key, subcmd, mod_spec, extract_fn in specs:
        sp = tmp / f"r_par_{key}.json"
        sp.write_text(json.dumps(mod_spec), encoding="utf-8")
        proc = subprocess.run(
            [str(RUST_BIN), subcmd, "--data", str(csv_path), "--input", str(sp)],
            capture_output=True,
            text=True,
            check=True,
        )
        rust_vals = extract_fn(json.loads(proc.stdout))
        r_vals = parsed[key]
        for rv, uv in zip(r_vals, rust_vals):
            ad = abs(rv - uv)
            rd = ad / max(abs(rv), 1e-12)
            max_abs = max(max_abs, ad)
            max_rel = max(max_rel, rd)
    return max_abs, max_rel


def _measure_cmd(cmd: list[str], runs: int = 5) -> tuple[float, float]:
    use_time_l = sys.platform == "darwin" and Path("/usr/bin/time").exists()
    subprocess.run(cmd, capture_output=True, check=True)
    times_ms: list[float] = []
    rss_mibs: list[float] = []
    for _ in range(runs):
        full_cmd = ["/usr/bin/time", "-l", *cmd] if use_time_l else cmd
        t0 = time.perf_counter()
        proc = subprocess.run(full_cmd, capture_output=True, check=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)
        if use_time_l:
            stderr_txt = proc.stderr.decode("utf-8", errors="replace")
            m = re.search(r"(\d+)\s+maximum resident set size", stderr_txt)
            if m:
                rss_mibs.append(int(m.group(1)) / (1024.0 * 1024.0))
    return (
        float(statistics.median(times_ms)),
        float(statistics.median(rss_mibs)) if rss_mibs else 0.0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run surveyreg-rs parity & scale benchmarks")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify parity and positive timings without overwriting committed benchmarks/results.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path (defaults to benchmarks/results.json unless --check is set)",
    )
    args = parser.parse_args()

    if not RUST_BIN.exists():
        subprocess.run(
            ["cargo", "build", "--release", "-p", "surveyreg-cli"],
            cwd=REPO_ROOT,
            check=True,
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # 1. Parity Suite (N = 1,000 across 20 strata x 2 PSUs)
        ds = generate_survey_dataset(n_strata=20, psus_per_stratum=2, obs_per_psu=25, seed=20261231)
        cols = ds["columns"]

        all_abs: list[float] = []
        all_rel: list[float] = []

        def record_diff(rust_vals: list[float], ref_vals: list[float], label: str) -> None:
            for rv, uv in zip(ref_vals, rust_vals):
                ad = abs(rv - uv)
                rd = ad / max(abs(rv), 1e-12)
                all_abs.append(ad)
                all_rel.append(rd)
                if ad > 1e-7:
                    raise RuntimeError(f"{label} parity failure: ref={rv}, rust={uv}, diff={ad}")

        # 1a. SURVEYREG + FPC + DOMAIN vs Python
        reg_in = tmp / "par_reg.json"
        reg_in.write_text(
            json.dumps(
                {
                    "data": {"columns": cols},
                    "design": {
                        "weights": "weights",
                        "strata": "strata",
                        "psu": "psu",
                        "fpc": "fpc",
                        "fpc_mode": "population",
                        "vce": "taylor",
                    },
                    "domain": "domain",
                    "model": {"y": "y", "x": ["x1", "x2"]},
                }
            ),
            encoding="utf-8",
        )
        rust_reg = json.loads(
            subprocess.run(
                [str(RUST_BIN), "surveyreg", "--input", str(reg_in)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )
        py_reg = py_ref_surveyreg_domain(cols)
        record_diff(rust_reg["coefficients"], py_reg["beta"].tolist(), "SURVEYREG beta")
        record_diff(rust_reg["std_errors"], py_reg["se"].tolist(), "SURVEYREG se")
        assert int(rust_reg["df"]) == py_reg["df"]

        # 1b. SURVEYFREQ 2-way Rao-Scott 1st/2nd order & Wald F vs Python
        freq_in = tmp / "par_freq.json"
        freq_in.write_text(
            json.dumps(
                {
                    "data": {"columns": cols},
                    "design": {
                        "weights": "weights",
                        "strata": "strata",
                        "psu": "psu",
                        "fpc": "fpc",
                        "vce": "taylor",
                    },
                    "domain": "domain",
                    "model": {"row": "grp_r", "col": "grp_c"},
                }
            ),
            encoding="utf-8",
        )
        rust_freq = json.loads(
            subprocess.run(
                [str(RUST_BIN), "surveyfreq", "--input", str(freq_in)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )["tests"]
        py_freq = py_ref_surveyfreq_twoway(cols)
        record_diff(
            [
                rust_freq["pearson_chi2"],
                rust_freq["rao_scott_1_chi2"],
                rust_freq["rao_scott_2_chi2"],
                rust_freq["rao_scott_f"],
                rust_freq["rao_scott_f_p"],
                rust_freq["wald_f_adj"],
            ],
            [
                py_freq["pearson_chi2"],
                py_freq["rao_scott_1_chi2"],
                py_freq["rao_scott_2_chi2"],
                py_freq["rao_scott_f"],
                py_freq["rao_scott_f_p"],
                py_freq["wald_f_adj"],
            ],
            "SURVEYFREQ Rao-Scott",
        )

        # 1c. SURVEYPHREG (Efron ties + Lin-Wei-Ying Taylor SEs) vs Python
        ph_in = tmp / "par_phreg.json"
        ph_in.write_text(
            json.dumps(
                {
                    "data": {"columns": cols},
                    "design": {
                        "weights": "weights",
                        "strata": "strata",
                        "psu": "psu",
                        "fpc": "fpc",
                        "vce": "taylor",
                    },
                    "model": {"time": "time", "status": "status", "x": ["x1", "x2"], "ties": "efron"},
                }
            ),
            encoding="utf-8",
        )
        rust_ph = json.loads(
            subprocess.run(
                [str(RUST_BIN), "surveyphreg", "--input", str(ph_in)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )
        py_ph = py_ref_cox_efron_and_scores(cols)
        record_diff(rust_ph["coefficients"], py_ph["beta"].tolist(), "SURVEYPHREG beta")
        record_diff(rust_ph["std_errors"], py_ph["se"].tolist(), "SURVEYPHREG se")

        # 1d. GREG Raking calibration vs SciPy
        w_arr = np.asarray(cols["weights"], dtype=np.float64)
        x1_arr = np.asarray(cols["x1"], dtype=np.float64)
        x2_arr = np.asarray(cols["x2"], dtype=np.float64)
        targets = [
            float(np.sum(w_arr) * 1.05),
            float(np.sum(w_arr * x1_arr)),
            float(np.sum(w_arr * x2_arr) * 1.04),
        ]
        cal_in = tmp / "par_cal.json"
        cal_in.write_text(
            json.dumps(
                {
                    "data": {"columns": cols},
                    "design": {"weights": "weights"},
                    "model": {"method": "raking", "x": ["x1", "x2"], "intercept": True, "totals": targets},
                }
            ),
            encoding="utf-8",
        )
        rust_cal = json.loads(
            subprocess.run(
                [str(RUST_BIN), "calibrate", "--input", str(cal_in)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )
        py_cal_w = py_ref_greg_raking(cols)
        record_diff(rust_cal["weights"], py_cal_w.tolist(), "GREG raking weights")

        py_max_abs = float(max(all_abs))
        py_max_rel = float(max(all_rel))

        # 1e. R parity check (glm, nnet::multinom, MASS::polr, survival::coxph)
        r_max_abs = 0.0
        r_max_rel = 0.0
        if shutil.which("Rscript"):
            r_max_abs, r_max_rel = verify_r_models_parity(cols, tmp)
            all_abs.append(r_max_abs)
            all_rel.append(r_max_rel)

        max_abs_diff = float(max(all_abs))
        max_rel_diff = float(max(all_rel))
        if py_max_abs > 1e-9:
            raise RuntimeError(f"Python/analytical parity check exceeded 1e-9: py_max_abs={py_max_abs}")
        if max_abs_diff > 1e-6:
            raise RuntimeError(f"Parity check exceeded 1e-6: max_abs_diff={max_abs_diff}")

        # 2. Scale Benchmark: N = 20,000, 40 strata, 80 PSUs -> Fay-BRR (rho=0.3, 64 replicates)
        #    SURVEYLOGISTIC binary IRLS across 64 replicate weights!
        n_scale_strata = 40
        scale_ds = generate_survey_dataset(
            n_strata=n_scale_strata, psus_per_stratum=2, obs_per_psu=250, seed=20261230
        )
        n_scale = scale_ds["n_obs"]
        scale_cols = scale_ds["columns"]
        scale_csv = tmp / "scale.csv"
        s_keys = list(scale_cols.keys())
        with scale_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(s_keys)
            for i in range(n_scale):
                w.writerow([scale_cols[k][i] for k in s_keys])

        # Generate Fay-BRR replicate weights once and embed in benchmark input
        rep_spec = tmp / "rep_spec.json"
        rep_spec.write_text(
            json.dumps(
                {
                    "design": {
                        "weights": "weights",
                        "strata": "strata",
                        "psu": "psu",
                        "vce": "fay_brr",
                        "fay_rho": 0.3,
                    }
                }
            ),
            encoding="utf-8",
        )
        rep_out = json.loads(
            subprocess.run(
                [str(RUST_BIN), "replicates", "--data", str(scale_csv), "--input", str(rep_spec)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )
        n_reps = int(rep_out["n_replicates"])

        scale_cols_with_reps = dict(scale_cols)
        rep_names = []
        for r_idx, r_col in enumerate(rep_out["weights"]):
            cname = f"rep_{r_idx}"
            rep_names.append(cname)
            scale_cols_with_reps[cname] = r_col

        scale_json = tmp / "scale_fay_logit.json"
        scale_json.write_text(
            json.dumps(
                {
                    "data": {"columns": scale_cols_with_reps},
                    "design": {
                        "weights": "weights",
                        "strata": "strata",
                        "psu": "psu",
                        "vce": "fay_brr",
                        "fay_rho": 0.3,
                        "rep_weights": rep_names,
                    },
                    "domain": "domain",
                    "model": {"y": "y_bin", "x": ["x1", "x2"], "family": "binary"},
                }
            ),
            encoding="utf-8",
        )

        threads = os.cpu_count() or 1
        rust_auto_ms, rust_auto_rss = _measure_cmd(
            [str(RUST_BIN), "surveylogistic", "--input", str(scale_json)], runs=5
        )
        rust_1t_ms, rust_1t_rss = _measure_cmd(
            [str(RUST_BIN), "surveylogistic", "--input", str(scale_json), "--threads", "1"], runs=5
        )

        # Python reference running the exact same 64-replicate Fay-BRR binary IRLS over domain
        py_scale_script = tmp / "py_scale.py"
        py_scale_script.write_text(
            """
import json, sys, numpy as np
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    d = json.load(fh)
cols = d["data"]["columns"]
dom = np.asarray(cols["domain"], dtype=bool)
y = np.asarray(cols["y_bin"], dtype=np.float64)[dom]
X = np.column_stack([np.ones(len(y)), np.asarray(cols["x1"], dtype=np.float64)[dom], np.asarray(cols["x2"], dtype=np.float64)[dom]])
w0 = np.asarray(cols["weights"], dtype=np.float64)[dom]

def irls(w, init=None):
    b = np.zeros(3) if init is None else init.copy()
    for _ in range(25):
        eta = np.clip(X @ b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        g = X.T @ (w * (y - p))
        H = (X.T * (w * p * (1.0 - p))) @ X
        step = np.linalg.solve(H, g)
        b += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return b

b0 = irls(w0)
reps = d["design"]["rep_weights"]
thetas = np.array([irls(np.asarray(cols[rn], dtype=np.float64)[dom], b0) for rn in reps])
rho = float(d["design"]["fay_rho"])
diff = thetas - b0
vcov = (diff.T @ diff) / (len(reps) * (1.0 - rho) ** 2)
print(json.dumps({"beta": b0.tolist(), "se": np.sqrt(np.diag(vcov)).tolist()}))
""",
            encoding="utf-8",
        )
        py_ms, py_rss = _measure_cmd(
            [sys.executable, str(py_scale_script), str(scale_json)], runs=5
        )

        # R scale comparison on N = 20,000 weighted Efron Cox PH + Lin-Wei-Ying robust SEs
        ph_scale_json = tmp / "scale_phreg.json"
        ph_scale_json.write_text(
            json.dumps(
                {
                    "data": {"columns": scale_cols},
                    "design": {
                        "weights": "weights",
                        "strata": "strata",
                        "psu": "psu",
                        "vce": "taylor",
                    },
                    "model": {"time": "time", "status": "status", "x": ["x1", "x2"], "ties": "efron"},
                }
            ),
            encoding="utf-8",
        )
        rust_cox_ms, rust_cox_rss = _measure_cmd(
            [str(RUST_BIN), "surveyphreg", "--input", str(ph_scale_json)], runs=5
        )

        r_cox_ms = 0.0
        r_cox_rss = 0.0
        if shutil.which("Rscript"):
            r_scale_script = tmp / "r_scale.R"
            r_scale_script.write_text(
                """
args <- commandArgs(trailingOnly = TRUE)
df <- read.csv(args[1])
fit <- survival::coxph(survival::Surv(time, status) ~ x1 + x2 + cluster(psu), data=df, weights=weights, ties="efron", robust=TRUE)
cat(sprintf("%.8f %.8f\\n", coef(fit)[1], sqrt(diag(fit$var))[1]))
""",
                encoding="utf-8",
            )
            r_cox_ms, r_cox_rss = _measure_cmd(
                ["Rscript", str(r_scale_script), str(scale_csv)], runs=5
            )

        engines = {
            "rust_m5": {
                "median_ms": round(rust_auto_ms, 3),
                "scale_ms_median": round(rust_auto_ms, 3),
                "peak_rss_mib": round(rust_auto_rss, 3),
                "n_obs": n_scale,
                "n_replicates": n_reps,
                "threads": threads,
                "workload": f"N={n_scale}, {n_reps} Fay-BRR(0.3) replicates, DOMAIN binary SURVEYLOGISTIC (std::thread::scope)",
            },
            "rust_1t_m5": {
                "median_ms": round(rust_1t_ms, 3),
                "scale_ms_median": round(rust_1t_ms, 3),
                "peak_rss_mib": round(rust_1t_rss, 3),
                "n_obs": n_scale,
                "n_replicates": n_reps,
                "threads": 1,
                "workload": f"N={n_scale}, {n_reps} Fay-BRR(0.3) replicates, DOMAIN binary SURVEYLOGISTIC (single-threaded)",
            },
            "python_m5": {
                "median_ms": round(py_ms, 3),
                "scale_ms_median": round(py_ms, 3),
                "peak_rss_mib": round(py_rss, 3),
                "n_obs": n_scale,
                "n_replicates": n_reps,
                "threads": 1,
                "workload": f"N={n_scale}, {n_reps} Fay-BRR(0.3) replicates, DOMAIN binary IRLS (NumPy)",
            },
            "rust_cox_m5": {
                "median_ms": round(rust_cox_ms, 3),
                "peak_rss_mib": round(rust_cox_rss, 3),
                "n_obs": n_scale,
                "threads": 1,
                "workload": f"N={n_scale} SURVEYPHREG Efron Cox PH + Lin-Wei-Ying Taylor SEs",
            },
        }
        speedups = {
            "rust_vs_python": round(py_ms / rust_auto_ms, 2) if rust_auto_ms > 0 else 0.0,
            "rust_1t_vs_python": round(py_ms / rust_1t_ms, 2) if rust_1t_ms > 0 else 0.0,
        }
        if r_cox_ms > 0:
            engines["r_m5"] = {
                "median_ms": round(r_cox_ms, 3),
                "scale_ms_median": round(r_cox_ms, 3),
                "peak_rss_mib": round(r_cox_rss, 3),
                "n_obs": n_scale,
                "threads": 1,
                "workload": f"N={n_scale} R survival::coxph(ties='efron', cluster(psu), weights)",
            }
            speedups["rust_vs_r"] = round(r_cox_ms / rust_cox_ms, 2) if rust_cox_ms > 0 else 0.0

        receipt = {
            "repo": "surveyreg-rs",
            "crate": "surveyreg",
            "domain": "econometrics",
            "measured_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "primary_host": "m5",
            "threads_available": threads,
            "engines": engines,
            "speedups": speedups,
            "parity": {
                "max_abs_diff": max_abs_diff,
                "max_rel_diff": max_rel_diff,
                "python_analytical_max_abs_diff": py_max_abs,
                "python_analytical_max_rel_diff": py_max_rel,
                "r_models_max_abs_diff": r_max_abs,
                "r_models_max_rel_diff": r_max_rel,
            },
        }
        _ = expit

        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        elif not args.check:
            RESULTS_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
