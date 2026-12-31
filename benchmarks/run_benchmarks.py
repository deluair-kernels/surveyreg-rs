"""Same-host analytical parity and cold process measurements. Run from repository root."""

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import statsmodels.api as sm
from parity import RUST_BIN, check_models

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
DATA = ROOT / "data"
RESULT = BENCH / "results.json"
STATA = os.environ.get(
    "STATA", "/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se"
)
R = os.environ.get("RSCRIPT", "Rscript")
FIELDS = ["intercept", "age10", "intercept_se", "age10_se", "covariance"]
ENGINES = ["Rust", "Rust QR", "Clang", "NumPy", "R survey", "StataNow SE"]
RUNS = 9
ATOL = 1e-10


def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def close(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError((a.shape, b.shape))
    err = float(np.max(np.abs(a - b)))
    if not err <= ATOL:
        raise ValueError(f"parity failure {err}: {a} vs {b}")
    return err


def survival_checks():
    path = DATA / "flchain.csv"
    spec = {
        "model": {"time": "futime", "status": "death", "x": ["age"], "ties": "efron"}
    }
    fit = json.loads(
        subprocess.check_output(
            [RUST_BIN, "surveyphreg", "--data", path], input=json.dumps(spec), text=True
        )
    )
    if not fit["converged"]:
        raise ValueError("Cox convergence")
    ref = output(
        R,
        "-e",
        """library(survival)
d=read.csv("data/flchain.csv")
m=coxph(Surv(futime,death)~age,data=d,robust=TRUE,control=coxph.control(eps=1e-12,toler.chol=1e-14))
cat(sprintf("%.17g",c(coef(m),sqrt(vcov(m)*nrow(d)/(nrow(d)-1)))))""",
    )
    err = close(fit["coefficients"] + fit["std_errors"], list(map(float, ref.split())))
    d = pd.read_csv(path)
    t = d.futime.to_numpy()
    risks = d.age.to_numpy() * fit["coefficients"][0]
    pairs = credit = 0
    for i in np.flatnonzero(d.death):
        later = risks[t > t[i]]
        pairs += len(later)
        credit += np.count_nonzero(later < risks[i]) + 0.5 * np.count_nonzero(
            later == risks[i]
        )
    return {
        "rows": len(d),
        "events": int(d.death.sum()),
        "age": fit["coefficients"][0],
        "se": fit["std_errors"][0],
        "r_max_abs": err,
        "concordance": fit["concordance"],
        "pairs": pairs,
        "pairwise_abs": close(fit["concordance"], credit / pairs),
    }


def real_checks():
    d = pd.read_csv(DATA / "sipp1991_401k.csv")
    x = sm.add_constant(d[["e401", "educ"]]).to_numpy()
    y = d.p401.to_numpy()
    fit = sm.OLS(y, x).fit()
    groups = d.age.to_numpy()
    refs = {f"hc{k}": getattr(fit, f"cov_HC{k}") for k in range(4)}
    refs["hac"] = fit.get_robustcov_results(
        cov_type="HAC", maxlags=3, use_correction=False
    ).cov_params()
    refs["crv1"] = fit.get_robustcov_results(
        cov_type="cluster", groups=groups
    ).cov_params()
    bread = fit.normalized_cov_params
    cr2 = np.zeros_like(bread)
    cr3 = np.zeros_like(bread)
    for key in np.unique(groups):
        take = groups == key
        z = x[take]
        # Independent observation-space inverse square root via thin SVD.
        u, s, _ = np.linalg.svd(z @ np.linalg.cholesky(bread), full_matrices=False)
        e = fit.resid[take]
        adjusted = e + u @ ((1 / np.sqrt(1 - s * s) - 1) * (u.T @ e))
        v = bread @ z.T @ adjusted
        cr2 += np.outer(v, v)
        b = np.linalg.lstsq(x[~take], y[~take], rcond=None)[0] - fit.params
        cr3 += np.outer(b, b)
    refs["crv2"] = cr2
    refs["crv3"] = cr3 * (1 - 1 / len(np.unique(groups)))
    diffs = {}
    for method, ref in refs.items():
        spec = {
            "design": {"psu": "age"},
            "model": {
                "y": "p401",
                "x": ["e401", "educ"],
                "covariance": method,
                "lags": 3,
            },
        }
        result = json.loads(
            subprocess.check_output(
                [RUST_BIN, "reg", "--data", DATA / "sipp1991_401k.csv"],
                input=json.dumps(spec),
                text=True,
            )
        )
        diffs[method] = max(
            close(result["coefficients"], fit.params), close(result["vcov"], ref)
        )
    return {
        "rows": len(d),
        "eligible": int(d.e401.sum()),
        "participants": int(y.sum()),
        "max_abs": diffs,
    }


def measure(tmp):
    bench = ROOT / "target/release/examples/bench"
    commands = [
        [bench],
        [bench, "qr"],
        [tmp / "clangbench"],
        [sys.executable, BENCH / "bench_numpy.py"],
        [R, BENCH / "bench.R"],
        [STATA, "-b", "do", BENCH / "bench_stata.do"],
    ]
    engines = {k: {"compute_ms": [], "wall_ms": [], "values": []} for k in ENGINES}
    for run in range(RUNS):
        for j in range(len(commands)):
            i = (j + run) % len(commands)
            name = ENGINES[i]
            stata = name == "StataNow SE"
            file = tmp / "stata.txt"
            if stata:
                file.unlink(missing_ok=True)
            start = time.perf_counter_ns()
            raw = subprocess.check_output(commands[i], cwd=tmp, text=True, timeout=120)
            wall = (time.perf_counter_ns() - start) * 1e-6
            if stata:
                log = (tmp / "bench_stata.log").read_text()
                version = next(
                    line for line in log.splitlines() if line.startswith("VERSION ")
                )
                if "SE=1" not in version or "19.5" not in version or not file.exists():
                    raise RuntimeError(log[-600:])
                raw = file.read_text()
            ms, *values, n = map(float, raw.split())
            if n != 101316 or len(values) != len(FIELDS):
                raise ValueError(raw)
            rec = engines[name]
            rec["compute_ms"].append(ms)
            rec["wall_ms"].append(wall)
            rec["values"].append(values)
        print("completed round", run + 1, flush=True)
    ref = engines["Rust"]["values"][0]
    for rec in engines.values():
        rec["median_compute_ms"] = statistics.median(rec["compute_ms"])
        rec["median_wall_ms"] = statistics.median(rec["wall_ms"])
        rec["max_abs"] = max(close(v, ref) for v in rec["values"])
        rec["abs_by_field"] = np.max(
            np.abs(np.asarray(rec["values"]) - ref), axis=0
        ).tolist()
    return engines, version


def table(data):
    engines = data["engines"]
    base = engines["Rust"]
    lines = [
        "| Engine | Compute ms | Wall ms | Compute / Rust | Wall / Rust | Max abs. diff. |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, rec in engines.items():
        c, w = rec["median_compute_ms"], rec["median_wall_ms"]
        lines.append(
            f"| {name} | {c:.6f} | {w:.3f} | {c / base['median_compute_ms']:.2f}× | {w / base['median_wall_ms']:.2f}× | {rec['max_abs']:.3e} |"
        )
    return "\n".join(lines)


def validate(data, hashes):
    if (
        data["sha256"] != hashes
        or list(data["engines"]) != ENGINES
        or data["fields"] != FIELDS
    ):
        raise ValueError("receipt inputs")
    ref = data["engines"]["Rust"]["values"][0]
    for rec in data["engines"].values():
        for key in ["compute_ms", "wall_ms"]:
            times = rec[key]
            if (
                len(times) != RUNS
                or not all(math.isfinite(t) and t > 0 for t in times)
                or statistics.median(times) != rec["median_" + key]
            ):
                raise ValueError(key)
        values = rec["values"]
        if (
            len(values) != RUNS
            or len(ref) != 5
            or max(close(v, ref) for v in values) != rec["max_abs"]
        ):
            raise ValueError("receipt parity")
        if (
            np.max(np.abs(np.asarray(values) - ref), axis=0).tolist()
            != rec["abs_by_field"]
        ):
            raise ValueError("receipt field errors")
    if (
        not data["supplemental"]["python_max_abs"] <= ATOL
        or not data["supplemental"]["r_optimizer_max_abs"] <= 1e-6
    ):
        raise ValueError("supplemental parity")
    if not max(data["flchain"]["r_max_abs"], data["flchain"]["pairwise_abs"]) <= ATOL:
        raise ValueError("Cox parity")
    if not max(data["sipp"]["max_abs"].values()) <= ATOL:
        raise ValueError("SIPP parity")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    for key in (
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[key] = "1"
    flags = ["-O3", "-mcpu=native"]
    subprocess.run(["cargo", "build", "--release", "-p", "surveyreg-cli"], check=True)
    subprocess.run(
        ["cargo", "build", "--release", "--example", "bench"],
        env={**os.environ, "RUSTFLAGS": "-C target-cpu=native"},
        check=True,
    )
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        csv = tmp / "nhanes.csv"
        csv.write_bytes(gzip.decompress((DATA / "nhanes.csv.gz").read_bytes()))
        hashes = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                csv,
                DATA / "nhanes.csv.gz",
                DATA / "sipp1991_401k.csv",
                DATA / "flchain.csv",
            ]
        }
        subprocess.run(
            [
                "clang",
                *flags,
                "-Wall",
                "-Wextra",
                "-Werror",
                BENCH / "bench.c",
                "-o",
                tmp / "clangbench",
            ],
            check=True,
        )
        engines, stata = measure(tmp)
        spec = {
            "design": {"weights": "weight", "strata": "h", "psu": "psu"},
            "model": {"y": "female", "x": ["age10"]},
        }
        cli = json.loads(
            subprocess.check_output(
                [RUST_BIN, "reg", "--data", csv], input=json.dumps(spec), text=True
            )
        )
        close(
            cli["coefficients"] + cli["std_errors"] + [cli["vcov"][0][1]],
            engines["Rust"]["values"][0],
        )
    data = {
        "utc": datetime.now(UTC).isoformat(),
        "workload": "NHANES 1999-2018, female on constant and age10, interview weights, Taylor by stratum and nested PSU",
        "runs": RUNS,
        "timing": "One fit per process. Compute starts after data import and design setup. Wall includes startup, import and exit.",
        "threads": "Single-thread kernels, Rust unquoted numeric CSV import uses four scoped workers. BLAS and fread limited to one.",
        "host": {
            "cpu": output("sysctl", "-n", "machdep.cpu.brand_string"),
            "logical": int(output("sysctl", "-n", "hw.logicalcpu")),
            "memory_bytes": int(output("sysctl", "-n", "hw.memsize")),
            "os": platform.platform(),
        },
        "versions": {
            "StataNow": stata,
            "R": output(R, "--version"),
            "packages": output(
                R,
                "-e",
                'for(p in c("data.table","survey","survival","MASS","nnet")) cat(p,as.character(packageVersion(p)),"\\n")',
            ),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "statsmodels": sm.__version__,
            "pandas": pd.__version__,
            "rust": output("rustc", "--version"),
            "clang": output("clang", "--version").splitlines()[0],
        },
        "flags": {"clang": flags, "rust": "--release -C target-cpu=native"},
        "sha256": hashes,
        "fields": FIELDS,
        "nhanes": cli,
        "sipp": real_checks(),
        "flchain": survival_checks(),
        "supplemental": check_models(),
        "engines": engines,
    }
    validate(data, hashes)
    print(table(data))
    if args.check:
        saved = json.loads(RESULT.read_text())
        validate(saved, hashes)
        close(saved["engines"]["Rust"]["values"][0], engines["Rust"]["values"][0])
        if table(saved) not in Path("README.md").read_text():
            raise ValueError("README timing table drift")
        if any(v not in (DATA / "MANIFEST.md").read_text() for v in hashes.values()):
            raise ValueError("data manifest drift")
        if (
            saved["flchain"] != data["flchain"]
            or saved["nhanes"] != cli
            or any(
                saved["sipp"][k] != data["sipp"][k]
                for k in ("rows", "participants", "eligible")
            )
        ):
            raise ValueError("empirical drift")
    else:
        RESULT.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
