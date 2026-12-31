"""Deterministic synthetic complex-survey dataset generator for surveyreg-rs parity and scale benchmarks."""

from __future__ import annotations

import math


def _lcg(seed: int):
    state = seed & 0xFFFFFFFFFFFFFFFF
    while True:
        state = (6364136223846793005 * state + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        yield ((state >> 11) & 0x1FFFFFFFFFFFFF) / float(1 << 53)


def generate_survey_dataset(
    n_strata: int = 20,
    psus_per_stratum: int = 2,
    obs_per_psu: int = 25,
    seed: int = 20261231,
) -> dict:
    """Generates a deterministic stratified cluster survey dataset with domain, binary/ordinal outcomes,
    survival time/status, cross-tab categories, and calibration auxiliary variables."""
    rng = _lcg(seed)

    def rand_normal() -> float:
        u1 = max(next(rng), 1e-12)
        u2 = next(rng)
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

    strata = []
    psu = []
    weights = []
    fpc = []
    domain = []
    x1 = []
    x2 = []
    y_cont = []
    y_bin = []
    y_ord = []
    time_ev = []
    status_ev = []
    grp_r = []
    grp_c = []

    for h in range(n_strata):
        s_eff = 0.25 * math.sin(0.7 * h)
        # Stratum population size N_h = 20 * psus_per_stratum (f_h = 0.05)
        pop_nh = float(20 * psus_per_stratum)
        for j in range(psus_per_stratum):
            pid = h * psus_per_stratum + j
            psu_eff = 0.35 * rand_normal()
            # Intentionally place the final 2 strata (and 1 PSU in stratum 0) outside domain
            psu_in_dom = not (h >= n_strata - 2 or (h == 0 and j == 1))
            for k in range(obs_per_psu):
                w = 10.0 + 3.0 * (h % 5) + 1.5 * j + 0.5 * (k % 4)
                xv1 = 0.6 * rand_normal() + 0.2 * psu_eff
                xv2 = 1.0 if next(rng) < (0.45 + 0.05 * (h % 3)) else 0.0
                eps = rand_normal()

                y_c = 2.5 + 1.4 * xv1 - 0.8 * xv2 + s_eff + 0.5 * psu_eff + 0.7 * eps
                eta_b = -0.3 + 1.1 * xv1 + 0.6 * xv2 + 0.3 * psu_eff
                p_b = 1.0 / (1.0 + math.exp(-eta_b))
                yb = 1 if next(rng) < p_b else 0

                # 3-level ordinal outcome
                eta_o = 0.9 * xv1 - 0.6 * xv2 + 0.2 * psu_eff + eps
                yo = 0 if eta_o < -0.5 else (1 if eta_o < 0.7 else 2)

                # Weibull/Cox survival with ties
                eta_s = 0.65 * xv1 - 0.45 * xv2 + 0.2 * psu_eff
                u_s = max(next(rng), 1e-9)
                raw_t = (-math.log(u_s) / (0.15 * math.exp(eta_s))) ** 0.8
                # Discretize slightly to induce realistic tied event times
                t_val = max(0.05, round(raw_t * 20.0) / 20.0)
                cens_t = 3.5 + 2.0 * next(rng)
                ev = 1 if t_val <= cens_t else 0
                obs_t = min(t_val, cens_t)

                r_cat = "R0" if xv1 < -0.25 else ("R1" if xv1 < 0.35 else "R2")
                c_cat = "C1" if (xv2 > 0.5 or next(rng) < 0.35) else "C0"

                strata.append(h)
                psu.append(pid)
                weights.append(round(w, 6))
                fpc.append(pop_nh)
                domain.append(1 if (psu_in_dom and next(rng) < 0.85) else 0)
                x1.append(round(xv1, 8))
                x2.append(xv2)
                y_cont.append(round(y_c, 8))
                y_bin.append(yb)
                y_ord.append(yo)
                time_ev.append(round(obs_t, 6))
                status_ev.append(ev)
                grp_r.append(r_cat)
                grp_c.append(c_cat)

    return {
        "n_obs": len(weights),
        "n_strata": n_strata,
        "n_psus": n_strata * psus_per_stratum,
        "columns": {
            "strata": strata,
            "psu": psu,
            "weights": weights,
            "fpc": fpc,
            "domain": domain,
            "x1": x1,
            "x2": x2,
            "y": y_cont,
            "y_bin": y_bin,
            "y_ord": y_ord,
            "time": time_ev,
            "status": status_ev,
            "grp_r": grp_r,
            "grp_c": grp_c,
        },
    }
