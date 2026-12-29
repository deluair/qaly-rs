#!/usr/bin/env python3
"""Independent vectorized NumPy/SciPy reference oracle and benchmark for qaly-rs.

Implements from primary-source equations (zero code copied from Rust):
  1. Multi-country EQ-5D-5L value-set scoring (US Pickard 2019, UK Devlin 2018, DE Ludwig 2018)
     and exact continuous-exponentially-discounted trapezoidal QALY integration.
  2. GBD/Chiang abridged period life table (Classic & Silcocks SEs), GBD 2010 reference table,
     deterministic YLL/YLD (multiplicative comorbidity)/DALY, and 10,000-draw vectorized MC UIs.
  3. Hernandez Alava et al. (2012/2014/2015) ALDVMM multi-component truncated/censored normal
     mixture MLE with gap-at-full-health mass, EM warm-start, SciPy BFGS polish with exact
     analytical gradient, observed Hessian via central FD of gradient, OPG, and Huber-White
     sandwich SEs (asymptotic and N/(N-K) small-sample DOF).
  4. Real empirical CDC USALEEP (20,000 tracts) & CDC PLACES/ACS (20,000 rows) validation
     and 10,000-draw MC benchmarks.

Writes full structured JSON results to benchmarks/python_results.json.
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr, logsumexp, ndtr

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
REAL_DATA_DIR = Path(os.environ.get("REAL_DATA_DIR", "/tmp/rust-econ-fleet/real_data"))
OUT_PATH = REPO_ROOT / "benchmarks" / "python_results.json"

HALF_LN_2PI = 0.5 * np.log(2.0 * np.pi)
INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)
Z_975 = 1.959963984540054

# Primary-source EQ-5D-5L decrement tables: shape (5, 5), row = MO/SC/UA/PD/AD
EQ5D_TARIFFS: dict[str, np.ndarray] = {
    "US": np.array(
        [
            [0.000, 0.096, 0.122, 0.237, 0.322],
            [0.000, 0.089, 0.107, 0.220, 0.261],
            [0.000, 0.068, 0.101, 0.255, 0.255],
            [0.000, 0.060, 0.098, 0.318, 0.414],
            [0.000, 0.057, 0.123, 0.299, 0.321],
        ],
        dtype=np.float64,
    ),
    "UK": np.array(
        [
            [0.000, 0.058, 0.076, 0.207, 0.274],
            [0.000, 0.050, 0.080, 0.164, 0.203],
            [0.000, 0.050, 0.063, 0.162, 0.184],
            [0.000, 0.063, 0.084, 0.276, 0.335],
            [0.000, 0.078, 0.104, 0.285, 0.289],
        ],
        dtype=np.float64,
    ),
    "DE": np.array(
        [
            [0.000, 0.026, 0.042, 0.139, 0.224],
            [0.000, 0.050, 0.056, 0.169, 0.260],
            [0.000, 0.036, 0.049, 0.129, 0.209],
            [0.000, 0.057, 0.109, 0.404, 0.612],
            [0.000, 0.030, 0.082, 0.244, 0.356],
        ],
        dtype=np.float64,
    ),
}

# Murray et al. (2012, The Lancet Table 1) GBD 2010 standard reference life table
GBD_2010_AGES = np.array(
    [0, 1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105],
    dtype=np.float64,
)
GBD_2010_EX = np.array(
    [
        86.02, 85.21, 81.25, 76.27, 71.29, 66.35, 61.40, 56.46, 51.53, 46.64,
        41.79, 37.05, 32.38, 27.81, 23.29, 18.93, 14.80, 10.99, 7.61, 5.05,
        3.31, 2.23, 1.56,
    ],
    dtype=np.float64,
)


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def norm_pdf(z: np.ndarray) -> np.ndarray:
    return INV_SQRT_2PI * np.exp(-0.5 * z * z)


def log_cdf_and_imr_lower(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stable ln Phi(z) and lower inverse Mills ratio phi(z)/Phi(z) for all real z."""
    lf = log_ndtr(z)
    log_pdf = -HALF_LN_2PI - 0.5 * z * z
    lam = np.exp(np.clip(log_pdf - lf, -700.0, 700.0))
    return lf, lam


def log_sf_and_imr_upper(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stable ln(1 - Phi(z)) and upper inverse Mills ratio phi(z)/(1 - Phi(z)) for all real z."""
    lf = log_ndtr(-z)
    log_pdf = -HALF_LN_2PI - 0.5 * z * z
    lam = np.exp(np.clip(log_pdf - lf, -700.0, 700.0))
    return lf, lam


# ---------------------------------------------------------------------------
# 1. EQ-5D-5L scoring and QALY integration
# ---------------------------------------------------------------------------

def score_eq5d5l(levels: np.ndarray, country: str) -> np.ndarray:
    """Vectorized EQ-5D-5L scoring; levels has shape (N, 5) with entries in 1..5."""
    dec = EQ5D_TARIFFS[country]
    idx = levels - 1
    total_dec = (
        dec[0, idx[:, 0]]
        + dec[1, idx[:, 1]]
        + dec[2, idx[:, 2]]
        + dec[3, idx[:, 3]]
        + dec[4, idx[:, 4]]
    )
    return 1.0 - total_dec


def summarize_eq5d(u: np.ndarray) -> dict[str, Any]:
    return {
        "count": int(u.size),
        "mean": float(np.mean(u)),
        "sd": float(np.std(u, ddof=1)) if u.size > 1 else 0.0,
        "min": float(np.min(u)),
        "q25": float(np.quantile(u, 0.25, method="linear")),
        "median": float(np.quantile(u, 0.50, method="linear")),
        "q75": float(np.quantile(u, 0.75, method="linear")),
        "max": float(np.max(u)),
        "prop_full_health": float(np.mean(np.abs(u - 1.0) <= 1e-12)),
        "prop_worse_than_dead": float(np.mean(u < 0.0)),
    }


def compute_qaly_trapezoidal(times: np.ndarray, utils: np.ndarray, rate: float) -> float:
    dt = np.diff(times)
    if rate == 0.0:
        return float(np.sum(0.5 * (utils[:-1] + utils[1:]) * dt))
    rho = np.log1p(rate)
    t0 = times[:-1]
    u0 = utils[:-1]
    du = np.diff(utils)
    z = -rho * dt
    small = np.abs(z) < 0.1
    z_safe = np.where(small, 1.0, z)
    phi1 = np.where(
        small,
        1.0
        + z
        * (
            0.5
            + z
            * (
                1.0 / 6.0
                + z
                * (
                    1.0 / 24.0
                    + z
                    * (
                        1.0 / 120.0
                        + z
                        * (
                            1.0 / 720.0
                            + z * (1.0 / 5040.0 + z * (1.0 / 40320.0 + z / 362880.0))
                        )
                    )
                )
            )
        ),
        np.expm1(z_safe) / z_safe,
    )
    psi2 = np.where(
        small,
        0.5
        + z
        * (
            1.0 / 3.0
            + z
            * (
                1.0 / 8.0
                + z
                * (
                    1.0 / 30.0
                    + z
                    * (
                        1.0 / 144.0
                        + z
                        * (
                            1.0 / 840.0
                            + z * (1.0 / 5760.0 + z * (1.0 / 45360.0 + z / 403200.0))
                        )
                    )
                )
            )
        ),
        (z_safe * np.exp(z_safe) - np.expm1(z_safe)) / (z_safe * z_safe),
    )
    return float(np.sum(np.exp(-rho * t0) * dt * (u0 * phi1 + du * psi2)))


def compute_reference_checks() -> dict[str, Any]:
    probe_codes = [11111, 11112, 12111, 21111, 21231, 33333, 55555]
    probe_levels = np.array(
        [[(c // 10000) % 10, (c // 1000) % 10, (c // 100) % 10, (c // 10) % 10, c % 10] for c in probe_codes],
        dtype=np.int64,
    )
    times = np.array([0.0, 0.5, 1.0, 2.0], dtype=np.float64)
    utils = np.array([0.738, 0.820, 0.880, 0.943], dtype=np.float64)

    # Same 20-age reference life table as `qaly parity`
    mort_rates = np.array(
        [
            0.0056, 0.00024, 0.00012, 0.00015, 0.00051, 0.00095, 0.00120, 0.00145, 0.00175, 0.00220,
            0.00310, 0.00480, 0.00740, 0.01120, 0.01680, 0.02650, 0.04350, 0.07400, 0.13000, 0.24500,
        ],
        dtype=np.float64,
    )
    pops = np.array(
        [
            38000.0, 155000.0, 200000.0, 205000.0, 210000.0, 215000.0, 220000.0, 215000.0,
            205000.0, 200000.0, 205000.0, 210000.0, 205000.0, 185000.0, 155000.0, 120000.0,
            85000.0, 55000.0, 28000.0, 14000.0,
        ],
        dtype=np.float64,
    )
    deaths = pops * mort_rates
    lt_classic = build_abridged_life_table(pops, deaths, silcocks=False)
    lt_silcocks = build_abridged_life_table(pops, deaths, silcocks=True)

    return {
        "eq5d5l": {
            "probe_states": probe_codes,
            "US": score_eq5d5l(probe_levels, "US").tolist(),
            "UK": score_eq5d5l(probe_levels, "UK").tolist(),
            "DE": score_eq5d5l(probe_levels, "DE").tolist(),
            "qaly_undiscounted": compute_qaly_trapezoidal(times, utils, 0.0),
            "qaly_discounted_3pct": compute_qaly_trapezoidal(times, utils, 0.03),
        },
        "life_table": {
            "chiang_classic_e0": float(lt_classic["e0"]),
            "chiang_classic_se_e0": float(lt_classic["se_e0"]),
            "chiang_silcocks_e0": float(lt_silcocks["e0"]),
            "chiang_silcocks_se_e0": float(lt_silcocks["se_e0"]),
            "gbd2010_e_star_0": float(np.interp(0.0, GBD_2010_AGES, GBD_2010_EX)),
            "gbd2010_e_star_22_5": float(np.interp(22.5, GBD_2010_AGES, GBD_2010_EX)),
            "ex": lt_silcocks["ex"].tolist(),
            "se_ex": lt_silcocks["se_ex"].tolist(),
            "qx": lt_silcocks["qx"].tolist(),
            "lx": lt_silcocks["lx"].tolist(),
            "Lx": lt_silcocks["Lx"].tolist(),
            "Tx": lt_silcocks["Tx"].tolist(),
        },
    }


def build_abridged_life_table(pops: np.ndarray, deaths: np.ndarray, radix: float = 100000.0, silcocks: bool = True) -> dict[str, Any]:
    n_g = len(pops)
    widths = np.array([1.0, 4.0] + [5.0] * (n_g - 3) + [np.inf], dtype=np.float64)
    mx = deaths / pops
    ax = np.full(n_g, 2.5, dtype=np.float64)
    ax[0] = 0.07 + 1.7 * mx[0] if mx[0] < 0.107 else 0.330
    ax[1] = 1.50
    ax[-1] = 1.0 / mx[-1]

    qx = np.empty(n_g, dtype=np.float64)
    qx[:-1] = np.clip((widths[:-1] * mx[:-1]) / (1.0 + (widths[:-1] - ax[:-1]) * mx[:-1]), 0.0, 1.0)
    qx[-1] = 1.0

    lx = np.empty(n_g, dtype=np.float64)
    dx = np.empty(n_g, dtype=np.float64)
    lx[0] = radix
    for i in range(n_g):
        dx[i] = lx[i] * qx[i]
        if i + 1 < n_g:
            lx[i + 1] = max(0.0, lx[i] - dx[i])

    big_lx = np.empty(n_g, dtype=np.float64)
    big_lx[:-1] = widths[:-1] * lx[1:] + ax[:-1] * dx[:-1]
    big_lx[-1] = lx[-1] * ax[-1]
    tx = np.cumsum(big_lx[::-1])[::-1]
    ex = np.where(lx > 0.0, tx / lx, 0.0)

    var_qx = np.zeros(n_g, dtype=np.float64)
    valid = deaths[:-1] > 0.0
    var_qx[:-1][valid] = (qx[:-1][valid] ** 2 * (1.0 - qx[:-1][valid])) / deaths[:-1][valid]
    var_e_omega = 1.0 / (deaths[-1] * mx[-1] ** 2) if (silcocks and deaths[-1] > 0.0 and mx[-1] > 0.0) else 0.0

    se_ex = np.zeros(n_g, dtype=np.float64)
    se_ex[-1] = np.sqrt(var_e_omega)
    for i in range(n_g - 1):
        w = (widths[i:-1] - ax[i:-1]) + ex[i + 1:]
        var_e = (np.sum((lx[i:-1] ** 2) * (w ** 2) * var_qx[i:-1]) + lx[-1] ** 2 * var_e_omega) / (lx[i] ** 2)
        se_ex[i] = np.sqrt(max(0.0, var_e))

    return {
        "e0": ex[0],
        "se_e0": se_ex[0],
        "mx": mx,
        "ax": ax,
        "qx": qx,
        "lx": lx,
        "dx": dx,
        "Lx": big_lx,
        "Tx": tx,
        "ex": ex,
        "se_ex": se_ex,
    }


# ---------------------------------------------------------------------------
# 2. Vectorized GBD DALY & 10,000-draw Monte Carlo UIs
# ---------------------------------------------------------------------------

def run_daly_benchmark(path: Path, n_draws: int = 10_000, runs: int = 3) -> dict[str, Any]:
    df = pd.read_csv(path)
    age_ids = np.sort(df["age_index"].unique())
    cause_ids = np.sort(df["cause_id"].unique())
    n_ages = len(age_ids)
    n_causes = len(cause_ids)

    df_sorted = df.sort_values(["age_index", "cause_id"]).reset_index(drop=True)
    pop = df_sorted["population"].to_numpy(dtype=np.float64).reshape(n_ages, n_causes)
    deaths = df_sorted["deaths"].to_numpy(dtype=np.float64).reshape(n_ages, n_causes)
    deaths_se = df_sorted["deaths_se"].to_numpy(dtype=np.float64).reshape(n_ages, n_causes)
    prev = df_sorted["prevalence"].to_numpy(dtype=np.float64).reshape(n_ages, n_causes)
    prev_se = df_sorted["prevalence_se"].to_numpy(dtype=np.float64).reshape(n_ages, n_causes)
    dw = df_sorted["disability_weight"].to_numpy(dtype=np.float64).reshape(n_ages, n_causes)
    dw_se = df_sorted["disability_weight_se"].to_numpy(dtype=np.float64).reshape(n_ages, n_causes)
    age_start = df_sorted["age_start"].to_numpy(dtype=np.float64).reshape(n_ages, n_causes)[:, 0]
    default_ax = df_sorted["default_ax"].to_numpy(dtype=np.float64).reshape(n_ages, n_causes)[:, 0]
    rem_le = np.interp(age_start + default_ax, GBD_2010_AGES, GBD_2010_EX)

    # Deterministic GBD 2010+ YLL / comorbidity-adjusted YLD / DALY
    yll_det = deaths * rem_le[:, None]
    raw_w = prev * dw
    s_raw = raw_w.sum(axis=1, keepdims=True)
    dw_comb = -np.expm1(np.sum(np.log1p(-np.clip(raw_w, 0.0, 1.0 - 1e-15)), axis=1, keepdims=True))
    kappa = np.where(s_raw > 0.0, np.clip(dw_comb / s_raw, 0.0, 1.0), 1.0)
    yld_det = pop * raw_w * kappa
    daly_det = yll_det + yld_det

    age_pop = pop[:, 0]
    total_pop = float(age_pop.sum())
    total_yll = float(yll_det.sum())
    total_yld = float(yld_det.sum())
    total_daly = float(daly_det.sum())

    cause_names = df_sorted.groupby("cause_id")["cause_name"].first().sort_index().tolist()
    by_cause = []
    for c_idx, cid in enumerate(cause_ids):
        c_yll = float(yll_det[:, c_idx].sum())
        c_yld = float(yld_det[:, c_idx].sum())
        c_daly = c_yll + c_yld
        by_cause.append(
            {
                "cause_id": int(cid),
                "cause_name": str(cause_names[c_idx]),
                "yll": c_yll,
                "yld": c_yld,
                "daly": c_daly,
                "crude_daly_rate_100k": 100000.0 * c_daly / total_pop,
            }
        )

    # Precompute moment-matched Gamma/Beta parameters matching MATH_SPEC Section 4.6
    d_pos = (deaths > 0.0) & (deaths_se > 0.0)
    d_k = np.where(d_pos, (deaths / np.where(d_pos, deaths_se, 1.0)) ** 2, 1.0)
    d_theta = np.where(d_pos, (deaths_se ** 2) / np.where(d_pos, deaths, 1.0), 1.0)

    p_act = (prev > 0.0) & (prev < 1.0) & (prev_se > 0.0)
    p_v = np.minimum(prev_se ** 2, 0.99 * prev * (1.0 - prev))
    p_nu = np.where(p_act, prev * (1.0 - prev) / np.where(p_act, p_v, 1.0) - 1.0, 2.0)
    p_alpha = np.where(p_act, prev * p_nu, 1.0)
    p_beta = np.where(p_act, (1.0 - prev) * p_nu, 1.0)

    # Shared cause-level DW across age groups within each draw
    dw_c = dw[0, :]
    dw_se_c = dw_se[0, :]
    dw_act = (dw_c > 0.0) & (dw_c < 1.0) & (dw_se_c > 0.0)
    dw_v = np.minimum(dw_se_c ** 2, 0.99 * dw_c * (1.0 - dw_c))
    dw_nu = np.where(dw_act, dw_c * (1.0 - dw_c) / np.where(dw_act, dw_v, 1.0) - 1.0, 2.0)
    dw_alpha = np.where(dw_act, dw_c * dw_nu, 1.0)
    dw_beta = np.where(dw_act, (1.0 - dw_c) * dw_nu, 1.0)

    def _run_mc_once(seed: int) -> tuple[dict[str, float], float]:
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        # Process in chunks while computing the EXACT same full workload as Rust:
        # cause-level (50x3) + age-level (20x3) + grand-total (3) comorbidity-attributed
        # YLL/YLD/DALY draws and Hyndman-Fan Type 7 95% UIs + mean + Bessel SD (213 series).
        chunk = 1000
        tot_yll_draws = np.empty(n_draws, dtype=np.float64)
        tot_yld_draws = np.empty(n_draws, dtype=np.float64)
        cause_yll_draws = np.empty((n_causes, n_draws), dtype=np.float64)
        cause_yld_draws = np.empty((n_causes, n_draws), dtype=np.float64)
        age_yll_draws = np.empty((n_ages, n_draws), dtype=np.float64)
        age_yld_draws = np.empty((n_ages, n_draws), dtype=np.float64)
        for st in range(0, n_draws, chunk):
            en = min(st + chunk, n_draws)
            bsz = en - st
            d_r = np.where(d_pos[None, :, :], rng.gamma(d_k[None, :, :], d_theta[None, :, :], size=(bsz, n_ages, n_causes)), deaths[None, :, :])
            p_r = np.where(p_act[None, :, :], rng.beta(p_alpha[None, :, :], p_beta[None, :, :], size=(bsz, n_ages, n_causes)), prev[None, :, :])
            dw_r = np.where(dw_act[None, :], rng.beta(dw_alpha[None, :], dw_beta[None, :], size=(bsz, n_causes)), dw_c[None, :])

            yll_cell = d_r * rem_le[None, :, None]
            rw = p_r * dw_r[:, None, :]
            s_raw_r = np.sum(rw, axis=2, keepdims=True)
            dw_comb_r = -np.expm1(np.sum(np.log1p(-np.clip(rw, 0.0, 1.0 - 1e-15)), axis=2, keepdims=True))
            kappa_r = np.where(s_raw_r > 0.0, np.clip(dw_comb_r / np.where(s_raw_r > 0.0, s_raw_r, 1.0), 0.0, 1.0), 1.0)
            yld_cell = age_pop[None, :, None] * rw * kappa_r

            a_yll = np.sum(yll_cell, axis=2)  # (bsz, n_ages)
            a_yld = np.sum(yld_cell, axis=2)
            c_yll = np.sum(yll_cell, axis=1)  # (bsz, n_causes)
            c_yld = np.sum(yld_cell, axis=1)

            age_yll_draws[:, st:en] = a_yll.T
            age_yld_draws[:, st:en] = a_yld.T
            cause_yll_draws[:, st:en] = c_yll.T
            cause_yld_draws[:, st:en] = c_yld.T
            tot_yll_draws[st:en] = np.sum(a_yll, axis=1)
            tot_yld_draws[st:en] = np.sum(a_yld, axis=1)

        tot_daly_draws = tot_yll_draws + tot_yld_draws
        cause_daly_draws = cause_yll_draws + cause_yld_draws
        age_daly_draws = age_yll_draws + age_yld_draws

        # Summarize all 213 series (totals + 50 causes x 3 + 20 ages x 3) identically to Rust
        for mat in (cause_yll_draws, cause_yld_draws, cause_daly_draws, age_yll_draws, age_yld_draws, age_daly_draws):
            _ = np.mean(mat, axis=1)
            _ = np.std(mat, axis=1, ddof=1)
            _ = np.quantile(mat, [0.025, 0.50, 0.975], axis=1, method="linear")

        yll_q = np.quantile(tot_yll_draws, [0.025, 0.50, 0.975], method="linear")
        yld_q = np.quantile(tot_yld_draws, [0.025, 0.50, 0.975], method="linear")
        daly_q = np.quantile(tot_daly_draws, [0.025, 0.50, 0.975], method="linear")
        yll_mean = float(np.mean(tot_yll_draws))
        yld_mean = float(np.mean(tot_yld_draws))
        daly_mean = float(np.mean(tot_daly_draws))
        daly_sd = float(np.std(tot_daly_draws, ddof=1))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stats = {
            "yll_mean": yll_mean,
            "yll_ui_lower_95": float(yll_q[0]),
            "yll_ui_upper_95": float(yll_q[2]),
            "yld_mean": yld_mean,
            "yld_ui_lower_95": float(yld_q[0]),
            "yld_ui_upper_95": float(yld_q[2]),
            "daly_mean": daly_mean,
            "daly_sd": daly_sd,
            "daly_ui_lower_95": float(daly_q[0]),
            "daly_ui_upper_95": float(daly_q[2]),
        }
        return stats, elapsed_ms

    timings = []
    mc_stats: dict[str, float] = {}
    for r_idx in range(runs):
        mc_stats, ms = _run_mc_once(20261000 + r_idx)
        timings.append(ms)

    return {
        "n_ages": n_ages,
        "n_causes": n_causes,
        "n_draws": n_draws,
        "deterministic": {
            "total_population": total_pop,
            "total_yll": total_yll,
            "total_yld": total_yld,
            "total_daly": total_daly,
            "total_crude_daly_rate_100k": 100000.0 * total_daly / total_pop,
            "by_cause": by_cause,
        },
        "monte_carlo": mc_stats,
        "runs_ms": timings,
        "median_ms": float(np.median(timings)),
    }


# ---------------------------------------------------------------------------
# 3. Independent Vectorized ALDVMM Mixture MLE (EM + SciPy BFGS + Sandwich SEs)
# ---------------------------------------------------------------------------

def _aldvmm_unpack(theta: np.ndarray, c: int, p: int, q: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    betas = theta[: c * p].reshape(c, p)
    log_sigmas = theta[c * p : c * p + c]
    deltas = theta[c * p + c :].reshape(c - 1, q) if c > 1 else np.zeros((0, q))
    return betas, log_sigmas, deltas


def _aldvmm_log_probs(w: np.ndarray, deltas: np.ndarray, c: int) -> tuple[np.ndarray, np.ndarray]:
    n = w.shape[0]
    if c == 1:
        return np.zeros((n, 1)), np.ones((n, 1))
    nu = np.zeros((n, c), dtype=np.float64)
    nu[:, : c - 1] = w @ deltas.T
    lse = logsumexp(nu, axis=1, keepdims=True)
    log_pi = nu - lse
    return log_pi, np.exp(log_pi)


def _aldvmm_ll_grad_and_scores(
    theta: np.ndarray,
    y: np.ndarray,
    x: np.ndarray,
    w: np.ndarray,
    idx_lo: np.ndarray,
    idx_in: np.ndarray,
    idx_hi: np.ndarray,
    c: int,
    psi1: float,
    psi2: float,
    need_scores: bool = False,
) -> tuple[float, np.ndarray, np.ndarray | None]:
    n, p = x.shape
    q = w.shape[1]
    k = c * p + c + (c - 1) * q
    betas, log_sigmas, deltas = _aldvmm_unpack(theta, c, p, q)

    if np.any(~np.isfinite(log_sigmas)) or np.any(log_sigmas < np.log(1e-4)) or np.any(log_sigmas > np.log(1e2)):
        return -np.inf, np.zeros(k), None

    sigmas = np.exp(log_sigmas)
    inv_sigmas = 1.0 / sigmas
    log_pi, pi = _aldvmm_log_probs(w, deltas, c)
    mu = x @ betas.T  # (N, C)

    log_f = np.empty((n, c), dtype=np.float64)
    d_mu = np.empty((n, c), dtype=np.float64)
    d_eta = np.empty((n, c), dtype=np.float64)

    if idx_lo.size:
        z1 = (psi1 - mu[idx_lo]) * inv_sigmas[None, :]
        lf, lam = log_cdf_and_imr_lower(z1)
        log_f[idx_lo] = lf
        d_mu[idx_lo] = -lam * inv_sigmas[None, :]
        d_eta[idx_lo] = -z1 * lam

    if idx_in.size:
        z = (y[idx_in, None] - mu[idx_in]) * inv_sigmas[None, :]
        log_f[idx_in] = -log_sigmas[None, :] - HALF_LN_2PI - 0.5 * z * z
        d_mu[idx_in] = z * inv_sigmas[None, :]
        d_eta[idx_in] = z * z - 1.0

    if idx_hi.size:
        z2 = (psi2 - mu[idx_hi]) * inv_sigmas[None, :]
        lf, lam = log_sf_and_imr_upper(z2)
        log_f[idx_hi] = lf
        d_mu[idx_hi] = lam * inv_sigmas[None, :]
        d_eta[idx_hi] = z2 * lam

    log_joint = log_pi + log_f
    ell_i = logsumexp(log_joint, axis=1, keepdims=True)
    ll = float(np.sum(ell_i))
    gamma = np.exp(log_joint - ell_i)

    g_mu = gamma * d_mu  # (N, C)
    g_eta = gamma * d_eta  # (N, C)

    if need_scores:
        scores = np.empty((n, k), dtype=np.float64)
        for comp in range(c):
            scores[:, comp * p : (comp + 1) * p] = g_mu[:, comp : comp + 1] * x
        scores[:, c * p : c * p + c] = g_eta
        if c > 1:
            for m in range(c - 1):
                off = c * p + c + m * q
                scores[:, off : off + q] = (gamma[:, m : m + 1] - pi[:, m : m + 1]) * w
        return ll, scores.sum(axis=0), scores

    grad = np.empty(k, dtype=np.float64)
    grad[: c * p] = (g_mu.T @ x).ravel()
    grad[c * p : c * p + c] = g_eta.sum(axis=0)
    if c > 1:
        diff = gamma[:, : c - 1] - pi[:, : c - 1]
        grad[c * p + c :] = (diff.T @ w).ravel()
    return ll, grad, None


def _aldvmm_init_theta(
    y: np.ndarray,
    x: np.ndarray,
    w: np.ndarray,
    c: int,
    restart_idx: int,
    seed: int = 20260505,
) -> np.ndarray:
    n, p = x.shape
    q = w.shape[1]
    beta_ols, *_ = np.linalg.lstsq(x, y, rcond=None)
    s_ols = float(np.clip(np.sqrt(np.mean((y - x @ beta_ols) ** 2)), 0.05, 0.5))
    order = np.argsort(y)

    betas = np.zeros((c, p), dtype=np.float64)
    log_sigmas = np.zeros(c, dtype=np.float64)
    deltas = np.zeros((max(c - 1, 0), q), dtype=np.float64)

    if restart_idx == 0:
        for comp in range(c):
            lo = (comp * n) // c
            hi = min(n, max(lo + 1, ((comp + 1) * n) // c))
            sub = order[lo:hi]
            if sub.size >= p + 5:
                xtx = x[sub].T @ x[sub] + 1e-3 * np.eye(p)
                xty = x[sub].T @ y[sub]
                b_c = np.linalg.solve(xtx, xty)
            else:
                b_c = beta_ols.copy()
                b_c[0] += float(np.mean(y[sub]) - np.mean(y))
            sig = float(np.clip(max(0.4 * s_ols, np.std(y[sub] - x[sub] @ b_c)), 0.03, 1.0))
            betas[comp] = b_c
            log_sigmas[comp] = np.log(sig)
    else:
        rng = np.random.default_rng(seed + 1009 * restart_idx)
        span = max(0.2, float(y.max() - y.min()))
        g_mean = float(y.mean())
        for comp in range(c):
            frac = (comp + 0.5) / c
            loc = float(y.min()) + frac * span + 0.1 * span * rng.standard_normal()
            b_c = beta_ols.copy()
            b_c[0] += loc - g_mean
            if p > 1:
                b_c[1:] = b_c[1:] * (1.0 + 0.25 * rng.standard_normal(p - 1)) + 0.05 * s_ols * rng.standard_normal(p - 1)
            sig = float(np.clip((0.35 + 0.85 * rng.random()) * s_ols, 0.03, 1.0))
            betas[comp] = b_c
            log_sigmas[comp] = np.log(sig)
        deltas[:] = 0.15 * rng.standard_normal(deltas.shape)

    return np.concatenate([betas.ravel(), log_sigmas, deltas.ravel()])


def _aldvmm_em_warm_start(
    y: np.ndarray,
    x: np.ndarray,
    w: np.ndarray,
    theta_init: np.ndarray,
    idx_lo: np.ndarray,
    idx_in: np.ndarray,
    idx_hi: np.ndarray,
    c: int,
    psi1: float,
    psi2: float,
    max_iter: int = 150,
    tol: float = 1e-7,
) -> tuple[np.ndarray, int]:
    n, p = x.shape
    q = w.shape[1]
    betas, log_sigmas, deltas = _aldvmm_unpack(theta_init.copy(), c, p, q)
    prev_ll = -np.inf
    y_tilde = np.empty((n, c), dtype=np.float64)
    v_tilde = np.empty((n, c), dtype=np.float64)
    log_f = np.empty((n, c), dtype=np.float64)
    iters = 0

    for it in range(max_iter):
        iters = it + 1
        log_sigmas = np.clip(log_sigmas, np.log(1e-4), np.log(1e2))
        sigmas = np.exp(log_sigmas)
        inv_sigmas = 1.0 / sigmas
        log_pi, pi = _aldvmm_log_probs(w, deltas, c)
        mu = x @ betas.T

        if idx_lo.size:
            z1 = (psi1 - mu[idx_lo]) * inv_sigmas[None, :]
            lf, lam = log_cdf_and_imr_lower(z1)
            log_f[idx_lo] = lf
            y_tilde[idx_lo] = mu[idx_lo] - sigmas[None, :] * lam
            inv_z1_sq = np.where(z1 < -20.0, 1.0 / (z1 * z1), 0.0)
            vf = np.where(
                z1 < -20.0,
                np.maximum(0.0, inv_z1_sq * (1.0 - 6.0 * inv_z1_sq)),
                np.maximum(0.0, 1.0 - lam * (z1 + lam)),
            )
            v_tilde[idx_lo] = (sigmas[None, :] ** 2) * vf

        if idx_in.size:
            z = (y[idx_in, None] - mu[idx_in]) * inv_sigmas[None, :]
            log_f[idx_in] = -log_sigmas[None, :] - HALF_LN_2PI - 0.5 * z * z
            y_tilde[idx_in] = y[idx_in, None]
            v_tilde[idx_in] = 0.0

        if idx_hi.size:
            z2 = (psi2 - mu[idx_hi]) * inv_sigmas[None, :]
            lf, lam = log_sf_and_imr_upper(z2)
            log_f[idx_hi] = lf
            y_tilde[idx_hi] = mu[idx_hi] + sigmas[None, :] * lam
            inv_z2_sq = np.where(z2 > 20.0, 1.0 / (z2 * z2), 0.0)
            vf = np.where(
                z2 > 20.0,
                np.maximum(0.0, inv_z2_sq * (1.0 - 6.0 * inv_z2_sq)),
                np.maximum(0.0, 1.0 + lam * (z2 - lam)),
            )
            v_tilde[idx_hi] = (sigmas[None, :] ** 2) * vf

        log_joint = log_pi + log_f
        ell_i = logsumexp(log_joint, axis=1, keepdims=True)
        curr_ll = float(np.sum(ell_i))
        gamma = np.exp(log_joint - ell_i)

        if it >= 5 and np.isfinite(prev_ll) and abs(curr_ll - prev_ll) / (1.0 + abs(prev_ll)) < tol:
            break
        prev_ll = curr_ll

        n_eff = gamma.sum(axis=0)
        for comp in range(c):
            if n_eff[comp] < max(p + 1.0, 1e-6 * n):
                continue
            g = gamma[:, comp]
            wx = x * g[:, None]
            xtx = wx.T @ x + 1e-6 * np.eye(p)
            xty = wx.T @ y_tilde[:, comp]
            b_new = np.linalg.solve(xtx, xty)
            betas[comp] = b_new
            resid = y_tilde[:, comp] - x @ b_new
            var_new = float(np.sum(g * (resid * resid + v_tilde[:, comp])) / n_eff[comp])
            log_sigmas[comp] = np.log(np.clip(np.sqrt(max(0.0, var_new)), 1e-4, 1e2))

        if c > 1:
            d_len = (c - 1) * q
            for _ in range(2):
                _, pi = _aldvmm_log_probs(w, deltas, c)
                g_d = ((gamma[:, : c - 1] - pi[:, : c - 1]).T @ w).ravel()
                if np.max(np.abs(g_d)) < 1e-10:
                    break
                h_d = np.zeros((d_len, d_len), dtype=np.float64)
                for m in range(c - 1):
                    for r in range(m, c - 1):
                        wt = pi[:, m] * (1.0 - pi[:, m]) if m == r else -pi[:, m] * pi[:, r]
                        blk = (w * wt[:, None]).T @ w
                        h_d[m * q : (m + 1) * q, r * q : (r + 1) * q] = blk
                        if r > m:
                            h_d[r * q : (r + 1) * q, m * q : (m + 1) * q] = blk.T
                h_d += 1e-6 * np.eye(d_len)
                step = np.linalg.solve(h_d, g_d).reshape(c - 1, q)
                deltas = np.clip(deltas + step, -30.0, 30.0)

    return np.concatenate([betas.ravel(), log_sigmas, deltas.ravel()]), iters


def _aldvmm_canonicalize(theta: np.ndarray, x: np.ndarray, c: int) -> np.ndarray:
    if c <= 1:
        return theta
    p = x.shape[1]
    q = (theta.size - c * p - c) // (c - 1)
    betas, log_sigmas, deltas = _aldvmm_unpack(theta, c, p, q)
    x_bar = x.mean(axis=0)
    mean_mu = betas @ x_bar
    perm = np.argsort(mean_mu, kind="stable")
    betas_new = betas[perm]
    ls_new = log_sigmas[perm]
    full_deltas = np.vstack([deltas, np.zeros((1, q), dtype=np.float64)])
    ref = full_deltas[perm[-1]]
    deltas_new = full_deltas[perm[:-1]] - ref[None, :]
    return np.concatenate([betas_new.ravel(), ls_new, deltas_new.ravel()])


def _aldvmm_expected_utility(
    theta: np.ndarray,
    x: np.ndarray,
    w: np.ndarray,
    c: int,
    psi1: float,
    psi2: float,
    ymax: float = 1.0,
) -> np.ndarray:
    p = x.shape[1]
    q = w.shape[1]
    betas, log_sigmas, deltas = _aldvmm_unpack(theta, c, p, q)
    sigmas = np.exp(log_sigmas)
    _, pi = _aldvmm_log_probs(w, deltas, c)
    mu = x @ betas.T
    z1 = (psi1 - mu) / sigmas[None, :]
    z2 = (psi2 - mu) / sigmas[None, :]
    cdf1 = ndtr(z1)
    pdf1 = norm_pdf(z1)
    cdf2 = ndtr(z2)
    sf2 = ndtr(-z2)
    pdf2 = norm_pdf(z2)
    e_c = psi1 * cdf1 + ymax * sf2 + mu * np.maximum(0.0, cdf2 - cdf1) + sigmas[None, :] * (pdf1 - pdf2)
    return np.sum(pi * e_c, axis=1)


def fit_aldvmm_python(
    y: np.ndarray,
    x: np.ndarray,
    w: np.ndarray,
    c: int = 3,
    psi1: float = -0.573,
    psi2: float = 0.943,
    ymax: float = 1.0,
    n_restarts: int = 5,
) -> dict[str, Any]:
    tol_bd = 1e-10
    has_gap = abs(ymax - psi2) > tol_bd
    if has_gap and np.any((y > psi2 + tol_bd) & (y < ymax - tol_bd)):
        raise ValueError(f"Observation strictly inside structural gap ({psi2}, {ymax})")
    idx_lo = np.flatnonzero(y <= psi1 + tol_bd)
    idx_hi = np.flatnonzero(y >= (ymax - tol_bd if has_gap else psi2 - tol_bd))
    idx_in = np.flatnonzero(
        (y > psi1 + tol_bd) & (y <= psi2 + tol_bd if has_gap else y < psi2 - tol_bd)
    )

    n, p = x.shape
    q = w.shape[1]
    k = c * p + c + (c - 1) * q

    def obj_and_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        ll, grad, _ = _aldvmm_ll_grad_and_scores(th, y, x, w, idx_lo, idx_in, idx_hi, c, psi1, psi2, need_scores=False)
        if not np.isfinite(ll) or not np.all(np.isfinite(grad)):
            return 1e30, np.zeros_like(th)
        return -ll, -grad

    best_ll = -np.inf
    best_theta = None
    best_em = 0
    best_bfgs = 0
    best_conv = False

    for r_idx in range(n_restarts):
        th0 = _aldvmm_init_theta(y, x, w, c, r_idx)
        th_em, em_it = _aldvmm_em_warm_start(y, x, w, th0, idx_lo, idx_in, idx_hi, c, psi1, psi2)
        res = minimize(
            obj_and_grad,
            th_em,
            method="BFGS",
            jac=True,
            options={"gtol": 1e-8, "maxiter": 500},
        )
        ll_r = -float(res.fun)
        if np.isfinite(ll_r) and ll_r > best_ll + 1e-12:
            best_ll = ll_r
            best_theta = res.x.copy()
            best_em = em_it
            best_bfgs = int(res.nit)
            best_conv = bool(res.success)

    assert best_theta is not None
    theta_hat = _aldvmm_canonicalize(best_theta, x, c)
    ll, grad, scores = _aldvmm_ll_grad_and_scores(
        theta_hat, y, x, w, idx_lo, idx_in, idx_hi, c, psi1, psi2, need_scores=True
    )
    assert scores is not None

    # Central finite difference of exact analytical gradient for observed information H
    eps_cbrt = np.finfo(np.float64).eps ** (1.0 / 3.0)
    h_raw = np.empty((k, k), dtype=np.float64)
    for j in range(k):
        hj = eps_cbrt * max(1.0, abs(theta_hat[j]))
        th_p = theta_hat.copy()
        th_m = theta_hat.copy()
        th_p[j] += hj
        th_m[j] -= hj
        _, gp, _ = _aldvmm_ll_grad_and_scores(th_p, y, x, w, idx_lo, idx_in, idx_hi, c, psi1, psi2)
        _, gm, _ = _aldvmm_ll_grad_and_scores(th_m, y, x, w, idx_lo, idx_in, idx_hi, c, psi1, psi2)
        h_raw[:, j] = -(gp - gm) / (2.0 * hj)
    h_obs = 0.5 * (h_raw + h_raw.T)
    j_meat = scores.T @ scores

    vcov_hess = np.linalg.inv(h_obs)
    vcov_sw = vcov_hess @ j_meat @ vcov_hess
    vcov_sw_dof = (n / (n - k)) * vcov_sw

    se_hess = np.sqrt(np.maximum(0.0, np.diag(vcov_hess)))
    se_sw = np.sqrt(np.maximum(0.0, np.diag(vcov_sw)))
    se_sw_dof = np.sqrt(np.maximum(0.0, np.diag(vcov_sw_dof)))

    fitted = _aldvmm_expected_utility(theta_hat, x, w, c, psi1, psi2, ymax)
    aic = -2.0 * ll + 2.0 * k
    bic = -2.0 * ll + k * np.log(n)

    betas, log_sigmas, deltas = _aldvmm_unpack(theta_hat, c, p, q)
    return {
        "n_obs": int(n),
        "n_components": int(c),
        "n_params": int(k),
        "converged": best_conv,
        "em_iterations": best_em,
        "bfgs_iterations": best_bfgs,
        "grad_inf_norm": float(np.max(np.abs(grad))),
        "log_likelihood": float(ll),
        "aic": float(aic),
        "bic": float(bic),
        "theta": theta_hat.tolist(),
        "betas": betas.tolist(),
        "log_sigmas": log_sigmas.tolist(),
        "sigmas": np.exp(log_sigmas).tolist(),
        "deltas": deltas.tolist(),
        "std_errors_hessian": se_hess.tolist(),
        "std_errors_sandwich": se_sw.tolist(),
        "std_errors_sandwich_dof": se_sw_dof.tolist(),
        "fitted_mean": float(np.mean(fitted)),
        "fitted_first_10": fitted[:10].tolist(),
    }


def load_aldvmm_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    y = df["y"].to_numpy(dtype=np.float64)
    x_cols = [col for col in df.columns if col.startswith("x") and len(col) > 1 and col[1].isdigit()]
    w_cols = [col for col in df.columns if col.startswith("w") and len(col) > 1 and col[1].isdigit()]
    n = len(y)
    x = np.column_stack([np.ones(n, dtype=np.float64), df[x_cols].to_numpy(dtype=np.float64)])
    w = np.column_stack([np.ones(n, dtype=np.float64), df[w_cols].to_numpy(dtype=np.float64)])
    return y, x, w


def run_aldvmm_benchmark(path: Path, runs: int = 1, n_restarts: int = 5) -> dict[str, Any]:
    t_io = time.perf_counter()
    y, x, w = load_aldvmm_csv(path)
    io_ms = (time.perf_counter() - t_io) * 1000.0

    timings: list[float] = []
    fit: dict[str, Any] = {}
    for _ in range(runs):
        t0 = time.perf_counter()
        fit = fit_aldvmm_python(y, x, w, n_restarts=n_restarts)
        timings.append((time.perf_counter() - t0) * 1000.0)

    median_ms = float(np.median(timings))
    return {
        "input": str(path),
        "runs": runs,
        "io_ms": io_ms,
        "runs_ms": timings,
        "median_ms": median_ms,
        "cold_ms": io_ms + timings[0],
        "fit": fit,
    }


# ---------------------------------------------------------------------------
# 4. EQ-5D batch + Real empirical CDC USALEEP & PLACES/ACS benchmarks
# ---------------------------------------------------------------------------

def run_eq5d_batch_benchmark(path: Path, runs: int = 3) -> dict[str, Any]:
    df = pd.read_csv(path)
    levels = df[["mo", "sc", "ua", "pd", "ad"]].to_numpy(dtype=np.int64)
    timings = []
    summaries: dict[str, Any] = {}
    for _ in range(runs):
        t0 = time.perf_counter()
        summaries = {
            cc: summarize_eq5d(score_eq5d5l(levels, cc))
            for cc in ("US", "UK", "DE")
        }
        timings.append((time.perf_counter() - t0) * 1000.0)
    return {
        "input": str(path),
        "runs_ms": timings,
        "median_ms": float(np.median(timings)),
        "summaries": summaries,
    }


def run_real_usaleep_benchmark(path: Path, n_draws: int = 10_000, runs: int = 3) -> dict[str, Any]:
    t_io = time.perf_counter()
    df = pd.read_csv(path, dtype={"tract_fips_10": str, "state_fips": str, "county_fips_10": str})
    e0 = df["le_birth_yr"].to_numpy(dtype=np.float64)
    se = df["se_le_birth_yr"].to_numpy(dtype=np.float64)
    n_states = int(df["state_fips"].nunique())
    io_ms = (time.perf_counter() - t_io) * 1000.0
    ref_e0 = float(GBD_2010_EX[0])

    timings = []
    det: dict[str, Any] = {}
    mc: dict[str, Any] = {}
    for r_idx in range(runs):
        t0 = time.perf_counter()
        det = {
            "n_tracts": int(e0.size),
            "n_states": n_states,
            "e0_mean": float(np.mean(e0)),
            "e0_sd": float(np.std(e0, ddof=1)),
            "e0_min": float(np.min(e0)),
            "e0_q25": float(np.quantile(e0, 0.25, method="linear")),
            "e0_median": float(np.quantile(e0, 0.50, method="linear")),
            "e0_q75": float(np.quantile(e0, 0.75, method="linear")),
            "e0_max": float(np.max(e0)),
            "se_mean": float(np.mean(se)),
            "gbd2010_yll_gap_mean": float(np.mean(np.maximum(0.0, ref_e0 - e0))),
        }
        rng = np.random.default_rng(20261000 + r_idx)
        chunk = 250
        mc_e0 = np.empty(n_draws, dtype=np.float64)
        mc_gap = np.empty(n_draws, dtype=np.float64)
        for st in range(0, n_draws, chunk):
            en = min(st + chunk, n_draws)
            bsz = en - st
            draws = np.maximum(0.0, e0[None, :] + se[None, :] * rng.standard_normal((bsz, e0.size)))
            mc_e0[st:en] = np.mean(draws, axis=1)
            mc_gap[st:en] = np.mean(np.maximum(0.0, ref_e0 - draws), axis=1)
        mc = {
            "mc_draws": n_draws,
            "mc_e0_mean": float(np.mean(mc_e0)),
            "mc_e0_ui_lower_95": float(np.quantile(mc_e0, 0.025, method="linear")),
            "mc_e0_ui_upper_95": float(np.quantile(mc_e0, 0.975, method="linear")),
            "mc_gap_mean": float(np.mean(mc_gap)),
            "mc_gap_ui_lower_95": float(np.quantile(mc_gap, 0.025, method="linear")),
            "mc_gap_ui_upper_95": float(np.quantile(mc_gap, 0.975, method="linear")),
        }
        timings.append((time.perf_counter() - t0) * 1000.0)

    return {
        "input": str(path),
        "io_ms": io_ms,
        "runs_ms": timings,
        "median_ms": float(np.median(timings)),
        "deterministic": det,
        "monte_carlo": mc,
    }


def run_real_places_benchmark(path: Path, n_draws: int = 10_000, runs: int = 3) -> dict[str, Any]:
    t_io = time.perf_counter()
    df = pd.read_csv(path, dtype={"county_fips": str, "tract_fips": str})
    df = df.dropna(subset=["data_value", "moe", "total_population"]).copy()
    io_ms = (time.perf_counter() - t_io) * 1000.0

    # Mirror crates/qaly-cli execute_workload(Places) identically inside the timed loop:
    # population-weighted measure aggregation + deterministic YLD + 10,000-draw MC with
    # per-measure comorbidity attribution and per-measure + total UIs.
    pops_raw = df["total_population"].to_numpy(dtype=np.float64)
    val_raw = df["data_value"].to_numpy(dtype=np.float64)
    moe_raw = df["moe"].to_numpy(dtype=np.float64)
    measures_raw = df["measure_id"].to_numpy()

    timings = []
    mc: dict[str, Any] = {}
    mean_pop = 0.0
    tot_yld = 0.0
    n_m = 0
    for r_idx in range(runs):
        t0 = time.perf_counter()
        pops = np.maximum(pops_raw, 1.0)
        prev = np.clip(val_raw / 100.0, 0.0, 1.0)
        se = np.maximum(moe_raw / 100.0 / 1.6448536269514722, 0.0)
        uniq_m, inv_idx = np.unique(measures_raw, return_inverse=True)
        n_m = len(uniq_m)
        pop_sum = np.bincount(inv_idx, weights=pops, minlength=n_m)
        wp_sum = np.bincount(inv_idx, weights=pops * prev, minlength=n_m)
        wv_sum = np.bincount(inv_idx, weights=pops * pops * se * se, minlength=n_m)

        mean_pop = float(np.mean(pop_sum))
        p_vec = np.clip(wp_sum / pop_sum, 0.0, 1.0)
        se_vec = np.clip(np.sqrt(wv_sum) / pop_sum, 0.0, 0.25)
        dw_vec = 0.05 + 0.005 * (np.arange(n_m) % 8)
        dw_se_vec = 0.10 * dw_vec

        raw_w = p_vec * dw_vec
        dw_comb = -np.expm1(np.sum(np.log1p(-np.clip(raw_w, 0.0, 1.0 - 1e-15))))
        tot_yld = float(mean_pop * dw_comb)

        p_act = (p_vec > 0.0) & (p_vec < 1.0) & (se_vec > 0.0)
        p_v = np.minimum(se_vec ** 2, 0.99 * p_vec * (1.0 - p_vec))
        p_nu = np.where(p_act, p_vec * (1.0 - p_vec) / np.where(p_act, p_v, 1.0) - 1.0, 2.0)
        p_a = np.where(p_act, p_vec * p_nu, 1.0)
        p_b = np.where(p_act, (1.0 - p_vec) * p_nu, 1.0)

        dw_act = (dw_vec > 0.0) & (dw_vec < 1.0) & (dw_se_vec > 0.0)
        dw_v = np.minimum(dw_se_vec ** 2, 0.99 * dw_vec * (1.0 - dw_vec))
        dw_nu = np.where(dw_act, dw_vec * (1.0 - dw_vec) / np.where(dw_act, dw_v, 1.0) - 1.0, 2.0)
        dw_a = np.where(dw_act, dw_vec * dw_nu, 1.0)
        dw_b = np.where(dw_act, (1.0 - dw_vec) * dw_nu, 1.0)

        rng = np.random.default_rng(20261000 + r_idx)
        p_r = np.where(p_act[None, :], rng.beta(p_a[None, :], p_b[None, :], size=(n_draws, n_m)), p_vec[None, :])
        dw_r = np.where(dw_act[None, :], rng.beta(dw_a[None, :], dw_b[None, :], size=(n_draws, n_m)), dw_vec[None, :])
        rw = p_r * dw_r
        s_raw_r = np.sum(rw, axis=1, keepdims=True)
        dw_comb_r = -np.expm1(np.sum(np.log1p(-np.clip(rw, 0.0, 1.0 - 1e-15)), axis=1, keepdims=True))
        kappa_r = np.where(s_raw_r > 0.0, np.clip(dw_comb_r / np.where(s_raw_r > 0.0, s_raw_r, 1.0), 0.0, 1.0), 1.0)
        yld_by_m = mean_pop * rw * kappa_r  # (n_draws, n_m)
        yld_r = np.sum(yld_by_m, axis=1)

        # Summarize per-measure and total UIs identically to Rust
        _ = np.mean(yld_by_m, axis=0)
        _ = np.std(yld_by_m, axis=0, ddof=1)
        _ = np.quantile(yld_by_m, [0.025, 0.50, 0.975], axis=0, method="linear")
        q_tot = np.quantile(yld_r, [0.025, 0.50, 0.975], method="linear")
        mc = {
            "n_draws": n_draws,
            "total_yld_mean": float(np.mean(yld_r)),
            "total_yld_ui_lower_95": float(q_tot[0]),
            "total_yld_ui_upper_95": float(q_tot[2]),
        }
        timings.append((time.perf_counter() - t0) * 1000.0)

    return {
        "input": str(path),
        "n_records": len(df),
        "n_measures": n_m,
        "io_ms": io_ms,
        "runs_ms": timings,
        "median_ms": float(np.median(timings)),
        "deterministic": {
            "total_population": mean_pop,
            "total_yld": tot_yld,
            "total_daly": tot_yld,
        },
        "monte_carlo": mc,
    }


def main() -> None:
    results: dict[str, Any] = {
        "engine": "python_numpy_scipy",
        "python_version": sys.version.split()[0],
        "reference_checks": compute_reference_checks(),
        "parity_aldvmm": run_aldvmm_benchmark(DATA_DIR / "parity.csv", runs=1, n_restarts=5),
        "scale_aldvmm": run_aldvmm_benchmark(DATA_DIR / "scale.csv", runs=3, n_restarts=5),
    }

    eq5d_path = DATA_DIR / "eq5d_states.csv"
    if eq5d_path.is_file():
        results["eq5d_3125"] = run_eq5d_batch_benchmark(eq5d_path, runs=3)

    daly_path = DATA_DIR / "daly_20x50.csv"
    if daly_path.is_file():
        results["daly_20x50"] = run_daly_benchmark(daly_path, n_draws=10_000, runs=3)

    usaleep_path = REAL_DATA_DIR / "cdc_usaleep_real.csv"
    if usaleep_path.is_file():
        results["real_usaleep"] = run_real_usaleep_benchmark(usaleep_path, n_draws=10_000, runs=3)

    places_path = REAL_DATA_DIR / "cdc_places_acs_real.csv"
    if places_path.is_file():
        results["real_places"] = run_real_places_benchmark(places_path, n_draws=10_000, runs=3)

    results["peak_rss_mb"] = peak_rss_mb()
    results["scale_ms_median"] = float(results["scale_aldvmm"]["median_ms"])
    results["scale_n"] = int(results["scale_aldvmm"]["fit"]["n_obs"])

    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    summary = {
        "output": str(OUT_PATH),
        "peak_rss_mb": results["peak_rss_mb"],
        "parity_aldvmm_ms": results["parity_aldvmm"]["median_ms"],
        "parity_aldvmm_ll": results["parity_aldvmm"]["fit"]["log_likelihood"],
        "scale_ms_median": results["scale_ms_median"],
        "scale_aldvmm_median_ms": results["scale_aldvmm"]["median_ms"],
        "scale_aldvmm_ll": results["scale_aldvmm"]["fit"]["log_likelihood"],
        "daly_20x50_mc_median_ms": results.get("daly_20x50", {}).get("median_ms"),
        "real_usaleep_mc_median_ms": results.get("real_usaleep", {}).get("median_ms"),
        "real_places_mc_median_ms": results.get("real_places", {}).get("median_ms"),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
