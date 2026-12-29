#!/usr/bin/env python3
"""Deterministic data generator for qaly-rs Stage 4 benchmarks and parity verification.

Generates (fixed seed = 42) into benchmarks/data/:
  1. parity.csv      - N = 2,000 EQ-5D-5L 3-component ALDVMM dataset (p=4, q=3, K=21)
                       using US Pickard et al. (2019) bounds [-0.573, 0.943] and gap mass at 1.0.
  2. scale.csv       - N = 25,000 EQ-5D-5L 3-component ALDVMM dataset (same DGP).
  3. daly_20x50.csv  - 20 GBD/USALEEP age groups x 50 causes (1,000 rows) calibrated
                       against real CDC USALEEP & CDC PLACES empirical distributions when
                       $REAL_DATA_DIR is available.
  4. eq5d_states.csv - All 3,125 canonical EQ-5D-5L health states (11111..55555).

All CSV schemas match crates/qaly-cli/src/main.rs auto-detection 100%.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np

SEED = 42
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "benchmarks" / "data"

# US Pickard et al. (2019) EQ-5D-5L structural bounds
US_LOWER_LIMIT = -0.573
US_UPPER_GAP = 0.943
FULL_HEALTH = 1.0

# Well-identified 3-component ALDVMM DGP (p = 4 with intercept, q = 3 with intercept, K = 21)
TRUE_BETAS = np.array(
    [
        [-0.20, -0.18, -0.12, 0.08],  # Severe / disabled latent class
        [0.45, -0.10, -0.07, 0.05],   # Moderate chronic latent class
        [0.90, -0.05, -0.03, 0.02],   # Healthy / near-full-health latent class
    ],
    dtype=np.float64,
)
TRUE_SIGMAS = np.array([0.22, 0.14, 0.08], dtype=np.float64)
# Multinomial logit mixing coefficients for components 0 and 1 (component 2 is reference = 0)
TRUE_DELTAS = np.array(
    [
        [-0.85, 0.55, -0.35],
        [-0.10, 0.25, -0.15],
    ],
    dtype=np.float64,
)


def _simulate_aldvmm(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    """Simulate n observations from the 3-component ALDVMM DGP."""
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.binomial(1, 0.45, size=n).astype(np.float64)
    w1 = rng.standard_normal(n)
    w2 = rng.binomial(1, 0.50, size=n).astype(np.float64)

    x_mat = np.column_stack([np.ones(n), x1, x2, x3])
    w_mat = np.column_stack([np.ones(n), w1, w2])

    # Multinomial logit class probabilities
    nu = np.zeros((n, 3), dtype=np.float64)
    nu[:, :2] = w_mat @ TRUE_DELTAS.T
    nu_max = nu.max(axis=1, keepdims=True)
    exp_nu = np.exp(nu - nu_max)
    probs = exp_nu / exp_nu.sum(axis=1, keepdims=True)

    u = rng.random(n)
    cdf = np.cumsum(probs, axis=1)
    comp = (u[:, None] > cdf).sum(axis=1).clip(0, 2)

    mu_all = x_mat @ TRUE_BETAS.T
    mu = mu_all[np.arange(n), comp]
    sigma = TRUE_SIGMAS[comp]
    y_star = mu + sigma * rng.standard_normal(n)

    # Censoring + structural gap mapping onto {-0.573} U (-0.573, 0.943) U {1.0}
    y = np.where(
        y_star <= US_LOWER_LIMIT,
        US_LOWER_LIMIT,
        np.where(y_star >= US_UPPER_GAP, FULL_HEALTH, y_star),
    )

    return {
        "y": y,
        "x1": x1,
        "x2": x2,
        "x3": x3,
        "w1": w1,
        "w2": w2,
        "comp": comp,
    }


def _write_aldvmm_csv(path: Path, data: dict[str, np.ndarray]) -> dict[str, float | int]:
    n = int(data["y"].shape[0])
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["y", "x1", "x2", "x3", "w1", "w2"])
        for i in range(n):
            writer.writerow(
                [
                    f"{data['y'][i]:.12f}",
                    f"{data['x1'][i]:.12f}",
                    f"{data['x2'][i]:.12f}",
                    f"{data['x3'][i]:.1f}",
                    f"{data['w1'][i]:.12f}",
                    f"{data['w2'][i]:.1f}",
                ]
            )
    y = data["y"]
    comp = data["comp"]
    return {
        "rows": n,
        "bytes": path.stat().st_size,
        "n_lower": int(np.sum(y <= US_LOWER_LIMIT + 1e-12)),
        "n_interior": int(np.sum((y > US_LOWER_LIMIT + 1e-12) & (y < US_UPPER_GAP - 1e-12))),
        "n_full_health": int(np.sum(y >= FULL_HEALTH - 1e-12)),
        "mean_y": float(y.mean()),
        "class_shares": [float(np.mean(comp == c)) for c in range(3)],
    }


def _standard_20_age_groups() -> list[tuple[int, str, float, float | None, float]]:
    groups: list[tuple[int, str, float, float | None, float]] = [
        (0, "<1", 0.0, 1.0, 0.10),
        (1, "1-4", 1.0, 4.0, 1.50),
    ]
    for k in range(17):
        start = (k + 1) * 5
        groups.append((k + 2, f"{start}-{start + 4}", float(start), 5.0, 2.50))
    groups.append((19, "90+", 90.0, None, 4.50))
    return groups


def _generate_daly_csv(rng: np.random.Generator, path: Path) -> dict[str, object]:
    """Generate 20-age-group x 50-cause GBD DALY table calibrated to real CDC data."""
    real_dir = Path(os.environ.get("REAL_DATA_DIR", "/tmp/rust-econ-fleet/real_data"))
    usaleep_path = real_dir / "cdc_usaleep_real.csv"
    places_path = real_dir / "cdc_places_acs_real.csv"

    # Baseline US-like mortality schedule matching crates/qaly-cli demo reference table
    base_mort_rates = np.array(
        [
            0.00560, 0.00024, 0.00012, 0.00015, 0.00051,
            0.00095, 0.00120, 0.00145, 0.00175, 0.00220,
            0.00310, 0.00480, 0.00740, 0.01120, 0.01680,
            0.02650, 0.04350, 0.07400, 0.13000, 0.24500,
        ],
        dtype=np.float64,
    )
    base_pops = np.array(
        [
            38_000.0, 155_000.0, 200_000.0, 205_000.0, 210_000.0,
            215_000.0, 220_000.0, 215_000.0, 205_000.0, 200_000.0,
            205_000.0, 210_000.0, 205_000.0, 185_000.0, 155_000.0,
            120_000.0, 85_000.0, 55_000.0, 28_000.0, 14_000.0,
        ],
        dtype=np.float64,
    )

    calibrated_from: list[str] = []
    mort_scale = 1.0
    prev_scale = 1.0
    prev_se_ratio = 0.10

    if usaleep_path.is_file():
        vals = []
        with usaleep_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    vals.append(float(row["le_birth_yr"]))
                except (KeyError, ValueError):
                    pass
        if vals:
            e0_emp = float(np.mean(vals))
            # Mild proportional scaling reflecting empirical USALEEP e0 ~ 78.78 yr
            mort_scale = float(np.clip(78.8 / e0_emp, 0.85, 1.15))
            calibrated_from.append(f"cdc_usaleep_real.csv (n={len(vals)}, mean_e0={e0_emp:.3f})")

    if places_path.is_file():
        p_vals = []
        se_vals = []
        with places_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                dv = row.get("data_value", "").strip()
                moe = row.get("moe", "").strip()
                if dv and moe:
                    p = float(dv) / 100.0
                    se = float(moe) / 100.0 / 1.6448536269514722
                    if p > 0.005:
                        p_vals.append(p)
                        se_vals.append(se / p)
        if p_vals:
            med_p = float(np.median(p_vals))
            prev_scale = float(np.clip(med_p / 0.12, 0.5, 1.5))
            prev_se_ratio = float(np.clip(np.median(se_vals), 0.05, 0.25))
            calibrated_from.append(
                f"cdc_places_acs_real.csv (n={len(p_vals)}, med_prev={med_p:.4f}, med_rel_se={prev_se_ratio:.4f})"
            )

    age_groups = _standard_20_age_groups()
    n_causes = 50

    # Cause-specific disability weights shared across age groups (matches GBD convention)
    cause_dws = np.clip(0.03 + 0.008 * (np.arange(n_causes) % 15) + rng.uniform(-0.005, 0.005, n_causes), 0.015, 0.35)
    cause_dw_ses = 0.12 * cause_dws
    cause_death_mult = np.exp(rng.normal(0.0, 0.35, n_causes))
    cause_death_mult /= cause_death_mult.mean()
    cause_prev_mult = np.exp(rng.normal(0.0, 0.45, n_causes))
    cause_prev_mult /= cause_prev_mult.mean()

    headers = [
        "cause_id",
        "cause_name",
        "age_index",
        "age_label",
        "age_start",
        "width",
        "default_ax",
        "population",
        "deaths",
        "deaths_se",
        "prevalence",
        "prevalence_se",
        "disability_weight",
        "disability_weight_se",
        "remaining_le_se",
    ]
    rows_written = 0
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(headers)
        for age_idx, age_label, age_start, width, default_ax in age_groups:
            pop = base_pops[age_idx]
            total_deaths_age = pop * base_mort_rates[age_idx] * mort_scale
            for c in range(n_causes):
                deaths = (total_deaths_age / n_causes) * cause_death_mult[c]
                deaths_se = 0.08 * deaths
                base_prev = (0.002 + 0.0005 * age_idx + 0.0003 * c) * prev_scale
                prev = float(np.clip(base_prev * cause_prev_mult[c], 0.0005, 0.25))
                prev_se = float(min(prev_se_ratio * prev, 0.40 * np.sqrt(prev * (1.0 - prev))))
                dw = float(cause_dws[c])
                dw_se = float(cause_dw_ses[c])
                width_str = "" if width is None else f"{width:.1f}"
                writer.writerow(
                    [
                        c,
                        f"Cause_{c:02d}",
                        age_idx,
                        age_label,
                        f"{age_start:.1f}",
                        width_str,
                        f"{default_ax:.2f}",
                        f"{pop:.1f}",
                        f"{deaths:.8f}",
                        f"{deaths_se:.8f}",
                        f"{prev:.10f}",
                        f"{prev_se:.10f}",
                        f"{dw:.10f}",
                        f"{dw_se:.10f}",
                        "0.0",
                    ]
                )
                rows_written += 1

    return {
        "rows": rows_written,
        "bytes": path.stat().st_size,
        "n_ages": len(age_groups),
        "n_causes": n_causes,
        "calibrated_from": calibrated_from,
    }


def _generate_eq5d_states_csv(path: Path) -> dict[str, int]:
    """Generate all 3,125 canonical EQ-5D-5L health states (11111..55555)."""
    rows = 0
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["state", "mo", "sc", "ua", "pd", "ad"])
        for mo in range(1, 6):
            for sc in range(1, 6):
                for ua in range(1, 6):
                    for pd_lvl in range(1, 6):
                        for ad in range(1, 6):
                            code = mo * 10000 + sc * 1000 + ua * 100 + pd_lvl * 10 + ad
                            writer.writerow([code, mo, sc, ua, pd_lvl, ad])
                            rows += 1
    return {"rows": rows, "bytes": path.stat().st_size}


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng_parity = np.random.default_rng(SEED)
    rng_scale = np.random.default_rng(SEED + 100)
    rng_daly = np.random.default_rng(SEED + 200)

    parity_data = _simulate_aldvmm(rng_parity, 2_000)
    scale_data = _simulate_aldvmm(rng_scale, 25_000)

    summary = {
        "seed": SEED,
        "dgp": {
            "n_components": 3,
            "lower_limit": US_LOWER_LIMIT,
            "upper_gap_limit": US_UPPER_GAP,
            "full_health_value": FULL_HEALTH,
            "betas": TRUE_BETAS.tolist(),
            "sigmas": TRUE_SIGMAS.tolist(),
            "deltas": TRUE_DELTAS.tolist(),
        },
        "parity_csv": _write_aldvmm_csv(DATA_DIR / "parity.csv", parity_data),
        "scale_csv": _write_aldvmm_csv(DATA_DIR / "scale.csv", scale_data),
        "daly_20x50_csv": _generate_daly_csv(rng_daly, DATA_DIR / "daly_20x50.csv"),
        "eq5d_states_csv": _generate_eq5d_states_csv(DATA_DIR / "eq5d_states.csv"),
    }

    manifest_path = DATA_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
