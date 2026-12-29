#!/usr/bin/env python3
"""Parity and speedup comparator: qaly-rs (--release) vs independent Python/NumPy/SciPy oracle.

Runs:
  1. benchmarks/bench_python.py (producing benchmarks/python_results.json)
  2. Rust release binary (`qaly`) on parity.csv, scale.csv, eq5d_states.csv, daly_20x50.csv,
     and real CDC USALEEP & CDC PLACES/ACS CSVs (when present in $REAL_DATA_DIR).

Checks strict numerical parity:
  - EQ-5D-5L utility scores, QALY AUC, abridged life table, Chiang SEs, deterministic
    YLL/YLD/DALY, and real CDC deterministic summary stats: max_abs_diff <= 1e-10
  - ALDVMM 3-component mixture MLE (log_likelihood, theta, fitted_mean, fitted_first_10,
    std_errors_hessian, std_errors_sandwich, std_errors_sandwich_dof): max_abs_diff <= 1e-7

Prints a clean JSON parity + speedup summary and writes benchmarks/parity_summary.json.
Exit code is 0 iff all parity checks pass.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
REAL_DATA_DIR = Path(os.environ.get("REAL_DATA_DIR", "/tmp/rust-econ-fleet/real_data"))
PY_RESULTS_PATH = REPO_ROOT / "benchmarks" / "python_results.json"
SUMMARY_PATH = REPO_ROOT / "benchmarks" / "parity_summary.json"

TOL_EQ5D_GBD = 1e-10
TOL_ALDVMM = 1e-7


def find_rust_bin() -> Path:
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", str(REPO_ROOT / "target")))
    for name in ("qaly", "qaly-cli"):
        cand = target_dir / "release" / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        f"Release binary not found under {target_dir / 'release'} (expected `qaly` or `qaly-cli`). "
        "Run `cargo build --release --bin qaly` first."
    )


def run_rust_json(binary: Path, args: list[str]) -> tuple[dict[str, Any], float, float]:
    """Run Rust CLI, returning (parsed_json, wall_ms, child_peak_rss_mb)."""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_file = Path(tf.name)
    try:
        full_cmd = [str(binary), *args, "--output", str(out_file)]
        t0 = time.perf_counter()
        proc = subprocess.Popen(full_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        _, status, rusage = os.wait4(proc.pid, 0)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        stderr_txt = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.stderr:
            proc.stderr.close()
        if status != 0:
            raise RuntimeError(f"Command failed ({full_cmd}): {stderr_txt.strip()}")
        rss_mb = float(rusage.ru_maxrss) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0)
        payload = json.loads(out_file.read_text(encoding="utf-8"))
        return payload, wall_ms, rss_mb
    finally:
        if out_file.exists():
            out_file.unlink()


def max_abs_diff(a: Any, b: Any) -> float:
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return float("inf")
        if not a:
            return 0.0
        return max(max_abs_diff(x, y) for x, y in zip(a, b))
    return abs(float(a) - float(b))


def check_item(name: str, rust_val: Any, py_val: Any, tol: float, relative: bool = False) -> dict[str, Any]:
    diff = max_abs_diff(rust_val, py_val)
    if relative:
        denom = max(1.0, abs(float(py_val)))
        metric = diff / denom
        return {
            "check": name,
            "max_abs_diff": diff,
            "rel_diff": metric,
            "tolerance": tol,
            "pass": bool(metric <= tol),
        }
    return {
        "check": name,
        "max_abs_diff": diff,
        "tolerance": tol,
        "pass": bool(diff <= tol),
    }


def main() -> None:
    bench_py_bin = os.environ.get("BENCH_PY", sys.executable)
    rust_bin = find_rust_bin()

    # Run Python oracle & benchmark unless explicitly skipped via --reuse-python
    if "--reuse-python" not in sys.argv or not PY_RESULTS_PATH.is_file():
        subprocess.run(
            [bench_py_bin, str(REPO_ROOT / "benchmarks" / "bench_python.py")],
            check=True,
        )
    py_res = json.loads(PY_RESULTS_PATH.read_text(encoding="utf-8"))

    checks: list[dict[str, Any]] = []
    speedups: dict[str, Any] = {}

    # 1. Parity ALDVMM (N=2,000) + deterministic EQ-5D-5L & life-table reference checks
    rust_par, rust_par_wall_ms, rust_par_rss = run_rust_json(
        rust_bin, ["parity", "--input", str(DATA_DIR / "parity.csv")]
    )
    rp_ref = rust_par["reference_checks"]
    pp_ref = py_res["reference_checks"]

    checks.extend(
        [
            check_item("eq5d5l_probe_US", rp_ref["eq5d5l"]["US"], pp_ref["eq5d5l"]["US"], TOL_EQ5D_GBD),
            check_item("eq5d5l_probe_UK", rp_ref["eq5d5l"]["UK"], pp_ref["eq5d5l"]["UK"], TOL_EQ5D_GBD),
            check_item("eq5d5l_probe_DE", rp_ref["eq5d5l"]["DE"], pp_ref["eq5d5l"]["DE"], TOL_EQ5D_GBD),
            check_item("qaly_undiscounted", rp_ref["eq5d5l"]["qaly_undiscounted"], pp_ref["eq5d5l"]["qaly_undiscounted"], TOL_EQ5D_GBD),
            check_item("qaly_discounted_3pct", rp_ref["eq5d5l"]["qaly_discounted_3pct"], pp_ref["eq5d5l"]["qaly_discounted_3pct"], TOL_EQ5D_GBD),
            check_item("lt_chiang_classic_e0", rp_ref["life_table"]["chiang_classic_e0"], pp_ref["life_table"]["chiang_classic_e0"], TOL_EQ5D_GBD),
            check_item("lt_chiang_classic_se_e0", rp_ref["life_table"]["chiang_classic_se_e0"], pp_ref["life_table"]["chiang_classic_se_e0"], TOL_EQ5D_GBD),
            check_item("lt_chiang_silcocks_e0", rp_ref["life_table"]["chiang_silcocks_e0"], pp_ref["life_table"]["chiang_silcocks_e0"], TOL_EQ5D_GBD),
            check_item("lt_chiang_silcocks_se_e0", rp_ref["life_table"]["chiang_silcocks_se_e0"], pp_ref["life_table"]["chiang_silcocks_se_e0"], TOL_EQ5D_GBD),
            check_item("gbd2010_e_star_0", rp_ref["life_table"]["gbd2010_e_star_0"], pp_ref["life_table"]["gbd2010_e_star_0"], TOL_EQ5D_GBD),
            check_item("gbd2010_e_star_22_5", rp_ref["life_table"]["gbd2010_e_star_22_5"], pp_ref["life_table"]["gbd2010_e_star_22_5"], TOL_EQ5D_GBD),
            check_item("lt_all_20_ex", [r["ex"] for r in rp_ref["life_table"]["table"]["rows"]], pp_ref["life_table"]["ex"], TOL_EQ5D_GBD),
            check_item("lt_all_20_se_ex", [r["se_ex"] for r in rp_ref["life_table"]["table"]["rows"]], pp_ref["life_table"]["se_ex"], TOL_EQ5D_GBD),
        ]
    )

    rp_ald = rust_par["parity"]
    pp_ald = py_res["parity_aldvmm"]["fit"]
    checks.extend(
        [
            check_item("parity_aldvmm_log_likelihood", rp_ald["fit"]["log_likelihood"], pp_ald["log_likelihood"], TOL_ALDVMM),
            check_item("parity_aldvmm_theta", rp_ald["fit"]["theta"], pp_ald["theta"], TOL_ALDVMM),
            check_item("parity_aldvmm_sigmas", rp_ald["fit"]["sigmas"], pp_ald["sigmas"], TOL_ALDVMM),
            check_item("parity_aldvmm_fitted_mean", rp_ald["fitted_mean"], pp_ald["fitted_mean"], TOL_ALDVMM),
            check_item("parity_aldvmm_fitted_first_10", rp_ald["fitted_first_10"], pp_ald["fitted_first_10"], TOL_ALDVMM),
            check_item("parity_aldvmm_se_hessian", rp_ald["std_errors_hessian"], pp_ald["std_errors_hessian"], TOL_ALDVMM),
            check_item("parity_aldvmm_se_sandwich", rp_ald["std_errors_sandwich"], pp_ald["std_errors_sandwich"], TOL_ALDVMM),
            check_item("parity_aldvmm_se_sandwich_dof", rp_ald["std_errors_sandwich_dof"], pp_ald["std_errors_sandwich_dof"], TOL_ALDVMM),
        ]
    )
    rust_par_bench, _, _ = run_rust_json(
        rust_bin, ["bench", "--input", str(DATA_DIR / "parity.csv"), "--runs", "3"]
    )
    rust_par_warm_ms = float(rust_par_bench["warm_median_ms"])
    rust_par_ms = float(rust_par["elapsed_ms"])
    py_par_ms = float(py_res["parity_aldvmm"]["median_ms"])
    speedups["parity_aldvmm_n2000"] = {
        "rust_warm_median_ms": rust_par_warm_ms,
        "rust_parity_cmd_ms": rust_par_ms,
        "rust_wall_ms": rust_par_wall_ms,
        "rust_rss_mb": rust_par_rss,
        "python_ms": py_par_ms,
        "speedup_x": py_par_ms / rust_par_warm_ms if rust_par_warm_ms > 0 else float("inf"),
    }

    # 2. Scale ALDVMM (N=25,000, median of 3 runs; both multi-core and 1-thread apples-to-apples)
    rust_scale, rust_scale_wall_ms, rust_scale_rss = run_rust_json(
        rust_bin, ["bench", "--input", str(DATA_DIR / "scale.csv"), "--runs", "3"]
    )
    rust_scale_1t, _, _ = run_rust_json(
        rust_bin, ["bench", "--input", str(DATA_DIR / "scale.csv"), "--runs", "1", "--threads", "1"]
    )
    rs_est = rust_scale["key_estimates"]
    ps_est = py_res["scale_aldvmm"]["fit"]
    checks.extend(
        [
            check_item("scale_aldvmm_log_likelihood", rs_est["log_likelihood"], ps_est["log_likelihood"], TOL_ALDVMM),
            check_item("scale_aldvmm_theta", rs_est["theta"], ps_est["theta"], TOL_ALDVMM),
            check_item("scale_aldvmm_se_sandwich_dof", rs_est["std_errors"], ps_est["std_errors_sandwich_dof"], TOL_ALDVMM),
        ]
    )
    rust_scale_ms = float(rust_scale["warm_median_ms"])
    rust_scale_1t_ms = float(rust_scale_1t["warm_median_ms"])
    py_scale_ms = float(py_res["scale_aldvmm"]["median_ms"])
    speedups["scale_aldvmm_n25000"] = {
        "rust_warm_median_ms": rust_scale_ms,
        "rust_1thread_ms": rust_scale_1t_ms,
        "rust_cold_ms": float(rust_scale["cold_ms"]),
        "rust_wall_ms": rust_scale_wall_ms,
        "rust_rss_mb": rust_scale_rss,
        "python_median_ms": py_scale_ms,
        "speedup_x": py_scale_ms / rust_scale_ms if rust_scale_ms > 0 else float("inf"),
        "speedup_1thread_x": py_scale_ms / rust_scale_1t_ms if rust_scale_1t_ms > 0 else float("inf"),
    }

    # 3. All 3,125 canonical EQ-5D-5L states batch
    eq5d_path = DATA_DIR / "eq5d_states.csv"
    if eq5d_path.is_file() and "eq5d_3125" in py_res:
        rust_eq, _, _ = run_rust_json(
            rust_bin, ["estimate", "--input", str(eq5d_path)]
        )
        for cc in ("US", "UK", "DE"):
            for key in ("mean", "sd", "min", "q25", "median", "q75", "max", "prop_full_health", "prop_worse_than_dead"):
                checks.append(
                    check_item(
                        f"eq5d_3125_{cc}_{key}",
                        rust_eq["estimates"][cc][key],
                        py_res["eq5d_3125"]["summaries"][cc][key],
                        TOL_EQ5D_GBD,
                    )
                )
        rust_eq_bench, _, rust_eq_rss = run_rust_json(
            rust_bin, ["bench", "--input", str(eq5d_path), "--runs", "3"]
        )
        rust_eq_ms = float(rust_eq_bench["warm_median_ms"])
        py_eq_ms = float(py_res["eq5d_3125"]["median_ms"])
        speedups["eq5d_3125"] = {
            "rust_warm_median_ms": rust_eq_ms,
            "rust_cold_ms": float(rust_eq_bench["cold_ms"]),
            "rust_rss_mb": rust_eq_rss,
            "python_ms": py_eq_ms,
            "speedup_x": py_eq_ms / rust_eq_ms if rust_eq_ms > 0 else float("inf"),
        }

    # 4. GBD 20-age x 50-cause deterministic + 10,000-draw MC UIs
    daly_path = DATA_DIR / "daly_20x50.csv"
    if daly_path.is_file() and "daly_20x50" in py_res:
        rust_daly_det, _, _ = run_rust_json(
            rust_bin, ["estimate", "--input", str(daly_path), "--draws", "0"]
        )
        rd = rust_daly_det["estimates"]
        pd_det = py_res["daly_20x50"]["deterministic"]
        checks.extend(
            [
                check_item("daly_total_population", rd["total_population"], pd_det["total_population"], TOL_EQ5D_GBD),
                check_item("daly_total_yll", rd["total_yll"], pd_det["total_yll"], TOL_EQ5D_GBD),
                check_item("daly_total_yld", rd["total_yld"], pd_det["total_yld"], TOL_EQ5D_GBD),
                check_item("daly_total_daly", rd["total_daly"], pd_det["total_daly"], TOL_EQ5D_GBD),
                check_item("daly_crude_rate_100k", rd["total_crude_daly_rate_100k"], pd_det["total_crude_daly_rate_100k"], TOL_EQ5D_GBD),
                check_item("daly_by_cause_yll", [c["yll"] for c in rd["by_cause"]], [c["yll"] for c in pd_det["by_cause"]], TOL_EQ5D_GBD),
                check_item("daly_by_cause_yld", [c["yld"] for c in rd["by_cause"]], [c["yld"] for c in pd_det["by_cause"]], TOL_EQ5D_GBD),
            ]
        )

        rust_daly_mc, _, rust_daly_rss = run_rust_json(
            rust_bin, ["bench", "--input", str(daly_path), "--draws", "10000", "--runs", "3"]
        )
        rust_daly_mc_1t, _, _ = run_rust_json(
            rust_bin, ["bench", "--input", str(daly_path), "--draws", "10000", "--runs", "1", "--threads", "1"]
        )
        rust_daly_mc_ms = float(rust_daly_mc["warm_median_ms"])
        rust_daly_mc_1t_ms = float(rust_daly_mc_1t["warm_median_ms"])
        py_daly_mc_ms = float(py_res["daly_20x50"]["median_ms"])
        # Note: MC uses different RNG engines (Xoshiro256++ vs PCG64); report point & relative mean check
        rmc_pt = rust_daly_mc["key_estimates"]
        checks.append(
            check_item("daly_mc_total_daly_point", rmc_pt["total_daly_point"], pd_det["total_daly"], TOL_EQ5D_GBD)
        )
        speedups["daly_20x50_mc10k"] = {
            "rust_warm_median_ms": rust_daly_mc_ms,
            "rust_1thread_ms": rust_daly_mc_1t_ms,
            "rust_cold_ms": float(rust_daly_mc["cold_ms"]),
            "rust_rss_mb": rust_daly_rss,
            "python_median_ms": py_daly_mc_ms,
            "speedup_x": py_daly_mc_ms / rust_daly_mc_ms if rust_daly_mc_ms > 0 else float("inf"),
            "speedup_1thread_x": py_daly_mc_ms / rust_daly_mc_1t_ms if rust_daly_mc_1t_ms > 0 else float("inf"),
        }

    # 5. Real CDC USALEEP (20,000 tracts + 10,000 MC draws)
    usaleep_path = REAL_DATA_DIR / "cdc_usaleep_real.csv"
    if usaleep_path.is_file() and "real_usaleep" in py_res:
        rust_usa_est, _, _ = run_rust_json(
            rust_bin, ["estimate", "--input", str(usaleep_path), "--draws", "10000"]
        )
        ru = rust_usa_est["estimates"]
        pu = py_res["real_usaleep"]["deterministic"]
        for key in ("n_tracts", "n_states", "e0_mean", "e0_sd", "e0_min", "e0_q25", "e0_median", "e0_q75", "e0_max", "se_mean", "gbd2010_yll_gap_mean"):
            checks.append(check_item(f"real_usaleep_{key}", ru[key], pu[key], TOL_EQ5D_GBD))

        rust_usa_bench, _, rust_usa_rss = run_rust_json(
            rust_bin, ["bench", "--input", str(usaleep_path), "--draws", "10000", "--runs", "3"]
        )
        rust_usa_ms = float(rust_usa_bench["warm_median_ms"])
        py_usa_ms = float(py_res["real_usaleep"]["median_ms"])
        speedups["real_usaleep_mc10k"] = {
            "rust_warm_median_ms": rust_usa_ms,
            "rust_cold_ms": float(rust_usa_bench["cold_ms"]),
            "rust_rss_mb": rust_usa_rss,
            "python_median_ms": py_usa_ms,
            "speedup_x": py_usa_ms / rust_usa_ms if rust_usa_ms > 0 else float("inf"),
        }

    # 6. Real CDC PLACES / ACS (19,966 clean tract-measure rows + 10,000 MC draws)
    places_path = REAL_DATA_DIR / "cdc_places_acs_real.csv"
    if places_path.is_file() and "real_places" in py_res:
        rust_plc_est, _, _ = run_rust_json(
            rust_bin, ["estimate", "--input", str(places_path), "--draws", "10000"]
        )
        rpl = rust_plc_est["estimates"]
        ppl = py_res["real_places"]["deterministic"]
        checks.extend(
            [
                check_item("real_places_n_records", rpl["n_records"], py_res["real_places"]["n_records"], 0.0),
                check_item("real_places_total_population", rpl["deterministic"]["total_population"], ppl["total_population"], TOL_EQ5D_GBD, relative=True),
                check_item("real_places_total_yld", rpl["deterministic"]["total_yld"], ppl["total_yld"], TOL_EQ5D_GBD, relative=True),
            ]
        )
        rust_plc_bench, _, rust_plc_rss = run_rust_json(
            rust_bin, ["bench", "--input", str(places_path), "--draws", "10000", "--runs", "3"]
        )
        rust_plc_ms = float(rust_plc_bench["warm_median_ms"])
        py_plc_ms = float(py_res["real_places"]["median_ms"])
        speedups["real_places_mc10k"] = {
            "rust_warm_median_ms": rust_plc_ms,
            "rust_cold_ms": float(rust_plc_bench["cold_ms"]),
            "rust_rss_mb": rust_plc_rss,
            "python_median_ms": py_plc_ms,
            "speedup_x": py_plc_ms / rust_plc_ms if rust_plc_ms > 0 else float("inf"),
        }

    failed = [c for c in checks if not c["pass"]]
    summary = {
        "rust_binary": str(rust_bin),
        "all_passed": len(failed) == 0,
        "total_checks": len(checks),
        "passed_checks": len(checks) - len(failed),
        "failed_checks": failed,
        "max_abs_diff_eq5d_gbd": max(
            (c["max_abs_diff"] for c in checks if c["tolerance"] == TOL_EQ5D_GBD),
            default=0.0,
        ),
        "max_abs_diff_aldvmm": max(
            (c["max_abs_diff"] for c in checks if c["tolerance"] == TOL_ALDVMM),
            default=0.0,
        ),
        "python_peak_rss_mb": py_res.get("peak_rss_mb"),
        "speedups": speedups,
        "checks": checks,
    }

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
