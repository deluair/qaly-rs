"""Zero-dependency Python wrapper for the compiled pure-Rust `qaly` (`qaly-cli`) binary.

Provides automatic CSV/JSON marshaling and NumPy ``float64`` array return types
for Economics and Health Economics workflows:

- ``fit_aldvmm``: Multi-component Adjusted Limited Dependent Variable Mixture
  Model (ALDVMM) MLE with Huber-White sandwich inference (Hernandez Alava et al.,
  2012, 2014, 2015).
- ``compute_daly``: GBD 2010 YLL/YLD/DALY aggregation with multiplicative
  comorbidity adjustment and optional Monte Carlo uncertainty intervals.
- ``score_eq5d`` / ``summarize_eq5d``: Multi-country EQ-5D-5L health-state
  utility scoring (US Pickard 2019, UK Devlin 2018, DE Ludwig 2018).
- ``estimate_csv``: Direct dispatch to ``qaly estimate`` for any supported mode
  (``auto``, ``aldvmm``, ``daly``, ``eq5d``, ``usaleep``, ``places``).

Only the Python standard library and ``numpy`` are required (``pandas.DataFrame``
inputs are also supported via duck typing without requiring ``pandas``).

Quick Doctest Examples
----------------------
>>> round(score_eq5d(21231, country="us"), 6)
0.738
>>> round(score_eq5d((2, 1, 2, 3, 1), country="uk"), 6)
0.808
>>> eq = summarize_eq5d([11111, 21231, 55555])
>>> eq.countries
('US', 'UK', 'DE')
>>> bool(isinstance(eq.means, np.ndarray) and eq.means.shape == (3,))
True
>>> round(float(eq.summaries["US"]["min"]), 3)
-0.573
>>> rng = np.random.default_rng(42)
>>> n = 250
>>> x = rng.normal(size=(n, 2))
>>> w = rng.normal(size=(n, 1))
>>> lat = np.where(rng.random(n) < 0.45, 0.90 - 0.05 * x[:, 0] + 0.08 * rng.normal(size=n),
...                0.45 - 0.12 * x[:, 0] + 0.06 * x[:, 1] + 0.15 * rng.normal(size=n))
>>> y = np.where(lat >= 0.943, 1.0, np.maximum(lat, -0.573))
>>> res = fit_aldvmm(y, x, w, components=2, country="us", restarts=2, seed=42, threads=2)
>>> (res.n_obs, res.n_components, res.betas.shape, res.deltas.shape)
(250, 2, (2, 3), (1, 2))
>>> bool(res.converged and np.all(np.isfinite(res.std_errors_sandwich_dof)))
True
>>> daly = compute_daly(
...     {
...         "cause_id": [0, 1],
...         "cause_name": ["IHD", "Stroke"],
...         "age_index": [12, 12],
...         "population": [200000.0, 200000.0],
...         "deaths": [120.0, 80.0],
...         "deaths_se": [10.0, 8.0],
...         "prevalence": [0.06, 0.04],
...         "prevalence_se": [0.005, 0.004],
...         "disability_weight": [0.15, 0.20],
...         "disability_weight_se": [0.015, 0.02],
...     },
...     draws=0,
...     threads=2,
... )
>>> (daly.n_causes, daly.cause_daly.shape, daly.total_daly > 0.0)
(2, (2,), True)
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "AldvmmResult",
    "DalyResult",
    "Eq5dResult",
    "QalyCliError",
    "compute_daly",
    "estimate_csv",
    "find_qaly_binary",
    "fit_aldvmm",
    "score_eq5d",
    "summarize_eq5d",
]

_REPO_ROOT = Path(__file__).resolve().parents[2]


class QalyCliError(RuntimeError):
    """Raised when the compiled ``qaly`` CLI exits with a non-zero status."""


@dataclass(frozen=True)
class AldvmmResult:
    """Estimated ALDVMM mixture MLE fit with NumPy parameter and inference arrays."""

    n_obs: int
    n_components: int
    n_params: int
    converged: bool
    em_iterations: int
    bfgs_iterations: int
    grad_inf_norm: float
    log_likelihood: float
    aic: float
    aicc: float
    bic: float
    hessian_cond_est: float
    dof_residual: int
    elapsed_ms: float
    x_columns: tuple[str, ...]
    w_columns: tuple[str, ...]
    param_names: tuple[str, ...]
    theta: np.ndarray
    betas: np.ndarray
    log_sigmas: np.ndarray
    sigmas: np.ndarray
    deltas: np.ndarray
    component_shares: np.ndarray
    std_errors: np.ndarray
    std_errors_hessian: np.ndarray
    std_errors_sandwich: np.ndarray
    std_errors_sandwich_dof: np.ndarray
    z_stats: np.ndarray
    p_values: np.ndarray
    ci_lower: np.ndarray
    ci_upper: np.ndarray
    fitted_mean: float
    fitted_first_10: np.ndarray
    raw: dict[str, Any]

    def summary(self) -> str:
        """Return a formatted regression table matching standard econometrics output."""
        lines = [
            (
                f"ALDVMM Mixture MLE (qaly-rs)  |  N = {self.n_obs}"
                f"  |  C = {self.n_components}  |  K = {self.n_params}"
            ),
            (
                f"LogLik = {self.log_likelihood:.6f}  |  AIC = {self.aic:.4f}"
                f"  |  BIC = {self.bic:.4f}  |  Converged = {self.converged}"
                f" ({self.elapsed_ms:.2f} ms)"
            ),
            "-" * 86,
            (
                f"{'Parameter':<24} {'Coef.':>11} {'Robust SE':>11} {'z':>9}"
                f" {'P>|z|':>10} {'[95% Conf. Interval]':>19}"
            ),
            "-" * 86,
        ]
        for idx, name in enumerate(self.param_names):
            lines.append(
                f"{name:<24} {self.theta[idx]:>11.6f} {self.std_errors[idx]:>11.6f}"
                f" {self.z_stats[idx]:>9.3f} {self.p_values[idx]:>10.4g}"
                f" [{self.ci_lower[idx]:>8.4f}, {self.ci_upper[idx]:>8.4f}]"
            )
        lines.append("-" * 86)
        shares = ", ".join(f"c{i + 1}={s:.4f}" for i, s in enumerate(self.component_shares))
        lines.append(f"Component shares: {shares}  |  Fitted mean: {self.fitted_mean:.6f}")
        return "\n".join(lines)


@dataclass(frozen=True)
class DalyResult:
    """GBD YLL/YLD/DALY aggregation and optional Monte Carlo UI summary."""

    total_population: float
    total_yll: float
    total_yld: float
    total_daly: float
    total_crude_daly_rate_100k: float
    n_causes: int
    n_ages: int
    elapsed_ms: float
    cause_ids: np.ndarray
    cause_names: tuple[str, ...]
    cause_yll: np.ndarray
    cause_yld: np.ndarray
    cause_daly: np.ndarray
    cause_crude_daly_rate_100k: np.ndarray
    mc_draws: int | None
    mc_yll: dict[str, float] | None
    mc_yld: dict[str, float] | None
    mc_daly: dict[str, float] | None
    raw: dict[str, Any]


@dataclass(frozen=True)
class Eq5dResult:
    """Multi-country EQ-5D-5L utility distribution summary across US, UK, and DE."""

    countries: tuple[str, ...]
    summaries: dict[str, dict[str, float]]
    means: np.ndarray
    sds: np.ndarray
    mins: np.ndarray
    medians: np.ndarray
    maxs: np.ndarray
    elapsed_ms: float
    raw: dict[str, Any]


def find_qaly_binary(bin_path: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled ``qaly`` (``qaly-cli``) binary.

    Search order:
    1. Explicit ``bin_path`` argument.
    2. Environment variables ``QALY_BIN`` and ``QALY_CLI_BIN``.
    3. ``$CARGO_TARGET_DIR/{release,debug}/{qaly,qaly-cli}``.
    4. ``<repo_root>/target/{release,debug}/{qaly,qaly-cli}`` and ``./target/...``.
    5. ``PATH`` lookup for ``qaly`` or ``qaly-cli``.
    """
    exe = ".exe" if os.name == "nt" else ""
    bin_names = (f"qaly{exe}", f"qaly-cli{exe}")

    if bin_path is not None:
        explicit = Path(bin_path).expanduser()
        if explicit.is_file() and os.access(explicit, os.X_OK):
            return explicit
        raise FileNotFoundError(f"Explicit qaly binary not found or not executable: {explicit}")

    candidates: list[Path] = []
    for env_var in ("QALY_BIN", "QALY_CLI_BIN"):
        val = os.environ.get(env_var)
        if val:
            candidates.append(Path(val).expanduser())

    target_roots: list[Path] = []
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        target_roots.append(Path(cargo_target).expanduser())
    target_roots.append(_REPO_ROOT / "target")
    target_roots.append(Path.cwd() / "target")

    for root in target_roots:
        for profile in ("release", "debug"):
            for name in bin_names:
                candidates.append(root / profile / name)

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand

    for name in ("qaly", "qaly-cli"):
        found = shutil.which(name)
        if found:
            return Path(found)

    raise FileNotFoundError(
        "Could not locate compiled `qaly` binary. Build it with "
        "`cargo build --release` or set the QALY_BIN environment variable."
    )


def _run_qaly_json(
    args: Sequence[str],
    *,
    bin_path: str | os.PathLike[str] | None = None,
    use_output_file: bool = True,
) -> dict[str, Any]:
    binary = find_qaly_binary(bin_path)
    if not use_output_file:
        proc = subprocess.run(
            [str(binary), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise QalyCliError(
                f"qaly failed (exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
            )
        return json.loads(proc.stdout)

    out_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(prefix="qaly_out_", suffix=".json", delete=False) as tf:
            out_path = Path(tf.name)
        proc = subprocess.run(
            [str(binary), *args, "--output", str(out_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise QalyCliError(f"qaly failed (exit {proc.returncode}): {proc.stderr.strip()}")
        return json.loads(out_path.read_text(encoding="utf-8"))
    finally:
        if out_path is not None and out_path.exists():
            out_path.unlink()


def _format_cell(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (bool, np.bool_)):
        return "1" if bool(val) else "0"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if not np.isfinite(fval):
            raise ValueError(f"Non-finite floating-point value encountered: {fval!r}")
        return f"{fval:.17g}"
    return str(val)


def _write_columns_csv(path: Path, headers: Sequence[str], columns: Sequence[Sequence[Any]]) -> None:
    if not headers or len(headers) != len(columns):
        raise ValueError("headers and columns must be non-empty and have matching lengths")
    n_rows = len(columns[0])
    if n_rows == 0:
        raise ValueError("Cannot marshal empty dataset (0 rows) to qaly")
    for name, col in zip(headers, columns):
        if len(col) != n_rows:
            raise ValueError(f"Column {name!r} has length {len(col)}, expected {n_rows}")

    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        for row_idx in range(n_rows):
            writer.writerow([_format_cell(col[row_idx]) for col in columns])


def _write_tabular_csv(path: Path, data: Any) -> None:
    if hasattr(data, "to_csv") and hasattr(data, "columns"):
        # Duck-typed pandas/polars-like DataFrame support without importing pandas.
        data.to_csv(path, index=False)
        return
    if isinstance(data, Mapping):
        headers = [str(k) for k in data]
        cols = [np.asarray(v).tolist() if isinstance(v, np.ndarray) else list(v) for v in data.values()]
        _write_columns_csv(path, headers, cols)
        return
    if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        if not data:
            raise ValueError("Cannot marshal empty row sequence to qaly")
        first = data[0]
        if not isinstance(first, Mapping):
            raise TypeError("Sequence data must contain row mappings (dict-like records)")
        headers = [str(k) for k in first]
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(headers)
            for row in data:
                writer.writerow([_format_cell(row.get(h, "")) for h in headers])
        return
    raise TypeError(
        "Unsupported data type; expected a CSV path, dict of arrays, sequence of row dicts, or DataFrame"
    )


def _as_2d_float_array(arr: Any, n_rows: int, label: str) -> np.ndarray:
    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat.reshape(-1, 1)
    elif mat.ndim != 2:
        raise ValueError(f"{label} must be 1D or 2D, got shape {mat.shape}")
    if mat.shape[0] != n_rows:
        raise ValueError(f"{label} has {mat.shape[0]} rows, expected {n_rows}")
    if mat.shape[1] == 0:
        raise ValueError(f"{label} must have at least 1 column")
    if not np.all(np.isfinite(mat)):
        raise ValueError(f"{label} contains non-finite values (NaN or Inf)")
    return mat


def _build_aldvmm_param_names(
    n_components: int,
    x_columns: Sequence[str],
    w_columns: Sequence[str],
) -> tuple[str, ...]:
    names: list[str] = []
    for c in range(1, n_components + 1):
        for col in x_columns:
            names.append(f"comp{c}:{col}")
    for c in range(1, n_components + 1):
        names.append(f"log_sigma:comp{c}")
    for m in range(1, n_components):
        for col in w_columns:
            names.append(f"prob{m}:{col}")
    return tuple(names)


def _parse_aldvmm_payload(payload: dict[str, Any], *, normalize_w_const: str | None = None) -> AldvmmResult:
    est = payload["estimates"]
    fit = est["fit"]
    x_cols = tuple(str(c) for c in est["x_columns"])
    raw_w_cols = [str(c) for c in est["w_columns"]]
    if normalize_w_const is not None:
        raw_w_cols = ["intercept" if c == normalize_w_const else c for c in raw_w_cols]
    w_cols = tuple(raw_w_cols)

    n_comp = int(fit["n_components"])
    theta = np.asarray(fit["theta"], dtype=np.float64)
    betas = np.asarray(est["betas"], dtype=np.float64)
    log_sigmas = np.asarray(est["log_sigmas"], dtype=np.float64)
    sigmas = np.asarray(fit["sigmas"], dtype=np.float64)
    raw_deltas = est["deltas"]
    if raw_deltas:
        deltas = np.asarray(raw_deltas, dtype=np.float64)
    else:
        deltas = np.empty((0, len(w_cols)), dtype=np.float64)

    param_names = _build_aldvmm_param_names(n_comp, x_cols, w_cols)
    if len(param_names) != theta.shape[0]:
        raise QalyCliError(
            f"Parameter count mismatch: built {len(param_names)} names for theta len {theta.shape[0]}"
        )

    return AldvmmResult(
        n_obs=int(fit["n_obs"]),
        n_components=n_comp,
        n_params=int(fit["n_params"]),
        converged=bool(fit["converged"]),
        em_iterations=int(fit["em_iterations"]),
        bfgs_iterations=int(fit["bfgs_iterations"]),
        grad_inf_norm=float(fit["grad_inf_norm"]),
        log_likelihood=float(fit["log_likelihood"]),
        aic=float(fit["aic"]),
        aicc=float(fit["aicc"]),
        bic=float(fit["bic"]),
        hessian_cond_est=float(fit["hessian_cond_est"]),
        dof_residual=int(fit["dof_residual"]),
        elapsed_ms=float(payload["elapsed_ms"]),
        x_columns=x_cols,
        w_columns=w_cols,
        param_names=param_names,
        theta=theta,
        betas=betas,
        log_sigmas=log_sigmas,
        sigmas=sigmas,
        deltas=deltas,
        component_shares=np.asarray(fit["component_shares"], dtype=np.float64),
        std_errors=np.asarray(fit["std_errors"], dtype=np.float64),
        std_errors_hessian=np.asarray(est["std_errors_hessian"], dtype=np.float64),
        std_errors_sandwich=np.asarray(est["std_errors_sandwich"], dtype=np.float64),
        std_errors_sandwich_dof=np.asarray(est["std_errors_sandwich_dof"], dtype=np.float64),
        z_stats=np.asarray(fit["z_stats"], dtype=np.float64),
        p_values=np.asarray(fit["p_values"], dtype=np.float64),
        ci_lower=np.asarray(fit["ci_lower"], dtype=np.float64),
        ci_upper=np.asarray(fit["ci_upper"], dtype=np.float64),
        fitted_mean=float(est["fitted_mean"]),
        fitted_first_10=np.asarray(est["fitted_first_10"], dtype=np.float64),
        raw=payload,
    )


def fit_aldvmm(
    y: Any = None,
    x: Any = None,
    w: Any = None,
    *,
    data: Any = None,
    csv_path: str | os.PathLike[str] | None = None,
    y_col: str = "y",
    x_cols: Sequence[str] | None = None,
    w_cols: Sequence[str] | None = None,
    x_names: Sequence[str] | None = None,
    w_names: Sequence[str] | None = None,
    components: int = 3,
    country: str | None = None,
    lower: float | str | bool | None = None,
    upper_gap: float | None = None,
    no_intercept: bool = False,
    restarts: int = 5,
    seed: int = 20260505,
    threads: int | None = None,
    bin_path: str | os.PathLike[str] | None = None,
) -> AldvmmResult:
    """Estimate a C-component ALDVMM mixture MLE via the compiled Rust ``qaly`` binary.

    Accepts any of three input conventions:
    1. NumPy arrays ``fit_aldvmm(y, x, w=None, ...)``.
    2. A tabular mapping or DataFrame ``fit_aldvmm(data=df, y_col="y", x_cols=[...], w_cols=[...])``.
    3. An existing CSV file ``fit_aldvmm(csv_path="benchmarks/data/parity.csv", ...)``.
    """
    if components < 1:
        raise ValueError("components must be >= 1")
    if restarts < 1:
        raise ValueError("restarts must be >= 1")
    if threads is not None and threads < 1:
        raise ValueError("threads must be >= 1")

    n_sources = sum(s is not None for s in (y, data, csv_path))
    if n_sources != 1:
        raise ValueError("Provide exactly one of `(y, x)`, `data`, or `csv_path`")

    tmp_csv: Path | None = None
    normalize_w_const: str | None = None
    eff_y_col: str | None = None
    eff_x_cols: list[str] | None = None
    eff_w_cols: list[str] | None = None

    try:
        if csv_path is not None:
            input_path = Path(csv_path)
            if not input_path.is_file():
                raise FileNotFoundError(f"CSV file not found: {input_path}")
            eff_y_col = y_col if (y_col != "y" or x_cols is not None or w_cols is not None) else None
            eff_x_cols = list(x_cols) if x_cols is not None else None
            eff_w_cols = list(w_cols) if w_cols is not None else None
        elif data is not None:
            with tempfile.NamedTemporaryFile(prefix="qaly_aldvmm_", suffix=".csv", delete=False) as tf:
                tmp_csv = Path(tf.name)
            if x_cols is not None and w_cols is None:
                # Explicitly isolate intercept-only W so no w*-prefixed X column leaks into W.
                if hasattr(data, "columns") and hasattr(data, "__getitem__"):
                    cols_dict: dict[str, Any] = {y_col: np.asarray(data[y_col], dtype=np.float64)}
                    for c in x_cols:
                        cols_dict[c] = np.asarray(data[c], dtype=np.float64)
                elif isinstance(data, Mapping):
                    cols_dict = {y_col: np.asarray(data[y_col], dtype=np.float64)}
                    for c in x_cols:
                        cols_dict[c] = np.asarray(data[c], dtype=np.float64)
                else:
                    raise TypeError("data with x_cols must be a DataFrame or column mapping")
                w_const = "intercept" if "intercept" not in cols_dict else "_qaly_w_const"
                if w_const not in cols_dict:
                    cols_dict[w_const] = np.ones(len(cols_dict[y_col]), dtype=np.float64)
                normalize_w_const = w_const if w_const != "intercept" else None
                _write_tabular_csv(tmp_csv, cols_dict)
                eff_y_col = y_col
                eff_x_cols = list(x_cols)
                eff_w_cols = [w_const]
            else:
                _write_tabular_csv(tmp_csv, data)
                eff_y_col = y_col if (y_col != "y" or x_cols is not None or w_cols is not None) else None
                eff_x_cols = list(x_cols) if x_cols is not None else None
                eff_w_cols = list(w_cols) if w_cols is not None else None
            input_path = tmp_csv
        else:
            y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
            if y_arr.size == 0:
                raise ValueError("y must be non-empty")
            if not np.all(np.isfinite(y_arr)):
                raise ValueError("y contains non-finite values (NaN or Inf)")
            n = y_arr.shape[0]

            headers: list[str] = ["y"]
            columns: list[np.ndarray] = [y_arr]
            eff_y_col = "y"

            if x is None:
                if no_intercept:
                    raise ValueError("x cannot be None when no_intercept=True")
                headers.append("intercept")
                columns.append(np.ones(n, dtype=np.float64))
                eff_x_cols = ["intercept"]
            else:
                x_mat = _as_2d_float_array(x, n, "x")
                p = x_mat.shape[1]
                if x_names is not None:
                    if len(x_names) != p:
                        raise ValueError(f"x_names length ({len(x_names)}) != x columns ({p})")
                    x_col_list = [str(nm) for nm in x_names]
                else:
                    x_col_list = [f"x{j + 1}" for j in range(p)]
                for j, nm in enumerate(x_col_list):
                    headers.append(nm)
                    columns.append(x_mat[:, j])
                eff_x_cols = x_col_list

            if w is None:
                if "intercept" in headers and np.allclose(columns[headers.index("intercept")], 1.0):
                    w_const = "intercept"
                elif "intercept" not in headers:
                    w_const = "intercept"
                    headers.append(w_const)
                    columns.append(np.ones(n, dtype=np.float64))
                else:
                    w_const = "_qaly_w_const"
                    headers.append(w_const)
                    columns.append(np.ones(n, dtype=np.float64))
                    normalize_w_const = w_const
                eff_w_cols = [w_const]
            else:
                w_mat = _as_2d_float_array(w, n, "w")
                q = w_mat.shape[1]
                if w_names is not None:
                    if len(w_names) != q:
                        raise ValueError(f"w_names length ({len(w_names)}) != w columns ({q})")
                    w_col_list = [str(nm) for nm in w_names]
                else:
                    w_col_list = [f"w{j + 1}" for j in range(q)]
                for j, nm in enumerate(w_col_list):
                    if nm in headers:
                        # Reuse existing column if identical; otherwise disambiguate.
                        if np.allclose(columns[headers.index(nm)], w_mat[:, j]):
                            continue
                        nm_alt = f"_w_{nm}"
                        w_col_list[j] = nm_alt
                        headers.append(nm_alt)
                        columns.append(w_mat[:, j])
                    else:
                        headers.append(nm)
                        columns.append(w_mat[:, j])
                eff_w_cols = w_col_list

            with tempfile.NamedTemporaryFile(prefix="qaly_aldvmm_", suffix=".csv", delete=False) as tf:
                tmp_csv = Path(tf.name)
            _write_columns_csv(tmp_csv, headers, columns)
            input_path = tmp_csv

        cli_args: list[str] = [
            "estimate",
            "--input",
            str(input_path),
            "--mode",
            "aldvmm",
            "--components",
            str(int(components)),
            "--restarts",
            str(int(restarts)),
            "--seed",
            str(int(seed)),
        ]
        if eff_y_col is not None:
            cli_args.extend(["--y", eff_y_col])
        if eff_x_cols:
            cli_args.extend(["--x", ",".join(eff_x_cols)])
        if eff_w_cols:
            cli_args.extend(["--w", ",".join(eff_w_cols)])
        if no_intercept:
            cli_args.append("--no-intercept")
        if country is not None:
            cli_args.extend(["--country", str(country)])
        if lower is not None:
            if lower is False or (isinstance(lower, str) and lower.strip().lower() == "none"):
                cli_args.extend(["--lower", "none"])
            else:
                cli_args.extend(["--lower", f"{float(lower):.17g}"])
        if upper_gap is not None:
            cli_args.extend(["--upper-gap", f"{float(upper_gap):.17g}"])
        if threads is not None:
            cli_args.extend(["--threads", str(int(threads))])

        payload = _run_qaly_json(cli_args, bin_path=bin_path, use_output_file=True)
        return _parse_aldvmm_payload(payload, normalize_w_const=normalize_w_const)
    finally:
        if tmp_csv is not None and tmp_csv.exists():
            tmp_csv.unlink()


def compute_daly(
    data: Any = None,
    *,
    csv_path: str | os.PathLike[str] | None = None,
    draws: int | None = 0,
    comorbidity: str = "analytical",
    seed: int = 20261000,
    threads: int | None = None,
    bin_path: str | os.PathLike[str] | None = None,
) -> DalyResult:
    """Compute GBD 2010 YLL/YLD/DALY with comorbidity adjustment and optional Monte Carlo UIs.

    Pass ``draws=0`` for fast deterministic estimation, ``draws >= 2`` for explicit
    Monte Carlo uncertainty intervals, or ``draws=None`` to let ``qaly`` default to
    10,000 draws whenever uncertainty SE columns are non-zero.
    """
    if (data is None) == (csv_path is None):
        raise ValueError("Provide exactly one of `data` or `csv_path`")
    if draws is not None and (draws < 0 or draws == 1):
        raise ValueError("draws must be 0 (deterministic), >= 2 (Monte Carlo), or None")
    if threads is not None and threads < 1:
        raise ValueError("threads must be >= 1")

    tmp_csv: Path | None = None
    try:
        if csv_path is not None:
            input_path = Path(csv_path)
            if not input_path.is_file():
                raise FileNotFoundError(f"CSV file not found: {input_path}")
        else:
            with tempfile.NamedTemporaryFile(prefix="qaly_daly_", suffix=".csv", delete=False) as tf:
                tmp_csv = Path(tf.name)
            _write_tabular_csv(tmp_csv, data)
            input_path = tmp_csv

        cli_args: list[str] = [
            "estimate",
            "--input",
            str(input_path),
            "--mode",
            "daly",
            "--comorbidity",
            str(comorbidity),
            "--seed",
            str(int(seed)),
        ]
        if draws is not None:
            cli_args.extend(["--draws", str(int(draws))])
        if threads is not None:
            cli_args.extend(["--threads", str(int(threads))])

        payload = _run_qaly_json(cli_args, bin_path=bin_path, use_output_file=True)
        est = payload["estimates"]
        if "deterministic" in est:
            det = est["deterministic"]
            mc = est["monte_carlo"]
            mc_draws: int | None = int(mc["n_draws"])
            mc_yll: dict[str, float] | None = {k: float(v) for k, v in mc["total_yll"].items()}
            mc_yld: dict[str, float] | None = {k: float(v) for k, v in mc["total_yld"].items()}
            mc_daly: dict[str, float] | None = {k: float(v) for k, v in mc["total_daly"].items()}
        else:
            det = est
            mc_draws = None
            mc_yll = None
            mc_yld = None
            mc_daly = None

        causes = det.get("by_cause", [])
        return DalyResult(
            total_population=float(det["total_population"]),
            total_yll=float(det["total_yll"]),
            total_yld=float(det["total_yld"]),
            total_daly=float(det["total_daly"]),
            total_crude_daly_rate_100k=float(det["total_crude_daly_rate_100k"]),
            n_causes=int(det["n_causes"]),
            n_ages=int(det["n_ages"]),
            elapsed_ms=float(payload["elapsed_ms"]),
            cause_ids=np.asarray([int(c["cause_id"]) for c in causes], dtype=np.int64),
            cause_names=tuple(str(c["cause_name"]) for c in causes),
            cause_yll=np.asarray([float(c["yll"]) for c in causes], dtype=np.float64),
            cause_yld=np.asarray([float(c["yld"]) for c in causes], dtype=np.float64),
            cause_daly=np.asarray([float(c["daly"]) for c in causes], dtype=np.float64),
            cause_crude_daly_rate_100k=np.asarray(
                [float(c["crude_daly_rate_100k"]) for c in causes], dtype=np.float64
            ),
            mc_draws=mc_draws,
            mc_yll=mc_yll,
            mc_yld=mc_yld,
            mc_daly=mc_daly,
            raw=payload,
        )
    finally:
        if tmp_csv is not None and tmp_csv.exists():
            tmp_csv.unlink()


def score_eq5d(
    state: int | str | Sequence[int],
    *,
    country: str = "us",
    bin_path: str | os.PathLike[str] | None = None,
) -> float:
    """Score a single EQ-5D-5L health state (5-digit code or 5-tuple) under US/UK/DE tariffs."""
    if isinstance(state, (int, np.integer)):
        code = int(state)
    elif isinstance(state, str):
        code = int(state.strip())
    elif isinstance(state, Sequence) and len(state) == 5:
        digits = [int(d) for d in state]
        if any(d < 1 or d > 5 for d in digits):
            raise ValueError(f"EQ-5D-5L levels must be in 1..=5, got {digits}")
        code = (
            digits[0] * 10_000
            + digits[1] * 1_000
            + digits[2] * 100
            + digits[3] * 10
            + digits[4]
        )
    else:
        raise ValueError(f"Expected 5-digit EQ-5D-5L code or 5-tuple, got {state!r}")

    payload = _run_qaly_json(
        ["score", "--country", str(country), "--state", str(code)],
        bin_path=bin_path,
        use_output_file=False,
    )
    return float(payload["utility"])


def summarize_eq5d(
    states: Iterable[int] | np.ndarray | None = None,
    *,
    csv_path: str | os.PathLike[str] | None = None,
    threads: int | None = None,
    bin_path: str | os.PathLike[str] | None = None,
) -> Eq5dResult:
    """Batch-score EQ-5D-5L states across US, UK, and DE tariffs and return NumPy summaries.

    ``states`` may be a 1D iterable/array of 5-digit codes (e.g. ``[11111, 21231, 55555]``)
    or a 2D ``(N, 5)`` array of ``(MO, SC, UA, PD, AD)`` severity levels in ``1..=5``.
    """
    if (states is None) == (csv_path is None):
        raise ValueError("Provide exactly one of `states` or `csv_path`")
    if threads is not None and threads < 1:
        raise ValueError("threads must be >= 1")

    tmp_csv: Path | None = None
    try:
        if csv_path is not None:
            input_path = Path(csv_path)
            if not input_path.is_file():
                raise FileNotFoundError(f"CSV file not found: {input_path}")
        else:
            arr = np.asarray(list(states) if not isinstance(states, np.ndarray) else states, dtype=np.int64)
            with tempfile.NamedTemporaryFile(prefix="qaly_eq5d_", suffix=".csv", delete=False) as tf:
                tmp_csv = Path(tf.name)
            if arr.ndim == 1:
                _write_columns_csv(tmp_csv, ["state"], [arr.tolist()])
            elif arr.ndim == 2 and arr.shape[1] == 5:
                _write_columns_csv(
                    tmp_csv,
                    ["mo", "sc", "ua", "pd", "ad"],
                    [arr[:, j].tolist() for j in range(5)],
                )
            else:
                raise ValueError(f"states must be 1D codes or (N, 5) dimension levels, got shape {arr.shape}")
            input_path = tmp_csv

        cli_args = ["estimate", "--input", str(input_path), "--mode", "eq5d"]
        if threads is not None:
            cli_args.extend(["--threads", str(int(threads))])
        payload = _run_qaly_json(cli_args, bin_path=bin_path, use_output_file=True)
        est = payload["estimates"]
        countries = ("US", "UK", "DE")
        summaries = {c: {k: float(v) for k, v in est[c].items()} for c in countries}
        return Eq5dResult(
            countries=countries,
            summaries=summaries,
            means=np.asarray([summaries[c]["mean"] for c in countries], dtype=np.float64),
            sds=np.asarray([summaries[c]["sd"] for c in countries], dtype=np.float64),
            mins=np.asarray([summaries[c]["min"] for c in countries], dtype=np.float64),
            medians=np.asarray([summaries[c]["median"] for c in countries], dtype=np.float64),
            maxs=np.asarray([summaries[c]["max"] for c in countries], dtype=np.float64),
            elapsed_ms=float(payload["elapsed_ms"]),
            raw=payload,
        )
    finally:
        if tmp_csv is not None and tmp_csv.exists():
            tmp_csv.unlink()


def estimate_csv(
    csv_path: str | os.PathLike[str],
    *,
    mode: str = "auto",
    threads: int | None = None,
    extra_args: Sequence[str] = (),
    bin_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run ``qaly estimate`` directly on any supported CSV (aldvmm/daly/eq5d/usaleep/places)."""
    input_path = Path(csv_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {input_path}")
    cli_args = ["estimate", "--input", str(input_path), "--mode", str(mode)]
    if threads is not None:
        cli_args.extend(["--threads", str(int(threads))])
    cli_args.extend(str(a) for a in extra_args)
    return _run_qaly_json(cli_args, bin_path=bin_path, use_output_file=True)


def _run_example() -> None:
    print(f"Using qaly binary: {find_qaly_binary()}")
    print(f"EQ-5D-5L U_US(21231) = {score_eq5d(21231, country='us'):.3f}")

    parity_csv = _REPO_ROOT / "benchmarks" / "data" / "parity.csv"
    if parity_csv.is_file():
        fit = fit_aldvmm(csv_path=parity_csv, components=3, restarts=3, threads=4)
        print()
        print(fit.summary())
    else:
        rng = np.random.default_rng(42)
        n = 400
        x = rng.normal(size=(n, 2))
        w = rng.normal(size=(n, 1))
        lat = np.where(
            rng.random(n) < 0.5,
            0.90 - 0.05 * x[:, 0] + 0.08 * rng.normal(size=n),
            0.40 - 0.12 * x[:, 0] + 0.06 * x[:, 1] + 0.15 * rng.normal(size=n),
        )
        y = np.where(lat >= 0.943, 1.0, np.maximum(lat, -0.573))
        fit = fit_aldvmm(y, x, w, components=2, country="us", restarts=3, threads=2)
        print()
        print(fit.summary())

    daly_csv = _REPO_ROOT / "benchmarks" / "data" / "daly_20x50.csv"
    if daly_csv.is_file():
        daly = compute_daly(csv_path=daly_csv, draws=500, threads=4)
        ui = daly.mc_daly
        print(
            f"\nGBD 20x50 DALY: {daly.total_daly:,.2f} "
            f"(500-draw 95% UI: [{ui['ui_lower_95']:,.2f}, {ui['ui_upper_95']:,.2f}]) "
            f"in {daly.elapsed_ms:.2f} ms"
        )


if __name__ == "__main__":
    import doctest
    import sys

    if "--doctest" in sys.argv:
        failures, total = doctest.testmod(verbose="-v" in sys.argv)
        if failures:
            sys.exit(1)
        print(f"All {total} doctests passed.")
    else:
        _run_example()
