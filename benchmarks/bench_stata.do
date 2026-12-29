* Independent StataNow 19.5 SE Reference Oracle & Benchmark for qaly-rs
*
* Uses strictly built-in Stata 19.5 SE commands (tobit, import delimited, timer, file)
* and Mata (optimize() BFGS with exact analytical gradients, EM warm-start, LU/invsym,
* rgamma/rbeta) — zero external SSC packages required.
*
* Implements from primary-source equations in docs/MATH_SPEC.md (matching benchmarks/bench_python.py):
*   1. Reference checks: Multi-country EQ-5D-5L scoring (US Pickard 2019, UK Devlin 2018,
*      DE Ludwig 2018), continuous exponential discounted QALY AUC, 20-group abridged period
*      life table (Chiang Classic & Silcocks SEs), and GBD 2010 normative life table.
*   2. ALDVMM 3-component mixture MLE on parity.csv (N=2,000) + built-in Stata tobit baseline.
*   3. ALDVMM 3-component mixture MLE on scale.csv (N=25,000).
*   4. Batch EQ-5D-5L scoring on eq5d_states.csv (3,125 canonical states).
*   5. GBD 20-age x 50-cause deterministic YLL/YLD/DALY + 10,000-draw Monte Carlo UIs on daly_20x50.csv.
*
* Writes clean valid JSON to benchmarks/stata_results.json via Stata `file open` / `file write`.

clear all
set more off
set seed 42
timer clear
set type double

* Ensure working directory is repo root whether invoked from repo root or benchmarks/
capture confirm file "benchmarks/data/parity.csv"
if _rc != 0 {
    capture confirm file "data/parity.csv"
    if _rc == 0 {
        cd ".."
    }
}

* ---------------------------------------------------------------------------
* Mata library: Numerical primitives, EQ-5D-5L, Life Table, ALDVMM MLE, GBD DALY, JSON
* ---------------------------------------------------------------------------
mata:
mata set matastrict off

struct AldvmmData {
    real colvector y
    real matrix X
    real matrix W
    real colvector idx_lo
    real colvector idx_in
    real colvector idx_hi
    real scalar C
    real scalar p
    real scalar q
    real scalar K
    real scalar psi1
    real scalar psi2
    real scalar ymax
}

struct AldvmmResult {
    real scalar n_obs
    real scalar n_components
    real scalar n_params
    real scalar converged
    real scalar em_iterations
    real scalar bfgs_iterations
    real scalar grad_inf_norm
    real scalar log_likelihood
    real scalar aic
    real scalar bic
    real rowvector theta
    real matrix betas
    real rowvector log_sigmas
    real rowvector sigmas
    real matrix deltas
    real rowvector se_hessian
    real rowvector se_sandwich
    real rowvector se_sandwich_dof
    real scalar fitted_mean
    real rowvector fitted_first_10
}

real colvector row_lse(real matrix M) {
    real colvector mx
    mx = rowmax(M)
    return(mx :+ ln(rowsum(exp(M :- mx))))
}

real matrix clamp_elem(real matrix M, real scalar lo, real scalar hi) {
    real matrix R
    R = M
    R = R :+ (lo :- R) :* (R :< lo)
    R = R :+ (hi :- R) :* (R :> hi)
    return(R)
}

real scalar sorted_quantile_type7(real colvector sx, real scalar prob) {
    real scalar r, h, j, f, j_hi
    r = rows(sx)
    if (r <= 0) return(.)
    if (r == 1) return(sx[1])
    h = prob * (r - 1)
    j = floor(h)
    f = h - j
    j_hi = min((j + 1, r - 1))
    return((1 - f) * sx[j + 1] + f * sx[j_hi + 1])
}

real scalar quantile_type7(real colvector x, real scalar prob) {
    return(sorted_quantile_type7(sort(x, 1), prob))
}

real scalar median_rowvec(real rowvector v) {
    return(quantile_type7(v', 0.5))
}

string scalar json_num(real scalar x) {
    string scalar s
    if (missing(x)) return("null")
    if (abs(x) == 0) return("0")
    s = strtrim(strofreal(x, "%24.17g"))
    if (substr(s, 1, 1) == ".") {
        s = "0" + s
    }
    else if (substr(s, 1, 2) == "-.") {
        s = "-0." + substr(s, 3, .)
    }
    if (substr(s, strlen(s), 1) == ".") {
        s = s + "0"
    }
    return(s)
}

string scalar json_bool(real scalar b) {
    if (b) return("true")
    return("false")
}

string scalar json_str(string scalar s) {
    string scalar out
    out = subinstr(s, "\", "\\", .)
    out = subinstr(out, char(34), "\" + char(34), .)
    out = subinstr(out, char(10), "\n", .)
    out = subinstr(out, char(13), "\r", .)
    out = subinstr(out, char(9), "\t", .)
    return(char(34) + out + char(34))
}

string scalar json_vec_inline(real rowvector v) {
    string scalar s
    real scalar i, n
    n = cols(v)
    s = "["
    for (i = 1; i <= n; i++) {
        if (i > 1) s = s + ", "
        s = s + json_num(v[i])
    }
    return(s + "]")
}

_JSON_CAP = 1024
_JSON_LEN = 0
_JSON_LINES = J(_JSON_CAP, 1, "")

void json_append(string scalar line) {
    external string colvector _JSON_LINES
    external real scalar _JSON_LEN
    external real scalar _JSON_CAP
    if (_JSON_LEN >= _JSON_CAP) {
        _JSON_CAP = _JSON_CAP * 2
        _JSON_LINES = _JSON_LINES \ J(_JSON_CAP - rows(_JSON_LINES), 1, "")
    }
    _JSON_LEN = _JSON_LEN + 1
    _JSON_LINES[_JSON_LEN] = line
}

void json_append_vec(string scalar indent, string scalar key, real rowvector v, real scalar trailing_comma) {
    real scalar i, n
    string scalar suf
    n = cols(v)
    json_append(indent + json_str(key) + ": [")
    for (i = 1; i <= n; i++) {
        suf = (i < n ? "," : "")
        json_append(indent + "  " + json_num(v[i]) + suf)
    }
    suf = (trailing_comma ? "," : "")
    json_append(indent + "]" + suf)
}

void json_append_mat(string scalar indent, string scalar key, real matrix M, real scalar trailing_comma) {
    real scalar r, nr
    string scalar suf
    nr = rows(M)
    json_append(indent + json_str(key) + ": [")
    for (r = 1; r <= nr; r++) {
        suf = (r < nr ? "," : "")
        json_append(indent + "  " + json_vec_inline(M[r, .]) + suf)
    }
    suf = (trailing_comma ? "," : "")
    json_append(indent + "]" + suf)
}

// ---------------------------------------------------------------------------
// 1. EQ-5D-5L Tariffs, QALY Trapezoidal Integration, Life Table & GBD 2010
// ---------------------------------------------------------------------------

real matrix eq5d_tariff_matrix(string scalar country) {
    if (country == "US") {
        return((
            0.000, 0.096, 0.122, 0.237, 0.322 \
            0.000, 0.089, 0.107, 0.220, 0.261 \
            0.000, 0.068, 0.101, 0.255, 0.255 \
            0.000, 0.060, 0.098, 0.318, 0.414 \
            0.000, 0.057, 0.123, 0.299, 0.321
        ))
    }
    if (country == "UK") {
        return((
            0.000, 0.058, 0.076, 0.207, 0.274 \
            0.000, 0.050, 0.080, 0.164, 0.203 \
            0.000, 0.050, 0.063, 0.162, 0.184 \
            0.000, 0.063, 0.084, 0.276, 0.335 \
            0.000, 0.078, 0.104, 0.285, 0.289
        ))
    }
    // DE (Ludwig et al. 2018)
    return((
        0.000, 0.026, 0.042, 0.139, 0.224 \
        0.000, 0.050, 0.056, 0.169, 0.260 \
        0.000, 0.036, 0.049, 0.129, 0.209 \
        0.000, 0.057, 0.109, 0.404, 0.612 \
        0.000, 0.030, 0.082, 0.244, 0.356
    ))
}

real colvector score_eq5d5l_mat(real matrix levels, string scalar country) {
    real matrix dec
    real colvector total_dec
    real scalar n
    dec = eq5d_tariff_matrix(country)
    n = rows(levels)
    total_dec = dec[1, levels[., 1]]' :+ dec[2, levels[., 2]]' :+ dec[3, levels[., 3]]' :+ dec[4, levels[., 4]]' :+ dec[5, levels[., 5]]'
    return(J(n, 1, 1) :- total_dec)
}

real scalar compute_qaly_trap(real rowvector times, real rowvector utils, real scalar rate) {
    real scalar m, k, dt, rho, t0, u0, du, z, phi1, psi2, acc
    m = cols(times)
    acc = 0
    if (rate == 0) {
        for (k = 1; k <= m - 1; k++) {
            acc = acc + 0.5 * (utils[k] + utils[k + 1]) * (times[k + 1] - times[k])
        }
        return(acc)
    }
    rho = ln(1 + rate)
    for (k = 1; k <= m - 1; k++) {
        dt = times[k + 1] - times[k]
        t0 = times[k]
        u0 = utils[k]
        du = utils[k + 1] - utils[k]
        z = -rho * dt
        if (abs(z) < 0.1) {
            phi1 = 1 + z * (0.5 + z * (1/6 + z * (1/24 + z * (1/120 + z * (1/720 + z * (1/5040 + z * (1/40320 + z/362880)))))))
            psi2 = 0.5 + z * (1/3 + z * (1/8 + z * (1/30 + z * (1/144 + z * (1/840 + z * (1/5760 + z * (1/45360 + z/403200)))))))
        }
        else {
            phi1 = expm1(z) / z
            psi2 = (z * exp(z) - expm1(z)) / (z * z)
        }
        acc = acc + exp(-rho * t0) * dt * (u0 * phi1 + du * psi2)
    }
    return(acc)
}

real colvector gbd2010_interp(real colvector ages) {
    real colvector knots_x, knots_ex, out
    real scalar n, i, a, k, nk, frac
    knots_x = (0 \ 1 \ 5 \ 10 \ 15 \ 20 \ 25 \ 30 \ 35 \ 40 \ 45 \ 50 \ 55 \ 60 \ 65 \ 70 \ 75 \ 80 \ 85 \ 90 \ 95 \ 100 \ 105)
    knots_ex = (86.02 \ 85.21 \ 81.25 \ 76.27 \ 71.29 \ 66.35 \ 61.40 \ 56.46 \ 51.53 \ 46.64 \ 41.79 \ 37.05 \ 32.38 \ 27.81 \ 23.29 \ 18.93 \ 14.80 \ 10.99 \ 7.61 \ 5.05 \ 3.31 \ 2.23 \ 1.56)
    nk = rows(knots_x)
    n = rows(ages)
    out = J(n, 1, 0)
    for (i = 1; i <= n; i++) {
        a = ages[i]
        if (a <= knots_x[1]) {
            out[i] = knots_ex[1]
        }
        else if (a >= knots_x[nk]) {
            out[i] = knots_ex[nk]
        }
        else {
            for (k = 1; k <= nk - 1; k++) {
                if (a >= knots_x[k] & a <= knots_x[k + 1]) {
                    frac = (a - knots_x[k]) / (knots_x[k + 1] - knots_x[k])
                    out[i] = knots_ex[k] + frac * (knots_ex[k + 1] - knots_ex[k])
                    break
                }
            }
        }
    }
    return(out)
}

void build_abridged_lt(
    real colvector pops,
    real colvector deaths,
    real scalar radix,
    real scalar silcocks,
    real rowvector out_qx,
    real rowvector out_lx,
    real rowvector out_Lx,
    real rowvector out_Tx,
    real rowvector out_ex,
    real rowvector out_se_ex
) {
    real scalar ng, i, var_e_omega, var_e
    real colvector widths, mx, ax, qx, lx, dx, Lx, Tx, ex, var_qx, se_ex, w

    ng = rows(pops)
    widths = (1 \ 4 \ J(ng - 3, 1, 5) \ .)
    mx = deaths :/ pops
    ax = J(ng, 1, 2.5)
    ax[1] = (mx[1] < 0.107 ? 0.07 + 1.7 * mx[1] : 0.330)
    ax[2] = 1.50
    ax[ng] = 1 / mx[ng]

    qx = J(ng, 1, 0)
    for (i = 1; i <= ng - 1; i++) {
        qx[i] = (widths[i] * mx[i]) / (1 + (widths[i] - ax[i]) * mx[i])
        if (qx[i] < 0) qx[i] = 0
        if (qx[i] > 1) qx[i] = 1
    }
    qx[ng] = 1

    lx = J(ng, 1, 0)
    dx = J(ng, 1, 0)
    lx[1] = radix
    for (i = 1; i <= ng; i++) {
        dx[i] = lx[i] * qx[i]
        if (i < ng) {
            lx[i + 1] = max((0, lx[i] - dx[i]))
        }
    }

    Lx = J(ng, 1, 0)
    for (i = 1; i <= ng - 1; i++) {
        Lx[i] = widths[i] * lx[i + 1] + ax[i] * dx[i]
    }
    Lx[ng] = lx[ng] * ax[ng]

    Tx = J(ng, 1, 0)
    Tx[ng] = Lx[ng]
    for (i = ng - 1; i >= 1; i--) {
        Tx[i] = Tx[i + 1] + Lx[i]
    }
    ex = Tx :/ lx

    var_qx = J(ng, 1, 0)
    for (i = 1; i <= ng - 1; i++) {
        if (deaths[i] > 0) {
            var_qx[i] = (qx[i] * qx[i] * (1 - qx[i])) / deaths[i]
        }
    }
    var_e_omega = (silcocks & deaths[ng] > 0 & mx[ng] > 0) ? (1 / (deaths[ng] * mx[ng] * mx[ng])) : 0

    se_ex = J(ng, 1, 0)
    se_ex[ng] = sqrt(var_e_omega)
    for (i = 1; i <= ng - 1; i++) {
        w = (widths[i .. (ng - 1)] :- ax[i .. (ng - 1)]) :+ ex[(i + 1) .. ng]
        var_e = (sum((lx[i .. (ng - 1)] :^ 2) :* (w :^ 2) :* var_qx[i .. (ng - 1)]) + (lx[ng] ^ 2) * var_e_omega) / (lx[i] ^ 2)
        if (var_e < 0) var_e = 0
        se_ex[i] = sqrt(var_e)
    }

    out_qx = qx'
    out_lx = lx'
    out_Lx = Lx'
    out_Tx = Tx'
    out_ex = ex'
    out_se_ex = se_ex'
}

// ---------------------------------------------------------------------------
// 2. ALDVMM 3-Component Mixture MLE (EM Warm-Start + Mata optimize BFGS + Sandwich)
// ---------------------------------------------------------------------------

void log_cdf_imr_lower(real matrix z, real matrix lf, real matrix lam) {
    real matrix lpdf, diff
    lf = lnnormal(z)
    lpdf = -0.5 * ln(2 * pi()) :- 0.5 :* (z :* z)
    diff = clamp_elem(lpdf :- lf, -700, 700)
    lam = exp(diff)
}

void log_sf_imr_upper(real matrix z, real matrix lf, real matrix lam) {
    real matrix lpdf, diff
    lf = lnnormal(-z)
    lpdf = -0.5 * ln(2 * pi()) :- 0.5 :* (z :* z)
    diff = clamp_elem(lpdf :- lf, -700, 700)
    lam = exp(diff)
}

void aldvmm_eval_core(
    real rowvector theta,
    struct AldvmmData scalar D,
    real scalar need_scores,
    real scalar ll,
    real rowvector grad,
    real matrix scores
) {
    real scalar C, p, q, K, n, comp, m, off, eta_min, eta_max, hl2pi
    real matrix betas, deltas, nu, log_pi, pi, mu, log_f, d_mu, d_eta
    real matrix z1, z, z2, lf, lam, log_joint, gamma, g_mu, g_eta, diff_pi
    real rowvector log_sigmas, sigmas, inv_sigmas
    real colvector ell_i

    C = D.C
    p = D.p
    q = D.q
    K = D.K
    n = rows(D.y)
    hl2pi = 0.5 * ln(2 * pi())
    eta_min = ln(1e-4)
    eta_max = ln(1e2)

    if (missing(theta)) {
        ll = .
        grad = J(1, K, 0)
        return
    }

    betas = rowshape(theta[1 .. C * p], C)
    log_sigmas = theta[(C * p + 1) .. (C * p + C)]
    if (min(log_sigmas) < eta_min | max(log_sigmas) > eta_max) {
        ll = .
        grad = J(1, K, 0)
        return
    }
    if (C > 1) {
        deltas = rowshape(theta[(C * p + C + 1) .. K], C - 1)
    }
    else {
        deltas = J(0, q, 0)
    }

    sigmas = exp(log_sigmas)
    inv_sigmas = 1 :/ sigmas

    if (C == 1) {
        log_pi = J(n, 1, 0)
        pi = J(n, 1, 1)
    }
    else {
        nu = (D.W * deltas', J(n, 1, 0))
        log_pi = nu :- row_lse(nu)
        pi = exp(log_pi)
    }

    mu = D.X * betas'
    log_f = J(n, C, 0)
    d_mu = J(n, C, 0)
    d_eta = J(n, C, 0)
    lf = J(0, 0, 0)
    lam = J(0, 0, 0)

    if (length(D.idx_lo) > 0) {
        z1 = (D.psi1 :- mu[D.idx_lo, .]) :* inv_sigmas
        log_cdf_imr_lower(z1, lf, lam)
        log_f[D.idx_lo, .] = lf
        d_mu[D.idx_lo, .] = -lam :* inv_sigmas
        d_eta[D.idx_lo, .] = -z1 :* lam
    }
    if (length(D.idx_in) > 0) {
        z = (D.y[D.idx_in] :- mu[D.idx_in, .]) :* inv_sigmas
        log_f[D.idx_in, .] = -log_sigmas :- hl2pi :- 0.5 :* (z :* z)
        d_mu[D.idx_in, .] = z :* inv_sigmas
        d_eta[D.idx_in, .] = (z :* z) :- 1
    }
    if (length(D.idx_hi) > 0) {
        z2 = (D.psi2 :- mu[D.idx_hi, .]) :* inv_sigmas
        log_sf_imr_upper(z2, lf, lam)
        log_f[D.idx_hi, .] = lf
        d_mu[D.idx_hi, .] = lam :* inv_sigmas
        d_eta[D.idx_hi, .] = z2 :* lam
    }

    log_joint = log_pi :+ log_f
    ell_i = row_lse(log_joint)
    ll = sum(ell_i)
    gamma = exp(log_joint :- ell_i)

    g_mu = gamma :* d_mu
    g_eta = gamma :* d_eta

    if (need_scores) {
        scores = J(n, K, 0)
        for (comp = 1; comp <= C; comp++) {
            scores[., ((comp - 1) * p + 1) .. (comp * p)] = g_mu[., comp] :* D.X
        }
        scores[., (C * p + 1) .. (C * p + C)] = g_eta
        if (C > 1) {
            for (m = 1; m <= C - 1; m++) {
                off = C * p + C + (m - 1) * q
                scores[., (off + 1) .. (off + q)] = (gamma[., m] :- pi[., m]) :* D.W
            }
        }
        grad = colsum(scores)
    }
    else {
        grad = J(1, K, 0)
        grad[1 .. (C * p)] = rowshape(g_mu' * D.X, 1)
        grad[(C * p + 1) .. (C * p + C)] = colsum(g_eta)
        if (C > 1) {
            diff_pi = gamma[., 1 .. (C - 1)] :- pi[., 1 .. (C - 1)]
            grad[(C * p + C + 1) .. K] = rowshape(diff_pi' * D.W, 1)
        }
    }
}

void aldvmm_d1(
    real scalar todo,
    real rowvector theta,
    struct AldvmmData scalar D,
    real scalar lnf,
    real rowvector g,
    real matrix H
) {
    pragma unused todo
    pragma unused H
    real matrix dummy
    dummy = J(0, 0, 0)
    aldvmm_eval_core(theta, D, 0, lnf, g, dummy)
}

real rowvector aldvmm_init(struct AldvmmData scalar D, real scalar restart_idx) {
    real scalar n, p, q, C, comp, lo, hi, s_ols, sig, span, g_mean, frac, loc
    real colvector beta_ols, ord, sub, b_c, resid
    real matrix betas, deltas, xtx, xty
    real rowvector log_sigmas

    n = rows(D.y)
    p = D.p
    q = D.q
    C = D.C

    beta_ols = qrsolve(D.X, D.y)
    resid = D.y - D.X * beta_ols
    s_ols = sqrt(mean(resid :* resid))
    if (s_ols < 0.05) s_ols = 0.05
    if (s_ols > 0.5) s_ols = 0.5

    ord = order(D.y, 1)
    betas = J(C, p, 0)
    log_sigmas = J(1, C, 0)
    deltas = J(max((C - 1, 0)), q, 0)

    if (restart_idx == 0) {
        for (comp = 1; comp <= C; comp++) {
            lo = floor(((comp - 1) * n) / C) + 1
            hi = floor((comp * n) / C)
            if (hi < lo) hi = lo
            if (hi > n) hi = n
            sub = ord[lo .. hi]
            if (length(sub) >= p + 5) {
                xtx = quadcross(D.X[sub, .], D.X[sub, .]) + 1e-3 * I(p)
                xty = quadcross(D.X[sub, .], D.y[sub])
                b_c = lusolve(xtx, xty)
            }
            else {
                b_c = beta_ols
                b_c[1] = b_c[1] + mean(D.y[sub]) - mean(D.y)
            }
            resid = D.y[sub] - D.X[sub, .] * b_c
            sig = sqrt(variance(resid))
            if (sig < 0.4 * s_ols) sig = 0.4 * s_ols
            if (sig < 0.03) sig = 0.03
            if (sig > 1.0) sig = 1.0
            betas[comp, .] = b_c'
            log_sigmas[comp] = ln(sig)
        }
    }
    else {
        span = max(D.y) - min(D.y)
        if (span < 0.2) span = 0.2
        g_mean = mean(D.y)
        for (comp = 1; comp <= C; comp++) {
            frac = (comp - 0.5) / C
            loc = min(D.y) + frac * span + 0.1 * span * rnormal(1, 1, 0, 1)
            b_c = beta_ols
            b_c[1] = b_c[1] + loc - g_mean
            if (p > 1) {
                b_c[2 .. p] = b_c[2 .. p] :* (1 :+ 0.25 * rnormal(p - 1, 1, 0, 1)) :+ 0.05 * s_ols * rnormal(p - 1, 1, 0, 1)
            }
            sig = (0.35 + 0.85 * runiform(1, 1)) * s_ols
            if (sig < 0.03) sig = 0.03
            if (sig > 1.0) sig = 1.0
            betas[comp, .] = b_c'
            log_sigmas[comp] = ln(sig)
        }
        if (C > 1) {
            deltas = 0.15 * rnormal(C - 1, q, 0, 1)
        }
    }

    if (C > 1) {
        return((rowshape(betas, 1), log_sigmas, rowshape(deltas, 1)))
    }
    return((rowshape(betas, 1), log_sigmas))
}

real rowvector aldvmm_em_warm(
    struct AldvmmData scalar D,
    real rowvector theta_init,
    real scalar max_iter,
    real scalar tol,
    real scalar out_iters
) {
    real scalar C, p, q, K, n, hl2pi, prev_ll, curr_ll, it, comp, var_new, sig_new, d_len, irls_it, m, r
    real matrix betas, deltas, y_tilde, v_tilde, log_f, nu, log_pi, pi, mu
    real matrix z1, z, z2, lf, lam, vf, mask, inv_z2, log_joint, gamma, wx, xtx, h_d, blk, step_m
    real rowvector log_sigmas, sigmas, inv_sigmas, n_eff, g_d
    real colvector ell_i, g, xty, b_new, resid, wt

    C = D.C
    p = D.p
    q = D.q
    K = D.K
    n = rows(D.y)
    hl2pi = 0.5 * ln(2 * pi())

    betas = rowshape(theta_init[1 .. C * p], C)
    log_sigmas = theta_init[(C * p + 1) .. (C * p + C)]
    if (C > 1) {
        deltas = rowshape(theta_init[(C * p + C + 1) .. K], C - 1)
    }
    else {
        deltas = J(0, q, 0)
    }

    prev_ll = .
    y_tilde = J(n, C, 0)
    v_tilde = J(n, C, 0)
    log_f = J(n, C, 0)
    lf = J(0, 0, 0)
    lam = J(0, 0, 0)
    out_iters = 0

    for (it = 1; it <= max_iter; it++) {
        out_iters = it
        log_sigmas = clamp_elem(log_sigmas, ln(1e-4), ln(1e2))
        sigmas = exp(log_sigmas)
        inv_sigmas = 1 :/ sigmas

        if (C == 1) {
            log_pi = J(n, 1, 0)
            pi = J(n, 1, 1)
        }
        else {
            nu = (D.W * deltas', J(n, 1, 0))
            log_pi = nu :- row_lse(nu)
            pi = exp(log_pi)
        }
        mu = D.X * betas'

        if (length(D.idx_lo) > 0) {
            z1 = (D.psi1 :- mu[D.idx_lo, .]) :* inv_sigmas
            log_cdf_imr_lower(z1, lf, lam)
            log_f[D.idx_lo, .] = lf
            y_tilde[D.idx_lo, .] = mu[D.idx_lo, .] :- sigmas :* lam
            vf = 1 :- lam :* (z1 :+ lam)
            vf = vf :* (vf :> 0)
            mask = (z1 :< -20)
            inv_z2 = mask :* (1 :/ (z1 :* z1))
            vf = mask :* (inv_z2 :* (1 :- 6 :* inv_z2)) :+ (1 :- mask) :* vf
            vf = vf :* (vf :> 0)
            v_tilde[D.idx_lo, .] = (sigmas :* sigmas) :* vf
        }
        if (length(D.idx_in) > 0) {
            z = (D.y[D.idx_in] :- mu[D.idx_in, .]) :* inv_sigmas
            log_f[D.idx_in, .] = -log_sigmas :- hl2pi :- 0.5 :* (z :* z)
            y_tilde[D.idx_in, .] = D.y[D.idx_in] * J(1, C, 1)
            v_tilde[D.idx_in, .] = J(length(D.idx_in), C, 0)
        }
        if (length(D.idx_hi) > 0) {
            z2 = (D.psi2 :- mu[D.idx_hi, .]) :* inv_sigmas
            log_sf_imr_upper(z2, lf, lam)
            log_f[D.idx_hi, .] = lf
            y_tilde[D.idx_hi, .] = mu[D.idx_hi, .] :+ sigmas :* lam
            vf = 1 :+ lam :* (z2 :- lam)
            vf = vf :* (vf :> 0)
            mask = (z2 :> 20)
            inv_z2 = mask :* (1 :/ (z2 :* z2))
            vf = mask :* (inv_z2 :* (1 :- 6 :* inv_z2)) :+ (1 :- mask) :* vf
            vf = vf :* (vf :> 0)
            v_tilde[D.idx_hi, .] = (sigmas :* sigmas) :* vf
        }

        log_joint = log_pi :+ log_f
        ell_i = row_lse(log_joint)
        curr_ll = sum(ell_i)
        gamma = exp(log_joint :- ell_i)

        if (it >= 6 & !missing(prev_ll)) {
            if (abs(curr_ll - prev_ll) / (1 + abs(prev_ll)) < tol) break
        }
        prev_ll = curr_ll

        n_eff = colsum(gamma)
        for (comp = 1; comp <= C; comp++) {
            if (n_eff[comp] < max((p + 1, 1e-6 * n))) continue
            g = gamma[., comp]
            wx = D.X :* g
            xtx = quadcross(wx, D.X) + 1e-6 * I(p)
            xty = quadcross(wx, y_tilde[., comp])
            b_new = lusolve(xtx, xty)
            betas[comp, .] = b_new'
            resid = y_tilde[., comp] - D.X * b_new
            var_new = sum(g :* (resid :* resid :+ v_tilde[., comp])) / n_eff[comp]
            if (var_new < 0) var_new = 0
            sig_new = sqrt(var_new)
            if (sig_new < 1e-4) sig_new = 1e-4
            if (sig_new > 1e2) sig_new = 1e2
            log_sigmas[comp] = ln(sig_new)
        }

        if (C > 1) {
            d_len = (C - 1) * q
            for (irls_it = 1; irls_it <= 2; irls_it++) {
                nu = (D.W * deltas', J(n, 1, 0))
                log_pi = nu :- row_lse(nu)
                pi = exp(log_pi)
                g_d = rowshape((gamma[., 1 .. (C - 1)] :- pi[., 1 .. (C - 1)])' * D.W, 1)
                if (max(abs(g_d)) < 1e-10) break
                h_d = J(d_len, d_len, 0)
                for (m = 1; m <= C - 1; m++) {
                    for (r = m; r <= C - 1; r++) {
                        if (m == r) wt = pi[., m] :* (1 :- pi[., m])
                        else wt = -pi[., m] :* pi[., r]
                        blk = quadcross(D.W :* wt, D.W)
                        h_d[((m - 1) * q + 1) .. (m * q), ((r - 1) * q + 1) .. (r * q)] = blk
                        if (r > m) {
                            h_d[((r - 1) * q + 1) .. (r * q), ((m - 1) * q + 1) .. (m * q)] = blk'
                        }
                    }
                }
                h_d = h_d + 1e-6 * I(d_len)
                step_m = rowshape(lusolve(h_d, g_d')', C - 1)
                deltas = clamp_elem(deltas + step_m, -30, 30)
            }
        }
    }

    if (C > 1) {
        return((rowshape(betas, 1), log_sigmas, rowshape(deltas, 1)))
    }
    return((rowshape(betas, 1), log_sigmas))
}

real rowvector aldvmm_canonicalize(real rowvector theta, struct AldvmmData scalar D) {
    real scalar C, p, q, K
    real matrix betas, deltas, full_deltas, deltas_new, betas_new
    real rowvector log_sigmas, ls_new, ref
    real colvector x_bar, mean_mu, perm

    C = D.C
    if (C <= 1) return(theta)
    p = D.p
    q = D.q
    K = D.K
    betas = rowshape(theta[1 .. C * p], C)
    log_sigmas = theta[(C * p + 1) .. (C * p + C)]
    deltas = rowshape(theta[(C * p + C + 1) .. K], C - 1)
    x_bar = mean(D.X)'
    mean_mu = betas * x_bar
    perm = order(mean_mu, 1)
    betas_new = betas[perm, .]
    ls_new = log_sigmas[1, perm]
    full_deltas = (deltas \ J(1, q, 0))
    ref = full_deltas[perm[C], .]
    deltas_new = full_deltas[perm[1 .. (C - 1)], .] :- ref
    return((rowshape(betas_new, 1), ls_new, rowshape(deltas_new, 1)))
}

real colvector aldvmm_expected_utility(real rowvector theta, struct AldvmmData scalar D) {
    real scalar C, p, K, n
    real matrix betas, deltas, nu, pi, mu, z1, z2, cdf1, pdf1, cdf2, sf2, pdf2, diff_cdf, e_c
    real rowvector log_sigmas, sigmas
    C = D.C
    p = D.p
    K = D.K
    n = rows(D.y)
    betas = rowshape(theta[1 .. C * p], C)
    log_sigmas = theta[(C * p + 1) .. (C * p + C)]
    sigmas = exp(log_sigmas)
    if (C == 1) {
        pi = J(n, 1, 1)
    }
    else {
        deltas = rowshape(theta[(C * p + C + 1) .. K], C - 1)
        nu = (D.W * deltas', J(n, 1, 0))
        pi = exp(nu :- row_lse(nu))
    }
    mu = D.X * betas'
    z1 = (D.psi1 :- mu) :/ sigmas
    z2 = (D.psi2 :- mu) :/ sigmas
    cdf1 = normal(z1)
    pdf1 = normalden(z1)
    cdf2 = normal(z2)
    sf2 = normal(-z2)
    pdf2 = normalden(z2)
    diff_cdf = cdf2 :- cdf1
    diff_cdf = diff_cdf :* (diff_cdf :> 0)
    e_c = D.psi1 :* cdf1 :+ D.ymax :* sf2 :+ mu :* diff_cdf :+ sigmas :* (pdf1 :- pdf2)
    return(rowsum(pi :* e_c))
}

struct AldvmmData scalar make_aldvmm_data() {
    struct AldvmmData scalar D
    real matrix M
    real scalar n, tol_bd
    M = st_data(., ("y", "x1", "x2", "x3", "w1", "w2"))
    n = rows(M)
    D.y = M[., 1]
    D.X = (J(n, 1, 1), M[., (2, 3, 4)])
    D.W = (J(n, 1, 1), M[., (5, 6)])
    D.C = 3
    D.p = 4
    D.q = 3
    D.K = 21
    D.psi1 = -0.573
    D.psi2 = 0.943
    D.ymax = 1.0
    tol_bd = 1e-10
    D.idx_lo = selectindex(D.y :<= D.psi1 + tol_bd)
    if (abs(D.ymax - D.psi2) > tol_bd) {
        if (sum((D.y :> D.psi2 + tol_bd) :& (D.y :< D.ymax - tol_bd)) > 0) {
            _error(3498, "Observation strictly inside structural gap (psi2, ymax)")
        }
        D.idx_hi = selectindex(D.y :>= D.ymax - tol_bd)
        D.idx_in = selectindex((D.y :> D.psi1 + tol_bd) :& (D.y :<= D.psi2 + tol_bd))
    }
    else {
        D.idx_hi = selectindex(D.y :>= D.psi2 - tol_bd)
        D.idx_in = selectindex((D.y :> D.psi1 + tol_bd) :& (D.y :< D.psi2 - tol_bd))
    }
    return(D)
}

real matrix aldvmm_hessian_obs(real rowvector th_vec, struct AldvmmData scalar D) {
    real scalar eps_cbrt, hj, j, dum
    real rowvector gp, gm, th_p, th_m
    real matrix h_raw, dummy

    eps_cbrt = epsilon(1)^(1/3)
    h_raw = J(D.K, D.K, 0)
    gp = J(1, D.K, 0)
    gm = gp
    dummy = J(0, 0, 0)
    dum = 0
    for (j = 1; j <= D.K; j++) {
        hj = eps_cbrt * max((1, abs(th_vec[j])))
        th_p = th_vec
        th_m = th_vec
        th_p[j] = th_p[j] + hj
        th_m[j] = th_m[j] - hj
        aldvmm_eval_core(th_p, D, 0, dum, gp, dummy)
        aldvmm_eval_core(th_m, D, 0, dum, gm, dummy)
        h_raw[., j] = -(gp - gm)' / (2 * hj)
    }
    return(0.5 * (h_raw + h_raw'))
}

struct AldvmmResult scalar fit_aldvmm_mata(real scalar n_restarts) {
    struct AldvmmData scalar D
    struct AldvmmResult scalar R
    real scalar r_idx, rc, best_ll, ll_r, em_it, best_em, best_bfgs, best_conv
    real scalar ll, ll_cand, g_norm, ll_tol, nr_step, a_idx, alpha, accepted, n
    real rowvector th0, th_em, th_hat, th_cand, best_th, grad, grad_cand, delta, alphas
    real matrix scores, h_try, h_obs, j_meat, vcov_h, vcov_sw, vcov_sw_dof, dummy
    real colvector fitted
    transmorphic S

    D = make_aldvmm_data()
    n = rows(D.y)
    em_it = 0
    best_em = 0
    best_bfgs = 0
    best_conv = 0
    ll = 0
    ll_cand = 0
    grad = J(1, D.K, 0)
    grad_cand = grad
    scores = J(0, 0, 0)
    dummy = J(0, 0, 0)
    best_ll = .
    best_th = J(1, D.K, 0)

    for (r_idx = 0; r_idx < n_restarts; r_idx++) {
        th0 = aldvmm_init(D, r_idx)
        th_em = aldvmm_em_warm(D, th0, 150, 1e-7, em_it)
        S = optimize_init()
        optimize_init_evaluator(S, &aldvmm_d1())
        optimize_init_evaluatortype(S, "d1")
        optimize_init_which(S, "max")
        optimize_init_technique(S, "bfgs")
        optimize_init_argument(S, 1, D)
        optimize_init_params(S, th_em)
        optimize_init_conv_maxiter(S, 500)
        optimize_init_conv_ptol(S, 1e-11)
        optimize_init_conv_vtol(S, 1e-13)
        optimize_init_conv_nrtol(S, 1e-11)
        optimize_init_conv_warning(S, "off")
        optimize_init_tracelevel(S, "none")
        rc = _optimize(S)
        th_hat = optimize_result_params(S)
        ll_r = optimize_result_value(S)
        if (!missing(ll_r) & (missing(best_ll) | ll_r > best_ll + 1e-12)) {
            best_ll = ll_r
            best_th = th_hat
            best_em = em_it
            best_bfgs = optimize_result_iterations(S)
            best_conv = (rc == 0 & optimize_result_converged(S))
        }
    }

    th_hat = aldvmm_canonicalize(best_th, D)

    // Damped Newton-Raphson polish when BFGS stops above tight gradient norm
    aldvmm_eval_core(th_hat, D, 0, ll, grad, dummy)
    alphas = (1.0, 0.5, 0.25, 0.125)
    for (nr_step = 1; nr_step <= 4; nr_step++) {
        g_norm = max(abs(grad))
        if (missing(g_norm) | g_norm <= 1e-11) break
        h_try = aldvmm_hessian_obs(th_hat, D)
        delta = lusolve(h_try, grad')'
        if (missing(delta)) break
        accepted = 0
        ll_tol = 1e-11 * max((1, abs(ll)))
        for (a_idx = 1; a_idx <= cols(alphas); a_idx++) {
            alpha = alphas[a_idx]
            th_cand = th_hat + alpha * delta
            aldvmm_eval_core(th_cand, D, 0, ll_cand, grad_cand, dummy)
            if (!missing(ll_cand) & !missing(grad_cand) & ll_cand >= ll - ll_tol & max(abs(grad_cand)) < 0.9 * g_norm) {
                th_hat = th_cand
                ll = ll_cand
                grad = grad_cand
                accepted = 1
                break
            }
        }
        if (!accepted) break
    }

    th_hat = aldvmm_canonicalize(th_hat, D)
    aldvmm_eval_core(th_hat, D, 1, ll, grad, scores)

    h_obs = aldvmm_hessian_obs(th_hat, D)
    j_meat = quadcross(scores, scores)
    vcov_h = luinv(h_obs)
    vcov_sw = vcov_h * j_meat * vcov_h
    vcov_sw_dof = (n / (n - D.K)) * vcov_sw

    fitted = aldvmm_expected_utility(th_hat, D)

    R.n_obs = n
    R.n_components = D.C
    R.n_params = D.K
    R.converged = best_conv
    R.em_iterations = best_em
    R.bfgs_iterations = best_bfgs
    R.grad_inf_norm = max(abs(grad))
    R.log_likelihood = ll
    R.aic = -2 * ll + 2 * D.K
    R.bic = -2 * ll + D.K * ln(n)
    R.theta = th_hat
    R.betas = rowshape(th_hat[1 .. D.C * D.p], D.C)
    R.log_sigmas = th_hat[(D.C * D.p + 1) .. (D.C * D.p + D.C)]
    R.sigmas = exp(R.log_sigmas)
    R.deltas = rowshape(th_hat[(D.C * D.p + D.C + 1) .. D.K], D.C - 1)
    R.se_hessian = sqrt(clamp_elem(diagonal(vcov_h)', 0, 1e300))
    R.se_sandwich = sqrt(clamp_elem(diagonal(vcov_sw)', 0, 1e300))
    R.se_sandwich_dof = sqrt(clamp_elem(diagonal(vcov_sw_dof)', 0, 1e300))
    R.fitted_mean = mean(fitted)
    R.fitted_first_10 = fitted[1 .. min((10, n))]'
    return(R)
}

void json_write_aldvmm_fit(string scalar indent, struct AldvmmResult scalar R, real scalar trailing_comma) {
    json_append(indent + json_str("n_obs") + ": " + json_num(R.n_obs) + ",")
    json_append(indent + json_str("n_components") + ": " + json_num(R.n_components) + ",")
    json_append(indent + json_str("n_params") + ": " + json_num(R.n_params) + ",")
    json_append(indent + json_str("converged") + ": " + json_bool(R.converged) + ",")
    json_append(indent + json_str("em_iterations") + ": " + json_num(R.em_iterations) + ",")
    json_append(indent + json_str("bfgs_iterations") + ": " + json_num(R.bfgs_iterations) + ",")
    json_append(indent + json_str("grad_inf_norm") + ": " + json_num(R.grad_inf_norm) + ",")
    json_append(indent + json_str("log_likelihood") + ": " + json_num(R.log_likelihood) + ",")
    json_append(indent + json_str("aic") + ": " + json_num(R.aic) + ",")
    json_append(indent + json_str("bic") + ": " + json_num(R.bic) + ",")
    json_append_vec(indent, "theta", R.theta, 1)
    json_append_mat(indent, "betas", R.betas, 1)
    json_append_vec(indent, "log_sigmas", R.log_sigmas, 1)
    json_append_vec(indent, "sigmas", R.sigmas, 1)
    json_append_mat(indent, "deltas", R.deltas, 1)
    json_append_vec(indent, "std_errors_hessian", R.se_hessian, 1)
    json_append_vec(indent, "std_errors_sandwich", R.se_sandwich, 1)
    json_append_vec(indent, "std_errors_sandwich_dof", R.se_sandwich_dof, 1)
    json_append(indent + json_str("fitted_mean") + ": " + json_num(R.fitted_mean) + ",")
    json_append_vec(indent, "fitted_first_10", R.fitted_first_10, trailing_comma)
}
end

* ---------------------------------------------------------------------------
* Stage 1: Parity dataset load (Requirement 2) + Built-in Tobit baseline + ALDVMM MLE
* ---------------------------------------------------------------------------
import delimited using "benchmarks/data/parity.csv", clear

* Built-in Stata Tobit single-component censored baseline check on parity.csv
quietly tobit y x1 x2 x3, ll(-0.573) ul(0.943)
scalar _tobit_ll = e(ll)
scalar _tobit_n  = e(N)

* Timed ALDVMM 3-component mixture MLE on parity.csv (N=2,000, 5 restarts)
timer on 1
mata:
_PAR_FIT = fit_aldvmm_mata(5)
end
timer off 1
qui timer list 1
scalar _parity_ms = r(t1) * 1000

* ---------------------------------------------------------------------------
* Stage 2: Scale dataset ALDVMM MLE (N=25,000)
* ---------------------------------------------------------------------------
* Note: scale.csv has 25,000 obs x 6 vars (well under Stata SE's 5,000-var limit).
* 1 full 5-restart N=25,000 run takes ~16s on StataSE; capping repeats at 1 keeps total
* runtime cleanly under 60s without dropping or subsampling any rows.
import delimited using "benchmarks/data/scale.csv", clear
set seed 42

timer on 2
mata:
_SCALE_FIT = fit_aldvmm_mata(5)
end
timer off 2
qui timer list 2
scalar _scale_ms = r(t2) * 1000

* ---------------------------------------------------------------------------
* Stage 3: All 3,125 canonical EQ-5D-5L health states (benchmarks/data/eq5d_states.csv)
* ---------------------------------------------------------------------------
import delimited using "benchmarks/data/eq5d_states.csv", clear
mata:
_EQ_LEVELS = st_data(., ("mo", "sc", "ua", "pd", "ad"))
_EQ_RUNS_MS = J(1, 3, 0)
_EQ_SUM = J(3, 10, 0)

void run_eq5d_3125_once() {
    external real matrix _EQ_LEVELS, _EQ_SUM
    string rowvector eq_countries
    real scalar ci
    real colvector u
    eq_countries = ("US", "UK", "DE")
    for (ci = 1; ci <= 3; ci++) {
        u = score_eq5d5l_mat(_EQ_LEVELS, eq_countries[ci])
        _EQ_SUM[ci, 1] = rows(u)
        _EQ_SUM[ci, 2] = mean(u)
        _EQ_SUM[ci, 3] = sqrt(variance(u))
        _EQ_SUM[ci, 4] = min(u)
        _EQ_SUM[ci, 5] = quantile_type7(u, 0.25)
        _EQ_SUM[ci, 6] = quantile_type7(u, 0.50)
        _EQ_SUM[ci, 7] = quantile_type7(u, 0.75)
        _EQ_SUM[ci, 8] = max(u)
        _EQ_SUM[ci, 9] = mean(abs(u :- 1) :<= 1e-12)
        _EQ_SUM[ci, 10] = mean(u :< 0)
    }
}
end

forvalues r = 1/3 {
    timer clear 3
    timer on 3
    mata: run_eq5d_3125_once()
    timer off 3
    qui timer list 3
    mata: _EQ_RUNS_MS[`r'] = st_numscalar("r(t3)") * 1000
}

* ---------------------------------------------------------------------------
* Stage 4: GBD 20-age x 50-cause DALY + 10,000-draw Monte Carlo UIs
* ---------------------------------------------------------------------------
import delimited using "benchmarks/data/daly_20x50.csv", clear
sort age_index cause_id

mata:
_DALY_NUM = st_data(., ("cause_id", "age_index", "age_start", "default_ax", "population", "deaths", "deaths_se", "prevalence", "prevalence_se", "disability_weight", "disability_weight_se"))
_DALY_NAMES = st_sdata(., "cause_name")

_n_ages = 20
_n_causes = 50
_n_draws = 10000

_pop_m = colshape(_DALY_NUM[., 5], _n_causes)
_deaths_m = colshape(_DALY_NUM[., 6], _n_causes)
_deaths_se_m = colshape(_DALY_NUM[., 7], _n_causes)
_prev_m = colshape(_DALY_NUM[., 8], _n_causes)
_prev_se_m = colshape(_DALY_NUM[., 9], _n_causes)
_dw_m = colshape(_DALY_NUM[., 10], _n_causes)
_dw_se_m = colshape(_DALY_NUM[., 11], _n_causes)
_age_start_m = colshape(_DALY_NUM[., 3], _n_causes)[., 1]
_ax_m = colshape(_DALY_NUM[., 4], _n_causes)[., 1]
_rem_le = gbd2010_interp(_age_start_m :+ _ax_m)

_yll_det = _deaths_m :* _rem_le
_raw_w = _prev_m :* _dw_m
_s_raw = rowsum(_raw_w)
_dw_comb = -expm1(rowsum(log1p(-clamp_elem(_raw_w, 0, 1 - 1e-15))))
_kappa = J(_n_ages, 1, 1)
for (_ai = 1; _ai <= _n_ages; _ai++) {
    if (_s_raw[_ai] > 0) {
        _kval = _dw_comb[_ai] / _s_raw[_ai]
        if (_kval < 0) _kval = 0
        if (_kval > 1) _kval = 1
        _kappa[_ai] = _kval
    }
}
_yld_det = _pop_m :* _raw_w :* _kappa
_daly_det = _yll_det :+ _yld_det

_age_pop = _pop_m[., 1]
_total_pop = sum(_age_pop)
_total_yll = sum(_yll_det)
_total_yld = sum(_yld_det)
_total_daly = sum(_daly_det)
_total_crude_100k = 100000 * _total_daly / _total_pop

_cause_names = _DALY_NAMES[1 .. _n_causes]
_cause_ids = _DALY_NUM[1 .. _n_causes, 1]
_cause_yll = colsum(_yll_det)'
_cause_yld = colsum(_yld_det)'
_cause_daly = _cause_yll :+ _cause_yld
_cause_rate = 100000 * _cause_daly / _total_pop

// Precompute moment-matched Gamma/Beta parameters matching docs/MATH_SPEC.md Section 4.6
_d_pos = (_deaths_m :> 0) :& (_deaths_se_m :> 0)
_d_k = J(_n_ages, _n_causes, 1)
_d_th = J(_n_ages, _n_causes, 1)
for (_i = 1; _i <= _n_ages; _i++) {
    for (_j = 1; _j <= _n_causes; _j++) {
        if (_d_pos[_i, _j]) {
            _d_k[_i, _j] = (_deaths_m[_i, _j] / _deaths_se_m[_i, _j]) ^ 2
            _d_th[_i, _j] = (_deaths_se_m[_i, _j] ^ 2) / _deaths_m[_i, _j]
        }
    }
}

_p_act = (_prev_m :> 0) :& (_prev_m :< 1) :& (_prev_se_m :> 0)
_p_a = J(_n_ages, _n_causes, 1)
_p_b = J(_n_ages, _n_causes, 1)
for (_i = 1; _i <= _n_ages; _i++) {
    for (_j = 1; _j <= _n_causes; _j++) {
        if (_p_act[_i, _j]) {
            _pv = min((_prev_se_m[_i, _j] ^ 2, 0.99 * _prev_m[_i, _j] * (1 - _prev_m[_i, _j])))
            _pnu = _prev_m[_i, _j] * (1 - _prev_m[_i, _j]) / _pv - 1
            _p_a[_i, _j] = _prev_m[_i, _j] * _pnu
            _p_b[_i, _j] = (1 - _prev_m[_i, _j]) * _pnu
        }
    }
}

_dw_c = _dw_m[1, .]
_dw_se_c = _dw_se_m[1, .]
_dw_act = (_dw_c :> 0) :& (_dw_c :< 1) :& (_dw_se_c :> 0)
_dw_a = J(1, _n_causes, 1)
_dw_b = J(1, _n_causes, 1)
for (_j = 1; _j <= _n_causes; _j++) {
    if (_dw_act[_j]) {
        _dv = min((_dw_se_c[_j] ^ 2, 0.99 * _dw_c[_j] * (1 - _dw_c[_j])))
        _dnu = _dw_c[_j] * (1 - _dw_c[_j]) / _dv - 1
        _dw_a[_j] = _dw_c[_j] * _dnu
        _dw_b[_j] = (1 - _dw_c[_j]) * _dnu
    }
}

_DALY_RUNS_MS = J(1, 3, 0)
_MC_STATS = J(1, 10, 0)

void run_daly_mc_once() {
    external real scalar _n_draws, _n_ages, _n_causes
    external real matrix _d_pos, _d_k, _d_th, _deaths_m, _p_act, _p_a, _p_b, _prev_m
    external real rowvector _dw_act, _dw_a, _dw_b, _dw_c, _MC_STATS
    external real colvector _rem_le, _age_pop
    real colvector tot_yll_d, tot_yld_d, tot_daly_d, dwc_d, s_raw_d, kappa_d, a_yll, a_yld, v, sv
    real matrix d_draw, p_draw, rw_d, yll_cell, yld_cell
    real matrix c_yll_all, c_yld_all, c_daly_all, a_yll_all, a_yld_all, a_daly_all
    real rowvector dw_draw
    real scalar dr, idx, _sink

    tot_yll_d = J(_n_draws, 1, 0)
    tot_yld_d = J(_n_draws, 1, 0)
    c_yll_all = J(_n_draws, _n_causes, 0)
    c_yld_all = J(_n_draws, _n_causes, 0)
    a_yll_all = J(_n_draws, _n_ages, 0)
    a_yld_all = J(_n_draws, _n_ages, 0)
    for (dr = 1; dr <= _n_draws; dr++) {
        d_draw = _d_pos :* rgamma(1, 1, _d_k, _d_th) :+ (1 :- _d_pos) :* _deaths_m
        p_draw = _p_act :* rbeta(1, 1, _p_a, _p_b) :+ (1 :- _p_act) :* _prev_m
        dw_draw = _dw_act :* rbeta(1, 1, _dw_a, _dw_b) :+ (1 :- _dw_act) :* _dw_c

        yll_cell = d_draw :* _rem_le
        rw_d = clamp_elem(p_draw :* dw_draw, 0, 1 - 1e-15)
        s_raw_d = rowsum(rw_d)
        dwc_d = -expm1(rowsum(log1p(-rw_d)))
        kappa_d = (s_raw_d :> 0) :* clamp_elem(dwc_d :/ (s_raw_d :+ (s_raw_d :== 0)), 0, 1) :+ (s_raw_d :== 0)
        yld_cell = (_age_pop :* kappa_d) :* rw_d

        a_yll = rowsum(yll_cell)
        a_yld = rowsum(yld_cell)
        a_yll_all[dr, .] = a_yll'
        a_yld_all[dr, .] = a_yld'
        c_yll_all[dr, .] = colsum(yll_cell)
        c_yld_all[dr, .] = colsum(yld_cell)
        tot_yll_d[dr] = sum(a_yll)
        tot_yld_d[dr] = sum(a_yld)
    }
    tot_daly_d = tot_yll_d :+ tot_yld_d
    c_daly_all = c_yll_all :+ c_yld_all
    a_daly_all = a_yll_all :+ a_yld_all

    // Summarize all 213 series (totals + 50 causes x 3 + 20 ages x 3) identically to Rust
    _sink = 0
    for (idx = 1; idx <= _n_causes; idx++) {
        v = c_yll_all[., idx]; sv = sort(v, 1); _sink = _sink + mean(v) + sqrt(variance(v)) + sorted_quantile_type7(sv, 0.025) + sorted_quantile_type7(sv, 0.5) + sorted_quantile_type7(sv, 0.975)
        v = c_yld_all[., idx]; sv = sort(v, 1); _sink = _sink + mean(v) + sqrt(variance(v)) + sorted_quantile_type7(sv, 0.025) + sorted_quantile_type7(sv, 0.5) + sorted_quantile_type7(sv, 0.975)
        v = c_daly_all[., idx]; sv = sort(v, 1); _sink = _sink + mean(v) + sqrt(variance(v)) + sorted_quantile_type7(sv, 0.025) + sorted_quantile_type7(sv, 0.5) + sorted_quantile_type7(sv, 0.975)
    }
    for (idx = 1; idx <= _n_ages; idx++) {
        v = a_yll_all[., idx]; sv = sort(v, 1); _sink = _sink + mean(v) + sqrt(variance(v)) + sorted_quantile_type7(sv, 0.025) + sorted_quantile_type7(sv, 0.5) + sorted_quantile_type7(sv, 0.975)
        v = a_yld_all[., idx]; sv = sort(v, 1); _sink = _sink + mean(v) + sqrt(variance(v)) + sorted_quantile_type7(sv, 0.025) + sorted_quantile_type7(sv, 0.5) + sorted_quantile_type7(sv, 0.975)
        v = a_daly_all[., idx]; sv = sort(v, 1); _sink = _sink + mean(v) + sqrt(variance(v)) + sorted_quantile_type7(sv, 0.025) + sorted_quantile_type7(sv, 0.5) + sorted_quantile_type7(sv, 0.975)
    }

    sv = sort(tot_yll_d, 1)
    _MC_STATS[1] = mean(tot_yll_d)
    _MC_STATS[2] = sorted_quantile_type7(sv, 0.025)
    _MC_STATS[3] = sorted_quantile_type7(sv, 0.975)
    sv = sort(tot_yld_d, 1)
    _MC_STATS[4] = mean(tot_yld_d)
    _MC_STATS[5] = sorted_quantile_type7(sv, 0.025)
    _MC_STATS[6] = sorted_quantile_type7(sv, 0.975)
    sv = sort(tot_daly_d, 1)
    _MC_STATS[7] = mean(tot_daly_d)
    _MC_STATS[8] = sqrt(variance(tot_daly_d))
    _MC_STATS[9] = sorted_quantile_type7(sv, 0.025)
    _MC_STATS[10] = sorted_quantile_type7(sv, 0.975)
}
end

forvalues r = 1/3 {
    local mc_seed = 20261000 + `r' - 1
    set seed `mc_seed'
    timer clear 4
    timer on 4
    mata: run_daly_mc_once()
    timer off 4
    qui timer list 4
    mata: _DALY_RUNS_MS[`r'] = st_numscalar("r(t4)") * 1000
}

* ---------------------------------------------------------------------------
* Stage 5: Reference Checks + Assemble Valid JSON Lines
* ---------------------------------------------------------------------------
local _stata_ver_str "`c(stata_version)' `c(edition_real)'"

mata:
_probe_codes = (11111, 11112, 12111, 21111, 21231, 33333, 55555)
_probe_lvls = (
    1, 1, 1, 1, 1 \
    1, 1, 1, 1, 2 \
    1, 2, 1, 1, 1 \
    2, 1, 1, 1, 1 \
    2, 1, 2, 3, 1 \
    3, 3, 3, 3, 3 \
    5, 5, 5, 5, 5
)
_probe_us = score_eq5d5l_mat(_probe_lvls, "US")'
_probe_uk = score_eq5d5l_mat(_probe_lvls, "UK")'
_probe_de = score_eq5d5l_mat(_probe_lvls, "DE")'
_qaly_times = (0.0, 0.5, 1.0, 2.0)
_qaly_utils = (0.738, 0.820, 0.880, 0.943)
_qaly_0 = compute_qaly_trap(_qaly_times, _qaly_utils, 0.0)
_qaly_3 = compute_qaly_trap(_qaly_times, _qaly_utils, 0.03)

_lt_rates = (0.0056 \ 0.00024 \ 0.00012 \ 0.00015 \ 0.00051 \ 0.00095 \ 0.00120 \ 0.00145 \ 0.00175 \ 0.00220 \ 0.00310 \ 0.00480 \ 0.00740 \ 0.01120 \ 0.01680 \ 0.02650 \ 0.04350 \ 0.07400 \ 0.13000 \ 0.24500)
_lt_pops = (38000 \ 155000 \ 200000 \ 205000 \ 210000 \ 215000 \ 220000 \ 215000 \ 205000 \ 200000 \ 205000 \ 210000 \ 205000 \ 185000 \ 155000 \ 120000 \ 85000 \ 55000 \ 28000 \ 14000)
_lt_deaths = _lt_pops :* _lt_rates
_lt_c_qx = J(1, 20, 0); _lt_c_lx = _lt_c_qx; _lt_c_Lx = _lt_c_qx; _lt_c_Tx = _lt_c_qx; _lt_c_ex = _lt_c_qx; _lt_c_se = _lt_c_qx
_lt_s_qx = J(1, 20, 0); _lt_s_lx = _lt_s_qx; _lt_s_Lx = _lt_s_qx; _lt_s_Tx = _lt_s_qx; _lt_s_ex = _lt_s_qx; _lt_s_se = _lt_s_qx
build_abridged_lt(_lt_pops, _lt_deaths, 100000, 0, _lt_c_qx, _lt_c_lx, _lt_c_Lx, _lt_c_Tx, _lt_c_ex, _lt_c_se)
build_abridged_lt(_lt_pops, _lt_deaths, 100000, 1, _lt_s_qx, _lt_s_lx, _lt_s_Lx, _lt_s_Tx, _lt_s_ex, _lt_s_se)
_e_star_0 = gbd2010_interp(0)[1]
_e_star_22_5 = gbd2010_interp(22.5)[1]

_parity_ms = st_numscalar("_parity_ms")
_scale_ms = st_numscalar("_scale_ms")
_tobit_ll_val = st_numscalar("_tobit_ll")
_tobit_n_val = st_numscalar("_tobit_n")
_eq_med_ms = median_rowvec(_EQ_RUNS_MS)
_daly_med_ms = median_rowvec(_DALY_RUNS_MS)
_scale_note = "Ran 1 full N=25,000 5-restart iteration (no row cap) instead of 3 repeats to stay well within Stata SE 60s timeout."

_JSON_CAP = 1024
_JSON_LEN = 0
_JSON_LINES = J(_JSON_CAP, 1, "")

void emit_reference_checks(string scalar ind, real scalar trailing_comma) {
    external real rowvector _probe_codes, _probe_us, _probe_uk, _probe_de
    external real scalar _qaly_0, _qaly_3, _e_star_0, _e_star_22_5
    external real rowvector _lt_c_ex, _lt_c_se, _lt_s_ex, _lt_s_se, _lt_s_qx, _lt_s_lx, _lt_s_Lx, _lt_s_Tx
    string scalar suf

    suf = (trailing_comma ? "," : "")
    json_append(ind + json_str("eq5d5l") + ": {")
    json_append_vec(ind + "  ", "probe_states", _probe_codes, 1)
    json_append_vec(ind + "  ", "US", _probe_us, 1)
    json_append_vec(ind + "  ", "UK", _probe_uk, 1)
    json_append_vec(ind + "  ", "DE", _probe_de, 1)
    json_append(ind + "  " + json_str("qaly_undiscounted") + ": " + json_num(_qaly_0) + ",")
    json_append(ind + "  " + json_str("qaly_discounted_3pct") + ": " + json_num(_qaly_3))
    json_append(ind + "},")
    json_append(ind + json_str("life_table") + ": {")
    json_append(ind + "  " + json_str("chiang_classic_e0") + ": " + json_num(_lt_c_ex[1]) + ",")
    json_append(ind + "  " + json_str("chiang_classic_se_e0") + ": " + json_num(_lt_c_se[1]) + ",")
    json_append(ind + "  " + json_str("chiang_silcocks_e0") + ": " + json_num(_lt_s_ex[1]) + ",")
    json_append(ind + "  " + json_str("chiang_silcocks_se_e0") + ": " + json_num(_lt_s_se[1]) + ",")
    json_append(ind + "  " + json_str("gbd2010_e_star_0") + ": " + json_num(_e_star_0) + ",")
    json_append(ind + "  " + json_str("gbd2010_e_star_22_5") + ": " + json_num(_e_star_22_5) + ",")
    json_append_vec(ind + "  ", "ex", _lt_s_ex, 1)
    json_append_vec(ind + "  ", "se_ex", _lt_s_se, 1)
    json_append_vec(ind + "  ", "qx", _lt_s_qx, 1)
    json_append_vec(ind + "  ", "lx", _lt_s_lx, 1)
    json_append_vec(ind + "  ", "Lx", _lt_s_Lx, 1)
    json_append_vec(ind + "  ", "Tx", _lt_s_Tx, 0)
    json_append(ind + "}" + suf)
}

void emit_eq5d_3125(string scalar ind) {
    external real rowvector _EQ_RUNS_MS
    external real scalar _eq_med_ms
    external real matrix _EQ_SUM
    string rowvector cc
    real scalar ci
    string scalar suf

    cc = ("US", "UK", "DE")
    json_append(ind + json_str("input") + ": " + json_str("benchmarks/data/eq5d_states.csv") + ",")
    json_append_vec(ind, "runs_ms", _EQ_RUNS_MS, 1)
    json_append(ind + json_str("median_ms") + ": " + json_num(_eq_med_ms) + ",")
    json_append(ind + json_str("summaries") + ": {")
    for (ci = 1; ci <= 3; ci++) {
        suf = (ci < 3 ? "," : "")
        json_append(ind + "  " + json_str(cc[ci]) + ": {")
        json_append(ind + "    " + json_str("count") + ": " + json_num(_EQ_SUM[ci, 1]) + ",")
        json_append(ind + "    " + json_str("mean") + ": " + json_num(_EQ_SUM[ci, 2]) + ",")
        json_append(ind + "    " + json_str("sd") + ": " + json_num(_EQ_SUM[ci, 3]) + ",")
        json_append(ind + "    " + json_str("min") + ": " + json_num(_EQ_SUM[ci, 4]) + ",")
        json_append(ind + "    " + json_str("q25") + ": " + json_num(_EQ_SUM[ci, 5]) + ",")
        json_append(ind + "    " + json_str("median") + ": " + json_num(_EQ_SUM[ci, 6]) + ",")
        json_append(ind + "    " + json_str("q75") + ": " + json_num(_EQ_SUM[ci, 7]) + ",")
        json_append(ind + "    " + json_str("max") + ": " + json_num(_EQ_SUM[ci, 8]) + ",")
        json_append(ind + "    " + json_str("prop_full_health") + ": " + json_num(_EQ_SUM[ci, 9]) + ",")
        json_append(ind + "    " + json_str("prop_worse_than_dead") + ": " + json_num(_EQ_SUM[ci, 10]))
        json_append(ind + "  }" + suf)
    }
    json_append(ind + "}")
}

void emit_daly_20x50(string scalar ind, real scalar include_by_cause) {
    external real scalar _n_ages, _n_causes, _n_draws
    external real scalar _total_pop, _total_yll, _total_yld, _total_daly, _total_crude_100k, _daly_med_ms
    external real colvector _cause_ids, _cause_yll, _cause_yld, _cause_daly, _cause_rate
    external string colvector _cause_names
    external real rowvector _MC_STATS, _DALY_RUNS_MS
    real scalar c
    string scalar suf

    json_append(ind + json_str("n_ages") + ": " + json_num(_n_ages) + ",")
    json_append(ind + json_str("n_causes") + ": " + json_num(_n_causes) + ",")
    json_append(ind + json_str("n_draws") + ": " + json_num(_n_draws) + ",")
    json_append(ind + json_str("deterministic") + ": {")
    json_append(ind + "  " + json_str("total_population") + ": " + json_num(_total_pop) + ",")
    json_append(ind + "  " + json_str("total_yll") + ": " + json_num(_total_yll) + ",")
    json_append(ind + "  " + json_str("total_yld") + ": " + json_num(_total_yld) + ",")
    json_append(ind + "  " + json_str("total_daly") + ": " + json_num(_total_daly) + ",")
    suf = (include_by_cause ? "," : "")
    json_append(ind + "  " + json_str("total_crude_daly_rate_100k") + ": " + json_num(_total_crude_100k) + suf)
    if (include_by_cause) {
        json_append(ind + "  " + json_str("by_cause") + ": [")
        for (c = 1; c <= _n_causes; c++) {
            suf = (c < _n_causes ? "," : "")
            json_append(ind + "    {")
            json_append(ind + "      " + json_str("cause_id") + ": " + json_num(_cause_ids[c]) + ",")
            json_append(ind + "      " + json_str("cause_name") + ": " + json_str(_cause_names[c]) + ",")
            json_append(ind + "      " + json_str("yll") + ": " + json_num(_cause_yll[c]) + ",")
            json_append(ind + "      " + json_str("yld") + ": " + json_num(_cause_yld[c]) + ",")
            json_append(ind + "      " + json_str("daly") + ": " + json_num(_cause_daly[c]) + ",")
            json_append(ind + "      " + json_str("crude_daly_rate_100k") + ": " + json_num(_cause_rate[c]))
            json_append(ind + "    }" + suf)
        }
        json_append(ind + "  ]")
    }
    json_append(ind + "},")
    json_append(ind + json_str("monte_carlo") + ": {")
    json_append(ind + "  " + json_str("yll_mean") + ": " + json_num(_MC_STATS[1]) + ",")
    json_append(ind + "  " + json_str("yll_ui_lower_95") + ": " + json_num(_MC_STATS[2]) + ",")
    json_append(ind + "  " + json_str("yll_ui_upper_95") + ": " + json_num(_MC_STATS[3]) + ",")
    json_append(ind + "  " + json_str("yld_mean") + ": " + json_num(_MC_STATS[4]) + ",")
    json_append(ind + "  " + json_str("yld_ui_lower_95") + ": " + json_num(_MC_STATS[5]) + ",")
    json_append(ind + "  " + json_str("yld_ui_upper_95") + ": " + json_num(_MC_STATS[6]) + ",")
    json_append(ind + "  " + json_str("daly_mean") + ": " + json_num(_MC_STATS[7]) + ",")
    json_append(ind + "  " + json_str("daly_sd") + ": " + json_num(_MC_STATS[8]) + ",")
    json_append(ind + "  " + json_str("daly_ui_lower_95") + ": " + json_num(_MC_STATS[9]) + ",")
    json_append(ind + "  " + json_str("daly_ui_upper_95") + ": " + json_num(_MC_STATS[10]))
    json_append(ind + "},")
    json_append_vec(ind, "runs_ms", _DALY_RUNS_MS, 1)
    json_append(ind + json_str("median_ms") + ": " + json_num(_daly_med_ms))
}

void build_json_lines() {
    external struct AldvmmResult scalar _PAR_FIT, _SCALE_FIT
    external real scalar _parity_ms, _scale_ms, _tobit_ll_val, _tobit_n_val
    external real scalar _total_pop, _total_yll, _total_yld, _total_daly, _total_crude_100k
    external string scalar _scale_note

    json_append("{")
    json_append("  " + json_str("engine") + ": " + json_str("StataNow 19.5 SE") + ",")
    json_append("  " + json_str("stata_version") + ": " + json_str(st_local("_stata_ver_str")) + ",")
    json_append("  " + json_str("parity_ms") + ": " + json_num(_parity_ms) + ",")
    json_append("  " + json_str("scale_ms_median") + ": " + json_num(_scale_ms) + ",")
    json_append("  " + json_str("scale_runs_ms") + ": [" + json_num(_scale_ms) + "],")
    json_append("  " + json_str("scale_n") + ": " + json_num(_SCALE_FIT.n_obs) + ",")
    json_append("  " + json_str("scale_note") + ": " + json_str(_scale_note) + ",")

    json_append("  " + json_str("parity_metrics") + ": {")
    json_write_aldvmm_fit("    ", _PAR_FIT, 1)
    emit_reference_checks("    ", 1)
    json_append("    " + json_str("daly_total_population") + ": " + json_num(_total_pop) + ",")
    json_append("    " + json_str("daly_total_yll") + ": " + json_num(_total_yll) + ",")
    json_append("    " + json_str("daly_total_yld") + ": " + json_num(_total_yld) + ",")
    json_append("    " + json_str("daly_total_daly") + ": " + json_num(_total_daly) + ",")
    json_append("    " + json_str("daly_total_crude_daly_rate_100k") + ": " + json_num(_total_crude_100k) + ",")
    json_append("    " + json_str("reference_checks") + ": {")
    emit_reference_checks("      ", 0)
    json_append("    },")
    json_append("    " + json_str("parity_aldvmm") + ": {")
    json_append("      " + json_str("input") + ": " + json_str("benchmarks/data/parity.csv") + ",")
    json_append("      " + json_str("runs") + ": 1,")
    json_append("      " + json_str("runs_ms") + ": [" + json_num(_parity_ms) + "],")
    json_append("      " + json_str("median_ms") + ": " + json_num(_parity_ms) + ",")
    json_append("      " + json_str("fit") + ": {")
    json_write_aldvmm_fit("        ", _PAR_FIT, 0)
    json_append("      }")
    json_append("    },")
    json_append("    " + json_str("eq5d_3125") + ": {")
    emit_eq5d_3125("      ")
    json_append("    },")
    json_append("    " + json_str("daly_20x50") + ": {")
    emit_daly_20x50("      ", 0)
    json_append("    }")
    json_append("  },")

    json_append("  " + json_str("reference_checks") + ": {")
    emit_reference_checks("    ", 0)
    json_append("  },")

    json_append("  " + json_str("parity_aldvmm") + ": {")
    json_append("    " + json_str("input") + ": " + json_str("benchmarks/data/parity.csv") + ",")
    json_append("    " + json_str("runs") + ": 1,")
    json_append("    " + json_str("runs_ms") + ": [" + json_num(_parity_ms) + "],")
    json_append("    " + json_str("median_ms") + ": " + json_num(_parity_ms) + ",")
    json_append("    " + json_str("fit") + ": {")
    json_write_aldvmm_fit("      ", _PAR_FIT, 0)
    json_append("    }")
    json_append("  },")

    json_append("  " + json_str("scale_aldvmm") + ": {")
    json_append("    " + json_str("input") + ": " + json_str("benchmarks/data/scale.csv") + ",")
    json_append("    " + json_str("runs") + ": 1,")
    json_append("    " + json_str("runs_ms") + ": [" + json_num(_scale_ms) + "],")
    json_append("    " + json_str("median_ms") + ": " + json_num(_scale_ms) + ",")
    json_append("    " + json_str("scale_note") + ": " + json_str(_scale_note) + ",")
    json_append("    " + json_str("fit") + ": {")
    json_write_aldvmm_fit("      ", _SCALE_FIT, 0)
    json_append("    }")
    json_append("  },")

    json_append("  " + json_str("eq5d_3125") + ": {")
    emit_eq5d_3125("    ")
    json_append("  },")

    json_append("  " + json_str("daly_20x50") + ": {")
    emit_daly_20x50("    ", 1)
    json_append("  },")

    json_append("  " + json_str("stata_tobit_baseline") + ": {")
    json_append("    " + json_str("n_obs") + ": " + json_num(_tobit_n_val) + ",")
    json_append("    " + json_str("log_likelihood") + ": " + json_num(_tobit_ll_val))
    json_append("  }")
    json_append("}")
}

build_json_lines()
st_local("n_json_lines", strtrim(strofreal(_JSON_LEN, "%12.0f")))
end

capture file close fh
file open fh using "benchmarks/stata_results.json", write replace
quietly forvalues i = 1/`n_json_lines' {
    mata: st_local("jline", _JSON_LINES[`i'])
    file write fh `"`jline'"' _n
}
file close fh

display "bench_stata.do completed successfully -> benchmarks/stata_results.json"
exit, clear
