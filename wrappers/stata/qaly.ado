*! qaly.ado v0.1.0 — Zero-dependency Stata wrapper for the pure-Rust `qaly` CLI
*! Wraps EQ-5D-5L scoring, ALDVMM Mixture MLE (eclass), and GBD YLL/YLD/DALY (rclass).
*!
*! Syntax:
*!   ALDVMM MLE (default, posts e()):
*!     qaly depvar [indepvars] [if] [in] [, Prob(varlist) Components(int 3)
*!          Country(us|uk|de) Lower(num|none) Uppergap(real) NOConstant
*!          Restarts(int 5) Seed(int 20260505) Threads(int 0) Bin(path) NOHeader]
*!
*!   GBD YLL/YLD/DALY (posts r()):
*!     qaly [if] [in], mode(daly) [Draws(int 0) Comorbidity(analytical|none|microsim)
*!          Seed(int 20261000) Threads(int 0) Bin(path)]
*!
*!   EQ-5D-5L batch summary (posts r()):
*!     qaly varlist [if] [in], mode(eq5d) [Threads(int 0) Bin(path)]
*!
*!   EQ-5D-5L single-state score (posts r()):
*!     qaly, mode(score) State(int) [Country(us|uk|de) Bin(path)]

program define qaly
    version 15.0
    syntax [varlist(default=none numeric)] [if] [in] [, ///
        Mode(string)                    ///
        Components(integer 3)           ///
        Prob(varlist numeric)           ///
        Country(string)                 ///
        Lower(string)                   ///
        Uppergap(string)                ///
        NOConstant                      ///
        Restarts(integer 5)             ///
        Seed(string)                    ///
        Threads(integer 0)              ///
        Draws(integer 0)                ///
        Comorbidity(string)             ///
        State(integer 0)                ///
        Bin(string)                     ///
        NOHeader                        ///
    ]

    local mode_lc = lower(strtrim(`"`mode'"'))
    if `"`mode_lc'"' == "" local mode_lc "aldvmm"

    // Resolve compiled Rust `qaly` binary path in Mata
    local ado_path ""
    capture findfile qaly.ado
    if _rc == 0 local ado_path `"`r(fn)'"'
    mata: _qaly_locate_bin(st_local("bin"), st_local("ado_path"))
    if `"`qaly_bin'"' == "" {
        display as error "qaly binary not found."
        display as error "Build with `cargo build --release`, set QALY_BIN, or pass bin(/path/to/qaly)."
        exit 601
    }

    if `"`mode_lc'"' == "aldvmm" {
        if `"`varlist'"' == "" {
            display as error "varlist required for ALDVMM estimation: qaly depvar [indepvars] [, ...]"
            exit 100
        }
        local eff_seed = 20260505
        if `"`seed'"' != "" {
            confirm integer number `seed'
            local eff_seed = `seed'
        }
        _qaly_est_aldvmm `varlist' `if' `in', ///
            qalybin(`"`qaly_bin'"') ///
            components(`components') ///
            prob(`prob') ///
            country(`"`country'"') ///
            lower(`"`lower'"') ///
            uppergap(`"`uppergap'"') ///
            `noconstant' ///
            restarts(`restarts') ///
            seed(`eff_seed') ///
            threads(`threads') ///
            `noheader'
    }
    else if inlist(`"`mode_lc'"', "daly", "gbd") {
        local eff_seed = 20261000
        if `"`seed'"' != "" {
            confirm integer number `seed'
            local eff_seed = `seed'
        }
        _qaly_run_daly `if' `in', ///
            qalybin(`"`qaly_bin'"') ///
            draws(`draws') ///
            comorbidity(`"`comorbidity'"') ///
            seed(`eff_seed') ///
            threads(`threads')
    }
    else if inlist(`"`mode_lc'"', "eq5d", "eq5d5l") {
        if `"`varlist'"' == "" {
            display as error "varlist required for mode(eq5d): pass 5-digit state variable or mo sc ua pd ad"
            exit 100
        }
        _qaly_run_eq5d `varlist' `if' `in', ///
            qalybin(`"`qaly_bin'"') ///
            threads(`threads')
    }
    else if `"`mode_lc'"' == "score" {
        if `state' < 11111 | `state' > 55555 {
            display as error "state() must be a valid 5-digit EQ-5D-5L code (11111..55555)"
            exit 198
        }
        _qaly_run_score, ///
            qalybin(`"`qaly_bin'"') ///
            state(`state') ///
            country(`"`country'"')
    }
    else {
        display as error `"unknown mode(`mode'); expected aldvmm, daly, eq5d, or score"'
        exit 198
    }
end

* ---------------------------------------------------------------------------
* Internal helper: cross-platform shell invocation with stderr capture
* ---------------------------------------------------------------------------

program define _qaly_shell_run
    version 15.0
    syntax , Qalybin(string) Cliargs(string) Outjson(string) Errlog(string) [Redirectstdout]

    if `"`c(os)'"' == "Windows" {
        if "`redirectstdout'" != "" {
            quietly shell ""`qalybin'" `cliargs' >"`outjson'" 2>"`errlog'""
        }
        else {
            quietly shell ""`qalybin'" `cliargs' --output "`outjson'" >NUL 2>"`errlog'""
        }
    }
    else {
        if "`redirectstdout'" != "" {
            quietly shell "`qalybin'" `cliargs' >"`outjson'" 2>"`errlog'"
        }
        else {
            quietly shell "`qalybin'" `cliargs' --output "`outjson'" >/dev/null 2>"`errlog'"
        }
    }

    local ok = 0
    mata: st_local("ok", strofreal(_qaly_file_nonempty(st_local("outjson")), "%1.0f"))
    if `ok' == 0 {
        display as error "qaly CLI execution failed:"
        mata: _qaly_print_file_error(st_local("errlog"))
        exit 198
    }
end

* ---------------------------------------------------------------------------
* 1. ALDVMM Mixture MLE (eclass — posts e() scalars, matrices, and macros)
* ---------------------------------------------------------------------------

program define _qaly_est_aldvmm, eclass
    version 15.0
    syntax varlist(min=1 numeric) [if] [in], ///
        Qalybin(string)                     ///
        Components(integer)                 ///
        Restarts(integer)                   ///
        Seed(integer)                       ///
        Threads(integer)                    ///
        [                                   ///
            Prob(varlist numeric)           ///
            Country(string)                 ///
            Lower(string)                   ///
            Uppergap(string)                ///
            NOConstant                      ///
            NOHeader                        ///
        ]

    if `components' < 1 {
        display as error "components() must be >= 1"
        exit 198
    }
    if `restarts' < 1 {
        display as error "restarts() must be >= 1"
        exit 198
    }
    if `threads' < 0 {
        display as error "threads() must be >= 0"
        exit 198
    }

    gettoken depvar indepvars : varlist
    if `"`indepvars'"' == "" & "`noconstant'" != "" {
        display as error "noconstant requires at least one covariate in indepvars"
        exit 198
    }

    marksample touse
    if `"`prob'"' != "" {
        markout `touse' `prob'
    }
    quietly count if `touse'
    if r(N) == 0 {
        error 2000
    }

    // Build comma-separated variable lists and export clean double-precision temp CSV
    tempfile tmpcsv tmpjson tmplog
    local x_cli ""
    local w_cli ""
    local synth_x_const = 0
    local synth_w_const = 0

    if `"`indepvars'"' == "" {
        local x_cli "_qaly_x_const"
        local synth_x_const = 1
    }
    else {
        foreach v of local indepvars {
            if `"`x_cli'"' == "" local x_cli "`v'"
            else local x_cli "`x_cli',`v'"
        }
    }

    if `"`prob'"' == "" {
        local w_cli "_qaly_w_const"
        local synth_w_const = 1
    }
    else {
        foreach v of local prob {
            if `"`w_cli'"' == "" local w_cli "`v'"
            else local w_cli "`w_cli',`v'"
        }
    }

    local export_vars "`depvar'"
    local rhs_union : list indepvars | prob
    local export_vars : list export_vars | rhs_union

    preserve
    quietly keep if `touse'
    quietly keep `export_vars'
    if `synth_x_const' == 1 {
        quietly generate double _qaly_x_const = 1.0
    }
    if `synth_w_const' == 1 {
        quietly generate double _qaly_w_const = 1.0
    }
    foreach v of varlist _all {
        capture confirm numeric variable `v'
        if _rc == 0 {
            format `v' %24.0g
        }
    }
    quietly export delimited using `"`tmpcsv'"', replace
    restore

    // Assemble CLI flags
    local cli_args `"estimate --input "`tmpcsv'" --mode aldvmm --y `depvar' --x `x_cli' --w `w_cli' --components `components' --restarts `restarts' --seed `seed'"'
    if "`noconstant'" != "" {
        local cli_args `"`cli_args' --no-intercept"'
    }
    if `"`country'"' != "" {
        local cli_args `"`cli_args' --country `country'"'
    }
    if `"`lower'"' != "" {
        if lower(strtrim(`"`lower'"')) == "none" {
            local cli_args `"`cli_args' --lower none"'
        }
        else {
            confirm number `lower'
            local cli_args `"`cli_args' --lower `lower'"'
        }
    }
    if `"`uppergap'"' != "" {
        confirm number `uppergap'
        local cli_args `"`cli_args' --upper-gap `uppergap'"'
    }
    if `threads' > 0 {
        local cli_args `"`cli_args' --threads `threads'"'
    }

    _qaly_shell_run, qalybin(`"`qalybin'"') cliargs(`"`cli_args'"') outjson(`"`tmpjson'"') errlog(`"`tmplog'"')

    // Parse JSON payload in Mata into temporary Stata matrices (exact IEEE-754 doubles)
    tempname b V m_sc m_betas m_lsig m_sig m_sh m_del m_seh m_sesw m_sedof m_z m_p m_cil m_ciu
    local n_obs_str ""
    local has_deltas = 0
    mata: _qaly_parse_aldvmm( ///
        st_local("tmpjson"), ///
        "`b'", "`V'", "`m_sc'", "`m_betas'", "`m_lsig'", "`m_sig'", "`m_sh'", ///
        "`m_del'", "`m_seh'", "`m_sesw'", "`m_sedof'", "`m_z'", "`m_p'", "`m_cil'", "`m_ciu'" ///
    )

    // Post native Stata e() estimation results
    ereturn post `b' `V', obs(`n_obs_str') depname(`depvar') esample(`touse')

    ereturn scalar k             = `m_sc'[1, 2]
    ereturn scalar n_components  = `m_sc'[1, 3]
    ereturn scalar dof_residual  = `m_sc'[1, 4]
    ereturn scalar ll            = `m_sc'[1, 5]
    ereturn scalar aic           = `m_sc'[1, 6]
    ereturn scalar aicc          = `m_sc'[1, 7]
    ereturn scalar bic           = `m_sc'[1, 8]
    ereturn scalar converged     = `m_sc'[1, 9]
    ereturn scalar em_iter       = `m_sc'[1, 10]
    ereturn scalar bfgs_iter     = `m_sc'[1, 11]
    ereturn scalar grad_inf_norm = `m_sc'[1, 12]
    ereturn scalar hessian_cond  = `m_sc'[1, 13]
    ereturn scalar fitted_mean   = `m_sc'[1, 14]
    ereturn scalar elapsed_ms    = `m_sc'[1, 15]
    ereturn scalar threads       = `m_sc'[1, 16]

    ereturn matrix betas            = `m_betas'
    ereturn matrix log_sigmas       = `m_lsig'
    ereturn matrix sigmas           = `m_sig'
    ereturn matrix component_shares = `m_sh'
    if `has_deltas' == 1 {
        ereturn matrix deltas       = `m_del'
    }
    ereturn matrix se_hessian       = `m_seh'
    ereturn matrix se_sandwich      = `m_sesw'
    ereturn matrix se_sandwich_dof  = `m_sedof'
    ereturn matrix z                = `m_z'
    ereturn matrix p                = `m_p'
    ereturn matrix ci_lower         = `m_cil'
    ereturn matrix ci_upper         = `m_ciu'

    ereturn local cmd      "qaly"
    ereturn local mode     "aldvmm"
    ereturn local depvar   "`depvar'"
    ereturn local xvars    "`indepvars'"
    ereturn local wvars    "`prob'"
    ereturn local vce      "robust_diag"
    ereturn local vcetype  "Robust"
    ereturn local title    "ALDVMM Mixture MLE (qaly-rs Rust engine)"
    ereturn local qaly_bin `"`qalybin'"'

    if "`noheader'" == "" {
        display as text _n "ALDVMM Mixture MLE (qaly-rs pure-Rust engine)"
        display as text "Number of obs     = " as result %10.0fc e(N) ///
            as text _col(45) "Components        = " as result %10.0f e(n_components)
        display as text "Log likelihood    = " as result %10.4f e(ll) ///
            as text _col(45) "AIC               = " as result %10.2f e(aic)
        display as text "Fitted mean       = " as result %10.6f e(fitted_mean) ///
            as text _col(45) "BIC               = " as result %10.2f e(bic)
        display as text "Converged         = " as result %10.0f e(converged) ///
            as text _col(45) "Elapsed (ms)      = " as result %10.2f e(elapsed_ms)
        display as text "(Note: e(V) stores diagonal DOF-adjusted Huber-White sandwich variances)"
    }
    ereturn display

    capture erase `"`tmpcsv'"'
    capture erase `"`tmpjson'"'
    capture erase `"`tmplog'"'
end

* ---------------------------------------------------------------------------
* 2. GBD YLL / YLD / DALY + Monte Carlo UIs (rclass — posts r() scalars)
* ---------------------------------------------------------------------------

program define _qaly_run_daly, rclass
    version 15.0
    syntax [if] [in], Qalybin(string) Draws(integer) Seed(integer) Threads(integer) ///
        [Comorbidity(string)]

    if `draws' < 0 | `draws' == 1 {
        display as error "draws() must be 0 (deterministic) or >= 2 (Monte Carlo)"
        exit 198
    }
    if `threads' < 0 {
        display as error "threads() must be >= 0"
        exit 198
    }

    local comorb = lower(strtrim(`"`comorbidity'"'))
    if `"`comorb'"' == "" local comorb "analytical"

    marksample touse, novarlist
    quietly count if `touse'
    if r(N) == 0 {
        error 2000
    }

    tempfile tmpcsv tmpjson tmplog
    preserve
    quietly keep if `touse'
    foreach v of varlist _all {
        capture confirm numeric variable `v'
        if _rc == 0 {
            format `v' %24.0g
        }
    }
    quietly export delimited using `"`tmpcsv'"', replace
    restore

    local cli_args `"estimate --input "`tmpcsv'" --mode daly --draws `draws' --comorbidity `comorb' --seed `seed'"'
    if `threads' > 0 {
        local cli_args `"`cli_args' --threads `threads'"'
    }

    _qaly_shell_run, qalybin(`"`qalybin'"') cliargs(`"`cli_args'"') outjson(`"`tmpjson'"') errlog(`"`tmplog'"')

    tempname m_sc m_mc m_cause
    local has_mc = 0
    local has_causes = 0
    mata: _qaly_parse_daly(st_local("tmpjson"), "`m_sc'", "`m_mc'", "`m_cause'")

    return scalar total_population           = `m_sc'[1, 1]
    return scalar total_yll                  = `m_sc'[1, 2]
    return scalar total_yld                  = `m_sc'[1, 3]
    return scalar total_daly                 = `m_sc'[1, 4]
    return scalar total_crude_daly_rate_100k = `m_sc'[1, 5]
    return scalar n_causes                   = `m_sc'[1, 6]
    return scalar n_ages                     = `m_sc'[1, 7]
    return scalar elapsed_ms                 = `m_sc'[1, 8]
    return scalar threads                    = `m_sc'[1, 9]

    if `has_mc' == 1 {
        return scalar mc_draws        = `m_mc'[1, 1]
        return scalar yll_mean        = `m_mc'[1, 2]
        return scalar yll_median      = `m_mc'[1, 3]
        return scalar yll_sd          = `m_mc'[1, 4]
        return scalar yll_ui_lower_95 = `m_mc'[1, 5]
        return scalar yll_ui_upper_95 = `m_mc'[1, 6]
        return scalar yld_mean        = `m_mc'[1, 7]
        return scalar yld_median      = `m_mc'[1, 8]
        return scalar yld_sd          = `m_mc'[1, 9]
        return scalar yld_ui_lower_95 = `m_mc'[1, 10]
        return scalar yld_ui_upper_95 = `m_mc'[1, 11]
        return scalar daly_mean       = `m_mc'[1, 12]
        return scalar daly_median     = `m_mc'[1, 13]
        return scalar daly_sd         = `m_mc'[1, 14]
        return scalar daly_ui_lower_95 = `m_mc'[1, 15]
        return scalar daly_ui_upper_95 = `m_mc'[1, 16]
    }
    if `has_causes' == 1 {
        return matrix by_cause = `m_cause'
    }
    return local mode     "daly"
    return local qaly_bin `"`qalybin'"'

    display as text _n "GBD Burden of Disease (qaly-rs pure-Rust engine)"
    display as text "Ages x Causes     = " as result %4.0f `m_sc'[1, 7] as text " x " as result %-4.0f `m_sc'[1, 6] ///
        as text _col(45) "Elapsed (ms)      = " as result %10.2f `m_sc'[1, 8]
    display as text "Total YLL         = " as result %12.2f `m_sc'[1, 2]
    display as text "Total YLD         = " as result %12.2f `m_sc'[1, 3]
    display as text "Total DALY        = " as result %12.2f `m_sc'[1, 4] ///
        as text "  (crude rate: " as result %9.2f `m_sc'[1, 5] as text " per 100k)"
    if `has_mc' == 1 {
        display as text "MC DALY 95% UI    = [" as result %11.2f `m_mc'[1, 15] ///
            as text ", " as result %11.2f `m_mc'[1, 16] as text "] (" ///
            as result %0.0f `m_mc'[1, 1] as text " draws)"
    }

    capture erase `"`tmpcsv'"'
    capture erase `"`tmpjson'"'
    capture erase `"`tmplog'"'
end

* ---------------------------------------------------------------------------
* 3. EQ-5D-5L Batch Summary & Single-State Score (rclass — posts r() scalars)
* ---------------------------------------------------------------------------

program define _qaly_run_eq5d, rclass
    version 15.0
    syntax varlist(min=1 max=5 numeric) [if] [in], Qalybin(string) Threads(integer)

    if `threads' < 0 {
        display as error "threads() must be >= 0"
        exit 198
    }
    marksample touse
    quietly count if `touse'
    if r(N) == 0 {
        error 2000
    }

    local nvars : word count `varlist'
    if `nvars' != 1 & `nvars' != 5 {
        display as error "mode(eq5d) requires either 1 state-code variable or 5 dimension variables (mo sc ua pd ad)"
        exit 198
    }

    tempfile tmpcsv tmpjson tmplog
    preserve
    quietly keep if `touse'
    quietly keep `varlist'
    if `nvars' == 1 {
        local v1 : word 1 of `varlist'
        if "`v1'" != "state" {
            rename `v1' state
        }
        format state %12.0f
    }
    else {
        local std_dims "mo sc ua pd ad"
        forvalues j = 1/5 {
            local vj : word `j' of `varlist'
            local dj : word `j' of `std_dims'
            if "`vj'" != "`dj'" {
                rename `vj' _qaly_dim_`j'
            }
        }
        forvalues j = 1/5 {
            local dj : word `j' of `std_dims'
            capture confirm variable _qaly_dim_`j'
            if _rc == 0 {
                rename _qaly_dim_`j' `dj'
            }
            format `dj' %4.0f
        }
    }
    quietly export delimited using `"`tmpcsv'"', replace
    restore

    local cli_args `"estimate --input "`tmpcsv'" --mode eq5d"'
    if `threads' > 0 {
        local cli_args `"`cli_args' --threads `threads'"'
    }

    _qaly_shell_run, qalybin(`"`qalybin'"') cliargs(`"`cli_args'"') outjson(`"`tmpjson'"') errlog(`"`tmplog'"')

    tempname m_eq m_meta
    mata: _qaly_parse_eq5d(st_local("tmpjson"), "`m_eq'", "`m_meta'")

    return scalar count        = `m_eq'[1, 1]
    return scalar us_mean      = `m_eq'[1, 2]
    return scalar us_sd        = `m_eq'[1, 3]
    return scalar us_min       = `m_eq'[1, 4]
    return scalar us_q25       = `m_eq'[1, 5]
    return scalar us_median    = `m_eq'[1, 6]
    return scalar us_q75       = `m_eq'[1, 7]
    return scalar us_max       = `m_eq'[1, 8]
    return scalar us_prop_full = `m_eq'[1, 9]
    return scalar us_prop_wtd  = `m_eq'[1, 10]

    return scalar uk_mean      = `m_eq'[2, 2]
    return scalar uk_sd        = `m_eq'[2, 3]
    return scalar uk_min       = `m_eq'[2, 4]
    return scalar uk_median    = `m_eq'[2, 6]
    return scalar uk_max       = `m_eq'[2, 8]

    return scalar de_mean      = `m_eq'[3, 2]
    return scalar de_sd        = `m_eq'[3, 3]
    return scalar de_min       = `m_eq'[3, 4]
    return scalar de_median    = `m_eq'[3, 6]
    return scalar de_max       = `m_eq'[3, 8]

    return scalar elapsed_ms   = `m_meta'[1, 1]
    return matrix summary      = `m_eq'
    return local mode          "eq5d"
    return local qaly_bin      `"`qalybin'"'

    display as text _n "EQ-5D-5L Multi-Country Utility Summary (qaly-rs, N = " as result %0.0f `m_eq'[1, 1] ///
        as text ", " as result %6.2f `m_meta'[1, 1] as text " ms)"
    display as text "  US (Pickard 2019): mean = " as result %7.4f `m_eq'[1, 2] ///
        as text "  sd = " as result %7.4f `m_eq'[1, 3] ///
        as text "  range = [" as result %6.3f `m_eq'[1, 4] as text ", " as result %5.3f `m_eq'[1, 8] as text "]"
    display as text "  UK (Devlin 2018):  mean = " as result %7.4f `m_eq'[2, 2] ///
        as text "  sd = " as result %7.4f `m_eq'[2, 3] ///
        as text "  range = [" as result %6.3f `m_eq'[2, 4] as text ", " as result %5.3f `m_eq'[2, 8] as text "]"
    display as text "  DE (Ludwig 2018):  mean = " as result %7.4f `m_eq'[3, 2] ///
        as text "  sd = " as result %7.4f `m_eq'[3, 3] ///
        as text "  range = [" as result %6.3f `m_eq'[3, 4] as text ", " as result %5.3f `m_eq'[3, 8] as text "]"

    capture erase `"`tmpcsv'"'
    capture erase `"`tmpjson'"'
    capture erase `"`tmplog'"'
end

program define _qaly_run_score, rclass
    version 15.0
    syntax , Qalybin(string) State(integer) [Country(string)]

    local ctry = lower(strtrim(`"`country'"'))
    if `"`ctry'"' == "" local ctry "us"

    tempfile tmpjson tmplog
    local cli_args `"score --country `ctry' --state `state'"'
    _qaly_shell_run, qalybin(`"`qalybin'"') cliargs(`"`cli_args'"') outjson(`"`tmpjson'"') errlog(`"`tmplog'"') redirectstdout

    tempname m_sc
    local ctry_out ""
    mata: _qaly_parse_score(st_local("tmpjson"), "`m_sc'")

    return scalar utility = `m_sc'[1, 1]
    return scalar state   = `m_sc'[1, 2]
    return local country  "`ctry_out'"
    return local mode     "score"

    display as text "EQ-5D-5L [" as result "`ctry_out'" as text "] U(" as result `m_sc'[1, 2] ///
        as text ") = " as result %9.6f `m_sc'[1, 1]

    capture erase `"`tmpjson'"'
    capture erase `"`tmplog'"'
end

* ---------------------------------------------------------------------------
* Mata utilities: binary discovery & depth-aware JSON parsing (zero SSC deps)
* ---------------------------------------------------------------------------

mata:
mata set matastrict on

void _qaly_locate_bin(string scalar explicit_bin, string scalar ado_path)
{
    string scalar exe, val, cargo_dir, dir1, file1, dir2, file2, repo_root, path_env, sep
    string rowvector names, roots, profiles, path_dirs
    string colvector cands
    real scalar i, j, k, n_cands
    string scalar cand

    exe = (c("os") == "Windows" ? ".exe" : "")
    names = ("qaly" + exe, "qaly-cli" + exe)

    if (strtrim(explicit_bin) != "") {
        if (fileexists(explicit_bin)) {
            st_local("qaly_bin", explicit_bin)
            return
        }
        st_local("qaly_bin", "")
        return
    }

    cands = J(0, 1, "")
    val = getenv("QALY_BIN")
    if (strtrim(val) != "") cands = cands \ strtrim(val)
    val = getenv("QALY_CLI_BIN")
    if (strtrim(val) != "") cands = cands \ strtrim(val)

    roots = J(1, 0, "")
    cargo_dir = getenv("CARGO_TARGET_DIR")
    if (strtrim(cargo_dir) != "") roots = roots, strtrim(cargo_dir)

    if (strtrim(ado_path) != "") {
        dir1 = ""
        file1 = ""
        pathsplit(ado_path, dir1, file1)
        // wrappers/stata -> wrappers -> repo root
        while (strlen(dir1) > 1 & (substr(dir1, strlen(dir1), 1) == "/" | substr(dir1, strlen(dir1), 1) == char(92))) {
            dir1 = substr(dir1, 1, strlen(dir1) - 1)
        }
        dir2 = ""
        file2 = ""
        pathsplit(dir1, dir2, file2)
        while (strlen(dir2) > 1 & (substr(dir2, strlen(dir2), 1) == "/" | substr(dir2, strlen(dir2), 1) == char(92))) {
            dir2 = substr(dir2, 1, strlen(dir2) - 1)
        }
        repo_root = ""
        file2 = ""
        pathsplit(dir2, repo_root, file2)
        if (repo_root != "") roots = roots, pathjoin(repo_root, "target")
    }
    roots = roots, pathjoin(pwd(), "target")

    profiles = ("release", "debug")
    for (i = 1; i <= cols(roots); i++) {
        for (j = 1; j <= cols(profiles); j++) {
            for (k = 1; k <= cols(names); k++) {
                cand = pathjoin(pathjoin(roots[i], profiles[j]), names[k])
                cands = cands \ cand
            }
        }
    }

    path_env = getenv("PATH")
    if (path_env != "") {
        sep = (c("os") == "Windows" ? ";" : ":")
        path_dirs = tokens(path_env, sep)
        for (i = 1; i <= cols(path_dirs); i++) {
            if (path_dirs[i] == sep | strtrim(path_dirs[i]) == "") continue
            for (k = 1; k <= cols(names); k++) {
                cands = cands \ pathjoin(path_dirs[i], names[k])
            }
        }
    }

    n_cands = rows(cands)
    for (i = 1; i <= n_cands; i++) {
        if (fileexists(cands[i])) {
            st_local("qaly_bin", cands[i])
            return
        }
    }
    st_local("qaly_bin", "")
}

real scalar _qaly_file_nonempty(string scalar path)
{
    string colvector lines
    if (!fileexists(path)) return(0)
    lines = cat(path)
    if (rows(lines) == 0) return(0)
    return(strlen(strtrim(invtokens(lines', ""))) > 0)
}

void _qaly_print_file_error(string scalar path)
{
    string colvector lines
    real scalar i
    if (!fileexists(path)) {
        printf("  (no stderr output captured)\n")
        return
    }
    lines = cat(path)
    for (i = 1; i <= rows(lines); i++) {
        printf("  %s\n", lines[i])
    }
}

string scalar _qaly_read_all(string scalar path)
{
    real scalar fh
    string scalar out
    string matrix chunk

    if (!fileexists(path)) return("")
    fh = fopen(path, "r")
    out = ""
    chunk = fread(fh, 65536)
    while (rows(chunk) > 0) {
        out = out + chunk[1, 1]
        chunk = fread(fh, 65536)
    }
    fclose(fh)
    return(out)
}

// Find the byte index of the value immediately following top-level `"key":` inside a JSON object.
real scalar _qaly_json_find_val_pos(string scalar obj, string scalar key)
{
    real scalar n, i, depth, in_str, kstart, kend, j
    string scalar ch, found_key, qch, bsch

    n = strlen(obj)
    depth = 0
    in_str = 0
    qch = char(34)
    bsch = char(92)
    i = 1

    while (i <= n) {
        ch = substr(obj, i, 1)
        if (in_str) {
            if (ch == bsch) {
                i = i + 2
                continue
            }
            if (ch == qch) {
                in_str = 0
            }
            i++
            continue
        }

        if (ch == "{" | ch == "[") {
            depth++
            i++
            continue
        }
        if (ch == "}" | ch == "]") {
            depth--
            i++
            continue
        }

        if (ch == qch) {
            if (depth == 1) {
                kstart = i + 1
                j = kstart
                while (j <= n) {
                    if (substr(obj, j, 1) == bsch) {
                        j = j + 2
                        continue
                    }
                    if (substr(obj, j, 1) == qch) break
                    j++
                }
                kend = j - 1
                found_key = (kend >= kstart ? substr(obj, kstart, kend - kstart + 1) : "")
                i = j + 1
                // Skip whitespace after string
                while (i <= n & (substr(obj, i, 1) == " " | substr(obj, i, 1) == char(9) | substr(obj, i, 1) == char(10) | substr(obj, i, 1) == char(13))) {
                    i++
                }
                if (i <= n & substr(obj, i, 1) == ":") {
                    i++
                    while (i <= n & (substr(obj, i, 1) == " " | substr(obj, i, 1) == char(9) | substr(obj, i, 1) == char(10) | substr(obj, i, 1) == char(13))) {
                        i++
                    }
                    if (found_key == key) {
                        return(i)
                    }
                }
                continue
            }
            else {
                in_str = 1
                i++
                continue
            }
        }
        i++
    }
    return(0)
}

// Extract balanced `{...}` or `[...]` starting at byte position `start_pos`.
string scalar _qaly_json_extract_balanced(string scalar s, real scalar start_pos)
{
    real scalar n, i, depth, in_str
    string scalar ch, open_ch, close_ch, qch, bsch

    n = strlen(s)
    if (start_pos < 1 | start_pos > n) return("")
    open_ch = substr(s, start_pos, 1)
    if (open_ch == "{") close_ch = "}"
    else if (open_ch == "[") close_ch = "]"
    else return("")

    depth = 0
    in_str = 0
    qch = char(34)
    bsch = char(92)
    i = start_pos
    while (i <= n) {
        ch = substr(s, i, 1)
        if (in_str) {
            if (ch == bsch) {
                i = i + 2
                continue
            }
            if (ch == qch) in_str = 0
        }
        else {
            if (ch == qch) in_str = 1
            else if (ch == open_ch) depth++
            else if (ch == close_ch) {
                depth--
                if (depth == 0) {
                    return(substr(s, start_pos, i - start_pos + 1))
                }
            }
        }
        i++
    }
    return("")
}

string scalar _qaly_json_obj(string scalar obj, string scalar key)
{
    real scalar pos
    pos = _qaly_json_find_val_pos(obj, key)
    if (pos == 0) return("")
    return(_qaly_json_extract_balanced(obj, pos))
}

string scalar _qaly_json_arr(string scalar obj, string scalar key)
{
    real scalar pos
    pos = _qaly_json_find_val_pos(obj, key)
    if (pos == 0) return("")
    return(_qaly_json_extract_balanced(obj, pos))
}

real scalar _qaly_json_num(string scalar obj, string scalar key)
{
    real scalar pos, n, i
    string scalar ch, tok

    pos = _qaly_json_find_val_pos(obj, key)
    if (pos == 0) return(.)
    n = strlen(obj)
    i = pos
    while (i <= n) {
        ch = substr(obj, i, 1)
        if (ch == "," | ch == "}" | ch == "]" | ch == " " | ch == char(9) | ch == char(10) | ch == char(13)) {
            break
        }
        i++
    }
    tok = strtrim(substr(obj, pos, i - pos))
    if (tok == "true") return(1)
    if (tok == "false") return(0)
    if (tok == "null" | tok == "") return(.)
    return(strtoreal(tok))
}

string scalar _qaly_json_str(string scalar obj, string scalar key)
{
    real scalar pos, n, i
    string scalar ch, out, qch, bsch

    qch = char(34)
    bsch = char(92)
    pos = _qaly_json_find_val_pos(obj, key)
    if (pos == 0) return("")
    if (substr(obj, pos, 1) != qch) return("")
    n = strlen(obj)
    out = ""
    i = pos + 1
    while (i <= n) {
        ch = substr(obj, i, 1)
        if (ch == bsch) {
            if (i + 1 <= n) {
                out = out + substr(obj, i + 1, 1)
                i = i + 2
                continue
            }
            break
        }
        if (ch == qch) break
        out = out + ch
        i++
    }
    return(out)
}

real rowvector _qaly_json_numvec(string scalar arr)
{
    string scalar inner
    string rowvector parts
    real rowvector out
    real scalar i, m

    inner = strtrim(arr)
    if (strlen(inner) < 2) return(J(1, 0, .))
    inner = strtrim(substr(inner, 2, strlen(inner) - 2))
    if (inner == "") return(J(1, 0, .))
    parts = tokens(inner, ",")
    out = J(1, 0, .)
    m = cols(parts)
    for (i = 1; i <= m; i++) {
        if (parts[i] == ",") continue
        if (strtrim(parts[i]) == "null") out = out, .
        else out = out, strtoreal(strtrim(parts[i]))
    }
    return(out)
}

string rowvector _qaly_json_strvec(string scalar arr)
{
    real scalar n, i, in_str
    string scalar ch, cur, qch, bsch
    string rowvector out

    out = J(1, 0, "")
    n = strlen(arr)
    in_str = 0
    cur = ""
    qch = char(34)
    bsch = char(92)
    i = 1
    while (i <= n) {
        ch = substr(arr, i, 1)
        if (in_str) {
            if (ch == bsch) {
                if (i + 1 <= n) {
                    cur = cur + substr(arr, i + 1, 1)
                    i = i + 2
                    continue
                }
                break
            }
            if (ch == qch) {
                in_str = 0
                out = out, cur
                cur = ""
            }
            else {
                cur = cur + ch
            }
        }
        else {
            if (ch == qch) {
                in_str = 1
                cur = ""
            }
        }
        i++
    }
    return(out)
}

real matrix _qaly_json_nummat(string scalar arr)
{
    real scalar n, i
    string scalar ch, sub
    real rowvector row
    real matrix mat

    n = strlen(arr)
    mat = J(0, 0, .)
    i = 2
    while (i < n) {
        ch = substr(arr, i, 1)
        if (ch == "[") {
            sub = _qaly_json_extract_balanced(arr, i)
            row = _qaly_json_numvec(sub)
            if (rows(mat) == 0) mat = row
            else mat = mat \ row
            i = i + strlen(sub)
            continue
        }
        i++
    }
    return(mat)
}

string scalar _qaly_clean_stripe(string scalar raw)
{
    string scalar s, out, ch
    real scalar n, i, code

    s = strtrim(raw)
    if (s == "intercept" | s == "_qaly_x_const" | s == "_qaly_w_const") {
        return("_cons")
    }
    n = strlen(s)
    out = ""
    for (i = 1; i <= n; i++) {
        ch = substr(s, i, 1)
        code = ascii(ch)
        if ((code >= 65 & code <= 90) | (code >= 97 & code <= 122) | (code >= 48 & code <= 57) | ch == "_") {
            out = out + ch
        }
        else {
            out = out + "_"
        }
    }
    if (out == "") out = "v"
    code = ascii(substr(out, 1, 1))
    if (code >= 48 & code <= 57) {
        out = "c_" + out
    }
    if (strlen(out) > 32) {
        out = substr(out, 1, 32)
    }
    return(out)
}

void _qaly_parse_aldvmm(
    string scalar json_path,
    string scalar nm_b,
    string scalar nm_V,
    string scalar nm_sc,
    string scalar nm_betas,
    string scalar nm_lsig,
    string scalar nm_sig,
    string scalar nm_sh,
    string scalar nm_del,
    string scalar nm_seh,
    string scalar nm_sesw,
    string scalar nm_sedof,
    string scalar nm_z,
    string scalar nm_p,
    string scalar nm_cil,
    string scalar nm_ciu
)
{
    string scalar root, est, fit
    string rowvector x_cols, w_cols
    real rowvector theta, se, seh, sesw, sedof, z, pval, cil, ciu, lsig, sig, sh, sc
    real matrix betas, deltas, V
    string matrix stripe, b_rstripe, b_cstripe, d_rstripe, d_cstripe, c_stripe
    real scalar n_comp, p, q, k, c_idx, j_idx, cursor, n_obs

    root = _qaly_read_all(json_path)
    est  = _qaly_json_obj(root, "estimates")
    fit  = _qaly_json_obj(est, "fit")

    x_cols = _qaly_json_strvec(_qaly_json_arr(est, "x_columns"))
    w_cols = _qaly_json_strvec(_qaly_json_arr(est, "w_columns"))

    theta = _qaly_json_numvec(_qaly_json_arr(fit, "theta"))
    se    = _qaly_json_numvec(_qaly_json_arr(fit, "std_errors"))
    seh   = _qaly_json_numvec(_qaly_json_arr(est, "std_errors_hessian"))
    sesw  = _qaly_json_numvec(_qaly_json_arr(est, "std_errors_sandwich"))
    sedof = _qaly_json_numvec(_qaly_json_arr(est, "std_errors_sandwich_dof"))
    z     = _qaly_json_numvec(_qaly_json_arr(fit, "z_stats"))
    pval  = _qaly_json_numvec(_qaly_json_arr(fit, "p_values"))
    cil   = _qaly_json_numvec(_qaly_json_arr(fit, "ci_lower"))
    ciu   = _qaly_json_numvec(_qaly_json_arr(fit, "ci_upper"))
    lsig  = _qaly_json_numvec(_qaly_json_arr(est, "log_sigmas"))
    sig   = _qaly_json_numvec(_qaly_json_arr(fit, "sigmas"))
    sh    = _qaly_json_numvec(_qaly_json_arr(fit, "component_shares"))

    betas  = _qaly_json_nummat(_qaly_json_arr(est, "betas"))
    deltas = _qaly_json_nummat(_qaly_json_arr(est, "deltas"))

    n_obs  = _qaly_json_num(fit, "n_obs")
    n_comp = _qaly_json_num(fit, "n_components")
    k      = cols(theta)
    p      = cols(x_cols)
    q      = cols(w_cols)

    // Build Stata multi-equation column stripes aligned with canonical packed theta
    stripe = J(k, 2, "")
    cursor = 1
    for (c_idx = 1; c_idx <= n_comp; c_idx++) {
        for (j_idx = 1; j_idx <= p; j_idx++) {
            stripe[cursor, 1] = "comp" + strofreal(c_idx)
            stripe[cursor, 2] = _qaly_clean_stripe(x_cols[j_idx])
            cursor++
        }
    }
    for (c_idx = 1; c_idx <= n_comp; c_idx++) {
        stripe[cursor, 1] = "lnsigma"
        stripe[cursor, 2] = "comp" + strofreal(c_idx)
        cursor++
    }
    for (c_idx = 1; c_idx <= n_comp - 1; c_idx++) {
        for (j_idx = 1; j_idx <= q; j_idx++) {
            stripe[cursor, 1] = "prob" + strofreal(c_idx)
            stripe[cursor, 2] = _qaly_clean_stripe(w_cols[j_idx])
            cursor++
        }
    }

    V = diag(se :^ 2)
    st_matrix(nm_b, theta)
    st_matrixcolstripe(nm_b, stripe)
    st_matrix(nm_V, V)
    st_matrixrowstripe(nm_V, stripe)
    st_matrixcolstripe(nm_V, stripe)

    st_matrix(nm_seh, seh)
    st_matrixcolstripe(nm_seh, stripe)
    st_matrix(nm_sesw, sesw)
    st_matrixcolstripe(nm_sesw, stripe)
    st_matrix(nm_sedof, sedof)
    st_matrixcolstripe(nm_sedof, stripe)
    st_matrix(nm_z, z)
    st_matrixcolstripe(nm_z, stripe)
    st_matrix(nm_p, pval)
    st_matrixcolstripe(nm_p, stripe)
    st_matrix(nm_cil, cil)
    st_matrixcolstripe(nm_cil, stripe)
    st_matrix(nm_ciu, ciu)
    st_matrixcolstripe(nm_ciu, stripe)

    b_rstripe = J(n_comp, 2, "")
    c_stripe  = J(n_comp, 2, "")
    for (c_idx = 1; c_idx <= n_comp; c_idx++) {
        b_rstripe[c_idx, 2] = "comp" + strofreal(c_idx)
        c_stripe[c_idx, 2]  = "comp" + strofreal(c_idx)
    }
    b_cstripe = J(p, 2, "")
    for (j_idx = 1; j_idx <= p; j_idx++) {
        b_cstripe[j_idx, 2] = _qaly_clean_stripe(x_cols[j_idx])
    }
    st_matrix(nm_betas, betas)
    st_matrixrowstripe(nm_betas, b_rstripe)
    st_matrixcolstripe(nm_betas, b_cstripe)

    st_matrix(nm_lsig, lsig)
    st_matrixcolstripe(nm_lsig, c_stripe)
    st_matrix(nm_sig, sig)
    st_matrixcolstripe(nm_sig, c_stripe)
    st_matrix(nm_sh, sh)
    st_matrixcolstripe(nm_sh, c_stripe)

    if (rows(deltas) > 0 & cols(deltas) > 0) {
        d_rstripe = J(rows(deltas), 2, "")
        for (c_idx = 1; c_idx <= rows(deltas); c_idx++) {
            d_rstripe[c_idx, 2] = "prob" + strofreal(c_idx)
        }
        d_cstripe = J(cols(deltas), 2, "")
        for (j_idx = 1; j_idx <= cols(deltas); j_idx++) {
            d_cstripe[j_idx, 2] = _qaly_clean_stripe(w_cols[j_idx])
        }
        st_matrix(nm_del, deltas)
        st_matrixrowstripe(nm_del, d_rstripe)
        st_matrixcolstripe(nm_del, d_cstripe)
        st_local("has_deltas", "1")
    }
    else {
        st_local("has_deltas", "0")
    }

    sc = (
        n_obs,
        _qaly_json_num(fit, "n_params"),
        n_comp,
        _qaly_json_num(fit, "dof_residual"),
        _qaly_json_num(fit, "log_likelihood"),
        _qaly_json_num(fit, "aic"),
        _qaly_json_num(fit, "aicc"),
        _qaly_json_num(fit, "bic"),
        _qaly_json_num(fit, "converged"),
        _qaly_json_num(fit, "em_iterations"),
        _qaly_json_num(fit, "bfgs_iterations"),
        _qaly_json_num(fit, "grad_inf_norm"),
        _qaly_json_num(fit, "hessian_cond_est"),
        _qaly_json_num(est, "fitted_mean"),
        _qaly_json_num(root, "elapsed_ms"),
        _qaly_json_num(root, "threads")
    )
    st_matrix(nm_sc, sc)
    st_local("n_obs_str", strtrim(strofreal(n_obs, "%16.0f")))
}

void _qaly_parse_daly(
    string scalar json_path,
    string scalar nm_sc,
    string scalar nm_mc,
    string scalar nm_cause
)
{
    string scalar root, est, det, mc, yll_o, yld_o, daly_o, causes_arr, item, cname
    real rowvector sc, mc_v, crow
    real matrix cmat
    string matrix rstripe, cstripe
    real scalar n, i, idx

    root = _qaly_read_all(json_path)
    est  = _qaly_json_obj(root, "estimates")
    mc   = _qaly_json_obj(est, "monte_carlo")

    if (mc != "") {
        det = _qaly_json_obj(est, "deterministic")
        yll_o  = _qaly_json_obj(mc, "total_yll")
        yld_o  = _qaly_json_obj(mc, "total_yld")
        daly_o = _qaly_json_obj(mc, "total_daly")
        mc_v = (
            _qaly_json_num(mc, "n_draws"),
            _qaly_json_num(yll_o, "mean"),
            _qaly_json_num(yll_o, "median"),
            _qaly_json_num(yll_o, "sd"),
            _qaly_json_num(yll_o, "ui_lower_95"),
            _qaly_json_num(yll_o, "ui_upper_95"),
            _qaly_json_num(yld_o, "mean"),
            _qaly_json_num(yld_o, "median"),
            _qaly_json_num(yld_o, "sd"),
            _qaly_json_num(yld_o, "ui_lower_95"),
            _qaly_json_num(yld_o, "ui_upper_95"),
            _qaly_json_num(daly_o, "mean"),
            _qaly_json_num(daly_o, "median"),
            _qaly_json_num(daly_o, "sd"),
            _qaly_json_num(daly_o, "ui_lower_95"),
            _qaly_json_num(daly_o, "ui_upper_95")
        )
        st_matrix(nm_mc, mc_v)
        st_local("has_mc", "1")
    }
    else {
        det = est
        st_local("has_mc", "0")
    }

    sc = (
        _qaly_json_num(det, "total_population"),
        _qaly_json_num(det, "total_yll"),
        _qaly_json_num(det, "total_yld"),
        _qaly_json_num(det, "total_daly"),
        _qaly_json_num(det, "total_crude_daly_rate_100k"),
        _qaly_json_num(det, "n_causes"),
        _qaly_json_num(det, "n_ages"),
        _qaly_json_num(root, "elapsed_ms"),
        _qaly_json_num(root, "threads")
    )
    st_matrix(nm_sc, sc)

    causes_arr = _qaly_json_arr(det, "by_cause")
    cmat = J(0, 5, .)
    rstripe = J(0, 2, "")
    n = strlen(causes_arr)
    i = 2
    idx = 0
    while (i < n) {
        if (substr(causes_arr, i, 1) == "{") {
            item = _qaly_json_extract_balanced(causes_arr, i)
            idx++
            crow = (
                _qaly_json_num(item, "cause_id"),
                _qaly_json_num(item, "yll"),
                _qaly_json_num(item, "yld"),
                _qaly_json_num(item, "daly"),
                _qaly_json_num(item, "crude_daly_rate_100k")
            )
            cmat = cmat \ crow
            cname = _qaly_json_str(item, "cause_name")
            if (cname == "") cname = "cause_" + strofreal(idx)
            rstripe = rstripe \ ("", _qaly_clean_stripe(cname))
            i = i + strlen(item)
            continue
        }
        i++
    }

    if (rows(cmat) > 0) {
        cstripe = ("", "cause_id" \ "", "yll" \ "", "yld" \ "", "daly" \ "", "crude_rate_100k")
        st_matrix(nm_cause, cmat)
        st_matrixrowstripe(nm_cause, rstripe)
        st_matrixcolstripe(nm_cause, cstripe)
        st_local("has_causes", "1")
    }
    else {
        st_local("has_causes", "0")
    }
}

void _qaly_parse_eq5d(string scalar json_path, string scalar nm_eq, string scalar nm_meta)
{
    string scalar root, est, obj
    string rowvector countries
    real matrix M
    string matrix rstripe, cstripe
    real scalar i

    root = _qaly_read_all(json_path)
    est  = _qaly_json_obj(root, "estimates")
    countries = ("US", "UK", "DE")
    M = J(3, 10, .)

    for (i = 1; i <= 3; i++) {
        obj = _qaly_json_obj(est, countries[i])
        M[i, 1]  = _qaly_json_num(obj, "count")
        M[i, 2]  = _qaly_json_num(obj, "mean")
        M[i, 3]  = _qaly_json_num(obj, "sd")
        M[i, 4]  = _qaly_json_num(obj, "min")
        M[i, 5]  = _qaly_json_num(obj, "q25")
        M[i, 6]  = _qaly_json_num(obj, "median")
        M[i, 7]  = _qaly_json_num(obj, "q75")
        M[i, 8]  = _qaly_json_num(obj, "max")
        M[i, 9]  = _qaly_json_num(obj, "prop_full_health")
        M[i, 10] = _qaly_json_num(obj, "prop_worse_than_dead")
    }

    rstripe = ("", "US" \ "", "UK" \ "", "DE")
    cstripe = (
        "", "count" \
        "", "mean" \
        "", "sd" \
        "", "min" \
        "", "q25" \
        "", "median" \
        "", "q75" \
        "", "max" \
        "", "prop_full" \
        "", "prop_wtd"
    )
    st_matrix(nm_eq, M)
    st_matrixrowstripe(nm_eq, rstripe)
    st_matrixcolstripe(nm_eq, cstripe)
    st_matrix(nm_meta, J(1, 1, _qaly_json_num(root, "elapsed_ms")))
}

void _qaly_parse_score(string scalar json_path, string scalar nm_sc)
{
    string scalar root
    root = _qaly_read_all(json_path)
    st_matrix(nm_sc, (_qaly_json_num(root, "utility"), _qaly_json_num(root, "state")))
    st_local("ctry_out", _qaly_json_str(root, "country"))
}

end
