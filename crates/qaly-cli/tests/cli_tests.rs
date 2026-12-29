//! End-to-end CLI integration tests for `qaly`.
//!
//! Covers `demo`, `estimate`, `parity`, `bench`, utility subcommands, and invalid-argument
//! error exit codes.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

fn qaly_bin() -> &'static str {
    env!("CARGO_BIN_EXE_qaly")
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn run_qaly(args: &[&str]) -> Output {
    Command::new(qaly_bin())
        .args(args)
        .output()
        .expect("failed to execute qaly binary")
}

fn make_temp_dir(tag: &str) -> PathBuf {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("qaly_cli_{tag}_{ts}"));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn test_cli_help_version_tariffs_score_ref_lt() {
    let help = run_qaly(&["--help"]);
    assert!(help.status.success());
    let help_out = String::from_utf8_lossy(&help.stdout);
    assert!(help_out.contains("PRODUCTION COMMANDS:"));
    assert!(help_out.contains("estimate"));
    assert!(help_out.contains("parity"));
    assert!(help_out.contains("bench"));
    assert!(help_out.contains("demo"));

    let ver = run_qaly(&["--version"]);
    assert!(ver.status.success());
    assert!(String::from_utf8_lossy(&ver.stdout).contains("qaly "));

    let tariffs = run_qaly(&["tariffs"]);
    assert!(tariffs.status.success());
    let t_out = String::from_utf8_lossy(&tariffs.stdout);
    assert!(t_out.contains("[US]"));
    assert!(t_out.contains("[UK]"));
    assert!(t_out.contains("[DE]"));

    let score = run_qaly(&["score", "--country", "us", "--state", "21231"]);
    assert!(score.status.success());
    let s_out = String::from_utf8_lossy(&score.stdout);
    assert!(s_out.contains("\"country\":\"US\""));
    assert!(s_out.contains("\"state\":21231"));
    assert!(s_out.contains("0.738000"));

    let ref_lt = run_qaly(&["ref-lt"]);
    assert!(ref_lt.status.success());
    let r_out = String::from_utf8_lossy(&ref_lt.stdout);
    assert!(r_out.contains("86.02"));
    assert!(r_out.contains("1.56"));
}

#[test]
fn test_cli_demo_succeeds() {
    let out = run_qaly(&["demo", "--draws", "250", "--threads", "2"]);
    assert!(
        out.status.success(),
        "demo failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("[1] EQ-5D-5L Value-Set Scoring"));
    assert!(stdout.contains("[2] 3-Component ALDVMM Mixture MLE"));
    assert!(stdout.contains("[3] GBD Burden of Disease"));
    assert!(stdout.contains("Total DALY:"));
}

#[test]
fn test_cli_estimate_eq5d_daly_and_aldvmm() {
    let root = workspace_root();
    let tmp = make_temp_dir("estimate");

    // 1. EQ-5D states CSV
    let eq_csv = root.join("benchmarks/data/eq5d_states.csv");
    let eq_out_json = tmp.join("eq5d_est.json");
    let res_eq = run_qaly(&[
        "estimate",
        "--input",
        eq_csv.to_str().expect("path"),
        "--output",
        eq_out_json.to_str().expect("path"),
        "--threads",
        "2",
    ]);
    assert!(
        res_eq.status.success(),
        "estimate eq5d failed: {}",
        String::from_utf8_lossy(&res_eq.stderr)
    );
    let eq_stdout = String::from_utf8_lossy(&res_eq.stdout);
    assert!(eq_stdout.contains("\"command\":\"estimate\""));
    assert!(eq_stdout.contains("\"mode\":\"eq5d\""));
    assert!(eq_stdout.contains("\"elapsed_ms\":"));
    let eq_file = fs::read_to_string(&eq_out_json).expect("read eq json");
    assert!(eq_file.contains("\"US\"") && eq_file.contains("\"UK\"") && eq_file.contains("\"DE\""));

    // 2. GBD 20x50 DALY CSV
    let daly_csv = root.join("benchmarks/data/daly_20x50.csv");
    let daly_out_json = tmp.join("daly_est.json");
    let res_daly = run_qaly(&[
        "estimate",
        "--input",
        daly_csv.to_str().expect("path"),
        "--output",
        daly_out_json.to_str().expect("path"),
        "--draws",
        "100",
        "--threads",
        "2",
    ]);
    assert!(
        res_daly.status.success(),
        "estimate daly failed: {}",
        String::from_utf8_lossy(&res_daly.stderr)
    );
    let daly_stdout = String::from_utf8_lossy(&res_daly.stdout);
    assert!(daly_stdout.contains("\"mode\":\"daly\""));
    assert!(daly_stdout.contains("\"monte_carlo\":"));
    assert!(daly_stdout.contains("\"total_daly\""));

    // 3. ALDVMM CSV on parity dataset
    let aldvmm_csv = root.join("benchmarks/data/parity.csv");
    let res_ald = run_qaly(&[
        "estimate",
        "--input",
        aldvmm_csv.to_str().expect("path"),
        "--restarts",
        "2",
        "--threads",
        "2",
    ]);
    assert!(
        res_ald.status.success(),
        "estimate aldvmm failed: {}",
        String::from_utf8_lossy(&res_ald.stderr)
    );
    let ald_stdout = String::from_utf8_lossy(&res_ald.stdout);
    assert!(ald_stdout.contains("\"mode\":\"aldvmm\""));
    assert!(ald_stdout.contains("\"log_likelihood\":"));
    assert!(ald_stdout.contains("\"std_errors_sandwich_dof\":"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_cli_parity_succeeds_and_writes_json() {
    let root = workspace_root();
    let tmp = make_temp_dir("parity");
    let parity_csv = root.join("benchmarks/data/parity.csv");
    let out_json = tmp.join("parity_out.json");

    let res = run_qaly(&[
        "parity",
        "--input",
        parity_csv.to_str().expect("path"),
        "--output",
        out_json.to_str().expect("path"),
        "--restarts",
        "2",
        "--threads",
        "2",
    ]);
    assert!(
        res.status.success(),
        "parity failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let stdout = String::from_utf8_lossy(&res.stdout);
    assert!(stdout.contains("\"command\":\"parity\""));
    assert!(stdout.contains("\"reference_checks\":"));
    assert!(stdout.contains("\"eq5d5l\":"));
    assert!(stdout.contains("\"life_table\":"));
    let written = fs::read_to_string(&out_json).expect("read parity json");
    assert!(written.contains("\"chiang_silcocks_e0\""));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_cli_bench_succeeds_and_reports_timings() {
    let root = workspace_root();
    let tmp = make_temp_dir("bench");
    let eq_csv = root.join("benchmarks/data/eq5d_states.csv");
    let out_json = tmp.join("bench_out.json");

    let res = run_qaly(&[
        "bench",
        "--input",
        eq_csv.to_str().expect("path"),
        "--runs",
        "3",
        "--threads",
        "2",
        "--output",
        out_json.to_str().expect("path"),
    ]);
    assert!(
        res.status.success(),
        "bench failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let stdout = String::from_utf8_lossy(&res.stdout);
    assert!(stdout.contains("\"command\":\"bench\""));
    assert!(stdout.contains("\"cold_ms\":"));
    assert!(stdout.contains("\"warm_median_ms\":"));
    assert!(stdout.contains("\"median_ms\":"));
    assert!(stdout.contains("\"scale_ms_median\":"));
    assert!(stdout.contains("\"threads_scaling\":"));
    assert!(stdout.contains("\"threads_1_ms\":"));
    assert!(stdout.contains("\"threads_n_ms\":"));
    assert!(stdout.contains("\"speedup_x\":"));
    assert!(stdout.contains("\"key_estimates\":"));
    let written = fs::read_to_string(&out_json).expect("read bench json");
    assert!(written.contains("\"warm_runs_ms\":"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_cli_invalid_arguments_return_nonzero_exit_codes() {
    let invalid_invocations: &[&[&str]] = &[
        &["unknown-subcommand"],
        &["estimate"],
        &["parity"],
        &["bench"],
        &["aldvmm"],
        &["daly"],
        &["demo", "--unknown-flag"],
        &["demo", "--threads", "0"],
        &["demo", "--threads", "abc"],
        &["bench", "--input", "x.csv", "--runs", "0"],
        &["estimate", "--input", "x.csv", "--mode", "invalid_mode"],
        &["score", "--country", "us", "--state", "99999"],
        &["score", "--country", "fr", "--state", "11111"],
        &["score", "--country", "us"],
        &["tariffs", "--country", "zz"],
        &[
            "estimate",
            "--input",
            "/tmp/definitely_missing_qaly_file_12345.csv",
        ],
    ];

    for args in invalid_invocations {
        let out = run_qaly(args);
        assert!(
            !out.status.success(),
            "expected non-zero exit for args={args:?}, got success with stdout={}",
            String::from_utf8_lossy(&out.stdout)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("error:"),
            "expected `error:` diagnostic on stderr for args={args:?}, got `{stderr}`"
        );
    }
}
