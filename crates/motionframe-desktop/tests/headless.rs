// Integration tests: CLI `convert` subcommand.

use std::process::Command;

#[test]
fn convert_help_is_available() {
    let output = Command::new(env!("CARGO_BIN_EXE_motionframe"))
        .arg("convert")
        .arg("--help")
        .output()
        .expect("run motionframe convert --help");

    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).expect("stdout is utf8");
    assert!(stdout.contains("Usage:"));
    assert!(stdout.contains("--input"));
    assert!(stdout.contains("--output"));
}

#[test]
fn headless_flag_is_rejected() {
    let output = Command::new(env!("CARGO_BIN_EXE_motionframe"))
        .arg("--headless")
        .output()
        .expect("run motionframe --headless");

    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8(output.stderr).expect("stderr is utf8");
    assert!(stderr.contains("unexpected argument '--headless'"));
}

#[test]
fn convert_explosion00_produces_outputs() {
    let out_prefix = std::env::temp_dir().join("motionframe_convert_test");
    let color = out_prefix.with_file_name("motionframe_convert_test_color_atlas.tga");
    let motion = out_prefix.with_file_name("motionframe_convert_test_motion_atlas.tga");
    let meta = out_prefix.with_file_name("motionframe_convert_test_meta.json");
    let _ = std::fs::remove_file(&color);
    let _ = std::fs::remove_file(&motion);
    let _ = std::fs::remove_file(&meta);

    let input_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("fixtures")
        .join("explosion00");

    let status = Command::new(env!("CARGO_BIN_EXE_motionframe"))
        .arg("convert")
        .arg("--input")
        .arg(&input_dir)
        .arg("--output")
        .arg(&out_prefix)
        .arg("--overwrite")
        .status()
        .expect("run motionframe convert");

    assert!(status.success(), "convert exited with failure");
    assert!(color.exists(), "color atlas not found: {}", color.display());
    assert!(
        motion.exists(),
        "motion atlas not found: {}",
        motion.display()
    );
    assert!(meta.exists(), "metadata not found: {}", meta.display());

    let parsed: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&meta).expect("read metadata"))
            .expect("metadata json");
    assert!(parsed["strength"].is_number());
    assert!(parsed["total_frames"].is_number());

    let _ = std::fs::remove_file(&color);
    let _ = std::fs::remove_file(&motion);
    let _ = std::fs::remove_file(&meta);
}

#[test]
fn convert_refuses_existing_outputs_without_overwrite() {
    let out_prefix = std::env::temp_dir().join("motionframe_convert_existing");
    let color = out_prefix.with_file_name("motionframe_convert_existing_color_atlas.tga");
    std::fs::write(&color, b"existing").expect("write existing output");

    let input_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("fixtures")
        .join("explosion00");

    let output = Command::new(env!("CARGO_BIN_EXE_motionframe"))
        .arg("convert")
        .arg("--input")
        .arg(&input_dir)
        .arg("--output")
        .arg(&out_prefix)
        .output()
        .expect("run motionframe convert");

    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8(output.stderr).expect("stderr is utf8");
    assert!(stderr.contains("already exists"));

    let _ = std::fs::remove_file(color);
}

#[test]
fn convert_config_with_cli_override_changes_metadata() {
    let dir = std::env::temp_dir();
    let config_path = dir.join("motionframe_convert_config.toml");
    let out_prefix = dir.join("motionframe_convert_config_out");
    let color = out_prefix.with_file_name("motionframe_convert_config_out_color_atlas.tga");
    let motion = out_prefix.with_file_name("motionframe_convert_config_out_motion_atlas.tga");
    let meta = out_prefix.with_file_name("motionframe_convert_config_out_meta.json");
    let _ = std::fs::remove_file(&color);
    let _ = std::fs::remove_file(&motion);
    let _ = std::fs::remove_file(&meta);

    let input_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("fixtures")
        .join("explosion00");

    std::fs::write(
        &config_path,
        format!(
            r#"
input = "{}"
output = "unused/from-config"
output_count = 4
layout = "auto"
progress = "none"
"#,
            input_dir.display()
        ),
    )
    .expect("write config");

    let status = Command::new(env!("CARGO_BIN_EXE_motionframe"))
        .arg("convert")
        .arg("--config")
        .arg(&config_path)
        .arg("--output")
        .arg(&out_prefix)
        .arg("--output-count")
        .arg("2")
        .arg("--overwrite")
        .status()
        .expect("run motionframe convert");

    assert!(status.success(), "convert exited with failure");
    let parsed: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&meta).expect("read metadata"))
            .expect("metadata json");
    assert_eq!(parsed["total_frames"], 2);

    let _ = std::fs::remove_file(config_path);
    let _ = std::fs::remove_file(&color);
    let _ = std::fs::remove_file(&motion);
    let _ = std::fs::remove_file(&meta);
}

/// `cli::run` twice in one process: the second run must not panic setting up
/// logging.
#[test]
fn cli_run_twice_in_one_process() {
    use clap::Parser as _;

    let dir = std::env::temp_dir().join(format!("motionframe_run_twice_{}", std::process::id()));
    let (input, output) = (dir.join("in"), dir.join("out"));
    std::fs::create_dir_all(&input).expect("create input dir");
    std::fs::create_dir_all(&output).expect("create output dir");
    let fixture =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/explosion00");
    for i in 1..=3 {
        let name = format!("explosion00-frame{i:03}.tga");
        std::fs::copy(fixture.join(&name), input.join(&name)).expect("copy frame");
    }

    for _ in 0..2 {
        let cli = motionframe_desktop::cli::Cli::try_parse_from([
            "motionframe".as_ref(),
            "convert".as_ref(),
            "--input".as_ref(),
            input.as_os_str(),
            "--output".as_ref(),
            output.join("run").as_os_str(),
            "--overwrite".as_ref(),
            "--quiet".as_ref(),
            "--flow-engine".as_ref(),
            "cpu".as_ref(),
        ])
        .expect("parse args");
        motionframe_desktop::cli::run(cli).expect("convert");
    }

    let _ = std::fs::remove_dir_all(dir);
}

/// With JSON progress, from the flag or the config file, a failed convert
/// reports its error as a JSON line, so every stderr line parses as JSON.
#[test]
fn convert_reports_errors_as_json_lines_in_json_mode() {
    let dir = std::env::temp_dir().join(format!("motionframe_json_error_{}", std::process::id()));
    let empty = dir.join("empty");
    std::fs::create_dir_all(&empty).expect("create empty input dir");
    let config = dir.join("json.toml");
    std::fs::write(&config, "progress = \"json\"\n").expect("write config");
    let missing = dir.join("missing");
    let output = dir.join("out");

    let cases: [(&[&std::ffi::OsStr], i32); 3] = [
        // Fails building the job: no such input.
        (
            &[
                "--progress".as_ref(),
                "json".as_ref(),
                "--input".as_ref(),
                missing.as_os_str(),
            ],
            1,
        ),
        // Fails loading frames: no images.
        (
            &[
                "--progress".as_ref(),
                "json".as_ref(),
                "--input".as_ref(),
                empty.as_os_str(),
            ],
            1,
        ),
        // JSON set by the config file.
        (
            &[
                "--config".as_ref(),
                config.as_os_str(),
                "--input".as_ref(),
                missing.as_os_str(),
            ],
            1,
        ),
    ];
    for (args, code) in cases {
        let run = Command::new(env!("CARGO_BIN_EXE_motionframe"))
            .arg("convert")
            .args(args)
            .arg("--output")
            .arg(&output)
            .output()
            .expect("run motionframe convert");

        let stderr = String::from_utf8(run.stderr).expect("stderr is utf8");
        assert_eq!(run.status.code(), Some(code), "{args:?}: {stderr}");
        let events: Vec<serde_json::Value> = stderr
            .lines()
            .map(|line| serde_json::from_str(line).unwrap_or_else(|e| panic!("{e}: {line}")))
            .collect();
        let last = events.last().expect("an error event");
        assert_eq!(last["event"], "error", "{args:?}: {stderr}");
        assert!(last["message"].is_string(), "{args:?}: {stderr}");
    }

    let _ = std::fs::remove_dir_all(dir);
}
