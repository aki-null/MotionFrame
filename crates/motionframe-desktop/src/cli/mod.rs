pub mod args;
pub mod config;
pub mod error;
pub mod job;
pub mod run;

pub use args::Cli;
pub use error::CliError;

/// Entry point: dispatch `convert` subcommand or launch GUI. Prints the error
/// it returns to stderr.
pub fn run(cli: Cli) -> Result<(), CliError> {
    match cli.command {
        Some(args::Command::Convert(args)) => {
            let mut json = args.progress == Some(args::ProgressArg::Json);
            convert(&args, &mut json).inspect_err(|e| report_error(e, json))
        }
        None => {
            init_logging(false, false);
            crate::app::run_gui()
                .map_err(|e| CliError::Gui(format!("{e}")))
                .inspect_err(|e| report_error(e, false))
        }
    }
}

/// Run `convert`, setting `json` once the config decides the progress mode.
fn convert(args: &args::ConvertArgs, json: &mut bool) -> Result<(), CliError> {
    let cfg = if let Some(path) = &args.config {
        config::CliConfig::load(path)?
    } else {
        config::CliConfig::default()
    };
    let cfg = cfg.merge_args(args)?;
    *json = cfg.progress == Some(config::ProgressMode::Json);
    let convert_job = job::ConvertJob::from_config(cfg)?;
    init_logging(*json, convert_job.progress == config::ProgressMode::None);
    run::run_convert(convert_job)
}

/// Print `e` to stderr, as a JSON line when progress is JSON.
fn report_error(e: &CliError, json: bool) {
    if json {
        let event = serde_json::json!({ "event": "error", "message": e.to_string() });
        eprintln!("{event}");
    } else {
        eprintln!("error: {e}");
    }
}

/// Log to stderr at info level, wgpu's backend at warn: it logs adapter
/// capabilities at info on Vulkan. `RUST_LOG` overrides the filter.
///
/// With `json`, stderr carries JSON progress events, so each log record and
/// panic message becomes one JSON line too. With `quiet` (`--quiet` or
/// `--progress none`), only warnings and errors are logged.
///
/// The first call in a process sets the logger and the panic hook; later
/// calls change neither.
fn init_logging(json: bool, quiet: bool) {
    use std::io::Write as _;
    static PANIC_HOOK: std::sync::Once = std::sync::Once::new();

    let default_filter = if quiet { "warn" } else { "info,wgpu_hal=warn" };
    let mut builder =
        env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(default_filter));
    if json {
        builder.format(|buf, record| {
            let event = serde_json::json!({
                "event": "log",
                "level": record.level().as_str(),
                "target": record.target(),
                "message": record.args().to_string(),
            });
            writeln!(buf, "{event}")
        });
    }
    // Fails when a logger exists, as on a second run in one process.
    let _ = builder.try_init();
    PANIC_HOOK.call_once(|| set_panic_hook(json));
}

/// Report panics as JSON lines with `json`, else as the default hook does,
/// except a GPU device poll's panic: the engine recovers from it and logs a
/// warning.
fn set_panic_hook(json: bool) {
    let report = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if motionframe_engine::flow::gpu::panic_is_recovered() {
            return;
        }
        if json {
            let event = serde_json::json!({ "event": "panic", "message": info.to_string() });
            eprintln!("{event}");
        } else {
            report(info);
        }
    }));
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use motionframe_engine::flow::gpu::GpuFlow;
    use motionframe_engine::pipeline::{FarnebackParams, ImageF32};

    /// The hook drops the panic of a device poll the engine recovers from,
    /// and reports any other panic.
    #[test]
    fn panic_hook_skips_only_the_recovered_poll_panic() {
        let Ok(gpu) = pollster::block_on(GpuFlow::new()) else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        // Stands in for the default hook, which the filter wraps. It forwards
        // to the hook it replaced, so a test panicking meanwhile still prints.
        let previous = Arc::new(std::panic::take_hook());
        let forward = Arc::clone(&previous);
        let reported = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&reported);
        std::panic::set_hook(Box::new(move |info| {
            sink.lock().unwrap().push(info.to_string());
            forward(info);
        }));
        super::set_panic_hook(false);

        gpu.simulate_poll_panic();
        let frames: Vec<ImageF32> = (0..2)
            .map(|_| ImageF32 {
                width: 64,
                height: 64,
                data: vec![0.0; 64 * 64],
            })
            .collect();
        let params = FarnebackParams::pipeline_tuned();
        let run = pollster::block_on(gpu.pair_flows(&frames, &[(0, 1)], &params));
        let other = std::thread::spawn(|| panic!("unrelated panic")).join();
        drop(std::panic::take_hook());
        std::panic::set_hook(Box::new(move |info| previous(info)));

        assert!(run.is_err() && gpu.is_lost(), "the poll did not panic");
        assert!(other.is_err());
        let reported = std::mem::take(&mut *reported.lock().unwrap());
        assert!(
            !reported
                .iter()
                .any(|m| m.contains("simulated Device::poll panic")),
            "{reported:?}"
        );
        assert!(
            reported.iter().any(|m| m.contains("unrelated panic")),
            "{reported:?}"
        );
    }
}
