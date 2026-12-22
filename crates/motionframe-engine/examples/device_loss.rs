//! Proves a GPU device lost mid-run falls back to the CPU without aborting or
//! hanging.
//!
//! Destroys the device at each flow progress report in turn, then from another
//! thread at delays spread over a GPU run. Then makes the poller's device poll
//! panic at each report, as wgpu does when it polls a lost Vulkan device. Each
//! run must return output bit-identical to the CPU engine's (fallback) or,
//! when the failure came after the GPU had all its work, to the GPU engine's,
//! and then the next run on that engine must fall back. Flow progress must
//! stay in [0.1, 0.85], never move backward, and, after the failure, report at
//! least as many steps as a CPU run does, so the bar keeps moving through the
//! CPU recompute. The engine must report itself lost. Finally a freshly
//! detected engine must run on the GPU again.
//!
//! Build in release, the profile that ships:
//! `cargo run --release -p motionframe-engine --example device_loss -- <dir> [delay_trials]`
//!
//! Exits 1 listing every failed check, 3 if a trial hangs, 101 on an uncaught
//! panic.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use motionframe_engine::flow::gpu::GpuFlow;
use motionframe_engine::flow::FlowEngine;
use motionframe_engine::io::{tga, InMemoryFrames};
use motionframe_engine::pipeline::run::{calculate_required_frames, run_pipeline, EncodeResult};
use motionframe_engine::pipeline::{Flow, GenerateOptions, ImageRgba8, Progress};

/// A trial running longer than this counts as a hang.
const HANG: Duration = Duration::from_mins(1);

fn load_frames(dir: &std::path::Path) -> Vec<ImageRgba8> {
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    paths.sort();
    paths.iter().map(|p| tga::load_rgba(p).unwrap()).collect()
}

/// Flow-stage progress fractions in order, each with when it was reported.
type Reports = Vec<(f32, Instant)>;

/// Run the pipeline, calling `on_flow_report(n)` at the n-th flow progress
/// report. Returns the result and every flow-stage report.
fn run(
    frames: &[ImageRgba8],
    opts: &GenerateOptions,
    engine: &FlowEngine,
    on_flow_report: &(dyn Fn(usize) + Sync),
) -> (EncodeResult, Reports) {
    let reports = Mutex::new(Vec::new());
    let progress = |p: Progress| {
        if let Progress::Stage { name, fraction } = p {
            if name == "Computing flow" {
                let mut reports = reports.lock().unwrap();
                reports.push((fraction, Instant::now()));
                on_flow_report(reports.len());
            }
        }
    };
    let source = InMemoryFrames::new(frames.to_vec()).unwrap();
    let result = pollster::block_on(run_pipeline(
        &source,
        opts,
        engine,
        &progress,
        &Arc::default(),
    ))
    .expect("pipeline failed");
    (result, reports.into_inner().unwrap())
}

fn bit_identical(a: &EncodeResult, b: &EncodeResult) -> bool {
    let flows_equal = |fa: &Flow, fb: &Flow| {
        fa.data.len() == fb.data.len()
            && fa.data.iter().zip(&fb.data).all(|(va, vb)| {
                va[0].to_bits() == vb[0].to_bits() && va[1].to_bits() == vb[1].to_bits()
            })
    };
    a.flows.len() == b.flows.len()
        && a.flows
            .iter()
            .zip(&b.flows)
            .all(|(fa, fb)| flows_equal(fa, fb))
        && a.motion_atlas.data == b.motion_atlas.data
}

/// Max end-point error in pixels between two runs' flows.
fn max_epe(a: &EncodeResult, b: &EncodeResult) -> f32 {
    a.flows
        .iter()
        .zip(&b.flows)
        .flat_map(|(fa, fb)| {
            let (w, h) = (fa.width as f32, fa.height as f32);
            fa.data
                .iter()
                .zip(&fb.data)
                .map(move |(va, vb)| ((va[0] - vb[0]) * w).hypot((va[1] - vb[1]) * h))
        })
        .fold(0.0, f32::max)
}

fn progress_ok(reports: &Reports) -> bool {
    reports.iter().all(|(f, _)| (0.1..=0.85).contains(f))
        && reports.windows(2).all(|w| w[0].0 <= w[1].0)
        && reports.last().map(|r| r.0) == Some(0.85)
}

/// Reports between the stage's start and end reports, after `since`.
fn steps_after(reports: &Reports, since: Instant) -> usize {
    reports
        .iter()
        .filter(|&&(f, t)| t > since && f > 0.1 && f < 0.85)
        .count()
}

fn detect_gpu() -> FlowEngine {
    let engine = pollster::block_on(FlowEngine::detect());
    assert!(
        matches!(engine, FlowEngine::Gpu(_)),
        "no GPU engine: {}",
        engine.describe()
    );
    engine
}

const fn gpu_of(engine: &FlowEngine) -> &GpuFlow {
    match engine {
        FlowEngine::Gpu(gpu) => gpu,
        FlowEngine::Cpu => panic!("CPU engine"),
    }
}

/// Exit with code 3 if a trial runs longer than [`HANG`].
struct Watchdog {
    epoch: Instant,
    started_ms: Arc<AtomicU64>,
}

impl Watchdog {
    fn start() -> Self {
        let epoch = Instant::now();
        let started_ms = Arc::new(AtomicU64::new(u64::MAX));
        let watched = Arc::clone(&started_ms);
        std::thread::spawn(move || loop {
            std::thread::sleep(Duration::from_secs(1));
            let started = watched.load(Ordering::Relaxed);
            let now = epoch.elapsed().as_millis() as u64;
            if started != u64::MAX && now - started > HANG.as_millis() as u64 {
                eprintln!("HANG: a trial ran longer than {HANG:?}");
                std::process::exit(3);
            }
        });
        Self { epoch, started_ms }
    }

    fn trial<T>(&self, f: impl FnOnce() -> T) -> T {
        let now = self.epoch.elapsed().as_millis() as u64;
        self.started_ms.store(now, Ordering::Relaxed);
        let out = f();
        self.started_ms.store(u64::MAX, Ordering::Relaxed);
        out
    }
}

/// Every frame analyzed at frame skip 3, with an atlas that fits them all.
fn options(frame_count: usize) -> GenerateOptions {
    let frame_skip = 3;
    let slots = calculate_required_frames(frame_count, frame_skip) as u32;
    let cols = f64::from(slots).sqrt().ceil() as u32;
    GenerateOptions {
        frame_skip,
        analyze_skipped_frames: true,
        is_loop: true,
        atlas_dims: (cols, slots.div_ceil(cols)),
        ..GenerateOptions::default()
    }
}

// allow(too_many_lines): one sequential script of trials sharing the checks.
#[allow(clippy::too_many_lines)]
fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let args: Vec<String> = std::env::args().collect();
    let frames = load_frames(std::path::Path::new(&args[1]));
    let delay_trials: u32 = args.get(2).map_or(20, |s| s.parse().unwrap());

    let opts = options(frames.len());
    let watchdog = Watchdog::start();

    let (cpu, cpu_progress) = run(&frames, &opts, &FlowEngine::Cpu, &|_| {});
    let start = Instant::now();
    let (gpu, _) = run(&frames, &opts, &detect_gpu(), &|_| {});
    let gpu_seconds = start.elapsed().as_secs_f64();
    // Reports between the stage's start and end.
    let cpu_steps = cpu_progress.len() - 2;
    println!(
        "{} frames, {} flows, {} flow progress reports; GPU pipeline {gpu_seconds:.3}s, \
         GPU-vs-CPU max EPE {:.2e} px",
        frames.len(),
        cpu.flows.len(),
        cpu_progress.len(),
        max_epe(&cpu, &gpu)
    );
    assert!(progress_ok(&cpu_progress), "CPU progress: {cpu_progress:?}");
    assert!(!bit_identical(&cpu, &gpu), "GPU output equals the CPU's");

    let mut failures: Vec<String> = Vec::new();
    let mut check = |label: &str,
                     engine: &FlowEngine,
                     result: &EncodeResult,
                     progress: &Reports,
                     failed_at: Instant| {
        let outcome = if bit_identical(result, &cpu) {
            let steps = steps_after(progress, failed_at);
            if steps < cpu_steps {
                failures.push(format!(
                    "{label}: {steps} progress steps after the failure, a CPU run makes \
                     {cpu_steps}"
                ));
            }
            "CPU fallback, output equals CPU"
        } else if bit_identical(result, &gpu) {
            // The failure came after the GPU had all its work, so no poll saw
            // it and only the next run on this engine does.
            let (next, next_progress) = run(&frames, &opts, engine, &|_| {});
            if !bit_identical(&next, &cpu) || !progress_ok(&next_progress) {
                failures.push(format!("{label}: the next run did not fall back"));
            }
            "GPU finished first, output equals GPU; the next run fell back, output equals CPU"
        } else {
            failures.push(format!(
                "{label}: output equals neither the CPU's nor the GPU's"
            ));
            "OUTPUT MISMATCH"
        };
        if !progress_ok(progress) {
            failures.push(format!("{label}: flow progress {progress:?}"));
        }
        if !gpu_of(engine).is_lost() {
            failures.push(format!("{label}: engine not marked lost"));
        }
        println!("{label}: {outcome}");
    };

    // Fail the GPU at flow report `at`: report 1 is the flow stage's start,
    // the last its end at 0.85.
    let mut fail_at_each_report = |kind: &str, fail: fn(&GpuFlow)| {
        for at in 1..cpu_progress.len() {
            watchdog.trial(|| {
                let engine = detect_gpu();
                let failed_at = Mutex::new(Instant::now());
                let (result, progress) = run(&frames, &opts, &engine, &|n| {
                    if n == at {
                        *failed_at.lock().unwrap() = Instant::now();
                        fail(gpu_of(&engine));
                    }
                });
                let failed_at = failed_at.into_inner().unwrap();
                check(
                    &format!("{kind} at report {at:>2}"),
                    &engine,
                    &result,
                    &progress,
                    failed_at,
                );
            });
        }
    };
    fail_at_each_report("loss", GpuFlow::simulate_device_loss);
    fail_at_each_report("poll panic", GpuFlow::simulate_poll_panic);

    for i in 0..delay_trials {
        let delay = Duration::from_secs_f64(gpu_seconds * f64::from(i) / f64::from(delay_trials));
        watchdog.trial(|| {
            let engine = detect_gpu();
            let (failed_at, (result, progress)) = std::thread::scope(|s| {
                let loss = s.spawn(|| {
                    std::thread::sleep(delay);
                    let at = Instant::now();
                    gpu_of(&engine).simulate_device_loss();
                    at
                });
                let out = run(&frames, &opts, &engine, &|_| {});
                (loss.join().unwrap(), out)
            });
            let label = format!("loss after {:>5.1} ms", delay.as_secs_f64() * 1e3);
            check(&label, &engine, &result, &progress, failed_at);
        });
    }

    watchdog.trial(|| {
        let engine = detect_gpu();
        let (result, _) = run(&frames, &opts, &engine, &|_| {});
        let ran_on_gpu = !gpu_of(&engine).is_lost() && bit_identical(&result, &gpu);
        println!(
            "fresh detect: {}, output equals the first GPU run: {ran_on_gpu}",
            engine.describe()
        );
        if !ran_on_gpu {
            failures.push("fresh engine did not reproduce the GPU output".into());
        }
    });

    if !failures.is_empty() {
        println!("FAILED checks:");
        for f in &failures {
            println!("  {f}");
        }
        std::process::exit(1);
    }
    println!("all checks passed");
}
