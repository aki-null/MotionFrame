//! Times the flow stage and the full pipeline on a TGA sequence directory, on
//! the CPU and GPU engines, alternating runs so drift favors neither.
//!
//! `cargo run --release -p motionframe-engine --example flow_bench -- <dir> [frame_skip] [runs]`

use std::collections::HashMap;
use std::time::{Duration, Instant};

use motionframe_engine::flow::engine::Phase;
use motionframe_engine::flow::FlowEngine;
use motionframe_engine::io::{tga, InMemoryFrames};
use motionframe_engine::pipeline::analyze::{compute_flows_traced, plan_batches, BatchPlan};
use motionframe_engine::pipeline::run::{calculate_required_frames, run_pipeline};
use motionframe_engine::pipeline::{Flow, GenerateOptions, ImageF32, ImageRgba8};

const PHASES: [&str; 6] = [
    "setup",
    "upload",
    "encode",
    "await_gpu",
    "readback",
    "integrate",
];

const fn phase_name(phase: Phase) -> &'static str {
    match phase {
        Phase::Upload => "upload",
        Phase::Encode => "encode",
        Phase::AwaitGpu => "await_gpu",
        Phase::Readback => "readback",
        Phase::Integrate => "integrate",
    }
}

struct FlowRun {
    seconds: f64,
    flows: Vec<Flow>,
    phases: HashMap<&'static str, Duration>,
}

fn flow_stage(
    engine: &FlowEngine,
    plan: &BatchPlan,
    gray: &std::sync::Arc<[ImageF32]>,
    opts: &GenerateOptions,
) -> FlowRun {
    let mut events: Vec<(Phase, Instant)> = Vec::new();
    let start = Instant::now();
    let flows = pollster::block_on(compute_flows_traced(
        engine,
        plan,
        std::sync::Arc::clone(gray),
        opts,
        &std::sync::Arc::default(),
        &|_| {},
        &mut |phase| events.push((phase, Instant::now())),
    ))
    .expect("flow stage cancelled");
    let end = Instant::now();

    let mut phases: HashMap<&'static str, Duration> = HashMap::new();
    if let Some(&(_, first)) = events.first() {
        phases.insert("setup", first - start);
    }
    for (i, &(phase, t)) in events.iter().enumerate() {
        let until = events.get(i + 1).map_or(end, |&(_, next)| next);
        *phases.entry(phase_name(phase)).or_default() += until - t;
    }
    FlowRun {
        seconds: (end - start).as_secs_f64(),
        flows,
        phases,
    }
}

fn pipeline_seconds(rgba: &[ImageRgba8], opts: &GenerateOptions, engine: &FlowEngine) -> f64 {
    let source = InMemoryFrames::new(rgba.to_vec()).expect("frame source");
    let start = Instant::now();
    let result = pollster::block_on(run_pipeline(
        &source,
        opts,
        engine,
        &|_| {},
        &std::sync::Arc::default(),
    ));
    let seconds = start.elapsed().as_secs_f64();
    assert!(result.is_ok(), "pipeline failed");
    seconds
}

/// Mean and max end-point error in pixels between two flow lists.
fn epe(reference: &[Flow], other: &[Flow]) -> (f64, f32) {
    let mut sum = 0.0f64;
    let mut max = 0.0f32;
    let mut count = 0usize;
    for (fr, fo) in reference.iter().zip(other) {
        let (width, height) = (fr.width as f32, fr.height as f32);
        for (vr, vo) in fr.data.iter().zip(&fo.data) {
            let err = ((vr[0] - vo[0]) * width).hypot((vr[1] - vo[1]) * height);
            sum += f64::from(err);
            max = max.max(err);
            count += 1;
        }
    }
    (sum / count.max(1) as f64, max)
}

fn summary(values: &[f64]) -> String {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    format!(
        "median {median:.3}s  range {:.3}..{:.3}s  (n={})",
        sorted[0],
        sorted[sorted.len() - 1],
        sorted.len()
    )
}

/// TGA frames in name order, plus premultiplied luma in 0..255, the range the
/// pipeline feeds Farneback.
fn load_frames(dir: &std::path::Path) -> (Vec<ImageRgba8>, std::sync::Arc<[ImageF32]>) {
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    paths.sort();
    let rgba: Vec<_> = paths.iter().map(|p| tga::load_rgba(p).unwrap()).collect();
    let gray = rgba
        .iter()
        .map(|f| {
            let p = tga::premultiply_alpha(f);
            ImageF32 {
                width: p.width,
                height: p.height,
                data: p
                    .data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| {
                        0.299 * f32::from(c[0]) + 0.587 * f32::from(c[1]) + 0.114 * f32::from(c[2])
                    })
                    .collect(),
            }
        })
        .collect();
    (rgba, gray)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::Path::new(&args[1]);
    let frame_skip: u32 = args.get(2).map_or(3, |s| s.parse().unwrap());
    let runs: usize = args.get(3).map_or(5, |s| s.parse().unwrap());

    let (rgba, gray) = load_frames(dir);

    // One output frame per step over every frame: size the atlas to fit them
    // all, or the pipeline rejects long sequences with `AtlasOverflow`.
    let slots = calculate_required_frames(gray.len(), frame_skip) as u32;
    let cols = f64::from(slots).sqrt().ceil() as u32;
    let opts = GenerateOptions {
        frame_skip,
        analyze_skipped_frames: true,
        is_loop: true,
        atlas_dims: (cols, slots.div_ceil(cols)),
        ..GenerateOptions::default()
    };
    let plan = plan_batches(gray.len(), &opts);
    let pairs: usize = plan.batches.iter().map(|b| b.len() - 1).sum();
    println!(
        "{} frames {}x{}, frame_skip {frame_skip}, {} batches, {pairs} pairs ({} farneback calls)",
        gray.len(),
        gray[0].width,
        gray[0].height,
        plan.batches.len(),
        pairs * 2
    );

    let setup = Instant::now();
    let gpu = pollster::block_on(FlowEngine::detect());
    println!(
        "engine detect: {} in {:.3}s",
        gpu.describe(),
        setup.elapsed().as_secs_f64()
    );
    if matches!(gpu, FlowEngine::Cpu) {
        println!("no GPU adapter: nothing to compare");
        return;
    }
    let cpu = FlowEngine::Cpu;

    // Warm both sides once: first-run allocation and driver work are not
    // what a repeated generate pays.
    let warm_cpu = flow_stage(&cpu, &plan, &gray, &opts);
    let warm_gpu = flow_stage(&gpu, &plan, &gray, &opts);
    println!(
        "warmup: cpu flow {:.3}s  gpu flow {:.3}s",
        warm_cpu.seconds, warm_gpu.seconds
    );

    let mut cpu_flow = Vec::new();
    let mut gpu_flow = Vec::new();
    let mut cpu_pipe = Vec::new();
    let mut gpu_pipe = Vec::new();
    let mut phase_runs: HashMap<&'static str, Vec<f64>> = HashMap::new();
    for run in 0..runs {
        let c = flow_stage(&cpu, &plan, &gray, &opts);
        let g = flow_stage(&gpu, &plan, &gray, &opts);
        let (mean, max) = epe(&c.flows, &g.flows);
        assert_eq!(c.flows.len(), g.flows.len(), "flow count differs");
        assert!(
            max > 0.0,
            "GPU flows identical to CPU: GPU path did not run"
        );
        let cp = pipeline_seconds(&rgba, &opts, &cpu);
        let gp = pipeline_seconds(&rgba, &opts, &gpu);
        println!(
            "run {run}: flow cpu {:.3}s gpu {:.3}s | pipeline cpu {cp:.3}s gpu {gp:.3}s | \
             gpu-vs-cpu EPE px mean {mean:.2e} max {max:.2e}",
            c.seconds, g.seconds
        );
        for name in PHASES {
            let d = g.phases.get(name).copied().unwrap_or_default();
            phase_runs.entry(name).or_default().push(d.as_secs_f64());
        }
        cpu_flow.push(c.seconds);
        gpu_flow.push(g.seconds);
        cpu_pipe.push(cp);
        gpu_pipe.push(gp);
    }

    println!("flow stage cpu:     {}", summary(&cpu_flow));
    println!("flow stage gpu:     {}", summary(&gpu_flow));
    println!("full pipeline cpu:  {}", summary(&cpu_pipe));
    println!("full pipeline gpu:  {}", summary(&gpu_pipe));
    println!("gpu flow stage host phases (median over runs):");
    for name in PHASES {
        let mut v = phase_runs[name].clone();
        v.sort_by(f64::total_cmp);
        println!("  {name:<10} {:>8.1} ms", v[v.len() / 2] * 1e3);
    }
}
