//! The GPU flow engine must reproduce the CPU pipeline's motion vectors.
//!
//! Skips with a printed message when no GPU adapter exists (CI runners).
#![cfg(feature = "gpu")]

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use motionframe_engine::flow::engine::Phase;
use motionframe_engine::flow::gpu::GpuFlow;
use motionframe_engine::flow::FlowEngine;
use motionframe_engine::io::tga::load_rgba;
use motionframe_engine::io::InMemoryFrames;
use motionframe_engine::pipeline::analyze::{compute_flows_traced, plan_batches};
use motionframe_engine::pipeline::run::{run_pipeline, EncodeResult};
use motionframe_engine::pipeline::{
    FarnebackParams, GenerateOptions, ImageF32, ImageRgba8, Progress,
};

fn explosion_frames(count: u32) -> Vec<ImageRgba8> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/explosion00");
    (1..=count)
        .map(|i| {
            let path = dir.join(format!("explosion00-frame{i:03}.tga"));
            load_rgba(&path).unwrap_or_else(|e| panic!("load {}: {e}", path.display()))
        })
        .collect()
}

/// 128x128 center crops of the first `count` frames: cheap CPU runs.
fn explosion_crops(count: u32) -> Vec<ImageRgba8> {
    explosion_frames(count)
        .iter()
        .map(|f| {
            let (size, x0, y0) = (128, (f.width - 128) / 2, (f.height - 128) / 2);
            let data = (y0..y0 + size)
                .flat_map(|y| {
                    let row = ((y * f.width + x0) * 4) as usize;
                    f.data[row..row + size as usize * 4].iter().copied()
                })
                .collect();
            ImageRgba8 {
                width: size,
                height: size,
                data,
            }
        })
        .collect()
}

/// Green channel times alpha, a stand-in for the pipeline's gray conversion.
fn gray(frames: &[ImageRgba8]) -> Vec<ImageF32> {
    frames
        .iter()
        .map(|f| ImageF32 {
            width: f.width,
            height: f.height,
            data: f
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|p| f32::from(p[1]) * f32::from(p[3]) / 255.0)
                .collect(),
        })
        .collect()
}

fn gpu_or_skip(test: &str) -> Option<GpuFlow> {
    match pollster::block_on(GpuFlow::new()) {
        Ok(gpu) => {
            eprintln!("{test}: GPU adapter {}", gpu.adapter());
            Some(gpu)
        }
        Err(e) => {
            eprintln!("{test}: skipped, no GPU adapter ({e})");
            None
        }
    }
}

fn run(frames: &[ImageRgba8], opts: &GenerateOptions, engine: &FlowEngine) -> EncodeResult {
    let source = InMemoryFrames::new(frames.to_vec()).expect("frame source");
    pollster::block_on(run_pipeline(
        &source,
        opts,
        engine,
        &|_| {},
        &Arc::default(),
    ))
    .expect("pipeline run")
}

/// Mean and max end-point error in pixels across all flows.
fn flow_epe(cpu: &EncodeResult, gpu: &EncodeResult) -> (f64, f32) {
    assert_eq!(cpu.flows.len(), gpu.flows.len());
    let mut sum = 0.0f64;
    let mut max = 0.0f32;
    let mut count = 0usize;
    for (c, g) in cpu.flows.iter().zip(&gpu.flows) {
        let (w, h) = (c.width as f32, c.height as f32);
        for (a, b) in c.data.iter().zip(&g.data) {
            let epe = ((a[0] - b[0]) * w).hypot((a[1] - b[1]) * h);
            sum += f64::from(epe);
            max = max.max(epe);
            count += 1;
        }
    }
    (sum / count as f64, max)
}

#[test]
fn gpu_pipeline_matches_cpu() {
    let Some(gpu) = gpu_or_skip("gpu_pipeline_matches_cpu") else {
        return;
    };
    let gpu = FlowEngine::Gpu(Box::new(gpu));

    // 21 frames at frame_skip 3: five full batches plus a one-frame tail, so
    // the loop wrap pair (last frame -> frame 0) runs too.
    let frames = explosion_frames(21);
    let configs = [
        (
            "all frames, loop",
            GenerateOptions {
                frame_skip: 3,
                is_loop: true,
                ..GenerateOptions::default()
            },
        ),
        (
            "endpoints only, no loop",
            GenerateOptions {
                frame_skip: 3,
                analyze_skipped_frames: false,
                ..GenerateOptions::default()
            },
        ),
    ];
    for (label, opts) in configs {
        let cpu_result = run(&frames, &opts, &FlowEngine::Cpu);
        let gpu_result = run(&frames, &opts, &gpu);

        let (mean_epe, max_epe) = flow_epe(&cpu_result, &gpu_result);
        let atlas_max_diff = cpu_result
            .motion_atlas
            .data
            .iter()
            .zip(&gpu_result.motion_atlas.data)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        let atlas_diff_count = cpu_result
            .motion_atlas
            .data
            .iter()
            .zip(&gpu_result.motion_atlas.data)
            .filter(|(a, b)| a != b)
            .count();
        let strength_rel = (cpu_result.strength - gpu_result.strength).abs() / cpu_result.strength;
        eprintln!(
            "{label}: {} flows, EPE px mean {mean_epe:.3e} max {max_epe:.3e}, \
             motion atlas bytes differing {atlas_diff_count}/{} (max diff {atlas_max_diff}), \
             strength rel diff {strength_rel:.3e}",
            cpu_result.flows.len(),
            cpu_result.motion_atlas.data.len(),
        );

        assert!(
            max_epe > 0.0,
            "{label}: GPU result identical to CPU; did the GPU run?"
        );
        assert!(
            mean_epe <= 1e-3,
            "{label}: mean EPE {mean_epe:.3e} px > 1e-3"
        );
        assert!(max_epe <= 0.05, "{label}: max EPE {max_epe:.3e} px > 0.05");
        assert!(
            atlas_max_diff <= 1,
            "{label}: motion atlas byte diff {atlas_max_diff} > 1"
        );
        assert!(
            strength_rel <= 1e-3,
            "{label}: strength rel diff {strength_rel:.3e}"
        );
        assert_eq!(cpu_result.color_atlas.data, gpu_result.color_atlas.data);
    }
}

/// A long chain streams through several segments and recycles readback slots.
/// Each pair's flow must not depend on which segment computed it.
#[test]
fn gpu_segmenting_does_not_change_flows() {
    let Some(gpu) = gpu_or_skip("gpu_segmenting_does_not_change_flows") else {
        return;
    };
    let frames = gray(&explosion_frames(41));
    let pairs: Vec<(usize, usize)> = (0..frames.len() - 1).map(|i| (i, i + 1)).collect();
    let params = FarnebackParams::pipeline_tuned();
    let chained = pollster::block_on(gpu.pair_flows(&frames, &pairs, &params)).expect("chain");
    assert_eq!(chained.len(), pairs.len());
    for (i, pair) in pairs.iter().enumerate() {
        let alone = pollster::block_on(gpu.pair_flows(&frames, &[*pair], &params)).expect("pair");
        assert!(
            chained[i].0.data == alone[0].0.data && chained[i].1.data == alone[0].1.data,
            "pair {pair:?}: chained flow differs from the pair computed alone"
        );
    }
}

/// Run the pipeline and return every flow-stage progress fraction in order.
/// `on_report(n)` runs at the n-th.
fn run_with_progress(
    frames: &[ImageRgba8],
    opts: &GenerateOptions,
    engine: &FlowEngine,
    on_report: &(dyn Fn(usize) + Sync),
) -> (EncodeResult, Vec<f32>) {
    let fractions = Mutex::new(Vec::new());
    let progress = |p: Progress| {
        if let Progress::Stage { name, fraction } = p {
            if name == "Computing flow" {
                let mut fractions = fractions.lock().unwrap();
                fractions.push(fraction);
                on_report(fractions.len());
            }
        }
    };
    let source = InMemoryFrames::new(frames.to_vec()).expect("frame source");
    let result = pollster::block_on(run_pipeline(
        &source,
        opts,
        engine,
        &progress,
        &Arc::default(),
    ))
    .expect("pipeline run");
    (result, fractions.into_inner().unwrap())
}

/// A device lost mid-run falls back to the CPU: the output equals a CPU run.
/// Flow progress stays in [0.1, 0.85] without moving backward even though
/// the CPU redoes batches the GPU already reported, and keeps advancing
/// through the recompute instead of waiting for the CPU to catch up.
#[test]
fn device_loss_mid_run_falls_back_to_cpu() {
    let Some(gpu) = gpu_or_skip("device_loss_mid_run_falls_back_to_cpu") else {
        return;
    };
    let engine = FlowEngine::Gpu(Box::new(gpu));
    let FlowEngine::Gpu(gpu) = &engine else {
        unreachable!()
    };
    // 41 frames make six GPU segments, more than the three in flight, so the
    // loss lands before the last submissions.
    let frames = explosion_crops(41);
    let opts = GenerateOptions {
        frame_skip: 3,
        is_loop: true,
        ..GenerateOptions::default()
    };

    // Lose the device after the GPU reported its third batch.
    let loss_at = 4;
    let (lost_run, fractions) = run_with_progress(&frames, &opts, &engine, &|n| {
        if n == loss_at {
            gpu.simulate_device_loss();
        }
    });
    let (cpu_run, cpu_fractions) = run_with_progress(&frames, &opts, &FlowEngine::Cpu, &|_| {});

    assert!(
        fractions.iter().all(|f| (0.1..=0.85).contains(f))
            && fractions.windows(2).all(|w| w[0] <= w[1]),
        "flow progress left [0.1, 0.85] or moved backward: {fractions:?}"
    );
    // Between the stage's start and end reports, a CPU run reports each of
    // its steps. The recompute after the loss must report at least as many.
    let cpu_steps = cpu_fractions.len() - 2;
    let after_loss = fractions[loss_at..fractions.len() - 1].len();
    assert!(
        after_loss >= cpu_steps,
        "{after_loss} reports after the loss, a CPU run makes {cpu_steps}: {fractions:?}"
    );
    assert_eq!(lost_run.flows.len(), cpu_run.flows.len());
    for (lost, cpu) in lost_run.flows.iter().zip(&cpu_run.flows) {
        assert!(
            lost.data == cpu.data,
            "fallback flow differs from the CPU's"
        );
    }
    assert_eq!(lost_run.motion_atlas.data, cpu_run.motion_atlas.data);
    assert!(gpu.is_lost());
}

/// A GPU run that fails after a cancel ends the flow stage cancelled, without
/// starting a CPU batch.
#[test]
fn gpu_failure_after_cancel_skips_the_cpu_fallback() {
    let Some(gpu) = gpu_or_skip("gpu_failure_after_cancel_skips_the_cpu_fallback") else {
        return;
    };
    let engine = FlowEngine::Gpu(Box::new(gpu));
    let FlowEngine::Gpu(gpu) = &engine else {
        unreachable!()
    };
    let frames = gray(&explosion_crops(17));
    let opts = GenerateOptions {
        frame_skip: 3,
        ..GenerateOptions::default()
    };
    let plan = plan_batches(frames.len(), &opts);
    let reports = AtomicUsize::new(0);
    let cancel = Arc::new(AtomicBool::new(false));
    // The poll that waits for the first segment panics, so its readback
    // fails. Device loss would be racy: the destroyed device reports lost
    // only once its queue drains, and the readback may come first.
    gpu.simulate_poll_panic();
    let flows = pollster::block_on(compute_flows_traced(
        &engine,
        &plan,
        frames.into(),
        &opts,
        &cancel,
        &|_| {
            reports.fetch_add(1, Ordering::SeqCst);
        },
        // 16 pairs make two segments, both in flight by the first await: no
        // submission checks for the cancel before the failing readback.
        &mut |phase| {
            if phase == Phase::AwaitGpu {
                cancel.store(true, Ordering::SeqCst);
            }
        },
    ));
    assert!(flows.is_none(), "the flow stage was not cancelled");
    assert_eq!(
        reports.load(Ordering::SeqCst),
        0,
        "batches completed after the cancel"
    );
    assert!(gpu.is_lost());
}

/// Dropping an engine whose GPU still runs a cancelled run's segments returns
/// without waiting for them: wgpu's own queue drop blocks for seconds and
/// panics if the GPU takes longer.
#[test]
fn dropping_a_busy_engine_does_not_wait_for_the_gpu() {
    use std::future::Future as _;
    let Some(gpu) = gpu_or_skip("dropping_a_busy_engine_does_not_wait_for_the_gpu") else {
        return;
    };
    let frames = gray(&explosion_frames(25));
    let pairs: Vec<(usize, usize)> = (0..24).map(|i| (i, i + 1)).collect();
    // Three segments in flight, seconds of work on an Apple M4.
    let params = FarnebackParams {
        iterations: 300,
        ..FarnebackParams::pipeline_tuned()
    };
    {
        let mut run = std::pin::pin!(gpu.pair_flows(&frames, &pairs, &params));
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(run.as_mut().poll(&mut cx).is_pending());
    }
    let start = std::time::Instant::now();
    drop(gpu);
    let waited = start.elapsed();
    eprintln!("dropped a busy engine in {waited:?}");
    assert!(
        waited < std::time::Duration::from_millis(1500),
        "the drop waited {waited:?} for the GPU"
    );
}
