//! Pipeline analysis: Lagrangian particle accumulator, flow normalization,
//! L∞ clip, and sliding-overlap batch planning.

use crate::flow::engine::{FlowEngine, Phase};
use crate::flow::farneback::farneback;
use crate::fma::mul_add;
use crate::pipeline::{Flow, GenerateOptions, ImageF32, MotionVectorEncoding};
use rayon::prelude::*;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Poll, Waker};

/// Plan of which frames feed which Farneback batch.
///
/// Batches are `frame_skip + 2` frames long with sliding overlaps:
/// consecutive batches share their boundary frame so motion accumulation
/// is continuous across the full sequence.
///
/// [`compute_flows`] turns a plan into one flow per batch plus the tail.
#[derive(Clone)]
pub struct BatchPlan {
    /// Index lists for the main (full-length) batches.
    pub batches: Vec<Vec<usize>>,
    /// Trailing partial batch (shorter than `batch_len`), if any.
    pub tail_batch: Option<Vec<usize>>,
    /// Last full-length batch — used to seed the wrap batch in loop mode
    /// when the trailing partial batch is empty.
    pub last_valid_batch: Option<Vec<usize>>,
}

/// Walk `frames_len` and bucket indices into batches per
/// `opts.frame_skip + 2`-frame sliding overlaps.
pub fn plan_batches(frames_len: usize, opts: &GenerateOptions) -> BatchPlan {
    let batch_len = opts.frame_skip as usize + 2;

    let mut batches: Vec<Vec<usize>> = Vec::new();
    let mut tail_batch: Option<Vec<usize>> = None;
    let mut last_valid_batch: Option<Vec<usize>> = None;

    let mut frame_idx: usize = 1;

    while frame_idx < frames_len {
        frame_idx = frame_idx.saturating_sub(1);

        let mut batch_indices: Vec<usize> = Vec::new();
        for _ in 0..batch_len {
            if frame_idx >= frames_len {
                break;
            }
            batch_indices.push(frame_idx);
            frame_idx += 1;
        }

        if batch_indices.len() != batch_len {
            tail_batch = Some(batch_indices);
            break;
        }

        last_valid_batch = Some(batch_indices.clone());
        batches.push(batch_indices);
    }

    BatchPlan {
        batches,
        tail_batch,
        last_valid_batch,
    }
}

/// Run a slice of batches in parallel and call `batch_done` after each flow.
/// Once `should_continue` reports false, each batch stops before its next
/// Farneback run and yields no flow.
///
/// Used by the pipeline to publish low-overhead, throttled progress during the
/// long Farneback stage without splitting Rayon work into many smaller jobs.
pub fn process_batch_slice_with_progress(
    batches: &[Vec<usize>],
    frames: &[ImageF32],
    opts: &GenerateOptions,
    should_continue: &(dyn Fn() -> bool + Sync),
    batch_done: &(dyn Fn() + Sync),
) -> Vec<Flow> {
    batches
        .par_iter()
        .map(|batch_indices| {
            let batch_refs: Vec<&ImageF32> = batch_indices.iter().map(|&i| &frames[i]).collect();
            let mut flow = accumulate_displacement(&batch_refs, opts, should_continue)?;
            normalize_flow(&mut flow);
            batch_done();
            Some(flow)
        })
        .collect::<Vec<_>>()
        .into_iter()
        .flatten()
        .collect()
}

/// Compute one flow per main batch of `plan`, then the tail flow, on `engine`.
///
/// Returns `None` once `cancel` is set. `progress` receives the stage's
/// completed fraction, increasing and below 1, at most about 64 times per pass
/// over the batches. Polled from outside the rayon pool, the CPU pass runs as
/// a pool job that never blocks the polling thread, and every report comes
/// from that thread. Polled from a pool thread, the pass runs inline.
///
/// A GPU engine that cannot run these frames, or hits a device error, falls
/// back to the CPU for the whole stage, logging why: at info level for frames
/// it does not support, at warn on a device error.
// allow(future_not_send): GPU handles are `!Send` on wasm; one thread drives this.
#[allow(clippy::future_not_send)]
pub async fn compute_flows(
    engine: &FlowEngine,
    plan: &BatchPlan,
    frames: Arc<[ImageF32]>,
    opts: &GenerateOptions,
    cancel: &Arc<AtomicBool>,
    progress: &(dyn Fn(f32) + Sync),
) -> Option<Vec<Flow>> {
    compute_flows_traced(engine, plan, frames, opts, cancel, progress, &mut |_| {}).await
}

/// [`compute_flows`] that also reports each host-side [`Phase`] transition of
/// the GPU driver to `trace`. The CPU engine reports nothing.
#[cfg_attr(
    not(feature = "gpu"),
    allow(
        clippy::unused_async,
        unused_variables,
        clippy::needless_pass_by_ref_mut
    )
)]
#[allow(clippy::future_not_send)]
pub async fn compute_flows_traced(
    engine: &FlowEngine,
    plan: &BatchPlan,
    frames: Arc<[ImageF32]>,
    opts: &GenerateOptions,
    cancel: &Arc<AtomicBool>,
    progress: &(dyn Fn(f32) + Sync),
    trace: &mut dyn FnMut(Phase),
) -> Option<Vec<Flow>> {
    let stage = StageProgress::new(plan.batches.len(), progress);
    let batch_done = || stage.batch_done();
    match engine {
        FlowEngine::Cpu => {}
        #[cfg(feature = "gpu")]
        FlowEngine::Gpu(gpu) => {
            let should_continue = || !cancel.load(Ordering::Relaxed);
            match gpu_flows(
                gpu,
                plan,
                &frames,
                opts,
                &should_continue,
                &batch_done,
                trace,
            )
            .await
            {
                Ok(flows) => return Some(flows),
                Err(crate::flow::gpu::GpuFlowError::Cancelled) => return None,
                // A run that failed after a cancel ends cancelled.
                Err(_) if !should_continue() => return None,
                Err(e) => log::log!(e.log_level(), "GPU flow failed, computing on the CPU: {e}"),
            }
            stage.restart();
        }
    }
    cpu_flows(plan, frames, opts, cancel, &batch_done).await
}

/// CPU arm of [`compute_flows`]: the main batches, then the tail, computed on
/// the rayon pool while the calling task awaits them instead of blocking. On
/// the web the calling thread runs the worker's event loop: left free, it
/// takes Cancel messages mid-pass, and it reports progress, since only its
/// messages reach the page.
async fn cpu_flows(
    plan: &BatchPlan,
    frames: Arc<[ImageF32]>,
    opts: &GenerateOptions,
    cancel: &Arc<AtomicBool>,
    batch_done: &(dyn Fn() + Sync),
) -> Option<Vec<Flow>> {
    // A pool thread parked on the job could leave it no thread to run on.
    if rayon::current_thread_index().is_some() {
        return cpu_pass(
            plan,
            &frames,
            opts,
            &|| !cancel.load(Ordering::Relaxed),
            batch_done,
        );
    }
    let pass = Arc::new(CpuPass::default());
    // Stops the job if this future is dropped before it finishes.
    let _abandon = Abandon(Arc::clone(&pass));
    let job = Arc::clone(&pass);
    let cancel = Arc::clone(cancel);
    let (plan, opts) = (plan.clone(), opts.clone());
    rayon::spawn(move || {
        // Caught to resume on the awaiting task, as the panic of a blocking
        // `par_iter` would; a panic in a spawned job aborts the process.
        let run = std::panic::catch_unwind(AssertUnwindSafe(|| {
            cpu_pass(
                &plan,
                &frames,
                &opts,
                &|| !cancel.load(Ordering::Relaxed) && !job.abandoned.load(Ordering::SeqCst),
                &|| {
                    job.done.fetch_add(1, Ordering::SeqCst);
                    job.wake();
                },
            )
        }));
        *job.result.lock().unwrap_or_else(PoisonError::into_inner) = Some(run);
        job.wake();
    });

    let mut reported = 0;
    let run = std::future::poll_fn(|cx| {
        *pass.waker.lock().unwrap_or_else(PoisonError::into_inner) = Some(cx.waker().clone());
        // Taken before reading `done`: once the result is in, `done` is final.
        let result = pass
            .result
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let done = pass.done.load(Ordering::SeqCst);
        for _ in reported..done {
            batch_done();
        }
        reported = done;
        result.map_or(Poll::Pending, Poll::Ready)
    })
    .await;
    run.unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

/// The main batches, then the tail. `None` once `should_continue` reports
/// false.
fn cpu_pass(
    plan: &BatchPlan,
    frames: &[ImageF32],
    opts: &GenerateOptions,
    should_continue: &(dyn Fn() -> bool + Sync),
    batch_done: &(dyn Fn() + Sync),
) -> Option<Vec<Flow>> {
    let mut flows =
        process_batch_slice_with_progress(&plan.batches, frames, opts, should_continue, batch_done);
    if !should_continue() {
        return None;
    }
    flows.push(build_tail_flow_from_plan(
        plan,
        frames,
        opts,
        should_continue,
    )?);
    Some(flows)
}

/// What the CPU pass's job shares with the task awaiting it.
#[derive(Default)]
struct CpuPass {
    /// Main batches completed.
    done: AtomicUsize,
    /// Set once the awaiting task is dropped: the job stops at its next
    /// Farneback run.
    abandoned: AtomicBool,
    /// The job's flows, `None` when cancelled, or its panic.
    result: Mutex<Option<std::thread::Result<Option<Vec<Flow>>>>>,
    /// The awaiting task, woken after each batch and when the job ends.
    waker: Mutex<Option<Waker>>,
}

/// Marks its pass abandoned when dropped.
struct Abandon(Arc<CpuPass>);

impl Drop for Abandon {
    fn drop(&mut self) {
        self.0.abandoned.store(true, Ordering::SeqCst);
    }
}

impl CpuPass {
    fn wake(&self) {
        if let Some(waker) = &*self.waker.lock().unwrap_or_else(PoisonError::into_inner) {
            waker.wake_by_ref();
        }
    }
}

/// Flow-stage progress as the stage's completed fraction.
///
/// A pass over the main batches spreads its completions over the fraction
/// left when it starts. The CPU pass that replaces a failed GPU pass starts
/// where the GPU's reports stopped, so progress keeps moving through the
/// fallback and never moves backward. The tail counts as one more batch, so
/// no report reaches 1: the caller marks the stage done.
struct StageProgress<'a> {
    report: &'a (dyn Fn(f32) + Sync),
    batches: usize,
    /// Completions per report, capping a pass at about 64 reports.
    stride: usize,
    /// Held while reporting, so reports leave in increasing order.
    pass: Mutex<Pass>,
}

#[derive(Default)]
struct Pass {
    /// Stage fraction where this pass starts.
    start: f32,
    /// Main batches this pass completed.
    done: usize,
    /// Last fraction reported by any pass.
    last: f32,
}

impl<'a> StageProgress<'a> {
    fn new(batches: usize, report: &'a (dyn Fn(f32) + Sync)) -> Self {
        Self {
            report,
            batches,
            stride: batches.div_ceil(64).max(1),
            pass: Mutex::default(),
        }
    }

    fn batch_done(&self) {
        let mut pass = self.pass.lock().unwrap_or_else(PoisonError::into_inner);
        pass.done += 1;
        if pass.done.is_multiple_of(self.stride) || pass.done == self.batches {
            let share = pass.done as f32 / (self.batches + 1) as f32;
            pass.last = (1.0 - pass.start).mul_add(share, pass.start);
            (self.report)(pass.last);
        }
    }

    /// Begin a pass that redoes every batch, from the last reported fraction.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    fn restart(&self) {
        let mut pass = self.pass.lock().unwrap_or_else(PoisonError::into_inner);
        pass.start = pass.last;
        pass.done = 0;
    }
}

/// GPU arm of [`compute_flows`]: the GPU computes every pair's forward and
/// backward flow; the CPU integrates them per batch exactly as
/// `accumulate_displacement` does.
#[cfg(feature = "gpu")]
#[allow(clippy::future_not_send)]
async fn gpu_flows(
    gpu: &crate::flow::gpu::GpuFlow,
    plan: &BatchPlan,
    frames: &[ImageF32],
    opts: &GenerateOptions,
    should_continue: &(dyn Fn() -> bool + Sync),
    batch_done: &(dyn Fn() + Sync),
    trace: &mut dyn FnMut(Phase),
) -> Result<Vec<Flow>, crate::flow::gpu::GpuFlowError> {
    // Units in output order: each main batch, then the tail (no pairs when
    // the sequence does not loop, which yields the zero flow).
    let tail = wrap_indices(plan, opts).unwrap_or_default();
    let units: Vec<Vec<(usize, usize)>> = plan
        .batches
        .iter()
        .chain(std::iter::once(&tail))
        .map(|indices| {
            if indices.len() < 2 {
                return Vec::new();
            }
            effective_frames(indices, opts)
                .windows(2)
                .map(|w| (w[0], w[1]))
                .collect()
        })
        .collect();
    let pairs: Vec<(usize, usize)> = units.iter().flatten().copied().collect();

    let mut integrator = Integrator::new(
        units.iter().map(Vec::len).collect(),
        plan.batches.len(),
        frames[0].width,
        frames[0].height,
        batch_done,
    );
    gpu.run(
        frames,
        &pairs,
        &opts.farneback,
        should_continue,
        &mut |fwd, bwd| integrator.push(&fwd, &bwd),
        trace,
    )
    .await?;
    Ok(integrator.finish())
}

/// Integrates per-pair flows into per-unit flows as they stream in, in order.
#[cfg(feature = "gpu")]
struct Integrator<'a> {
    pairs_per_unit: Vec<usize>,
    main_units: usize,
    width: u32,
    height: u32,
    unit: usize,
    pairs_left: usize,
    acc: Flow,
    out: Vec<Flow>,
    batch_done: &'a (dyn Fn() + Sync),
}

#[cfg(feature = "gpu")]
impl<'a> Integrator<'a> {
    fn new(
        pairs_per_unit: Vec<usize>,
        main_units: usize,
        width: u32,
        height: u32,
        batch_done: &'a (dyn Fn() + Sync),
    ) -> Self {
        let mut integrator = Self {
            out: Vec::with_capacity(pairs_per_unit.len()),
            pairs_per_unit,
            main_units,
            width,
            height,
            unit: 0,
            pairs_left: 0,
            acc: Flow::zeros(width, height),
            batch_done,
        };
        integrator.advance();
        integrator
    }

    fn push(&mut self, fwd: &Flow, bwd: &Flow) {
        integrate_pair(&mut self.acc, fwd, bwd);
        self.pairs_left -= 1;
        if self.pairs_left == 0 {
            let mut flow = std::mem::replace(&mut self.acc, Flow::zeros(self.width, self.height));
            normalize_flow(&mut flow);
            self.emit(flow);
            self.advance();
        }
    }

    fn emit(&mut self, flow: Flow) {
        self.out.push(flow);
        if self.unit < self.main_units {
            (self.batch_done)();
        }
        self.unit += 1;
    }

    /// Emit zero flows for units without pairs, then arm the next unit.
    fn advance(&mut self) {
        while let Some(&n) = self.pairs_per_unit.get(self.unit) {
            if n > 0 {
                self.pairs_left = n;
                return;
            }
            self.emit(Flow::zeros(self.width, self.height));
        }
    }

    fn finish(self) -> Vec<Flow> {
        debug_assert_eq!(self.unit, self.pairs_per_unit.len());
        self.out
    }
}

/// Frame indices the loop-mode wrap integrates over: the trailing partial
/// batch (or the last full batch's final frame) followed by frame 0. `None`
/// when the sequence does not loop.
fn wrap_indices(plan: &BatchPlan, opts: &GenerateOptions) -> Option<Vec<usize>> {
    if !opts.is_loop {
        return None;
    }
    let mut indices = match &plan.tail_batch {
        Some(tail) if !tail.is_empty() => tail.clone(),
        _ => plan
            .last_valid_batch
            .as_ref()
            .map_or_else(|| vec![0], |lvb| vec![lvb[lvb.len() - 1]]),
    };
    indices.push(0);
    Some(indices)
}

/// Build the final motion vector frame using indices from `plan`.
///
/// Loop mode: wrap from the tail (or last-valid-batch seed) into `frames[0]`.
/// Non-loop mode: emit zero MV (hard cut on shader wrap — correct for
/// one-shot effects that come to rest). `None` once `should_continue` reports
/// false.
pub fn build_tail_flow_from_plan(
    plan: &BatchPlan,
    frames: &[ImageF32],
    opts: &GenerateOptions,
    should_continue: &(dyn Fn() -> bool + Sync),
) -> Option<Flow> {
    let Some(indices) = wrap_indices(plan, opts) else {
        return Some(Flow::zeros(frames[0].width, frames[0].height));
    };
    let wrap_refs: Vec<&ImageF32> = indices.iter().map(|&i| &frames[i]).collect();
    let mut flow = accumulate_displacement(&wrap_refs, opts, should_continue)?;
    normalize_flow(&mut flow);
    Some(flow)
}

/// The frames a batch integrates over: all of them, or only the first and last
/// when skipped frames are not analyzed. `frames` must hold at least two.
fn effective_frames<T: Copy>(frames: &[T], opts: &GenerateOptions) -> Vec<T> {
    if opts.analyze_skipped_frames {
        frames.to_vec()
    } else {
        vec![frames[0], frames[frames.len() - 1]]
    }
}

/// Accumulate displacement using Lagrangian particle integration (Heun's method).
///
/// Per-pair Farneback flow is sampled at the *current particle position*
/// (not the static origin), so total displacement tracks correctly when
/// sub-frame motion is non-trivial.
/// `None` once `should_continue` reports false, checked before each Farneback
/// run.
fn accumulate_displacement(
    frames: &[&ImageF32],
    opts: &GenerateOptions,
    should_continue: &(dyn Fn() -> bool + Sync),
) -> Option<Flow> {
    if frames.len() < 2 {
        if let Some(f) = frames.first() {
            return Some(Flow::zeros(f.width, f.height));
        }
        return Some(Flow::zeros(1, 1));
    }

    let effective = effective_frames(frames, opts);
    let mut acc = Flow::zeros(effective[0].width, effective[0].height);

    for pair in effective.windows(2) {
        if !should_continue() {
            return None;
        }
        // Per-step bidirectional combine: run forward and backward
        // Farneback on the pair and average the two displacement
        // fields before integrating. Doing this per-pair means
        // accumulation operates on already-corrected fields, so
        // per-step Farneback noise can't compound across the batch the
        // way it does when forward and backward are accumulated
        // separately and combined only at the output.
        let f = farneback(pair[0], pair[1], &opts.farneback);
        if !should_continue() {
            return None;
        }
        let b = farneback(pair[1], pair[0], &opts.farneback);
        integrate_pair(&mut acc, &f, &b);
    }

    Some(acc)
}

/// Fold one pair's forward and backward flow into the batch accumulator.
fn integrate_pair(acc: &mut Flow, forward: &Flow, backward: &Flow) {
    let flow = crate::pipeline::bidirectional::combine_bidirectional(forward, backward);
    apply_step(acc, &flow);
}

/// Heun's method (improved Euler) integration step.
///
/// Averages flow at `p_i` and `p_i + f(p_i)`, dropping integration error
/// from O(dt) to O(dt²). Visible improvement on divergent/convergent motion
/// (explosions, implosions).
fn apply_step(acc: &mut Flow, flow: &Flow) {
    // Rows are independent: each pixel reads only its own accumulator entry.
    let w = acc.width as usize;
    acc.data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, pixel) in row.iter_mut().enumerate() {
            let [adx, ady] = *pixel;
            let sx = x as f32 + adx;
            let sy = y as f32 + ady;
            let [k1x, k1y] = sample_remap(flow, sx, sy);
            let [k2x, k2y] = sample_remap(flow, sx + k1x, sy + k1y);
            pixel[0] += 0.5 * (k1x + k2x);
            pixel[1] += 0.5 * (k1y + k2y);
        }
    });
}

/// Bicubic (Catmull-Rom) sampling of a flow field with zero-fill border.
///
/// Zero-fill border (`BORDER_CONSTANT(0)`): when particles drift out of
/// frame, sampled flow is zero and the trajectory pins to the boundary.
/// Do not substitute `BORDER_REPLICATE` or `BORDER_REFLECT` — those change
/// motion-vector behavior at frame edges.
fn sample_remap(flow: &Flow, x: f32, y: f32) -> [f32; 2] {
    let w = i32::try_from(flow.width).unwrap_or(i32::MAX);
    let h = i32::try_from(flow.height).unwrap_or(i32::MAX);

    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;

    let fetch = |ix: i32, iy: i32| -> [f32; 2] {
        if ix < 0 || ix >= w || iy < 0 || iy >= h {
            [0.0, 0.0]
        } else {
            *flow.at(ix as u32, iy as u32)
        }
    };

    // Catmull-Rom basis function (a = -0.5)
    let cr = |t: f32| -> [f32; 4] {
        let t2 = t * t;
        let t3 = t2 * t;
        [
            mul_add(-0.5, t3, mul_add(0.5, -t, t2)),
            mul_add(1.5, t3, mul_add(-2.5, t2, 1.0)),
            mul_add(-1.5, t3, mul_add(2.0, t2, 0.5 * t)),
            mul_add(0.5, t3, -0.5 * t2),
        ]
    };

    let wx = cr(fx);
    let wy = cr(fy);

    let mut result = [0.0f32; 2];
    for jj in 0..4i32 {
        let iy = y0 - 1 + jj;
        for ii in 0..4i32 {
            let ix = x0 - 1 + ii;
            let val = fetch(ix, iy);
            let weight = wx[ii as usize] * wy[jj as usize];
            result[0] = mul_add(val[0], weight, result[0]);
            result[1] = mul_add(val[1], weight, result[1]);
        }
    }

    result
}

/// Normalize flow: divide dx by width, dy by height (pixel units → normalized `[-1,1]` units).
///
/// This is load-bearing: encoding, `max_strength` tracking, and JSON metadata
/// all operate in normalized units. Skipping this divide would produce
/// `max_strength` in pixel units, yielding nearly-black motion atlases.
fn normalize_flow(flow: &mut Flow) {
    let w = flow.width as f32;
    let h = flow.height as f32;
    for pixel in &mut flow.data {
        pixel[0] /= w;
        pixel[1] /= h;
    }
}

/// Direction-preserving L∞ clip.
///
/// Uniformly scales each pixel so neither component exceeds `max_per_dim`,
/// preserving the vector's direction. (Independent per-axis clipping would
/// silently rotate fast vectors.)
pub fn clip_flow_linf(flow: &mut Flow, max_per_dim: f32) {
    for pixel in &mut flow.data {
        let comp_max = pixel[0].abs().max(pixel[1].abs());
        if comp_max > max_per_dim {
            let scale = max_per_dim / comp_max;
            pixel[0] *= scale;
            pixel[1] *= scale;
        }
    }
}

/// Update `max_strength` based on encoding method.
///
/// - `R8G8Remap01`: component-wise max across the entire sequence.
/// - `SidefxLabsR8G8`: Euclidean-magnitude max.
///
/// This value becomes the JSON `strength` field; shaders multiply by it to
/// undo normalization.
pub fn update_max_strength(max_strength: &mut f32, flow: &Flow, encoding: MotionVectorEncoding) {
    match encoding {
        MotionVectorEncoding::R8G8Remap01 => {
            // Component-wise max
            for pixel in &flow.data {
                *max_strength = max_strength.max(pixel[0].abs()).max(pixel[1].abs());
            }
        }
        MotionVectorEncoding::SidefxLabsR8G8 => {
            // Euclidean magnitude max
            for pixel in &flow.data {
                let mag = pixel[0].hypot(pixel[1]);
                *max_strength = max_strength.max(mag);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_flow_linf_preserves_direction() {
        // (2.0, 0.5) with max_per_dim=1.0 → s = 1.0/2.0 = 0.5 → (1.0, 0.25)
        let mut flow = Flow::zeros(1, 1);
        flow.at_mut(0, 0)[0] = 2.0;
        flow.at_mut(0, 0)[1] = 0.5;
        clip_flow_linf(&mut flow, 1.0);
        let [dx, dy] = *flow.at(0, 0);
        assert!((dx - 1.0).abs() < 1e-6);
        assert!((dy - 0.25).abs() < 1e-6);
    }

    #[test]
    fn clip_flow_linf_no_clip_when_within_bounds() {
        let mut flow = Flow::zeros(1, 1);
        flow.at_mut(0, 0)[0] = 0.5;
        flow.at_mut(0, 0)[1] = 0.3;
        clip_flow_linf(&mut flow, 1.0);
        let [dx, dy] = *flow.at(0, 0);
        assert!((dx - 0.5).abs() < 1e-6);
        assert!((dy - 0.3).abs() < 1e-6);
    }

    #[test]
    fn normalize_flow_divides_by_dimensions() {
        // 100x200 image, pixel value (50, 100) → (50/100, 100/200) = (0.5, 0.5)
        let mut flow = Flow::zeros(100, 200);
        flow.at_mut(0, 0)[0] = 50.0;
        flow.at_mut(0, 0)[1] = 100.0;
        normalize_flow(&mut flow);
        let [dx, dy] = *flow.at(0, 0);
        assert!((dx - 0.5).abs() < 1e-6);
        assert!((dy - 0.5).abs() < 1e-6);
    }

    /// Fractions each pass reports, pass `i` completing `completions[i]` of
    /// `batches` batches before the next restarts.
    fn stage_reports(batches: usize, completions: &[usize]) -> Vec<Vec<f32>> {
        let reports = Mutex::new(Vec::new());
        let report = |f: f32| reports.lock().unwrap().push(f);
        let stage = StageProgress::new(batches, &report);
        let mut passes = Vec::new();
        for (i, &n) in completions.iter().enumerate() {
            if i > 0 {
                stage.restart();
            }
            for _ in 0..n {
                stage.batch_done();
            }
            passes.push(std::mem::take(&mut *reports.lock().unwrap()));
        }
        passes
    }

    fn increasing_below_one(passes: &[Vec<f32>]) -> bool {
        let all: Vec<f32> = passes.concat();
        all.iter().all(|f| (0.0..1.0).contains(f)) && all.windows(2).all(|w| w[0] < w[1])
    }

    #[test]
    fn stage_progress_reports_each_batch_of_small_stages() {
        for batches in [1, 2, 64] {
            let passes = stage_reports(batches, &[batches]);
            assert_eq!(passes[0].len(), batches);
            assert!(increasing_below_one(&passes));
        }
    }

    #[test]
    fn stage_progress_caps_reports_of_large_stages() {
        for batches in [65, 129, 10_000] {
            let passes = stage_reports(batches, &[batches]);
            assert!(passes[0].len() <= 64, "{batches}: {}", passes[0].len());
            assert!(passes[0].len() >= 32, "{batches}: {}", passes[0].len());
        }
    }

    #[test]
    fn stage_progress_keeps_advancing_through_a_fallback() {
        // GPU failing after 3 of 10 batches, after all 10, and at the start.
        for gpu_done in [3, 10, 0] {
            let passes = stage_reports(10, &[gpu_done, 10]);
            assert!(increasing_below_one(&passes), "{gpu_done}: {passes:?}");
            assert_eq!(passes[1].len(), 10, "{gpu_done}: {passes:?}");
        }
        // A large stage's late fallback still reports its full pass.
        let passes = stage_reports(1000, &[1000, 1000]);
        assert!(increasing_below_one(&passes));
        assert_eq!(passes[1].len(), passes[0].len());
    }

    #[test]
    fn process_batch_slice_with_progress_stops_dispatch_after_cancel() {
        let frames = vec![
            ImageF32 {
                width: 16,
                height: 16,
                data: vec![0.0; 16 * 16],
            },
            ImageF32 {
                width: 16,
                height: 16,
                data: vec![1.0; 16 * 16],
            },
            ImageF32 {
                width: 16,
                height: 16,
                data: vec![2.0; 16 * 16],
            },
        ];
        let batches = vec![vec![0, 1], vec![1, 2]];
        let opts = GenerateOptions::default();
        let cancelled = AtomicBool::new(false);
        let started = AtomicUsize::new(0);
        let should_continue = || {
            let count = started.fetch_add(1, Ordering::Relaxed);
            // The second check is the first batch's backward run.
            if count == 1 {
                cancelled.store(true, Ordering::Relaxed);
                true
            } else {
                !cancelled.load(Ordering::Relaxed)
            }
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("test thread pool");

        let flows = pool.install(|| {
            process_batch_slice_with_progress(&batches, &frames, &opts, &should_continue, &|| {})
        });

        assert_eq!(flows.len(), 1);
    }

    /// A batch in flight when the stage is cancelled skips its remaining
    /// Farneback runs: a cancel waits for one run, not one pair or batch.
    #[test]
    fn cancelled_batch_skips_its_remaining_farneback_runs() {
        let frames: Vec<ImageF32> = (0..4)
            .map(|i| ImageF32 {
                width: 16,
                height: 16,
                data: vec![i as f32; 16 * 16],
            })
            .collect();
        let checks = AtomicUsize::new(0);
        // Cancelled during the second pair's forward run.
        let should_continue = || checks.fetch_add(1, Ordering::SeqCst) < 3;

        let flows = process_batch_slice_with_progress(
            &[vec![0, 1, 2, 3]],
            &frames,
            &GenerateOptions::default(),
            &should_continue,
            &|| {},
        );

        assert!(flows.is_empty());
        assert_eq!(checks.load(Ordering::SeqCst), 4);
    }

    /// On the web the calling thread runs the worker's event loop, which posts
    /// progress to the page and takes Cancel messages. The CPU pass must leave
    /// it free: progress arrives on it, and a cancel it takes mid-pass stops
    /// the pass.
    #[test]
    fn cpu_flows_leave_the_calling_thread_free() {
        use std::future::Future as _;
        let frames = textured_frames(129, 96);
        let opts = GenerateOptions {
            frame_skip: 0,
            ..GenerateOptions::default()
        };
        let plan = plan_batches(frames.len(), &opts);
        assert!(plan.batches.len() >= 64);
        let caller = std::thread::current().id();
        let report_threads = Mutex::new(Vec::new());
        let cancel = Arc::new(AtomicBool::new(false));
        let progress = |_| {
            report_threads
                .lock()
                .unwrap()
                .push(std::thread::current().id());
        };
        let flows = {
            let mut pass = std::pin::pin!(compute_flows(
                &FlowEngine::Cpu,
                &plan,
                frames,
                &opts,
                &cancel,
                &progress,
            ));
            // The event loop: between polls of the pass, it takes a Cancel
            // once progress has reached it.
            pollster::block_on(std::future::poll_fn(|cx| {
                let poll = pass.as_mut().poll(cx);
                if poll.is_pending() && !report_threads.lock().unwrap().is_empty() {
                    cancel.store(true, Ordering::SeqCst);
                }
                poll
            }))
        };

        let threads = report_threads.into_inner().unwrap();
        assert!(flows.is_none(), "the cancel did not stop the pass");
        assert!(
            !threads.is_empty() && threads.iter().all(|&t| t == caller),
            "progress left the calling thread: {threads:?}"
        );
    }

    /// Frames with texture for Farneback to track.
    fn textured_frames(count: usize, side: u32) -> Arc<[ImageF32]> {
        (0..count)
            .map(|i| ImageF32 {
                width: side,
                height: side,
                data: (0..(side * side) as usize)
                    .map(|p| ((p * 7 + i * 3) % 251) as f32)
                    .collect(),
            })
            .collect()
    }

    /// A batch job that runs a pipeline per sequence polls from a pool
    /// thread. The CPU pass still completes there, even on a single thread.
    #[test]
    fn cpu_flows_complete_when_polled_from_the_pool() {
        let (send, receive) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let frames = textured_frames(9, 32);
            let opts = GenerateOptions {
                frame_skip: 0,
                ..GenerateOptions::default()
            };
            let plan = plan_batches(frames.len(), &opts);
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("test thread pool");
            let flows = pool.install(|| {
                pollster::block_on(compute_flows(
                    &FlowEngine::Cpu,
                    &plan,
                    frames,
                    &opts,
                    &Arc::default(),
                    &|_| {},
                ))
            });
            let _ = send.send((flows.map(|f| f.len()), plan.batches.len()));
        });

        let (flows, batches) = receive
            .recv_timeout(std::time::Duration::from_mins(1))
            .expect("the pass hung");
        assert_eq!(flows, Some(batches + 1));
    }

    /// Dropping the stage's future stops its CPU pass: the pass releases the
    /// frames after the Farneback runs in flight, not after every batch.
    #[test]
    fn dropped_cpu_flows_stop_their_pass() {
        use std::future::Future as _;
        // 400 batches: seconds of work in an unoptimized build.
        let frames = textured_frames(401, 64);
        let frames_alive = Arc::downgrade(&frames);
        let opts = GenerateOptions {
            frame_skip: 0,
            ..GenerateOptions::default()
        };
        let plan = plan_batches(frames.len(), &opts);
        let cancel = Arc::default();
        let mut pass = Box::pin(compute_flows(
            &FlowEngine::Cpu,
            &plan,
            frames,
            &opts,
            &cancel,
            &|_| {},
        ));
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(pass.as_mut().poll(&mut cx).is_pending());
        drop(pass);

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while frames_alive.strong_count() > 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "the pass kept running"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    #[test]
    fn normalize_flow_does_not_clip() {
        let mut flow = Flow::zeros(10, 10);
        flow.at_mut(0, 0)[0] = 20.0; // 20/10 = 2.0, must NOT be clipped
        flow.at_mut(0, 0)[1] = -20.0; // -20/10 = -2.0, must NOT be clipped
        normalize_flow(&mut flow);
        let [dx, dy] = *flow.at(0, 0);
        assert!((dx - 2.0).abs() < 1e-6);
        assert!((dy - (-2.0)).abs() < 1e-6);
    }

    #[test]
    fn zero_motion_guard() {
        // All-zero flow → max_strength stays 0
        let flow = Flow::zeros(4, 4);
        let mut max_strength = 0.0f32;
        update_max_strength(&mut max_strength, &flow, MotionVectorEncoding::R8G8Remap01);
        assert!((max_strength - 0.0).abs() < 1e-8);
    }

    #[test]
    fn update_max_strength_r8g8() {
        let mut flow = Flow::zeros(2, 2);
        flow.at_mut(0, 0)[0] = 0.3;
        flow.at_mut(1, 0)[1] = -0.7;
        let mut max_strength = 0.0f32;
        update_max_strength(&mut max_strength, &flow, MotionVectorEncoding::R8G8Remap01);
        assert!((max_strength - 0.7).abs() < 1e-6);
    }

    #[test]
    fn update_max_strength_sidefx() {
        let mut flow = Flow::zeros(2, 2);
        flow.at_mut(0, 0)[0] = 3.0;
        flow.at_mut(0, 0)[1] = 4.0; // magnitude = 5.0
        let mut max_strength = 0.0f32;
        update_max_strength(
            &mut max_strength,
            &flow,
            MotionVectorEncoding::SidefxLabsR8G8,
        );
        assert!((max_strength - 5.0).abs() < 1e-6);
    }

    #[test]
    fn sample_remap_oob_returns_zero() {
        let mut flow = Flow::zeros(2, 2);
        flow.at_mut(0, 0)[0] = 10.0;
        let [dx, dy] = sample_remap(&flow, -10.0, -10.0);
        assert!((dx - 0.0).abs() < 1e-6);
        assert!((dy - 0.0).abs() < 1e-6);
    }

    #[test]
    fn sample_remap_lattice_point_returns_value() {
        let mut flow = Flow::zeros(4, 4);
        flow.at_mut(2, 1)[0] = 7.5;
        flow.at_mut(2, 1)[1] = -3.25;
        let [dx, dy] = sample_remap(&flow, 2.0, 1.0);
        assert!((dx - 7.5).abs() < 1e-5);
        assert!((dy - (-3.25)).abs() < 1e-5);
    }
}
