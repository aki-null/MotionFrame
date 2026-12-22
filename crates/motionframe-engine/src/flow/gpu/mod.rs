//! Farneback optical flow on the GPU (wgpu: Metal, Vulkan, DX12, WebGPU).
//!
//! Same algorithm and numerics plan as the CPU path in `flow::farneback`;
//! the shaders live in `farneback.wgsl`. The engine never blocks on the GPU:
//! readbacks are awaited as futures. In the browser the event loop resolves
//! them. Natively a small poller thread polls the device so the same futures
//! resolve without the caller blocking inside the engine.
//!
//! Work arrives as an ordered list of frame pairs. Pairs that share a frame
//! (`(a, b)` then `(b, c)`) form a chain. Each chain is cut into segments of at
//! most `Plan::max_pairs` pairs. A segment uploads its frames once, builds
//! every frame's pyramid level and polynomial expansion once per level, runs
//! the forward and backward flow of every pair, and reads back one flow per
//! direction per pair. Several segments stay in flight so the GPU never idles
//! on a readback round-trip.

// The driver's futures hold wgpu handles across awaits. Those are `!Send` on
// wasm with atomics, and the driver runs on one thread by design.
#![allow(clippy::future_not_send)]

use std::collections::VecDeque;
use std::future::Future;
use std::num::NonZeroU64;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll, Waker};

use crate::flow::engine::Phase;
use crate::flow::poly::prepare_kernels;
use crate::flow::pyramid::{compute_num_levels, level_spec};
use crate::flow::update::{build_gaussian_1d, FLOW_REGULARIZATION};
use crate::pipeline::{FarnebackParams, Flow, ImageF32};

/// Upper bound on pairs per segment. Eight pairs give sixteen flow jobs per
/// dispatch, enough to fill the GPU even at the coarsest pyramid level.
const MAX_SEGMENT_PAIRS: usize = 8;
/// Segments submitted ahead of the one being read back.
const SEGMENTS_IN_FLIGHT: usize = 3;
/// Cap on the buffers one run allocates. Larger frames get shorter segments;
/// frames that do not fit even one pair fall back to the CPU.
const WORKING_SET_BUDGET: u64 = 1 << 30;
/// `update_h` keeps a 256-pixel row segment plus halo in workgroup memory.
/// Matches the CPU path's `winsize <= 63` limit (64 taps).
const MAX_WINDOW_TAPS: u32 = 64;
/// Offset alignment for the per-level uniform entries.
const PARAMS_STRIDE: u64 = 256;

/// Failure of a GPU flow run. Every variant except `Cancelled` means the caller
/// should compute the flow on the CPU instead.
#[derive(Debug, thiserror::Error)]
pub enum GpuFlowError {
    #[error("cancelled")]
    Cancelled,
    #[error("GPU flow unsupported: {0}")]
    Unsupported(String),
    #[error("GPU device error: {0}")]
    Device(String),
}

impl GpuFlowError {
    /// Level for logging a fall back to the CPU: info when the machine or the
    /// frames do not support GPU flow, as expected, warn on a device error.
    pub const fn log_level(&self) -> log::Level {
        match self {
            Self::Cancelled | Self::Unsupported(_) => log::Level::Info,
            Self::Device(_) => log::Level::Warn,
        }
    }
}

/// A wgpu device with the Farneback pipelines compiled. It serves any number
/// of runs; dropping it destroys the device.
pub struct GpuFlow {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    pipelines: Pipelines,
    adapter: String,
    /// Set once the device is lost, or when the engine drops. A lost device's
    /// readbacks can resolve onto a destroyed mapping and its error scopes pop
    /// clean, so runs check this before trusting either.
    lost: Arc<AtomicBool>,
    #[cfg(not(target_arch = "wasm32"))]
    poller: Poller,
}

struct Pipelines {
    blur_h: wgpu::ComputePipeline,
    blur_resize: wgpu::ComputePipeline,
    poly_h: wgpu::ComputePipeline,
    poly_v: wgpu::ComputePipeline,
    flow_init: wgpu::ComputePipeline,
    update_h: wgpu::ComputePipeline,
    update_v: wgpu::ComputePipeline,
}

impl GpuFlow {
    /// Request a hardware adapter and compile the pipelines.
    ///
    /// Fails on software adapters (llvmpipe, WARP, SwiftShader): the CPU path
    /// beats them.
    pub async fn new() -> Result<Self, GpuFlowError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            })
            .await
            .map_err(|e| GpuFlowError::Unsupported(e.to_string()))?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return Err(GpuFlowError::Unsupported(format!(
                "software adapter {}",
                info.name
            )));
        }
        // wgpu's WebGPU backend reports every adapter as `DeviceType::Other`.
        #[cfg(target_arch = "wasm32")]
        if browser_adapter_is_fallback().await {
            return Err(GpuFlowError::Unsupported(
                "the browser offers only its fallback (software) adapter".into(),
            ));
        }

        // WebGPU baseline limits, except buffer sizes: those decide how large
        // a frame fits, and asking for the adapter's maximum is portable.
        let adapter_limits = adapter.limits();
        let required_limits = wgpu::Limits {
            max_buffer_size: adapter_limits.max_buffer_size,
            max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
            ..wgpu::Limits::default()
        };
        if !required_limits.check_limits(&adapter_limits) {
            return Err(GpuFlowError::Unsupported(format!(
                "{} lacks WebGPU baseline limits",
                info.name
            )));
        }
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("motionframe_flow"),
                required_limits,
                ..Default::default()
            })
            .await
            .map_err(|e| GpuFlowError::Device(e.to_string()))?;
        let lost = Arc::new(AtomicBool::new(false));
        let lost_flag = Arc::clone(&lost);
        device.set_device_lost_callback(move |reason, message| {
            // Dropping the engine sets the flag before it destroys the device.
            if !lost_flag.swap(true, Ordering::SeqCst) {
                log::warn!("GPU device lost ({reason:?}): {message}");
            }
        });

        let scopes = ErrorScopes::push(&device);
        let (layout, pipelines) = create_pipelines(&device);
        // Built before the scopes pop, so a failed compile destroys the device.
        let gpu = Self {
            #[cfg(not(target_arch = "wasm32"))]
            poller: Poller::new(device.clone(), queue.clone(), Arc::clone(&lost))?,
            device,
            queue,
            layout,
            pipelines,
            // Browsers hide the adapter: WebGPU reports an empty description.
            adapter: if info.name.is_empty() {
                format!("{:?}", info.backend)
            } else {
                format!("{} ({:?})", info.name, info.backend)
            },
            lost,
        };
        scopes.pop().await?;
        Ok(gpu)
    }

    /// Whether the device is lost (GPU reset, driver crash, browser reclaim,
    /// or a panicking poll). A lost engine only falls back to the CPU.
    pub fn is_lost(&self) -> bool {
        self.lost.load(Ordering::SeqCst)
    }

    /// Destroy the device, as a GPU reset would. Test hook for the
    /// device-loss fallback.
    #[doc(hidden)]
    pub fn simulate_device_loss(&self) {
        self.device.destroy();
    }

    /// Make the poller's next device poll panic, as wgpu does when it polls a
    /// lost Vulkan device. Test hook for the poll-panic fallback.
    #[doc(hidden)]
    #[cfg(not(target_arch = "wasm32"))]
    pub fn simulate_poll_panic(&self) {
        self.poller.panic_next_poll.store(true, Ordering::SeqCst);
    }

    fn check_lost(&self) -> Result<(), GpuFlowError> {
        if self.is_lost() {
            return Err(GpuFlowError::Device("device lost".into()));
        }
        Ok(())
    }

    /// Adapter name and backend, e.g. `Apple M4 (Metal)`, or only the backend
    /// (`BrowserWebGpu`) where the browser hides the name.
    pub fn adapter(&self) -> &str {
        &self.adapter
    }

    /// Forward and backward flow for each `(a, b)` pair of `frames`, in order.
    ///
    /// Convenience wrapper over the streaming driver for tests and tools.
    pub async fn pair_flows(
        &self,
        frames: &[ImageF32],
        pairs: &[(usize, usize)],
        params: &FarnebackParams,
    ) -> Result<Vec<(Flow, Flow)>, GpuFlowError> {
        let mut out = Vec::with_capacity(pairs.len());
        self.run(
            frames,
            pairs,
            params,
            &|| true,
            &mut |fwd, bwd| out.push((fwd, bwd)),
            &mut |_| {},
        )
        .await?;
        Ok(out)
    }

    /// Stream forward and backward flow for each pair to `on_pair`, in order.
    ///
    /// `should_continue` is polled before each submission and after each
    /// readback. `trace` marks the start of each host-side phase.
    pub(crate) async fn run(
        &self,
        frames: &[ImageF32],
        pairs: &[(usize, usize)],
        params: &FarnebackParams,
        should_continue: &dyn Fn() -> bool,
        on_pair: &mut dyn FnMut(Flow, Flow),
        trace: &mut dyn FnMut(Phase),
    ) -> Result<(), GpuFlowError> {
        let Some(first) = frames.first() else {
            return Ok(());
        };
        if frames
            .iter()
            .any(|f| f.width != first.width || f.height != first.height)
        {
            return Err(GpuFlowError::Unsupported("mixed frame sizes".into()));
        }
        let longest_chain = segment_frames(pairs, usize::MAX)
            .iter()
            .map(|s| s.len() - 1)
            .max()
            .unwrap_or(0);
        if longest_chain == 0 {
            return Ok(());
        }
        let plan = Plan::new(
            first.width,
            first.height,
            params,
            &self.device.limits(),
            longest_chain,
        )?;
        let segments = segment_frames(pairs, plan.max_pairs);

        // Each segment has its own scopes; these catch the rest of the run.
        let scopes = ErrorScopes::push(&self.device);
        let res = Resources::new(self, &plan);

        let mut in_flight: VecDeque<InFlight> = VecDeque::with_capacity(SEGMENTS_IN_FLIGHT);
        let mut next = 0;
        loop {
            while in_flight.len() < SEGMENTS_IN_FLIGHT && next < segments.len() {
                if !should_continue() {
                    return Err(GpuFlowError::Cancelled);
                }
                let slot = next % SEGMENTS_IN_FLIGHT;
                in_flight.push_back(self.submit(&plan, &res, &segments[next], frames, slot, trace));
                next += 1;
            }
            let Some(segment) = in_flight.pop_front() else {
                break;
            };
            trace(Phase::AwaitGpu);
            let mapped = segment.mapped.await;
            // The segment's scopes popped at submit; only their result is
            // awaited here.
            let errors = segment.errors.await;
            trace(Phase::Readback);
            let flows = {
                // Reading a mapping the lost device destroyed panics in wgpu,
                // and natively a poll on the poller thread can destroy it at
                // any moment. Check and read with polling held off.
                #[cfg(not(target_arch = "wasm32"))]
                let _polls_held = self.poller.hold();
                self.check_lost()?;
                errors?;
                mapped.map_err(|e| GpuFlowError::Device(e.to_string()))?;
                read_flows(&res.readback[segment.slot], segment.jobs, &plan)
            };
            if !should_continue() {
                return Err(GpuFlowError::Cancelled);
            }
            // Refill the freed slot before the CPU consumes this segment.
            if next < segments.len() {
                let slot = next % SEGMENTS_IN_FLIGHT;
                in_flight.push_back(self.submit(&plan, &res, &segments[next], frames, slot, trace));
                next += 1;
            }
            trace(Phase::Integrate);
            let mut flows = flows.into_iter();
            while let (Some(fwd), Some(bwd)) = (flows.next(), flows.next()) {
                on_pair(fwd, bwd);
            }
        }

        scopes.pop().await?;
        // A lost device pops clean error scopes, so they prove nothing alone.
        self.check_lost()
    }

    fn submit(
        &self,
        plan: &Plan,
        res: &Resources,
        segment: &[usize],
        frames: &[ImageF32],
        slot: usize,
        trace: &mut dyn FnMut(Phase),
    ) -> InFlight {
        let scopes = ErrorScopes::push(&self.device);
        trace(Phase::Upload);
        let frame_bytes = plan.l0 * 4;
        for (i, &f) in segment.iter().enumerate() {
            self.queue.write_buffer(
                &res.gray,
                i as u64 * frame_bytes,
                bytemuck::cast_slice(&frames[f].data),
            );
        }

        trace(Phase::Encode);
        let frame_count = segment.len() as u32;
        let jobs = 2 * (segment.len() - 1);
        let job_count = jobs as u32;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("flow_segment"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("flow_segment"),
                timestamp_writes: None,
            });
            let p = &self.pipelines;
            let full = tiles16(plan.width, plan.height);
            for (k, &(w, h)) in plan.levels.iter().enumerate().rev() {
                let level = tiles16(w, h);
                pass.set_bind_group(0, &res.bind_groups[k], &[]);
                dispatch(&mut pass, &p.blur_h, full, frame_count);
                dispatch(&mut pass, &p.blur_resize, level, frame_count);
                dispatch(&mut pass, &p.poly_h, level, frame_count);
                dispatch(&mut pass, &p.poly_v, level, frame_count);
                dispatch(&mut pass, &p.flow_init, level, job_count);
                for _ in 0..plan.iterations {
                    dispatch(&mut pass, &p.update_h, (w.div_ceil(256), h), job_count);
                    dispatch(&mut pass, &p.update_v, level, job_count);
                }
            }
        }
        let bytes = jobs as u64 * plan.l0 * 8;
        encoder.copy_buffer_to_buffer(&res.flows, 0, &res.readback[slot], 0, bytes);
        self.queue.submit([encoder.finish()]);
        let mapped = map_read(&res.readback[slot], bytes);
        #[cfg(not(target_arch = "wasm32"))]
        self.poller.notify(&mapped);
        InFlight {
            slot,
            jobs,
            mapped,
            errors: scopes.pop(),
        }
    }
}

/// wgpu's WebGPU backend drops handles as no-ops, which leaves the device and
/// its memory to JS garbage collection. Destroy the device explicitly.
impl Drop for GpuFlow {
    fn drop(&mut self) {
        // Marked lost first: the lost callback stays quiet, and natively the
        // poller fails any map it still owes.
        self.lost.store(true, Ordering::SeqCst);
        self.device.destroy();
    }
}

/// Whether the browser answers wgpu's adapter request with its fallback
/// adapter (e.g. `SwiftShader`). wgpu does not expose `isFallbackAdapter`, so
/// repeat the request through the JS API with the same options and read it:
/// `GPUAdapterInfo.isFallbackAdapter`, or `GPUAdapter.isFallbackAdapter` in
/// browsers that predate the move. Unknown counts as hardware.
#[cfg(target_arch = "wasm32")]
async fn browser_adapter_is_fallback() -> bool {
    use wasm_bindgen::{JsCast, JsValue};

    let get = |target: &JsValue, key: &str| {
        js_sys::Reflect::get(target, &JsValue::from_str(key)).unwrap_or(JsValue::UNDEFINED)
    };
    let gpu = get(&get(&js_sys::global(), "navigator"), "gpu");
    let Ok(request) = get(&gpu, "requestAdapter").dyn_into::<js_sys::Function>() else {
        return false;
    };
    let options = js_sys::Object::new();
    let _ = js_sys::Reflect::set(
        &options,
        &JsValue::from_str("powerPreference"),
        &JsValue::from_str("high-performance"),
    );
    let Ok(promise) = request
        .call1(&gpu, &options)
        .and_then(JsCast::dyn_into::<js_sys::Promise>)
    else {
        return false;
    };
    let Ok(adapter) = wasm_bindgen_futures::JsFuture::from(promise).await else {
        return false;
    };
    if adapter.is_null() {
        return false;
    }
    get(&get(&adapter, "info"), "isFallbackAdapter")
        .as_bool()
        .or_else(|| get(&adapter, "isFallbackAdapter").as_bool())
        .unwrap_or(false)
}

/// One error scope per error type a device reports to its error sink. An
/// error no scope catches goes to wgpu's default handler, which panics. Device
/// loss reports through the device-lost callback instead.
///
/// Internal errors matter: a shader the backend compiler rejects (e.g. Metal's
/// MSL compiler) is `ErrorType::Internal`, not a validation error.
struct ErrorScopes([wgpu::ErrorScopeGuard; 3]);

impl ErrorScopes {
    fn push(device: &wgpu::Device) -> Self {
        let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
        // Innermost first: wgpu panics unless scopes pop in reverse push
        // order, and both `pop` and an early-return drop go front to back.
        Self([internal, validation, oom])
    }

    /// Pop the scopes now. The returned future resolves to their first error.
    fn pop(self) -> ScopeErrors {
        let pops = self.0.map(wgpu::ErrorScopeGuard::pop);
        Box::pin(async move {
            let mut first = None;
            for pop in pops {
                first = first.or(pop.await);
            }
            first.map_or(Ok(()), |e| Err(GpuFlowError::Device(e.to_string())))
        })
    }
}

type ScopeErrors = Pin<Box<dyn Future<Output = Result<(), GpuFlowError>>>>;

fn create_pipelines(device: &wgpu::Device) -> (wgpu::BindGroupLayout, Pipelines) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("farneback"),
        source: wgpu::ShaderSource::Wgsl(include_str!("farneback.wgsl").into()),
    });
    let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("farneback"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(std::mem::size_of::<Params>() as u64),
                },
                count: None,
            },
            storage(1, true),
            storage(2, true),
            storage(3, false),
            storage(4, false),
            storage(5, false),
            storage(6, false),
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("farneback"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        })
    };
    let pipelines = Pipelines {
        blur_h: pipeline("blur_h"),
        blur_resize: pipeline("blur_resize"),
        poly_h: pipeline("poly_h"),
        poly_v: pipeline("poly_v"),
        flow_init: pipeline("flow_init"),
        update_h: pipeline("update_h"),
        update_v: pipeline("update_v"),
    };
    (layout, pipelines)
}

const fn tiles16(w: u32, h: u32) -> (u32, u32) {
    (w.div_ceil(16), h.div_ceil(16))
}

fn dispatch(
    pass: &mut wgpu::ComputePass<'_>,
    pipeline: &wgpu::ComputePipeline,
    (x, y): (u32, u32),
    z: u32,
) {
    pass.set_pipeline(pipeline);
    pass.dispatch_workgroups(x, y, z);
}

/// Split `pairs` into chains of consecutive pairs sharing a frame, each at most
/// `max_pairs` long. Returns each segment's frame list: pair `i` of a segment
/// runs between its frames `i` and `i + 1`.
fn segment_frames(pairs: &[(usize, usize)], max_pairs: usize) -> Vec<Vec<usize>> {
    let mut segments = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    for &(a, b) in pairs {
        let extends = current.last() == Some(&a) && current.len() - 1 < max_pairs;
        if !extends {
            if current.len() >= 2 {
                segments.push(std::mem::take(&mut current));
            }
            current = vec![a];
        }
        current.push(b);
    }
    if current.len() >= 2 {
        segments.push(current);
    }
    segments
}

/// Uniform block for one pyramid level. Mirrors `Params` in `farneback.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    prev_w: u32,
    prev_h: u32,
    blur_ksize: u32,
    blur_koff: u32,
    poly_n: u32,
    poly_koff: u32,
    win_ksize: u32,
    win_koff: u32,
    flow_cur: u32,
    flow_prev: u32,
    ig11: f32,
    ig03: f32,
    ig33: f32,
    ig55: f32,
    solve_scale: f32,
    up_scale: f32,
    regularization: f32,
    _pad: [u32; 3],
}

/// Everything about a run that depends only on frame size and parameters.
struct Plan {
    width: u32,
    height: u32,
    /// Pixels per frame at full resolution.
    l0: u64,
    /// Level sizes, index 0 = full resolution.
    levels: Vec<(u32, u32)>,
    iterations: u32,
    /// Pairs per segment.
    max_pairs: usize,
    sizes: Sizes,
    /// Per-level uniform entries, `PARAMS_STRIDE` apart.
    params: Vec<u8>,
    kernels: Vec<f32>,
}

/// Buffer sizes in bytes for a segment of `pairs` pairs.
#[derive(Clone, Copy)]
struct Sizes {
    gray: u64,
    level: u64,
    poly: u64,
    scratch: u64,
    flows: u64,
    readback: u64,
}

impl Sizes {
    const fn new(pairs: u64, l0: u64, l1: u64) -> Self {
        let frames = pairs + 1;
        let jobs = 2 * pairs;
        let scratch_floats = {
            let poly_rows = frames * 3 * l0;
            let update_rows = jobs * 5 * l0;
            if poly_rows > update_rows {
                poly_rows
            } else {
                update_rows
            }
        };
        Self {
            gray: frames * l0 * 4,
            level: frames * l0 * 4,
            poly: frames * 5 * l0 * 4,
            scratch: scratch_floats * 4,
            // Even levels use region A (full size), odd levels region B.
            flows: jobs * (l0 + l1) * 8,
            readback: jobs * l0 * 8,
        }
    }

    const fn storage(&self) -> [u64; 5] {
        [self.gray, self.level, self.poly, self.scratch, self.flows]
    }

    fn total(&self) -> u64 {
        self.storage().iter().sum::<u64>() + self.readback * SEGMENTS_IN_FLIGHT as u64
    }

    fn fits(&self, limits: &wgpu::Limits) -> bool {
        self.storage()
            .iter()
            .all(|&s| s <= limits.max_storage_buffer_binding_size && s <= limits.max_buffer_size)
            && self.readback <= limits.max_buffer_size
            && self.total() <= WORKING_SET_BUDGET
    }
}

impl Plan {
    fn new(
        width: u32,
        height: u32,
        params: &FarnebackParams,
        limits: &wgpu::Limits,
        longest_chain: usize,
    ) -> Result<Self, GpuFlowError> {
        if params.winsize == 0 || params.winsize > MAX_WINDOW_TAPS {
            return Err(GpuFlowError::Unsupported(format!(
                "winsize {}",
                params.winsize
            )));
        }
        if height > limits.max_compute_workgroups_per_dimension {
            return Err(GpuFlowError::Unsupported(format!("height {height}")));
        }
        let num_levels = compute_num_levels(width, height, params.levels, params.pyr_scale);
        let specs: Vec<_> = (0..=num_levels)
            .map(|k| level_spec(width, height, k, params.pyr_scale))
            .collect();
        let levels: Vec<(u32, u32)> = specs.iter().map(|s| (s.width, s.height)).collect();
        let pixels = |k: usize| {
            levels
                .get(k)
                .map_or(0, |&(w, h)| u64::from(w) * u64::from(h))
        };
        let l0 = pixels(0);
        let l1 = pixels(1);

        let max_pairs = (1..=MAX_SEGMENT_PAIRS.min(longest_chain))
            .rev()
            .find(|&p| Sizes::new(p as u64, l0, l1).fits(limits))
            .ok_or_else(|| GpuFlowError::Unsupported(format!("{width}x{height} frames")))?;
        let sizes = Sizes::new(max_pairs as u64, l0, l1);

        // Kernel table: level blurs, then poly g | xg | xxg, then the window.
        let mut kernels: Vec<f32> = Vec::new();
        let mut blur_offsets = Vec::with_capacity(specs.len());
        for spec in &specs {
            blur_offsets.push(kernels.len() as u32);
            kernels.extend(spec.kernel.iter().map(|&v| v as f32));
        }
        let poly = prepare_kernels(params.poly_n, params.poly_sigma);
        let poly_koff = kernels.len() as u32;
        kernels.extend_from_slice(&poly.g);
        kernels.extend_from_slice(&poly.xg);
        kernels.extend_from_slice(&poly.xxg);
        let win_koff = kernels.len() as u32;
        let (window, solve_scale) = if params.use_gaussian {
            (build_gaussian_1d(params.winsize), 1.0)
        } else {
            // Box: unit weights, normalized at solve time like the CPU path.
            (
                vec![1.0; params.winsize as usize],
                1.0 / (params.winsize * params.winsize) as f32,
            )
        };
        kernels.extend_from_slice(&window);

        let region_b = (2 * max_pairs as u64 * l0) as u32;
        let region = |k: usize| if k.is_multiple_of(2) { 0 } else { region_b };
        let mut uniforms = vec![0u8; levels.len() * PARAMS_STRIDE as usize];
        for (k, spec) in specs.iter().enumerate() {
            let (prev_w, prev_h) = levels.get(k + 1).copied().unwrap_or((0, 0));
            let entry = Params {
                src_w: width,
                src_h: height,
                dst_w: spec.width,
                dst_h: spec.height,
                prev_w,
                prev_h,
                blur_ksize: spec.kernel.len() as u32,
                blur_koff: blur_offsets[k],
                poly_n: params.poly_n,
                poly_koff,
                win_ksize: params.winsize,
                win_koff,
                flow_cur: region(k),
                flow_prev: region(k + 1),
                ig11: poly.ig11 as f32,
                ig03: poly.ig03 as f32,
                ig33: poly.ig33 as f32,
                ig55: poly.ig55 as f32,
                solve_scale,
                up_scale: 1.0 / params.pyr_scale,
                regularization: FLOW_REGULARIZATION,
                _pad: [0; 3],
            };
            let start = k * PARAMS_STRIDE as usize;
            uniforms[start..start + std::mem::size_of::<Params>()]
                .copy_from_slice(bytemuck::bytes_of(&entry));
        }

        Ok(Self {
            width,
            height,
            l0,
            levels,
            iterations: params.iterations,
            max_pairs,
            sizes,
            params: uniforms,
            kernels,
        })
    }
}

/// Buffers and bind groups for one run. Compute buffers are shared by all
/// in-flight segments: the queue runs submissions in order, and
/// `write_buffer` lands between them. Only readback buffers are per slot.
struct Resources {
    gray: wgpu::Buffer,
    flows: wgpu::Buffer,
    readback: Vec<wgpu::Buffer>,
    bind_groups: Vec<wgpu::BindGroup>,
    /// Buffers only the bind groups use, held to destroy them.
    bound: [wgpu::Buffer; 5],
}

/// Destroy every buffer when the run ends: on the web, dropping one leaves
/// its memory to JS garbage collection.
impl Drop for Resources {
    fn drop(&mut self) {
        let buffers = [&self.gray, &self.flows];
        for buffer in buffers.into_iter().chain(&self.readback).chain(&self.bound) {
            buffer.destroy();
        }
    }
}

impl Resources {
    fn new(gpu: &GpuFlow, plan: &Plan) -> Self {
        let device = &gpu.device;
        let storage = |label, size| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let s = plan.sizes;
        let gray = storage("flow_gray", s.gray);
        let level = storage("flow_level", s.level);
        let scratch = storage("flow_scratch", s.scratch);
        let poly = storage("flow_poly", s.poly);
        let flows = storage("flow_flows", s.flows);
        let kernels = storage("flow_kernels", (plan.kernels.len() * 4) as u64);
        gpu.queue
            .write_buffer(&kernels, 0, bytemuck::cast_slice(&plan.kernels));
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("flow_params"),
            size: plan.params.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(&params, 0, &plan.params);
        let readback = (0..SEGMENTS_IN_FLIGHT)
            .map(|_| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("flow_readback"),
                    size: s.readback,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();
        let bind_groups = (0..plan.levels.len())
            .map(|k| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("flow_level"),
                    layout: &gpu.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &params,
                                offset: k as u64 * PARAMS_STRIDE,
                                size: NonZeroU64::new(std::mem::size_of::<Params>() as u64),
                            }),
                        },
                        entry(1, &kernels),
                        entry(2, &gray),
                        entry(3, &level),
                        entry(4, &scratch),
                        entry(5, &poly),
                        entry(6, &flows),
                    ],
                })
            })
            .collect();
        Self {
            gray,
            flows,
            readback,
            bind_groups,
            bound: [level, scratch, poly, kernels, params],
        }
    }
}

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

struct InFlight {
    slot: usize,
    jobs: usize,
    mapped: MapFuture,
    /// Errors the segment's commands raised.
    errors: ScopeErrors,
}

/// Copy each job's full-resolution flow out of a mapped readback buffer.
fn read_flows(buffer: &wgpu::Buffer, jobs: usize, plan: &Plan) -> Vec<Flow> {
    let job_bytes = plan.l0 as usize * 8;
    let view = buffer.get_mapped_range(0..(jobs * job_bytes) as u64);
    let flows = view
        .chunks_exact(job_bytes)
        .map(|bytes| Flow {
            width: plan.width,
            height: plan.height,
            data: bytemuck::pod_collect_to_vec(bytes),
        })
        .collect();
    drop(view);
    buffer.unmap();
    flows
}

/// One-shot future for a readback mapping. The `map_async` callback resolves
/// it, or natively the poller does, with an error, once it stops polling.
struct MapFuture(Arc<Mutex<MapState>>);

#[derive(Default)]
struct MapState {
    /// The first result stored wins: a callback that fires after the poller
    /// gave up must not turn the failure into a success.
    result: Option<Result<(), wgpu::BufferAsyncError>>,
    waker: Option<Waker>,
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Store `result` unless the map already has one, and wake its future.
fn settle(state: &Mutex<MapState>, result: Result<(), wgpu::BufferAsyncError>) {
    let waker = {
        let mut s = lock(state);
        if s.result.is_some() {
            return;
        }
        s.result = Some(result);
        s.waker.take()
    };
    if let Some(waker) = waker {
        waker.wake();
    }
}

fn map_read(buffer: &wgpu::Buffer, bytes: u64) -> MapFuture {
    let state = Arc::new(Mutex::new(MapState::default()));
    let callback_state = Arc::clone(&state);
    buffer.map_async(wgpu::MapMode::Read, 0..bytes, move |result| {
        settle(&callback_state, result);
    });
    MapFuture(state)
}

impl Future for MapFuture {
    type Output = Result<(), wgpu::BufferAsyncError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut s = lock(&self.0);
        if let Some(result) = s.result.clone() {
            return Poll::Ready(result);
        }
        s.waker = Some(cx.waker().clone());
        Poll::Pending
    }
}

/// Native stand-in for the browser's event loop: polls the device while a
/// readback's `map_async` callback is pending or the queue is busy. Callbacks
/// fire inside polls and resolve their futures.
///
/// Polls with `PollType::Poll`, which never waits, then sleeps a slice. A
/// waiting poll costs twice. It holds wgpu-core's fence lock, which
/// `Queue::submit` needs. And it calls the backend's fence wait, and
/// `Device::poll` panics on any error that wait returns. Metal's wait even
/// reports a healthy device lost when a completion handler runs late.
///
/// A non-waiting poll still reads the backend's fence value. That read cannot
/// fail on Metal or DX12, but fails on a lost Vulkan device, and wgpu panics
/// on the error. The poller catches that panic and treats it as device loss.
/// Once the device is lost it stops polling and fails the maps it still owes.
/// A poll also destroys every buffer of a lost device, so the driver reads a
/// mapping only while it [holds](Poller::hold) polling off.
///
/// The thread also outlives the engine to release the device. wgpu's
/// `Queue::drop` waits 6.3 s at most for the GPU, then panics, and a cancelled
/// run leaves segments running. So the thread holds the last queue handle and
/// drops it once the GPU is idle.
#[cfg(not(target_arch = "wasm32"))]
struct Poller {
    tx: Option<std::sync::mpsc::Sender<Arc<Mutex<MapState>>>>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// Held by each poll, and by the driver while it reads a mapping.
    polls: Arc<Mutex<()>>,
    lost: Arc<AtomicBool>,
    /// Test hook: the next poll panics, as polling a lost Vulkan device does.
    panic_next_poll: Arc<AtomicBool>,
}

#[cfg(not(target_arch = "wasm32"))]
const POLL_SLICE: std::time::Duration = std::time::Duration::from_millis(1);
/// How long dropping the engine waits for the GPU to go idle. An idle GPU
/// releases well within it, so a process that exits next is not still inside
/// the driver on another thread. A busy one finishes in the background.
#[cfg(not(target_arch = "wasm32"))]
const RELEASE_WAIT: std::time::Duration = std::time::Duration::from_millis(500);

#[cfg(not(target_arch = "wasm32"))]
thread_local! {
    /// Set while the poller runs a wgpu call whose panic it recovers from.
    static IN_RECOVERED_CALL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the current thread is in a wgpu call whose panic the engine
/// recovers from: the poller logs a warning, and treats a panicking poll as
/// device loss. A panic hook can skip reporting such a panic.
#[cfg(not(target_arch = "wasm32"))]
pub fn panic_is_recovered() -> bool {
    IN_RECOVERED_CALL.get()
}

/// Run a wgpu call, turning a panic into its message.
#[cfg(not(target_arch = "wasm32"))]
fn catch_recovered<T>(call: impl FnOnce() -> T) -> Result<T, String> {
    IN_RECOVERED_CALL.set(true);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(call));
    IN_RECOVERED_CALL.set(false);
    result.map_err(|panic| {
        panic
            .downcast_ref::<&str>()
            .map(ToString::to_string)
            .or_else(|| panic.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "no message".into())
    })
}

#[cfg(not(target_arch = "wasm32"))]
impl Poller {
    fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        lost: Arc<AtomicBool>,
    ) -> Result<Self, GpuFlowError> {
        let (tx, rx) = std::sync::mpsc::channel::<Arc<Mutex<MapState>>>();
        let polls = Arc::new(Mutex::new(()));
        let panic_next_poll = Arc::new(AtomicBool::new(false));
        let thread_polls = Arc::clone(&polls);
        let thread_lost = Arc::clone(&lost);
        let thread_panic = Arc::clone(&panic_next_poll);
        let thread = std::thread::Builder::new()
            .name("motionframe-gpu-poll".into())
            .spawn(move || {
                // Whether the queue is empty, or the panic of the poll.
                let poll = || {
                    let _held = lock(&thread_polls);
                    catch_recovered(|| {
                        assert!(
                            !thread_panic.swap(false, Ordering::SeqCst),
                            "simulated Device::poll panic"
                        );
                        matches!(
                            device.poll(wgpu::PollType::Poll),
                            Ok(wgpu::PollStatus::QueueEmpty)
                        )
                    })
                };
                while let Ok(state) = rx.recv() {
                    // Poll until the map settles and the queue drains. A
                    // destroyed device reports lost only from a poll that
                    // finds the queue drained, and a map can fail while its
                    // submission still runs (a loss between submit and map).
                    loop {
                        if thread_lost.load(Ordering::SeqCst) {
                            settle(&state, Err(wgpu::BufferAsyncError));
                            break;
                        }
                        match poll() {
                            Ok(true) if lock(&state).result.is_some() => break,
                            Ok(_) => std::thread::sleep(POLL_SLICE),
                            Err(message) => {
                                log::warn!(
                                    "GPU device poll panicked ({message}); treating the device as lost"
                                );
                                thread_lost.store(true, Ordering::SeqCst);
                            }
                        }
                    }
                }
                // The engine is gone. A poll that panics means a lost device,
                // which has nothing left to wait for.
                while poll() == Ok(false) {
                    std::thread::sleep(POLL_SLICE);
                }
                if let Err(message) = catch_recovered(|| drop(queue)) {
                    log::warn!("GPU queue release panicked ({message})");
                }
            })
            .map_err(|e| GpuFlowError::Unsupported(format!("poll thread: {e}")))?;
        Ok(Self {
            tx: Some(tx),
            thread: Some(thread),
            polls,
            lost,
            panic_next_poll,
        })
    }

    /// Poll until `mapped` resolves.
    fn notify(&self, mapped: &MapFuture) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(Arc::clone(&mapped.0));
        }
        // Nothing polls a lost device: fail the map now rather than leave it
        // pending.
        if self.lost.load(Ordering::SeqCst) {
            settle(&mapped.0, Err(wgpu::BufferAsyncError));
        }
    }

    /// Hold polling off until the guard drops.
    fn hold(&self) -> std::sync::MutexGuard<'_, ()> {
        lock(&self.polls)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for Poller {
    fn drop(&mut self) {
        self.tx.take();
        let Some(thread) = self.thread.take() else {
            return;
        };
        let deadline = std::time::Instant::now() + RELEASE_WAIT;
        while !thread.is_finished() {
            if std::time::Instant::now() >= deadline {
                return;
            }
            std::thread::sleep(POLL_SLICE);
        }
        let _ = thread.join();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_follow_chains_and_cap_length() {
        let pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (9, 0), (0, 0)];
        assert_eq!(
            segment_frames(&pairs, 2),
            vec![vec![0, 1, 2], vec![2, 3, 4], vec![4, 5], vec![9, 0, 0]]
        );
        assert_eq!(
            segment_frames(&pairs, 8),
            vec![vec![0, 1, 2, 3, 4, 5], vec![9, 0, 0]]
        );
        assert_eq!(segment_frames(&[], 8), Vec::<Vec<usize>>::new());
    }

    #[test]
    fn params_match_wgsl_block_size() {
        // 24 scalars in the WGSL struct; one entry must fit its stride.
        assert_eq!(std::mem::size_of::<Params>(), 96);
        assert!(std::mem::size_of::<Params>() as u64 <= PARAMS_STRIDE);
    }

    /// A validation error in the second segment stops the GPU run at that
    /// segment's readback: the segments after the ones in flight are never
    /// submitted, and the stage recomputes on the CPU.
    #[test]
    fn segment_error_falls_back_before_later_segments() {
        use crate::flow::FlowEngine;
        use crate::pipeline::analyze::{compute_flows, compute_flows_traced, plan_batches};
        use crate::pipeline::GenerateOptions;

        let Ok(gpu) = pollster::block_on(GpuFlow::new()) else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let engine = FlowEngine::Gpu(Box::new(gpu));
        let FlowEngine::Gpu(gpu) = &engine else {
            unreachable!()
        };
        // 61 noise frames: one 60-pair chain, eight segments of eight pairs.
        let mut seed = 1u32;
        let frames: std::sync::Arc<[ImageF32]> = (0..61)
            .map(|_| ImageF32 {
                width: 64,
                height: 64,
                data: (0..64 * 64)
                    .map(|_| {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        (seed >> 24) as f32
                    })
                    .collect(),
            })
            .collect();
        let opts = GenerateOptions {
            frame_skip: 3,
            ..GenerateOptions::default()
        };
        let plan = plan_batches(frames.len(), &opts);
        let pairs: Vec<(usize, usize)> = (0..60).map(|i| (i, i + 1)).collect();
        let max_pairs = Plan::new(64, 64, &opts.farneback, &gpu.device.limits(), 60)
            .expect("plan")
            .max_pairs;
        assert_eq!(segment_frames(&pairs, max_pairs).len(), 8);

        let mut submitted = 0;
        let flows = pollster::block_on(compute_flows_traced(
            &engine,
            &plan,
            std::sync::Arc::clone(&frames),
            &opts,
            &std::sync::Arc::default(),
            &|_| {},
            &mut |phase| {
                if phase == Phase::Encode {
                    submitted += 1;
                    if submitted == 2 {
                        // MAP_READ combines only with COPY_DST.
                        let _ = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("invalid"),
                            size: 4,
                            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::STORAGE,
                            mapped_at_creation: false,
                        });
                    }
                }
            },
        ))
        .expect("not cancelled");
        let cpu = pollster::block_on(compute_flows(
            &FlowEngine::Cpu,
            &plan,
            frames,
            &opts,
            &std::sync::Arc::default(),
            &|_| {},
        ))
        .expect("not cancelled");

        // Segment 1 fails; by its readback, segments 2 and 3 are in flight.
        assert_eq!(submitted, 1 + SEGMENTS_IN_FLIGHT);
        assert!(
            flows.len() == cpu.len() && flows.iter().zip(&cpu).all(|(g, c)| g.data == c.data),
            "the fallback's flows differ from the CPU's"
        );
    }

    #[test]
    fn plan_shrinks_segments_to_fit_and_rejects_oversize() {
        let limits = wgpu::Limits::default();
        let params = FarnebackParams::pipeline_tuned();
        let small = Plan::new(400, 400, &params, &limits, 99).expect("400x400 fits");
        assert_eq!(small.max_pairs, MAX_SEGMENT_PAIRS);
        let large = Plan::new(1024, 1024, &params, &limits, 99).expect("1024x1024 fits");
        assert!(large.max_pairs < MAX_SEGMENT_PAIRS);
        assert!(large.sizes.fits(&limits));
        assert!(Plan::new(8192, 8192, &params, &limits, 99).is_err());
    }
}
