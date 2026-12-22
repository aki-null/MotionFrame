//! Choice of where Farneback runs: the CPU (reference numerics) or the GPU.

#[cfg(feature = "gpu")]
use crate::flow::gpu::GpuFlow;

/// Where the pipeline computes optical flow.
///
/// Detect one per generate with [`FlowEngine::detect`]: GPU setup takes
/// milliseconds, and dropping the engine destroys its device, so a device lost
/// while idle is never reused and a discrete GPU can power down.
pub enum FlowEngine {
    /// Rayon-parallel CPU Farneback, matching `OpenCV`'s numerics.
    Cpu,
    /// GPU Farneback. Falls back to the CPU per run when a frame size does not
    /// fit the device or the device reports an error.
    #[cfg(feature = "gpu")]
    Gpu(Box<GpuFlow>),
}

impl FlowEngine {
    /// The GPU engine when a hardware adapter and device are available,
    /// else the CPU engine, logging why: at info level when the machine has
    /// no usable GPU, at warn on a device error. Logs the engine it picked at
    /// info level.
    // allow(future_not_send): GPU handles are `!Send` on wasm; one thread drives this.
    #[cfg_attr(not(feature = "gpu"), allow(clippy::unused_async))]
    #[allow(clippy::future_not_send)]
    pub async fn detect() -> Self {
        #[cfg(feature = "gpu")]
        let engine = match GpuFlow::new().await {
            Ok(gpu) => Self::Gpu(Box::new(gpu)),
            Err(e) => {
                log::log!(e.log_level(), "GPU flow unavailable, using the CPU: {e}");
                Self::Cpu
            }
        };
        #[cfg(not(feature = "gpu"))]
        let engine = Self::Cpu;
        log::info!("flow engine: {}", engine.describe());
        engine
    }

    /// Human-readable engine name, e.g. `CPU` or `GPU: Apple M4 (Metal)`.
    pub fn describe(&self) -> String {
        match self {
            Self::Cpu => "CPU".to_string(),
            #[cfg(feature = "gpu")]
            Self::Gpu(gpu) => format!("GPU: {}", gpu.adapter()),
        }
    }
}

/// Host-side phase of the GPU flow driver, reported at each transition by
/// [`crate::pipeline::analyze::compute_flows_traced`] for profiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Phase {
    /// Copying a segment's frames into the upload staging area.
    Upload,
    /// Recording and submitting a segment's dispatches.
    Encode,
    /// Blocked until the GPU finishes the oldest in-flight segment.
    AwaitGpu,
    /// Copying flows out of the mapped readback buffer.
    Readback,
    /// Bidirectional combine and Heun integration on the CPU.
    Integrate,
}
