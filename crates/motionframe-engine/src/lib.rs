//! `MotionFrame` engine: optical flow, atlas pack, encoding, optional preview.
//!
//! Disable the `preview` feature to omit the preview renderer, and `gpu` to omit
//! GPU optical flow. Without both, wgpu is not compiled.

pub mod flow;
mod fma;
pub mod io;
pub mod pipeline;
pub mod viz;

#[cfg(feature = "preview")]
pub mod preview;
