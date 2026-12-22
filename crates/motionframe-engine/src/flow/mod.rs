//! Farneback optical flow — pure Rust implementation, plus an optional GPU port.
//!
//! Derived from `OpenCV`'s `optflowgf.cpp` (Farneback dense optical flow).
//! See `THIRD-PARTY-LICENSES.md` for license details.

pub mod contrast;
pub mod engine;
pub mod farneback;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod poly;
pub mod pyramid;
pub mod update;

pub use engine::FlowEngine;

#[cfg(test)]
mod tests;
